package spatialplugin

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"net"
	"strings"
	"testing"
	"time"
)

func TestNumericF64FacetColumnPreservesEpochPrecision(t *testing.T) {
	wire := []byte(`{"encoding":"numeric_f64","key":"std.created_at","display_name":"Created at","attachment_id":0,"len":3}`)
	var column FacetColumn
	if err := json.Unmarshal(wire, &column); err != nil {
		t.Fatal(err)
	}
	encoded, err := json.Marshal(column)
	if err != nil || string(encoded) != string(wire) {
		t.Fatalf("numeric facet did not round trip: %s (%v)", encoded, err)
	}
	want := []float64{1735707599.875, 1735707600.125, math.NaN()}
	var data []byte
	for _, value := range want {
		data = binary.LittleEndian.AppendUint64(data, math.Float64bits(value))
	}
	attachments := NewAttachmentMap()
	attachments.Put(1, 0, data, nil)
	params := LayoutProjectParams{
		FacetColumns: []FacetColumn{column},
		Attachments:  attachments.PopMessage(1),
	}
	values, err := params.NumericColumnF64(column.Key)
	if err != nil || len(values) != len(want) {
		t.Fatalf("unexpected numeric facet: %v (%v)", values, err)
	}
	if values[0] != want[0] || values[1] != want[1] || !math.IsNaN(values[2]) {
		t.Fatalf("unexpected numeric facet values: %v", values)
	}
}

func readRPC(t *testing.T, conn net.Conn) *RPCMessage {
	t.Helper()
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	frame, err := ReadFrame(conn, nil)
	if err != nil {
		t.Fatalf("ReadFrame failed: %v", err)
	}
	defer frame.Release()
	if frame.Kind != FrameKindJSONRPC {
		t.Fatalf("expected JSON-RPC frame, got %v", frame.Kind)
	}
	msg, err := frame.DecodeJSONRPC()
	if err != nil {
		t.Fatalf("DecodeJSONRPC failed: %v", err)
	}
	return msg
}

func TestPluginLifecycleEnrichLayoutCancelAndHostCallbacks(t *testing.T) {
	p := New(WithID("demo-go"), WithAlias("demo"), WithVersion("0.2.0"))

	slowStarted := make(chan struct{})
	p.HandleEnricher("aspect", func(ctx context.Context, _ *Context, batch *EnrichBatchParams) (*EnrichBatchResult, error) {
		if batch.ControlValues["slow"] == true {
			close(slowStarted)
			<-ctx.Done()
			return nil, ctx.Err()
		}
		out := make([]EnrichItemOutput, 0, len(batch.Items))
		for _, item := range batch.Items {
			if item.Repr.Width != nil && item.Repr.Height != nil && *item.Repr.Height > 0 {
				ratio := float32(*item.Repr.Width) / float32(*item.Repr.Height)
				out = append(out, item.Result(EnrichResultOptions{
					Scores: map[string]float32{"aspect": ratio},
				}))
			} else {
				out = append(out, item.NotApplicableResult("missing dimensions"))
			}
		}
		return &EnrichBatchResult{Results: out}, nil
	})

	p.HandleLayout("line", "Line", func(_ context.Context, _ *Context, params *LayoutProjectParams) (*LayoutProjectResult, error) {
		xs, err := params.NumericColumn("std.x")
		if err != nil {
			return nil, err
		}
		pts := make([]LayoutPointOutput, len(params.ItemIDs))
		for i, id := range params.ItemIDs {
			pts[i] = LayoutPointOutput{ItemID: id, Position: [3]float32{xs[i], 0, 0}}
		}
		return &LayoutProjectResult{FrameID: "line-v1", Points: pts}, nil
	})

	p.HandleSource("demo", "Demo", func(ctx context.Context, pctx *Context, params *SourceIngestParams) (any, error) {
		if err := pctx.SendSourceItems(ctx, SourceItemsBatchParams{
			IngestID: params.IngestID,
			Seq:      1,
			Items:    []SourceItem{{ItemKey: "demo:1", PrimaryKind: "image", Status: "ready"}},
		}); err != nil {
			return nil, err
		}
		if err := pctx.SendSourceItems(ctx, SourceItemsBatchParams{
			IngestID: params.IngestID,
			Seq:      2,
			Items:    []SourceItem{{ItemKey: "demo:2", PrimaryKind: "image", Status: "ready"}},
			Complete: true,
		}); err != nil {
			return nil, err
		}
		return map[string]int{"emitted": 2}, nil
	})

	p.HandleMethod("test_read", func(ctx context.Context, pctx *Context, _ json.RawMessage, _ *MessageAttachments) (any, error) {
		maxB := 64
		mime, data, err := pctx.ReadItem(ctx, 5, 0, &maxB)
		if err != nil {
			return nil, err
		}
		_, _, deniedErr := pctx.ReadItem(ctx, 999, 0, nil)
		return map[string]any{
			"mime":   mime,
			"len":    len(data),
			"denied": IsAccessDenied(deniedErr),
			"ack":    pctx.LastYieldAck(),
		}, nil
	})

	hostConn, pluginConn := net.Pipe()
	done := make(chan error, 1)
	go func() {
		done <- p.RunOverConn(pluginConn)
		_ = pluginConn.Close()
	}()
	defer func() {
		_ = hostConn.Close()
		<-done
	}()

	// 1. Hello
	req, _ := NewRPCRequest(1, MethodPluginHello, PluginHelloParams{
		ProtocolVersion: 1,
		HostVersion:     "0.1.0",
		PluginID:        "demo-go",
		Alias:           "demo",
		DataDir:         "/tmp/demo",
	})
	if err := WriteJSONRPC(hostConn, req); err != nil {
		t.Fatal(err)
	}
	helloResp := readRPC(t, hostConn)
	var hello PluginHelloResult
	if err := json.Unmarshal(helloResp.Response.Result, &hello); err != nil {
		t.Fatal(err)
	}
	if hello.ProtocolVersion != 1 || hello.PluginVersion != "0.2.0" {
		t.Fatalf("unexpected hello: %+v", hello)
	}

	// 2. Enrich batch (normal + n/a)
	w, h := uint32(1600), uint32(800)
	enrichReq, _ := NewRPCRequest(2, MethodEnrichBatch, EnrichBatchParams{
		EnricherID: "aspect",
		RequestID:  55,
		Items: []EnrichBatchItem{
			{
				ItemID:  1,
				ItemKey: "file:/a.jpg",
				ItemRev: 1,
				Gen:     "g1",
				Repr:    Representation{Role: "primary", Mime: "image/jpeg", Access: FilePathAccess("/a.jpg"), Width: &w, Height: &h},
			},
			{
				ItemID:  2,
				ItemKey: "file:/b.jpg",
				ItemRev: 1,
				Gen:     "g2",
				Repr:    Representation{Role: "primary", Mime: "image/jpeg", Access: FilePathAccess("/b.jpg")},
			},
		},
	})
	_ = WriteJSONRPC(hostConn, enrichReq)
	enrichMsg := readRPC(t, hostConn)
	var enrichRes EnrichBatchResult
	if err := json.Unmarshal(enrichMsg.Response.Result, &enrichRes); err != nil {
		t.Fatal(err)
	}
	if len(enrichRes.Results) != 2 || enrichRes.Results[0].Scores["aspect"] != 2.0 || enrichRes.Results[0].RequestID != 55 {
		t.Fatalf("unexpected enrich results: %+v", enrichRes.Results)
	}
	if enrichRes.Results[1].State == nil || enrichRes.Results[1].State.State != "n/a" {
		t.Fatalf("expected n/a state for item 2, got %+v", enrichRes.Results[1])
	}

	// 3. Interleaved heartbeat + binary attachment for layout.project
	_ = WriteBinaryAttachment(hostConn, 10, 0, EncodeF32LE([]float32{3.5, 7.25}))
	hbReq, _ := NewRPCRequest(11, MethodPluginHeartbeat, map[string]any{})
	_ = WriteJSONRPC(hostConn, hbReq)
	layoutReq, _ := NewRPCRequest(10, MethodLayoutProject, LayoutProjectParams{
		LayoutID: "line",
		ItemIDs:  []uint64{1, 2},
		FacetColumns: []FacetColumn{{
			Encoding:     "numeric_f32",
			Key:          "std.x",
			DisplayName:  "X",
			AttachmentID: 0,
			Len:          2,
		}},
		Limit: 10,
	})
	_ = WriteJSONRPC(hostConn, layoutReq)
	byID := map[uint64]*RPCResponse{}
	for i := 0; i < 2; i++ {
		m := readRPC(t, hostConn)
		id, _ := m.Response.ID.AsUint64()
		byID[id] = m.Response
	}
	var layoutRes LayoutProjectResult
	if err := json.Unmarshal(byID[10].Result, &layoutRes); err != nil {
		t.Fatal(err)
	}
	if len(layoutRes.Points) != 2 || layoutRes.Points[0].Position[0] != 3.5 || layoutRes.Points[1].Position[0] != 7.25 {
		t.Fatalf("unexpected layout points: %+v", layoutRes.Points)
	}

	// 4. Slow enricher + immediate heartbeat + $/cancelRequest
	slowReq, _ := NewRPCRequest(20, MethodEnrichBatch, EnrichBatchParams{
		EnricherID:    "aspect",
		RequestID:     20,
		ControlValues: map[string]any{"slow": true},
	})
	_ = WriteJSONRPC(hostConn, slowReq)
	<-slowStarted

	hbReq2, _ := NewRPCRequest(21, MethodPluginHeartbeat, map[string]any{})
	_ = WriteJSONRPC(hostConn, hbReq2)
	if hbResp := readRPC(t, hostConn); hbResp.Response.ID.Num != 21 {
		t.Fatalf("expected immediate heartbeat response 21, got %+v", hbResp.Response)
	}

	cancelNote, _ := NewRPCNotification(MethodCancelRequest, CancelParams{RequestID: NumberID(20)})
	_ = WriteJSONRPC(hostConn, cancelNote)
	cancelResp := readRPC(t, hostConn)
	if cancelResp.Response.Error == nil || cancelResp.Response.Error.Code != CodeCancelled {
		t.Fatalf("expected CodeCancelled for req 20, got %+v", cancelResp.Response)
	}

	// 5. Source credit window flow control
	ingestReq, _ := NewRPCRequest(30, MethodSourceIngest, SourceIngestParams{
		IngestID:     9,
		CreditWindow: 1,
	})
	_ = WriteJSONRPC(hostConn, ingestReq)
	firstBatch := readRPC(t, hostConn)
	if firstBatch.Notification == nil || firstBatch.Notification.Method != MethodSourceItems {
		t.Fatalf("expected source.items notification, got %+v", firstBatch)
	}
	creditNote, _ := NewRPCNotification(MethodSourceCredit, map[string]any{"ingest_id": 9, "credits": 1})
	_ = WriteJSONRPC(hostConn, creditNote)
	gotBatch2 := false
	gotResp := false
	for !gotBatch2 || !gotResp {
		m := readRPC(t, hostConn)
		if m.Notification != nil && m.Notification.Method == MethodSourceItems {
			gotBatch2 = true
		} else if m.Response != nil && m.Response.ID.Num == 30 {
			gotResp = true
		}
	}

	// 6. Yield ack + host.read_item callback + -32001 access denied
	yieldNote, _ := NewRPCNotification(MethodHostYieldAck, map[string]any{"seq": 88})
	_ = WriteJSONRPC(hostConn, yieldNote)
	readTestReq, _ := NewRPCRequest(40, "test_read", map[string]any{})
	_ = WriteJSONRPC(hostConn, readTestReq)

	hostCall1 := readRPC(t, hostConn)
	if hostCall1.Request == nil || hostCall1.Request.Method != MethodHostReadItem {
		t.Fatalf("expected host.read_item request, got %+v", hostCall1)
	}
	_ = WriteBinaryAttachment(hostConn, hostCall1.Request.ID.Num, 0, []byte("BYTES123"))
	okReadResp, _ := NewRPCResponseOK(hostCall1.Request.ID, map[string]any{
		"mime":          "image/png",
		"size":          8,
		"attachment_id": 0,
	})
	_ = WriteJSONRPC(hostConn, okReadResp)

	hostCall2 := readRPC(t, hostConn)
	_ = WriteJSONRPC(hostConn, NewRPCResponseErr(hostCall2.Request.ID, NewRPCError(CodeAccessDenied, "denied")))

	readTestResp := readRPC(t, hostConn)
	var summary map[string]any
	if err := json.Unmarshal(readTestResp.Response.Result, &summary); err != nil {
		t.Fatal(err)
	}
	if summary["mime"] != "image/png" || summary["len"] != float64(8) || summary["denied"] != true || summary["ack"] != float64(88) {
		t.Fatalf("unexpected test_read summary: %+v", summary)
	}

	// 7. Shutdown
	shutdownReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
	_ = WriteJSONRPC(hostConn, shutdownReq)
	shutdownResp := readRPC(t, hostConn)
	if shutdownResp.Response == nil || shutdownResp.Response.ID.Num != 99 {
		t.Fatalf("expected shutdown response 99, got %+v", shutdownResp)
	}
}

func TestTCPPluginAuthHandshake(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()

	token := "go-secret-token-xyz"
	env := map[string]string{
		EnvHostAddr:  ln.Addr().String(),
		EnvHostToken: token,
	}

	p := New(WithID("tcp-go"), WithAlias("tcp"))
	pluginErrCh := make(chan error, 1)
	go func() {
		conn, dialErr := OpenHostTransportWithEnv(func(k string) string { return env[k] })
		if dialErr != nil {
			pluginErrCh <- dialErr
			return
		}
		defer func() { _ = conn.Close() }()
		pluginErrCh <- p.RunOverConn(conn)
	}()

	conn, err := ln.Accept()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = conn.Close() }()

	authMsg := readRPC(t, conn)
	if authMsg.Notification == nil || authMsg.Notification.Method != MethodPluginAuth {
		t.Fatalf("expected plugin.auth notification first, got %+v", authMsg)
	}
	var authParams struct {
		Token string `json:"token"`
	}
	if err := json.Unmarshal(authMsg.Notification.Params, &authParams); err != nil {
		t.Fatal(err)
	}
	if !ConstantTimeTokenEquals(token, authParams.Token) {
		t.Fatalf("token mismatch: got %q", authParams.Token)
	}

	shutReq, _ := NewRPCRequest(1, MethodPluginShutdown, map[string]any{})
	_ = WriteJSONRPC(conn, shutReq)
	_ = readRPC(t, conn)

	if err := <-pluginErrCh; err != nil {
		t.Fatalf("plugin run error: %v", err)
	}
}

func TestLayoutResultAsksToBeProjectedAgainOnlyWhenSet(t *testing.T) {
	delay := uint64(500)
	message := "Loading a model"
	waiting, err := json.Marshal(LayoutProjectResult{Error: &message, RetryAfterMS: &delay})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(waiting), `"retry_after_ms":500`) {
		t.Fatalf("missing retry_after_ms: %s", waiting)
	}
	plain, err := json.Marshal(LayoutProjectResult{FrameID: "line-v1"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(plain), "retry_after_ms") {
		t.Fatalf("unexpected retry_after_ms: %s", plain)
	}
}

func TestActionListKeepsRegistrationOrder(t *testing.T) {
	p := New(WithID("ordered"), WithAlias("ordered"))
	ids := []string{"approve", "reject", "open", "copy", "share", "delete"}
	for _, id := range ids {
		p.HandleAction(ActionDescriptor{ID: id, Label: id}, nil)
	}
	// Registering an ID again replaces the action and keeps its place.
	p.HandleAction(ActionDescriptor{ID: "reject", Label: "replaced"}, nil)
	want := "approve replaced open copy share delete"
	hostConn, pluginConn := net.Pipe()
	done := make(chan error, 1)
	go func() {
		done <- p.RunOverConn(pluginConn)
		_ = pluginConn.Close()
	}()
	defer func() {
		_ = hostConn.Close()
		<-done
	}()

	for call := uint64(1); call <= 5; call++ {
		req, _ := NewRPCRequest(call, MethodActionList, map[string]any{})
		if err := WriteJSONRPC(hostConn, req); err != nil {
			t.Fatal(err)
		}
		var listed ActionListResult
		if err := json.Unmarshal(readRPC(t, hostConn).Response.Result, &listed); err != nil {
			t.Fatal(err)
		}
		got := make([]string, len(listed.Actions))
		for i, action := range listed.Actions {
			got[i] = action.Label
		}
		if strings.Join(got, " ") != want {
			t.Fatalf("call %d listed %v, want %s", call, got, want)
		}
	}
}
