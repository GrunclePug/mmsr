package spatialplugin

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestErrorCodesAndHelpers(t *testing.T) {
	if CodeAccessDenied != -32001 || CodePermissionDenied != -32001 {
		t.Fatalf("unexpected permission denied codes: %d, %d", CodeAccessDenied, CodePermissionDenied)
	}
	if CodeFrameTooLarge != -32002 {
		t.Fatalf("CodeFrameTooLarge = %d, want -32002", CodeFrameTooLarge)
	}
	if CodeStaleCoordRevision != -32010 {
		t.Fatalf("CodeStaleCoordRevision = %d, want -32010", CodeStaleCoordRevision)
	}
	if CodeUnprojectUnsupported != -32011 {
		t.Fatalf("CodeUnprojectUnsupported = %d, want -32011", CodeUnprojectUnsupported)
	}
	if CodeInvalidSourcePath != -32013 {
		t.Fatalf("CodeInvalidSourcePath = %d, want -32013", CodeInvalidSourcePath)
	}
	if CodeApprovalRequired != -32014 {
		t.Fatalf("CodeApprovalRequired = %d, want -32014", CodeApprovalRequired)
	}
	if CodeFrameNotCached != -32015 {
		t.Fatalf("CodeFrameNotCached = %d, want -32015", CodeFrameNotCached)
	}
	if CodeCancelled != -32800 {
		t.Fatalf("CodeCancelled = %d, want -32800", CodeCancelled)
	}

	err := NewRPCError(CodePermissionDenied, "permission denied")
	if !IsPermissionDenied(err) || !IsAccessDenied(err) {
		t.Fatalf("expected IsPermissionDenied/IsAccessDenied to match -32001")
	}
	if IsPermissionDenied(NewRPCError(CodeApprovalRequired, "approval required")) {
		t.Fatalf("did not expect -32014 to match IsPermissionDenied")
	}
}

func TestWireJSONRoundTripsAndParity(t *testing.T) {
	// 1. PluginHelloParams host_capabilities
	helloRaw := []byte(`{"protocol_version":1,"host_version":"0.4.0","plugin_id":"p1","alias":"a1","data_dir":"/tmp","host_capabilities":["resource_scheduler","unproject","reactive"]}`)
	var helloParams PluginHelloParams
	if err := json.Unmarshal(helloRaw, &helloParams); err != nil {
		t.Fatal(err)
	}
	if len(helloParams.HostCapabilities) != 3 || helloParams.HostCapabilities[0] != "resource_scheduler" {
		t.Fatalf("unexpected HostCapabilities: %+v", helloParams.HostCapabilities)
	}

	// 2. ResourceDemand defaults device to "local_gpu" and preserves already_resident_vram_mib
	demand := ResourceDemand{
		VRAMMiB:                4096,
		AlreadyResidentVRAMMiB: 2048,
		RAMMiB:                 1024,
		CPUSlots:               2,
		GPUExclusive:           true,
	}
	demandJSON, err := json.Marshal(demand)
	if err != nil {
		t.Fatal(err)
	}
	var demandMap map[string]any
	if err := json.Unmarshal(demandJSON, &demandMap); err != nil {
		t.Fatal(err)
	}
	if demandMap["device"] != "local_gpu" {
		t.Fatalf("expected default device local_gpu, got %v", demandMap["device"])
	}
	if demandMap["already_resident_vram_mib"] != float64(2048) {
		t.Fatalf("expected already_resident_vram_mib 2048, got %v", demandMap["already_resident_vram_mib"])
	}
	var demandRoundTrip ResourceDemand
	if err := json.Unmarshal(demandJSON, &demandRoundTrip); err != nil {
		t.Fatal(err)
	}
	if demandRoundTrip.Device != "local_gpu" || demandRoundTrip.AlreadyResidentVRAMMiB != 2048 {
		t.Fatalf("unexpected ResourceDemand round-trip: %+v", demandRoundTrip)
	}

	// 3. PluginActivityNotice 2ccb0c3 parity fields
	progress := [2]uint64{5, 10}
	eta := uint64(12)
	yieldReq := uint64(3)
	bps := uint64(1048576)
	msg := "Embedding batch"
	notice := PluginActivityNotice{
		BusyLocalGPU:   true,
		YieldRequest:   &yieldReq,
		LocalGPUShared: true,
		ActiveJobs:     2,
		Message:        &msg,
		Progress:       &progress,
		EtaSeconds:     &eta,
		Details: []TaskProgressDetail{{
			Label:       "weights",
			DoneBytes:   512,
			TotalBytes:  1024,
			BytesPerSec: &bps,
			DoneCount:   5,
			TotalCount:  10,
		}},
		ResourceDemand: &demand,
	}
	noticeRaw, err := json.Marshal(notice)
	if err != nil {
		t.Fatal(err)
	}
	var noticeRT PluginActivityNotice
	if err := json.Unmarshal(noticeRaw, &noticeRT); err != nil {
		t.Fatal(err)
	}
	if noticeRT.YieldRequest == nil || *noticeRT.YieldRequest != 3 || noticeRT.Progress == nil || *noticeRT.Progress != [2]uint64{5, 10} || noticeRT.EtaSeconds == nil || *noticeRT.EtaSeconds != 12 || noticeRT.ResourceDemand == nil || noticeRT.ResourceDemand.VRAMMiB != 4096 || len(noticeRT.Details) != 1 || noticeRT.Details[0].BytesPerSec == nil || *noticeRT.Details[0].BytesPerSec != 1048576 {
		t.Fatalf("unexpected PluginActivityNotice round-trip: %+v", noticeRT)
	}

	// 4. EnrichBatchParams.Session, EnrichBatchResult.ResourceHint, SourceItemsBatchParams.Warnings, ActionExecuteParams, FacetColumn.IsList
	enrichWire := []byte(`{"enricher_id":"e","request_id":9,"session":77,"items":[],"control_values":{}}`)
	var enrichParams EnrichBatchParams
	if err := json.Unmarshal(enrichWire, &enrichParams); err != nil {
		t.Fatal(err)
	}
	if enrichParams.Session != 77 {
		t.Fatalf("expected session=77, got %d", enrichParams.Session)
	}
	enrichResJSON, err := json.Marshal(EnrichBatchResult{Results: []EnrichItemOutput{}, ResourceHint: &demand})
	if err != nil || !strings.Contains(string(enrichResJSON), `"resource_hint"`) {
		t.Fatalf("missing resource_hint in EnrichBatchResult: %s (%v)", enrichResJSON, err)
	}
	srcJSON, err := json.Marshal(SourceItemsBatchParams{IngestID: 1, Seq: 1, Items: []SourceItem{}, Removals: []string{}, Warnings: []string{"skipped symlink"}})
	if err != nil || !strings.Contains(string(srcJSON), `"warnings":["skipped symlink"]`) {
		t.Fatalf("missing warnings in SourceItemsBatchParams: %s (%v)", srcJSON, err)
	}
	sid := "sess-9"
	pos := [3]float32{0.1, -0.2, 0.3}
	ingID := uint64(4)
	actRaw, err := json.Marshal(ActionExecuteParams{
		ActionID:       "act",
		JobID:          "job",
		ItemKeys:       []string{"k1"},
		IngestIDs:      []*uint64{&ingID, nil},
		CurrentEntries: []SourceEntry{},
		SessionID:      &sid,
		SpacePosition:  &pos,
	})
	if err != nil {
		t.Fatal(err)
	}
	var actRT ActionExecuteParams
	if err := json.Unmarshal(actRaw, &actRT); err != nil {
		t.Fatal(err)
	}
	if actRT.SessionID == nil || *actRT.SessionID != "sess-9" || actRT.SpacePosition == nil || (*actRT.SpacePosition)[1] != -0.2 || len(actRT.IngestIDs) != 2 || actRT.IngestIDs[1] != nil {
		t.Fatalf("unexpected ActionExecuteParams round-trip: %+v", actRT)
	}
	var fc FacetColumn
	if err := json.Unmarshal([]byte(`{"encoding":"categorical","key":"tags","display_name":"Tags","dict":["a"],"codes_attachment_id":0,"null_code":1,"len":1,"is_list":true}`), &fc); err != nil {
		t.Fatal(err)
	}
	if !fc.IsList {
		t.Fatalf("expected FacetColumn.IsList=true")
	}

	// 5. ResourceReleaseParams omits nil lease_id
	relJSON, err := json.Marshal(ResourceReleaseParams{RetainedVRAMMiB: 256, GPUIndex: 0})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(relJSON), "lease_id") {
		t.Fatalf("expected lease_id omitted when nil, got %s", relJSON)
	}

	// 6. UnprojectDimensionAxis open-ended BinBounds [7200, null] & UnprojectEmbeddingResult AxisPoles
	lo := 7200.0
	bins := [2]*float64{&lo, nil}
	axis := UnprojectDimensionAxis{
		FacetKey:  "std.media_length_bucket",
		AxisLabel: "Duration",
		Kind:      "media_length",
		Rank:      5,
		RankCount: 6,
		InBounds:  true,
		BinBounds: &bins,
	}
	unproj := LayoutUnprojectResult{
		FrameID:       "frame-7",
		CoordRevision: 12,
		LayoutID:      "dims",
		Dimensions: &UnprojectDimensionsResult{
			Axes:           [3]UnprojectDimensionAxis{axis, axis, axis},
			CellCenterCube: [3]float32{0.5, 0.0, -0.5},
			CellRanks:      [3]int64{5, 0, 1},
		},
		Embedding: &UnprojectEmbeddingResult{
			ModelID:            "clip",
			Dim:                512,
			ProjectionMode:     "pca",
			NullspacePriorUsed: "local_knn",
			AxisDescriptions:   [3]string{"x", "y", "z"},
			AxisPoles: []UnprojectAxisPole{
				{Axis: 0, Negative: "dark", Positive: "bright", CoordNorm: 0.75},
			},
		},
		InBounds: true,
	}
	unprojRaw, err := json.Marshal(unproj)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(unprojRaw), `"bin_bounds":[7200,null]`) {
		t.Fatalf("expected open-ended bin_bounds [7200,null], got %s", unprojRaw)
	}
	var unprojRT LayoutUnprojectResult
	if err := json.Unmarshal(unprojRaw, &unprojRT); err != nil {
		t.Fatal(err)
	}
	if unprojRT.Dimensions == nil || unprojRT.Dimensions.Axes[0].BinBounds == nil || *unprojRT.Dimensions.Axes[0].BinBounds[0] != 7200.0 || unprojRT.Dimensions.Axes[0].BinBounds[1] != nil {
		t.Fatalf("unexpected BinBounds round-trip: %+v", unprojRT.Dimensions)
	}
	if unprojRT.Embedding == nil || len(unprojRT.Embedding.AxisPoles) != 1 || unprojRT.Embedding.AxisPoles[0].Positive != "bright" {
		t.Fatalf("unexpected AxisPoles round-trip: %+v", unprojRT.Embedding)
	}

	// 7. ReactivePanelUpdateParams flattens ReactivePanelState at top level
	armed := true
	dwell := uint32(450)
	panelUpdate := ReactivePanelUpdateParams{
		SessionID: "rs-1",
		ReactivePanelState: ReactivePanelState{
			DwellArmed: &armed,
			DwellMS:    &dwell,
			Stats:      []StatLine{{Label: "Queue", Value: "2"}},
		},
	}
	panelRaw, err := json.Marshal(panelUpdate)
	if err != nil {
		t.Fatal(err)
	}
	var panelMap map[string]any
	if err := json.Unmarshal(panelRaw, &panelMap); err != nil {
		t.Fatal(err)
	}
	if panelMap["session_id"] != "rs-1" || panelMap["dwell_armed"] != true || panelMap["dwell_ms"] != float64(450) {
		t.Fatalf("ReactivePanelUpdateParams did not flatten cleanly: %s", panelRaw)
	}
	if _, nested := panelMap["ReactivePanelState"]; nested {
		t.Fatalf("ReactivePanelUpdateParams must not nest ReactivePanelState: %s", panelRaw)
	}

	// 8. SessionPointsUpsertParams omits nil coord_revision
	upsertRaw, err := json.Marshal(SessionPointsUpsertParams{
		SessionID: "rs-1",
		Points: []ReactivePointUpsert{{
			LocalID:     "loc-1",
			Status:      "ready",
			LocalFiles:  []string{"/tmp/a.png"},
			PinPosition: true,
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(upsertRaw), "coord_revision") {
		t.Fatalf("expected coord_revision omitted when nil, got %s", upsertRaw)
	}
}

func TestResourceLeaseLifecycleAutoRenewAndRetainedRelease(t *testing.T) {
	p := New(WithID("res-go"), WithAlias("res"))

	p.HandleMethod("run_lease", func(ctx context.Context, pctx *Context, _ json.RawMessage, _ *MessageAttachments) (any, error) {
		// 1. QueryResources
		q, err := pctx.QueryResources(ctx, ResourceQueryParams{
			Demand:   ResourceDemand{VRAMMiB: 2048},
			Priority: "active",
		})
		if err != nil {
			return nil, err
		}

		// 2. Denied AcquireResource yields *ResourceAcquisitionError
		_, deniedErr := pctx.AcquireResource(ctx, ResourceAcquireParams{
			Demand: ResourceDemand{VRAMMiB: 99999},
		})
		var acqErr *ResourceAcquisitionError
		if !errors.As(deniedErr, &acqErr) || acqErr.Status != "denied" {
			return nil, errors.New("expected ResourceAcquisitionError(denied)")
		}

		// 3. Granted lease with short TTLMS=180 so auto-renewal runs
		lease, err := pctx.AcquireResource(ctx, ResourceAcquireParams{
			Demand:    ResourceDemand{VRAMMiB: 4096, AlreadyResidentVRAMMiB: 512},
			Priority:  "active",
			Yieldable: true,
			TTLMS:     180,
		})
		if err != nil {
			return nil, err
		}

		// Wait long enough for at least one automatic background renewal (~60ms interval).
		time.Sleep(150 * time.Millisecond)

		// Update demand
		upd, err := lease.Update(ctx, ResourceUpdateParams{
			Demand: ResourceDemand{VRAMMiB: 6144},
		})
		if err != nil {
			return nil, err
		}

		// Explicit renew
		ren, err := lease.Renew(ctx, 300)
		if err != nil {
			return nil, err
		}

		// Release using an ALREADY-CANCELLED context to prove ReleaseWithRetained still transmits.
		cancelledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		if err := lease.ReleaseWithRetained(cancelledCtx, 4096, 512); err != nil {
			return nil, err
		}
		// Idempotent second release must not send another RPC.
		if err := lease.Release(ctx); err != nil {
			return nil, err
		}

		return map[string]any{
			"admit_now":     q.AdmitNow,
			"denied_reason": acqErr.Reason,
			"lease_id":      lease.LeaseID,
			"update_status": upd.Status,
			"renew_ok":      ren.OK,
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

	req, _ := NewRPCRequest(1, "run_lease", map[string]any{})
	if err := WriteJSONRPC(hostConn, req); err != nil {
		t.Fatal(err)
	}

	var renewCount int
	var releaseCount int
	var lastRelease ResourceReleaseParams
	var finalResp *RPCResponse

	for finalResp == nil {
		msg := readRPC(t, hostConn)
		if msg.Response != nil && msg.Response.ID.Num == 1 {
			finalResp = msg.Response
			break
		}
		if msg.Request == nil {
			continue
		}
		switch msg.Request.Method {
		case MethodHostResourceQuery:
			resp, _ := NewRPCResponseOK(msg.Request.ID, ResourceQueryResult{
				Snapshot: ResourceBudgetSnapshot{GPUVRAMSource: "nvml", AvailableVRAMMiB: 8192},
				AdmitNow: true,
			})
			_ = WriteJSONRPC(hostConn, resp)
		case MethodHostResourceAcquire:
			var ap ResourceAcquireParams
			if err := json.Unmarshal(msg.Request.Params, &ap); err != nil {
				t.Fatal(err)
			}
			if ap.Demand.VRAMMiB > 50000 {
				reason := "insufficient vram"
				resp, _ := NewRPCResponseOK(msg.Request.ID, ResourceAcquireResult{
					Status:   "denied",
					Reason:   &reason,
					Snapshot: ResourceBudgetSnapshot{GPUVRAMSource: "nvml"},
				})
				_ = WriteJSONRPC(hostConn, resp)
			} else {
				lid := "lease-42"
				exp := ap.TTLMS
				resp, _ := NewRPCResponseOK(msg.Request.ID, ResourceAcquireResult{
					Status:      "granted",
					LeaseID:     &lid,
					ExpiresInMS: &exp,
					Granted:     &ap.Demand,
					Snapshot:    ResourceBudgetSnapshot{GPUVRAMSource: "nvml"},
				})
				_ = WriteJSONRPC(hostConn, resp)
			}
		case MethodHostResourceRenew:
			renewCount++
			var rp ResourceRenewParams
			if err := json.Unmarshal(msg.Request.Params, &rp); err != nil {
				t.Fatal(err)
			}
			resp, _ := NewRPCResponseOK(msg.Request.ID, ResourceRenewResult{
				OK:          true,
				ExpiresInMS: rp.TTLMS,
				State:       "active",
			})
			_ = WriteJSONRPC(hostConn, resp)
		case MethodHostResourceUpdate:
			var up ResourceUpdateParams
			if err := json.Unmarshal(msg.Request.Params, &up); err != nil {
				t.Fatal(err)
			}
			lid := up.LeaseID
			exp := up.TTLMS
			resp, _ := NewRPCResponseOK(msg.Request.ID, ResourceAcquireResult{
				Status:      "granted",
				LeaseID:     &lid,
				ExpiresInMS: &exp,
				Granted:     &up.Demand,
				Snapshot:    ResourceBudgetSnapshot{GPUVRAMSource: "nvml"},
			})
			_ = WriteJSONRPC(hostConn, resp)
		case MethodHostResourceRelease:
			releaseCount++
			if err := json.Unmarshal(msg.Request.Params, &lastRelease); err != nil {
				t.Fatal(err)
			}
			resp, _ := NewRPCResponseOK(msg.Request.ID, ResourceReleaseResult{Released: true})
			_ = WriteJSONRPC(hostConn, resp)
		default:
			t.Fatalf("unexpected host call: %s", msg.Request.Method)
		}
	}

	if finalResp.Error != nil {
		t.Fatalf("run_lease failed: %+v", finalResp.Error)
	}
	if renewCount < 2 {
		t.Fatalf("expected at least 2 renewals (auto + explicit), got %d", renewCount)
	}
	if releaseCount != 1 {
		t.Fatalf("expected exactly 1 release (idempotent second release), got %d", releaseCount)
	}
	if lastRelease.LeaseID == nil || *lastRelease.LeaseID != "lease-42" || lastRelease.RetainedVRAMMiB != 4096 || lastRelease.RetainedRAMMiB != 512 {
		t.Fatalf("unexpected release params: %+v", lastRelease)
	}

	shutReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
	_ = WriteJSONRPC(hostConn, shutReq)
	_ = readRPC(t, hostConn)
}

func TestAcquireResourceCancelForwardsAndReleasesLateGrant(t *testing.T) {
	p := New(WithID("late-grant-go"), WithAlias("late"))

	cancelTrigger := make(chan struct{})
	p.HandleMethod("try_acquire", func(_ context.Context, pctx *Context, _ json.RawMessage, _ *MessageAttachments) (any, error) {
		cctx, cancel := context.WithCancel(context.Background())
		go func() {
			<-cancelTrigger
			cancel()
		}()
		_, err := pctx.AcquireResource(cctx, ResourceAcquireParams{
			Demand:        ResourceDemand{VRAMMiB: 2048},
			WaitTimeoutMS: 30000,
		})
		return map[string]any{"cancelled": errors.Is(err, context.Canceled)}, nil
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

	req, _ := NewRPCRequest(1, "try_acquire", map[string]any{})
	_ = WriteJSONRPC(hostConn, req)

	// 1. Host receives host.resource_acquire
	acqMsg := readRPC(t, hostConn)
	if acqMsg.Request == nil || acqMsg.Request.Method != MethodHostResourceAcquire {
		t.Fatalf("expected host.resource_acquire, got %+v", acqMsg)
	}
	acqReqID := acqMsg.Request.ID

	// 2. Cancel locally inside plugin handler
	close(cancelTrigger)

	// 3. Expect $/cancelRequest for acqReqID AND handler response for req 1
	sawCancel := false
	sawHandlerResp := false
	for !sawCancel || !sawHandlerResp {
		m := readRPC(t, hostConn)
		if m.Notification != nil && m.Notification.Method == MethodCancelRequest {
			var cp CancelParams
			if err := json.Unmarshal(m.Notification.Params, &cp); err != nil {
				t.Fatal(err)
			}
			if cp.RequestID.Num != acqReqID.Num {
				t.Fatalf("cancel targeted %+v, want %+v", cp.RequestID, acqReqID)
			}
			sawCancel = true
		} else if m.Response != nil && m.Response.ID.Num == 1 {
			var summary map[string]any
			if err := json.Unmarshal(m.Response.Result, &summary); err != nil {
				t.Fatal(err)
			}
			if summary["cancelled"] != true {
				t.Fatalf("expected cancelled=true, got %+v", summary)
			}
			sawHandlerResp = true
		}
	}

	// 4. Host sends a LATE Granted response for the cancelled acquire request.
	lateID := "late-lease-77"
	exp := uint64(60000)
	lateResp, _ := NewRPCResponseOK(acqReqID, ResourceAcquireResult{
		Status:      "granted",
		LeaseID:     &lateID,
		ExpiresInMS: &exp,
		Snapshot:    ResourceBudgetSnapshot{GPUVRAMSource: "nvml"},
	})
	_ = WriteJSONRPC(hostConn, lateResp)

	// 5. SDK must automatically send fire-and-forget host.resource_release("late-lease-77").
	relMsg := readRPC(t, hostConn)
	if relMsg.Request == nil || relMsg.Request.Method != MethodHostResourceRelease {
		t.Fatalf("expected automatic host.resource_release on late grant, got %+v", relMsg)
	}
	var relParams ResourceReleaseParams
	if err := json.Unmarshal(relMsg.Request.Params, &relParams); err != nil {
		t.Fatal(err)
	}
	if relParams.LeaseID == nil || *relParams.LeaseID != "late-lease-77" {
		t.Fatalf("expected release of late-lease-77, got %+v", relParams)
	}

	shutReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
	_ = WriteJSONRPC(hostConn, shutReq)
	_ = readRPC(t, hostConn)
}

func TestResourceControlSerializedAndMonotonicSeq(t *testing.T) {
	p := New(WithID("ctrl-go"), WithAlias("ctrl"))

	var mu sync.Mutex
	var events []string
	record := func(e string) {
		mu.Lock()
		events = append(events, e)
		mu.Unlock()
	}

	pauseEntered := make(chan struct{})
	releasePause := make(chan struct{})
	resume6Done := make(chan struct{})

	p.HandleResourcePause(func(_ context.Context, _ *Context, params *ResourcePauseParams) (*ResourcePauseResult, error) {
		record("pause:start")
		close(pauseEntered)
		<-releasePause
		record("pause:end")
		return &ResourcePauseResult{Paused: true, RetainedVRAMMiB: 256}, nil
	})
	p.HandleResourceReclaim(func(_ context.Context, _ *Context, params *ResourceReclaimParams) (*ResourceReclaimResult, error) {
		record("reclaim")
		retry := uint64(250)
		return &ResourceReclaimResult{ReleasedVRAMMiB: 256, RetryAfterMS: &retry}, nil
	})
	p.HandleResourceResume(func(_ context.Context, _ *Context, params *ResourceResumeParams) {
		if params.Seq == 4 {
			record("resume:stale4")
			return
		}
		record("resume:fresh6")
		close(resume6Done)
	})

	caps := p.DeclaredCapabilities()
	if !slices.Contains(caps, "resource_pause") || !slices.Contains(caps, "resource_reclaim") {
		t.Fatalf("missing resource capabilities: %v", caps)
	}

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

	// Send pause(seq=5)
	pauseReq, _ := NewRPCRequest(10, MethodPluginResourcePause, ResourcePauseParams{
		Seq:           5,
		LeaseIDs:      []string{"l1"},
		Reason:        "preempt",
		PreemptedBy:   "other",
		TargetVRAMMiB: 2048,
		DeadlineMS:    5000,
	})
	_ = WriteJSONRPC(hostConn, pauseReq)
	<-pauseEntered

	// While pause is blocked, queue reclaim, stale resume(seq=4), and fresh resume(seq=6)
	reclaimReq, _ := NewRPCRequest(11, MethodPluginResourceReclaim, ResourceReclaimParams{
		GPUIndex:      0,
		Reason:        "pressure",
		RequestedBy:   "other",
		TargetVRAMMiB: 256,
		DeadlineMS:    5000,
	})
	_ = WriteJSONRPC(hostConn, reclaimReq)

	staleResume, _ := NewRPCNotification(MethodPluginResourceResume, ResourceResumeParams{
		Seq:      4,
		LeaseIDs: []string{"l1"},
		Reason:   "stale",
	})
	_ = WriteJSONRPC(hostConn, staleResume)

	freshResume, _ := NewRPCNotification(MethodPluginResourceResume, ResourceResumeParams{
		Seq:      6,
		LeaseIDs: []string{"l1"},
		Reason:   "ready",
	})
	_ = WriteJSONRPC(hostConn, freshResume)

	// Heartbeat must STILL respond immediately while resource control goroutine is blocked in pause!
	hbReq, _ := NewRPCRequest(12, MethodPluginHeartbeat, map[string]any{})
	_ = WriteJSONRPC(hostConn, hbReq)
	hbResp := readRPC(t, hostConn)
	if hbResp.Response == nil || hbResp.Response.ID.Num != 12 {
		t.Fatalf("expected immediate heartbeat 12, got %+v", hbResp)
	}

	// Unblock pause and read pause + reclaim responses.
	close(releasePause)
	gotPause := false
	gotReclaim := false
	for !gotPause || !gotReclaim {
		m := readRPC(t, hostConn)
		if m.Response != nil && m.Response.ID.Num == 10 {
			var pr ResourcePauseResult
			if err := json.Unmarshal(m.Response.Result, &pr); err != nil {
				t.Fatal(err)
			}
			if !pr.Paused || pr.RetainedVRAMMiB != 256 {
				t.Fatalf("unexpected pause result: %+v", pr)
			}
			gotPause = true
		} else if m.Response != nil && m.Response.ID.Num == 11 {
			var rr ResourceReclaimResult
			if err := json.Unmarshal(m.Response.Result, &rr); err != nil {
				t.Fatal(err)
			}
			if rr.ReleasedVRAMMiB != 256 || rr.RetryAfterMS == nil || *rr.RetryAfterMS != 250 {
				t.Fatalf("unexpected reclaim result: %+v", rr)
			}
			gotReclaim = true
		}
	}

	select {
	case <-resume6Done:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for resume(seq=6)")
	}

	mu.Lock()
	gotEvents := slices.Clone(events)
	mu.Unlock()
	wantEvents := []string{"pause:start", "pause:end", "reclaim", "resume:fresh6"}
	if !slices.Equal(gotEvents, wantEvents) {
		t.Fatalf("resource control events = %v, want %v", gotEvents, wantEvents)
	}

	shutReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
	_ = WriteJSONRPC(hostConn, shutReq)
	_ = readRPC(t, hostConn)
}

func TestShutdownDoesNotDeadlockAndEOFTearDown(t *testing.T) {
	t.Run("shutdown unblocks pending host call before HandleShutdown", func(t *testing.T) {
		p := New(WithID("shut-go"), WithAlias("shut"))

		workerExited := make(chan struct{})
		p.HandleMethod("blocked_worker", func(ctx context.Context, pctx *Context, _ json.RawMessage, _ *MessageAttachments) (any, error) {
			defer close(workerExited)
			// Use Background context so ONLY failPendingHostCalls can unblock this call!
			_, err := pctx.AcquireResource(context.Background(), ResourceAcquireParams{
				Demand:        ResourceDemand{VRAMMiB: 1024},
				WaitTimeoutMS: 60000,
			})
			return nil, err
		})
		p.HandleShutdown(func(_ context.Context, pctx *Context) error {
			if !pctx.IsShuttingDown() {
				return errors.New("expected IsShuttingDown() == true")
			}
			select {
			case <-workerExited:
				return nil
			case <-time.After(3 * time.Second):
				return errors.New("deadlock: worker blocked in AcquireResource during HandleShutdown")
			}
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

		req, _ := NewRPCRequest(1, "blocked_worker", map[string]any{})
		_ = WriteJSONRPC(hostConn, req)

		// Wait until host receives the outbound host.resource_acquire (and intentionally never reply).
		acqMsg := readRPC(t, hostConn)
		if acqMsg.Request == nil || acqMsg.Request.Method != MethodHostResourceAcquire {
			t.Fatalf("expected host.resource_acquire, got %+v", acqMsg)
		}

		// Now send plugin.shutdown.
		shutReq, _ := NewRPCRequest(2, MethodPluginShutdown, map[string]any{})
		_ = WriteJSONRPC(hostConn, shutReq)

		for {
			m := readRPC(t, hostConn)
			if m.Response != nil && m.Response.ID.Num == 2 {
				if m.Response.Error != nil {
					t.Fatalf("shutdown failed: %+v", m.Response.Error)
				}
				break
			}
		}
	})

	t.Run("transport EOF invokes HandleShutdown once", func(t *testing.T) {
		p := New(WithID("eof-go"), WithAlias("eof"))
		var shutdownCalls atomic.Int32
		p.HandleShutdown(func(_ context.Context, _ *Context) error {
			shutdownCalls.Add(1)
			return nil
		})

		hostConn, pluginConn := net.Pipe()
		done := make(chan error, 1)
		go func() {
			done <- p.RunOverConn(pluginConn)
			_ = pluginConn.Close()
		}()

		// Abruptly close host end without sending plugin.shutdown.
		_ = hostConn.Close()
		select {
		case err := <-done:
			if err != nil {
				t.Fatalf("unexpected RunOverConn error on clean EOF: %v", err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for RunOverConn to exit on EOF")
		}
		if got := shutdownCalls.Load(); got != 1 {
			t.Fatalf("expected HandleShutdown called once on EOF, got %d", got)
		}
	})
}

func TestUnprojectReactiveAndConfigPanelEndToEnd(t *testing.T) {
	p := New(WithID("react-go"), WithAlias("react"))

	p.HandleLayoutUnproject("grid", func(_ context.Context, _ *Context, params *LayoutUnprojectParams) (*LayoutUnprojectResult, error) {
		lo := 7200.0
		bins := [2]*float64{&lo, nil}
		ax := UnprojectDimensionAxis{
			FacetKey:  "std.media_length_bucket",
			AxisLabel: "Duration",
			Kind:      "media_length",
			Rank:      int64(params.Session),
			RankCount: 4,
			InBounds:  true,
			BinBounds: &bins,
		}
		return &LayoutUnprojectResult{
			FrameID:       params.FrameID,
			CoordRevision: params.CoordRevision,
			LayoutID:      params.LayoutID,
			Dimensions: &UnprojectDimensionsResult{
				Axes:           [3]UnprojectDimensionAxis{ax, ax, ax},
				CellCenterCube: params.PositionCube,
				CellRanks:      [3]int64{1, 2, 3},
			},
			Embedding: &UnprojectEmbeddingResult{
				ModelID:            "clip",
				Dim:                4,
				ProjectionMode:     "pca",
				NullspacePriorUsed: params.NullspacePrior,
				AxisDescriptions:   [3]string{"x", "y", "z"},
				AxisPoles:          []UnprojectAxisPole{{Axis: 0, Negative: "a", Positive: "b", CoordNorm: 0.2}},
			},
			InBounds: true,
		}, nil
	})

	p.HandleReactiveSessionOpen(func(_ context.Context, pctx *Context, params *ReactiveSessionOpenParams) (*ReactivePanelState, error) {
		armed := pctx.HostSupports("reactive")
		return &ReactivePanelState{
			DwellArmed: &armed,
			Stats:      []StatLine{{Label: "Session", Value: params.SessionID}},
		}, nil
	})
	p.HandleReactiveControls(func(_ context.Context, _ *Context, params *ReactiveControlsParams) (*ReactivePanelState, error) {
		return &ReactivePanelState{ClearDrafts: params.Activated != nil && *params.Activated == "clear"}, nil
	})
	p.HandleReactiveViewportEvent(func(ctx context.Context, pctx *Context, params *ReactiveViewportEventParams) (*ReactiveViewportEventAck, error) {
		unp, err := pctx.Unproject(ctx, HostUnprojectParams{
			SessionID:     params.SessionID,
			CoordRevision: params.CoordRevision,
			PositionCube:  params.TargetCube,
		})
		if err != nil {
			return nil, err
		}
		ens, err := pctx.EnsureLocalSource(ctx, EnsureLocalSourceParams{
			SessionID: params.SessionID,
			Path:      "/tmp/generated",
			Watch:     true,
		})
		if err != nil {
			return nil, err
		}
		ups, err := pctx.UpsertSessionPoints(ctx, SessionPointsUpsertParams{
			SessionID: params.SessionID,
			Points: []ReactivePointUpsert{{
				LocalID:   "pt-1",
				Status:    "ready",
				OutputDir: &ens.CanonicalPath,
			}},
		})
		if err != nil {
			return nil, err
		}
		rem, err := pctx.RemoveSessionPoints(ctx, SessionPointsRemoveParams{
			SessionID: params.SessionID,
			LocalIDs:  []string{"old-pt"},
		})
		if err != nil {
			return nil, err
		}
		if err := pctx.UpdateReactivePanel(ReactivePanelUpdateParams{
			SessionID: params.SessionID,
			ReactivePanelState: ReactivePanelState{
				Stats: []StatLine{
					{Label: "Frame", Value: unp.FrameID},
					{Label: "Accepted", Value: ups.Accepted[0].PointKey},
					{Label: "Removed", Value: rem.Removed[0]},
				},
			},
		}); err != nil {
			return nil, err
		}
		jid := "job-8"
		return &ReactiveViewportEventAck{Accepted: true, JobID: &jid}, nil
	})
	var taskAction atomic.Value
	p.HandleReactiveTaskControl(func(_ context.Context, _ *Context, params *ReactiveTaskControlParams) error {
		taskAction.Store(params.Action)
		return nil
	})
	closedCh := make(chan string, 1)
	p.HandleReactiveSessionClose(func(_ context.Context, _ *Context, params *ReactiveSessionCloseParams) {
		closedCh <- params.SessionID
	})
	p.HandleConfigPanel(func(_ context.Context, _ *Context, params *ConfigPanelParams) (any, error) {
		if params.Settings["hide"] == true {
			return nil, nil
		}
		return map[string]any{"title": "Settings", "sections": []any{}}, nil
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

	// 1. Hello advertises capabilities & stores host_capabilities
	helloReq, _ := NewRPCRequest(1, MethodPluginHello, PluginHelloParams{
		ProtocolVersion:  1,
		HostVersion:      "0.5.0",
		PluginID:         "react-go",
		Alias:            "react",
		DataDir:          "/tmp/react",
		HostCapabilities: []string{"reactive", "unproject", "resource_scheduler"},
	})
	_ = WriteJSONRPC(hostConn, helloReq)
	helloMsg := readRPC(t, hostConn)
	var helloRes PluginHelloResult
	if err := json.Unmarshal(helloMsg.Response.Result, &helloRes); err != nil {
		t.Fatal(err)
	}
	for _, wantCap := range []string{"layout_unproject", "reactive", "config_panel"} {
		if !slices.Contains(helloRes.Capabilities, wantCap) {
			t.Fatalf("missing capability %q in %v", wantCap, helloRes.Capabilities)
		}
	}

	// 2. layout.unproject
	unpReq, _ := NewRPCRequest(2, MethodLayoutUnproject, LayoutUnprojectParams{
		Session:        3,
		LayoutID:       "grid",
		FrameID:        "f-99",
		CoordRevision:  7,
		PositionCube:   [3]float32{0.2, 0.3, 0.4},
		K:              8,
		NeighborMetric: "cube3d",
		NullspacePrior: "local_knn",
	})
	_ = WriteJSONRPC(hostConn, unpReq)
	unpMsg := readRPC(t, hostConn)
	var unpRes LayoutUnprojectResult
	if err := json.Unmarshal(unpMsg.Response.Result, &unpRes); err != nil {
		t.Fatal(err)
	}
	if unpRes.FrameID != "f-99" || unpRes.Dimensions == nil || unpRes.Dimensions.Axes[0].Rank != 3 || unpRes.Dimensions.Axes[0].BinBounds[1] != nil {
		t.Fatalf("unexpected layout.unproject result: %+v", unpRes)
	}

	// 3. reactive.session_open & reactive.controls
	openReq, _ := NewRPCRequest(3, MethodReactiveSessionOpen, ReactiveSessionOpenParams{
		ReactiveID:    "live",
		SessionID:     "s-1",
		LayoutID:      "grid",
		CoordRevision: 7,
	})
	_ = WriteJSONRPC(hostConn, openReq)
	openMsg := readRPC(t, hostConn)
	var openRes ReactivePanelState
	if err := json.Unmarshal(openMsg.Response.Result, &openRes); err != nil {
		t.Fatal(err)
	}
	if openRes.DwellArmed == nil || !*openRes.DwellArmed {
		t.Fatalf("expected DwellArmed=true from host_capabilities, got %+v", openRes)
	}

	act := "clear"
	ctrlReq, _ := NewRPCRequest(4, MethodReactiveControls, ReactiveControlsParams{
		ReactiveID: "live",
		SessionID:  "s-1",
		LayoutID:   "grid",
		Activated:  &act,
	})
	_ = WriteJSONRPC(hostConn, ctrlReq)
	ctrlMsg := readRPC(t, hostConn)
	var ctrlRes ReactivePanelState
	if err := json.Unmarshal(ctrlMsg.Response.Result, &ctrlRes); err != nil {
		t.Fatal(err)
	}
	if !ctrlRes.ClearDrafts {
		t.Fatalf("expected ClearDrafts=true, got %+v", ctrlRes)
	}

	// 4. reactive.viewport_event -> exercises Unproject, EnsureLocalSource, UpsertSessionPoints, RemoveSessionPoints, UpdateReactivePanel
	vpReq, _ := NewRPCRequest(5, MethodReactiveViewportEvent, ReactiveViewportEventParams{
		SessionID:     "s-1",
		StreamEpoch:   1,
		CoordRevision: 7,
		LayoutID:      "grid",
		Trigger:       "dwell",
		PositionCube:  [3]float32{0, 0, 0},
		Forward:       [3]float32{0, 0, -1},
		TargetCube:    [3]float32{0.1, 0.2, 0.3},
		Active:        true,
		DwellMS:       500,
	})
	_ = WriteJSONRPC(hostConn, vpReq)

	var sawPanelNote bool
	var vpResp *RPCResponse
	for vpResp == nil || !sawPanelNote {
		m := readRPC(t, hostConn)
		if m.Response != nil && m.Response.ID.Num == 5 {
			vpResp = m.Response
			continue
		}
		if m.Notification != nil && m.Notification.Method == MethodHostReactivePanelUpdate {
			var pu ReactivePanelUpdateParams
			if err := json.Unmarshal(m.Notification.Params, &pu); err != nil {
				t.Fatal(err)
			}
			if pu.SessionID != "s-1" || len(pu.Stats) != 3 || pu.Stats[0].Value != "host-frame-1" {
				t.Fatalf("unexpected reactive panel update: %+v", pu)
			}
			sawPanelNote = true
			continue
		}
		if m.Request == nil {
			continue
		}
		switch m.Request.Method {
		case MethodHostUnproject:
			resp, _ := NewRPCResponseOK(m.Request.ID, LayoutUnprojectResult{
				FrameID:       "host-frame-1",
				CoordRevision: 7,
				LayoutID:      "grid",
				InBounds:      true,
			})
			_ = WriteJSONRPC(hostConn, resp)
		case MethodHostEnsureLocalSource:
			resp, _ := NewRPCResponseOK(m.Request.ID, EnsureLocalSourceResult{
				EntryID:       "entry-1",
				CanonicalPath: "/tmp/generated",
				Added:         true,
				Watching:      true,
			})
			_ = WriteJSONRPC(hostConn, resp)
		case MethodHostSessionPointsUpsert:
			resp, _ := NewRPCResponseOK(m.Request.ID, SessionPointsUpsertResult{
				Accepted: []UpsertedPointReceipt{{
					LocalID:  "pt-1",
					PointKey: "file:/tmp/generated/a.png",
					ImageID:  101,
					Status:   "ready",
					MediaRev: 1,
				}},
			})
			_ = WriteJSONRPC(hostConn, resp)
		case MethodHostSessionPointsRemove:
			resp, _ := NewRPCResponseOK(m.Request.ID, SessionPointsRemoveResult{
				Removed: []string{"old-pt"},
			})
			_ = WriteJSONRPC(hostConn, resp)
		default:
			t.Fatalf("unexpected host request %s", m.Request.Method)
		}
	}
	var ack ReactiveViewportEventAck
	if err := json.Unmarshal(vpResp.Result, &ack); err != nil {
		t.Fatal(err)
	}
	if !ack.Accepted || ack.JobID == nil || *ack.JobID != "job-8" {
		t.Fatalf("unexpected viewport ack: %+v", ack)
	}

	// 5. reactive.task_control & reactive.session_close notification
	tcReq, _ := NewRPCRequest(6, MethodReactiveTaskControl, ReactiveTaskControlParams{
		SessionID: "s-1",
		TaskID:    "job-8",
		Action:    "cancel",
	})
	_ = WriteJSONRPC(hostConn, tcReq)
	tcResp := readRPC(t, hostConn)
	if tcResp.Response.Error != nil || taskAction.Load() != "cancel" {
		t.Fatalf("unexpected task_control result: %+v, action=%v", tcResp.Response, taskAction.Load())
	}

	closeNote, _ := NewRPCNotification(MethodReactiveSessionClose, ReactiveSessionCloseParams{SessionID: "s-1"})
	_ = WriteJSONRPC(hostConn, closeNote)
	select {
	case sid := <-closedCh:
		if sid != "s-1" {
			t.Fatalf("expected closed session s-1, got %q", sid)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for reactive.session_close")
	}

	// 6. plugin.config_panel (object and JSON null)
	cpReq1, _ := NewRPCRequest(7, MethodPluginConfigPanel, ConfigPanelParams{Settings: map[string]any{"hide": false}})
	_ = WriteJSONRPC(hostConn, cpReq1)
	cpResp1 := readRPC(t, hostConn)
	if !strings.Contains(string(cpResp1.Response.Result), `"Settings"`) {
		t.Fatalf("expected Settings config panel, got %s", cpResp1.Response.Result)
	}

	cpReq2, _ := NewRPCRequest(8, MethodPluginConfigPanel, ConfigPanelParams{Settings: map[string]any{"hide": true}})
	_ = WriteJSONRPC(hostConn, cpReq2)
	cpResp2 := readRPC(t, hostConn)
	if string(cpResp2.Response.Result) != "null" {
		t.Fatalf("expected JSON null config panel result, got %q", string(cpResp2.Response.Result))
	}

	shutReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
	_ = WriteJSONRPC(hostConn, shutReq)
	_ = readRPC(t, hostConn)
}

func TestLayoutUnprojectUnsupportedErrorCode(t *testing.T) {
	p := New(WithID("plain-go"), WithAlias("plain"))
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

	req, _ := NewRPCRequest(1, MethodLayoutUnproject, LayoutUnprojectParams{
		Session:  1,
		LayoutID: "none",
		FrameID:  "f1",
	})
	_ = WriteJSONRPC(hostConn, req)
	msg := readRPC(t, hostConn)
	if msg.Response == nil || msg.Response.Error == nil || msg.Response.Error.Code != CodeUnprojectUnsupported {
		t.Fatalf("expected CodeUnprojectUnsupported (-32011), got %+v", msg.Response)
	}

	shutReq, _ := NewRPCRequest(2, MethodPluginShutdown, map[string]any{})
	_ = WriteJSONRPC(hostConn, shutReq)
	_ = readRPC(t, hostConn)
}

func TestChannelPubSubEndToEnd(t *testing.T) {
	p := New(WithID("ch-go"), WithAlias("ch"))

	var mu sync.Mutex
	var gotVia []string
	allReceived := make(chan struct{})
	var closeOnce sync.Once

	p.HandleChannelEvent(func(_ context.Context, _ *Context, params *ChannelEventParams) {
		mu.Lock()
		if v, ok := params.Payload["via"].(string); ok {
			gotVia = append(gotVia, v)
		}
		if len(gotVia) >= 2 {
			closeOnce.Do(func() { close(allReceived) })
		}
		mu.Unlock()
	})

	p.HandleMethod("do_publish", func(ctx context.Context, pctx *Context, _ json.RawMessage, _ *MessageAttachments) (any, error) {
		res, err := pctx.PublishChannel(ctx, ChannelPublishParams{
			SessionID: "sess-ch",
			Channel:   "demo.meta.v1",
			Payload:   map[string]any{"k": "v"},
		})
		if err != nil {
			return nil, err
		}
		return map[string]int{"delivered": res.Delivered}, nil
	})

	if !slices.Contains(p.DeclaredCapabilities(), "channels") {
		t.Fatalf("expected channels capability in %v", p.DeclaredCapabilities())
	}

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

	// 1. Hello advertises "channels"
	helloReq, _ := NewRPCRequest(1, MethodPluginHello, PluginHelloParams{
		ProtocolVersion: 1,
		HostVersion:     "0.5.0",
		PluginID:        "ch-go",
		Alias:           "ch",
		DataDir:         "/tmp/ch",
	})
	_ = WriteJSONRPC(hostConn, helloReq)
	helloMsg := readRPC(t, hostConn)
	var helloRes PluginHelloResult
	if err := json.Unmarshal(helloMsg.Response.Result, &helloRes); err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(helloRes.Capabilities, "channels") {
		t.Fatalf("expected channels in hello capabilities: %v", helloRes.Capabilities)
	}

	// 2. Outbound host.channel_publish
	pubCall, _ := NewRPCRequest(2, "do_publish", map[string]any{})
	_ = WriteJSONRPC(hostConn, pubCall)
	hostReq := readRPC(t, hostConn)
	if hostReq.Request == nil || hostReq.Request.Method != MethodHostChannelPublish {
		t.Fatalf("expected host.channel_publish, got %+v", hostReq)
	}
	var pubParams ChannelPublishParams
	if err := json.Unmarshal(hostReq.Request.Params, &pubParams); err != nil {
		t.Fatal(err)
	}
	if pubParams.SessionID != "sess-ch" || pubParams.Channel != "demo.meta.v1" || pubParams.Payload["k"] != "v" {
		t.Fatalf("unexpected channel publish params: %+v", pubParams)
	}
	pubResp, _ := NewRPCResponseOK(hostReq.Request.ID, ChannelPublishResult{Delivered: 2})
	_ = WriteJSONRPC(hostConn, pubResp)
	doneResp := readRPC(t, hostConn)
	var summary map[string]int
	if err := json.Unmarshal(doneResp.Response.Result, &summary); err != nil {
		t.Fatal(err)
	}
	if summary["delivered"] != 2 {
		t.Fatalf("expected delivered=2, got %+v", summary)
	}

	// 3. Inbound plugin.channel_event via notification and request
	note, _ := NewRPCNotification(MethodPluginChannelEvent, ChannelEventParams{
		SessionID:         "sess-ch",
		Channel:           "demo.meta.v1",
		PublisherPluginID: "path:/plugins/other",
		Payload:           map[string]any{"via": "notification"},
	})
	_ = WriteJSONRPC(hostConn, note)

	evtReq, _ := NewRPCRequest(3, MethodPluginChannelEvent, ChannelEventParams{
		SessionID:         "sess-ch",
		Channel:           "demo.meta.v1",
		PublisherPluginID: "path:/plugins/other",
		Payload:           map[string]any{"via": "request"},
	})
	_ = WriteJSONRPC(hostConn, evtReq)
	evtResp := readRPC(t, hostConn)
	if evtResp.Response == nil || evtResp.Response.ID.Num != 3 || evtResp.Response.Error != nil {
		t.Fatalf("expected clean ack for channel_event request, got %+v", evtResp)
	}

	select {
	case <-allReceived:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for channel_event notifications")
	}
	mu.Lock()
	got := slices.Clone(gotVia)
	mu.Unlock()
	slices.Sort(got)
	if !slices.Equal(got, []string{"notification", "request"}) {
		t.Fatalf("expected notification+request events, got %v", got)
	}

	shutReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
	_ = WriteJSONRPC(hostConn, shutReq)
	_ = readRPC(t, hostConn)
}

func TestAcquireCreditUnblocksOnShutdownAndLeaseReleaseCancelsHungRenew(t *testing.T) {
	// 1. Shutdown while a source worker is blocked in acquireCredit (with context.Background())
	// must NOT deadlock HandleShutdown.
	t.Run("shutdown_unblocks_acquire_credit", func(t *testing.T) {
		p := New(WithID("credit-go"), WithAlias("credit"))
		workerStarted := make(chan struct{})
		workerDone := make(chan error, 1)

		p.HandleSource("s", "S", func(_ context.Context, pctx *Context, req *SourceIngestParams) (any, error) {
			close(workerStarted)
			// Use context.Background() deliberately to exercise rt.shuttingDown wakeup.
			err := pctx.SendSourceItems(context.Background(), SourceItemsBatchParams{
				IngestID: req.IngestID,
				Items:    []SourceItem{{ItemKey: "k1"}},
			})
			workerDone <- err
			return map[string]bool{"complete": true}, nil
		})
		p.HandleShutdown(func(_ context.Context, _ *Context) error {
			select {
			case <-workerDone:
				return nil
			case <-time.After(3 * time.Second):
				return errors.New("shutdown deadlocked waiting on blocked source worker")
			}
		})

		hostConn, pluginConn := net.Pipe()
		defer hostConn.Close()
		defer pluginConn.Close()

		done := make(chan error, 1)
		go func() {
			done <- p.RunOverConn(pluginConn)
		}()

		ingestReq, _ := NewRPCRequest(1, MethodSourceIngest, SourceIngestParams{
			IngestID:     42,
			CreditWindow: 0,
		})
		_ = WriteJSONRPC(hostConn, ingestReq)
		<-workerStarted
		time.Sleep(30 * time.Millisecond)

		shutReq, _ := NewRPCRequest(2, MethodPluginShutdown, map[string]any{})
		_ = WriteJSONRPC(hostConn, shutReq)

		deadline := time.After(3 * time.Second)
		for {
			msgCh := make(chan *RPCMessage, 1)
			go func() {
				msgCh <- readRPC(t, hostConn)
			}()
			select {
			case msg := <-msgCh:
				if msg.Response != nil && msg.Response.ID.Num == 2 {
					if msg.Response.Error != nil {
						t.Fatalf("shutdown returned error: %+v", msg.Response.Error)
					}
					goto finished
				}
			case <-deadline:
				t.Fatal("timed out waiting for shutdown response")
			}
		}
	finished:
		select {
		case err := <-done:
			if err != nil {
				t.Fatalf("RunOverConn error: %v", err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for RunOverConn exit")
		}
	})

	// 2. Lease Release cancels an in-flight hung renewal RPC promptly and CurrentExpiresInMS is race-free.
	t.Run("lease_release_cancels_hung_renew", func(t *testing.T) {
		p := New(WithID("lease-go"), WithAlias("lease"))
		releaseElapsed := make(chan time.Duration, 1)

		p.HandleMethod("run_lease", func(ctx context.Context, pctx *Context, _ json.RawMessage, _ *MessageAttachments) (any, error) {
			lease, err := pctx.AcquireResource(ctx, ResourceAcquireParams{
				Demand:   ResourceDemand{VRAMMiB: 1024},
				Priority: "active",
				TTLMS:    150,
			})
			if err != nil {
				return nil, err
			}
			_ = lease.ExpiresInMS
			_ = lease.CurrentExpiresInMS()
			time.Sleep(90 * time.Millisecond)
			_ = lease.ExpiresInMS
			_ = lease.CurrentExpiresInMS()

			start := time.Now()
			_ = lease.Release(ctx)
			releaseElapsed <- time.Since(start)
			return map[string]bool{"ok": true}, nil
		})

		hostConn, pluginConn := net.Pipe()
		defer hostConn.Close()
		defer pluginConn.Close()

		done := make(chan error, 1)
		go func() {
			done <- p.RunOverConn(pluginConn)
		}()

		callReq, _ := NewRPCRequest(1, "run_lease", map[string]any{})
		_ = WriteJSONRPC(hostConn, callReq)

		acq := readRPC(t, hostConn)
		if acq.Request == nil || acq.Request.Method != MethodHostResourceAcquire {
			t.Fatalf("expected acquire, got %+v", acq)
		}
		lid := "lease-hung-renew"
		exp := uint64(150)
		acqResp, _ := NewRPCResponseOK(acq.Request.ID, ResourceAcquireResult{
			Status:      "granted",
			LeaseID:     &lid,
			ExpiresInMS: &exp,
		})
		_ = WriteJSONRPC(hostConn, acqResp)

		renewReq := readRPC(t, hostConn)
		if renewReq.Request == nil || renewReq.Request.Method != MethodHostResourceRenew {
			t.Fatalf("expected renew, got %+v", renewReq)
		}

		sawRelease := false
		for !sawRelease {
			msg := readRPC(t, hostConn)
			if msg.Request != nil && msg.Request.Method == MethodHostResourceRelease {
				sawRelease = true
				relResp, _ := NewRPCResponseOK(msg.Request.ID, ResourceReleaseResult{Released: true})
				_ = WriteJSONRPC(hostConn, relResp)
			}
		}
		doneResp := readRPC(t, hostConn)
		if doneResp.Response == nil || doneResp.Response.ID.Num != 1 {
			t.Fatalf("expected run_lease response, got %+v", doneResp)
		}
		if elapsed := <-releaseElapsed; elapsed > 2*time.Second {
			t.Fatalf("lease.Release stalled on hung renewal: %v", elapsed)
		}

		shutReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
		_ = WriteJSONRPC(hostConn, shutReq)
		_ = readRPC(t, hostConn)
		<-done
	})

	// 3. Queued plugin.resource_reclaim cancelled via $/cancelRequest returns CodeCancelled (-32800).
	t.Run("queued_resource_control_cancel_returns_code_cancelled", func(t *testing.T) {
		p := New(WithID("qcancel-go"), WithAlias("qc"))
		pauseEntered := make(chan struct{})
		releasePause := make(chan struct{})
		var reclaimCalled atomic.Bool

		p.HandleResourcePause(func(_ context.Context, _ *Context, _ *ResourcePauseParams) (*ResourcePauseResult, error) {
			close(pauseEntered)
			<-releasePause
			return &ResourcePauseResult{Paused: true}, nil
		})
		p.HandleResourceReclaim(func(_ context.Context, _ *Context, _ *ResourceReclaimParams) (*ResourceReclaimResult, error) {
			reclaimCalled.Store(true)
			return &ResourceReclaimResult{ReleasedVRAMMiB: 1024}, nil
		})

		hostConn, pluginConn := net.Pipe()
		defer hostConn.Close()
		defer pluginConn.Close()

		done := make(chan error, 1)
		go func() {
			done <- p.RunOverConn(pluginConn)
		}()

		pauseReq, _ := NewRPCRequest(1, MethodPluginResourcePause, ResourcePauseParams{Seq: 1})
		_ = WriteJSONRPC(hostConn, pauseReq)
		<-pauseEntered

		reclaimReq, _ := NewRPCRequest(2, MethodPluginResourceReclaim, ResourceReclaimParams{GPUIndex: 0, TargetVRAMMiB: 1024})
		_ = WriteJSONRPC(hostConn, reclaimReq)
		cancelNote, _ := NewRPCNotification(MethodCancelRequest, CancelParams{RequestID: NumberID(2)})
		_ = WriteJSONRPC(hostConn, cancelNote)
		time.Sleep(30 * time.Millisecond)
		close(releasePause)

		r1 := readRPC(t, hostConn)
		r2 := readRPC(t, hostConn)
		resps := map[uint64]*RPCResponse{
			r1.Response.ID.Num: r1.Response,
			r2.Response.ID.Num: r2.Response,
		}
		if resps[1] == nil || resps[1].Error != nil {
			t.Fatalf("expected clean pause response, got %+v", resps[1])
		}
		if resps[2] == nil || resps[2].Error == nil || resps[2].Error.Code != CodeCancelled {
			t.Fatalf("expected CodeCancelled (-32800) for queued cancelled reclaim, got %+v", resps[2])
		}
		if reclaimCalled.Load() {
			t.Fatal("cancelled queued reclaim handler should not have executed")
		}

		shutReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
		_ = WriteJSONRPC(hostConn, shutReq)
		_ = readRPC(t, hostConn)
		<-done
	})

	// 4. HostUnprojectParams explicit K=0 is preserved on the wire, and active renewal writes race-free.
	t.Run("unproject_k_zero_and_race_free_answered_renew", func(t *testing.T) {
		p := New(WithID("kzero-go"), WithAlias("kz"))
		var gotExp atomic.Uint64
		p.HandleMethod("check_both", func(ctx context.Context, pctx *Context, _ json.RawMessage, _ *MessageAttachments) (any, error) {
			zero := uint32(0)
			if _, err := pctx.Unproject(ctx, HostUnprojectParams{
				SessionID:    "s1",
				PositionCube: [3]float32{0, 0, 0},
				K:            &zero,
			}); err != nil {
				return nil, err
			}
			lease, err := pctx.AcquireResource(ctx, ResourceAcquireParams{
				Demand:   ResourceDemand{VRAMMiB: 512},
				Priority: "active",
				TTLMS:    150,
			})
			if err != nil {
				return nil, err
			}
			defer func() { _ = lease.Release(ctx) }()
			deadline := time.Now().Add(2 * time.Second)
			for time.Now().Before(deadline) {
				_ = lease.ExpiresInMS
				if cur := lease.CurrentExpiresInMS(); cur == 777 {
					gotExp.Store(cur)
					break
				}
				time.Sleep(10 * time.Millisecond)
			}
			return map[string]bool{"ok": true}, nil
		})

		hostConn, pluginConn := net.Pipe()
		defer hostConn.Close()
		defer pluginConn.Close()

		done := make(chan error, 1)
		go func() {
			done <- p.RunOverConn(pluginConn)
		}()

		callReq, _ := NewRPCRequest(1, "check_both", map[string]any{})
		_ = WriteJSONRPC(hostConn, callReq)

		unpReq := readRPC(t, hostConn)
		var unpMap map[string]any
		if err := json.Unmarshal(unpReq.Request.Params, &unpMap); err != nil {
			t.Fatal(err)
		}
		if kVal, ok := unpMap["k"].(float64); !ok || kVal != 0 {
			t.Fatalf("expected explicit k=0 on wire, got %#v (%s)", unpMap["k"], unpReq.Request.Params)
		}
		unpResp, _ := NewRPCResponseOK(unpReq.Request.ID, LayoutUnprojectResult{FrameID: "f", LayoutID: "l"})
		_ = WriteJSONRPC(hostConn, unpResp)

		acq := readRPC(t, hostConn)
		lid := "lease-answered-renew"
		exp := uint64(150)
		acqResp, _ := NewRPCResponseOK(acq.Request.ID, ResourceAcquireResult{
			Status:      "granted",
			LeaseID:     &lid,
			ExpiresInMS: &exp,
		})
		_ = WriteJSONRPC(hostConn, acqResp)

		for {
			msg := readRPC(t, hostConn)
			if msg.Request != nil && msg.Request.Method == MethodHostResourceRenew {
				rr, _ := NewRPCResponseOK(msg.Request.ID, ResourceRenewResult{OK: true, ExpiresInMS: 777, State: "active"})
				_ = WriteJSONRPC(hostConn, rr)
			} else if msg.Request != nil && msg.Request.Method == MethodHostResourceRelease {
				rel, _ := NewRPCResponseOK(msg.Request.ID, ResourceReleaseResult{Released: true})
				_ = WriteJSONRPC(hostConn, rel)
			} else if msg.Response != nil && msg.Response.ID.Num == 1 {
				break
			}
		}
		if gotExp.Load() != 777 {
			t.Fatalf("expected CurrentExpiresInMS to observe renewed TTL 777, got %d", gotExp.Load())
		}

		shutReq, _ := NewRPCRequest(99, MethodPluginShutdown, map[string]any{})
		_ = WriteJSONRPC(hostConn, shutReq)
		_ = readRPC(t, hostConn)
		<-done
	})
}
