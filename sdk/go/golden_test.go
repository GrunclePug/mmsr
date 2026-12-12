package spatialplugin

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

type goldenFile struct {
	ProtocolVersion uint32        `json:"protocol_version"`
	Frames          []goldenEntry `json:"frames"`
}

type goldenEntry struct {
	Name         string          `json:"name"`
	Kind         uint8           `json:"kind"`
	Message      json.RawMessage `json:"message,omitempty"`
	MsgID        uint64          `json:"msg_id,omitempty"`
	AttachmentID uint32          `json:"attachment_id,omitempty"`
	PayloadHex   string          `json:"payload_hex,omitempty"`
	WireHex      string          `json:"wire_hex"`
}

func TestGoSDKMatchesGoldenFrames(t *testing.T) {
	goldenPath := filepath.Join("..", "conformance", "fixtures", "golden_frames.json")
	rawFile, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("failed to read golden fixtures: %v", err)
	}
	var golden goldenFile
	if err := json.Unmarshal(rawFile, &golden); err != nil {
		t.Fatalf("failed to parse golden fixtures: %v", err)
	}
	if golden.ProtocolVersion != ProtocolVersion {
		t.Fatalf("protocol_version mismatch: got %d, want %d", golden.ProtocolVersion, ProtocolVersion)
	}

	for _, entry := range golden.Frames {
		wire, err := hex.DecodeString(entry.WireHex)
		if err != nil {
			t.Fatalf("%s: invalid wire_hex: %v", entry.Name, err)
		}
		frame, err := ReadFrame(bytes.NewReader(wire), nil)
		if err != nil {
			t.Fatalf("%s: ReadFrame failed: %v", entry.Name, err)
		}
		if uint8(frame.Kind) != entry.Kind {
			t.Fatalf("%s: kind mismatch: got %d, want %d", entry.Name, frame.Kind, entry.Kind)
		}

		if frame.Kind == FrameKindJSONRPC {
			msg, err := frame.DecodeJSONRPC()
			if err != nil {
				t.Fatalf("%s: DecodeJSONRPC failed: %v", entry.Name, err)
			}
			var reencoded bytes.Buffer
			switch {
			case msg.Request != nil:
				err = WriteJSONRPC(&reencoded, msg.Request)
			case msg.Response != nil:
				err = WriteJSONRPC(&reencoded, msg.Response)
			case msg.Notification != nil:
				err = WriteJSONRPC(&reencoded, msg.Notification)
			default:
				t.Fatalf("%s: empty decoded RPCMessage", entry.Name)
			}
			if err != nil {
				t.Fatalf("%s: WriteJSONRPC failed: %v", entry.Name, err)
			}
			rtFrame, err := ReadFrame(bytes.NewReader(reencoded.Bytes()), nil)
			if err != nil {
				t.Fatalf("%s: re-read failed: %v", entry.Name, err)
			}
			var wantObj, gotObj any
			if err := json.Unmarshal(entry.Message, &wantObj); err != nil {
				t.Fatalf("%s: unmarshal want: %v", entry.Name, err)
			}
			if err := json.Unmarshal(rtFrame.Payload, &gotObj); err != nil {
				t.Fatalf("%s: unmarshal got: %v", entry.Name, err)
			}
			if !reflect.DeepEqual(wantObj, gotObj) {
				t.Fatalf("%s: JSON round-trip mismatch\nwant: %s\ngot:  %s", entry.Name, entry.Message, rtFrame.Payload)
			}
		} else {
			hdr, payload, err := frame.DecodeAttachment()
			if err != nil {
				t.Fatalf("%s: DecodeAttachment failed: %v", entry.Name, err)
			}
			wantPayload, err := hex.DecodeString(entry.PayloadHex)
			if err != nil {
				t.Fatalf("%s: invalid payload_hex: %v", entry.Name, err)
			}
			if hdr.MsgID != entry.MsgID || hdr.AttachmentID != entry.AttachmentID || !bytes.Equal(payload, wantPayload) {
				t.Fatalf("%s: attachment mismatch", entry.Name)
			}
			var reencoded bytes.Buffer
			if err := WriteBinaryAttachment(&reencoded, hdr.MsgID, hdr.AttachmentID, payload); err != nil {
				t.Fatalf("%s: WriteBinaryAttachment failed: %v", entry.Name, err)
			}
			if !bytes.Equal(reencoded.Bytes(), wire) {
				t.Fatalf("%s: binary attachment wire bytes mismatch", entry.Name)
			}
		}
	}
}

func TestGoSDKTypedDecodeOfAdditiveGoldenFrames(t *testing.T) {
	goldenPath := filepath.Join("..", "conformance", "fixtures", "golden_frames.json")
	rawFile, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("failed to read golden fixtures: %v", err)
	}
	var golden goldenFile
	if err := json.Unmarshal(rawFile, &golden); err != nil {
		t.Fatalf("failed to parse golden fixtures: %v", err)
	}
	if len(golden.Frames) < 24 {
		t.Fatalf("expected at least 24 golden frames, got %d", len(golden.Frames))
	}

	byName := make(map[string]json.RawMessage, len(golden.Frames))
	for _, entry := range golden.Frames {
		byName[entry.Name] = entry.Message
	}

	checkTyped := func(name, field string, target any) {
		t.Helper()
		rawMsg, ok := byName[name]
		if !ok {
			t.Fatalf("missing golden frame %q", name)
		}
		var env map[string]json.RawMessage
		if err := json.Unmarshal(rawMsg, &env); err != nil {
			t.Fatalf("%s: unmarshal envelope: %v", name, err)
		}
		rawField, ok := env[field]
		if !ok {
			t.Fatalf("%s: missing field %q", name, field)
		}
		if err := json.Unmarshal(rawField, target); err != nil {
			t.Fatalf("%s: unmarshal typed %T: %v", name, target, err)
		}
		reencoded, err := json.Marshal(target)
		if err != nil {
			t.Fatalf("%s: marshal typed %T: %v", name, target, err)
		}
		var wantObj, gotObj any
		if err := json.Unmarshal(rawField, &wantObj); err != nil {
			t.Fatalf("%s: unmarshal want: %v", name, err)
		}
		if err := json.Unmarshal(reencoded, &gotObj); err != nil {
			t.Fatalf("%s: unmarshal got: %v", name, err)
		}
		if !reflect.DeepEqual(wantObj, gotObj) {
			t.Fatalf("%s: typed round-trip mismatch\nwant: %s\ngot:  %s", name, rawField, reencoded)
		}
	}

	checkTyped("host_resource_acquire_request", "params", &ResourceAcquireParams{})
	checkTyped("host_resource_acquire_response", "result", &ResourceAcquireResult{})
	checkTyped("plugin_resource_pause_request", "params", &ResourcePauseParams{})
	checkTyped("plugin_resource_reclaim_request", "params", &ResourceReclaimParams{})
	checkTyped("plugin_resource_reclaim_response", "result", &ResourceReclaimResult{})
	checkTyped("layout_unproject_request", "params", &LayoutUnprojectParams{})
	checkTyped("layout_unproject_response", "result", &LayoutUnprojectResult{})
	checkTyped("reactive_viewport_event_request", "params", &ReactiveViewportEventParams{})
	checkTyped("host_channel_publish_request", "params", &ChannelPublishParams{})
	checkTyped("host_channel_publish_response", "result", &ChannelPublishResult{})
	checkTyped("plugin_channel_event_notification", "params", &ChannelEventParams{})
}
