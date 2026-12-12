"""Verifies the Python SDK against the shared golden wire fixtures."""

from __future__ import annotations

import io
import json
from pathlib import Path

from spatial_plugin import (
    BinaryAttachmentHeader,
    ChannelEventParams,
    ChannelPublishParams,
    ChannelPublishResult,
    FrameKind,
    LayoutUnprojectParams,
    LayoutUnprojectResult,
    ReactiveViewportEventParams,
    ResourceAcquireParams,
    ResourceAcquireResult,
    ResourcePauseParams,
    ResourceReclaimParams,
    ResourceReclaimResult,
    read_frame,
    write_binary_attachment,
    write_json_rpc,
)

GOLDEN_PATH = (
    Path(__file__).resolve().parents[2] / "conformance" / "fixtures" / "golden_frames.json"
)


def test_python_sdk_matches_golden_frames_byte_for_byte() -> None:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert data["protocol_version"] == 1
    assert len(data["frames"]) >= 24

    for entry in data["frames"]:
        wire = bytes.fromhex(entry["wire_hex"])
        frame = read_frame(io.BytesIO(wire))
        assert frame is not None
        assert int(frame.kind) == entry["kind"]

        out = io.BytesIO()
        if frame.kind == FrameKind.JSON_RPC:
            msg = frame.decode_json_rpc()
            assert msg.to_dict() == entry["message"]
            write_json_rpc(out, msg)
        else:
            header, raw = frame.decode_attachment()
            assert header == BinaryAttachmentHeader(
                msg_id=entry["msg_id"],
                attachment_id=entry["attachment_id"],
            )
            assert raw == bytes.fromhex(entry["payload_hex"])
            write_binary_attachment(out, header.msg_id, header.attachment_id, raw)

        assert out.getvalue() == wire, f"wire mismatch on golden fixture {entry['name']}"


def test_python_sdk_typed_decode_of_additive_golden_frames() -> None:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    by_name = {entry["name"]: entry["message"] for entry in data["frames"] if "message" in entry}

    typed_cases = [
        ("host_resource_acquire_request", "params", ResourceAcquireParams),
        ("host_resource_acquire_response", "result", ResourceAcquireResult),
        ("plugin_resource_pause_request", "params", ResourcePauseParams),
        ("plugin_resource_reclaim_request", "params", ResourceReclaimParams),
        ("plugin_resource_reclaim_response", "result", ResourceReclaimResult),
        ("layout_unproject_request", "params", LayoutUnprojectParams),
        ("layout_unproject_response", "result", LayoutUnprojectResult),
        ("reactive_viewport_event_request", "params", ReactiveViewportEventParams),
        ("host_channel_publish_request", "params", ChannelPublishParams),
        ("host_channel_publish_response", "result", ChannelPublishResult),
        ("plugin_channel_event_notification", "params", ChannelEventParams),
    ]
    for name, field, cls in typed_cases:
        raw = by_name[name][field]
        decoded = cls.from_dict(raw)
        assert decoded.to_dict() == raw, f"typed round-trip mismatch for {name}"
