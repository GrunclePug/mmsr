"""Deterministic generator for conformance JPEG and golden wire-framing fixtures."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

FIXTURES_DIR = Path(__file__).resolve().parent


def build_minimal_jpeg(exif_model: str | None = None) -> bytes:
    """Builds a minimal valid baseline JPEG, optionally containing an APP1 EXIF Model tag."""
    # SOI
    parts: list[bytes] = [b"\xff\xd8"]

    if exif_model is not None:
        # Build little-endian TIFF structure with a single IFD0 entry: tag 0x0110 (Model).
        model_bytes = exif_model.encode("ascii") + b"\x00"
        # TIFF header (8 bytes): "II", magic 42, IFD0 offset = 8
        tiff_header = struct.pack("<2sHI", b"II", 42, 8)
        # IFD0: entry count (2) + 1 entry (12) + next IFD offset (4) = 18 bytes -> value at offset 26
        value_offset = 8 + 2 + 12 + 4
        if len(model_bytes) <= 4:
            value_field = model_bytes.ljust(4, b"\x00")
            trailing = b""
        else:
            value_field = struct.pack("<I", value_offset)
            trailing = model_bytes
        ifd0 = (
            struct.pack("<H", 1) + struct.pack("<HHI", 0x0110, 2, len(model_bytes)) + value_field + struct.pack("<I", 0)
        )
        app1_payload = b"Exif\x00\x00" + tiff_header + ifd0 + trailing
        parts.append(b"\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload)
    else:
        # Standard JFIF APP0 marker without EXIF.
        app0 = b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        parts.append(b"\xff\xe0" + struct.pack(">H", len(app0) + 2) + app0)

    # Minimal 1x1 grayscale SOF0 marker (precision=8, height=1, width=1, 1 component).
    sof0 = struct.pack(">BHHBBBB", 8, 1, 1, 1, 1, 0x11, 0)
    parts.append(b"\xff\xc0" + struct.pack(">H", len(sof0) + 2) + sof0)
    # EOI
    parts.append(b"\xff\xd9")
    return b"".join(parts)


def frame_json_rpc(obj: dict[str, object]) -> bytes:
    payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return struct.pack(">IB", len(payload), 0) + payload


def frame_binary_attachment(msg_id: int, attachment_id: int, raw: bytes) -> bytes:
    total = 12 + len(raw)
    return struct.pack(">IBQI", total, 1, msg_id, attachment_id) + raw


def build_golden_frames() -> dict[str, object]:
    auth_msg = {
        "jsonrpc": "2.0",
        "method": "plugin.auth",
        "params": {"token": "conformance-token-01"},
    }
    hello_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "plugin.hello",
        "params": {
            "protocol_version": 1,
            "host_version": "0.1.0",
            "plugin_id": "path:/plugins/demo",
            "alias": "demo",
            "data_dir": "/tmp/spatial-data",
        },
    }
    hello_resp = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "protocol_version": 1,
            "plugin_version": "0.1.0",
            "capabilities": ["enricher"],
        },
    }
    enrich_req = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "enrich.batch",
        "params": {
            "enricher_id": "exif",
            "request_id": 2,
            "items": [
                {
                    "item_id": 10,
                    "item_key": "file:/photos/a.jpg",
                    "item_rev": 1,
                    "gen": "gen-001",
                    "repr": {
                        "role": "primary",
                        "mime": "image/jpeg",
                        "access": {"kind": "file_path", "path": "/photos/a.jpg"},
                        "stamp": {
                            "kind": "file",
                            "dev": 1,
                            "ino": 2,
                            "size": 1024,
                            "mtime_ns": 1700000000000000000,
                        },
                        "width": 1920,
                        "height": 1080,
                    },
                    "facets": {},
                }
            ],
            "control_values": {},
        },
    }
    enrich_resp = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {
            "results": [
                {
                    "item_id": 10,
                    "request_id": 2,
                    "gen": "gen-001",
                    "attributes": {"model": "SpatialCam X1"},
                },
                {
                    "item_id": 11,
                    "request_id": 2,
                    "gen": "gen-002",
                    "state": {"state": "n/a", "reason": "no EXIF"},
                },
            ]
        },
    }
    f32_bytes = struct.pack("<3f", 1.5, math.nan, -2.25)
    u32_bytes = struct.pack("<3I", 0, 2, 1)
    layout_req = {
        "jsonrpc": "2.0",
        "id": 42,
        "method": "layout.project",
        "params": {
            "layout_id": "conformance",
            "item_ids": [1, 2, 3],
            "facet_columns": [
                {
                    "encoding": "numeric_f32",
                    "key": "std.x",
                    "display_name": "X",
                    "attachment_id": 0,
                    "len": 3,
                },
                {
                    "encoding": "categorical",
                    "key": "exif.model",
                    "display_name": "Model",
                    "dict": ["CamA", "CamB"],
                    "codes_attachment_id": 1,
                    "null_code": 2,
                    "len": 3,
                },
            ],
            "control_values": {},
            "offset": 0,
            "limit": 100,
        },
    }
    cancel_note = {
        "jsonrpc": "2.0",
        "method": "$/cancelRequest",
        "params": {"request_id": 42},
    }
    read_item_req = {
        "jsonrpc": "2.0",
        "id": 9,
        "method": "host.read_item",
        "params": {"item_id": 10, "repr_index": 0, "max_bytes": 4096},
    }
    read_item_resp = {
        "jsonrpc": "2.0",
        "id": 9,
        "result": {"mime": "image/jpeg", "size": 4, "attachment_id": 0},
    }
    read_item_denied = {
        "jsonrpc": "2.0",
        "id": 10,
        "error": {"code": -32001, "message": "access denied"},
    }
    resource_demand = {
        "vram_mib": 4096,
        "already_resident_vram_mib": 1024,
        "ram_mib": 2048,
        "cpu_slots": 2,
        "gpu_exclusive": False,
        "gpu_index": 0,
        "device": "local_gpu",
    }
    resource_acquire_req = {
        "jsonrpc": "2.0",
        "id": 50,
        "method": "host.resource_acquire",
        "params": {
            "demand": resource_demand,
            "priority": "active",
            "yieldable": True,
            "label": "Inference batch",
            "session": 7,
            "wait_timeout_ms": 15000,
            "ttl_ms": 60000,
            "viewer_yield": "if_needed",
        },
    }
    resource_acquire_resp = {
        "jsonrpc": "2.0",
        "id": 50,
        "result": {
            "status": "granted",
            "lease_id": "lease-001",
            "expires_in_ms": 60000,
            "granted": resource_demand,
            "parallel_with": ["plugin-index"],
            "preempted": ["plugin-bg"],
            "reclaimed": ["plugin-cache"],
            "viewer_yielded": False,
            "snapshot": {
                "gpu_vram_total_mib": 16384,
                "gpu_vram_source": "nvml",
                "gpu_headroom_mib": 1536,
                "viewer_vram_mib": 1024,
                "reserved_vram_mib": 4096,
                "available_vram_mib": 9728,
                "ram_headroom_mib": 4096,
                "reserved_ram_mib": 2048,
                "cpu_limit": 8,
                "reserved_cpu_slots": 2,
                "active_leases": [
                    {
                        "lease_id": "lease-001",
                        "plugin_id": "path:/plugins/demo",
                        "alias": "demo",
                        "label": "Inference batch",
                        "priority": "active",
                        "state": "active",
                        "vram_mib": 4096,
                        "ram_mib": 2048,
                        "cpu_slots": 2,
                        "gpu_exclusive": False,
                        "gpu_index": 0,
                        "yieldable": True,
                    }
                ],
                "retained_caches": [
                    {
                        "plugin_id": "path:/plugins/cache",
                        "alias": "cache",
                        "gpu_index": 0,
                        "retained_vram_mib": 512,
                        "retained_ram_mib": 256,
                        "reclaimable": True,
                    }
                ],
            },
        },
    }
    resource_pause_req = {
        "jsonrpc": "2.0",
        "id": 51,
        "method": "plugin.resource_pause",
        "params": {
            "seq": 7,
            "lease_ids": ["lease-001"],
            "reason": "higher priority task",
            "preempted_by": "interactive-gen",
            "target_vram_mib": 4096,
            "deadline_ms": 5000,
        },
    }
    resource_reclaim_req = {
        "jsonrpc": "2.0",
        "id": 52,
        "method": "plugin.resource_reclaim",
        "params": {
            "gpu_index": 0,
            "reason": "vram pressure",
            "requested_by": "interactive-gen",
            "target_vram_mib": 2048,
            "urgent": True,
            "deadline_ms": 4000,
        },
    }
    resource_reclaim_resp = {
        "jsonrpc": "2.0",
        "id": 52,
        "result": {
            "released_vram_mib": 2048,
            "retained_vram_mib": 512,
            "retained_ram_mib": 256,
            "retry_after_ms": 500,
            "message": "evicted inactive weights",
        },
    }
    layout_unproject_req = {
        "jsonrpc": "2.0",
        "id": 60,
        "method": "layout.unproject",
        "params": {
            "session": 4,
            "layout_id": "dimensions",
            "frame_id": "dims-v1",
            "coord_revision": 12,
            "position_cube": [0.25, -0.5, 0.75],
            "hint": {
                "slot": [2, 1, 5],
                "slot_fraction": [0.5, 0.25, -0.25],
                "anchor_point_key": "file:/photos/a.jpg",
            },
            "k": 8,
            "neighbor_metric": "cube3d",
            "nullspace_prior": "local_knn",
            "include_embedding": True,
            "include_neighbor_embeddings": False,
        },
    }
    layout_unproject_resp = {
        "jsonrpc": "2.0",
        "id": 60,
        "result": {
            "frame_id": "dims-v1",
            "coord_revision": 12,
            "layout_id": "dimensions",
            "dimensions": {
                "axes": [
                    {
                        "facet_key": "std.category",
                        "axis_label": "Category",
                        "kind": "categorical",
                        "rank": 2,
                        "rank_count": 4,
                        "in_bounds": True,
                        "extrapolated": False,
                        "is_missing_slot": False,
                        "value": "landscape",
                        "slot_fraction": 0.5,
                    },
                    {
                        "facet_key": "std.aspect",
                        "axis_label": "Aspect",
                        "kind": "numeric",
                        "rank": 1,
                        "rank_count": 3,
                        "in_bounds": True,
                        "extrapolated": False,
                        "is_missing_slot": False,
                        "numeric_value": 1.5,
                        "numeric_clamped": 1.5,
                        "bin_bounds": [1.0, 2.0],
                        "slot_fraction": 0.25,
                    },
                    {
                        "facet_key": "std.media_length_bucket",
                        "axis_label": "Duration",
                        "kind": "media_length",
                        "rank": 5,
                        "rank_count": 6,
                        "in_bounds": True,
                        "extrapolated": False,
                        "is_missing_slot": False,
                        "value": ">=2h",
                        "bin_bounds": [7200.0, None],
                        "slot_fraction": -0.25,
                    },
                ],
                "cell_center_cube": [0.25, -0.5, 0.75],
                "cell_ranks": [2, 1, 5],
            },
            "embedding": {
                "model_id": "clip-vit-b32",
                "dim": 4,
                "projection_mode": "pca",
                "nullspace_prior_used": "local_knn",
                "target_vector": [0.5, 0.5, -0.5, 0.5],
                "raw_norm": 1.0,
                "reprojection_error_cube": 0.015625,
                "confidence": 0.875,
                "out_of_hull": False,
                "fallback_used": False,
                "approximate_axes": False,
                "axis_descriptions": ["bright", "warm", "detailed"],
                "axis_poles": [
                    {
                        "axis": 0,
                        "negative": "dark",
                        "positive": "bright",
                        "coord_norm": 0.25,
                    }
                ],
            },
            "neighbors": [
                {
                    "item_id": 10,
                    "item_key": "file:/photos/a.jpg",
                    "local_file": "/photos/a.jpg",
                    "position_cube": [0.25, -0.5, 0.75],
                    "distance_cube": 0.0,
                    "cosine_similarity": 0.9375,
                    "weight": 1.0,
                    "matched_axes": [True, True, True],
                }
            ],
            "suggested_group": {
                "key": "cell:2:1:5",
                "index": [2, 1, 5],
                "offset": [0.0, 0.0, 0.0],
            },
            "coordinate_labels": ["landscape", "1.5", ">=2h"],
            "in_bounds": True,
            "cell_occupied": True,
            "cell_item_count": 1,
        },
    }
    reactive_viewport_event_req = {
        "jsonrpc": "2.0",
        "id": 70,
        "method": "reactive.viewport_event",
        "params": {
            "session_id": "reactive-sess-01",
            "stream_epoch": 3,
            "coord_revision": 12,
            "layout_id": "dimensions",
            "trigger": "dwell",
            "position_cube": [0.0, 0.0, 1.5],
            "forward": [0.0, 0.0, -1.0],
            "target_cube": [0.25, -0.5, 0.75],
            "speed": 0.0,
            "active": True,
            "dwell_ms": 450,
            "nearest_point_key": "file:/photos/a.jpg",
            "nearest_distance_cube": 0.125,
        },
    }
    channel_publish_req = {
        "jsonrpc": "2.0",
        "id": 80,
        "method": "host.channel_publish",
        "params": {
            "session_id": "reactive-sess-01",
            "channel": "demo.metadata.v1",
            "payload": {"tag": "portrait", "score": 0.75},
        },
    }
    channel_publish_resp = {
        "jsonrpc": "2.0",
        "id": 80,
        "result": {"delivered": 2},
    }
    channel_event_note = {
        "jsonrpc": "2.0",
        "method": "plugin.channel_event",
        "params": {
            "session_id": "reactive-sess-01",
            "channel": "demo.metadata.v1",
            "publisher_plugin_id": "path:/plugins/demo",
            "payload": {"tag": "portrait", "score": 0.75},
        },
    }

    return {
        "protocol_version": 1,
        "frames": [
            {
                "name": "plugin_auth",
                "kind": 0,
                "message": auth_msg,
                "wire_hex": frame_json_rpc(auth_msg).hex(),
            },
            {
                "name": "plugin_hello_request",
                "kind": 0,
                "message": hello_req,
                "wire_hex": frame_json_rpc(hello_req).hex(),
            },
            {
                "name": "plugin_hello_response",
                "kind": 0,
                "message": hello_resp,
                "wire_hex": frame_json_rpc(hello_resp).hex(),
            },
            {
                "name": "enrich_batch_request",
                "kind": 0,
                "message": enrich_req,
                "wire_hex": frame_json_rpc(enrich_req).hex(),
            },
            {
                "name": "enrich_batch_response",
                "kind": 0,
                "message": enrich_resp,
                "wire_hex": frame_json_rpc(enrich_resp).hex(),
            },
            {
                "name": "layout_numeric_f32_attachment",
                "kind": 1,
                "msg_id": 42,
                "attachment_id": 0,
                "payload_hex": f32_bytes.hex(),
                "wire_hex": frame_binary_attachment(42, 0, f32_bytes).hex(),
            },
            {
                "name": "layout_categorical_u32_attachment",
                "kind": 1,
                "msg_id": 42,
                "attachment_id": 1,
                "payload_hex": u32_bytes.hex(),
                "wire_hex": frame_binary_attachment(42, 1, u32_bytes).hex(),
            },
            {
                "name": "layout_project_request",
                "kind": 0,
                "message": layout_req,
                "wire_hex": frame_json_rpc(layout_req).hex(),
            },
            {
                "name": "cancel_request",
                "kind": 0,
                "message": cancel_note,
                "wire_hex": frame_json_rpc(cancel_note).hex(),
            },
            {
                "name": "host_read_item_request",
                "kind": 0,
                "message": read_item_req,
                "wire_hex": frame_json_rpc(read_item_req).hex(),
            },
            {
                "name": "host_read_item_attachment",
                "kind": 1,
                "msg_id": 9,
                "attachment_id": 0,
                "payload_hex": b"\xff\xd8\xff\xd9".hex(),
                "wire_hex": frame_binary_attachment(9, 0, b"\xff\xd8\xff\xd9").hex(),
            },
            {
                "name": "host_read_item_response",
                "kind": 0,
                "message": read_item_resp,
                "wire_hex": frame_json_rpc(read_item_resp).hex(),
            },
            {
                "name": "host_read_item_access_denied",
                "kind": 0,
                "message": read_item_denied,
                "wire_hex": frame_json_rpc(read_item_denied).hex(),
            },
            {
                "name": "host_resource_acquire_request",
                "kind": 0,
                "message": resource_acquire_req,
                "wire_hex": frame_json_rpc(resource_acquire_req).hex(),
            },
            {
                "name": "host_resource_acquire_response",
                "kind": 0,
                "message": resource_acquire_resp,
                "wire_hex": frame_json_rpc(resource_acquire_resp).hex(),
            },
            {
                "name": "plugin_resource_pause_request",
                "kind": 0,
                "message": resource_pause_req,
                "wire_hex": frame_json_rpc(resource_pause_req).hex(),
            },
            {
                "name": "plugin_resource_reclaim_request",
                "kind": 0,
                "message": resource_reclaim_req,
                "wire_hex": frame_json_rpc(resource_reclaim_req).hex(),
            },
            {
                "name": "plugin_resource_reclaim_response",
                "kind": 0,
                "message": resource_reclaim_resp,
                "wire_hex": frame_json_rpc(resource_reclaim_resp).hex(),
            },
            {
                "name": "layout_unproject_request",
                "kind": 0,
                "message": layout_unproject_req,
                "wire_hex": frame_json_rpc(layout_unproject_req).hex(),
            },
            {
                "name": "layout_unproject_response",
                "kind": 0,
                "message": layout_unproject_resp,
                "wire_hex": frame_json_rpc(layout_unproject_resp).hex(),
            },
            {
                "name": "reactive_viewport_event_request",
                "kind": 0,
                "message": reactive_viewport_event_req,
                "wire_hex": frame_json_rpc(reactive_viewport_event_req).hex(),
            },
            {
                "name": "host_channel_publish_request",
                "kind": 0,
                "message": channel_publish_req,
                "wire_hex": frame_json_rpc(channel_publish_req).hex(),
            },
            {
                "name": "host_channel_publish_response",
                "kind": 0,
                "message": channel_publish_resp,
                "wire_hex": frame_json_rpc(channel_publish_resp).hex(),
            },
            {
                "name": "plugin_channel_event_notification",
                "kind": 0,
                "message": channel_event_note,
                "wire_hex": frame_json_rpc(channel_event_note).hex(),
            },
        ],
    }


def main() -> None:
    images_dir = FIXTURES_DIR / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / "exif_camera.jpg").write_bytes(build_minimal_jpeg(exif_model="SpatialCam X1"))
    (images_dir / "no_exif.jpg").write_bytes(build_minimal_jpeg(exif_model=None))
    (FIXTURES_DIR / "golden_frames.json").write_text(
        json.dumps(build_golden_frames(), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
