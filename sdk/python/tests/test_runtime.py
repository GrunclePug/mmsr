"""End-to-end runtime tests for the Python plugin SDK."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

from spatial_plugin import (
    Accept,
    AccessDeniedError,
    CancelParams,
    FrameKind,
    LayoutPointOutput,
    LayoutProjectResult,
    Methods,
    Plugin,
    RpcError,
    RpcNotification,
    RpcRequest,
    RpcResponse,
    SocketTransport,
    SourceItem,
    constant_time_token_equals,
    encode_f32_column,
    read_frame,
    write_binary_attachment,
    write_json_rpc,
)


def _start_plugin_pair(plugin: Plugin) -> tuple[socket.socket, threading.Thread]:
    host_sock, plugin_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    host_sock.settimeout(5.0)
    thread = threading.Thread(
        target=plugin.run_transport,
        args=(SocketTransport(plugin_sock),),
        daemon=True,
    )
    thread.start()
    return host_sock, thread


def _read_rpc(sock: socket.socket) -> Any:
    frame = read_frame(sock)
    assert frame is not None
    assert frame.kind == FrameKind.JSON_RPC
    return frame.decode_json_rpc()


def test_minimal_enricher_hello_configure_health_and_shutdown() -> None:
    plugin = Plugin(plugin_id="exif-camera", alias="exif", version="0.2.0")
    configured: list[dict[str, Any]] = []

    @plugin.configure
    def on_configure(cfg):
        configured.append(cfg.settings)

    @plugin.enricher(
        "exif",
        accepts=[Accept(role="primary", mime=["image/jpeg"], access="file_path")],
        provides=["exif-camera.model"],
    )
    def enrich(batch):
        for item in batch.items:
            if item.repr.path == "/has-exif.jpg":
                yield item.result(attributes={"model": "SpatialCam X1"})
            else:
                yield item.result(state="n/a", reason="no EXIF")

    @plugin.method("legacy_axes")
    def legacy_axes(params):
        return {"axes": ["x", "y", "z"], "echo": params}

    host, thread = _start_plugin_pair(plugin)
    try:
        write_json_rpc(
            host,
            RpcRequest(
                id=1,
                method=Methods.PLUGIN_HELLO,
                params={
                    "protocol_version": 1,
                    "host_version": "0.1.0",
                    "plugin_id": "exif-camera",
                    "alias": "exif",
                    "data_dir": "/tmp/data",
                },
            ),
        )
        hello = _read_rpc(host)
        assert isinstance(hello, RpcResponse)
        assert hello.result["protocol_version"] == 1
        assert hello.result["plugin_version"] == "0.2.0"
        assert "enricher" in hello.result["capabilities"]

        write_json_rpc(
            host,
            RpcRequest(
                id=2,
                method=Methods.PLUGIN_CONFIGURE,
                params={"settings": {"threads": 2}, "config_rev": 1},
            ),
        )
        assert _read_rpc(host).result == {}
        assert configured == [{"threads": 2}]

        write_json_rpc(host, RpcRequest(id=3, method=Methods.PLUGIN_HEALTH, params={}))
        assert _read_rpc(host).result == {"ok": True}

        write_json_rpc(
            host,
            RpcRequest(
                id=4,
                method=Methods.ENRICH_BATCH,
                params={
                    "enricher_id": "exif",
                    "request_id": 77,
                    "items": [
                        {
                            "item_id": 10,
                            "item_key": "file:/has-exif.jpg",
                            "item_rev": 1,
                            "gen": "g1",
                            "repr": {
                                "role": "primary",
                                "mime": "image/jpeg",
                                "access": {"kind": "file_path", "path": "/has-exif.jpg"},
                            },
                            "facets": {},
                        },
                        {
                            "item_id": 11,
                            "item_key": "file:/plain.jpg",
                            "item_rev": 1,
                            "gen": "g2",
                            "repr": {
                                "role": "primary",
                                "mime": "image/jpeg",
                                "access": {"kind": "file_path", "path": "/plain.jpg"},
                            },
                            "facets": {},
                        },
                    ],
                    "control_values": {},
                },
            ),
        )
        resp = _read_rpc(host)
        assert resp.result == {
            "results": [
                {
                    "item_id": 10,
                    "request_id": 77,
                    "gen": "g1",
                    "attributes": {"model": "SpatialCam X1"},
                },
                {
                    "item_id": 11,
                    "request_id": 77,
                    "gen": "g2",
                    "state": {"state": "n/a", "reason": "no EXIF"},
                },
            ]
        }

        write_json_rpc(host, RpcRequest(id=5, method="legacy_axes", params={"k": 1}))
        assert _read_rpc(host).result == {"axes": ["x", "y", "z"], "echo": {"k": 1}}

        write_json_rpc(host, RpcRequest(id=6, method=Methods.PLUGIN_SHUTDOWN, params={}))
        assert _read_rpc(host).result == {}
    finally:
        host.close()
        thread.join(timeout=5.0)
        assert not thread.is_alive()


def test_heartbeat_and_cancel_request_during_slow_enrich_batch() -> None:
    plugin = Plugin(plugin_id="slow", alias="slow")
    started = threading.Event()

    @plugin.enricher("slow")
    def enrich(batch, cancel):
        started.set()
        if cancel.wait(timeout=5.0):
            cancel.raise_if_cancelled()
        return [item.result(scores={"done": 1.0}) for item in batch.items]

    host, thread = _start_plugin_pair(plugin)
    try:
        write_json_rpc(
            host,
            RpcRequest(
                id=100,
                method=Methods.ENRICH_BATCH,
                params={
                    "enricher_id": "slow",
                    "request_id": 100,
                    "items": [],
                    "control_values": {},
                },
            ),
        )
        assert started.wait(timeout=2.0)

        # Heartbeat must respond immediately while enricher is blocked.
        t0 = time.monotonic()
        write_json_rpc(host, RpcRequest(id=101, method=Methods.PLUGIN_HEARTBEAT, params={}))
        hb_resp = _read_rpc(host)
        assert hb_resp.id == 101
        assert hb_resp.result == {"ok": True}
        assert time.monotonic() - t0 < 1.0

        # Cancel the slow batch via $/cancelRequest.
        write_json_rpc(
            host,
            RpcNotification(
                method=Methods.CANCEL_REQUEST,
                params=CancelParams(request_id=100).to_dict(),
            ),
        )
        cancel_resp = _read_rpc(host)
        assert cancel_resp.id == 100
        assert cancel_resp.error is not None
        assert cancel_resp.error.code == RpcError.CANCELLED
    finally:
        host.close()
        thread.join(timeout=5.0)


def test_interleaved_heartbeat_and_binary_attachment_for_layout_project() -> None:
    plugin = Plugin(plugin_id="grid", alias="grid")

    @plugin.layout("grid", label="Grid")
    def project(params):
        xs = params.numeric_column("std.x")
        assert xs is not None
        points = [
            LayoutPointOutput(item_id=item_id, position=(xs[idx], 0.0, 0.0))
            for idx, item_id in enumerate(params.item_ids)
        ]
        return LayoutProjectResult(frame_id="grid-v1", points=points)

    host, thread = _start_plugin_pair(plugin)
    try:
        # Write binary attachment BEFORE JSON-RPC, interleaved with heartbeat.
        write_binary_attachment(host, 55, 0, encode_f32_column([1.0, 2.5, 4.0]))
        write_json_rpc(host, RpcRequest(id=56, method=Methods.PLUGIN_HEARTBEAT, params={}))
        write_json_rpc(
            host,
            RpcRequest(
                id=55,
                method=Methods.LAYOUT_PROJECT,
                params={
                    "layout_id": "grid",
                    "item_ids": [1, 2, 3],
                    "facet_columns": [
                        {
                            "encoding": "numeric_f32",
                            "key": "std.x",
                            "display_name": "X",
                            "attachment_id": 0,
                            "len": 3,
                        }
                    ],
                    "control_values": {},
                    "offset": 0,
                    "limit": 100,
                },
            ),
        )
        responses = {}
        for _ in range(2):
            resp = _read_rpc(host)
            responses[resp.id] = resp
        assert responses[56].result == {"ok": True}
        pts = responses[55].result["points"]
        assert [p["position"][0] for p in pts] == [1.0, 2.5, 4.0]
    finally:
        host.close()
        thread.join(timeout=5.0)


def test_source_credit_window_and_host_read_item_and_yield_ack() -> None:
    plugin = Plugin(plugin_id="src-demo", alias="src")
    read_results: dict[str, Any] = {}

    @plugin.source("demo", label="Demo")
    def ingest(params, ctx, cancel):
        ctx.log("info", "starting ingest")
        ctx.send_activity(active_jobs=1, message="ingesting")
        ctx.send_source_items(
            params.ingest_id,
            1,
            items=[SourceItem(item_key="src:1", primary_kind="image")],
            cancel=cancel,
        )
        ctx.send_source_items(
            params.ingest_id,
            2,
            items=[SourceItem(item_key="src:2", primary_kind="image")],
            complete=True,
            cancel=cancel,
        )
        return {"emitted": 2}

    @plugin.method("test_read")
    def test_read(params, ctx):
        mime, data = ctx.read_item(params["item_id"], repr_index=0, max_bytes=1024)
        read_results["ok"] = (mime, data)
        try:
            ctx.read_item(999, repr_index=0)
        except AccessDeniedError as exc:
            read_results["denied"] = exc.code
        return {"ack": ctx.last_yield_ack, "size": len(data)}

    host, thread = _start_plugin_pair(plugin)
    try:
        # Credit window starts at 1, so seq 2 blocks until source.credit arrives.
        write_json_rpc(
            host,
            RpcRequest(
                id=10,
                method=Methods.SOURCE_INGEST,
                params={"ingest_id": 7, "entries": [], "credit_window": 1},
            ),
        )
        seen_seq: list[int] = []
        while len(seen_seq) < 1:
            msg = _read_rpc(host)
            if isinstance(msg, RpcNotification) and msg.method == Methods.SOURCE_ITEMS:
                seen_seq.append(msg.params["seq"])
        assert seen_seq == [1]

        # Grant 1 more credit so seq 2 can flow and ingest completes.
        write_json_rpc(
            host,
            RpcNotification(method=Methods.SOURCE_CREDIT, params={"ingest_id": 7, "credits": 1}),
        )
        ingest_resp = None
        while ingest_resp is None:
            msg = _read_rpc(host)
            if isinstance(msg, RpcNotification) and msg.method == Methods.SOURCE_ITEMS:
                seen_seq.append(msg.params["seq"])
            elif isinstance(msg, RpcResponse) and msg.id == 10:
                ingest_resp = msg
        assert seen_seq == [1, 2]
        assert ingest_resp.result == {"emitted": 2}

        # Yield ack + host.read_item callback + -32001 access denied.
        write_json_rpc(host, RpcNotification(method=Methods.HOST_YIELD_ACK, params={"seq": 42}))
        write_json_rpc(host, RpcRequest(id=11, method="test_read", params={"item_id": 5}))

        first_req = _read_rpc(host)
        assert isinstance(first_req, RpcRequest)
        assert first_req.method == Methods.HOST_READ_ITEM
        assert first_req.params == {"item_id": 5, "repr_index": 0, "max_bytes": 1024}
        write_binary_attachment(host, first_req.id, 0, b"JPEGDATA")
        write_json_rpc(
            host,
            RpcResponse.ok(
                first_req.id,
                {"mime": "image/jpeg", "size": 8, "attachment_id": 0},
            ),
        )

        second_req = _read_rpc(host)
        assert isinstance(second_req, RpcRequest)
        assert second_req.method == Methods.HOST_READ_ITEM
        write_json_rpc(
            host,
            RpcResponse.err(second_req.id, RpcError(RpcError.ACCESS_DENIED, "denied")),
        )

        final_resp = _read_rpc(host)
        assert final_resp.id == 11
        assert final_resp.result == {"ack": 42, "size": 8}
        assert read_results["ok"] == ("image/jpeg", b"JPEGDATA")
        assert read_results["denied"] == -32001
    finally:
        host.close()
        thread.join(timeout=5.0)


def test_tcp_plugin_auth_handshake() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    server.settimeout(5.0)
    port = server.getsockname()[1]

    plugin = Plugin(plugin_id="tcp-demo", alias="tcp")
    token = "test-secret-token-123"
    env = {
        "SPATIAL_HOST_ADDR": f"127.0.0.1:{port}",
        "SPATIAL_HOST_TOKEN": token,
    }
    thread = threading.Thread(target=plugin.run, args=(env,), daemon=True)
    thread.start()

    try:
        conn, _ = server.accept()
        conn.settimeout(5.0)
        try:
            auth_msg = _read_rpc(conn)
            assert isinstance(auth_msg, RpcNotification)
            assert auth_msg.method == Methods.PLUGIN_AUTH
            assert constant_time_token_equals(token, auth_msg.params["token"])

            write_json_rpc(conn, RpcRequest(id=1, method=Methods.PLUGIN_HEALTH, params={}))
            assert _read_rpc(conn).result == {"ok": True}

            write_json_rpc(conn, RpcRequest(id=2, method=Methods.PLUGIN_SHUTDOWN, params={}))
            assert _read_rpc(conn).result == {}
        finally:
            conn.close()
    finally:
        server.close()
        thread.join(timeout=5.0)
        assert not thread.is_alive()


def test_layout_result_asks_to_be_projected_again_only_when_set() -> None:
    waiting = LayoutProjectResult(frame_id="", error="Loading a model", retry_after_ms=500)
    assert waiting.to_dict()["retry_after_ms"] == 500
    assert "retry_after_ms" not in LayoutProjectResult(frame_id="grid-v1").to_dict()
