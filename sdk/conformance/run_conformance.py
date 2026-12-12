#!/usr/bin/env python3
"""Cross-language golden conformance runner for Mixed-Media-Spatial-Renderer plugins.

Spawns any plugin executable over both:
1. Unix ``socketpair(AF_UNIX, SOCK_STREAM)`` passed in ``SPATIAL_HOST_FD``, and
2. Authenticated loopback TCP (``SPATIAL_HOST_ADDR`` + ``SPATIAL_HOST_TOKEN``),
   verifying the ``plugin.auth`` notification arrives before ``plugin.hello``.

Requires Python 3.12+ standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import http.client
import json
import math
import os
import secrets
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import venv
from pathlib import Path
from typing import Any

CONFORMANCE_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = CONFORMANCE_DIR / "fixtures"
EXAMPLES_DIR = CONFORMANCE_DIR / "examples"
PYTHON_SDK_DIR = CONFORMANCE_DIR.parent / "python"
VIEWER_DIR = CONFORMANCE_DIR.parents[1]
EXE_SUFFIX = ".exe" if os.name == "nt" else ""

MAX_FRAME_BYTES = 64 * 1024 * 1024
FRAME_KIND_JSON_RPC = 0
FRAME_KIND_BINARY_ATTACHMENT = 1
CODE_CANCELLED = -32800


def _recv_exact_or_eof(sock: socket.socket, n: int) -> bytes | None:
    chunks = bytearray()
    while len(chunks) < n:
        try:
            piece = sock.recv(n - len(chunks))
        except ConnectionResetError:
            if not chunks:
                return None
            raise EOFError("connection reset mid-frame") from None
        if not piece:
            if not chunks:
                return None
            raise EOFError("unexpected EOF mid-frame")
        chunks.extend(piece)
    return bytes(chunks)


def read_frame(sock: socket.socket) -> tuple[int, bytes] | None:
    header = _recv_exact_or_eof(sock, 5)
    if header is None:
        return None
    length, kind = struct.unpack(">IB", header)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"frame length {length} exceeds MAX_FRAME_BYTES")
    payload = _recv_exact_or_eof(sock, length)
    if payload is None:
        raise EOFError("unexpected EOF reading frame payload")
    return kind, payload


def write_json_rpc(sock: socket.socket, msg: dict[str, Any]) -> None:
    payload = json.dumps(msg, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(">IB", len(payload), FRAME_KIND_JSON_RPC) + payload)


def write_binary_attachment(
    sock: socket.socket,
    msg_id: int,
    attachment_id: int,
    raw: bytes,
) -> None:
    total = 12 + len(raw)
    header = struct.pack(">IBQI", total, FRAME_KIND_BINARY_ATTACHMENT, msg_id, attachment_id)
    sock.sendall(header + raw)


def read_json_rpc(sock: socket.socket) -> dict[str, Any] | None:
    frame = read_frame(sock)
    if frame is None:
        return None
    kind, payload = frame
    if kind != FRAME_KIND_JSON_RPC:
        raise AssertionError(f"expected JSON-RPC frame (kind=0), got kind={kind}")
    return json.loads(payload.decode("utf-8"))


def read_response_skipping_notifications(
    sock: socket.socket,
) -> dict[str, Any] | None:
    while True:
        msg = read_json_rpc(sock)
        if msg is None:
            return None
        if "method" in msg and "id" not in msg:
            continue
        return msg


class PluginSession:
    """Manages one spawned plugin process over Unix socketpair or TCP plugin.auth."""

    def __init__(
        self,
        cmd: list[str],
        *,
        transport: str,
        plugin_id: str,
        alias: str,
        plugin_dir: Path,
        data_dir: Path,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.cmd = cmd
        self.transport = transport
        self.plugin_id = plugin_id
        self.alias = alias
        self.plugin_dir = plugin_dir
        self.data_dir = data_dir
        self.extra_env = extra_env or {}
        self.proc: subprocess.Popen[bytes] | None = None
        self.sock: socket.socket | None = None
        self._server: socket.socket | None = None

    def __enter__(self) -> PluginSession:
        env = os.environ.copy()
        env.pop("SPATIAL_HOST_FD", None)
        env.pop("SPATIAL_HOST_ADDR", None)
        env.pop("SPATIAL_HOST_TOKEN", None)
        env["SPATIAL_PLUGIN_ID"] = self.plugin_id
        env["SPATIAL_PLUGIN_ALIAS"] = self.alias
        env["SPATIAL_PLUGIN_DIR"] = str(self.plugin_dir)
        env["SPATIAL_DATA_DIR"] = str(self.data_dir)
        env.update(self.extra_env)

        if self.transport == "unix":
            host_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            child_fd = child_sock.fileno()
            os.set_inheritable(child_fd, True)
            env["SPATIAL_HOST_FD"] = str(child_fd)
            try:
                self.proc = subprocess.Popen(
                    self.cmd,
                    env=env,
                    cwd=str(self.plugin_dir),
                    pass_fds=(child_fd,),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            finally:
                child_sock.close()
            host_sock.settimeout(10.0)
            self.sock = host_sock
            return self

        if self.transport == "tcp":
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            server.settimeout(10.0)
            self._server = server
            port = server.getsockname()[1]
            token = secrets.token_hex(16)
            env["SPATIAL_HOST_ADDR"] = f"127.0.0.1:{port}"
            env["SPATIAL_HOST_TOKEN"] = token

            self.proc = subprocess.Popen(
                self.cmd,
                env=env,
                cwd=str(self.plugin_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            conn, _ = server.accept()
            conn.settimeout(10.0)
            self.sock = conn

            # First message on TCP MUST be plugin.auth BEFORE plugin.hello is sent.
            auth_msg = read_json_rpc(conn)
            if auth_msg is None:
                raise AssertionError("EOF waiting for plugin.auth over TCP")
            if auth_msg.get("method") != "plugin.auth" or "id" in auth_msg:
                raise AssertionError(f"expected plugin.auth notification first, got {auth_msg!r}")
            got_token = str(auth_msg.get("params", {}).get("token", ""))
            if not hmac.compare_digest(token.encode("utf-8"), got_token.encode("utf-8")):
                raise AssertionError("plugin.auth token mismatch")
            return self

        raise ValueError(f"unsupported transport: {self.transport!r}")

    def __exit__(self, *_exc: object) -> None:
        if self.sock is not None:
            with contextlib.suppress(OSError):
                self.sock.close()
            self.sock = None
        if self._server is not None:
            with contextlib.suppress(OSError):
                self._server.close()
            self._server = None
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3.0)
            for pipe in (self.proc.stdout, self.proc.stderr):
                if pipe is not None:
                    pipe.close()

    def call(self, req_id: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self.sock is not None
        write_json_rpc(
            self.sock,
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
        )
        resp = read_response_skipping_notifications(self.sock)
        if resp is None:
            stderr = self._read_stderr()
            raise AssertionError(f"unexpected EOF waiting for {method} response; stderr={stderr!r}")
        if resp.get("id") != req_id:
            raise AssertionError(f"mismatched response id: expected {req_id}, got {resp!r}")
        return resp

    def _read_stderr(self) -> str:
        if self.proc is None or self.proc.stderr is None:
            return ""
        try:
            self.proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            return ""
        return self.proc.stderr.read().decode("utf-8", errors="replace")


def check_golden_fixtures() -> int:
    golden_path = FIXTURES_DIR / "golden_frames.json"
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    assert data["protocol_version"] == 1
    frames = data["frames"]
    assert len(frames) >= 10

    for entry in frames:
        wire = bytes.fromhex(entry["wire_hex"])
        length, kind = struct.unpack_from(">IB", wire, 0)
        assert kind == entry["kind"], f"{entry['name']}: kind mismatch"
        assert length == len(wire) - 5, f"{entry['name']}: length prefix mismatch"
        payload = wire[5:]
        if kind == FRAME_KIND_JSON_RPC:
            decoded = json.loads(payload.decode("utf-8"))
            assert decoded == entry["message"], f"{entry['name']}: JSON mismatch"
            if entry["name"] == "cancel_request":
                assert "request_id" in decoded["params"]
        elif kind == FRAME_KIND_BINARY_ATTACHMENT:
            msg_id, att_id = struct.unpack_from(">QI", payload, 0)
            assert msg_id == entry["msg_id"]
            assert att_id == entry["attachment_id"]
            assert payload[12:] == bytes.fromhex(entry["payload_hex"])
        else:
            raise AssertionError(f"unexpected frame kind {kind}")
    return len(frames)


def run_plugin_conformance(
    *,
    name: str,
    cmd: list[str],
    plugin_dir: Path,
    mode: str,
    enricher_id: str,
    layout_id: str,
    transports: list[str],
    run_cancel: bool,
    run_poison: bool,
    extra_env: dict[str, str] | None = None,
    expected_score: tuple[str, float] = ("aspect", 2.0),
) -> None:
    for transport in transports:
        with tempfile.TemporaryDirectory(prefix="spatial-conformance-data-") as tmp_data:
            data_dir = Path(tmp_data)
            # Main conformance session: hello -> configure -> health -> heartbeat ->
            # enrich -> layout (if supported) -> cancel -> clean shutdown.
            with PluginSession(
                cmd,
                transport=transport,
                plugin_id=f"path:{plugin_dir}",
                alias="conf",
                plugin_dir=plugin_dir,
                data_dir=data_dir,
                extra_env=extra_env,
            ) as sess:
                assert sess.sock is not None

                # 1. hello / configure / health / heartbeat
                hello_resp = sess.call(
                    1,
                    "plugin.hello",
                    {
                        "protocol_version": 1,
                        "host_version": "0.1.0",
                        "plugin_id": f"path:{plugin_dir}",
                        "alias": "conf",
                        "data_dir": str(data_dir),
                    },
                )
                assert "result" in hello_resp, f"{name} ({transport}): hello failed: {hello_resp}"
                hello = hello_resp["result"]
                assert hello["protocol_version"] == 1
                assert isinstance(hello.get("plugin_version"), str) and hello["plugin_version"]
                caps = list(hello.get("capabilities", []))
                assert "enricher" in caps, f"{name} ({transport}): missing enricher capability"
                if mode == "full":
                    assert "layout" in caps, f"{name} ({transport}): missing layout capability"

                cfg_resp = sess.call(
                    2,
                    "plugin.configure",
                    {"settings": {"conformance": True}, "config_rev": 1},
                )
                assert "result" in cfg_resp, f"{name} ({transport}): configure failed: {cfg_resp}"

                health_resp = sess.call(3, "plugin.health", {})
                assert health_resp.get("result", {}).get("ok") is True

                hb_resp = sess.call(4, "plugin.heartbeat", {})
                assert "result" in hb_resp

                # 2. enrich.batch
                if mode == "exif":
                    exif_jpg = FIXTURES_DIR / "images" / "exif_camera.jpg"
                    plain_jpg = FIXTURES_DIR / "images" / "no_exif.jpg"
                    enrich_resp = sess.call(
                        10,
                        "enrich.batch",
                        {
                            "enricher_id": enricher_id,
                            "request_id": 10,
                            "items": [
                                {
                                    "item_id": 101,
                                    "item_key": f"file:{exif_jpg}",
                                    "item_rev": 1,
                                    "gen": "gen-exif-1",
                                    "repr": {
                                        "role": "primary",
                                        "mime": "image/jpeg",
                                        "access": {"kind": "file_path", "path": str(exif_jpg)},
                                    },
                                    "facets": {},
                                },
                                {
                                    "item_id": 102,
                                    "item_key": f"file:{plain_jpg}",
                                    "item_rev": 1,
                                    "gen": "gen-exif-2",
                                    "repr": {
                                        "role": "primary",
                                        "mime": "image/jpeg",
                                        "access": {"kind": "file_path", "path": str(plain_jpg)},
                                    },
                                    "facets": {},
                                },
                            ],
                            "control_values": {},
                        },
                    )
                    results = enrich_resp["result"]["results"]
                    assert len(results) == 2
                    r0, r1 = results
                    assert (r0["item_id"], r0["request_id"], r0["gen"]) == (101, 10, "gen-exif-1")
                    assert r0["attributes"]["model"] == "SpatialCam X1"
                    assert "state" not in r0
                    assert (r1["item_id"], r1["request_id"], r1["gen"]) == (102, 10, "gen-exif-2")
                    assert r1["state"] == {"state": "n/a", "reason": "no EXIF"}
                else:
                    enrich_resp = sess.call(
                        10,
                        "enrich.batch",
                        {
                            "enricher_id": enricher_id,
                            "request_id": 10,
                            "items": [
                                {
                                    "item_id": 201,
                                    "item_key": "file:/img/wide.jpg",
                                    "item_rev": 1,
                                    "gen": "gen-a",
                                    "repr": {
                                        "role": "primary",
                                        "mime": "image/jpeg",
                                        "access": {"kind": "file_path", "path": "/img/wide.jpg"},
                                        "width": 1600,
                                        "height": 800,
                                    },
                                    "facets": {"std.width": 1600, "std.height": 800},
                                },
                                {
                                    "item_id": 202,
                                    "item_key": "file:/img/nodim.jpg",
                                    "item_rev": 2,
                                    "gen": "gen-b",
                                    "repr": {
                                        "role": "primary",
                                        "mime": "image/jpeg",
                                        "access": {"kind": "file_path", "path": "/img/nodim.jpg"},
                                    },
                                    "facets": {},
                                },
                            ],
                            "control_values": {},
                        },
                    )
                    results = enrich_resp["result"]["results"]
                    assert len(results) == 2
                    r0, r1 = results
                    assert (r0["item_id"], r0["request_id"], r0["gen"]) == (201, 10, "gen-a")
                    score_name, score_value = expected_score
                    assert abs(float(r0["scores"][score_name]) - score_value) < 1e-4
                    assert "state" not in r0
                    assert (r1["item_id"], r1["request_id"], r1["gen"]) == (202, 10, "gen-b")
                    assert r1["state"]["state"] == "n/a"
                    assert r1["state"]["reason"]

                # 3. Interleaved heartbeat + binary attachments during layout.project
                if "layout" in caps:
                    f32_bytes = struct.pack("<3f", 1.5, math.nan, -2.25)
                    u32_bytes = struct.pack("<3I", 0, 2, 1)
                    write_binary_attachment(sess.sock, 55, 0, f32_bytes)
                    write_json_rpc(
                        sess.sock,
                        {"jsonrpc": "2.0", "id": 56, "method": "plugin.heartbeat", "params": {}},
                    )
                    write_binary_attachment(sess.sock, 55, 1, u32_bytes)
                    write_json_rpc(
                        sess.sock,
                        {
                            "jsonrpc": "2.0",
                            "id": 55,
                            "method": "layout.project",
                            "params": {
                                "layout_id": layout_id,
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
                                        "key": "conformance.group",
                                        "display_name": "Group",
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
                        },
                    )
                    by_id: dict[int, dict[str, Any]] = {}
                    for _ in range(2):
                        resp = read_response_skipping_notifications(sess.sock)
                        assert resp is not None
                        by_id[int(resp["id"])] = resp
                    assert "result" in by_id[56]
                    pts = by_id[55]["result"]["points"]
                    assert len(pts) == 3
                    assert abs(pts[0]["position"][0] - 1.5) < 1e-4
                    assert pts[0]["coordinate_labels"][1] == "CamA"
                    assert abs(pts[1]["position"][0] - 1.0) < 1e-4  # NaN fell back to index 1
                    assert pts[1]["coordinate_labels"][1] is None
                    assert abs(pts[2]["position"][0] - (-2.25)) < 1e-4
                    assert pts[2]["coordinate_labels"][1] == "CamB"

                # 4. $/cancelRequest + immediate heartbeat responsiveness
                if run_cancel:
                    write_json_rpc(
                        sess.sock,
                        {
                            "jsonrpc": "2.0",
                            "id": 70,
                            "method": "enrich.batch",
                            "params": {
                                "enricher_id": enricher_id,
                                "request_id": 70,
                                "items": [],
                                "control_values": {"sleep_ms": 5000},
                            },
                        },
                    )
                    time.sleep(0.05)
                    t0 = time.monotonic()
                    write_json_rpc(
                        sess.sock,
                        {"jsonrpc": "2.0", "id": 71, "method": "plugin.heartbeat", "params": {}},
                    )
                    hb = read_response_skipping_notifications(sess.sock)
                    assert hb is not None and hb["id"] == 71
                    assert time.monotonic() - t0 < 1.0, "heartbeat blocked by in-flight enricher"

                    write_json_rpc(
                        sess.sock,
                        {
                            "jsonrpc": "2.0",
                            "method": "$/cancelRequest",
                            "params": {"request_id": 70},
                        },
                    )
                    cancel_resp = read_response_skipping_notifications(sess.sock)
                    assert cancel_resp is not None and cancel_resp["id"] == 70
                    assert cancel_resp.get("error", {}).get("code") == CODE_CANCELLED

                # 6. Clean plugin.shutdown
                shut_resp = sess.call(99, "plugin.shutdown", {})
                assert "result" in shut_resp
                assert sess.proc is not None
                rc = sess.proc.wait(timeout=5.0)
                assert rc == 0, f"{name} ({transport}): expected clean exit 0, got {rc}"

            # 5. Poison-item crash simulation (separate process -> clean EOF + non-zero exit)
            if run_poison:
                with PluginSession(
                    cmd,
                    transport=transport,
                    plugin_id=f"path:{plugin_dir}",
                    alias="conf",
                    plugin_dir=plugin_dir,
                    data_dir=data_dir,
                    extra_env=extra_env,
                ) as poison_sess:
                    assert poison_sess.sock is not None
                    hello_resp = poison_sess.call(
                        1,
                        "plugin.hello",
                        {
                            "protocol_version": 1,
                            "host_version": "0.1.0",
                            "plugin_id": f"path:{plugin_dir}",
                            "alias": "conf",
                            "data_dir": str(data_dir),
                        },
                    )
                    assert "result" in hello_resp
                    write_json_rpc(
                        poison_sess.sock,
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "enrich.batch",
                            "params": {
                                "enricher_id": enricher_id,
                                "request_id": 2,
                                "items": [
                                    {
                                        "item_id": 999,
                                        "item_key": "poison:crash",
                                        "item_rev": 1,
                                        "gen": "gen-poison",
                                        "repr": {
                                            "role": "primary",
                                            "mime": "image/jpeg",
                                            "access": {
                                                "kind": "file_path",
                                                "path": "/poison.jpg",
                                            },
                                        },
                                        "facets": {},
                                    }
                                ],
                                "control_values": {"poison": True},
                            },
                        },
                    )
                    eof_msg = read_response_skipping_notifications(poison_sess.sock)
                    assert eof_msg is None, f"expected clean EOF on poison crash, got {eof_msg!r}"
                    assert poison_sess.proc is not None
                    rc = poison_sess.proc.wait(timeout=5.0)
                    assert rc != 0, f"{name} ({transport}): expected non-zero exit on poison"

        print(f"PASS  {name:<22} transport={transport}")


def _build_go_example(example_dir: Path, output_bin: Path) -> None:
    output_bin.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["go", "build", "-o", str(output_bin), "."],
        cwd=str(example_dir),
        check=True,
    )


def _stage_plugin(example_dir: Path, scratch: Path) -> tuple[Path, Path]:
    plugin_dir = scratch / example_dir.name
    plugin_dir.mkdir()
    manifest = (example_dir / "spatial-plugin.toml").read_text(encoding="utf-8")
    metadata = tomllib.loads(manifest)
    entry = metadata["entry"]
    if EXE_SUFFIX and metadata["runtime"] in {"go", "rust"}:
        manifest = manifest.replace(json.dumps(entry), json.dumps(entry + EXE_SUFFIX), 1)
        entry += EXE_SUFFIX
    (plugin_dir / "spatial-plugin.toml").write_text(manifest, encoding="utf-8")
    return plugin_dir, plugin_dir / entry


def _build_rust_example(example_dir: Path, plugin_dir: Path, entry: Path, target_dir: Path) -> None:
    shutil.copytree(example_dir / "src", plugin_dir / "src")
    manifest = (example_dir / "Cargo.toml").read_text(encoding="utf-8")
    sdk_path = tomllib.loads(manifest)["dependencies"]["spatial_sdk"]["path"]
    absolute_sdk = (example_dir / sdk_path).resolve(strict=True)
    # Cargo puts the standalone package's lockfile next to its manifest.
    staged_manifest = plugin_dir / "Cargo.toml"
    staged_manifest.write_text(
        manifest.replace(json.dumps(sdk_path), json.dumps(str(absolute_sdk), ensure_ascii=False), 1),
        encoding="utf-8",
    )
    shutil.copyfile(VIEWER_DIR / "Cargo.lock", plugin_dir / "Cargo.lock")
    subprocess.run(
        ["cargo", "build", "--manifest-path", str(staged_manifest), "--target-dir", str(target_dir)],
        check=True,
    )
    entry.parent.mkdir()
    shutil.copy2(target_dir / "debug" / f"rust-conformance{EXE_SUFFIX}", entry)


def _resolve_host_bin(host_bin: Path | None) -> Path:
    if host_bin is None and (env_host := os.environ.get("SPATIAL_HOST_BIN")):
        host_bin = Path(env_host)
    if host_bin is not None:
        host_bin = host_bin.expanduser().resolve()
        if not host_bin.is_file():
            raise FileNotFoundError(f"spatial_host binary does not exist: {host_bin}")
        return host_bin

    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--manifest-path",
            str(VIEWER_DIR / "Cargo.toml"),
            "--bin",
            "spatial_host",
        ],
        check=True,
    )
    env_target = os.environ.get("CARGO_TARGET_DIR")
    target_dir = Path(env_target).resolve() if env_target else VIEWER_DIR / "target"
    return target_dir / "debug" / f"spatial_host{EXE_SUFFIX}"


def _check_host_catalog(port: int, token: str, plugins: dict[Path, str]) -> None:
    headers = {"X-Spatial-Token": token}
    expected = {path.resolve(): runtime for path, runtime in plugins.items()}
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as conn:
        deadline = time.monotonic() + 15
        while True:
            conn.request("GET", "/plugins", headers=headers)
            with conn.getresponse() as response:
                assert response.status == 200, f"GET /plugins returned HTTP {response.status}: {response.read()!r}"
                entries = {
                    Path(plugin["id"].removeprefix("path:")).resolve(): plugin
                    for plugin in json.load(response)["plugins"]
                    if plugin["id"].startswith("path:")
                }
            running = {
                plugin_id: plugin["runtime"]
                for plugin_id, plugin in entries.items()
                if plugin_id in expected and plugin["enabled"] and plugin["status"] == "running"
            }
            if running == expected:
                break
            if time.monotonic() >= deadline:
                statuses = {plugin_id: entries.get(plugin_id) for plugin_id in expected}
                raise AssertionError(f"spatial_host plugins did not start: {statuses!r}")
            time.sleep(0.05)

        images = {path.resolve() for path in (FIXTURES_DIR / "images").glob("*.jpg")}
        assert images, "no fixture images for spatial_host"
        conn.request(
            "POST",
            "/catalog/stream",
            body=json.dumps(
                {
                    "roots": sorted(map(str, images)),
                    "limit": len(images),
                    "client_capabilities": ["panel_layout_v2"],
                }
            ),
            headers={**headers, "Content-Type": "application/json"},
        )
        with conn.getresponse() as response:
            assert response.status == 200, f"POST /catalog/stream returned HTTP {response.status}: {response.read()!r}"
            assert response.headers.get_content_type() == "application/x-ndjson"
            deadline = time.monotonic() + 15
            for line in response:
                event = json.loads(line)
                assert event["kind"] not in {"error", "warning", "session_expired"}, event
                if event["kind"] == "snapshot" and event["complete"]:
                    points = event["projection"]["points"]
                    point_paths = {Path(point["path"]).resolve() for point in points}
                    assert len(points) == len(images) and point_paths == images, points
                    return
                if time.monotonic() >= deadline:
                    break
        raise AssertionError("no completed catalog snapshot from spatial_host")


def _run_host_smoke(host_bin: Path, scratch: Path, plugins: dict[Path, str]) -> None:
    token = secrets.token_hex(16)
    cmd = [
        str(host_bin),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--state-dir",
        str(scratch / "state"),
        "--token",
        token,
    ]
    for plugin_dir in plugins:
        cmd.extend(("--path-plugin", str(plugin_dir)))
    log_path = scratch / "spatial_host.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    failed = False
    try:
        deadline = time.monotonic() + 15
        prefix = "Spatial host listening on http://127.0.0.1:"
        while proc.poll() is None and time.monotonic() < deadline:
            output = log_path.read_text(encoding="utf-8", errors="replace")
            port, newline, _ = output.partition(prefix)[2].partition("\n")
            if newline:
                _check_host_catalog(int(port), token, plugins)
                break
            time.sleep(0.05)
        else:
            raise AssertionError(f"spatial_host failed to listen (exit status: {proc.poll()})")
    except Exception as exc:
        failed = True
        exc.add_note(log_path.read_text(encoding="utf-8", errors="replace"))
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            if not failed:
                raise
    if os.name != "nt":
        assert proc.returncode == 0, f"spatial_host exited with status {proc.returncode}"


def run_builtin_suite(transports: list[str], host_bin: Path | None = None) -> None:
    fixture_count = check_golden_fixtures()
    print(f"PASS  golden_frames          fixtures={fixture_count}")

    sdk_pythonpath = str(PYTHON_SDK_DIR / "src")
    py_env = {"PYTHONPATH": sdk_pythonpath}

    # 1. Packaged Python EXIF enricher (with synthetic EXIF & non-EXIF JPEGs)
    exif_dir = EXAMPLES_DIR / "python-exif"
    exif_venv_python = exif_dir / ".venv" / "bin" / "python"
    exif_cmd = [str(exif_venv_python) if exif_venv_python.exists() else sys.executable, "-B", "main.py"]
    run_plugin_conformance(
        name="python-exif",
        cmd=exif_cmd,
        plugin_dir=exif_dir,
        mode="exif",
        enricher_id="exif",
        layout_id="",
        transports=transports,
        run_cancel=False,
        run_poison=False,
        extra_env=None if exif_venv_python.exists() else py_env,
    )

    # 2. Full Python conformance plugin
    py_conf_dir = EXAMPLES_DIR / "python-conformance"
    sdk_venv_python = PYTHON_SDK_DIR / ".venv" / "bin" / "python"
    py_conf_cmd = [str(sdk_venv_python) if sdk_venv_python.exists() else sys.executable, "-B", "main.py"]
    run_plugin_conformance(
        name="python-conformance",
        cmd=py_conf_cmd,
        plugin_dir=py_conf_dir,
        mode="full",
        enricher_id="conformance",
        layout_id="conformance",
        transports=transports,
        run_cancel=True,
        run_poison=True,
        extra_env=None if sdk_venv_python.exists() else py_env,
    )

    with tempfile.TemporaryDirectory(prefix="spatial-conformance-") as build_dir:
        scratch = Path(build_dir)
        go_aspect_dir = EXAMPLES_DIR / "go-aspect"
        go_aspect_package, go_aspect_bin = _stage_plugin(go_aspect_dir, scratch)
        _build_go_example(go_aspect_dir, go_aspect_bin)
        run_plugin_conformance(
            name="go-aspect",
            cmd=[str(go_aspect_bin), "-conformance-hooks"],
            plugin_dir=go_aspect_dir,
            mode="enricher",
            enricher_id="aspect",
            layout_id="",
            transports=transports,
            run_cancel=True,
            run_poison=True,
        )

        go_conf_dir = EXAMPLES_DIR / "go-conformance"
        go_conf_bin = scratch / f"go-conformance{EXE_SUFFIX}"
        _build_go_example(go_conf_dir, go_conf_bin)
        run_plugin_conformance(
            name="go-conformance",
            cmd=[str(go_conf_bin)],
            plugin_dir=go_conf_dir,
            mode="full",
            enricher_id="conformance",
            layout_id="conformance",
            transports=transports,
            run_cancel=True,
            run_poison=True,
        )

        host = _resolve_host_bin(host_bin)
        luau_dir = EXAMPLES_DIR / "luau-warm-score"
        luau_package, luau_entry = _stage_plugin(luau_dir, scratch)
        shutil.copy2(luau_dir / luau_entry.name, luau_entry)
        run_plugin_conformance(
            name="luau-warm-score",
            cmd=[str(host), "--lua-worker", "--entry", luau_entry.name],
            plugin_dir=luau_package,
            mode="enricher",
            enricher_id="warm",
            layout_id="",
            transports=transports,
            run_cancel=False,
            run_poison=False,
            expected_score=("warm", 1.0),
        )

        rust_dir = EXAMPLES_DIR / "rust-conformance"
        rust_package, rust_bin = _stage_plugin(rust_dir, scratch)
        _build_rust_example(rust_dir, rust_package, rust_bin, scratch / "rust-target")
        run_plugin_conformance(
            name="rust-conformance",
            cmd=[str(rust_bin)],
            plugin_dir=rust_package,
            mode="full",
            enricher_id="conformance",
            layout_id="conformance",
            transports=transports,
            run_cancel=True,
            run_poison=True,
        )

        exif_package, exif_entry = _stage_plugin(exif_dir, scratch)
        shutil.copy2(exif_dir / exif_entry.name, exif_entry)
        shutil.copytree(
            PYTHON_SDK_DIR / "src" / "spatial_plugin",
            exif_package / "spatial_plugin",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        venv.create(exif_package / ".venv", symlinks=os.name != "nt", with_pip=False)
        _run_host_smoke(
            host,
            scratch,
            {rust_package: "rust", luau_package: "luau", exif_package: "python", go_aspect_package: "go"},
        )
        print("PASS  spatial_host           plugins=4 status=running snapshot=complete")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-language conformance runner for Mixed-Media-Spatial-Renderer plugins",
    )
    parser.add_argument(
        "--plugin-cmd",
        help="Shell command to spawn an external plugin executable (e.g. Rust or Lua worker)",
    )
    parser.add_argument(
        "--host-bin",
        type=Path,
        help="Prebuilt spatial_host binary for the packaged suite (also settable via SPATIAL_HOST_BIN)",
    )
    parser.add_argument(
        "--plugin-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory passed in SPATIAL_PLUGIN_DIR for --plugin-cmd",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "enricher", "exif"),
        default="full",
        help="Conformance test profile when using --plugin-cmd",
    )
    parser.add_argument("--enricher-id", default="conformance", help="Enricher id to invoke")
    parser.add_argument("--layout-id", default="conformance", help="Layout id to invoke")
    parser.add_argument(
        "--transport",
        choices=("both", "unix", "tcp"),
        default="both",
        help="Transport(s) to exercise",
    )
    parser.add_argument(
        "--skip-cancel",
        action="store_true",
        help="Skip $/cancelRequest test (for plugins without sleep_ms hook)",
    )
    parser.add_argument(
        "--skip-poison",
        action="store_true",
        help="Skip poison-item crash test (for plugins without poison sentinel)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    transports = ["unix", "tcp"] if args.transport == "both" else [args.transport]

    if args.plugin_cmd:
        check_golden_fixtures()
        plugin_dir = args.plugin_dir.resolve()
        cmd = shlex.split(args.plugin_cmd)
        if cmd:
            exe = Path(cmd[0])
            if (os.sep in cmd[0] or (os.altsep and os.altsep in cmd[0])) and exe.exists():
                cmd[0] = str(exe.absolute())
            for i in range(1, len(cmd)):
                candidate = Path(cmd[i])
                if not candidate.is_absolute() and not (plugin_dir / candidate).exists() and candidate.exists():
                    cmd[i] = str(candidate.absolute())
        run_plugin_conformance(
            name=Path(cmd[0]).name,
            cmd=cmd,
            plugin_dir=plugin_dir,
            mode=args.mode,
            enricher_id=args.enricher_id,
            layout_id=args.layout_id,
            transports=transports,
            run_cancel=not args.skip_cancel,
            run_poison=not args.skip_poison,
        )
    else:
        run_builtin_suite(transports, args.host_bin)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
