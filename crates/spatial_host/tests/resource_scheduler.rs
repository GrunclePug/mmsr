use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use spatial_api::SpatialApiClient;
use spatial_host::pkgmgr::PkgOptions;
use spatial_host::resources::{ResourceConfig, ResourceProbe};
use spatial_host::server::Host;
use spatial_plugin_protocol::{GpuVramSource, ResourceQueryResult};
use tiny_http::Server;

const TOKEN: &str = "resource-scheduler-test-token";

struct Harness {
    api: SpatialApiClient,
    server: Arc<Server>,
    done: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Harness {
    fn with_probe(state: &Path, plugins: Option<&Path>, probe: ResourceProbe) -> Self {
        let server = Arc::new(Server::http("127.0.0.1:0").unwrap());
        let address = server.server_addr().to_ip().unwrap();
        let host = Arc::new(
            Host::with_probe(
                TOKEN.into(),
                state,
                plugins,
                &[],
                PkgOptions::default(),
                probe,
            )
            .unwrap(),
        );
        let done = Arc::new(AtomicBool::new(false));
        let listening = server.clone();
        let stop = done.clone();
        let thread = thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                if let Ok(Some(request)) = listening.recv_timeout(Duration::from_millis(50)) {
                    let host = host.clone();
                    thread::spawn(move || {
                        let _ = host.handle(request, address);
                    });
                }
            }
        });
        let url = format!("http://{address}");
        Self {
            api: SpatialApiClient::new(&url).with_token(TOKEN),
            server,
            done,
            thread: Some(thread),
        }
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        self.server.unblock();
        self.thread.take().unwrap().join().unwrap();
    }
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn resources_endpoint_reports_probe_and_cli_override_wiring() {
    // 1. Direct Host::with_probe override reflects exact VRAM/headroom/RAM/CPU on GET /resources.
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    fs::create_dir(&plugins).unwrap();
    let probe = ResourceProbe::with_override(ResourceConfig {
        gpu_vram_mib: Some(8192),
        gpu_headroom_mib: Some(512),
        ram_mib: Some(16384),
        ram_headroom_mib: Some(1024),
        cpu_limit: Some(8),
    });
    let harness = Harness::with_probe(&scratch.path().join("state"), Some(&plugins), probe);
    let res: ResourceQueryResult = harness.api.fetch_resources_as().unwrap();
    assert_eq!(res.snapshot.gpu_vram_total_mib, Some(8192));
    assert_eq!(res.snapshot.gpu_vram_source, GpuVramSource::Override);
    assert_eq!(res.snapshot.gpu_headroom_mib, 512);
    assert_eq!(res.snapshot.ram_total_mib, Some(16384));
    assert_eq!(res.snapshot.ram_headroom_mib, 1024);
    assert_eq!(res.snapshot.cpu_limit, 8);
    drop(harness);

    // 2. Real `spatial_host` binary CLI flags `--gpu-vram-mib`, `--ram-mib`, `--cpu-limit`
    // reach `Host::with_resource_config(options.resources)` end-to-end.
    let cli_root = tempfile::tempdir().unwrap();
    let cli_plugins = cli_root.path().join("plugins");
    fs::create_dir(&cli_plugins).unwrap();
    let mut child = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_spatial_host"))
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--token",
                TOKEN,
                "--gpu-vram-mib",
                "6144",
                "--ram-mib",
                "12288",
                "--cpu-limit",
                "4",
                "--state-dir",
            ])
            .arg(cli_root.path().join("state"))
            .arg("--plugins-dir")
            .arg(&cli_plugins)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stderr = child.0.stderr.take().unwrap();
    let mut stderr = BufReader::new(stderr);
    let url = loop {
        let mut line = String::new();
        let n = stderr.read_line(&mut line).unwrap();
        assert!(
            n > 0,
            "spatial_host exited before printing listening banner"
        );
        if let Some(addr) = line.trim().strip_prefix("Spatial host listening on ") {
            break addr.to_owned();
        }
    };
    thread::spawn(move || std::io::copy(&mut stderr, &mut std::io::sink()));

    let api = SpatialApiClient::new(&url).with_token(TOKEN);
    let cli_res: ResourceQueryResult = api.fetch_resources_as().unwrap();
    assert_eq!(cli_res.snapshot.gpu_vram_total_mib, Some(6144));
    assert_eq!(cli_res.snapshot.gpu_vram_source, GpuVramSource::Override);
    assert_eq!(cli_res.snapshot.ram_total_mib, Some(12288));
    assert_eq!(cli_res.snapshot.cpu_limit, 4);
}

#[cfg(unix)]
mod unix_e2e {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::io::FromRawFd;
    use std::os::unix::net::UnixStream;
    use std::sync::{mpsc, Mutex};
    use std::time::Instant;

    use serde_json::{json, Value};
    use spatial_api::{
        CatalogStreamEvent, PluginStatus, ProjectionRequest, TaskControlAction, TaskControlRequest,
        ViewportRequest, CAPABILITY_ACTIVITY_EVENTS, CAPABILITY_GPU_YIELD_ACK, CAPABILITY_PANEL_V2,
        CAPABILITY_SESSION_SETTLEMENT, CAPABILITY_SESSION_VIEWPORT, CAPABILITY_TASK_QUEUE,
    };
    use spatial_plugin_protocol::content::methods::*;
    use spatial_plugin_protocol::{
        read_frame, write_json_rpc, FrameKind, LeaseState, MemoryBudget, PluginHelloResult,
        ResourceAcquireResult, ResourceAcquireStatus, ResourcePauseResult, ResourceReclaimResult,
        RpcId, RpcMessage, RpcRequest, RpcResponse, PROTOCOL_VERSION,
    };

    fn write_tiny_png(path: &Path) {
        const PNG: &[u8] = &[
            0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, b'I', b'H',
            b'D', b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0c, b'I', b'D', b'A', b'T', 0x08,
            0xd7, 0x63, 0xf8, 0xcf, 0xc0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d,
            0xb0, 0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
        ];
        fs::write(path, PNG).unwrap();
    }

    fn write_worker_plugin(plugins_dir: &Path, name: &str) {
        let dir = plugins_dir.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("spatial-plugin.toml"),
            format!(
                r#"schema_version = 1
id = "{name}"
name = "{name}"
version = "1.0.0"
host_api = "^1"
runtime = "rust"
entry = "worker"
default_enabled = true

[permissions]
gpu = true
"#
            ),
        )
        .unwrap();
        let exe = std::env::current_exe().unwrap();
        let escaped = exe.to_str().unwrap().replace('\'', "'\"'\"'");
        let launcher = dir.join("worker");
        fs::write(
            &launcher,
            format!("#!/bin/sh\nexec '{escaped}' --exact unix_e2e::scheduler_worker --nocapture\n"),
        )
        .unwrap();
        fs::set_permissions(launcher, fs::Permissions::from_mode(0o700)).unwrap();
    }

    fn append_event(data_dir: &Path, event: &Value) {
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(data_dir.join("events.jsonl"))
            .unwrap();
        writeln!(file, "{}", serde_json::to_string(event).unwrap()).unwrap();
    }

    fn write_atomic_json(path: &Path, value: &Value) {
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, serde_json::to_vec(value).unwrap()).unwrap();
        fs::rename(tmp, path).unwrap();
    }

    struct WorkerDriver {
        data_dir: std::path::PathBuf,
        next_cmd: u64,
    }

    impl WorkerDriver {
        fn new(state_dir: &Path, plugin_id: &str) -> Self {
            let id = spatial_plugin_protocol::CanonicalPluginId::parse(plugin_id).unwrap();
            let data_dir = state_dir.join("plugins").join(id.short_hash());
            fs::create_dir_all(&data_dir).unwrap();
            Self {
                data_dir,
                next_cmd: 1,
            }
        }

        fn send_rpc(&mut self, method: &str, params: Value) -> u64 {
            let id = self.next_cmd;
            self.next_cmd += 1;
            let cmd = json!({"kind": "rpc", "id": id, "method": method, "params": params});
            write_atomic_json(&self.data_dir.join(format!("cmd-{id}.json")), &cmd);
            id
        }

        fn crash(&mut self) {
            let id = self.next_cmd;
            self.next_cmd += 1;
            write_atomic_json(
                &self.data_dir.join(format!("cmd-{id}.json")),
                &json!({"kind": "crash"}),
            );
        }

        fn wait_reply(&self, id: u64, timeout: Duration) -> Value {
            let path = self.data_dir.join(format!("reply-{id}.json"));
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                if let Ok(bytes) = fs::read(&path) {
                    if let Ok(value) = serde_json::from_slice(&bytes) {
                        return value;
                    }
                }
                thread::sleep(Duration::from_millis(15));
            }
            panic!(
                "timed out waiting for reply-{id}.json in {:?}",
                self.data_dir
            );
        }

        fn wait_event(&self, timeout: Duration, pred: impl Fn(&Value) -> bool) -> Value {
            let path = self.data_dir.join("events.jsonl");
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                if let Ok(content) = fs::read_to_string(&path) {
                    for line in content.lines() {
                        if let Ok(val) = serde_json::from_str::<Value>(line) {
                            if pred(&val) {
                                return val;
                            }
                        }
                    }
                }
                thread::sleep(Duration::from_millis(15));
            }
            let raw = fs::read_to_string(&path).unwrap_or_default();
            panic!(
                "timed out waiting for event in {:?}; seen:\n{raw}",
                self.data_dir
            );
        }
    }

    fn wait_plugins_running(api: &SpatialApiClient, ids: &[&str]) {
        let deadline = Instant::now() + Duration::from_secs(8);
        loop {
            let list = api.list_plugins().unwrap();
            let all_ready = ids.iter().all(|id| {
                list.plugins
                    .iter()
                    .any(|p| p.id == *id && p.status == PluginStatus::Running)
            });
            if all_ready {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "plugins did not reach Running: {:?}",
                list.plugins
            );
            thread::sleep(Duration::from_millis(25));
        }
    }

    #[test]
    fn scheduler_worker() {
        let Ok(raw) = std::env::var("SPATIAL_HOST_FD") else {
            return;
        };
        let data_dir = std::path::PathBuf::from(std::env::var_os("SPATIAL_DATA_DIR").unwrap());
        fs::create_dir_all(&data_dir).unwrap();
        let mut reader = unsafe { UnixStream::from_raw_fd(raw.parse().unwrap()) };
        let writer = Arc::new(Mutex::new(reader.try_clone().unwrap()));
        let stop = Arc::new(AtomicBool::new(false));

        // Command-poller thread sends outbound host.* RPCs without ever blocking incoming requests.
        let cmd_writer = Arc::clone(&writer);
        let cmd_stop = Arc::clone(&stop);
        let cmd_dir = data_dir.clone();
        let cmd_thread = thread::spawn(move || {
            let mut seq = 1u64;
            while !cmd_stop.load(Ordering::Acquire) {
                let path = cmd_dir.join(format!("cmd-{seq}.json"));
                if let Ok(bytes) = fs::read(&path) {
                    if let Ok(cmd) = serde_json::from_slice::<Value>(&bytes) {
                        seq += 1;
                        if cmd["kind"] == "crash" {
                            std::process::exit(42);
                        }
                        let id = cmd["id"].as_u64().unwrap();
                        let method = cmd["method"].as_str().unwrap().to_owned();
                        let params = cmd["params"].clone();
                        let mut sock = cmd_writer.lock().unwrap();
                        let _ = write_json_rpc(
                            &mut *sock,
                            &RpcMessage::Request(RpcRequest::new(id, method, params)),
                        );
                    }
                } else {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        });

        let send_ok = |id: RpcId, value: Value| {
            let mut sock = writer.lock().unwrap();
            let _ = write_json_rpc(
                &mut *sock,
                &RpcMessage::Response(RpcResponse::ok(id, value)),
            );
        };

        let budget = MemoryBudget::default_plugin();
        while let Ok(Some(frame)) = read_frame(&mut reader, Some(&budget)) {
            if frame.kind != FrameKind::JsonRpc {
                continue;
            }
            let Ok(message) = frame.decode_json_rpc() else {
                continue;
            };
            match message {
                RpcMessage::Request(req) => match req.method.as_str() {
                    PLUGIN_HELLO => {
                        append_event(&data_dir, &json!({"event": "hello", "params": req.params}));
                        send_ok(
                            req.id,
                            json!({
                                "protocol_version": PROTOCOL_VERSION,
                                "plugin_version": "1.0.0",
                                "capabilities": ["resource_pause", "resource_reclaim"],
                            }),
                        );
                    }
                    PLUGIN_CONFIGURE => send_ok(req.id, Value::Null),
                    PLUGIN_HEALTH => send_ok(req.id, json!({"ok": true})),
                    PLUGIN_RESOURCE_RECLAIM => {
                        append_event(
                            &data_dir,
                            &json!({"event": "reclaim", "params": req.params}),
                        );
                        send_ok(
                            req.id,
                            json!({
                                "freed_vram_mib": 4000,
                                "freed_ram_mib": 0,
                                "retained_vram_mib": 0,
                                "retained_ram_mib": 0,
                            }),
                        );
                    }
                    PLUGIN_RESOURCE_PAUSE => {
                        append_event(&data_dir, &json!({"event": "pause", "params": req.params}));
                        send_ok(
                            req.id,
                            json!({
                                "paused": true,
                                "retained_vram_mib": 0,
                                "retained_ram_mib": 0,
                            }),
                        );
                    }
                    PLUGIN_SHUTDOWN => {
                        send_ok(req.id, Value::Null);
                        break;
                    }
                    _ => send_ok(req.id, Value::Null),
                },
                RpcMessage::Notification(note) => {
                    append_event(
                        &data_dir,
                        &json!({"event": "notification", "method": note.method, "params": note.params}),
                    );
                }
                RpcMessage::Response(resp) => {
                    let id = match &resp.id {
                        RpcId::Number(n) => n.to_string(),
                        RpcId::String(s) => s.clone(),
                    };
                    write_atomic_json(
                        &data_dir.join(format!("reply-{id}.json")),
                        &serde_json::to_value(&resp).unwrap(),
                    );
                }
            }
        }
        stop.store(true, Ordering::Release);
        let _ = cmd_thread.join();
    }

    #[test]
    fn multi_plugin_gpu_contention_reclaim_pause_resume_and_viewer_yield() {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        let media = scratch.path().join("media");
        fs::create_dir_all(&media).unwrap();
        write_tiny_png(&media.join("img.png"));
        write_worker_plugin(&plugins, "worker_a");
        write_worker_plugin(&plugins, "worker_b");

        // 8192 MiB GPU with 512 MiB headroom -> 7680 MiB usable VRAM.
        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(8192),
            gpu_headroom_mib: Some(512),
            ram_mib: Some(16384),
            ram_headroom_mib: Some(1024),
            cpu_limit: Some(8),
        });
        let harness = Harness::with_probe(&state, Some(&plugins), probe);
        wait_plugins_running(&harness.api, &["builtin:worker_a", "builtin:worker_b"]);

        let mut a = WorkerDriver::new(&state, "builtin:worker_a");
        let mut b = WorkerDriver::new(&state, "builtin:worker_b");

        // Verify host_capabilities passed in plugin.hello.
        let hello_a = a.wait_event(Duration::from_secs(3), |e| e["event"] == "hello");
        let host_caps = hello_a["params"]["host_capabilities"]
            .as_array()
            .expect("host_capabilities array");
        assert!(host_caps.iter().any(|c| c == "resource_scheduler_v1"));
        assert!(host_caps.iter().any(|c| c == "reactive_sessions_v1"));

        // --- Stage 1: Idle cache reclaim ---
        let id = a.send_rpc(
            HOST_RESOURCE_ACQUIRE,
            json!({
                "demand": {"vram_mib": 4000, "ram_mib": 512, "cpu_slots": 1},
                "priority": "background",
                "yieldable": true,
                "label": "a-idle-cache",
            }),
        );
        let res_a: ResourceAcquireResult =
            serde_json::from_value(a.wait_reply(id, Duration::from_secs(5))["result"].clone())
                .unwrap();
        assert_eq!(res_a.status, ResourceAcquireStatus::Granted);
        let lease_a1 = res_a.lease_id.unwrap();

        let id = a.send_rpc(
            HOST_RESOURCE_RELEASE,
            json!({"lease_id": lease_a1, "retained_vram_mib": 4000, "retained_ram_mib": 0}),
        );
        assert!(
            a.wait_reply(id, Duration::from_secs(5))["result"]["released"]
                .as_bool()
                .unwrap()
        );

        // B requests 5000 MiB (4000 retained + 5000 > 7680) -> Stage 1 reclaims A's idle cache.
        let id = b.send_rpc(
            HOST_RESOURCE_ACQUIRE,
            json!({
                "demand": {"vram_mib": 5000, "ram_mib": 512, "cpu_slots": 1},
                "priority": "active",
                "yieldable": false,
                "label": "b-after-reclaim",
            }),
        );
        a.wait_event(Duration::from_secs(5), |e| e["event"] == "reclaim");
        let res_b1: ResourceAcquireResult =
            serde_json::from_value(b.wait_reply(id, Duration::from_secs(5))["result"].clone())
                .unwrap();
        assert_eq!(res_b1.status, ResourceAcquireStatus::Granted);
        assert!(
            res_b1.reclaimed.iter().any(|p| p == "builtin:worker_a"),
            "expected worker_a in reclaimed: {:?}",
            res_b1.reclaimed
        );
        let lease_b1 = res_b1.lease_id.unwrap();

        let id = b.send_rpc(HOST_RESOURCE_RELEASE, json!({"lease_id": lease_b1}));
        assert!(
            b.wait_reply(id, Duration::from_secs(5))["result"]["released"]
                .as_bool()
                .unwrap()
        );

        // --- Stage 2: Priority preemption (pause background victim, auto-resume after release) ---
        let id = a.send_rpc(
            HOST_RESOURCE_ACQUIRE,
            json!({
                "demand": {"vram_mib": 5000, "ram_mib": 512, "cpu_slots": 1},
                "priority": "background",
                "yieldable": true,
                "label": "a-bg-job",
            }),
        );
        let res_a2: ResourceAcquireResult =
            serde_json::from_value(a.wait_reply(id, Duration::from_secs(5))["result"].clone())
                .unwrap();
        assert_eq!(res_a2.status, ResourceAcquireStatus::Granted);
        let lease_a2 = res_a2.lease_id.unwrap();

        let id = b.send_rpc(
            HOST_RESOURCE_ACQUIRE,
            json!({
                "demand": {"vram_mib": 5000, "ram_mib": 512, "cpu_slots": 1},
                "priority": "active",
                "yieldable": false,
                "label": "b-active-job",
            }),
        );
        a.wait_event(Duration::from_secs(5), |e| e["event"] == "pause");
        let res_b2: ResourceAcquireResult =
            serde_json::from_value(b.wait_reply(id, Duration::from_secs(5))["result"].clone())
                .unwrap();
        assert_eq!(res_b2.status, ResourceAcquireStatus::Granted);
        assert!(
            res_b2.preempted.iter().any(|p| p == "builtin:worker_a"),
            "expected worker_a in preempted: {:?}",
            res_b2.preempted
        );
        let lease_b2 = res_b2.lease_id.unwrap();

        // Check GET /resources reflects active lease for worker_b and paused lease for worker_a.
        let snap: ResourceQueryResult = harness.api.fetch_resources_as().unwrap();
        assert!(snap
            .snapshot
            .active_leases
            .iter()
            .any(|l| l.plugin_id == "builtin:worker_b" && l.state == LeaseState::Active));
        assert!(snap
            .snapshot
            .active_leases
            .iter()
            .any(|l| l.plugin_id == "builtin:worker_a" && l.state == LeaseState::Paused));

        // Test host.resource_renew, host.resource_update, and host.resource_snapshot alias on B.
        let renew_id = b.send_rpc(
            HOST_RESOURCE_RENEW,
            json!({"lease_id": lease_b2, "ttl_ms": 60_000}),
        );
        assert!(
            b.wait_reply(renew_id, Duration::from_secs(5))["result"]["ok"]
                .as_bool()
                .unwrap()
        );
        let upd_id = b.send_rpc(
            HOST_RESOURCE_UPDATE,
            json!({
                "lease_id": lease_b2,
                "demand": {"vram_mib": 4800, "ram_mib": 512, "cpu_slots": 1},
            }),
        );
        let upd_res: ResourceAcquireResult =
            serde_json::from_value(b.wait_reply(upd_id, Duration::from_secs(5))["result"].clone())
                .unwrap();
        assert_eq!(upd_res.status, ResourceAcquireStatus::Granted);
        let snap_rpc_id = b.send_rpc("host.resource_snapshot", json!({}));
        let snap_rpc: ResourceQueryResult = serde_json::from_value(
            b.wait_reply(snap_rpc_id, Duration::from_secs(5))["result"].clone(),
        )
        .unwrap();
        assert_eq!(snap_rpc.snapshot.gpu_vram_total_mib, Some(8192));

        // Releasing B automatically resumes A via plugin.resource_resume.
        let rel_b2 = b.send_rpc(HOST_RESOURCE_RELEASE, json!({"lease_id": lease_b2}));
        assert!(
            b.wait_reply(rel_b2, Duration::from_secs(5))["result"]["released"]
                .as_bool()
                .unwrap()
        );
        a.wait_event(Duration::from_secs(5), |e| {
            e["event"] == "notification" && e["method"] == PLUGIN_RESOURCE_RESUME
        });

        let rel_a2 = a.send_rpc(HOST_RESOURCE_RELEASE, json!({"lease_id": lease_a2}));
        assert!(
            a.wait_reply(rel_a2, Duration::from_secs(5))["result"]["released"]
                .as_bool()
                .unwrap()
        );

        // --- Stage 3: Viewer yield + viewer_load-before-acknowledge ordering + Resource HUD ---
        let api_for_stream = harness.api.clone();
        let media_str = media.to_string_lossy().into_owned();
        let (event_tx, event_rx) = mpsc::channel();
        let stream_stop = Arc::new(AtomicBool::new(false));
        let stream_stop_bg = Arc::clone(&stream_stop);
        let stream_thread = thread::spawn(move || {
            let req = ProjectionRequest::new(100)
                .with_roots(vec![media_str])
                .with_client_capabilities(vec![
                    CAPABILITY_PANEL_V2.into(),
                    CAPABILITY_SESSION_SETTLEMENT.into(),
                    CAPABILITY_SESSION_VIEWPORT.into(),
                    CAPABILITY_ACTIVITY_EVENTS.into(),
                    CAPABILITY_GPU_YIELD_ACK.into(),
                    CAPABILITY_TASK_QUEUE.into(),
                ]);
            let _ = api_for_stream.stream_catalog(&req, |ev| {
                let _ = event_tx.send(ev);
                !stream_stop_bg.load(Ordering::Acquire)
            });
        });

        // Wait for Snapshot to capture session_id, stream_epoch, coord_revision.
        let (session_id, stream_epoch, coord_revision) = {
            let deadline = Instant::now() + Duration::from_secs(8);
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let ev = event_rx
                    .recv_timeout(remaining)
                    .expect("expected initial Snapshot");
                if let CatalogStreamEvent::Snapshot {
                    session_id: Some(sid),
                    stream_epoch,
                    coord_revision,
                    ..
                } = ev
                {
                    break (sid, stream_epoch, coord_revision);
                }
            }
        };

        // Report viewer committed 4096 MiB VRAM with lend_gpu = true.
        let mib = 1024u64 * 1024;
        harness
            .api
            .viewport(&ViewportRequest {
                session_id: session_id.clone(),
                stream_epoch,
                coord_revision,
                active: true,
                effective_budget_bytes: 4096 * mib,
                committed_vram_bytes: Some(4096 * mib),
                lend_gpu: true,
                ..ViewportRequest::default()
            })
            .unwrap();

        // Wait until GET /resources sees viewer_vram_mib == 4096.
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            let res: ResourceQueryResult = harness.api.fetch_resources_as().unwrap();
            if res.snapshot.viewer_vram_mib == 4096 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "viewer_vram_mib did not update: {:?}",
                res.snapshot
            );
            thread::sleep(Duration::from_millis(20));
        }

        // Now worker_b asks for 5000 MiB (4096 + 5000 > 7680 -> Stage 3 Viewer Yield!).
        let acq_b3 = b.send_rpc(
            HOST_RESOURCE_ACQUIRE,
            json!({
                "demand": {"vram_mib": 5000, "ram_mib": 256, "cpu_slots": 1},
                "priority": "active",
                "yieldable": false,
                "label": "b-needs-viewer-yield",
                "session_id": session_id,
                "viewer_yield": "if_needed",
            }),
        );

        // Wait for Activity stream event carrying yield seq, evict_to_mib, and HUD resources.
        let (yield_seq, evict_to_mib) = {
            let deadline = Instant::now() + Duration::from_secs(8);
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let ev = event_rx
                    .recv_timeout(remaining)
                    .expect("expected Activity with evict_to_mib");
                if let CatalogStreamEvent::Activity {
                    seq,
                    local_gpu_shared,
                    evict_to_mib: Some(evict),
                    tasks,
                    ..
                } = ev
                {
                    assert!(local_gpu_shared);
                    assert!(evict <= 2680, "evict_to_mib too high: {evict}");
                    assert!(
                        tasks.as_ref().and_then(|t| t.resources.as_ref()).is_some(),
                        "expected Resource HUD snapshot on Activity.tasks.resources"
                    );
                    break (seq, evict);
                }
            }
        };

        // Send a SINGLE POST /viewport lowering committed VRAM AND acknowledging yield_ack_seq!
        // Because session.rs applies viewer_load_with_vram BEFORE acknowledge(yield_ack_seq),
        // worker_b's acquire must immediately succeed with viewer_yielded == true.
        harness
            .api
            .viewport(&ViewportRequest {
                session_id: session_id.clone(),
                stream_epoch,
                coord_revision,
                active: true,
                yielded: true,
                yield_ack_seq: yield_seq,
                effective_budget_bytes: u64::from(evict_to_mib) * mib,
                committed_vram_bytes: Some(u64::from(evict_to_mib) * mib),
                lend_gpu: true,
                ..ViewportRequest::default()
            })
            .unwrap();

        let res_b3: ResourceAcquireResult =
            serde_json::from_value(b.wait_reply(acq_b3, Duration::from_secs(5))["result"].clone())
                .unwrap();
        assert_eq!(res_b3.status, ResourceAcquireStatus::Granted);
        assert!(
            res_b3.viewer_yielded,
            "expected viewer_yielded=true, got {res_b3:?}"
        );
        let lease_b3 = res_b3.lease_id.unwrap();

        // Exercise POST /tasks/control cleanly (unknown task returns structured error).
        let ctrl_err = harness.api.control_task(&TaskControlRequest {
            session_id: session_id.clone(),
            task_id: "nonexistent-task".into(),
            action: TaskControlAction::Pause,
        });
        assert!(ctrl_err.is_err());

        let _ = b.send_rpc(HOST_RESOURCE_RELEASE, json!({"lease_id": lease_b3}));
        stream_stop.store(true, Ordering::Release);
        let _ = stream_thread.join();
    }

    #[test]
    fn worker_crash_evicts_gpu_leases_and_unblocks_waiter() {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        write_worker_plugin(&plugins, "holder");
        write_worker_plugin(&plugins, "waiter");

        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(8192),
            gpu_headroom_mib: Some(512),
            ram_mib: Some(16384),
            ram_headroom_mib: Some(1024),
            cpu_limit: Some(8),
        });
        let harness = Harness::with_probe(&state, Some(&plugins), probe);
        wait_plugins_running(&harness.api, &["builtin:holder", "builtin:waiter"]);

        let mut holder = WorkerDriver::new(&state, "builtin:holder");
        let mut waiter = WorkerDriver::new(&state, "builtin:waiter");

        // Holder grabs 6000 MiB non-yieldable Active lease.
        let acq_h = holder.send_rpc(
            HOST_RESOURCE_ACQUIRE,
            json!({
                "demand": {"vram_mib": 6000, "ram_mib": 256, "cpu_slots": 1},
                "priority": "active",
                "yieldable": false,
                "label": "holder-lease",
            }),
        );
        let res_h: ResourceAcquireResult = serde_json::from_value(
            holder.wait_reply(acq_h, Duration::from_secs(5))["result"].clone(),
        )
        .unwrap();
        assert_eq!(res_h.status, ResourceAcquireStatus::Granted);

        // Waiter asks for 5000 MiB (6000 + 5000 > 7680) and blocks in the waiter queue.
        let acq_w = waiter.send_rpc(
            HOST_RESOURCE_ACQUIRE,
            json!({
                "demand": {"vram_mib": 5000, "ram_mib": 256, "cpu_slots": 1},
                "priority": "active",
                "yieldable": false,
                "label": "waiter-lease",
                "wait_timeout_ms": 10_000,
            }),
        );

        // Give waiter a brief beat to register in the broker queue, then crash holder!
        thread::sleep(Duration::from_millis(120));
        holder.crash();

        // Supervisor reset() calls evict_plugin_resources -> waiter is granted immediately!
        let res_w: ResourceAcquireResult = serde_json::from_value(
            waiter.wait_reply(acq_w, Duration::from_secs(6))["result"].clone(),
        )
        .unwrap();
        assert_eq!(res_w.status, ResourceAcquireStatus::Granted);

        let snap: ResourceQueryResult = harness.api.fetch_resources_as().unwrap();
        assert!(
            snap.snapshot
                .active_leases
                .iter()
                .all(|l| l.plugin_id != "builtin:holder"),
            "crashed worker lease must be evicted: {:?}",
            snap.snapshot.active_leases
        );
        assert!(snap
            .snapshot
            .active_leases
            .iter()
            .any(|l| l.plugin_id == "builtin:waiter"));
    }

    #[test]
    fn embeddings_plugin_advertises_and_handles_resource_control_rpcs() {
        // Keep the absent daemon socket private and short enough for Unix sockets.
        let daemon_dir = tempfile::tempdir_in("/tmp").unwrap();
        let daemon_socket = daemon_dir.path().join("media-index.sock");
        let (mut host, peer) = UnixStream::pair().unwrap();
        host.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let reader = peer.try_clone().unwrap();
        let server_thread = thread::spawn(move || {
            spatial_plugin_embeddings::server().run_over_streams(reader, peer)
        });

        let send_req = |sock: &mut UnixStream, id: u64, method: &str, params: Value| {
            write_json_rpc(
                sock,
                &RpcMessage::Request(RpcRequest::new(id, method, params)),
            )
            .unwrap();
        };
        let recv_ok = |sock: &mut UnixStream, expected_id: u64| -> Value {
            let budget = MemoryBudget::default_plugin();
            loop {
                let frame = read_frame(sock, Some(&budget)).unwrap().unwrap();
                if frame.kind != FrameKind::JsonRpc {
                    continue;
                }
                if let RpcMessage::Response(resp) = frame.decode_json_rpc().unwrap() {
                    assert_eq!(resp.id, RpcId::Number(expected_id));
                    assert!(
                        resp.error.is_none(),
                        "unexpected RPC error: {:?}",
                        resp.error
                    );
                    return resp.result.unwrap_or(Value::Null);
                }
            }
        };

        send_req(
            &mut host,
            1,
            PLUGIN_HELLO,
            json!({
                "protocol_version": PROTOCOL_VERSION,
                "host_version": "1",
                "plugin_id": "builtin:embeddings",
                "alias": "embeddings",
                "data_dir": "",
                "host_capabilities": ["resource_scheduler_v1", "reactive_sessions_v1"],
            }),
        );
        let hello: PluginHelloResult = serde_json::from_value(recv_ok(&mut host, 1)).unwrap();
        for cap in ["layout_unproject", "resource_pause", "resource_reclaim"] {
            assert!(
                hello.capabilities.iter().any(|c| c == cap),
                "embeddings missing capability {cap}: {:?}",
                hello.capabilities
            );
        }

        send_req(
            &mut host,
            2,
            PLUGIN_CONFIGURE,
            json!({"config_rev": 1, "settings": {"socket_path": daemon_socket}}),
        );
        recv_ok(&mut host, 2);

        let pause = |sock: &mut UnixStream, id, seq| -> ResourcePauseResult {
            send_req(
                sock,
                id,
                PLUGIN_RESOURCE_PAUSE,
                json!({"seq": seq, "lease_ids": [], "reason": "preempt"}),
            );
            serde_json::from_value(recv_ok(sock, id)).unwrap()
        };
        let paused = pause(&mut host, 3, 2);
        assert!(paused.paused, "{paused:?}");
        assert_eq!(paused.retained_vram_mib, 0);

        // An older pause request reports the current state without changing it.
        assert!(pause(&mut host, 4, 1).paused);
        write_json_rpc(
            &mut host,
            &RpcMessage::Notification(spatial_plugin_protocol::RpcNotification::new(
                PLUGIN_RESOURCE_RESUME,
                json!({"seq": 2, "lease_ids": []}),
            )),
        )
        .unwrap();
        assert!(!pause(&mut host, 5, 1).paused);

        send_req(
            &mut host,
            6,
            PLUGIN_RESOURCE_RECLAIM,
            json!({"target_vram_mib": 1024, "gpu_index": 0}),
        );
        let reclaimed: ResourceReclaimResult =
            serde_json::from_value(recv_ok(&mut host, 6)).unwrap();
        assert_eq!(reclaimed.released_vram_mib, 0);
        assert_eq!(reclaimed.retained_vram_mib, 0);

        send_req(&mut host, 7, PLUGIN_SHUTDOWN, Value::Null);
        recv_ok(&mut host, 7);
        server_thread.join().unwrap().unwrap();
    }
}
