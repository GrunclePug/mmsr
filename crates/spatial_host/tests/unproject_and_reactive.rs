#![cfg(unix)]

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::FromRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex, OnceLock,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use spatial_api::{
    CatalogStreamEvent, ControlValue, ControlValues, PluginStatus, PointStatus, ProjectionRequest,
    SourceApprovalDecision, SourceApprovalSubmit, SpatialApiClient, TaskControlAction,
    TaskControlRequest, ViewportRequest, ViewportTrigger, CAPABILITY_ACTIVITY_EVENTS,
    CAPABILITY_DELTA_STREAM, CAPABILITY_PANEL_V2, CAPABILITY_POINT_KEYS,
    CAPABILITY_SESSION_SETTLEMENT, CAPABILITY_SESSION_VIEWPORT, CAPABILITY_TASK_QUEUE,
};
use spatial_host::composer::LAYOUT;
use spatial_host::server::Host;
use spatial_plugin_protocol::content::methods::*;
use spatial_plugin_protocol::{
    read_frame, write_json_rpc, CanonicalPluginId, ChannelPublishResult, EnsureLocalSourceResult,
    FrameKind, LayoutUnprojectResult, MemoryBudget, RpcError, RpcId, RpcMessage, RpcNotification,
    RpcRequest, RpcResponse, SessionPointsRemoveResult, SessionPointsUpsertResult,
    PROTOCOL_VERSION,
};
use tiny_http::Server;

const TOKEN: &str = "reactive-e2e-test-token";
const DIMENSIONS_MANIFEST: &str = include_str!("../../../plugins/dimensions/spatial-plugin.toml");
const EMBEDDINGS_MANIFEST: &str = include_str!("../../../plugins/embeddings/spatial-plugin.toml");

struct Harness {
    api: SpatialApiClient,
    host: Arc<Host>,
    server: Arc<Server>,
    done: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Harness {
    fn new(state: &Path, plugins: Option<&Path>) -> Self {
        let server = Arc::new(Server::http("127.0.0.1:0").unwrap());
        let address = server.server_addr().to_ip().unwrap();
        let host = Arc::new(Host::new(TOKEN.into(), state, plugins, &[]).unwrap());
        let done = Arc::new(AtomicBool::new(false));
        let listening = server.clone();
        let stop = done.clone();
        let serve_host = host.clone();
        let thread = thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                if let Ok(Some(request)) = listening.recv_timeout(Duration::from_millis(50)) {
                    let host = serve_host.clone();
                    thread::spawn(move || {
                        let _ = host.handle(request, address);
                    });
                }
            }
        });
        let url = format!("http://{address}");
        Self {
            api: SpatialApiClient::new(&url).with_token(TOKEN),
            host,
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

fn write_gif(path: &Path, width: u8, height: u8) {
    let mut gif = b"GIF89a\x00\x00\x00\x00\x00\x00\x00".to_vec();
    gif[6] = width;
    gif[8] = height;
    fs::write(path, gif).unwrap();
}

fn write_tiny_png(path: &Path) {
    const PNG: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0c, b'I', b'D', b'A', b'T', 0x08, 0xd7, 0x63, 0xf8,
        0xcf, 0xc0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0, 0x00, 0x00, 0x00,
        0x00, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
    ];
    fs::write(path, PNG).unwrap();
}

fn ensure_dimensions_binary() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let profile_dir = Path::new(env!("CARGO_BIN_EXE_spatial_host"))
            .parent()
            .unwrap();
        let filename = format!("spatial-plugin-dimensions{}", std::env::consts::EXE_SUFFIX);
        let target = profile_dir.join(&filename);
        if target.is_file() {
            return target;
        }
        let mut cargo = Command::new(env!("CARGO"));
        cargo
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .args(["build", "--locked", "-p", "spatial-plugin-dimensions"])
            .arg("--target-dir")
            .arg(profile_dir.parent().unwrap());
        match profile_dir.file_name().unwrap().to_str().unwrap() {
            "debug" => {}
            profile => {
                cargo.args(["--profile", profile]);
            }
        }
        assert!(cargo.status().unwrap().success());
        assert!(target.is_file());
        target
    })
    .clone()
}

fn install_bundled_dimensions(plugins_dir: &Path) {
    let bin = ensure_dimensions_binary();
    let dir = plugins_dir.join("dimensions");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("spatial-plugin.toml"), DIMENSIONS_MANIFEST).unwrap();
    let dest = dir.join(format!(
        "spatial-plugin-dimensions{}",
        std::env::consts::EXE_SUFFIX
    ));
    fs::copy(bin, dest).unwrap();
}

fn install_inprocess_embeddings(plugins_dir: &Path) {
    let dir = plugins_dir.join("embeddings");
    fs::create_dir_all(&dir).unwrap();
    let manifest = EMBEDDINGS_MANIFEST.replace(
        "entry = \"spatial-plugin-embeddings\"",
        "entry = \"worker\"",
    );
    fs::write(dir.join("spatial-plugin.toml"), manifest).unwrap();
    write_launcher(&dir, "embeddings_worker");
}

fn write_launcher(plugin_dir: &Path, test_fn: &str) {
    let exe = std::env::current_exe().unwrap();
    let escaped = exe.to_str().unwrap().replace('\'', "'\"'\"'");
    let launcher = plugin_dir.join("worker");
    fs::write(
        &launcher,
        format!("#!/bin/sh\nexec '{escaped}' --exact {test_fn} --nocapture\n"),
    )
    .unwrap();
    fs::set_permissions(launcher, fs::Permissions::from_mode(0o700)).unwrap();
}

fn write_worker_plugin(plugins_dir: &Path, name: &str, extra_toml: &str) {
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
{extra_toml}
"#
        ),
    )
    .unwrap();
    write_launcher(&dir, "reactive_worker");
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
    data_dir: PathBuf,
    next_cmd: u64,
}

impl WorkerDriver {
    fn new(state_dir: &Path, plugin_id: &str) -> Self {
        let id = CanonicalPluginId::parse(plugin_id).unwrap();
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
        write_atomic_json(
            &self.data_dir.join(format!("cmd-{id}.json")),
            &json!({"kind": "rpc", "id": id, "method": method, "params": params}),
        );
        id
    }

    fn send_notify(&mut self, method: &str, params: Value) {
        let id = self.next_cmd;
        self.next_cmd += 1;
        write_atomic_json(
            &self.data_dir.join(format!("cmd-{id}.json")),
            &json!({"kind": "notify", "method": method, "params": params}),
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

    fn events(&self) -> Vec<Value> {
        let path = self.data_dir.join("events.jsonl");
        let Ok(content) = fs::read_to_string(&path) else {
            return Vec::new();
        };
        content
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .collect()
    }

    fn wait_event(&self, timeout: Duration, pred: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            for ev in self.events() {
                if pred(&ev) {
                    return ev;
                }
            }
            thread::sleep(Duration::from_millis(15));
        }
        let raw = fs::read_to_string(self.data_dir.join("events.jsonl")).unwrap_or_default();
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

struct StreamSession {
    rx: mpsc::Receiver<CatalogStreamEvent>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl StreamSession {
    fn open(api: &SpatialApiClient, request: ProjectionRequest) -> Self {
        let api = api.clone();
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            let _ = api.stream_catalog(&request, |event| {
                let _ = tx.send(event);
                !stop_bg.load(Ordering::Acquire)
            });
        });
        Self {
            rx,
            stop,
            thread: Some(thread),
        }
    }

    fn wait_event(
        &self,
        timeout: Duration,
        mut pred: impl FnMut(&CatalogStreamEvent) -> bool,
    ) -> CatalogStreamEvent {
        let deadline = Instant::now() + timeout;
        let mut seen = Vec::new();
        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            match self
                .rx
                .recv_timeout(remaining.min(Duration::from_millis(100)))
            {
                Ok(ev) => {
                    if pred(&ev) {
                        return ev;
                    }
                    seen.push(format!("{ev:?}"));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        panic!(
            "timed out waiting for stream event; seen {} events:\n{}",
            seen.len(),
            seen.join("\n")
        );
    }
}

impl Drop for StreamSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// A session whose dimensions layout has placed every item.
struct Placed {
    session_id: String,
    stream_epoch: u64,
    coord_revision: u64,
}

/// Waits until the initial load is complete and the dimensions layout places
/// all `count` items with real facet values on every active axis (at least two).
///
/// `complete` alone is not enough. It does not wait for image probes, so it
/// can arrive while the layout still falls back to a grid or while an unprobed
/// item still carries `"(unset)"`. When the last probe lands, the layout can
/// pick new default axes and advance `coord_revision`, making any revision read
/// earlier stale.
fn wait_dimensions_placed(stream: &StreamSession, count: usize) -> Placed {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut session_id = None;
    let mut current = (0, 0);
    let mut complete = false;
    // Each point's axis labels, by point key, as the stream last showed them.
    let mut labels: HashMap<String, [Option<String>; 3]> = HashMap::new();
    let has_value = |label: &Option<String>| label.as_deref().is_some_and(|text| text != "(unset)");
    let placed = |labels: &HashMap<String, [Option<String>; 3]>| {
        labels.len() == count
            && labels.values().all(|labels| {
                has_value(&labels[0])
                    && has_value(&labels[1])
                    && labels[2].as_deref() != Some("(unset)")
            })
    };
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            !remaining.is_zero(),
            "the dimensions layout did not place all {count} items: {labels:?}"
        );
        match stream.wait_event(remaining, |_| true) {
            CatalogStreamEvent::Snapshot {
                session_id: sid,
                stream_epoch,
                coord_revision,
                projection,
                complete: snapshot_complete,
                ..
            } => {
                session_id = sid.or(session_id);
                current = (stream_epoch, coord_revision);
                complete = snapshot_complete;
                labels = projection
                    .points
                    .into_iter()
                    .map(|point| {
                        let key = point.point_key.expect("points carry keys");
                        (key, point.coordinate_labels)
                    })
                    .collect();
            }
            CatalogStreamEvent::Delta {
                session_id: sid,
                stream_epoch,
                coord_revision,
                upserts,
                removals,
                complete: delta_complete,
                ..
            } => {
                session_id.get_or_insert(sid);
                current = (stream_epoch, coord_revision);
                complete |= delta_complete == Some(true);
                for key in removals {
                    labels.remove(&key);
                }
                for point in upserts {
                    let key = point.point_key.expect("upserts carry keys");
                    labels.insert(key, point.coordinate_labels);
                }
            }
            _ => {}
        }
        if complete && placed(&labels) {
            let (stream_epoch, coord_revision) = current;
            return Placed {
                session_id: session_id.expect("a snapshot names the session"),
                stream_epoch,
                coord_revision,
            };
        }
    }
}

#[test]
fn embeddings_worker() {
    if std::env::var("SPATIAL_HOST_FD").is_err() {
        return;
    }
    spatial_plugin_embeddings::server().run().unwrap();
}

#[test]
fn reactive_worker() {
    let Ok(raw) = std::env::var("SPATIAL_HOST_FD") else {
        return;
    };
    let alias = std::env::var("SPATIAL_PLUGIN_ALIAS").unwrap();
    let data_dir = PathBuf::from(std::env::var_os("SPATIAL_DATA_DIR").unwrap());
    fs::create_dir_all(&data_dir).unwrap();
    let mut reader = unsafe { UnixStream::from_raw_fd(raw.parse().unwrap()) };
    let writer = Arc::new(Mutex::new(reader.try_clone().unwrap()));
    let stop = Arc::new(AtomicBool::new(false));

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
                    let method = cmd["method"].as_str().unwrap().to_owned();
                    let params = cmd["params"].clone();
                    let mut sock = cmd_writer.lock().unwrap();
                    if cmd["kind"] == "notify" {
                        let _ = write_json_rpc(
                            &mut *sock,
                            &RpcMessage::Notification(RpcNotification::new(method, params)),
                        );
                    } else {
                        let id = cmd["id"].as_u64().unwrap();
                        let _ = write_json_rpc(
                            &mut *sock,
                            &RpcMessage::Request(RpcRequest::new(id, method, params)),
                        );
                    }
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
                    let mut caps = vec!["reactive", "channels"];
                    if alias == "seq_layout" || alias == "hold_layout" {
                        caps.push("layout");
                        caps.push("layout_unproject");
                    } else if alias == "no_unproj" {
                        caps.push("layout");
                    }
                    if alias == "mock_enricher" {
                        caps.push("enricher");
                    }
                    send_ok(
                        req.id,
                        json!({
                            "protocol_version": PROTOCOL_VERSION,
                            "plugin_version": "1.0.0",
                            "capabilities": caps,
                        }),
                    );
                }
                PLUGIN_CONFIGURE => send_ok(req.id, Value::Null),
                PLUGIN_HEALTH => send_ok(req.id, json!({"ok": true})),
                ENRICH_BATCH => {
                    append_event(
                        &data_dir,
                        &json!({"event": "enrich_batch", "params": req.params}),
                    );
                    let items: Vec<Value> = req.params["items"]
                        .as_array()
                        .unwrap_or(&Vec::new())
                        .iter()
                        .map(|item| {
                            json!({
                                "item_id": item["item_id"],
                                "status": "done",
                                "facets": {"mock.seen": "yes"},
                            })
                        })
                        .collect();
                    send_ok(req.id, json!({"results": items}));
                }
                LAYOUT_PROJECT => {
                    append_event(
                        &data_dir,
                        &json!({"event": "layout_project", "params": req.params}),
                    );
                    let seq = req.params["projection_seq"].as_u64().unwrap_or(0);
                    let offset = req.params["offset"].as_u64().unwrap_or(0) as usize;
                    let limit = req.params["limit"].as_u64().unwrap_or(100) as usize;
                    let ids = req.params["item_ids"]
                        .as_array()
                        .cloned()
                        .unwrap_or_default();
                    let points: Vec<Value> = ids
                        .iter()
                        .enumerate()
                        .skip(offset)
                        .take(limit)
                        .map(|(i, id)| json!({"item_id": id, "position": [i as f32, 0.0, 0.0]}))
                        .collect();
                    send_ok(
                        req.id,
                        json!({
                            "frame_id": format!("seq-frame-{seq}"),
                            "points": points,
                            "summary": format!("seq {seq}"),
                        }),
                    );
                }
                LAYOUT_UNPROJECT => {
                    append_event(
                        &data_dir,
                        &json!({"event": "layout_unproject", "params": req.params}),
                    );
                    let frame_id = req.params["frame_id"].as_str().unwrap_or("").to_owned();
                    let coord_revision = req.params["coord_revision"].as_u64().unwrap_or(1);
                    let layout_name = format!("{alias}::seq");
                    if alias == "hold_layout" && data_dir.join("hold-unproject").exists() {
                        let hold_writer = Arc::clone(&writer);
                        let hold_dir = data_dir.clone();
                        let hold_stop = Arc::clone(&stop);
                        let req_id = req.id;
                        thread::spawn(move || {
                            let deadline = Instant::now() + Duration::from_secs(15);
                            while !hold_stop.load(Ordering::Acquire)
                                && !hold_dir.join("release-unproject").exists()
                                && Instant::now() < deadline
                            {
                                thread::sleep(Duration::from_millis(15));
                            }
                            if hold_stop.load(Ordering::Acquire) {
                                return;
                            }
                            let reply = if hold_dir.join("fail-unproject").exists() {
                                RpcResponse::err(
                                    req_id,
                                    RpcError::new(
                                        RpcError::INTERNAL_ERROR,
                                        "held unproject failed",
                                    ),
                                )
                            } else {
                                RpcResponse::ok(
                                    req_id,
                                    json!({
                                        "layout_id": layout_name,
                                        "frame_id": frame_id,
                                        "coord_revision": coord_revision,
                                        "neighbors": [],
                                        "in_bounds": true,
                                        "cell_occupied": false,
                                        "cell_item_count": 0,
                                    }),
                                )
                            };
                            let mut sock = hold_writer.lock().unwrap();
                            let _ = write_json_rpc(&mut *sock, &RpcMessage::Response(reply));
                        });
                    } else {
                        send_ok(
                            req.id,
                            json!({
                                "layout_id": layout_name,
                                "frame_id": frame_id,
                                "coord_revision": coord_revision,
                                "neighbors": [],
                                "in_bounds": true,
                                "cell_occupied": false,
                                "cell_item_count": 0,
                            }),
                        );
                    }
                }
                REACTIVE_SESSION_OPEN => {
                    append_event(
                        &data_dir,
                        &json!({"event": "session_open", "params": req.params}),
                    );
                    send_ok(
                        req.id,
                        json!({
                            "sections": [{
                                "id": "live-controls",
                                "label": "Live Controls",
                                "children": [{
                                    "kind": "text",
                                    "id": "prompt",
                                    "label": "Prompt",
                                    "value": "",
                                    "submits": true,
                                    "persist": "none"
                                }]
                            }],
                            "dwell_armed": true,
                            "dwell_ms": 300,
                            "dedup_radius_cube": 0.5,
                            "look_ahead_cubes": 1.0,
                        }),
                    );
                }
                REACTIVE_VIEWPORT_EVENT => {
                    append_event(
                        &data_dir,
                        &json!({"event": "viewport_event", "params": req.params}),
                    );
                    send_ok(req.id, json!({"accepted": true, "job_id": "job-vp-1"}));
                }
                REACTIVE_CONTROLS => {
                    append_event(
                        &data_dir,
                        &json!({"event": "reactive_controls", "params": req.params}),
                    );
                    send_ok(req.id, json!({"dwell_armed": true}));
                }
                REACTIVE_TASK_CONTROL => {
                    append_event(
                        &data_dir,
                        &json!({"event": "reactive_task_control", "params": req.params}),
                    );
                    send_ok(req.id, json!({"ok": true, "message": "handled"}));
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
fn dimensions_layout_unproject_host_enrichment_and_stale_coord_revision() {
    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let plugins = scratch.path().join("plugins");
    let media = scratch.path().join("media");
    fs::create_dir_all(&media).unwrap();
    write_gif(&media.join("a.gif"), 10, 20);
    write_gif(&media.join("b.gif"), 40, 10);
    write_gif(&media.join("c.gif"), 80, 60);

    install_bundled_dimensions(&plugins);
    write_worker_plugin(
        &plugins,
        "reader_agent",
        "[permissions]\ncatalog_read = true\n",
    );
    write_worker_plugin(&plugins, "restricted_agent", "");

    let harness = Harness::new(&state, Some(&plugins));
    wait_plugins_running(
        &harness.api,
        &[
            "builtin:dimensions",
            "builtin:reader_agent",
            "builtin:restricted_agent",
        ],
    );

    let mut controls = ControlValues::new();
    controls.insert(
        LAYOUT.into(),
        ControlValue::Text("dimensions::dimensions".into()),
    );
    let req = ProjectionRequest::new(100)
        .with_roots(vec![media.to_string_lossy().into_owned()])
        .with_controls(controls, None)
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_DELTA_STREAM.into(),
            CAPABILITY_POINT_KEYS.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
            CAPABILITY_SESSION_VIEWPORT.into(),
        ]);
    let stream = StreamSession::open(&harness.api, req);

    let Placed {
        session_id,
        coord_revision,
        ..
    } = wait_dimensions_placed(&stream, 3);

    let mut reader = WorkerDriver::new(&state, "builtin:reader_agent");
    let mut restricted = WorkerDriver::new(&state, "builtin:restricted_agent");

    // 1. Reader WITH catalog_read gets dimensions axes + O(k) host-enriched item_key, local_file, facets.
    let id = reader.send_rpc(
        HOST_UNPROJECT,
        json!({
            "session_id": session_id,
            "coord_revision": coord_revision,
            "position_cube": [0.0, 0.0, 0.0],
            "k": 3,
            "include_facets": true,
        }),
    );
    let reply = reader.wait_reply(id, Duration::from_secs(6));
    assert!(reply["error"].is_null(), "unexpected error: {reply}");
    let unproj: LayoutUnprojectResult = serde_json::from_value(reply["result"].clone()).unwrap();
    assert_eq!(unproj.layout_id, "dimensions::dimensions");
    assert!(
        unproj.dimensions.is_some(),
        "expected dimensions unproject result: {unproj:?}"
    );
    assert!(!unproj.neighbors.is_empty(), "expected enriched neighbors");
    for n in &unproj.neighbors {
        assert!(!n.item_key.is_empty(), "host must enrich item_key: {n:?}");
        assert!(
            n.local_file.as_deref().is_some_and(|p| p.ends_with(".gif")),
            "host must enrich local_file: {n:?}"
        );
        assert!(
            !n.facets.is_empty(),
            "catalog_read caller must receive enriched facets: {n:?}"
        );
    }

    // 2. Caller WITHOUT catalog_read still gets item_key/local_file, but facets stay empty!
    let id2 = restricted.send_rpc(
        HOST_UNPROJECT,
        json!({
            "session_id": session_id,
            "coord_revision": coord_revision,
            "position_cube": [0.0, 0.0, 0.0],
            "k": 3,
            "include_facets": true,
        }),
    );
    let reply2 = restricted.wait_reply(id2, Duration::from_secs(6));
    assert!(reply2["error"].is_null(), "unexpected error: {reply2}");
    let unproj2: LayoutUnprojectResult = serde_json::from_value(reply2["result"].clone()).unwrap();
    assert!(!unproj2.neighbors.is_empty());
    for n in &unproj2.neighbors {
        assert!(!n.item_key.is_empty());
        assert!(
            n.facets.is_empty(),
            "caller without catalog_read must NOT receive facets: {n:?}"
        );
    }

    // 3. Stale coord_revision returns STALE_COORD_REVISION (-32010).
    let id3 = reader.send_rpc(
        HOST_UNPROJECT,
        json!({
            "session_id": session_id,
            "coord_revision": coord_revision + 99,
            "position_cube": [0.0, 0.0, 0.0],
            "k": 3,
        }),
    );
    let reply3 = reader.wait_reply(id3, Duration::from_secs(5));
    assert_eq!(
        reply3["error"]["code"].as_i64(),
        Some(RpcError::STALE_COORD_REVISION),
        "expected STALE_COORD_REVISION, got {reply3}"
    );
}

#[test]
fn embeddings_projection_seq_and_layout_unproject_e2e() {
    // Part A: Verify spatial_host passes monotonic projection_seq >= 1 on layout.project
    // and echoes that exact frame_id to layout.unproject.
    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let plugins = scratch.path().join("plugins");
    let media = scratch.path().join("media");
    fs::create_dir_all(&media).unwrap();
    write_tiny_png(&media.join("one.png"));
    write_tiny_png(&media.join("two.png"));

    write_worker_plugin(
        &plugins,
        "seq_layout",
        "[[layouts]]\nid = \"seq\"\nlabel = \"Seq Layout\"\nsupports_unproject = true\n",
    );
    write_worker_plugin(&plugins, "caller", "[permissions]\ncatalog_read = true\n");

    let harness = Harness::new(&state, Some(&plugins));
    wait_plugins_running(&harness.api, &["builtin:seq_layout", "builtin:caller"]);

    let mut controls = ControlValues::new();
    controls.insert(LAYOUT.into(), ControlValue::Text("seq_layout::seq".into()));
    let req = ProjectionRequest::new(100)
        .with_roots(vec![media.to_string_lossy().into_owned()])
        .with_controls(controls, None)
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
        ]);
    let stream = StreamSession::open(&harness.api, req);

    let seq_drv = WorkerDriver::new(&state, "builtin:seq_layout");
    let proj_ev = seq_drv.wait_event(Duration::from_secs(8), |e| e["event"] == "layout_project");
    let seq_seen = proj_ev["params"]["projection_seq"].as_u64().unwrap_or(0);
    assert!(
        seq_seen >= 1,
        "layout.project must carry projection_seq >= 1: {proj_ev}"
    );

    // Grab session_id & coord_revision from settled Snapshot/Delta.
    let ev = stream.wait_event(Duration::from_secs(8), |ev| {
        matches!(
            ev,
            CatalogStreamEvent::Snapshot {
                session_id: Some(_),
                complete: true,
                ..
            } | CatalogStreamEvent::Delta {
                complete: Some(true),
                ..
            }
        )
    });
    let (session_id, coord_revision) = match ev {
        CatalogStreamEvent::Snapshot {
            session_id: Some(sid),
            coord_revision: rev,
            ..
        }
        | CatalogStreamEvent::Delta {
            session_id: sid,
            coord_revision: rev,
            ..
        } => (sid, rev),
        _ => unreachable!(),
    };

    let mut caller = WorkerDriver::new(&state, "builtin:caller");
    let id = caller.send_rpc(
        HOST_UNPROJECT,
        json!({
            "session_id": session_id,
            "coord_revision": coord_revision,
            "position_cube": [0.5, 0.0, 0.0],
            "k": 2,
        }),
    );
    let reply = caller.wait_reply(id, Duration::from_secs(5));
    assert!(
        reply["error"].is_null(),
        "unexpected unproject error: {reply}"
    );
    let unproj_ev =
        seq_drv.wait_event(Duration::from_secs(5), |e| e["event"] == "layout_unproject");
    assert!(
        unproj_ev["params"]["frame_id"]
            .as_str()
            .unwrap_or("")
            .starts_with("seq-frame-"),
        "layout.unproject must receive cached frame_id: {unproj_ev}"
    );
    drop(stream);
    drop(harness);

    // Part B: Real builtin:embeddings worker inside spatial_host backed by a mock embedding socket:
    // enrich.batch -> layout.project (projection_seq >= 1) -> host.unproject -> host-enriched neighbors!
    let emb_scratch = tempfile::tempdir().unwrap();
    let emb_state = emb_scratch.path().join("state");
    let emb_plugins = emb_scratch.path().join("plugins");
    let emb_media = emb_scratch.path().join("media");
    fs::create_dir_all(&emb_media).unwrap();
    let p1 = emb_media.join("east.png");
    let p2 = emb_media.join("west.png");
    let p3 = emb_media.join("north.png");
    let p4 = emb_media.join("south.png");
    for p in [&p1, &p2, &p3, &p4] {
        write_tiny_png(p);
    }

    let sock_path = emb_scratch.path().join("embed.sock");
    let listener = UnixListener::bind(&sock_path).unwrap();
    listener.set_nonblocking(true).unwrap();
    let daemon_stop = Arc::new(AtomicBool::new(false));
    let daemon_stop_bg = Arc::clone(&daemon_stop);
    let daemon_thread = thread::spawn(move || {
        while !daemon_stop_bg.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _)) => {
                    thread::spawn(move || {
                        let mut reader = BufReader::new(stream);
                        let mut line = String::new();
                        while reader.read_line(&mut line).unwrap_or(0) > 0 {
                            let body: Value = serde_json::from_str(&line).unwrap();
                            line.clear();
                            let cmd = body["cmd"].as_str().unwrap_or("");
                            let mut header = match cmd {
                                "hello" => json!({
                                    "ok": false,
                                    "error": {"code": "unknown_command", "message": "legacy"}
                                }),
                                "status" | "ping" => json!({"indexing": {"state": "idle"}}),
                                "index_folders" => {
                                    json!({"state": "idle", "indexed": 4, "remaining": 0})
                                }
                                "vectors" => {
                                    let root = Path::new(body["roots"][0].as_str().unwrap());
                                    let mut vectors = serde_json::Map::new();
                                    for (name, vec4) in [
                                        ("east.png", [1.0f32, 0.0, 0.0, 0.0]),
                                        ("west.png", [-1.0, 0.0, 0.0, 0.0]),
                                        ("north.png", [0.0, 1.0, 0.0, 0.0]),
                                        ("south.png", [0.0, -1.0, 0.0, 0.0]),
                                    ] {
                                        vectors.insert(
                                            root.join(name).to_string_lossy().into_owned(),
                                            json!(vec4),
                                        );
                                    }
                                    json!({
                                        "layout_space_id": "visual",
                                        "dim": 4,
                                        "vectors": vectors,
                                    })
                                }
                                _ => json!({
                                    "ok": false,
                                    "error": {"code": "unknown_command", "message": cmd}
                                }),
                            };
                            header["protocol_version"] = json!(1);
                            if header["ok"].is_null() {
                                header["ok"] = json!(true);
                            }
                            let mut out = serde_json::to_vec(&header).unwrap();
                            out.push(b'\n');
                            if reader.get_mut().write_all(&out).is_err() {
                                break;
                            }
                        }
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(err) => panic!("mock daemon accept: {err}"),
            }
        }
    });

    install_inprocess_embeddings(&emb_plugins);
    write_worker_plugin(
        &emb_plugins,
        "emb_caller",
        "[permissions]\ncatalog_read = true\n",
    );
    fs::create_dir_all(&emb_state).unwrap();
    fs::write(
        emb_state.join("plugins.toml"),
        format!(
            "[plugins.\"builtin:embeddings\"]\nenabled = true\n[plugins.\"builtin:embeddings\".settings]\nsocket_path = {:?}\ndevice = \"cpu\"\n",
            sock_path.to_string_lossy()
        ),
    )
    .unwrap();

    let emb_harness = Harness::new(&emb_state, Some(&emb_plugins));
    wait_plugins_running(
        &emb_harness.api,
        &["builtin:embeddings", "builtin:emb_caller"],
    );

    let mut emb_controls = ControlValues::new();
    emb_controls.insert(
        LAYOUT.into(),
        ControlValue::Text("embeddings::embeddings".into()),
    );
    let emb_req = ProjectionRequest::new(100)
        .with_roots(vec![emb_media.to_string_lossy().into_owned()])
        .with_controls(emb_controls, None)
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_DELTA_STREAM.into(),
            CAPABILITY_POINT_KEYS.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
            CAPABILITY_SESSION_VIEWPORT.into(),
        ]);
    let emb_stream = StreamSession::open(&emb_harness.api, emb_req);

    // Wait for embeddings enricher + layout to place all 4 items (not docked/waiting).
    let mut emb_sid = String::new();
    let mut emb_rev = 0u64;
    let mut placed: std::collections::BTreeMap<usize, bool> = std::collections::BTreeMap::new();
    let deadline = Instant::now() + Duration::from_secs(12);
    let mut emb_settled = false;
    while Instant::now() < deadline {
        let ev = emb_stream.wait_event(Duration::from_secs(10), |_| true);
        match ev {
            CatalogStreamEvent::Snapshot {
                session_id: sid,
                coord_revision: rev,
                projection,
                ..
            } => {
                if let Some(sid) = sid {
                    emb_sid = sid;
                }
                emb_rev = rev;
                placed.clear();
                for p in &projection.points {
                    placed.insert(p.image_id, p.group.is_none());
                }
                if placed.len() == 4 && placed.values().all(|&ok| ok) {
                    emb_settled = true;
                    break;
                }
            }
            CatalogStreamEvent::Delta {
                session_id: sid,
                coord_revision: rev,
                upserts,
                ..
            } => {
                emb_sid = sid;
                emb_rev = rev;
                for p in &upserts {
                    placed.insert(p.image_id, p.group.is_none());
                }
                if placed.len() == 4 && placed.values().all(|&ok| ok) {
                    emb_settled = true;
                    break;
                }
            }
            _ => {}
        }
    }
    assert!(
        emb_settled && !emb_sid.is_empty(),
        "embeddings layout did not place all 4 items: {placed:?}"
    );

    let mut emb_caller = WorkerDriver::new(&emb_state, "builtin:emb_caller");
    let unproj_id = emb_caller.send_rpc(
        HOST_UNPROJECT,
        json!({
            "session_id": emb_sid,
            "coord_revision": emb_rev,
            "position_cube": [0.25, 0.0, 0.0],
            "k": 4,
            "include_facets": true,
            "include_embedding": true,
        }),
    );
    let emb_reply = emb_caller.wait_reply(unproj_id, Duration::from_secs(8));
    assert!(
        emb_reply["error"].is_null(),
        "embeddings host.unproject failed: {emb_reply}"
    );
    let emb_unproj: LayoutUnprojectResult =
        serde_json::from_value(emb_reply["result"].clone()).unwrap();
    assert_eq!(emb_unproj.layout_id, "embeddings::embeddings");
    let emb_res = emb_unproj
        .embedding
        .as_ref()
        .expect("expected UnprojectEmbeddingResult from builtin:embeddings");
    assert_eq!(emb_res.dim, 4);
    assert_eq!(emb_res.target_vector.as_ref().map(Vec::len), Some(4));
    assert!(!emb_unproj.neighbors.is_empty());
    assert!(emb_unproj
        .neighbors
        .iter()
        .all(|n| !n.item_key.is_empty() && n.local_file.is_some() && !n.facets.is_empty()));

    daemon_stop.store(true, Ordering::Release);
    let _ = daemon_thread.join();
}

#[test]
fn dwell_gate_reactive_dispatch_controls_and_task_control() {
    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let plugins = scratch.path().join("plugins");
    let media = scratch.path().join("media");
    fs::create_dir_all(&media).unwrap();
    write_gif(&media.join("a.gif"), 10, 20);
    write_gif(&media.join("b.gif"), 40, 10);

    install_bundled_dimensions(&plugins);
    write_worker_plugin(
        &plugins,
        "agent",
        r#"
[reactive]
id = "live"
label = "Live Agent"
viewport_events = ["dwell", "manual"]
default_dwell_ms = 300
dedup_radius_millicubes = 500
look_ahead_millicubes = 1000
has_panel = true

[permissions]
catalog_read = true
viewport_events = true
session_points = true
"#,
    );

    let harness = Harness::new(&state, Some(&plugins));
    wait_plugins_running(&harness.api, &["builtin:dimensions", "builtin:agent"]);

    let mut controls = ControlValues::new();
    controls.insert(
        LAYOUT.into(),
        ControlValue::Text("dimensions::dimensions".into()),
    );
    let req = ProjectionRequest::new(100)
        .with_roots(vec![media.to_string_lossy().into_owned()])
        .with_controls(controls, None)
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_DELTA_STREAM.into(),
            CAPABILITY_POINT_KEYS.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
            CAPABILITY_SESSION_VIEWPORT.into(),
            CAPABILITY_ACTIVITY_EVENTS.into(),
            CAPABILITY_TASK_QUEUE.into(),
        ]);
    let stream = StreamSession::open(&harness.api, req);

    let mut agent = WorkerDriver::new(&state, "builtin:agent");
    let open_ev = agent.wait_event(Duration::from_secs(8), |e| e["event"] == "session_open");
    let session_id = open_ev["params"]["session_id"].as_str().unwrap().to_owned();

    let Placed {
        stream_epoch,
        coord_revision,
        ..
    } = wait_dimensions_placed(&stream, 2);
    assert!(stream_epoch >= 1 && coord_revision >= 1);

    // 1. Stale coord_revision POST /viewport is ignored and NEVER dispatches dwell.
    harness
        .api
        .viewport(&ViewportRequest {
            session_id: session_id.clone(),
            stream_epoch,
            coord_revision: coord_revision + 10,
            position_cube: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            active: true,
            auto_reactive: true,
            dwell_ms: 800,
            ..ViewportRequest::default()
        })
        .unwrap();
    thread::sleep(Duration::from_millis(150));
    assert!(
        agent
            .events()
            .iter()
            .all(|e| e["event"] != "viewport_event"),
        "stale coord_revision must NOT dispatch reactive.viewport_event"
    );

    // 2. Valid dwell POST /viewport fires DwellGate -> reactive.viewport_event with attached unproject!
    harness
        .api
        .viewport(&ViewportRequest {
            session_id: session_id.clone(),
            stream_epoch,
            coord_revision,
            position_cube: [0.1, 0.2, 0.3],
            forward: [0.0, 0.0, -1.0],
            speed: 0.0,
            active: true,
            auto_reactive: true,
            dwell_ms: 600,
            ..ViewportRequest::default()
        })
        .unwrap();

    let vp_dwell = agent.wait_event(Duration::from_secs(6), |e| {
        e["event"] == "viewport_event" && e["params"]["trigger"] == "dwell"
    });
    assert_eq!(
        vp_dwell["params"]["coord_revision"].as_u64(),
        Some(coord_revision)
    );
    assert!(
        vp_dwell["params"]["unproject"].is_object(),
        "expected host-attached unproject on dwell event: {vp_dwell}"
    );
    assert!(
        vp_dwell["params"]["unproject"]["neighbors"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty() && arr[0]["item_key"].is_string()),
        "expected enriched neighbors on dwell unproject: {vp_dwell}"
    );

    // 3. Disarm dwell via host.reactive_panel_update (keeping sections intact),
    // then trigger Manual -> still dispatches!
    agent.send_notify(
        HOST_REACTIVE_PANEL_UPDATE,
        json!({
            "session_id": session_id,
            "reactive_id": "live",
            "sections": [{
                "id": "live-controls",
                "label": "Live Controls",
                "children": [{
                    "kind": "text",
                    "id": "prompt",
                    "label": "Prompt",
                    "value": "",
                    "submits": true,
                    "persist": "none"
                }]
            }],
            "dwell_armed": false,
        }),
    );
    thread::sleep(Duration::from_millis(120));

    harness
        .api
        .viewport(&ViewportRequest {
            session_id: session_id.clone(),
            stream_epoch,
            coord_revision,
            position_cube: [2.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            active: true,
            auto_reactive: false,
            trigger: Some(ViewportTrigger::Manual),
            ..ViewportRequest::default()
        })
        .unwrap();
    let vp_manual = agent.wait_event(Duration::from_secs(6), |e| {
        e["event"] == "viewport_event" && e["params"]["trigger"] == "manual"
    });
    assert_eq!(vp_manual["params"]["trigger"], "manual");

    // 4. POST /tasks/control targeting `agent:job-vp-1` routes to reactive.task_control!
    harness
        .api
        .control_task(&TaskControlRequest {
            session_id: session_id.clone(),
            task_id: "agent:job-vp-1".into(),
            action: TaskControlAction::Cancel,
        })
        .unwrap();
    let tc_ev = agent.wait_event(Duration::from_secs(5), |e| {
        e["event"] == "reactive_task_control"
    });
    assert_eq!(tc_ev["params"]["task_id"], "agent:job-vp-1");
    assert_eq!(tc_ev["params"]["action"], "cancel");

    // Regression (Nit #11): a host.reactive_panel_update carrying a mismatched reactive_id
    // must be ignored so it cannot spoof section keys or overwrite the declared reactive panel.
    agent.send_notify(
        HOST_REACTIVE_PANEL_UPDATE,
        json!({
            "session_id": session_id,
            "reactive_id": "forged-other-id",
            "sections": [],
            "dwell_armed": true,
        }),
    );
    thread::sleep(Duration::from_millis(80));

    // 5. Submitting a reactive panel control routes to reactive.controls!
    let mut submit_vals = ControlValues::new();
    submit_vals.insert(
        LAYOUT.into(),
        ControlValue::Text("dimensions::dimensions".into()),
    );
    submit_vals.insert(
        "agent::prompt".into(),
        ControlValue::Text("cyberpunk skyline".into()),
    );
    let submit_req = ProjectionRequest::new(100)
        .with_roots(vec![media.to_string_lossy().into_owned()])
        .with_session(session_id.clone(), stream_epoch)
        .with_controls(submit_vals, Some("agent::prompt".into()))
        .with_submit_seq(1)
        .with_client_capabilities(vec![CAPABILITY_PANEL_V2.into()]);
    let _ = harness.api.session_projection_reply(&submit_req).unwrap();
    let ctrl_ev = agent.wait_event(Duration::from_secs(6), |e| {
        e["event"] == "reactive_controls"
    });
    assert_eq!(
        ctrl_ev["params"]["control_values"]["prompt"],
        "cyberpunk skyline"
    );
}

#[test]
fn session_points_upsert_protected_placeholder_ready_count_and_remove() {
    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let plugins = scratch.path().join("plugins");
    let media = scratch.path().join("media");
    fs::create_dir_all(&media).unwrap();
    for i in 0..5 {
        write_tiny_png(&media.join(format!("img_{i}.png")));
    }

    write_worker_plugin(
        &plugins,
        "mock_enricher",
        "[[enrichers]]\nid = \"tagger\"\nlabel = \"Tagger\"\n",
    );
    write_worker_plugin(
        &plugins,
        "gen_agent",
        r#"
[reactive]
id = "gen"
label = "Gen Agent"
viewport_events = ["manual"]

[permissions]
viewport_events = true
session_points = true
"#,
    );

    let harness = Harness::new(&state, Some(&plugins));
    wait_plugins_running(
        &harness.api,
        &["builtin:mock_enricher", "builtin:gen_agent"],
    );

    // Capped page limit = 3 with 5 images -> only 3 ordinary items fit on the page!
    let req = ProjectionRequest::new(3)
        .with_roots(vec![media.to_string_lossy().into_owned()])
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_DELTA_STREAM.into(),
            CAPABILITY_POINT_KEYS.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
            CAPABILITY_SESSION_VIEWPORT.into(),
        ]);
    let stream = StreamSession::open(&harness.api, req);

    let ev = stream.wait_event(Duration::from_secs(8), |ev| {
        matches!(
            ev,
            CatalogStreamEvent::Snapshot {
                session_id: Some(_),
                complete: true,
                ..
            } | CatalogStreamEvent::Delta {
                complete: Some(true),
                ..
            }
        )
    });
    let (session_id, coord_revision) = match ev {
        CatalogStreamEvent::Snapshot {
            session_id: Some(sid),
            coord_revision: rev,
            ..
        }
        | CatalogStreamEvent::Delta {
            session_id: sid,
            coord_revision: rev,
            ..
        } => (sid, rev),
        _ => unreachable!(),
    };

    let mut agent = WorkerDriver::new(&state, "builtin:gen_agent");
    let enricher = WorkerDriver::new(&state, "builtin:mock_enricher");

    // Upsert a Queued placeholder FAR from camera [100, 100, 100] on a limit=3 capped page.
    let id1 = agent.send_rpc(
        HOST_SESSION_POINTS_UPSERT,
        json!({
            "session_id": session_id,
            "coord_revision": coord_revision,
            "points": [{
                "local_id": "slot-1",
                "status": "queued",
                "position_cube": [100.0, 100.0, 100.0],
                "face_label": "Queued slot",
                "progress": 0.0,
            }],
        }),
    );
    let r1 = agent.wait_reply(id1, Duration::from_secs(5));
    assert!(r1["error"].is_null(), "upsert queued failed: {r1}");
    let receipt1: SessionPointsUpsertResult = serde_json::from_value(r1["result"].clone()).unwrap();
    assert_eq!(receipt1.accepted.len(), 1);
    let slot1_key = receipt1.accepted[0].point_key.clone();
    let slot1_img_id = receipt1.accepted[0].image_id;
    assert_eq!(receipt1.accepted[0].status, PointStatus::Queued);

    // Stream Delta MUST include the faraway protected placeholder on the limit=3 page!
    let delta_q = stream.wait_event(Duration::from_secs(6), |ev| {
        if let CatalogStreamEvent::Delta { upserts, .. } = ev {
            upserts.iter().any(|p| {
                p.point_key.as_deref() == Some(slot1_key.as_str())
                    && p.status == PointStatus::Queued
            })
        } else {
            false
        }
    });
    assert!(matches!(delta_q, CatalogStreamEvent::Delta { .. }));

    // Transition Queued -> Generating (progress 0.5).
    let id2 = agent.send_rpc(
        HOST_SESSION_POINTS_UPSERT,
        json!({
            "session_id": session_id,
            "points": [{
                "local_id": "slot-1",
                "status": "generating",
                "progress": 0.5,
            }],
        }),
    );
    let r2 = agent.wait_reply(id2, Duration::from_secs(5));
    assert!(r2["error"].is_null(), "upsert generating failed: {r2}");
    stream.wait_event(Duration::from_secs(6), |ev| {
        if let CatalogStreamEvent::Delta { upserts, .. } = ev {
            upserts.iter().any(|p| {
                p.point_key.as_deref() == Some(slot1_key.as_str())
                    && p.status == PointStatus::Generating
            })
        } else {
            false
        }
    });

    // Enricher must NEVER have received the Queued/Generating placeholder ID!
    for ev in enricher.events() {
        if ev["event"] == "enrich_batch" {
            for item in ev["params"]["items"].as_array().unwrap_or(&Vec::new()) {
                assert_ne!(
                    item["item_id"].as_u64(),
                    Some(slot1_img_id),
                    "enricher must never receive non-Ready placeholder: {ev}"
                );
            }
        }
    }

    // Promote slot-1 -> Ready with a newly written PNG inside the approved media root!
    let promoted_file = media.join("generated_slot1.png");
    write_tiny_png(&promoted_file);
    let id3 = agent.send_rpc(
        HOST_SESSION_POINTS_UPSERT,
        json!({
            "session_id": session_id,
            "points": [{
                "local_id": "slot-1",
                "status": "ready",
                "local_file": promoted_file.to_string_lossy(),
            }],
        }),
    );
    let r3 = agent.wait_reply(id3, Duration::from_secs(5));
    assert!(r3["error"].is_null(), "promote ready failed: {r3}");
    let receipt3: SessionPointsUpsertResult = serde_json::from_value(r3["result"].clone()).unwrap();
    assert_eq!(receipt3.accepted[0].point_key, slot1_key);
    assert_eq!(receipt3.accepted[0].image_id, slot1_img_id);
    assert_eq!(receipt3.accepted[0].status, PointStatus::Ready);

    // Attempting host.session_points_remove on a promoted Ready point MUST refuse to delete it!
    let rem_ready = agent.send_rpc(
        HOST_SESSION_POINTS_REMOVE,
        json!({"session_id": session_id, "local_ids": ["slot-1"]}),
    );
    let rem_ready_res: SessionPointsRemoveResult = serde_json::from_value(
        agent.wait_reply(rem_ready, Duration::from_secs(5))["result"].clone(),
    )
    .unwrap();
    assert!(
        rem_ready_res.removed.is_empty(),
        "promoted Ready item must never be removed: {rem_ready_res:?}"
    );

    // Upsert a second Queued placeholder and remove it BEFORE promotion -> cleanly removed!
    let id4 = agent.send_rpc(
        HOST_SESSION_POINTS_UPSERT,
        json!({
            "session_id": session_id,
            "coord_revision": coord_revision,
            "points": [{
                "local_id": "slot-temp",
                "status": "queued",
                "position_cube": [50.0, 50.0, 50.0],
            }],
        }),
    );
    let r4 = agent.wait_reply(id4, Duration::from_secs(5));
    assert!(r4["error"].is_null(), "upsert slot-temp failed: {r4}");

    let rem_tmp = agent.send_rpc(
        HOST_SESSION_POINTS_REMOVE,
        json!({"session_id": session_id, "local_ids": ["slot-temp"]}),
    );
    let rem_tmp_res: SessionPointsRemoveResult =
        serde_json::from_value(agent.wait_reply(rem_tmp, Duration::from_secs(5))["result"].clone())
            .unwrap();
    assert_eq!(rem_tmp_res.removed, vec!["slot-temp"]);
}

#[test]
fn channel_publish_routes_to_subscribers_blocks_self_and_validates_payload() {
    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let plugins = scratch.path().join("plugins");

    write_worker_plugin(
        &plugins,
        "publisher",
        r#"subscribe_channels = ["style.prompt"]"#,
    );
    write_worker_plugin(
        &plugins,
        "subscriber",
        r#"subscribe_channels = ["style.prompt"]"#,
    );
    write_worker_plugin(
        &plugins,
        "bystander",
        r#"subscribe_channels = ["other.topic"]"#,
    );

    let harness = Harness::new(&state, Some(&plugins));
    wait_plugins_running(
        &harness.api,
        &[
            "builtin:publisher",
            "builtin:subscriber",
            "builtin:bystander",
        ],
    );

    let mut pub_drv = WorkerDriver::new(&state, "builtin:publisher");
    let sub_drv = WorkerDriver::new(&state, "builtin:subscriber");
    let bys_drv = WorkerDriver::new(&state, "builtin:bystander");

    // Valid publish reaches subscriber (delivered == 1), never self, never bystander.
    let id = pub_drv.send_rpc(
        HOST_CHANNEL_PUBLISH,
        json!({
            "session_id": "sess-1",
            "channel": "style.prompt",
            "payload": {"prompt": "warm sunset"},
        }),
    );
    let reply = pub_drv.wait_reply(id, Duration::from_secs(5));
    assert!(reply["error"].is_null(), "publish failed: {reply}");
    let res: ChannelPublishResult = serde_json::from_value(reply["result"].clone()).unwrap();
    assert_eq!(res.delivered, 1);

    let ev = sub_drv.wait_event(Duration::from_secs(5), |e| {
        e["event"] == "notification" && e["method"] == PLUGIN_CHANNEL_EVENT
    });
    assert_eq!(ev["params"]["channel"], "style.prompt");
    assert_eq!(ev["params"]["publisher_plugin_id"], "builtin:publisher");
    assert_eq!(ev["params"]["payload"]["prompt"], "warm sunset");

    thread::sleep(Duration::from_millis(120));
    assert!(
        pub_drv
            .events()
            .iter()
            .all(|e| e["method"] != PLUGIN_CHANNEL_EVENT),
        "publisher must never receive its own channel event"
    );
    assert!(
        bys_drv
            .events()
            .iter()
            .all(|e| e["method"] != PLUGIN_CHANNEL_EVENT),
        "unsubscribed bystander must never receive channel event"
    );

    // Invalid channel slug is rejected.
    let bad_slug = pub_drv.send_rpc(
        HOST_CHANNEL_PUBLISH,
        json!({
            "session_id": "sess-1",
            "channel": "INVALID CHANNEL!",
            "payload": {},
        }),
    );
    assert!(pub_drv.wait_reply(bad_slug, Duration::from_secs(5))["error"].is_object());

    // Oversized payload (> 64 KiB) is rejected.
    let huge = "x".repeat(70 * 1024);
    let too_big = pub_drv.send_rpc(
        HOST_CHANNEL_PUBLISH,
        json!({
            "session_id": "sess-1",
            "channel": "style.prompt",
            "payload": {"blob": huge},
        }),
    );
    assert!(pub_drv.wait_reply(too_big, Duration::from_secs(5))["error"].is_object());
}

#[test]
fn ensure_local_source_approval_flow_and_recursive_fs_watch() {
    // Separate sibling tempdirs so output_dir is NOT inside or an ancestor of state_dir or $HOME.
    let state_tmp = tempfile::tempdir().unwrap();
    let plugins_tmp = tempfile::tempdir().unwrap();
    let media_tmp = tempfile::tempdir().unwrap();
    let output_tmp = tempfile::tempdir().unwrap();

    write_tiny_png(&media_tmp.path().join("base.png"));
    write_worker_plugin(
        plugins_tmp.path(),
        "source_agent",
        r#"
[reactive]
id = "src"
label = "Source Agent"
viewport_events = ["manual"]

[permissions]
viewport_events = true
manage_local_sources = true
"#,
    );

    let harness = Harness::new(state_tmp.path(), Some(plugins_tmp.path()));
    wait_plugins_running(&harness.api, &["builtin:source_agent"]);

    let req = ProjectionRequest::new(100)
        .with_roots(vec![media_tmp.path().to_string_lossy().into_owned()])
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_DELTA_STREAM.into(),
            CAPABILITY_POINT_KEYS.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
            CAPABILITY_SESSION_VIEWPORT.into(),
        ]);
    let stream = StreamSession::open(&harness.api, req);

    let (session_id, rev0) = match stream.wait_event(Duration::from_secs(8), |ev| {
        matches!(
            ev,
            CatalogStreamEvent::Snapshot {
                session_id: Some(_),
                complete: true,
                ..
            } | CatalogStreamEvent::Delta {
                complete: Some(true),
                ..
            }
        )
    }) {
        CatalogStreamEvent::Snapshot {
            session_id: Some(sid),
            coord_revision,
            ..
        }
        | CatalogStreamEvent::Delta {
            session_id: sid,
            coord_revision,
            ..
        } => (sid, coord_revision),
        _ => unreachable!(),
    };

    let mut agent = WorkerDriver::new(state_tmp.path(), "builtin:source_agent");

    // 1. Deny-list path (state_dir) is rejected immediately with INVALID_SOURCE_PATH (-32013).
    let bad_path_id = agent.send_rpc(
        HOST_ENSURE_LOCAL_SOURCE,
        json!({
            "session_id": session_id,
            "path": state_tmp.path().to_string_lossy(),
            "recursive": true,
            "watch": true,
        }),
    );
    let bad_path_reply = agent.wait_reply(bad_path_id, Duration::from_secs(5));
    assert_eq!(
        bad_path_reply["error"]["code"].as_i64(),
        Some(RpcError::INVALID_SOURCE_PATH),
        "state_dir must fail with INVALID_SOURCE_PATH: {bad_path_reply}"
    );

    // 2. Requesting a new output directory emits SourceApprovalRequest (never auto-approved!).
    // Submitting Deny rejects the RPC with PERMISSION_DENIED (-32001).
    let deny_id = agent.send_rpc(
        HOST_ENSURE_LOCAL_SOURCE,
        json!({
            "session_id": session_id,
            "path": output_tmp.path().to_string_lossy(),
            "label": "Generated Output",
            "recursive": true,
            "watch": true,
        }),
    );
    let deny_req_id = match stream.wait_event(Duration::from_secs(6), |ev| {
        matches!(ev, CatalogStreamEvent::SourceApprovalRequest { .. })
    }) {
        CatalogStreamEvent::SourceApprovalRequest {
            request_id,
            plugin_id,
            recursive,
            ..
        } => {
            assert_eq!(plugin_id, "builtin:source_agent");
            assert!(recursive);
            request_id
        }
        _ => unreachable!(),
    };
    harness
        .api
        .submit_source_approval(&SourceApprovalSubmit {
            session_id: session_id.clone(),
            request_id: deny_req_id,
            decision: SourceApprovalDecision::Deny,
        })
        .unwrap();
    let deny_reply = agent.wait_reply(deny_id, Duration::from_secs(5));
    assert_eq!(
        deny_reply["error"]["code"].as_i64(),
        Some(RpcError::PERMISSION_DENIED),
        "denied source approval must return PERMISSION_DENIED: {deny_reply}"
    );

    // 3. Request again and approve with AllowOnce -> SourcesUpdated (persist: false),
    // coord_revision stays invariant (base_catalog_id invariance), and recursive fs_watch catches nested PNG!
    let allow_id = agent.send_rpc(
        HOST_ENSURE_LOCAL_SOURCE,
        json!({
            "session_id": session_id,
            "path": output_tmp.path().to_string_lossy(),
            "label": "Generated Output",
            "recursive": true,
            "watch": true,
        }),
    );
    let allow_req_id = match stream.wait_event(Duration::from_secs(6), |ev| {
        matches!(ev, CatalogStreamEvent::SourceApprovalRequest { .. })
    }) {
        CatalogStreamEvent::SourceApprovalRequest { request_id, .. } => request_id,
        _ => unreachable!(),
    };
    harness
        .api
        .submit_source_approval(&SourceApprovalSubmit {
            session_id: session_id.clone(),
            request_id: allow_req_id,
            decision: SourceApprovalDecision::AllowOnce,
        })
        .unwrap();

    let allow_reply = agent.wait_reply(allow_id, Duration::from_secs(6));
    assert!(
        allow_reply["error"].is_null(),
        "allow failed: {allow_reply}"
    );
    let ensured: EnsureLocalSourceResult =
        serde_json::from_value(allow_reply["result"].clone()).unwrap();
    assert!(ensured.added);
    assert!(ensured.watching);

    // Stream emits SourcesUpdated with persist == false.
    stream.wait_event(Duration::from_secs(6), |ev| {
        matches!(
            ev,
            CatalogStreamEvent::SourcesUpdated { persist: false, .. }
        )
    });

    // Write a brand-new PNG into a NESTED subdirectory -> recursive fs_watch streams Delta
    // with the new item AND keeps coord_revision == rev0 (base_catalog_id invariance!).
    let nested_dir = output_tmp.path().join("nested").join("deep");
    fs::create_dir_all(&nested_dir).unwrap();
    let live_png = nested_dir.join("live_watch.png");
    write_tiny_png(&live_png);

    let delta = stream.wait_event(Duration::from_secs(10), |ev| {
        if let CatalogStreamEvent::Delta { upserts, .. } = ev {
            upserts.iter().any(|p| {
                p.point_key
                    .as_deref()
                    .is_some_and(|k| k.ends_with("live_watch.png"))
                    || p.path.ends_with("live_watch.png")
            })
        } else {
            false
        }
    });
    if let CatalogStreamEvent::Delta {
        coord_revision,
        total,
        ..
    } = delta
    {
        assert_eq!(
            coord_revision, rev0,
            "additive dynamic local source must preserve coord_revision (base_catalog_id invariance)"
        );
        assert!(total.unwrap_or(2) >= 2);
    }
}

#[test]
fn promoted_dynamic_root_file_survives_base_root_reconcile_and_removal() {
    // Regression (Blocker #3): promoting a reactive placeholder whose local_file lives inside
    // a dynamically mounted root must attribute it to the dynamic root's Origin (not the first
    // base root's Origin), so reconciling or removing the base root never deletes it.
    let state_tmp = tempfile::tempdir().unwrap();
    let plugins_tmp = tempfile::tempdir().unwrap();
    let base_tmp = tempfile::tempdir().unwrap();
    let other_base_tmp = tempfile::tempdir().unwrap();
    let dyn_tmp = tempfile::tempdir().unwrap();

    write_gif(&base_tmp.path().join("base.gif"), 16, 16);
    write_gif(&other_base_tmp.path().join("replacement.gif"), 32, 24);
    install_bundled_dimensions(plugins_tmp.path());
    write_worker_plugin(
        plugins_tmp.path(),
        "source_agent",
        r#"
[reactive]
id = "src"
label = "Source Agent"
viewport_events = ["manual"]

[permissions]
catalog_read = true
viewport_events = true
session_points = true
manage_local_sources = true
"#,
    );

    let harness = Harness::new(state_tmp.path(), Some(plugins_tmp.path()));
    wait_plugins_running(
        &harness.api,
        &["builtin:dimensions", "builtin:source_agent"],
    );

    let mut controls = ControlValues::new();
    controls.insert(
        LAYOUT.into(),
        ControlValue::Text("dimensions::dimensions".into()),
    );
    let req = ProjectionRequest::new(100)
        .with_roots(vec![base_tmp.path().to_string_lossy().into_owned()])
        .with_controls(controls.clone(), None)
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_DELTA_STREAM.into(),
            CAPABILITY_POINT_KEYS.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
            CAPABILITY_SESSION_VIEWPORT.into(),
        ]);
    let stream = StreamSession::open(&harness.api, req);

    let (session_id, stream_epoch, coord_revision) =
        match stream.wait_event(Duration::from_secs(8), |ev| {
            matches!(
                ev,
                CatalogStreamEvent::Snapshot {
                    session_id: Some(_),
                    complete: true,
                    ..
                } | CatalogStreamEvent::Delta {
                    complete: Some(true),
                    ..
                }
            )
        }) {
            CatalogStreamEvent::Snapshot {
                session_id: Some(sid),
                stream_epoch,
                coord_revision,
                ..
            }
            | CatalogStreamEvent::Delta {
                session_id: sid,
                stream_epoch,
                coord_revision,
                ..
            } => (sid, stream_epoch, coord_revision),
            _ => unreachable!(),
        };

    let mut agent = WorkerDriver::new(state_tmp.path(), "builtin:source_agent");

    // 1. Dynamically approve & mount sibling dyn_tmp via host.ensure_local_source.
    let ensure_id = agent.send_rpc(
        HOST_ENSURE_LOCAL_SOURCE,
        json!({
            "session_id": session_id,
            "path": dyn_tmp.path().to_string_lossy(),
            "label": "Dynamic Out",
            "recursive": true,
            "watch": true,
        }),
    );
    let approval_req_id = match stream.wait_event(Duration::from_secs(6), |ev| {
        matches!(ev, CatalogStreamEvent::SourceApprovalRequest { .. })
    }) {
        CatalogStreamEvent::SourceApprovalRequest { request_id, .. } => request_id,
        _ => unreachable!(),
    };
    harness
        .api
        .submit_source_approval(&SourceApprovalSubmit {
            session_id: session_id.clone(),
            request_id: approval_req_id,
            decision: SourceApprovalDecision::AllowOnce,
        })
        .unwrap();
    let ensure_reply = agent.wait_reply(ensure_id, Duration::from_secs(6));
    assert!(
        ensure_reply["error"].is_null(),
        "ensure failed: {ensure_reply}"
    );

    // 2. Upsert a pinned placeholder with reactive facets, then promote it to dyn_tmp/out.gif.
    let pinned_pos = [9.5_f32, 4.5, -2.5];
    let q_id = agent.send_rpc(
        HOST_SESSION_POINTS_UPSERT,
        json!({
            "session_id": session_id,
            "coord_revision": coord_revision,
            "points": [{
                "local_id": "dyn-slot",
                "status": "queued",
                "position_cube": pinned_pos,
                "pin_position": true,
                "facets": {"prompt": "aurora"},
            }],
        }),
    );
    let q_reply = agent.wait_reply(q_id, Duration::from_secs(5));
    assert!(
        q_reply["error"].is_null(),
        "queued upsert failed: {q_reply}"
    );
    let q_receipt: SessionPointsUpsertResult =
        serde_json::from_value(q_reply["result"].clone()).unwrap();
    let stable_key = q_receipt.accepted[0].point_key.clone();
    let stable_id = q_receipt.accepted[0].image_id;
    assert!(stable_key.starts_with("reactive:"));

    let dyn_file = dyn_tmp.path().join("out.gif");
    write_gif(&dyn_file, 48, 32);
    let p_id = agent.send_rpc(
        HOST_SESSION_POINTS_UPSERT,
        json!({
            "session_id": session_id,
            "points": [{
                "local_id": "dyn-slot",
                "status": "ready",
                "local_file": dyn_file.to_string_lossy(),
                "pin_position": true,
                "facets": {"prompt": "aurora"},
            }],
        }),
    );
    let p_reply = agent.wait_reply(p_id, Duration::from_secs(5));
    assert!(p_reply["error"].is_null(), "promote failed: {p_reply}");
    let p_receipt: SessionPointsUpsertResult =
        serde_json::from_value(p_reply["result"].clone()).unwrap();
    assert_eq!(p_receipt.accepted[0].point_key, stable_key);
    assert_eq!(p_receipt.accepted[0].image_id, stable_id);

    // 2b. Verify pinned_pos is active on the stream while in the original coord_revision.
    let pinned_delta = stream.wait_event(Duration::from_secs(6), |ev| {
        if let CatalogStreamEvent::Delta { upserts, .. } = ev {
            upserts.iter().any(|p| {
                p.point_key.as_deref() == Some(stable_key.as_str())
                    && p.status == PointStatus::Ready
                    && p.position == pinned_pos
            })
        } else {
            false
        }
    });
    assert!(matches!(pinned_delta, CatalogStreamEvent::Delta { .. }));

    // 3. Remove base_tmp by replacing base roots with other_base_tmp -> forces sync_sources to
    // call `Catalog::reconcile(&base_origin, &BTreeSet::new())` AND triggers a fresh scan!
    let replace_req = ProjectionRequest::new(100)
        .with_roots(vec![other_base_tmp.path().to_string_lossy().into_owned()])
        .with_session(session_id.clone(), stream_epoch)
        .with_controls(controls, None)
        .with_submit_seq(1)
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_DELTA_STREAM.into(),
            CAPABILITY_POINT_KEYS.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
            CAPABILITY_SESSION_VIEWPORT.into(),
        ]);
    harness.api.session_projection_reply(&replace_req).unwrap();

    // Wait for the new settled Snapshot/Delta containing replacement.gif AND verifying our
    // promoted dyn_tmp/out.gif survived intact with its stable reactive key, image_id, and pin!
    let mut new_rev = coord_revision;
    let mut found_replacement = false;
    let mut survived_point = None;
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        let ev = stream.wait_event(Duration::from_secs(8), |_| true);
        match ev {
            CatalogStreamEvent::Snapshot {
                coord_revision: rev,
                projection,
                complete,
                ..
            } => {
                new_rev = rev;
                found_replacement = projection
                    .points
                    .iter()
                    .any(|p| p.path.ends_with("replacement.gif"));
                survived_point = projection
                    .points
                    .iter()
                    .find(|p| p.point_key.as_deref() == Some(stable_key.as_str()))
                    .cloned();
                if complete && found_replacement && survived_point.is_some() {
                    break;
                }
            }
            CatalogStreamEvent::Delta {
                coord_revision: rev,
                upserts,
                complete,
                ..
            } => {
                new_rev = rev;
                if upserts.iter().any(|p| p.path.ends_with("replacement.gif")) {
                    found_replacement = true;
                }
                if let Some(p) = upserts
                    .iter()
                    .find(|p| p.point_key.as_deref() == Some(stable_key.as_str()))
                {
                    survived_point = Some(p.clone());
                }
                if complete == Some(true) && found_replacement && survived_point.is_some() {
                    break;
                }
            }
            _ => {}
        }
    }
    assert!(
        found_replacement,
        "replacement.gif did not appear after base root swap"
    );
    let pt =
        survived_point.expect("promoted dyn/out.gif was wrongly deleted when base root reconciled");
    assert_eq!(pt.image_id, stable_id as usize);
    assert_eq!(pt.point_key.as_deref(), Some(stable_key.as_str()));
    assert_eq!(pt.status, PointStatus::Ready);

    // 4. Verify reactive_facets ("source_agent::prompt" == "aurora") survived via host.unproject!
    // Drain any post-probe coord_revision updates from dimensions so coord_revision matches active.
    let unproj: LayoutUnprojectResult = {
        let mut latest_rev = new_rev;
        let mut latest_pos = pt.position;
        let deadline = Instant::now() + Duration::from_secs(8);
        loop {
            while let Ok(ev) = stream.rx.try_recv() {
                match ev {
                    CatalogStreamEvent::Snapshot {
                        coord_revision: rev,
                        projection,
                        ..
                    } => {
                        latest_rev = rev;
                        if let Some(p) = projection
                            .points
                            .iter()
                            .find(|p| p.point_key.as_deref() == Some(stable_key.as_str()))
                        {
                            latest_pos = p.position;
                        }
                    }
                    CatalogStreamEvent::Delta {
                        coord_revision: rev,
                        upserts,
                        ..
                    } => {
                        latest_rev = rev;
                        if let Some(p) = upserts
                            .iter()
                            .find(|p| p.point_key.as_deref() == Some(stable_key.as_str()))
                        {
                            latest_pos = p.position;
                        }
                    }
                    _ => {}
                }
            }
            let unproj_id = agent.send_rpc(
                HOST_UNPROJECT,
                json!({
                    "session_id": session_id,
                    "coord_revision": latest_rev,
                    "position_cube": latest_pos,
                    "k": 4,
                    "include_facets": true,
                }),
            );
            let unproj_reply = agent.wait_reply(unproj_id, Duration::from_secs(6));
            if unproj_reply["error"].is_null() {
                break serde_json::from_value(unproj_reply["result"].clone()).unwrap();
            }
            let code = unproj_reply["error"]["code"].as_i64();
            assert!(
                matches!(
                    code,
                    Some(RpcError::STALE_COORD_REVISION) | Some(RpcError::FRAME_NOT_CACHED)
                ) && Instant::now() < deadline,
                "unproject failed: {unproj_reply}"
            );
            thread::sleep(Duration::from_millis(50));
        }
    };
    let promoted_neighbor = unproj
        .neighbors
        .iter()
        .find(|n| n.item_key == stable_key)
        .expect("promoted dyn/out.gif missing from unproject neighbors");
    assert_eq!(
        promoted_neighbor.facets.get("source_agent.prompt"),
        Some(&spatial_plugin_protocol::FacetValue::Text("aurora".into())),
        "reactive_facets must survive base root reconcile: {:?}",
        promoted_neighbor.facets
    );
}

#[test]
fn shared_source_approval_persists_strikes_and_allow_always_across_sessions() {
    // Regression (Should #6): all sessions on a Host share one SourceApprovalManager so
    // AllowAlways persists across sessions and 3-strike denials cannot be bypassed by opening
    // a fresh session.
    let state_tmp = tempfile::tempdir().unwrap();
    let plugins_tmp = tempfile::tempdir().unwrap();
    let media_tmp = tempfile::tempdir().unwrap();
    let always_dir = tempfile::tempdir().unwrap();
    let deny_dir = tempfile::tempdir().unwrap();

    write_tiny_png(&media_tmp.path().join("base.png"));
    write_worker_plugin(
        plugins_tmp.path(),
        "strike_agent",
        r#"
[reactive]
id = "strike"
label = "Strike Agent"
viewport_events = ["manual"]

[permissions]
viewport_events = true
manage_local_sources = true
"#,
    );

    let harness = Harness::new(state_tmp.path(), Some(plugins_tmp.path()));
    wait_plugins_running(&harness.api, &["builtin:strike_agent"]);
    let mut agent = WorkerDriver::new(state_tmp.path(), "builtin:strike_agent");

    let open_session = || -> (StreamSession, String) {
        let req = ProjectionRequest::new(50)
            .with_roots(vec![media_tmp.path().to_string_lossy().into_owned()])
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_DELTA_STREAM.into(),
                CAPABILITY_SESSION_SETTLEMENT.into(),
            ]);
        let stream = StreamSession::open(&harness.api, req);
        let sid = match stream.wait_event(Duration::from_secs(8), |ev| {
            matches!(
                ev,
                CatalogStreamEvent::Snapshot {
                    session_id: Some(_),
                    ..
                }
            )
        }) {
            CatalogStreamEvent::Snapshot {
                session_id: Some(sid),
                ..
            } => sid,
            _ => unreachable!(),
        };
        (stream, sid)
    };

    // Session 1: grant AllowAlways for always_dir AND accrue 2 denial strikes on deny_dir.
    {
        let (stream1, sid1) = open_session();
        let id = agent.send_rpc(
            HOST_ENSURE_LOCAL_SOURCE,
            json!({
                "session_id": sid1,
                "path": always_dir.path().to_string_lossy(),
                "recursive": true,
                "watch": true,
                "persist": true,
            }),
        );
        let req_id = match stream1.wait_event(Duration::from_secs(6), |ev| {
            matches!(ev, CatalogStreamEvent::SourceApprovalRequest { .. })
        }) {
            CatalogStreamEvent::SourceApprovalRequest { request_id, .. } => request_id,
            _ => unreachable!(),
        };
        harness
            .api
            .submit_source_approval(&SourceApprovalSubmit {
                session_id: sid1.clone(),
                request_id: req_id,
                decision: SourceApprovalDecision::AllowAlways,
            })
            .unwrap();
        let reply = agent.wait_reply(id, Duration::from_secs(5));
        assert!(reply["error"].is_null(), "AllowAlways failed: {reply}");

        // 2 strikes on deny_dir in Session 1.
        for _ in 0..2 {
            let d_id = agent.send_rpc(
                HOST_ENSURE_LOCAL_SOURCE,
                json!({
                    "session_id": sid1,
                    "path": deny_dir.path().to_string_lossy(),
                    "recursive": true,
                    "watch": true,
                }),
            );
            let d_req = match stream1.wait_event(Duration::from_secs(6), |ev| {
                matches!(ev, CatalogStreamEvent::SourceApprovalRequest { .. })
            }) {
                CatalogStreamEvent::SourceApprovalRequest { request_id, .. } => request_id,
                _ => unreachable!(),
            };
            harness
                .api
                .submit_source_approval(&SourceApprovalSubmit {
                    session_id: sid1.clone(),
                    request_id: d_req,
                    decision: SourceApprovalDecision::Deny,
                })
                .unwrap();
            assert_eq!(
                agent.wait_reply(d_id, Duration::from_secs(5))["error"]["code"].as_i64(),
                Some(RpcError::PERMISSION_DENIED)
            );
        }
    }

    // Session 2: AllowAlways auto-approves without prompting; 3rd denial hits the strike cap.
    {
        let (stream2, sid2) = open_session();
        let auto_id = agent.send_rpc(
            HOST_ENSURE_LOCAL_SOURCE,
            json!({
                "session_id": sid2,
                "path": always_dir.path().to_string_lossy(),
                "recursive": true,
                "watch": true,
            }),
        );
        let auto_reply = agent.wait_reply(auto_id, Duration::from_secs(5));
        assert!(
            auto_reply["error"].is_null(),
            "AllowAlways must auto-approve in Session 2 without prompting: {auto_reply}"
        );

        let d3_id = agent.send_rpc(
            HOST_ENSURE_LOCAL_SOURCE,
            json!({
                "session_id": sid2,
                "path": deny_dir.path().to_string_lossy(),
                "recursive": true,
                "watch": true,
            }),
        );
        let d3_req = match stream2.wait_event(Duration::from_secs(6), |ev| {
            matches!(ev, CatalogStreamEvent::SourceApprovalRequest { .. })
        }) {
            CatalogStreamEvent::SourceApprovalRequest { request_id, .. } => request_id,
            _ => unreachable!(),
        };
        harness
            .api
            .submit_source_approval(&SourceApprovalSubmit {
                session_id: sid2.clone(),
                request_id: d3_req,
                decision: SourceApprovalDecision::Deny,
            })
            .unwrap();
        assert_eq!(
            agent.wait_reply(d3_id, Duration::from_secs(5))["error"]["code"].as_i64(),
            Some(RpcError::PERMISSION_DENIED)
        );
    }

    // Session 3: 4th request for deny_dir is immediately rejected WITHOUT emitting any modal prompt!
    {
        let (_stream3, sid3) = open_session();
        let d4_id = agent.send_rpc(
            HOST_ENSURE_LOCAL_SOURCE,
            json!({
                "session_id": sid3,
                "path": deny_dir.path().to_string_lossy(),
                "recursive": true,
                "watch": true,
            }),
        );
        let d4_reply = agent.wait_reply(d4_id, Duration::from_secs(5));
        assert_eq!(
            d4_reply["error"]["code"].as_i64(),
            Some(RpcError::PERMISSION_DENIED),
            "3-strike cap must persist across sessions and reject immediately: {d4_reply}"
        );
    }
}

#[test]
fn unproject_guards_session_close_cancel_and_dwell_in_flight_cap() {
    // Regressions for Should #7 (!supports_unproject fail-fast), Nit #10 (DwellGate in_flight cap
    // covers pending viewport unprojects), and Should #9 (Pipeline::drop cancels pending HostRpc).
    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let plugins = scratch.path().join("plugins");
    let media = scratch.path().join("media");
    fs::create_dir_all(&media).unwrap();
    write_tiny_png(&media.join("one.png"));

    write_worker_plugin(
        &plugins,
        "no_unproj",
        "[[layouts]]\nid = \"seq\"\nlabel = \"No Unproj\"\nsupports_unproject = false\n",
    );
    write_worker_plugin(
        &plugins,
        "hold_layout",
        "[[layouts]]\nid = \"seq\"\nlabel = \"Hold Layout\"\nsupports_unproject = true\n",
    );
    write_worker_plugin(
        &plugins,
        "cap_agent",
        r#"
[reactive]
id = "cap"
label = "Cap Agent"
viewport_events = ["manual"]
attach_unproject = true

[permissions]
viewport_events = true
catalog_read = true
"#,
    );

    let harness = Harness::new(&state, Some(&plugins));
    wait_plugins_running(
        &harness.api,
        &[
            "builtin:no_unproj",
            "builtin:hold_layout",
            "builtin:cap_agent",
        ],
    );

    let mut agent = WorkerDriver::new(&state, "builtin:cap_agent");
    let no_unproj_drv = WorkerDriver::new(&state, "builtin:no_unproj");
    let hold_drv = WorkerDriver::new(&state, "builtin:hold_layout");

    // Part A (Should #7): layout with supports_unproject = false fails fast with UNPROJECT_UNSUPPORTED
    // without ever sending layout.unproject to the layout worker.
    let mut c_no = ControlValues::new();
    c_no.insert(LAYOUT.into(), ControlValue::Text("no_unproj::seq".into()));
    let stream_a = StreamSession::open(
        &harness.api,
        ProjectionRequest::new(50)
            .with_roots(vec![media.to_string_lossy().into_owned()])
            .with_controls(c_no, None)
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_SESSION_SETTLEMENT.into(),
            ]),
    );
    let (sid_a, rev_a) = match stream_a.wait_event(Duration::from_secs(8), |ev| {
        matches!(
            ev,
            CatalogStreamEvent::Snapshot {
                session_id: Some(_),
                complete: true,
                ..
            } | CatalogStreamEvent::Delta {
                complete: Some(true),
                ..
            }
        )
    }) {
        CatalogStreamEvent::Snapshot {
            session_id: Some(sid),
            coord_revision: rev,
            ..
        }
        | CatalogStreamEvent::Delta {
            session_id: sid,
            coord_revision: rev,
            ..
        } => (sid, rev),
        _ => unreachable!(),
    };
    let u_id = agent.send_rpc(
        HOST_UNPROJECT,
        json!({
            "session_id": sid_a,
            "coord_revision": rev_a,
            "position_cube": [0.0, 0.0, 0.0],
            "k": 1,
        }),
    );
    let u_reply = agent.wait_reply(u_id, Duration::from_secs(5));
    assert_eq!(
        u_reply["error"]["code"].as_i64(),
        Some(RpcError::UNPROJECT_UNSUPPORTED),
        "supports_unproject=false must fail fast: {u_reply}"
    );
    assert!(
        no_unproj_drv
            .events()
            .iter()
            .all(|e| e["event"] != "layout_unproject"),
        "layout.unproject must never be sent to a layout with supports_unproject=false"
    );
    drop(stream_a);

    // Part B (Nit #10): DwellGate counts pending viewport unprojects toward MAX_IN_FLIGHT (2),
    // preventing unbounded concurrent unprojects and decrementing cleanly on failure/completion.
    fs::write(hold_drv.data_dir.join("hold-unproject"), "").unwrap();
    fs::write(hold_drv.data_dir.join("fail-unproject"), "").unwrap();

    let mut c_hold = ControlValues::new();
    c_hold.insert(LAYOUT.into(), ControlValue::Text("hold_layout::seq".into()));
    let stream_b = StreamSession::open(
        &harness.api,
        ProjectionRequest::new(50)
            .with_roots(vec![media.to_string_lossy().into_owned()])
            .with_controls(c_hold, None)
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_SESSION_SETTLEMENT.into(),
                CAPABILITY_SESSION_VIEWPORT.into(),
            ]),
    );
    let (sid_b, epoch_b, rev_b) = match stream_b.wait_event(Duration::from_secs(8), |ev| {
        matches!(
            ev,
            CatalogStreamEvent::Snapshot {
                session_id: Some(_),
                complete: true,
                ..
            } | CatalogStreamEvent::Delta {
                complete: Some(true),
                ..
            }
        )
    }) {
        CatalogStreamEvent::Snapshot {
            session_id: Some(sid),
            stream_epoch,
            coord_revision,
            ..
        }
        | CatalogStreamEvent::Delta {
            session_id: sid,
            stream_epoch,
            coord_revision,
            ..
        } => (sid, stream_epoch, coord_revision),
        _ => unreachable!(),
    };
    agent.wait_event(Duration::from_secs(6), |e| {
        e["event"] == "session_open" && e["params"]["session_id"] == sid_b
    });
    // Wait briefly so reactive.session_open response is processed and DwellGate registers cap_agent.
    thread::sleep(Duration::from_millis(80));

    // Fire 4 manual triggers spaced past the 250ms debounce while hold_layout holds unprojects open.
    for i in 0..4 {
        harness
            .api
            .viewport(&ViewportRequest {
                session_id: sid_b.clone(),
                stream_epoch: epoch_b,
                coord_revision: rev_b,
                position_cube: [i as f32, 0.0, 0.0],
                forward: [0.0, 0.0, -1.0],
                active: true,
                trigger: Some(ViewportTrigger::Manual),
                ..ViewportRequest::default()
            })
            .unwrap();
        thread::sleep(Duration::from_millis(280));
    }
    let held_count = hold_drv
        .events()
        .iter()
        .filter(|e| e["event"] == "layout_unproject")
        .count();
    assert_eq!(
        held_count, 2,
        "MAX_IN_FLIGHT_VIEWPORT_EVENTS (2) must cap pending viewport unprojects, saw {held_count}"
    );

    // Release the held unprojects (they reply with an error, triggering Manual fallback + completion)
    // so in_flight returns to 0 and a subsequent Manual trigger dispatches a 3rd unproject!
    fs::write(hold_drv.data_dir.join("release-unproject"), "").unwrap();
    agent.wait_event(Duration::from_secs(5), |e| {
        e["event"] == "viewport_event" && e["params"]["session_id"] == sid_b
    });
    thread::sleep(Duration::from_millis(300));
    fs::remove_file(hold_drv.data_dir.join("release-unproject")).unwrap();
    fs::remove_file(hold_drv.data_dir.join("fail-unproject")).unwrap();

    // Part C (Should #9): Queue a held host.unproject RPC, then shut down sessions so
    // Pipeline::drop cancels the in-flight HostRpc caller immediately with RpcError::CANCELLED!
    let cancel_rpc = agent.send_rpc(
        HOST_UNPROJECT,
        json!({
            "session_id": sid_b,
            "coord_revision": rev_b,
            "position_cube": [1.0, 1.0, 1.0],
            "k": 1,
        }),
    );
    // Wait until hold_layout receives the 3rd layout.unproject (so it is definitely in flight!).
    hold_drv.wait_event(Duration::from_secs(5), |_| {
        hold_drv
            .events()
            .iter()
            .filter(|e| e["event"] == "layout_unproject")
            .count()
            >= 3
    });
    harness.host.shutdown();
    let cancel_reply = agent.wait_reply(cancel_rpc, Duration::from_secs(5));
    assert_eq!(
        cancel_reply["error"]["code"].as_i64(),
        Some(RpcError::CANCELLED),
        "Pipeline::drop must reply CANCELLED to pending host.unproject callers: {cancel_reply}"
    );
    fs::write(hold_drv.data_dir.join("release-unproject"), "").unwrap();
    drop(stream_b);
}
