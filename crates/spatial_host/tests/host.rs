use std::fs;
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use reqwest::blocking::Client;
use reqwest::Method;
use serde_json::{json, Value};
#[cfg(unix)]
use spatial_api::ControlValues;
use spatial_api::{
    CatalogStreamEvent, PluginPreviewOp, PluginPreviewRequest, ProjectionRequest, SpatialApiClient,
    CAPABILITY_PANEL_V2,
};
#[cfg(unix)]
use spatial_host::composer::{filter_id, HIGHLIGHT, LAYOUT};
use spatial_host::server::Host;
use tiny_http::Server;

const TOKEN: &str = "fixture-host-token";

struct Harness {
    pub url: String,
    pub client: Client,
    pub api: SpatialApiClient,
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
        let thread = thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                if let Ok(Some(request)) = listening.recv_timeout(Duration::from_millis(100)) {
                    let host = host.clone();
                    thread::spawn(move || {
                        let _ = host.handle(request, address);
                    });
                }
            }
        });
        let url = format!("http://{address}");
        Self {
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(10))
                .build()
                .unwrap(),
            api: SpatialApiClient::new(&url).with_token(TOKEN),
            url,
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

fn projection() -> ProjectionRequest {
    ProjectionRequest::new(500).with_client_capabilities(vec![CAPABILITY_PANEL_V2.into()])
}

fn manifest(root: &Path, name: &str, roles: &str) {
    let path = root.join(name);
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("spatial-plugin.toml"),
        format!(
            r#"schema_version = 1
id = "{name}"
version = "1.0.0"
host_api = "^1"
runtime = "rust"
entry = "worker"
{roles}
"#
        ),
    )
    .unwrap();
}

fn disable_config(state: &Path, ids: &[&str]) {
    fs::create_dir_all(state).unwrap();
    fs::write(
        state.join("plugins.toml"),
        ids.iter()
            .map(|id| format!("[plugins.\"builtin:{id}\"]\nenabled = false\n"))
            .collect::<String>(),
    )
    .unwrap();
}

#[test]
fn health_and_ndjson_report_current_session_contract() {
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    fs::create_dir(&plugins).unwrap();
    let harness = Harness::new(scratch.path(), Some(&plugins));
    let health = harness.api.health().unwrap();
    for expected in [
        spatial_api::CAPABILITY_DELTA_STREAM,
        spatial_api::CAPABILITY_GPU_YIELD_ACK,
        spatial_api::CAPABILITY_SESSION_SETTLEMENT,
        spatial_api::CAPABILITY_SESSION_VIEWPORT,
        spatial_api::CAPABILITY_TASK_QUEUE,
    ] {
        assert!(
            health.capabilities.iter().any(|name| name == expected),
            "missing {expected}"
        );
    }
    let response = harness
        .client
        .post(format!("{}/catalog/stream", harness.url))
        .header(spatial_api::AUTH_TOKEN_HEADER, TOKEN)
        .json(&projection())
        .send()
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "application/x-ndjson");
    assert_eq!(response.headers()["cache-control"], "no-store");
    assert_eq!(response.headers()["x-content-type-options"], "nosniff");
}

#[test]
fn single_file_and_invalid_legacy_roots_are_accounted_for_on_the_stream() {
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    fs::create_dir(&plugins).unwrap();
    let image = scratch.path().join("one.png");
    let missing = scratch.path().join("missing");
    fs::write(&image, b"picture").unwrap();
    let harness = Harness::new(scratch.path(), Some(&plugins));
    let request = projection().with_roots(vec![
        image.to_string_lossy().into_owned(),
        missing.to_string_lossy().into_owned(),
    ]);
    // The host names files by their canonical paths.
    let canonical_image = image.canonicalize().unwrap();
    let mut warning = false;
    let mut available = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    harness
        .api
        .stream_catalog(&request, |event| {
            match event {
                CatalogStreamEvent::Warning { message, .. } => {
                    warning |= message.contains("missing") && message.contains("unavailable");
                }
                CatalogStreamEvent::Snapshot { projection, .. } => {
                    available |= projection
                        .points
                        .iter()
                        .any(|point| Path::new(&point.path) == canonical_image);
                }
                _ => {}
            }
            !(warning && available) && Instant::now() < deadline
        })
        .unwrap();
    assert!(
        warning && available,
        "missing-root notice: {warning}, single-file root: {available}"
    );
}

#[test]
fn media_routes_distinguish_missing_targets_from_malformed_requests() {
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    fs::create_dir(&plugins).unwrap();
    let harness = Harness::new(scratch.path(), Some(&plugins));
    for route in ["stream", "download"] {
        let post = |body: Value| {
            harness
                .client
                .post(format!("{}/media/{route}", harness.url))
                .header(spatial_api::AUTH_TOKEN_HEADER, TOKEN)
                .json(&body)
                .send()
                .unwrap()
        };
        assert_eq!(
            post(json!({"source_url": "https://example.invalid/missing.mp4"})).status(),
            404
        );
        assert_eq!(post(json!({"point_key": 12})).status(), 400);
    }
}

#[test]
fn json_requests_accept_bodies_above_the_old_limit_and_reject_oversized_bodies() {
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    fs::create_dir(&plugins).unwrap();
    let harness = Harness::new(scratch.path(), Some(&plugins));
    let post = |size| {
        harness
            .client
            .post(format!("{}/media/stream", harness.url))
            .header(spatial_api::AUTH_TOKEN_HEADER, TOKEN)
            .json(&json!({"padding": "x".repeat(size)}))
            .send()
            .unwrap()
    };
    assert_eq!(
        post(3 * 1024 * 1024).status(),
        404,
        "valid request reached media lookup"
    );
    let oversized = post(16 * 1024 * 1024);
    assert_eq!(oversized.status(), 400);
    assert!(oversized
        .text()
        .unwrap()
        .contains("Request body is too large"));
}

#[test]
fn folder_opens_in_grid_with_bundled_plugins_disabled() {
    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let plugins = scratch.path().join("plugins");
    let folder = scratch.path().join("media");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("one.png"), b"fixture").unwrap();
    fs::write(folder.join("ignored.txt"), b"fixture").unwrap();
    manifest(&plugins, "unused", "");
    disable_config(&state, &["unused"]);
    let harness = Harness::new(&state, Some(&plugins));

    let sources = harness.api.source_schemas().unwrap();
    assert_eq!(sources.schemas.len(), 1);
    assert_eq!(sources.schemas[0].plugin_id, "core.local_fs");
    assert_eq!(sources.schemas[0].widgets[0].id(), "path");
    let root = folder.to_string_lossy().into_owned();
    let response = harness
        .api
        .projection(&projection().with_roots(vec![root]))
        .unwrap();
    assert_eq!(response.projection.total, 1);
    assert_eq!(response.projection.points[0].position, [0.0; 3]);
    assert!(response.panel.find("__grid_spacing").is_some());
    assert_eq!(
        response
            .panel
            .find("__layout")
            .unwrap()
            .value()
            .unwrap()
            .as_text(),
        "core.grid"
    );
    assert!(harness
        .api
        .list_plugins()
        .unwrap()
        .plugins
        .iter()
        .any(|plugin| plugin.id == "builtin:unused" && !plugin.enabled));
}

#[test]
fn every_viewer_route_requires_authentication_and_guards_requests() {
    let state = tempfile::tempdir().unwrap();
    let harness = Harness::new(state.path(), None);
    let routes = [
        (Method::POST, "/catalog/stream"),
        (Method::POST, "/catalog/cancel"),
        (Method::POST, "/projection"),
        (Method::POST, "/viewport"),
        (Method::POST, "/tasks/control"),
        (Method::POST, "/media/stream"),
        (Method::POST, "/media/download"),
        (Method::GET, "/plugins"),
        (Method::POST, "/plugins/preview"),
        (Method::POST, "/plugins/resolve"),
        (Method::POST, "/plugins/install"),
        (Method::POST, "/plugins/rollback"),
        (Method::POST, "/plugins/builtin%3Ademo/enable"),
        (Method::POST, "/plugins/builtin%3Ademo/disable"),
        (Method::POST, "/plugins/builtin%3Ademo/restart"),
        (Method::POST, "/plugins/builtin%3Ademo/uninstall"),
        (Method::POST, "/plugins/builtin%3Ademo/legacy-axes"),
        (Method::PUT, "/plugins/builtin%3Ademo/config"),
        (Method::GET, "/plugins/builtin%3Ademo/logs"),
        (Method::GET, "/sources/schemas"),
        (Method::POST, "/sources/validate"),
        (Method::GET, "/actions/catalog"),
        (Method::GET, "/items/demo%3Aitem/actions"),
        (Method::POST, "/items/action"),
        (Method::POST, "/items/action/job/cancel"),
    ];
    for (method, route) in routes {
        let response = harness
            .client
            .request(method.clone(), format!("{}{route}", harness.url))
            .json(&json!({}))
            .send()
            .unwrap();
        assert_eq!(response.status().as_u16(), 401, "{method} {route}");
    }
    let health: Value = harness
        .client
        .get(format!("{}/health", harness.url))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health.as_object().unwrap().len(), 2);
    for route in ["/projection", "/plugins/builtin%3Ademo/legacy-axes"] {
        let endpoint = format!("{}{route}", harness.url);
        for (name, value, status) in [
            ("Origin", "http://example.invalid", 403),
            ("Host", "example.invalid", 403),
            ("Content-Type", "application/json-invalid", 403),
        ] {
            let request = harness
                .client
                .post(&endpoint)
                .header("X-Spatial-Token", TOKEN)
                .header(name, value)
                .json(&projection());
            assert_eq!(request.send().unwrap().status().as_u16(), status);
        }
    }
    let install = |body: Value| {
        harness
            .client
            .post(format!("{}/plugins/install", harness.url))
            .header("X-Spatial-Token", TOKEN)
            .json(&body)
            .send()
            .unwrap()
            .status()
            .as_u16()
    };
    assert_eq!(install(json!({})), 400, "an install needs a plan");
    assert_eq!(install(json!({"plan_id": "unknown"})), 409);
}

#[test]
fn preview_reports_dependents_and_cascade_persists() {
    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let plugins = scratch.path().join("plugins");
    manifest(
        &plugins,
        "base",
        r#"[[layouts]]
id = "rows"
label = "Rows""#,
    );
    manifest(
        &plugins,
        "dependent",
        r#"[dependencies."builtin:base"]
version = "^1""#,
    );
    let harness = Harness::new(&state, Some(&plugins));
    let preview = harness
        .api
        .preview_plugins(&PluginPreviewRequest {
            op: PluginPreviewOp::Disable,
            plugin_ids: vec!["builtin:base".into()],
            plan_id: None,
        })
        .unwrap();
    assert_eq!(preview.affected_dependents, vec!["builtin:dependent"]);
    assert_eq!(preview.blocked_by_dependents, vec!["builtin:dependent"]);
    assert!(!preview
        .proposed_layout_ids
        .contains(&"base::rows".to_owned()));
    assert!(harness
        .api
        .disable_plugin("builtin:base", false)
        .unwrap_err()
        .contains("dependents"));
    let response = harness.api.disable_plugin("builtin:base", true).unwrap();
    for plugin in response
        .plugins
        .iter()
        .filter(|plugin| plugin.id.starts_with("builtin:"))
    {
        assert!(!plugin.enabled);
    }
    drop(harness);
    let reopened = Harness::new(&state, Some(&plugins));
    assert!(reopened
        .api
        .list_plugins()
        .unwrap()
        .plugins
        .iter()
        .filter(|plugin| plugin.id.starts_with("builtin:"))
        .all(|plugin| !plugin.enabled));
}

#[test]
fn reconnect_starts_with_full_baseline_then_delivers_item_delta() {
    let scratch = tempfile::tempdir().unwrap();
    let folder = scratch.path().join("media");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("first.png"), b"first").unwrap();
    let harness = Harness::new(scratch.path(), None);
    let request = projection().with_roots(vec![folder.to_string_lossy().into_owned()]);
    let initial = full_frame(&harness.api, &request, 1);
    let reconnection = request.clone().with_session(&initial.0, initial.1);
    let mut baseline = false;
    let mut updated = false;
    harness
        .api
        .stream_catalog(&reconnection, |event| match event {
            CatalogStreamEvent::Snapshot {
                session_id,
                stream_epoch,
                coord_revision,
                projection,
                ..
            } => {
                assert!(!baseline);
                assert_eq!(session_id.as_ref(), Some(&initial.0));
                assert!(stream_epoch > initial.1);
                assert_eq!(coord_revision, initial.2);
                assert_eq!(projection.points[0].image_id, initial.3.points[0].image_id);
                fs::write(folder.join("second.png"), b"second").unwrap();
                baseline = true;
                true
            }
            CatalogStreamEvent::Delta { upserts, .. }
                if upserts
                    .iter()
                    .any(|point| point.path.ends_with("second.png")) =>
            {
                assert!(baseline);
                updated = true;
                false
            }
            _ => true,
        })
        .unwrap();
    assert!(updated);
    let stale = request.clone().with_session(&initial.0, initial.1);
    let response = harness
        .client
        .post(format!("{}/projection", harness.url))
        .header("X-Spatial-Token", TOKEN)
        .json(&stale)
        .send()
        .unwrap();
    assert_eq!(response.status().as_u16(), 410);
    let unknown = request.with_session("unknown", 1);
    let response = harness
        .client
        .post(format!("{}/projection", harness.url))
        .header("X-Spatial-Token", TOKEN)
        .json(&unknown)
        .send()
        .unwrap();
    assert_eq!(response.status().as_u16(), 410);
    assert_eq!(response.json::<Value>().unwrap()["kind"], "session_expired");
    let modern = unknown.clone().with_client_capabilities(vec![
        CAPABILITY_PANEL_V2.into(),
        spatial_api::CAPABILITY_SESSION_SETTLEMENT.into(),
    ]);
    let response = harness
        .client
        .post(format!("{}/catalog/stream", harness.url))
        .header("X-Spatial-Token", TOKEN)
        .json(&modern)
        .send()
        .unwrap();
    assert_eq!(response.status().as_u16(), 410);
    let mut expired = false;
    harness.api.stream_catalog(&unknown, |event| {
        expired = matches!(event, CatalogStreamEvent::SessionExpired { ref session_id, .. } if session_id == "unknown");
        false
    }).unwrap();
    assert!(expired);
    let mut reload = modern;
    reload.force_reload = true;
    let mut restarted = false;
    harness
        .api
        .stream_catalog(&reload, |event| {
            let CatalogStreamEvent::Snapshot {
                session_id: Some(id),
                complete,
                ..
            } = event
            else {
                panic!("expected a new session baseline");
            };
            assert_ne!(id, "unknown");
            assert!(!complete);
            restarted = true;
            false
        })
        .unwrap();
    assert!(restarted);
}

#[test]
fn off_page_growth_publishes_total_without_replacing_the_full_page() {
    let scratch = tempfile::tempdir().unwrap();
    let folder = scratch.path().join("media");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("existing.png"), b"image").unwrap();
    let harness = Harness::new(scratch.path(), None);
    let mut request = projection().with_roots(vec![folder.to_string_lossy().into_owned()]);
    request.limit = 1;
    let initial = full_frame(&harness.api, &request, 1);
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut saw_total = false;
    let mut baseline = false;
    harness
        .api
        .stream_catalog(&request.with_session(&initial.0, initial.1), |event| {
            match event {
                CatalogStreamEvent::Snapshot { projection, .. } => {
                    assert!(!baseline, "off-page growth must arrive as a delta");
                    assert_eq!(
                        projection.points[0].point_key,
                        initial.3.points[0].point_key
                    );
                    baseline = true;
                    fs::write(folder.join("000_early.png"), b"image").unwrap();
                    harness
                        .api
                        .control_task(&spatial_api::TaskControlRequest {
                            session_id: initial.0.clone(),
                            task_id: "core:scan".into(),
                            action: spatial_api::TaskControlAction::RunNow,
                        })
                        .unwrap();
                }
                CatalogStreamEvent::Delta {
                    total: Some(2),
                    upserts,
                    removals,
                    coord_revision,
                    ..
                } => {
                    assert!(upserts.is_empty());
                    assert!(removals.is_empty());
                    assert_eq!(coord_revision, initial.2);
                    saw_total = true;
                    return false;
                }
                _ => {}
            }
            Instant::now() < deadline
        })
        .unwrap();
    assert!(saw_total);
}

type Frame = (String, u64, u64, spatial_api::ProjectionPage);

fn full_frame(api: &SpatialApiClient, request: &ProjectionRequest, count: usize) -> Frame {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut frame: Option<Frame> = None;
    api.stream_catalog(request, |event| {
        match event {
            CatalogStreamEvent::Snapshot {
                session_id: Some(id),
                stream_epoch,
                coord_revision,
                projection,
                ..
            } => {
                frame = Some((id, stream_epoch, coord_revision, *projection));
            }
            CatalogStreamEvent::Delta {
                upserts, removals, ..
            } => {
                if let Some((_, _, _, page)) = &mut frame {
                    page.points.retain(|point| {
                        point
                            .point_key
                            .as_ref()
                            .is_none_or(|key| !removals.contains(key))
                    });
                    for point in upserts {
                        if let Some(existing) = page
                            .points
                            .iter_mut()
                            .find(|existing| existing.point_key == point.point_key)
                        {
                            *existing = point;
                        } else {
                            page.points.push(point);
                        }
                    }
                }
            }
            _ => {}
        }
        Instant::now() < deadline
            && frame
                .as_ref()
                .is_none_or(|frame| frame.3.points.len() < count)
    })
    .unwrap();
    let frame = frame.expect("stream baseline");
    assert_eq!(frame.3.points.len(), count);
    frame
}

#[cfg(unix)]
mod live_plugin {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::{BufRead, BufReader, Write};
    use std::os::fd::FromRawFd;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::sync::mpsc;

    use spatial_api::{
        ActionExecuteRequest, ActionJobStatus, PluginStatus, TypedEffect,
        CAPABILITY_ACTIVITY_EVENTS, CAPABILITY_GPU_YIELD_ACK, CAPABILITY_POINT_KEYS,
    };
    use spatial_host::catalog::approved_path;
    use spatial_host::session::{Sessions, Stream};
    use spatial_host::supervisor::{CallOptions, ReadGrant, Supervisor, SupervisorOptions};
    use spatial_plugin_protocol::content::methods::*;
    use spatial_plugin_protocol::{
        read_frame, write_json_rpc, EnrichBatchParams, FrameKind, LayoutProjectParams,
        MemoryBudget, RpcError, RpcMessage, RpcNotification, RpcRequest, RpcResponse,
        SourceIngestParams,
    };

    fn executable(root: &Path, name: &str) {
        let path = root.join(name).join("worker");
        let binary = std::env::current_exe().unwrap();
        let escaped = binary.to_str().unwrap().replace('\'', "'\"'\"'");
        fs::write(
            &path,
            format!(
                "#!/bin/sh\nexec '{escaped}' --exact live_plugin::plugin_process --nocapture\n"
            ),
        )
        .unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }

    fn notification(socket: &mut UnixStream, method: &str, value: Value) {
        write_json_rpc(
            socket,
            &RpcMessage::Notification(RpcNotification::new(method, value)),
        )
        .unwrap();
    }

    fn reply(socket: &mut UnixStream, req: &RpcRequest, value: Value) {
        write_json_rpc(
            socket,
            &RpcMessage::Response(RpcResponse::ok(req.id.clone(), value)),
        )
        .unwrap();
    }

    fn layout(socket: &mut UnixStream, request: &RpcRequest, data: &Path) {
        if let Ok(mode) = fs::read_to_string(data.join("fail-layout")) {
            if mode == "result" {
                reply(socket, request, json!({"error":"Layout rejected"}));
            } else {
                let code = if mode == "missing" {
                    RpcError::METHOD_NOT_FOUND
                } else {
                    RpcError::INTERNAL_ERROR
                };
                write_json_rpc(
                    socket,
                    &RpcMessage::Response(RpcResponse::err(
                        request.id.clone(),
                        RpcError::new(code, "Layout rejected"),
                    )),
                )
                .unwrap();
            }
            return;
        }
        let params: LayoutProjectParams = serde_json::from_value(request.params.clone()).unwrap();
        let mut x = 41.0;
        if params.offset == 2 && data.join("block-offset-layout").exists() {
            fs::write(data.join("layout-blocked"), "").unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !data.join("release-layout").exists() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            x = 99.0;
        }
        if data.join("filter-layout").exists() {
            let mut visible = params.item_ids.iter().skip(2);
            let points: Vec<_> = visible
                .clone()
                .skip(params.offset)
                .take(params.limit)
                .map(|id| json!({"item_id":id,"position":[x, 0.0, 0.0]}))
                .collect();
            let values: std::collections::BTreeMap<_, _> = visible
                .by_ref()
                .map(|id| (id, json!({"score":0.88,"detail":"pdf · page 2"})))
                .collect();
            reply(
                socket,
                request,
                json!({
                    "frame_id":"search", "points":points, "excluded_ids":params.item_ids.iter().take(2).collect::<Vec<_>>(),
                    "scores":{"label":"Similar matches","values":values},
                }),
            );
            return;
        }
        let positions: Vec<_> = params
            .item_ids
            .iter()
            .enumerate()
            .skip(params.offset)
            .take(params.limit)
            .map(|(index, id)| json!({"item_id": id,"position": [x, index as f32, 0.0]}))
            .collect();
        if !positions.is_empty() && data.join("hold-layout").exists() {
            return;
        }
        reply(
            socket,
            request,
            json!({"frame_id":"demo", "points":positions, "summary":"Demo layout"}),
        );
    }

    fn read_callback(socket: &mut UnixStream, item_id: u64, index: usize) -> Value {
        write_json_rpc(
            socket,
            &RpcMessage::Request(RpcRequest::new(
                42,
                "host.read_item",
                json!({"item_id":item_id,"repr_index":index,"max_bytes":1024}),
            )),
        )
        .unwrap();
        let payload = read_frame(socket, None).unwrap().unwrap();
        if payload.kind == FrameKind::BinaryAttachment {
            let (header, bytes) = payload.decode_attachment().unwrap();
            assert_eq!(header.msg_id, 42);
            assert_eq!(header.attachment_id, 0);
            let result = read_frame(socket, None)
                .unwrap()
                .unwrap()
                .decode_json_rpc()
                .unwrap();
            let RpcMessage::Response(result) = result else {
                panic!("expected response")
            };
            return json!({"bytes":String::from_utf8_lossy(bytes), "result":result.result});
        }
        let RpcMessage::Response(response) = payload.decode_json_rpc().unwrap() else {
            panic!("expected denial")
        };
        json!({"error":response.error.unwrap().code})
    }

    fn editor_sections(values: &ControlValues, layout: bool) -> Value {
        let control = |id: &str| {
            let value = values
                .get(id)
                .map_or_else(String::new, spatial_api::ControlValue::as_text);
            json!({"id":format!("card-{id}"),"label":id,"children":[
                {"kind":"text","id":id,"label":id,"value":value,"submits":false,"persist":"view"}
            ]})
        };
        if layout {
            json!([control("left"), control("middle")])
        } else {
            json!([control("right")])
        }
    }

    #[test]
    fn plugin_process() {
        let Ok(raw) = std::env::var("SPATIAL_HOST_FD") else {
            return;
        };
        let alias = std::env::var("SPATIAL_PLUGIN_ALIAS").unwrap();
        if alias == "embeddings" {
            spatial_plugin_embeddings::server().run().unwrap();
            return;
        }
        let mut socket = unsafe { UnixStream::from_raw_fd(raw.parse().unwrap()) };
        let data = std::path::PathBuf::from(std::env::var_os("SPATIAL_DATA_DIR").unwrap());
        fs::write(data.join("pid"), std::process::id().to_string()).unwrap();
        if alias == "unlucky" {
            std::process::exit(17)
        }
        let budget = MemoryBudget::default_plugin();
        while let Ok(Some(frame)) = read_frame(&mut socket, Some(&budget)) {
            if frame.kind == FrameKind::BinaryAttachment {
                continue;
            }
            let Ok(message) = frame.decode_json_rpc() else {
                continue;
            };
            let RpcMessage::Request(request) = message else {
                if let RpcMessage::Notification(note) = message {
                    if note.method == "host.yield_ack" {
                        fs::write(data.join("ack"), note.params["seq"].to_string()).unwrap();
                    } else if note.method == CANCEL_REQUEST {
                        fs::write(
                            data.join("cancelled-ingest"),
                            note.params["request_id"].to_string(),
                        )
                        .unwrap();
                    }
                }
                continue;
            };
            match request.method.as_str() {
                PLUGIN_HELLO => {
                    if alias == "sluggish" {
                        // Healthy, but slow to answer, as on a machine with a stalled disk.
                        thread::sleep(SLUGGISH_HELLO);
                    }
                    reply(
                        &mut socket,
                        &request,
                        json!({"protocol_version":1,"plugin_version":"1.0.0"}),
                    )
                }
                PLUGIN_CONFIGURE => {
                    reply(&mut socket, &request, Value::Null);
                    if alias == "alpha" || alias == "beta" {
                        notification(
                            &mut socket,
                            PLUGIN_ACTIVITY,
                            json!({
                                "busy_local_gpu": true, "local_gpu_shared": true, "active_jobs": 1,
                                "evict_to_mib": if alias == "alpha" { 500 } else { 300 },
                                "yield_request": if alias == "alpha" { 42 } else { 43 },
                            }),
                        );
                    }
                }
                "test.request_yield" => {
                    notification(
                        &mut socket,
                        PLUGIN_ACTIVITY,
                        json!({
                            "busy_local_gpu": true, "local_gpu_shared": true,
                            "yield_request": request.params["seq"],
                        }),
                    );
                    reply(&mut socket, &request, Value::Null);
                }
                PLUGIN_HEALTH => reply(&mut socket, &request, json!({"ok":true})),
                SOURCE_VALIDATE if matches!(alias.as_str(), "plot" | "plot-secondary") => {
                    let config = &request.params["config"];
                    let path = config["path"].as_str().unwrap_or_default();
                    reply(
                        &mut socket,
                        &request,
                        json!({
                            "valid": Path::new(path).exists(),
                            "normalized": config,
                        }),
                    );
                }
                SOURCE_INGEST => {
                    let params: SourceIngestParams =
                        serde_json::from_value(request.params.clone()).unwrap();
                    if matches!(alias.as_str(), "plot" | "plot-secondary") {
                        let config = &params.entries[0].config;
                        let items: Vec<_> = ["path", "outside"]
                            .into_iter()
                            .filter_map(|key| {
                                let path = config.get(key)?.as_text();
                                if !Path::new(&path).is_file() {
                                    return None;
                                }
                                Some(json!({
                                    "item_key": format!("{alias}:{key}"), "primary_kind": "image",
                                    "local_file": path,
                                    "face_label": key,
                                    "representations": [{"role": "primary", "mime": "image/png",
                                        "access": {"kind": "file_path", "path": path}}],
                                }))
                            })
                            .collect();
                        notification(
                            &mut socket,
                            SOURCE_ITEMS,
                            json!({
                                "ingest_id": params.ingest_id, "seq": 0, "items": items, "complete": true,
                            }),
                        );
                        reply(&mut socket, &request, Value::Null);
                        continue;
                    }
                    let mode = params.entries[0]
                        .config
                        .get("test_mode")
                        .map(spatial_api::ControlValue::as_text);
                    if let Some(mode) = mode.as_deref() {
                        fs::write(data.join("last-ingest"), params.ingest_id.to_string()).unwrap();
                        fs::write(
                            data.join("last-ingest-call"),
                            request.id.as_u64().unwrap().to_string(),
                        )
                        .unwrap();
                        notification(
                            &mut socket,
                            SOURCE_ITEMS,
                            json!({
                                "ingest_id":params.ingest_id, "seq":1, "progress_message":"Fetching fixtures",
                                "warnings":["Fixture warning"], "items":[]
                            }),
                        );
                        if mode == "hold" {
                            continue;
                        }
                        if mode == "fail" {
                            write_json_rpc(
                                &mut socket,
                                &RpcMessage::Response(RpcResponse::err(
                                    request.id,
                                    RpcError::new(
                                        RpcError::INTERNAL_ERROR,
                                        "Fixture ingest failed",
                                    ),
                                )),
                            )
                            .unwrap();
                            continue;
                        }
                    }
                    notification(
                        &mut socket,
                        SOURCE_ITEMS,
                        json!({
                            "ingest_id":params.ingest_id, "seq":2, "complete":true, "items":[
                                {"item_key":"demo:item", "primary_kind":"video", "face_label":"Item",
                                 "representations":[{"role":"primary","mime":"video/mp4",
                                    "access":{"kind":"plugin_stream","handle":std::process::id().to_string()}}]}
                            ]
                        }),
                    );
                    reply(&mut socket, &request, Value::Null);
                }
                MEDIA_RESOLVE_STREAM | MEDIA_DOWNLOAD if data.join("media-error").is_file() => {
                    let code = if fs::read_to_string(data.join("media-error")).unwrap() == "cancel"
                    {
                        RpcError::CANCELLED
                    } else {
                        RpcError::INTERNAL_ERROR
                    };
                    write_json_rpc(
                        &mut socket,
                        &RpcMessage::Response(RpcResponse::err(
                            request.id,
                            RpcError::new(code, "Fixture media resolution failed"),
                        )),
                    )
                    .unwrap();
                }
                MEDIA_RESOLVE_STREAM => reply(
                    &mut socket,
                    &request,
                    json!({"video": {"url": format!(
                        "https://example.test/{}",
                        request.params["handle"].as_str().unwrap()
                    )}}),
                ),
                ACTION_LIST if alias == "url-catalog" => {
                    reply(
                        &mut socket,
                        &request,
                        json!({"actions": [{
                            "id": "download", "plugin_id": "builtin:url-catalog", "label": "Download",
                            "dynamic_state": true, "effects": ["set_action_state"]
                        }]}),
                    );
                }
                ACTION_LIST => {
                    let disabled = data.join("list-disabled").exists();
                    let label = if disabled {
                        "Disabled save"
                    } else {
                        "Listed save"
                    };
                    reply(
                        &mut socket,
                        &request,
                        json!({"actions": [{
                            "id": "save", "plugin_id": "builtin:demo", "label": label,
                            "disabled": disabled, "dynamic_state": true,
                            "effects": ["set_action_state"]
                        }]}),
                    );
                }
                ACTION_STATE if alias == "url-catalog" => {
                    reply(&mut socket, &request, json!({"actions": []}));
                }
                ACTION_STATE => {
                    let state = fs::read_to_string(data.join("action-state")).unwrap();
                    let (label, value, disabled) = match state.as_str() {
                        "completed" => ("Show in file browser", "saved.mp4", false),
                        "failed" => ("Try again", "Download failed", false),
                        "running" => ("Saving", "Saving 10%", true),
                        _ => {
                            write_json_rpc(
                                &mut socket,
                                &RpcMessage::Response(RpcResponse::err(
                                    request.id,
                                    RpcError::new(RpcError::INTERNAL_ERROR, "State unavailable"),
                                )),
                            )
                            .unwrap();
                            continue;
                        }
                    };
                    reply(
                        &mut socket,
                        &request,
                        json!({"actions": [{
                            "id": "save", "plugin_id": "builtin:demo", "label": label, "value": value,
                            "disabled": disabled, "job_state": {"status": state}
                        }]}),
                    );
                }
                ACTION_EXECUTE if alias == "url-catalog" => {
                    let job = &request.params["job_id"];
                    notification(
                        &mut socket,
                        ACTION_UPDATE,
                        json!({
                            "job_id": job, "state": {"status": "running", "progress": 0.42}
                        }),
                    );
                    reply(
                        &mut socket,
                        &request,
                        json!({"effects": [{
                            "kind": "set_action_state", "job_id": job, "state": {"status": "running"}
                        }]}),
                    );
                }
                ACTION_CANCEL if alias == "url-catalog" => {
                    let terminal = fs::read_to_string(data.join("terminal")).unwrap();
                    notification(
                        &mut socket,
                        ACTION_UPDATE,
                        json!({
                            "job_id": request.params["job_id"],
                            "state": {"status": terminal}
                        }),
                    );
                    reply(&mut socket, &request, Value::Null);
                }
                ACTION_EXECUTE => {
                    let job_file = data.join("job");
                    let job_id = fs::read_to_string(&job_file).unwrap_or_else(|_| {
                        let job_id = request.params["job_id"].as_str().unwrap().to_owned();
                        fs::write(job_file, &job_id).unwrap();
                        fs::write(data.join("action-state"), "running").unwrap();
                        job_id
                    });
                    reply(
                        &mut socket,
                        &request,
                        json!({"effects": [{
                            "kind": "set_action_state", "job_id": job_id, "state": {"status": "running"}
                        }]}),
                    );
                }
                LAYOUT_PROJECT if alias == "alpha" => {
                    let params: LayoutProjectParams =
                        serde_json::from_value(request.params.clone()).unwrap();
                    let rejected = params
                        .control_values
                        .get("left")
                        .is_some_and(|value| value.as_text() == "bad");
                    reply(
                        &mut socket,
                        &request,
                        json!({
                            "frame_id":"editor",
                            "sections":editor_sections(&params.control_values, true),
                            "error":rejected.then_some("Rejected left"),
                            "clear_drafts":rejected,
                        }),
                    );
                }
                ENRICH_BATCH if alias == "beta" => {
                    let params: EnrichBatchParams =
                        serde_json::from_value(request.params.clone()).unwrap();
                    reply(
                        &mut socket,
                        &request,
                        json!({"sections":editor_sections(&params.control_values, false)}),
                    );
                }
                LAYOUT_PROJECT => layout(&mut socket, &request, &data),
                ENRICH_BATCH if alias == "probe-reader" => {
                    let params: EnrichBatchParams =
                        serde_json::from_value(request.params.clone()).unwrap();
                    let mut results = Vec::new();
                    for item in params.items {
                        let read = read_callback(&mut socket, item.item_id, 0);
                        let observed =
                            json!({ "read": read.get("bytes").is_some(), "facets": item.facets });
                        fs::write(
                            data.join(item.item_key.as_str().replace(':', "-")),
                            observed.to_string(),
                        )
                        .unwrap();
                        results.push(json!({"item_id": item.item_id, "gen": item.gen,
                            "request_id": params.request_id, "attributes": {"checked": true}}));
                    }
                    reply(&mut socket, &request, json!({"results": results}));
                }
                ENRICH_BATCH if alias == "reader" => {
                    let params = &request.params;
                    let requested = params["request_id"].as_u64().unwrap();
                    let result = read_callback(&mut socket, requested, 0);
                    reply(&mut socket, &request, result);
                }
                ENRICH_BATCH if alias == "ranker" => {
                    let params: EnrichBatchParams =
                        serde_json::from_value(request.params.clone()).unwrap();
                    if params
                        .items
                        .iter()
                        .any(|item| item.item_key.as_str().contains("poison"))
                    {
                        let mut log = fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(data.join("crashes"))
                            .unwrap();
                        writeln!(log, "{}", params.items.len()).unwrap();
                        std::process::exit(17);
                    }
                    let results: Vec<_> = params.items.iter().map(|item| json!({
                        "item_id":item.item_id, "request_id":params.request_id, "gen":item.gen, "scores":{"rank":if item.item_key.as_str().ends_with("/a.png") { 0.2 } else { 0.8 }}
                    })).collect();
                    reply(&mut socket, &request, json!({"results":results}));
                }
                _ => reply(&mut socket, &request, Value::Null),
            }
        }
    }

    #[test]
    fn standalone_validated_source_grants_probe_and_enrichment_reads() {
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path();
        let state = root.join("state");
        let plugins = root.join("plugins");
        let images = root.join("standalone");
        fs::create_dir(&images).unwrap();
        let media = images.join("sample.png");
        let secondary = root.join("secondary");
        fs::create_dir(&secondary).unwrap();
        let anchor = secondary.join("anchor.png");
        let outside = secondary.join("sample.png");
        // A PNG header is enough for dimensions, with no external image fixture.
        let header = [
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0, 0, 32, 0,
            0, 0, 24, 8, 2, 0, 0, 0,
        ];
        fs::write(&media, header).unwrap();
        fs::write(&outside, header).unwrap();
        fs::write(&anchor, header).unwrap();
        for alias in ["plot", "plot-secondary"] {
            manifest(&plugins, alias, "[[sources]]\nid = 'plot'\nlabel = 'Plot'");
            executable(&plugins, alias);
        }
        manifest(
            &plugins,
            "probe-reader",
            r#"
[[enrichers]]
id = "read"
provides = ["checked"]
[[enrichers.accepts]]
role = "primary"
mime = ["image/png"]
"#,
        );
        executable(&plugins, "probe-reader");
        let harness = Harness::new(&state, Some(&plugins));
        let primary = spatial_api::SourceEntry {
            plugin_id: "builtin:plot".into(),
            entry_id: "standalone".into(),
            config: [
                (
                    "path".into(),
                    spatial_api::ControlValue::Text(media.to_string_lossy().into_owned()),
                ),
                (
                    "outside".into(),
                    spatial_api::ControlValue::Text(outside.to_string_lossy().into_owned()),
                ),
            ]
            .into(),
        };
        let secondary = spatial_api::SourceEntry {
            plugin_id: "builtin:plot-secondary".into(),
            entry_id: "secondary".into(),
            config: [(
                "path".into(),
                spatial_api::ControlValue::Text(anchor.to_string_lossy().into_owned()),
            )]
            .into(),
        };
        let request = projection().with_sources(vec![primary, secondary]);
        let projection = harness.api.projection(&request).unwrap().projection;
        let inside = projection
            .points
            .iter()
            .find(|point| point.point_key.as_deref() == Some("plot:path"))
            .unwrap();
        assert_eq!((inside.width, inside.height), (Some(32), Some(24)));
        let outside = projection
            .points
            .iter()
            .find(|point| point.point_key.as_deref() == Some("plot:outside"))
            .unwrap();
        assert_eq!((outside.width, outside.height), (None, None));
        let secondary = projection
            .points
            .iter()
            .find(|point| point.point_key.as_deref() == Some("plot-secondary:path"))
            .unwrap();
        assert_eq!((secondary.width, secondary.height), (Some(32), Some(24)));

        let readings = fs::read_dir(state.join("plugins"))
            .unwrap()
            .filter_map(|entry| entry.ok())
            .find(|entry| entry.path().join("plot-path").is_file())
            .unwrap()
            .path();
        let read = |file| {
            serde_json::from_slice::<Value>(&fs::read(readings.join(file)).unwrap()).unwrap()
        };
        let inside = read("plot-path");
        assert_eq!(inside["read"], true);
        assert!(inside["facets"]["std.created_at"].is_number(), "{inside}");
        assert_eq!(read("plot-outside")["read"], false);
        assert_eq!(read("plot-secondary-path")["read"], true);
    }

    #[test]
    fn local_scan_keeps_media_in_shared_plugin_source_folders() {
        use spatial_api::{ControlValue, SourceEntry};

        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        let local = scratch.path().join("local");
        let shared = local.join("shared");
        fs::create_dir_all(&shared).unwrap();
        let plot = shared.join("plot.png");
        let ordinary = shared.join("ordinary.png");
        fs::write(&plot, b"plot").unwrap();
        fs::write(&ordinary, b"ordinary image").unwrap();
        manifest(&plugins, "plot", "[[sources]]\nid = 'plot'\nlabel = 'Plot'");
        executable(&plugins, "plot");
        let harness = Harness::new(&state, Some(&plugins));

        for path in [&shared, &plot] {
            let request = projection()
                .with_roots(vec![local.to_string_lossy().into_owned()])
                .with_sources(vec![SourceEntry {
                    plugin_id: "builtin:plot".into(),
                    entry_id: "shared".into(),
                    config: [(
                        "path".into(),
                        ControlValue::Text(path.to_string_lossy().into_owned()),
                    )]
                    .into(),
                }]);
            let page = harness.api.projection(&request).unwrap().projection;
            assert_eq!(page.total, 2, "{path:?}");
            for path in [&plot, &ordinary] {
                assert!(page
                    .points
                    .iter()
                    .any(|point| point.path == path.to_string_lossy()));
            }
        }
    }

    #[test]
    fn local_scan_skips_managed_url_cache_under_a_custom_path() {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        let media = scratch.path().join("media");
        let cache = media.join("custom-cache");
        fs::create_dir_all(&state).unwrap();
        for dir in ["catalogs", "downloads"] {
            let managed = cache.join("v1").join(dir);
            fs::create_dir_all(&managed).unwrap();
            fs::write(managed.join("managed.png"), b"managed").unwrap();
        }
        let ordinary = cache.join("ordinary.png");
        fs::write(&ordinary, b"ordinary image").unwrap();
        fs::write(
            state.join("plugins.toml"),
            format!(
                "[plugins.\"builtin:url-catalog\".settings]\ncache_dir = {:?}\n",
                cache.to_string_lossy()
            ),
        )
        .unwrap();
        manifest(&plugins, "url-catalog", "");
        executable(&plugins, "url-catalog");
        let harness = Harness::new(&state, Some(&plugins));
        let request = projection().with_roots(vec![media.to_string_lossy().into_owned()]);
        let page = harness.api.projection(&request).unwrap().projection;
        assert_eq!(page.total, 1);
        assert_eq!(page.points[0].path, ordinary.to_string_lossy());
    }

    #[test]
    fn download_running_progress_and_terminal_states_reach_the_session_stream() {
        for (terminal, expected) in [
            ("completed", ActionJobStatus::Completed),
            ("failed", ActionJobStatus::Failed),
            ("cancelled", ActionJobStatus::Cancelled),
        ] {
            let scratch = tempfile::tempdir().unwrap();
            let state = scratch.path().join("state");
            let plugins = scratch.path().join("plugins");
            manifest(
                &plugins,
                "url-catalog",
                r#"cache_version = "1"
[[sources]]
id = "url-catalog"
label = "Web URL"
[[actions]]
id = "download"
label = "Download"
dynamic_state = true
effects = ["set_action_state"]
"#,
            );
            executable(&plugins, "url-catalog");
            let harness = Harness::new(&state, Some(&plugins));
            let request = projection()
                .with_sources(vec![
                    spatial_api::UrlCatalog::new("https://example.test").to_source_entry()
                ]);
            let deadline = Instant::now() + Duration::from_secs(8);
            let mut session = None;
            let mut job = None;
            let mut updates = Vec::new();
            harness
                .api
                .stream_catalog(&request, |event| {
                    let points = match event {
                        CatalogStreamEvent::Snapshot {
                            session_id,
                            projection,
                            ..
                        } => {
                            session = session_id;
                            projection.points
                        }
                        CatalogStreamEvent::Delta { upserts, .. } => upserts,
                        CatalogStreamEvent::ActionState {
                            job_id,
                            action_id,
                            point_key,
                            state: update,
                        } => {
                            assert_eq!(Some(&job_id), job.as_ref());
                            assert_eq!(action_id, "url-catalog::download");
                            assert!(point_key.is_some());
                            updates.push((update.status, update.progress));
                            if update.status != ActionJobStatus::Running {
                                return false;
                            }
                            if update.progress.is_some() {
                                harness.api.cancel_action(&job_id).unwrap();
                            }
                            Vec::new()
                        }
                        _ => Vec::new(),
                    };
                    if job.is_none() {
                        if let Some(point_key) =
                            points.into_iter().find_map(|point| point.point_key)
                        {
                            let data = fs::read_dir(state.join("plugins"))
                                .unwrap()
                                .next()
                                .unwrap()
                                .unwrap()
                                .path();
                            fs::write(data.join("terminal"), terminal).unwrap();
                            let downloads = data.join("cache/v1/downloads");
                            fs::create_dir_all(&downloads).unwrap();
                            assert_eq!(
                                harness
                                    .api
                                    .action_catalog()
                                    .unwrap()
                                    .catalog_downloads_directory
                                    .as_deref(),
                                downloads.canonicalize().unwrap().to_str(),
                            );
                            job = harness
                                .api
                                .execute_action(&ActionExecuteRequest {
                                    session_id: session.clone(),
                                    action_id: "url-catalog::download".into(),
                                    point_keys: vec![point_key],
                                    current_entries: Vec::new(),
                                    download_directory: None,
                                    value: None,
                                    space_position: None,
                                })
                                .unwrap()
                                .job_id;
                        }
                    }
                    Instant::now() < deadline
                })
                .unwrap();
            assert_eq!(
                updates,
                [
                    (ActionJobStatus::Running, None),
                    (ActionJobStatus::Running, Some(0.42)),
                    (expected, None),
                ]
            );
        }
    }

    #[test]
    fn item_actions_preserve_live_descriptors_and_fall_back_to_static_state() {
        let scratch = tempfile::tempdir().unwrap();
        let plugins = scratch.path().join("plugins");
        let state = scratch.path().join("state");
        manifest(
            &plugins,
            "demo",
            r#"[[sources]]
id = "demo"
label = "Demo"
[[actions]]
id = "save"
label = "Save"
dynamic_state = true
effects = ["set_action_state"]
"#,
        );
        executable(&plugins, "demo");
        let harness = Harness::new(&state, Some(&plugins));
        let request = projection()
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_POINT_KEYS.into(),
            ])
            .with_sources(vec![spatial_api::SourceEntry {
                plugin_id: "builtin:demo".into(),
                entry_id: "a".into(),
                config: ControlValues::new(),
            }]);
        let (_, _, _, frame) = full_frame(&harness.api, &request, 1);
        let point_key = frame.points[0].point_key.as_deref().unwrap();
        let data = fs::read_dir(state.join("plugins"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let action = || {
            harness
                .api
                .item_actions(point_key)
                .unwrap()
                .actions
                .into_iter()
                .find(|action| action.id == "demo::save")
                .unwrap()
        };
        for (worker_state, status, label, value, disabled) in [
            (
                "completed",
                ActionJobStatus::Completed,
                "Show in file browser",
                "saved.mp4",
                false,
            ),
            (
                "failed",
                ActionJobStatus::Failed,
                "Try again",
                "Download failed",
                false,
            ),
        ] {
            fs::write(data.join("action-state"), worker_state).unwrap();
            let action = action();
            assert_eq!(action.label, label);
            assert_eq!(action.value.as_deref(), Some(value));
            assert_eq!(action.disabled, disabled);
            assert!(action.state_authoritative);
            assert_eq!(action.job_state.unwrap().status, status);
        }
        let request = ActionExecuteRequest {
            session_id: None,
            action_id: "demo::save".into(),
            point_keys: vec![point_key.into()],
            current_entries: Vec::new(),
            download_directory: None,
            value: None,
            space_position: None,
        };
        let first = harness.api.execute_action(&request).unwrap();
        assert!(action().disabled);
        let duplicate = harness.api.execute_action(&request).unwrap();
        let raw_job = fs::read_to_string(data.join("job")).unwrap();
        let qualified = format!("demo::{raw_job}");
        assert_eq!(first, duplicate);
        assert_eq!(duplicate.job_id.as_deref(), Some(qualified.as_str()));
        assert!(
            matches!(&duplicate.effects[..], [TypedEffect::SetActionState { job_id, .. }] if job_id == &qualified)
        );

        fs::write(data.join("action-state"), "error").unwrap();
        let fallback = action();
        assert_eq!(fallback.label, "Listed save");
        assert!(!fallback.disabled);
        assert!(!fallback.state_authoritative);
        assert!(fallback.job_state.is_none());

        fs::write(data.join("list-disabled"), "1").unwrap();
        let disabled = action();
        assert_eq!(disabled.label, "Disabled save");
        assert!(disabled.disabled);
        assert!(!disabled.state_authoritative);
        assert!(disabled.job_state.is_none());
        let err = harness.api.execute_action(&request).unwrap_err();
        assert!(
            err.to_string().contains("unavailable"),
            "unexpected error: {err}"
        );
    }

    fn source_fixture(path: &Path, mode: &str) -> (Harness, ProjectionRequest) {
        let plugins = path.join("plugins");
        manifest(
            &plugins,
            "demo",
            r#"[[sources]]
id = "demo"
label = "Demo"
"#,
        );
        executable(&plugins, "demo");
        let harness = Harness::new(&path.join("state"), Some(&plugins));
        let request = projection().with_sources(vec![spatial_api::SourceEntry {
            plugin_id: "builtin:demo".into(),
            entry_id: "one".into(),
            config: ControlValues::from([(
                "test_mode".into(),
                spatial_api::ControlValue::Text(mode.into()),
            )]),
        }]);
        (harness, request)
    }

    #[test]
    fn media_routes_map_plugin_failure_and_cancellation_to_gateway_statuses() {
        let scratch = tempfile::tempdir().unwrap();
        let (harness, request) = source_fixture(scratch.path(), "media");
        let mut target = None;
        let deadline = Instant::now() + Duration::from_secs(6);
        harness
            .api
            .stream_catalog(&request, |event| {
                match event {
                    CatalogStreamEvent::Snapshot {
                        session_id,
                        projection,
                        ..
                    } => {
                        if let Some(key) = projection
                            .points
                            .first()
                            .and_then(|point| point.point_key.clone())
                        {
                            target = session_id.map(|session| (session, key));
                        }
                    }
                    CatalogStreamEvent::Delta {
                        session_id,
                        upserts,
                        ..
                    } => {
                        if let Some(key) = upserts.first().and_then(|point| point.point_key.clone())
                        {
                            target = Some((session_id, key));
                        }
                    }
                    _ => {}
                }
                target.is_none() && Instant::now() < deadline
            })
            .unwrap();
        let (session, key) = target.expect("a streamable catalog item");
        let fault = ingest_data(scratch.path()).join("media-error");
        for (mode, status) in [("upstream", 502), ("cancel", 504)] {
            fs::write(&fault, mode).unwrap();
            for route in ["stream", "download"] {
                let response = harness
                    .client
                    .post(format!("{}/media/{route}", harness.url))
                    .header(spatial_api::AUTH_TOKEN_HEADER, TOKEN)
                    .json(&json!({"session_id": session, "point_key": key}))
                    .send()
                    .unwrap();
                assert_eq!(response.status(), status, "{mode} on {route}");
            }
        }
    }

    fn ingest_data(path: &Path) -> std::path::PathBuf {
        fs::read_dir(path.join("state/plugins"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path()
    }

    fn embeddings_fixture(path: &Path, socket: &Path) -> (Harness, ProjectionRequest) {
        let plugins = path.join("plugins");
        let plugin = plugins.join("embeddings");
        let state = path.join("state");
        let media = path.join("media");
        fs::create_dir_all(&plugin).unwrap();
        fs::create_dir_all(&state).unwrap();
        fs::create_dir_all(&media).unwrap();
        fs::write(
            plugin.join("spatial-plugin.toml"),
            spatial_plugin_embeddings::MANIFEST.replace(
                "entry = \"spatial-plugin-embeddings\"",
                "entry = \"worker\"",
            ),
        )
        .unwrap();
        executable(&plugins, "embeddings");
        fs::write(
            state.join("plugins.toml"),
            format!(
                "[plugins.\"builtin:embeddings\".settings]\nsocket_path = {}\ndevice = \"cpu\"\n",
                json!(socket),
            ),
        )
        .unwrap();
        for name in ["a.png", "b.png"] {
            fs::write(media.join(name), b"image").unwrap();
        }
        (
            Harness::new(&state, Some(&plugins)),
            projection().with_roots(vec![media.to_str().unwrap().into()]),
        )
    }

    #[test]
    fn active_embeddings_stream_completes_before_indexing_finishes() {
        let scratch = tempfile::tempdir().unwrap();
        let socket = scratch.path().join("media.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let (release, wait) = mpsc::channel();
        let daemon = thread::spawn(move || {
            let (peer, _) = listener.accept().unwrap();
            let mut peer = BufReader::new(peer);
            let mut indexed = false;
            let mut sliced = false;
            loop {
                let mut line = String::new();
                if peer.read_line(&mut line).unwrap() == 0 {
                    return;
                }
                let request: Value = serde_json::from_str(&line).unwrap();
                let mut response = match request["cmd"].as_str().unwrap() {
                    "hello" => {
                        json!({"ok":false,"error":{"code":"unknown_command","message":"legacy"}})
                    }
                    "status" => json!({"indexing":{"state":"idle"}}),
                    "index_folders" if sliced => {
                        wait.recv_timeout(Duration::from_secs(5)).unwrap();
                        indexed = true;
                        json!({"state":"idle","indexed":2,"remaining":0})
                    }
                    "index_folders" => {
                        sliced = true;
                        json!({"state":"idle","indexed":0,"remaining":2})
                    }
                    "vectors" => {
                        let root = Path::new(request["roots"][0].as_str().unwrap());
                        let vectors = if indexed {
                            BTreeMap::from([
                                (root.join("a.png"), [1.0, 0.0]),
                                (root.join("b.png"), [0.0, 1.0]),
                            ])
                        } else {
                            BTreeMap::new()
                        };
                        json!({"layout_space_id":"visual","dim":2,"vectors":vectors})
                    }
                    cmd => panic!("unexpected media-index command {cmd}"),
                };
                response["protocol_version"] = json!(1);
                if response["ok"].is_null() {
                    response["ok"] = json!(true);
                }
                writeln!(peer.get_mut(), "{response}").unwrap();
                if indexed && request["cmd"] == "vectors" {
                    return;
                }
            }
        });
        let (harness, request) = embeddings_fixture(scratch.path(), &socket);
        let request = request.with_controls(
            ControlValues::from([(
                LAYOUT.into(),
                spatial_api::ControlValue::Text("embeddings::embeddings".into()),
            )]),
            None,
        );
        let mut release = Some(release);
        let mut complete = false;
        let deadline = Instant::now() + Duration::from_secs(8);
        harness
            .api
            .stream_catalog(&request, |event| {
                let done = matches!(
                    event,
                    CatalogStreamEvent::Snapshot { complete: true, .. }
                        | CatalogStreamEvent::Delta {
                            complete: Some(true),
                            ..
                        }
                );
                if done {
                    complete = true;
                    release.take().unwrap().send(()).unwrap();
                }
                !done && Instant::now() < deadline
            })
            .unwrap();
        assert!(complete, "load should complete while indexing is blocked");
        daemon.join().unwrap();
    }

    #[test]
    fn grid_and_embeddings_streams_settle_when_media_index_is_offline() {
        let scratch = tempfile::tempdir().unwrap();
        let socket = scratch.path().join("missing.sock");
        let (harness, request) = embeddings_fixture(scratch.path(), &socket);
        for layout in ["core.grid", "embeddings::embeddings"] {
            let request = request.clone().with_controls(
                ControlValues::from([(
                    LAYOUT.into(),
                    spatial_api::ControlValue::Text(layout.into()),
                )]),
                None,
            );
            let deadline = Instant::now() + Duration::from_secs(3);
            let mut complete = false;
            harness
                .api
                .stream_catalog(&request, |event| {
                    complete = matches!(
                        event,
                        CatalogStreamEvent::Delta {
                            complete: Some(true),
                            ..
                        } | CatalogStreamEvent::Snapshot { complete: true, .. }
                    );
                    !complete && Instant::now() < deadline
                })
                .unwrap();
            assert!(complete, "{layout} did not settle offline");
        }
    }

    #[test]
    fn session_stream_reports_progress_warnings_and_failed_ingest() {
        let scratch = tempfile::tempdir().unwrap();
        let (harness, request) = source_fixture(scratch.path(), "fail");
        let mut seen = Vec::new();
        let mut session = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        harness
            .api
            .stream_catalog(&request, |event| {
                match event {
                    CatalogStreamEvent::Snapshot {
                        complete: false,
                        session_id,
                        stream_epoch,
                        ..
                    } if seen.is_empty() => {
                        session = Some((session_id.unwrap(), stream_epoch));
                        seen.push("baseline");
                    }
                    CatalogStreamEvent::Progress {
                        message,
                        count: Some(0),
                        ..
                    } if message == "Fetching fixtures" => seen.push("progress"),
                    CatalogStreamEvent::Warning { message, .. } if message == "Fixture warning" => {
                        seen.push("warning")
                    }
                    CatalogStreamEvent::Error {
                        message,
                        source: Some(_),
                        ..
                    } if message.contains("Fixture ingest failed") => seen.push("error"),
                    CatalogStreamEvent::Delta {
                        complete: Some(true),
                        ..
                    }
                    | CatalogStreamEvent::Snapshot { complete: true, .. } => {
                        seen.push("settled");
                        return false;
                    }
                    _ => {}
                }
                Instant::now() < deadline
            })
            .unwrap();
        assert_eq!(seen.first(), Some(&"baseline"));
        assert!(seen.contains(&"progress"), "{seen:?}");
        assert!(seen.contains(&"warning"), "{seen:?}");
        assert!(seen.contains(&"error"), "{seen:?}");
        assert_eq!(seen.last(), Some(&"settled"));
        let (session, epoch) = session.unwrap();
        let mut attached = Vec::new();
        harness
            .api
            .stream_catalog(&request.with_session(session, epoch), |event| {
                match event {
                    CatalogStreamEvent::Warning { .. } => attached.push("warning"),
                    CatalogStreamEvent::Error {
                        source: Some(_), ..
                    } => attached.push("error"),
                    CatalogStreamEvent::Snapshot { complete: true, .. } => {
                        attached.push("settled");
                        return false;
                    }
                    _ => {}
                }
                Instant::now() < deadline
            })
            .unwrap();
        assert!(attached.contains(&"warning"), "{attached:?}");
        assert!(attached.contains(&"error"), "{attached:?}");
        assert_eq!(attached.last(), Some(&"settled"));
    }

    #[test]
    fn cancel_endpoint_reaches_the_active_ingest_request() {
        let scratch = tempfile::tempdir().unwrap();
        let (harness, request) = source_fixture(scratch.path(), "hold");
        let mut session = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        harness
            .api
            .stream_catalog(&request, |event| {
                match event {
                    CatalogStreamEvent::Snapshot {
                        session_id,
                        complete: false,
                        ..
                    } => session = session_id,
                    CatalogStreamEvent::Progress { message, .. }
                        if message == "Fetching fixtures" =>
                    {
                        harness
                            .api
                            .cancel_catalog(session.as_deref().unwrap())
                            .unwrap();
                        return false;
                    }
                    _ => {}
                }
                Instant::now() < deadline
            })
            .unwrap();
        let data = ingest_data(scratch.path());
        let expected = fs::read_to_string(data.join("last-ingest-call")).unwrap();
        while !data.join("cancelled-ingest").exists() {
            assert!(
                Instant::now() < deadline,
                "source RPC never received cancellation"
            );
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            fs::read_to_string(data.join("cancelled-ingest")).unwrap(),
            expected
        );
        assert_eq!(
            harness.api.cancel_catalog(session.as_deref().unwrap()),
            Err("session_expired".into())
        );
    }

    #[test]
    fn identical_sources_reingest_when_force_reload_is_set() {
        let scratch = tempfile::tempdir().unwrap();
        let (harness, mut request) = source_fixture(scratch.path(), "ok");
        let load = |request: &ProjectionRequest| {
            let mut session = None;
            let mut complete = false;
            let mut found = false;
            let deadline = Instant::now() + Duration::from_secs(5);
            harness
                .api
                .stream_catalog(request, |event| {
                    match event {
                        CatalogStreamEvent::Snapshot {
                            session_id,
                            complete: done,
                            projection,
                            ..
                        } => {
                            if session.is_none() {
                                assert!(!done, "initial baseline must be incomplete");
                            }
                            complete = done;
                            session = session_id;
                            found |= projection.total == 1;
                        }
                        CatalogStreamEvent::Delta {
                            complete: done,
                            upserts,
                            ..
                        } => {
                            complete |= done == Some(true);
                            found |= !upserts.is_empty();
                        }
                        _ => {}
                    }
                    !complete && Instant::now() < deadline
                })
                .unwrap();
            assert!(complete);
            assert!(found);
            (
                session.unwrap(),
                fs::read_to_string(ingest_data(scratch.path()).join("last-ingest")).unwrap(),
            )
        };
        let first = load(&request);
        request.session_id = Some(first.0.clone());
        request.force_reload = true;
        let second = load(&request);
        assert_ne!(first.0, second.0);
        assert_ne!(first.1, second.1);
    }

    #[test]
    fn layout_search_scores_compose_and_filter_backfills_the_page() {
        let scratch = tempfile::tempdir().unwrap();
        let plugins = scratch.path().join("plugins");
        let state = scratch.path().join("state");
        let media = scratch.path().join("media");
        fs::create_dir(&media).unwrap();
        for i in 0..5 {
            fs::write(media.join(format!("{i}.png")), b"fixture").unwrap();
        }
        manifest(
            &plugins,
            "demo",
            r#"[[layouts]]
id = "rows"
label = "Rows"
"#,
        );
        executable(&plugins, "demo");
        let harness = Harness::new(&state, Some(&plugins));
        fs::write(ingest_data(scratch.path()).join("filter-layout"), "").unwrap();
        let mut request = projection()
            .with_roots(vec![media.to_str().unwrap().into()])
            .with_controls(
                ControlValues::from([(
                    LAYOUT.into(),
                    spatial_api::ControlValue::Text("demo::rows".into()),
                )]),
                None,
            );
        request.limit = 2;
        let page = harness.api.projection(&request).unwrap().projection;
        assert_eq!(page.score_label.as_deref(), Some("Similar matches"));
        assert_eq!(page.total, 3);
        assert_eq!(page.points.len(), 2);
        assert!(page.points.iter().all(|point| point.score == Some(0.88)
            && point.score_detail.as_deref() == Some("pdf · page 2")
            && point.group.is_none()));
    }

    #[test]
    fn failed_layout_switch_publishes_grid_and_later_ingest() {
        for mode in ["rejected", "missing", "result", "unavailable"] {
            let scratch = tempfile::tempdir().unwrap();
            let plugins = scratch.path().join("plugins");
            let state = scratch.path().join("state");
            let media = scratch.path().join("media");
            fs::create_dir(&media).unwrap();
            fs::write(media.join("first.png"), b"fixture").unwrap();
            let layout = r#"[[layouts]]
id = "rows"
label = "Rows"
"#;
            let platforms = match std::env::consts::OS {
                "windows" => "linux",
                _ => "windows",
            };
            let roles = if mode == "unavailable" {
                format!("platforms = [\"{platforms}\"]\n{layout}")
            } else {
                layout.to_owned()
            };
            manifest(&plugins, "demo", &roles);
            executable(&plugins, "demo");
            let harness = Harness::new(&state, Some(&plugins));
            let data = fs::read_dir(state.join("plugins"))
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .path();
            fs::write(data.join("fail-layout"), mode).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let list = harness.api.list_plugins().unwrap();
                let plugin = list
                    .plugins
                    .iter()
                    .find(|p| p.id == "builtin:demo")
                    .unwrap();
                assert!(plugin.enabled);
                let status = if mode == "unavailable" {
                    PluginStatus::Error
                } else {
                    PluginStatus::Running
                };
                if plugin.status == status {
                    break;
                }
                assert!(Instant::now() < deadline, "{mode}: {:?}", plugin.status);
                thread::sleep(Duration::from_millis(20));
            }

            let request = projection().with_roots(vec![media.to_string_lossy().into_owned()]);
            let mut session = None;
            let mut switched = false;
            let mut settled = false;
            let mut ingested = false;
            let deadline = Instant::now() + Duration::from_secs(7);
            harness
                .api
                .stream_catalog(&request, |event| {
                    let (points, applied) = match event {
                        CatalogStreamEvent::Snapshot {
                            session_id: Some(id),
                            stream_epoch,
                            projection,
                            applied_submit_seq,
                            view_key,
                            ..
                        } => {
                            assert_eq!(view_key.unwrap().layout_id, "core.grid");
                            session = Some((id, stream_epoch));
                            (projection.points, applied_submit_seq)
                        }
                        CatalogStreamEvent::Delta {
                            upserts,
                            applied_submit_seq,
                            ..
                        } => (upserts, applied_submit_seq),
                        _ => return Instant::now() < deadline,
                    };
                    if !switched && points.iter().any(|p| p.path.ends_with("first.png")) {
                        let (id, epoch) = session.as_ref().unwrap();
                        let submit = request
                            .clone()
                            .with_session(id, *epoch)
                            .with_submit_seq(1)
                            .with_controls(
                                ControlValues::from([(
                                    LAYOUT.into(),
                                    spatial_api::ControlValue::Text("demo::rows".into()),
                                )]),
                                Some(LAYOUT.into()),
                            );
                        assert_eq!(
                            harness.api.session_projection_reply(&submit).unwrap(),
                            spatial_api::SessionSubmitReply::Accepted
                        );
                        switched = true;
                    }
                    if !settled && applied == 1 {
                        fs::write(media.join("second.png"), b"fixture").unwrap();
                        harness
                            .api
                            .control_task(&spatial_api::TaskControlRequest {
                                session_id: session.as_ref().unwrap().0.clone(),
                                task_id: "core:scan".into(),
                                action: spatial_api::TaskControlAction::RunNow,
                            })
                            .unwrap();
                        settled = true;
                    }
                    if points.iter().any(|p| p.path.ends_with("second.png")) {
                        assert!(points.iter().all(|p| p.position[0] != 41.0));
                        ingested = true;
                    }
                    !ingested && Instant::now() < deadline
                })
                .unwrap();
            assert!(settled, "{mode}: layout switch never settled");
            assert!(ingested, "{mode}: fallback never published the second item");
        }
    }

    #[test]
    fn killed_source_replays_stable_items_under_the_last_good_layout() {
        let scratch = tempfile::tempdir().unwrap();
        let plugins = scratch.path().join("plugins");
        let state = scratch.path().join("state");
        manifest(
            &plugins,
            "demo",
            r#"[[sources]]
id = "demo"
label = "Demo"
[[layouts]]
id = "rows"
label = "Rows"
"#,
        );
        executable(&plugins, "demo");
        let harness = Harness::new(&state, Some(&plugins));
        let request = projection()
            .with_sources(vec![spatial_api::SourceEntry {
                plugin_id: "builtin:demo".into(),
                entry_id: "a".into(),
                config: ControlValues::new(),
            }])
            .with_controls(
                ControlValues::from([(
                    LAYOUT.into(),
                    spatial_api::ControlValue::Text("demo::rows".into()),
                )]),
                None,
            );
        let data = fs::read_dir(state.join("plugins"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut initial = None;
        harness
            .api
            .stream_catalog(&request, |event| {
                let candidate = match event {
                    CatalogStreamEvent::Snapshot {
                        session_id: Some(id),
                        stream_epoch,
                        coord_revision,
                        projection,
                        ..
                    } => Some((id, stream_epoch, coord_revision, projection.points)),
                    CatalogStreamEvent::Delta {
                        session_id,
                        stream_epoch,
                        coord_revision,
                        upserts,
                        ..
                    } => Some((session_id, stream_epoch, coord_revision, upserts)),
                    _ => None,
                };
                if let Some((id, epoch, coords, points)) = candidate {
                    if let Some(point) = points.into_iter().find(|point| point.position[0] == 41.0)
                    {
                        initial = Some((id, epoch, coords, point));
                        return false;
                    }
                }
                Instant::now() < deadline
            })
            .unwrap();
        let (id, epoch, coords, original) = initial.expect("fixture layout frame");
        let old_pid: i32 = fs::read_to_string(data.join("pid"))
            .unwrap()
            .parse()
            .unwrap();
        fs::write(data.join("hold-layout"), b"hold").unwrap();
        assert_eq!(unsafe { libc::kill(old_pid, libc::SIGKILL) }, 0);
        let deadline = Instant::now() + Duration::from_secs(5);
        while fs::read_to_string(data.join("pid")).unwrap_or_default() == old_pid.to_string()
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(30));
        }
        assert_ne!(
            fs::read_to_string(data.join("pid")).unwrap(),
            old_pid.to_string()
        );
        let new_pid = fs::read_to_string(data.join("pid")).unwrap();
        let reconnected = request.with_session(id, epoch);
        let mut baseline = false;
        let mut replayed = false;
        let revision = original.media_rev;
        let image_id = original.image_id;
        let deadline = Instant::now() + Duration::from_secs(8);
        harness
            .api
            .stream_catalog(&reconnected, |event| {
                let points = match event {
                    CatalogStreamEvent::Snapshot {
                        coord_revision,
                        projection,
                        ..
                    } => {
                        assert_eq!(coord_revision, coords);
                        baseline = true;
                        projection.points
                    }
                    CatalogStreamEvent::Delta { upserts, .. } => upserts,
                    _ => Vec::new(),
                };
                for point in points {
                    assert_eq!(point.image_id, image_id);
                    assert_eq!(point.position[0], 41.0);
                    assert_eq!(point.media_rev, revision);
                    if point.web.as_ref().is_some_and(|web| web.streamed) {
                        replayed = harness
                            .api
                            .media_stream_for(&point.path, point.point_key.as_deref())
                            .is_ok_and(|media| {
                                media.video.url == format!("https://example.test/{new_pid}")
                            });
                    }
                }
                !replayed && Instant::now() < deadline
            })
            .unwrap();
        assert!(baseline && replayed);
    }

    #[test]
    fn poison_bisection_preserves_siblings_and_crash_storm_disables() {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        let folder = scratch.path().join("media");
        fs::create_dir(&folder).unwrap();
        for name in ["aaa.png", "poison.png", "zzz.png"] {
            fs::write(folder.join(name), b"image").unwrap();
        }
        manifest(
            &plugins,
            "ranker",
            r#"[[enrichers]]
id = "rank"
[[enrichers.accepts]]
mime = ["image/*"]
role = "primary"
"#,
        );
        manifest(&plugins, "unlucky", "");
        executable(&plugins, "ranker");
        executable(&plugins, "unlucky");
        let harness = Harness::new(&state, Some(&plugins));
        let channel = "score:ranker:rank";
        let request = projection()
            .with_roots(vec![folder.to_string_lossy().into_owned()])
            .with_controls(
                ControlValues::from([
                    (
                        HIGHLIGHT.into(),
                        spatial_api::ControlValue::Text(channel.into()),
                    ),
                    (
                        filter_id(channel),
                        spatial_api::ControlValue::Text("threshold".into()),
                    ),
                ]),
                None,
            );
        let mut seen = BTreeMap::new();
        let deadline = Instant::now() + Duration::from_secs(15);
        harness
            .api
            .stream_catalog(&request, |event| {
                let updates = match event {
                    CatalogStreamEvent::Snapshot { projection, .. } => {
                        seen.clear();
                        projection.points
                    }
                    CatalogStreamEvent::Delta {
                        upserts, removals, ..
                    } => {
                        for key in removals {
                            seen.remove(&key);
                        }
                        upserts
                    }
                    _ => Vec::new(),
                };
                for point in updates {
                    if let Some(key) = &point.point_key {
                        seen.insert(key.clone(), point);
                    }
                }
                Instant::now() < deadline
                    && !(seen
                        .values()
                        .filter(|point| point.score == Some(0.8))
                        .count()
                        == 2
                        && seen.values().any(|point| {
                            point.coordinate_labels[0].as_deref()
                                == Some("Failed: plugin crashed on this item")
                        }))
            })
            .unwrap();
        assert_eq!(
            seen.values()
                .filter(|point| point.score == Some(0.8))
                .count(),
            2
        );
        assert!(seen
            .values()
            .any(|point| point.coordinate_labels[0].as_deref()
                == Some("Failed: plugin crashed on this item")));
        let ranker = spatial_plugin_protocol::CanonicalPluginId::builtin("ranker").unwrap();
        let crashes = fs::read_to_string(
            state
                .join("plugins")
                .join(ranker.short_hash())
                .join("crashes"),
        )
        .unwrap();
        assert_eq!(crashes.lines().next(), Some("3"));
        assert_eq!(crashes.lines().last(), Some("1"));
        let crash = loop {
            let plugins = harness.api.list_plugins().unwrap();
            let crash = plugins
                .plugins
                .into_iter()
                .find(|plugin| plugin.id == "builtin:unlucky")
                .unwrap();
            if !crash.enabled || Instant::now() >= deadline {
                break crash;
            }
            thread::sleep(Duration::from_millis(25));
        };
        assert!(!crash.enabled);
        assert_eq!(crash.status, PluginStatus::Error);
        assert!(crash
            .status_message
            .as_deref()
            .unwrap()
            .contains("five crashes"));
    }

    #[test]
    fn score_filter_refills_a_capped_layout_and_supersedes_an_in_flight_reply() {
        use spatial_api::ControlValue;
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        let folder = scratch.path().join("media");
        fs::create_dir(&folder).unwrap();
        for name in ["a.png", "b.png", "c.png"] {
            fs::write(folder.join(name), b"fixture").unwrap();
        }
        manifest(
            &plugins,
            "paged",
            r#"[[layouts]]
id = "rows"
label = "Rows"
"#,
        );
        manifest(
            &plugins,
            "ranker",
            r#"[[enrichers]]
id = "rank"
[[enrichers.accepts]]
mime = ["image/*"]
role = "primary"
"#,
        );
        executable(&plugins, "paged");
        executable(&plugins, "ranker");
        let harness = Harness::new(&state, Some(&plugins));
        let paged = spatial_plugin_protocol::CanonicalPluginId::builtin("paged").unwrap();
        let data = state.join("plugins").join(paged.short_hash());
        let channel = "score:ranker:rank";
        let controls = ControlValues::from([
            (LAYOUT.into(), ControlValue::Text("paged::rows".into())),
            (HIGHLIGHT.into(), ControlValue::Text(channel.into())),
        ]);
        let mut request = projection()
            .with_roots(vec![folder.to_string_lossy().into_owned()])
            .with_controls(controls.clone(), None);
        request.limit = 2;

        let mut points = BTreeMap::new();
        let mut frame = None;
        let mut filtered = false;
        let mut refilled = false;
        let deadline = Instant::now() + Duration::from_secs(8);
        harness
            .api
            .stream_catalog(&request, |event| {
                let updated = match event {
                    CatalogStreamEvent::Snapshot {
                        session_id: Some(id),
                        stream_epoch,
                        projection,
                        ..
                    } => {
                        frame = Some((id, stream_epoch));
                        points.clear();
                        projection.points
                    }
                    CatalogStreamEvent::Delta {
                        upserts, removals, ..
                    } => {
                        for key in removals {
                            points.remove(&key);
                        }
                        upserts
                    }
                    _ => Vec::new(),
                };
                for point in updated {
                    assert_ne!(
                        point.position[0], 99.0,
                        "superseded layout reached the stream"
                    );
                    points.insert(point.point_key.clone().unwrap(), point);
                }
                let sorted_names = points
                    .values()
                    .filter(|point| point.position[0] == 41.0 && point.score.is_some())
                    .map(|point| {
                        Path::new(&point.path)
                            .file_name()
                            .unwrap()
                            .to_str()
                            .unwrap()
                    })
                    .collect::<BTreeSet<_>>();
                if !filtered && sorted_names == BTreeSet::from(["a.png", "b.png"]) {
                    let (id, epoch) = frame.as_ref().unwrap();
                    let submit = |request: &ProjectionRequest| {
                        assert_eq!(
                            harness.api.session_projection_reply(request).unwrap(),
                            spatial_api::SessionSubmitReply::Accepted
                        );
                    };
                    fs::write(data.join("block-offset-layout"), "").unwrap();
                    let mut older = request.clone().with_session(id, *epoch).with_submit_seq(1);
                    older.offset = 2;
                    submit(&older);
                    let blocked = data.join("layout-blocked");
                    let deadline = Instant::now() + Duration::from_secs(3);
                    while !blocked.exists() && Instant::now() < deadline {
                        thread::sleep(Duration::from_millis(10));
                    }
                    assert!(blocked.exists());
                    let mut newer = controls.clone();
                    newer.insert(filter_id(channel), ControlValue::Text("threshold".into()));
                    newer.insert(
                        spatial_host::composer::filter_value_id(channel),
                        ControlValue::Number(0.5),
                    );
                    submit(
                        &request
                            .clone()
                            .with_session(id, *epoch)
                            .with_submit_seq(2)
                            .with_controls(newer, None),
                    );
                    fs::write(data.join("release-layout"), "").unwrap();
                    filtered = true;
                } else if filtered && sorted_names == BTreeSet::from(["b.png", "c.png"]) {
                    refilled = true;
                }
                !refilled && Instant::now() < deadline
            })
            .unwrap();
        assert!(
            filtered && refilled,
            "filter submitted: {filtered}, page refilled: {refilled}"
        );
    }

    const SLUGGISH_HELLO: Duration = Duration::from_millis(400);

    #[test]
    fn a_slow_start_is_retried_with_more_time_and_never_disables_the_plugin() {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        manifest(&plugins, "sluggish", "");
        executable(&plugins, "sluggish");
        // Shorter than the plugin needs at first: 150, then 300, then 600 ms.
        let options = SupervisorOptions {
            startup_timeout: Duration::from_millis(150),
        };
        let supervisor =
            Supervisor::start_with_options(&state, Some(&plugins), &[], options).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let plugin = loop {
            let list = supervisor.list().unwrap();
            let plugin = list
                .plugins
                .into_iter()
                .find(|plugin| plugin.id == "builtin:sluggish")
                .unwrap();
            assert!(plugin.enabled, "{plugin:?}");
            if plugin.status == PluginStatus::Running || Instant::now() >= deadline {
                break plugin;
            }
            thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(plugin.status, PluginStatus::Running, "{plugin:?}");
        let logs = supervisor.logs("builtin:sluggish").unwrap().lines;
        let slow = logs
            .iter()
            .filter(|line| line.contains("did not start within"))
            .count();
        assert!(slow >= 2, "{logs:?}");
    }

    fn yield_fixture(scratch: &Path) -> (Sessions, Supervisor, std::path::PathBuf) {
        let state = scratch.join("state");
        let plugins = scratch.join("plugins");
        manifest(
            &plugins,
            "yield-check",
            "[[layouts]]\nid = \"test\"\nlabel = \"Test\"",
        );
        executable(&plugins, "yield-check");
        let supervisor = Supervisor::start(&state, Some(&plugins), &[]).unwrap();
        let sessions = Sessions::new(supervisor.clone(), scratch.join("cache"));
        let plugin = spatial_plugin_protocol::CanonicalPluginId::builtin("yield-check").unwrap();
        let ack = state.join("plugins").join(plugin.short_hash()).join("ack");
        (sessions, supervisor, ack)
    }

    fn request_yield(supervisor: &Supervisor, seq: u64) {
        let timeout = Duration::from_secs(3);
        supervisor
            .call(
                "builtin:yield-check",
                "test.request_yield",
                &json!({"seq": seq}),
                timeout,
            )
            .unwrap()
            .wait::<Value>(timeout)
            .unwrap();
    }

    fn next_stream_event(stream: &mut BufReader<Stream>) -> Value {
        let mut line = String::new();
        assert!(stream.read_line(&mut line).unwrap() > 0);
        serde_json::from_str(&line).unwrap()
    }

    fn read_activity(stream: &mut BufReader<Stream>) {
        loop {
            let event = next_stream_event(stream);
            assert_ne!(event["kind"], "heartbeat", "activity was never sent");
            if event["kind"] == "activity" {
                break;
            }
        }
    }

    fn wait_for_yield_ack(ack: &Path, seq: u64) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while fs::read_to_string(ack)
            .ok()
            .and_then(|text| text.parse().ok())
            != Some(seq)
        {
            assert!(
                Instant::now() < deadline,
                "worker did not receive acknowledgement {seq}"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn task_activity_never_forwards_a_legacy_shared_notice_as_a_yield() {
        let scratch = tempfile::tempdir().unwrap();
        let (sessions, supervisor, _) = yield_fixture(scratch.path());
        supervisor
            .call(
                "builtin:yield-check",
                "test.request_yield",
                &json!({}),
                Duration::from_secs(2),
            )
            .unwrap()
            .wait::<Value>(Duration::from_secs(2))
            .unwrap();
        let start = projection().with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            spatial_api::CAPABILITY_TASK_QUEUE.into(),
        ]);
        let mut stream = std::io::BufReader::new(sessions.stream(start).unwrap());
        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            let mut line = String::new();
            stream.read_line(&mut line).unwrap();
            let value: Value = serde_json::from_str(&line).unwrap();
            if value["kind"] == "activity" && value["busy_local_gpu"] == true {
                assert_eq!(value["local_gpu_shared"], false);
                assert!(value["tasks"]["rev"].is_u64());
                return;
            }
        }
        panic!("expected the informational plugin activity");
    }

    #[test]
    fn activity_only_clients_do_not_hold_yield_open() {
        let scratch = tempfile::tempdir().unwrap();
        let (sessions, supervisor, ack) = yield_fixture(scratch.path());
        let request = projection().with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_ACTIVITY_EVENTS.into(),
        ]);
        let mut stream = BufReader::new(sessions.stream(request).unwrap());
        assert_eq!(next_stream_event(&mut stream)["kind"], "snapshot");
        request_yield(&supervisor, 42);
        read_activity(&mut stream);
        wait_for_yield_ack(&ack, 42);
    }

    #[test]
    fn reattaching_without_yield_ack_releases_an_in_flight_wait() {
        let scratch = tempfile::tempdir().unwrap();
        let (sessions, supervisor, ack) = yield_fixture(scratch.path());
        let request = projection().with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_GPU_YIELD_ACK.into(),
        ]);
        let mut stream = BufReader::new(sessions.stream(request).unwrap());
        let frame = next_stream_event(&mut stream);
        request_yield(&supervisor, 42);
        read_activity(&mut stream);
        assert!(!ack.exists());
        let request = projection().with_session(
            frame["session_id"].as_str().unwrap(),
            frame["stream_epoch"].as_u64().unwrap(),
        );
        let mut reattached = BufReader::new(sessions.stream(request).unwrap());
        assert_eq!(next_stream_event(&mut reattached)["kind"], "snapshot");
        wait_for_yield_ack(&ack, 42);
        request_yield(&supervisor, 43);
        wait_for_yield_ack(&ack, 43);
    }

    #[test]
    fn clients_without_activity_or_yield_ack_do_not_receive_activity() {
        let scratch = tempfile::tempdir().unwrap();
        let (sessions, supervisor, _) = yield_fixture(scratch.path());
        let mut stream = BufReader::new(sessions.stream(projection()).unwrap());
        assert_eq!(next_stream_event(&mut stream)["kind"], "snapshot");
        request_yield(&supervisor, 42);
        loop {
            let event = next_stream_event(&mut stream);
            assert_ne!(event["kind"], "activity");
            if event["kind"] == "heartbeat" {
                break;
            }
        }
    }

    #[test]
    fn yield_sequences_increase_across_reattach_and_a_second_viewer() {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        manifest(
            &plugins,
            "alpha",
            "[[layouts]]\nid = \"editor\"\nlabel = \"Editor\"",
        );
        executable(&plugins, "alpha");
        let harness = Harness::new(&state, Some(&plugins));
        let plugin = spatial_plugin_protocol::CanonicalPluginId::builtin("alpha").unwrap();
        let ack_path = state.join("plugins").join(plugin.short_hash()).join("ack");
        let capture = |request: &ProjectionRequest| {
            let mut frame = None;
            let mut activity = None;
            let deadline = Instant::now() + Duration::from_secs(5);
            harness
                .api
                .stream_catalog(request, |event| {
                    match event {
                        CatalogStreamEvent::Snapshot { coord_revision, .. } => {
                            frame = Some(coord_revision)
                        }
                        CatalogStreamEvent::Activity {
                            session_id,
                            stream_epoch,
                            seq,
                            busy_local_gpu: true,
                            ..
                        } => {
                            harness
                                .api
                                .viewport(&spatial_api::ViewportRequest {
                                    session_id: session_id.clone(),
                                    stream_epoch,
                                    coord_revision: frame.unwrap(),
                                    position_cube: [0.0; 3],
                                    forward: [0.0, 0.0, 1.0],
                                    speed: 0.0,
                                    active: true,
                                    request_around_camera: false,
                                    nearest_point_key: None,
                                    yield_ack_seq: seq,
                                    rejection_ack: 0,
                                    yielded: true,
                                    effective_budget_bytes: 0,
                                    decode_backlog: 0,
                                    lend_gpu: false,
                                    ..Default::default()
                                })
                                .unwrap();
                            activity = Some((session_id, stream_epoch, seq));
                        }
                        _ => {}
                    }
                    activity.is_none() && Instant::now() < deadline
                })
                .unwrap();
            let (id, epoch, seq) = activity.unwrap();
            wait_for_yield_ack(&ack_path, 42);
            (id, epoch, seq)
        };
        let request = projection().with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_ACTIVITY_EVENTS.into(),
            CAPABILITY_GPU_YIELD_ACK.into(),
        ]);
        let first = capture(&request);
        let reattached = capture(&request.clone().with_session(&first.0, first.1));
        let second = capture(&request);
        assert_eq!(first.0, reattached.0);
        assert_ne!(first.0, second.0);
        assert!(first.2 < reattached.2 && reattached.2 < second.2);
    }

    #[test]
    fn independent_plugin_scopes_and_aggregate_yield_ack() {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        manifest(
            &plugins,
            "alpha",
            r#"[[layouts]]
id = "editor"
label = "Editor"
"#,
        );
        manifest(
            &plugins,
            "beta",
            r#"[[enrichers]]
id = "editor"
"#,
        );
        executable(&plugins, "alpha");
        executable(&plugins, "beta");
        let harness = Harness::new(&state, Some(&plugins));
        let request = projection()
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_ACTIVITY_EVENTS.into(),
                CAPABILITY_GPU_YIELD_ACK.into(),
                spatial_api::CAPABILITY_SESSION_SETTLEMENT.into(),
            ])
            .with_controls(
                ControlValues::from([(
                    LAYOUT.into(),
                    spatial_api::ControlValue::Text("alpha::editor".into()),
                )]),
                None,
            );
        let mut frame = None;
        let mut phase = 0;
        let mut acknowledged = false;
        let deadline = Instant::now() + Duration::from_secs(10);
        harness
            .api
            .stream_catalog(&request, |event| {
                let panel = match event {
                    CatalogStreamEvent::Snapshot {
                        session_id: Some(id),
                        stream_epoch,
                        coord_revision,
                        panel,
                        applied_submit_seq,
                        submit_rejections,
                        ..
                    } => {
                        frame = Some((id, stream_epoch, coord_revision));
                        Some((panel, applied_submit_seq, submit_rejections))
                    }
                    CatalogStreamEvent::Delta {
                        panel,
                        applied_submit_seq,
                        submit_rejections,
                        ..
                    } => panel.map(|panel| (panel, applied_submit_seq, submit_rejections)),
                    CatalogStreamEvent::Activity {
                        session_id,
                        stream_epoch,
                        seq,
                        active_jobs: 2,
                        evict_to_mib: Some(300),
                        ..
                    } => {
                        let (_, _, coord_revision) = frame.as_ref().unwrap();
                        harness
                            .api
                            .viewport(&spatial_api::ViewportRequest {
                                session_id,
                                stream_epoch,
                                coord_revision: coord_revision.saturating_sub(1),
                                position_cube: [0.0; 3],
                                forward: [0.0, 0.0, 1.0],
                                speed: 0.0,
                                active: true,
                                request_around_camera: false,
                                nearest_point_key: None,
                                yield_ack_seq: seq,
                                rejection_ack: 0,
                                yielded: true,
                                effective_budget_bytes: 0,
                                decode_backlog: 0,
                                lend_gpu: false,
                                ..Default::default()
                            })
                            .unwrap();
                        acknowledged = true;
                        None
                    }
                    _ => None,
                };
                if let Some((panel, applied, rejections)) = panel {
                    let (id, epoch, coord_revision) = frame.as_ref().expect("session established");
                    let submit = |seq, activated: &str, values| {
                        let body = request
                            .clone()
                            .with_session(id, *epoch)
                            .with_submit_seq(seq)
                            .with_controls(values, Some(activated.into()));
                        assert_eq!(
                            harness.api.session_projection_reply(&body).unwrap(),
                            spatial_api::SessionSubmitReply::Accepted
                        );
                    };
                    let value = |id| {
                        panel
                            .find(id)
                            .and_then(spatial_api::ControlWidget::value)
                            .map(|value| value.as_text())
                    };
                    match phase {
                        0 if value("alpha::left").is_some() && value("beta::right").is_some() => {
                            submit(
                                1,
                                "alpha::__apply::card-left",
                                ControlValues::from([
                                    (
                                        "alpha::left".into(),
                                        spatial_api::ControlValue::Text("bad".into()),
                                    ),
                                    (
                                        "alpha::middle".into(),
                                        spatial_api::ControlValue::Text("draft".into()),
                                    ),
                                ]),
                            );
                            phase += 1;
                        }
                        1 if panel.rejection() == Some("Rejected left") => {
                            assert!(panel.clear_drafts);
                            assert_eq!(
                                rejections,
                                [spatial_api::SubmitRejection {
                                    serial: 1,
                                    submit_seq: 1,
                                    message: "Rejected left".into(),
                                    clear_drafts: true,
                                }]
                            );
                            assert_eq!(value("alpha::middle").as_deref(), Some(""));
                            harness
                                .api
                                .viewport(&spatial_api::ViewportRequest {
                                    session_id: id.clone(),
                                    stream_epoch: *epoch,
                                    coord_revision: *coord_revision,
                                    position_cube: [0.0; 3],
                                    forward: [0.0, 0.0, 1.0],
                                    speed: 0.0,
                                    active: true,
                                    request_around_camera: false,
                                    nearest_point_key: None,
                                    yield_ack_seq: 0,
                                    rejection_ack: rejections[0].serial,
                                    yielded: false,
                                    effective_budget_bytes: 0,
                                    decode_backlog: 0,
                                    lend_gpu: false,
                                    ..Default::default()
                                })
                                .unwrap();
                            submit(
                                2,
                                "beta::__apply::card-right",
                                ControlValues::from([
                                    (
                                        "alpha::left".into(),
                                        spatial_api::ControlValue::Text("another draft".into()),
                                    ),
                                    (
                                        "beta::right".into(),
                                        spatial_api::ControlValue::Text("accepted".into()),
                                    ),
                                ]),
                            );
                            phase += 1;
                        }
                        2 if applied == 2
                            && value("beta::right").as_deref() == Some("accepted") =>
                        {
                            assert!(panel.rejection().is_none());
                            assert!(rejections.is_empty());
                            assert_eq!(value("alpha::left").as_deref(), Some(""));
                            phase += 1;
                        }
                        _ => {}
                    }
                }
                Instant::now() < deadline && (phase < 3 || !acknowledged)
            })
            .unwrap();
        assert_eq!(phase, 3);
        assert!(acknowledged);
        let deadline = Instant::now() + Duration::from_secs(3);
        for id in ["alpha", "beta"] {
            let id = spatial_plugin_protocol::CanonicalPluginId::builtin(id).unwrap();
            let path = state.join("plugins").join(id.short_hash()).join("ack");
            while !path.exists() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(20));
            }
            assert!(fs::read_to_string(path).unwrap().parse::<u64>().unwrap() > 0);
        }
    }

    #[test]
    fn read_callback_serves_only_the_authorized_item_and_representation() {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        let plugins = scratch.path().join("plugins");
        let root = scratch.path().join("approved");
        fs::create_dir(&root).unwrap();
        let file = root.join("item");
        fs::write(&file, b"approved bytes").unwrap();
        let outside = scratch.path().join("outside");
        fs::write(&outside, b"outside bytes").unwrap();
        let link = root.join("link");
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        assert!(approved_path(&link, std::slice::from_ref(&root)).is_none());

        manifest(&plugins, "reader", "");
        executable(&plugins, "reader");
        let supervisor = Supervisor::start(&state, Some(&plugins), &[]).unwrap();
        let invoke = |grant_item, repr_index, path, requested| {
            let call = supervisor
                .call_with(
                    "builtin:reader",
                    ENRICH_BATCH,
                    &json!({"request_id":requested}),
                    CallOptions {
                        grants: vec![ReadGrant {
                            item_id: grant_item,
                            repr_index,
                            path,
                            mime: "text/plain".into(),
                            stamp: None,
                            roots: Arc::new(vec![root.canonicalize().unwrap()]),
                            source_roots: None,
                        }],
                        ..Default::default()
                    },
                )
                .unwrap();
            call.wait::<Value>(Duration::from_secs(5)).unwrap()
        };
        assert_eq!(invoke(12, 0, file.clone(), 12)["bytes"], "approved bytes");
        assert_eq!(invoke(12, 0, file.clone(), 11)["error"], -32001);
        assert_eq!(invoke(12, 1, file, 12)["error"], -32001);
        assert_eq!(invoke(12, 0, link, 12)["error"], -32001);
    }
}

#[test]
fn tcp_auth_requires_the_first_frame_to_be_the_correct_notification() {
    use spatial_host::supervisor::tcp_authenticate;
    use spatial_plugin_protocol::{write_json_rpc, RpcMessage, RpcNotification, RpcRequest};
    let test = |message| {
        let mut wire = Vec::new();
        write_json_rpc(&mut wire, &message).unwrap();
        tcp_authenticate(&mut wire.as_slice(), "random-fixture")
    };
    assert!(test(RpcMessage::Notification(RpcNotification::new(
        "plugin.auth",
        json!({"token":"random-fixture"})
    )))
    .is_ok());
    assert!(test(RpcMessage::Notification(RpcNotification::new(
        "plugin.auth",
        json!({"token":"wrong"})
    )))
    .is_err());
    assert!(test(RpcMessage::Request(RpcRequest::new(
        1,
        "plugin.auth",
        json!({"token":"random-fixture"})
    )))
    .is_err());
}

#[cfg(unix)]
#[test]
fn sigterm_flushes_warm_catalog_cache_for_short_session() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let scratch = tempfile::tempdir().unwrap();
    let state = scratch.path().join("state");
    let token_file = scratch.path().join("host.token");
    let media = scratch.path().join("media");
    fs::create_dir_all(&media).unwrap();
    // Minimal PNG signature + IHDR chunk carrying dimensions 137x89 for core.probe.
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&137u32.to_be_bytes());
    png.extend_from_slice(&89u32.to_be_bytes());
    png.extend_from_slice(&[8, 2, 0, 0, 0]);
    png.extend_from_slice(&0u32.to_be_bytes());
    let image = media.join("short-session.png");
    fs::write(&image, &png).unwrap();

    struct ChildGuard(std::process::Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let spawn_host = |state: &Path, token_file: &Path, plugins: Option<&Path>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_spatial_host"));
        command
            .args(["--host", "127.0.0.1", "--port", "0", "--state-dir"])
            .arg(state)
            .arg("--write-token-file")
            .arg(token_file);
        if let Some(plugins) = plugins {
            command.arg("--plugins-dir").arg(plugins);
        }
        let mut child = ChildGuard(
            command
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut stderr = BufReader::new(child.0.stderr.take().unwrap());
        let (banner_tx, banner_rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let mut line = String::new();
            let _ = stderr.read_line(&mut line);
            let _ = banner_tx.send((line, stderr));
        });
        let (line, stderr) = banner_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("spatial_host printed listening banner within 10s");
        let url = line
            .trim()
            .strip_prefix("Spatial host listening on ")
            .unwrap_or_else(|| panic!("unexpected spatial_host banner: {line:?}"))
            .to_owned();
        let token = fs::read_to_string(token_file).unwrap().trim().to_owned();
        (child, url, token, stderr)
    };

    let (mut child, url, token, _stderr) = spawn_host(&state, &token_file, None);
    let request = ProjectionRequest::new(100)
        .with_roots(vec![media.to_string_lossy().into_owned()])
        .with_client_capabilities(vec![CAPABILITY_PANEL_V2.to_owned()]);

    // Keep the NDJSON stream open while SIGTERM arrives so we verify shutdown
    // flushes sessions even while a handler thread still holds an Arc<Host>.
    let (probed_tx, probed_rx) = std::sync::mpsc::channel();
    let stream_url = url.clone();
    let stream_token = token.clone();
    let stream_req = request.clone();
    let stream_thread = thread::spawn(move || {
        let api = SpatialApiClient::new(&stream_url).with_token(&stream_token);
        let mut sent = false;
        let _ = api.stream_catalog(&stream_req, |event| {
            if !sent {
                let points = match event {
                    CatalogStreamEvent::Snapshot { projection, .. } => projection.points,
                    CatalogStreamEvent::Delta { upserts, .. } => upserts,
                    _ => Vec::new(),
                };
                if points
                    .iter()
                    .any(|point| (point.width, point.height) == (Some(137), Some(89)))
                {
                    sent = true;
                    let _ = probed_tx.send(());
                }
            }
            true
        });
    });

    probed_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("host probed PNG dimensions within 10s");

    let cache_files = || -> Vec<std::path::PathBuf> {
        fs::read_dir(state.join("cache"))
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("catalog-") && name.ends_with(".json"))
            })
            .collect()
    };
    assert!(
        cache_files().is_empty(),
        "warm cache should not yet have been written before the 30s save interval"
    );

    let rc = unsafe { libc::kill(child.0.id() as libc::pid_t, libc::SIGTERM) };
    assert_eq!(rc, 0, "send SIGTERM to spatial_host");

    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "spatial_host ignored SIGTERM");
        thread::sleep(Duration::from_millis(25));
    };
    assert!(status.success(), "expected clean exit on SIGTERM: {status}");
    let _ = stream_thread.join();

    let saved = cache_files();
    assert_eq!(saved.len(), 1, "SIGTERM must flush one warm catalog cache");
    let raw = fs::read_to_string(&saved[0]).unwrap();
    assert!(raw.contains("137") && raw.contains("89"), "{raw}");

    // Relaunch and confirm the first snapshot restores the flushed dimensions.
    let (_child2, url2, token2, _stderr2) = spawn_host(&state, &token_file, None);
    let api2 = SpatialApiClient::new(&url2).with_token(&token2);
    let mut restored_on_first = None;
    let _ = api2.stream_catalog(&request, |event| {
        if let CatalogStreamEvent::Snapshot { projection, .. } = event {
            restored_on_first = projection
                .points
                .iter()
                .find_map(|point| Some((point.width?, point.height?)));
            return false;
        }
        true
    });
    assert_eq!(
        restored_on_first,
        Some((137, 89)),
        "first snapshot should carry restored dimensions"
    );

    // Also verify an in-flight finite POST /projection worker flushes on SIGTERM.
    let finite_state = scratch.path().join("finite-state");
    let finite_token_file = scratch.path().join("finite.token");
    let plugins = scratch.path().join("plugins");
    fs::create_dir_all(plugins.join("slow")).unwrap();
    fs::write(
        plugins.join("slow/spatial-plugin.toml"),
        r#"schema_version = 1
id = "slow"
version = "1.0.0"
host_api = "^1"
runtime = "luau"
entry = "init.luau"
[[enrichers]]
id = "hold"
requires_facets = ["std.width", "std.height"]
provides = ["slow.tag"]
[[enrichers.accepts]]
role = "primary"
mime = ["image/png"]
access = ["file_path"]
"#,
    )
    .unwrap();
    fs::write(
        plugins.join("slow/init.luau"),
        r#"local spatial = require("spatial")
return spatial.enricher {
    enrich = function(batch)
        host.log("info", "enrich-started:" .. tostring(batch.items[1].facets["std.width"]))
        while true do end
    end,
}
"#,
    )
    .unwrap();
    let (mut finite_child, finite_url, finite_token, _finite_stderr) =
        spawn_host(&finite_state, &finite_token_file, Some(&plugins));
    let poll_url = format!("{finite_url}/plugins/builtin%3Aslow/logs");
    let poll_token = finite_token.clone();
    let finite_req = request.clone();
    let projection_thread = thread::spawn(move || {
        let api = SpatialApiClient::new(&finite_url).with_token(&finite_token);
        let _ = api.projection(&finite_req);
    });
    // `enrich.batch` starts only after `core.probe` has recorded image dimensions.
    let http = Client::builder().no_proxy().build().unwrap();
    let enrich_deadline = Instant::now() + Duration::from_secs(10);
    let matched_log = loop {
        let body = http
            .get(&poll_url)
            .header(spatial_api::AUTH_TOKEN_HEADER, &poll_token)
            .send()
            .and_then(|response| response.text())
            .unwrap_or_default();
        if body.contains("enrich-started:137") {
            break body;
        }
        assert!(
            Instant::now() < enrich_deadline,
            "finite /projection worker never entered enrich.batch: {body}"
        );
        thread::sleep(Duration::from_millis(25));
    };
    let rc = unsafe { libc::kill(finite_child.0.id() as libc::pid_t, libc::SIGTERM) };
    assert_eq!(rc, 0, "send SIGTERM to spatial_host during /projection");
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = finite_child.0.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "spatial_host hung on SIGTERM");
        thread::sleep(Duration::from_millis(25));
    };
    assert!(status.success(), "expected clean exit on SIGTERM: {status}");
    let _ = projection_thread.join();
    let finite_saved: Vec<_> = fs::read_dir(finite_state.join("cache"))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("catalog-") && name.ends_with(".json"))
        })
        .collect();
    assert_eq!(
        finite_saved.len(),
        1,
        "SIGTERM must flush warm cache for active finite /projection workers"
    );
    let raw = fs::read_to_string(&finite_saved[0]).unwrap();
    assert!(
        raw.contains("137") && raw.contains("89"),
        "logs={matched_log}\nraw={raw}"
    );
}

// Compile the real provider in test mode so the local HTTP fixture is the
// only exception to its public-address policy.
#[cfg(unix)]
use spatial_plugin_url_catalog::source_schema;
#[cfg(unix)]
#[path = "../../../plugins/url-catalog/src/crawler.rs"]
mod fixture_crawler;
#[cfg(unix)]
mod discovery {
    use super::*;
    use anyhow::Context;
    use spatial_api::*;
    use spatial_sdk::{CancelToken, CrawlerHandler, PluginContext};
    use std::os::unix::fs::PermissionsExt;

    /// The longest a test waits for a plugin to start or for something a job
    /// will do. A job stops within its time budget (120 s by default), so
    /// waiting longer cannot change the outcome, and a plugin that starts
    /// within 40 s is running by then even after timing out at 5, 10 and 20 s.
    /// Slow disks need far more than an idle machine: with every fsync stalled
    /// for a second, `discovery_runs_pools_and_fetches_together_within_bounds`
    /// takes 57 s instead of 1 s. Staging an image costs five fsyncs, so a
    /// fixture that makes a job stage more than about twenty would not finish
    /// within that job's own budget on such a disk.
    const JOB_BOUND_MS: u64 = 125_000;
    const JOB_BOUND: Duration = Duration::from_millis(JOB_BOUND_MS);
    const ID: &str = "builtin:gallery";
    struct Gallery;
    impl spatial_sdk::PluginLifecycle for Gallery {
        fn plugin_version(&self) -> &str {
            "1.0.0"
        }
    }
    impl CrawlerHandler for Gallery {
        fn schema(
            &self,
            ctx: &PluginContext,
            cancel: &CancelToken,
        ) -> anyhow::Result<SourceSchema> {
            if ctx.plugin_id().ends_with("broken-gallery") {
                anyhow::bail!("Schema unavailable")
            }
            fixture_crawler::Crawler::default().schema(ctx, cancel)
        }
        fn validate(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            p: CrawlerValidateParams,
        ) -> anyhow::Result<CrawlerValidateResult> {
            if p.config.contains_key("crash") {
                std::process::exit(1)
            }
            let mut result = fixture_crawler::validate(p.config);
            result
                .normalized
                .insert("opaque".into(), ControlValue::Text("provider-owned".into()));
            Ok(result)
        }
        fn enumerate(
            &self,
            _: &PluginContext,
            cancel: &CancelToken,
            p: CrawlerEnumerateParams,
        ) -> anyhow::Result<CrawlerEnumerateResult> {
            assert_eq!(p.pool.config["opaque"].as_text(), "provider-owned");
            if p.pool.config.contains_key("wait") && !p.preview_only {
                while !cancel.is_cancelled() {
                    thread::sleep(Duration::from_millis(20))
                }
                cancel.check()?;
            }
            if p.pool.config.contains_key("evict") && !p.preview_only {
                return evicting_gallery(p);
            }
            if p.pool.config.contains_key("endless") && !p.preview_only {
                return Ok(endless_gallery(&p));
            }
            if p.pool.config.contains_key("oversized") && !p.preview_only {
                let mut page = endless_gallery(&p);
                page.resolved_urls = vec!["x".repeat(65 << 20)];
                return Ok(page);
            }
            if p.pool.config.contains_key("malformed_continuation") && !p.preview_only {
                let mut page = endless_gallery(&p);
                page.candidates.clear();
                page.next_cursor = None;
                page.next_is_continuation = true;
                page.usage.candidates = 0;
                return Ok(page);
            }
            fixture_crawler::enumerate(p, cancel)
        }
        fn fetch(
            &self,
            ctx: &PluginContext,
            cancel: &CancelToken,
            p: CrawlerFetchParams,
        ) -> anyhow::Result<CrawlerFetchResult> {
            assert_eq!(p.pool.config["opaque"].as_text(), "provider-owned");
            anyhow::ensure!(!p.pool.config.contains_key("broken_fetch"), "No usage here");
            let wait = p.pool.config.contains_key("wait_after_keep");
            let reply = fixture_crawler::fetch(ctx.data_dir(), p, cancel)?;
            if wait {
                fs::write(ctx.data_dir().join("kept"), b"kept")?;
                while !cancel.is_cancelled() {
                    thread::sleep(Duration::from_millis(10));
                }
                cancel.check()?;
            }
            Ok(reply)
        }
    }
    /// Every page has one image and a next page.
    fn endless_gallery(p: &CrawlerEnumerateParams) -> CrawlerEnumerateResult {
        let page: u32 = p.cursor.as_deref().map_or(0, |page| page.parse().unwrap());
        let base = p.pool.config["url"].as_text();
        CrawlerEnumerateResult {
            resolved_urls: vec![base.to_owned()],
            candidates: vec![CrawlCandidate {
                url: format!("{base}/{page}.png"),
                preview_url: None,
                provider_data: Default::default(),
            }],
            next_cursor: Some((page + 1).to_string()),
            next_is_continuation: false,
            pages_total: None,
            usage: CrawlUsage {
                pages: 1,
                candidates: 1,
                bytes: 10,
            },
        }
    }
    /// One page of four images whose second half was dropped from the
    /// provider's cache before the host asked for it.
    fn evicting_gallery(p: CrawlerEnumerateParams) -> anyhow::Result<CrawlerEnumerateResult> {
        let allowance = (p.budget.pages, p.budget.bytes);
        let (images, next_cursor, next_is_continuation, pages) = match p.cursor.as_deref() {
            None => {
                anyhow::ensure!(allowance == (1, MAX_PAGE_BYTES), "{allowance:?}");
                (0..2, Some("kept"), true, 1)
            }
            Some("kept") => {
                anyhow::ensure!(allowance == (0, 0), "{allowance:?}");
                (0..0, Some("again"), false, 0)
            }
            Some("again") => {
                anyhow::ensure!(allowance == (1, MAX_PAGE_BYTES), "{allowance:?}");
                (2..4, None, false, 1)
            }
            other => anyhow::bail!("Unexpected cursor {other:?}"),
        };
        let base = p.pool.config["url"].as_text();
        let candidates: Vec<_> = images
            .map(|n| CrawlCandidate {
                url: format!("{base}/{n}.png"),
                preview_url: None,
                provider_data: Default::default(),
            })
            .collect();
        Ok(CrawlerEnumerateResult {
            resolved_urls: vec![base.to_owned()],
            usage: CrawlUsage {
                pages,
                candidates: candidates.len() as u32,
                bytes: u64::from(pages) * 10,
            },
            candidates,
            next_cursor: next_cursor.map(Into::into),
            next_is_continuation,
            pages_total: Some(1),
        })
    }
    #[test]
    fn worker() {
        if std::env::var_os("SPATIAL_HOST_FD").is_some() {
            let server = spatial_sdk::PluginServer::new(Gallery);
            let id = std::env::var("SPATIAL_PLUGIN_ID").unwrap_or_default();
            let server = if id.ends_with("axes") {
                server
                    .with_layout(Gallery)
                    .with_semantic_target(TestTarget::default())
            } else if id.ends_with("waits") {
                server.with_layout(Waits::default())
            } else {
                server.with_crawler(Gallery)
            };
            server.run().unwrap()
        }
    }
    impl spatial_sdk::LayoutHandler for Gallery {
        fn project(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            p: spatial_plugin_protocol::LayoutProjectParams,
            _: spatial_sdk::AttachmentMap,
        ) -> anyhow::Result<spatial_plugin_protocol::LayoutProjectResult> {
            Ok(spatial_plugin_protocol::LayoutProjectResult {
                frame_id: "frame".into(),
                projection_seq: p.projection_seq,
                points: p
                    .item_ids
                    .into_iter()
                    .map(|item_id| spatial_plugin_protocol::LayoutPointOutput {
                        item_id,
                        position: [0.; 3],
                        metric_position: None,
                        group: None,
                        coordinate_labels: Default::default(),
                        mutable_position: false,
                        semantic_target_eligible: true,
                    })
                    .collect(),
                ..Default::default()
            })
        }
    }
    /// A layout that waits on slow work, such as a model that loads, and
    /// answers only when the host asks for the same view a second time.
    #[derive(Default)]
    struct Waits(std::sync::Mutex<std::collections::BTreeSet<String>>);
    impl spatial_sdk::LayoutHandler for Waits {
        fn project(
            &self,
            ctx: &PluginContext,
            cancel: &CancelToken,
            p: spatial_plugin_protocol::LayoutProjectParams,
            attachments: spatial_sdk::AttachmentMap,
        ) -> anyhow::Result<spatial_plugin_protocol::LayoutProjectResult> {
            let view = format!("{:?}", (&p.item_ids, p.catalog_complete, &p.control_values));
            if self.0.lock().unwrap().insert(view) {
                return Ok(spatial_plugin_protocol::LayoutProjectResult {
                    error: Some("Waiting for a model to load".into()),
                    retry_after_ms: Some(100),
                    ..Default::default()
                });
            }
            Gallery.project(ctx, cancel, p, attachments)
        }
    }
    #[test]
    fn a_layout_that_waits_on_its_plugin_is_projected_again() {
        let scratch = tempfile::tempdir().unwrap();
        let plugins = scratch.path().join("workers");
        worker_plugin(
            &plugins,
            "waits",
            "default_enabled = true\n[[layouts]]\nid = \"map\"\nlabel = \"Map\"",
        );
        let root = scratch.path().join("images");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("seed.png"), test_png(11)).unwrap();
        let h = Harness::new(&scratch.path().join("state"), Some(&plugins));
        let stream = h.api.clone();
        let request = projection()
            .with_roots(vec![root.display().to_string()])
            .with_controls(
                ControlValues::from([(LAYOUT.into(), ControlValue::Text("waits::map".into()))]),
                None,
            )
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_POINT_KEYS.into(),
            ]);
        let (tx, rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let _ = stream.stream_catalog(&request, |e| tx.send(e).is_ok());
        });
        // Only the plugin's layout marks points eligible for a target.
        let deadline = Instant::now() + JOB_BOUND;
        loop {
            let event = rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .expect("the layout of the second request");
            let points = match &event {
                CatalogStreamEvent::Snapshot { projection, .. } => &projection.points,
                CatalogStreamEvent::Delta { upserts, .. } => upserts,
                _ => continue,
            };
            if points.iter().any(|point| point.semantic_target_eligible) {
                break;
            }
        }
    }
    fn worker_plugin(plugins: &Path, name: &str, roles: &str) {
        manifest(plugins, name, roles);
        let launcher = plugins.join(name).join("worker");
        let exe = std::env::current_exe().unwrap();
        fs::write(
            &launcher,
            format!(
                "#!/bin/sh\nexec '{}' --exact discovery::worker --nocapture\n",
                exe.display()
            ),
        )
        .unwrap();
        fs::set_permissions(launcher, fs::Permissions::from_mode(0o700)).unwrap();
    }
    #[derive(Default)]
    struct TestTarget(std::sync::Mutex<std::collections::BTreeMap<u64, TargetRecipe>>);
    impl spatial_sdk::SemanticTargetHandler for TestTarget {
        fn target_open(
            &self,
            ctx: &PluginContext,
            _: &CancelToken,
            p: TargetOpenParams,
        ) -> anyhow::Result<TargetSessionInfo> {
            anyhow::ensure!(p.frame_id == "frame", "bad frame");
            if p.request.space.as_deref() == Some("pause") {
                let tmp = ctx.data_dir().join(".opening.tmp");
                fs::write(&tmp, p.target_id.as_bytes())?;
                fs::rename(&tmp, ctx.data_dir().join("opening"))?;
                let end = Instant::now() + JOB_BOUND;
                while !ctx.data_dir().join("resume").exists() {
                    anyhow::ensure!(Instant::now() < end, "open timed out");
                    thread::sleep(Duration::from_millis(10));
                }
            }
            let recipe = p.replay.unwrap_or_else(|| TargetRecipe {
                frames: vec![TargetAxes::default()],
                ..Default::default()
            });
            let mut lock = self.0.lock().unwrap();
            for r in p.leased {
                lock.insert(r.revision, r);
            }
            lock.insert(recipe.revision, recipe.clone());
            Ok(TargetSessionInfo {
                target_id: p.target_id,
                frame_revision: recipe.frames.len() as u64,
                target_revision: recipe.revision,
                recipe,
                ..Default::default()
            })
        }
        fn target_update_axes(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            p: TargetUpdateAxes,
        ) -> anyhow::Result<TargetSessionInfo> {
            let mut lock = self.0.lock().unwrap();
            let mut entry = lock.last_entry().context("Unknown target handle")?;
            let recipe = entry.get_mut();
            anyhow::ensure!(
                recipe.frames.len() as u64 == p.frame_revision,
                "Stale frame"
            );
            let fitting = p.axes.sampler == "UMAP";
            if !fitting && p.axes != recipe.frames[p.frame_revision as usize - 1] {
                recipe.frames.push(p.axes.clone());
            }
            Ok(TargetSessionInfo {
                target_id: p.target_id,
                frame_revision: recipe.frames.len() as u64,
                target_revision: recipe.revision,
                fit: fitting.then(|| FitProgress {
                    fit_id: "fit".into(),
                    sampler: p.axes.sampler.clone(),
                    expected_frame_revision: p.frame_revision + 1,
                    elapsed_ms: 1,
                }),
                axes: p.axes,
                recipe: recipe.clone(),
                ..Default::default()
            })
        }
        fn target_fit(
            &self,
            ctx: &PluginContext,
            _: &CancelToken,
            p: TargetFit,
        ) -> anyhow::Result<TargetSessionInfo> {
            let mut lock = self.0.lock().unwrap();
            let mut entry = lock.last_entry().context("Unknown target handle")?;
            let recipe = entry.get_mut();
            let fit = match p.fit_id.as_str() {
                "fit" => Some(FitProgress {
                    fit_id: "fit".into(),
                    sampler: "UMAP".into(),
                    expected_frame_revision: recipe.frames.len() as u64 + 1,
                    elapsed_ms: 2,
                }),
                // The same fit once it has finished.
                "finished" => {
                    recipe.frames.push(TargetAxes {
                        sampler: "UMAP".into(),
                        ..Default::default()
                    });
                    None
                }
                // A cancel, which leaves the frames alone.
                "" => {
                    fs::write(ctx.data_dir().join("fit-cancelled"), p.target_id.as_bytes())?;
                    None
                }
                _ => anyhow::bail!("Stale target fit"),
            };
            Ok(TargetSessionInfo {
                target_id: p.target_id,
                frame_revision: recipe.frames.len() as u64,
                target_revision: recipe.revision,
                recipe: recipe.clone(),
                fit,
                ..Default::default()
            })
        }
        fn target_set(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            p: TargetSet,
        ) -> anyhow::Result<TargetStateSummary> {
            let mut lock = self.0.lock().unwrap();
            let mut recipe = lock.last_key_value().unwrap().1.clone();
            lock.retain(|rev, _| p.leased_revisions.contains(rev));
            recipe.directions = p.directions;
            recipe.revision = p.revision;
            recipe.force = p.force;
            lock.insert(p.revision, recipe.clone());
            Ok(TargetStateSummary {
                target_revision: p.revision,
                recipe: recipe.clone(),
                ..Default::default()
            })
        }
        fn target_score(
            &self,
            ctx: &PluginContext,
            cancel: &CancelToken,
            p: TargetScore,
        ) -> anyhow::Result<Vec<CandidateScore>> {
            if p.target_revision == 21 {
                fs::write(ctx.data_dir().join("score-occupied"), b"")?;
                let deadline = Instant::now() + JOB_BOUND;
                while !ctx.data_dir().join("release-score").exists() && Instant::now() < deadline {
                    cancel.check()?;
                    thread::sleep(Duration::from_millis(10));
                }
                anyhow::bail!("score probe ended");
            }
            let lock = self.0.lock().unwrap();
            let recipe = lock.get(&p.target_revision).expect("lease or replay");
            anyhow::ensure!(
                recipe.frames.len() == 2
                    && recipe.frames[1].x_pos == "lake"
                    && recipe.directions[0].frame_revision == 1
                    && recipe.revision == p.target_revision,
                "wrong target"
            );
            anyhow::ensure!(
                !p.candidates.is_empty()
                    && p.candidates
                        .iter()
                        .all(|c| Path::new(&c.staged_path).is_file()),
                "expected staged paths"
            );
            for c in &p.candidates {
                anyhow::ensure!(
                    fs::read(&c.staged_path)? != test_png(14),
                    "Unsupported candidate"
                );
            }
            p.candidates
                .into_iter()
                .map(|c| {
                    Ok(CandidateScore {
                        target: TargetRunRef {
                            target_id: p.target_id.clone(),
                            revision: p.target_revision,
                        },
                        match_score: if fs::read(&c.staged_path)? == test_png(12) {
                            0.4
                        } else {
                            0.9
                        },
                        digest: c.digest,
                        near_duplicate_cosine: Some(0.999),
                        ..Default::default()
                    })
                })
                .collect()
        }
        fn target_close(
            &self,
            ctx: &PluginContext,
            _: &CancelToken,
            p: TargetClose,
        ) -> anyhow::Result<()> {
            self.0.lock().unwrap().clear();
            let tmp = ctx.data_dir().join(".closed.tmp");
            fs::write(&tmp, p.target_id)?;
            fs::rename(&tmp, ctx.data_dir().join("closed"))?;
            Ok(())
        }
    }
    fn target_fixture() -> (
        tempfile::TempDir,
        Harness,
        String,
        String,
        std::sync::mpsc::Receiver<CatalogStreamEvent>,
    ) {
        let scratch = tempfile::tempdir().unwrap();
        let plugins = scratch.path().join("workers");
        for (name, roles) in [
            ("gallery", "default_enabled = true"),
            (
                "axes",
                r#"default_enabled = true
[[layouts]]
id = "map"
label = "Map""#,
            ),
        ] {
            worker_plugin(&plugins, name, roles);
        }
        let root = scratch.path().join("images");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("seed.png"), test_png(11)).unwrap();
        let h = Harness::new(&scratch.path().join("state"), Some(&plugins));
        let api = &h.api;
        let stream = api.clone();
        let request = projection()
            .with_roots(vec![root.display().to_string()])
            .with_controls(
                ControlValues::from([(LAYOUT.into(), ControlValue::Text("axes::map".into()))]),
                None,
            )
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_SEMANTIC_DISCOVERY.into(),
                CAPABILITY_POINT_KEYS.into(),
            ]);
        let (tx, rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let _ = stream.stream_catalog(&request, |e| tx.send(e).is_ok());
        });
        let mut ready = false;
        let mut seed = None;
        let deadline = Instant::now() + JOB_BOUND;
        while seed.is_none() || !ready {
            match rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap()
            {
                CatalogStreamEvent::DiscoveryOffer { offer, .. } => {
                    ready = offer.semantic_target && !offer.crawlers.is_empty()
                }
                CatalogStreamEvent::Snapshot {
                    session_id: Some(id),
                    projection,
                    ..
                } => {
                    if let Some(p) = projection
                        .points
                        .iter()
                        .find(|p| p.semantic_target_eligible)
                    {
                        seed = Some((id, p.point_key.clone().unwrap()))
                    }
                }
                CatalogStreamEvent::Delta {
                    session_id: id,
                    upserts,
                    ..
                } => {
                    if let Some(p) = upserts.iter().find(|p| p.semantic_target_eligible) {
                        seed = Some((id, p.point_key.clone().unwrap()))
                    }
                }
                _ => {}
            }
        }
        let (id, point_key) = seed.unwrap();
        (scratch, h, id, point_key, rx)
    }
    #[test]
    fn discovery_target_open_expiring_while_worker_paused_closes_handle() {
        let (scratch, h, id, point_key, _rx) = target_fixture();
        let api = h.api.clone();
        let session_id = id.clone();
        let open = thread::spawn(move || {
            api.target_open(&TargetOpen {
                session_id,
                point_key,
                space: Some("pause".into()),
            })
        });
        let marker = |name: &str| {
            let end = Instant::now() + JOB_BOUND;
            loop {
                if let Some(p) = walkdir::WalkDir::new(scratch.path())
                    .into_iter()
                    .flatten()
                    .find(|p| p.file_name() == name)
                {
                    break p.into_path();
                }
                assert!(Instant::now() < end, "missing {name}");
                thread::sleep(Duration::from_millis(15));
            }
        };
        let opening = marker("opening");
        h.api.cancel_catalog(&id).unwrap();
        fs::write(opening.with_file_name("resume"), b"").unwrap();
        let error = open.join().unwrap().unwrap_err();
        assert!(error.contains("session_expired"), "{error}");
        assert_eq!(
            fs::read(opening).unwrap(),
            fs::read(marker("closed")).unwrap()
        );
    }
    #[test]
    fn discovery_target_http_replay_lease_dedup_and_rank() {
        target_crawl(false);
    }
    #[test]
    fn discovery_target_http_edit_while_crawling_and_skip_encoder_failure() {
        target_crawl(true);
    }
    fn target_crawl(bad: bool) {
        let (scratch, h, id, point_key, _rx) = target_fixture();
        let api = &h.api;
        let deadline = Instant::now() + JOB_BOUND;
        let target_id = api
            .target_open(&TargetOpen {
                session_id: id.clone(),
                point_key,
                space: None,
            })
            .unwrap()
            .target_id;
        let axes = TargetAxes {
            x_pos: "lake".into(),
            ..Default::default()
        };
        let info = api
            .target_update_axes(&TargetUpdateAxes {
                session_id: id.clone(),
                target_id: target_id.clone(),
                frame_revision: 1,
                axes,
            })
            .unwrap();
        assert_eq!(info.frame_revision, 2);
        api.target_set(&TargetSet {
            session_id: id.clone(),
            target_id: target_id.clone(),
            revision: 1,
            leased_revisions: vec![],
            force: 1.,
            directions: vec![TargetDirectionSpec {
                id: 1,
                frame_revision: 1,
                direction_xyz: [1., 0., 0.],
                weight: 1.,
            }],
        })
        .unwrap();
        api.restart_plugin("builtin:axes").unwrap();
        let http = Server::http("127.0.0.1:0").unwrap();
        api.discovery_pools(&SavePools {
            filters: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![pool(format!("http://{}/images", http.server_addr()))]),
            remove_id: None,
        })
        .unwrap();
        let mut run = run(&id);
        run.target = Some(TargetRunRef {
            target_id: target_id.clone(),
            revision: 1,
        });
        let preview = loop {
            match api.discovery_preview(&run) {
                Ok(preview) => break preview,
                Err(e) if e.contains("unavailable") && Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(50))
                }
                Err(e) => panic!("{e}"),
            }
        };
        let task = api
            .discovery_jobs(&StartDiscovery {
                session_id: id.clone(),
                preview_id: preview.preview_id,
                request_id: "ranked".into(),
            })
            .unwrap();
        let mut gallery = "<img src='/a.png'><img src='/b.png'><img src='/c.png'>".to_owned();
        if bad {
            gallery.push_str("<img src='/bad.png'>");
        }
        http.recv_timeout(JOB_BOUND)
            .unwrap()
            .unwrap()
            .respond(tiny_http::Response::from_data(gallery))
            .unwrap();
        api.target_set(&TargetSet {
            session_id: id.clone(),
            target_id: target_id.clone(),
            revision: 2,
            force: 2.,
            ..Default::default()
        })
        .unwrap();
        if !bad {
            api.restart_plugin("builtin:axes").unwrap();
        }
        api.target_close(&TargetClose {
            session_id: id.clone(),
            target_id,
        })
        .unwrap();
        let marked = |name: &str| {
            walkdir::WalkDir::new(scratch.path())
                .into_iter()
                .flatten()
                .any(|entry| entry.file_name() == name)
        };
        let until_marked = |name: &str| {
            while !marked(name) {
                assert!(Instant::now() < deadline, "missing {name}");
                thread::sleep(Duration::from_millis(15));
            }
        };
        // The running job keeps the target, but nobody waits for a fit. A
        // restarted worker has none to cancel.
        if bad {
            until_marked("fit-cancelled");
        }
        assert!(!marked("closed"));
        for data in (11..=if bad { 14 } else { 13 }).map(test_png) {
            http.recv_timeout(JOB_BOUND)
                .unwrap()
                .unwrap()
                .respond(tiny_http::Response::from_data(data))
                .unwrap();
        }
        let done = job(api, &id, &task.task_id);
        assert_eq!(
            (done.staged, done.skipped, done.error),
            (2, if bad { 2 } else { 1 }, None)
        );
        until_marked("closed");
        if bad {
            assert!(
                done.message.contains("Unsupported candidate"),
                "{}",
                done.message
            );
        }
        let items = api
            .discovery_review_for(&id, None, 10, run.target.as_ref())
            .unwrap()
            .items;
        assert_eq!(items.len(), 2);
        assert!(items.iter().all(|i| i.width != 11
            && i.perceptual_duplicate
            && i.score.as_ref().unwrap().near_duplicate_cosine == Some(0.999)));
        assert!(items
            .iter()
            .all(|i| Some(&i.score.as_ref().unwrap().target) == run.target.as_ref()));
        if !bad {
            assert_eq!(items[0].score.as_ref().unwrap().match_score, 0.9);
        }
        let first = api
            .discovery_review_for(&id, None, 1, run.target.as_ref())
            .unwrap();
        assert_eq!(
            api.discovery_review_for(&id, first.next_cursor.as_deref(), 1, run.target.as_ref())
                .unwrap()
                .items,
            items[1..]
        );
        api.cancel_catalog(&id).unwrap();
    }
    type Fixture = (
        tempfile::TempDir,
        Harness,
        String,
        std::sync::mpsc::Receiver<(String, bool, usize)>,
    );
    fn fixture() -> Fixture {
        fixture_with(false)
    }
    fn fixture_with(broken: bool) -> Fixture {
        let scratch = tempfile::tempdir().unwrap();
        let plugins = scratch.path().join("workers");
        manifest(&plugins, "gallery", "default_enabled = true");
        let launcher = plugins.join("gallery/worker");
        let exe = std::env::current_exe().unwrap();
        fs::write(
            &launcher,
            format!(
                "#!/bin/sh\nexec '{}' --exact discovery::worker --nocapture\n",
                exe.display().to_string().replace('\'', "'\"'\"'")
            ),
        )
        .unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o700)).unwrap();
        if broken {
            manifest(&plugins, "broken-gallery", "default_enabled = true");
            fs::copy(launcher, plugins.join("broken-gallery/worker")).unwrap();
        }
        let root = scratch.path().join("images");
        fs::create_dir_all(&root).unwrap();
        let harness = Harness::new(&scratch.path().join("state"), Some(&plugins));
        let api = harness.api.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let request = projection()
            .with_roots(vec![root.display().to_string()])
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_SEMANTIC_DISCOVERY.into(),
                CAPABILITY_TASK_QUEUE.into(),
            ]);
        thread::spawn(move || {
            let _ = api.stream_catalog(&request, |event| {
                if let CatalogStreamEvent::DiscoveryOffer {
                    session_id,
                    offer,
                    pending_count,
                    ..
                } = event
                {
                    assert!(!offer.semantic_target);
                    return tx
                        .send((session_id, !offer.crawlers.is_empty(), pending_count))
                        .is_ok();
                }
                true
            });
        });
        let id = wait(&rx, true, 0);
        (scratch, harness, id, rx)
    }
    fn wait(
        rx: &std::sync::mpsc::Receiver<(String, bool, usize)>,
        ready: bool,
        count: usize,
    ) -> String {
        let deadline = Instant::now() + JOB_BOUND;
        loop {
            let (id, available, n) = rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .expect("live offer");
            if available == ready && n == count {
                return id;
            }
        }
    }
    fn pool(url: String) -> CrawlPool {
        CrawlPool {
            entry: SourceEntry {
                plugin_id: ID.into(),
                entry_id: "test".into(),
                config: ControlValues::from([
                    ("url".into(), ControlValue::Text(url)),
                    ("min_short_side".into(), ControlValue::Number(8.)),
                    ("min_megapixels".into(), ControlValue::Number(0.)),
                ]),
            },
            enabled: true,
        }
    }
    fn run(id: &str) -> DiscoveryRun {
        DiscoveryRun {
            short_sides: None,
            min_megapixels: None,
            session_id: id.into(),
            pool_ids: vec!["test".into()],
            query: "sea & sky".into(),
            target: None,
        }
    }
    fn job(api: &SpatialApiClient, id: &str, task: &str) -> DiscoveryJob {
        let deadline = Instant::now() + JOB_BOUND;
        loop {
            let j = api
                .discovery_state(id)
                .unwrap()
                .jobs
                .into_iter()
                .find(|j| j.task_id == task)
                .unwrap();
            if j.finished {
                return j;
            }
            assert!(Instant::now() < deadline, "{j:?}");
            thread::sleep(Duration::from_millis(40));
        }
    }
    fn assert_cancelled(job: &DiscoveryJob) {
        assert!(job.finished && job.cancelled, "{job:?}");
        assert_eq!(job.error, None);
        assert!(job
            .pools
            .iter()
            .all(|pool| pool.terminal == Some(PoolEnd::Cancelled)));
    }
    fn start(api: &SpatialApiClient, run: &DiscoveryRun, request: &str) -> DiscoveryJob {
        let preview = api.discovery_preview(run).unwrap();
        api.discovery_jobs(&StartDiscovery {
            session_id: run.session_id.clone(),
            preview_id: preview.preview_id,
            request_id: request.into(),
        })
        .unwrap()
    }
    /// Answers every listed path once, in whatever order they are asked for.
    fn serve(
        http: impl Into<Arc<Server>>,
        routes: impl IntoIterator<Item = (&'static str, u16, Vec<u8>)>,
    ) -> thread::JoinHandle<()> {
        let mut routes: std::collections::BTreeMap<_, _> = routes
            .into_iter()
            .map(|(path, code, data)| (path.to_owned(), (code, data)))
            .collect();
        let http = http.into();
        thread::spawn(move || {
            while !routes.is_empty() {
                let request = http
                    .recv_timeout(JOB_BOUND)
                    .unwrap()
                    .unwrap_or_else(|| panic!("never asked for {:?}", routes.keys()));
                assert!(request
                    .headers()
                    .iter()
                    .any(|h| h.field.equiv("User-Agent") && !h.value.as_str().is_empty()));
                let (code, data) = routes
                    .remove(request.url())
                    .unwrap_or_else(|| panic!("unexpected {}", request.url()));
                request
                    .respond(tiny_http::Response::from_data(data).with_status_code(code))
                    .unwrap();
            }
        })
    }
    fn gallery(images: std::ops::Range<u32>) -> Vec<u8> {
        images
            .map(|n| format!("<img src='/{n}.png'>"))
            .collect::<String>()
            .into_bytes()
    }
    fn test_png(size: u32) -> Vec<u8> {
        let mut bytes = std::io::Cursor::new(vec![]);
        image::DynamicImage::new_rgb8(size, size)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        bytes.into_inner()
    }
    #[test]
    fn discovery_run_applies_shared_floors_to_catalog_sources() {
        let (scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        let url = format!("http://{}/page", http.server_addr());
        let catalog = crawlable_catalog(scratch.path(), api, &url);
        let row = api.discovery_state(&catalog).unwrap().pools.remove(0);
        assert!(row.from_catalog);
        let request = serde_json::from_value(serde_json::json!({
            "session_id": catalog, "pool_ids": [row.pool.entry.entry_id], "query": "",
            "short_sides": {"image": 12, "video": 480},
            "min_megapixels": 0.0
        }))
        .unwrap();
        let server = serve(
            http,
            [
                ("/page", 200, gallery(11..13)),
                ("/11.png", 200, test_png(11)),
                ("/12.png", 200, test_png(12)),
            ],
        );
        let task = start(api, &request, "shared-floors");
        let done = job(api, &catalog, &task.task_id);
        server.join().unwrap();
        assert_eq!((done.staged, done.skipped, done.error), (1, 1, None));
        api.cancel_catalog(&catalog).unwrap();
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_two_pools_skip_404_then_advance_past_seen_urls() {
        let (scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Arc::new(Server::http("127.0.0.1:0").unwrap());
        let base = format!("http://{}", http.server_addr());
        let first = pool(format!("{base}/one"));
        let mut second = pool(format!("{base}/two"));
        second.entry.entry_id = "two".into();
        let mut run = run(&id);
        run.pool_ids.push("two".into());
        let state = api
            .discovery_pools(&SavePools {
                filters: None,
                remove_id: None,
                session_id: id.clone(),
                revision: 0,
                pools: Some(vec![first.clone(), second.clone()]),
            })
            .unwrap();
        let start = |request: &str| {
            let task = start(api, &run, request);
            job(api, &id, &task.task_id)
        };
        let server = serve(
            http.clone(),
            [
                (
                    "/one",
                    200,
                    b"<img src='/a.png'><img src='/404.png'><img src='/b.png'>".to_vec(),
                ),
                ("/a.png", 200, test_png(11)),
                ("/404.png", 404, vec![]),
                ("/b.png", 200, test_png(12)),
                ("/two", 200, b"<img src='/c.png'>".to_vec()),
                ("/c.png", 200, test_png(13)),
            ],
        );
        let done = start("first");
        assert_eq!((done.staged, done.skipped, done.error), (3, 1, None));
        server.join().unwrap();
        let rows: Vec<_> = done
            .pools
            .iter()
            .map(|p| {
                (
                    p.entry_id.as_str(),
                    p.page,
                    p.enumerated,
                    p.fetched,
                    p.staged,
                    p.skipped,
                )
            })
            .collect();
        assert_eq!(rows, [("test", 1, 3, 2, 2, 1), ("two", 1, 1, 1, 1, 0)]);
        assert!(done.pools.iter().all(|p| p.terminal == Some(PoolEnd::Done)));
        assert_eq!(done.budget, CrawlBudget::default());
        let mut items = api.discovery_review(&id, None, 10).unwrap().items;
        items.sort_by_key(|i| i.width);
        assert_eq!(
            items.iter().map(|i| i.width).collect::<Vec<_>>(),
            [11, 12, 13]
        );
        api.discovery_approve(&ApproveRequest {
            session_id: id.clone(),
            digest: items[0].digest.clone(),
            request_id: "approve".into(),
            destination_id: state.destinations[0].clone(),
        })
        .unwrap();
        api.discovery_reject(&RejectRequest {
            session_id: id.clone(),
            digest: items[1].digest.clone(),
            request_id: "reject".into(),
        })
        .unwrap();
        assert!(
            fs::read_to_string(scratch.path().join("state/discovery/rejected.jsonl"))
                .unwrap()
                .contains("/b.png")
        );
        let server = serve(
            http,
            [
                ("/one", 503, vec![]),
                (
                    "/two",
                    200,
                    b"<img src='/a.png#again'><img src='/b.png'><img src='/c.png'><img src='/d.png'>"
                        .to_vec(),
                ),
                ("/d.png", 200, test_png(14)),
            ],
        );
        let done = start("second");
        // Images known from before are listed, and so paid for, all the same.
        assert_eq!((done.usage.pages, done.usage.candidates), (2, 4));
        // The failed page did not say how much of it was downloaded.
        assert!(done.usage.bytes >= MAX_PAGE_BYTES);
        assert_eq!((done.staged, done.skipped, done.error), (1, 4, None));
        assert!(matches!(done.pools[0].terminal, Some(PoolEnd::Error(_))));
        assert_eq!(done.pools[1].terminal, Some(PoolEnd::Done));
        server.join().unwrap();
        let updated = api
            .discovery_pools(&SavePools {
                filters: None,
                remove_id: Some("two".into()),
                session_id: id.clone(),
                revision: 1,
                pools: Some(vec![first]),
            })
            .unwrap();
        assert_eq!(updated.pools.len(), 1);
        assert_eq!(api.discovery_state(&id).unwrap().pools, updated.pools);
        api.cancel_catalog(&id).unwrap();
    }

    #[test]
    fn discovery_cancel_after_keep_reclaims_transfer() {
        let (scratch, h, id, _offers) = fixture();
        let http = Server::http("127.0.0.1:0").unwrap();
        let mut row = pool(format!("http://{}/image.png", http.server_addr()));
        row.entry
            .config
            .insert("wait_after_keep".into(), ControlValue::Bool(true));
        let api = &h.api;
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![row]),
        })
        .unwrap();
        let preview = api.discovery_preview(&run(&id)).unwrap();
        let task = api
            .discovery_jobs(&StartDiscovery {
                session_id: id.clone(),
                preview_id: preview.preview_id,
                request_id: "fetch".into(),
            })
            .unwrap();
        http.recv_timeout(JOB_BOUND)
            .unwrap()
            .unwrap()
            .respond(tiny_http::Response::from_data(test_png(12)))
            .unwrap();
        let deadline = Instant::now() + JOB_BOUND;
        let data = loop {
            if let Some(marker) = walkdir::WalkDir::new(scratch.path())
                .into_iter()
                .flatten()
                .find(|p| p.file_name() == "kept")
            {
                break marker.path().parent().unwrap().to_owned();
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(20));
        };
        let transfers = data.join(DISCOVERY_TRANSFER);
        assert_eq!(transfers.read_dir().unwrap().count(), 1);
        api.control_task(&TaskControlRequest {
            session_id: id.clone(),
            task_id: task.task_id.clone(),
            action: TaskControlAction::Cancel,
        })
        .unwrap();
        assert_cancelled(&job(api, &id, &task.task_id));
        assert_eq!(transfers.read_dir().unwrap().count(), 0);
        api.cancel_catalog(&id).unwrap();
    }

    #[test]
    fn discovery_merged_limits_and_schema_failure_are_isolated() {
        let (_scratch, h, id, _offers) = fixture_with(true);
        let api = &h.api;
        let deadline = Instant::now() + JOB_BOUND;
        while api
            .discovery_schemas(&id)
            .unwrap()
            .iter()
            .all(|s| s.plugin_id != ID)
        {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(30));
        }
        let mut unavailable = pool("https://example.org".into());
        unavailable.entry.plugin_id = "unavailable".into();
        unavailable.entry.entry_id = "retained".into();
        unavailable
            .entry
            .config
            .insert("padding".into(), ControlValue::Text("a".repeat(2048)));
        let save = |revision, pools| {
            api.discovery_pools(&SavePools {
                filters: None,
                remove_id: None,
                session_id: id.clone(),
                revision,
                pools: Some(pools),
            })
        };
        save(0, vec![unavailable]).unwrap();
        let rows = (0..256)
            .map(|n| {
                let mut row = pool("https://example.org".into());
                row.entry.entry_id = n.to_string();
                row
            })
            .collect();
        assert!(save(1, rows).is_err());
        assert!(save(1, vec![pool("x".repeat((4 << 20) - 1024))]).is_err());
        let state = api.discovery_state(&id).unwrap();
        assert_eq!((state.revision, state.pools.len()), (1, 1));
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn standalone_http_review_approves_exact_original_and_debits_skips() {
        let (scratch, h, id, offers) = fixture();
        let api = &h.api;
        assert!(api
            .health()
            .unwrap()
            .capabilities
            .contains(&CAPABILITY_SEMANTIC_DISCOVERY.into()));
        let schemas = api.discovery_schemas(&id).unwrap();
        assert_eq!(schemas.len(), 1);
        assert!(schemas[0].widgets.len() <= 12);
        let http = Server::http("127.0.0.1:0").unwrap();
        let url = format!("http://{}/gallery?q={{query}}", http.server_addr());
        let state = api
            .discovery_pools(&SavePools {
                filters: None,
                remove_id: None,
                session_id: id.clone(),
                revision: 0,
                pools: Some(vec![pool(url)]),
            })
            .unwrap();
        assert_eq!(state.revision, 1);
        assert_eq!(state.destinations.len(), 1);
        let mut derived = state.pools[0].pool.clone();
        derived.entry.entry_id = "catalog:0:derived".into();
        assert!(api
            .discovery_pools(&SavePools {
                filters: None,
                remove_id: None,
                session_id: id.clone(),
                revision: state.revision,
                pools: Some(vec![derived]),
            })
            .is_err());
        let saved: serde_json::Value = serde_json::from_slice(
            &fs::read(scratch.path().join("state/discovery/pools.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(saved["revision"], 1);
        assert_eq!(saved["pools"], serde_json::json!([state.pools[0].pool]));
        let mut blank = run(&id);
        blank.query.clear();
        assert!(api.discovery_preview(&blank).unwrap().pools[0]
            .disabled_reason
            .is_some());
        let preview = api.discovery_preview(&run(&id)).unwrap();
        assert!(preview.pools[0].resolved_urls[0].ends_with("sea%20%26%20sky"));
        assert!(http.try_recv().unwrap().is_none());
        let png = |size| {
            let mut buf = std::io::Cursor::new(vec![]);
            image::DynamicImage::new_rgb8(size, size)
                .write_to(&mut buf, image::ImageFormat::Png)
                .unwrap();
            buf.into_inner()
        };
        let small = png(2);
        let original = png(32);
        let other = png(16);
        let bad = b"not an image".to_vec();
        let html =
            b"<a href='/large.png'><img src='/thumb.png'></a><img src='/other.png'><img src='/bad.png'><img data-original='/tiny.png'>"
                .to_vec();
        let total = html.len() + small.len() + original.len() + other.len() + bad.len();
        let large = original.clone();
        // Dropping the server makes a refetch impossible.
        let server = serve(
            http,
            [
                ("/gallery?q=sea%20%26%20sky", 200, html),
                ("/large.png", 200, large),
                ("/other.png", 200, other),
                ("/bad.png", 200, bad),
                ("/tiny.png", 200, small),
            ],
        );
        let start = StartDiscovery {
            session_id: id.clone(),
            preview_id: preview.preview_id,
            request_id: "start".into(),
        };
        let task = api.discovery_jobs(&start).unwrap();
        assert_eq!(api.discovery_jobs(&start).unwrap().task_id, task.task_id);
        let done = job(api, &id, &task.task_id);
        assert_eq!(done.error, None, "{done:?}");
        server.join().unwrap();
        assert_eq!(
            (done.staged, done.skipped, done.usage.bytes),
            (2, 2, total as u64)
        );
        assert!(
            ["below", "Unsupported"]
                .iter()
                .any(|reason| done.message.contains(reason)),
            "{}",
            done.message
        );
        wait(&offers, true, 2);
        let first = api.discovery_review(&id, None, 1).unwrap();
        let second = api
            .discovery_review(&id, Some(first.next_cursor.as_deref().unwrap()), 1)
            .unwrap();
        assert!(second.next_cursor.is_none());
        let mut items = [first.items[0].clone(), second.items[0].clone()];
        items.sort_by_key(|i| i.width);
        let [other, item] = items;
        let reject = RejectRequest {
            session_id: id.clone(),
            digest: other.digest,
            request_id: "reject".into(),
        };
        let rejected = api.discovery_reject(&reject).unwrap();
        assert_eq!(api.discovery_reject(&reject).unwrap(), rejected);
        assert_eq!(
            fs::read_to_string(scratch.path().join("state/discovery/rejected.jsonl"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        wait(&offers, true, 1);
        assert!(item.score.is_none());
        let thumb = api.discovery_thumbnail(&id, &item.digest).unwrap();
        assert_eq!(
            image::guess_format(&thumb).unwrap(),
            image::ImageFormat::Png
        );
        assert_eq!(thumb, original);
        let approve = ApproveRequest {
            session_id: id.clone(),
            digest: item.digest.clone(),
            destination_id: state.destinations[0].clone(),
            request_id: "publish".into(),
        };
        let decision = api.discovery_approve(&approve).unwrap();
        assert_eq!(api.discovery_approve(&approve).unwrap(), decision);
        assert_eq!(fs::read(decision.path.unwrap()).unwrap(), original);
        assert!(api
            .discovery_review(&id, None, 10)
            .unwrap()
            .items
            .is_empty());
        assert!(scratch
            .path()
            .join(format!("state/discovery/provenance/{}.json", item.digest))
            .is_file());
        wait(&offers, true, 0);
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn live_disable_restart_crash_and_cancel() {
        let (_scratch, h, id, rx) = fixture();
        let api = &h.api;
        let mut entry = pool("https://example.org".into());
        entry
            .entry
            .config
            .insert("wait".into(), ControlValue::Bool(true));
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![entry]),
        })
        .unwrap();
        let preview = api.discovery_preview(&run(&id)).unwrap();
        let request = StartDiscovery {
            session_id: id.clone(),
            preview_id: preview.preview_id,
            request_id: "cancel".into(),
        };
        let task = api.discovery_jobs(&request).unwrap();
        api.control_task(&TaskControlRequest {
            session_id: id.clone(),
            task_id: task.task_id.clone(),
            action: TaskControlAction::Cancel,
        })
        .unwrap();
        assert_cancelled(&job(api, &id, &task.task_id));
        api.disable_plugin(ID, false).unwrap();
        wait(&rx, false, 0);
        assert_eq!(
            api.discovery_pools(&SavePools {
                filters: None,
                remove_id: None,
                session_id: id.clone(),
                revision: 1,
                pools: Some(vec![])
            })
            .unwrap()
            .pools
            .len(),
            1
        );
        api.enable_plugin(ID).unwrap();
        wait(&rx, true, 0);
        let preview = api.discovery_preview(&run(&id)).unwrap();
        api.restart_plugin(ID).unwrap();
        wait(&rx, false, 0);
        wait(&rx, true, 0);
        assert!(api
            .discovery_jobs(&StartDiscovery {
                session_id: id.clone(),
                preview_id: preview.preview_id,
                request_id: "stale".into()
            })
            .is_err());
        assert!(api
            .discovery_validate(&ValidatePool {
                session_id: id.clone(),
                plugin_id: ID.into(),
                config: ControlValues::from([("crash".into(), ControlValue::Bool(true))])
            })
            .is_err());
        wait(&rx, false, 0);
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_cancel_after_downloads_preserves_staged_images() {
        let (_scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        let base = format!("http://{}", http.server_addr());
        // The second pool's fetches wait for the cancel inside the plugin,
        // so slow staging cannot trip the crawler's 15 s silence timeout.
        let mut held = pool(format!("{base}/held"));
        held.entry.entry_id = "held".into();
        held.entry
            .config
            .insert("wait_after_keep".into(), ControlValue::Bool(true));
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![pool(format!("{base}/gallery")), held]),
        })
        .unwrap();
        let mut both = run(&id);
        both.pool_ids.push("held".into());
        let server = serve(
            http,
            [
                ("/gallery", 200, gallery(30..33)),
                ("/held", 200, gallery(33..36)),
                ("/30.png", 200, test_png(30)),
                ("/31.png", 200, test_png(31)),
                ("/32.png", 200, test_png(32)),
                ("/33.png", 200, test_png(33)),
                ("/34.png", 200, test_png(34)),
                ("/35.png", 200, test_png(35)),
            ],
        );
        let task = start(api, &both, "cancel-after-3");
        let deadline = Instant::now() + JOB_BOUND;
        while api.discovery_state(&id).unwrap().jobs[0].staged < 3 {
            assert!(
                Instant::now() < deadline,
                "{:?}",
                api.discovery_state(&id).unwrap().jobs
            );
            thread::sleep(Duration::from_millis(10));
        }
        // Every image was downloaded, so the held fetches are in flight.
        server.join().unwrap();
        api.control_task(&TaskControlRequest {
            session_id: id.clone(),
            task_id: task.task_id.clone(),
            action: TaskControlAction::Cancel,
        })
        .unwrap();
        let done = job(api, &id, &task.task_id);
        assert!(done.finished && done.cancelled, "{done:?}");
        assert_eq!((done.staged, done.error), (3, None));
        let ends: Vec<_> = done
            .pools
            .iter()
            .map(|pool| pool.terminal.clone())
            .collect();
        assert_eq!(ends, [Some(PoolEnd::Done), Some(PoolEnd::Cancelled)]);
        thread::sleep(Duration::from_millis(200));
        assert_eq!(api.discovery_review(&id, None, 10).unwrap().total, 3);
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_nearly_full_queue_stops_cleanly_without_error() {
        let scratch = tempfile::tempdir().unwrap();
        let plugins = scratch.path().join("workers");
        manifest(&plugins, "gallery", "default_enabled = true");
        let launcher = plugins.join("gallery/worker");
        let exe = std::env::current_exe().unwrap();
        fs::write(
            &launcher,
            format!(
                "#!/bin/sh\nexec '{}' --exact discovery::worker --nocapture\n",
                exe.display().to_string().replace('\'', "'\"'\"'")
            ),
        )
        .unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o700)).unwrap();
        let pending = scratch.path().join("state/discovery/pending");
        fs::create_dir_all(&pending).unwrap();
        for n in 0..1023usize {
            let id = format!("{n:064x}");
            let item = ReviewItem {
                digest: id.clone(),
                source_url: format!("https://example.org/pre/{n}.png"),
                plugin_id: ID.into(),
                format: "png".into(),
                width: 1,
                height: 1,
                bytes: 1,
                // Already numbered: loading renumbers items without a
                // number, at two fsyncs each.
                staged_seq: n as u64 + 1,
                score: None,
                dhash: None,
                perceptual_duplicate: false,
                media_type: "image".into(),
            };
            fs::write(
                pending.join(format!("{id}.json")),
                serde_json::to_vec(&item).unwrap(),
            )
            .unwrap();
        }
        let root = scratch.path().join("images");
        fs::create_dir_all(&root).unwrap();
        let h = Harness::new(&scratch.path().join("state"), Some(&plugins));
        let api = h.api.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let request = projection()
            .with_roots(vec![root.display().to_string()])
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_SEMANTIC_DISCOVERY.into(),
                CAPABILITY_TASK_QUEUE.into(),
            ]);
        thread::spawn(move || {
            let _ = api.stream_catalog(&request, |event| {
                if let CatalogStreamEvent::DiscoveryOffer {
                    session_id,
                    offer,
                    pending_count,
                    ..
                } = event
                {
                    let _ = tx.send((session_id, !offer.crawlers.is_empty(), pending_count));
                }
                true
            });
        });
        let id = wait(&rx, true, 1023);
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        let base = format!("http://{}", http.server_addr());
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![pool(format!("{base}/gallery"))]),
        })
        .unwrap();
        let preview = api.discovery_preview(&run(&id)).unwrap();
        let task = api
            .discovery_jobs(&StartDiscovery {
                session_id: id.clone(),
                preview_id: preview.preview_id,
                request_id: "nearly-full".into(),
            })
            .unwrap();
        let server = thread::spawn(move || {
            let mut fetches = 0usize;
            for (path, data) in [
                (
                    "/gallery",
                    b"<img src='/a.png'><img src='/b.png'><img src='/c.png'><img src='/d.png'>"
                        .to_vec(),
                ),
                ("/a.png", test_png(41)),
            ] {
                let req = http.recv_timeout(JOB_BOUND).unwrap().unwrap();
                assert_eq!(req.url(), path);
                if path != "/gallery" {
                    fetches += 1;
                }
                req.respond(tiny_http::Response::from_data(data)).unwrap();
            }
            assert!(http
                .recv_timeout(Duration::from_millis(300))
                .unwrap()
                .is_none());
            fetches
        });
        let done = job(api, &id, &task.task_id);
        let fetches = server.join().unwrap();
        assert_eq!(fetches, 1);
        assert_eq!(done.error, None);
        assert_eq!(done.staged, 1);
        assert_eq!(done.pools[0].terminal, Some(PoolEnd::QueueFull));
        assert!(
            done.message.contains("Review queue full"),
            "{}",
            done.message
        );
        api.cancel_catalog(&id).unwrap();
    }

    #[test]
    fn discovery_http_commit_holds_undoes_and_conflicts() {
        let (scratch, h, id, offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        let state = api
            .discovery_pools(&SavePools {
                filters: None,
                remove_id: None,
                session_id: id.clone(),
                revision: 0,
                pools: Some(vec![pool(format!("http://{}/gallery", http.server_addr()))]),
            })
            .unwrap();
        let server = serve(
            http,
            [
                ("/gallery", 200, gallery(300..303)),
                ("/300.png", 200, test_png(300)),
                ("/301.png", 200, test_png(301)),
                ("/302.png", 200, test_png(302)),
            ],
        );
        let task = start(api, &run(&id), "search");
        assert_eq!(job(api, &id, &task.task_id).staged, 3);
        server.join().unwrap();
        wait(&offers, true, 3);
        let newest = |cursor: Option<&str>, limit| {
            api.discovery_review_ordered(&id, cursor, limit, None, ReviewOrder::Newest)
                .unwrap()
        };
        let first = newest(None, 2);
        assert_eq!((first.total, first.items.len()), (3, 2));
        let rest = newest(first.next_cursor.as_deref(), 2);
        let mut items = first.items;
        items.extend(rest.items);
        assert!(items.windows(2).all(|w| w[0].staged_seq > w[1].staged_seq));
        items.sort_by_key(|item| item.width);
        let [keep, drop_a, drop_b] = &items[..] else {
            panic!("{items:?}")
        };

        let original = api.discovery_original(&id, &keep.digest).unwrap();
        assert_eq!(original.bytes, test_png(300));
        assert_eq!(original.content_type.as_deref(), Some("image/png"));
        assert_eq!(original.extension, "png");
        let side = |max_side| {
            let bytes = api
                .discovery_thumbnail_sized(&id, &keep.digest, max_side)
                .unwrap();
            imagesize::blob_size(&bytes).unwrap().width
        };
        let stored = side(None);
        assert_eq!((side(Some(200)), side(Some(0))), (300, stored));
        assert_eq!(side(Some(9999)), stored);

        let commit = CommitSelection {
            session_id: id.clone(),
            request_id: "commit".into(),
            destination_id: state.destinations[0].clone(),
            approve: vec![keep.digest.clone()],
            reject: vec![drop_a.digest.clone(), drop_b.digest.clone()],
            grace_ms: 1,
        };
        let mut twice = commit.clone();
        twice.reject.push(keep.digest.clone());
        assert!(api.discovery_commit(&twice).is_err());
        let mut nowhere = commit.clone();
        nowhere.destination_id = "/nowhere".into();
        assert!(api.discovery_commit(&nowhere).is_err());
        let result = api.discovery_commit(&commit).unwrap();
        assert_eq!(result.saved.len(), 1);
        assert!(result.failed.is_empty() && result.skipped.is_empty());
        let saved = result.saved[0].path.clone().unwrap();
        assert_eq!(fs::read(saved).unwrap(), test_png(300));
        assert_eq!(result.discarded.len(), 2);
        assert!(result.remaining_ms.unwrap() > 50_000);
        let replay = api.discovery_commit(&commit).unwrap();
        assert_eq!(replay.undo_token, result.undo_token);
        let mut other = commit.clone();
        other.reject.pop();
        let url = format!("{}/discovery/commit", h.url);
        let conflict = h
            .client
            .post(url)
            .header(AUTH_TOKEN_HEADER, TOKEN)
            .json(&other)
            .send()
            .unwrap();
        assert_eq!(conflict.status().as_u16(), 409);

        wait(&offers, true, 0);
        assert_eq!(newest(None, 10).total, 0);
        for digest in [&keep.digest, &drop_a.digest] {
            assert!(matches!(
                api.discovery_original(&id, digest),
                Err(OriginalReadError::Unavailable(message)) if message.contains("no longer staged")
            ));
        }
        let held = api.discovery_state(&id).unwrap().held.unwrap();
        assert_eq!((held.saved, held.discarded), (1, 2));
        assert_eq!(held.destination_id, state.destinations[0]);
        let undo = UndoDiscardRequest {
            session_id: id.clone(),
            undo_token: held.undo_token,
        };
        let restored = api.discovery_commit_undo(&undo).unwrap();
        assert_eq!((restored.restored.len(), restored.expired), (2, false));
        wait(&offers, true, 2);
        assert_eq!(newest(None, 10).total, 2);
        assert!(api.discovery_state(&id).unwrap().held.is_none());
        assert!(!scratch
            .path()
            .join("state/discovery/rejected.jsonl")
            .exists());
        // A conflict is reported as one even for a destination that is gone.
        other.destination_id = "/nowhere".into();
        let conflict = h
            .client
            .post(format!("{}/discovery/commit", h.url))
            .header(AUTH_TOKEN_HEADER, TOKEN)
            .json(&other)
            .send()
            .unwrap();
        assert_eq!(conflict.status().as_u16(), 409);
        fs::remove_dir_all(scratch.path().join("state/discovery/pending")).unwrap();
        let url = format!("/discovery/original/{}?session_id={id}", drop_a.digest);
        let gone = h
            .client
            .get(format!("{}{url}", h.url))
            .header(AUTH_TOKEN_HEADER, TOKEN)
            .send()
            .unwrap();
        assert_eq!(gone.status().as_u16(), 410);
        assert!(matches!(
            api.discovery_original(&id, &drop_a.digest),
            Err(OriginalReadError::Unavailable(_))
        ));
        api.cancel_catalog(&id).unwrap();
        // An expired session says nothing about the image.
        assert!(matches!(
            api.discovery_original(&id, &drop_a.digest),
            Err(OriginalReadError::Other(message)) if message.contains("session_expired")
        ));
    }
    #[test]
    fn discovery_runs_pools_and_fetches_together_within_bounds() {
        let (_scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        let base = format!("http://{}", http.server_addr());
        let mut run = run(&id);
        run.pool_ids.clear();
        let pools = (0..5)
            .map(|n| {
                let mut pool = pool(format!("{base}/pool{n}"));
                pool.entry.entry_id = n.to_string();
                run.pool_ids.push(n.to_string());
                pool
            })
            .collect();
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(pools),
        })
        .unwrap();
        let server = thread::spawn(move || {
            let next = |wait| http.recv_timeout(Duration::from_millis(wait)).unwrap();
            // Four pools list at once, and no fifth.
            let listings: Vec<_> = (0..4).map(|_| next(JOB_BOUND_MS).unwrap()).collect();
            assert!(next(200).is_none());
            for request in listings {
                // Every pool lists the same images.
                let page = tiny_http::Response::from_data(gallery(20..30));
                request.respond(page).unwrap();
            }
            // Six images download at once while the fifth pool lists.
            let mut seen = std::collections::BTreeSet::new();
            let mut fetches = vec![];
            while fetches.len() < 6 || seen.len() < 7 {
                let request = next(JOB_BOUND_MS).unwrap();
                assert!(seen.insert(request.url().to_owned()), "{}", request.url());
                if request.url() == "/pool4" {
                    let page = tiny_http::Response::from_data(gallery(28..32));
                    request.respond(page).unwrap();
                } else {
                    fetches.push(request);
                }
            }
            assert!(next(200).is_none());
            while seen.len() < 13 || !fetches.is_empty() {
                let request = fetches.pop().unwrap_or_else(|| next(JOB_BOUND_MS).unwrap());
                seen.insert(request.url().to_owned());
                let size = request.url()[1..3].parse().unwrap();
                let image = tiny_http::Response::from_data(test_png(size));
                request.respond(image).unwrap();
            }
            assert!(next(200).is_none());
        });
        let task = start(api, &run, "together");
        let done = job(api, &id, &task.task_id);
        server.join().unwrap();
        assert_eq!((done.staged, done.error), (12, None));
        // 4 × 10 + 4 listed, of which 12 differ. All of them are paid for.
        assert_eq!((done.skipped, done.usage.candidates), (32, 44));
        assert_eq!(done.usage.pages, 5);
        assert!(done.pools.iter().all(|p| p.terminal == Some(PoolEnd::Done)));
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_evicted_continuation_is_reread_and_charged_once() {
        let (_scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        let mut row = pool(format!("http://{}", http.server_addr()));
        row.entry
            .config
            .insert("evict".into(), ControlValue::Bool(true));
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![row]),
        })
        .unwrap();
        let images = [
            ("/0.png", 20),
            ("/1.png", 21),
            ("/2.png", 22),
            ("/3.png", 23),
        ]
        .map(|(path, size)| (path, 200, test_png(size)));
        let bytes: usize = images.iter().map(|image| image.2.len()).sum();
        let server = serve(http, images);
        let task = start(api, &run(&id), "evict");
        let done = job(api, &id, &task.task_id);
        assert_eq!((done.staged, done.error.clone()), (4, None), "{done:?}");
        server.join().unwrap();
        assert_eq!(
            done.usage,
            CrawlUsage {
                pages: 2,
                candidates: 4,
                bytes: bytes as u64 + 20
            }
        );
        let pool = &done.pools[0];
        assert_eq!((pool.page, pool.pages_total), (1, Some(1)));
        assert_eq!(pool.terminal, Some(PoolEnd::Done));
        api.cancel_catalog(&id).unwrap();
    }
    fn special_pool(api: &SpatialApiClient, id: &str, http: &Server, key: &str) {
        let mut row = pool(format!("http://{}", http.server_addr()));
        row.entry
            .config
            .insert(key.into(), ControlValue::Bool(true));
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.into(),
            revision: 0,
            pools: Some(vec![row]),
        })
        .unwrap();
    }
    #[test]
    fn discovery_exhausted_listing_budget_still_fetches_what_is_queued() {
        let (_scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        special_pool(api, &id, &http, "endless");
        let task = start(api, &run(&id), "endless");
        let budget = CrawlBudget::default();
        // Every page shows the same image, so only the first is staged and
        // the rest are known.
        let image = test_png(20);
        let mut pages = std::collections::BTreeSet::new();
        for _ in 0..budget.pages {
            let request = http
                .recv_timeout(JOB_BOUND)
                .unwrap()
                .expect("a queued image was dropped");
            let page: u32 = request.url()[1..]
                .strip_suffix(".png")
                .unwrap()
                .parse()
                .unwrap();
            pages.insert(page);
            // One at a time, so the queue outlives the listing.
            thread::sleep(Duration::from_millis(10));
            request
                .respond(tiny_http::Response::from_data(image.clone()))
                .unwrap();
        }
        assert!(pages.into_iter().eq(0..budget.pages));
        let done = job(api, &id, &task.task_id);
        assert_eq!(
            (done.staged, done.skipped, done.error),
            (1, budget.pages - 1, None)
        );
        assert_eq!(done.usage.pages, budget.pages);
        assert_eq!(done.pools[0].terminal, Some(PoolEnd::Budget));
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_oversized_listing_is_charged_in_full() {
        let (_scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        special_pool(api, &id, &http, "oversized");
        let task = start(api, &run(&id), "oversized");
        let done = job(api, &id, &task.task_id);
        assert_eq!(
            done.usage,
            CrawlUsage {
                pages: 1,
                candidates: 100,
                bytes: MAX_PAGE_BYTES
            },
            "{done:?}"
        );
        assert!(matches!(done.pools[0].terminal, Some(PoolEnd::Error(_))));
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_continuation_without_cursor_is_charged_in_full() {
        let (_scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        special_pool(api, &id, &http, "malformed_continuation");
        let task = start(api, &run(&id), "malformed_continuation");
        let done = job(api, &id, &task.task_id);
        assert_eq!(
            done.usage,
            CrawlUsage {
                pages: 1,
                candidates: 100,
                bytes: MAX_PAGE_BYTES
            },
            "{done:?}"
        );
        assert!(matches!(done.pools[0].terminal, Some(PoolEnd::Error(_))));
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_cancel_remains_prompt_during_another_ranked_start() {
        let (scratch, h, id, point_key, _rx) = target_fixture();
        let api = &h.api;
        let target_id = api
            .target_open(&TargetOpen {
                session_id: id.clone(),
                point_key,
                space: None,
            })
            .unwrap()
            .target_id;
        api.target_set(&TargetSet {
            session_id: id.clone(),
            target_id: target_id.clone(),
            revision: 21,
            force: 1.,
            ..Default::default()
        })
        .unwrap();
        let http = Server::http("127.0.0.1:0").unwrap();
        api.discovery_pools(&SavePools {
            filters: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![pool(format!("http://{}/one.png", http.server_addr()))]),
            remove_id: None,
        })
        .unwrap();
        let mut r = run(&id);
        r.target = Some(TargetRunRef {
            target_id,
            revision: 21,
        });
        let preview = api.discovery_preview(&r).unwrap();
        let original = StartDiscovery {
            session_id: id.clone(),
            preview_id: preview.preview_id,
            request_id: "started".into(),
        };
        let task = api.discovery_jobs(&original).unwrap();
        http.recv_timeout(JOB_BOUND)
            .unwrap()
            .unwrap()
            .respond(tiny_http::Response::from_data(test_png(17)))
            .unwrap();

        let marker = |name: &str| {
            let until = Instant::now() + JOB_BOUND;
            loop {
                if let Some(entry) = walkdir::WalkDir::new(scratch.path())
                    .into_iter()
                    .flatten()
                    .find(|entry| entry.file_name() == name)
                {
                    return entry.into_path();
                }
                assert!(Instant::now() < until, "missing {name}");
                thread::sleep(Duration::from_millis(10));
            }
        };
        let score = marker("score-occupied");
        let second = {
            let api = api.clone();
            thread::spawn(move || {
                api.discovery_jobs(&StartDiscovery {
                    request_id: "during-score".into(),
                    ..original
                })
            })
        };
        thread::sleep(Duration::from_millis(40));
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = {
            let api = api.clone();
            let id = id.clone();
            thread::spawn(move || {
                tx.send(api.control_task(&TaskControlRequest {
                    session_id: id,
                    task_id: task.task_id,
                    action: TaskControlAction::Cancel,
                }))
                .unwrap();
            })
        };
        let before_release = rx.recv_timeout(Duration::from_millis(450));
        fs::write(score.with_file_name("release-score"), b"").unwrap();
        let _ = second.join().unwrap();
        cancel.join().unwrap();
        let _ = api.cancel_catalog(&id);
        assert!(
            matches!(before_release, Ok(Ok(()))),
            "cancel waited for the score while a second Start awaited the target lease: {before_release:?}"
        );
    }
    #[test]
    fn discovery_target_fit_cancel_bypasses_scoring_lock() {
        let (scratch, h, id, point_key, _rx) = target_fixture();
        let api = &h.api;
        let target_id = api
            .target_open(&TargetOpen {
                session_id: id.clone(),
                point_key,
                space: None,
            })
            .unwrap()
            .target_id;
        api.target_set(&TargetSet {
            session_id: id.clone(),
            target_id: target_id.clone(),
            revision: 21,
            force: 1.,
            ..Default::default()
        })
        .unwrap();
        let http = Server::http("127.0.0.1:0").unwrap();
        api.discovery_pools(&SavePools {
            filters: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![pool(format!("http://{}/one.png", http.server_addr()))]),
            remove_id: None,
        })
        .unwrap();
        let mut r = run(&id);
        r.target = Some(TargetRunRef {
            target_id: target_id.clone(),
            revision: 21,
        });
        let preview = api.discovery_preview(&r).unwrap();
        let _task = api
            .discovery_jobs(&StartDiscovery {
                session_id: id.clone(),
                preview_id: preview.preview_id,
                request_id: "score-hold".into(),
            })
            .unwrap();
        http.recv_timeout(JOB_BOUND)
            .unwrap()
            .unwrap()
            .respond(tiny_http::Response::from_data(test_png(19)))
            .unwrap();
        let until = Instant::now() + JOB_BOUND;
        let score = loop {
            if let Some(entry) = walkdir::WalkDir::new(scratch.path())
                .into_iter()
                .flatten()
                .find(|entry| entry.file_name() == "score-occupied")
            {
                break entry.into_path();
            }
            assert!(Instant::now() < until, "missing score-occupied");
            thread::sleep(Duration::from_millis(10));
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel_fit = {
            let api = api.clone();
            let id = id.clone();
            let target_id = target_id.clone();
            thread::spawn(move || {
                tx.send(api.target_fit(&TargetFit {
                    session_id: id,
                    target_id,
                    fit_id: String::new(),
                }))
                .unwrap();
            })
        };
        let before_release = rx.recv_timeout(Duration::from_millis(450));
        fs::write(score.with_file_name("release-score"), b"").unwrap();
        cancel_fit.join().unwrap();
        let _ = api.cancel_catalog(&id);
        let reply = before_release
            .expect("empty-fit_id cancel waited for the scoring lock")
            .expect("empty-fit_id cancel failed");
        assert_eq!(reply.target_id, target_id);
        assert!(reply.fit.is_none());
    }
    #[test]
    fn discovery_finished_search_cannot_be_cancelled() {
        let (_scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        special_pool(api, &id, &http, "oversized");
        let task = start(api, &run(&id), "done");
        assert!(!job(api, &id, &task.task_id).cancelled);
        let cancel = api.control_task(&TaskControlRequest {
            session_id: id.clone(),
            task_id: task.task_id.clone(),
            action: TaskControlAction::Cancel,
        });
        assert!(cancel.is_err());
        assert!(!job(api, &id, &task.task_id).cancelled);
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_fetches_without_usage_stop_at_the_byte_budget() {
        let (_scratch, h, id, _offers) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        let mut row = pool(format!("http://{}/gallery", http.server_addr()));
        row.entry
            .config
            .insert("broken_fetch".into(), ControlValue::Bool(true));
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![row]),
        })
        .unwrap();
        let server = serve(http, [("/gallery", 200, gallery(0..60))]);
        let task = start(api, &run(&id), "broken");
        let done = job(api, &id, &task.task_id);
        server.join().unwrap();
        assert_eq!((done.staged, done.error), (0, None));
        assert_eq!(done.usage.bytes, done.budget.bytes);
        assert_eq!(done.pools[0].terminal, Some(PoolEnd::Budget));
        assert!(done.skipped < 60);
        api.cancel_catalog(&id).unwrap();
    }
    #[test]
    fn discovery_worker_lost_during_a_fetch_keeps_its_reservation_charged() {
        let (_scratch, h, id, rx) = fixture();
        let api = &h.api;
        let http = Server::http("127.0.0.1:0").unwrap();
        api.discovery_pools(&SavePools {
            filters: None,
            remove_id: None,
            session_id: id.clone(),
            revision: 0,
            pools: Some(vec![pool(format!("http://{}/gallery", http.server_addr()))]),
        })
        .unwrap();
        let task = start(api, &run(&id), "lost");
        let next = || http.recv_timeout(JOB_BOUND).unwrap().unwrap();
        next()
            .respond(tiny_http::Response::from_data(gallery(20..21)))
            .unwrap();
        let _unanswered = next();
        api.restart_plugin(ID).unwrap();
        let done = job(api, &id, &task.task_id);
        assert_eq!((done.staged, done.cancelled), (0, false));
        assert!(done.usage.bytes > MAX_ORIGINAL_BYTES);
        assert!(done.error.unwrap().contains("Crawler changed"));
        assert!(matches!(done.pools[0].terminal, Some(PoolEnd::Error(_))));
        wait(&rx, true, 0);
        api.cancel_catalog(&id).unwrap();
    }
    /// Opens a catalog whose only source can be crawled.
    fn crawlable_catalog(scratch: &Path, api: &SpatialApiClient, url: &str) -> String {
        let mut source = pool(url.into()).entry;
        source.entry_id = "source".into();
        let (tx, sessions) = std::sync::mpsc::channel();
        let request = projection()
            .with_roots(vec![scratch.join("images").display().to_string()])
            .with_sources(vec![source])
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_SEMANTIC_DISCOVERY.into(),
                CAPABILITY_DYNAMIC_SOURCES_V1.into(),
            ]);
        let stream = api.clone();
        thread::spawn(move || {
            let _ = stream.stream_catalog(&request, |event| match event {
                CatalogStreamEvent::DiscoveryOffer { session_id, .. } => {
                    tx.send(session_id).is_ok()
                }
                _ => true,
            });
        });
        sessions.recv_timeout(JOB_BOUND).unwrap()
    }
    #[test]
    fn discovery_crawler_offline_since_startup_keeps_its_catalog_pool() {
        let (scratch, h, id, rx) = fixture();
        h.api.disable_plugin(ID, false).unwrap();
        wait(&rx, false, 0);
        h.api.cancel_catalog(&id).unwrap();
        drop(h);
        // Nothing about the source was ever asked or cached.
        let plugins = scratch.path().join("workers");
        let h = Harness::new(&scratch.path().join("state"), Some(&plugins));
        let api = &h.api;
        let catalog = crawlable_catalog(scratch.path(), api, "https://gallery.example/night");
        let rows = api.discovery_state(&catalog).unwrap().pools;
        assert_eq!(rows.len(), 1, "{rows:?}");
        let row = &rows[0];
        assert!(row.from_catalog && !row.provider_available);
        assert_eq!(row.label, "From this catalog");
        assert!(row.summary.is_empty() && row.display_identity.is_empty());
        api.cancel_catalog(&catalog).unwrap();
    }
    #[test]
    fn discovery_pool_rows_describe_themselves_and_survive_an_offline_provider() {
        let (scratch, h, id, rx) = fixture();
        let api = &h.api;
        let url = "https://gallery.example/night/{query}";
        let saved = api
            .discovery_pools(&SavePools {
                filters: None,
                remove_id: None,
                session_id: id.clone(),
                revision: 0,
                pools: Some(vec![pool(url.into())]),
            })
            .unwrap();
        let row = &saved.pools[0];
        assert_eq!(row.label, "gallery.example · night");
        assert_eq!(row.display_identity, url);
        assert_eq!(row.summary, "follows \"next page\" links · all");
        assert!(row.uses_query && row.provider_available);
        // The same source in a catalog is described the same way.
        let catalog = crawlable_catalog(scratch.path(), api, url);
        let rows = api.discovery_state(&catalog).unwrap().pools;
        assert_eq!(rows.len(), 2, "{rows:?}");
        let derived = &rows[1];
        assert!(derived.from_catalog && !derived.pool.enabled);
        let described = |row: &PoolRow| {
            [&row.label, &row.summary, &row.display_identity].map(ToOwned::to_owned)
        };
        assert_eq!(described(derived), described(row));
        assert!(derived.uses_query && derived.provider_available);

        api.disable_plugin(ID, false).unwrap();
        wait(&rx, false, 0);
        let offline = api.discovery_state(&catalog).unwrap().pools;
        assert_eq!(offline.len(), 2);
        for (before, after) in rows.iter().zip(&offline) {
            assert!(!after.provider_available);
            assert_eq!(
                PoolRow {
                    provider_available: true,
                    ..after.clone()
                },
                *before
            );
        }
        for id in [&id, &catalog] {
            api.cancel_catalog(id).unwrap();
        }
    }
    #[test]
    fn discovery_target_fit_keeps_the_frame_until_it_finishes() {
        let (_scratch, h, id, point_key, _rx) = target_fixture();
        let api = &h.api;
        let target_id = api
            .target_open(&TargetOpen {
                session_id: id.clone(),
                point_key,
                space: None,
            })
            .unwrap()
            .target_id;
        let update = |frame_revision, sampler: &str| {
            api.target_update_axes(&TargetUpdateAxes {
                session_id: id.clone(),
                target_id: target_id.clone(),
                frame_revision,
                axes: TargetAxes {
                    sampler: sampler.into(),
                    ..Default::default()
                },
            })
        };
        let poll = |fit_id: &str| {
            api.target_fit(&TargetFit {
                session_id: id.clone(),
                target_id: target_id.clone(),
                fit_id: fit_id.into(),
            })
        };
        let started = update(1, "UMAP").unwrap();
        assert_eq!(started.frame_revision, 1);
        assert_eq!(started.fit.unwrap().expected_frame_revision, 2);
        let running = poll("fit").unwrap();
        assert_eq!((running.frame_revision, running.fit.is_some()), (1, true));
        // Picking the accepted sampler again cancels the fit.
        let cancelled = update(1, "").unwrap();
        assert_eq!((cancelled.frame_revision, cancelled.fit), (1, None));
        assert!(poll("other").unwrap_err().contains("Stale target fit"));
        update(1, "UMAP").unwrap();
        let finished = poll("finished").unwrap();
        assert_eq!((finished.frame_revision, finished.fit), (2, None));
        // The host replays the fitted frame into a restarted worker.
        api.restart_plugin("builtin:axes").unwrap();
        let next = update(2, "PCA").unwrap();
        assert_eq!(next.frame_revision, 3);
        let samplers: Vec<_> = next.recipe.frames.iter().map(|f| &*f.sampler).collect();
        assert_eq!(samplers, ["", "UMAP", "PCA"]);
        api.cancel_catalog(&id).unwrap();
    }

    #[test]
    fn discovery_shared_filters_persist_without_pools_and_filter_only_save_keeps_pools() {
        let (_scratch, h, id, _rx) = fixture();
        let api = &h.api;

        // 1. Persisting shared filters works even with zero saved pools.
        let custom = DiscoveryFilters {
            image_short_side: 2048,
            video_short_side: 2160,
            min_megapixels: 1.004,
        };
        let empty_saved = api
            .discovery_pools(&SavePools {
                remove_id: None,
                filters: Some(custom),
                session_id: id.clone(),
                revision: 0,
                pools: None,
            })
            .unwrap();
        assert_eq!(empty_saved.revision, 1);
        assert!(empty_saved.pools.is_empty());
        assert_eq!(empty_saved.filters, custom);
        assert_eq!(api.discovery_state(&id).unwrap().filters, custom);

        // 2. Adding pools with differing legacy configs and disabling the first pool
        //    never causes host-owned `filters` to drift.
        let mut p1 = pool("https://gallery.example/one".into());
        p1.entry.entry_id = "p1".into();
        p1.entry
            .config
            .insert("min_megapixels".into(), ControlValue::Number(1.0));
        let mut p2 = pool("https://gallery.example/two".into());
        p2.entry.entry_id = "p2".into();
        p2.entry
            .config
            .insert("min_megapixels".into(), ControlValue::Number(4.0));
        let saved = api
            .discovery_pools(&SavePools {
                remove_id: None,
                filters: None,
                session_id: id.clone(),
                revision: 1,
                pools: Some(vec![p1.clone(), p2.clone()]),
            })
            .unwrap();
        assert_eq!(saved.filters, custom);
        assert_eq!(saved.pools.len(), 2);

        // 3. Filter-only save (`pools: None`) updates filters without touching pool membership.
        let updated = DiscoveryFilters {
            image_short_side: 3072,
            video_short_side: 4320,
            min_megapixels: 6.0,
        };
        let filters_only = api
            .discovery_pools(&SavePools {
                remove_id: None,
                filters: Some(updated),
                session_id: id.clone(),
                revision: saved.revision,
                pools: None,
            })
            .unwrap();
        assert_eq!(filters_only.filters, updated);
        assert_eq!(filters_only.pools.len(), 2);
        assert_eq!(filters_only.pools[0].pool.entry.entry_id, "p1");
        assert_eq!(filters_only.pools[1].pool.entry.entry_id, "p2");

        p1.enabled = false;
        let toggled = api
            .discovery_pools(&SavePools {
                remove_id: None,
                filters: None,
                session_id: id.clone(),
                revision: filters_only.revision,
                pools: Some(vec![p1, p2]),
            })
            .unwrap();
        assert_eq!(toggled.filters, updated);
        assert_eq!(api.discovery_state(&id).unwrap().filters, updated);
        api.cancel_catalog(&id).unwrap();
    }

    #[test]
    fn discovery_first_legacy_toggle_migrates_from_saved_snapshot() {
        let (scratch, h, id, _rx) = fixture();
        let api = &h.api;

        let mut p1 = pool("https://gallery.example/one".into());
        p1.entry.entry_id = "p1".into();
        p1.entry
            .config
            .insert("min_short_side".into(), ControlValue::Number(1024.0));
        p1.entry
            .config
            .insert("min_video_short_side".into(), ControlValue::Number(720.0));
        p1.entry
            .config
            .insert("min_megapixels".into(), ControlValue::Number(1.0));
        let mut p2 = pool("https://gallery.example/two".into());
        p2.entry.entry_id = "p2".into();
        p2.entry
            .config
            .insert("min_short_side".into(), ControlValue::Number(2048.0));
        p2.entry
            .config
            .insert("min_video_short_side".into(), ControlValue::Number(2160.0));
        p2.entry
            .config
            .insert("min_megapixels".into(), ControlValue::Number(4.0));

        // Write a legacy pools.json that predates the top-level `filters` field.
        let pools_path = scratch.path().join("state/discovery/pools.json");
        fs::create_dir_all(pools_path.parent().unwrap()).unwrap();
        let legacy_json = serde_json::json!({
            "revision": 3,
            "pools": [p1, p2],
        });
        fs::write(&pools_path, serde_json::to_vec(&legacy_json).unwrap()).unwrap();

        // State reports p1's filters.
        let before = api.discovery_state(&id).unwrap();
        assert_eq!(before.filters.image_short_side, 1024);
        assert_eq!(before.filters.video_short_side, 720);
        assert_eq!(before.filters.min_megapixels, 1.0);

        // Disabling p1 without passing `filters` must migrate from the saved snapshot (p1),
        // not jump to p2's 2048 / 2160 / 4.0 values.
        p1.enabled = false;
        let after = api
            .discovery_pools(&SavePools {
                remove_id: None,
                filters: None,
                session_id: id.clone(),
                revision: 3,
                pools: Some(vec![p1, p2]),
            })
            .unwrap();
        assert_eq!(after.filters.image_short_side, 1024);
        assert_eq!(after.filters.video_short_side, 720);
        assert_eq!(after.filters.min_megapixels, 1.0);
        api.cancel_catalog(&id).unwrap();
    }
}
