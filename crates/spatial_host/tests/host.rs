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
use spatial_api::{
    CatalogStreamEvent, ControlValues, PluginPreviewOp, PluginPreviewRequest, ProjectionRequest,
    SpatialApiClient, CAPABILITY_PANEL_V2,
};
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
                        .any(|point| point.path == image.to_string_lossy());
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
    use spatial_host::supervisor::{CallOptions, ReadGrant, Supervisor};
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
                PLUGIN_HELLO => reply(
                    &mut socket,
                    &request,
                    json!({"protocol_version":1,"plugin_version":"1.0.0"}),
                ),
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
