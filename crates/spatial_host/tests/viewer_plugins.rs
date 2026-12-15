use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, OnceLock,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use reqwest::blocking::Client;
use reqwest::{Method, StatusCode};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use spatial_api::{
    CatalogStreamEvent, PluginRuntimeKind, PluginStatus, ProjectionRequest, SpatialApiClient,
    ViewerModulesListResponse, ARTIFACT_SHA256_HEADER, AUTH_TOKEN_HEADER, CAPABILITY_PANEL_V2,
    CAPABILITY_REACTIVE_SESSIONS_V1, CAPABILITY_RESOURCE_SCHEDULER_V1,
    CAPABILITY_SESSION_SETTLEMENT, CAPABILITY_VIEWER_PLUGINS_V1, MAX_VIEWER_ARTIFACT_BYTES,
};
use spatial_host::server::Host;
use tiny_http::Server;

const TOKEN: &str = "viewer-plugins-test-token";
const MINIMAP_ID: &str = "builtin:spatial-minimap";
const INSPECTOR_ID: &str = "builtin:catalog-inspector";

const MINIMAP_MANIFEST: &str = include_str!("../../../plugins/spatial-minimap/spatial-plugin.toml");
const MINIMAP_WASM: &[u8] =
    include_bytes!("../../../plugins/spatial-minimap/viewer/spatial-minimap.wasm");
const INSPECTOR_MANIFEST: &str =
    include_str!("../../../plugins/catalog-inspector/spatial-plugin.toml");
const INSPECTOR_WASM: &[u8] =
    include_bytes!("../../../plugins/catalog-inspector/viewer/catalog-lens.wasm");

struct Harness {
    url: String,
    client: Client,
    api: SpatialApiClient,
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

    fn authorized(&self, method: Method, path: &str) -> reqwest::blocking::RequestBuilder {
        self.client
            .request(method, format!("{}{path}", self.url))
            .header(AUTH_TOKEN_HEADER, TOKEN)
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        self.server.unblock();
        self.thread.take().unwrap().join().unwrap();
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn install_bundled_minimap(plugins_dir: &Path) {
    let dir = plugins_dir.join("spatial-minimap");
    fs::create_dir_all(dir.join("viewer")).unwrap();
    fs::write(dir.join("spatial-plugin.toml"), MINIMAP_MANIFEST).unwrap();
    fs::write(dir.join("viewer/spatial-minimap.wasm"), MINIMAP_WASM).unwrap();
}

fn ensure_inspector_binary() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let profile_dir = Path::new(env!("CARGO_BIN_EXE_spatial_host"))
            .parent()
            .unwrap();
        let filename = format!(
            "spatial-plugin-catalog-inspector{}",
            std::env::consts::EXE_SUFFIX
        );
        let target = profile_dir.join(&filename);
        if target.is_file() {
            return target;
        }
        let mut cargo = Command::new(env!("CARGO"));
        cargo
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .args([
                "build",
                "--locked",
                "-p",
                "spatial-plugin-catalog-inspector",
            ])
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

fn install_bundled_inspector(plugins_dir: &Path) {
    let bin = ensure_inspector_binary();
    let dir = plugins_dir.join("catalog-inspector");
    fs::create_dir_all(dir.join("viewer")).unwrap();
    fs::write(dir.join("spatial-plugin.toml"), INSPECTOR_MANIFEST).unwrap();
    fs::write(dir.join("viewer/catalog-lens.wasm"), INSPECTOR_WASM).unwrap();
    let dest = dir.join(format!(
        "spatial-plugin-catalog-inspector{}",
        std::env::consts::EXE_SUFFIX
    ));
    fs::copy(bin, dest).unwrap();
}

#[test]
fn health_advertises_viewer_plugins_scheduler_and_reactive_capabilities() {
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    fs::create_dir(&plugins).unwrap();
    let harness = Harness::new(&scratch.path().join("state"), Some(&plugins));

    let health = harness.api.health().unwrap();
    for cap in [
        CAPABILITY_VIEWER_PLUGINS_V1,
        CAPABILITY_RESOURCE_SCHEDULER_V1,
        CAPABILITY_REACTIVE_SESSIONS_V1,
    ] {
        assert!(
            health.capabilities.iter().any(|existing| existing == cap),
            "missing capability {cap} in {:?}",
            health.capabilities
        );
    }
}

#[test]
fn viewer_plugins_list_etag_artifact_and_workerless_wasm_lifecycle() {
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    install_bundled_minimap(&plugins);
    let harness = Harness::new(&scratch.path().join("state"), Some(&plugins));
    let expected_sha = sha256_hex(MINIMAP_WASM);

    // Starts disabled by default_enabled = false; artifact is not exposed.
    let initial = harness.api.list_viewer_modules(None).unwrap().unwrap();
    assert!(initial.modules.is_empty());
    assert!(initial.errors.is_empty());
    let disabled_art = harness
        .authorized(
            Method::GET,
            &format!("/viewer-plugins/artifacts/{expected_sha}"),
        )
        .send()
        .unwrap();
    assert_eq!(disabled_art.status(), StatusCode::NOT_FOUND);

    // Enable worker-less `runtime = "wasm"` plugin without spawning any subprocess.
    let enabled = harness.api.enable_plugin(MINIMAP_ID).unwrap();
    let summary = enabled
        .plugins
        .iter()
        .find(|p| p.id == MINIMAP_ID)
        .expect("minimap summary");
    assert!(summary.enabled);
    assert_eq!(summary.status, PluginStatus::Running);
    assert_eq!(summary.runtime, PluginRuntimeKind::Wasm);
    assert_eq!(summary.viewer_modules.len(), 1);
    assert_eq!(summary.viewer_modules[0].id, "minimap");
    assert_eq!(summary.viewer_modules[0].error, None);

    // GET /viewer-plugins returns Cache-Control: no-store, strong ETag, and module descriptor.
    let raw_list = harness
        .authorized(Method::GET, "/viewer-plugins")
        .send()
        .unwrap();
    assert_eq!(raw_list.status(), StatusCode::OK);
    assert_eq!(
        raw_list
            .headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let etag = raw_list
        .headers()
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .unwrap()
        .to_owned();
    let list: ViewerModulesListResponse = raw_list.json().unwrap();
    assert!(list.rev > initial.rev);
    assert_eq!(list.modules.len(), 1);
    assert!(list.errors.is_empty());
    let module = &list.modules[0];
    assert_eq!(module.plugin_id, MINIMAP_ID);
    assert_eq!(module.qualified_id, "spatial-minimap::minimap");
    assert_eq!(module.plugin_runtime, PluginRuntimeKind::Wasm);
    assert_eq!(module.sha256, expected_sha);
    assert_eq!(
        module.artifact_url,
        format!("/viewer-plugins/artifacts/{expected_sha}")
    );

    // Conditional GET with matching ETag returns 304 Not Modified.
    let not_modified = harness
        .authorized(Method::GET, "/viewer-plugins")
        .header("If-None-Match", &etag)
        .send()
        .unwrap();
    assert_eq!(not_modified.status(), StatusCode::NOT_MODIFIED);
    assert!(not_modified.bytes().unwrap().is_empty());
    assert!(harness
        .api
        .list_viewer_modules(Some(list.rev))
        .unwrap()
        .is_none());

    // Regression (Blocker #2): read-only GET /plugins must NOT bump plugins_rev or invalidate ETag.
    let _ = harness.api.list_plugins().unwrap();
    let raw_plugins = harness.authorized(Method::GET, "/plugins").send().unwrap();
    assert_eq!(raw_plugins.status(), StatusCode::OK);
    let still_not_modified = harness
        .authorized(Method::GET, "/viewer-plugins")
        .header("If-None-Match", &etag)
        .send()
        .unwrap();
    assert_eq!(still_not_modified.status(), StatusCode::NOT_MODIFIED);
    assert!(harness
        .api
        .list_viewer_modules(Some(list.rev))
        .unwrap()
        .is_none());

    // Download artifact and verify headers, immutable caching, 304, and exact bytes.
    let artifact_resp = harness
        .authorized(Method::GET, &module.artifact_url)
        .send()
        .unwrap();
    assert_eq!(artifact_resp.status(), StatusCode::OK);
    assert_eq!(
        artifact_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("application/wasm")
    );
    assert_eq!(
        artifact_resp
            .headers()
            .get(ARTIFACT_SHA256_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some(expected_sha.as_str())
    );
    assert_eq!(
        artifact_resp
            .headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("private, max-age=31536000, immutable")
    );
    let art_etag = artifact_resp
        .headers()
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .unwrap()
        .to_owned();
    let bytes = artifact_resp.bytes().unwrap();
    assert_eq!(bytes.as_ref(), MINIMAP_WASM);

    let via_client = harness
        .api
        .fetch_viewer_artifact(&expected_sha, MAX_VIEWER_ARTIFACT_BYTES)
        .unwrap();
    assert_eq!(via_client, MINIMAP_WASM);

    let art_304 = harness
        .authorized(Method::GET, &module.artifact_url)
        .header("If-None-Match", &art_etag)
        .send()
        .unwrap();
    assert_eq!(art_304.status(), StatusCode::NOT_MODIFIED);

    // Invalid and unknown digests fail closed.
    let bad_hex = harness
        .authorized(Method::GET, "/viewer-plugins/artifacts/not-a-sha")
        .send()
        .unwrap();
    assert_eq!(bad_hex.status(), StatusCode::BAD_REQUEST);
    let unknown_hex = harness
        .authorized(
            Method::GET,
            &format!("/viewer-plugins/artifacts/{}", "0".repeat(64)),
        )
        .send()
        .unwrap();
    assert_eq!(unknown_hex.status(), StatusCode::NOT_FOUND);

    // Restarting a wasm plugin keeps it Running and invalidates the viewer-module cache ETag.
    let restarted = harness.api.restart_plugin(MINIMAP_ID).unwrap();
    let restarted_summary = restarted
        .plugins
        .iter()
        .find(|p| p.id == MINIMAP_ID)
        .unwrap();
    assert_eq!(restarted_summary.status, PluginStatus::Running);
    let refreshed = harness
        .api
        .list_viewer_modules(Some(list.rev))
        .unwrap()
        .expect("restart must bump viewer plugins rev");
    assert!(refreshed.rev > list.rev);

    // Disabling invalidates cache and hides the artifact immediately.
    let disabled = harness.api.disable_plugin(MINIMAP_ID, false).unwrap();
    let disabled_summary = disabled
        .plugins
        .iter()
        .find(|p| p.id == MINIMAP_ID)
        .unwrap();
    assert_eq!(disabled_summary.status, PluginStatus::Disabled);
    let after_disable = harness
        .api
        .list_viewer_modules(Some(refreshed.rev))
        .unwrap()
        .expect("disable must bump viewer plugins rev");
    assert!(after_disable.modules.is_empty());
    let gone = harness
        .authorized(Method::GET, &module.artifact_url)
        .send()
        .unwrap();
    assert_eq!(gone.status(), StatusCode::NOT_FOUND);
}

#[test]
fn the_bundled_image_morph_is_offered_once_it_is_enabled() {
    check_bundled_panel("image-morph", "viewer:morph");
}

#[test]
fn the_scenery_panel_is_opt_in_and_needs_no_catalog_access() {
    check_bundled_panel("scenery", "viewer:scenery");
}

fn check_bundled_panel(name: &str, permission: &str) {
    let id = format!("builtin:{name}");
    let scratch = tempfile::tempdir().unwrap();
    let bundled = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../plugins")
        .join(name);
    let plugins = scratch.path().join("plugins");
    let installed = plugins.join(name);
    fs::create_dir_all(installed.join("viewer")).unwrap();
    for file in ["spatial-plugin.toml", &format!("viewer/{name}.wasm")] {
        fs::copy(bundled.join(file), installed.join(file)).unwrap();
    }
    let harness = Harness::new(&scratch.path().join("state"), Some(&plugins));

    let initial = harness.api.list_viewer_modules(None).unwrap().unwrap();
    assert!(initial.modules.is_empty() && initial.errors.is_empty());
    let enabled = harness.api.enable_plugin(&id).unwrap();
    let summary = enabled.plugins.iter().find(|p| p.id == id).unwrap();
    assert_eq!(summary.status, PluginStatus::Running, "{summary:?}");
    let list = harness.api.list_viewer_modules(None).unwrap().unwrap();
    assert!(list.errors.is_empty());
    let permissions = &list.modules[0].permissions;
    assert!(permissions.contains(&permission.to_owned()));
    // It needs to know nothing about what is in the catalog.
    assert!(!permissions.contains(&"viewer:scene_read".to_owned()));
}

#[test]
fn tampered_and_invalid_viewer_artifacts_are_rejected_and_reported() {
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");

    // 1. A plugin with an invalid .wasm reports a load error on /viewer-plugins and /plugins.
    let bad_dir = plugins.join("bad-mod");
    fs::create_dir_all(bad_dir.join("viewer")).unwrap();
    let garbage = b"not a valid wasm component";
    let garbage_sha = sha256_hex(garbage);
    fs::write(bad_dir.join("viewer/bad.wasm"), garbage).unwrap();
    fs::write(
        bad_dir.join("spatial-plugin.toml"),
        format!(
            r#"schema_version = 1
id = "bad-mod"
name = "Bad Mod"
version = "0.1.0"
host_api = "^1"
runtime = "wasm"
default_enabled = true

[[viewer_modules]]
id = "broken"
label = "Broken"
path = "viewer/bad.wasm"
sha256 = "{garbage_sha}"
wit_world = "spatial:viewer/plugin@1.0.0"
surfaces = ["ui"]

[permissions]
viewer_ui = true
"#
        ),
    )
    .unwrap();

    // 2. A valid plugin whose .wasm is tampered on disk after caching must fail live verification.
    install_bundled_minimap(&plugins);
    let harness = Harness::new(&scratch.path().join("state"), Some(&plugins));
    let expected_sha = sha256_hex(MINIMAP_WASM);
    harness.api.enable_plugin(MINIMAP_ID).unwrap();

    let list = harness.api.list_viewer_modules(None).unwrap().unwrap();
    assert_eq!(list.modules.len(), 1);
    assert_eq!(list.errors.len(), 1);
    assert_eq!(list.errors[0].plugin_id, "builtin:bad-mod");
    assert_eq!(list.errors[0].module_id, "broken");

    // Tamper with spatial-minimap.wasm on disk after the catalog snapshot is already cached.
    let minimap_path = plugins.join("spatial-minimap/viewer/spatial-minimap.wasm");
    let mut tampered = MINIMAP_WASM.to_vec();
    tampered[0] ^= 0xff;
    fs::write(&minimap_path, &tampered).unwrap();

    let tampered_resp = harness
        .authorized(
            Method::GET,
            &format!("/viewer-plugins/artifacts/{expected_sha}"),
        )
        .send()
        .unwrap();
    assert!(
        !tampered_resp.status().is_success(),
        "tampered artifact must never succeed, got {}",
        tampered_resp.status()
    );
}

fn write_tiny_png(path: &Path) {
    // Valid 1x1 RGB PNG.
    const PNG: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0c, b'I', b'D', b'A', b'T', 0x08, 0xd7, 0x63, 0xf8,
        0xcf, 0xc0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0, 0x00, 0x00, 0x00,
        0x00, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
    ];
    fs::write(path, PNG).unwrap();
}

#[test]
fn hybrid_catalog_inspector_scoped_proxy_enforces_allowlist_and_blocks_traversal() {
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    let media = scratch.path().join("media");
    fs::create_dir_all(&media).unwrap();
    write_tiny_png(&media.join("sample.png"));
    install_bundled_inspector(&plugins);
    let harness = Harness::new(&scratch.path().join("state"), Some(&plugins));
    let expected_sha = sha256_hex(INSPECTOR_WASM);

    harness.api.enable_plugin(INSPECTOR_ID).unwrap();

    // Wait for hybrid worker to reach Running while its viewer module is simultaneously listed.
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        let plugins_list = harness.api.list_plugins().unwrap();
        let entry = plugins_list
            .plugins
            .iter()
            .find(|p| p.id == INSPECTOR_ID)
            .unwrap();
        if entry.status == PluginStatus::Running {
            assert_eq!(entry.viewer_modules.len(), 1);
            assert_eq!(entry.viewer_modules[0].id, "catalog-lens");
            assert_eq!(entry.viewer_modules[0].error, None);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "inspector did not start: {entry:?}"
        );
        thread::sleep(Duration::from_millis(50));
    }

    // Open a live catalog session so /catalog/summary has an active catalog to summarize.
    let request = ProjectionRequest::new(100)
        .with_roots(vec![media.to_string_lossy().into_owned()])
        .with_client_capabilities(vec![
            CAPABILITY_PANEL_V2.into(),
            CAPABILITY_SESSION_SETTLEMENT.into(),
        ]);
    let mut total = 0;
    let mut settled = false;
    harness
        .api
        .stream_catalog(&request, |event| {
            match event {
                CatalogStreamEvent::Snapshot {
                    projection,
                    complete,
                    ..
                } => {
                    total = projection.total;
                    settled = complete;
                }
                CatalogStreamEvent::Delta {
                    total: update,
                    complete,
                    ..
                } => {
                    total = update.unwrap_or(total);
                    settled = complete.unwrap_or(settled);
                }
                _ => {}
            }
            !settled
        })
        .unwrap();
    assert!(settled, "catalog session did not settle");
    assert_eq!(total, 1);

    let list = harness.api.list_viewer_modules(None).unwrap().unwrap();
    assert_eq!(list.modules.len(), 1);
    assert_eq!(
        list.modules[0].qualified_id,
        "catalog-inspector::catalog-lens"
    );
    assert_eq!(list.modules[0].sha256, expected_sha);
    let downloaded = harness
        .api
        .fetch_viewer_artifact(&expected_sha, MAX_VIEWER_ARTIFACT_BYTES)
        .unwrap();
    assert_eq!(downloaded, INSPECTOR_WASM);

    // Allowlisted GET /catalog/summary succeeds through scoped proxy with Cache-Control: no-store.
    let ok = harness
        .authorized(
            Method::GET,
            "/viewer-plugins/proxy/catalog-inspector/catalog/summary",
        )
        .send()
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    assert_eq!(
        ok.headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let summary_json: Value = ok.json().unwrap();
    assert!(
        summary_json.is_object(),
        "unexpected summary: {summary_json}"
    );

    // SpatialApiClient::viewer_plugin_http_proxy succeeds end-to-end.
    let (status, text) = harness
        .api
        .viewer_plugin_http_proxy(
            "catalog-inspector",
            "GET",
            "/catalog/summary",
            None,
            256 * 1024,
        )
        .unwrap();
    assert_eq!(status, 200);
    assert!(serde_json::from_str::<Value>(&text).unwrap().is_object());

    // Route declared in http_routes (/records) but NOT in viewer_plugin_http is forbidden (403).
    let forbidden_route = harness
        .authorized(
            Method::GET,
            "/viewer-plugins/proxy/catalog-inspector/records",
        )
        .send()
        .unwrap();
    assert_eq!(forbidden_route.status(), StatusCode::FORBIDDEN);

    // Method not allowlisted for /catalog/summary is forbidden (403).
    let forbidden_method = harness
        .authorized(
            Method::POST,
            "/viewer-plugins/proxy/catalog-inspector/catalog/summary",
        )
        .json(&json!({}))
        .send()
        .unwrap();
    assert_eq!(forbidden_method.status(), StatusCode::FORBIDDEN);

    // Raw HTTP path traversal, percent-encoded dot/slash, backslash, dot-segment, and double-slash
    // (sent over raw TCP so client URL normalization cannot hide them) are rejected with 400.
    let addr = harness.url.strip_prefix("http://").unwrap();
    for evil in [
        "/viewer-plugins/proxy/catalog-inspector/catalog/summary/../records",
        "/viewer-plugins/proxy/catalog-inspector/catalog/summary/%2e%2e/records",
        "/viewer-plugins/proxy/catalog-inspector/catalog/summary/%2frecords",
        "/viewer-plugins/proxy/catalog-inspector/catalog/summary\\records",
        "/viewer-plugins/proxy/catalog-inspector//catalog/summary",
        "/viewer-plugins/proxy/catalog-inspector/catalog/./summary",
    ] {
        use std::io::{BufRead, BufReader, Write};
        let mut tcp = std::net::TcpStream::connect(addr).unwrap();
        write!(
            tcp,
            "GET {evil} HTTP/1.1\r\nHost: {addr}\r\n{AUTH_TOKEN_HEADER}: {TOKEN}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut status_line = String::new();
        BufReader::new(tcp).read_line(&mut status_line).unwrap();
        assert!(
            status_line.starts_with("HTTP/1.1 400"),
            "expected 400 for raw evil proxy path {evil}, got {status_line:?}"
        );
    }

    // Unknown/cross-alias proxy call is rejected (404).
    let cross_alias = harness
        .authorized(
            Method::GET,
            "/viewer-plugins/proxy/other-plugin/catalog/summary",
        )
        .send()
        .unwrap();
    assert_eq!(cross_alias.status(), StatusCode::NOT_FOUND);

    // Disabling the plugin shuts off scoped proxy immediately.
    harness.api.disable_plugin(INSPECTOR_ID, false).unwrap();
    let after_disable = harness
        .authorized(
            Method::GET,
            "/viewer-plugins/proxy/catalog-inspector/catalog/summary",
        )
        .send()
        .unwrap();
    assert_eq!(after_disable.status(), StatusCode::NOT_FOUND);
}

#[cfg(unix)]
mod unix_worker {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::io::FromRawFd;
    use std::os::unix::net::UnixStream;

    use spatial_api::ActionExecuteRequest;
    use spatial_plugin_protocol::content::methods::*;
    use spatial_plugin_protocol::{
        read_frame, write_json_rpc, FrameKind, MemoryBudget, RpcMessage, RpcRequest, RpcResponse,
    };

    fn reply(socket: &mut UnixStream, req: &RpcRequest, value: Value) {
        write_json_rpc(
            socket,
            &RpcMessage::Response(RpcResponse::ok(req.id.clone(), value)),
        )
        .unwrap();
    }

    fn write_launcher(plugin_dir: &Path) {
        let exe = std::env::current_exe().unwrap();
        let escaped = exe.to_str().unwrap().replace('\'', "'\"'\"'");
        let path = plugin_dir.join("worker");
        fs::write(
            &path,
            format!(
                "#!/bin/sh\nexec '{escaped}' --exact unix_worker::action_and_panel_worker --nocapture\n"
            ),
        )
        .unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }

    #[test]
    fn action_and_panel_worker() {
        let Ok(raw) = std::env::var("SPATIAL_HOST_FD") else {
            return;
        };
        let mut socket = unsafe { UnixStream::from_raw_fd(raw.parse().unwrap()) };
        let budget = MemoryBudget::default_plugin();
        while let Ok(Some(frame)) = read_frame(&mut socket, Some(&budget)) {
            if frame.kind != FrameKind::JsonRpc {
                continue;
            }
            let Ok(RpcMessage::Request(req)) = frame.decode_json_rpc() else {
                continue;
            };
            match req.method.as_str() {
                PLUGIN_HELLO => reply(
                    &mut socket,
                    &req,
                    json!({
                        "protocol_version": 1,
                        "plugin_version": "1.0.0",
                        "capabilities": ["action", "config_panel"],
                    }),
                ),
                PLUGIN_CONFIGURE => reply(&mut socket, &req, Value::Null),
                PLUGIN_CONFIG_PANEL => reply(
                    &mut socket,
                    &req,
                    json!({
                        "title": "Dynamic Worker Settings",
                        "summary": "Configured dynamically",
                        "widgets": [{
                            "kind": "text",
                            "id": "model",
                            "label": "Model",
                            "value": "fast-v1",
                            "submits": false,
                            "persist": "view"
                        }]
                    }),
                ),
                PLUGIN_HEALTH => reply(&mut socket, &req, json!({"ok": true})),
                ACTION_LIST => reply(
                    &mut socket,
                    &req,
                    json!({
                        "actions": [
                            {"id": "allowed_act", "label": "Allowed", "scope": "space", "effects": ["toast"]},
                            {"id": "secret_act", "label": "Secret", "scope": "space", "effects": ["toast"]},
                        ]
                    }),
                ),
                ACTION_EXECUTE => {
                    let action_id = req.params["action_id"].as_str().unwrap_or("");
                    reply(
                        &mut socket,
                        &req,
                        json!({
                            "effects": [{
                                "kind": "toast",
                                "message": format!("ran {action_id}"),
                            }],
                            "state": {
                                "job_id": format!("job-{action_id}"),
                                "status": "completed",
                                "message": format!("ran {action_id}"),
                            },
                        }),
                    );
                }
                HTTP_HANDLE => {
                    reply(
                        &mut socket,
                        &req,
                        json!(spatial_plugin_protocol::HttpResponse {
                            status: 200,
                            body: spatial_plugin_protocol::HttpBody::Json(
                                json!({"echo": req.params["body"]}),
                            ),
                        }),
                    );
                }
                PLUGIN_SHUTDOWN => {
                    reply(&mut socket, &req, Value::Null);
                    break;
                }
                _ => reply(&mut socket, &req, Value::Null),
            }
        }
    }

    #[test]
    fn action_execute_viewer_module_allowlist_and_dynamic_config_panel() {
        let scratch = tempfile::tempdir().unwrap();
        let plugins = scratch.path().join("plugins");
        let dir = plugins.join("demo");
        fs::create_dir_all(dir.join("viewer")).unwrap();
        let wasm_sha = sha256_hex(MINIMAP_WASM);
        fs::write(dir.join("viewer/panel.wasm"), MINIMAP_WASM).unwrap();
        fs::write(
            dir.join("spatial-plugin.toml"),
            format!(
                r#"schema_version = 1
id = "demo"
name = "Demo Hybrid"
version = "1.0.0"
host_api = "^1"
runtime = "rust"
entry = "worker"
default_enabled = true

[[http_routes]]
prefix = "/echo"
methods = ["POST"]

[[actions]]
id = "allowed_act"
label = "Allowed"
scope = "space"
effects = ["toast"]

[[actions]]
id = "secret_act"
label = "Secret"
scope = "space"
effects = ["toast"]

[[viewer_modules]]
id = "panel"
label = "Demo Panel"
path = "viewer/panel.wasm"
sha256 = "{wasm_sha}"
wit_world = "spatial:viewer/plugin@1.0.0"
surfaces = ["ui"]

[permissions]
viewer_ui = true
viewer_dispatch_actions = ["allowed_act"]
viewer_plugin_http = [
    {{ prefix = "/echo", methods = ["POST"] }},
]
"#
            ),
        )
        .unwrap();
        write_launcher(&dir);

        let harness = Harness::new(&scratch.path().join("state"), Some(&plugins));

        // Wait for worker ready AND dynamic plugin.config_panel to populate PluginSummary.
        let deadline = Instant::now() + Duration::from_secs(8);
        loop {
            let list = harness.api.list_plugins().unwrap();
            let demo = list
                .plugins
                .iter()
                .find(|p| p.id == "builtin:demo")
                .unwrap();
            if demo.status == PluginStatus::Running
                && demo
                    .config_panel
                    .as_ref()
                    .is_some_and(|panel| panel.title == "Dynamic Worker Settings")
            {
                assert_eq!(demo.viewer_modules.len(), 1);
                assert_eq!(demo.viewer_modules[0].id, "panel");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "demo worker / dynamic config panel did not settle: {demo:?}"
            );
            thread::sleep(Duration::from_millis(40));
        }

        // Direct user/host action dispatch (no viewer_module_id) runs both actions.
        let direct_secret = harness
            .api
            .execute_action(&ActionExecuteRequest {
                action_id: "demo::secret_act".into(),
                point_keys: Vec::new(),
                session_id: None,
                current_entries: Vec::new(),
                download_directory: None,
                value: None,
                space_position: None,
            })
            .unwrap();
        assert!(!direct_secret.effects.is_empty());

        // Allowlisted action via viewer_module_id body succeeds.
        let allowed_body = harness
            .authorized(Method::POST, "/items/action")
            .json(&json!({
                "action_id": "demo::allowed_act",
                "point_keys": [],
                "viewer_module_id": "demo::panel",
            }))
            .send()
            .unwrap();
        assert_eq!(allowed_body.status(), StatusCode::OK);

        // Allowlisted action via X-Spatial-Viewer-Module header succeeds.
        let allowed_header = harness
            .authorized(Method::POST, "/items/action")
            .header("X-Spatial-Viewer-Module", "demo::panel")
            .json(&json!({
                "action_id": "demo::allowed_act",
                "point_keys": [],
            }))
            .send()
            .unwrap();
        assert_eq!(allowed_header.status(), StatusCode::OK);

        // Allowlisted action via matching header AND body succeeds.
        let matching_both = harness
            .authorized(Method::POST, "/items/action")
            .header("X-Spatial-Viewer-Module", "demo::panel")
            .json(&json!({
                "action_id": "demo::allowed_act",
                "point_keys": [],
                "viewer_module_id": "demo::panel",
            }))
            .send()
            .unwrap();
        assert_eq!(matching_both.status(), StatusCode::OK);

        // Regression (Blocker #1): duplicate X-Spatial-Viewer-Module headers must fail closed (403)
        // even when targeting an action that would otherwise be allowed or secret.
        let addr = harness.url.strip_prefix("http://").unwrap();
        for action_id in ["demo::secret_act", "demo::allowed_act"] {
            use std::io::{BufRead, BufReader, Write};
            let body = serde_json::to_string(&json!({
                "action_id": action_id,
                "point_keys": [],
            }))
            .unwrap();
            let mut tcp = std::net::TcpStream::connect(addr).unwrap();
            write!(
                tcp,
                "POST /items/action HTTP/1.1\r\n\
                 Host: {addr}\r\n\
                 {AUTH_TOKEN_HEADER}: {TOKEN}\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 X-Spatial-Viewer-Module: demo::panel\r\n\
                 X-Spatial-Viewer-Module: demo::panel\r\n\
                 Connection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            let mut status_line = String::new();
            BufReader::new(tcp).read_line(&mut status_line).unwrap();
            assert!(
                status_line.starts_with("HTTP/1.1 403"),
                "duplicate X-Spatial-Viewer-Module headers for {action_id} must return 403, got {status_line:?}"
            );
        }

        // Regression (Blocker #1): mismatched X-Spatial-Viewer-Module header vs JSON body
        // viewer_module_id must fail closed (403).
        for (hdr, body_mod) in [
            ("demo::panel", "other::panel"),
            ("other::panel", "demo::panel"),
            ("demo::panel", ""),
        ] {
            let mismatch = harness
                .authorized(Method::POST, "/items/action")
                .header("X-Spatial-Viewer-Module", hdr)
                .json(&json!({
                    "action_id": "demo::allowed_act",
                    "point_keys": [],
                    "viewer_module_id": body_mod,
                }))
                .send()
                .unwrap();
            assert_eq!(
                mismatch.status(),
                StatusCode::FORBIDDEN,
                "header={hdr:?} body={body_mod:?} mismatch must return 403"
            );
        }

        // Regression (Should #4): handle_viewer_proxy distinguishes 400 (malformed JSON / invalid UTF-8)
        // from 413 (body exceeding 256 KiB).
        let valid_proxy = harness
            .authorized(Method::POST, "/viewer-plugins/proxy/demo/echo")
            .header("Content-Type", "application/json")
            .body(r#"{"ok":true}"#)
            .send()
            .unwrap();
        assert_eq!(valid_proxy.status(), StatusCode::OK);

        let bad_json = harness
            .authorized(Method::POST, "/viewer-plugins/proxy/demo/echo")
            .header("Content-Type", "application/json")
            .body("{not valid json")
            .send()
            .unwrap();
        assert_eq!(
            bad_json.status(),
            StatusCode::BAD_REQUEST,
            "malformed JSON proxy body must return 400"
        );

        let bad_utf8 = harness
            .authorized(Method::POST, "/viewer-plugins/proxy/demo/echo")
            .header("Content-Type", "application/json")
            .body(vec![0xffu8, 0xfe, 0xfd])
            .send()
            .unwrap();
        assert_eq!(
            bad_utf8.status(),
            StatusCode::BAD_REQUEST,
            "invalid UTF-8 JSON proxy body must return 400"
        );

        let too_large = harness
            .authorized(Method::POST, "/viewer-plugins/proxy/demo/echo")
            .header("Content-Type", "application/json")
            .body(format!("{{\"blob\":\"{}\"}}", "x".repeat(260 * 1024)))
            .send()
            .unwrap();
        assert_eq!(
            too_large.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "oversized proxy body (>256 KiB) must return 413"
        );

        // Undeclared action for demo::panel is rejected with 403 Forbidden.
        let forbidden_action = harness
            .authorized(Method::POST, "/items/action")
            .json(&json!({
                "action_id": "demo::secret_act",
                "point_keys": [],
                "viewer_module_id": "demo::panel",
            }))
            .send()
            .unwrap();
        assert_eq!(forbidden_action.status(), StatusCode::FORBIDDEN);

        // Cross-plugin, unknown, or unqualified viewer_module_id is rejected with 403 Forbidden.
        for bad_module in ["other::panel", "demo::ghost", "panel"] {
            let resp = harness
                .authorized(Method::POST, "/items/action")
                .json(&json!({
                    "action_id": "demo::allowed_act",
                    "point_keys": [],
                    "viewer_module_id": bad_module,
                }))
                .send()
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "expected 403 for bad viewer_module_id={bad_module}"
            );
        }
    }
}
