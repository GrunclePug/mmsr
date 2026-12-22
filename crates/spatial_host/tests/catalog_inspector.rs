use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use percent_encoding::{utf8_percent_encode, NON_ALPHANUMERIC};
use reqwest::blocking::{Client, RequestBuilder, Response};
use reqwest::{Method, StatusCode};
use serde_json::{json, Value};
use spatial_api::{
    CatalogStreamEvent, ControlValue, ProjectionRequest, SpatialApiClient, AUTH_TOKEN_HEADER,
    CAPABILITY_PANEL_V2, CAPABILITY_SESSION_SETTLEMENT,
};
use spatial_plugin_protocol::{
    CanonicalPluginId, PluginManifest, PluginsConfig, MAX_CATALOG_SNAPSHOT_ITEMS,
};
use tiny_http::Server;

const INSPECTOR: &str = "builtin:catalog-inspector";
const TOKEN: &str = "fixture-token";
const MANIFEST: &str = include_str!("../../../plugins/catalog-inspector/spatial-plugin.toml");

fn ensure_inspector_binary() {
    static READY: OnceLock<()> = OnceLock::new();
    READY.get_or_init(|| {
        let profile_dir = Path::new(env!("CARGO_BIN_EXE_spatial_host"))
            .parent()
            .unwrap();
        let filename = format!(
            "spatial-plugin-catalog-inspector{}",
            std::env::consts::EXE_SUFFIX
        );
        if profile_dir.join(&filename).is_file() {
            return;
        }
        // Cargo builds the integration test's own package binaries automatically.
        // Build the separate bundled binary when this suite is the first build.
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
        assert!(profile_dir.join(filename).is_file());
    });
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Harness {
    _child: ChildGuard,
    api: SpatialApiClient,
    client: Client,
    url: String,
}

impl Harness {
    fn start(root: &Path) -> Self {
        let plugin = root.join("plugins/catalog-inspector");
        fs::create_dir_all(&plugin).unwrap();
        fs::write(plugin.join("spatial-plugin.toml"), MANIFEST).unwrap();
        let mut child = ChildGuard(
            Command::new(env!("CARGO_BIN_EXE_spatial_host"))
                .args([
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--token",
                    TOKEN,
                    "--state-dir",
                ])
                .arg(root.join("state"))
                .arg("--plugins-dir")
                .arg(root.join("plugins"))
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let stderr = child.0.stderr.take().unwrap();
        let mut stderr = BufReader::new(stderr);
        let mut banner = String::new();
        stderr.read_line(&mut banner).unwrap();
        let url = banner
            .trim()
            .strip_prefix("Spatial host listening on ")
            .unwrap_or_else(|| {
                panic!("unexpected spatial_host banner: {banner:?}");
            })
            .to_owned();
        // Drain diagnostics while the child is running so it can always log.
        thread::spawn(move || std::io::copy(&mut stderr, &mut std::io::sink()));
        Self {
            _child: child,
            api: SpatialApiClient::new(&url).with_token(TOKEN),
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(12))
                .build()
                .unwrap(),
            url,
        }
    }

    fn request(&self, method: Method, path: &str) -> RequestBuilder {
        self.client.request(method, format!("{}{path}", self.url))
    }

    fn authorized(&self, method: Method, path: &str) -> RequestBuilder {
        self.request(method, path).header(AUTH_TOKEN_HEADER, TOKEN)
    }

    fn get(&self, path: &str) -> Value {
        json_response(
            self.authorized(Method::GET, path).send().unwrap(),
            StatusCode::OK,
        )
    }

    fn get_when(&self, path: &str, ready: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + Duration::from_secs(8);
        loop {
            let body = self.get(path);
            if ready(&body) {
                return body;
            }
            assert!(Instant::now() < deadline, "{path} did not settle: {body}");
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn enable(&self) {
        ensure_inspector_binary();
        let result = self.api.enable_plugin(INSPECTOR).unwrap();
        assert!(result
            .plugins
            .iter()
            .any(|plugin| plugin.id == INSPECTOR && plugin.enabled));
    }

    fn session(&self, media: &Path, expected_total: usize) -> String {
        let request = ProjectionRequest::new(10)
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_SESSION_SETTLEMENT.into(),
            ])
            .with_roots(vec![media.to_string_lossy().into_owned()]);
        let mut session = None;
        let mut total = 0;
        let mut settled = false;
        self.api
            .stream_catalog(&request, |event| {
                match event {
                    CatalogStreamEvent::Snapshot {
                        session_id,
                        projection,
                        complete,
                        ..
                    } => {
                        session = session_id;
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
        assert!(settled);
        assert_eq!(total, expected_total);
        session.unwrap()
    }
}

fn json_response(response: Response, status: StatusCode) -> Value {
    let actual = response.status();
    let body = response.text().unwrap();
    assert_eq!(actual, status, "{body}");
    serde_json::from_str(&body).unwrap()
}

fn media(root: &Path) -> PathBuf {
    let media = root.join("media");
    fs::create_dir_all(&media).unwrap();
    let file = |name, width| {
        let mut gif = b"GIF89a\x00\x00\x03\x00\x00\x00\x00".to_vec();
        gif[6] = width;
        fs::write(media.join(name), gif).unwrap();
    };
    file("alpha one.gif", 2);
    file("alpha two.gif", 4);
    fs::write(media.join("beta.mp4"), b"fixture video").unwrap();
    media
}

#[test]
fn disabled_routes_are_unknown_and_core_stream_still_settles() {
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state");
    fs::create_dir(&state).unwrap();
    fs::write(
        state.join("plugins.toml"),
        "[plugins.\"builtin:catalog-inspector\".settings]\nupstreams = \"\"\n",
    )
    .unwrap();
    let host = Harness::start(root.path());
    let plugins = host.api.list_plugins().unwrap();
    assert!(plugins
        .plugins
        .iter()
        .any(|plugin| plugin.id == INSPECTOR && !plugin.enabled));
    assert!(!host.session(&media(root.path()), 3).is_empty());
    for path in ["/records", "/records/x", "/catalog/summary", "/search"] {
        let body = json_response(
            host.authorized(Method::GET, path).send().unwrap(),
            StatusCode::NOT_FOUND,
        );
        assert_eq!(body, json!({"error": "Unknown viewer API route"}));
    }
    let post = host
        .authorized(Method::POST, "/search")
        .json(&json!({}))
        .send()
        .unwrap();
    assert_eq!(post.status(), StatusCode::NOT_FOUND);
}

#[test]
fn records_summary_and_search_read_the_selected_live_session() {
    let root = tempfile::tempdir().unwrap();
    let host = Harness::start(root.path());
    host.enable();
    let media = media(root.path());
    let session = host.session(&media, 3);
    for token in [None, Some("wrong")] {
        let mut request = host.request(Method::GET, "/records");
        if let Some(token) = token {
            request = request.header(AUTH_TOKEN_HEADER, token);
        }
        assert_eq!(request.send().unwrap().status(), StatusCode::UNAUTHORIZED);
    }
    let foreign = host
        .authorized(Method::GET, "/records")
        .header("Origin", "https://example.invalid")
        .send()
        .unwrap();
    assert_eq!(foreign.status(), StatusCode::FORBIDDEN);

    let page = host.get("/records?limit=1&offset=1");
    assert_eq!(page["total"], 3);
    assert_eq!(page["session_id"], session);
    assert_eq!(page["offset"], 1);
    assert_eq!(page["limit"], 1);
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert!(items[0]["path"]
        .as_str()
        .unwrap()
        .ends_with("alpha two.gif"));

    let filtered = host.get_when(
        "/records?media_type=image&origin=core.local_fs&facet=std.width%3A2&q=ALPHA+ONE",
        |result| result["total"] == 1,
    );
    assert_eq!(filtered["total"], 1);
    let key = filtered["items"][0]["item_key"].as_str().unwrap();
    let encoded = utf8_percent_encode(key, NON_ALPHANUMERIC);
    let item = host.get(&format!("/records/{encoded}?session_id={session}"));
    assert_eq!(item["item_key"], key);
    assert!(item["item_id"].is_u64());
    assert_eq!(item["width"], 2);
    assert_eq!(item["height"], 3);
    assert_eq!(item["duration_seconds"], Value::Null);
    assert_eq!(item["attributes"]["std.width"], 2);
    assert_eq!(item["attributes"]["std.media_type"], "image");
    assert_eq!(
        item["origins"],
        json!([{"plugin_id": "core.local_fs", "local_key": key}])
    );
    assert!(item["enricher_states"].is_object());
    assert_eq!(item["scores"], json!({}));

    for path in [
        "/records/file%3Amissing",
        "/records?session_id=missing",
        "/catalog/summary?session_id=missing",
    ] {
        assert_eq!(
            host.authorized(Method::GET, path).send().unwrap().status(),
            StatusCode::NOT_FOUND
        );
    }
    let summary = host.get_when("/catalog/summary", |result| {
        result["facet_cardinalities"]["std.width"] == 2
    });
    assert_eq!(summary["total"], 3);
    assert_eq!(summary["media_types"], json!({"image":2,"video":1}));
    assert_eq!(summary["origins"], json!({"core.local_fs":3}));
    assert_eq!(summary["facet_cardinalities"]["std.media_type"], 2);
    assert_eq!(summary["facet_cardinalities"]["std.width"], 2);
    assert_eq!(summary["score_channels"], json!([]));

    let by_get = host.get("/search?q=ALPHA&facet=std.media_type%3Aimage&offset=1&limit=1");
    let by_post = json_response(
        host.authorized(Method::POST, "/search").json(&json!({
            "q":"ALPHA", "facet":"std.media_type:image", "offset":1, "limit":1, "session_id":session,
        })).send().unwrap(),
        StatusCode::OK,
    );
    assert_eq!(by_get, by_post);
    assert_eq!(by_post["total"], 2);
    assert_eq!(by_post["items"][0]["item_key"], items[0]["item_key"]);
    assert_eq!(host.get("/search?limit=999")["limit"], 500);

    let empty = root.path().join("empty");
    fs::create_dir(&empty).unwrap();
    let latest = host.session(&empty, 0);
    assert_eq!(host.get("/records")["session_id"], latest);
    assert_eq!(
        host.get(&format!("/records?session_id={session}"))["total"],
        3
    );

    host.api.disable_plugin(INSPECTOR, false).unwrap();
    assert_eq!(
        host.authorized(Method::GET, "/records")
            .send()
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );
}

#[test]
fn proxy_uses_first_configured_prefix_and_only_forwards_body_and_query() {
    let root = tempfile::tempdir().unwrap();
    let host = Harness::start(root.path());
    host.enable();
    let path = "/proxy/demo/deep/child?q=hello+world&q=again";
    assert_eq!(
        host.authorized(Method::GET, path).send().unwrap().status(),
        StatusCode::NOT_FOUND
    );

    let stub = Server::http("127.0.0.1:0").unwrap();
    let address = stub.server_addr().to_ip().unwrap();
    host.api
        .configure_plugin(
            INSPECTOR,
            [(
                "upstreams".into(),
                ControlValue::Text(format!(
                    "/proxy/demo=http://{address}/first\n/proxy/demo/deep=http://{address}/second"
                )),
            )]
            .into(),
        )
        .unwrap();
    let upstream = thread::spawn(move || {
        let mut request = stub
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .expect("expected upstream request");
        assert_eq!(request.url(), "/first/deep/child?q=hello+world&q=again");
        assert_eq!(request.method(), &tiny_http::Method::Post);
        for forbidden in [
            AUTH_TOKEN_HEADER,
            "Authorization",
            "Cookie",
            "X-Connection-Policy",
        ] {
            assert!(!request.headers().iter().any(|header| header
                .field
                .as_str()
                .as_str()
                .eq_ignore_ascii_case(forbidden)));
        }
        let body: Value = serde_json::from_reader(request.as_reader()).unwrap();
        assert_eq!(body, json!({"hello": "world"}));
        request
            .respond(tiny_http::Response::from_string("upstream response").with_status_code(201))
            .unwrap();
    });
    let response = host
        .authorized(Method::POST, path)
        .header("Authorization", "Bearer fixture")
        .header("Cookie", "fixture=secret")
        .header("Connection", "X-Connection-Policy")
        .header("X-Connection-Policy", "fixture")
        .json(&json!({"hello":"world"}))
        .send()
        .unwrap();
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(
        response.headers()["content-type"],
        "text/plain; charset=utf-8"
    );
    assert_eq!(response.text().unwrap(), "upstream response");
    upstream.join().unwrap();

    let unmatched = host
        .authorized(Method::GET, "/proxy/demo-other/child")
        .send()
        .unwrap();
    assert_eq!(unmatched.status(), StatusCode::NOT_FOUND);
    let traversal = host
        .authorized(Method::GET, "/proxy/demo/%2e%2e%2fescape")
        .send()
        .unwrap();
    assert_eq!(traversal.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn inspector_collects_filtered_results_and_summary_across_snapshot_pages() {
    let root = tempfile::tempdir().unwrap();
    let media = root.path().join("media");
    fs::create_dir(&media).unwrap();
    let count = MAX_CATALOG_SNAPSHOT_ITEMS + 2;
    for index in 0..count {
        fs::write(media.join(format!("item-{index:04}.gif")), b"GIF89a").unwrap();
    }
    let host = Harness::start(root.path());
    host.enable();
    let session_id = host.session(&media, count);
    let expected_name = format!("item-{MAX_CATALOG_SNAPSHOT_ITEMS:04}.gif");
    for (route, filter) in [
        ("records", ""),
        ("records", "&q=item-"),
        ("search", "&media_type=image"),
    ] {
        let page = host.get(&format!(
            "/{route}?offset={MAX_CATALOG_SNAPSHOT_ITEMS}&limit=1{filter}"
        ));
        assert_eq!(page["session_id"], session_id);
        assert_eq!(page["total"], count);
        assert_eq!(page["items"].as_array().unwrap().len(), 1);
        assert!(page["items"][0]["path"]
            .as_str()
            .unwrap()
            .ends_with(&expected_name));
    }
    let summary = host.get("/catalog/summary");
    assert_eq!(summary["total"], count);
    assert_eq!(summary["media_types"]["image"], count);
    assert_eq!(summary["facet_cardinalities"]["std.path"], count);
}

#[test]
fn invalid_upstream_configuration_clears_rules_and_allows_reconfiguration() {
    let root = tempfile::tempdir().unwrap();
    let host = Harness::start(root.path());
    host.enable();
    let stub = Server::http("127.0.0.1:0").unwrap();
    let address = stub.server_addr().to_ip().unwrap();
    let upstream = thread::spawn(move || {
        for _ in 0..2 {
            let request = stub
                .recv_timeout(Duration::from_secs(10))
                .unwrap()
                .expect("upstream request");
            assert_eq!(request.url(), "/test");
            request
                .respond(tiny_http::Response::from_string("ok"))
                .unwrap();
        }
    });
    let configure = |value: String| {
        host.api
            .configure_plugin(
                INSPECTOR,
                [("upstreams".into(), ControlValue::Text(value))].into(),
            )
            .unwrap();
    };
    let path = "/proxy/demo/test";
    let valid = format!("/proxy/demo=http://{address}");
    configure(valid.clone());
    assert_eq!(
        host.authorized(Method::GET, path).send().unwrap().status(),
        StatusCode::OK
    );
    configure("/proxy/demo=invalid".into());
    assert_eq!(
        host.authorized(Method::GET, path).send().unwrap().status(),
        StatusCode::NOT_FOUND
    );
    let plugins = host.api.list_plugins().unwrap();
    assert!(plugins.plugins.iter().any(|plugin| plugin.id == INSPECTOR
        && plugin.enabled
        && plugin.status == spatial_api::PluginStatus::Running));
    let logs = host.api.plugin_logs(INSPECTOR).unwrap();
    assert!(logs
        .lines
        .iter()
        .any(|line| line.contains("Invalid upstream configuration")));
    configure(valid);
    assert_eq!(
        host.authorized(Method::GET, path).send().unwrap().status(),
        StatusCode::OK
    );
    upstream.join().unwrap();
}

#[test]
fn manifest_validation_reserves_core_routes_and_preserves_enable_overrides() {
    for prefix in [
        "",
        "/",
        "/catalog",
        "/catalog/stream",
        "/catalog/cancel",
        "/health",
        "/projection",
        "/tasks/new",
        "/viewport",
        "/media/a",
        "/plugins",
        "/sources",
        "/actions",
        "/items",
        "/a/../b",
        "/a/./b",
        "/a/%2e%2e/b",
        "/a?b",
        "/a#b",
        "/a//b",
        "/a/",
    ] {
        let modified = MANIFEST.replace("prefix = \"/records\"", &format!("prefix = {prefix:?}"));
        assert!(PluginManifest::parse_toml(&modified).is_err(), "{prefix}");
    }
    let id = CanonicalPluginId::parse(INSPECTOR).unwrap();
    let optional = PluginManifest::parse_toml(MANIFEST).unwrap();
    let ordinary =
        PluginManifest::parse_toml(&MANIFEST.replace("default_enabled = false", "")).unwrap();
    let mut config = PluginsConfig::default();
    assert!(!config.is_enabled(&id, &optional));
    assert!(config.is_enabled(&id, &ordinary));
    config.set_enabled(&id, true);
    assert!(config.is_enabled(&id, &optional));
    config.set_enabled(&id, false);
    assert!(!config.is_enabled(&id, &ordinary));
    let mut permissions = optional.permissions.clone();
    permissions.catalog_read = false;
    assert_ne!(permissions.digest(), optional.permissions.digest());
}

#[cfg(unix)]
mod fixture {
    use std::os::fd::FromRawFd;
    use std::os::unix::net::UnixStream;

    use spatial_plugin_protocol::content::methods::*;
    use spatial_plugin_protocol::{
        read_frame, write_json_rpc, EnrichBatchParams, MemoryBudget, RpcMessage, RpcRequest,
        RpcResponse, PROTOCOL_VERSION,
    };

    use super::*;

    fn install(root: &Path, name: &str, route: &str, declarations: &str) {
        let dir = root.join("plugins").join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("spatial-plugin.toml"),
            format!(
                r#"
id = "{name}"
version = "0.1.0"
runtime = "rust"
entry = "worker"
host_api = "^1"
http_routes = [{{prefix = "{route}", methods = ["GET"]}}]
{declarations}
"#
            ),
        )
        .unwrap();
        let executable = std::env::current_exe().unwrap();
        let executable = executable.to_str().unwrap().replace('\'', "'\"'\"'");
        spatial_test_support::write_script(
            dir.join("worker"),
            &format!("#!/bin/sh\nexec '{executable}' --exact fixture::worker --nocapture\n"),
        );
    }

    #[test]
    fn selects_the_longest_route_then_id_and_denies_unauthorized_snapshot() {
        let root = tempfile::tempdir().unwrap();
        install(root.path(), "bbb", "/fixture", "");
        install(root.path(), "aaa", "/fixture", "");
        install(root.path(), "ccc", "/fixture/deep", "");
        let host = Harness::start(root.path());
        host.session(&media(root.path()), 3);
        assert_eq!(host.get("/fixture"), json!({"plugin":"aaa","code":-32001}));
        assert_eq!(
            host.get("/fixture/deep/a"),
            json!({"plugin":"ccc","code":-32001})
        );
        assert_eq!(
            host.authorized(Method::GET, "/fixture-deep")
                .send()
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[test]
    fn search_sorts_scores_and_breaks_ties_by_key() {
        let root = tempfile::tempdir().unwrap();
        install(
            root.path(),
            "ranker",
            "/fixture",
            r#"
[[enrichers]]
id = "rank"
accepts = [{ role = "primary", mime = ["image/gif", "video/mp4"] }]
provides = ["score:rank"]
"#,
        );
        let host = Harness::start(root.path());
        host.enable();
        host.session(&media(root.path()), 3);
        let channel = "score:ranker:rank";
        let result = host.get_when(
            "/search?score_channel=score%3Aranker%3Arank&min_score=0.25",
            |result| result["total"] == 3,
        );
        assert_eq!(result["total"], 3);
        let items = result["items"].as_array().unwrap();
        for (item, name, score) in [
            (&items[0], "alpha two.gif", 0.75),
            (&items[1], "beta.mp4", 0.75),
            (&items[2], "alpha one.gif", 0.25),
        ] {
            assert!(item["path"].as_str().unwrap().ends_with(name));
            assert_eq!(item["scores"][channel], score);
            assert_eq!(item["enricher_states"]["ranker::rank"]["state"], "done");
        }
        let page =
            host.get("/search?score_channel=score%3Aranker%3Arank&min_score=0.5&offset=1&limit=1");
        assert_eq!(page["total"], 2);
        assert_eq!(page["items"], json!([items[1]]));
        assert_eq!(
            host.get("/catalog/summary")["score_channels"],
            json!([channel])
        );
    }

    #[test]
    fn catalog_callback_pages_by_exclusive_cursor_and_reads_by_key() {
        let root = tempfile::tempdir().unwrap();
        install(
            root.path(),
            "snapshot",
            "/snapshot",
            "[permissions]\ncatalog_read = true",
        );
        let host = Harness::start(root.path());
        let session_id = host.session(&media(root.path()), 3);
        let first = host.get("/snapshot?limit=2");
        let items = first["items"].as_array().unwrap();
        assert_eq!(first["session_id"], session_id);
        assert_eq!(first["total"], 3);
        assert_eq!(items.len(), 2);
        let cursor = first["next_cursor"].as_str().unwrap();
        assert_eq!(cursor, items[1]["item_key"].as_str().unwrap());
        assert!(items[0]["item_key"].as_str().unwrap() < cursor);
        let second = host.get(&format!(
            "/snapshot?session_id={session_id}&after={}&limit=2",
            utf8_percent_encode(cursor, NON_ALPHANUMERIC)
        ));
        assert_eq!(second["total"], 3);
        assert_eq!(second["next_cursor"], Value::Null);
        assert_eq!(second["items"].as_array().unwrap().len(), 1);
        assert!(second["items"][0]["item_key"].as_str().unwrap() > cursor);

        let direct = host.get(&format!(
            "/snapshot?after=ignored&item_key={}",
            utf8_percent_encode(cursor, NON_ALPHANUMERIC)
        ));
        assert_eq!(direct["total"], 3);
        assert_eq!(direct["next_cursor"], Value::Null);
        assert_eq!(direct["items"].as_array().unwrap().len(), 1);
        assert_eq!(direct["items"][0]["item_key"], items[1]["item_key"]);
        assert_eq!(
            host.get("/snapshot?item_key=file%3Amissing")["items"],
            json!([])
        );
    }

    // The host starts this test executable as a stand-alone worker on its IPC socket.
    #[test]
    fn worker() {
        let Ok(fd) = std::env::var("SPATIAL_HOST_FD") else {
            return;
        };
        let alias = std::env::var("SPATIAL_PLUGIN_ALIAS").unwrap();
        let mut socket = unsafe { UnixStream::from_raw_fd(fd.parse().unwrap()) };
        let budget = MemoryBudget::default_plugin();
        while let Ok(Some(frame)) = read_frame(&mut socket, Some(&budget)) {
            let Ok(RpcMessage::Request(request)) = frame.decode_json_rpc() else {
                continue;
            };
            let value = match request.method.as_str() {
                PLUGIN_HELLO => {
                    json!({"protocol_version": PROTOCOL_VERSION, "plugin_version": "0.1.0"})
                }
                PLUGIN_HEALTH => json!({"ok": true}),
                HTTP_HANDLE => {
                    let input: spatial_plugin_protocol::HttpRequest =
                        serde_json::from_value(request.params).unwrap();
                    let params = Value::Object(
                        input
                            .query
                            .into_iter()
                            .map(|(key, value)| {
                                let value = if key == "limit" {
                                    json!(value.parse::<usize>().unwrap())
                                } else {
                                    json!(value)
                                };
                                (key, value)
                            })
                            .collect(),
                    );
                    write_json_rpc(
                        &mut socket,
                        &RpcMessage::Request(RpcRequest::new(1, HOST_CATALOG_SNAPSHOT, params)),
                    )
                    .unwrap();
                    let reply = read_frame(&mut socket, Some(&budget))
                        .unwrap()
                        .unwrap()
                        .decode_json_rpc()
                        .unwrap();
                    let RpcMessage::Response(response) = reply else {
                        panic!("expected callback response: {reply:?}")
                    };
                    let value = if let Some(error) = response.error {
                        json!({"plugin":alias,"code":error.code})
                    } else {
                        response.result.unwrap_or(Value::Null)
                    };
                    json!({"status":200,"body":{"format":"json","value":value}})
                }
                ENRICH_BATCH => {
                    let batch: EnrichBatchParams = serde_json::from_value(request.params).unwrap();
                    let results: Vec<_> = batch.items.iter().map(|item| {
                        let score = if item.item_key.as_str().ends_with("alpha one.gif") { 0.25 } else { 0.75 };
                        json!({"item_id":item.item_id, "request_id":batch.request_id, "gen":item.gen, "scores":{"rank":score}})
                    }).collect();
                    json!({"results":results})
                }
                _ => Value::Null,
            };
            write_json_rpc(
                &mut socket,
                &RpcMessage::Response(RpcResponse::ok(request.id, value)),
            )
            .unwrap();
        }
    }
}
