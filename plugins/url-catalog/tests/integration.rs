use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spatial_api::{
    ControlValue, ControlValues, EffectKind, PluginRole, PluginRuntimeKind, SourceEntry,
};
use spatial_plugin_protocol::*;
use spatial_plugin_url_catalog::{
    action_descriptors, compute_linked_page_entries, config_panel, ensure_versioned_cache,
    source_schema, stable_item_key, validate_source_config, PluginSettings, ACTION_COPY_SOURCE_URL,
    ACTION_DOWNLOAD, ACTION_OPEN_LINKED_PAGE, ACTION_OPEN_SOURCE_URL, CACHE_VERSION,
    CACHE_VERSION_DIR, PLUGIN_ID,
};
use url_catalog::{FetchedItem, MediaKind};

#[test]
fn manifest_parses_cleanly_and_matches_declared_actions_and_permissions() {
    let raw = include_str!("../spatial-plugin.toml");
    let manifest = PluginManifest::parse_toml(raw).expect("manifest must parse");
    assert_eq!(manifest.id, "url-catalog");
    assert_eq!(manifest.name, "URL Catalog");
    assert_eq!(manifest.version.to_string(), "0.1.0");
    assert_eq!(manifest.runtime, PluginRuntimeKind::Rust);
    assert_eq!(manifest.entry, "spatial-plugin-url-catalog");
    assert_eq!(manifest.cache_version.as_deref(), Some(CACHE_VERSION));
    assert_eq!(
        manifest.roles(),
        vec![PluginRole::Source, PluginRole::Action]
    );
    assert!(manifest.os_trusted());

    assert_eq!(manifest.sources.len(), 1);
    assert_eq!(manifest.sources[0].id, "url-catalog");
    assert_eq!(manifest.sources[0].label, "Web URL");
    assert!(manifest.sources[0].uses_browser_cookies);

    let action_ids: Vec<&str> = manifest.actions.iter().map(|a| a.id.as_str()).collect();
    assert_eq!(
        action_ids,
        vec![
            ACTION_DOWNLOAD,
            ACTION_COPY_SOURCE_URL,
            ACTION_OPEN_SOURCE_URL,
            ACTION_OPEN_LINKED_PAGE
        ]
    );
    assert!(manifest.actions[0].dynamic_state);
    assert_eq!(
        manifest.actions[0].effects,
        vec![
            EffectKind::SetActionState,
            EffectKind::RevealPath,
            EffectKind::Toast
        ]
    );

    // Declared manifest actions stay in sync with runtime `action.list`.
    let runtime_actions = action_descriptors(PLUGIN_ID);
    assert_eq!(runtime_actions.len(), manifest.actions.len());
    for (decl, runtime) in manifest.actions.iter().zip(&runtime_actions) {
        assert_eq!(decl.id, runtime.id);
        assert_eq!(decl.label, runtime.label);
        assert_eq!(decl.section, runtime.section);
        assert_eq!(decl.kind, runtime.kind);
        assert_eq!(decl.scope, runtime.scope);
        assert_eq!(decl.when, runtime.when);
        assert_eq!(decl.effects, runtime.effects);
        assert_eq!(decl.dynamic_state, runtime.dynamic_state);
    }

    assert_eq!(manifest.permissions.network, vec!["*"]);
    assert!(manifest.permissions.browser_cookies);
    assert_eq!(manifest.permissions.filesystem, vec!["read", "write"]);
    assert_eq!(
        manifest.permissions.subprocesses,
        vec!["yt-dlp", "gallery-dl", "chrome", "chromium", "msedge"]
    );
}

#[test]
fn source_schema_gates_paging_widgets_on_star_and_config_panel_round_trips() {
    let schema = source_schema(PLUGIN_ID, "url-catalog");
    assert!(schema.uses_browser_cookies);
    assert_eq!(schema.label, "Web URL");

    let visible = |draft: &ControlValues| {
        schema
            .widgets
            .iter()
            .filter(|widget| {
                schema
                    .visible_when
                    .get(widget.id())
                    .is_none_or(|rule| rule.evaluate(draft))
            })
            .map(|widget| widget.id())
            .collect::<Vec<_>>()
    };
    let mut draft = ControlValues::from([(
        "url".into(),
        ControlValue::Text("https://example.com/gallery".into()),
    )]);
    let plain = visible(&draft);
    draft.insert(
        "url".into(),
        ControlValue::Text("https://example.com/gallery/*".into()),
    );
    let paged = visible(&draft);
    for field in ["page_start", "page_end", "page_step"] {
        assert!(!plain.contains(&field));
        assert!(paged.contains(&field));
    }
    draft.insert("catalog".into(), ControlValue::Text("animals".into()));
    assert_eq!(visible(&draft), ["catalog"]);
    let checked = validate_source_config(&draft);
    assert!(checked.valid);
    let preset = checked.normalized.unwrap();
    assert_eq!(preset.len(), 1);
    assert_eq!(preset["catalog"].as_text(), "animals");
    assert!(validate_source_config(&preset).valid);

    let mut settings = ControlValues::new();
    settings.insert(
        "default_cookie_browser".to_owned(),
        ControlValue::Text("firefox".to_owned()),
    );
    settings.insert(
        "yt_dlp_path".to_owned(),
        ControlValue::Text("/usr/local/bin/yt-dlp".to_owned()),
    );
    settings.insert(
        "gallery_dl_path".to_owned(),
        ControlValue::Text("/usr/local/bin/gallery-dl".to_owned()),
    );
    settings.insert(
        "cache_dir".to_owned(),
        ControlValue::Text("/tmp/custom-cache".to_owned()),
    );
    settings.insert("max_cache_mib".to_owned(), ControlValue::Number(4096.0));
    settings.insert("max_fetch_mib".to_owned(), ControlValue::Number(128.0));

    let panel = config_panel(&settings);
    assert_eq!(
        panel
            .find("default_cookie_browser")
            .unwrap()
            .value()
            .unwrap()
            .as_text(),
        "firefox"
    );
    assert_eq!(
        panel
            .find("yt_dlp_path")
            .unwrap()
            .value()
            .unwrap()
            .as_text(),
        "/usr/local/bin/yt-dlp"
    );
    assert_eq!(
        panel
            .find("gallery_dl_path")
            .unwrap()
            .value()
            .unwrap()
            .as_text(),
        "/usr/local/bin/gallery-dl"
    );
    assert_eq!(
        panel.find("cache_dir").unwrap().value().unwrap().as_text(),
        "/tmp/custom-cache"
    );
    assert_eq!(
        panel
            .find("max_cache_mib")
            .unwrap()
            .value()
            .unwrap()
            .as_number(),
        Some(4096.0)
    );
    assert_eq!(
        panel
            .find("max_fetch_mib")
            .unwrap()
            .value()
            .unwrap()
            .as_number(),
        Some(128.0)
    );
}

#[test]
fn source_validate_accepts_http_and_https_and_rejects_bad_urls_and_paging() {
    let config = |entries: &[(&str, ControlValue)]| -> ControlValues {
        entries
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect()
    };

    let valid = validate_source_config(&config(&[(
        "url",
        ControlValue::Text("  https://example.com/gallery  ".to_owned()),
    )]));
    assert!(valid.valid, "{valid:?}");
    assert_eq!(
        valid
            .normalized
            .as_ref()
            .unwrap()
            .get("url")
            .unwrap()
            .as_text(),
        "https://example.com/gallery"
    );

    let valid_paged = validate_source_config(&config(&[
        (
            "url",
            ControlValue::Text("http://127.0.0.1:8080/page/*".to_owned()),
        ),
        ("page_start", ControlValue::Number(1.0)),
        ("page_end", ControlValue::Number(9.0)),
        ("page_step", ControlValue::Number(2.0)),
    ]));
    assert!(valid_paged.valid, "{valid_paged:?}");

    // Forbidden schemes and malformed URLs.
    for bad in [
        "",
        "   ",
        "file:///etc/passwd",
        "file:/etc/passwd",
        "ftp://example.com/file.mp4",
        "javascript:alert(1)",
        "not a url",
        "https://example.com/with space",
        "http://",
        "ht*tp://example.com/page/*",
    ] {
        let res = validate_source_config(&config(&[("url", ControlValue::Text(bad.to_owned()))]));
        assert!(!res.valid, "expected `{bad}` to be rejected");
        assert!(res.error.is_some());
    }

    // Invalid paging ranges.
    let bad_range = validate_source_config(&config(&[
        (
            "url",
            ControlValue::Text("https://example.com/list/*".to_owned()),
        ),
        ("page_start", ControlValue::Number(10.0)),
        ("page_end", ControlValue::Number(5.0)),
    ]));
    assert!(!bad_range.valid);
    assert!(bad_range.error.unwrap().contains("page_end"));

    let zero_step = validate_source_config(&config(&[
        (
            "url",
            ControlValue::Text("https://example.com/list/*".to_owned()),
        ),
        ("page_start", ControlValue::Number(1.0)),
        ("page_end", ControlValue::Number(5.0)),
        ("page_step", ControlValue::Number(0.0)),
    ]));
    assert!(!zero_step.valid);

    let too_many_pages = validate_source_config(&config(&[
        (
            "url",
            ControlValue::Text("https://example.com/list/*".to_owned()),
        ),
        ("page_start", ControlValue::Number(1.0)),
        ("page_end", ControlValue::Number(5000.0)),
        ("page_step", ControlValue::Number(1.0)),
    ]));
    assert!(!too_many_pages.valid);
}

#[test]
fn linked_page_navigation_never_inherits_the_demo_preset() {
    let demo = SourceEntry {
        plugin_id: PLUGIN_ID.into(),
        entry_id: "animals".into(),
        config: ControlValues::from([("catalog".into(), ControlValue::Text("animals".into()))]),
    };
    let page = spatial_api::UrlCatalog::new("https://example.com").to_source_entry();
    let next =
        compute_linked_page_entries(&[page, demo.clone()], "https://example.com/new", PLUGIN_ID)
            .unwrap();
    assert_eq!(next[1], demo);
    assert!(!next[2].config.contains_key("catalog"));
    assert_eq!(next[2].config["url"].as_text(), "https://example.com/new");
}

#[test]
fn open_linked_page_matches_all_five_viewer_parity_rules() {
    let local_a = SourceEntry {
        plugin_id: "core.local_fs".to_owned(),
        entry_id: "local-1".to_owned(),
        config: BTreeMap::from([("path".to_owned(), ControlValue::Text("/media/a".to_owned()))]),
    };
    let local_b = SourceEntry {
        plugin_id: "core.local_fs".to_owned(),
        entry_id: "local-2".to_owned(),
        config: BTreeMap::from([("path".to_owned(), ControlValue::Text("/media/b".to_owned()))]),
    };
    let url_1 = SourceEntry {
        plugin_id: PLUGIN_ID.to_owned(),
        entry_id: "url-first".to_owned(),
        config: BTreeMap::from([
            (
                "url".to_owned(),
                ControlValue::Text("https://site.example/watch?v=1".to_owned()),
            ),
            ("search_depth".to_owned(), ControlValue::Number(1.0)),
            (
                "max_video_height".to_owned(),
                ControlValue::Text("720".to_owned()),
            ),
            (
                "cookies_from_browser".to_owned(),
                ControlValue::Text("firefox".to_owned()),
            ),
            ("as_folder".to_owned(), ControlValue::Bool(false)),
        ]),
    };
    let url_2 = SourceEntry {
        plugin_id: PLUGIN_ID.to_owned(),
        entry_id: "url-second".to_owned(),
        config: BTreeMap::from([
            (
                "url".to_owned(),
                ControlValue::Text("https://site.example/watch?v=2".to_owned()),
            ),
            ("search_depth".to_owned(), ControlValue::Number(2.0)),
            (
                "max_video_height".to_owned(),
                ControlValue::Text("1080".to_owned()),
            ),
            (
                "cookies_from_browser".to_owned(),
                ControlValue::Text("zen".to_owned()),
            ),
            ("scroll_for_more".to_owned(), ControlValue::Bool(true)),
            ("as_folder".to_owned(), ControlValue::Bool(false)),
        ]),
    };

    // Navigate to a new third page:
    let next = compute_linked_page_entries(
        &[
            local_a.clone(),
            url_1.clone(),
            local_b.clone(),
            url_2.clone(),
        ],
        "https://site.example/watch?v=3",
        PLUGIN_ID,
    )
    .unwrap();

    // Rule 1: both local roots preserved intact in order.
    let locals: Vec<&SourceEntry> = next
        .iter()
        .filter(|e| e.plugin_id == "core.local_fs")
        .collect();
    assert_eq!(locals, vec![&local_a, &local_b]);

    // Rules 2 & 3: earlier URL entries folded (`as_folder = true`), new target inherits last URL's options.
    let urls: Vec<&SourceEntry> = next.iter().filter(|e| e.plugin_id == PLUGIN_ID).collect();
    assert_eq!(urls.len(), 3);
    assert_eq!(
        urls[0].config.get("url").unwrap().as_text(),
        "https://site.example/watch?v=1"
    );
    assert!(urls[0].config.get("as_folder").unwrap().as_bool());
    assert_eq!(
        urls[1].config.get("url").unwrap().as_text(),
        "https://site.example/watch?v=2"
    );
    assert!(urls[1].config.get("as_folder").unwrap().as_bool());

    let target = urls[2];
    assert_eq!(
        target.config.get("url").unwrap().as_text(),
        "https://site.example/watch?v=3"
    );
    assert!(!target.config.get("as_folder").unwrap().as_bool());
    assert_eq!(
        target.config.get("search_depth").unwrap().as_number(),
        Some(2.0)
    );
    assert_eq!(
        target.config.get("max_video_height").unwrap().as_text(),
        "1080"
    );
    assert_eq!(
        target.config.get("cookies_from_browser").unwrap().as_text(),
        "zen"
    );
    assert!(target.config.get("scroll_for_more").unwrap().as_bool());

    // Rule 4: re-opening watch?v=1 deduplicates it, moves it last with as_folder=false, and folds others.
    let revisited =
        compute_linked_page_entries(&next, "https://site.example/watch?v=1", PLUGIN_ID).unwrap();
    let urls: Vec<(String, bool)> = revisited
        .iter()
        .filter(|e| e.plugin_id == PLUGIN_ID)
        .map(|e| {
            (
                e.config.get("url").unwrap().as_text(),
                e.config.get("as_folder").unwrap().as_bool(),
            )
        })
        .collect();
    assert_eq!(
        urls,
        vec![
            ("https://site.example/watch?v=2".to_owned(), true),
            ("https://site.example/watch?v=3".to_owned(), true),
            ("https://site.example/watch?v=1".to_owned(), false),
        ]
    );
    assert_eq!(
        revisited.last().unwrap().entry_id,
        "url-first",
        "re-opened entry preserves its original entry_id"
    );

    // Non-http(s) target URLs are refused.
    assert!(compute_linked_page_entries(&next, "file:///etc/passwd", PLUGIN_ID).is_err());
    assert!(compute_linked_page_entries(&next, "javascript:alert(1)", PLUGIN_ID).is_err());
}

#[test]
fn stale_cache_version_cleanup_removes_old_versions_and_keeps_current() {
    let data = tempfile::tempdir().unwrap();
    let cache_root = data.path().join("cache");
    fs::create_dir_all(cache_root.join("v0/old")).unwrap();
    fs::write(cache_root.join("v0/old/file.jpg"), b"stale").unwrap();
    fs::write(cache_root.join("legacy-entry"), b"stale").unwrap();

    let paths = ensure_versioned_cache(data.path(), &PluginSettings::default()).unwrap();
    assert_eq!(paths.version_dir, cache_root.join(CACHE_VERSION_DIR));
    assert!(paths.catalogs_dir.is_dir());
    assert!(paths.downloads_dir.is_dir());
    assert!(paths.fetched_dir.is_dir());
    assert!(paths.version_dir.join("cache-meta.json").is_file());
    assert!(!cache_root.join("v0").exists());
    assert!(!cache_root.join("legacy-entry").exists());
}

#[test]
fn item_key_stays_stable_even_when_thumbnail_is_replaced_by_downloaded_video() {
    let cat_hash = spatial_plugin_url_catalog::catalog_hash("https://example.com/gallery");
    let before = FetchedItem {
        path: PathBuf::new(),
        media_kind: MediaKind::Video,
        media_url: "https://example.com/watch?v=42".to_owned(),
        page_url: "https://example.com/gallery".to_owned(),
        links_to: None,
        stream: Some(url_catalog::StreamSource {
            url: "https://example.com/watch?v=42".to_owned(),
            referrer: None,
            max_video_height: Some(720),
            duration_seconds: Some(30.0),
            width: Some(1280),
            height: Some(720),
            title: Some("Sample Clip".to_owned()),
        }),
        hierarchy: url_catalog::UrlHierarchy {
            catalog: "example.com/gallery".to_owned(),
            page: "start page".to_owned(),
            linked_page: "/gallery".to_owned(),
        },
        page_number: None,
    };
    let with_thumb = FetchedItem {
        path: PathBuf::from("/tmp/cache/v1/catalogs/abc/thumb.jpg"),
        ..before.clone()
    };
    let key_without_thumb = stable_item_key(&cat_hash, &before);
    let key_with_thumb = stable_item_key(&cat_hash, &with_thumb);
    assert_eq!(key_without_thumb, key_with_thumb);
    assert!(key_without_thumb.as_str().starts_with("url:"));
    assert!(!key_without_thumb.as_str().contains("thumb.jpg"));
}

/// Drives the plugin over its RPC socket, which is a Unix domain socket.
#[cfg(unix)]
mod rpc_tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::Shutdown;
    use std::net::TcpListener;
    use std::os::unix::net::UnixStream;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use serde_json::{json, Value};
    use spatial_api::{
        ActionJobStatus, MediaInput, MediaStream, OpenSourcesMode, TypedEffect, UrlCatalog,
    };
    use spatial_plugin_protocol::content::methods::*;
    use spatial_plugin_url_catalog::{
        MediaBackend, UrlCatalogPlugin, CAP_DOWNLOADED, CAP_HAS_LINKED_PAGE, CAP_HAS_SOURCE_URL,
        CAP_ORIGIN, CAP_STREAMABLE, LABEL_SAVING, LABEL_SHOW_IN_FILE_BROWSER, LABEL_TRY_AGAIN,
    };
    use spatial_sdk::{PluginIdentity, PluginServer};
    use url_catalog::{FetchError, FetchEvent, FetchOptions, FetchedCatalog};

    const WAIT: Duration = Duration::from_secs(5);

    #[test]
    fn configuring_listing_and_validating_the_demo_never_start_it() {
        let data = tempfile::tempdir().unwrap();
        let mut session = Session::spawn(UrlCatalogPlugin::new(), data.path().to_path_buf());
        session.request(1, PLUGIN_CONFIGURE, json!({"config_rev":1, "settings":{}}));
        session.ok(1);
        session.request(2, SOURCE_SCHEMA, json!({}));
        let schema: spatial_api::SourceSchema = serde_json::from_value(session.ok(2)).unwrap();
        assert_eq!(schema.widgets[0].id(), "catalog");
        assert_eq!(schema.widgets[0].value().unwrap().as_text(), "web");
        session.request(3, SOURCE_VALIDATE, json!({"config":{"catalog":"animals"}}));
        let checked: SourceValidateResult = serde_json::from_value(session.ok(3)).unwrap();
        assert!(checked.valid);
        assert!(UrlCatalog::is_animal_demo(&checked.normalized.unwrap()));
        assert_eq!(
            fs::read_dir(data.path().join("cache/v1/catalogs"))
                .unwrap()
                .count(),
            0
        );
        session.finish();
    }

    #[test]
    fn configure_applies_the_cache_budget_before_ingest() {
        for (cap, blob_bytes) in [(1, 650 * 1024), (0, 1100 * 1024 * 1024)] {
            let data = tempfile::tempdir().unwrap();
            let fetched = data.path().join("cache/v1/fetched");
            fs::create_dir_all(&fetched).unwrap();
            let mut blobs = Vec::new();
            for (index, name) in ['a', 'b'].into_iter().enumerate() {
                let blob = fetched.join(format!("{}.mp4", name.to_string().repeat(64)));
                let modified =
                    std::time::UNIX_EPOCH + std::time::Duration::from_secs(index as u64 + 1);
                let file = fs::File::create(&blob).unwrap();
                file.set_len(blob_bytes).unwrap();
                file.set_modified(modified).unwrap();
                let sidecar = fetched.join(format!("{name}.v2.meta.json"));
                fs::write(&sidecar, serde_json::to_vec(&json!({
                    "path": blob, "mime": "video/mp4", "stamp": spatial_plugin_url_catalog::file_stamp(&blob).unwrap(),
                })).unwrap()).unwrap();
                fs::File::open(sidecar)
                    .unwrap()
                    .set_modified(modified)
                    .unwrap();
                blobs.push(blob);
            }
            let mut session = Session::spawn(UrlCatalogPlugin::new(), data.path().to_owned());
            session.request(
                1,
                PLUGIN_CONFIGURE,
                json!({
                    "config_rev": 1, "settings": {"max_cache_mib": cap}
                }),
            );
            session.ok(1);
            assert_eq!(blobs[0].is_file(), cap == 0);
            assert!(blobs[1].is_file());
            session.finish();
        }
    }

    struct Session {
        updates: std::collections::VecDeque<spatial_plugin_protocol::content::ActionUpdate>,
        stream: UnixStream,
        server: thread::JoinHandle<spatial_sdk::Result<()>>,
    }

    impl Session {
        fn spawn(plugin: UrlCatalogPlugin, data_dir: PathBuf) -> Self {
            let (stream, peer) = UnixStream::pair().unwrap();
            stream.set_read_timeout(Some(WAIT)).unwrap();
            let reader = peer.try_clone().unwrap();
            let server = PluginServer::new(plugin.clone())
                .with_identity(PluginIdentity {
                    plugin_id: PLUGIN_ID.to_owned(),
                    alias: "url-catalog".to_owned(),
                    plugin_dir: data_dir.clone(),
                    data_dir,
                    host_capabilities: Vec::new(),
                })
                .with_source(plugin.clone())
                .with_action(plugin);
            let handle = thread::spawn(move || server.run_over_streams(reader, peer));
            Self {
                updates: Default::default(),
                stream,
                server: handle,
            }
        }

        fn send(&mut self, message: RpcMessage) {
            write_json_rpc(&mut self.stream, &message).unwrap();
        }

        fn request(&mut self, id: u64, method: &str, params: Value) {
            self.send(RpcMessage::Request(RpcRequest::new(id, method, params)));
        }

        fn notify(&mut self, method: &str, params: Value) {
            self.send(RpcMessage::Notification(RpcNotification::new(
                method, params,
            )));
        }

        fn next(&mut self) -> RpcMessage {
            read_frame(&mut self.stream, None)
                .unwrap()
                .unwrap()
                .decode_json_rpc()
                .unwrap()
        }

        fn response(&mut self, id: u64) -> RpcResponse {
            loop {
                match self.next() {
                    RpcMessage::Response(response) => {
                        assert_eq!(response.id, RpcId::Number(id));
                        return response;
                    }
                    RpcMessage::Notification(note) if note.method == "plugin.log" => continue,
                    RpcMessage::Notification(note) if note.method == ACTION_UPDATE => {
                        self.updates
                            .push_back(serde_json::from_value(note.params).unwrap());
                    }
                    other => {
                        panic!("unexpected message while waiting for response {id}: {other:?}")
                    }
                }
            }
        }

        fn next_action_update(&mut self, job_id: &str) -> spatial_api::ActionJobState {
            let update = self.updates.pop_front().unwrap_or_else(|| loop {
                match self.next() {
                    RpcMessage::Notification(note) if note.method == ACTION_UPDATE => {
                        break serde_json::from_value(note.params).unwrap();
                    }
                    RpcMessage::Notification(note) if note.method == "plugin.log" => {}
                    other => panic!("expected an action update, got {other:?}"),
                }
            });
            assert_eq!(update.job_id, job_id);
            update.state
        }

        fn ok(&mut self, id: u64) -> Value {
            let response = self.response(id);
            assert_eq!(response.error, None, "unexpected RPC error: {response:?}");
            response.result.unwrap_or(Value::Null)
        }

        fn collect_ingest(
            &mut self,
            request_id: u64,
            ingest_id: u64,
            entries: Vec<SourceEntry>,
            credit_window: u32,
        ) -> Vec<SourceItem> {
            self.request(
                request_id,
                SOURCE_INGEST,
                json!({
                    "ingest_id": ingest_id,
                    "entries": entries,
                    "credit_window": credit_window,
                }),
            );
            let mut items = Vec::new();
            let mut saw_complete = false;
            loop {
                match self.next() {
                    RpcMessage::Notification(note) if note.method == "plugin.log" => continue,
                    RpcMessage::Notification(note) if note.method == SOURCE_ITEMS => {
                        let batch: SourceItemsBatchParams =
                            serde_json::from_value(note.params).unwrap();
                        assert_eq!(batch.ingest_id, ingest_id);
                        items.extend(batch.items);
                        if batch.complete {
                            saw_complete = true;
                        } else {
                            self.notify(
                                "source.credit",
                                json!({ "ingest_id": ingest_id, "credits": 1 }),
                            );
                        }
                    }
                    RpcMessage::Response(response) => {
                        assert_eq!(response.id, RpcId::Number(request_id));
                        assert_eq!(response.error, None, "ingest failed: {response:?}");
                        break;
                    }
                    other => panic!("unexpected message during ingest: {other:?}"),
                }
            }
            assert!(saw_complete, "ingest did not emit a complete=true batch");
            items
        }

        fn finish(mut self) {
            self.request(999, PLUGIN_SHUTDOWN, Value::Null);
            self.ok(999);
            let _ = self.stream.shutdown(Shutdown::Both);
            self.server.join().unwrap().unwrap();
        }
    }

    fn png_header(side: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR".to_vec();
        bytes.extend(side.to_be_bytes());
        bytes.extend(side.to_be_bytes());
        bytes.extend([8, 6, 0, 0, 0, 0, 0, 0, 0]);
        bytes
    }

    /// Starts a local loopback HTTP server serving:
    /// - `/gallery`: HTML with one image + one linked-page preview
    /// - `/image/1.png`: 512x512 PNG
    /// - `/media/small.mp4`: 128-byte payload (requires Cookie header if requested, counts hits)
    /// - `/media/large.mp4`: 4096-byte payload with Content-Length
    /// - `/media/chunked.mp4`: 4096-byte payload without Content-Length
    fn serve_media_fixture() -> (String, Arc<AtomicUsize>, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        let small_hits = Arc::new(AtomicUsize::new(0));
        let seen_cookies = Arc::new(Mutex::new(Vec::new()));
        let hits_clone = Arc::clone(&small_hits);
        let cookies_clone = Arc::clone(&seen_cookies);

        thread::spawn(move || {
            // Stop at the first failed accept: one that keeps failing would
            // spin this thread (#53).
            for stream in listener.incoming().map_while(Result::ok) {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).is_err() {
                    continue;
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_owned();
                let mut line = String::new();
                let mut cookie_header = None;
                while reader.read_line(&mut line).is_ok_and(|n| n > 2) {
                    if let Some((name, val)) = line.split_once(':') {
                        if name.eq_ignore_ascii_case("cookie") {
                            cookie_header = Some(val.trim().to_owned());
                        }
                    }
                    line.clear();
                }
                if let Some(cookie) = cookie_header {
                    cookies_clone.lock().unwrap().push(cookie);
                }

                let mut stream = stream;
                match path.as_str() {
                    "/gallery" => {
                        let html = r#"<html><body>
                            <img src="/image/1.png">
                            <a href="/linked/page"><img src="/image/2.png"></a>
                        </body></html>"#;
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            html.len(),
                            html
                        );
                    }
                    "/image/1.png" | "/image/2.png" => {
                        let body = png_header(512);
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(&body);
                    }
                    "/media/small.mp4" => {
                        hits_clone.fetch_add(1, Ordering::Relaxed);
                        let body = vec![0xABu8; 128];
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(&body);
                    }
                    "/media/large.mp4" => {
                        let body = vec![0xCDu8; 4096];
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(&body);
                    }
                    "/media/chunked.mp4" => {
                        let body = vec![0xEFu8; 4096];
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nConnection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(&body);
                    }
                    _ => {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 7\r\nConnection: close\r\n\r\nmissing"
                        );
                    }
                }
            }
        });

        (addr, small_hits, seen_cookies)
    }

    #[test]
    fn full_rpc_round_trip_ingest_failed_thumb_fetch_and_actions() {
        let (addr, small_hits, seen_cookies) = serve_media_fixture();
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        // Seed a stale cache version to verify configure cleans it up.
        fs::create_dir_all(data_dir.join("cache/v0")).unwrap();
        fs::write(data_dir.join("cache/v0/stale.txt"), b"old").unwrap();

        // Create a local fake yt-dlp script:
        // - on `--skip-download` (describe): outputs JSON for a video whose thumbnail is missing (404),
        //   plus a stream URL pointing to `/media/small.mp4`
        // - on `--dump-json --no-playlist` (resolve): returns stream URL + private Cookie header
        // - on `--no-simulate` (save): writes a local mp4 file and prints its path
        let fake_yt_dlp = temp.path().join("fake-yt-dlp");
        let script = format!(
            r#"#!/bin/sh
mode="resolve"
out_dir=""
for arg in "$@"; do
    if [ "$arg" = "--skip-download" ]; then
        mode="describe"
    elif [ "$arg" = "--print" ]; then
        mode="save"
    fi
done
prev=""
for arg in "$@"; do
    if [ "$prev" = "--paths" ]; then
        out_dir="$arg"
    fi
    prev="$arg"
done
if [ "$mode" = "describe" ]; then
    printf '%s\n' '{{"webpage_url":"{addr}/watch/clip-1","title":"Broken Thumb Video","duration":18.5,"width":1920,"height":1080,"filename":"clip1.mp4","url":"{addr}/missing-thumb-stream.mp4"}}'
    exit 0
elif [ "$mode" = "save" ]; then
    mkdir -p "$out_dir"
    target="$out_dir/clip1.mp4"
    printf 'saved-video-bytes' > "$target"
    printf '%s\n' "$target"
    exit 0
else
    printf '%s\n' '{{"url":"{addr}/media/small.mp4","http_headers":{{"Cookie":"session=super-secret-cookie"}}}}'
    exit 0
fi
"#
        );
        spatial_test_support::write_script(&fake_yt_dlp, &script);

        let plugin = UrlCatalogPlugin::new();
        let mut session = Session::spawn(plugin.clone(), data_dir.clone());

        // 1. plugin.hello
        session.request(
            1,
            PLUGIN_HELLO,
            json!({
                "protocol_version": PROTOCOL_VERSION,
                "host_version": "test",
                "plugin_id": PLUGIN_ID,
                "alias": "url-catalog",
                "data_dir": data_dir.to_string_lossy(),
            }),
        );
        let hello: PluginHelloResult = serde_json::from_value(session.ok(1)).unwrap();
        assert_eq!(hello.cache_version.as_deref(), Some(CACHE_VERSION));

        // 2. plugin.configure -> cleans stale v0 cache and sets fake yt-dlp + max_fetch_bytes
        session.request(
            2,
            PLUGIN_CONFIGURE,
            json!({
                "config_rev": 1,
                "settings": {
                    "default_cookie_browser": "none",
                    "yt_dlp_path": fake_yt_dlp.to_string_lossy(),
                    "gallery_dl_path": temp.path().join("no-gallery-dl").to_string_lossy(),
                    "max_fetch_bytes": 1024
                }
            }),
        );
        session.ok(2);
        assert!(!data_dir.join("cache/v0").exists());
        assert!(data_dir.join("cache/v1/fetched").is_dir());

        // 3. source.schema & source.validate
        session.request(3, SOURCE_SCHEMA, json!({}));
        let schema: spatial_api::SourceSchema = serde_json::from_value(session.ok(3)).unwrap();
        assert!(schema.uses_browser_cookies);
        assert!(schema.visible_when.contains_key("page_start"));

        session.request(
            4,
            SOURCE_VALIDATE,
            json!({ "config": { "url": format!("{addr}/gallery") } }),
        );
        let validated: SourceValidateResult = serde_json::from_value(session.ok(4)).unwrap();
        assert!(validated.valid);

        // 4. source.ingest (credit-paced)
        let entry = SourceEntry {
            plugin_id: PLUGIN_ID.to_owned(),
            entry_id: "entry-1".to_owned(),
            config: BTreeMap::from([(
                "url".to_owned(),
                ControlValue::Text(format!("{addr}/gallery")),
            )]),
        };
        let items = session.collect_ingest(5, 100, vec![entry.clone()], 2);
        assert_eq!(
            items.len(),
            3,
            "expected 1 video + 1 image + 1 linked preview"
        );

        // Verify failed-thumbnail video item is emitted as stream-only with face_label and NO thumbnail repr.
        let video = items
            .iter()
            .find(|item| item.primary_kind == "video")
            .expect("streamed video item");
        assert!(video.item_key.as_str().starts_with("url:"));
        assert_eq!(video.face_label.as_deref(), Some("Broken Thumb Video"));
        assert_eq!(video.representations.len(), 1);
        assert_eq!(video.representations[0].role, RepresentationRole::Primary);
        let stream_handle = match &video.representations[0].access {
            RepresentationAccess::PluginStream { handle } => handle.clone(),
            other => panic!("expected PluginStream, got {other:?}"),
        };
        assert!(video.caps.contains(&CAP_ORIGIN.to_owned()));
        assert!(video.caps.contains(&CAP_HAS_SOURCE_URL.to_owned()));
        assert!(video.caps.contains(&CAP_STREAMABLE.to_owned()));
        assert!(video.facets.contains_key("std.hierarchy"));
        assert_eq!(
            video.facets.get("std.source_url"),
            Some(&FacetValue::Text(format!("{addr}/watch/clip-1")))
        );

        let linked = items
            .iter()
            .find(|item| item.facets.contains_key("std.links_to"))
            .expect("linked preview item");
        assert!(linked.caps.contains(&CAP_HAS_LINKED_PAGE.to_owned()));
        assert!(linked.caps.contains(&CAP_DOWNLOADED.to_owned()));

        // 5. media.resolve_stream (valid handle succeeds; stale/unknown handle fails)
        session.request(
            6,
            MEDIA_RESOLVE_STREAM,
            json!({ "item_key": video.item_key, "handle": stream_handle }),
        );
        let resolved: MediaStream = serde_json::from_value(session.ok(6)).unwrap();
        assert_eq!(resolved.video.url, format!("{addr}/media/small.mp4"));

        session.request(
            7,
            MEDIA_RESOLVE_STREAM,
            json!({ "item_key": video.item_key, "handle": "stale-handle" }),
        );
        assert_eq!(
            session.response(7).error.unwrap().code,
            RpcError::INVALID_PARAMS
        );

        // 6. media.fetch: writes bounded copy inside <data_dir>/cache/v1/fetched/,
        //    sends cookies internally, leaks ZERO cookies in result or sidecar, and reuses cache!
        session.request(
            8,
            MEDIA_FETCH,
            json!({
                "item_key": video.item_key,
                "handle": stream_handle,
                "role": "primary",
                "mime": "video/mp4"
            }),
        );
        let fetched: MediaFetchResult = serde_json::from_value(session.ok(8)).unwrap();
        let fetched_path = PathBuf::from(&fetched.path);
        assert!(fetched_path.is_file());
        assert!(
            fetched_path.starts_with(data_dir.join("cache").canonicalize().unwrap()),
            "fetched path must reside under <data_dir>/cache/"
        );
        assert!(matches!(
            fetched.stamp,
            Some(ContentStamp::File { size: 128, .. })
        ));
        let serialized_fetch = serde_json::to_string(&fetched).unwrap();
        assert!(!serialized_fetch.contains("super-secret-cookie"));
        assert!(!serialized_fetch.contains("Cookie"));
        // Verify internal HTTP fetch actually used the cookie header!
        assert!(seen_cookies
            .lock()
            .unwrap()
            .iter()
            .any(|c| c.contains("super-secret-cookie")));
        assert_eq!(small_hits.load(Ordering::Relaxed), 1);

        // Second media.fetch reuses cached copy without hitting HTTP server again.
        session.request(
            9,
            MEDIA_FETCH,
            json!({
                "item_key": video.item_key,
                "handle": stream_handle,
                "role": "primary",
                "mime": "video/mp4"
            }),
        );
        let fetched_again: MediaFetchResult = serde_json::from_value(session.ok(9)).unwrap();
        assert_eq!(fetched_again, fetched);
        assert_eq!(small_hits.load(Ordering::Relaxed), 1);

        // 7. action.list + copy_source_url + open_source_url + open_linked_page
        // Verify manifest CapPredicates match the emitted SourceItem caps.
        let manifest = PluginManifest::parse_toml(include_str!("../spatial-plugin.toml")).unwrap();
        let eval_action = |action_id: &str, item: &SourceItem| -> bool {
            let decl = manifest.actions.iter().find(|a| a.id == action_id).unwrap();
            let indices: Vec<u16> = (0..item.caps.len() as u16).collect();
            decl.when.evaluate(&indices, &item.caps)
        };
        assert!(eval_action(ACTION_DOWNLOAD, video));
        assert!(eval_action(ACTION_COPY_SOURCE_URL, video));
        assert!(eval_action(ACTION_OPEN_SOURCE_URL, video));
        assert!(!eval_action(ACTION_OPEN_LINKED_PAGE, video));
        assert!(eval_action(ACTION_OPEN_LINKED_PAGE, linked));
        assert!(eval_action(ACTION_DOWNLOAD, linked));

        session.request(10, ACTION_LIST, json!({}));
        let listed: ActionListResult = serde_json::from_value(session.ok(10)).unwrap();
        assert!(listed
            .actions
            .iter()
            .all(|action| !action.state_authoritative && action.job_state.is_none()));
        assert_eq!(listed.actions.len(), 4);

        session.request(
            11,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_COPY_SOURCE_URL,
                "job_id": "job-copy",
                "item_keys": [video.item_key],
                "ingest_ids": [100]
            }),
        );
        let copy_res: ActionExecuteResult = serde_json::from_value(session.ok(11)).unwrap();
        assert!(copy_res.effects.iter().any(|e| matches!(
            e,
            TypedEffect::CopyText { text } if text == &format!("{addr}/watch/clip-1")
        )));
        assert!(copy_res
            .effects
            .iter()
            .any(|e| matches!(e, TypedEffect::Toast { .. })));

        session.request(
            12,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_OPEN_SOURCE_URL,
                "job_id": "job-open",
                "item_keys": [video.item_key]
            }),
        );
        let open_res: ActionExecuteResult = serde_json::from_value(session.ok(12)).unwrap();
        assert_eq!(
            open_res.effects,
            vec![TypedEffect::OpenUrl {
                url: format!("{addr}/watch/clip-1")
            }]
        );

        let local_root = SourceEntry {
            plugin_id: "core.local_fs".to_owned(),
            entry_id: "local-root".to_owned(),
            config: BTreeMap::from([("path".to_owned(), ControlValue::Text("/photos".to_owned()))]),
        };
        session.request(
            13,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_OPEN_LINKED_PAGE,
                "job_id": "job-link",
                "item_keys": [linked.item_key],
                "current_entries": [local_root, entry]
            }),
        );
        let link_res: ActionExecuteResult = serde_json::from_value(session.ok(13)).unwrap();
        let opened = link_res
            .effects
            .iter()
            .find_map(|effect| match effect {
                TypedEffect::OpenSources {
                    entries,
                    mode,
                    push_history,
                } => Some((entries, *mode, *push_history)),
                _ => None,
            })
            .expect("OpenSources effect");
        assert_eq!(opened.1, OpenSourcesMode::Replace);
        assert!(opened.2);
        assert_eq!(opened.0.len(), 3);
        assert_eq!(opened.0[0].plugin_id, "core.local_fs");
        assert!(opened.0[1].config["as_folder"].as_bool());
        assert!(!opened.0[2].config["as_folder"].as_bool());
        assert_eq!(
            opened.0[2].config["url"].as_text(),
            format!("{addr}/linked/page")
        );

        // 8. download action: idle -> Running("Saving…") -> Completed("Show in file browser") -> RevealPath
        let dl_dir = temp.path().join("downloads");
        session.request(
            14,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_DOWNLOAD,
                "job_id": "job-dl-1",
                "item_keys": [video.item_key],
                "download_directory": dl_dir.to_string_lossy()
            }),
        );
        let dl_start: ActionExecuteResult = serde_json::from_value(session.ok(14)).unwrap();
        assert_eq!(
            dl_start.state.as_ref().unwrap().status,
            ActionJobStatus::Running
        );
        assert_eq!(
            dl_start.state.as_ref().unwrap().label.as_deref(),
            Some(LABEL_SAVING)
        );

        // Poll until background download completes.
        let deadline = Instant::now() + WAIT;
        let saved_path = loop {
            if let Some(state) = plugin.download_state(&video.item_key) {
                if state.status == ActionJobStatus::Completed {
                    assert_eq!(state.label.as_deref(), Some(LABEL_SHOW_IN_FILE_BROWSER));
                    break state.result_path.unwrap();
                }
            }
            assert!(
                Instant::now() < deadline,
                "download did not complete in time"
            );
            thread::sleep(Duration::from_millis(20));
        };
        assert!(Path::new(&saved_path).is_file());

        // action.state reports "Show in file browser".
        session.request(15, ACTION_STATE, json!({ "item_key": video.item_key }));
        let state_res: ActionListResult = serde_json::from_value(session.ok(15)).unwrap();
        assert!(state_res.actions[0].state_authoritative);
        assert_eq!(
            state_res.actions[0].job_state.as_ref().unwrap().status,
            ActionJobStatus::Completed
        );
        assert_eq!(state_res.actions[0].label, LABEL_SHOW_IN_FILE_BROWSER);
        assert!(!state_res.actions[0].disabled);

        // Re-executing download returns RevealPath for the verified file.
        session.request(
            16,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_DOWNLOAD,
                "job_id": "job-dl-reveal",
                "item_keys": [video.item_key]
            }),
        );
        let reveal_res: ActionExecuteResult = serde_json::from_value(session.ok(16)).unwrap();
        assert_eq!(
            reveal_res.effects,
            vec![TypedEffect::RevealPath {
                path: saved_path.clone()
            }]
        );

        // If the downloaded file is removed from disk, action.state falls back to idle "Download".
        fs::remove_file(&saved_path).unwrap();
        session.request(17, ACTION_STATE, json!({ "item_key": video.item_key }));
        let after_delete: ActionListResult = serde_json::from_value(session.ok(17)).unwrap();
        assert!(after_delete.actions[0].state_authoritative);
        assert!(after_delete.actions[0].job_state.is_none());
        assert_eq!(
            after_delete.actions[0].label,
            spatial_plugin_url_catalog::LABEL_DOWNLOAD
        );

        // Direct media.download RPC with unset directory stores under <data_dir>/cache/v1/downloads
        // and updates action.state to Completed ("Show in file browser").
        session.request(
            18,
            MEDIA_DOWNLOAD,
            json!({
                "item_key": video.item_key,
                "handle": stream_handle
            }),
        );
        let direct_dl: spatial_api::MediaDownload = serde_json::from_value(session.ok(18)).unwrap();
        let direct_path = PathBuf::from(&direct_dl.saved_path);
        assert!(direct_path.is_file());
        assert!(
            direct_path.starts_with(data_dir.join("cache/v1/downloads").canonicalize().unwrap()),
            "default media.download should save under <data_dir>/cache/v1/downloads"
        );
        session.request(19, ACTION_STATE, json!({ "item_key": video.item_key }));
        let after_rpc_dl: ActionListResult = serde_json::from_value(session.ok(19)).unwrap();
        assert_eq!(after_rpc_dl.actions[0].label, LABEL_SHOW_IN_FILE_BROWSER);

        // Two completed ingests can serve live sessions at the same time.
        let second_entry = SourceEntry {
            plugin_id: PLUGIN_ID.to_owned(),
            entry_id: "entry-2".to_owned(),
            config: BTreeMap::from([(
                "url".to_owned(),
                ControlValue::Text(format!("{addr}/gallery")),
            )]),
        };
        let _ = session.collect_ingest(20, 101, vec![second_entry], 4);
        session.request(
            21,
            MEDIA_RESOLVE_STREAM,
            json!({ "item_key": video.item_key, "handle": stream_handle }),
        );
        let resolved_again: MediaStream = serde_json::from_value(session.ok(21)).unwrap();
        assert_eq!(Path::new(&resolved_again.video.url), direct_path);

        session.notify("source.release", json!({"ingest_id": 101}));
        session.request(
            22,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_COPY_SOURCE_URL, "job_id": "job-copy-still-live",
                "item_keys": [video.item_key], "ingest_ids": [100]
            }),
        );
        let copy: ActionExecuteResult = serde_json::from_value(session.ok(22)).unwrap();
        assert!(copy.effects.contains(&TypedEffect::CopyText {
            text: format!("{addr}/watch/clip-1")
        }));
        session.notify("source.release", json!({"ingest_id": 100}));
        session.request(
            23,
            MEDIA_RESOLVE_STREAM,
            json!({
                "item_key": video.item_key, "handle": stream_handle
            }),
        );
        assert_eq!(
            session.response(23).error.unwrap().code,
            RpcError::INVALID_PARAMS
        );

        session.finish();
    }

    enum SaveBehavior {
        FailOnceThenSucceed {
            attempts: AtomicUsize,
        },
        BlockUntilCancelled {
            started: Mutex<Option<mpsc::Sender<()>>>,
        },
    }

    struct StubBackend {
        items: Vec<FetchedItem>,
        stream_url: String,
        save_behavior: SaveBehavior,
    }

    impl MediaBackend for StubBackend {
        fn fetch_catalog(
            &self,
            catalog: &UrlCatalog,
            _page_step: u32,
            options: &FetchOptions,
            _cancel: &AtomicBool,
            on_event: &mut dyn FnMut(FetchEvent),
        ) -> Result<FetchedCatalog, FetchError> {
            let dir = url_catalog::catalog_directory(&options.cache_dir, catalog);
            fs::create_dir_all(&dir)?;
            for item in &self.items {
                on_event(FetchEvent::Item(Box::new(item.clone())));
            }
            Ok(FetchedCatalog {
                catalog: catalog.clone(),
                directory: dir,
                items: self.items.clone(),
            })
        }

        fn resolve_stream(
            &self,
            _item: &FetchedItem,
            _catalog_dir: &Path,
            _options: &FetchOptions,
        ) -> Result<MediaStream, String> {
            Ok(MediaStream {
                video: MediaInput {
                    url: self.stream_url.clone(),
                    http_headers: vec![("Cookie".to_owned(), "token=private".to_owned())],
                },
                audio: None,
            })
        }

        fn save_media(
            &self,
            _item: &FetchedItem,
            _catalog_dir: &Path,
            destination: Option<&Path>,
            _options: &FetchOptions,
            cancel: &AtomicBool,
        ) -> Result<PathBuf, String> {
            match &self.save_behavior {
                SaveBehavior::FailOnceThenSucceed { attempts } => {
                    let attempt = attempts.fetch_add(1, Ordering::Relaxed);
                    if attempt == 0 {
                        return Err("transient network error".to_owned());
                    }
                    let dir = destination.unwrap();
                    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                    let target = dir.join("retried.mp4");
                    fs::write(&target, b"video-ok").map_err(|e| e.to_string())?;
                    Ok(target)
                }
                SaveBehavior::BlockUntilCancelled { started } => {
                    if let Some(tx) = started.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let deadline = Instant::now() + WAIT;
                    while !cancel.load(Ordering::Acquire) {
                        if Instant::now() >= deadline {
                            return Err("timed out waiting for cancel".to_owned());
                        }
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err("The download was cancelled.".to_owned())
                }
            }
        }

        fn saved_copy(&self, _catalog_dir: &Path, _source_url: &str) -> Option<PathBuf> {
            None
        }
    }

    fn stub_video_item(source_url: &str) -> FetchedItem {
        FetchedItem {
            path: PathBuf::new(),
            media_kind: MediaKind::Video,
            media_url: source_url.to_owned(),
            page_url: "https://example.com/gallery".to_owned(),
            links_to: None,
            stream: Some(url_catalog::StreamSource {
                url: source_url.to_owned(),
                referrer: None,
                max_video_height: Some(720),
                duration_seconds: Some(12.0),
                width: Some(1280),
                height: Some(720),
                title: Some("Stub Clip".to_owned()),
            }),
            hierarchy: url_catalog::UrlHierarchy {
                catalog: "example.com/gallery".to_owned(),
                page: "start page".to_owned(),
                linked_page: "/gallery".to_owned(),
            },
            page_number: None,
        }
    }

    #[test]
    fn download_failed_transitions_to_try_again_and_retries_to_completed() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        let backend = Arc::new(StubBackend {
            items: vec![stub_video_item("https://example.com/watch/retry")],
            stream_url: "https://example.com/stream.mp4".to_owned(),
            save_behavior: SaveBehavior::FailOnceThenSucceed {
                attempts: AtomicUsize::new(0),
            },
        });
        let plugin = UrlCatalogPlugin::with_backend(backend);
        let mut session = Session::spawn(plugin.clone(), data_dir);

        let entry = SourceEntry {
            plugin_id: PLUGIN_ID.to_owned(),
            entry_id: "e1".to_owned(),
            config: BTreeMap::from([(
                "url".to_owned(),
                ControlValue::Text("https://example.com/gallery".to_owned()),
            )]),
        };
        let items = session.collect_ingest(1, 1, vec![entry], 4);
        assert_eq!(
            items[0].facets.get("std.duration_s"),
            Some(&spatial_plugin_protocol::FacetValue::Float(12.0))
        );
        assert!(!items[0].facets.contains_key("std.duration_seconds"));
        let key = items[0].item_key.clone();

        // First attempt fails -> Failed("Try again").
        let dl_dir = temp.path().join("dl");
        session.request(
            2,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_DOWNLOAD,
                "job_id": "job-fail-1",
                "item_keys": [key],
                "download_directory": dl_dir.to_string_lossy()
            }),
        );
        session.ok(2);

        let failed = session.next_action_update("job-fail-1");
        assert_eq!(failed.status, ActionJobStatus::Failed);
        assert_eq!(failed.label.as_deref(), Some(LABEL_TRY_AGAIN));

        session.request(3, ACTION_STATE, json!({ "item_key": key }));
        let state_res: ActionListResult = serde_json::from_value(session.ok(3)).unwrap();
        assert_eq!(state_res.actions[0].label, LABEL_TRY_AGAIN);
        assert!(state_res.actions[0].state_authoritative);
        assert_eq!(
            state_res.actions[0].job_state.as_ref().unwrap().status,
            ActionJobStatus::Failed
        );
        assert!(!state_res.actions[0].disabled);

        // Retry succeeds -> Completed("Show in file browser").
        session.request(
            4,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_DOWNLOAD,
                "job_id": "job-retry-2",
                "item_keys": [key],
                "download_directory": dl_dir.to_string_lossy()
            }),
        );
        session.ok(4);

        let completed = session.next_action_update("job-retry-2");
        assert_eq!(completed.status, ActionJobStatus::Completed);
        assert_eq!(completed.label.as_deref(), Some(LABEL_SHOW_IN_FILE_BROWSER));
        assert!(Path::new(completed.result_path.as_deref().unwrap()).is_file());

        session.finish();
    }

    #[test]
    fn download_action_cancel_transitions_running_job_to_cancelled() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        let (tx, rx) = mpsc::channel();
        let backend = Arc::new(StubBackend {
            items: vec![stub_video_item("https://example.com/watch/slow")],
            stream_url: "https://example.com/stream.mp4".to_owned(),
            save_behavior: SaveBehavior::BlockUntilCancelled {
                started: Mutex::new(Some(tx)),
            },
        });
        let plugin = UrlCatalogPlugin::with_backend(backend);
        let mut session = Session::spawn(plugin.clone(), data_dir);

        let entry = SourceEntry {
            plugin_id: PLUGIN_ID.to_owned(),
            entry_id: "e1".to_owned(),
            config: BTreeMap::from([(
                "url".to_owned(),
                ControlValue::Text("https://example.com/gallery".to_owned()),
            )]),
        };
        let items = session.collect_ingest(1, 1, vec![entry], 4);
        let key = items[0].item_key.clone();

        session.request(
            2,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_DOWNLOAD,
                "job_id": "job-cancel-1",
                "item_keys": [key]
            }),
        );
        let start_res: ActionExecuteResult = serde_json::from_value(session.ok(2)).unwrap();
        assert_eq!(start_res.state.unwrap().status, ActionJobStatus::Running);
        rx.recv_timeout(WAIT).expect("worker started");

        // action.state reports Running("Saving…") while in flight.
        session.request(3, ACTION_STATE, json!({ "item_key": key }));
        let running_state: ActionListResult = serde_json::from_value(session.ok(3)).unwrap();
        assert!(running_state.actions[0].state_authoritative);
        assert_eq!(
            running_state.actions[0].job_state.as_ref().unwrap().status,
            ActionJobStatus::Running
        );
        assert_eq!(running_state.actions[0].label, LABEL_SAVING);
        assert!(running_state.actions[0].disabled);

        // Cancel the job cleanly.
        session.request(4, ACTION_CANCEL, json!({ "job_id": "job-cancel-1" }));
        session.ok(4);
        assert_eq!(
            session.next_action_update("job-cancel-1").status,
            ActionJobStatus::Cancelled
        );

        session.request(5, ACTION_STATE, json!({ "item_key": key }));
        let cancelled: ActionListResult = serde_json::from_value(session.ok(5)).unwrap();
        assert!(cancelled.actions[0].state_authoritative);
        assert_eq!(
            cancelled.actions[0].job_state.as_ref().unwrap().status,
            ActionJobStatus::Cancelled
        );

        session.finish();
    }

    #[test]
    fn concurrent_media_fetches_keep_their_own_bytes_and_stamps() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let stream_url = format!("http://{}/media.mp4", listener.local_addr().unwrap());
        let bodies: [&[u8]; 2] = [b"one", b"second"];
        let (first_connected, first_request) = mpsc::channel();
        let server = thread::spawn(move || {
            let deadline = Instant::now() + WAIT;
            let mut connections = Vec::new();
            while connections.len() < 2 {
                match listener.accept() {
                    Ok((stream, _)) => {
                        // macOS can inherit the listener's nonblocking mode.
                        // Read each request with the timeout set below.
                        stream.set_nonblocking(false).unwrap();
                        stream.set_read_timeout(Some(WAIT)).unwrap();
                        let mut reader = BufReader::new(stream);
                        let mut line = String::new();
                        loop {
                            line.clear();
                            assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                            if line == "\r\n" {
                                break;
                            }
                        }
                        if connections.is_empty() {
                            first_connected.send(()).unwrap();
                        }
                        connections.push(reader.into_inner());
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(
                            Instant::now() < deadline,
                            "Both fetches must miss the cache"
                        );
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("accept media request: {error}"),
                }
            }
            for (mut stream, body) in connections.into_iter().zip(bodies) {
                write!(stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len(),
                ).unwrap();
                stream.write_all(body).unwrap();
            }
        });

        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        let backend = Arc::new(StubBackend {
            items: vec![stub_video_item("https://example.com/watch/concurrent")],
            stream_url,
            save_behavior: SaveBehavior::FailOnceThenSucceed {
                attempts: AtomicUsize::new(0),
            },
        });
        let mut session = Session::spawn(UrlCatalogPlugin::with_backend(backend), data_dir.clone());
        session.request(
            1,
            PLUGIN_CONFIGURE,
            json!({
                "config_rev": 1, "settings": {"max_fetch_bytes": bodies[1].len()}
            }),
        );
        session.ok(1);
        let entry = SourceEntry {
            plugin_id: PLUGIN_ID.to_owned(),
            entry_id: "e1".to_owned(),
            config: BTreeMap::from([(
                "url".to_owned(),
                ControlValue::Text("https://example.com/gallery".to_owned()),
            )]),
        };
        let items = session.collect_ingest(2, 1, vec![entry], 4);
        let RepresentationAccess::PluginStream { handle } = &items[0].representations[0].access
        else {
            panic!("expected a stream handle");
        };
        let params = json!({
            "item_key": items[0].item_key, "handle": handle, "role": "primary", "mime": "video/mp4"
        });
        session.request(3, MEDIA_FETCH, params.clone());
        first_request.recv_timeout(WAIT).unwrap();
        session.request(4, MEDIA_FETCH, params);
        let mut results = BTreeMap::new();
        while results.len() < 2 {
            if let RpcMessage::Response(response) = session.next() {
                assert!(response.error.is_none(), "{:?}", response.error);
                let result: MediaFetchResult =
                    serde_json::from_value(response.result.unwrap()).unwrap();
                results.insert(response.id.as_u64().unwrap(), result);
            }
        }
        assert_ne!(results[&3].path, results[&4].path);
        for (id, body) in [3, 4].into_iter().zip(bodies) {
            let result = &results[&id];
            assert_eq!(fs::read(&result.path).unwrap(), body);
            assert!(
                matches!(result.stamp, Some(ContentStamp::File { size, .. }) if size == body.len() as u64)
            );
        }
        assert_eq!(
            data_dir
                .join("cache/v1/fetched")
                .read_dir()
                .unwrap()
                .count(),
            3
        );

        // A third live media.fetch RPC and a concurrent worker's startup call
        // must both leave earlier concurrent blob paths intact.
        session.request(
            5,
            MEDIA_FETCH,
            json!({
                "item_key": items[0].item_key,
                "handle": handle,
                "role": "primary",
                "mime": "video/mp4"
            }),
        );
        let _ = session.ok(5);
        let probe_worker = UrlCatalogPlugin::new();
        probe_worker.prepare_cache_dir(&data_dir).unwrap();
        for (id, body) in [3, 4].into_iter().zip(bodies) {
            assert_eq!(
                fs::read(&results[&id].path).unwrap(),
                body,
                "live request or sibling worker must not delete earlier blob"
            );
        }
        drop(probe_worker);

        server.join().unwrap();
        session.finish();

        // Once no worker holds the shared cache lock, exclusive maintenance
        // prunes the unreferenced blob while keeping the sidecar target. A
        // worker can hold it for a moment after its answer.
        let deadline = Instant::now() + WAIT;
        loop {
            ensure_versioned_cache(&data_dir, &PluginSettings::default()).unwrap();
            let fetched = data_dir.join("cache/v1/fetched").read_dir().unwrap();
            let kept = fetched.count();
            if kept == 2 {
                break;
            }
            assert!(kept == 3 && Instant::now() < deadline, "{kept} files kept");
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn media_fetch_enforces_max_bytes_for_content_length_and_streaming_bodies() {
        let (addr, _, _) = serve_media_fixture();
        for endpoint in ["/media/large.mp4", "/media/chunked.mp4"] {
            let temp = tempfile::tempdir().unwrap();
            let data_dir = temp.path().join("data");
            let backend = Arc::new(StubBackend {
                items: vec![stub_video_item("https://example.com/watch/huge")],
                stream_url: format!("{addr}{endpoint}"),
                save_behavior: SaveBehavior::FailOnceThenSucceed {
                    attempts: AtomicUsize::new(0),
                },
            });
            let plugin = UrlCatalogPlugin::with_backend(backend);
            let mut session = Session::spawn(plugin, data_dir.clone());

            session.request(
                1,
                PLUGIN_CONFIGURE,
                json!({ "config_rev": 1, "settings": { "max_fetch_bytes": 512 } }),
            );
            session.ok(1);

            let entry = SourceEntry {
                plugin_id: PLUGIN_ID.to_owned(),
                entry_id: "e1".to_owned(),
                config: BTreeMap::from([(
                    "url".to_owned(),
                    ControlValue::Text("https://example.com/gallery".to_owned()),
                )]),
            };
            let items = session.collect_ingest(2, 1, vec![entry], 4);
            let handle = match &items[0].representations[0].access {
                RepresentationAccess::PluginStream { handle } => handle.clone(),
                other => panic!("expected stream, got {other:?}"),
            };

            session.request(
                3,
                MEDIA_FETCH,
                json!({
                    "item_key": items[0].item_key,
                    "handle": handle,
                    "role": "primary",
                    "mime": "video/mp4"
                }),
            );
            let response = session.response(3);
            let error = response
                .error
                .expect("oversized media.fetch must return error");
            assert!(
                error.message.contains("max_fetch_bytes"),
                "unexpected error for {endpoint}: {}",
                error.message
            );
            // No leftover partial files in fetched dir.
            let fetched_entries: Vec<_> = fs::read_dir(data_dir.join("cache/v1/fetched"))
                .unwrap()
                .flatten()
                .collect();
            assert!(
                fetched_entries.is_empty(),
                "expected no partial files left behind for {endpoint}: {fetched_entries:?}"
            );

            session.finish();
        }
    }

    #[test]
    fn open_source_url_refuses_non_http_schemes() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        let backend = Arc::new(StubBackend {
            items: vec![stub_video_item("file:///etc/passwd")],
            stream_url: "https://example.com/stream.mp4".to_owned(),
            save_behavior: SaveBehavior::FailOnceThenSucceed {
                attempts: AtomicUsize::new(0),
            },
        });
        let plugin = UrlCatalogPlugin::with_backend(backend);
        let mut session = Session::spawn(plugin, data_dir);

        let entry = SourceEntry {
            plugin_id: PLUGIN_ID.to_owned(),
            entry_id: "e1".to_owned(),
            config: BTreeMap::from([(
                "url".to_owned(),
                ControlValue::Text("https://example.com/gallery".to_owned()),
            )]),
        };
        let items = session.collect_ingest(1, 1, vec![entry], 4);
        let key = items[0].item_key.clone();

        session.request(
            2,
            ACTION_EXECUTE,
            json!({
                "action_id": ACTION_OPEN_SOURCE_URL,
                "job_id": "job-bad-url",
                "item_keys": [key]
            }),
        );
        let err = session
            .response(2)
            .error
            .expect("file: URL must be refused");
        assert_eq!(err.code, RpcError::INVALID_PARAMS);

        session.finish();
    }

    #[test]
    fn source_ingest_paces_batches_by_credit_and_honors_cancel_request() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        // 20 items > INGEST_BATCH_SIZE (16) so ingest must send 2 batches.
        let stub_items: Vec<FetchedItem> = (0..20)
            .map(|i| stub_video_item(&format!("https://example.com/watch/v{i}")))
            .collect();
        let backend = Arc::new(StubBackend {
            items: stub_items,
            stream_url: "https://example.com/stream.mp4".to_owned(),
            save_behavior: SaveBehavior::FailOnceThenSucceed {
                attempts: AtomicUsize::new(0),
            },
        });
        let plugin = UrlCatalogPlugin::with_backend(backend);
        let mut session = Session::spawn(plugin, data_dir);

        let entry = SourceEntry {
            plugin_id: PLUGIN_ID.to_owned(),
            entry_id: "e-paged".to_owned(),
            config: BTreeMap::from([(
                "url".to_owned(),
                ControlValue::Text("https://example.com/gallery".to_owned()),
            )]),
        };
        let items = session.collect_ingest(1, 50, vec![entry.clone()], 1);
        assert_eq!(items.len(), 20);

        // Start another ingest with credit_window = 1, receive first batch, then cancel while waiting for credit.
        session.request(
            2,
            SOURCE_INGEST,
            json!({
                "ingest_id": 51,
                "entries": [entry],
                "credit_window": 1
            }),
        );
        let first_batch = loop {
            match session.next() {
                RpcMessage::Notification(note) if note.method == "plugin.log" => continue,
                RpcMessage::Notification(note) if note.method == SOURCE_ITEMS => {
                    let batch: SourceItemsBatchParams =
                        serde_json::from_value(note.params).unwrap();
                    if !batch.items.is_empty() {
                        break batch;
                    }
                    assert!(!batch.complete);
                    assert!(batch.progress_message.is_some() || !batch.warnings.is_empty());
                    session.notify("source.credit", json!({ "ingest_id": 51, "credits": 1 }));
                }
                other => panic!("expected source.items batch, got {other:?}"),
            }
        };
        assert!(!first_batch.complete);
        assert_eq!(first_batch.items.len(), 16);

        session.notify(CANCEL_REQUEST, json!({ "request_id": 2 }));
        let cancelled = session.response(2);
        assert_eq!(cancelled.error.unwrap().code, RpcError::CANCELLED);

        session.finish();
    }
}
