#![cfg(unix)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use spatial_plugin_embeddings::{config_panel, server, MANIFEST};
use spatial_plugin_protocol::content::methods::*;
use spatial_plugin_protocol::*;
use spatial_sdk::api::{ControlPanel, ControlPersist, ControlSection, ControlValues};
use spatial_sdk::{PluginIdentity, Result};

#[path = "roundtrip/layouts.rs"]
mod layouts;

const WAIT: Duration = Duration::from_secs(3);
const DIM: usize = 4;

struct Session {
    host: UnixStream,
    notices: VecDeque<PluginActivityNotice>,
    server: Option<thread::JoinHandle<Result<()>>>,
}

impl Session {
    fn start() -> Self {
        Self::with_data(Path::new(""))
    }
    fn with_data(data: &Path) -> Self {
        let (host, peer) = UnixStream::pair().unwrap();
        host.set_read_timeout(Some(WAIT)).unwrap();
        let reader = peer.try_clone().unwrap();
        let server = server().with_identity(PluginIdentity::default());
        let mut session = Self {
            host,
            notices: VecDeque::new(),
            server: Some(thread::spawn(move || server.run_over_streams(reader, peer))),
        };
        session.send_request(1, PLUGIN_HELLO, json!({
            "protocol_version": PROTOCOL_VERSION, "host_version": "1", "plugin_id": "builtin:embeddings",
            "alias": "embeddings", "data_dir": data
        }));
        let hello: PluginHelloResult = session.result(1);
        assert_eq!(hello.cache_version.as_deref(), Some("1"));
        assert_eq!(
            hello.capabilities,
            [
                "enricher",
                "layout",
                "layout_unproject",
                "action",
                "resource_pause",
                "resource_reclaim",
                "semantic_target",
            ]
        );
        session
    }

    fn configure(&mut self, socket: &Path, extra: Value) {
        let mut settings = json!({"socket_path": socket, "device": "cpu"});
        settings
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        self.send_request(
            2,
            PLUGIN_CONFIGURE,
            json!({"config_rev": 1, "settings": settings}),
        );
        self.result::<Value>(2);
    }

    fn send(&mut self, request: RpcMessage) {
        write_json_rpc(&mut self.host, &request).unwrap();
    }

    fn send_request(&mut self, id: u64, method: &str, params: Value) {
        self.send(RpcMessage::Request(RpcRequest::new(id, method, params)));
    }

    fn notify(&mut self, method: &str, params: Value) {
        self.send(RpcMessage::Notification(RpcNotification::new(
            method, params,
        )));
    }

    fn next(&mut self) -> RpcMessage {
        read_frame(&mut self.host, None)
            .expect("read plugin message")
            .expect("plugin ended")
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
                RpcMessage::Notification(activity) => {
                    assert_eq!(activity.method, PLUGIN_ACTIVITY);
                    self.notices
                        .push_back(serde_json::from_value(activity.params).unwrap());
                }
                other => panic!("expected response for {id}, received {other:?}"),
            }
        }
    }

    fn result<T: DeserializeOwned>(&mut self, id: u64) -> T {
        let reply = self.response(id);
        assert_eq!(reply.error, None);
        serde_json::from_value(reply.result.unwrap_or(Value::Null)).unwrap()
    }

    fn poll_fit(
        &mut self,
        pending: &TargetSessionInfo,
        next: &mut u64,
    ) -> Result<TargetSessionInfo, String> {
        let until = Instant::now() + WAIT;
        let req = TargetFit {
            target_id: pending.target_id.clone(),
            fit_id: pending.fit.as_ref().unwrap().fit_id.clone(),
            ..Default::default()
        };
        loop {
            let id = *next;
            *next += 1;
            self.send_request(id, TARGET_FIT, json!(req));
            let reply = self.response(id);
            if let Some(error) = reply.error {
                return Err(error.message);
            }
            let info: TargetSessionInfo = serde_json::from_value(reply.result.unwrap()).unwrap();
            if info.fit.is_none() {
                return Ok(info);
            }
            assert!(Instant::now() < until);
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn activity(&mut self) -> PluginActivityNotice {
        if let Some(notice) = self.notices.pop_front() {
            return notice;
        }
        let RpcMessage::Notification(activity) = self.next() else {
            panic!("expected plugin activity")
        };
        assert_eq!(activity.method, PLUGIN_ACTIVITY);
        serde_json::from_value(activity.params).unwrap()
    }

    fn enrich_async(&mut self, id: u64, items: &[EnrichBatchItem], controls: Value) {
        self.send_request(id, ENRICH_BATCH, json!({
            "enricher_id": "embeddings", "request_id": id, "items": items, "control_values": controls
        }));
    }

    fn enrich(&mut self, id: u64, items: &[EnrichBatchItem], controls: Value) -> EnrichBatchResult {
        self.enrich_async(id, items, controls);
        self.result(id)
    }

    fn project(
        &mut self,
        id: u64,
        items: &[u64],
        controls: Value,
        refit: bool,
    ) -> LayoutProjectResult {
        self.send_request(
            id,
            LAYOUT_PROJECT,
            json!({
                "layout_id": "embeddings", "item_ids": items, "control_values": controls,
                "activated": refit.then_some("refit"), "offset": 0, "limit": 100,
                "catalog_id": "fixture", "catalog_complete": true
            }),
        );
        self.result(id)
    }

    /// Projects as a host does once its enrichers have settled every item.
    fn project_settled(&mut self, id: u64, items: &[u64], controls: Value) -> LayoutProjectResult {
        self.send_request(
            id,
            LAYOUT_PROJECT,
            json!({
                "layout_id": "embeddings", "item_ids": items, "control_values": controls,
                "offset": 0, "limit": 100, "catalog_id": "fixture",
                "catalog_complete": true, "enrichment_settled": true
            }),
        );
        self.result(id)
    }

    fn finish(mut self) {
        self.send_request(900, PLUGIN_SHUTDOWN, Value::Null);
        self.result::<Value>(900);
        self.host.shutdown(Shutdown::Both).unwrap();
        self.server.take().unwrap().join().unwrap().unwrap();
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.host.shutdown(Shutdown::Both);
    }
}

#[derive(Clone)]
struct Request {
    connection: usize,
    body: Value,
}

type MockResponse = (Value, Vec<u8>);

struct Mock {
    requests: Arc<Mutex<Vec<Request>>>,
    stopping: Arc<AtomicBool>,
    accept: Option<thread::JoinHandle<()>>,
}

impl Mock {
    fn start(
        socket: &Path,
        handle: impl Fn(Value) -> MockResponse + Send + Sync + 'static,
    ) -> Self {
        let listener = UnixListener::bind(socket).unwrap();
        listener.set_nonblocking(true).unwrap();
        let stopping = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let handle = Arc::new(handle);
        let accept = {
            let stopping = Arc::clone(&stopping);
            let requests = Arc::clone(&requests);
            thread::spawn(move || {
                let mut connections = 0;
                while !stopping.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((socket, _)) => {
                            connections += 1;
                            let requests = Arc::clone(&requests);
                            let handle = Arc::clone(&handle);
                            thread::spawn(move || {
                                let mut socket = BufReader::new(socket);
                                let mut line = String::new();
                                loop {
                                    line.clear();
                                    if !matches!(socket.read_line(&mut line), Ok(n) if n > 0) {
                                        break;
                                    }
                                    let body: Value = serde_json::from_str(&line).unwrap();
                                    requests.lock().unwrap().push(Request {
                                        connection: connections,
                                        body: body.clone(),
                                    });
                                    let (header, binary) = handle(body);
                                    if header.is_null() {
                                        break;
                                    }
                                    let mut bytes = serde_json::to_vec(&header).unwrap();
                                    bytes.push(b'\n');
                                    bytes.extend(binary);
                                    if socket.get_mut().write_all(&bytes).is_err() {
                                        break;
                                    }
                                }
                            });
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(2))
                        }
                        Err(error) => panic!("accept mock connection: {error}"),
                    }
                }
            })
        };
        Self {
            requests,
            stopping,
            accept: Some(accept),
        }
    }

    fn calls(&self, name: &str) -> Vec<Request> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|request| request.body["cmd"] == name)
            .cloned()
            .collect()
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Relaxed);
        self.accept.take().unwrap().join().unwrap();
    }
}

fn ndjson(mut value: Value) -> MockResponse {
    value["protocol_version"] = json!(1);
    value["ok"] = json!(true);
    (value, Vec::new())
}

fn unsupported() -> MockResponse {
    remote_error("unknown_command", "unsupported command")
}

fn remote_error(code: &str, message: &str) -> MockResponse {
    (
        json!({"ok": false, "protocol_version": 1,
        "error": {"code": code, "message": message}}),
        Vec::new(),
    )
}

fn hello_v2() -> MockResponse {
    let modal = |id: &str, shared: &[&str]| {
        json!({
            "space_id": id, "model_id": "mock", "dimension": DIM, "dtype": "float32", "shared_with": shared
        })
    };
    (
        json!({
            "protocol_version": 2, "ok": true, "embedding_spaces": {
                "text": modal("visual", &["image", "pdf"]),
                "image": modal("visual", &["text", "pdf"]),
                "pdf": modal("visual", &["text", "image"]),
                "video": modal("visual", &["text", "image"]),
                "audio": modal("audio-only", &[]),
            }
        }),
        Vec::new(),
    )
}

fn indexed(rows: Vec<BinaryRow<'_>>) -> MockResponse {
    let (mut header, body) = binary(rows);
    header["layout_space_id"] = json!("visual");
    header["dim"] = json!(DIM);
    (header, body)
}

fn text(request: &Value) -> MockResponse {
    let vectors: Vec<_> = request["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|text| match text.as_str().unwrap() {
            "east" => [1.0f32, 0.0, 0.0, 0.0],
            "west" => [-1.0, 0.0, 0.0, 0.0],
            _ => [0.0, 1.0, 0.0, 0.0],
        })
        .collect();
    ndjson(json!({"layout_space_id": "visual", "dim": DIM, "vectors": vectors}))
}

type BinaryRow<'a> = (String, &'a str, &'a str, Option<String>, Option<[f32; DIM]>);

fn binary(rows: Vec<BinaryRow<'_>>) -> MockResponse {
    let mut groups = BTreeMap::<(&str, &str), Vec<_>>::new();
    let mut items = Vec::new();
    for (path, modality, space, digest, values) in rows {
        if let Some(values) = values {
            groups
                .entry((space, modality))
                .or_default()
                .push((path, digest, values));
        } else {
            items.push(json!({
                "path": path, "status": "unchanged", "modality": modality,
                "space_id": space, "dim": DIM, "sha256": digest, "stream_id": null, "vector_offset": null
            }));
        }
    }
    let mut raw = Vec::new();
    let mut streams = Vec::new();
    for ((space, modality), values) in groups {
        let id = format!("s{}", streams.len());
        streams.push(json!({
            "stream_id": id, "space_id": space, "modality": modality,
            "dtype": "float32", "endianness": "little", "dim": DIM, "count": values.len(),
            "byte_offset": raw.len(), "byte_length": values.len() * DIM * 4,
        }));
        for (offset, (path, digest, values)) in values.into_iter().enumerate() {
            items.push(json!({
                "path": path, "modality": modality, "space_id": space,
                "dim": DIM, "sha256": digest, "stream_id": id, "vector_offset": offset,
            }));
            for value in values {
                raw.extend(value.to_le_bytes());
            }
        }
    }
    (
        json!({
            "protocol_version": 2, "ok": true, "items": items, "binary_streams": streams,
            "total_binary_bytes": raw.len(),
        }),
        raw,
    )
}

fn ephemeral(request: &Value) -> MockResponse {
    let rows = request["paths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|path| {
            let path = path.as_str().unwrap();
            let bytes = fs::read(path).unwrap();
            let digest = hex::encode(Sha256::digest(&bytes));
            let (modality, space) = if path.ends_with(".wav") {
                ("audio", "audio-only")
            } else {
                ("image", "visual")
            };
            let values = if request["known_digests"][path] == digest {
                None
            } else {
                Some(match bytes[0] {
                    b'a' => [1.0, 0.0, 0.0, 0.0],
                    b'b' => [-1.0, 0.0, 0.0, 0.0],
                    b'c' => [0.0, 1.0, 0.0, 0.0],
                    _ => [0.0, 0.0, 1.0, 0.0],
                })
            };
            (path.to_owned(), modality, space, Some(digest), values)
        })
        .collect();
    binary(rows)
}

fn file(dir: &Path, name: &str, contents: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, contents).unwrap();
    fs::canonicalize(path).unwrap()
}

fn item(
    id: u64,
    path: &Path,
    local: bool,
    role: RepresentationRole,
    mime: &str,
) -> EnrichBatchItem {
    EnrichBatchItem {
        item_id: id,
        item_key: if local {
            ItemKey::file(path)
        } else {
            ItemKey::url_catalog("test", &id.to_string())
        },
        item_rev: 1,
        gen: format!("gen-{id}"),
        repr: Representation {
            role,
            mime: mime.to_owned(),
            access: RepresentationAccess::FilePath {
                path: path.to_str().unwrap().to_owned(),
            },
            width: None,
            height: None,
            duration_seconds: None,
            stamp: None,
        },
        facets: BTreeMap::new(),
    }
}

fn collect_widgets(value: &Value, fields: &mut BTreeMap<String, String>) {
    match value {
        Value::Array(items) => items.iter().for_each(|item| collect_widgets(item, fields)),
        Value::Object(object) => {
            if let Some(id) = value["id"].as_str().filter(|_| value["kind"].is_string()) {
                fields.insert(id.into(), value["persist"].as_str().expect(id).into());
            }
            object
                .values()
                .for_each(|item| collect_widgets(item, fields));
        }
        _ => {}
    }
}

fn assert_sections(result: &LayoutProjectResult) -> BTreeMap<String, String> {
    let mut widgets = BTreeMap::new();
    collect_widgets(&json!(result.sections), &mut widgets);
    let typed: Vec<ControlSection> = serde_json::from_value(json!(result.sections)).unwrap();
    assert!(!typed.is_empty());
    for id in ["dimensions", "sampler", "scale", "even_grid"] {
        assert_eq!(widgets[id], "view");
    }
    for id in ["query", "search_mode", "threshold", "top_k"] {
        assert_eq!(widgets[id], "none");
    }
    if let Some(persist) = widgets.get("refit") {
        assert_eq!(persist, "none");
    }
    widgets
}

#[test]
fn manifest_selects_multimodal_files_and_explicit_stream_fetch() {
    use spatial_plugin_protocol::content::{match_representations, SelectorMatch};
    let manifest = PluginManifest::parse_toml(MANIFEST).unwrap();
    assert_eq!(manifest.entry, "spatial-plugin-embeddings");
    assert_eq!(manifest.enrichers[0].provides, ["score:similarity"]);
    assert_eq!(manifest.layouts[0].score_axis, ScoreAxisPolicy::ZOverride);
    let selectors = &manifest.enrichers[0].accepts;
    let extensions: BTreeSet<_> = selectors
        .iter()
        .flat_map(|selector| &selector.extensions)
        .map(String::as_str)
        .collect();
    for ext in ["tiff", "webm", "wav", "pdf", "docx", "txt", "csv"] {
        assert!(extensions.contains(ext));
    }
    let mut image = item(
        1,
        Path::new("/fixture/image.png"),
        false,
        RepresentationRole::Primary,
        "image/png",
    )
    .repr;
    image.access = RepresentationAccess::PluginStream {
        handle: "stream".into(),
    };
    let thumb = item(
        2,
        Path::new("/fixture/thumb.png"),
        false,
        RepresentationRole::Thumbnail,
        "image/png",
    )
    .repr;
    assert_eq!(
        match_representations(selectors, &[image.clone(), thumb]),
        SelectorMatch::Direct(1)
    );
    assert_eq!(
        match_representations(selectors, &[image]),
        SelectorMatch::NeedsFetch(0)
    );
    let panel: ControlPanel = config_panel(&ControlValues::new());
    let fields: BTreeMap<_, _> = panel
        .walk()
        .into_iter()
        .filter(|(widget, _)| widget.value().is_some())
        .map(|(widget, _)| (widget.id(), widget.own_persist()))
        .collect();
    for id in [
        "daemon_command",
        "socket_path",
        "device",
        "gpu_contention",
        "auto_index",
        "batch_time_ms",
        "axis_apply_mode",
    ] {
        assert_eq!(fields[id], ControlPersist::None);
    }
}

#[test]
fn v2_round_trip_preserves_frozen_layout_and_skips_only_matching_digests() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let root = folder.path().join("indexed");
    fs::create_dir(&root).unwrap();
    let pdf = file(&root, "local.pdf", b"doc");
    let picture = file(&root, "local.png", b"a");
    let thumb = file(folder.path(), "thumb.png", b"c");
    let audio = file(folder.path(), "voice.wav", b"d");
    let added = file(folder.path(), "added.png", b"d");

    let daemon = Mock::start(&socket, {
        let pdf = pdf.to_str().unwrap().to_owned();
        let picture = picture.to_str().unwrap().to_owned();
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing": {"state": "idle"}})),
            "index_folders" => ndjson(json!({"state": "idle", "indexed": 2, "remaining": 0})),
            "vectors" => indexed(vec![
                (
                    pdf.clone(),
                    "pdf",
                    "visual",
                    None,
                    Some([-1.0, 0.0, 0.0, 0.0]),
                ),
                (
                    picture.clone(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                ),
            ]),
            "embed_paths" => ephemeral(&request),
            "embed_text" => text(&request),
            "search" | "search_paths" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root}));
    let items = [
        item(
            11,
            &pdf,
            true,
            RepresentationRole::Primary,
            "application/pdf",
        ),
        item(12, &picture, true, RepresentationRole::Primary, "image/png"),
        item(
            13,
            &thumb,
            false,
            RepresentationRole::Thumbnail,
            "image/png",
        ),
        item(14, &audio, false, RepresentationRole::Primary, "audio/wav"),
    ];
    let output = session.enrich(3, &items, json!({"query": "east"}));
    assert_eq!(output.results.len(), 4);
    assert_eq!(output.results[0].scores["similarity"], 0.0);
    assert_eq!(output.results[1].scores["similarity"], 1.0);
    assert_eq!(output.results[2].scores["similarity"], 0.5);
    assert_eq!(
        output.results[3].state,
        Some(EnricherItemState::NotApplicable {
            reason: "distinct embedding space: audio-only".into()
        })
    );
    assert_eq!(output.results[3].gen, "gen-14");
    assert_eq!(output.results[3].request_id, 3);
    let wire_output = serde_json::to_value(output).unwrap();
    assert!(wire_output["results"][1].get("vector").is_none());
    assert!(wire_output["results"][1].get("attributes").is_none());
    assert_eq!(daemon.calls("vectors")[0].body["binary"], true);
    assert_eq!(daemon.calls("vectors")[0].body["roots"], json!([root]));
    assert!(daemon.calls("index_folders").is_empty());
    let requests = daemon.calls("embed_paths");
    assert_eq!(requests.len(), 2);
    assert!(requests
        .iter()
        .all(|request| request.body["binary"] == true && request.body["persist"] == false));

    let continuous = json!({"even_grid": false});
    let first = session.project(4, &[11, 12, 13, 14, 99], continuous.clone(), false);
    assert_eq!(first.points.len(), 3);
    assert_ne!(first.points[0].position, first.points[1].position);
    assert!(first.points.iter().all(|point| !point.mutable_position));
    assert_eq!(
        first.unmapped_reasons[&14],
        "distinct embedding space: audio-only"
    );
    assert_eq!(first.unmapped_reasons[&99], "Waiting for an embedding");
    assert_sections(&first);

    let addition = item(15, &added, false, RepresentationRole::Poster, "image/png");
    session.enrich(5, &[addition], json!({}));
    // Item 99 still waits for its embedding, so the basis is not refitted on
    // the complete catalog yet.
    let new = session.project(6, &[11, 12, 13, 15, 99], continuous.clone(), false);
    assert_eq!(new.frame_id, first.frame_id);
    assert_eq!(&new.points[..3], first.points.as_slice());
    let refit = session.project(7, &[11, 12, 13, 15], continuous, true);
    assert_ne!(refit.frame_id, new.frame_id);
    assert_ne!(refit.points[0].position, new.points[0].position);

    let pick = session.project(
        8,
        &[11, 12, 13, 15],
        json!({"mode": "pick_components", "pc_x": "1", "pc_y": "0", "pc_z": "1"}),
        false,
    );
    assert_ne!(pick.frame_id, refit.frame_id);
    for id in [
        "text_axis_x_source",
        "text_axis_y_source",
        "text_axis_z_source",
    ] {
        assert_eq!(assert_sections(&pick)[id], "view");
    }
    assert!(pick.axis_labels[0].as_deref().unwrap().starts_with("PC2"));
    assert!(pick.axis_labels[1].as_deref().unwrap().starts_with("PC1"));

    let text_controls = json!({
        "mode": "text_axes", "text_axis_x_neg": "west", "text_axis_x_pos": "east",
        "text_axis_y_source": "pc:0", "dimensions": "2d", "scale": 1.0, "even_grid": false
    });
    let axes = session.project(9, &[11, 12, 13, 15], text_controls.clone(), false);
    assert_ne!(axes.frame_id, pick.frame_id);
    assert_eq!(
        axes.axis_pole_labels.as_ref().unwrap()[0],
        Some(["west".into(), "east".into()])
    );
    assert_eq!(axes.points[0].position[0], -12.0);
    assert_eq!(axes.points[1].position[0], 12.0);
    let fields = assert_sections(&axes);
    for id in ["text_axis_x_neg", "text_axis_x_pos", "text_axis_y_source"] {
        assert_eq!(fields[id], "view");
    }
    let mut place = text_controls;
    place["query"] = json!("east");
    place["search_mode"] = json!("place");
    let placed = session.project(10, &[11, 12, 13, 15], place.clone(), false);
    for (offset, limit, shown, markers) in [(0, 1, 0, 1), (1, 1, 1, 0), (0, 0, 0, 0)] {
        session.send_request(
            140 + offset + limit,
            LAYOUT_PROJECT,
            json!({
                "layout_id": "embeddings", "item_ids": [11, 12, 13, 15], "control_values": place,
                "offset": offset, "limit": limit, "catalog_id": "fixture", "catalog_complete": true
            }),
        );
        let page: LayoutProjectResult = session.result(140 + offset + limit);
        assert_eq!(
            (page.points.len(), page.synthetic_points.len()),
            (shown, markers)
        );
    }
    assert_eq!(placed.frame_id, axes.frame_id);
    assert_eq!(placed.synthetic_points[0].media_type, "query");
    assert_eq!(
        placed.synthetic_points[0].position,
        placed.points[0].position
    );
    assert!(placed.points.iter().all(|point| point.mutable_position));

    let unchanged = session.enrich(11, &items[2..3], json!({"query": "east"}));
    assert_eq!(unchanged.results[0].scores["similarity"], 0.5);
    fs::write(&thumb, b"b").unwrap();
    let replaced = session.enrich(12, &items[2..3], json!({"query": "east"}));
    assert_eq!(replaced.results[0].scores["similarity"], 0.0);
    let last = daemon.calls("embed_paths");
    let digest = hex::encode(Sha256::digest(b"c"));
    assert!(last[last.len() - 2..]
        .iter()
        .all(|call| call.body["known_digests"][thumb.to_str().unwrap()] == digest));
    let filtered = session.project(
        13,
        &[11, 12, 13, 15],
        json!({"query": "east", "search_mode": "filter", "threshold": 0.6, "top_k": 1}),
        false,
    );
    assert_eq!(
        filtered
            .points
            .iter()
            .map(|point| point.item_id)
            .collect::<Vec<_>>(),
        [12]
    );
    assert_eq!(filtered.excluded_ids, BTreeSet::from([11, 13, 15]));
    assert!(filtered.unmapped_reasons.is_empty());
    assert_eq!(filtered.scores.unwrap().values[&12].score, 1.0);
    // The enrichment and the text that requests ask for each keep a
    // connection of their own.
    let hello = daemon.calls("hello");
    assert_eq!(hello.len(), 2);
    let connections: BTreeSet<_> = hello.iter().map(|hello| hello.connection).collect();
    assert_eq!(connections.len(), 2);
    session.finish();
}

#[test]
fn v1_fallback_indexes_multimodal_root_and_embeds_selected_representations() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let root = folder.path().join("indexed");
    fs::create_dir(&root).unwrap();
    let pdf = file(&root, "local.pdf", b"pdf");
    let audio = file(&root, "local.wav", b"audio");
    let thumb = file(folder.path(), "thumbnail.png", b"thumb");
    let poster = file(folder.path(), "poster.png", b"poster");
    let fetched = file(folder.path(), "fetched.png", b"fetched");
    let daemon = Mock::start(&socket, {
        let root = root.clone();
        let pdf = pdf.clone();
        let audio = audio.clone();
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => (
                json!({"ok": false, "protocol_version": 1, "error": {"code": "unknown_command", "message": "hello"}}),
                Vec::new(),
            ),
            "status" => ndjson(json!({"indexing": {"roots": [root]}})),
            "index_folders" => ndjson(json!({"state": "idle", "indexed": 2, "remaining": 0})),
            "vectors" => ndjson(json!({"layout_space_id": "visual", "dim": DIM, "vectors": {
                pdf.to_str().unwrap(): [1.0, 0.0, 0.0, 0.0],
                audio.to_str().unwrap(): [0.0, 0.0, 1.0, 0.0]
            }})),
            "embed_images" => {
                let vectors: BTreeMap<_, _> = request["paths"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|path| (path.as_str().unwrap(), [-1.0, 0.0, 0.0, 0.0]))
                    .collect();
                ndjson(json!({"layout_space_id": "visual", "dim": DIM, "vectors": vectors}))
            }
            "embed_text" => text(&request),
            "search" | "search_paths" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({}));
    let items = [
        item(
            1,
            &pdf,
            true,
            RepresentationRole::Primary,
            "application/pdf",
        ),
        item(2, &audio, true, RepresentationRole::Primary, "audio/wav"),
        item(3, &thumb, false, RepresentationRole::Thumbnail, "image/png"),
        item(4, &poster, false, RepresentationRole::Poster, "image/png"),
        item(5, &fetched, false, RepresentationRole::Primary, "image/png"),
    ];
    let result = session.enrich(3, &items, json!({"query": "east"}));
    assert_eq!(result.results.len(), 5);
    assert!(result
        .results
        .iter()
        .all(|item| item.state == Some(EnricherItemState::Done)));
    assert_eq!(result.results[0].scores["similarity"], 1.0);
    assert_eq!(result.results[1].scores["similarity"], 0.5);
    assert_eq!(result.results[2].scores["similarity"], 0.0);
    assert!(daemon.calls("index_folders").is_empty());
    assert_eq!(daemon.calls("vectors")[0].body["roots"], json!([root]));
    assert_ne!(daemon.calls("vectors")[0].body["binary"], true);
    let images = daemon.calls("embed_images");
    assert_eq!(images.len(), 2);
    assert!(images.iter().all(|call| call.body["persist"] == false));
    assert_eq!(
        images
            .iter()
            .map(|call| call.body["paths"].as_array().unwrap().len())
            .sum::<usize>(),
        3
    );
    assert!(daemon.calls("embed_paths").is_empty());
    session.finish();
}

#[test]
fn queries_finish_while_bulk_is_blocked_and_cancel_stops_the_slice() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let ready = file(folder.path(), "ready.png", b"a");
    let slow = file(folder.path(), "slow.png", b"c");
    let slow_path = slow.to_str().unwrap().to_owned();
    let (entered_tx, entered) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "embed_paths" => {
                if request["paths"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|path| *path == slow_path)
                {
                    entered_tx.send(()).unwrap();
                    let _ = release_rx.lock().unwrap().recv_timeout(WAIT);
                }
                ephemeral(&request)
            }
            "embed_text" => text(&request),
            "search" | "search_paths" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"batch_time_ms": 50}));
    let ready = item(1, &ready, false, RepresentationRole::Thumbnail, "image/png");
    session.enrich(3, &[ready], json!({}));
    let slow = item(2, &slow, false, RepresentationRole::Poster, "image/png");
    session.enrich_async(4, &[slow], json!({}));
    entered.recv_timeout(WAIT).unwrap();

    let start = Instant::now();
    let result = session.project(
        5,
        &[1, 2],
        json!({"query": "east", "search_mode": "place"}),
        false,
    );
    assert!(start.elapsed() < Duration::from_secs(1));
    assert_eq!(result.synthetic_points.len(), 1);
    assert_eq!(result.unmapped_reasons[&2], "Waiting for an embedding");
    assert_ne!(
        daemon.calls("embed_text")[0].connection,
        daemon.calls("embed_paths")[1].connection
    );

    let start = Instant::now();
    session.notify(CANCEL_REQUEST, json!({"request_id": 4}));
    assert_eq!(session.response(4).error.unwrap().code, RpcError::CANCELLED);
    assert!(start.elapsed() < Duration::from_millis(500));
    release.send(()).unwrap();
    session.finish();
}

fn gpu_status(supports_gpu: bool) -> MockResponse {
    ndjson(json!({"gpu": {
        "supports_gpu": supports_gpu, "gpu_resident": false,
        "driver_vram_free_bytes": 8_u64 * 1024 * 1024 * 1024,
        "peak_vram_mib": 1024, "active_leases": []
    }, "backend": {"default_layout_space_id": "mock:mean"}}))
}

fn auto_gpu_after_yield(free_after_yield: u64, acknowledge: bool) {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "poster.png", b"a");
    let yielded = Arc::new(AtomicBool::new(false));
    let daemon = Mock::start(&socket, {
        let yielded = Arc::clone(&yielded);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => {
                let (mut status, bytes) = gpu_status(true);
                status["gpu"]["driver_vram_free_bytes"] =
                    json!(if yielded.load(Ordering::Acquire) {
                        free_after_yield
                    } else {
                        0
                    });
                (status, bytes)
            }
            "embed_paths" => ephemeral(&request),
            "search" | "search_paths" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(
        &socket,
        json!({
            "device": "auto", "gpu_contention": "borrow_viewer", "yield_timeout_ms": 100
        }),
    );
    session.enrich_async(
        3,
        &[item(
            1,
            &path,
            false,
            RepresentationRole::Poster,
            "image/png",
        )],
        json!({}),
    );
    let activity = session.activity();
    assert!(activity.busy_local_gpu && activity.local_gpu_shared);
    assert_eq!(daemon.calls("status").len(), 1);
    assert!(daemon.calls("embed_paths").is_empty());
    if acknowledge {
        yielded.store(true, Ordering::Release);
        session.notify(
            "host.yield_ack",
            json!({"seq": activity.yield_request.unwrap()}),
        );
    }
    let outcome = &session.result::<EnrichBatchResult>(3).results[0];
    assert_eq!(daemon.calls("status").len(), 2);
    if free_after_yield > 0 && acknowledge {
        assert_eq!(outcome.state, Some(EnricherItemState::Done));
        assert_eq!(daemon.calls("embed_paths")[0].body["device"], "gpu");
    } else {
        assert_eq!(outcome.state, Some(EnricherItemState::Pending));
        assert!(outcome.background_pending);
        assert!(daemon.calls("embed_paths").is_empty());
    }
    assert_eq!(session.activity(), PluginActivityNotice::default());
    if outcome.background_pending {
        let notice = session.activity();
        assert_eq!(
            notice.message.as_deref(),
            Some("Waiting for GPU memory (press Y to lend)")
        );
        assert!(notice.yield_request.is_none());
    }
    session.finish();
}

#[test]
fn auto_rechecks_low_vram_after_the_viewer_yields() {
    auto_gpu_after_yield(8 * 1024 * 1024 * 1024, true);
}

#[test]
fn borrowed_gpu_work_defers_when_vram_stays_low() {
    auto_gpu_after_yield(0, true);
}

#[test]
fn deferred_borrow_clears_the_request_after_timeout() {
    auto_gpu_after_yield(0, false);
}

#[test]
fn auto_respects_an_external_gpu_lease_without_requesting_yield() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "poster.png", b"a");
    let daemon = Mock::start(&socket, |request| match request["cmd"].as_str().unwrap() {
        "hello" => hello_v2(),
        "status" => {
            let (mut status, bytes) = gpu_status(true);
            status["gpu"]["active_leases"] = json!([{"lease_id": "external"}]);
            (status, bytes)
        }
        "embed_paths" => ephemeral(&request),
        "search" | "search_paths" => unsupported(),
        cmd => panic!("unexpected media-index command {cmd}"),
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"device": "auto"}));
    let input = item(1, &path, false, RepresentationRole::Poster, "image/png");
    let out = session.enrich(3, &[input], json!({}));
    assert_eq!(out.results[0].state, Some(EnricherItemState::Pending));
    assert!(out.results[0].background_pending);
    let notice = session.activity();
    assert_eq!(notice.message.as_deref(), Some("Waiting for GPU memory"));
    assert!(!notice.local_gpu_shared);
    assert!(notice.yield_request.is_none());
    assert!(daemon.calls("embed_paths").is_empty());
    session.finish();
}

#[test]
fn interactive_text_retries_on_cpu_when_the_admitted_gpu_becomes_unavailable() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let daemon = Mock::start(&socket, |request| match request["cmd"].as_str().unwrap() {
        "hello" => hello_v2(),
        "status" => gpu_status(true),
        "embed_text" if request["device"] == "gpu" => {
            remote_error("insufficient_vram", "GPU memory changed")
        }
        "embed_text" => text(&request),
        cmd => panic!("unexpected media-index command {cmd}"),
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"device": "gpu"}));
    session.enrich(3, &[], json!({"query": "east"}));
    let notice = session.activity();
    assert!(notice.busy_local_gpu);
    assert!(notice.yield_request.is_none());
    assert!(!notice.local_gpu_shared);
    assert_eq!(session.activity(), PluginActivityNotice::default());
    let devices: Vec<_> = daemon
        .calls("embed_text")
        .into_iter()
        .map(|call| call.body["device"].clone())
        .collect();
    assert_eq!(devices, [json!("gpu"), json!("cpu")]);
    session.finish();
}

#[test]
fn indexing_off_reads_vectors_without_estimating_or_indexing() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "indexed.png", b"a");
    let daemon = Mock::start(&socket, {
        let path = path.clone();
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "vectors" => indexed(vec![(
                path.to_string_lossy().into_owned(),
                "image",
                "visual",
                None,
                Some([1.0, 0.0, 0.0, 0.0]),
            )]),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(
        &socket,
        json!({"device": "auto", "roots": folder.path(), "auto_index": "off"}),
    );
    let out = session.enrich(
        3,
        &[item(
            1,
            &path,
            true,
            RepresentationRole::Primary,
            "image/png",
        )],
        json!({}),
    );
    assert_eq!(out.results[0].state, Some(EnricherItemState::Done));
    assert!(daemon.calls("estimate").is_empty());
    assert!(daemon.calls("index_folders").is_empty());
    assert_eq!(session.activity().progress, Some((1, 1)));
    session.finish();
}

#[test]
fn cold_root_publishes_each_slice_without_waiting_for_completion() {
    use std::sync::atomic::AtomicUsize;

    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let paths: Vec<_> = (0..7)
        .map(|i| file(folder.path(), &format!("{i}.png"), b"a"))
        .collect();
    let daemon = Mock::start(&socket, {
        let paths = paths.clone();
        let done = AtomicUsize::new(0);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({
                "indexing": {"state": "idle"},
                "backend": {"default_layout_space_id": "visual:mean"},
                "gpu": {"supports_gpu": false, "gpu_resident": false,
                        "peak_vram_mib": 0, "active_leases": []}
            })),
            "estimate" => {
                thread::sleep(Duration::from_millis(300));
                ndjson(json!({"pending_files":paths.len() - done.load(Ordering::Relaxed)}))
            }
            "index_folders" => {
                let steps = request["steps"].as_u64().unwrap() as usize;
                let batch_size = request["batch_size"].as_u64().unwrap() as usize;
                let count = (steps * batch_size).min(paths.len() - done.load(Ordering::Relaxed));
                let new = done.fetch_add(count, Ordering::Relaxed) + count;
                ndjson(json!({"state": "idle", "indexed": count, "remaining": paths.len() - new}))
            }
            "vectors" => {
                thread::sleep(Duration::from_millis(300));
                indexed(
                    paths
                        .iter()
                        .take(done.load(Ordering::Relaxed))
                        .map(|path| {
                            (
                                path.to_str().unwrap().into(),
                                "image",
                                "visual",
                                None,
                                Some([1.0, 0.0, 0.0, 0.0]),
                            )
                        })
                        .collect(),
                )
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(
        &socket,
        json!({"roots": folder.path(), "batch_time_ms": 200, "device":"auto", "gpu_contention":"cpu"}),
    );
    let items: Vec<_> = paths
        .iter()
        .enumerate()
        .map(|(i, path)| {
            item(
                i as u64 + 1,
                path,
                true,
                RepresentationRole::Primary,
                "image/png",
            )
        })
        .collect();
    for (id, ready) in [(3, 1), (4, 3), (5, 7)] {
        let result = session.enrich(id, &items, json!({}));
        assert_eq!(
            result
                .results
                .iter()
                .filter(|item| item.state == Some(EnricherItemState::Done))
                .count(),
            ready
        );
        assert_eq!(
            result
                .results
                .iter()
                .filter(|item| item.state == Some(EnricherItemState::Pending))
                .count(),
            7 - ready
        );
        assert!(result.sections[0]["children"][0]["value"]
            .as_str()
            .unwrap()
            .contains(&format!("{ready} / 7")));
    }
    let requested_files: Vec<_> = daemon
        .calls("index_folders")
        .into_iter()
        .map(|call| {
            (
                call.body["steps"].as_u64().unwrap(),
                call.body["batch_size"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(requested_files, [(1, 1), (1, 2), (1, 4)]);
    // Initial estimate runs once; subsequent slices track `step.remaining`.
    assert_eq!(daemon.calls("estimate").len(), 1);
    session.finish();
}

#[test]
fn restart_settles_already_indexed_items_before_running_batched_indexing() {
    use std::sync::atomic::AtomicUsize;

    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let paths: Vec<_> = (0..8)
        .map(|i| file(folder.path(), &format!("{i}.png"), b"a"))
        .collect();
    // Simulate a restart where files 0..4 are already indexed in SQLite and 4..8 are pending.
    let done = Arc::new(AtomicUsize::new(4));
    let daemon = Mock::start(&socket, {
        let paths = paths.clone();
        let done = Arc::clone(&done);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({
                "indexing": {"state": "idle"},
                "backend": {"default_layout_space_id": "visual:mean"},
                "gpu": {
                    "supports_gpu": true,
                    "gpu_resident": true,
                    "driver_vram_free_bytes": 16_000_000_000u64,
                    "peak_vram_mib": 4096,
                    "active_gpu_rpcs": 0,
                    "active_leases": []
                }
            })),
            "estimate" => {
                ndjson(json!({"pending_files": paths.len() - done.load(Ordering::Relaxed)}))
            }
            "index_folders" => {
                let steps = request["steps"].as_u64().unwrap() as usize;
                let batch_size = request["batch_size"].as_u64().unwrap() as usize;
                let remaining = paths.len() - done.load(Ordering::Relaxed);
                let count = (steps * batch_size).min(remaining);
                let new = done.fetch_add(count, Ordering::Relaxed) + count;
                ndjson(json!({"state": "idle", "indexed": count, "remaining": paths.len() - new}))
            }
            "vectors" => indexed(
                paths
                    .iter()
                    .take(done.load(Ordering::Relaxed))
                    .map(|path| {
                        (
                            path.to_str().unwrap().into(),
                            "image",
                            "visual",
                            None,
                            Some([1.0, 0.0, 0.0, 0.0]),
                        )
                    })
                    .collect(),
            ),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": folder.path(), "device": "auto"}));
    let make_item = |i: usize| {
        item(
            i as u64 + 1,
            &paths[i],
            true,
            RepresentationRole::Primary,
            "image/png",
        )
    };
    // Batch 1 mixes already-indexed (0, 1) and unindexed (4, 5): hydrates vectors
    // once and settles (0, 1) immediately without blocking on index_folders.
    let batch1 = session.enrich(
        3,
        &[make_item(0), make_item(1), make_item(4), make_item(5)],
        json!({}),
    );
    assert_eq!(batch1.results[0].state, Some(EnricherItemState::Done));
    assert_eq!(batch1.results[1].state, Some(EnricherItemState::Done));
    assert_eq!(batch1.results[2].state, Some(EnricherItemState::Pending));
    assert_eq!(batch1.results[3].state, Some(EnricherItemState::Pending));
    assert_eq!(daemon.calls("vectors").len(), 1);
    assert_eq!(daemon.calls("estimate").len(), 1);
    assert!(daemon.calls("index_folders").is_empty());

    // Batch 2 mixes already-indexed (2, 3) and unindexed (6, 7): settles (2, 3)
    // directly from memory with ZERO daemon RPCs.
    let status_before = daemon.calls("status").len();
    let batch2 = session.enrich(
        4,
        &[make_item(2), make_item(3), make_item(6), make_item(7)],
        json!({}),
    );
    assert_eq!(batch2.results[0].state, Some(EnricherItemState::Done));
    assert_eq!(batch2.results[1].state, Some(EnricherItemState::Done));
    assert_eq!(batch2.results[2].state, Some(EnricherItemState::Pending));
    assert_eq!(batch2.results[3].state, Some(EnricherItemState::Pending));
    assert_eq!(daemon.calls("vectors").len(), 1);
    assert_eq!(daemon.calls("status").len(), status_before);
    assert!(daemon.calls("index_folders").is_empty());

    // Batch 3 asks for the 4 remaining unindexed items with lend_gpu=true:
    // indexes all 4 in a single batched GPU call (`batch_size == 4`, not 1).
    session.send_request(
        5,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 5,
            "items": [make_item(4), make_item(5), make_item(6), make_item(7)],
            "control_values": {},
            "lend_gpu": true,
        }),
    );
    let batch3: EnrichBatchResult = session.result(5);
    assert!(batch3
        .results
        .iter()
        .all(|out| out.state == Some(EnricherItemState::Done)));
    let calls = daemon.calls("index_folders");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].body["batch_size"], json!(4));
    assert_eq!(calls[0].body["steps"], json!(1));
    assert_eq!(daemon.calls("estimate").len(), 1);
    session.finish();
}

#[test]
fn root_transport_error_keeps_items_pending_and_retries() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "cold.png", b"a");
    let daemon = Mock::start(&socket, {
        let path = path.clone();
        let first = AtomicBool::new(true);
        let indexed_file = AtomicBool::new(false);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing": {"state":"idle"}})),
            "index_folders" if first.swap(false, Ordering::Relaxed) => (Value::Null, vec![]),
            "index_folders" => {
                indexed_file.store(true, Ordering::Relaxed);
                ndjson(json!({"state":"idle", "indexed":1, "remaining":0}))
            }
            "vectors" if !indexed_file.load(Ordering::Relaxed) => indexed(vec![]),
            "vectors" => indexed(vec![(
                path.to_str().unwrap().into(),
                "image",
                "visual",
                None,
                Some([1.0, 0.0, 0.0, 0.0]),
            )]),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": folder.path()}));
    let items = [item(
        1,
        &path,
        true,
        RepresentationRole::Primary,
        "image/png",
    )];
    for id in 3..=4 {
        let result = session.enrich(id, &items, json!({}));
        assert_eq!(result.results[0].state, Some(EnricherItemState::Pending));
        assert!(result.sections[0]["children"][0]["value"]
            .as_str()
            .unwrap()
            .contains("retrying"));
    }
    assert_eq!(daemon.calls("index_folders").len(), 1);
    thread::sleep(Duration::from_secs(2));
    let result = session.enrich(5, &items, json!({}));
    assert_eq!(result.results[0].state, Some(EnricherItemState::Done));
    let calls = daemon.calls("index_folders");
    assert_eq!(calls.len(), 2);
    assert_ne!(calls[0].connection, calls[1].connection);
    session.finish();
}

#[test]
fn daemon_failure_and_stall_are_reported_as_distinct_terminal_states() {
    for (daemon_state, label, requests) in [("failed", "failed", 1), ("idle", "stalled", 2)] {
        let folder = tempfile::tempdir().unwrap();
        let socket = folder.path().join("media.sock");
        let path = file(folder.path(), "cold.png", b"a");
        let daemon = Mock::start(&socket, move |request| {
            match request["cmd"].as_str().unwrap() {
                "hello" => hello_v2(),
                "status" => ndjson(json!({"indexing": {"state": "idle"}})),
                "index_folders" => {
                    ndjson(json!({"state": daemon_state, "indexed": 0, "remaining": 1}))
                }
                "vectors" => indexed(vec![]),
                cmd => panic!("unexpected media-index command {cmd}"),
            }
        });
        let mut session = Session::start();
        session.configure(&socket, json!({"roots": folder.path()}));
        let items = [item(
            1,
            &path,
            true,
            RepresentationRole::Primary,
            "image/png",
        )];
        for id in 0..requests {
            let result = session.enrich(3 + id, &items, json!({}));
            if id + 1 == requests {
                assert!(matches!(
                    result.results[0].state,
                    Some(EnricherItemState::Failed { .. })
                ));
                assert!(result.sections[0]["children"][0]["value"]
                    .as_str()
                    .unwrap()
                    .contains(label));
            } else {
                assert_eq!(result.results[0].state, Some(EnricherItemState::Pending));
            }
        }
        assert_eq!(daemon.calls("index_folders").len(), requests as usize);
        session.finish();
    }
}

#[test]
fn native_hybrid_scores_preserve_unit_provenance_and_highlight_frame() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let root = folder.path().join("indexed");
    fs::create_dir(&root).unwrap();
    let document = file(&root, "page.pdf", b"doc");
    let indexed_image = file(&root, "image.png", b"b");
    let video = file(folder.path(), "clip.mp4", b"video");
    let daemon = Mock::start(&socket, {
        let document = document.clone();
        let indexed_image = indexed_image.clone();
        let video = video.clone();
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing": {"state":"idle"}})),
            "index_folders" => ndjson(json!({"state":"idle", "remaining":0})),
            "vectors" if request["roots"] == json!([video]) => indexed(vec![(
                video.to_str().unwrap().into(),
                "video",
                "visual",
                None,
                Some([0.0, 1.0, 0.0, 0.0]),
            )]),
            "vectors" => indexed(vec![
                (
                    document.to_str().unwrap().into(),
                    "pdf",
                    "visual",
                    None,
                    Some([-1.0, 0.0, 0.0, 0.0]),
                ),
                (
                    indexed_image.to_str().unwrap().into(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                ),
            ]),
            "embed_paths" => binary(vec![(
                video.to_str().unwrap().into(),
                "video",
                "visual",
                None,
                Some([0.0, 1.0, 0.0, 0.0]),
            )]),
            "embed_text" => text(&request),
            "search" if request["mode"] == "semantic" => ndjson(json!({"mode":"semantic", "hits":[
                {"path":document, "kind":"pdf", "score":0.1, "page":4},
                {"path":indexed_image, "kind":"image", "score":0.9}
            ]})),
            "search" => ndjson(json!({"mode":"hybrid", "hits":[
                {"path":document, "kind":"pdf", "score":0.95, "page":4, "box":[0.1,0.2,0.3,0.4], "snippet":"Exact OCR hit"},
                {"path":document, "kind":"pdf", "score":0.81, "page":8},
                {"path":indexed_image, "kind":"image", "score":0.2}
            ]})),
            "search_paths" => ndjson(json!({"query":"east", "query_space_id":"visual", "hits":[
                {"path":video, "modality":"video", "space_id":"visual", "sha256":"example", "score":0.81,
                    "time_range":[12.5,15.0], "snippet":"Transcript match"}
            ], "statuses":[]})),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root}));
    session.enrich(
        3,
        &[
            item(
                1,
                &document,
                true,
                RepresentationRole::Primary,
                "application/pdf",
            ),
            item(
                2,
                &indexed_image,
                true,
                RepresentationRole::Primary,
                "image/png",
            ),
            item(3, &video, false, RepresentationRole::Primary, "video/mp4"),
        ],
        json!({}),
    );
    let original = session.project(4, &[1, 2, 3], json!({}), false);
    let highlight = session.project(
        5,
        &[1, 2, 3],
        json!({"query":"east","threshold":0.3,"top_k":2}),
        false,
    );
    assert_eq!(highlight.frame_id, original.frame_id);
    assert_eq!(highlight.points, original.points);
    let scores = highlight.scores.unwrap().values;
    assert_eq!(scores.keys().copied().collect::<Vec<_>>(), [1, 3]);
    assert_eq!(scores[&1].score, 0.95);
    assert!(scores[&1].detail.as_ref().unwrap().contains("page 4"));
    assert!(scores[&1]
        .detail
        .as_ref()
        .unwrap()
        .contains("Exact OCR hit"));
    assert!(scores[&1].detail.as_ref().unwrap().contains("region"));
    assert!(scores[&3].detail.as_ref().unwrap().contains("12.5–15.0 s"));
    assert!((scores[&3].score - 0.81 * 0.85).abs() < 1e-6);

    let place = session.project(
        6,
        &[1, 2, 3],
        json!({"query":"east","search_mode":"place","even_grid":false}),
        false,
    );
    // The exact OCR hit leads a hybrid search and trails a semantic one. The
    // standalone video keeps its unweighted similarity, halfway between.
    let heights: BTreeMap<_, _> = place
        .points
        .iter()
        .map(|point| (point.item_id, point.position[2]))
        .collect();
    assert!((heights[&1] + 12.0).abs() < 1e-4, "{heights:?}");
    assert!((heights[&2] - 12.0).abs() < 1e-4, "{heights:?}");
    assert!(heights[&3].abs() < 1e-4, "{heights:?}");
    assert_eq!(place.synthetic_points[0].position[2], 12.0);
    let modes: Vec<_> = daemon
        .calls("search")
        .iter()
        .map(|call| call.body["mode"].clone())
        .collect();
    assert_eq!(modes, ["hybrid", "semantic"]);
    assert_eq!(daemon.calls("search_paths").len(), 1);
    assert_eq!(daemon.calls("search")[0].body["roots"], json!([root]));
    assert_eq!(
        daemon.calls("search_paths")[0].body["paths"],
        json!([video])
    );
    assert_eq!(daemon.calls("search_paths")[0].body["persist"], false);
    session.finish();
}

#[test]
fn place_uses_cosine_scores_when_the_daemon_has_no_semantic_mode() {
    for rejection in [Some("invalid_search_mode"), Some("invalid_request"), None] {
        let folder = tempfile::tempdir().unwrap();
        let socket = folder.path().join("media.sock");
        let named = file(folder.path(), "east.png", b"a");
        let similar = file(folder.path(), "other.png", b"b");
        let daemon = Mock::start(&socket, {
            let (named, similar) = (named.clone(), similar.clone());
            move |request| match request["cmd"].as_str().unwrap() {
                "hello" => hello_v2(),
                "status" => ndjson(json!({"indexing":{"state":"idle"}})),
                "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
                "vectors" => indexed(vec![
                    (
                        named.to_str().unwrap().into(),
                        "image",
                        "visual",
                        None,
                        Some([0.0, 1.0, 0.0, 0.0]),
                    ),
                    (
                        similar.to_str().unwrap().into(),
                        "image",
                        "visual",
                        None,
                        Some([1.0, 0.0, 0.0, 0.0]),
                    ),
                ]),
                "embed_text" => text(&request),
                "search" if rejection.is_some() && request["mode"] == "semantic" => {
                    remote_error(rejection.unwrap(), "unknown mode")
                }
                "search" => ndjson(json!({"mode":"hybrid", "hits":[
                    {"path":named, "kind":"image", "score":1.0},
                    {"path":similar, "kind":"image", "score":0.8}
                ]})),
                cmd => panic!("unexpected media-index command {cmd}"),
            }
        });
        let mut session = Session::start();
        session.configure(&socket, json!({"roots": folder.path()}));
        let items = [
            item(1, &named, true, RepresentationRole::Primary, "image/png"),
            item(2, &similar, true, RepresentationRole::Primary, "image/png"),
        ];
        session.enrich(3, &items, json!({}));
        let place = session.project(
            4,
            &[1, 2],
            json!({"query":"east","search_mode":"place"}),
            false,
        );
        let scores = place.scores.unwrap().values;
        assert_eq!((scores[&1].score, scores[&2].score), (0.5, 1.0));
        assert_eq!(place.points.len(), 2);
        // An older daemon is expected, not an error to report.
        assert!(place.stats.iter().all(|stat| stat.label != "Native search"));
        // A hybrid search still reaches the daemon afterwards.
        let highlight = session.project(5, &[1, 2], json!({"query":"east"}), false);
        assert_eq!(highlight.scores.unwrap().values[&1].score, 1.0);
        assert_eq!(daemon.calls("search").len(), 2);
        session.finish();
    }
}

#[test]
fn place_keeps_the_query_marker_above_every_match() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let paths: Vec<_> = (0..20)
        .map(|index| file(folder.path(), &format!("{index:02}.png"), b"a"))
        .collect();
    let daemon = Mock::start(&socket, {
        let paths = paths.clone();
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing":{"state":"idle"}})),
            "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
            "vectors" => indexed(
                paths
                    .iter()
                    .enumerate()
                    .map(|(index, path)| {
                        // One close match over a list of weak ones.
                        let east = if index == 0 { 0.9 } else { 0.01 * index as f32 };
                        let row = [east, (1.0 - east * east).sqrt(), 0.0, 0.0];
                        (
                            path.to_str().unwrap().into(),
                            "image",
                            "visual",
                            None,
                            Some(row),
                        )
                    })
                    .collect(),
            ),
            "embed_text" => text(&request),
            "search" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": folder.path()}));
    let ids: Vec<u64> = (1..=20).collect();
    let items: Vec<_> = paths
        .iter()
        .zip(&ids)
        .map(|(path, &id)| item(id, path, true, RepresentationRole::Primary, "image/png"))
        .collect();
    session.enrich(3, &items, json!({}));
    let place = session.project(
        4,
        &ids,
        json!({"query":"east","search_mode":"place","even_grid":false}),
        false,
    );
    let best = place.points[0].position[2];
    assert_eq!((place.points.len(), place.points[0].item_id), (20, 1));
    assert!(best > 12.0, "{best}");
    assert!(place.points[1..].iter().all(|p| p.position[2] < best));
    assert_eq!(place.synthetic_points[0].position[2], best);
    assert_eq!(daemon.calls("search").len(), 1);

    // A short list fills the axis by itself instead of sitting past the tail
    // of the whole catalog. The prompt is its own pole, far from all media.
    let short = session.project(
        5,
        &ids,
        json!({"query":"east","search_mode":"place","top_k":5,"even_grid":false,"dimensions":"1d","scale":1.0,
            "mode":"text_axes","text_axis_x_neg":"west","text_axis_x_pos":"east"}),
        false,
    );
    let heights: Vec<_> = short.points.iter().map(|p| p.position[2]).collect();
    assert_eq!(heights.len(), 5);
    assert!((heights[0] - 12.0).abs() < 1e-4, "{heights:?}");
    assert!(heights.iter().sum::<f32>().abs() < 1e-3, "{heights:?}");
    let marker = short.synthetic_points[0].position;
    assert!(short.points[0].position[0] > 12.0);
    assert_eq!(marker, [12.0, 0.0, 12.0]);
    session.finish();
}

/// Twelve images whose daemon scores are MaxSim rows. They rank the images in
/// the opposite order to the mean-vector cosine with the prompt, which grows
/// with the index, while the images also get further from "east". The last
/// image has no "toes" row.
fn maxsim_session(folder: &Path) -> (Mock, Session, Vec<u64>) {
    let (daemon, mut session, items) = maxsim_catalog(folder, |_| None);
    session.enrich(3, &items, json!({}));
    (daemon, session, (1..=12).collect())
}

/// Twelve images whose MaxSim score with any prompt but "toes" falls with
/// their index, and the enrichment items for them. Nothing is enriched yet.
/// `first` can answer a command before the daemon does.
fn maxsim_catalog(
    folder: &Path,
    first: impl Fn(&str) -> Option<MockResponse> + Send + Sync + 'static,
) -> (Mock, Session, Vec<EnrichBatchItem>) {
    let socket = folder.join("media.sock");
    let paths: Vec<_> = (0..12)
        .map(|index| file(folder, &format!("{index:02}.png"), b"a"))
        .collect();
    let daemon = Mock::start(&socket, {
        let paths = paths.clone();
        move |request| {
            let command = request["cmd"].as_str().unwrap();
            if let Some(reply) = first(command) {
                return reply;
            }
            maxsim_reply(&paths, command, &request)
        }
    });
    let mut session = Session::with_data(folder);
    session.configure(&socket, json!({"roots": folder}));
    let items: Vec<_> = paths
        .iter()
        .zip(1..)
        .map(|(path, id)| item(id, path, true, RepresentationRole::Primary, "image/png"))
        .collect();
    (daemon, session, items)
}

fn maxsim_reply(paths: &[PathBuf], command: &str, request: &Value) -> MockResponse {
    match command {
        "hello" => hello_v2(),
        "status" => ndjson(json!({"indexing":{"state":"idle"}})),
        "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
        "vectors" => indexed(
            paths
                .iter()
                .enumerate()
                .map(|(index, path)| {
                    let angle = 0.1 * index as f32;
                    (
                        path.to_str().unwrap().into(),
                        "image",
                        "visual",
                        None,
                        Some([angle.cos(), angle.sin(), 0.0, 0.0]),
                    )
                })
                .collect(),
        ),
        "embed_text" => text(request),
        "search" => unsupported(),
        "score_texts" => {
            let count = if request["texts"] == json!(["toes"]) {
                11
            } else {
                12
            };
            let scores: BTreeMap<_, _> = paths[..count]
                .iter()
                .enumerate()
                .map(|(index, path)| (path.to_str().unwrap(), [0.5 - 0.03 * index as f32]))
                .collect();
            ndjson(json!({"layout_space_id":"visual","dim":DIM,
                "scoring_mode":"maxsim","scores":scores}))
        }
        cmd => panic!("unexpected media-index command {cmd}"),
    }
}

fn x_positions(result: &LayoutProjectResult) -> BTreeMap<u64, f32> {
    result
        .points
        .iter()
        .map(|point| (point.item_id, point.position[0]))
        .collect()
}

/// Prompts whose vectors the plugin asked the daemon for.
fn embedded_texts(daemon: &Mock) -> BTreeSet<String> {
    daemon
        .calls("embed_text")
        .iter()
        .flat_map(|call| call.body["texts"].as_array().unwrap().clone())
        .map(|text| text.as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn place_uses_maxsim_axis_scores_and_puts_the_marker_over_the_best_matches() {
    let folder = tempfile::tempdir().unwrap();
    let (daemon, mut session, ids) = maxsim_session(folder.path());
    let place = session.project(
        4,
        &ids,
        json!({"query":"east","search_mode":"place","even_grid":false,
            "mode":"text_axes","text_axis_x_pos":"feet"}),
        false,
    );
    assert_eq!(place.error, None);
    assert!(place.frame_id.contains("-native"), "{}", place.frame_id);
    // X follows the MaxSim rows, not the cosine with the prompt.
    let x = x_positions(&place);
    assert_eq!(x.len(), 12);
    assert!(
        ids.windows(2).all(|pair| x[&pair[0]] > x[&pair[1]]),
        "{x:?}"
    );
    // The query has no MaxSim score on the axis, so the marker stands over its
    // eight best matches. The search orders the points by similarity.
    let best: Vec<_> = place.points[..8].iter().map(|p| p.item_id).collect();
    assert_eq!(best, (1..=8).collect::<Vec<_>>());
    let mean = best.iter().map(|id| x[id]).sum::<f32>() / 8.0;
    let marker = place.synthetic_points[0].position;
    assert!((marker[0] - mean).abs() < 1e-4, "{marker:?} vs {mean}");
    // Nothing reads the prompt's own vector.
    assert!(!embedded_texts(&daemon).contains("feet"));
    session.finish();
}

#[test]
fn images_without_a_maxsim_row_stay_at_the_axis_centre() {
    let folder = tempfile::tempdir().unwrap();
    let (daemon, mut session, ids) = maxsim_session(folder.path());
    // A cosine sits on another scale than MaxSim. The last image's cosine with
    // "toes" would put it past every match.
    let place = session.project(
        4,
        &ids,
        json!({"query":"east","search_mode":"place","even_grid":false,
            "mode":"text_axes","text_axis_x_pos":"toes"}),
        false,
    );
    // Pinning that image cannot invert the axis by its cosine with the prompt
    // either, so the target never asks for the prompt's vector.
    let _owner = spatial_plugin_embeddings::TargetOwner::new(folder.path(), "unscored").unwrap();
    let open = TargetOpenParams {
        target_id: "unscored".into(),
        frame_id: place.frame_id.clone(),
        item_id: 12,
        ..Default::default()
    };
    session.send_request(5, TARGET_OPEN, json!(open));
    let info: TargetSessionInfo = session.result(5);
    assert_eq!(info.axes.x_pos, "toes");
    assert!(!embedded_texts(&daemon).contains("toes"));
    // A second axis loads the prompt's vector, which must not stand in either.
    let highlight = session.project(
        6,
        &ids,
        json!({"mode":"text_axes","text_axis_x_pos":"toes","even_grid":false,
            "text_axis_y_neg":"west","text_axis_y_pos":"toes"}),
        false,
    );
    for result in [&place, &highlight] {
        assert!(result
            .stats
            .iter()
            .any(|stat| stat.label == "No axis score" && stat.value == "1 / 12 items"));
        let x = x_positions(result);
        assert_eq!(x[&12], 0.0, "{x:?}");
        assert!(
            ids[..11].windows(2).all(|pair| x[&pair[0]] > x[&pair[1]]),
            "{x:?}"
        );
    }
    session.finish();
}

#[test]
fn a_text_axis_recalibrates_once_its_cohort_has_loaded() {
    let folder = tempfile::tempdir().unwrap();
    let (_daemon, mut session, items) = maxsim_catalog(folder.path(), |_| None);
    // The host has listed all twelve images, but the plugin has embedded only
    // nine of them so far.
    session.enrich(3, &items[..9], json!({}));
    let ids: Vec<u64> = (1..=12).collect();
    let controls = json!({"mode":"text_axes","text_axis_x_pos":"feet","even_grid":false});
    let early = session.project(4, &ids, controls.clone(), false);
    assert_eq!(early.error, None);
    assert_eq!(x_positions(&early).len(), 9);
    // The last three arrive. They grow the cohort by a third, which alone
    // would not refit the basis that the axis is calibrated on.
    session.enrich(5, &items[9..], json!({}));
    let complete = session.project(6, &ids, controls, false);
    let x = x_positions(&complete);
    assert_eq!(x.len(), 12);
    // The axis is centred on the mean score of the whole catalog.
    let sum: f32 = x.values().sum();
    assert!(sum.abs() < 1e-3, "{x:?}");
    session.finish();
}

#[test]
fn an_absent_media_index_is_reported_until_one_answers() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let image = file(folder.path(), "a.png", b"a");
    let items = [item(
        1,
        &image,
        true,
        RepresentationRole::Primary,
        "image/png",
    )];
    let mut session = Session::with_data(folder.path());
    // Whether this machine has a media-index of its own decides which of the
    // two it says.
    let absent = [
        "media-index is not installed",
        "media-index is installed but not running",
    ];
    session.configure(&socket, json!({"roots": folder.path()}));
    let batch = session.enrich(3, &items, json!({}));
    let blocked = batch.blocked.expect("nothing answers");
    assert!(absent.contains(&blocked.as_str()), "{blocked}");
    let sections = session.project(4, &[1], json!({}), false).sections;
    let status = sections[0]["children"][0]["value"].as_str().unwrap();
    assert!(status.contains("nstalled") && status.contains("features such as"));
    assert_eq!(
        sections[0]["children"][1]["action"],
        json!({"kind": "missing_component", "component": "media-index"})
    );

    let paths = [image];
    let daemon = Mock::start(&socket, move |request| {
        maxsim_reply(&paths, request["cmd"].as_str().unwrap(), &request)
    });
    assert_eq!(session.enrich(5, &items, json!({})).blocked, None);
    let sections = session.project(6, &[1], json!({}), false).sections;
    assert_ne!(sections[0]["id"], "media_index");

    // One that restarts is installed, wherever that is.
    drop(daemon);
    fs::remove_file(&socket).unwrap();
    let sections = session.project(7, &[1], json!({}), false).sections;
    assert_ne!(sections[0]["id"], "media_index");
    session.finish();
}

/// The text-scoring reply of `result`, which waits for media-index.
fn waiting_for_text(result: &LayoutProjectResult) -> Option<&str> {
    let stat = result
        .stats
        .iter()
        .find(|stat| stat.label == "Text embeddings")?;
    stat.value
        .starts_with("Waiting for media-index")
        .then_some(stat.value.as_str())
}

#[test]
fn text_axes_wait_for_media_index_to_load_its_model() {
    let folder = tempfile::tempdir().unwrap();
    // The daemon has unloaded its model: it reads no text until it is loaded.
    let loading = Arc::new(AtomicBool::new(true));
    let (daemon, mut session, items) = maxsim_catalog(folder.path(), {
        let loading = Arc::clone(&loading);
        move |command| {
            if matches!(command, "score_texts" | "embed_text") {
                let end = Instant::now() + Duration::from_secs(20);
                while loading.load(Ordering::Relaxed) && Instant::now() < end {
                    thread::sleep(Duration::from_millis(5));
                }
            }
            None
        }
    });
    session.enrich(3, &items, json!({}));
    session.host.set_read_timeout(Some(4 * WAIT)).unwrap();
    let ids: Vec<u64> = (1..=12).collect();
    let single = json!({"mode":"text_axes","text_axis_x_pos":"feet","even_grid":false});
    let dual = json!({"mode":"text_axes","text_axis_y_neg":"west","text_axis_y_pos":"east",
        "even_grid":false});

    // Each projection answers within the host's time and asks to come back,
    // while the scoring goes on.
    for (id, controls) in [(4, &single), (5, &single), (6, &dual)] {
        let started = Instant::now();
        let waiting = session.project(id, &ids, controls.clone(), false);
        assert!(started.elapsed() < Duration::from_secs(10));
        assert_eq!(waiting.error.as_deref(), waiting_for_text(&waiting));
        assert!(waiting.error.is_some(), "{:?}", waiting.stats);
        assert_eq!(waiting.retry_after_ms, Some(500));
    }
    assert_eq!(daemon.calls("score_texts").len(), 1);

    loading.store(false, Ordering::Relaxed);
    let both = json!({"mode":"text_axes","text_axis_x_pos":"feet",
        "text_axis_y_neg":"west","text_axis_y_pos":"east","even_grid":false});
    let placed = session.project(7, &ids, both, false);
    assert_eq!(placed.error, None);
    assert_eq!(placed.retry_after_ms, None);
    assert_eq!(x_positions(&placed).len(), 12);
    assert!(waiting_for_text(&placed).is_none());
    // The scores that the first projection asked for were read once.
    assert_eq!(daemon.calls("score_texts").len(), 1);
    session.finish();
}

#[test]
fn text_axes_keep_their_last_scores_while_new_ones_are_read() {
    let folder = tempfile::tempdir().unwrap();
    let slow = Arc::new(AtomicBool::new(false));
    let (daemon, mut session, items) = maxsim_catalog(folder.path(), {
        let slow = Arc::clone(&slow);
        move |command| {
            if command == "score_texts" {
                let end = Instant::now() + Duration::from_secs(20);
                while slow.load(Ordering::Relaxed) && Instant::now() < end {
                    thread::sleep(Duration::from_millis(5));
                }
            }
            None
        }
    });
    session.host.set_read_timeout(Some(4 * WAIT)).unwrap();
    session.enrich(3, &items[..9], json!({}));
    let ids: Vec<u64> = (1..=12).collect();
    let controls = json!({"mode":"text_axes","text_axis_x_pos":"feet","even_grid":false});
    let early = session.project(4, &ids, controls.clone(), false);
    assert_eq!(early.error, None);
    assert_eq!(x_positions(&early).len(), 9);

    // More files are indexed while the daemon is slow to score them.
    slow.store(true, Ordering::Relaxed);
    session.enrich(5, &items[9..], json!({}));
    let meanwhile = session.project(6, &ids, controls.clone(), false);
    assert_eq!(meanwhile.error, None);
    assert!(
        waiting_for_text(&meanwhile).is_some(),
        "{:?}",
        meanwhile.stats
    );
    assert_eq!(meanwhile.retry_after_ms, Some(500));
    assert!(x_positions(&meanwhile).len() >= 9);

    slow.store(false, Ordering::Relaxed);
    let placed = session.project(7, &ids, controls, false);
    assert_eq!(placed.error, None);
    assert_eq!(placed.retry_after_ms, None);
    assert_eq!(x_positions(&placed).len(), 12);
    assert_eq!(daemon.calls("score_texts").len(), 2);
    session.finish();
}

#[test]
fn text_scores_of_a_replaced_daemon_are_read_again() {
    let folder = tempfile::tempdir().unwrap();
    let (daemon, mut session, items) = maxsim_catalog(folder.path(), |_| None);
    session.enrich(3, &items, json!({}));
    let ids: Vec<u64> = (1..=12).collect();
    let controls = json!({"mode":"text_axes","text_axis_x_pos":"feet","even_grid":false});
    let first = session.project(4, &ids, controls.clone(), false);
    assert_eq!(x_positions(&first).len(), 12);
    assert_eq!(daemon.calls("score_texts").len(), 1);

    // Another daemon, perhaps with another model, takes over the socket.
    drop(daemon);
    let socket = folder.path().join("media.sock");
    std::fs::remove_file(&socket).unwrap();
    let paths: Vec<_> = (0..12)
        .map(|index| folder.path().join(format!("{index:02}.png")))
        .collect();
    let replaced = Mock::start(&socket, move |request| {
        let command = request["cmd"].as_str().unwrap().to_owned();
        maxsim_reply(&paths, &command, &request)
    });
    let again = session.project(5, &ids, controls, false);
    assert_eq!(again.error, None);
    assert_eq!(x_positions(&again).len(), 12);
    assert_eq!(replaced.calls("score_texts").len(), 1);
    session.finish();
}

/// The items a search scored, best first.
fn ranking(result: &LayoutProjectResult) -> Vec<u64> {
    let mut scores: Vec<_> = result.scores.as_ref().unwrap().values.iter().collect();
    scores.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    scores.into_iter().map(|(id, _)| *id).collect()
}

#[test]
fn a_cold_native_search_is_asked_for_again() {
    let folder = tempfile::tempdir().unwrap();
    let loading = Arc::new(AtomicBool::new(true));
    // The daemon ranks the images the other way round than their cosine with
    // "east".
    let hits: Vec<_> = (0..12)
        .map(|index| {
            let path = fs::canonicalize(folder.path()).unwrap();
            json!({"path": path.join(format!("{index:02}.png")), "kind": "image",
                "score": 0.4 + 0.05 * f64::from(index)})
        })
        .collect();
    let (daemon, mut session, items) = maxsim_catalog(folder.path(), {
        let loading = Arc::clone(&loading);
        move |command| {
            if command != "search" {
                return None;
            }
            let end = Instant::now() + Duration::from_secs(60);
            while loading.load(Ordering::Relaxed) && Instant::now() < end {
                thread::sleep(Duration::from_millis(5));
            }
            Some(ndjson(json!({"mode": "semantic", "hits": hits})))
        }
    });
    session.host.set_read_timeout(Some(5 * WAIT)).unwrap();
    session.enrich(3, &items, json!({}));
    let ids: Vec<u64> = (1..=12).collect();
    let place = json!({"query": "east", "search_mode": "place", "even_grid": false});

    // The scene holds still until the scores that place it are there.
    let waiting = session.project(4, &ids, place.clone(), false);
    assert!(waiting.error.is_some());
    assert_eq!(waiting.error.as_deref(), waiting_for_text(&waiting));
    assert_eq!(waiting.retry_after_ms, Some(500));

    // Highlighting keeps the layout and ranks by cosine meanwhile.
    let highlight = json!({"query": "east", "threshold": 0.0, "top_k": 12});
    let meanwhile = session.project(5, &ids, highlight.clone(), false);
    assert_eq!(meanwhile.error, None);
    assert_eq!(meanwhile.points.len(), 12);
    assert_eq!(ranking(&meanwhile)[0], 1);
    assert_eq!(meanwhile.retry_after_ms, Some(500));
    // The first search still runs, and is not repeated.
    assert_eq!(daemon.calls("search").len(), 1);

    loading.store(false, Ordering::Relaxed);
    let placed = session.project(6, &ids, place, false);
    assert_eq!(placed.error, None);
    assert_eq!(placed.retry_after_ms, None);
    assert_eq!(ranking(&placed)[0], 12);
    let highlighted = session.project(7, &ids, highlight, false);
    assert_eq!(highlighted.retry_after_ms, None);
    assert_eq!(ranking(&highlighted)[0], 12);
    session.finish();
}

#[test]
fn text_recovers_once_a_starting_daemon_is_ready() {
    let folder = tempfile::tempdir().unwrap();
    let (daemon, mut session, items) = maxsim_catalog(folder.path(), |_| None);
    session.host.set_read_timeout(Some(5 * WAIT)).unwrap();
    session.enrich(3, &items, json!({}));
    drop(daemon);
    let socket = folder.path().join("media.sock");
    fs::remove_file(&socket).unwrap();
    let ids: Vec<u64> = (1..=12).collect();
    let mut place = json!({"query": "east", "search_mode": "place", "even_grid": false});
    place["mode"] = json!("text_axes");
    place["text_axis_x_pos"] = json!("feet");

    let waiting = session.project(4, &ids, place.clone(), false);
    let reason = waiting.error.as_deref().unwrap();
    assert!(reason.starts_with("Waiting for media-index at"), "{reason}");
    assert_eq!(waiting.retry_after_ms, Some(1_000));
    // A highlighting search does not hold up the layout.
    let highlight = session.project(5, &ids, json!({"query": "east"}), false);
    assert_eq!(highlight.error, None);
    assert_eq!(highlight.points.len(), 12);
    assert_eq!(highlight.retry_after_ms, Some(1_000));

    let paths: Vec<_> = (0..12)
        .map(|index| folder.path().join(format!("{index:02}.png")))
        .collect();
    let _started = Mock::start(&socket, move |request| {
        let command = request["cmd"].as_str().unwrap().to_owned();
        maxsim_reply(&paths, &command, &request)
    });
    let end = Instant::now() + Duration::from_secs(60);
    let placed = (6..)
        .map(|id| {
            thread::sleep(Duration::from_millis(20));
            session.project(id, &ids, place.clone(), false)
        })
        .find(|result| {
            assert!(Instant::now() < end, "{:?}", result.error);
            result.retry_after_ms.is_none()
        })
        .unwrap();
    assert_eq!(placed.error, None);
    assert_eq!(x_positions(&placed).len(), 12);
    session.finish();
}

#[test]
fn a_text_request_the_daemon_drops_is_sent_again() {
    let folder = tempfile::tempdir().unwrap();
    let dropped = Arc::new(AtomicBool::new(false));
    let (daemon, mut session, items) = maxsim_catalog(folder.path(), {
        let dropped = Arc::clone(&dropped);
        move |command| {
            // A daemon that restarts closes the connection without a reply.
            (command == "score_texts" && !dropped.swap(true, Ordering::Relaxed))
                .then(|| (Value::Null, Vec::new()))
        }
    });
    session.enrich(3, &items, json!({}));
    let ids: Vec<u64> = (1..=12).collect();
    let controls = json!({"mode":"text_axes","text_axis_x_pos":"feet","even_grid":false});
    let placed = session.project(4, &ids, controls, false);
    assert_eq!(placed.error, None);
    assert_eq!(x_positions(&placed).len(), 12);
    assert_eq!(daemon.calls("score_texts").len(), 2);
    session.finish();
}

#[test]
fn a_text_axis_recalibrates_once_the_host_has_settled_unenrichable_items() {
    let folder = tempfile::tempdir().unwrap();
    let (_daemon, mut session, items) = maxsim_catalog(folder.path(), |_| None);
    session.enrich(3, &items[..9], json!({}));
    // Item 13 is a file the enricher does not accept, so the host lists it
    // but never sends it.
    let ids: Vec<u64> = (1..=13).collect();
    let controls = json!({"mode":"text_axes","text_axis_x_pos":"feet","even_grid":false});
    let early = session.project(4, &ids, controls.clone(), false);
    assert_eq!(early.error, None);
    assert_eq!(x_positions(&early).len(), 9);
    let mean = |result: &LayoutProjectResult| {
        let x = x_positions(result);
        assert_eq!(x.len(), 12);
        x.values().sum::<f32>() / 12.0
    };
    // The last three images arrive. Item 13 could still be on its way, so
    // the axis keeps its calibration on the first nine.
    session.enrich(5, &items[9..], json!({}));
    let waiting = session.project(6, &ids, controls.clone(), false);
    assert!(mean(&waiting).abs() > 1e-3);
    // Once the host reports that its enrichers have settled every item, the
    // axis is centred on the mean score of the twelve images.
    let settled = session.project_settled(7, &ids, controls);
    assert!(mean(&settled).abs() < 1e-4, "{:?}", x_positions(&settled));
    session.finish();
}

#[test]
fn fitted_text_axes_hold_still_until_their_scores_change() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let paths: Vec<_> = (0..12)
        .map(|index| file(folder.path(), &format!("{index:02}.png"), b"a"))
        .collect();
    let first_score = Arc::new(Mutex::new(0.40_f32));
    let _daemon = Mock::start(&socket, {
        let (paths, first_score) = (paths.clone(), Arc::clone(&first_score));
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing":{"state":"idle"}})),
            "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
            "vectors" => indexed(
                paths
                    .iter()
                    .enumerate()
                    .map(|(index, path)| {
                        let angle = index as f32 * 0.8;
                        let row = [angle.cos(), angle.sin(), 0.0, 0.0];
                        (
                            path.to_str().unwrap().into(),
                            "image",
                            "visual",
                            None,
                            Some(row),
                        )
                    })
                    .collect(),
            ),
            "score_texts" => {
                // Eight fitted items share a narrow range. Later ones do not.
                let scores: BTreeMap<_, _> = paths
                    .iter()
                    .enumerate()
                    .map(|(index, path)| {
                        let score = match index {
                            0 => *first_score.lock().unwrap(),
                            1..8 => 0.40 + 0.01 * index as f32,
                            _ => 0.1 * (index - 7) as f32,
                        };
                        (path.to_str().unwrap(), [score])
                    })
                    .collect();
                ndjson(json!({"layout_space_id":"visual","dim":DIM,
                    "scoring_mode":"cosine","scores":scores}))
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": folder.path()}));
    let ids: Vec<u64> = (1..=12).collect();
    let items: Vec<_> = paths
        .iter()
        .zip(&ids)
        .map(|(path, &id)| item(id, path, true, RepresentationRole::Primary, "image/png"))
        .collect();
    session.enrich(3, &items, json!({}));
    let controls = json!({"mode":"text_axes","text_axis_x_pos":"native","even_grid":false});
    let heights = |result: &LayoutProjectResult| -> Vec<f32> {
        result.points.iter().map(|p| p.position[0]).collect()
    };

    let fitted = session.project(4, &ids[..8], controls.clone(), false);
    assert_eq!((heights(&fitted)[0], heights(&fitted)[7]), (-12.0, 12.0));
    // More items under the same basis leave the placed ones where they are.
    let grown = session.project(5, &ids[..11], controls.clone(), false);
    assert_eq!(grown.frame_id, fitted.frame_id);
    assert_eq!(grown.points[..8], fitted.points[..]);

    // One fitted item is no sample to scale by, so the listed items are used.
    let filtered = session.project(6, &ids[7..], controls.clone(), false);
    let widest = heights(&filtered)
        .into_iter()
        .fold(0.0, |widest: f32, x| widest.max(x.abs()));
    assert!((widest - 12.0).abs() < 1e-4, "{widest}");
    assert_ne!(filtered.frame_id, fitted.frame_id);

    // A refit and new scores between two slices leave the projection being
    // read alone.
    let mut slice = |id: u64, offset: usize| -> LayoutProjectResult {
        session.send_request(
            id,
            LAYOUT_PROJECT,
            json!({
                "layout_id": "embeddings", "item_ids": ids[..11], "control_values": controls,
                "session": 1, "projection_seq": 1, "offset": offset, "limit": 6,
                "catalog_id": "fixture", "catalog_complete": true
            }),
        );
        let result = session.result(id);
        if offset == 0 {
            *first_score.lock().unwrap() = 0.1;
            session.enrich(id + 1, &items, json!({}));
            let refit = session.project(id + 2, &ids, controls.clone(), true);
            assert_ne!(refit.frame_id, fitted.frame_id);
        }
        result
    };
    let head = slice(20, 0);
    let tail = slice(23, 6);
    assert_eq!(tail.frame_id, head.frame_id);
    assert_eq!([head.points, tail.points].concat(), grown.points);

    // New scores move fitted points, which needs a new frame.
    *first_score.lock().unwrap() = 0.2;
    session.enrich(30, &items, json!({}));
    let refitted = session.project(31, &ids, controls.clone(), false);
    *first_score.lock().unwrap() = 0.9;
    session.enrich(32, &items, json!({}));
    let rescored = session.project(33, &ids, controls, false);
    assert_ne!(rescored.points, refitted.points);
    assert_ne!(rescored.frame_id, refitted.frame_id);
    session.finish();
}

#[test]
fn later_place_slices_repeat_the_decisions_of_the_first() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let paths: Vec<_> = (0..8)
        .map(|index| file(folder.path(), &format!("{index}.png"), b"a"))
        .collect();
    let hit_count = Arc::new(Mutex::new(7));
    let daemon = Mock::start(&socket, {
        let (paths, hit_count) = (paths.clone(), Arc::clone(&hit_count));
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing":{"state":"idle"}})),
            "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
            "vectors" => indexed(
                paths
                    .iter()
                    .enumerate()
                    .map(|(index, path)| {
                        let angle = index as f32 * 0.8;
                        let row = [angle.cos(), angle.sin(), 0.0, 0.0];
                        (
                            path.to_str().unwrap().into(),
                            "image",
                            "visual",
                            None,
                            Some(row),
                        )
                    })
                    .collect(),
            ),
            "embed_text" => text(&request),
            "search" => {
                let hits: Vec<_> = paths[..*hit_count.lock().unwrap()]
                    .iter()
                    .enumerate()
                    .map(|(index, path)| {
                        json!({"path":path, "kind":"image", "score":0.9 - 0.05 * index as f64})
                    })
                    .collect();
                ndjson(json!({"mode":request["mode"], "hits":hits}))
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": folder.path()}));
    let ids: Vec<u64> = (1..=8).collect();
    let items: Vec<_> = paths
        .iter()
        .zip(&ids)
        .map(|(path, &id)| item(id, path, true, RepresentationRole::Primary, "image/png"))
        .collect();
    session.enrich(3, &items, json!({}));
    let mut slice = |id: u64, offset: usize| -> LayoutProjectResult {
        session.send_request(
            id,
            LAYOUT_PROJECT,
            json!({
                "layout_id": "embeddings", "item_ids": ids, "session": 1, "projection_seq": 1,
                "control_values": {"query":"east","search_mode":"place"},
                "offset": offset, "limit": 4, "catalog_id": "fixture", "catalog_complete": true
            }),
        );
        let result = session.result(id);
        // Later searches return fewer matches.
        *hit_count.lock().unwrap() = 2;
        session.enrich(id + 1, &items, json!({}));
        result
    };
    let slices = [slice(10, 0), slice(20, 4), slice(30, 8)];
    let placed: Vec<_> = slices
        .iter()
        .flat_map(|slice| slice.points.iter().map(|point| point.item_id))
        .collect();
    assert_eq!(placed, [1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(slices[0].synthetic_points.len(), 1);
    for later in &slices[1..] {
        assert!(later.synthetic_points.is_empty());
        assert_eq!(later.frame_id, slices[0].frame_id);
        assert_eq!(later.scores, slices[0].scores);
        assert_eq!(later.unmapped_reasons, slices[0].unmapped_reasons);
    }
    assert_eq!(slices[0].unmapped_reasons[&8], "Outside search matches");
    assert_eq!(daemon.calls("search").len(), 1);
    session.finish();
}

#[test]
fn saturated_root_search_does_not_backfill_or_inflate_standalone_scores() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let root = folder.path().join("indexed");
    fs::create_dir(&root).unwrap();
    let best = file(&root, "best.png", b"a");
    let omitted = file(&root, "omitted.png", b"a");
    let standalone = file(folder.path(), "standalone.png", b"a");
    let daemon = Mock::start(&socket, {
        let (root, best, omitted, standalone) = (
            root.clone(),
            best.clone(),
            omitted.clone(),
            standalone.clone(),
        );
        move |request| {
            let row = |path: &Path, values| {
                (
                    path.to_str().unwrap().to_owned(),
                    "image",
                    "visual",
                    None,
                    Some(values),
                )
            };
            match request["cmd"].as_str().unwrap() {
                "hello" => hello_v2(),
                "status" => ndjson(json!({"indexing":{"state":"idle"}})),
                "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
                "vectors" if request["roots"] == json!([root]) => indexed(vec![
                    row(&best, [1.0, 0.0, 0.0, 0.0]),
                    row(&omitted, [0.9, 0.43, 0.0, 0.0]),
                ]),
                "vectors" => indexed(vec![]),
                "embed_paths" => binary(vec![row(&standalone, [0.8, 0.6, 0.0, 0.0])]),
                "embed_text" => text(&request),
                "search" => ndjson(json!({"hits": (0..1000).map(|page|
                    json!({"path":best,"kind":"image","score":0.85,"page":page})
                ).collect::<Vec<_>>()})),
                "search_paths" => ndjson(json!({"hits":[
                    {"path":omitted,"kind":"image","score":0.95}
                ]})),
                cmd => panic!("unexpected media-index command {cmd}"),
            }
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root}));
    let items = [
        item(1, &best, true, RepresentationRole::Primary, "image/png"),
        item(2, &omitted, true, RepresentationRole::Primary, "image/png"),
        item(
            3,
            &standalone,
            true,
            RepresentationRole::Primary,
            "image/png",
        ),
    ];
    session.enrich(3, &items, json!({}));
    let result = session.project(
        4,
        &[1, 2, 3],
        json!({
            "query":"east","search_mode":"filter","top_k":2
        }),
        false,
    );
    let scores = result.scores.unwrap().values;
    assert_eq!(scores.keys().copied().collect::<Vec<_>>(), [1, 3]);
    assert_eq!(result.excluded_ids, BTreeSet::from([2]));
    assert!(scores[&1].score > scores[&3].score);
    assert!((scores[&3].score - 0.9 * 0.85).abs() < 1e-6);
    assert!(daemon.calls("search_paths").is_empty());
    assert_eq!(
        daemon.calls("vectors")[1].body["roots"],
        json!([standalone])
    );
    session.finish();
}

#[test]
fn explicit_search_keeps_successful_chunks_and_caches_partial_errors() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let paths: Vec<_> = (0..130)
        .map(|i| file(folder.path(), &format!("{i:03}.png"), b"b"))
        .collect();
    let daemon = Mock::start(&socket, {
        let first = paths[0].clone();
        let ephemeral_path = paths[1].clone();
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "embed_paths" => ephemeral(&request),
            "embed_text" => text(&request),
            "vectors" => indexed(
                request["roots"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|path| **path != json!(ephemeral_path))
                    .map(|path| {
                        (
                            path.as_str().unwrap().to_owned(),
                            "image",
                            "visual",
                            None,
                            Some([-1.0, 0.0, 0.0, 0.0]),
                        )
                    })
                    .collect(),
            ),
            "search_paths" if request["paths"][0] == json!(first) => {
                ndjson(json!({"hits":[{"path":first, "kind":"image", "score":0.8}]}))
            }
            "search_paths" => remote_error("timeout", "search chunk timed out"),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({}));
    let ids: Vec<_> = (1..=paths.len() as u64).collect();
    let items: Vec<_> = paths
        .iter()
        .zip(&ids)
        .map(|(path, &id)| item(id, path, false, RepresentationRole::Primary, "image/png"))
        .collect();
    session.enrich(3, &items, json!({}));
    for id in 4..=5 {
        let result = session.project(id, &ids, json!({"query":"east","threshold":0.5}), false);
        assert_eq!(
            result
                .scores
                .unwrap()
                .values
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            [1]
        );
        assert!(result
            .stats
            .iter()
            .any(|stat| stat.value.contains("search chunk timed out")));
    }
    let probe = daemon.calls("vectors");
    assert_eq!(probe.len(), 1);
    assert_eq!(probe[0].body["roots"].as_array().unwrap().len(), 128);
    let calls = daemon.calls("search_paths");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].body["paths"].as_array().unwrap().len(), 64);
    assert_eq!(calls[1].body["paths"].as_array().unwrap().len(), 63);
    assert!(calls.iter().all(|call| !call.body["paths"]
        .as_array()
        .unwrap()
        .contains(&json!(paths[1]))));
    session.finish();
}

#[test]
fn native_transport_errors_are_cached_until_the_catalog_revision_changes() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "image.png", b"a");
    let daemon = Mock::start(&socket, {
        let path = path.clone();
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing":{"state":"idle"}})),
            "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
            "vectors" => indexed(vec![(
                path.to_str().unwrap().into(),
                "image",
                "visual",
                None,
                Some([1.0, 0.0, 0.0, 0.0]),
            )]),
            "embed_text" => text(&request),
            "search" => (Value::Null, vec![]),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": folder.path()}));
    let items = [item(
        1,
        &path,
        true,
        RepresentationRole::Primary,
        "image/png",
    )];
    session.enrich(3, &items, json!({}));
    for id in 4..=5 {
        let result = session.project(id, &[1], json!({"query":"east"}), false);
        assert_eq!(result.scores.unwrap().values[&1].score, 1.0);
        assert!(result
            .stats
            .iter()
            .any(|stat| stat.label == "Native search"));
        assert!(result.unmapped_reasons[&1].contains("PCA requires at least 2 vectors"));
    }
    assert_eq!(daemon.calls("search").len(), 1);
    session.enrich(6, &items, json!({}));
    session.project(7, &[1], json!({"query":"east"}), false);
    assert_eq!(daemon.calls("search").len(), 2);
    session.finish();
}

#[test]
fn native_filter_keeps_other_spaces_and_handles_absent_text_space() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let image_root = folder.path().join("images");
    let audio_root = folder.path().join("audio");
    fs::create_dir(&image_root).unwrap();
    fs::create_dir(&audio_root).unwrap();
    let image_a = file(&image_root, "a.png", b"a");
    let image_b = file(&image_root, "b.png", b"b");
    let audio_a = file(&audio_root, "a.wav", b"a");
    let audio_b = file(&audio_root, "b.wav", b"b");
    let daemon = Mock::start(&socket, {
        let (image_root, image_a, image_b, audio_a, audio_b) = (
            image_root.clone(),
            image_a.clone(),
            image_b.clone(),
            audio_a.clone(),
            audio_b.clone(),
        );
        move |request| {
            let row = |path: &Path, kind, space, values| {
                (
                    path.to_str().unwrap().to_owned(),
                    kind,
                    space,
                    None,
                    Some(values),
                )
            };
            match request["cmd"].as_str().unwrap() {
                "hello" => hello_v2(),
                "status" => ndjson(json!({"indexing":{"state":"idle"}})),
                "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
                "vectors" if request["roots"] == json!([image_root]) => indexed(vec![
                    row(&image_a, "image", "visual", [1.0, 0.0, 0.0, 0.0]),
                    row(&image_b, "image", "visual", [0.0, 1.0, 0.0, 0.0]),
                ]),
                "vectors" => {
                    let (mut header, body) = indexed(vec![
                        row(&audio_a, "audio", "audio-only", [1.0, 0.0, 0.0, 0.0]),
                        row(&audio_b, "audio", "audio-only", [0.0, 1.0, 0.0, 0.0]),
                    ]);
                    header["layout_space_id"] = json!("audio-only");
                    (header, body)
                }
                "embed_text" => text(&request),
                "search" => ndjson(json!({"hits":[
                    {"path":image_a,"kind":"image","score":0.75},
                    {"path":audio_a,"kind":"audio","score":0.95,"snippet":"Matching transcript"}
                ]})),
                cmd => panic!("unexpected media-index command {cmd}"),
            }
        }
    });
    let mut session = Session::start();
    session.configure(
        &socket,
        json!({"roots": format!("{}\n{}", image_root.display(), audio_root.display())}),
    );
    let items = [
        item(1, &image_a, true, RepresentationRole::Primary, "image/png"),
        item(2, &image_b, true, RepresentationRole::Primary, "image/png"),
        item(3, &audio_a, true, RepresentationRole::Primary, "audio/wav"),
        item(4, &audio_b, true, RepresentationRole::Primary, "audio/wav"),
    ];
    session.enrich(3, &items, json!({}));
    session.enrich(4, &items, json!({}));
    let filter = json!({"query":"east","search_mode":"filter","threshold":0.5,"top_k":2});
    let mixed = session.project(5, &[1, 2, 3, 4], filter.clone(), false);
    assert_eq!(mixed.points[0].item_id, 1);
    assert_eq!(mixed.points.len(), 1);
    assert_eq!(mixed.excluded_ids, BTreeSet::from([2, 4]));
    assert_eq!(
        mixed.unmapped_reasons[&3],
        "distinct embedding space: audio-only"
    );
    assert!(mixed.scores.unwrap().values[&3]
        .detail
        .as_ref()
        .unwrap()
        .contains("Matching transcript"));
    assert_eq!(
        daemon.calls("search")[0].body["roots"],
        json!([audio_root, image_root])
    );

    let audio_only = session.project(6, &[3, 4], filter, false);
    assert_eq!(audio_only.excluded_ids, BTreeSet::from([4]));
    assert_eq!(audio_only.points[0].item_id, 3);
    assert_eq!(audio_only.points.len(), 1);
    session.finish();
}

#[test]
fn unchanged_paused_or_running_jobs_reuse_their_vectors() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let ready = file(folder.path(), "ready.png", b"a");
    let missing = file(folder.path(), "missing.png", b"b");
    let running = Arc::new(AtomicBool::new(false));
    let daemon = Mock::start(&socket, {
        let ready = ready.to_str().unwrap().to_owned();
        let root = folder.path().to_owned();
        let running = Arc::clone(&running);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" if running.load(Ordering::Relaxed) => ndjson(json!({
                "indexing": {"state":"running", "requests":[{"state":"running","roots":[root]}]}
            })),
            "status" => ndjson(json!({"indexing": {"state": "paused"}})),
            "index_folders" => ndjson(json!({"state": "paused", "indexed": 0, "remaining": 1})),
            "vectors" => indexed(vec![(
                ready.clone(),
                "image",
                "visual",
                None,
                Some([1.0, 0.0, 0.0, 0.0]),
            )]),
            "search" | "search_paths" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let items = [
        item(1, &ready, true, RepresentationRole::Primary, "image/png"),
        item(2, &missing, true, RepresentationRole::Primary, "image/png"),
    ];
    for device in ["auto", "cpu"] {
        let mut session = Session::start();
        session.configure(&socket, json!({"device": device, "roots": folder.path()}));
        for (state, ids) in [(false, 3..=4), (true, 5..=6)] {
            running.store(state, Ordering::Relaxed);
            let before = daemon.calls("vectors").len();
            for id in ids {
                let result = session.enrich(id, &items, json!({}));
                assert_eq!(result.results[0].state, Some(EnricherItemState::Done));
                assert_eq!(result.results[1].state, Some(EnricherItemState::Pending));
                assert_eq!(
                    result.sections[0]["children"][0]["value"]
                        .as_str()
                        .unwrap()
                        .contains("paused"),
                    !state
                );
            }
            assert_eq!(daemon.calls("vectors").len(), before + 1);
        }
        assert!(
            daemon.calls("index_folders").is_empty(),
            "{device} queued paused work"
        );
        session.finish();
    }
    assert!(daemon.calls("estimate").is_empty());
}

#[test]
fn gpu_batches_and_text_report_activity_without_requesting_yield() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let first = file(folder.path(), "first.png", b"a");
    let second = file(folder.path(), "second.png", b"b");
    let daemon = Mock::start(&socket, |request| match request["cmd"].as_str().unwrap() {
        "hello" => hello_v2(),
        "status" => gpu_status(true),
        "embed_paths" => ephemeral(&request),
        "embed_text" => text(&request),
        "search" | "search_paths" => unsupported(),
        cmd => panic!("unexpected media-index command {cmd}"),
    });
    let first = item(1, &first, false, RepresentationRole::Poster, "image/png");
    let second = item(2, &second, false, RepresentationRole::Poster, "image/png");
    let mut session = Session::start();
    session.configure(&socket, json!({"device": "auto", "yield_timeout_ms": 1000}));
    session.enrich_async(3, std::slice::from_ref(&first), json!({}));
    let activity = session.activity();
    assert!(activity.busy_local_gpu);
    assert!(!activity.local_gpu_shared);
    assert!(activity.yield_request.is_none());
    assert_eq!(activity.active_jobs, 1);
    assert_eq!(
        session.result::<EnrichBatchResult>(3).results[0].state,
        Some(EnricherItemState::Done)
    );

    assert_eq!(session.activity(), PluginActivityNotice::default());
    // A new slice reports its own activity. A matching digest avoids inference.
    assert_eq!(
        session.enrich(4, &[second], json!({})).results[0].state,
        Some(EnricherItemState::Done)
    );
    assert_eq!(
        session.enrich(5, &[first], json!({})).results[0].state,
        Some(EnricherItemState::Done)
    );
    assert_eq!(
        daemon
            .calls("embed_paths")
            .iter()
            .map(|call| call.body["device"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["gpu", "gpu", "cpu"]
    );
    let activity = session.activity();
    assert!(activity.busy_local_gpu);
    assert!(!activity.local_gpu_shared);
    assert!(activity.yield_request.is_none());
    assert_eq!(session.activity(), PluginActivityNotice::default());

    session.send_request(
        6,
        LAYOUT_PROJECT,
        json!({
            "layout_id": "embeddings", "item_ids": [1, 2], "offset": 0, "limit": 10,
            "control_values": {"query": "east", "search_mode": "place"}
        }),
    );
    let activity = session.activity();
    assert!(activity.busy_local_gpu);
    assert!(!activity.local_gpu_shared);
    assert!(activity.yield_request.is_none());
    session.result::<LayoutProjectResult>(6);
    assert_eq!(daemon.calls("embed_text")[0].body["device"], "gpu");
    assert!(!session.activity().busy_local_gpu);
    session.finish();
}

#[test]
fn cpu_fallback_and_caught_up_roots_need_no_gpu() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let root = folder.path().join("indexed");
    fs::create_dir(&root).unwrap();
    let local = file(&root, "stored.png", b"a");
    let thumbnail = file(folder.path(), "thumb.png", b"a");
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => gpu_status(false),
            "estimate" => ndjson(json!({"pending_files": 0})),
            "index_folders" => ndjson(json!({"state": "idle", "indexed": 0, "remaining": 0})),
            "vectors" => indexed(vec![(
                local.to_string_lossy().into_owned(),
                "image",
                "visual",
                None,
                Some([1.0, 0.0, 0.0, 0.0]),
            )]),
            "embed_paths" => ephemeral(&request),
            "search" | "search_paths" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(
        &socket,
        json!({"device": "auto", "roots": root, "gpu_contention": "cpu"}),
    );
    let items = [
        item(
            1,
            &root.join("stored.png"),
            true,
            RepresentationRole::Primary,
            "image/png",
        ),
        item(
            2,
            &thumbnail,
            false,
            RepresentationRole::Poster,
            "image/png",
        ),
    ];
    assert!(session
        .enrich(3, &items, json!({}))
        .results
        .iter()
        .all(|item| item.state == Some(EnricherItemState::Done)));
    assert_eq!(daemon.calls("estimate").len(), 1);
    assert!(daemon.calls("estimate")[0].body.get("excludes").is_none());
    assert!(daemon.calls("index_folders").is_empty());
    let notice = session.activity();
    assert_eq!(notice.progress, Some((1, 1)));
    assert!(!notice.busy_local_gpu);
    assert_eq!(daemon.calls("embed_paths")[0].body["device"], "cpu");
    session.finish();
}

#[test]
fn unavailable_daemon_leaves_items_pending_and_recovers() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "image.png", b"a");
    let mut session = Session::start();
    let start = Instant::now();
    session.configure(&socket, json!({}));
    assert!(start.elapsed() < Duration::from_millis(500));
    let item = item(1, &path, false, RepresentationRole::Poster, "image/png");
    let pending = session.enrich(3, std::slice::from_ref(&item), json!({}));
    assert_eq!(pending.results[0].state, Some(EnricherItemState::Pending));
    let _daemon = Mock::start(&socket, |request| match request["cmd"].as_str().unwrap() {
        "hello" => hello_v2(),
        "embed_paths" => ephemeral(&request),
        "search" | "search_paths" => unsupported(),
        cmd => panic!("unexpected media-index command {cmd}"),
    });
    let ready = session.enrich(4, &[item], json!({}));
    assert_eq!(ready.results[0].state, Some(EnricherItemState::Done));
    session.finish();
}

#[test]
fn search_uses_text_space_even_when_default_pca_is_in_another_space() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let audio_a = file(folder.path(), "audio-a.wav", b"a");
    let audio_b = file(folder.path(), "audio-b.wav", b"b");
    let image = file(folder.path(), "image.png", b"a");
    let _daemon = Mock::start(&socket, |request| match request["cmd"].as_str().unwrap() {
        "hello" => hello_v2(),
        "embed_paths" => ephemeral(&request),
        "embed_text" => text(&request),
        "vectors" => indexed(vec![]),
        "search" | "search_paths" | "score_texts_paths" => unsupported(),
        cmd => panic!("unexpected media-index command {cmd}"),
    });
    let mut session = Session::start();
    session.configure(&socket, json!({}));
    let items = [
        item(1, &audio_a, false, RepresentationRole::Primary, "audio/wav"),
        item(2, &audio_b, false, RepresentationRole::Primary, "audio/wav"),
        item(3, &image, false, RepresentationRole::Thumbnail, "image/png"),
    ];
    session.enrich(3, &items, json!({}));
    let default = session.project(4, &[1, 2, 3], json!({}), false);
    assert_eq!(
        default
            .points
            .iter()
            .map(|point| point.item_id)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    let highlight = session.project(
        44,
        &[1, 2, 3],
        json!({"query": "east", "search_mode": "highlight"}),
        false,
    );
    assert_eq!(highlight.frame_id, default.frame_id);
    assert_eq!(highlight.points, default.points);
    assert!(highlight.scores.unwrap().values.is_empty());
    let query = session.project(
        5,
        &[1, 2, 3],
        json!({"query": "east", "search_mode": "place"}),
        false,
    );
    assert_eq!(
        query
            .points
            .iter()
            .map(|point| point.item_id)
            .collect::<Vec<_>>(),
        [3]
    );
    assert_eq!(query.synthetic_points.len(), 1);
    assert_eq!(
        query.unmapped_reasons[&1],
        "distinct embedding space: audio-only"
    );
    assert_eq!(
        query.unmapped_reasons[&2],
        "distinct embedding space: audio-only"
    );
    assert_ne!(query.frame_id, default.frame_id);
    let cleared = session.project(6, &[1, 2, 3], json!({}), false);
    assert_eq!(cleared.points, default.points);
    assert_eq!(cleared.frame_id, default.frame_id);
    let axes = session.project(
        7,
        &[1, 2, 3],
        json!({"mode":"text_axes","text_axis_x_pos":"east"}),
        false,
    );
    let axes_highlight = session.project(
        8,
        &[1, 2, 3],
        json!({"mode":"text_axes","text_axis_x_pos":"east","query":"west"}),
        false,
    );
    assert_eq!(
        axes.points
            .iter()
            .map(|point| point.item_id)
            .collect::<Vec<_>>(),
        [3]
    );
    assert_eq!(axes_highlight.points, axes.points);
    assert_eq!(axes_highlight.frame_id, axes.frame_id);
    session.finish();
}

#[test]
fn a_new_query_fences_the_blocked_query_even_without_a_host_cancel() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "image.png", b"a");
    let (entered_tx, entered) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "embed_paths" => ephemeral(&request),
            "embed_text" => {
                if request["texts"] == json!(["west"]) {
                    entered_tx.send(()).unwrap();
                    let _ = release_rx.lock().unwrap().recv_timeout(WAIT);
                }
                text(&request)
            }
            "search" | "search_paths" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({}));
    let mut sample = item(1, &path, false, RepresentationRole::Poster, "image/png");
    session.enrich_async(3, std::slice::from_ref(&sample), json!({"query": "west"}));
    entered.recv_timeout(WAIT).unwrap();
    sample.gen = "current".into();
    session.enrich_async(4, &[sample], json!({"query": "east"}));

    let mut seen = std::collections::HashSet::new();
    for _ in 0..2 {
        let RpcMessage::Response(reply) = session.next() else {
            panic!("expected response")
        };
        assert!(seen.insert(reply.id.clone()));
        match reply.id {
            RpcId::Number(3) => assert_eq!(reply.error.unwrap().code, RpcError::CANCELLED),
            RpcId::Number(4) => {
                assert!(reply.error.is_none());
                let batch: EnrichBatchResult =
                    serde_json::from_value(reply.result.unwrap()).unwrap();
                assert_eq!(batch.results[0].gen, "current");
                assert_eq!(batch.results[0].request_id, 4);
                assert_eq!(batch.results[0].scores["similarity"], 1.0);
            }
            other => panic!("unexpected response {other:?}"),
        }
    }
    let queries = daemon.calls("embed_text");
    assert_ne!(queries[0].connection, queries[1].connection);
    release.send(()).unwrap();
    session.finish();
}

#[test]
fn malformed_binary_offsets_fail_without_consuming_the_next_connection() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "image.png", b"a");
    let malformed = AtomicBool::new(true);
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "embed_paths" => {
                let (mut header, raw) = ephemeral(&request);
                if malformed.swap(false, Ordering::Relaxed) {
                    header["binary_streams"][0]["byte_offset"] = json!(1);
                }
                (header, raw)
            }
            "search" | "search_paths" => unsupported(),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({}));
    let sample = item(1, &path, false, RepresentationRole::Poster, "image/png");
    let bad = session.enrich(3, std::slice::from_ref(&sample), json!({}));
    let reason = "Invalid media-index stream offsets or sizes";
    assert_eq!(
        bad.results[0].state,
        Some(EnricherItemState::Failed {
            reason: reason.into()
        })
    );
    let project = session.project(4, &[1], json!({}), false);
    assert_eq!(project.unmapped_reasons[&1], reason);
    let recovered = session.enrich(5, &[sample], json!({}));
    assert_eq!(recovered.results[0].state, Some(EnricherItemState::Done));
    let requests = daemon.calls("embed_paths");
    assert_ne!(requests[0].connection, requests[1].connection);
    session.finish();
}

#[test]
fn cache_only_restores_existing_vectors_without_starting_indexing() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let root = folder.path().join("indexed");
    fs::create_dir(&root).unwrap();
    let a = file(&root, "a.png", b"a");
    let b = file(&root, "b.png", b"b");
    let missing = file(&root, "later.png", b"c");
    let thumbnail = file(folder.path(), "thumb.png", b"d");
    let indexed_digest = Arc::new(Mutex::new(hex::encode(Sha256::digest(b"b"))));
    let daemon = Mock::start(&socket, {
        let a = a.to_string_lossy().into_owned();
        let b = b.to_string_lossy().into_owned();
        let digest = Arc::clone(&indexed_digest);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "vectors" => indexed(vec![
                (
                    a.clone(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                ),
                (
                    b.clone(),
                    "image",
                    "visual",
                    Some(digest.lock().unwrap().clone()),
                    Some([0.0, 1.0, 0.0, 0.0]),
                ),
            ]),
            "status" => ndjson(json!({"indexing": {"state": "idle"}})),
            "index_folders" => ndjson(json!({"state": "idle", "indexed": 0, "remaining": 0})),
            "embed_paths" => ephemeral(&request),
            "embed_text" => text(&request),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root}));
    let primary = |id, path: &Path| item(id, path, true, RepresentationRole::Primary, "image/png");
    let restore =
        |session: &mut Session, id: u64, items: Vec<EnrichBatchItem>| {
            session.send_request(id, ENRICH_BATCH, json!({
            "enricher_id": "embeddings", "request_id": id, "items": items, "cache_only": true
        }));
            session.result::<EnrichBatchResult>(id)
        };
    let first = restore(&mut session, 3, vec![primary(1, &a), primary(3, &missing)]);
    let second = restore(
        &mut session,
        4,
        vec![
            primary(2, &b),
            item(
                4,
                &thumbnail,
                false,
                RepresentationRole::Thumbnail,
                "image/png",
            ),
        ],
    );
    assert_eq!(first.results[0].state, Some(EnricherItemState::Done));
    assert_eq!(first.results[1].state, Some(EnricherItemState::Pending));
    assert_eq!(second.results[0].state, Some(EnricherItemState::Done));
    for output in &second.results[1..] {
        assert_eq!(output.state, Some(EnricherItemState::Pending));
    }
    assert_eq!(daemon.calls("vectors").len(), 1);
    assert!(daemon.calls("index_folders").is_empty());
    assert!(daemon.calls("embed_paths").is_empty());
    let frame = session.project(5, &[1, 2, 3], json!({}), false);
    assert_eq!(frame.points.len(), 2);
    assert!(frame.unmapped_reasons.contains_key(&3));
    // A regular save can populate the score query between two restore batches.
    let score = |session: &mut Session, id, cache_only| {
        session.send_request(
            id,
            ENRICH_BATCH,
            json!({
                "enricher_id": "embeddings", "request_id": id, "items": [primary(1, &a)],
                "control_values": {"query": "east"}, "cache_only": cache_only
            }),
        );
        session.result::<EnrichBatchResult>(id).results.remove(0)
    };
    assert_eq!(
        score(&mut session, 6, true).state,
        Some(EnricherItemState::Pending)
    );
    assert!(daemon.calls("embed_text").is_empty());
    assert_eq!(score(&mut session, 7, false).scores["similarity"], 1.0);
    assert_eq!(score(&mut session, 8, true).scores["similarity"], 1.0);
    assert_eq!(daemon.calls("embed_text").len(), 1);
    // A retry for an item missed on an earlier read must see newly indexed rows.
    restore(&mut session, 9, vec![primary(3, &missing)]);
    let reads = daemon.calls("vectors").len();
    restore(&mut session, 10, vec![primary(3, &missing)]);
    assert_eq!(daemon.calls("vectors").len(), reads + 1);
    // An edit during recovery invalidates a row even when its path is unchanged.
    let bytes = b"edited during recovery";
    fs::write(&b, bytes).unwrap();
    let stale = restore(&mut session, 11, vec![primary(2, &b)]);
    assert_eq!(stale.results[0].state, Some(EnricherItemState::Pending));
    // The viewer can become idle while the index still serves that old row.
    let idle = session.enrich(12, &[primary(2, &b)], json!({}));
    assert_eq!(idle.results[0].state, Some(EnricherItemState::Pending));
    *indexed_digest.lock().unwrap() = hex::encode(Sha256::digest(bytes));
    let edited = restore(&mut session, 13, vec![primary(2, &b)]);
    assert_eq!(edited.results[0].state, Some(EnricherItemState::Done));
    assert_eq!(daemon.calls("vectors").len(), reads + 4);
    assert!(daemon.calls("index_folders").is_empty());
    session.finish();
}

#[test]
fn cache_only_keeps_other_roots_when_a_vector_read_fails() {
    for disconnected in [false, true] {
        let folder = tempfile::tempdir().unwrap();
        let socket = folder.path().join("media.sock");
        let roots = ["a", "b", "c"].map(|s| folder.path().join(s));
        let items = roots
            .iter()
            .enumerate()
            .map(|(i, root)| {
                fs::create_dir(root).unwrap();
                let path = file(root, "pic.png", b"x");
                item(
                    i as u64,
                    &path,
                    true,
                    RepresentationRole::Primary,
                    "image/png",
                )
            })
            .collect::<Vec<_>>();
        let daemon = Mock::start(&socket, move |req| match req["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "vectors" => {
                let root = Path::new(req["roots"][0].as_str().unwrap());
                if root.ends_with("b") {
                    if disconnected {
                        return (Value::Null, Vec::new());
                    }
                    return remote_error("unreadable", "unreadable root");
                }
                indexed(vec![(
                    root.join("pic.png").to_string_lossy().into_owned(),
                    "image",
                    "visual",
                    None,
                    Some([1., 0., 0., 0.]),
                )])
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        });
        let mut session = Session::start();
        session.configure(
            &socket,
            json!({"roots": roots.map(|r| r.display().to_string()).join("\n")}),
        );
        session.send_request(
            3,
            ENRICH_BATCH,
            json!({
                "enricher_id":"embeddings", "request_id":3, "items":items, "cache_only":true
            }),
        );
        let result = session.result::<EnrichBatchResult>(3);
        assert_eq!(result.results[0].state, Some(EnricherItemState::Done));
        assert_eq!(result.results[1].state, Some(EnricherItemState::Pending));
        assert_eq!(result.results[2].state, Some(EnricherItemState::Done));
        assert_eq!(daemon.calls("vectors").len(), 3);
        session.finish();
    }
}

#[test]
fn cache_only_finds_a_late_row_after_a_regular_save_loaded_the_root() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let saved = file(folder.path(), "save.png", b"a");
    let old = file(folder.path(), "old.png", b"b");
    let available = Arc::new(AtomicBool::new(false));
    let _daemon = Mock::start(&socket, {
        let saved = saved.display().to_string();
        let old = old.display().to_string();
        let available = available.clone();
        move |req| match req["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "vectors" => {
                let row = |path| (path, "image", "visual", None, Some([1., 0., 0., 0.]));
                let mut rows = vec![row(saved.clone())];
                if available.load(Ordering::Relaxed) {
                    rows.push(row(old.clone()));
                }
                indexed(rows)
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots":folder.path(), "auto_index":"off"}));
    let primary = |id, path: &Path| item(id, path, true, RepresentationRole::Primary, "image/png");
    let first = session.enrich(3, &[primary(1, &saved)], json!({}));
    assert_eq!(first.results[0].state, Some(EnricherItemState::Done));
    for (id, state) in [
        (4, EnricherItemState::Pending),
        (5, EnricherItemState::Done),
    ] {
        session.send_request(id,ENRICH_BATCH,json!({
            "enricher_id":"embeddings", "request_id":id, "items":[primary(2,&old)], "cache_only":true
        }));
        assert_eq!(
            session.result::<EnrichBatchResult>(id).results[0].state,
            Some(state)
        );
        available.store(true, Ordering::Relaxed);
    }
    session.finish();
}

#[test]
fn gpu_lease_blocker_keeps_root_and_ephemeral_items_pending() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let root = folder.path().join("indexed");
    fs::create_dir(&root).unwrap();
    let root_img = file(&root, "in_root.png", b"r");
    let standalone_img = file(folder.path(), "standalone.png", b"s");
    let daemon = Mock::start(&socket, |request| match request["cmd"].as_str().unwrap() {
        "hello" => hello_v2(),
        "roots" => ndjson(json!({"roots": []})),
        "status" => {
            let (mut status, bytes) = gpu_status(true);
            status["gpu"]["active_leases"] = json!([{"lease_id": "external"}]);
            (status, bytes)
        }
        "estimate" => ndjson(json!({"pending_files": 1})),
        "vectors" => indexed(vec![]),
        cmd => panic!("unexpected media-index command {cmd}"),
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root, "device": "gpu"}));
    let reply = session.enrich(
        3,
        &[
            item(1, &root_img, true, RepresentationRole::Primary, "image/png"),
            item(
                2,
                &standalone_img,
                false,
                RepresentationRole::Primary,
                "image/png",
            ),
        ],
        json!({}),
    );
    let root_out = reply.results.iter().find(|r| r.item_id == 1).unwrap();
    assert_eq!(root_out.state, Some(EnricherItemState::Pending));
    assert!(root_out.background_pending);
    let standalone_out = reply.results.iter().find(|r| r.item_id == 2).unwrap();
    assert_eq!(standalone_out.state, Some(EnricherItemState::Pending));
    assert!(standalone_out.background_pending);
    assert!(serde_json::to_string(&reply.sections)
        .unwrap()
        .contains("retrying"));
    // Healthy socket stays open across non-transport GPU lease errors.
    let status_calls = daemon.calls("status");
    assert!(status_calls.len() >= 2);
    assert_eq!(status_calls[0].connection, status_calls[1].connection);
    session.finish();
}

#[test]
fn native_single_poles_calibrate_unit_scores_and_fall_back_only_when_unsupported() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("scoring.sock");
    let image = file(folder.path(), "test.png", b"a");
    let other = file(folder.path(), "other.png", b"b");
    let daemon = Mock::start(&socket, {
        let image = image.to_string_lossy().into_owned();
        let other = other.to_string_lossy().into_owned();
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing":{"state":"idle"}})),
            "index_folders" => {
                assert!(request.get("excludes").is_none());
                ndjson(json!({"state":"idle","remaining":0}))
            }
            "vectors" => indexed(vec![
                (
                    image.clone(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                ),
                (
                    other.clone(),
                    "image",
                    "visual",
                    None,
                    Some([0.0, 1.0, 0.0, 0.0]),
                ),
            ]),
            "score_texts" if request["texts"] == json!(["native"]) => {
                assert_eq!(request["pool"], "mean");
                assert_eq!(request["device"], "cpu");
                ndjson(
                    json!({"layout_space_id":"visual","dim":DIM,"scoring_mode":"cosine","scores":{image.clone():[0.5],other.clone():[0.25]}}),
                )
            }
            "score_texts" if request["texts"] == json!(["east"]) => unsupported(),
            "score_texts" => remote_error("internal", "text inference failed"),
            "embed_text" if request["texts"] == json!(["east"]) => text(&request),
            "embed_text" => remote_error("internal", "text embedding failed"),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": folder.path()}));
    session.enrich(
        3,
        &[
            item(1, &image, true, RepresentationRole::Primary, "image/png"),
            item(2, &other, true, RepresentationRole::Primary, "image/png"),
        ],
        json!({}),
    );
    let native = session.project(
        4,
        &[1, 2],
        json!({"mode":"text_axes","text_axis_x_pos":"native","text_axis_y_neg":"native","even_grid":false,"dimensions":"2d"}),
        false,
    );
    // Scores of 0.25 and 0.5 fill the axis, which a fixed unit range would
    // squeeze into a quarter of one half.
    assert_eq!(native.points[0].position, [12.0, -12.0, 0.0]);
    assert_eq!(native.points[1].position, [-12.0, 12.0, 0.0]);
    assert_eq!(
        native.axis_labels[..2],
        [Some("native".into()), Some("not native".into())]
    );
    assert!(daemon.calls("embed_text").is_empty());
    let cached = session.project(
        8,
        &[1, 2],
        json!({"mode":"text_axes","text_axis_x_pos":"native","text_axis_y_neg":"native","even_grid":false,"dimensions":"2d"}),
        false,
    );
    assert_eq!(cached.points[0].position, native.points[0].position);
    assert_eq!(daemon.calls("score_texts").len(), 1);
    let fallback = session.project(
        5,
        &[1, 2],
        json!({"mode":"text_axes","text_axis_x_pos":"east","even_grid":false}),
        false,
    );
    assert_eq!(fallback.points[0].position[0], 12.0);
    assert_eq!(fallback.points[1].position[0], -12.0);
    for (id, controls, detail) in [
        (
            6,
            json!({"mode":"text_axes","text_axis_x_pos":"bad"}),
            "text inference failed",
        ),
        (
            7,
            json!({"mode":"text_axes","text_axis_x_pos":"bad","text_axis_x_neg":"opposite"}),
            "text embedding failed",
        ),
    ] {
        let failed = session.project(id, &[1, 2], controls, false);
        assert!(failed
            .error
            .as_deref()
            .is_some_and(|error| error.contains(detail)));
        assert!(failed
            .stats
            .iter()
            .any(|stat| stat.label == "Text embeddings" && stat.value.contains(detail)));
        assert!(failed.points.is_empty() && failed.axis_labels.iter().all(Option::is_none));
    }
    session.finish();
}

#[test]
fn native_single_poles_fall_back_for_individual_missing_scores() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("partial-scoring.sock");
    let images = [
        file(folder.path(), "scored.png", b"a"),
        file(folder.path(), "errored.png", b"b"),
        file(folder.path(), "omitted.png", b"c"),
    ];
    let daemon = Mock::start(&socket, {
        let paths = images
            .each_ref()
            .map(|path| path.to_string_lossy().into_owned());
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing":{"state":"idle"}})),
            "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
            "vectors" => indexed(
                paths
                    .iter()
                    .map(|path| {
                        (
                            path.clone(),
                            "image",
                            "visual",
                            None,
                            Some([1.0, 0.0, 0.0, 0.0]),
                        )
                    })
                    .collect(),
            ),
            "score_texts" => ndjson(json!({
                "layout_space_id": "visual", "dim": DIM, "scoring_mode": "cosine",
                "scores": {paths[0].clone(): [0.25], paths[1].clone(): [0.5]},
                "errors": {paths[1].clone(): "File unavailable"}
            })),
            "embed_text" => text(&request),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": folder.path()}));
    let items = std::array::from_fn::<_, 3, _>(|i| {
        item(
            i as u64 + 1,
            &images[i],
            true,
            RepresentationRole::Primary,
            "image/png",
        )
    });
    session.enrich(3, &items, json!({}));
    let result = session.project(
        4,
        &[1, 2, 3],
        json!({"mode":"text_axes","text_axis_x_pos":"east","even_grid":false}),
        false,
    );
    assert_eq!(result.error, None);
    assert_eq!(
        result
            .points
            .iter()
            .map(|point| point.position[0])
            .collect::<Vec<_>>(),
        // Raw scores 0.25, 1 and 1 around their mean of 0.75.
        [-12.0, 6.0, 6.0]
    );
    assert!(result
        .stats
        .iter()
        .any(|stat| { stat.label == "Cosine fallback" && stat.value == "2 / 3 items" }));
    assert_eq!(daemon.calls("embed_text").len(), 1);
    session.finish();
}

#[test]
fn reused_socket_eof_and_remote_gpu_failures_remain_retryable() {
    use std::sync::atomic::AtomicUsize;
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("retry.sock");
    let image = file(folder.path(), "test.png", b"a");
    let attempts = AtomicUsize::new(0);
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "embed_paths" => match attempts.fetch_add(1, Ordering::Relaxed) {
                1 => (Value::Null, Vec::new()),
                2 => remote_error("insufficient_vram", "busy GPU"),
                3 => remote_error("gpu_yield_blocked", "busy GPU"),
                _ => ephemeral(&request),
            },
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({}));
    let items = [item(
        1,
        &image,
        false,
        RepresentationRole::Poster,
        "image/png",
    )];
    assert_eq!(
        session.enrich(3, &items, json!({})).results[0].state,
        Some(EnricherItemState::Done)
    );
    for id in 4..=6 {
        let result = session.enrich(id, &items, json!({}));
        assert_eq!(result.results[0].state, Some(EnricherItemState::Pending));
        assert!(result.results[0].background_pending);
    }
    assert_eq!(
        session.enrich(7, &items, json!({})).results[0].state,
        Some(EnricherItemState::Done)
    );
    let paths = daemon.calls("embed_paths");
    assert_eq!(paths[0].connection, paths[1].connection);
    assert_ne!(paths[1].connection, paths[2].connection);
    session.finish();
}

#[test]
fn changed_daemon_invalidates_root_snapshots_and_known_digests() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("switch.sock");
    let root = folder.path().join("indexed");
    fs::create_dir(&root).unwrap();
    let image = file(&root, "indexed.png", b"a");
    let poster = file(folder.path(), "ephemeral.png", b"a");
    let start_daemon = |model, sign: f32| {
        let image = image.to_string_lossy().into_owned();
        Mock::start(&socket, move |request| {
            match request["cmd"].as_str().unwrap() {
                "hello" => {
                    let (mut header, binary) = hello_v2();
                    header["embedding_spaces"]["image"]["model_id"] = json!(model);
                    (header, binary)
                }
                "status" => ndjson(json!({"indexing":{"state":"idle"}})),
                "index_folders" => ndjson(json!({"state":"idle","remaining":0})),
                "vectors" => indexed(vec![(
                    image.clone(),
                    "image",
                    "visual",
                    None,
                    Some([sign, 0.0, 0.0, 0.0]),
                )]),
                "embed_paths" => ephemeral(&request),
                "embed_text" => text(&request),
                cmd => panic!("unexpected media-index command {cmd}"),
            }
        })
    };
    let _old = start_daemon("old", 1.0);
    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root}));
    let items = [
        item(1, &image, true, RepresentationRole::Primary, "image/png"),
        item(2, &poster, false, RepresentationRole::Poster, "image/png"),
    ];
    let old = session.enrich(3, &items, json!({"query":"east"}));
    assert_eq!(old.results[0].scores["similarity"], 1.0);
    fs::rename(&socket, folder.path().join("retired.sock")).unwrap();
    let new = start_daemon("new", -1.0);
    let result = session.enrich(4, &items, json!({"query":"east"}));
    assert_eq!(result.results[0].scores["similarity"], 0.0);
    assert_eq!(new.calls("vectors").len(), 1);
    assert!(new.calls("embed_paths")[0]
        .body
        .get("known_digests")
        .is_none());
    session.finish();
}

#[test]
fn mismatched_unchanged_is_retried_once_without_a_known_digest() {
    use std::sync::atomic::AtomicUsize;
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("digest.sock");
    let image = file(folder.path(), "image.png", b"a");
    let attempts = AtomicUsize::new(0);
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "embed_paths" if attempts.fetch_add(1, Ordering::Relaxed) == 1 => binary(vec![(
                request["paths"][0].as_str().unwrap().to_owned(),
                "image",
                "visual",
                Some("0".repeat(64)),
                None,
            )]),
            "embed_paths" => ephemeral(&request),
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({}));
    let items = [item(
        1,
        &image,
        false,
        RepresentationRole::Poster,
        "image/png",
    )];
    for id in 3..=4 {
        let result = session.enrich(id, &items, json!({}));
        assert_eq!(result.results[0].state, Some(EnricherItemState::Done));
    }
    let requests = daemon.calls("embed_paths");
    assert_eq!(requests.len(), 3);
    assert!(requests[1].body.get("known_digests").is_some());
    assert!(requests[2].body.get("known_digests").is_none());
    assert_eq!(requests[1].body["paths"], requests[2].body["paths"]);
    session.finish();
}

#[test]
fn status_without_gpu_block_delegates_auto_device_to_daemon() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "one.png", b"a");
    let indexed_flag = Arc::new(AtomicBool::new(false));
    let daemon = Mock::start(&socket, {
        let path = path.clone();
        let indexed_flag = Arc::clone(&indexed_flag);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({
                "ok": true,
                "protocol_version": 2,
                "backend": {"default_layout_space_id": "visual:mean"},
                "indexing": {"state": "idle", "roots": [], "requests": []},
            })),
            "estimate" => ndjson(json!({
                "pending_files": usize::from(!indexed_flag.load(Ordering::Relaxed))
            })),
            "vectors" => {
                if indexed_flag.load(Ordering::Relaxed) {
                    indexed(vec![(
                        path.to_string_lossy().into_owned(),
                        "image",
                        "visual",
                        None,
                        Some([1.0, 0.0, 0.0, 0.0]),
                    )])
                } else {
                    indexed(vec![])
                }
            }
            "index_folders" => {
                indexed_flag.store(true, Ordering::Relaxed);
                ndjson(json!({"state": "completed", "indexed": 1, "remaining": 0, "errors": {}}))
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"device": "auto", "roots": folder.path()}));
    let out = session.enrich(
        3,
        &[item(
            1,
            &path,
            true,
            RepresentationRole::Primary,
            "image/png",
        )],
        json!({}),
    );
    assert_eq!(out.results[0].state, Some(EnricherItemState::Done));
    let calls = daemon.calls("index_folders");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].body["device"], json!("auto"));
    session.finish();
}

#[test]
fn completed_job_entry_does_not_skip_fresh_v2_estimate() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let path = file(folder.path(), "new.png", b"a");
    let indexed_flag = Arc::new(AtomicBool::new(false));
    let daemon = Mock::start(&socket, {
        let root = folder.path().to_string_lossy().into_owned();
        let path = path.clone();
        let indexed_flag = Arc::clone(&indexed_flag);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({
                "ok": true,
                "protocol_version": 2,
                "backend": {"default_layout_space_id": "visual:mean"},
                "gpu": {"supports_gpu": true, "gpu_resident": true, "driver_vram_free_bytes": 8_000_000_000u64, "peak_vram_mib": 4096, "active_gpu_rpcs": 0, "active_leases": []},
                "indexing": {
                    "state": "idle",
                    "roots": [root],
                    "requests": [{
                        "roots": [root],
                        "state": "completed",
                        "indexed_files": 5,
                        "total_estimated": 5,
                    }],
                },
            })),
            "estimate" => ndjson(json!({
                "pending_files": usize::from(!indexed_flag.load(Ordering::Relaxed))
            })),
            "vectors" => {
                if indexed_flag.load(Ordering::Relaxed) {
                    indexed(vec![(
                        path.to_string_lossy().into_owned(),
                        "image",
                        "visual",
                        None,
                        Some([0.0, 1.0, 0.0, 0.0]),
                    )])
                } else {
                    indexed(vec![])
                }
            }
            "index_folders" => {
                indexed_flag.store(true, Ordering::Relaxed);
                ndjson(json!({"state": "completed", "indexed": 1, "remaining": 0, "errors": {}}))
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"device": "auto", "roots": folder.path()}));
    let out = session.enrich(
        3,
        &[item(
            1,
            &path,
            true,
            RepresentationRole::Primary,
            "image/png",
        )],
        json!({}),
    );
    assert_eq!(out.results[0].state, Some(EnricherItemState::Done));
    assert!(!daemon.calls("estimate").is_empty());
    assert_eq!(daemon.calls("index_folders").len(), 1);
    session.finish();
}

#[test]
fn unknown_remaining_with_partial_vectors_indexes_new_files() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let first = file(folder.path(), "first.png", b"a");
    let second = file(folder.path(), "second.png", b"b");
    let indexed_second = Arc::new(AtomicBool::new(false));
    let daemon = Mock::start(&socket, {
        let first = first.clone();
        let second = second.clone();
        let indexed_second = Arc::clone(&indexed_second);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({
                "ok": true,
                "protocol_version": 2,
                "backend": {"default_layout_space_id": "visual:custom"},
                "gpu": {"supports_gpu": true, "gpu_resident": true, "driver_vram_free_bytes": 8_000_000_000u64, "peak_vram_mib": 4096, "active_gpu_rpcs": 0, "active_leases": []},
                "indexing": {"state": "idle", "roots": [], "requests": []},
            })),
            "vectors" => {
                let mut rows = vec![(
                    first.to_string_lossy().into_owned(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                )];
                if indexed_second.load(Ordering::Relaxed) {
                    rows.push((
                        second.to_string_lossy().into_owned(),
                        "image",
                        "visual",
                        None,
                        Some([0.0, 1.0, 0.0, 0.0]),
                    ));
                }
                indexed(rows)
            }
            "index_folders" => {
                indexed_second.store(true, Ordering::Relaxed);
                ndjson(json!({"state": "completed", "indexed": 1, "remaining": 0, "errors": {}}))
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"device": "auto", "roots": folder.path()}));
    let out = session.enrich(
        3,
        &[item(
            2,
            &second,
            true,
            RepresentationRole::Primary,
            "image/png",
        )],
        json!({}),
    );
    assert_eq!(out.results[0].state, Some(EnricherItemState::Done));
    assert_eq!(daemon.calls("index_folders").len(), 1);
    session.finish();
}

#[test]
fn estimate_zero_after_invalidation_reloads_externally_indexed_vector() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let first = file(folder.path(), "first.png", b"a");
    let second = file(folder.path(), "second.png", b"b");
    let expose_second = Arc::new(AtomicBool::new(false));
    let daemon = Mock::start(&socket, {
        let first = first.clone();
        let second = second.clone();
        let expose_second = Arc::clone(&expose_second);
        move |request| match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({
                "ok": true,
                "protocol_version": 2,
                "backend": {"default_layout_space_id": "visual:mean"},
                "gpu": {"supports_gpu": true, "gpu_resident": true, "driver_vram_free_bytes": 8_000_000_000u64, "peak_vram_mib": 4096, "active_gpu_rpcs": 0, "active_leases": []},
                "indexing": {"state": "idle", "roots": [], "requests": []},
            })),
            "estimate" => ndjson(json!({"pending_files": 0})),
            "vectors" => {
                let mut rows = vec![(
                    first.to_string_lossy().into_owned(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                )];
                if expose_second.load(Ordering::Relaxed) {
                    rows.push((
                        second.to_string_lossy().into_owned(),
                        "image",
                        "visual",
                        None,
                        Some([0.0, 1.0, 0.0, 0.0]),
                    ));
                }
                indexed(rows)
            }
            cmd => panic!("unexpected media-index command {cmd}"),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({"device": "auto", "roots": folder.path()}));
    let first_out = session.enrich(
        3,
        &[item(
            1,
            &first,
            true,
            RepresentationRole::Primary,
            "image/png",
        )],
        json!({}),
    );
    assert_eq!(first_out.results[0].state, Some(EnricherItemState::Done));

    // Another client indexes `second.png`, so v2 estimate stays 0 while the
    // snapshot invalidates because `second.png` is missing from cached rows.
    expose_second.store(true, Ordering::Relaxed);
    let second_out = session.enrich(
        4,
        &[item(
            2,
            &second,
            true,
            RepresentationRole::Primary,
            "image/png",
        )],
        json!({}),
    );
    assert_eq!(second_out.results[0].state, Some(EnricherItemState::Done));
    assert_eq!(daemon.calls("vectors").len(), 2);
    session.finish();
}

#[test]
fn viewer_lend_gpu_borrows_with_evict_cap_and_wakes_blocked_root() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let photo = file(folder.path(), "photo.png", b"png");
    let yielded = Arc::new(AtomicBool::new(false));
    let yielded_flag = Arc::clone(&yielded);
    let done_indexing = Arc::new(AtomicBool::new(false));
    let indexed_flag = Arc::clone(&done_indexing);
    let photo_path = photo.to_string_lossy().into_owned();
    let daemon = Mock::start(&socket, move |request| match request["cmd"].as_str() {
        Some("hello") => hello_v2(),
        Some("status") => ndjson(json!({
            "ok": true,
            "protocol_version": 2,
            "backend": {"default_layout_space_id": "visual:mean"},
            "gpu": {
                "supports_gpu": true,
                "gpu_resident": false,
                "driver_vram_free_bytes": if yielded_flag.load(Ordering::Acquire) {
                    8_u64 * 1024 * 1024 * 1024
                } else {
                    0
                },
                "peak_vram_mib": 4096,
                "active_gpu_rpcs": 0,
                "active_leases": [],
            },
            "indexing": {"state": "idle", "roots": [], "requests": []},
        })),
        Some("estimate") => ndjson(json!({
            "pending_files": if indexed_flag.load(Ordering::Acquire) { 0 } else { 1 }
        })),
        Some("vectors") => {
            if indexed_flag.load(Ordering::Acquire) {
                indexed(vec![(
                    photo_path.clone(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                )])
            } else {
                indexed(vec![])
            }
        }
        Some("index_folders") => {
            indexed_flag.store(true, Ordering::Release);
            ndjson(json!({"state": "completed", "indexed": 1, "remaining": 0}))
        }
        cmd => panic!("unexpected media-index command {cmd:?}"),
    });
    let mut session = Session::start();
    // Default gpu_contention is "wait" — should defer without borrowing when lend_gpu is false.
    session.configure(
        &socket,
        json!({"device": "auto", "roots": folder.path(), "yield_timeout_ms": 200}),
    );
    let first = session.enrich(
        3,
        &[item(
            1,
            &photo,
            true,
            RepresentationRole::Primary,
            "image/png",
        )],
        json!({}),
    );
    assert!(first.results[0].background_pending);
    assert!(daemon.calls("index_folders").is_empty());
    let wait_notice = session.activity();
    assert_eq!(
        wait_notice.message.as_deref(),
        Some("Waiting for GPU memory")
    );
    assert!(wait_notice.yield_request.is_none());

    // Immediately re-enrich with lend_gpu = true: bypasses GPU retry backoff,
    // emits yield request with evict_to_mib = Some(256), and runs on GPU once acked.
    session.send_request(
        4,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 4,
            "items": [item(1, &photo, true, RepresentationRole::Primary, "image/png")],
            "control_values": {},
            "lend_gpu": true,
        }),
    );
    let borrow_notice = session.activity();
    assert!(borrow_notice.busy_local_gpu && borrow_notice.local_gpu_shared);
    assert_eq!(borrow_notice.evict_to_mib, Some(256));
    yielded.store(true, Ordering::Release);
    session.notify(
        "host.yield_ack",
        json!({"seq": borrow_notice.yield_request.unwrap()}),
    );
    let second = session.result::<EnrichBatchResult>(4);
    assert_eq!(second.results[0].state, Some(EnricherItemState::Done));
    assert_eq!(daemon.calls("index_folders").len(), 1);
    assert_eq!(daemon.calls("index_folders")[0].body["device"], "gpu");
    session.finish();
}

#[test]
fn multi_root_progress_aggregates_across_known_roots() {
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let socket = dir_a.path().join("media.sock");
    let file_a = file(dir_a.path(), "a.png", b"a");
    let file_b = file(dir_b.path(), "b.png", b"b");
    let root_a = dir_a.path().to_string_lossy().into_owned();
    let root_b = dir_b.path().to_string_lossy().into_owned();
    let path_a = file_a.to_string_lossy().into_owned();
    let path_b = file_b.to_string_lossy().into_owned();
    let _daemon = Mock::start(&socket, move |request| match request["cmd"].as_str() {
        Some("hello") => hello_v2(),
        Some("status") => ndjson(json!({
            "ok": true,
            "protocol_version": 2,
            "backend": {"default_layout_space_id": "visual:mean"},
            "gpu": {
                "supports_gpu": true,
                "gpu_resident": true,
                "driver_vram_free_bytes": 8_000_000_000u64,
                "peak_vram_mib": 4096,
                "active_gpu_rpcs": 0,
                "active_leases": [],
            },
            "indexing": {"state": "idle", "roots": [], "requests": []},
        })),
        Some("estimate") => ndjson(json!({"pending_files": 0})),
        Some("vectors") => {
            let root = request["roots"][0].as_str().unwrap();
            if root == root_a {
                indexed(vec![(
                    path_a.clone(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                )])
            } else {
                assert_eq!(root, root_b);
                indexed(vec![(
                    path_b.clone(),
                    "image",
                    "visual",
                    None,
                    Some([0.0, 1.0, 0.0, 0.0]),
                )])
            }
        }
        cmd => panic!("unexpected media-index command {cmd:?}"),
    });
    let mut session = Session::start();
    let joined_roots = format!("{}\n{}", dir_a.path().display(), dir_b.path().display());
    session.configure(&socket, json!({"device": "auto", "roots": joined_roots}));
    let batch = [
        item(1, &file_a, true, RepresentationRole::Primary, "image/png"),
        item(2, &file_b, true, RepresentationRole::Primary, "image/png"),
    ];
    let _ = session.enrich(3, &batch, json!({}));
    assert_eq!(session.activity().progress, Some((1, 1)));
    let _ = session.enrich(4, &batch, json!({}));
    assert_eq!(session.activity().progress, Some((2, 2)));
    session.finish();

    // auto_index = "off" must also record remaining = 0 so multi-root totals sum both roots.
    let mut off_session = Session::start();
    off_session.configure(
        &socket,
        json!({"device": "auto", "auto_index": "off", "roots": joined_roots}),
    );
    let _ = off_session.enrich(5, &batch, json!({}));
    assert_eq!(off_session.activity().progress, Some((1, 1)));
    let _ = off_session.enrich(6, &batch, json!({}));
    assert_eq!(off_session.activity().progress, Some((2, 2)));
    off_session.finish();
}

#[test]
fn lend_gpu_epoch_reawakens_blocked_root_without_intervening_off_batch() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let photo = file(folder.path(), "photo.png", b"png");
    let yielded_epoch2 = Arc::new(AtomicBool::new(false));
    let yielded_flag = Arc::clone(&yielded_epoch2);
    let done_indexing = Arc::new(AtomicBool::new(false));
    let indexed_flag = Arc::clone(&done_indexing);
    let photo_path = photo.to_string_lossy().into_owned();
    let daemon = Mock::start(&socket, move |request| match request["cmd"].as_str() {
        Some("hello") => hello_v2(),
        Some("status") => ndjson(json!({
            "ok": true,
            "protocol_version": 2,
            "backend": {"default_layout_space_id": "visual:mean"},
            "gpu": {
                "supports_gpu": true,
                "gpu_resident": false,
                "driver_vram_free_bytes": if yielded_flag.load(Ordering::Acquire) {
                    8_u64 * 1024 * 1024 * 1024
                } else {
                    0
                },
                "peak_vram_mib": 4096,
                "active_gpu_rpcs": 0,
                "active_leases": [],
            },
            "indexing": {"state": "idle", "roots": [], "requests": []},
        })),
        Some("estimate") => ndjson(json!({
            "pending_files": if indexed_flag.load(Ordering::Acquire) { 0 } else { 1 }
        })),
        Some("vectors") => {
            if indexed_flag.load(Ordering::Acquire) {
                indexed(vec![(
                    photo_path.clone(),
                    "image",
                    "visual",
                    None,
                    Some([1.0, 0.0, 0.0, 0.0]),
                )])
            } else {
                indexed(vec![])
            }
        }
        Some("index_folders") => {
            indexed_flag.store(true, Ordering::Release);
            ndjson(json!({"state": "completed", "indexed": 1, "remaining": 0}))
        }
        cmd => panic!("unexpected media-index command {cmd:?}"),
    });
    let mut session = Session::start();
    session.configure(
        &socket,
        json!({"device": "auto", "roots": folder.path(), "yield_timeout_ms": 100}),
    );
    // Epoch 1 borrows and still sees 0 free VRAM -> enters GPU-blocked retry backoff.
    session.send_request(
        3,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 3,
            "items": [item(1, &photo, true, RepresentationRole::Primary, "image/png")],
            "control_values": {},
            "lend_gpu": true,
            "lend_gpu_epoch": 1,
        }),
    );
    let borrow1 = session.activity();
    session.notify(
        "host.yield_ack",
        json!({"seq": borrow1.yield_request.unwrap()}),
    );
    let out1 = session.result::<EnrichBatchResult>(3);
    assert!(out1.results[0].background_pending);
    let _clear = session.activity();
    let wait_notice = session.activity();
    assert_eq!(
        wait_notice.message.as_deref(),
        Some("Waiting for GPU memory (viewer yielded)")
    );

    // Same epoch 1 does not spin while retry backoff is active.
    let status_before = daemon.calls("status").len();
    session.send_request(
        4,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 4,
            "items": [item(1, &photo, true, RepresentationRole::Primary, "image/png")],
            "control_values": {},
            "lend_gpu": true,
            "lend_gpu_epoch": 1,
        }),
    );
    let out2 = session.result::<EnrichBatchResult>(4);
    assert!(out2.results[0].background_pending);
    assert_eq!(daemon.calls("status").len(), status_before);

    // Epoch 2 arrives directly (no batch ran while lending was off) -> wakes immediately.
    session.send_request(
        5,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 5,
            "items": [item(1, &photo, true, RepresentationRole::Primary, "image/png")],
            "control_values": {},
            "lend_gpu": true,
            "lend_gpu_epoch": 2,
        }),
    );
    let borrow2 = session.activity();
    yielded_epoch2.store(true, Ordering::Release);
    session.notify(
        "host.yield_ack",
        json!({"seq": borrow2.yield_request.unwrap()}),
    );
    let out3 = session.result::<EnrichBatchResult>(5);
    assert_eq!(out3.results[0].state, Some(EnricherItemState::Done));
    session.finish();
}

#[test]
fn gpu_blocked_root_keeps_estimate_in_multi_root_progress() {
    let parent = tempfile::tempdir().unwrap();
    let dir_a = parent.path().join("a");
    let dir_b = parent.path().join("b");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    let socket = parent.path().join("media.sock");
    let file_a = file(&dir_a, "a.png", b"a");
    let file_b = file(&dir_b, "b.png", b"b");
    let root_a = dir_a.to_string_lossy().into_owned();
    let path_b = file_b.to_string_lossy().into_owned();
    let _daemon = Mock::start(&socket, move |request| match request["cmd"].as_str() {
        Some("hello") => hello_v2(),
        Some("status") => ndjson(json!({
            "ok": true,
            "protocol_version": 2,
            "backend": {"default_layout_space_id": "visual:mean"},
            "gpu": {
                "supports_gpu": true,
                "gpu_resident": false,
                "driver_vram_free_bytes": 0,
                "peak_vram_mib": 4096,
                "active_gpu_rpcs": 0,
                "active_leases": [],
            },
            "indexing": {"state": "idle", "roots": [], "requests": []},
        })),
        Some("estimate") => {
            let root = request["roots"][0].as_str().unwrap();
            let pending = if root == root_a { 5 } else { 0 };
            ndjson(json!({"pending_files": pending}))
        }
        Some("vectors") => {
            let root = request["roots"][0].as_str().unwrap();
            if root == root_a {
                indexed(vec![])
            } else {
                indexed(vec![(
                    path_b.clone(),
                    "image",
                    "visual",
                    None,
                    Some([0.0, 1.0, 0.0, 0.0]),
                )])
            }
        }
        cmd => panic!("unexpected media-index command {cmd:?}"),
    });
    let mut session = Session::start();
    let joined_roots = format!("{}\n{}", dir_a.display(), dir_b.display());
    session.configure(&socket, json!({"device": "auto", "roots": joined_roots}));
    let batch = [
        item(1, &file_a, true, RepresentationRole::Primary, "image/png"),
        item(2, &file_b, true, RepresentationRole::Primary, "image/png"),
    ];
    // Root A estimates 5 pending and blocks on GPU memory before finishing inference.
    let _ = session.enrich(3, &batch, json!({}));
    assert_eq!(session.activity().progress, Some((0, 5)));
    // Root B has 1/1 done; aggregate must preserve root A's 0/5 -> (1, 6).
    let _ = session.enrich(4, &batch, json!({}));
    assert_eq!(session.activity().progress, Some((1, 6)));
    session.finish();
}

#[test]
fn cuda_oom_halves_indexing_batch_size_and_settles_instead_of_failing() {
    use std::sync::Mutex;

    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("oom.sock");
    let root = folder.path().join("media");
    fs::create_dir(&root).unwrap();
    let files: Vec<_> = (0..8)
        .map(|i| {
            file(
                &root,
                &format!("img_{i}.png"),
                format!("data-{i}").as_bytes(),
            )
        })
        .collect();
    let seen_batches = Arc::new(Mutex::new(Vec::<u64>::new()));
    let indexed_paths = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_batches_cb = Arc::clone(&seen_batches);
    let indexed_paths_cb = Arc::clone(&indexed_paths);
    let files_cb = files.clone();
    let _daemon = Mock::start(&socket, move |request| match request["cmd"].as_str() {
        Some("hello") => hello_v2(),
        Some("status") => ndjson(json!({
            "ok": true,
            "protocol_version": 2,
            "backend": {"default_layout_space_id": "visual:mean"},
            "gpu": {
                "supports_gpu": true,
                "gpu_resident": true,
                "driver_vram_free_bytes": 16_000_000_000u64,
                "peak_vram_mib": 4096,
                "active_gpu_rpcs": 0,
                "active_leases": [],
            },
            "indexing": {"state": "idle", "roots": [], "requests": []},
        })),
        Some("estimate") => {
            let done = indexed_paths_cb.lock().unwrap().len();
            ndjson(json!({"pending_files": files_cb.len().saturating_sub(done)}))
        }
        Some("index_folders") => {
            let batch_size = request["batch_size"].as_u64().unwrap();
            seen_batches_cb.lock().unwrap().push(batch_size);
            if batch_size > 2 {
                return remote_error(
                    "internal_error",
                    "CUDA out of memory. Tried to allocate 1.2 GiB",
                );
            }
            let mut done = indexed_paths_cb.lock().unwrap();
            for path in &files_cb {
                let s = path.to_string_lossy().into_owned();
                if !done.contains(&s) {
                    done.push(s);
                }
            }
            ndjson(json!({"state": "idle", "indexed": files_cb.len(), "remaining": 0}))
        }
        Some("vectors") => {
            let done = indexed_paths_cb.lock().unwrap();
            indexed(
                done.iter()
                    .map(|p| {
                        (
                            p.clone(),
                            "image",
                            "visual",
                            None,
                            Some([1.0, 0.0, 0.0, 0.0]),
                        )
                    })
                    .collect(),
            )
        }
        cmd => panic!("unexpected media-index command {cmd:?}"),
    });

    let mut session = Session::start();
    session.configure(&socket, json!({"device": "auto", "roots": root}));
    let batch: Vec<_> = files
        .iter()
        .enumerate()
        .map(|(i, p)| {
            item(
                i as u64 + 1,
                p,
                true,
                RepresentationRole::Primary,
                "image/png",
            )
        })
        .collect();
    session.send_request(
        3,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 3,
            "session": 1,
            "items": batch,
            "control_values": {},
            "lend_gpu": true,
            "lend_gpu_epoch": 1,
        }),
    );
    let reply: EnrichBatchResult = session.result(3);
    assert!(
        reply
            .results
            .iter()
            .all(|out| out.state == Some(EnricherItemState::Done)),
        "items should settle after adaptive OOM backoff: {:?}",
        reply.results
    );
    assert_eq!(*seen_batches.lock().unwrap(), vec![8, 4, 2]);
    let sections_text = serde_json::to_string(&reply.sections).unwrap();
    assert!(
        !sections_text.contains("Indexing failed"),
        "recoverable OOM must not leave root in failed state: {sections_text}"
    );
    session.finish();
}

#[test]
fn large_lent_gpu_root_runs_continuous_wait_false_streams_incremental_vectors_and_pauses_on_unlend()
{
    use std::sync::Mutex;

    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("continuous.sock");
    let root = folder.path().join("media");
    fs::create_dir(&root).unwrap();
    let files: Vec<_> = (0..36)
        .map(|i| {
            file(
                &root,
                &format!("img_{i:02}.png"),
                format!("payload-{i}").as_bytes(),
            )
        })
        .collect();
    let canonical_root = fs::canonicalize(&root)
        .unwrap()
        .to_string_lossy()
        .into_owned();

    #[derive(Default)]
    struct MockState {
        job_state: String,
        indexed: usize,
        generation: u64,
        vram_free: u64,
        seen_since: Vec<Option<f64>>,
        pause_calls: usize,
        resume_wait_false: usize,
        start_wait_false: usize,
        start_had_steps: bool,
    }
    let state = Arc::new(Mutex::new(MockState {
        job_state: "idle".into(),
        indexed: 0,
        generation: 1,
        vram_free: 0,
        ..Default::default()
    }));
    let state_cb = Arc::clone(&state);
    let files_cb = files.clone();
    let root_cb = canonical_root.clone();

    let _daemon = Mock::start(&socket, move |request| match request["cmd"].as_str() {
        Some("hello") => hello_v2(),
        Some("status") => {
            let mut st = state_cb.lock().unwrap();
            if st.job_state == "running" && st.indexed < files_cb.len() {
                st.indexed = (st.indexed + 18).min(files_cb.len());
                if st.indexed == files_cb.len() {
                    st.job_state = "done".into();
                }
            }
            let req_entry = if st.job_state == "idle" {
                json!([])
            } else {
                json!([{
                    "request": 1,
                    "roots": [&root_cb],
                    "state": st.job_state,
                    "scanning": false,
                    "total_files": files_cb.len(),
                    "done_files": st.indexed,
                    "total_bytes": (files_cb.len() * 1_000_000) as u64,
                    "done_bytes": (st.indexed * 1_000_000) as u64,
                    "eta_seconds": if st.job_state == "running" { json!(84.0) } else { json!(null) },
                    "by_kind": {
                        "image": {
                            "total_files": files_cb.len(),
                            "done_files": st.indexed,
                            "total_bytes": (files_cb.len() * 1_000_000) as u64,
                            "done_bytes": (st.indexed * 1_000_000) as u64,
                            "bytes_per_sec": 120_000_000.0
                        }
                    }
                }])
            };
            ndjson(json!({
                "backend": {"default_layout_space_id": "visual:mean"},
                "gpu": {
                    "supports_gpu": true,
                    "gpu_resident": false,
                    "driver_vram_free_bytes": st.vram_free,
                    "peak_vram_mib": 4096,
                    "active_gpu_rpcs": 0,
                    "active_leases": [],
                },
                "indexing": {
                    "state": if st.job_state == "done" { "idle" } else { st.job_state.as_str() },
                    "roots": [&root_cb],
                    "requests": req_entry,
                },
            }))
        }
        Some("estimate") => ndjson(json!({
            "pending_files": files_cb.len(),
            "total_files": files_cb.len(),
            "counts": {"image": files_cb.len()},
            "total_bytes_by_kind": {"image": (files_cb.len() * 1_000_000) as u64},
            "pending_counts": {"image": files_cb.len()},
            "pending_bytes_by_kind": {"image": (files_cb.len() * 1_000_000) as u64},
            "estimated_seconds": 120.0
        })),
        Some("index_folders") => {
            let mut st = state_cb.lock().unwrap();
            if request.get("wait") == Some(&json!(false)) {
                st.start_wait_false += 1;
            }
            if request.get("steps").is_some() {
                st.start_had_steps = true;
            }
            st.job_state = "running".into();
            ndjson(json!({"state": "running", "roots": [&root_cb], "request": 1}))
        }
        Some("pause") => {
            let mut st = state_cb.lock().unwrap();
            st.pause_calls += 1;
            st.job_state = "paused".into();
            ndjson(json!({"state": "paused"}))
        }
        Some("resume") => {
            let mut st = state_cb.lock().unwrap();
            if request.get("wait") == Some(&json!(false)) {
                st.resume_wait_false += 1;
            }
            st.job_state = "running".into();
            ndjson(json!({"state": "running"}))
        }
        Some("vectors") => {
            let mut st = state_cb.lock().unwrap();
            let since = request.get("since").and_then(Value::as_f64);
            st.seen_since.push(since);
            let start_idx = match since {
                Some(cursor) => cursor as usize,
                None => 0,
            };
            let rows: Vec<_> = files_cb[start_idx..st.indexed]
                .iter()
                .map(|p| {
                    (
                        p.to_string_lossy().into_owned(),
                        "image",
                        "visual",
                        None,
                        Some([1.0, 0.0, 0.0, 0.0]),
                    )
                })
                .collect();
            let mut resp = indexed(rows);
            resp.0["cursor"] = json!(st.indexed as f64);
            resp.0["generation"] = json!(st.generation);
            resp
        }
        cmd => panic!("unexpected media-index command {cmd:?}"),
    });

    let mut session = Session::start();
    session.configure(&socket, json!({"device": "auto", "roots": root}));
    let all_items: Vec<_> = files
        .iter()
        .enumerate()
        .map(|(i, p)| {
            item(
                i as u64 + 1,
                p,
                true,
                RepresentationRole::Primary,
                "image/png",
            )
        })
        .collect();

    // First enrich with lend_gpu=true starts continuous wait=false indexing,
    // requests persistent GPU yield (256 MiB), and streams the first 18 vectors
    // along with ETA + per-category details.
    session.send_request(
        3,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 3,
            "session": 1,
            "items": all_items,
            "control_values": {},
            "lend_gpu": true,
            "lend_gpu_epoch": 1,
        }),
    );
    let borrow = session.activity();
    assert!(borrow.busy_local_gpu && borrow.local_gpu_shared);
    assert_eq!(borrow.evict_to_mib, Some(256));
    state.lock().unwrap().vram_free = 16_000_000_000;
    session.notify(
        "host.yield_ack",
        json!({"seq": borrow.yield_request.unwrap()}),
    );
    let live_notice = session.activity();
    assert_eq!(live_notice.yield_request, borrow.yield_request);
    assert_eq!(live_notice.evict_to_mib, Some(256));
    assert_eq!(live_notice.eta_seconds, Some(84));
    assert_eq!(live_notice.details.len(), 1);
    assert_eq!(live_notice.details[0].label, "Images");
    assert_eq!(live_notice.details[0].done_count, 18);
    assert_eq!(live_notice.details[0].total_count, 36);
    assert_eq!(live_notice.details[0].bytes_per_sec, Some(120_000_000));

    let reply1: EnrichBatchResult = session.result(3);
    let done1 = reply1
        .results
        .iter()
        .filter(|out| out.state == Some(EnricherItemState::Done))
        .count();
    assert_eq!(done1, 18);

    // Turning lend_gpu off must pause the daemon's background job and release the borrow.
    session.send_request(
        4,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 4,
            "session": 1,
            "items": &all_items[18..],
            "control_values": {},
            "lend_gpu": false,
            "lend_gpu_epoch": 1,
        }),
    );
    let release = session.activity();
    assert!(!release.busy_local_gpu);
    let _reply2: EnrichBatchResult = session.result(4);
    assert_eq!(state.lock().unwrap().pause_calls, 1);
    let paused_notice = session.activity();
    assert!(!paused_notice.busy_local_gpu);
    assert_eq!(paused_notice.eta_seconds, None);
    assert_eq!(paused_notice.details.len(), 1);
    assert_eq!(paused_notice.details[0].done_count, 18);

    // Re-enabling lend_gpu resumes our paused job via `resume(wait=false)` and
    // finishes the remaining 18 items using incremental `vectors(since=18.0)`.
    session.send_request(
        5,
        ENRICH_BATCH,
        json!({
            "enricher_id": "embeddings",
            "request_id": 5,
            "session": 1,
            "items": &all_items[18..],
            "control_values": {},
            "lend_gpu": true,
            "lend_gpu_epoch": 2,
        }),
    );
    let borrow2 = session.activity();
    assert!(borrow2.busy_local_gpu && borrow2.local_gpu_shared);
    session.notify(
        "host.yield_ack",
        json!({"seq": borrow2.yield_request.unwrap()}),
    );
    let reply3: EnrichBatchResult = session.result(5);
    assert!(reply3
        .results
        .iter()
        .all(|out| out.state == Some(EnricherItemState::Done)));

    let st = state.lock().unwrap();
    assert_eq!(st.start_wait_false, 1);
    assert!(!st.start_had_steps);
    assert_eq!(st.resume_wait_false, 1);
    assert!(
        st.seen_since.contains(&Some(18.0)),
        "expected incremental vectors(since=18.0), got {:?}",
        st.seen_since
    );
    drop(st);
    session.finish();
}

#[test]
fn first_keypress_configuration_probes_the_default_daemon() {
    // Isolate socket discovery from the other tests running in this process.
    const CHILD: &str = "EMBEDDINGS_TEST_DEFAULT_SOCKET";
    if std::env::var_os(CHILD).is_none() {
        let folder = tempfile::tempdir().unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "first_keypress_configuration_probes_the_default_daemon",
            ])
            .env(CHILD, "1")
            .env("MEDIA_INDEX_SOCKET", folder.path().join("media.sock"))
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let socket = PathBuf::from(std::env::var_os("MEDIA_INDEX_SOCKET").unwrap());
    let (tx, rx) = mpsc::channel();
    let _daemon = Mock::start(&socket, move |request| {
        assert_eq!(request["cmd"], "hello");
        tx.send(()).unwrap();
        hello_v2()
    });
    let mut session = Session::start();
    session.send_request(
        2,
        PLUGIN_CONFIGURE,
        json!({
            "config_rev": 1, "settings": {"axis_apply_mode": "keypress"}
        }),
    );
    session.result::<Value>(2);
    rx.recv_timeout(WAIT).expect("startup probe");
    session.finish();
}

#[test]
fn semantic_target_roundtrip_replays_after_worker_loss_without_a_live_frame() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let disabled = Arc::new(AtomicBool::new(false));
    let no_text = disabled.clone();
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "embed_paths" => ephemeral(&request),
            "embed_text" if no_text.load(Ordering::SeqCst) => unsupported(),
            "embed_text" => text(&request),
            "vectors" => indexed(vec![]),
            "search" | "search_paths" | "score_texts_paths" => unsupported(),
            cmd => panic!("unexpected command {cmd}"),
        }
    });
    let start = || {
        let mut worker = Session::with_data(folder.path());
        worker.configure(&socket, json!({}));
        worker
    };
    let mut worker = start();
    let items: Vec<_> = (0..4)
        .map(|i| {
            item(
                i + 1,
                &file(folder.path(), &format!("seed{i}.png"), &[b'a' + i as u8]),
                false,
                RepresentationRole::Primary,
                if i == 3 { "video/mp4" } else { "image/png" },
            )
        })
        .collect();
    worker.enrich(3, &items, json!({}));
    let layout = worker.project(
        4,
        &[1, 2, 3, 4],
        json!({"sampler":"pca","even_grid":true}),
        false,
    );
    assert_eq!(layout.points.len(), 4);
    assert!(layout
        .points
        .iter()
        .all(|p| p.semantic_target_eligible == (p.item_id != 4)));
    let owner = spatial_plugin_embeddings::TargetOwner::new(folder.path(), "modal").unwrap();
    let mut open = TargetOpenParams {
        target_id: "modal".into(),
        frame_id: layout.frame_id,
        item_id: 1,
        ..Default::default()
    };
    worker.send_request(5, TARGET_OPEN, json!(open));
    let info: TargetSessionInfo = worker.result(5);
    assert!(info.mean_neighbor_angle > 0.);
    let mut axes = info.axes;
    axes.x_pos = "east".into();
    worker.send_request(
        6,
        TARGET_UPDATE_AXES,
        json!(TargetUpdateAxes {
            target_id: "modal".into(),
            frame_revision: 1,
            axes,
            ..Default::default()
        }),
    );
    let mut next_poll = 100;
    let pending = worker.result(6);
    let updated = worker.poll_fit(&pending, &mut next_poll).unwrap();
    assert_eq!(updated.frame_revision, 2);
    worker.send_request(
        7,
        TARGET_SET,
        json!(TargetSet {
            target_id: "modal".into(),
            revision: 1,
            directions: vec![TargetDirectionSpec {
                id: 1,
                frame_revision: 2,
                direction_xyz: [1., 1., 0.],
                weight: 1.
            }],
            force: 0.5,
            ..Default::default()
        }),
    );
    let summary: TargetStateSummary = worker.result(7);
    open.leased.push(summary.recipe);
    let inputs: Vec<_> = (0..9)
        .map(|i| {
            let bytes = format!("a{i}");
            ScoreCandidateInput {
                digest: hex::encode(Sha256::digest(&bytes)),
                staged_path: file(
                    folder.path(),
                    &format!("candidate{i}.png"),
                    bytes.as_bytes(),
                )
                .display()
                .to_string(),
            }
        })
        .collect();
    let req = TargetScore {
        target_id: "modal".into(),
        target_revision: 1,
        candidates: inputs,
    };
    let before = daemon.calls("embed_paths").len();
    worker.send_request(8, TARGET_SCORE, json!(req));
    let scores: Vec<CandidateScore> = worker.result(8);
    assert_eq!(scores.len(), 9);
    assert!(scores
        .iter()
        .all(|s| s.near_duplicate_cosine == Some(1.) && s.match_floor.is_none()));
    worker.send_request(9, TARGET_SCORE, json!(req));
    assert_eq!(worker.result::<Vec<CandidateScore>>(9), scores);
    let calls = daemon.calls("embed_paths");
    assert_eq!(calls.len(), before + 2);
    assert!(calls[before..]
        .iter()
        .all(|call| call.body["persist"] == false
            && call.body["paths"].as_array().unwrap().len() <= 8));
    worker.send_request(
        10,
        TARGET_UPDATE_AXES,
        json!(TargetUpdateAxes {
            target_id: "modal".into(),
            frame_revision: 2,
            axes: TargetAxes {
                y_pos: "north".into(),
                ..updated.axes
            },
            ..Default::default()
        }),
    );
    let pending = worker.result(10);
    let edited = worker.poll_fit(&pending, &mut next_poll).unwrap();
    assert_eq!(edited.frame_revision, 3);
    worker.send_request(
        11,
        TARGET_SET,
        json!(TargetSet {
            target_id: "modal".into(),
            revision: 2,
            force: 2.,
            leased_revisions: vec![1],
            directions: vec![TargetDirectionSpec {
                id: 1,
                frame_revision: 3,
                direction_xyz: [0., 1., 0.],
                weight: 1.
            }],
            ..Default::default()
        }),
    );
    open.replay = Some(worker.result::<TargetStateSummary>(11).recipe);
    let current = TargetScore {
        target_revision: 2,
        ..req.clone()
    };
    worker.send_request(12, TARGET_SCORE, json!(current));
    let current_scores: Vec<CandidateScore> = worker.result(12);
    worker.finish();
    let before_text = daemon.calls("embed_text").len();
    disabled.store(true, Ordering::SeqCst);
    let mut restored = start();
    restored.send_request(3, TARGET_OPEN, json!(open));
    let info: TargetSessionInfo = restored.result(3);
    assert_eq!((info.frame_revision, info.target_revision), (3, 2));
    restored.send_request(4, TARGET_SCORE, json!(req));
    assert_eq!(restored.result::<Vec<CandidateScore>>(4), scores);
    restored.send_request(5, TARGET_SCORE, json!(current));
    assert_eq!(restored.result::<Vec<CandidateScore>>(5), current_scores);
    restored.send_request(
        6,
        TARGET_CLOSE,
        json!(TargetClose {
            session_id: String::new(),
            target_id: "modal".into()
        }),
    );
    restored.result::<()>(6);
    assert_eq!(before_text, daemon.calls("embed_text").len());
    drop(owner);
    assert_eq!(folder.path().join("targets").read_dir().unwrap().count(), 0);
    restored.finish();
}
