//! Camera-driven paging of a session whose catalog exceeds its page limit.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use spatial_api::{
    CatalogStreamEvent, ControlValue, ControlValues, ProjectionPoint, ProjectionRequest,
    SpatialApiClient, ViewportRequest, CAPABILITY_PANEL_V2, CAPABILITY_SESSION_VIEWPORT,
};
use spatial_host::core_builtin::COLUMNS;
use spatial_host::server::Host;
use tiny_http::Server;

const TOKEN: &str = "fixture-host-token";
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x02\x00\x00\x00\x03\x08\x02\x00\x00\x00\x00\x00\x00\x00";
/// Longer than the session's publication interval while nothing is ingesting.
const SETTLE: Duration = Duration::from_millis(1500);
const WAIT: Duration = Duration::from_secs(10);

struct Harness {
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
                if let Ok(Some(request)) = listening.recv_timeout(Duration::from_millis(100)) {
                    let host = host.clone();
                    thread::spawn(move || {
                        let _ = host.handle(request, address);
                    });
                }
            }
        });
        Self {
            api: SpatialApiClient::new(format!("http://{address}")).with_token(TOKEN),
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

/// Writes `count` images whose names sort in grid order.
fn media(root: &Path, count: usize) -> PathBuf {
    let folder = root.join("media");
    fs::create_dir_all(&folder).unwrap();
    for index in 0..count {
        fs::write(folder.join(name(index)), PNG).unwrap();
    }
    folder
}

fn name(index: usize) -> String {
    format!("{index:03}.png")
}

fn request(folder: &Path, limit: usize) -> ProjectionRequest {
    ProjectionRequest::new(limit)
        .with_client_capabilities(vec![CAPABILITY_PANEL_V2.into()])
        .with_roots(vec![folder.to_string_lossy().into_owned()])
}

/// The core grid's default position for the item at `index`.
fn grid(index: usize) -> [f32; 3] {
    [(index % 12) as f32 * 1.2, (index / 12) as f32 * 1.2, 0.0]
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.into_iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}

/// The `count` names nearest to `camera`, as an unpaged ranking would pick them.
fn nearest(
    positions: impl Fn(usize) -> [f32; 3],
    total: usize,
    camera: [f32; 3],
    count: usize,
) -> BTreeSet<String> {
    let mut ranked: Vec<_> = (0..total)
        .map(|index| (distance(positions(index), camera), index))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(count)
        .map(|(_, index)| name(index))
        .collect()
}

/// The client's view of one session stream.
struct View {
    events: Receiver<CatalogStreamEvent>,
    session: String,
    epoch: u64,
    coord_revision: u64,
    snapshots: usize,
    total: usize,
    points: BTreeMap<String, ProjectionPoint>,
    /// Every distinct key set the page held, in order.
    pages: Vec<BTreeSet<String>>,
}

impl View {
    fn open(api: &SpatialApiClient, request: ProjectionRequest) -> Self {
        let (tx, events) = mpsc::channel();
        let api = api.clone();
        thread::spawn(move || {
            let _ = api.stream_catalog(&request, |event| tx.send(event).is_ok());
        });
        Self {
            events,
            session: String::new(),
            epoch: 0,
            coord_revision: 0,
            snapshots: 0,
            total: 0,
            points: BTreeMap::new(),
            pages: Vec::new(),
        }
    }

    fn apply(&mut self, event: CatalogStreamEvent) {
        match event {
            CatalogStreamEvent::Snapshot {
                session_id,
                stream_epoch,
                coord_revision,
                projection,
                ..
            } => {
                self.session = session_id.expect("session snapshot");
                self.epoch = stream_epoch;
                self.coord_revision = coord_revision;
                self.snapshots += 1;
                self.total = projection.total;
                self.points = projection
                    .points
                    .into_iter()
                    .map(|point| (point.point_key.clone().unwrap(), point))
                    .collect();
            }
            CatalogStreamEvent::Delta {
                coord_revision,
                upserts,
                removals,
                total,
                ..
            } => {
                assert_eq!(coord_revision, self.coord_revision, "delta crossed a frame");
                for key in removals {
                    self.points.remove(&key);
                }
                for point in upserts {
                    self.points.insert(point.point_key.clone().unwrap(), point);
                }
                self.total = total.unwrap_or(self.total);
            }
            _ => return,
        }
        let page = self.names();
        if self.pages.last() != Some(&page) {
            self.pages.push(page);
        }
    }

    fn names(&self) -> BTreeSet<String> {
        self.points
            .values()
            .filter_map(|point| {
                Some(
                    Path::new(&point.path)
                        .file_name()?
                        .to_string_lossy()
                        .into_owned(),
                )
            })
            .collect()
    }

    /// Applies events until `done` holds, failing after `WAIT`.
    fn until(&mut self, what: &str, done: impl Fn(&Self) -> bool) {
        let deadline = Instant::now() + WAIT;
        while !done(self) {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.events.recv_timeout(left) {
                Ok(event) => self.apply(event),
                Err(_) => panic!("timed out waiting for {what}: page {:?}", self.names()),
            }
        }
    }

    /// Applies every event published within `duration`.
    fn drain(&mut self, duration: Duration) {
        let deadline = Instant::now() + duration;
        while let Ok(event) = self
            .events
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            self.apply(event);
        }
    }

    fn report(&self, position: [f32; 3]) -> ViewportRequest {
        ViewportRequest {
            session_id: self.session.clone(),
            stream_epoch: self.epoch,
            coord_revision: self.coord_revision,
            position_cube: position,
            forward: [0.0, 0.0, -1.0],
            speed: 0.0,
            active: true,
            request_around_camera: false,
            nearest_point_key: None,
            yield_ack_seq: 0,
            rejection_ack: 0,
            yielded: false,
            effective_budget_bytes: 0,
            decode_backlog: 0,
            lend_gpu: false,
            ..Default::default()
        }
    }

    fn key_of(&self, file: &str) -> String {
        self.points
            .iter()
            .find(|(_, point)| point.path.ends_with(file))
            .map(|(key, _)| key.clone())
            .unwrap()
    }
}

/// Opens a grid session over `count` images and waits for its first page.
fn grid_session(api: &SpatialApiClient, folder: &Path, count: usize, limit: usize) -> View {
    let mut view = View::open(api, request(folder, limit));
    view.until("the first page", |view| {
        view.total == count && view.points.len() == limit
    });
    view
}

#[test]
fn health_advertises_session_viewport() {
    let scratch = tempfile::tempdir().unwrap();
    let harness = Harness::new(scratch.path(), None);
    let health = harness.api.health().unwrap();
    assert!(health
        .capabilities
        .iter()
        .any(|name| name == CAPABILITY_SESSION_VIEWPORT));
}

#[test]
fn moving_the_camera_pages_nearby_items_in_by_delta() {
    let scratch = tempfile::tempdir().unwrap();
    let folder = media(scratch.path(), 24);
    let harness = Harness::new(&scratch.path().join("state"), None);
    let mut view = grid_session(&harness.api, &folder, 24, 6);
    assert_eq!(view.names(), (0..6).map(name).collect());
    let (snapshots, revision) = (view.snapshots, view.coord_revision);

    let camera = grid(23);
    let expected = nearest(grid, 24, camera, 6);
    assert!(expected.is_disjoint(&view.names()));
    harness.api.viewport(&view.report(camera)).unwrap();
    view.until("the page around the camera", |view| {
        view.names() == expected
    });
    view.drain(SETTLE);

    assert_eq!(view.names(), expected);
    assert_eq!(
        view.snapshots, snapshots,
        "paging must not reset the stream"
    );
    assert_eq!(view.coord_revision, revision);
    assert_eq!(view.total, 24);
}

#[test]
fn jitter_at_the_page_boundary_adds_and_removes_nothing() {
    let scratch = tempfile::tempdir().unwrap();
    let folder = media(scratch.path(), 24);
    let harness = Harness::new(&scratch.path().join("state"), None);
    let mut view = grid_session(&harness.api, &folder, 24, 5);
    let snapshots = view.snapshots;

    // Between columns 10 and 11, items 9 and 21 trade the fifth slot as the
    // camera crosses the middle of the first two rows.
    let above = [12.6, 0.7, 0.0];
    let below = [12.55, 0.5, 0.0];
    let settled = nearest(grid, 24, above, 5);
    assert_ne!(
        settled,
        nearest(grid, 24, below, 5),
        "the boundary is contested"
    );
    harness.api.viewport(&view.report(above)).unwrap();
    view.until("the page around the camera", |view| view.names() == settled);
    view.drain(SETTLE);
    let pages = view.pages.len();

    for camera in [below, above, below, [12.65, 0.55, 0.0], below, above, below] {
        let mut report = view.report(camera);
        report.speed = 0.4;
        harness.api.viewport(&report).unwrap();
        view.drain(Duration::from_millis(300));
    }
    view.drain(SETTLE);

    assert_eq!(
        view.pages.len(),
        pages,
        "pages: {:?}",
        &view.pages[pages - 1..]
    );
    assert_eq!(view.names(), settled);
    assert_eq!(view.snapshots, snapshots);
}

#[test]
fn stale_frames_do_not_page() {
    let scratch = tempfile::tempdir().unwrap();
    let folder = media(scratch.path(), 24);
    let harness = Harness::new(&scratch.path().join("state"), None);
    let mut view = grid_session(&harness.api, &folder, 24, 6);
    let first = view.names();
    let camera = grid(23);

    let mut stale_frame = view.report(camera);
    stale_frame.coord_revision += 1;
    harness.api.viewport(&stale_frame).unwrap();
    let mut stale_epoch = view.report(camera);
    stale_epoch.stream_epoch += 1;
    assert!(harness.api.viewport(&stale_epoch).is_err());
    view.drain(SETTLE);
    assert_eq!(view.names(), first);

    harness.api.viewport(&view.report(camera)).unwrap();
    let expected = nearest(grid, 24, camera, 6);
    view.until("the page around the camera", |view| {
        view.names() == expected
    });
}

#[test]
fn a_new_coordinate_revision_waits_for_a_camera_report_in_that_revision() {
    let scratch = tempfile::tempdir().unwrap();
    let folder = media(scratch.path(), 24);
    let harness = Harness::new(&scratch.path().join("state"), None);
    let request = request(&folder, 6);
    let mut view = grid_session(&harness.api, &folder, 24, 6);
    let first_six: BTreeSet<_> = (0..6).map(name).collect();
    let camera = grid(23);
    harness.api.viewport(&view.report(camera)).unwrap();
    let paged = nearest(grid, 24, camera, 6);
    view.until("the page around the camera", |view| view.names() == paged);

    // Six columns and back to twelve: the last frame matches the first one,
    // but it is a new revision and must not reuse the first one's camera.
    for (seq, columns) in [(1, 6.0), (2, 12.0)] {
        let revision = view.coord_revision;
        let submit = request
            .clone()
            .with_session(view.session.clone(), view.epoch)
            .with_submit_seq(seq)
            .with_controls(
                ControlValues::from([(COLUMNS.into(), ControlValue::Number(columns))]),
                Some(COLUMNS.into()),
            );
        assert_eq!(
            harness.api.session_projection_reply(&submit).unwrap(),
            spatial_api::SessionSubmitReply::Accepted
        );
        view.until("the next coordinate revision", |view| {
            view.coord_revision > revision && view.points.len() == 6
        });
        view.drain(SETTLE);
        assert_eq!(view.names(), first_six, "{columns} columns");
    }

    harness.api.viewport(&view.report(camera)).unwrap();
    view.until("the page around the camera", |view| view.names() == paged);
}

#[test]
fn the_nearest_reported_point_stays_on_the_page() {
    let scratch = tempfile::tempdir().unwrap();
    let folder = media(scratch.path(), 24);
    let harness = Harness::new(&scratch.path().join("state"), None);
    let mut view = grid_session(&harness.api, &folder, 24, 6);
    let snapshots = view.snapshots;

    let camera = grid(23);
    let mut report = view.report(camera);
    report.nearest_point_key = Some(view.key_of(&name(0)));
    harness.api.viewport(&report).unwrap();
    let mut expected = nearest(grid, 24, camera, 5);
    expected.insert(name(0));
    view.until("the pinned page", |view| view.names() == expected);
    view.drain(SETTLE);
    assert_eq!(view.names(), expected);
    assert_eq!(view.snapshots, snapshots);
}

#[cfg(unix)]
mod live_plugin {
    use super::*;
    use std::io::Write;
    use std::os::fd::FromRawFd;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;

    use serde_json::{json, Value};
    use spatial_host::composer::LAYOUT;
    use spatial_plugin_protocol::content::methods::*;
    use spatial_plugin_protocol::{
        read_frame, write_json_rpc, CanonicalPluginId, EnrichBatchParams, FrameKind,
        LayoutProjectParams, MemoryBudget, RpcError, RpcMessage, RpcRequest, RpcResponse,
    };

    fn plugin(root: &Path, name: &str, roles: &str) {
        let path = root.join(name);
        fs::create_dir_all(&path).unwrap();
        fs::write(
            path.join("spatial-plugin.toml"),
            format!(
                "schema_version = 1\nid = \"{name}\"\nversion = \"1.0.0\"\nhost_api = \"^1\"\n\
                 runtime = \"rust\"\nentry = \"worker\"\n{roles}"
            ),
        )
        .unwrap();
        let binary = std::env::current_exe().unwrap();
        let escaped = binary.to_str().unwrap().replace('\'', "'\"'\"'");
        let worker = path.join("worker");
        fs::write(
            &worker,
            format!(
                "#!/bin/sh\nexec '{escaped}' --exact live_plugin::plugin_process --nocapture\n"
            ),
        )
        .unwrap();
        fs::set_permissions(worker, fs::Permissions::from_mode(0o700)).unwrap();
    }

    fn data_dir(state: &Path, name: &str) -> PathBuf {
        state
            .join("plugins")
            .join(CanonicalPluginId::builtin(name).unwrap().short_hash())
    }

    fn reply(socket: &mut UnixStream, request: &RpcRequest, value: Value) {
        write_json_rpc(
            socket,
            &RpcMessage::Response(RpcResponse::ok(request.id.clone(), value)),
        )
        .unwrap();
    }

    fn file_name(key: &str) -> &str {
        key.rsplit('/').next().unwrap()
    }

    /// A worker that lays items on a line and records enrichment batches.
    #[test]
    fn plugin_process() {
        let Ok(raw) = std::env::var("SPATIAL_HOST_FD") else {
            return;
        };
        let mut socket = unsafe { UnixStream::from_raw_fd(raw.parse().unwrap()) };
        let data = PathBuf::from(std::env::var_os("SPATIAL_DATA_DIR").unwrap());
        // A "marked" layout leads its first slice with a query marker and
        // counts it in `offset`, as search layouts do.
        let alias = std::env::var("SPATIAL_PLUGIN_ALIAS").unwrap();
        let marked = alias == "marked";
        // A "bulky" layout answers like an SDK plugin whose reply would
        // exceed the frame limit when asked for more than 16 points.
        let bulky = alias == "bulky";
        let budget = MemoryBudget::default_plugin();
        while let Ok(Some(frame)) = read_frame(&mut socket, Some(&budget)) {
            if frame.kind == FrameKind::BinaryAttachment {
                continue;
            }
            let Ok(RpcMessage::Request(request)) = frame.decode_json_rpc() else {
                continue;
            };
            match request.method.as_str() {
                PLUGIN_HELLO => reply(
                    &mut socket,
                    &request,
                    json!({"protocol_version":1,"plugin_version":"1.0.0"}),
                ),
                PLUGIN_HEALTH => reply(&mut socket, &request, json!({"ok":true})),
                LAYOUT_PROJECT => {
                    let params: LayoutProjectParams =
                        serde_json::from_value(request.params.clone()).unwrap();
                    fs::write(data.join("limit"), params.limit.to_string()).unwrap();
                    let mut limits = fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(data.join("limits"))
                        .unwrap();
                    writeln!(limits, "{}", params.limit).unwrap();
                    if data.join("reject_all").exists() || (bulky && params.limit > 16) {
                        write_json_rpc(
                            &mut socket,
                            &RpcMessage::Response(RpcResponse::err(
                                request.id.clone(),
                                RpcError::new(
                                    RpcError::FRAME_TOO_LARGE,
                                    "plugin frame exceeds maximum payload size",
                                ),
                            )),
                        )
                        .unwrap();
                        continue;
                    }
                    let marker = usize::from(marked && params.offset == 0 && params.limit > 0);
                    let points: Vec<_> = params
                        .item_ids
                        .iter()
                        .enumerate()
                        .skip(params.offset.saturating_sub(usize::from(marked)))
                        .take(params.limit - marker)
                        .map(|(index, id)| json!({"item_id":id,"position":[index as f32,0.0,0.0]}))
                        .collect();
                    let synthetic: Vec<_> = (marker == 1)
                        .then(|| {
                            json!({
                                "image_id": 0, "point_key": "__query", "path": "",
                                "position": [-5.0, 0.0, 0.0], "media_type": "image",
                                "coordinate_labels": [null, null, null],
                            })
                        })
                        .into_iter()
                        .collect();
                    reply(
                        &mut socket,
                        &request,
                        json!({"frame_id":"line","points":points,"synthetic_points":synthetic}),
                    );
                }
                ENRICH_BATCH => {
                    let params: EnrichBatchParams =
                        serde_json::from_value(request.params.clone()).unwrap();
                    let first = !data.join("batches").exists();
                    let names: Vec<_> = params
                        .items
                        .iter()
                        .map(|item| file_name(item.item_key.as_str()))
                        .collect();
                    let mut log = fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(data.join("batches"))
                        .unwrap();
                    writeln!(log, "{}", names.join(" ")).unwrap();
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while first && !data.join("release").exists() && Instant::now() < deadline {
                        thread::sleep(Duration::from_millis(10));
                    }
                    let results: Vec<_> = params
                        .items
                        .iter()
                        .map(|item| {
                            json!({"item_id":item.item_id,"request_id":params.request_id,
                                   "gen":item.gen,"scores":{"near":1.0}})
                        })
                        .collect();
                    reply(&mut socket, &request, json!({"results":results}));
                }
                _ => reply(&mut socket, &request, Value::Null),
            }
        }
    }

    #[test]
    fn a_plugin_layout_pages_off_page_items_near_the_camera() {
        let scratch = tempfile::tempdir().unwrap();
        let folder = media(scratch.path(), 16);
        let plugins = scratch.path().join("plugins");
        let state = scratch.path().join("state");
        plugin(
            &plugins,
            "pager",
            "[[layouts]]\nid = \"line\"\nlabel = \"Line\"\n",
        );
        let harness = Harness::new(&state, Some(&plugins));
        let request = request(&folder, 4).with_controls(
            ControlValues::from([(LAYOUT.into(), ControlValue::Text("pager::line".into()))]),
            None,
        );
        let mut view = View::open(&harness.api, request);
        let line = |index: usize| [index as f32, 0.0, 0.0];
        view.until("the line layout", |view| {
            view.total == 16
                && view.names() == (0..4).map(name).collect()
                && view.points.values().all(|point| {
                    let index: usize = point.path[point.path.len() - 7..][..3].parse().unwrap();
                    point.position == line(index)
                })
        });
        let limit: usize = fs::read_to_string(data_dir(&state, "pager").join("limit"))
            .unwrap()
            .parse()
            .unwrap();
        assert!(limit >= 16, "a first page lays out every item, got {limit}");
        let (snapshots, revision) = (view.snapshots, view.coord_revision);

        let camera = line(15);
        let expected = nearest(line, 16, camera, 4);
        harness.api.viewport(&view.report(camera)).unwrap();
        view.until("the page around the camera", |view| {
            view.names() == expected
        });
        assert_eq!(view.snapshots, snapshots);
        assert_eq!(view.coord_revision, revision);
    }

    #[test]
    fn a_synthetic_marker_does_not_hide_the_last_placed_item() {
        let scratch = tempfile::tempdir().unwrap();
        let folder = media(scratch.path(), 12);
        let plugins = scratch.path().join("plugins");
        let state = scratch.path().join("state");
        plugin(
            &plugins,
            "marked",
            "[[layouts]]\nid = \"line\"\nlabel = \"Line\"\n",
        );
        let harness = Harness::new(&state, Some(&plugins));
        let request = request(&folder, 4).with_controls(
            ControlValues::from([(LAYOUT.into(), ControlValue::Text("marked::line".into()))]),
            None,
        );
        let mut view = View::open(&harness.api, request);
        view.until("the marked line layout", |view| {
            view.points.contains_key("__query") && view.names() == (0..3).map(name).collect()
        });

        // The marker keeps its page slot; the last item still pages in.
        let line = |index: usize| [index as f32, 0.0, 0.0];
        let camera = line(11);
        let expected = nearest(line, 12, camera, 3);
        assert!(expected.contains(&name(11)));
        harness.api.viewport(&view.report(camera)).unwrap();
        view.until("the page around the camera", |view| {
            view.names() == expected
        });
        assert!(view.points.contains_key("__query"));
    }

    #[test]
    fn an_oversized_layout_reply_shrinks_the_slices_without_losing_items() {
        let scratch = tempfile::tempdir().unwrap();
        let folder = media(scratch.path(), 40);
        let plugins = scratch.path().join("plugins");
        let state = scratch.path().join("state");
        plugin(
            &plugins,
            "bulky",
            "[[layouts]]\nid = \"line\"\nlabel = \"Line\"\n",
        );
        let harness = Harness::new(&state, Some(&plugins));
        let request = request(&folder, 4).with_controls(
            ControlValues::from([(LAYOUT.into(), ControlValue::Text("bulky::line".into()))]),
            None,
        );
        let mut view = View::open(&harness.api, request);
        let line = |index: usize| [index as f32, 0.0, 0.0];
        view.until("the bulky line layout", |view| {
            view.total == 40
                // The initial grid can have the same four names and x < 4.
                // Only the plugin projection proves its output log is ready.
                && view.points.values().all(|point| {
                    let index: usize = point.path[point.path.len() - 7..][..3].parse().unwrap();
                    point.position == line(index)
                })
                && view.names() == (0..4).map(name).collect()
        });
        let limits: Vec<usize> = fs::read_to_string(data_dir(&state, "bulky").join("limits"))
            .unwrap()
            .lines()
            .map(|line| line.parse().unwrap())
            .collect();
        // One descent to a size that fits; later slices and later reads,
        // such as one after the catalog grows, start from that size.
        let descent = [4096, 2048, 1024, 512, 256, 128, 64, 32];
        assert_eq!(limits[..descent.len()], descent);
        assert!(limits[descent.len()..].iter().all(|limit| *limit == 16));
        assert!(limits.len() >= descent.len() + 3);

        // The last slice's items were placed too.
        let camera = line(39);
        let expected = nearest(line, 40, camera, 4);
        harness.api.viewport(&view.report(camera)).unwrap();
        view.until("the page around the camera", |view| {
            view.names() == expected
        });
    }

    #[test]
    fn failed_oversized_descent_does_not_pin_slice_limit() {
        let scratch = tempfile::tempdir().unwrap();
        let folder = media(scratch.path(), 10);
        let plugins = scratch.path().join("plugins");
        let state = scratch.path().join("state");
        plugin(
            &plugins,
            "flaky_size",
            "[[layouts]]\nid = \"line\"\nlabel = \"Line\"\n",
        );
        let data = data_dir(&state, "flaky_size");
        fs::create_dir_all(&data).unwrap();
        let reject_flag = data.join("reject_all");
        fs::write(&reject_flag, b"1").unwrap();
        let harness = Harness::new(&state, Some(&plugins));
        let line_request = request(&folder, 4).with_controls(
            ControlValues::from([(LAYOUT.into(), ControlValue::Text("flaky_size::line".into()))]),
            None,
        );
        let mut view = View::open(&harness.api, line_request);
        let read_limits = || {
            fs::read_to_string(data.join("limits"))
                .unwrap_or_default()
                .lines()
                .map(|line| line.parse::<usize>().unwrap())
                .collect::<Vec<_>>()
        };
        let descent = [4096, 2048, 1024, 512, 256, 128, 64, 32, 16];
        let deadline = Instant::now() + WAIT;
        while read_limits().len() < descent.len() {
            assert!(Instant::now() < deadline, "limits: {:?}", read_limits());
            view.drain(Duration::from_millis(20));
        }
        assert_eq!(read_limits()[..descent.len()], descent[..]);

        // Switch away to let the failed pass settle, remove the fault, and
        // confirm the next layout read starts back at 4,096 rather than 16.
        let grid_req = request(&folder, 4)
            .with_session(view.session.clone(), view.epoch)
            .with_submit_seq(1)
            .with_controls(
                ControlValues::from([(LAYOUT.into(), ControlValue::Text("core.grid".into()))]),
                Some(LAYOUT.into()),
            );
        assert_eq!(
            harness.api.session_projection_reply(&grid_req).unwrap(),
            spatial_api::SessionSubmitReply::Accepted
        );
        view.until("switched back to grid", |view| view.total == 10);
        let _ = fs::remove_file(data.join("limits"));
        fs::remove_file(&reject_flag).unwrap();
        let retry_req = request(&folder, 4)
            .with_session(view.session.clone(), view.epoch)
            .with_submit_seq(2)
            .with_controls(
                ControlValues::from([(
                    LAYOUT.into(),
                    ControlValue::Text("flaky_size::line".into()),
                )]),
                Some(LAYOUT.into()),
            );
        assert_eq!(
            harness.api.session_projection_reply(&retry_req).unwrap(),
            spatial_api::SessionSubmitReply::Accepted
        );
        let deadline = Instant::now() + WAIT;
        while read_limits().is_empty() {
            assert!(Instant::now() < deadline, "no post-recovery layout call");
            view.drain(Duration::from_millis(20));
        }
        let after = read_limits();
        assert_eq!(after[0], 4096, "limits after recovery: {after:?}");
    }

    #[test]
    fn camera_requests_enrich_nearby_off_page_items_first() {
        let scratch = tempfile::tempdir().unwrap();
        let count = 600;
        let folder = media(scratch.path(), count);
        let plugins = scratch.path().join("plugins");
        let state = scratch.path().join("state");
        plugin(
            &plugins,
            "marker",
            "[[enrichers]]\nid = \"near\"\n[[enrichers.accepts]]\nmime = [\"image/*\"]\nrole = \"primary\"\n",
        );
        let harness = Harness::new(&state, Some(&plugins));
        let data = data_dir(&state, "marker");
        let mut view = grid_session(&harness.api, &folder, count, 6);
        let deadline = Instant::now() + WAIT;
        while !data.join("batches").exists() {
            assert!(Instant::now() < deadline, "no enrichment batch started");
            view.drain(Duration::from_millis(20));
        }
        // The held first batch was planned before any camera report.
        let camera = grid(count - 1);
        let mut report = view.report(camera);
        report.request_around_camera = true;
        harness.api.viewport(&report).unwrap();
        view.drain(Duration::from_millis(500));
        fs::write(data.join("release"), "").unwrap();
        let batches = || {
            fs::read_to_string(data.join("batches"))
                .unwrap()
                .lines()
                .map(|line| line.split(' ').map(str::to_owned).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let deadline = Instant::now() + WAIT;
        while batches().len() < 2 {
            assert!(Instant::now() < deadline, "no second enrichment batch");
            view.drain(Duration::from_millis(20));
        }

        let batches = batches();
        let index = |name: &str| name[..3].parse::<usize>().unwrap();
        let reach = |name: &str| distance(grid(index(name)), camera);
        let started: BTreeSet<_> = batches[0].iter().chain(&batches[1]).cloned().collect();
        let farthest_next = batches[1]
            .iter()
            .map(|name| reach(name))
            .fold(0.0, f32::max);
        let nearest_left = (0..count)
            .map(name)
            .filter(|name| !started.contains(name))
            .map(|name| reach(&name))
            .fold(f32::INFINITY, f32::min);
        assert!(
            farthest_next <= nearest_left,
            "batch {:?} skipped nearer items",
            batches[1]
        );
        assert!(batches[1].iter().any(|name| index(name) >= 6));
    }
}
