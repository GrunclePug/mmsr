//! Fitted layouts, mixed spaces, and axes between examples, against a daemon
//! that advertises them one by one.

use super::*;

const ALL: [&str; 4] = [
    "manifold_project",
    "weighted_mix",
    "exemplar_axis",
    "list_spaces",
];
const ITEMS: usize = 24;

fn unit(values: [f32; DIM]) -> [f32; DIM] {
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    values.map(|value| value / norm)
}

/// The daemon's own space, which reads text.
fn visual(index: usize) -> [f32; DIM] {
    let angle = index as f32 * 0.13;
    unit([angle.cos(), angle.sin(), 0.2 * (index % 3) as f32, 0.1])
}

/// Another stored space: two groups, for even and odd items.
fn pixels(index: usize) -> [f32; DIM] {
    let drift = 0.02 * index as f32;
    unit(if index.is_multiple_of(2) {
        [0.0, 0.0, 1.0, drift]
    } else {
        [drift, 1.0, 0.0, 0.0]
    })
}

fn fitted(index: usize) -> [f32; 3] {
    let side = if index.is_multiple_of(2) { 8.0 } else { -8.0 };
    [side, 0.5 * index as f32 - 6.0, 0.1 * index as f32]
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

/// A folder of `ITEMS` images. The last one is not stored in `pixels`.
struct Fixture {
    paths: Vec<String>,
    /// Blocks layouts while set.
    is_busy: Arc<AtomicBool>,
    /// Starts a new generation of the index, without the first file.
    dropped: Arc<AtomicBool>,
    /// Replaces the reply of one command.
    broken: Arc<Mutex<BTreeMap<&'static str, MockResponse>>>,
    socket: PathBuf,
    daemon: Mock,
    session: Session,
    next: u64,
    _folder: tempfile::TempDir,
}

impl Fixture {
    fn start(capabilities: &'static [&'static str]) -> Self {
        let mut fixture = Self::unembedded(capabilities);
        fixture.enrich(0..ITEMS);
        fixture
    }

    fn unembedded(capabilities: &'static [&'static str]) -> Self {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().join("photos");
        fs::create_dir(&root).unwrap();
        let paths: Vec<_> = (0..ITEMS)
            .map(|index| {
                let path = file(&root, &format!("{index:02}.png"), &[index as u8]);
                path.to_str().unwrap().to_owned()
            })
            .collect();
        let is_busy = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicBool::new(false));
        let broken: Arc<Mutex<BTreeMap<&str, MockResponse>>> = Arc::default();
        let socket = folder.path().join("media.sock");
        let daemon = Mock::start(&socket, {
            let paths = paths.clone();
            let is_busy = Arc::clone(&is_busy);
            let dropped = Arc::clone(&dropped);
            let broken = Arc::clone(&broken);
            move |request| {
                let command = request["cmd"].as_str().unwrap();
                if let Some(reply) = broken.lock().unwrap().get(command) {
                    return reply.clone();
                }
                if command == "vectors" {
                    return vectors(&paths, dropped.load(Ordering::Relaxed), &request);
                }
                answer(&paths, capabilities, &is_busy, command, &request)
            }
        });
        let mut session = Session::start();
        session.configure(&socket, json!({"roots": root.to_str().unwrap()}));
        Self {
            paths,
            is_busy,
            dropped,
            broken,
            socket,
            daemon,
            session,
            next: 10,
            _folder: folder,
        }
    }

    fn id(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    fn enrich(&mut self, items: std::ops::Range<usize>) {
        let items: Vec<_> = items
            .map(|index| {
                item(
                    index as u64 + 1,
                    Path::new(&self.paths[index]),
                    true,
                    RepresentationRole::Primary,
                    "image/png",
                )
            })
            .collect();
        let id = self.id();
        let output = self.session.enrich(id, &items, json!({}));
        for result in &output.results {
            assert_eq!(result.state, Some(EnricherItemState::Done));
        }
    }

    fn project(&mut self, count: usize, controls: Value, refit: bool) -> LayoutProjectResult {
        let items: Vec<_> = (1..=count as u64).collect();
        let id = self.id();
        let result = self.session.project(id, &items, controls, refit);
        assert_eq!(result.error, None);
        assert_sections(&result);
        result
    }

    /// Projects the first `count` items with other request fields.
    fn request(&mut self, count: usize, fields: Value) -> LayoutProjectResult {
        let items: Vec<_> = (1..=count as u64).collect();
        let mut request = json!({
            "layout_id": "embeddings", "item_ids": items, "control_values": {}, "offset": 0,
            "limit": 100, "catalog_id": "fixture", "catalog_complete": true
        });
        let fields = fields.as_object().unwrap().clone();
        request.as_object_mut().unwrap().extend(fields);
        let id = self.id();
        self.session.send_request(id, LAYOUT_PROJECT, request);
        self.session.result(id)
    }

    fn unproject_with_prior(
        &mut self,
        frame: &LayoutProjectResult,
        position: [f32; 3],
        nullspace_prior: Option<&str>,
    ) -> LayoutUnprojectResult {
        let id = self.id();
        let mut params = json!({
            "layout_id": "embeddings", "frame_id": frame.frame_id, "coord_revision": 1,
            "position_cube": position, "k": 4, "include_embedding": true
        });
        if let Some(prior) = nullspace_prior {
            params["nullspace_prior"] = json!(prior);
        }
        self.session.send_request(id, LAYOUT_UNPROJECT, params);
        self.session.result(id)
    }

    fn unproject(
        &mut self,
        frame: &LayoutProjectResult,
        position: [f32; 3],
    ) -> LayoutUnprojectResult {
        self.unproject_with_prior(frame, position, None)
    }
}

fn vectors(paths: &[String], is_dropped: bool, request: &Value) -> MockResponse {
    let (space, stored, values): (_, _, fn(usize) -> _) = if request["layout_space_id"] == "pixels"
    {
        ("pixels", ITEMS - 1, pixels)
    } else {
        ("visual", ITEMS, visual)
    };
    let rows = paths[..stored]
        .iter()
        .enumerate()
        .skip(usize::from(is_dropped))
        .map(|(index, path)| (path.clone(), "image", space, None, Some(values(index))))
        .collect();
    let (mut header, body) = indexed(rows);
    header["layout_space_id"] = json!(space);
    header["generation"] = json!(1 + u8::from(is_dropped));
    (header, body)
}

fn answer(
    paths: &[String],
    capabilities: &[&str],
    is_busy: &AtomicBool,
    command: &str,
    request: &Value,
) -> MockResponse {
    let index = |path: &Value| {
        paths
            .iter()
            .position(|known| path == known)
            .unwrap_or_else(|| panic!("unknown path {path}"))
    };
    let reply = |value: Value| {
        let (mut header, body) = ndjson(value);
        header["protocol_version"] = json!(2);
        (header, body)
    };
    match command {
        "hello" => {
            let (mut hello, body) = hello_v2();
            hello["capabilities"] = json!(capabilities);
            (hello, body)
        }
        "status" => ndjson(json!({"indexing": {"state": "idle"}})),
        "index_folders" => ndjson(json!({"state": "idle", "indexed": 0, "remaining": 0})),
        "embed_paths" => ephemeral(request),
        "score_texts" if request["texts"] == json!(["scored"]) => ndjson(json!({
            "layout_space_id": "visual", "dim": DIM, "scoring_mode": "cosine",
            "scores": paths.iter().map(|path| (path.clone(), [0.5])).collect::<BTreeMap<_, _>>()
        })),
        "embed_text" if request["instruction"] == "Turn" => {
            let turned = json!([[0.0, 1.0, 0.0, 0.0]]);
            reply(json!({"layout_space_id": "visual", "dim": DIM, "vectors": turned}))
        }
        "embed_text" => text(request),
        "search" | "search_paths" | "score_texts" | "score_texts_paths" => unsupported(),
        "list_spaces" => reply(json!({"spaces": [
            {"space_id": "pixels", "dim": DIM, "count": ITEMS - 1, "supports_text": false},
            {"space_id": "visual", "dim": DIM, "count": ITEMS, "supports_text": true},
        ]})),
        "project_manifold" => {
            while is_busy.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(5));
            }
            let gain = match request["method"].as_str().unwrap() {
                "tsne_3d" => 1.0,
                "umap_3d" => 0.5,
                "pacmap_3d" => 0.25,
                method => panic!("unexpected method {method}"),
            };
            let asked = request["paths"].as_array().unwrap();
            let coords: Vec<_> = asked
                .iter()
                .map(|path| fitted(index(path)).map(|value| gain * value))
                .collect();
            reply(json!({
                "method": request["method"], "space_weights": request["space_weights"],
                "paths": asked, "coords": coords, "device_used": "cpu", "scale_p98": 1.0,
                "fit_seconds": 0.1, "cache_hit": false
            }))
        }
        "exemplar_axis" => {
            while is_busy.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(5));
            }
            let dim = DIM * request["space_weights"].as_object().unwrap().len();
            let mut direction = vec![0.0; dim];
            direction[0] = 0.6;
            direction[1] = -0.8;
            reply(json!({
                "solver": "ridge", "space_weights": request["space_weights"],
                "paths": request["paths"], "scores": [], "direction": direction,
                "mean_projection": 0.25, "scale_p98": 0.5
            }))
        }
        command => panic!("unexpected media-index command {command}"),
    }
}

fn widget(result: &LayoutProjectResult, id: &str) -> Option<Value> {
    fn find(value: &Value, id: &str) -> Option<Value> {
        match value {
            Value::Array(items) => items.iter().find_map(|item| find(item, id)),
            Value::Object(object) if value["id"] == id && object.contains_key("kind") => {
                Some(value.clone())
            }
            Value::Object(object) => object.values().find_map(|item| find(item, id)),
            _ => None,
        }
    }
    find(&json!(result.sections), id)
}

fn note(result: &LayoutProjectResult, id: &str) -> Option<String> {
    Some(widget(result, id)?["value"].as_str()?.to_owned())
}

#[track_caller]
fn assert_near(actual: [f32; 3], expected: [f32; 3]) {
    for (actual_value, expected_value) in actual.iter().zip(expected) {
        assert!(
            (actual_value - expected_value).abs() < 1e-3,
            "{actual:?} != {expected:?}"
        );
    }
}

#[test]
fn fitted_layouts_are_the_default_and_are_fitted_once_per_method() {
    let mut fixture = Fixture::start(&ALL);
    let first = fixture.project(ITEMS, json!({}), false);
    assert!(first.summary.starts_with("t-SNE 3D"), "{}", first.summary);
    assert_eq!(widget(&first, "mode").unwrap()["value"], "tsne_3d");
    assert_eq!(
        note(&first, "layout_note").as_deref(),
        Some("Fitted on 24 items")
    );
    for (index, point) in first.points.iter().enumerate() {
        assert_near(point.position, fitted(index));
        assert!(!point.mutable_position);
    }
    let calls = fixture.daemon.calls("project_manifold");
    assert_eq!(calls.len(), 1);
    let request = &calls[0].body;
    assert_eq!(request["method"], "tsne_3d");
    assert_eq!(request["space_weights"], json!({"visual": 1.0}));
    assert_eq!(request["params"], json!({"perplexity": 30.0}));
    assert_eq!(request["paths"], json!(fixture.paths));
    assert_eq!(request["device"], "cpu");
    assert_eq!(request["force_refit"], false);

    // The same fit serves other views, scales, and a return from PCA.
    let scaled = fixture.project(5, json!({"mode": "tsne_3d", "scale": 2.0}), false);
    assert_near(
        scaled.points[3].position,
        fitted(3).map(|value| 2.0 * value),
    );
    assert_ne!(scaled.frame_id, first.frame_id);
    assert_eq!(fixture.daemon.calls("list_spaces").len(), 1);
    let pca = fixture.project(ITEMS, json!({"mode": "pca_3d"}), false);
    assert!(pca.summary.starts_with("PCA 3D"));
    assert_ne!(pca.points[0].position, first.points[0].position);
    assert!(widget(&pca, "pca_basis_variance").is_some());
    let again = fixture.project(ITEMS, json!({}), false);
    assert_eq!(again.frame_id, first.frame_id);
    assert_eq!(again.points, first.points);
    assert_eq!(fixture.daemon.calls("project_manifold").len(), 1);

    for (mode, label, gain, params) in [
        (
            "umap_3d",
            "UMAP 3D",
            0.5,
            json!({"n_neighbors": 40, "min_dist": 0.25}),
        ),
        ("pacmap_3d", "PaCMAP 3D", 0.25, json!({"n_neighbors": 15})),
    ] {
        let layout = fixture.project(ITEMS, json!({"mode": mode}), false);
        assert!(layout.summary.starts_with(label));
        assert_near(
            layout.points[2].position,
            fitted(2).map(|value| gain * value),
        );
        let target = fixture.unproject(&layout, layout.points[2].position);
        let embedding = target.embedding.unwrap();
        assert_eq!(embedding.projection_mode, mode);
        assert_eq!(embedding.nullspace_prior_used, NullspacePrior::LocalKnn);
        assert!(embedding.reprojection_error_cube > 0.0);
        let calls = fixture.daemon.calls("project_manifold");
        assert_eq!(calls.last().unwrap().body["params"], params);
    }
    let controls = json!({"mode": "umap_3d", "umap_neighbors": 12});
    fixture.project(ITEMS, controls.clone(), false);
    let refit = fixture.project(ITEMS, controls, true);
    let calls = fixture.daemon.calls("project_manifold");
    let recent: Vec<_> = calls[calls.len() - 2..]
        .iter()
        .map(|call| {
            (
                &call.body["params"]["n_neighbors"],
                &call.body["force_refit"],
            )
        })
        .collect();
    assert_eq!(
        recent,
        [(&json!(12), &json!(false)), (&json!(12), &json!(true))]
    );
    assert_eq!(calls.len(), 5);
    assert_near(refit.points[2].position, fitted(2).map(|value| 0.5 * value));
    fixture.session.finish();
}

#[test]
fn new_items_join_a_fitted_layout_and_growth_refits_it() {
    let mut fixture = Fixture::start(&ALL);
    let first = fixture.project(16, json!({}), false);
    let grown = fixture.project(20, json!({}), false);
    assert_eq!(fixture.daemon.calls("project_manifold").len(), 1);
    assert_eq!(grown.frame_id, first.frame_id);
    assert_eq!(&grown.points[..16], first.points.as_slice());
    // Item 18 sits past the end of the fitted arc, next to its last items.
    let placed = grown.points[17].position;
    let last = fitted(15);
    assert!((placed[1] - last[1]).abs() < 2.0, "{placed:?}");
    assert_eq!(
        fixture.project(20, json!({}), false).points,
        grown.points,
        "a placement holds still"
    );

    // An unprojected target is placed among the fitted items only, as a new
    // item would be.
    let position = grown.points[18].position;
    let result = fixture.unproject(&grown, position);
    let embedding = result.embedding.unwrap();
    let target = embedding.target_vector.unwrap();
    let mut nearest: Vec<_> = (0..16)
        .map(|index| (dot(&target, &visual(index)), fitted(index)))
        .collect();
    nearest.sort_by(|a, b| b.0.total_cmp(&a.0));
    nearest.truncate(15);
    let weights = nearest.iter().map(|(cosine, _)| (cosine / 0.05).exp());
    let total: f32 = weights.clone().sum();
    let placed: [f32; 3] = std::array::from_fn(|axis| {
        let terms = weights.clone().zip(&nearest);
        terms
            .map(|(weight, (_, at))| weight * at[axis])
            .sum::<f32>()
            / total
    });
    let error = placed
        .iter()
        .zip(position)
        .map(|(placed, asked)| (placed - asked).powi(2))
        .sum::<f32>()
        .sqrt();
    let reported = embedding.reprojection_error_cube;
    assert!((reported - error).abs() < 1e-3, "{reported} != {error}");

    let refit = fixture.project(ITEMS, json!({}), false);
    assert_eq!(fixture.daemon.calls("project_manifold").len(), 2);
    assert_ne!(refit.frame_id, first.frame_id);
    assert_near(refit.points[17].position, fitted(17));

    // Another catalog has a layout of its own.
    let other = fixture.request(5, json!({"catalog_id": "other"}));
    assert_ne!(other.frame_id, refit.frame_id);
    let calls = fixture.daemon.calls("project_manifold");
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[2].body["paths"], json!(fixture.paths[..5]));
    fixture.session.finish();
}

#[test]
fn unprojecting_a_fitted_layout_returns_its_neighborhood() {
    let mut fixture = Fixture::start(&ALL);
    let controls = json!({"scale": 1.5, "space": "pixels"});
    let frame = fixture.project(ITEMS, controls, false);
    let at = frame.points[6].position;
    let result = fixture.unproject(&frame, at);
    assert!(result.in_bounds && result.cell_occupied);
    assert_eq!(result.neighbors[0].item_id, 7);
    let embedding = result.embedding.unwrap();
    assert_eq!(embedding.projection_mode, "tsne_3d");
    assert_eq!(embedding.nullspace_prior_used, NullspacePrior::LocalKnn);
    assert!(embedding.approximate_axes);
    let target = embedding.target_vector.unwrap();
    assert!(dot(&target, &pixels(6)) > 0.99);
    // The error is how far a new item with this embedding would land.
    assert!(embedding.reprojection_error_cube > 0.0);
    assert!(embedding.reprojection_error_cube < 6.0);

    let outside = fixture.unproject(&frame, [60.0, 0.0, 0.0]);
    assert!(!outside.in_bounds);
    let outside = outside.embedding.unwrap();
    assert_eq!(outside.nullspace_prior_used, NullspacePrior::LocalKnn);
    assert!(outside.confidence < embedding.confidence);
    fixture.session.finish();
}

#[test]
fn a_running_refit_does_not_hold_up_the_layout_on_screen() {
    let mut fixture = Fixture::unembedded(&ALL);
    let timeout = Some(2 * WAIT);
    fixture.session.host.set_read_timeout(timeout).unwrap();
    fixture.enrich(0..ITEMS - 1);
    let pca = json!({"mode": "pca_3d"});
    let basis = fixture.project(8, pca.clone(), false);
    let first = fixture.project(8, json!({}), false);
    fixture.is_busy.store(true, Ordering::Relaxed);
    let started = Instant::now();
    for (count, embedded) in [(ITEMS - 2, ITEMS - 2), (ITEMS, ITEMS - 1)] {
        let grown = fixture.project(count, json!({}), false);
        assert_eq!(grown.frame_id, first.frame_id);
        assert_eq!(grown.points.len(), embedded);
        assert!(widget(&grown, "fitting_2").is_some());
    }
    assert!(started.elapsed() < Duration::from_secs(2));
    // Nor does it hold up an embedding that arrives for a listed item. One
    // that is only confirmed is no news, and the host is kept waiting for it.
    for (items, is_news) in [(ITEMS - 1..ITEMS, true), (0..1, false)] {
        fixture.enrich(items);
        let started = Instant::now();
        let result = fixture.project(ITEMS, json!({}), false);
        assert_eq!(result.points.len(), ITEMS);
        assert_eq!(started.elapsed() < Duration::from_secs(1), is_news);
    }
    // Refit does not settle for the fit that is already running.
    let asked = fixture.project(ITEMS, json!({}), true);
    assert!(widget(&asked, "fitting_3").is_some());
    let calls = fixture.daemon.calls("project_manifold");
    let forced: Vec<_> = calls.iter().map(|call| &call.body["force_refit"]).collect();
    assert_eq!(forced, [false, false, true]);
    fixture.is_busy.store(false, Ordering::Relaxed);
    let refit = fixture.project(ITEMS, json!({}), false);
    assert_ne!(refit.frame_id, first.frame_id);
    // The linear basis was not needed for any of this.
    assert_eq!(fixture.project(8, pca, false).frame_id, basis.frame_id);
    fixture.session.finish();
}

#[test]
fn loose_files_are_read_once_while_they_arrive() {
    let mut fixture = Fixture::start(&ALL);
    let socket = fixture.socket.clone();
    fixture.session.configure(&socket, json!({"roots": ""}));
    fixture.enrich(0..ITEMS);
    let mix = json!({"space": "mix"});
    for count in [8, 16, ITEMS - 1] {
        let result = fixture.project(count, mix.clone(), false);
        assert_eq!(result.points.len(), count);
    }
    let read: Vec<_> = fixture
        .daemon
        .calls("vectors")
        .into_iter()
        .filter(|call| call.body["layout_space_id"] == "pixels")
        .flat_map(|call| call.body["roots"].as_array().unwrap().clone())
        .collect();
    assert_eq!(json!(read), json!(fixture.paths[..ITEMS - 1]));

    // A file from another generation of the index shows that older vectors
    // can be gone.
    fixture.dropped.store(true, Ordering::Relaxed);
    let result = fixture.project(ITEMS, mix, false);
    assert!(result.unmapped_reasons.contains_key(&1));
    assert_eq!(result.points.len(), ITEMS - 2);
    fixture.session.finish();
}

#[test]
fn pca_stands_in_until_a_slow_fit_arrives() {
    let mut fixture = Fixture::start(&ALL);
    fixture.is_busy.store(true, Ordering::Relaxed);
    let items: Vec<_> = (1..=ITEMS as u64).collect();
    // The fit outlasts one projection, which then falls back to PCA.
    let mut project = |id: u64| {
        thread::sleep(WAIT / 2);
        fixture.session.send_request(
            id,
            LAYOUT_PROJECT,
            json!({
                "layout_id": "embeddings", "item_ids": items, "control_values": {}, "offset": 0,
                "limit": 100, "catalog_id": "fixture", "catalog_complete": true
            }),
        );
        fixture
            .session
            .host
            .set_read_timeout(Some(2 * WAIT))
            .unwrap();
        fixture.session.result::<LayoutProjectResult>(id)
    };
    let waiting = project(500);
    assert!(waiting.summary.starts_with("PCA 3D"), "{}", waiting.summary);
    assert_eq!(waiting.points.len(), ITEMS);
    assert_eq!(widget(&waiting, "mode").unwrap()["value"], "tsne_3d");
    let still_waiting = project(501);
    assert_eq!(still_waiting.frame_id, waiting.frame_id);
    assert_eq!(still_waiting.points, waiting.points);
    // The host projects again because this value moved.
    let [before, after] =
        [&waiting, &still_waiting].map(|result| widget(result, "fitting_1").unwrap());
    assert_eq!(before["disabled"], true);
    assert!(after["value"].as_f64().unwrap() > before["value"].as_f64().unwrap());

    fixture.is_busy.store(false, Ordering::Relaxed);
    let fitted_layout = fixture.project(ITEMS, json!({}), false);
    assert!(fitted_layout.summary.starts_with("t-SNE 3D"));
    assert!(widget(&fitted_layout, "fitting_1").is_none());
    assert_near(fitted_layout.points[4].position, fitted(4));
    assert_eq!(fixture.daemon.calls("project_manifold").len(), 1);
    fixture.session.finish();
}

#[test]
fn every_answer_during_a_slow_fit_moves_its_readout() {
    let mut fixture = Fixture::start(&ALL);
    let timeout = Some(2 * WAIT);
    fixture.session.host.set_read_timeout(timeout).unwrap();
    let pca = json!({"mode": "pca_3d"});
    fixture.project(ITEMS, pca.clone(), false);
    let basis = fixture.project(8, pca.clone(), false);

    fixture.is_busy.store(true, Ordering::Relaxed);
    // The host asks again with the values of the last panel, which the first
    // request did not have. Asking for a refit does not move the stand-in.
    let mut controls = json!({});
    let mut readout = Value::Null;
    for refit in [true, false, false] {
        let waiting = fixture.project(8, controls, refit);
        assert!(waiting.summary.starts_with("PCA 3D"));
        assert!(widget(&waiting, "pca_basis_variance").is_some());
        assert_eq!(waiting.points, basis.points);
        let value = widget(&waiting, "fitting_1").unwrap();
        // Anything else would give the section an Apply button.
        assert_eq!(value["submits"], true);
        let value = value["value"].clone();
        assert_ne!(value, readout);
        readout = value;
        controls = json!({"mode": "tsne_3d", "scale": 1.0, "fitting_1": readout});
    }
    fixture.is_busy.store(false, Ordering::Relaxed);
    assert_eq!(fixture.project(8, pca, false).frame_id, basis.frame_id);
    fixture.session.finish();
}

#[test]
fn the_stand_in_stays_in_the_space_of_its_view() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("media.sock");
    let is_busy = Arc::new(AtomicBool::new(true));
    let daemon = Mock::start(&socket, {
        let is_busy = Arc::clone(&is_busy);
        move |request| match request["cmd"].as_str().unwrap() {
            "embed_paths" => ephemeral(&request),
            "project_manifold" => {
                while is_busy.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(5));
                }
                remote_error("missing_dependency", "Install scikit-learn")
            }
            command => answer(&[], &["manifold_project"], &is_busy, command, &request),
        }
    });
    let mut session = Session::start();
    session.configure(&socket, json!({}));
    // Four images and six sounds, which are embedded in different spaces.
    let items: Vec<_> = (1..=10_u8)
        .map(|id| {
            let (name, mime) = if id <= 4 {
                (format!("{id}.png"), "image/png")
            } else {
                (format!("{id}.wav"), "audio/wav")
            };
            let path = file(folder.path(), &name, &[b'a' + id % 3]);
            item(
                u64::from(id),
                &path,
                false,
                RepresentationRole::Primary,
                mime,
            )
        })
        .collect();
    session.enrich(10, &items, json!({}));
    let mut ask = |id: u64, count: u64, fields: Value| {
        let items: Vec<_> = (1..=count).collect();
        let mut request = json!({
            "layout_id": "embeddings", "item_ids": items, "offset": 0, "limit": 100,
            "catalog_id": "fixture", "catalog_complete": true
        });
        let fields = fields.as_object().unwrap().clone();
        request.as_object_mut().unwrap().extend(fields);
        session.send_request(id, LAYOUT_PROJECT, request);
        if count == 6 && id == 12 {
            while daemon.calls("project_manifold").is_empty() {
                thread::sleep(Duration::from_millis(5));
            }
            return None;
        }
        Some(session.result::<LayoutProjectResult>(id))
    };
    let pca = json!({"mode": "pca_3d"});
    let images = ask(11, 6, json!({"control_values": pca})).unwrap();
    assert_eq!(images.points.len(), 4);
    ask(12, 6, json!({"control_values": {"mode": "tsne_3d"}}));
    // Another session moves the catalog to the sounds meanwhile.
    let refit = json!({"control_values": pca, "activated": "refit", "session": 2});
    let sounds = ask(13, 10, refit).unwrap();
    assert_eq!(sounds.points.len(), 6);
    is_busy.store(false, Ordering::Relaxed);
    let stand_in: LayoutProjectResult = session.result(12);
    assert_eq!(stand_in.points, images.points);
    session.finish();
}

#[test]
fn a_layout_that_cannot_be_fitted_shows_pca_and_says_why() {
    let mut fixture = Fixture::start(&ALL);
    let small = fixture.project(3, json!({}), false);
    assert!(small.summary.starts_with("PCA 3D"));
    assert_eq!(
        note(&small, "layout_note").as_deref(),
        Some("Showing PCA: a layout needs at least 4 items")
    );
    let few = fixture.project(7, json!({"mode": "pacmap_3d"}), false);
    assert_eq!(
        note(&few, "layout_note").as_deref(),
        Some("Showing PCA: a layout needs at least 8 items")
    );
    assert!(fixture.daemon.calls("project_manifold").is_empty());

    fixture.broken.lock().unwrap().insert(
        "project_manifold",
        remote_error("missing_dependency", "Install umap-learn"),
    );
    for _ in 0..2 {
        let failed = fixture.project(ITEMS, json!({"mode": "umap_3d"}), false);
        assert!(failed.summary.starts_with("PCA 3D"));
        assert_eq!(widget(&failed, "mode").unwrap()["value"], "umap_3d");
        let reason = note(&failed, "layout_note").unwrap();
        assert!(reason.ends_with("Install umap-learn"), "{reason}");
    }
    assert_eq!(fixture.daemon.calls("project_manifold").len(), 1);
    fixture.broken.lock().unwrap().clear();
    let fixed = fixture.project(ITEMS, json!({}), false);
    assert!(fixed.summary.starts_with("t-SNE 3D"));
    // A filter that leaves too few items returns to PCA.
    let filtered = fixture.project(3, json!({}), false);
    assert!(filtered.summary.starts_with("PCA 3D"));
    assert_eq!(widget(&filtered, "mode").unwrap()["value"], "tsne_3d");
    let fixed = fixture.project(ITEMS, json!({"mode": "umap_3d"}), true);
    assert!(fixed.summary.starts_with("UMAP 3D"));
    fixture.session.finish();
}

#[test]
fn an_older_daemon_keeps_pca_and_hides_what_it_lacks() {
    let mut fixture = Fixture::start(&[]);
    let default = fixture.project(ITEMS, json!({}), false);
    let mode = widget(&default, "mode").unwrap();
    assert_eq!(mode["value"], "pca_3d");
    assert_eq!(mode["options"].as_array().unwrap().len(), 2);
    for id in ["pc_x", "pc_y", "pc_z"] {
        assert!(widget(&default, id).is_some(), "{id}");
    }
    for id in ["space", "tsne_perplexity", "text_instruction"] {
        assert!(widget(&default, id).is_none(), "{id}");
    }
    // Saved controls from a newer daemon fall back instead of failing.
    let saved = json!({
        "mode": "umap_3d", "space": "mix", "space_weight:pixels": 0.5,
        "text_instruction": "ignored"
    });
    let fallback = fixture.project(ITEMS, saved, false);
    assert!(fallback.summary.starts_with("PCA 3D"));
    assert_eq!(fallback.frame_id, default.frame_id);

    // Two groups of examples still make an axis, from the difference of means.
    let axes = fixture.project(
        ITEMS,
        json!({
            "mode": "text_axes", "text_axis_x_source": "exemplar",
            "text_axis_x_neg": "00.png, 01.png", "text_axis_x_pos": "22.png, 24"
        }),
        false,
    );
    assert_eq!(note(&axes, "text_axis_x_note"), None);
    let first = axes.points[0].position[0];
    let last = axes.points[ITEMS - 1].position[0];
    assert!(first < -8.0 && last > 4.0, "{first} {last}");
    let mean = axes.points.iter().map(|p| p.position[0]).sum::<f32>() / ITEMS as f32;
    assert!(mean.abs() < 1e-3);
    let result = fixture.unproject(&axes, axes.points[9].position);
    assert!(result.embedding.unwrap().reprojection_error_cube < 1e-3);
    for command in ["project_manifold", "list_spaces", "exemplar_axis"] {
        assert!(fixture.daemon.calls(command).is_empty(), "{command}");
    }
    fixture.session.finish();
}

#[test]
fn mixed_spaces_blend_locally_and_tell_the_daemon_their_weights() {
    let mut fixture = Fixture::start(&ALL);
    let plain = fixture.project(ITEMS, json!({}), false);
    let root = Path::new(&fixture.paths[0]).parent().unwrap().to_str();
    let listings = fixture.daemon.calls("list_spaces");
    assert_eq!(listings[0].body["roots"], json!([root.unwrap()]));
    let space = widget(&plain, "space").unwrap();
    assert_eq!(space["value"], "default");
    let options: Vec<_> = space["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|option| option["value"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(options, ["default", "pixels", "visual", "mix"]);
    assert!(widget(&plain, "space_weight:pixels").is_none());

    // A new mix starts with equal weights.
    let even = fixture.project(ITEMS, json!({"space": "mix"}), false);
    assert_eq!(
        widget(&even, "space_weight:pixels").unwrap()["value"],
        json!(1.0)
    );
    assert_eq!(
        widget(&even, "space_mix").unwrap()["value"],
        "50% pixels + 50% visual"
    );
    assert_eq!(
        even.unmapped_reasons,
        BTreeMap::from([(ITEMS as u64, "No embedding in pixels".to_owned())])
    );
    assert_ne!(even.frame_id, plain.frame_id);
    let weights = |fixture: &Fixture| {
        let calls = fixture.daemon.calls("project_manifold");
        calls.last().unwrap().body["space_weights"].clone()
    };
    assert_eq!(weights(&fixture), json!({"pixels": 0.5, "visual": 0.5}));
    let reads = fixture.daemon.calls("vectors").len();

    let controls = json!({
        "space": "mix", "space_weight:pixels": 0.75, "space_weight:visual": 0.25
    });
    let uneven = fixture.project(ITEMS, controls.clone(), false);
    assert_eq!(weights(&fixture), json!({"pixels": 0.75, "visual": 0.25}));
    // Other weights blend the vectors that were read before. One item has none
    // in this space, which takes another look when it is in view.
    let present: Vec<_> = (1..ITEMS as u64).collect();
    let before = fixture.daemon.calls("vectors").len();
    assert!(before <= reads + 1);
    let other = json!({"space": "mix", "space_weight:pixels": 0.35});
    let id = fixture.id();
    fixture.session.project(id, &present, other, false);
    assert_eq!(fixture.daemon.calls("vectors").len(), before);

    // Only the space the viewer does not already hold is read.
    let reads: Vec<_> = fixture
        .daemon
        .calls("vectors")
        .into_iter()
        .filter(|call| call.body.get("layout_space_id").is_some())
        .collect();
    assert!(!reads.is_empty());
    assert!(reads
        .iter()
        .all(|call| call.body["layout_space_id"] == "pixels"));

    // The returned target holds both parts at their weights.
    let result = fixture.unproject(&uneven, uneven.points[0].position);
    let embedding = result.embedding.unwrap();
    assert_eq!(embedding.model_id, "mix:0.7500*pixels+0.2500*visual");
    let target = embedding.target_vector.unwrap();
    assert_eq!(target.len(), 2 * DIM);
    let energy = dot(&target[..DIM], &target[..DIM]);
    assert!((energy - 0.75).abs() < 0.03, "{energy}");

    // Text reads the part of the mix it was embedded in, with exact axes.
    let mut text = controls.clone();
    for (id, value) in [
        ("mode", "text_axes"),
        ("text_axis_x_neg", "west"),
        ("text_axis_x_pos", "east"),
        ("query", "east"),
    ] {
        text[id] = json!(value);
    }
    let axes = fixture.project(ITEMS, text.clone(), false);
    let scores = axes.scores.as_ref().unwrap();
    for index in [0, 7, 20] {
        let expected = (visual(index)[0] + 1.0) / 2.0;
        let score = scores.values[&(index as u64 + 1)].score;
        assert!((score - expected).abs() < 1e-5, "{score} != {expected}");
    }
    let result = fixture.unproject(&axes, axes.points[9].position);
    assert!(result.embedding.unwrap().reprojection_error_cube < 1e-3);

    // A placed search keeps the fitted X and Y, and marks the query.
    let mut search = controls.clone();
    search["query"] = json!("east");
    search["search_mode"] = json!("place");
    let placed = fixture.project(ITEMS, search, false);
    assert_eq!(placed.synthetic_points.len(), 1);
    let marker = placed.synthetic_points[0].position;
    assert!(marker.iter().all(|value| value.is_finite()));
    for point in &placed.points {
        let expected = fitted(point.item_id as usize - 1);
        assert_near(
            [point.position[0], point.position[1], 0.0],
            [expected[0], expected[1], 0.0],
        );
        assert!(point.position[2] <= marker[2]);
    }
    let result = fixture.unproject(&placed, placed.points[0].position);
    assert_eq!(result.neighbors[0].item_id, placed.points[0].item_id);
    assert_eq!(result.embedding.unwrap().projection_mode, "search_place");

    // Example axes compare in the same mix.
    let mut examples = controls.clone();
    for (id, value) in [
        ("mode", "text_axes"),
        ("text_axis_x_source", "exemplar"),
        ("text_axis_x_neg", "1"),
        ("text_axis_x_pos", "2"),
    ] {
        examples[id] = json!(value);
    }
    let axes = fixture.project(ITEMS, examples.clone(), false);
    assert_eq!(note(&axes, "text_axis_x_note"), None);
    examples["text_axis_x_pos"] = json!(ITEMS.to_string());
    let partial = fixture.project(ITEMS, examples, false);
    let reason = note(&partial, "text_axis_x_note").unwrap();
    assert!(
        reason.ends_with("has no embedding in this space"),
        "{reason}"
    );
    assert_eq!(
        fixture.daemon.calls("exemplar_axis")[0].body["space_weights"],
        json!({"pixels": 0.75, "visual": 0.25})
    );

    // Items that cannot be mixed keep their reason beside a scored prompt.
    let mut scored = controls.clone();
    scored["mode"] = json!("text_axes");
    scored["text_axis_x_pos"] = json!("scored");
    let id = fixture.id();
    let last = [ITEMS as u64];
    let lone = fixture.session.project(id, &last, scored, false);
    assert_eq!(lone.error, None);
    assert_eq!(lone.unmapped_reasons, even.unmapped_reasons);

    // With every weight at zero there is nothing to mix.
    text["space_weight:pixels"] = json!(0.0);
    text["space_weight:visual"] = json!(0.0);
    let none = fixture.project(ITEMS, text, false);
    assert!(note(&none, "space_error").is_some());
    assert_eq!(none.points.len(), ITEMS);
    fixture.session.finish();
}

#[test]
fn a_selected_space_outlives_a_failed_listing() {
    let mut fixture = Fixture::start(&ALL);
    let failure = remote_error("internal", "The index is locked");
    let broken = Arc::clone(&fixture.broken);
    broken.lock().unwrap().insert("list_spaces", failure);
    for space in ["pixels", "mix"] {
        let result = fixture.project(ITEMS, json!({"space": space}), false);
        assert_eq!(result.points.len(), ITEMS);
        assert_eq!(widget(&result, "space").unwrap()["value"], space);
        assert_eq!(
            note(&result, "space_error").as_deref(),
            Some("Cannot read the stored spaces: The index is locked")
        );
    }
    let default = fixture.project(ITEMS, json!({}), false);
    assert!(widget(&default, "space").is_none());
    broken.lock().unwrap().clear();
    let listed = fixture.project(ITEMS, json!({"space": "pixels"}), false);
    assert_eq!(listed.points.len(), ITEMS - 1);
    fixture.session.finish();
}

#[test]
fn one_stored_space_is_offered_unless_new_files_are_embedded_in_it() {
    for (space, is_offered) in [("visual", false), ("pixels", true)] {
        let mut fixture = Fixture::start(&ALL);
        let (mut listing, body) = ndjson(json!({"spaces": [
            {"space_id": space, "dim": DIM, "count": ITEMS, "supports_text": false}
        ]}));
        listing["protocol_version"] = json!(2);
        let broken = Arc::clone(&fixture.broken);
        broken
            .lock()
            .unwrap()
            .insert("list_spaces", (listing, body));
        let layout = fixture.project(ITEMS, json!({"space": "pixels"}), false);
        let options = widget(&layout, "space").map(|space| space["options"].clone());
        assert_eq!(options.is_some(), is_offered);
        assert_eq!(layout.points.len(), ITEMS - usize::from(is_offered));
        // One space alone has nothing to be mixed with.
        let count = options.map_or(0, |options| options.as_array().unwrap().len());
        assert_eq!(count, if is_offered { 2 } else { 0 });
        fixture.session.finish();
    }
}

#[test]
fn spaces_are_offered_only_by_a_daemon_that_mixes_them() {
    let mut fixture = Fixture::start(&["manifold_project", "list_spaces"]);
    let result = fixture.project(ITEMS, json!({"space": "mix"}), false);
    assert!(result.summary.starts_with("t-SNE 3D"));
    assert!(widget(&result, "space").is_none());
    assert_eq!(
        fixture.daemon.calls("project_manifold")[0].body["space_weights"],
        json!({"visual": 1.0})
    );
    fixture.session.finish();
}

#[test]
fn a_space_without_text_still_has_layouts_and_example_axes() {
    let mut fixture = Fixture::start(&ALL);
    let layout = fixture.project(ITEMS, json!({"space": "pixels"}), false);
    assert_eq!(layout.points.len(), ITEMS - 1);
    let calls = fixture.daemon.calls("project_manifold");
    assert_eq!(calls[0].body["space_weights"], json!({"pixels": 1.0}));

    let controls = json!({
        "space": "pixels", "mode": "text_axes", "query": "east", "search_mode": "place",
        "text_axis_x_source": "exemplar",
        "text_axis_x_neg": fixture.paths[1], "text_axis_x_pos": fixture.paths[2],
        "text_axis_y_pos": "east"
    });
    let axes = fixture.project(ITEMS, controls, false);
    assert_eq!(
        note(&axes, "text_note").as_deref(),
        Some("No text encoder for pixels. Add visual to the mix to use text.")
    );
    assert!(fixture.daemon.calls("embed_text").is_empty());
    assert!(axes.synthetic_points.is_empty());
    assert_eq!(axes.scores, None);
    assert_eq!(widget(&axes, "query").unwrap()["value"], "east");
    assert_eq!(axes.points.len(), ITEMS - 1);
    assert_eq!(axes.axis_labels[0].as_deref(), Some("01.png ↔ 02.png"));
    assert_eq!(axes.axis_labels[1], None);
    for (index, point) in axes.points.iter().enumerate() {
        let values = pixels(index);
        let raw = 0.6 * values[0] - 0.8 * values[1];
        assert_near(point.position, [12.0 * (raw - 0.25) / 0.5, 0.0, 0.0]);
    }
    fixture.session.finish();
}

#[test]
fn example_axes_use_the_daemon_and_hold_still() {
    let mut fixture = Fixture::start(&ALL);
    let controls = json!({
        "mode": "text_axes", "scale": 2.0,
        "text_axis_x_source": "exemplar", "text_axis_x_neg": "3, 00.png", "text_axis_x_pos": "20.png",
        "text_axis_y_source": "pc:0",
        "text_axis_z_neg": "west", "text_axis_z_pos": "east"
    });
    let axes = fixture.project(16, controls.clone(), false);
    let calls = fixture.daemon.calls("exemplar_axis");
    assert_eq!(calls.len(), 1);
    let request = &calls[0].body;
    assert_eq!(
        request["negative_paths"],
        json!([fixture.paths[0], fixture.paths[2]])
    );
    assert_eq!(request["positive_paths"], json!([fixture.paths[20]]));
    // The examples are scored with the catalog, also one outside this view.
    let mut expected = fixture.paths[..16].to_vec();
    expected.push(fixture.paths[20].clone());
    assert_eq!(request["paths"], json!(expected));
    assert_eq!(request["solver"], "ridge");
    assert_eq!(request["ridge_lambda"], 0.08);
    assert_eq!(request["space_weights"], json!({"visual": 1.0}));
    assert_eq!(
        axes.axis_pole_labels.as_ref().unwrap()[0],
        Some(["3 +1".into(), "20.png".into()])
    );
    for (index, point) in axes.points.iter().enumerate() {
        let values = visual(index);
        let raw = 0.6 * values[0] - 0.8 * values[1];
        let expected = 24.0 * (raw - 0.25) / 0.5;
        assert!((point.position[0] - expected).abs() < 1e-3);
    }
    for index in [0, 9] {
        let result = fixture.unproject(&axes, axes.points[index].position);
        let embedding = result.embedding.unwrap();
        assert!(embedding.reprojection_error_cube < 1e-2);
        assert!(!embedding.approximate_axes);
        assert_eq!(embedding.axis_poles.len(), 2);
    }
    let grown = fixture.project(20, controls.clone(), false);
    assert_eq!(grown.frame_id, axes.frame_id);
    assert_eq!(&grown.points[..16], axes.points.as_slice());
    assert_eq!(fixture.daemon.calls("exemplar_axis").len(), 1);

    // A failing solver falls back once, until the axes are applied again.
    fixture.broken.lock().unwrap().insert(
        "exemplar_axis",
        remote_error("invalid_request", "Exemplar outside the catalog"),
    );
    let mut other = controls;
    other["text_axis_x_neg"] = json!("01.png");
    for _ in 0..2 {
        let fallback = fixture.project(20, other.clone(), false);
        let reason = note(&fallback, "text_axis_x_note").unwrap();
        assert!(
            reason.starts_with("Using the difference of means"),
            "{reason}"
        );
        assert!(fallback.axis_labels[0].is_some());
        let [negative, positive] = [1, 19].map(|index| fallback.points[index].position[0]);
        assert!(negative < positive);
    }
    assert_eq!(fixture.daemon.calls("exemplar_axis").len(), 2);

    let applied = json!({"control_values": other, "activated": "apply_axes"});
    fixture.request(20, applied);
    assert_eq!(fixture.daemon.calls("exemplar_axis").len(), 3);

    // Placement uses the Z axis for the search, so its examples are not read.
    let placed = fixture.project(
        20,
        json!({
            "mode": "text_axes", "query": "east", "search_mode": "place",
            "text_axis_z_source": "exemplar", "text_axis_z_neg": "gone.png",
            "text_axis_z_pos": "1"
        }),
        false,
    );
    assert_eq!(note(&placed, "text_axis_z_note"), None);

    // Unusable examples leave the axis empty and keep the rest of the layout.
    for (negative, positive, reason) in [
        ("gone.png", "1", "No item matches “gone.png”"),
        ("1", "", "Add at least one item to each side"),
        ("1", "00.png", "Both sides have the same embedding"),
    ] {
        other["text_axis_x_neg"] = json!(negative);
        other["text_axis_x_pos"] = json!(positive);
        let partial = fixture.project(20, other.clone(), false);
        assert_eq!(note(&partial, "text_axis_x_note").as_deref(), Some(reason));
        assert_eq!(partial.axis_labels[0], None);
        assert_eq!(partial.points.len(), 20);
        assert_eq!(
            widget(&partial, "text_axis_x_neg").unwrap()["value"],
            negative
        );
    }
    fixture.session.finish();
}

#[test]
fn example_axes_show_before_there_is_a_basis() {
    let mut fixture = Fixture::start(&ALL);
    let controls = json!({
        "mode": "text_axes", "text_axis_x_source": "exemplar",
        "text_axis_x_neg": "1", "text_axis_x_pos": "8"
    });
    let streaming = json!({"control_values": controls, "catalog_complete": false});
    let axes = fixture.request(8, streaming);
    assert!(axes.axis_labels[0].is_some());
    let waiting = fixture.request(8, json!({"catalog_complete": false}));
    assert!(waiting.points.is_empty());
    assert_eq!(widget(&waiting, "refit").unwrap()["disabled"], false);
    let early = json!({"catalog_complete": false, "activated": "refit"});
    assert!(fixture.request(8, early).summary.starts_with("t-SNE 3D"));
    assert_eq!(axes.points.len(), 8);
    assert!(axes.points.iter().all(|point| point.mutable_position));
    assert!(axes.points[0].position[0] < axes.points[7].position[0]);
    assert!(fixture.daemon.calls("exemplar_axis").is_empty());
    fixture.session.finish();
}

#[test]
fn slow_example_axes_share_the_time_of_one_projection() {
    let mut fixture = Fixture::start(&ALL);
    let timeout = Some(Duration::from_secs(40));
    fixture.session.host.set_read_timeout(timeout).unwrap();
    fixture.is_busy.store(true, Ordering::Relaxed);
    let mut controls = json!({"mode": "text_axes"});
    for (axis, positive) in [("x", "2"), ("y", "3"), ("z", "4")] {
        controls[format!("text_axis_{axis}_source")] = json!("exemplar");
        controls[format!("text_axis_{axis}_neg")] = json!("6");
        controls[format!("text_axis_{axis}_pos")] = json!(positive);
    }
    let started = Instant::now();
    let result = fixture.project(ITEMS, controls, false);
    assert!(started.elapsed() < Duration::from_secs(24));
    for axis in ["x", "y", "z"] {
        let reason = note(&result, &format!("text_axis_{axis}_note")).unwrap();
        assert!(reason.starts_with("Using the difference of means"));
    }
    fixture.is_busy.store(false, Ordering::Relaxed);
    fixture.session.finish();
}

#[test]
fn an_instruction_reaches_the_axis_prompts_but_not_the_search() {
    let mut fixture = Fixture::start(&ALL);
    let axes = fixture.project(
        ITEMS,
        json!({
            "mode": "text_axes", "text_instruction": "Compare the light",
            "text_axis_x_pos": "east", "query": "north"
        }),
        false,
    );
    assert!(axes.axis_labels[0].is_some());
    let calls: Vec<_> = fixture
        .daemon
        .calls("embed_text")
        .into_iter()
        .map(|call| {
            (
                call.body["texts"].clone(),
                call.body.get("instruction").cloned(),
            )
        })
        .collect();
    assert_eq!(
        calls,
        [
            (json!(["east"]), Some(json!("Compare the light"))),
            (json!(["north"]), None)
        ]
    );
    // The daemon's own scores would ignore the instruction.
    assert!(fixture.daemon.calls("score_texts").is_empty());

    // A search for the same words leaves the axis alone.
    let mut controls = json!({
        "mode": "text_axes", "text_instruction": "Turn", "text_axis_x_pos": "east"
    });
    let axes = fixture.project(ITEMS, controls.clone(), false);
    for search_mode in ["highlight", "place"] {
        controls["query"] = json!("east");
        controls["search_mode"] = json!(search_mode);
        let searched = fixture.project(ITEMS, controls.clone(), false);
        for point in &searched.points {
            let index = point.item_id as usize - 1;
            assert_eq!(point.position[0], axes.points[index].position[0]);
            let score = searched.scores.as_ref().unwrap().values[&point.item_id].score;
            assert!((score - (visual(index)[0] + 1.0) / 2.0).abs() < 1e-5);
        }
        let at = searched.points[9].position;
        let error = fixture.unproject(&searched, at).embedding.unwrap();
        assert!(error.reprojection_error_cube < 1e-2);
    }
    fixture.session.finish();
}

#[test]
fn pca_picks_components_without_jumping_or_per_axis_stretching() {
    let mut fixture = Fixture::start(&ALL);
    let default_pca = fixture.project(ITEMS, json!({"mode": "pca_3d"}), false);
    let mode = widget(&default_pca, "mode").unwrap();
    let mode_values: Vec<_> = mode["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|opt| opt["value"].as_str().unwrap())
        .collect();
    assert_eq!(
        mode_values,
        ["tsne_3d", "umap_3d", "pacmap_3d", "pca_3d", "text_axes"]
    );
    for id in ["pc_x", "pc_y", "pc_z"] {
        assert!(widget(&default_pca, id).is_some(), "{id}");
    }

    // Explicit PC1/PC2/PC3 and the legacy "pick_components" mode ID must match
    // default PCA 3D identically (no coordinate jump and identical frame_id).
    let explicit_pca = fixture.project(
        ITEMS,
        json!({"mode": "pca_3d", "pc_x": "0", "pc_y": "1", "pc_z": "2"}),
        false,
    );
    let legacy_pick = fixture.project(
        ITEMS,
        json!({"mode": "pick_components", "pc_x": "0", "pc_y": "1", "pc_z": "2"}),
        false,
    );
    assert_eq!(explicit_pca.frame_id, default_pca.frame_id);
    assert_eq!(explicit_pca.points, default_pca.points);
    assert_eq!(legacy_pick.frame_id, default_pca.frame_id);
    assert_eq!(legacy_pick.points, default_pca.points);
    assert_eq!(widget(&legacy_pick, "mode").unwrap()["value"], "pca_3d");

    // One isotropic scale applies across all selected PCs so minor components
    // keep their true relative variance rather than stretching to +-12.
    let max_abs = |axis: usize| {
        default_pca
            .points
            .iter()
            .map(|p| p.position[axis].abs())
            .fold(0.0_f32, f32::max)
    };
    assert!(
        max_abs(2) < 8.0 && max_abs(0) > max_abs(2) * 1.5,
        "minor PC3 should keep its relative variance scale: max_abs = [{}, {}, {}]",
        max_abs(0),
        max_abs(1),
        max_abs(2),
    );

    // Heterogeneous Text Axes still calibrate a paired PC axis to +-12.
    let mixed = fixture.project(
        ITEMS,
        json!({
            "mode": "text_axes",
            "text_axis_x_neg": "west",
            "text_axis_x_pos": "east",
            "text_axis_z_source": "pc:2"
        }),
        false,
    );
    let mixed_max_z = mixed
        .points
        .iter()
        .map(|p| p.position[2].abs())
        .fold(0.0_f32, f32::max);
    assert!(
        (mixed_max_z - 12.0).abs() < 1e-3,
        "mixed Text+PC axis should still calibrate to +-12, got {mixed_max_z}"
    );

    // Swapping PC1 and PC2 swaps X and Y coordinates identically under the
    // isotropic PCA frame scale (no per-axis stretching to +-12).
    let swapped = fixture.project(
        ITEMS,
        json!({"mode": "pca_3d", "pc_x": "1", "pc_y": "0", "pc_z": "2"}),
        false,
    );
    assert_ne!(swapped.frame_id, default_pca.frame_id);
    assert!(swapped.axis_labels[0]
        .as_deref()
        .unwrap()
        .starts_with("PC2"));
    assert!(swapped.axis_labels[1]
        .as_deref()
        .unwrap()
        .starts_with("PC1"));
    assert!(swapped.axis_labels[2]
        .as_deref()
        .unwrap()
        .starts_with("PC3"));
    for (base, swap) in default_pca.points.iter().zip(&swapped.points) {
        assert_eq!(base.item_id, swap.item_id);
        assert_eq!(swap.position[0], base.position[1]);
        assert_eq!(swap.position[1], base.position[0]);
        assert_eq!(swap.position[2], base.position[2]);
    }

    // Unprojecting swapped and repeated PC layouts stays exact under both
    // local_knn and cohort_mean priors, and repeated PCs do not inflate hull norm.
    let repeated = fixture.project(
        ITEMS,
        json!({"mode": "pca_3d", "pc_x": "0", "pc_y": "0", "pc_z": "0"}),
        false,
    );
    for (label, layout) in [("swapped", &swapped), ("repeated", &repeated)] {
        for prior in ["local_knn", "cohort_mean"] {
            for point in &layout.points {
                let unprojected = fixture.unproject_with_prior(layout, point.position, Some(prior));
                let embedding = unprojected.embedding.unwrap();
                assert_eq!(embedding.projection_mode, "pca");
                assert!(
                    embedding.reprojection_error_cube < 1e-3,
                    "{label}/{prior} item {} reprojection_error_cube = {}",
                    point.item_id,
                    embedding.reprojection_error_cube
                );
                assert!(
                    !embedding.out_of_hull,
                    "{label}/{prior} item {} at {:?} unexpectedly flagged out_of_hull",
                    point.item_id, point.position
                );
            }
        }
    }

    // Echoing the host-persisted default picker values ("0", "1", "2") back into
    // a refit with <= 3 items (rank <= 2) must zero-pad Z instead of erroring.
    let echoed_controls = json!({
        "mode": widget(&default_pca, "mode").unwrap()["value"],
        "pc_x": widget(&default_pca, "pc_x").unwrap()["value"],
        "pc_y": widget(&default_pca, "pc_y").unwrap()["value"],
        "pc_z": widget(&default_pca, "pc_z").unwrap()["value"],
    });
    let small_refit = fixture.project(3, echoed_controls, true);
    assert_eq!(small_refit.error, None);
    assert_eq!(small_refit.points.len(), 3);
    assert!(small_refit.points.iter().all(|p| p.position[2] == 0.0));
    fixture.session.finish();
}
