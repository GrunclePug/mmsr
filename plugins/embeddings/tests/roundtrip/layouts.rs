//! Fitted layouts, mixed spaces, and axes between examples, against a daemon
//! that advertises them one by one.

use super::*;

const ALL: [&str; 6] = [
    "manifold_project",
    "manifold_2d",
    "modality_alignment",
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
    /// Blocks `embed_paths` scoring calls while set.
    hold_embed_paths: Arc<AtomicBool>,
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
        let hold_embed_paths = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicBool::new(false));
        let broken: Arc<Mutex<BTreeMap<&str, MockResponse>>> = Arc::default();
        let socket = folder.path().join("media.sock");
        let daemon = Mock::start(&socket, {
            let paths = paths.clone();
            let is_busy = Arc::clone(&is_busy);
            let hold_embed_paths = Arc::clone(&hold_embed_paths);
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
                answer(
                    &paths,
                    capabilities,
                    &is_busy,
                    &hold_embed_paths,
                    command,
                    &request,
                )
            }
        });
        let mut session = Session::with_data(folder.path());
        session.configure(&socket, json!({"roots": root.to_str().unwrap()}));
        Self {
            paths,
            is_busy,
            hold_embed_paths,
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
    hold_embed_paths: &AtomicBool,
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
        "embed_paths" => {
            let until = Instant::now() + 2 * WAIT;
            while hold_embed_paths.load(Ordering::Relaxed) && Instant::now() < until {
                thread::sleep(Duration::from_millis(5));
            }
            ephemeral(request)
        }
        "score_texts"
            if request["texts"][0]
                .as_str()
                .is_some_and(|text| text.ends_with("scored")) =>
        {
            ndjson(json!({
            "layout_space_id": "visual", "dim": DIM, "scoring_mode": "cosine",
            "scores": paths.iter().map(|path| (path.clone(), [0.5])).collect::<BTreeMap<_, _>>()
            }))
        }
        "embed_text" if request["instruction"] == "Turn" => {
            let turned = json!([[0.0, 1.0, 0.0, 0.0]]);
            reply(json!({"layout_space_id": "visual", "dim": DIM, "vectors": turned}))
        }
        "embed_text" if request["texts"] == json!(["held pole"]) => {
            let until = Instant::now() + 2 * WAIT;
            while is_busy.load(Ordering::Relaxed) && Instant::now() < until {
                thread::sleep(Duration::from_millis(5));
            }
            text(request)
        }
        // The daemon loads its model before it reads these.
        "embed_text"
            if request["texts"]
                .as_array()
                .unwrap()
                .iter()
                .any(|text| text.as_str().unwrap().starts_with("cold")) =>
        {
            let until = Instant::now() + Duration::from_secs(60);
            while is_busy.load(Ordering::Relaxed) && Instant::now() < until {
                thread::sleep(Duration::from_millis(5));
            }
            text(request)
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
            let method = request["method"].as_str().unwrap();
            let gain = match method {
                "tsne_3d" | "tsne_2d" => 1.0,
                "umap_3d" | "umap_2d" => 0.5,
                "pacmap_3d" | "pacmap_2d" => 0.25,
                method => panic!("unexpected method {method}"),
            };
            let asked = request["paths"].as_array().unwrap();
            let coords: Value = if method.ends_with("_2d") {
                json!(asked
                    .iter()
                    .map(|path| {
                        let [x, y, _] = fitted(index(path));
                        [gain * x, gain * y]
                    })
                    .collect::<Vec<_>>())
            } else {
                json!(asked
                    .iter()
                    .map(|path| fitted(index(path)).map(|value| gain * value))
                    .collect::<Vec<_>>())
            };
            reply(json!({
                "method": method, "space_weights": request["space_weights"],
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
    let first = fixture.project(ITEMS, json!({"scale": 1.0, "even_grid": false}), false);
    assert!(first.summary.starts_with("t-SNE 3D"), "{}", first.summary);
    assert_eq!(widget(&first, "sampler").unwrap()["value"], "tsne");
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
    let scaled = fixture.project(
        5,
        json!({"mode": "tsne_3d", "scale": 2.0, "even_grid": false}),
        false,
    );
    assert_near(
        scaled.points[3].position,
        fitted(3).map(|value| 2.0 * value),
    );
    assert_ne!(scaled.frame_id, first.frame_id);
    assert_eq!(fixture.daemon.calls("list_spaces").len(), 1);
    let pca = fixture.project(
        ITEMS,
        json!({"mode": "pca_3d", "scale": 1.0, "even_grid": false}),
        false,
    );
    assert!(pca.summary.starts_with("PCA 3D"));
    assert_ne!(pca.points[0].position, first.points[0].position);
    assert!(widget(&pca, "pca_basis_variance").is_some());
    let again = fixture.project(ITEMS, json!({"scale": 1.0, "even_grid": false}), false);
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
        let layout = fixture.project(
            ITEMS,
            json!({"mode": mode, "scale": 1.0, "even_grid": false}),
            false,
        );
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
    let controls =
        json!({"mode": "umap_3d", "umap_neighbors": 12, "scale": 1.0, "even_grid": false});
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
    let continuous = json!({"scale": 1.0, "even_grid": false});
    let first = fixture.project(16, continuous.clone(), false);
    let grown = fixture.project(20, continuous.clone(), false);
    assert_eq!(fixture.daemon.calls("project_manifold").len(), 1);
    assert_eq!(grown.frame_id, first.frame_id);
    assert_eq!(&grown.points[..16], first.points.as_slice());
    // Item 18 sits past the end of the fitted arc, next to its last items.
    let placed = grown.points[17].position;
    let last = fitted(15);
    assert!((placed[1] - last[1]).abs() < 2.0, "{placed:?}");
    assert_eq!(
        fixture.project(20, continuous.clone(), false).points,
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

    let refit = fixture.project(ITEMS, continuous, false);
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
    let controls = json!({"scale": 1.5, "space": "pixels", "even_grid": false});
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
                "layout_id": "embeddings", "item_ids": items,
                "control_values": {"scale": 1.0, "even_grid": false}, "offset": 0,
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
    assert_eq!(widget(&waiting, "sampler").unwrap()["value"], "tsne");
    let still_waiting = project(501);
    assert_eq!(still_waiting.frame_id, waiting.frame_id);
    assert_eq!(still_waiting.points, waiting.points);
    // The host projects again because this value moved.
    let [before, after] =
        [&waiting, &still_waiting].map(|result| widget(result, "fitting_1").unwrap());
    assert_eq!(before["disabled"], true);
    assert!(after["value"].as_f64().unwrap() > before["value"].as_f64().unwrap());

    fixture.is_busy.store(false, Ordering::Relaxed);
    let fitted_layout = fixture.project(ITEMS, json!({"scale": 1.0, "even_grid": false}), false);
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
            command => answer(
                &[],
                &["manifold_project"],
                &is_busy,
                &AtomicBool::new(false),
                command,
                &request,
            ),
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
        assert_eq!(widget(&failed, "sampler").unwrap()["value"], "umap");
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
    assert_eq!(widget(&filtered, "sampler").unwrap()["value"], "tsne");
    let fixed = fixture.project(ITEMS, json!({"mode": "umap_3d"}), true);
    assert!(fixed.summary.starts_with("UMAP 3D"));
    fixture.session.finish();
}

#[test]
fn an_older_daemon_keeps_pca_and_hides_what_it_lacks() {
    let mut fixture = Fixture::start(&[]);
    let default = fixture.project(ITEMS, json!({}), false);
    let mode = widget(&default, "sampler").unwrap();
    assert_eq!(mode["value"], "pca");
    assert_eq!(mode["options"].as_array().unwrap().len(), 1);
    for id in [
        "text_axis_x_source",
        "text_axis_y_source",
        "text_axis_z_source",
    ] {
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
            "mode": "text_axes", "text_axis_x_source": "exemplar", "even_grid": false,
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
    text["even_grid"] = json!(false);
    text["dimensions"] = json!("1d");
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
    search["even_grid"] = json!(false);
    search["scale"] = json!(1.0);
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
        "space": "pixels", "mode": "text_axes", "dimensions": "2d", "scale": 1.0, "query": "east", "search_mode": "place",
        "even_grid": false,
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
        "mode": "text_axes", "scale": 2.0, "even_grid": false,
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

    let applied = json!({"control_values": other, "activated": "text_axis_x_neg"});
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
        "mode": "text_axes", "dimensions": "1d", "scale": 1.0, "text_instruction": "Turn", "text_axis_x_pos": "east",
        "even_grid": false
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
    let default_pca = fixture.project(
        ITEMS,
        json!({"mode": "pca_3d", "scale": 1.0, "even_grid": false}),
        false,
    );
    let mode = widget(&default_pca, "sampler").unwrap();
    let mode_values: Vec<_> = mode["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|opt| opt["value"].as_str().unwrap())
        .collect();
    assert_eq!(mode_values, ["tsne", "umap", "pacmap", "pca"]);
    for id in [
        "text_axis_x_source",
        "text_axis_y_source",
        "text_axis_z_source",
    ] {
        assert!(widget(&default_pca, id).is_some(), "{id}");
    }

    // Explicit PC1/PC2/PC3 and the legacy "pick_components" mode ID must match
    // default PCA 3D identically (no coordinate jump and identical frame_id).
    let explicit_pca = fixture.project(
        ITEMS,
        json!({"mode": "pca_3d", "pc_x": "0", "pc_y": "1", "pc_z": "2", "scale": 1.0, "even_grid": false}),
        false,
    );
    let legacy_pick = fixture.project(
        ITEMS,
        json!({"mode": "pick_components", "pc_x": "0", "pc_y": "1", "pc_z": "2", "scale": 1.0, "even_grid": false}),
        false,
    );
    assert_eq!(explicit_pca.frame_id, default_pca.frame_id);
    assert_eq!(explicit_pca.points, default_pca.points);
    assert_eq!(legacy_pick.frame_id, default_pca.frame_id);
    assert_eq!(legacy_pick.points, default_pca.points);
    assert_eq!(widget(&legacy_pick, "sampler").unwrap()["value"], "pca");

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
            "scale": 1.0, "even_grid": false,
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
        json!({"mode": "pca_3d", "pc_x": "1", "pc_y": "0", "pc_z": "2", "scale": 1.0, "even_grid": false}),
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
        json!({"mode": "pca_3d", "pc_x": "0", "pc_y": "0", "pc_z": "0", "scale": 1.0, "even_grid": false}),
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
        "mode": "pick_components",
        "pc_x": "0",
        "pc_y": "1",
        "pc_z": "2",
        "scale": 1.0, "even_grid": false,
    });
    let small_refit = fixture.project(3, echoed_controls, true);
    assert_eq!(small_refit.error, None);
    assert_eq!(small_refit.points.len(), 3);
    assert!(small_refit.points.iter().all(|p| p.position[2] == 0.0));
    fixture.session.finish();
}

#[test]
fn even_grid_is_default_collision_free_and_unprojects_cleanly() {
    let mut fixture = Fixture::start(&ALL);
    let gridded = fixture.project(ITEMS, json!({}), false);
    assert_eq!(widget(&gridded, "even_grid").unwrap()["value"], true);
    assert!(widget(&gridded, "balance_media").is_none());
    let unique: BTreeSet<[i64; 3]> = gridded
        .points
        .iter()
        .map(|p| p.position.map(|v| (v * 1000.0).round() as i64))
        .collect();
    assert_eq!(unique.len(), ITEMS);

    // Scaling scales lattice spacing proportionally.
    let doubled = fixture.project(ITEMS, json!({"scale": 2.0}), false);
    assert_ne!(doubled.frame_id, gridded.frame_id);
    for (a, b) in gridded.points.iter().zip(&doubled.points) {
        assert_near(b.position, a.position.map(|v| v * 2.0));
        assert_eq!(a.metric_position, Some(fitted(a.item_id as usize - 1)));
        assert_eq!(b.metric_position, a.metric_position);
        assert_eq!(b.coordinate_labels, [None, None, None]);
    }

    // Unprojecting an occupied grid cell stays in bounds, finds the exact item,
    // and keeps low error / high confidence instead of blurring across cells.
    let at = gridded.points[5].position;
    let inside = fixture.unproject(&gridded, at);
    assert!(inside.in_bounds && inside.cell_occupied);
    assert_eq!(inside.neighbors[0].item_id, gridded.points[5].item_id);
    let inside_emb = inside.embedding.as_ref().unwrap();
    assert!(
        inside_emb.reprojection_error_cube < 0.05,
        "occupied grid cell error={}",
        inside_emb.reprojection_error_cube
    );
    assert!(
        inside_emb.confidence >= 0.80,
        "occupied grid cell confidence={}",
        inside_emb.confidence
    );
    let far = fixture.unproject(&gridded, [100.0, 0.0, 0.0]);
    assert!(!far.in_bounds);

    // Text axes under Even grid normalize axis_poles coord_norm by grid half-extent
    // across all scales and show continuous coordinates in coordinate_labels.
    for scale in [0.1_f64, 1.0, 10.0] {
        let grid_text = fixture.project(
            ITEMS,
            json!({
                "mode": "text_axes",
                "text_axis_x_neg": "west",
                "text_axis_x_pos": "east",
                "scale": scale
            }),
            false,
        );
        let cont_text = fixture.project(
            ITEMS,
            json!({
                "mode": "text_axes",
                "text_axis_x_neg": "west",
                "text_axis_x_pos": "east",
                "scale": scale,
                "even_grid": false
            }),
            false,
        );
        let far_east = grid_text
            .points
            .iter()
            .max_by(|a, b| a.position[0].total_cmp(&b.position[0]))
            .unwrap();
        let cont_east = cont_text
            .points
            .iter()
            .find(|p| p.item_id == far_east.item_id)
            .unwrap();
        assert_eq!(
            far_east.coordinate_labels, cont_east.coordinate_labels,
            "even-grid coordinate labels must reflect continuous values"
        );
        let unproj = fixture.unproject(&grid_text, far_east.position);
        let poles = &unproj.embedding.as_ref().unwrap().axis_poles;
        assert_eq!(poles.len(), 1);
        assert!(
            (poles[0].coord_norm - 1.0).abs() < 1e-4,
            "scale={scale}: far-east coord_norm should be 1.0, got {}",
            poles[0].coord_norm
        );
    }

    // Toggling even_grid off restores continuous manifold coordinates.
    let continuous = fixture.project(ITEMS, json!({"even_grid": false}), false);
    assert_ne!(continuous.frame_id, gridded.frame_id);
    let scale = widget(&continuous, "scale").unwrap()["value"]
        .as_f64()
        .unwrap() as f32;
    assert_near(continuous.points[0].position, fitted(0).map(|x| x * scale));
    assert!(continuous
        .points
        .iter()
        .all(|p| p.metric_position.is_none()));
    fixture.session.finish();
}

#[test]
fn text_axes_hides_pca_chrome_when_unused_and_supports_2d_manifold_plus_z_axis() {
    let mut fixture = Fixture::start(&ALL);
    let pure_text = fixture.project(
        ITEMS,
        json!({
            "dimensions": "1d",
            "text_axis_x_neg": "west",
            "text_axis_x_pos": "east"
        }),
        false,
    );
    // With no blank slots or PCs the sampler has no fit to adjust.
    assert!(widget(&pure_text, "refit").is_none());
    assert!(widget(&pure_text, "pca_basis_variance").is_none());
    assert!(widget(&pure_text, "text_plane").is_none());
    assert!(widget(&pure_text, "tsne_perplexity").is_none());
    assert_eq!(
        widget(&pure_text, "text_instruction").unwrap()["placeholder"],
        "How to judge axis prompts"
    );

    // Picking a PC axis brings back Refit PCA and PCA Top-3 Variance.
    let with_pc = fixture.project(
        ITEMS,
        json!({
            "sampler": "pca",
            "text_axis_x_neg": "west",
            "text_axis_x_pos": "east",
            "text_axis_z_source": "pc:0"
        }),
        false,
    );
    assert_eq!(widget(&with_pc, "refit").unwrap()["label"], "Refit PCA");
    assert!(widget(&with_pc, "pca_basis_variance").is_some());

    // A saved 2D plane still fills X/Y but leaves all three cards editable.
    let combo = fixture.project(
        ITEMS,
        json!({
            "mode": "text_axes",
            "text_plane": "tsne_2d",
            "text_axis_z_neg": "west",
            "text_axis_z_pos": "east",
            "scale": 1.0, "even_grid": false
        }),
        false,
    );
    assert!(combo.summary.starts_with("t-SNE 2D"), "{}", combo.summary);
    assert_eq!(widget(&combo, "refit").unwrap()["label"], "Refit");
    assert!(widget(&combo, "tsne_perplexity").is_some());
    assert!(widget(&combo, "text_axis_x_source").is_some());
    assert!(widget(&combo, "text_axis_y_source").is_some());
    assert!(widget(&combo, "text_axis_z_source").is_some());
    assert!(widget(&combo, "pca_basis_variance").is_none());
    assert_eq!(combo.axis_labels[0].as_deref(), Some("t-SNE 1"));
    assert_eq!(combo.axis_labels[1].as_deref(), Some("t-SNE 2"));
    assert_eq!(combo.axis_labels[2].as_deref(), Some("west ↔ east"));
    for (index, point) in combo.points.iter().enumerate() {
        let [fx, fy, _] = fitted(index);
        assert!((point.position[0] - fx).abs() < 1e-3);
        assert!((point.position[1] - fy).abs() < 1e-3);
    }
    let max_z = combo
        .points
        .iter()
        .map(|p| p.position[2].abs())
        .fold(0.0_f32, f32::max);
    assert!(
        (11.9..=13.5).contains(&max_z),
        "calibrated Z axis should fill the cube (p98 = 12), got max_z={max_z}"
    );
    let calls = fixture.daemon.calls("project_manifold");
    assert_eq!(calls.last().unwrap().body["method"], "tsne_2d");
    fixture.session.finish();
}

#[test]
fn mixed_media_balancing_removes_video_bias_on_native_and_cosine_axes() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("mixed.sock");
    let root = folder.path().join("media");
    fs::create_dir(&root).unwrap();
    let mut paths = Vec::new();
    let mut items = Vec::new();
    let mut rows = Vec::new();
    let mut native_scores = BTreeMap::new();
    for i in 0..40usize {
        let path = file(&root, &format!("img_{i:02}.png"), &[i as u8]);
        let pstr = path.to_str().unwrap().to_owned();
        let t = (i as f32 - 20.0) * 0.01;
        let vec = unit([1.0, 0.0, t, 0.05]);
        items.push(item(
            i as u64 + 1,
            &path,
            true,
            RepresentationRole::Primary,
            "image/png",
        ));
        rows.push((pstr.clone(), "image", "visual", None, Some(vec)));
        native_scores.insert(pstr.clone(), [0.20 + 0.004 * (i as f32 - 20.0)]);
        paths.push(pstr);
    }
    for i in 0..16usize {
        let path = file(&root, &format!("vid_{i:02}.mp4"), &[100 + i as u8]);
        let pstr = path.to_str().unwrap().to_owned();
        let t = (i as f32 - 8.0) * 0.01;
        let vec = unit([0.0, 1.0, t, 0.05]);
        items.push(item(
            41 + i as u64,
            &path,
            true,
            RepresentationRole::Primary,
            "video/mp4",
        ));
        rows.push((pstr.clone(), "video", "visual", None, Some(vec)));
        // Videos carry a +0.27 additive bias on daemon native text scores.
        native_scores.insert(pstr.clone(), [0.47 + 0.004 * (i as f32 - 8.0)]);
        paths.push(pstr);
    }
    let _daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => hello_v2(),
            "status" => ndjson(json!({"indexing": {"state": "idle"}})),
            "index_folders" => ndjson(json!({"state": "idle", "remaining": 0})),
            "vectors" => indexed(rows.clone()),
            "score_texts" => ndjson(json!({
                "layout_space_id": "visual",
                "dim": DIM,
                "scoring_mode": "cosine",
                "scores": native_scores
            })),
            "embed_text" => text(&request),
            cmd => panic!("unexpected command {cmd}"),
        }
    });

    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root.to_str().unwrap()}));
    session.enrich(3, &items, json!({}));
    let ids: Vec<u64> = (1..=56).collect();

    // Balanced (default ON): toggle appears and videos do not monopolize the top.
    let balanced = session.project(
        4,
        &ids,
        json!({
            "mode": "text_axes",
            "text_axis_x_pos": "concept",
            "even_grid": false
        }),
        false,
    );
    assert_eq!(widget(&balanced, "balance_media").unwrap()["value"], true);
    let mut ranked_bal: Vec<_> = balanced
        .points
        .iter()
        .map(|p| (p.item_id, p.position[0]))
        .collect();
    ranked_bal.sort_by(|a, b| b.1.total_cmp(&a.1));
    let bal_top10_videos = ranked_bal
        .iter()
        .take(10)
        .filter(|(id, _)| *id > 40)
        .count();

    // Unbalanced: videos take almost every spot at the top extreme.
    let raw = session.project(
        5,
        &ids,
        json!({
            "mode": "text_axes",
            "text_axis_x_pos": "concept",
            "even_grid": false,
            "balance_media": false
        }),
        false,
    );
    let mut ranked_raw: Vec<_> = raw
        .points
        .iter()
        .map(|p| (p.item_id, p.position[0]))
        .collect();
    ranked_raw.sort_by(|a, b| b.1.total_cmp(&a.1));
    let raw_top10_videos = ranked_raw
        .iter()
        .take(10)
        .filter(|(id, _)| *id > 40)
        .count();
    assert_eq!(raw_top10_videos, 10, "unbalanced should be 10/10 videos");
    assert!(
        bal_top10_videos <= 4,
        "balanced should stop videos monopolizing top 10, got {bal_top10_videos}"
    );
    session.finish();
}

#[test]
fn text_plane_preserves_pc_z_axis_growth_stability_and_unprojects_xy_plus_z() {
    // First projection enters 2D plane directly with a known preferred space (`pixels`)
    // and Z = pc:0 (no prior pure-text projection!). PCA basis must still fit so Z works
    // and `text_axis_z_source` stays `pc:0`.
    let mut fixture = Fixture::start(&ALL);
    let pc_plane = fixture.project(
        18,
        json!({
            "mode": "text_axes",
            "space": "pixels",
            "text_plane": "tsne_2d",
            "text_axis_z_source": "pc:0",
            "scale": 1.0, "even_grid": false
        }),
        false,
    );
    assert_eq!(
        widget(&pc_plane, "text_axis_z_source").unwrap()["value"],
        "pc:0"
    );
    assert!(
        pc_plane.axis_labels[2]
            .as_deref()
            .is_some_and(|label| label.starts_with("PC1")),
        "expected PC1 Z label, got {:?}",
        pc_plane.axis_labels[2]
    );
    let max_pc_z = pc_plane
        .points
        .iter()
        .map(|p| p.position[2].abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_pc_z > 1.0,
        "PC1 Z axis must be active on first 2D plane projection, got max_z={max_pc_z}"
    );

    // Text Z on a 2D plane freezes calibration on its basis: adding a few items below
    // growth threshold must not move existing immutable items under the same frame_id.
    let text_plane_18 = fixture.project(
        18,
        json!({
            "mode": "text_axes",
            "text_plane": "tsne_2d",
            "text_axis_z_neg": "west",
            "text_axis_z_pos": "east",
            "scale": 1.0, "even_grid": false
        }),
        false,
    );
    let text_plane_21 = fixture.project(
        21,
        json!({
            "mode": "text_axes",
            "text_plane": "tsne_2d",
            "text_axis_z_neg": "west",
            "text_axis_z_pos": "east",
            "scale": 1.0, "even_grid": false
        }),
        false,
    );
    assert_eq!(text_plane_18.frame_id, text_plane_21.frame_id);
    for (before, after) in text_plane_18.points.iter().zip(&text_plane_21.points) {
        assert_eq!(before.item_id, after.item_id);
        assert!(!after.mutable_position);
        assert_near(before.position, after.position);
    }

    // Unprojecting two opposite XY locations on a 2D plane must produce distinct target
    // vectors for BOTH CohortMean and LocalKnn priors (even far from any single item).
    for prior in ["cohort_mean", "local_knn"] {
        let a = fixture.unproject_with_prior(&text_plane_21, [8.0, -6.0, 0.0], Some(prior));
        let b = fixture.unproject_with_prior(&text_plane_21, [-8.0, 5.5, 0.0], Some(prior));
        let ea = a.embedding.unwrap();
        let eb = b.embedding.unwrap();
        assert_eq!(ea.nullspace_prior_used, NullspacePrior::LocalKnn);
        assert_eq!(eb.nullspace_prior_used, NullspacePrior::LocalKnn);
        let ta = ea.target_vector.unwrap();
        let tb = eb.target_vector.unwrap();
        let cos = dot(&ta, &tb);
        assert!(
            cos < 0.85,
            "prior={prior}: opposite XY points on 2D plane must not collapse to identical target (cos={cos})"
        );
    }
    fixture.session.finish();
}

#[test]
fn mixed_media_balancing_keeps_immutable_positions_search_scores_and_raw_embeddings() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("mixed_stable.sock");
    let root = folder.path().join("media");
    fs::create_dir(&root).unwrap();

    let mut items = Vec::new();
    let mut rows = Vec::new();
    let mut raw_by_id: BTreeMap<u64, [f32; DIM]> = BTreeMap::new();
    let mut fitted_coords: BTreeMap<String, [f32; 3]> = BTreeMap::new();
    for i in 0..40usize {
        let id = i as u64 + 1;
        let path = file(&root, &format!("img_{i:02}.png"), &[i as u8]);
        let pstr = path.to_str().unwrap().to_owned();
        let t = (i as f32 - 20.0) * 0.02;
        let vec = unit([1.0, 0.0, t, 0.05 + (i % 5) as f32 * 0.01]);
        items.push(item(
            id,
            &path,
            true,
            RepresentationRole::Primary,
            "image/png",
        ));
        rows.push((pstr.clone(), "image", "visual", None, Some(vec)));
        raw_by_id.insert(id, vec);
        fitted_coords.insert(pstr, [(i as f32 - 20.0) * 0.5, (i % 5) as f32 - 2.0, 0.0]);
    }
    for i in 0..19usize {
        let id = 41 + i as u64;
        let path = file(&root, &format!("vid_{i:02}.mp4"), &[100 + i as u8]);
        let pstr = path.to_str().unwrap().to_owned();
        let t = (i as f32 - 9.0) * 0.02;
        let vec = unit([0.0, 1.0, t, 0.05 + (i % 4) as f32 * 0.01]);
        items.push(item(
            id,
            &path,
            true,
            RepresentationRole::Primary,
            "video/mp4",
        ));
        rows.push((pstr.clone(), "video", "visual", None, Some(vec)));
        raw_by_id.insert(id, vec);
        fitted_coords.insert(pstr, [(i as f32 - 9.0) * 0.5, (i % 4) as f32 - 1.5, 1.0]);
    }
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => {
                let (mut hello, body) = hello_v2();
                hello["capabilities"] = json!([
                    "vectors_stream",
                    "manifold_project",
                    "manifold_2d",
                    "modality_alignment",
                    "exemplar_axis",
                    "search"
                ]);
                (hello, body)
            }
            "status" => ndjson(json!({"indexing": {"state": "idle"}})),
            "index_folders" => ndjson(json!({"state": "idle", "remaining": 0})),
            "vectors" => indexed(rows.clone()),
            "project_manifold" => {
                let req_paths: Vec<String> = request["paths"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_owned())
                    .collect();
                let is_2d = request["method"]
                    .as_str()
                    .is_some_and(|m| m.ends_with("_2d"));
                let coords: Value = if is_2d {
                    json!(req_paths
                        .iter()
                        .map(|p| [fitted_coords[p][0], fitted_coords[p][1]])
                        .collect::<Vec<_>>())
                } else {
                    json!(req_paths
                        .iter()
                        .map(|p| fitted_coords[p])
                        .collect::<Vec<_>>())
                };
                let (mut header, body) = ndjson(json!({
                    "paths": req_paths,
                    "coords": coords,
                    "method": request["method"],
                    "device": "cpu"
                }));
                header["protocol_version"] = json!(2);
                (header, body)
            }
            "embed_text" => {
                let texts = request["texts"].as_array().unwrap();
                let vectors: Vec<[f32; DIM]> = texts
                    .iter()
                    .map(|t| match t.as_str().unwrap() {
                        "video_query" => unit([0.0, 1.0, 0.0, 0.05]),
                        "west" => unit([0.0, 0.0, -1.0, 0.0]),
                        "east" => unit([0.0, 0.0, 1.0, 0.0]),
                        _ => unit([1.0, 0.0, 0.0, 0.0]),
                    })
                    .collect();
                ndjson(json!({
                    "layout_space_id": "visual",
                    "dim": DIM,
                    "vectors": vectors
                }))
            }
            "search" => ndjson(json!({"ok": false, "error": "unsupported"})),
            cmd => panic!("unexpected command {cmd}"),
        }
    });

    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root.to_str().unwrap()}));
    session.enrich(3, &items, json!({}));

    let base_ids: Vec<u64> = (1..=56).collect();
    let plus3_ids: Vec<u64> = (1..=59).collect();
    let hide1_img: Vec<u64> = (2..=56).collect();
    let hide12_vid: Vec<u64> = (1..=44).collect();
    let hide_all_vid: Vec<u64> = (1..=40).collect();

    let positions = |res: &LayoutProjectResult| -> BTreeMap<u64, [f32; 3]> {
        res.points.iter().map(|p| (p.item_id, p.position)).collect()
    };

    // 1. t-SNE 3D, 2D plane + Text Z, PCA 3D, and two-pole Text Axes all keep immutable
    //    items completely pinned when adding 3 videos, hiding 1 image, hiding 12 videos,
    //    or hiding ALL videos (leaving only images) without discarding the fitted manifold.
    let mut seq = 10u64;
    for (expected_prefix, controls) in [
        (
            "t-SNE",
            json!({"mode": "tsne_3d", "scale": 1.0, "even_grid": false}),
        ),
        (
            "t-SNE 2D",
            json!({
                "mode": "text_axes",
                "text_plane": "tsne_2d",
                "text_axis_z_neg": "west",
                "text_axis_z_pos": "east",
                "scale": 1.0, "even_grid": false
            }),
        ),
        (
            "PCA 3D",
            json!({"mode": "pca_3d", "scale": 1.0, "even_grid": false}),
        ),
        (
            "Text Axes",
            json!({"dimensions": "1d", "text_axis_x_neg": "west", "text_axis_x_pos": "east", "scale": 1.0, "even_grid": false}),
        ),
    ] {
        let base = session.project(seq, &base_ids, controls.clone(), false);
        assert!(
            base.summary.starts_with(expected_prefix),
            "expected summary starting with {expected_prefix}, got {}",
            base.summary
        );
        seq += 1;
        let base_pos = positions(&base);
        for subset in [&plus3_ids, &hide1_img, &hide12_vid, &hide_all_vid] {
            let next = session.project(seq, subset, controls.clone(), false);
            seq += 1;
            assert_eq!(next.frame_id, base.frame_id, "controls={controls}");
            for pt in &next.points {
                if let Some(&orig) = base_pos.get(&pt.item_id) {
                    assert!(!pt.mutable_position);
                    assert_near(pt.position, orig);
                }
            }
        }
    }
    // Exactly one fit for tsne_3d and one for tsne_2d — hiding all videos must NOT refit.
    assert_eq!(daemon.calls("project_manifold").len(), 2);

    // 2. Search scores are computed from raw vectors and never change when toggling balance_media.
    let search_bal = session.project(
        seq,
        &base_ids,
        json!({
            "mode": "pca_3d",
            "scale": 1.0, "even_grid": false,
            "query": "video_query",
            "search_mode": "highlight",
            "balance_media": true
        }),
        false,
    );
    seq += 1;
    let search_raw = session.project(
        seq,
        &base_ids,
        json!({
            "mode": "pca_3d",
            "scale": 1.0, "even_grid": false,
            "query": "video_query",
            "search_mode": "highlight",
            "balance_media": false
        }),
        false,
    );
    seq += 1;
    assert_eq!(
        search_bal.scores.as_ref().unwrap().values,
        search_raw.scores.as_ref().unwrap().values,
        "balance_media layout toggle must not alter search scores"
    );

    // 3. `include_neighbor_embeddings` returns each neighbor's raw stored embedding,
    //    never an aligned synthetic vector.
    let video_pt = search_bal.points.iter().find(|p| p.item_id == 45).unwrap();
    session.send_request(
        seq,
        LAYOUT_UNPROJECT,
        json!({
            "layout_id": "embeddings",
            "frame_id": search_bal.frame_id,
            "coord_revision": 1,
            "position_cube": video_pt.position,
            "k": 4,
            "include_embedding": true,
            "include_neighbor_embeddings": true
        }),
    );
    let unproj: LayoutUnprojectResult = session.result(seq);
    let neighbor = unproj
        .neighbors
        .iter()
        .find(|n| n.item_id == 45)
        .expect("video 45 should be its own nearest neighbor");
    let got_emb = neighbor.embedding.as_ref().unwrap();
    for (g, e) in got_emb.iter().zip(&raw_by_id[&45]) {
        assert!(
            (g - e).abs() < 1e-5,
            "neighbor embedding must equal raw stored vector: got {got_emb:?}, expected {:?}",
            raw_by_id[&45]
        );
    }
    session.finish();
}

#[test]
fn daemon_without_modality_alignment_avoids_redundant_refits_and_falls_back_for_exemplars() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("legacy_cap.sock");
    let root = folder.path().join("media");
    fs::create_dir(&root).unwrap();
    let mut items = Vec::new();
    let mut rows = Vec::new();
    let mut coords_map = BTreeMap::new();
    for i in 0..20usize {
        let id = i as u64 + 1;
        let path = file(&root, &format!("img_{i:02}.png"), &[i as u8]);
        let pstr = path.to_str().unwrap().to_owned();
        let vec = unit([1.0, 0.0, (i as f32 - 10.0) * 0.02, 0.05]);
        items.push(item(
            id,
            &path,
            true,
            RepresentationRole::Primary,
            "image/png",
        ));
        rows.push((pstr.clone(), "image", "visual", None, Some(vec)));
        coords_map.insert(pstr, [i as f32 - 10.0, 0.0, 0.0]);
    }
    for i in 0..8usize {
        let id = 21 + i as u64;
        let path = file(&root, &format!("vid_{i:02}.mp4"), &[100 + i as u8]);
        let pstr = path.to_str().unwrap().to_owned();
        let vec = unit([0.0, 1.0, (i as f32 - 4.0) * 0.02, 0.05]);
        items.push(item(
            id,
            &path,
            true,
            RepresentationRole::Primary,
            "video/mp4",
        ));
        rows.push((pstr.clone(), "video", "visual", None, Some(vec)));
        coords_map.insert(pstr, [i as f32 - 4.0, 2.0, 0.0]);
    }
    // Advertises manifold_project + exemplar_axis, but NOT modality_alignment.
    let (mut legacy_hello, legacy_body) = hello_v2();
    legacy_hello["capabilities"] = json!([
        "vectors_stream",
        "manifold_project",
        "exemplar_axis",
        "search"
    ]);
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => (legacy_hello.clone(), legacy_body.clone()),
            "status" => ndjson(json!({"indexing": {"state": "idle"}})),
            "index_folders" => ndjson(json!({"state": "idle", "remaining": 0})),
            "vectors" => indexed(rows.clone()),
            "project_manifold" => {
                let req_paths: Vec<String> = request["paths"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_owned())
                    .collect();
                let coords: Vec<[f32; 3]> = req_paths.iter().map(|p| coords_map[p]).collect();
                let (mut header, body) = ndjson(
                    json!({"paths": req_paths, "coords": coords, "method": "tsne_3d", "device": "cpu"}),
                );
                header["protocol_version"] = json!(2);
                (header, body)
            }
            "exemplar_axis" => {
                panic!("must not call unaligned daemon exemplar_axis when balancing mixed media")
            }
            cmd => panic!("unexpected command {cmd}"),
        }
    });

    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root.to_str().unwrap()}));
    session.enrich(3, &items, json!({}));
    let ids: Vec<u64> = (1..=28).collect();

    // Toggling balance_media must NOT trigger a redundant second project_manifold call.
    session.project(
        4,
        &ids,
        json!({"mode": "tsne_3d", "balance_media": true, "scale": 1.0, "even_grid": false}),
        false,
    );
    session.project(
        5,
        &ids,
        json!({"mode": "tsne_3d", "balance_media": false, "even_grid": false}),
        false,
    );
    assert_eq!(daemon.calls("project_manifold").len(), 1);

    // Exemplar axis with balance_media=true falls back locally to aligned centroid_axis
    // rather than calling the unaligned daemon and shifting the axis mean.
    let ex = session.project(
        6,
        &ids,
        json!({
            "mode": "text_axes",
            "text_axis_x_source": "exemplar",
            "text_axis_x_neg": "img_00.png",
            "text_axis_x_pos": "img_19.png",
            "balance_media": true,
            "even_grid": false
        }),
        false,
    );
    assert!(daemon.calls("exemplar_axis").is_empty());
    let mean_x: f32 = ex.points.iter().map(|p| p.position[0]).sum::<f32>() / ex.points.len() as f32;
    assert!(
        mean_x.abs() < 1.0,
        "aligned centroid_axis should stay centered near 0, got mean_x={mean_x}"
    );
    session.finish();
}

#[test]
fn late_arriving_videos_trigger_modality_refit_on_pca_and_manifolds() {
    let folder = tempfile::tempdir().unwrap();
    let socket = folder.path().join("late_videos.sock");
    let root = folder.path().join("media");
    fs::create_dir(&root).unwrap();

    let mut items = Vec::new();
    let mut rows = Vec::new();
    let mut coords_map = BTreeMap::new();
    for i in 0..40usize {
        let id = i as u64 + 1;
        let path = file(&root, &format!("img_{i:02}.png"), &[i as u8]);
        let pstr = path.to_str().unwrap().to_owned();
        let t = (i as f32 - 20.0) * 0.02;
        let vec = unit([1.0, 0.0, t, 0.05 + (i % 5) as f32 * 0.01]);
        items.push(item(
            id,
            &path,
            true,
            RepresentationRole::Primary,
            "image/png",
        ));
        rows.push((pstr.clone(), "image", "visual", None, Some(vec)));
        coords_map.insert(pstr, [(i as f32 - 20.0) * 0.5, (i % 5) as f32 - 2.0, 0.0]);
    }
    for i in 0..19usize {
        let id = 41 + i as u64;
        let path = file(&root, &format!("vid_{i:02}.mp4"), &[100 + i as u8]);
        let pstr = path.to_str().unwrap().to_owned();
        let t = (i as f32 - 9.0) * 0.02;
        let vec = unit([0.0, 1.0, t, 0.05 + (i % 4) as f32 * 0.01]);
        items.push(item(
            id,
            &path,
            true,
            RepresentationRole::Primary,
            "video/mp4",
        ));
        rows.push((pstr.clone(), "video", "visual", None, Some(vec)));
        coords_map.insert(pstr, [(i as f32 - 9.0) * 0.5, (i % 4) as f32 - 1.5, 0.5]);
    }
    let daemon = Mock::start(&socket, move |request| {
        match request["cmd"].as_str().unwrap() {
            "hello" => {
                let (mut hello, body) = hello_v2();
                hello["capabilities"] =
                    json!(["vectors_stream", "manifold_project", "modality_alignment"]);
                (hello, body)
            }
            "status" => ndjson(json!({"indexing": {"state": "idle"}})),
            "index_folders" => ndjson(json!({"state": "idle", "remaining": 0})),
            "vectors" => indexed(rows.clone()),
            "project_manifold" => {
                let req_paths: Vec<String> = request["paths"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_owned())
                    .collect();
                let coords: Vec<[f32; 3]> = req_paths.iter().map(|p| coords_map[p]).collect();
                let (mut header, body) = ndjson(json!({
                    "paths": req_paths,
                    "coords": coords,
                    "method": "tsne_3d",
                    "device": "cpu"
                }));
                header["protocol_version"] = json!(2);
                (header, body)
            }
            cmd => panic!("unexpected command {cmd}"),
        }
    });

    let centroid_gap = |res: &LayoutProjectResult| -> f32 {
        let mean = |pred: fn(u64) -> bool| -> [f32; 3] {
            let mut sum = [0.0_f32; 3];
            let mut n = 0.0_f32;
            for pt in &res.points {
                if pred(pt.item_id) {
                    for (dst, coord) in sum.iter_mut().zip(pt.position) {
                        *dst += coord;
                    }
                    n += 1.0;
                }
            }
            sum.map(|v| v / n)
        };
        let a = mean(|id| id <= 40);
        let b = mean(|id| id > 40);
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };

    let mut session = Session::start();
    session.configure(&socket, json!({"roots": root.to_str().unwrap()}));
    session.enrich(3, &items, json!({}));

    let imgs_only: Vec<u64> = (1..=40).collect();
    let imgs_plus_1_vid: Vec<u64> = (1..=41).collect();
    let imgs_plus_3_vids: Vec<u64> = (1..=43).collect();
    let all_59: Vec<u64> = (1..=59).collect();

    // 1. Reference balanced vs unbalanced PCA 3D gap on all 59 items together.
    let unbal = session.project(
        10,
        &all_59,
        json!({"mode": "pca_3d", "balance_media": false, "even_grid": false}),
        false,
    );
    let gap_unbal = centroid_gap(&unbal);
    let fresh_bal = session.project(
        11,
        &all_59,
        json!({"mode": "pca_3d", "balance_media": true, "scale": 1.0, "even_grid": false}),
        false,
    );
    let gap_fresh_bal = centroid_gap(&fresh_bal);
    assert!(
        gap_fresh_bal < gap_unbal * 0.75,
        "fresh balanced gap {gap_fresh_bal} should be much smaller than unbalanced {gap_unbal}"
    );

    // 2. Fit PCA 3D on 40 images alone, then add 19 videos (total 59 < 1.5x40 = 60).
    //    Per-kind growth must trigger a refit matching a fresh balanced fit on all 59 items.
    let mut seq = 12u64;
    let project_cat = |session: &mut Session,
                       seq: &mut u64,
                       cat: &str,
                       ids: &[u64],
                       controls: Value|
     -> LayoutProjectResult {
        let id = *seq;
        *seq += 1;
        session.send_request(
            id,
            LAYOUT_PROJECT,
            json!({
                "layout_id": "embeddings", "item_ids": ids, "control_values": controls,
                "offset": 0, "limit": 100, "catalog_id": cat, "catalog_complete": true
            }),
        );
        session.result(id)
    };
    let pca_ctrl =
        json!({"mode": "pca_3d", "balance_media": true, "scale": 1.0, "even_grid": false});
    let pca_0 = project_cat(
        &mut session,
        &mut seq,
        "late-0",
        &imgs_only,
        pca_ctrl.clone(),
    );
    let pca_0_grown = project_cat(&mut session, &mut seq, "late-0", &all_59, pca_ctrl.clone());
    assert_ne!(pca_0_grown.frame_id, pca_0.frame_id);
    assert!(
        (centroid_gap(&pca_0_grown) - gap_fresh_bal).abs() < 1e-3,
        "0 -> 19 videos must match fresh balanced fit: got {} vs fresh={gap_fresh_bal} (unbal={gap_unbal})",
        centroid_gap(&pca_0_grown)
    );

    // 3. Fit PCA 3D on 40 images + 3 videos, then add 16 more videos (total 59 < 1.5x43).
    let pca_3 = project_cat(
        &mut session,
        &mut seq,
        "late-3",
        &imgs_plus_3_vids,
        pca_ctrl.clone(),
    );
    let pca_3_grown = project_cat(&mut session, &mut seq, "late-3", &all_59, pca_ctrl);
    assert_ne!(pca_3_grown.frame_id, pca_3.frame_id);
    assert!(
        (centroid_gap(&pca_3_grown) - gap_fresh_bal).abs() < 1e-3,
        "3 -> 19 videos must match fresh balanced fit: got {} vs fresh={gap_fresh_bal} (unbal={gap_unbal})",
        centroid_gap(&pca_3_grown)
    );

    // 4. Fit t-SNE 3D on 40 images + 1 video, then add 18 more videos (total 59 < 1.5x41).
    //    Manifold must refit on all 59 items AND unproject must use Manifold.aligner.
    let tsne_ctrl =
        json!({"mode": "tsne_3d", "balance_media": true, "scale": 1.0, "even_grid": false});
    let tsne_1 = project_cat(
        &mut session,
        &mut seq,
        "late-tsne",
        &imgs_plus_1_vid,
        tsne_ctrl.clone(),
    );
    assert_eq!(daemon.calls("project_manifold").len(), 1);
    let tsne_59 = project_cat(&mut session, &mut seq, "late-tsne", &all_59, tsne_ctrl);
    assert_eq!(
        daemon.calls("project_manifold").len(),
        2,
        "1 -> 19 videos must trigger manifold refit"
    );
    assert_ne!(tsne_59.frame_id, tsne_1.frame_id);

    // Unprojecting on video 45 in full 3D t-SNE must use Manifold.aligner (aligned toward
    // the image reference axis [1, 0, ...]), even though no PCA fit was run on 59 items.
    let vid_pt = tsne_59.points.iter().find(|p| p.item_id == 45).unwrap();
    let unproj_id = seq;
    session.send_request(
        unproj_id,
        LAYOUT_UNPROJECT,
        json!({
            "layout_id": "embeddings",
            "frame_id": tsne_59.frame_id,
            "coord_revision": 1,
            "position_cube": vid_pt.position,
            "k": 4,
            "include_embedding": true
        }),
    );
    let unproj: LayoutUnprojectResult = session.result(unproj_id);
    let target = unproj.embedding.unwrap().target_vector.unwrap();
    assert!(
        target[0] > 0.6,
        "full 3D manifold unproject should use Manifold.aligner (aligned toward image axis), got {target:?}"
    );

    // 5. Near-equal counts (12 img + 12 vid) adding 10 alternating items one by one
    //    must NOT flip-flop refits in PCA 3D or t-SNE 3D.
    let mut seq = unproj_id + 1;
    let equal_ids = |imgs: usize, vids: usize| -> Vec<u64> {
        (1..=imgs as u64).chain(41..=(40 + vids as u64)).collect()
    };
    let tsne_calls_before = daemon.calls("project_manifold").len();
    for (cat, ctrl) in [
        (
            "alt-pca",
            json!({"mode": "pca_3d", "balance_media": true, "scale": 1.0, "even_grid": false}),
        ),
        (
            "alt-tsne",
            json!({"mode": "tsne_3d", "balance_media": true, "scale": 1.0, "even_grid": false}),
        ),
    ] {
        let base = project_cat(
            &mut session,
            &mut seq,
            cat,
            &equal_ids(12, 12),
            ctrl.clone(),
        );
        let base_pos: BTreeMap<u64, [f32; 3]> = base
            .points
            .iter()
            .map(|p| (p.item_id, p.position))
            .collect();
        for step in 1..=10usize {
            let ids = equal_ids(12 + step / 2, 12 + step.div_ceil(2));
            let next = project_cat(&mut session, &mut seq, cat, &ids, ctrl.clone());
            assert_eq!(next.frame_id, base.frame_id, "{cat} step {step}");
            for pt in &next.points {
                if let Some(&orig) = base_pos.get(&pt.item_id) {
                    assert_near(pt.position, orig);
                }
            }
        }
    }
    assert_eq!(
        daemon.calls("project_manifold").len(),
        tsne_calls_before + 1
    );

    // 6. Alternating between a 40-image filtered view and a smaller 10-image + 5-video
    //    filtered view under the same catalog must NOT refit in turns.
    let small_mixed: Vec<u64> = (1..=10).chain(41..=45).collect();
    let tsne_calls_before = daemon.calls("project_manifold").len();
    for (cat, ctrl) in [
        (
            "filt-pca",
            json!({"mode": "pca_3d", "balance_media": true, "scale": 1.0, "even_grid": false}),
        ),
        (
            "filt-tsne",
            json!({"mode": "tsne_3d", "balance_media": true, "scale": 1.0, "even_grid": false}),
        ),
    ] {
        let base = project_cat(&mut session, &mut seq, cat, &imgs_only, ctrl.clone());
        let base_pos: BTreeMap<u64, [f32; 3]> = base
            .points
            .iter()
            .map(|p| (p.item_id, p.position))
            .collect();
        for round in 0..6 {
            let ids = if round % 2 == 0 {
                &small_mixed
            } else {
                &imgs_only
            };
            let next = project_cat(&mut session, &mut seq, cat, ids, ctrl.clone());
            assert_eq!(next.frame_id, base.frame_id, "{cat} round {round}");
            for pt in &next.points {
                if let Some(&orig) = base_pos.get(&pt.item_id) {
                    assert_near(pt.position, orig);
                }
            }
        }
    }
    assert_eq!(
        daemon.calls("project_manifold").len(),
        tsne_calls_before + 1
    );
    session.finish();
}

#[test]
fn default_cards_and_live_edit_policy_preserve_fitted_layout() {
    let mut fixture = Fixture::start(&ALL);
    let first = fixture.project(ITEMS, json!({}), false);
    let axes = &first.sections[0];
    assert!(axes.get("submit_action").is_none());
    for id in ["mode", "text_plane", "apply_axes"] {
        assert!(widget(&first, id).is_none());
    }
    let ids: Vec<_> = axes["children"]
        .as_array()
        .unwrap()
        .iter()
        .map(|child| child["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        &ids[..7],
        [
            "dimensions_row",
            "x_axis",
            "y_axis",
            "z_axis",
            "text_instruction",
            "sampler",
            "tsne_perplexity"
        ]
    );
    assert_eq!(widget(&first, "dimensions").unwrap()["value"], "3d");
    assert_eq!(widget(&first, "sampler").unwrap()["value"], "tsne");
    for (choice, label) in widget(&first, "sampler").unwrap()["options"]
        .as_array()
        .unwrap()
        .iter()
        .zip(["t-SNE", "UMAP", "PaCMAP", "PCA"])
    {
        assert_eq!(choice["label"], label);
    }
    for axis in ["x", "y", "z"] {
        assert_eq!(
            widget(&first, &format!("text_axis_{axis}_source")).unwrap()["value"],
            "text"
        );
    }
    let check = |result: &LayoutProjectResult, mode: &str| {
        for id in [
            "text_axis_x_pos",
            "text_axis_x_neg",
            "text_axis_y_pos",
            "text_axis_y_neg",
            "text_axis_z_neg",
            "text_axis_z_pos",
            "text_instruction",
        ] {
            let field = widget(result, id).unwrap();
            assert_eq!(field["commit_mode"], mode);
            assert_eq!(field["submits"], true);
            assert_eq!(field["submit_on_enter"], true);
        }
    };
    check(&first, "blur_or_idle");
    let root = Path::new(&fixture.paths[0]).parent().unwrap().to_owned();
    let hello_count = fixture.daemon.calls("hello").len();
    for (rev, mode) in ["blur", "keypress", "enter", "blur_or_idle"]
        .into_iter()
        .enumerate()
    {
        let id = fixture.id();
        fixture.session.send_request(id, PLUGIN_CONFIGURE, json!({
            "config_rev": rev+2,
            "settings": {"socket_path": fixture.socket, "device": "cpu", "roots": root, "axis_apply_mode": mode}
        }));
        fixture.session.result::<Value>(id);
        let cached = fixture.unproject(&first, first.points[3].position);
        assert_eq!(cached.neighbors[0].item_id, first.points[3].item_id);
        let again = fixture.project(ITEMS, json!({}), false);
        check(&again, mode);
        assert_eq!(again.frame_id, first.frame_id);
        assert_eq!(again.points, first.points);
    }
    assert_eq!(fixture.daemon.calls("project_manifold").len(), 1);
    assert_eq!(fixture.daemon.calls("hello").len(), hello_count);
    fixture.session.finish();
}

#[test]
fn dimensions_drop_hidden_inputs_and_fill_only_active_slots() {
    let mut fixture = Fixture::start(&ALL);
    for (dim, count) in [("1d", 1), ("2d", 2), ("3d", 3)] {
        for grid in [false, true] {
            let mut controls = json!({"dimensions": dim, "even_grid": grid, "scale": 1.0});
            if count < 3 {
                controls["text_axis_z_pos"] = json!("ignored");
            }
            if count < 2 {
                controls["text_axis_y_source"] = json!("pc:999");
            }
            let layout = fixture.project(ITEMS, controls, false);
            assert!(layout.summary.starts_with(&format!("t-SNE {count}D")));
            assert!(layout.axis_pole_labels.is_none());
            for (axis, card) in ["x_axis", "y_axis", "z_axis"].iter().enumerate() {
                assert_eq!(widget(&layout, card).is_some(), axis < count);
                if axis >= count {
                    assert_eq!(layout.axis_labels[axis], None);
                }
            }
            for (i, point) in layout.points.iter().enumerate() {
                assert!(point.position[count..].iter().all(|&v| v == 0.0));
                let mut expected = fitted(i);
                expected[count..].fill(0.0);
                assert_near(point.metric_position.unwrap_or(point.position), expected);
            }
        }
    }
    assert!(fixture.daemon.calls("embed_text").is_empty());
    let methods: Vec<_> = fixture
        .daemon
        .calls("project_manifold")
        .iter()
        .map(|call| call.body["method"].clone())
        .collect();
    assert_eq!(methods, ["tsne_2d", "tsne_3d"]);
    let partial = fixture.project(
        ITEMS,
        json!({
            "dimensions": "2d", "text_axis_x_neg": "west", "text_axis_x_pos": "east",
            "even_grid": false, "scale": 1.0
        }),
        false,
    );
    assert_eq!(partial.axis_labels[1].as_deref(), Some("t-SNE 1"));
    for (i, p) in partial.points.iter().enumerate() {
        assert_eq!(p.position[1..], [fitted(i)[0], 0.0]);
    }
    let saved_plane = fixture.project(
        ITEMS,
        json!({"layout":"text_axes","text_plane":"tsne_2d","x_pos":"hidden"}),
        false,
    );
    assert_eq!(widget(&saved_plane, "dimensions").unwrap()["value"], "2d");
    assert!(saved_plane.points.iter().all(|p| p.position[2] == 0.0));
    let mixed = fixture.project(
        ITEMS,
        json!({
            "sampler":"tsne", "text_axis_x_neg":"west", "text_axis_x_pos":"east",
            "text_axis_z_source":"pc:1", "even_grid":false, "scale":1.0
        }),
        false,
    );
    let point = &mixed.points[5];
    assert_eq!(point.position[1], fitted(5)[0]);
    let inverse = fixture.unproject(&mixed, point.position).embedding.unwrap();
    assert_eq!(inverse.nullspace_prior_used, NullspacePrior::LocalKnn);
    assert_eq!(inverse.axis_poles[0].axis, 0);
    assert!(inverse.target_vector.unwrap().iter().all(|v| v.is_finite()));
    assert!(inverse.reprojection_error_cube.is_finite());
    let pca = fixture.project(
        ITEMS,
        json!({"sampler": "pca", "text_axis_x_source": "pc:0"}),
        false,
    );
    for (axis, label) in pca.axis_labels.iter().enumerate() {
        assert!(label
            .as_deref()
            .unwrap()
            .starts_with(&format!("PC{}", axis + 1)));
    }
    fixture.session.finish();
}

#[test]
fn permuting_the_custom_axis_preserves_manifold_neighbors_and_inverse_error() {
    let mut fixture = Fixture::start(&ALL);
    let mut reference: Option<(Vec<f32>, f32)> = None;
    for (letter, axes) in [("x", [0, 1, 2]), ("y", [1, 0, 2]), ("z", [2, 0, 1])] {
        let mut controls = json!({"sampler":"tsne", "scale":1.0, "even_grid":false});
        controls[format!("text_axis_{letter}_neg")] = json!("west");
        controls[format!("text_axis_{letter}_pos")] = json!("east");
        let layout = fixture.project(ITEMS, controls, false);
        for (i, point) in layout.points.iter().enumerate() {
            let [_, a, b] = axes.map(|axis| point.position[axis]);
            assert_eq!([a, b], fitted(i)[..2]);
        }
        let mut position = [0.0; 3];
        position[axes[1]] = 8.0;
        position[axes[2]] = -5.0;
        let embedding = fixture
            .unproject_with_prior(&layout, position, Some("cohort_mean"))
            .embedding
            .unwrap();
        assert_eq!(embedding.nullspace_prior_used, NullspacePrior::LocalKnn);
        assert_eq!(embedding.axis_poles[0].axis, axes[0] as u8);
        let target = embedding.target_vector.unwrap();
        let error = embedding.reprojection_error_cube;
        if let Some((ref vector, expected)) = reference {
            assert!(dot(&target, vector) > 0.99999);
            assert!((error - expected).abs() < 1e-5);
        } else {
            reference = Some((target, error));
        }
    }
    assert_eq!(fixture.daemon.calls("project_manifold").len(), 1);
    fixture.session.finish();
}

#[test]
fn grid_toggle_and_user_scale_control_session_auto_scaling() {
    let mut fixture = Fixture::start(&ALL);
    let project = |fixture: &mut Fixture,
                   session: u64,
                   sampler: &str,
                   scale: f64,
                   grid: bool,
                   action: &str| {
        fixture.request(
            ITEMS,
            json!({"session": session, "activated": action,
            "control_values": {"sampler": sampler, "scale": scale, "even_grid": grid}}),
        )
    };
    let value =
        |layout: &LayoutProjectResult| widget(layout, "scale").unwrap()["value"].as_f64().unwrap();
    let automatic = project(&mut fixture, 1, "tsne", 7.0, false, "even_grid");
    assert_eq!(value(&automatic), 1.2);
    let other = project(&mut fixture, 2, "umap", 1.2, false, "sampler");
    assert_eq!(value(&other), 1.2);
    let changed = project(&mut fixture, 1, "umap", 1.2, false, "sampler");
    assert_eq!(value(&changed), 2.5);
    assert_ne!(changed.frame_id, other.frame_id);
    assert_near(changed.points[0].position, fitted(0).map(|v| v * 1.25));
    let fixed = project(&mut fixture, 1, "umap", 2.5, false, "scale");
    assert_eq!(fixed.frame_id, changed.frame_id);
    let held = project(&mut fixture, 1, "tsne", 2.5, false, "sampler");
    assert_eq!(value(&held), 2.5);
    let large = project(&mut fixture, 1, "tsne", 51.2, false, "scale");
    assert_eq!(value(&large), 51.2);
    assert_eq!(widget(&large, "scale").unwrap()["maximum"], 52.0);
    let grid = project(&mut fixture, 1, "tsne", 51.2, true, "even_grid");
    assert_eq!(value(&grid), 1.0);
    assert_eq!(grid.points[0].metric_position, Some(fitted(0)));
    fixture.session.finish();
}

/// The host only overlays stored values for widgets that still exist.
fn replay_controls(layout: &LayoutProjectResult, stored: &Value) -> Value {
    let panel = ControlPanel {
        widgets: serde_json::from_value(json!([{
            "kind": "sections", "id": "plugin", "sections": layout.sections
        }]))
        .unwrap(),
        ..Default::default()
    };
    let mut values = json!(panel.values());
    for (key, value) in stored.as_object().unwrap() {
        if let Some(current) = values.get_mut(key) {
            *current = value.clone();
        }
    }
    values
}

#[test]
fn replayed_scale_preserves_auto_and_grid_defaults_until_a_slider_edit() {
    let mut fixture = Fixture::start(&ALL);
    let mut stored = json!({"scale": 7.0});
    let mut layout = fixture.project(ITEMS, stored.clone(), false);
    for (key, value, expected) in [
        ("even_grid", json!(false), 1.2),
        ("sampler", json!("umap"), 2.5),
        ("scale", json!(3.5), 3.5),
        ("sampler", json!("tsne"), 3.5),
        ("even_grid", json!(true), 1.0),
        ("sampler", json!("umap"), 1.0),
        ("scale", json!(2.0), 2.0),
    ] {
        stored[key] = value;
        let controls = replay_controls(&layout, &stored);
        let next = fixture.request(ITEMS, json!({"activated": key, "control_values": controls}));
        assert_eq!(next.error, None);
        assert_eq!(
            widget(&next, "scale").unwrap()["value"],
            expected,
            "{stored}"
        );
        if expected == 2.5 {
            assert_near(next.points[0].position, fitted(0).map(|v| v * 1.25));
        }
        if expected == 2.0 {
            for (doubled, original) in next.points.iter().zip(&layout.points) {
                assert_near(doubled.position, original.position.map(|v| 2.0 * v));
            }
        }
        layout = next;
    }
    fixture.session.finish();
}

#[test]
fn replayed_legacy_plane_poles_stay_hidden_until_edited() {
    let mut fixture = Fixture::start(&ALL);
    let stored = json!({"mode":"text_axes", "text_plane":"tsne_2d", "text_axis_x_pos":"east"});
    let saved = fixture.project(ITEMS, stored.clone(), false);
    let controls = replay_controls(&saved, &stored);
    assert_eq!(controls["sampler"], "tsne");
    assert!(controls.get("mode").is_none() && controls.get("text_plane").is_none());
    assert_eq!(controls["text_axis_x_pos"], "east");
    let replay = fixture.project(ITEMS, controls, false);
    for layout in [&saved, &replay] {
        assert_eq!(widget(layout, "text_axis_x_pos").unwrap()["value"], "");
        assert_eq!(layout.axis_labels[0].as_deref(), Some("t-SNE 1"));
    }
    assert!(fixture.daemon.calls("embed_text").is_empty());
    let edited = fixture.request(
        ITEMS,
        json!({
            "activated": "text_axis_x_pos", "control_values": replay_controls(&replay, &stored)
        }),
    );
    assert_eq!(edited.error, None);
    assert_eq!(widget(&edited, "text_axis_x_pos").unwrap()["value"], "east");
    assert!(edited.axis_pole_labels.is_some());
    fixture.session.finish();
}

#[test]
fn unprojection_rejects_offsets_from_dropped_manifold_axes() {
    let mut fixture = Fixture::start(&ALL);
    for grid in [false, true] {
        for dimensions in ["1d", "2d"] {
            let frame = fixture.project(
                ITEMS,
                json!({
                    "dimensions": dimensions, "sampler": "tsne", "even_grid": grid, "scale": 1.0
                }),
                false,
            );
            let [x, y, _] = frame.points[0].position;
            for axis in (if dimensions == "1d" { 1 } else { 2 })..3 {
                for offset in [1_000_000.0, 0.76] {
                    let mut at = [x, y, 0.0];
                    at[axis] = offset;
                    let inverse = fixture.unproject(&frame, at).embedding.unwrap();
                    assert!(inverse.out_of_hull, "{dimensions} grid={grid} at {at:?}");
                    assert!(inverse.reprojection_error_cube >= offset, "{inverse:?}");
                }
            }
        }
    }
    fixture.session.finish();
}

#[test]
fn right_click_axis_actions_toggle_exclusions_and_examples_over_rpc() {
    let mut fixture = Fixture::start(&ALL);

    // Static catalog advertises all 9 actions, all hidden until an active axis reveals them.
    let list_id = fixture.id();
    fixture
        .session
        .send_request(list_id, ACTION_LIST, json!({}));
    let list: ActionListResult = fixture.session.result(list_id);
    assert_eq!(list.actions.len(), 9);
    assert!(list.actions.iter().all(|action| action.hidden));

    let item1_key = format!("fs:{}", fixture.paths[0]);
    let item2_key = format!("fs:{}", fixture.paths[1]);

    // Default manifold layout keeps all axis actions hidden.
    let _default_frame = fixture.project(ITEMS, json!({"sampler": "tsne"}), false);
    let state_id = fixture.id();
    fixture.session.send_request(
        state_id,
        ACTION_STATE,
        json!({
            "item_key": &item2_key,
            "item_id": 2,
            "active_layout_id": "embeddings",
        }),
    );
    let state_default: ActionListResult = fixture.session.result(state_id);
    assert!(state_default.actions.iter().all(|action| action.hidden));

    // Activate X as Text ("east") and Y as Examples ("01.png").
    let controls = json!({
        "text_axis_x_source": "text",
        "text_axis_x_pos": "east",
        "text_axis_y_source": "exemplar",
        "text_axis_y_pos": "01.png",
        "even_grid": false,
        "scale": 1.0,
    });
    let before = fixture.project(ITEMS, controls, false);
    // Exclusion field stays hidden in the panel while empty.
    assert!(widget(&before, "text_axis_x_exclude").is_none());

    // Live state reveals only X exclusion and Y example toggles.
    let state_id = fixture.id();
    fixture.session.send_request(
        state_id,
        ACTION_STATE,
        json!({
            "item_key": &item2_key,
            "item_id": 2,
            "active_layout_id": "embeddings",
        }),
    );
    let state: ActionListResult = fixture.session.result(state_id);
    let visible: Vec<&str> = state
        .actions
        .iter()
        .filter(|action| !action.hidden)
        .map(|action| action.id.as_str())
        .collect();
    assert_eq!(
        visible,
        ["exclude_axis_x", "example_axis_y_pos", "example_axis_y_neg"]
    );
    let exclude_desc = state
        .actions
        .iter()
        .find(|action| action.id == "exclude_axis_x")
        .unwrap();
    assert_eq!(exclude_desc.value.as_deref(), Some("false"));

    // Execute Exclude from X on item 2 -> emits PatchLayoutControls with "01.png".
    let exec_id = fixture.id();
    fixture.session.send_request(
        exec_id,
        ACTION_EXECUTE,
        json!({
            "action_id": "exclude_axis_x",
            "job_id": "job-exclude-1",
            "item_keys": [&item2_key],
            "item_ids": [2],
            "active_layout_id": "embeddings",
        }),
    );
    let exec_res: ActionExecuteResult = fixture.session.result(exec_id);
    let patch_values = match &exec_res.effects[0] {
        spatial_sdk::api::TypedEffect::PatchLayoutControls { layout_id, values } => {
            assert_eq!(layout_id, "embeddings");
            values.clone()
        }
        other => panic!("expected PatchLayoutControls, got {other:?}"),
    };
    assert_eq!(
        patch_values.get("text_axis_x_exclude"),
        Some(&spatial_sdk::api::ControlValue::Text("01.png".to_owned()))
    );

    // Apply the patch to the next layout projection -> panel reveals exclusion field
    // and orthogonalizes X against item 2's embedding.
    let after = fixture.project(
        ITEMS,
        json!({
            "text_axis_x_source": "text",
            "text_axis_x_pos": "east",
            "text_axis_x_exclude": "01.png",
            "text_axis_y_source": "exemplar",
            "text_axis_y_pos": "01.png",
            "even_grid": false,
            "scale": 1.0,
        }),
        false,
    );
    assert_eq!(
        widget(&after, "text_axis_x_exclude").unwrap()["value"],
        "01.png"
    );
    assert!(
        after.points[1].position[0] < before.points[1].position[0] - 0.1,
        "excluding item 2 should drop its X coordinate: before={} after={}",
        before.points[1].position[0],
        after.points[1].position[0],
    );

    // Live state now reports exclude_axis_x as checked for item 2.
    let state_after_id = fixture.id();
    fixture.session.send_request(
        state_after_id,
        ACTION_STATE,
        json!({
            "item_key": &item2_key,
            "item_id": 2,
            "active_layout_id": "embeddings",
        }),
    );
    let state_after: ActionListResult = fixture.session.result(state_after_id);
    let exclude_after = state_after
        .actions
        .iter()
        .find(|action| action.id == "exclude_axis_x")
        .unwrap();
    assert!(!exclude_after.hidden);
    assert_eq!(exclude_after.value.as_deref(), Some("true"));

    // Executing example_axis_y_pos on item 1 appends "00.png" to "01.png".
    let exec_ex_id = fixture.id();
    fixture.session.send_request(
        exec_ex_id,
        ACTION_EXECUTE,
        json!({
            "action_id": "example_axis_y_pos",
            "job_id": "job-example-1",
            "item_keys": [&item1_key],
            "item_ids": [1],
            "active_layout_id": "embeddings",
        }),
    );
    let exec_ex_res: ActionExecuteResult = fixture.session.result(exec_ex_id);
    match &exec_ex_res.effects[0] {
        spatial_sdk::api::TypedEffect::PatchLayoutControls { layout_id, values } => {
            assert_eq!(layout_id, "embeddings");
            assert_eq!(
                values.get("text_axis_y_pos"),
                Some(&spatial_sdk::api::ControlValue::Text(
                    "01.png, 00.png".to_owned()
                ))
            );
        }
        other => panic!("expected PatchLayoutControls, got {other:?}"),
    }

    fixture.session.finish();
}

#[test]
fn grid_order_keeps_projection_metadata_and_fences_continuations() {
    let mut fixture = Fixture::start(&ALL);
    let default = fixture.project(ITEMS, json!({}), false);
    let control = widget(&default, "grid_order").unwrap();
    assert_eq!(control["value"], "projection");
    assert_eq!(control["persist"], "view");
    assert_eq!(control["submits"], true);
    assert_eq!(control["options"][1]["label"], "Tight neighbors");
    for order in ["projection", "unknown"] {
        let grid = fixture.project(ITEMS, json!({"grid_order":order}), false);
        assert_eq!(grid.points, default.points);
        assert_eq!(grid.frame_id, default.frame_id);
    }
    let tight = fixture.project(ITEMS, json!({"grid_order":"tight_neighbors"}), false);
    assert_ne!(tight.frame_id, default.frame_id);
    let stat = tight
        .stats
        .iter()
        .find(|s| s.label == "Order optimizes embedding similarity")
        .unwrap();
    assert!(stat.value.starts_with("mean cosine distance ") && stat.value.contains(" → "));
    let cells = |result: &LayoutProjectResult| {
        result
            .points
            .iter()
            .map(|p| p.position.map(f32::to_bits))
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(cells(&tight), cells(&default));
    for (a, b) in tight.points.iter().zip(&default.points) {
        assert_eq!(a.item_id, b.item_id);
        assert_eq!(a.metric_position, b.metric_position);
        assert_eq!(a.coordinate_labels, b.coordinate_labels);
    }
    let off = fixture.project(
        ITEMS,
        json!({"even_grid":false,"grid_order":"tight_neighbors"}),
        false,
    );
    let disabled_order = widget(&off, "grid_order").unwrap();
    assert_eq!(disabled_order["disabled"], true);
    assert_eq!(disabled_order["value"], "tight_neighbors");
    assert_eq!(
        off.frame_id,
        fixture
            .project(ITEMS, json!({"even_grid":false}), false)
            .frame_id
    );
    let mut page = |offset, order| {
        fixture.request(
            ITEMS,
            json!({
                "session": 7, "projection_seq": 17, "offset": offset, "limit": 5,
                "control_values": {"grid_order": order}
            }),
        )
    };
    let first = page(0, "tight_neighbors");
    let second = page(5, "tight_neighbors");
    assert_eq!(first.frame_id, second.frame_id);
    assert_eq!(second.points, tight.points[5..10]);
    let changed = page(5, "projection");
    assert_ne!(changed.frame_id, first.frame_id);
    assert_eq!(changed.points, default.points[5..10]);
}

#[test]
fn tight_neighbors_preserves_placed_search_ranks_and_limits_text_and_search_drift() {
    let mut fixture = Fixture::start(&ALL);
    let mut controls = json!({
        "mode": "text_axes", "text_axis_x_neg": "west", "text_axis_x_pos": "east",
        "query": "east", "search_mode": "place", "scale": 1.0
    });
    let projection = fixture.project(ITEMS, controls.clone(), false);
    controls["grid_order"] = json!("tight_neighbors");
    let tight = fixture.project(ITEMS, controls, false);
    assert!(tight.scores.as_ref().unwrap().places);
    assert_eq!(projection.scores, tight.scores);
    assert_eq!(projection.axis_labels, tight.axis_labels);
    assert_eq!(projection.points.len(), tight.points.len());
    assert!(widget(&tight, "grid_order_stats").is_some());
    for (a, b) in projection.points.iter().zip(&tight.points) {
        assert_eq!(a.item_id, b.item_id);
        assert_eq!(a.coordinate_labels, b.coordinate_labels);
        assert_eq!(a.metric_position, b.metric_position);
        for (axis, steps) in [1., 2., 1.].into_iter().enumerate() {
            assert!((a.position[axis] - b.position[axis]).abs() <= 1.25 * steps);
        }
    }
}

impl Fixture {
    fn target(&mut self, method: &str, params: Value) -> TargetSessionInfo {
        let id = self.id();
        self.session.send_request(id, method, params);
        self.session.result(id)
    }

    fn edit(&mut self, info: &TargetSessionInfo, sampler: &str) -> TargetSessionInfo {
        self.target(
            TARGET_UPDATE_AXES,
            json!(TargetUpdateAxes {
                target_id: info.target_id.clone(),
                frame_revision: info.frame_revision,
                axes: TargetAxes {
                    sampler: sampler.into(),
                    ..info.axes.clone()
                },
                ..Default::default()
            }),
        )
    }

    fn poll_fit(&mut self, pending: &TargetSessionInfo) -> Result<TargetSessionInfo, String> {
        self.session.poll_fit(pending, &mut self.next)
    }
}

#[test]
fn target_cold_fit_polls_without_blocking_scoring_and_replays_without_refit() {
    let mut f = Fixture::start(&ALL);
    let layout = f.project(ITEMS, json!({"sampler":"pca"}), false);
    let _owner = spatial_plugin_embeddings::TargetOwner::new(f._folder.path(), "async").unwrap();
    let mut open = TargetOpenParams {
        target_id: "async".into(),
        frame_id: layout.frame_id,
        item_id: 1,
        ..Default::default()
    };
    let initial = f.target(TARGET_OPEN, json!(open));
    assert_eq!(
        initial
            .samplers
            .iter()
            .map(|s| s.value.as_str())
            .collect::<Vec<_>>(),
        ["t-SNE", "UMAP", "PaCMAP", "PCA"]
    );
    assert_eq!(initial.samplers[1].state, SamplerState::NeedsFit);
    assert_eq!(initial.samplers[3].state, SamplerState::Ready);
    assert_eq!(
        initial.display.as_ref().unwrap().resultant,
        DisplayCoord::Zero
    );
    f.is_busy.store(true, Ordering::Relaxed);
    let started = f.edit(&initial, "UMAP");
    let fit = started.fit.as_ref().unwrap();
    assert_eq!(fit.expected_frame_revision, 2);
    assert_eq!(started.frame_revision, 1);
    assert_eq!(started.axes, initial.axes);
    assert!(
        matches!(&started.samplers[1].state, SamplerState::Fitting { fit_id, .. } if fit_id == &fit.fit_id)
    );
    let id = f.id();
    f.session.send_request(
        id,
        TARGET_SET,
        json!(TargetSet {
            target_id: open.target_id.clone(),
            revision: 1,
            force: 1.,
            directions: vec![TargetDirectionSpec {
                id: 8,
                frame_revision: 1,
                direction_xyz: [0., 2., 0.],
                weight: 1.
            }],
            ..Default::default()
        }),
    );
    let state: TargetStateSummary = f.session.result(id);
    assert_eq!(
        state.display.unwrap().directions[0],
        (8, DisplayCoord::Available([0., 1., 0.]))
    );
    let id = f.id();
    f.session.send_request(
        id,
        TARGET_SCORE,
        json!(TargetScore {
            target_id: open.target_id.clone(),
            target_revision: 1,
            candidates: vec![ScoreCandidateInput {
                digest: "test".into(),
                staged_path: f.paths[0].clone()
            }]
        }),
    );
    assert_eq!(f.session.result::<Vec<CandidateScore>>(id).len(), 1);
    let polling = f.target(
        TARGET_FIT,
        json!(TargetFit {
            target_id: open.target_id.clone(),
            fit_id: fit.fit_id.clone(),
            ..Default::default()
        }),
    );
    assert!(polling.fit.unwrap().elapsed_ms >= fit.elapsed_ms);
    assert_eq!(polling.target_revision, 1);
    f.is_busy.store(false, Ordering::Relaxed);
    let accepted = f.poll_fit(&started).unwrap();
    assert_eq!((accepted.frame_revision, accepted.target_revision), (2, 1));
    assert_eq!(accepted.samplers[1].state, SamplerState::Ready);
    assert_eq!(accepted.recipe.directions, state.recipe.directions);
    let display = accepted.display.as_ref().unwrap();
    assert_eq!((display.frame_revision, display.target_revision), (2, 1));
    assert_eq!(display.directions.len(), 1);
    assert_eq!(accepted.neighbors.len(), ITEMS - 1);
    for (before, after) in initial.neighbors.iter().zip(&accepted.neighbors) {
        assert_eq!(before.key, after.key);
        assert_eq!(before.distance, after.distance);
        let index = after.key.parse::<usize>().unwrap() - 1;
        let expected = f64::from(dot(&visual(0), &visual(index)))
            .clamp(-1., 1.)
            .acos();
        assert!((before.distance - expected).abs() < 1e-5);
    }
    let calls = f.daemon.calls("project_manifold");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].body["paths"], json!(f.paths));
    assert_eq!(calls[0].body["params"]["n_neighbors"], ITEMS - 1);
    assert_eq!(calls[0].body["force_refit"], false);
    open.replay = Some(accepted.recipe.clone());
    f.session.finish();
    let mut restored = Session::with_data(f._folder.path());
    restored.configure(&f.socket, json!({}));
    restored.send_request(3, TARGET_OPEN, json!(open));
    let replay: TargetSessionInfo = restored.result(3);
    assert_eq!(replay.display, accepted.display);
    assert_eq!(replay.neighbors, accepted.neighbors);
    assert_eq!(replay.recipe, accepted.recipe);
    assert_eq!(replay.samplers[1].state, SamplerState::Ready);
    assert_eq!(f.daemon.calls("project_manifold").len(), 1);
    // Even before the new worker has contacted the daemon, the pinned paths
    // and two-dimensional capability still describe the next cold fit.
    f.session = restored;
    let mut mixed = replay;
    mixed.axes.y_pos = "north".into();
    let pending = f.edit(&mixed, "t-SNE");
    let fitted = f.poll_fit(&pending).unwrap();
    assert_eq!(fitted.axes.titles, ["t-SNE 1", " → north", "t-SNE 2"]);
    let calls = f.daemon.calls("project_manifold");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1].body["method"], "tsne_2d");
    assert_eq!(calls[1].body["paths"], json!(f.paths));
    assert_eq!(
        calls[1].body["params"]["perplexity"],
        (ITEMS - 1) as f64 / 3.
    );
    f.session.finish();
}

#[test]
fn target_cancellation_failure_and_exact_catalog_reuse() {
    let mut f = Fixture::start(&ALL);
    f.project(ITEMS, json!({"sampler":"pacmap"}), false);
    f.project(ITEMS, json!({"sampler":"umap","umap_neighbors":12}), false);
    let layout = f.project(ITEMS, json!({"sampler":"pca"}), false);
    let initial = f.target(
        TARGET_OPEN,
        json!(TargetOpenParams {
            target_id: "cancel".into(),
            frame_id: layout.frame_id,
            item_id: 1,
            ..Default::default()
        }),
    );
    assert_eq!(initial.samplers[2].state, SamplerState::Ready);
    assert_eq!(initial.samplers[1].state, SamplerState::NeedsFit);
    let accepted = f.edit(&initial, "PaCMAP");
    assert_eq!(accepted.frame_revision, 2);
    assert!(accepted.fit.is_none());
    assert_eq!(f.daemon.calls("project_manifold").len(), 2);
    f.is_busy.store(true, Ordering::Relaxed);
    let first = f.edit(&accepted, "UMAP");
    let second = f.edit(&accepted, "t-SNE");
    assert_ne!(first.fit, second.fit);
    let cancelled = f.edit(&accepted, "PaCMAP");
    assert_eq!(cancelled.frame_revision, 2);
    assert!(cancelled.fit.is_none());
    assert_eq!(cancelled.axes, accepted.axes);
    f.is_busy.store(false, Ordering::Relaxed);
    assert!(f.poll_fit(&first).unwrap_err().contains("Stale"));
    assert!(f.poll_fit(&second).unwrap_err().contains("Stale"));
    f.broken
        .lock()
        .unwrap()
        .insert("project_manifold", remote_error("failed", "fit failed"));
    // A cancelled 3D fit can still win the race to populate its basis.
    let mut mixed = cancelled.clone();
    mixed.axes.x_pos = "east".into();
    let failed = f.edit(&mixed, "UMAP");
    assert!(f.poll_fit(&failed).unwrap_err().contains("fit failed"));
    let next = f.edit(&cancelled, "PCA");
    assert_eq!(next.frame_revision, 3);
    assert_eq!(next.recipe.frames[1], accepted.axes);
    f.session.finish();
}

#[test]
fn target_reselecting_accepted_sampler_with_changed_poles_starts_cold_pca() {
    let mut f = Fixture::start(&ALL);
    let layout = f.project(ITEMS, json!({"sampler": "pca"}), false);
    let mut initial = f.target(
        TARGET_OPEN,
        json!(TargetOpenParams {
            target_id: "poles".into(),
            frame_id: layout.frame_id,
            item_id: 1,
            ..Default::default()
        }),
    );
    f.is_busy.store(true, Ordering::Relaxed);
    let old = f.edit(&initial, "UMAP");
    initial.axes.y_pos = "north".into();
    let pending = f.edit(&initial, "PCA");
    f.is_busy.store(false, Ordering::Relaxed);
    assert!(f.poll_fit(&old).unwrap_err().contains("Stale"));
    assert_eq!(pending.fit.as_ref().unwrap().sampler, "PCA");
    assert_eq!(pending.frame_revision, 1);
    let accepted = f.poll_fit(&pending).unwrap();
    assert_eq!(accepted.frame_revision, 2);
    assert_eq!(accepted.axes.y_pos, "north");
    assert_eq!(accepted.axes.titles, ["PC 1", " → north", "PC 2"]);
    assert_eq!(accepted.samplers[3].state, SamplerState::Ready);
    f.session.finish();
}

#[test]
fn target_cold_pca_is_pollable_while_the_previous_frame_can_still_score() {
    let mut f = Fixture::start(&ALL);
    let layout = f.project(ITEMS, json!({"sampler":"umap", "umap_neighbors":12}), false);
    let initial = f.target(
        TARGET_OPEN,
        json!(TargetOpenParams {
            target_id: "cold-pca".into(),
            frame_id: layout.frame_id,
            item_id: 1,
            ..Default::default()
        }),
    );
    assert_eq!(initial.axes.sampler, "UMAP");
    assert_eq!(initial.samplers[3].state, SamplerState::NeedsFit);
    // The catalog used non-default parameters, so even its own sampler is cold.
    assert_eq!(initial.samplers[1].state, SamplerState::NeedsFit);
    // Hold the worker in pole resolution after fitting the new PCA basis.
    let mut edit = initial.clone();
    edit.axes.z_pos = "held pole".into();
    f.is_busy.store(true, Ordering::Relaxed);
    let pending = f.edit(&edit, "PCA");
    let until = Instant::now() + WAIT;
    while f.daemon.calls("embed_text").is_empty() {
        assert!(Instant::now() < until);
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(pending.fit.as_ref().unwrap().expected_frame_revision, 2);
    assert_eq!(pending.axes, initial.axes);
    let id = f.id();
    f.session.send_request(
        id,
        TARGET_SET,
        json!(TargetSet {
            target_id: initial.target_id.clone(),
            revision: 1,
            force: 1.,
            ..Default::default()
        }),
    );
    let state: TargetStateSummary = f.session.result(id);
    assert_eq!(state.recipe.frames, initial.recipe.frames);
    let id = f.id();
    f.session.send_request(
        id,
        TARGET_SCORE,
        json!(TargetScore {
            target_id: initial.target_id.clone(),
            target_revision: 1,
            candidates: vec![ScoreCandidateInput {
                digest: "test".into(),
                staged_path: f.paths[0].clone(),
            }],
        }),
    );
    assert_eq!(f.session.result::<Vec<CandidateScore>>(id).len(), 1);
    let polling = f.target(
        TARGET_FIT,
        json!(TargetFit {
            target_id: initial.target_id.clone(),
            fit_id: pending.fit.as_ref().unwrap().fit_id.clone(),
            ..Default::default()
        }),
    );
    assert!(polling.fit.is_some());
    f.is_busy.store(false, Ordering::Relaxed);
    let accepted = f.poll_fit(&pending).unwrap();
    assert_eq!((accepted.frame_revision, accepted.target_revision), (2, 1));
    assert_eq!(accepted.axes.titles, ["PC 1", "PC 2", " → held pole"]);
    assert_eq!(accepted.samplers[3].state, SamplerState::Ready);
    assert_eq!(f.daemon.calls("project_manifold").len(), 1);
    f.session.finish();
}

#[test]
fn target_does_not_cache_a_pca_fit_from_an_earlier_catalog_subset() {
    let mut f = Fixture::start(&ALL);
    f.project(20, json!({"sampler": "pca"}), false);
    let layout = f.project(ITEMS, json!({"sampler": "pca"}), false);
    let initial = f.target(
        TARGET_OPEN,
        json!(TargetOpenParams {
            target_id: "subset".into(),
            frame_id: layout.frame_id,
            item_id: 1,
            ..Default::default()
        }),
    );
    assert_eq!(initial.axes.sampler, "PCA");
    assert_eq!(initial.samplers[3].state, SamplerState::NeedsFit);
    let pending = f.edit(&initial, "PCA");
    let cancelled = f.target(
        TARGET_FIT,
        json!(TargetFit {
            target_id: initial.target_id.clone(),
            ..Default::default()
        }),
    );
    assert!(cancelled.fit.is_none());
    assert_eq!(cancelled.recipe, initial.recipe);
    assert!(f.poll_fit(&pending).unwrap_err().contains("Stale"));
    f.session.finish();
}

#[test]
fn target_fit_cancels_while_worker_score_is_in_flight() {
    let mut f = Fixture::start(&ALL);
    let layout = f.project(ITEMS, json!({"sampler": "pca"}), false);
    let initial = f.target(
        TARGET_OPEN,
        json!(TargetOpenParams {
            target_id: "cancel-while-scoring".into(),
            frame_id: layout.frame_id,
            item_id: 1,
            ..Default::default()
        }),
    );
    let score_calls = f.daemon.calls("embed_paths").len();
    f.is_busy.store(true, Ordering::Relaxed);
    f.hold_embed_paths.store(true, Ordering::Relaxed);
    assert!(f.edit(&initial, "UMAP").fit.is_some());
    let score_id = f.id();
    f.session.send_request(
        score_id,
        TARGET_SCORE,
        json!(TargetScore {
            target_id: initial.target_id.clone(),
            target_revision: initial.target_revision,
            candidates: vec![ScoreCandidateInput {
                digest: "blocked-score".into(),
                staged_path: f.paths[0].clone(),
            }],
        }),
    );
    let deadline = Instant::now() + WAIT;
    while f.daemon.calls("embed_paths").len() == score_calls {
        if Instant::now() >= deadline {
            f.is_busy.store(false, Ordering::Relaxed);
            f.hold_embed_paths.store(false, Ordering::Relaxed);
            panic!("score request did not reach daemon");
        }
        thread::sleep(Duration::from_millis(5));
    }
    let cancel_id = f.id();
    f.session.send_request(
        cancel_id,
        TARGET_FIT,
        json!(TargetFit {
            target_id: initial.target_id,
            fit_id: String::new(),
            ..Default::default()
        }),
    );
    let mut socket = f.session.host.try_clone().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let replies = thread::spawn(move || {
        let (mut scored, mut cancelled) = (false, false);
        while !scored || !cancelled {
            let frame = read_frame(&mut socket, None).unwrap().unwrap();
            if let RpcMessage::Response(response) = frame.decode_json_rpc().unwrap() {
                if response.id == RpcId::Number(cancel_id) {
                    assert!(response.error.is_none(), "{response:?}");
                    tx.send(()).unwrap();
                    cancelled = true;
                }
                scored |= response.id == RpcId::Number(score_id);
            }
        }
    });
    let prompt = rx.recv_timeout(Duration::from_millis(400));
    f.is_busy.store(false, Ordering::Relaxed);
    f.hold_embed_paths.store(false, Ordering::Relaxed);
    replies.join().unwrap();
    f.session.finish();
    assert_eq!(
        prompt,
        Ok(()),
        "fit cancel must complete promptly even while scoring holds the session mutex"
    );
}

impl Fixture {
    /// Sends a request that makes the daemon load its model, and checks that
    /// one that needs the query lock is answered while it loads. Returns the
    /// request's id and its answer, if that came before the model did.
    fn during_a_model_load(&mut self, method: &str, params: Value) -> (u64, Option<RpcResponse>) {
        self.is_busy.store(true, Ordering::Relaxed);
        let before = self.daemon.calls("embed_text").len();
        let id = self.id();
        self.session.send_request(id, method, params);
        let until = Instant::now() + Duration::from_secs(20);
        while self.daemon.calls("embed_text").len() == before {
            assert!(Instant::now() < until, "{method} asked for no text");
            thread::sleep(Duration::from_millis(5));
        }
        let probe = self.id();
        self.session.send_request(
            probe,
            ENRICH_BATCH,
            json!({
                "enricher_id": "embeddings", "session": 77, "request_id": probe, "items": [],
                "control_values": {"query": "unread"}, "cache_only": true
            }),
        );
        let mut early = None;
        loop {
            match self.session.next() {
                RpcMessage::Response(reply) if reply.id == RpcId::Number(probe) => {
                    assert_eq!(reply.error, None);
                    return (id, early);
                }
                RpcMessage::Response(reply) => {
                    assert_eq!(reply.id, RpcId::Number(id));
                    early = Some(reply);
                }
                RpcMessage::Notification(_) => {}
                other => panic!("unexpected message {other:?}"),
            }
        }
    }

    /// The answer to a request of [`Self::during_a_model_load`], for which
    /// the model has now loaded.
    fn loaded<T: DeserializeOwned>(&mut self, (id, early): (u64, Option<RpcResponse>)) -> T {
        self.is_busy.store(false, Ordering::Relaxed);
        let reply = early.unwrap_or_else(|| self.session.response(id));
        assert_eq!(reply.error, None);
        serde_json::from_value(reply.result.unwrap()).unwrap()
    }
}

#[test]
fn an_enrichment_holds_no_query_lock_while_the_model_loads() {
    let mut f = Fixture::start(&ALL);
    f.session.host.set_read_timeout(Some(5 * WAIT)).unwrap();
    let seed = item(
        1,
        Path::new(&f.paths[0]),
        true,
        RepresentationRole::Primary,
        "image/png",
    );
    let mut request_id = 1000;
    let mut search = || {
        request_id += 1;
        json!({
            "enricher_id": "embeddings", "request_id": request_id, "items": [seed],
            "control_values": {"query": "cold search"}
        })
    };
    let waiting = f.during_a_model_load(ENRICH_BATCH, search());
    let mut batch: EnrichBatchResult = f.loaded(waiting);
    // The host asks again for an item that waits.
    while batch.results[0].background_pending {
        assert_eq!(
            batch.results[0].state,
            Some(EnricherItemState::Pending),
            "{batch:?}"
        );
        let id = f.id();
        f.session.send_request(id, ENRICH_BATCH, search());
        batch = f.session.result(id);
    }
    assert!(batch.results[0].scores.contains_key("similarity"));
    f.session.finish();
}

/// An axis that the daemon scored, whose prompt has no vector yet.
fn scored_axis(prompt: &str) -> Value {
    json!({"mode": "text_axes", "text_axis_x_pos": prompt})
}

#[test]
fn an_unprojection_holds_no_query_lock_while_the_model_loads() {
    let mut f = Fixture::start(&ALL);
    f.session.host.set_read_timeout(Some(5 * WAIT)).unwrap();
    let frame = f.project(ITEMS, scored_axis("cold scored"), false);
    let waiting = f.during_a_model_load(
        LAYOUT_UNPROJECT,
        json!({
            "layout_id": "embeddings", "frame_id": frame.frame_id, "coord_revision": 1,
            "position_cube": [0.0, 0.0, 0.0], "k": 4, "include_embedding": true
        }),
    );
    f.loaded::<LayoutUnprojectResult>(waiting);
    f.session.finish();
}

#[test]
fn a_target_holds_no_query_lock_while_the_model_loads() {
    let mut f = Fixture::start(&ALL);
    f.session.host.set_read_timeout(Some(5 * WAIT)).unwrap();
    let frame = f.project(ITEMS, scored_axis("cold scored"), false);
    let waiting = f.during_a_model_load(
        TARGET_OPEN,
        json!(TargetOpenParams {
            target_id: "cold".into(),
            frame_id: frame.frame_id,
            item_id: 1,
            ..Default::default()
        }),
    );
    let mut target: TargetSessionInfo = f.loaded(waiting);

    // New poles come from a fit that the viewer polls, first with a new basis
    // and then on the one it left.
    for (pole, title) in [
        ("cold north", " → cold north"),
        ("cold east", " → cold east"),
    ] {
        let mut axes = target.axes.clone();
        axes.sampler = "PCA".into();
        axes.y_pos = pole.into();
        let update = json!(TargetUpdateAxes {
            target_id: "cold".into(),
            frame_revision: target.frame_revision,
            axes,
            ..Default::default()
        });
        let waiting = f.during_a_model_load(TARGET_UPDATE_AXES, update);
        let updated: TargetSessionInfo = f.loaded(waiting);
        let revision = target.frame_revision + 1;
        target = if updated.fit.is_some() {
            f.poll_fit(&updated).unwrap()
        } else {
            updated
        };
        assert_eq!(target.frame_revision, revision);
        assert_eq!(target.axes.titles[1], title);
    }
    f.session.finish();
}
