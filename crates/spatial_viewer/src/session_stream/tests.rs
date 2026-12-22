use super::*;
use crate::folders::{FolderKey, ManualPlacement};
use crate::{
    catalog_load::{
        apply_control_submit_requests,
        tests::{catalog_app, test_snapshot},
    },
    effects::absolute_test_path,
    image_loading::make_test_resident,
    manual_spacing::SelectionState,
    tests::test_scene,
};
use spatial_api::{ControlValue, ControlValues, PointStatus, SourceEntry, ViewKeyInput};
use spatial_viewer_ui::StartMenuState;
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    time::Instant,
};

fn pending_demand(state: &ImageLoadingState) -> usize {
    state.pending_demand(
        None,
        &spatial_viewer_ui::NavigationSettings::new(1.0, 1.0),
        &Default::default(),
    )
}

fn session() -> SessionStreamTask {
    SessionStreamTask::from_health(
        HealthResponse {
            status: "ok".to_owned(),
            capabilities: advertise_capabilities(),
        },
        Some(512),
    )
    .unwrap()
}

fn snapshot(epoch: u64, revision: u64, points: &[(usize, [f32; 3])]) -> CatalogStreamEvent {
    let mut catalog = test_snapshot(points, false);
    for point in &mut catalog.projection.points {
        point.point_key = Some(format!("key-{}", point.image_id));
    }
    catalog.projection.score_label = Some("Stream scores".to_owned());
    CatalogStreamEvent::Snapshot {
        panel: ControlPanel {
            revision: 10,
            summary: "Stream panel".into(),
            ..default()
        },
        projection: Box::new(catalog.projection),
        complete: false,
        roots: Vec::new(),
        session_id: Some("session-1".to_owned()),
        stream_epoch: epoch,
        coord_revision: revision,
        trajectories: Vec::new(),
        applied_submit_seq: 0,
        submit_rejections: Vec::new(),
        view_key: None,
    }
}

fn delta(epoch: u64, revision: u64) -> CatalogStreamEvent {
    CatalogStreamEvent::Delta {
        session_id: "session-1".to_owned(),
        stream_epoch: epoch,
        coord_revision: revision,
        upserts: Vec::new(),
        removals: Vec::new(),
        total: None,
        complete: None,
        panel: None,
        score_label: None,
        trajectories: None,
        applied_submit_seq: 0,
        submit_rejections: Vec::new(),
    }
}

fn added_point(id: usize) -> ProjectionPoint {
    let CatalogStreamEvent::Snapshot { mut projection, .. } =
        snapshot(1, 1, &[(id, [id as f32, 0.0, 0.0])])
    else {
        unreachable!()
    };
    projection.points.remove(0)
}

fn upsert(point: ProjectionPoint) -> CatalogStreamEvent {
    let mut event = delta(1, 1);
    if let CatalogStreamEvent::Delta { upserts, .. } = &mut event {
        upserts.push(point);
    }
    event
}

fn activity(epoch: u64, seq: u64, busy: bool, target: Option<u32>) -> CatalogStreamEvent {
    CatalogStreamEvent::Activity {
        session_id: "session-1".to_owned(),
        stream_epoch: epoch,
        seq,
        busy_local_gpu: busy,
        local_gpu_shared: true,
        evict_to_mib: target,
        active_jobs: u32::from(busy),
        message: None,
        tasks: None,
    }
}

fn session_app() -> App {
    let (mut app, _, _finite_stream) = catalog_app();
    app.world_mut().resource_mut::<CatalogLoadTask>().stop();
    app.insert_resource(ArrangementStore::in_memory())
        .init_resource::<ViewSettings>()
        .init_resource::<ViewerNotices>()
        .init_resource::<TrajectoryPaths>()
        .init_resource::<CameraFlight>()
        .init_resource::<SessionHudState>()
        .add_systems(
            Update,
            poll_session_stream.before(crate::folders::apply_folder_changes),
        );
    app
}

fn install_test_stream(app: &mut App) -> crossbeam_channel::Sender<StreamUpdate> {
    let mut session = session();
    let send = connect_test_stream(&mut session);
    session.source_request = Some(ProjectionRequest::new(10));
    app.insert_resource(session);
    send
}

fn connect_test_stream(session: &mut SessionStreamTask) -> crossbeam_channel::Sender<StreamUpdate> {
    let (send, updates) = bounded(32);
    session.stream = Some(StreamConnection {
        load_cancel: Arc::default(),
        cancel: CancelToken::new(),
        updates,
    });
    send
}

fn send(send: &crossbeam_channel::Sender<StreamUpdate>, event: CatalogStreamEvent) {
    send.send(StreamUpdate::Event(Box::new(event))).unwrap();
}

/// The panel the host sends while a plugin's layout is on its way, with the
/// plugin's own section as `children`.
fn host_panel(revision: u64, children: serde_json::Value) -> ControlPanel {
    let mut sections = vec![serde_json::json!({
        "id": "__view", "label": "View", "children": [{
            "kind": "select", "id": "__layout", "label": "Layout", "value": "shapes::shape",
            "options": [{"value": "shapes::shape", "label": "Shape"}], "submits": true
        }]
    })];
    if children
        .as_array()
        .is_some_and(|children| !children.is_empty())
    {
        sections.push(serde_json::json!({
            "id": "shapes::section", "label": "shapes", "children": children
        }));
    }
    serde_json::from_value(serde_json::json!({
        "revision": revision,
        "widgets": [{"kind": "sections", "id": "__host_panel", "sections": sections}]
    }))
    .expect("test panel parses")
}

fn radius_slider(value: f64) -> serde_json::Value {
    serde_json::json!([{
        "kind": "slider", "id": "shapes::radius", "label": "Radius", "value": value,
        "minimum": 0.0, "maximum": 100.0, "step": 1.0, "submits": true
    }])
}

fn panel_delta(panel: Option<ControlPanel>, settled: Option<bool>) -> CatalogStreamEvent {
    let mut event = delta(1, 1);
    if let CatalogStreamEvent::Delta {
        panel: sent,
        complete,
        ..
    } = &mut event
    {
        *sent = panel;
        *complete = settled;
    }
    event
}

/// An app started with `--control`, and the sender of its stream.
fn startup_control_app(initial: &[(&str, f64)]) -> (App, crossbeam_channel::Sender<StreamUpdate>) {
    let mut app = session_app();
    let sender = install_test_stream(&mut app);
    app.insert_resource(ControlPanelState::new(
        initial
            .iter()
            .map(|(id, value)| ((*id).to_owned(), spatial_api::ControlValue::Number(*value)))
            .collect(),
    ));
    (app, sender)
}

/// What the panel shows for the radius, and the error it shows, after `event`.
fn shown_after(
    app: &mut App,
    sender: &crossbeam_channel::Sender<StreamUpdate>,
    event: CatalogStreamEvent,
) -> (Option<f64>, Option<String>) {
    send(sender, event);
    app.update();
    let controls = app.world().resource::<ControlPanelState>();
    let radius = match controls.value("shapes::radius") {
        Some(spatial_api::ControlValue::Number(value)) => Some(*value),
        _ => None,
    };
    (radius, controls.last_error.clone())
}

fn startup_snapshot(panel: ControlPanel, settled: bool) -> CatalogStreamEvent {
    let mut event = snapshot(1, 1, &[]);
    if let CatalogStreamEvent::Snapshot {
        panel: sent,
        complete,
        ..
    } = &mut event
    {
        *sent = panel;
        *complete = settled;
    }
    event
}

#[test]
fn startup_controls_wait_for_the_plugin_panel() {
    let (mut app, sender) = startup_control_app(&[("shapes::radius", 40.0), ("shapes::nope", 1.0)]);
    let none = serde_json::json!([]);
    let starting = serde_json::json!([
        {"kind": "info", "id": "shapes::__status", "label": "Plugin status", "value": "Starting"}
    ]);

    for (event, stage) in [
        (startup_snapshot(host_panel(1, starting), false), "starting"),
        (panel_delta(Some(host_panel(2, none)), None), "waiting"),
    ] {
        assert_eq!(
            shown_after(&mut app, &sender, event).1,
            None,
            "no warning while {stage}"
        );
    }

    let (radius, error) = shown_after(
        &mut app,
        &sender,
        panel_delta(Some(host_panel(3, radius_slider(10.0))), Some(true)),
    );
    assert_eq!(radius, Some(40.0), "the requested value shows");
    assert_eq!(error.as_deref(), Some("Unknown --control: shapes::nope"));

    // The server owns the value from here on, and the warning is not repeated.
    let (radius, error) = shown_after(
        &mut app,
        &sender,
        panel_delta(Some(host_panel(4, radius_slider(10.0))), Some(true)),
    );
    assert_eq!((radius, error), (Some(10.0), None));
}

#[test]
fn unknown_startup_controls_are_reported_when_the_load_settles_without_a_panel() {
    let (mut app, sender) = startup_control_app(&[("shapes::nope", 1.0)]);
    let panel = host_panel(1, radius_slider(10.0));
    assert_eq!(
        shown_after(&mut app, &sender, startup_snapshot(panel, false)).1,
        None
    );

    let settled = panel_delta(None, Some(true));
    assert_eq!(
        shown_after(&mut app, &sender, settled).1.as_deref(),
        Some("Unknown --control: shapes::nope")
    );
}

#[test]
fn a_cleared_scene_keeps_startup_controls_waiting_and_reapplies_none() {
    let (mut app, sender) = startup_control_app(&[("shapes::radius", 40.0)]);
    let clear = |app: &mut App| {
        let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
        session.reset_session();
        session.reset_scene = true;
        app.update();
        let controls = app.world().resource::<ControlPanelState>();
        assert_eq!(controls.last_error, None, "nothing is known yet");
    };

    clear(&mut app);
    let panel = host_panel(1, radius_slider(10.0));
    let shown = shown_after(&mut app, &sender, startup_snapshot(panel, true));
    assert_eq!(shown, (Some(40.0), None));

    // A later load starts from what the server was sent, not from startup.
    clear(&mut app);
    let panel = host_panel(2, radius_slider(70.0));
    let shown = shown_after(&mut app, &sender, startup_snapshot(panel, true));
    assert_eq!(shown, (Some(70.0), None));
}

#[test]
fn forced_load_replaces_the_current_session_even_with_identical_sources() {
    let mut session = session();
    let client = SpatialApiClient::new("http://127.0.0.1:1");
    let request = ProjectionRequest::new(10).with_sources(vec![source_entry("same", "/fixtures")]);
    session.source_request = Some(request.clone());
    session.frame = Some(SessionFrame {
        id: "session-1".into(),
        epoch: 2,
        coord_revision: 3,
    });
    session.start(
        client,
        ProjectionRequest {
            force_reload: true,
            ..request
        },
        None,
    );

    assert!(session.frame.is_none());
    assert!(session.reset_scene);
    let sent = session.source_request.as_ref().unwrap();
    assert!(sent.force_reload);
    assert_eq!(sent.session_id.as_deref(), Some("session-1"));
    assert_eq!(sent.stream_epoch, 2);
    session.stop();
}

#[test]
fn stop_before_the_first_baseline_cancels_the_new_host_session() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let (posted, requested) = bounded(1);
    let (send_baseline, stopped) = bounded(1);
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let (route, _) = read_request(&mut stream);
        assert!(route.starts_with("POST /catalog/stream"));
        posted.send(()).unwrap();
        stopped.recv_timeout(Duration::from_secs(2)).unwrap();
        write_stream(&mut stream, &[snapshot(1, 1, &[])], false);
        assert!(listener.set_nonblocking(true).is_ok());
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut cancel = loop {
            match listener.accept() {
                Ok((socket, _)) => break socket,
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("cancel request did not arrive: {error}"),
            }
        };
        // On Windows the accepted socket keeps the listener's non-blocking mode.
        cancel.set_nonblocking(false).unwrap();
        let (route, body) = read_request(&mut cancel);
        assert!(route.starts_with("POST /catalog/cancel"));
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap()["session_id"],
            "session-1"
        );
        reply(&mut cancel, "200 OK", "{}");
    });

    let mut session = session();
    session
        .capabilities
        .insert(CAPABILITY_SESSION_LOAD_CONTROL.into());
    session.start(client.clone(), ProjectionRequest::new(10), None);
    requested.recv_timeout(Duration::from_secs(2)).unwrap();
    session.stop_loading(&client);
    send_baseline.send(()).unwrap();
    server.join().unwrap();
    assert!(session.stopped);
}

#[test]
fn initial_baseline_keeps_stop_available_while_progressive_points_arrive() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .capabilities
        .insert(CAPABILITY_SESSION_LOAD_CONTROL.into());
    app.world_mut().resource_mut::<StartMenuState>().loading = true;

    send(&stream, snapshot(1, 1, &[]));
    app.update();
    assert!(app.world().resource::<StartMenuState>().loading);

    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    send(
        &stream,
        CatalogStreamEvent::Progress {
            message: "Fetching page 2".into(),
            source: Some("fixture".into()),
            count: Some(1),
        },
    );
    app.update();
    assert_eq!(
        app.world()
            .resource::<ExplorerScene>()
            .projection
            .points
            .len(),
        1
    );
    let menu = app.world().resource::<StartMenuState>();
    assert!(menu.loading);
    assert_eq!(menu.status, "Fetching page 2");

    let mut settled = delta(1, 1);
    if let CatalogStreamEvent::Delta { complete, .. } = &mut settled {
        *complete = Some(true);
    }
    send(&stream, settled);
    app.update();
    assert!(!app.world().resource::<StartMenuState>().loading);
}

#[test]
fn source_error_stays_visible_when_the_load_settles() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .capabilities
        .insert(CAPABILITY_SESSION_LOAD_CONTROL.into());
    app.world_mut().resource_mut::<StartMenuState>().loading = true;
    send(&stream, snapshot(1, 1, &[]));
    send(
        &stream,
        CatalogStreamEvent::Error {
            message: "Fixture ingest failed".into(),
            source: Some("fixture".into()),
        },
    );
    let mut settled = delta(1, 1);
    if let CatalogStreamEvent::Delta { complete, .. } = &mut settled {
        *complete = Some(true);
    }
    send(&stream, settled);
    app.update();
    let menu = app.world().resource::<StartMenuState>();
    assert!(!menu.loading);
    assert_eq!(menu.status, "Fixture ingest failed");
}

#[test]
fn capabilities_gate_session_mode_and_allow_rootless_startup() {
    for capabilities in [vec![], vec![CAPABILITY_ROOTLESS.to_owned()]] {
        assert!(SessionStreamTask::from_health(
            HealthResponse {
                status: "ok".to_owned(),
                capabilities,
            },
            Some(512)
        )
        .is_none());
    }
    let mut app = App::new();
    let mut menu = StartMenuState::default();
    assert!(!menu.has_sources());
    menu.rootless = session().rootless();
    assert!(menu.has_sources());
    app.insert_resource(menu)
        .init_resource::<crate::catalog_load::RestoredCatalog>()
        .init_resource::<PauseMenuState>()
        .add_systems(Update, crate::catalog_load::restore_last_catalog);
    app.update();
    assert!(app
        .world_mut()
        .resource_mut::<StartMenuState>()
        .take_load_request());
    app.update();
    assert!(!app
        .world_mut()
        .resource_mut::<StartMenuState>()
        .take_load_request());
}

#[test]
fn promotion_and_resync_keep_resident_siblings_and_release_only_removed_assets() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let mut first = snapshot(1, 1, &[(1, [0.0; 3]), (2, [1.0; 3]), (3, [2.0; 3])]);
    if let CatalogStreamEvent::Snapshot { projection, .. } = &mut first {
        projection.points[2].path.clear();
        projection.points[2].status = PointStatus::Queued;
    }
    send(&stream, first);
    send(&stream, activity(1, 5, true, Some(128)));
    app.update();
    let points = app.world().resource::<ExplorerScene>().image_points.clone();
    assert_eq!(points[2].point_key.as_deref(), Some("key-3"));
    assert_eq!(points[2].status, PointStatus::Queued);
    assert!(points[2].is_decodable());
    assert!(
        points[2]
            .tile
            .as_ref()
            .and_then(crate::kind_tile::TileFace::status_card)
            .is_some(),
        "queued reactive point should render as a procedural StatusCard billboard"
    );
    let (keep, keep_texture) = make_test_resident(app.world_mut(), points[0].clone());
    let (remove, remove_texture) = make_test_resident(app.world_mut(), points[1].clone());
    let mut promote = delta(1, 1);
    if let CatalogStreamEvent::Delta {
        upserts,
        score_label,
        complete,
        ..
    } = &mut promote
    {
        let CatalogStreamEvent::Snapshot { mut projection, .. } = snapshot(1, 1, &[(3, [3.0; 3])])
        else {
            unreachable!()
        };
        upserts.append(&mut projection.points);
        *score_label = Some(None);
        *complete = Some(true);
    }
    send(&stream, promote);
    app.update();
    let state = app.world().resource::<ImageLoadingState>();
    assert_eq!(state.loaded_entity(1), Some(keep));
    assert_eq!(state.loaded_entity(2), Some(remove));
    assert_eq!(pending_demand(state), 1);
    assert_eq!(
        app.world()
            .resource::<ExplorerScene>()
            .projection
            .score_label,
        None
    );

    send(&stream, snapshot(2, 1, &[(1, [0.0; 3]), (3, [3.0; 3])]));
    send(&stream, activity(2, 1, false, None));
    send(&stream, activity(1, 99, true, Some(0)));
    send(&stream, snapshot(1, 99, &[(999, [0.0; 3])]));
    app.update();

    let state = app.world().resource::<ImageLoadingState>();
    assert_eq!(state.loaded_entity(1), Some(keep));
    assert!(state.loaded_entity(2).is_none());
    assert!(app.world().get_entity(remove).is_err());
    let images = app.world().resource::<Assets<Image>>();
    assert!(images.contains(keep_texture));
    assert!(!images.contains(remove_texture));
    let session = app.world().resource::<SessionStreamTask>();
    assert_eq!(session.frame.as_ref().unwrap().epoch, 2);
    assert_eq!(session.last_activity_seq, 1);
    assert_eq!(session.gpu_policy(mib_bytes(6144)), (mib_bytes(512), false));

    let mut remove = delta(2, 1);
    if let CatalogStreamEvent::Delta {
        removals,
        score_label,
        complete,
        ..
    } = &mut remove
    {
        removals.push("key-3".to_owned());
        *score_label = Some(Some("Updated scores".to_owned()));
        *complete = Some(true);
    }
    send(&stream, remove);
    app.update();
    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(scene.projection.points.len(), 1);
    assert_eq!(
        scene.projection.score_label.as_deref(),
        Some("Updated scores")
    );
    assert_eq!(
        app.world().resource::<ImageLoadingState>().loaded_entity(1),
        Some(keep)
    );
    assert!(!app
        .world()
        .resource::<SessionStreamTask>()
        .stable_positions
        .contains_key(&StreamPointIdentity::Key("key-3".to_owned())));
}

#[test]
fn a_pending_folder_relayout_keeps_the_latest_capability_bits_and_table() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();
    let previous = app.world().resource::<ExplorerScene>().projection.clone();
    let generation = app.world().resource::<ExplorerScene>().folder_generation;
    let mut changed = previous.points[0].clone();
    changed.caps = vec![0];
    let mut scene = app.world_mut().resource_mut::<ExplorerScene>();
    Arc::make_mut(&mut scene.projection)
        .cap_table
        .push("file:local".into());
    let mut update = delta(1, 1);
    if let CatalogStreamEvent::Delta { upserts, .. } = &mut update {
        upserts.push(changed);
    }
    send(&stream, update);
    app.update();

    // Model a completed background job holding the pre-upsert projection.
    let input = app
        .world_mut()
        .resource_mut::<FolderViewState>()
        .layout_input(
            1.0,
            &crate::folders::FolderScene::default(),
            &Default::default(),
        );
    app.world_mut()
        .resource_mut::<CatalogLoadTask>()
        .start_relayout(previous, input);
    advance_until(&mut app, |app| {
        app.world().resource::<ExplorerScene>().folders.revision
            == app.world().resource::<FolderViewState>().revision()
            && app.world().resource::<ExplorerScene>().folder_generation > generation
    });
    let projection = &app.world().resource::<ExplorerScene>().projection;
    assert_eq!(projection.cap_table, ["file:local"]);
    assert_eq!(projection.points[0].caps, [0]);
}

#[test]
fn a_capability_only_delta_updates_the_points_in_place_and_lays_nothing_out_again() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(
        &stream,
        snapshot(
            1,
            1,
            &[(1, [0.0; 3]), (2, [1.0, 0.0, 0.0]), (3, [2.0, 0.0, 0.0])],
        ),
    );
    app.update();
    let generation = |app: &App| app.world().resource::<ExplorerScene>().folder_generation;
    let before = generation(&app);

    let upsert_of = |caps: Vec<u16>, media_rev: u64| {
        let CatalogStreamEvent::Snapshot { mut projection, .. } =
            snapshot(1, 1, &[(2, [1.0, 0.0, 0.0])])
        else {
            unreachable!()
        };
        let mut point = projection.points.remove(0);
        point.caps = caps;
        point.media_rev = media_rev;
        point
    };
    let mut caps_only = delta(1, 1);
    if let CatalogStreamEvent::Delta { upserts, .. } = &mut caps_only {
        upserts.push(upsert_of(vec![4, 5], 0));
    }
    send(&stream, caps_only);
    app.update();
    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(
        generation(&app),
        before,
        "no new layout for a capability change"
    );
    assert_eq!(scene.projection.points.len(), 3);
    assert_eq!(
        scene
            .projection
            .points
            .iter()
            .find(|point| point.point_key.as_deref() == Some("key-2"))
            .map(|point| point.caps.clone()),
        Some(vec![4, 5])
    );
    assert_eq!(scene.image_points.len(), 3);

    // A new media revision updates what is drawn in place.
    let mut revised = delta(1, 1);
    if let CatalogStreamEvent::Delta { upserts, .. } = &mut revised {
        upserts.push(upsert_of(vec![4, 5], 1));
    }
    send(&stream, revised);
    app.update();
    assert_eq!(generation(&app), before);
    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(scene.projection.points.len(), 3);
    assert_eq!(
        scene
            .image_points
            .iter()
            .find(|point| point.point_key.as_deref() == Some("key-2"))
            .map(|point| point.media_rev),
        Some(1)
    );

    // An identical upsert changes nothing at all.
    let settled = generation(&app);
    let mut same = delta(1, 1);
    if let CatalogStreamEvent::Delta { upserts, .. } = &mut same {
        upserts.push(upsert_of(vec![4, 5], 1));
    }
    send(&stream, same);
    app.update();
    assert_eq!(generation(&app), settled);
    assert_eq!(
        app.world()
            .resource::<ExplorerScene>()
            .projection
            .points
            .len(),
        3
    );
}

#[test]
fn dimensions_revisions_and_folder_facets_patch_the_existing_scene() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let mut first = snapshot(1, 1, &[(1, [1.0, 0.0, 0.0]), (2, [2.0, 0.0, 0.0])]);
    if let CatalogStreamEvent::Snapshot { projection, .. } = &mut first {
        for point in &mut projection.points {
            point.group = Some(spatial_api::PointGroup {
                key: "album".to_owned(),
                index: [0; 3],
                offset: point.position,
            });
            point.coordinate_labels[0] = Some("before".to_owned());
        }
    }
    send(&stream, first);
    app.update();
    let scene = app.world().resource::<ExplorerScene>();
    let generation = scene.folder_generation;
    let originals = scene.projection.points.clone();
    let points_ptr = scene.image_points.as_ptr();
    let face = scene.image_points[0].clone();
    let (entity, texture) = make_test_resident(app.world_mut(), face);
    let id = app
        .world()
        .get::<crate::image_loading::MediaBillboard>(entity)
        .unwrap()
        .image_id;
    let mut point = originals
        .iter()
        .find(|point| point.image_id == id)
        .unwrap()
        .clone();
    point.width = Some(960);
    point.height = Some(540);
    point.media_rev = 2;
    point.primary_rev = 3;
    point.face_path = Some("poster.png".to_owned());
    point.coordinate_labels[0] = Some("after".to_owned());
    send(&stream, upsert(point.clone()));
    app.update();

    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(scene.folder_generation, generation);
    assert_eq!(scene.image_points.as_ptr(), points_ptr);
    assert_eq!(
        scene.projection.points.iter().find(|p| p.image_id == id),
        Some(&point)
    );
    assert_eq!(scene.folders.folders[0].shared_coordinates[0], None);
    let state = app.world().resource::<ImageLoadingState>();
    let resident = state.loaded_point(id).unwrap();
    assert_eq!(resident.source_size, Some(UVec2::new(960, 540)));
    assert_eq!(resident.media_rev, 2);
    assert_eq!(resident.primary_rev, 3);
    assert_eq!(state.loaded_entity(id), Some(entity));
    assert!(app.world().resource::<Assets<Image>>().contains(texture));

    let mut other = originals.into_iter().find(|p| p.image_id != id).unwrap();
    other.coordinate_labels[0] = Some("after".to_owned());
    send(&stream, upsert(other));
    app.update();
    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(scene.folder_generation, generation);
    assert_eq!(
        scene.folders.folders[0].shared_coordinates[0].as_deref(),
        Some("after")
    );
}

#[test]
fn structural_deltas_coalesce_and_completion_and_submissions_flush_early() {
    use bevy::time::TimeUpdateStrategy;

    let mut app = session_app();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[]));
    app.update();
    app.world_mut().resource_mut::<ViewBounds>().radius = 0.5;
    send(&stream, upsert(added_point(1)));
    app.update();
    let scene_state = |app: &App| {
        let scene = app.world().resource::<ExplorerScene>();
        (scene.projection.points.len(), scene.folder_generation)
    };
    let (count, first_generation) = scene_state(&app);
    assert_eq!(count, 1);
    assert!(app.world().resource::<ViewBounds>().radius.is_infinite());

    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        125,
    )));
    send(&stream, upsert(added_point(2)));
    app.update();
    assert_eq!(scene_state(&app), (1, first_generation));
    send(&stream, upsert(added_point(3)));
    app.update();
    assert_eq!(scene_state(&app), (3, first_generation + 1));

    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    send(&stream, upsert(added_point(4)));
    app.update();
    assert_eq!(scene_state(&app), (3, first_generation + 1));
    let mut complete = delta(1, 1);
    if let CatalogStreamEvent::Delta { complete, .. } = &mut complete {
        *complete = Some(true);
    }
    send(&stream, complete);
    app.update();
    assert_eq!(scene_state(&app), (4, first_generation + 2));

    send(&stream, upsert(added_point(5)));
    let mut applied = delta(1, 1);
    if let CatalogStreamEvent::Delta {
        applied_submit_seq, ..
    } = &mut applied
    {
        *applied_submit_seq = 1;
    }
    send(&stream, applied);
    app.update();
    assert_eq!(scene_state(&app), (5, first_generation + 3));
}

#[test]
fn saved_camera_waits_for_completion_and_respects_user_movement() {
    use crate::arrangement_store::SavedCamera;

    for moved in [false, true] {
        let mut app = session_app();
        let stream = install_test_stream(&mut app);
        let view = ArrangementStore::view_key(&[], &[], &ControlValues::new());
        let saved = SavedCamera {
            position: [5000.0, 2.0, 3.0],
            yaw: 0.4,
            pitch: 0.1,
            base_speed: 8.0,
        };
        app.world_mut()
            .resource_mut::<ArrangementStore>()
            .insert_test_camera(view, saved);
        app.world_mut()
            .resource_mut::<ViewSettings>()
            .remember_camera = true;
        send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
        app.update();
        let camera = app
            .world_mut()
            .query_filtered::<Entity, With<FlyCamera>>()
            .single(app.world())
            .unwrap();
        let initial = app.world().get::<Transform>(camera).unwrap().translation;
        assert!(initial.length() < 100.0);
        assert_eq!(
            app.world()
                .resource::<crate::catalog_load::InitialPlayerPlacement>()
                .remembered,
            Some(saved)
        );
        if moved {
            app.world_mut()
                .get_mut::<Transform>(camera)
                .unwrap()
                .translation += Vec3::X;
        }

        let mut complete = delta(1, 1);
        if let CatalogStreamEvent::Delta { complete, .. } = &mut complete {
            *complete = Some(true);
        }
        send(&stream, complete);
        app.update();
        let expected = if moved {
            initial + Vec3::X
        } else {
            Vec3::from_array(saved.position)
        };
        assert_eq!(
            app.world().get::<Transform>(camera).unwrap().translation,
            expected
        );
        assert!(app
            .world()
            .resource::<crate::catalog_load::InitialPlayerPlacement>()
            .settled());
    }
}

#[test]
fn coordinate_revision_releases_pins_and_deltas_require_all_fences() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let fresh = |revision, x| {
        let mut event = snapshot(
            1,
            revision,
            &[(1, [x, 0.0, 0.0]), (2, [x, 1.0, 0.0]), (3, [x, 2.0, 0.0])],
        );
        if let CatalogStreamEvent::Snapshot { projection, .. } = &mut event {
            projection.points[1].mutable_position = true;
            projection.points[2].status = PointStatus::Unexplored;
        }
        event
    };
    send(&stream, fresh(10, 1.0));
    app.update();
    send(&stream, fresh(10, 2.0));
    let xs = |app: &App| {
        app.world()
            .resource::<ExplorerScene>()
            .projection
            .points
            .iter()
            .map(|point| point.position[0])
            .collect::<Vec<_>>()
    };
    app.update();
    assert_eq!(xs(&app), [1.0, 2.0, 2.0]);

    send(&stream, fresh(11, 3.0));
    app.update();
    assert_eq!(xs(&app), [3.0, 3.0, 3.0]);
    let scene = app.world().resource::<ExplorerScene>();
    assert!(
        (scene.image_points[0].position.x - cube_to_world([3.0, 0.0, 0.0], scene).x).abs() < 0.001
    );

    for (id, epoch, revision) in [("other", 1, 11), ("session-1", 2, 11), ("session-1", 1, 10)] {
        let mut stale = delta(epoch, revision);
        if let CatalogStreamEvent::Delta {
            session_id,
            removals,
            ..
        } = &mut stale
        {
            *session_id = id.to_owned();
            removals.push("key-1".to_owned());
        }
        send(&stream, stale);
    }
    send(&stream, CatalogStreamEvent::Heartbeat);
    send(&stream, CatalogStreamEvent::Unknown);
    send(&stream, activity(1, 0, true, Some(0)));
    app.update();
    assert_eq!(xs(&app), [3.0, 3.0, 3.0]);
    assert_eq!(
        app.world()
            .resource::<SessionStreamTask>()
            .last_activity_seq,
        0
    );
}

#[test]
fn a_changed_face_keeps_both_billboards_visible_until_upload() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3]), (2, [1.0; 3])]));
    app.update();
    let points = app.world().resource::<ExplorerScene>().image_points.clone();
    let residents: Vec<_> = points
        .into_iter()
        .map(|point| make_test_resident(app.world_mut(), point))
        .collect();
    let mut event = snapshot(1, 1, &[(1, [0.0; 3]), (2, [1.0; 3])]);
    if let CatalogStreamEvent::Snapshot { projection, .. } = &mut event {
        projection.points[0].face_path = Some("replacement.png".to_owned());
    }
    send(&stream, event);
    app.update();
    for (entity, texture) in residents {
        assert!(app.world().get_entity(entity).is_ok());
        assert!(app.world().resource::<Assets<Image>>().contains(texture));
    }
    let loading = app.world().resource::<ImageLoadingState>();
    assert_eq!(
        loading
            .loaded_point(1)
            .unwrap()
            .display_face_path
            .as_deref(),
        Some("replacement.png")
    );
    assert_eq!(pending_demand(loading), 1);
}

#[test]
fn changing_layout_and_axes_keeps_the_matching_texture() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let layout = |revision, id: &str, axis: &str| {
        let mut event = snapshot(1, revision, &[(1, [revision as f32; 3])]);
        if let CatalogStreamEvent::Snapshot {
            projection,
            view_key,
            ..
        } = &mut event
        {
            projection.axis_labels[0] = Some(axis.into());
            *view_key = Some(ViewKeyInput {
                layout_id: id.into(),
                ..Default::default()
            });
        }
        event
    };
    send(&stream, layout(1, "core.grid", "Grid X"));
    app.update();
    let point = app.world().resource::<ExplorerScene>().image_points[0].clone();
    let (entity, texture) = make_test_resident(app.world_mut(), point);
    send(&stream, layout(2, "shapes::shapes", "Shape X"));
    app.update();
    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(scene.projection.axis_labels[0].as_deref(), Some("Shape X"));
    let loading = app.world().resource::<ImageLoadingState>();
    assert_eq!(loading.loaded_entity(1), Some(entity));
    assert!(app.world().resource::<Assets<Image>>().contains(texture));
    assert_eq!(pending_demand(loading), 0);
}

#[test]
fn persisted_tweaks_in_one_layout_keep_the_live_camera_and_open_folders() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let view = |revision, spacing| {
        let mut event = snapshot(1, revision, &[(1, [0.0; 3]), (2, [0.0; 3])]);
        if let CatalogStreamEvent::Snapshot {
            projection,
            view_key,
            ..
        } = &mut event
        {
            for (index, point) in projection.points.iter_mut().enumerate() {
                point.group = Some(spatial_api::PointGroup {
                    key: "group".into(),
                    index: [0; 3],
                    offset: [index as f32, 0.0, 0.0],
                });
            }
            *view_key = Some(ViewKeyInput {
                layout_id: "dimensions::dimensions".into(),
                view_values: ControlValues::from([(
                    "dimensions::spacing".into(),
                    ControlValue::Number(spacing),
                )]),
                ..default()
            });
        }
        event
    };
    send(&stream, view(1, 1.0));
    app.update();
    let key = crate::folders::FolderKey::group("group");
    app.world_mut()
        .resource_mut::<FolderViewState>()
        .open_all([&key], 0.0);
    let position = Vec3::new(8.0, 9.0, 10.0);
    let mut camera = app
        .world_mut()
        .query_filtered::<&mut Transform, With<crate::FlyCamera>>();
    camera.single_mut(app.world_mut()).unwrap().translation = position;
    send(&stream, view(2, 2.0));
    app.update();
    assert!(app.world().resource::<FolderViewState>().is_open(&key));
    assert_eq!(camera.single(app.world()).unwrap().translation, position);
}

#[test]
fn an_off_page_total_delta_updates_counts_without_relayout() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();
    let generation = app.world().resource::<ExplorerScene>().folder_generation;
    let mut event = delta(1, 1);
    if let CatalogStreamEvent::Delta { total, .. } = &mut event {
        *total = Some(64);
    }
    send(&stream, event);
    app.update();
    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(scene.projection.total, 64);
    assert_eq!(scene.projection.points.len(), 1);
    assert_eq!(scene.folder_generation, generation);
    assert_eq!(
        app.world().resource::<ControlPanelState>().projected_total,
        64
    );
}

#[test]
fn rootless_startup_restores_saved_sources_and_prefers_performance_roots() {
    for roots in [None, Some(r#"["/performance"]"#)] {
        let saved = || vec![spatial_viewer_ui::local_folder_entry("/saved")];
        let sources = crate::startup_sources(roots, saved).unwrap();
        let mut app = App::new();
        let mut menu = StartMenuState::default();
        menu.rootless = true;
        app.insert_resource(menu)
            .insert_resource(crate::catalog_load::RestoredCatalog {
                sources,
                ..default()
            })
            .init_resource::<PauseMenuState>()
            .add_systems(Update, crate::catalog_load::restore_last_catalog);
        app.update();
        let mut menu = app.world_mut().resource_mut::<StartMenuState>();
        assert!(menu.take_load_request());
        assert_eq!(
            local_roots(&menu.sources),
            [if roots.is_some() {
                "/performance"
            } else {
                "/saved"
            }]
        );
        assert!(
            app.world()
                .resource::<crate::catalog_load::RestoredCatalog>()
                .automatic_load_requested
        );
    }
}

fn read_request(socket: &mut TcpStream) -> (String, Vec<u8>) {
    socket
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut reader = BufReader::new(socket);
    let mut request = String::new();
    reader.read_line(&mut request).unwrap();
    let mut length = 0;
    loop {
        let mut line = String::new();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap();
            }
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    (request, body)
}

fn reply(socket: &mut TcpStream, status: &str, body: &str) {
    write!(
        socket,
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
}

fn write_stream(socket: &mut TcpStream, events: &[CatalogStreamEvent], keep_open: bool) {
    let mut body = String::new();
    for event in events {
        body.push_str(&serde_json::to_string(event).unwrap());
        body.push('\n');
    }
    if keep_open {
        write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\n\r\n{body}", body.len() + 10_000).unwrap();
    } else {
        reply(socket, "200 OK", &body);
    }
}

fn advance_until(app: &mut App, condition: impl Fn(&App) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        app.update();
        if condition(app) {
            return;
        }
        assert!(Instant::now() < deadline, "session event did not arrive");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A session snapshot whose panel holds one slider, `size`.
fn sized_snapshot(size: f64, applied_submit_seq: u64) -> CatalogStreamEvent {
    let CatalogStreamEvent::Snapshot {
        projection,
        complete,
        roots,
        session_id,
        stream_epoch,
        coord_revision,
        trajectories,
        ..
    } = snapshot(1, 1, &[(1, [0.0; 3])])
    else {
        unreachable!("snapshot() builds a snapshot");
    };
    let panel = serde_json::from_value(serde_json::json!({
        "revision": 10,
        "widgets": [{"kind": "slider", "id": "size", "label": "Size", "value": size,
            "minimum": 0.0, "maximum": 10.0, "step": 1.0, "submits": false}],
    }))
    .unwrap();
    CatalogStreamEvent::Snapshot {
        panel,
        projection,
        complete,
        roots,
        session_id,
        stream_epoch,
        coord_revision,
        trajectories,
        applied_submit_seq,
        submit_rejections: Vec::new(),
        view_key: None,
    }
}

/// With `submit_seq`, a submitted value stays shown until a snapshot reports
/// the submit applied, and that snapshot's value (here normalized) wins.
#[test]
fn applied_submit_seq_settles_submits_from_the_stream() {
    let mut app = session_app();
    let send_event = install_test_stream(&mut app);
    send(&send_event, sized_snapshot(1.0, 0));
    app.update();

    let seq = {
        let mut controls = app.world_mut().resource_mut::<ControlPanelState>();
        controls.set_value("size", spatial_api::ControlValue::Number(4.4));
        controls.submit(Some("size".to_owned()));
        controls.take_pending_submit().unwrap().seq
    };
    let size = |app: &App| {
        app.world()
            .resource::<ControlPanelState>()
            .value("size")
            .cloned()
    };

    // A snapshot from before the server applied the submit.
    send(&send_event, sized_snapshot(1.0, seq - 1));
    app.update();
    assert_eq!(size(&app), Some(spatial_api::ControlValue::Number(4.4)));

    send(&send_event, sized_snapshot(4.0, seq));
    app.update();
    assert_eq!(size(&app), Some(spatial_api::ControlValue::Number(4.0)));
    assert!(!app
        .world()
        .resource::<ControlPanelState>()
        .is_edited("size"));
}

#[test]
fn control_posts_complete_during_an_open_stream_with_only_error_feedback() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let (done, handled) = bounded(1);
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let (route, body) = read_request(&mut stream);
        assert!(route.starts_with("POST /catalog/stream"));
        let request: ProjectionRequest = serde_json::from_slice(&body).unwrap();
        assert!(request.session_id.is_none());
        assert_eq!(request.stream_epoch, 0);
        assert_eq!(request.client_capabilities, advertise_capabilities());
        assert!(request.roots.is_empty());
        assert!(request.url_catalogs.is_empty());
        write_stream(&mut stream, &[snapshot(1, 1, &[(1, [0.0; 3])])], true);

        let mut busy_seq = None;
        for (status, response) in [
            ("503 Service Unavailable", r#"{"error":"session_busy"}"#),
            (
                "200 OK",
                r#"{"panel":{"summary":"HTTP panel","revision":900},"projection":{"points":[],"score_label":"HTTP scores"}}"#,
            ),
            (
                "200 OK",
                r#"{"panel":{"error":"Control rejected","revision":901},"projection":{"points":[]}}"#,
            ),
            ("409 Conflict", r#"{"error":"Session request conflict"}"#),
        ] {
            let (mut socket, _) = listener.accept().unwrap();
            let (route, body) = read_request(&mut socket);
            assert!(route.starts_with("POST /projection"));
            let request: ProjectionRequest = serde_json::from_slice(&body).unwrap();
            assert_eq!(request.session_id.as_deref(), Some("session-1"));
            assert_eq!(request.stream_epoch, 1);
            assert_eq!(request.client_capabilities, advertise_capabilities());
            assert_eq!(request.activated.as_deref(), Some("record_waypoint"));
            assert!(request.submit_seq > 0, "session submits carry submit_seq");
            assert_eq!(
                request.control_values.get("size"),
                Some(&spatial_api::ControlValue::Number(4.0))
            );
            if status.starts_with("503") {
                busy_seq = Some(request.submit_seq);
            } else if let Some(seq) = busy_seq.take() {
                assert_eq!(request.submit_seq, seq);
            }
            reply(&mut socket, status, response);
        }
        // Keep the stream open until the viewer has handled the responses.
        handled.recv_timeout(Duration::from_secs(5)).unwrap();
        writeln!(stream, "{{\"kind\":\"heartbeat\"}}").unwrap();
    });

    let mut app = session_app();
    app.world_mut().resource_mut::<ExplorerScene>().client = client.clone();
    let mut session = session();
    session.start(client, ProjectionRequest::new(10), None);
    app.insert_resource(session).add_systems(
        Update,
        apply_control_submit_requests.after(poll_session_stream),
    );
    advance_until(&mut app, |app| {
        app.world().resource::<SessionStreamTask>().connected
    });
    let projection_generation = app.world().resource::<ExplorerScene>().folder_generation;
    for expected in [
        None,
        Some("Control rejected"),
        Some("Session request conflict"),
    ] {
        let mut controls = app.world_mut().resource_mut::<ControlPanelState>();
        controls.set_value("size", spatial_api::ControlValue::Number(4.0));
        controls.submit(Some("record_waypoint".to_owned()));
        app.update();
        assert!(app
            .world()
            .resource::<SessionStreamTask>()
            .submission
            .is_some());
        advance_until(&mut app, |app| {
            app.world()
                .resource::<SessionStreamTask>()
                .submission
                .is_none()
        });
        let panel = app.world().resource::<ControlPanelState>();
        assert_eq!(panel.panel().summary, "Stream panel");
        assert_eq!(panel.error(), expected);
        let scene = app.world().resource::<ExplorerScene>();
        assert_eq!(
            scene.projection.score_label.as_deref(),
            Some("Stream scores")
        );
        assert_eq!(scene.folder_generation, projection_generation);
        assert_eq!(scene.projection.points.len(), 1);
    }
    drop(app);
    done.send(()).unwrap();
    server.join().unwrap();
}

#[test]
fn transport_reconnect_echoes_last_frame_and_expiration_opens_a_fresh_session() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let server = std::thread::spawn(move || {
        let (mut first, _) = listener.accept().unwrap();
        read_request(&mut first);
        write_stream(
            &mut first,
            &[
                snapshot(1, 1, &[(1, [0.0; 3])]),
                activity(1, 9, true, Some(0)),
            ],
            false,
        );
        drop(first);

        let (mut reconnect, _) = listener.accept().unwrap();
        let (_, body) = read_request(&mut reconnect);
        let request: ProjectionRequest = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            (request.session_id.as_deref(), request.stream_epoch),
            (Some("session-1"), 1)
        );
        write_stream(
            &mut reconnect,
            &[CatalogStreamEvent::SessionExpired {
                session_id: "session-1".to_owned(),
                reason: "Expired fixture".to_owned(),
            }],
            false,
        );
        drop(reconnect);

        let (mut fresh, _) = listener.accept().unwrap();
        let (_, body) = read_request(&mut fresh);
        let request: ProjectionRequest = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            (request.session_id.as_deref(), request.stream_epoch),
            (None, 0)
        );
        let mut new = snapshot(1, 1, &[(9, [0.0; 3])]);
        if let CatalogStreamEvent::Snapshot { session_id, .. } = &mut new {
            *session_id = Some("session-2".to_owned());
        }
        write_stream(&mut fresh, &[new], false);
    });
    let mut app = session_app();
    app.world_mut().resource_mut::<ExplorerScene>().client = client.clone();
    let mut session = session();
    session.start(client, ProjectionRequest::new(10), None);
    app.insert_resource(session);

    advance_until(&mut app, |app| {
        let session = app.world().resource::<SessionStreamTask>();
        !session.connected && session.frame.is_some()
    });
    let session = app.world().resource::<SessionStreamTask>();
    assert_eq!(session.gpu_policy(mib_bytes(6144)), (mib_bytes(512), false));
    assert_eq!(session.retry, 1);
    advance_until(&mut app, |app| {
        app.world()
            .resource::<SessionStreamTask>()
            .frame
            .as_ref()
            .is_some_and(|frame| frame.id == "session-2")
    });
    let session = app.world().resource::<SessionStreamTask>();
    assert_eq!(session.last_activity_seq, 0);
    assert_eq!(session.gpu_policy(mib_bytes(6144)), (mib_bytes(512), false));
    assert_eq!(
        app.world().resource::<ExplorerScene>().projection.points[0].image_id,
        9
    );
    server.join().unwrap();
}

#[test]
fn viewport_round_trips_cube_coordinates_and_preserves_coalesced_requests() {
    let mut scene = test_scene();
    scene.folders.origin = Vec3::new(10.0, -10.0, 5.0);
    scene.billboard_world_size = 8.0;
    let CatalogStreamEvent::Snapshot { projection, .. } =
        snapshot(2, 3, &[(1, [-5.0; 3]), (2, [1.0, 2.0, 3.0])])
    else {
        unreachable!()
    };
    scene.projection = Arc::new(*projection);
    let camera = Transform::from_translation(cube_to_world([1.0, 2.0, 3.0], &scene));
    let report = ReportedState {
        frame: SessionFrame {
            id: "session-1".to_owned(),
            epoch: 2,
            coord_revision: 3,
        },
        ack: 5,
        rejection_ack: 0,
        yielded: true,
        budget: 0,
        committed_vram_bytes: 64 * 1024 * 1024,
        active: true,
        decode_backlog: 12,
        lend_gpu: true,
    };
    let go = viewport_request(
        report.clone(),
        &scene,
        &camera,
        Vec3::X * 16.0,
        true,
        1500,
        Some(ViewportTrigger::Manual),
        true,
    );
    assert_eq!(go.position_cube, [1.0, 2.0, 3.0]);
    assert_eq!(go.forward, [0.0, 0.0, -1.0]);
    assert_eq!(go.speed, 2.0);
    assert_eq!(go.decode_backlog, 12);
    assert!(go.lend_gpu);
    assert_eq!(go.committed_vram_bytes, Some(64 * 1024 * 1024));
    assert_eq!(go.dwell_ms, 1500);
    assert_eq!(go.trigger, Some(ViewportTrigger::Manual));
    assert!(go.auto_reactive);
    assert_eq!(go.nearest_point_key.as_deref(), Some("key-2"));
    assert!(go.nearest_distance_cube.is_some_and(|d| d < 1e-4));
    let mut slot = ViewportSlot::default();
    slot.replace(go);
    let mut latest = report;
    latest.active = false;
    latest.ack = 6;
    slot.replace(viewport_request(
        latest,
        &scene,
        &camera,
        Vec3::ZERO,
        false,
        0,
        Some(ViewportTrigger::Dwell),
        false,
    ));
    let report = slot.request.unwrap();
    assert!(report.request_around_camera);
    assert!(report.active);
    assert_eq!(
        report.trigger,
        Some(ViewportTrigger::Manual),
        "ViewportSlot::replace must preserve Manual > Dwell > None trigger precedence"
    );
    assert_eq!(
        (
            report.yield_ack_seq,
            report.yielded,
            report.effective_budget_bytes
        ),
        (6, true, 0)
    );
}

#[test]
fn movement_throttles_and_a_stationary_period_requests_work_once() {
    let mut cadence = ViewportCadence::default();
    let pose = Transform::default();
    let ms = Duration::from_millis;
    assert!(!cadence.update_motion(ms(0), &pose, true, false));
    assert!(!cadence.dwell_due(ms(399)));
    assert!(cadence.dwell_due(ms(400)));
    cadence.dwell_reported = true;
    assert!(!cadence.dwell_due(ms(500)));
    assert!(cadence.update_motion(
        ms(501),
        &pose.with_rotation(Quat::from_rotation_y(0.5)),
        true,
        false
    ));
    cadence.last_sent = Some(ms(501));
    assert!(!cadence.movement_due(ms(750)));
    assert!(cadence.movement_due(ms(751)));
    assert!(!cadence.update_motion(ms(800), &pose, false, true));
    assert!(!cadence.dwell_due(ms(1201)));
}

#[test]
fn ack_only_viewport_sends_yield_and_settlement_without_camera_reports() {
    use spatial_viewer_ui::{ControlBindings, ControlInputState, TypingFocus};
    let (mut app, camera, _) = catalog_app();
    app.world_mut().resource_mut::<CatalogLoadTask>().stop();
    let mut session = SessionStreamTask::from_health(
        HealthResponse {
            status: "ok".into(),
            capabilities: [
                CAPABILITY_DELTA_STREAM,
                CAPABILITY_ACTIVITY_EVENTS,
                CAPABILITY_GPU_YIELD_ACK,
                CAPABILITY_SESSION_SETTLEMENT,
            ]
            .map(str::to_owned)
            .to_vec(),
        },
        Some(512),
    )
    .expect("delta streaming opens a session");
    session.accept_frame(SessionFrame {
        id: "session-1".into(),
        epoch: 1,
        coord_revision: 1,
    });
    let slot = Arc::new((Mutex::new(ViewportSlot::default()), Condvar::new()));
    session.viewport = Some(ViewportSender(slot.clone()));
    app.insert_resource(session)
        .insert_resource(BillboardControls::new(6144, 0))
        .init_resource::<SessionHudState>()
        .init_resource::<ControlBindings>()
        .init_resource::<ControlInputState>()
        .init_resource::<TypingFocus>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_systems(
            Update,
            (apply_session_gpu_policy, report_session_viewport).chain(),
        );
    let take = || slot.0.lock().unwrap().request.take();
    app.update();
    assert!(take().is_none());
    app.world_mut()
        .get_mut::<Transform>(camera)
        .unwrap()
        .translation += Vec3::X;
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyG);
    app.update();
    assert!(
        take().is_none(),
        "camera movement and the old shortcut send nothing"
    );

    {
        let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
        session.accept_activity("session-1", 1, 2, true, Some(0), None, None);
        session.rejection_ack = 5;
    }
    app.update();
    let report = take().unwrap();
    assert_eq!((report.yield_ack_seq, report.rejection_ack), (2, 5));
    assert!(!report.yielded);
    assert!(!report.request_around_camera);
    app.update();
    assert!(
        take().is_none(),
        "an unchanged acknowledgement sends nothing"
    );
}

#[test]
fn a_yielded_gpu_caps_the_frame_rate_input_can_ask_for() {
    let mut app = App::new();
    app.insert_resource(session())
        .add_systems(First, pace_yielded_frames);
    // Input events make winit update the app again as soon as it returns.
    let mut updates = |yielding: bool, count: usize| -> Vec<Duration> {
        app.world_mut()
            .resource_mut::<SessionStreamTask>()
            .manual_yield = yielding;
        let update = |_| {
            let start = Instant::now();
            app.update();
            start.elapsed()
        };
        (0..count).map(update).collect()
    };

    updates(false, 1);
    // The first yielded frame is not held.
    let yielded: Duration = updates(true, 5).iter().sum();
    assert!(yielded >= YIELD_FRAME_INTERVAL * 4, "{yielded:?}");

    // A busy machine can stall some of these, but a cap would hold all but one.
    let resumed = updates(false, 20);
    let held = resumed.iter().filter(|time| **time >= YIELD_FRAME_INTERVAL);
    assert!(held.count() < 19, "{resumed:?}");
}

#[test]
fn paused_viewport_immediately_reports_enforced_budget_and_ack_transitions() {
    use spatial_viewer_ui::{ControlBindings, ControlInputState, Input, TypingFocus};
    let (mut app, _, _) = catalog_app();
    app.world_mut().resource_mut::<CatalogLoadTask>().stop();
    let mut session = session();
    session.accept_frame(SessionFrame {
        id: "session-1".to_owned(),
        epoch: 1,
        coord_revision: 1,
    });
    let slot = Arc::new((Mutex::new(ViewportSlot::default()), Condvar::new()));
    session.viewport = Some(ViewportSender(slot.clone()));
    session.accept_activity("session-1", 1, 1, true, Some(0), None, None);
    let menu = PauseMenuState {
        paused: true,
        ..default()
    };
    app.insert_resource(session)
        .insert_resource(BillboardControls::new(6144, 0))
        .insert_resource(menu)
        .init_resource::<WinitSettings>()
        .init_resource::<SessionHudState>()
        .init_resource::<ControlBindings>()
        .init_resource::<ControlInputState>()
        .init_resource::<TypingFocus>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_systems(
            Update,
            (apply_session_gpu_policy, report_session_viewport).chain(),
        );
    app.update();

    let take_report = || slot.0.lock().unwrap().request.take().unwrap();
    let report = take_report();
    assert_eq!(report.yield_ack_seq, 1);
    assert_eq!(report.effective_budget_bytes, mib_bytes(512) as u64);
    assert!(!report.yielded);
    assert!(!report.lend_gpu);
    assert!(!app.world().resource::<ImageLoadingState>().uploads_paused());
    assert!(
        !app.world()
            .resource::<SessionStreamTask>()
            .gpu_policy(mib_bytes(6144))
            .1
    );
    assert_eq!(
        app.world().resource::<WinitSettings>().focused_mode,
        WinitSettings::game().focused_mode
    );

    app.world_mut()
        .resource_mut::<SessionHudState>()
        .lend_gpu_to_plugins = true;
    app.update();
    let report = take_report();
    assert_eq!(
        (report.yield_ack_seq, report.yielded, report.lend_gpu),
        (1, true, true)
    );
    assert_eq!(report.effective_budget_bytes, 0);
    assert!(app.world().resource::<ImageLoadingState>().uploads_paused());
    assert!(!report.active);
    assert!(!report.request_around_camera);
    let settings = app.world().resource::<WinitSettings>();
    assert_eq!(
        settings.focused_mode,
        UpdateMode::reactive(Duration::from_millis(500))
    );
    assert_eq!(
        app.world().resource::<SessionHudState>().status.as_deref(),
        Some("GPU yield (shared device)")
    );

    app.world_mut()
        .resource_mut::<SessionHudState>()
        .lend_gpu_to_plugins = false;
    app.update();
    let report = take_report();
    assert_eq!(
        (report.yield_ack_seq, report.yielded, report.lend_gpu),
        (1, false, false)
    );
    assert!(!app.world().resource::<ImageLoadingState>().uploads_paused());

    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .accept_activity("session-1", 1, 2, false, None, None, None);
    app.update();
    let report = take_report();
    assert_eq!(
        (
            report.yield_ack_seq,
            report.yielded,
            report.effective_budget_bytes
        ),
        (2, false, mib_bytes(512) as u64)
    );
    assert!(!report.active);
    assert_eq!(
        app.world().resource::<WinitSettings>().focused_mode,
        WinitSettings::game().focused_mode
    );
    assert!(app.world().resource::<SessionHudState>().status.is_none());

    app.world_mut().resource_mut::<PauseMenuState>().resume();
    for action in [Action::SessionGenerateHere, Action::ToggleGpuYield] {
        let chords = app.world().resource::<ControlBindings>().slots(action);
        let Input::Key(code) = chords[0].unwrap().input else {
            panic!("expected key");
        };
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.reset_all();
        keys.press(code);
        app.update();
        let report = take_report();
        assert!(report.active);
        assert_eq!(
            report.request_around_camera,
            action == Action::SessionGenerateHere
        );
        assert_eq!(report.yielded, action == Action::ToggleGpuYield);
    }
}

#[test]
fn a_yield_waits_for_the_textures_discover_frees_but_not_for_those_it_keeps() {
    let (mut app, _, _) = catalog_app();
    app.world_mut().resource_mut::<CatalogLoadTask>().stop();
    let mut session = session();
    session.accept_frame(SessionFrame {
        id: "session-1".to_owned(),
        epoch: 1,
        coord_revision: 1,
    });
    let slot = Arc::new((Mutex::new(ViewportSlot::default()), Condvar::new()));
    session.viewport = Some(ViewportSender(slot.clone()));
    session.accept_activity("session-1", 1, 1, true, Some(0), None, None);
    app.insert_resource(session)
        .insert_resource(BillboardControls::new(6144, 0))
        .insert_resource(SessionHudState {
            lend_gpu_to_plugins: true,
            ..default()
        })
        .init_resource::<PauseMenuState>()
        .init_resource::<spatial_viewer_ui::ControlBindings>()
        .init_resource::<spatial_viewer_ui::ControlInputState>()
        .init_resource::<spatial_viewer_ui::TypingFocus>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_systems(
            Update,
            (apply_session_gpu_policy, report_session_viewport).chain(),
        );
    let mut report = |loader| {
        app.insert_resource::<DiscoveryPreviewLoader>(loader);
        app.update();
        let report = slot.0.lock().unwrap().request.take().unwrap();
        (report.committed_vram_bytes, report.yielded)
    };
    let bytes = mib_bytes(300);
    let freeing = DiscoveryPreviewLoader::holding_for_test(bytes, false);
    assert_eq!(report(freeing), (Some(bytes as u64), false));
    let kept = DiscoveryPreviewLoader::holding_for_test(bytes, true);
    assert_eq!(report(kept), (Some(bytes as u64), true));
    assert_eq!(report(DiscoveryPreviewLoader::default()), (Some(0), true));
}

#[test]
fn activity_queue_updates_only_on_revision_or_presence_changes() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let with_tasks = |seq, rev, label: &str| {
        let mut event = activity(1, seq, true, None);
        if let CatalogStreamEvent::Activity { tasks, .. } = &mut event {
            *tasks = Some(TaskSummary {
                rev,
                running: 1,
                tasks: vec![spatial_api::TaskEntry {
                    label: label.to_owned(),
                    ..default()
                }],
                ..default()
            });
        }
        event
    };
    let label = |app: &App| {
        app.world()
            .resource::<SessionHudState>()
            .tasks
            .as_ref()
            .map(|summary| summary.tasks[0].label.clone())
    };
    send(&stream, snapshot(1, 1, &[]));
    send(&stream, with_tasks(1, 8, "Scan"));
    app.update();
    assert_eq!(label(&app).as_deref(), Some("Scan"));

    app.world_mut().clear_trackers();
    send(&stream, with_tasks(2, 8, "Ignored"));
    app.update();
    assert_eq!(label(&app).as_deref(), Some("Scan"));
    assert!(!app
        .world()
        .get_resource_ref::<SessionHudState>()
        .unwrap()
        .is_changed());

    send(&stream, with_tasks(3, 9, "Probe"));
    app.update();
    assert_eq!(label(&app).as_deref(), Some("Probe"));
    send(&stream, activity(1, 4, false, None));
    app.update();
    assert!(label(&app).is_none());
    send(&stream, with_tasks(5, 9, "Probe"));
    app.update();
    assert_eq!(label(&app).as_deref(), Some("Probe"));

    stream.send(StreamUpdate::Closed).unwrap();
    app.update();
    assert!(label(&app).is_none());
}

#[test]
fn viewport_reports_decode_backlog_transitions_and_task_controls_are_async() {
    use spatial_api::TaskControlAction;
    use spatial_viewer_ui::{ControlBindings, ControlInputState, TypingFocus};

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let (reported, report) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let (line, body) = read_request(&mut socket);
        let control: TaskControlRequest = serde_json::from_slice(&body).unwrap();
        reported.send((line, control)).unwrap();
        released.recv_timeout(Duration::from_secs(5)).unwrap();
        reply(&mut socket, "200 OK", "{}");
    });

    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let slot = Arc::new((Mutex::new(ViewportSlot::default()), Condvar::new()));
    app.world_mut().resource_mut::<SessionStreamTask>().viewport =
        Some(ViewportSender(slot.clone()));
    app.world_mut().resource_mut::<ExplorerScene>().client = client;
    app.init_resource::<ControlBindings>()
        .init_resource::<ControlInputState>()
        .init_resource::<TypingFocus>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_systems(
            Update,
            (apply_session_gpu_policy, report_session_viewport)
                .chain()
                .after(poll_session_stream),
        );

    send(&stream, snapshot(1, 1, &[]));
    app.update();
    let take = || slot.0.lock().unwrap().request.take().unwrap();
    assert_eq!(take().decode_backlog, 0);

    send(&stream, upsert(added_point(1)));
    app.update();
    assert_eq!(take().decode_backlog, 1);
    {
        let mut hud = app.world_mut().resource_mut::<SessionHudState>();
        hud.lend_gpu_to_plugins = true;
        hud.pending_task_controls
            .push(("probe".to_owned(), TaskControlAction::Pause));
    }
    let mut settled = delta(1, 1);
    if let CatalogStreamEvent::Delta {
        complete, removals, ..
    } = &mut settled
    {
        *complete = Some(true);
        removals.push("key-1".to_owned());
    }
    send(&stream, settled);
    app.update();
    let viewport = take();
    assert_eq!(viewport.decode_backlog, 0);
    assert!(viewport.lend_gpu);
    let (line, control) = report.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(line.starts_with("POST /tasks/control "));
    assert_eq!(
        control,
        TaskControlRequest {
            session_id: "session-1".to_owned(),
            task_id: "probe".to_owned(),
            action: TaskControlAction::Pause,
        }
    );
    release.send(()).unwrap();
    server.join().unwrap();
}

#[test]
fn trajectory_only_delta_replaces_the_overlay_without_rebuilding_the_scene() {
    use crate::trajectories::{sync_trajectory_overlay, WaypointBead};
    let mut app = session_app();
    app.add_systems(Update, sync_trajectory_overlay.after(poll_session_stream));
    let stream = install_test_stream(&mut app);
    let path = TrajectoryPath {
        id: "route".to_owned(),
        label: None,
        points: vec![[0.0; 3], [1.0; 3]],
        active: true,
        color: None,
    };
    let mut initial = snapshot(1, 1, &[(1, [0.0; 3])]);
    if let CatalogStreamEvent::Snapshot { trajectories, .. } = &mut initial {
        trajectories.push(path);
    }
    send(&stream, initial);
    app.update();
    let generation = app.world().resource::<ExplorerScene>().folder_generation;
    let beads = |app: &mut App| {
        let world = app.world_mut();
        world
            .query_filtered::<Entity, With<WaypointBead>>()
            .iter(world)
            .collect::<Vec<_>>()
    };
    let initial_beads = beads(&mut app);
    assert_eq!(initial_beads.len(), 2);

    send(&stream, delta(1, 1));
    app.update();
    assert_eq!(beads(&mut app), initial_beads);
    let mut clear = delta(1, 1);
    if let CatalogStreamEvent::Delta { trajectories, .. } = &mut clear {
        *trajectories = Some(Vec::new());
    }
    send(&stream, clear);
    app.update();
    assert!(beads(&mut app).is_empty());
    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(scene.folder_generation, generation);
    assert_eq!(
        scene.projection.score_label.as_deref(),
        Some("Stream scores")
    );
}

#[test]
fn resumed_epoch_without_activity_restores_safe_ceiling_and_busy_epoch_reapplies_yield() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);

    // Epoch 1 yields to 0 MiB while local GPU work runs.
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .lend_gpu_to_plugins = true;
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    send(&stream, activity(1, 1, true, Some(0)));
    app.update();
    assert_eq!(
        app.world()
            .resource::<SessionStreamTask>()
            .gpu_policy(mib_bytes(6144)),
        (0, true)
    );

    // Transport disconnect holds the lowered ceiling until a new epoch connects.
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .connected = false;
    app.world_mut()
        .resource_mut::<StartMenuState>()
        .set_status("Session disconnected, reconnecting");
    assert_eq!(
        app.world()
            .resource::<SessionStreamTask>()
            .gpu_policy(mib_bytes(6144)),
        (0, true)
    );

    // Epoch 2 reconnects after the server finished work (no Activity follows):
    // server-driven yield clears back to the 512 MiB safe ceiling, and status resets.
    let mut complete_snapshot = snapshot(2, 1, &[(1, [0.0; 3])]);
    if let CatalogStreamEvent::Snapshot { complete, .. } = &mut complete_snapshot {
        *complete = true;
    }
    send(&stream, complete_snapshot);
    send(
        &stream,
        CatalogStreamEvent::Progress {
            message: "Post-connect progress".to_owned(),
            source: None,
            count: None,
        },
    );
    app.update();
    let session = app.world().resource::<SessionStreamTask>();
    assert_eq!(session.gpu_policy(mib_bytes(6144)), (mib_bytes(512), false));
    assert_eq!(session.connection_status, None);
    assert_eq!(
        app.world().resource::<StartMenuState>().status,
        "Session connected."
    );

    // Epoch 3 reconnects while the server is still busy: snapshot + Activity(seq=1)
    // arrive together and re-apply the lowered ceiling in the same update.
    send(&stream, snapshot(3, 1, &[(1, [0.0; 3])]));
    send(&stream, activity(3, 1, true, Some(128)));
    app.update();
    assert_eq!(
        app.world()
            .resource::<SessionStreamTask>()
            .gpu_policy(mib_bytes(6144)),
        (mib_bytes(128), true)
    );
}

#[test]
fn session_without_explicit_ceiling_follows_slider_and_yields_on_activity() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let mut task = SessionStreamTask::from_health(
        HealthResponse {
            status: "ok".to_owned(),
            capabilities: advertise_capabilities(),
        },
        None,
    )
    .unwrap();
    task.stream = app
        .world_mut()
        .resource_mut::<SessionStreamTask>()
        .stream
        .take();
    task.source_request = Some(ProjectionRequest::new(10));
    app.insert_resource(task);

    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .lend_gpu_to_plugins = true;
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();
    assert_eq!(
        app.world()
            .resource::<SessionStreamTask>()
            .gpu_policy(mib_bytes(6144)),
        (mib_bytes(6144), false)
    );
    assert_eq!(
        app.world()
            .resource::<SessionStreamTask>()
            .gpu_policy(mib_bytes(10_240)),
        (mib_bytes(10_240), false)
    );

    send(&stream, activity(1, 1, true, Some(512)));
    app.update();
    assert_eq!(
        app.world()
            .resource::<SessionStreamTask>()
            .gpu_policy(mib_bytes(6144)),
        (mib_bytes(512), true)
    );

    // Clean reconnect without busy activity restores the full slider budget.
    send(&stream, snapshot(2, 1, &[(1, [0.0; 3])]));
    app.update();
    assert_eq!(
        app.world()
            .resource::<SessionStreamTask>()
            .gpu_policy(mib_bytes(6144)),
        (mib_bytes(6144), false)
    );
}

#[test]
fn viewer_advertises_v2_panel_theme_and_pole_label_capabilities_on_all_paths() {
    let standalone = test_scene().projection_request();
    let session_caps = advertise_capabilities();
    for cap in [
        spatial_api::CAPABILITY_PANEL_V2,
        spatial_api::CAPABILITY_THEME_SPEC,
        spatial_api::CAPABILITY_AXIS_POLE_LABELS,
    ] {
        assert!(
            standalone.has_capability(cap),
            "standalone request missing {cap}"
        );
        assert!(
            session_caps.iter().any(|entry| entry == cap),
            "session capabilities missing {cap}"
        );
    }
}

fn viewed(session: &str, layout: &str, event: CatalogStreamEvent) -> CatalogStreamEvent {
    let CatalogStreamEvent::Snapshot {
        panel,
        projection,
        complete,
        roots,
        stream_epoch,
        coord_revision,
        trajectories,
        applied_submit_seq,
        ..
    } = event
    else {
        unreachable!()
    };
    CatalogStreamEvent::Snapshot {
        panel,
        projection,
        complete,
        roots,
        session_id: Some(session.to_owned()),
        stream_epoch,
        coord_revision,
        trajectories,
        applied_submit_seq,
        submit_rejections: Vec::new(),
        view_key: Some(ViewKeyInput {
            sources: vec![SourceEntry {
                plugin_id: "core.local_fs".to_owned(),
                entry_id: "one".to_owned(),
                config: ControlValues::from([(
                    "path".to_owned(),
                    ControlValue::Text("E:/images".to_owned()),
                )]),
            }],
            layout_id: layout.to_owned(),
            view_values: ControlValues::new(),
        }),
    }
}

fn place_key_1(app: &mut App, at: Vec3) {
    let mut arrangement = app.world().resource::<CatalogLoadTask>().arrangement();
    arrangement.index_points(&app.world().resource::<ExplorerScene>().projection, true);
    let id = app.world().resource::<ExplorerScene>().projection.points[0].image_id;
    arrangement.place(id, ManualPlacement::Loose(at));
}

fn key_1_placement(app: &App) -> Option<ManualPlacement> {
    let scene = app.world().resource::<ExplorerScene>();
    let arrangement = app.world().resource::<CatalogLoadTask>().arrangement();
    arrangement
        .placement(scene.projection.points[0].image_id)
        .cloned()
}

#[test]
fn layouts_inside_one_session_switch_arrangements_and_come_back() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(
        &stream,
        viewed("session-1", "shapes", snapshot(1, 1, &[(1, [0.0; 3])])),
    );
    app.update();
    place_key_1(&mut app, Vec3::X);
    let shapes_view = app
        .world()
        .resource::<ArrangementStore>()
        .current_view()
        .map(str::to_owned);
    assert!(shapes_view
        .as_deref()
        .is_some_and(|view| !view.contains("session-1")));

    send(
        &stream,
        viewed("session-1", "dimensions", snapshot(2, 2, &[(1, [0.0; 3])])),
    );
    app.update();
    assert_eq!(key_1_placement(&app), None);
    place_key_1(&mut app, Vec3::Y);

    send(
        &stream,
        viewed("session-1", "shapes", snapshot(3, 3, &[(1, [0.0; 3])])),
    );
    app.update();
    assert_eq!(key_1_placement(&app), Some(ManualPlacement::Loose(Vec3::X)));
    assert_eq!(
        app.world()
            .resource::<ArrangementStore>()
            .current_view()
            .map(str::to_owned),
        shapes_view
    );
    send(
        &stream,
        viewed("session-1", "dimensions", snapshot(4, 4, &[(1, [0.0; 3])])),
    );
    app.update();
    assert_eq!(key_1_placement(&app), Some(ManualPlacement::Loose(Vec3::Y)));
}

#[test]
fn a_host_restart_reopens_the_same_arrangement_under_a_new_session() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(
        &stream,
        viewed("session-1", "shapes", snapshot(1, 1, &[(1, [0.0; 3])])),
    );
    app.update();
    place_key_1(&mut app, Vec3::Z);

    send(
        &stream,
        CatalogStreamEvent::SessionExpired {
            session_id: "session-1".to_owned(),
            reason: String::new(),
        },
    );
    app.update();
    let session = app.world().resource::<SessionStreamTask>();
    assert!(session.frame.is_none(), "the expired session is forgotten");
    assert_eq!(
        app.world().resource::<ArrangementStore>().current_view(),
        None
    );

    // The reconnect is a stream of its own; feed its answer directly.
    let (reopened, updates) = bounded(32);
    app.world_mut().resource_mut::<SessionStreamTask>().stream = Some(StreamConnection {
        load_cancel: Arc::default(),
        cancel: CancelToken::new(),
        updates,
    });
    send(
        &reopened,
        viewed("session-2", "shapes", snapshot(1, 1, &[(1, [0.0; 3])])),
    );
    app.update();
    assert_eq!(key_1_placement(&app), Some(ManualPlacement::Loose(Vec3::Z)));
    assert!(!app
        .world()
        .resource::<ArrangementStore>()
        .current_view()
        .unwrap()
        .contains("session-"));
}

#[test]
fn session_expired_answers_are_recognized() {
    assert!(is_session_expired_error("session_expired"));
    assert!(is_session_expired_error("Session expired: idle"));
    assert!(is_session_expired_error("Unknown session s-1"));
    assert!(!is_session_expired_error("Session request conflict"));
}

#[test]
fn viewport_retries_busy_and_transport_errors_but_drops_client_errors() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let (observed, requests) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        for response in [
            Some(("400 Bad Request", r#"{"error":"bad viewport"}"#)),
            Some(("503 Service Unavailable", r#"{"error":"session_busy"}"#)),
            None,
            Some(("204 No Content", "")),
        ] {
            let (mut socket, _) = listener.accept().unwrap();
            let (route, body) = read_request(&mut socket);
            assert!(route.starts_with("POST /viewport"));
            let request: ViewportRequest = serde_json::from_slice(&body).unwrap();
            let _ = observed.send(request.rejection_ack);
            if let Some((status, body)) = response {
                reply(&mut socket, status, body);
            }
        }
    });
    let sender = ViewportSender::start(client);
    let mut request = ViewportRequest {
        session_id: "test".into(),
        stream_epoch: 1,
        coord_revision: 1,
        position_cube: [0.0; 3],
        forward: [0.0, 0.0, 1.0],
        speed: 0.0,
        active: true,
        request_around_camera: false,
        nearest_point_key: None,
        yield_ack_seq: 0,
        rejection_ack: 1,
        yielded: false,
        effective_budget_bytes: 0,
        decode_backlog: 0,
        lend_gpu: false,
        ..Default::default()
    };
    sender.send(request.clone());
    assert_eq!(requests.recv_timeout(Duration::from_secs(3)).unwrap(), 1);
    assert_eq!(
        requests.recv_timeout(Duration::from_millis(600)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    );

    request.rejection_ack = 0;
    sender.send(request);
    for _ in 0..3 {
        assert_eq!(requests.recv_timeout(Duration::from_secs(3)).unwrap(), 0);
    }
    server.join().unwrap();
}

#[test]
fn an_expired_session_on_a_control_post_reopens_with_the_values_sent() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let (route, _) = read_request(&mut stream);
        assert!(route.starts_with("POST /catalog/stream"));
        write_stream(&mut stream, &[snapshot(1, 1, &[(1, [0.0; 3])])], true);

        let (mut socket, _) = listener.accept().unwrap();
        let (route, _) = read_request(&mut socket);
        assert!(route.starts_with("POST /projection"));
        reply(&mut socket, "410 Gone", r#"{"error":"session_expired"}"#);

        let (mut fresh, _) = listener.accept().unwrap();
        let (route, body) = read_request(&mut fresh);
        assert!(route.starts_with("POST /catalog/stream"));
        let request: ProjectionRequest = serde_json::from_slice(&body).unwrap();
        assert_eq!(request.session_id, None);
        assert_eq!(
            request.control_values.get("size"),
            Some(&ControlValue::Number(4.0))
        );
        write_stream(&mut fresh, &[snapshot(1, 1, &[(9, [0.0; 3])])], false);
    });
    let mut app = session_app();
    app.world_mut().resource_mut::<ExplorerScene>().client = client.clone();
    let mut session = session();
    session.start(client, ProjectionRequest::new(10), None);
    app.insert_resource(session).add_systems(
        Update,
        apply_control_submit_requests.after(poll_session_stream),
    );
    advance_until(&mut app, |app| {
        app.world().resource::<SessionStreamTask>().connected
    });
    {
        let mut controls = app.world_mut().resource_mut::<ControlPanelState>();
        controls.set_value("size", ControlValue::Number(4.0));
        controls.submit(None);
    }
    advance_until(&mut app, |app| {
        app.world()
            .resource::<ExplorerScene>()
            .projection
            .points
            .first()
            .is_some_and(|point| point.image_id == 9)
    });
    server.join().unwrap();
}

fn source_entry(entry_id: &str, path: &str) -> SourceEntry {
    SourceEntry {
        plugin_id: "core.local_fs".to_owned(),
        entry_id: entry_id.to_owned(),
        config: ControlValues::from([("path".to_owned(), ControlValue::Text(path.to_owned()))]),
    }
}

#[test]
fn changing_dynamic_sources_opens_a_fresh_session() {
    let client = SpatialApiClient::new("http://127.0.0.1:1");
    let mut request = ProjectionRequest::new(10);
    request.sources = vec![source_entry("one", "/media/first")];
    let frame = SessionFrame {
        id: "session-1".to_owned(),
        epoch: 1,
        coord_revision: 1,
    };

    let mut session = session();
    session.start(client.clone(), request.clone(), None);
    session.frame = Some(frame.clone());
    session.reset_scene = false;
    session.start(client.clone(), request.clone(), None);
    assert_eq!(session.frame, Some(frame.clone()), "same sources reattach");
    assert!(!session.reset_scene);

    let mut second = request;
    second.sources = vec![source_entry("one", "/media/second")];
    session.start(client, second, None);
    assert_eq!(
        session.frame, None,
        "other sources must not reuse the session"
    );
    assert!(session.reset_scene);
    session.stop();
}

#[test]
fn a_delta_after_a_reset_snapshot_in_one_poll_is_applied() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(
        &stream,
        snapshot(1, 1, &[(1, [0.0; 3]), (2, [1.0, 0.0, 0.0])]),
    );
    app.update();
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .reset_session();
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .reset_scene = true;

    let CatalogStreamEvent::Snapshot { mut projection, .. } =
        snapshot(1, 1, &[(7, [3.0, 0.0, 0.0])])
    else {
        unreachable!()
    };
    let added = projection.points.remove(0);
    send(
        &stream,
        snapshot(1, 1, &[(5, [0.0; 3]), (6, [1.0, 0.0, 0.0])]),
    );
    let mut follow_up = delta(1, 1);
    if let CatalogStreamEvent::Delta {
        upserts, removals, ..
    } = &mut follow_up
    {
        upserts.push(added);
        removals.push("key-5".to_owned());
    }
    send(&stream, follow_up);
    app.update();

    let mut keys: Vec<_> = app
        .world()
        .resource::<ExplorerScene>()
        .projection
        .points
        .iter()
        .filter_map(|point| point.point_key.clone())
        .collect();
    keys.sort();
    assert_eq!(keys, ["key-6", "key-7"]);
}

#[test]
fn a_host_qualified_dimensions_view_asks_for_its_older_axes() {
    const FOLDER: &str = "/media/photos";
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let server = std::thread::spawn(move || {
        let (mut list, _) = listener.accept().unwrap();
        read_request(&mut list);
        reply(
            &mut list,
            "200 OK",
            r#"{"plugins":[{"id":"example.layout","alias":"dimensions","name":"Layout",
                "version":"1","runtime":"rust","enabled":true,"builtin":false,
                "status":"running"}]}"#,
        );
        let (mut ask, _) = listener.accept().unwrap();
        let (request, _) = read_request(&mut ask);
        assert!(
            request.starts_with("POST /plugins/example.layout/legacy-axes "),
            "{request}"
        );
        reply(
            &mut ask,
            "200 OK",
            r#"{"axes":["std.created_at",null,null]}"#,
        );
    });

    let source = crate::sources_store::local_root_entry(FOLDER);
    let input = ViewKeyInput {
        sources: vec![source.clone()],
        layout_id: "dimensions::dimensions".to_owned(),
        view_values: ControlValues::from([(
            "dimensions::x_axis".to_owned(),
            ControlValue::Text("std.hierarchy".to_owned()),
        )]),
    };
    let mut wanted = input.clone();
    wanted.view_values.insert(
        "dimensions::x_axis".to_owned(),
        ControlValue::Text("std.created_at".to_owned()),
    );
    let target = wanted.canonical_json();

    let mut app = session_app();
    app.world_mut().resource_mut::<ExplorerScene>().client = client;
    app.world_mut()
        .resource_mut::<ArrangementStore>()
        .insert_test_view(ArrangementStore::view_key(
            &[FOLDER.to_owned()],
            &[],
            &ControlValues::from([("x".to_owned(), ControlValue::Number(0.0))]),
        ));
    let stream = install_test_stream(&mut app);
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .source_request
        .as_mut()
        .unwrap()
        .sources = vec![source];
    let mut opened = snapshot(1, 1, &[(1, [0.0; 3])]);
    if let CatalogStreamEvent::Snapshot { view_key, .. } = &mut opened {
        *view_key = Some(input);
    }
    send(&stream, opened);

    advance_until(&mut app, |app| {
        app.world()
            .resource::<ArrangementStore>()
            .test_contents(&target)
            .is_some()
    });
    server.join().unwrap();
}

#[test]
fn delayed_legacy_axes_restores_camera_when_default_pose_is_untouched() {
    use crate::arrangement_store::{remember_camera_pose, MigrationOutcome, SavedCamera};

    const FOLDER: &str = "/media/photos";
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (asked_tx, asked_rx) = std::sync::mpsc::channel::<()>();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let server = std::thread::spawn(move || {
        let (mut list, _) = listener.accept().unwrap();
        read_request(&mut list);
        reply(
            &mut list,
            "200 OK",
            r#"{"plugins":[{"id":"example.layout","alias":"dimensions","name":"Layout",
                "version":"1","runtime":"rust","enabled":true,"builtin":false,
                "status":"running"}]}"#,
        );
        let (mut ask, _) = listener.accept().unwrap();
        read_request(&mut ask);
        asked_tx.send(()).unwrap();
        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        reply(
            &mut ask,
            "200 OK",
            r#"{"axes":["std.created_at",null,null]}"#,
        );
    });

    let source = crate::sources_store::local_root_entry(FOLDER);
    let input = ViewKeyInput {
        sources: vec![source.clone()],
        layout_id: "dimensions::dimensions".to_owned(),
        view_values: ControlValues::from([(
            "dimensions::x_axis".to_owned(),
            ControlValue::Text("std.created_at".to_owned()),
        )]),
    };
    let view = input.canonical_json();
    let legacy_cam = SavedCamera {
        position: [12.0, 4.5, -7.25],
        yaw: 0.75,
        pitch: -0.25,
        base_speed: 6.0,
    };
    let numbered_key = ArrangementStore::view_key(
        &[FOLDER.to_owned()],
        &[],
        &ControlValues::from([("x".to_owned(), ControlValue::Number(0.0))]),
    );
    let mut app = session_app();
    app.add_systems(Update, remember_camera_pose.after(poll_session_stream));
    app.world_mut()
        .resource_mut::<ViewSettings>()
        .remember_camera = true;
    app.world_mut().resource_mut::<ExplorerScene>().client = client;
    {
        let mut store = app.world_mut().resource_mut::<ArrangementStore>();
        store.insert_test_camera(numbered_key, legacy_cam);
    }
    let stream = install_test_stream(&mut app);
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .source_request
        .as_mut()
        .unwrap()
        .sources = vec![source];
    let mut opened = snapshot(1, 1, &[(1, [0.0; 3])]);
    if let CatalogStreamEvent::Snapshot {
        view_key, complete, ..
    } = &mut opened
    {
        *view_key = Some(input);
        *complete = true;
    }
    send(&stream, opened);

    app.update();
    asked_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    // Run several idle frames with remember_camera_pose active before the
    // axis lookup answers: the default placed camera must not be saved.
    for _ in 0..4 {
        app.update();
    }
    assert_eq!(
        app.world()
            .resource::<ArrangementStore>()
            .migration_outcome(&view),
        Some(MigrationOutcome::Orphaned)
    );
    assert_eq!(
        app.world().resource::<ArrangementStore>().current_camera(),
        None,
        "automatic default placement must leave the deferred view empty"
    );

    release_tx.send(()).unwrap();
    advance_until(&mut app, |app| {
        app.world()
            .resource::<ArrangementStore>()
            .migration_outcome(&view)
            == Some(MigrationOutcome::Migrated)
    });
    server.join().unwrap();

    // Subsequent idle frames must keep the exact restored camera and pose.
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(
        app.world().resource::<ArrangementStore>().current_camera(),
        Some(legacy_cam)
    );
    let origin = app.world().resource::<ExplorerScene>().folders.origin;
    let mut query = app.world_mut().query::<(&Transform, &FlyCamera)>();
    let (transform, camera) = query.single(app.world()).unwrap();
    assert_eq!(
        transform.translation,
        origin + Vec3::from_array(legacy_cam.position)
    );
    assert_eq!(camera.yaw, legacy_cam.yaw);
    assert_eq!(camera.pitch, legacy_cam.pitch);
    assert_eq!(
        app.world().resource::<NavigationSettings>().base_speed,
        legacy_cam.base_speed
    );
}

#[test]
fn remember_camera_pose_skips_nonzero_origin_rounding_echo_and_honors_user_move() {
    use crate::arrangement_store::{remember_camera_pose, MigrationOutcome, SavedCamera};

    // Confirm the f32 round-trip actually shifts low bits on this platform.
    assert_ne!((1.1_f32 + 3.3_f32) - 3.3_f32, 1.1_f32);

    const FOLDER: &str = "/media/photos";
    let partial_cam = SavedCamera {
        position: [1.1, 1.1, 1.1],
        yaw: 0.2,
        pitch: -0.1,
        base_speed: 3.0,
    };
    let exact_cam = SavedCamera {
        position: [8.0, 2.0, -4.0],
        yaw: 1.0,
        pitch: 0.1,
        base_speed: 5.0,
    };
    let source = crate::sources_store::local_root_entry(FOLDER);
    let input = ViewKeyInput {
        sources: vec![source.clone()],
        layout_id: "dimensions::dimensions".to_owned(),
        view_values: ControlValues::from([(
            "dimensions::x_axis".to_owned(),
            ControlValue::Text("std.created_at".to_owned()),
        )]),
    };
    let view = input.canonical_json();
    let numbered_key = ArrangementStore::view_key(
        &[FOLDER.to_owned()],
        &[],
        &ControlValues::from([("x".to_owned(), ControlValue::Number(0.0))]),
    );
    let guess_key = ArrangementStore::view_key(
        &[FOLDER.to_owned()],
        &[],
        &ControlValues::from([("a".to_owned(), ControlValue::Bool(true))]),
    );

    for move_camera in [false, true] {
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (asked_tx, asked_rx) = std::sync::mpsc::channel::<()>();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
        let server = std::thread::spawn(move || {
            let (mut list, _) = listener.accept().unwrap();
            read_request(&mut list);
            reply(
                &mut list,
                "200 OK",
                r#"{"plugins":[{"id":"example.layout","alias":"dimensions","name":"Layout",
                    "version":"1","runtime":"rust","enabled":true,"builtin":false,
                    "status":"running"}]}"#,
            );
            let (mut ask, _) = listener.accept().unwrap();
            read_request(&mut ask);
            asked_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            reply(
                &mut ask,
                "200 OK",
                r#"{"axes":["std.created_at",null,null]}"#,
            );
        });

        let mut app = session_app();
        app.add_systems(Update, remember_camera_pose.after(poll_session_stream));
        app.world_mut()
            .resource_mut::<ViewSettings>()
            .remember_camera = true;
        app.world_mut().resource_mut::<ExplorerScene>().client = client;
        {
            let mut store = app.world_mut().resource_mut::<ArrangementStore>();
            store.insert_test_camera(numbered_key.clone(), exact_cam);
            store.insert_test_view(guess_key.clone());
            store.insert_test_camera(guess_key.clone(), partial_cam);
            store.insert_test_partial(&view, &guess_key);
        }
        let stream = install_test_stream(&mut app);
        app.world_mut()
            .resource_mut::<SessionStreamTask>()
            .source_request
            .as_mut()
            .unwrap()
            .sources = vec![source.clone()];
        let mut opened = snapshot(1, 1, &[(1, [0.0; 3])]);
        if let CatalogStreamEvent::Snapshot {
            view_key, complete, ..
        } = &mut opened
        {
            *view_key = Some(input.clone());
            *complete = true;
        }
        send(&stream, opened);
        app.update();
        asked_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        // Simulate a non-zero folder origin at which `(origin + pos) - origin != pos`.
        let origin = Vec3::splat(3.3);
        let placed_translation = origin + Vec3::from_array(partial_cam.position);
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .folders
            .origin = origin;
        {
            let mut query = app.world_mut().query::<(&mut Transform, &mut FlyCamera)>();
            let (mut transform, mut camera) = query.single_mut(app.world_mut()).unwrap();
            transform.translation = placed_translation;
            camera.yaw = partial_cam.yaw;
            camera.pitch = partial_cam.pitch;
        }
        app.world_mut()
            .resource_mut::<crate::catalog_load::InitialPlayerPlacement>()
            .record_placed(
                placed_translation,
                partial_cam.yaw,
                partial_cam.pitch,
                partial_cam.base_speed,
            );
        for _ in 0..3 {
            app.update();
        }
        assert_eq!(
            app.world().resource::<ArrangementStore>().current_camera(),
            Some(partial_cam),
            "non-zero origin round-trip must not echo into stored camera"
        );

        let moved_translation = placed_translation + Vec3::new(2.0, 0.0, 0.0);
        if move_camera {
            // Move the camera right before releasing the delayed lookup, even
            // before remember_camera_pose has had two matching idle frames.
            let mut query = app
                .world_mut()
                .query_filtered::<&mut Transform, With<FlyCamera>>();
            query.single_mut(app.world_mut()).unwrap().translation = moved_translation;
        }

        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            app.update();
            if app
                .world()
                .resource::<ArrangementStore>()
                .legacy_axes_probes(
                    &view,
                    &LegacyViewSources {
                        roots: vec![FOLDER.to_owned()],
                        url_catalogs: Vec::new(),
                        ..Default::default()
                    },
                )
                .is_empty()
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        server.join().unwrap();

        if move_camera {
            assert_eq!(
                app.world()
                    .resource::<ArrangementStore>()
                    .migration_outcome(&view),
                Some(MigrationOutcome::Partial),
                "a live camera move must block delayed migration"
            );
            let mut query = app
                .world_mut()
                .query_filtered::<&Transform, With<FlyCamera>>();
            assert_eq!(
                query.single(app.world()).unwrap().translation,
                moved_translation
            );
        } else {
            assert_eq!(
                app.world()
                    .resource::<ArrangementStore>()
                    .migration_outcome(&view),
                Some(MigrationOutcome::Migrated)
            );
            assert_eq!(
                app.world().resource::<ArrangementStore>().current_camera(),
                Some(exact_cam)
            );
        }
    }
}

#[test]
fn delayed_legacy_axes_with_remember_camera_off_keeps_moved_camera_on_snapshot() {
    use crate::arrangement_store::{MigrationOutcome, SavedCamera};

    const FOLDER: &str = "/media/photos";
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (asked_tx, asked_rx) = std::sync::mpsc::channel::<()>();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let server = std::thread::spawn(move || {
        let (mut list, _) = listener.accept().unwrap();
        read_request(&mut list);
        reply(
            &mut list,
            "200 OK",
            r#"{"plugins":[{"id":"example.layout","alias":"dimensions","name":"Layout",
                "version":"1","runtime":"rust","enabled":true,"builtin":false,
                "status":"running"}]}"#,
        );
        let (mut ask, _) = listener.accept().unwrap();
        read_request(&mut ask);
        asked_tx.send(()).unwrap();
        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        reply(
            &mut ask,
            "200 OK",
            r#"{"axes":["std.created_at",null,null]}"#,
        );
    });

    let source = crate::sources_store::local_root_entry(FOLDER);
    let input = ViewKeyInput {
        sources: vec![source.clone()],
        layout_id: "dimensions::dimensions".to_owned(),
        view_values: ControlValues::from([(
            "dimensions::x_axis".to_owned(),
            ControlValue::Text("std.created_at".to_owned()),
        )]),
    };
    let view = input.canonical_json();
    let numbered_key = ArrangementStore::view_key(
        &[FOLDER.to_owned()],
        &[],
        &ControlValues::from([("x".to_owned(), ControlValue::Number(0.0))]),
    );
    let guess_key = ArrangementStore::view_key(
        &[FOLDER.to_owned()],
        &[],
        &ControlValues::from([("a".to_owned(), ControlValue::Bool(true))]),
    );

    let mut app = session_app();
    app.world_mut()
        .resource_mut::<ViewSettings>()
        .remember_camera = false;
    app.world_mut().resource_mut::<ExplorerScene>().client = client;
    {
        let mut store = app.world_mut().resource_mut::<ArrangementStore>();
        store.insert_test_camera(
            numbered_key,
            SavedCamera {
                position: [1.0, 2.0, 3.0],
                yaw: 0.4,
                pitch: -0.2,
                base_speed: 4.0,
            },
        );
        store.insert_test_view(guess_key);
    }
    let stream = install_test_stream(&mut app);
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .source_request
        .as_mut()
        .unwrap()
        .sources = vec![source];
    let make_snapshot = |revision: u64| {
        let mut event = snapshot(1, revision, &[(1, [0.0; 3])]);
        if let CatalogStreamEvent::Snapshot {
            view_key,
            projection,
            ..
        } = &mut event
        {
            projection.points[0].path = "kept.png".to_owned();
            *view_key = Some(input.clone());
        }
        event
    };
    send(&stream, make_snapshot(1));
    app.update();
    asked_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    // User moves the camera while Remember Camera is off.
    let moved = Vec3::new(9.0, 7.0, 5.0);
    app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap()
        .translation = moved;

    // Deliver the lookup answer alongside a same-view snapshot.
    release_tx.send(()).unwrap();
    server.join().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    send(&stream, make_snapshot(2));
    advance_until(&mut app, |app| {
        app.world()
            .resource::<ArrangementStore>()
            .migration_outcome(&view)
            == Some(MigrationOutcome::Migrated)
    });

    let current_pos = app
        .world_mut()
        .query_filtered::<&Transform, With<FlyCamera>>()
        .single(app.world())
        .unwrap()
        .translation;
    assert_eq!(
        current_pos, moved,
        "delayed migration must not recenter camera when remember_camera is off"
    );
}

#[test]
fn delayed_legacy_axes_without_projection_update_refreshes_scene_layout() {
    use crate::arrangement_store::MigrationOutcome;

    const FOLDER: &str = "/media/photos";
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (asked_tx, asked_rx) = std::sync::mpsc::channel::<()>();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let server = std::thread::spawn(move || {
        let (mut list, _) = listener.accept().unwrap();
        read_request(&mut list);
        reply(
            &mut list,
            "200 OK",
            r#"{"plugins":[{"id":"example.layout","alias":"dimensions","name":"Layout",
                "version":"1","runtime":"rust","enabled":true,"builtin":false,
                "status":"running"}]}"#,
        );
        let (mut ask, _) = listener.accept().unwrap();
        read_request(&mut ask);
        asked_tx.send(()).unwrap();
        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        reply(
            &mut ask,
            "200 OK",
            r#"{"axes":["std.created_at",null,null]}"#,
        );
    });

    let source = crate::sources_store::local_root_entry(FOLDER);
    let input = ViewKeyInput {
        sources: vec![source.clone()],
        layout_id: "dimensions::dimensions".to_owned(),
        view_values: ControlValues::from([(
            "dimensions::x_axis".to_owned(),
            ControlValue::Text("std.created_at".to_owned()),
        )]),
    };
    let view = input.canonical_json();
    // Same-source entries must wait until the numbered axes resolve.
    let numbered_key = ArrangementStore::view_key(
        &[FOLDER.to_owned()],
        &[],
        &ControlValues::from([("x".to_owned(), ControlValue::Number(0.0))]),
    );
    let guess_key = ArrangementStore::view_key(
        &[FOLDER.to_owned()],
        &[],
        &ControlValues::from([("a".to_owned(), ControlValue::Bool(true))]),
    );

    let mut app = session_app();
    app.world_mut().resource_mut::<ExplorerScene>().client = client;
    {
        let mut store = app.world_mut().resource_mut::<ArrangementStore>();
        store.insert_test_view(numbered_key);
        store.insert_test_view(guess_key);
    }
    let stream = install_test_stream(&mut app);
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .source_request
        .as_mut()
        .unwrap()
        .sources = vec![source];
    let mut opened = snapshot(1, 1, &[(1, [0.0; 3])]);
    if let CatalogStreamEvent::Snapshot {
        view_key,
        projection,
        ..
    } = &mut opened
    {
        projection.points[0].path = "kept.png".to_owned();
        *view_key = Some(input);
    }
    send(&stream, opened);
    app.update();
    asked_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(
        (app.world().resource::<ExplorerScene>().image_points[0]
            .position
            .x)
            .abs()
            < 1e-4,
        "the point stays at its projected position while the axes resolve"
    );

    // Open a folder before the delayed lookup answers; same-view migration must
    // preserve open folder state while updating billboard placement.
    let folder = crate::folders::FolderKey::Group(Arc::from("cats"));
    app.world_mut()
        .resource_mut::<FolderViewState>()
        .toggle(&folder, 0.0);
    assert!(app.world().resource::<FolderViewState>().is_open(&folder));

    // Resolve delayed axis lookup with NO follow-up projection update.
    release_tx.send(()).unwrap();
    advance_until(&mut app, |app| {
        app.world()
            .resource::<ArrangementStore>()
            .migration_outcome(&view)
            == Some(MigrationOutcome::Migrated)
    });
    server.join().unwrap();

    assert!(
        app.world().resource::<FolderViewState>().is_open(&folder),
        "same-view delayed migration must keep open folder state"
    );
    let updated_x = app.world().resource::<ExplorerScene>().image_points[0]
        .position
        .x;
    assert!(
        (updated_x - 1.0).abs() < 1e-4,
        "a resolved arrangement refreshes the scene at x = 1, got {updated_x}"
    );
}

#[test]
fn sources_updated_updates_sources_in_place_without_restarting_session() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();

    let added = SourceEntry {
        entry_id: "src-added".to_owned(),
        plugin_id: "builtin:local-fs".to_owned(),
        config: ControlValues::from([(
            "path".to_owned(),
            ControlValue::Text("/data/generated".to_owned()),
        )]),
    };
    send(
        &stream,
        CatalogStreamEvent::SourcesUpdated {
            session_id: "session-1".to_owned(),
            sources: vec![added.clone()],
            roots: vec!["/data/generated".to_owned()],
            added_entry_id: Some("src-added".to_owned()),
            persist: false,
        },
    );
    app.update();

    let start_menu = app.world().resource::<StartMenuState>();
    assert_eq!(start_menu.sources, vec![added.clone()]);
    assert!(!start_menu.loading);
    let session = app.world().resource::<SessionStreamTask>();
    assert!(session.connected());
    assert!(session.supports_viewer_plugins());
    assert!(session.supports_resource_scheduler());
    assert!(session.supports_reactive_sessions());
    assert_eq!(
        session.source_request.as_ref().map(|r| r.sources.clone()),
        Some(vec![added])
    );
    assert!(
        !app.world_mut()
            .resource_mut::<StartMenuState>()
            .take_load_request(),
        "SourcesUpdated must update in place without triggering a full catalog reload"
    );
}

#[test]
fn source_approval_request_prompts_independently_of_item_actions_and_posts_user_decision() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (body_tx, body_rx) = crossbeam_channel::bounded::<String>(2);
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let body = req
                .split_once("\r\n\r\n")
                .map(|(_, b)| b.to_owned())
                .unwrap_or_default();
            let _ = body_tx.send(body);
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        }
    });

    let mut app = session_app();
    // Explicitly test with `item_actions_v1` unsupported (`ItemActions::new(false)`).
    app.insert_resource(ItemActions::new(false))
        .init_resource::<SourceApprovalPromptState>()
        .init_resource::<ContextMenu<SourceApprovalMenuCommand>>()
        .add_systems(Update, drive_source_approvals.after(poll_session_stream));
    app.world_mut().resource_mut::<ExplorerScene>().client =
        SpatialApiClient::new(format!("http://{addr}"));
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();

    send(
        &stream,
        CatalogStreamEvent::SourceApprovalRequest {
            session_id: "session-1".to_owned(),
            request_id: "req-42".to_owned(),
            plugin_id: "builtin:gen".to_owned(),
            plugin_label: "Generator".to_owned(),
            canonical_path: absolute_test_path("/srv/generated"),
            recursive: true,
            os_trusted: false,
        },
    );
    app.update();

    // Must open the dedicated confirmation modal — never auto-approved.
    assert!(
        app.world()
            .resource::<ContextMenu<SourceApprovalMenuCommand>>()
            .is_open(),
        "dedicated source-approval confirmation menu must open even without item_actions_v1"
    );
    let pending_id = {
        let actions = app.world().resource::<ItemActions>();
        let pending = actions
            .engine
            .next_source_approval()
            .expect("source approval modal must be queued");
        assert_eq!(pending.title(), "Add local folder?");
        assert!(pending
            .prompt_lines()
            .iter()
            .any(|line| line.contains(&absolute_test_path("/srv/generated"))));
        pending.id
    };
    assert!(
        body_rx.try_recv().is_err(),
        "must not POST before user clicks Allow/Deny"
    );

    // User clicks Allow once in the modal -> POST /sources/approval receives allow_once.
    app.world_mut()
        .resource_mut::<ContextMenu<SourceApprovalMenuCommand>>()
        .activate(
            SourceApprovalMenuCommand::Answer {
                id: pending_id,
                decision: SourceApprovalDecision::AllowOnce,
            },
            true,
        );
    app.update();

    let posted = body_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("POST /sources/approval should arrive");
    let parsed: serde_json::Value = serde_json::from_str(&posted).unwrap();
    assert_eq!(parsed["session_id"], "session-1");
    assert_eq!(parsed["request_id"], "req-42");
    assert_eq!(parsed["decision"], "allow_once");

    // Second request dismissed via closing the menu -> fails closed with deny.
    send(
        &stream,
        CatalogStreamEvent::SourceApprovalRequest {
            session_id: "session-1".to_owned(),
            request_id: "req-dismiss".to_owned(),
            plugin_id: "builtin:gen".to_owned(),
            plugin_label: "Generator".to_owned(),
            canonical_path: absolute_test_path("/srv/other"),
            recursive: false,
            os_trusted: false,
        },
    );
    app.update();
    assert!(app
        .world()
        .resource::<ContextMenu<SourceApprovalMenuCommand>>()
        .is_open());
    app.world_mut()
        .resource_mut::<ContextMenu<SourceApprovalMenuCommand>>()
        .close();
    app.update();

    let denied = body_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("dismissed approval must POST deny");
    let parsed_deny: serde_json::Value = serde_json::from_str(&denied).unwrap();
    assert_eq!(parsed_deny["request_id"], "req-dismiss");
    assert_eq!(parsed_deny["decision"], "deny");
    server.join().unwrap();
}

#[test]
fn source_approval_fails_closed_when_confirmation_ui_unavailable() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (body_tx, body_rx) = crossbeam_channel::bounded::<String>(1);
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 4096];
        let n = stream.read(&mut buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&buf[..n]).into_owned();
        let body = req
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_owned())
            .unwrap_or_default();
        let _ = body_tx.send(body);
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
    });

    // Neither `SourceApprovalPromptState` nor `ContextMenu<SourceApprovalMenuCommand>` is registered.
    let mut app = session_app();
    app.insert_resource(ItemActions::new(false))
        .add_systems(Update, drive_source_approvals.after(poll_session_stream));
    app.world_mut().resource_mut::<ExplorerScene>().client =
        SpatialApiClient::new(format!("http://{addr}"));
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();

    send(
        &stream,
        CatalogStreamEvent::SourceApprovalRequest {
            session_id: "session-1".to_owned(),
            request_id: "req-no-ui".to_owned(),
            plugin_id: "builtin:gen".to_owned(),
            plugin_label: "Generator".to_owned(),
            canonical_path: absolute_test_path("/srv/generated"),
            recursive: true,
            os_trusted: false,
        },
    );
    app.update();

    let posted = body_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("unavailable confirmation UI must fail closed with deny");
    let parsed: serde_json::Value = serde_json::from_str(&posted).unwrap();
    assert_eq!(parsed["request_id"], "req-no-ui");
    assert_eq!(parsed["decision"], "deny");
    server.join().unwrap();
}

#[test]
fn viewport_slot_replace_only_coalesces_triggers_within_same_coord_revision() {
    let make_req = |coord_rev: u64,
                    around: bool,
                    active: bool,
                    trigger: Option<ViewportTrigger>| ViewportRequest {
        session_id: "sess-1".to_owned(),
        stream_epoch: 1,
        coord_revision: coord_rev,
        position_cube: [0.0, 0.0, 5.0],
        forward: [0.0, 0.0, -1.0],
        speed: 0.0,
        active,
        request_around_camera: around,
        nearest_point_key: None,
        yield_ack_seq: 0,
        rejection_ack: 0,
        yielded: false,
        effective_budget_bytes: 0,
        decode_backlog: 0,
        lend_gpu: false,
        committed_vram_bytes: None,
        dwell_ms: 0,
        trigger,
        auto_reactive: false,
        slot_hint: None,
        slot_fraction: None,
        nearest_distance_cube: None,
    };

    // Same session + same coord_revision preserves Manual/Dwell/request_around_camera.
    let mut slot = ViewportSlot::default();
    slot.replace(make_req(7, true, true, Some(ViewportTrigger::Manual)));
    slot.replace(make_req(7, false, false, None));
    let merged = slot.request.as_ref().expect("merged request");
    assert!(merged.request_around_camera);
    assert!(merged.active);
    assert_eq!(merged.trigger, Some(ViewportTrigger::Manual));

    // Newer coord_revision MUST NOT inherit stale Manual/Dwell/around flags.
    slot.replace(make_req(8, false, false, None));
    let replaced = slot.request.as_ref().expect("replaced request");
    assert_eq!(replaced.coord_revision, 8);
    assert!(!replaced.request_around_camera);
    assert!(!replaced.active);
    assert_eq!(replaced.trigger, None);

    // Same check for Dwell -> newer coord_revision drops Dwell.
    slot.replace(make_req(8, false, true, Some(ViewportTrigger::Dwell)));
    slot.replace(make_req(9, false, false, None));
    let next = slot.request.as_ref().expect("next revision");
    assert_eq!(next.coord_revision, 9);
    assert_eq!(next.trigger, None);
}

#[test]
fn poll_control_submissions_queues_distinct_scopes_and_coalesces_same_scope() {
    use spatial_api::{ControlPanel, ControlValue, ControlWidget, TextCommitMode};

    let mut app = session_app();
    let send_event = install_test_stream(&mut app);
    let panel = ControlPanel {
        revision: 1,
        widgets: vec![
            ControlWidget::Text {
                id: "neg".to_owned(),
                label: "Neg".to_owned(),
                detail: None,
                value: String::new(),
                disabled: false,
                submits: true,
                placeholder: None,
                prefix: None,
                clearable: false,
                submit_on_enter: true,
                commit_mode: TextCommitMode::Blur,
                submit_action: None,
                persist: Default::default(),
            },
            ControlWidget::Toggle {
                id: "grid".to_owned(),
                label: "Grid".to_owned(),
                detail: None,
                value: true,
                disabled: false,
                submits: true,
                submit_action: None,
                persist: Default::default(),
            },
        ],
        ..ControlPanel::default()
    };
    send(
        &send_event,
        CatalogStreamEvent::Snapshot {
            panel,
            projection: Box::new(ProjectionPage::default()),
            complete: true,
            roots: Vec::new(),
            session_id: Some("session-1".to_owned()),
            stream_epoch: 1,
            coord_revision: 1,
            trajectories: Vec::new(),
            applied_submit_seq: 0,
            submit_rejections: Vec::new(),
            view_key: None,
        },
    );
    app.update();

    // Park a synthetic in-flight submission so new submits stay queued instead of firing HTTP.
    let (_tx, rx) = bounded(1);
    {
        let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
        session.submission = Some(ControlRequest {
            frame: SessionFrame {
                id: "session-1".to_owned(),
                epoch: 1,
                coord_revision: 1,
            },
            seq: 999,
            sequenced: true,
            values: ControlValues::new(),
            reply: rx,
        });
    }

    // Queue three submits: two for "neg" (must coalesce) followed by one for "grid" (must stay).
    {
        let mut controls = app.world_mut().resource_mut::<ControlPanelState>();
        controls.set_value("neg", ControlValue::Text("warm".to_owned()));
        controls.set_value("neg", ControlValue::Text("warmer".to_owned()));
        controls.set_value("grid", ControlValue::Bool(false));
    }

    app.world_mut()
        .resource_scope(|world, mut session: Mut<SessionStreamTask>| {
            world.resource_scope(|world, mut controls: Mut<ControlPanelState>| {
                let scene = world.resource::<ExplorerScene>();
                session.poll_control_submissions(scene, &mut controls);
            });
            let queued: Vec<_> = session
                .pending_submits
                .iter()
                .map(|submit| {
                    (
                        submit.activated.as_deref().map(str::to_owned),
                        submit.values.get("neg").map(ControlValue::as_text),
                        submit.values.get("grid").map(ControlValue::as_bool),
                    )
                })
                .collect();
            assert_eq!(
                queued,
                vec![
                    (
                        Some("neg".to_owned()),
                        Some("warmer".to_owned()),
                        Some(true)
                    ),
                    (
                        Some("grid".to_owned()),
                        Some("warmer".to_owned()),
                        Some(false)
                    ),
                ]
            );
        });
}

#[test]
fn a_queued_submit_replaced_across_polls_hands_its_edits_to_the_newer_one() {
    use spatial_api::{ControlPanel, ControlValue};

    let mut app = session_app();
    let send_event = install_test_stream(&mut app);
    let panel: ControlPanel = serde_json::from_str(
        r#"{"revision": 1, "widgets": [{"kind": "sections", "id": "bays", "sections": [
            {"id": "axes", "label": "Axes", "submit_action": "apply", "children": [
                {"kind": "text", "id": "neg", "label": "Neg", "value": "", "submits": false},
                {"kind": "text", "id": "pos", "label": "Pos", "value": "", "submits": false},
                {"kind": "button", "id": "apply", "label": "Apply"}
            ]}]}]}"#,
    )
    .expect("test panel parses");
    send(
        &send_event,
        CatalogStreamEvent::Snapshot {
            panel,
            projection: Box::new(ProjectionPage::default()),
            complete: true,
            roots: Vec::new(),
            session_id: Some("session-1".to_owned()),
            stream_epoch: 1,
            coord_revision: 1,
            trajectories: Vec::new(),
            applied_submit_seq: 0,
            submit_rejections: Vec::new(),
            view_key: None,
        },
    );
    app.update();

    // A request in flight keeps the two presses of Apply queued.
    let (_tx, rx) = bounded(1);
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .submission = Some(ControlRequest {
        frame: SessionFrame {
            id: "session-1".to_owned(),
            epoch: 1,
            coord_revision: 1,
        },
        seq: 0,
        sequenced: true,
        values: ControlValues::new(),
        reply: rx,
    });
    app.world_mut()
        .resource_scope(|world, mut session: Mut<SessionStreamTask>| {
            world.resource_scope(|world, mut controls: Mut<ControlPanelState>| {
                let scene = world.resource::<ExplorerScene>();
                for (control_id, value) in [("neg", "cold"), ("pos", "warm")] {
                    controls.set_value(control_id, ControlValue::Text(value.to_owned()));
                    controls.submit(Some("apply".to_owned()));
                    session.poll_control_submissions(scene, &mut controls);
                }
                assert_eq!(session.pending_submits.len(), 1);
                let queued = &session.pending_submits[0];
                assert_eq!(queued.values["neg"].as_text(), "cold");
                assert_eq!(queued.values["pos"].as_text(), "warm");

                // Both edits wait for the submit that is left.
                controls.reject_deferred_submit(queued.seq, "No such word".to_owned(), false);
                assert!(controls.is_edited("neg") && controls.is_edited("pos"));
            });
        });
}

#[test]
fn partial_nonzero_gpu_yield_waits_for_committed_vram_and_render_app_release() {
    let mut session = SessionStreamTask::from_health(
        HealthResponse {
            status: "ok".into(),
            capabilities: vec![
                CAPABILITY_DELTA_STREAM.to_owned(),
                CAPABILITY_ACTIVITY_EVENTS.to_owned(),
                CAPABILITY_GPU_YIELD_ACK.to_owned(),
            ],
        },
        Some(512),
    )
    .expect("session");
    session.accept_frame(SessionFrame {
        id: "session-1".into(),
        epoch: 1,
        coord_revision: 1,
    });
    // Nonzero partial yield target: 512 MiB with GPU lending active.
    session.lend_gpu_to_plugins = true;
    session.accept_activity("session-1", 1, 7, true, Some(512), None, None);

    let target = mib_bytes(512);
    let mut loading = ImageLoadingState::new(Vec::new(), target, 4, 0);
    loading.set_session_gpu_policy(target, true);
    loading.set_budgets_for_test(target, target);

    let mut bridge = BaseAtlasRenderBridge::default();
    // Simulate a 600 MiB atlas texture still retiring in RenderApp (> 512 MiB target!).
    bridge.simulate_pending_gpu_release_for_test(mib_bytes(600));
    session.update_yield_ack(&loading, None, Some(&bridge), None, None, None);
    assert!(
        !session.yielded,
        "partial nonzero GPU yield must NOT ack while retiring VRAM exceeds budget or GPU release is pending"
    );
    assert_ne!(session.yield_ack_seq, 7);

    // Even a small 16 MiB still-pending GPU release must keep `yielded == false`
    // until RenderApp actually drops the old texture!
    bridge.simulate_render_app_ack_for_test();
    bridge.simulate_pending_gpu_release_for_test(mib_bytes(16));
    session.update_yield_ack(&loading, None, Some(&bridge), None, None, None);
    assert!(
        !session.yielded,
        "partial nonzero GPU yield must wait for RenderApp release ack even when bytes <= budget"
    );

    // Once RenderApp acknowledges the release and committed VRAM <= 512 MiB, yield acks!
    bridge.simulate_render_app_ack_for_test();
    session.update_yield_ack(&loading, None, Some(&bridge), None, None, None);
    assert!(session.yielded);
    assert_eq!(session.yield_ack_seq, 7);
}

#[test]
fn yield_ack_accounts_for_retained_atlas_staging_ring_bytes() {
    let mut session = SessionStreamTask::from_health(
        HealthResponse {
            status: "ok".into(),
            capabilities: vec![
                CAPABILITY_DELTA_STREAM.to_owned(),
                CAPABILITY_ACTIVITY_EVENTS.to_owned(),
                CAPABILITY_GPU_YIELD_ACK.to_owned(),
            ],
        },
        Some(512),
    )
    .expect("session");
    session.accept_frame(SessionFrame {
        id: "session-1".into(),
        epoch: 1,
        coord_revision: 1,
    });
    session.lend_gpu_to_plugins = true;
    session.accept_activity("session-1", 1, 9, true, Some(0), None, None);

    let mut loading = ImageLoadingState::new(Vec::new(), 0, 4, 0);
    loading.set_session_gpu_policy(0, true);
    loading.set_budgets_for_test(0, 0);

    let mut bridge = BaseAtlasRenderBridge::default();
    // Simulate a 16 MiB retained staging ring still alive in RenderApp while
    // yielding to 0 MiB: yield MUST NOT ack until RenderApp frees staging.
    bridge.simulate_staging_ring_bytes_for_test(mib_bytes(16));
    bridge.queue_staging_release();
    session.update_yield_ack(&loading, None, Some(&bridge), None, None, None);
    assert!(
        !session.yielded,
        "GPU yield to 0 MiB must NOT ack while atlas staging ring bytes are still retained"
    );
    assert_ne!(session.yield_ack_seq, 9);

    // Once RenderApp processes the staging release and reports 0 staging bytes,
    // yield acks cleanly.
    bridge.simulate_render_app_ack_for_test();
    session.update_yield_ack(&loading, None, Some(&bridge), None, None, None);
    assert!(session.yielded);
    assert_eq!(session.yield_ack_seq, 9);
}

#[test]
fn same_budget_gpu_yield_releases_atlas_staging_ring_and_acks_without_manual_queue() {
    // Test BOTH a same-budget server yield (target == slider == 512 MiB) AND
    // a manual GPU yield (`manual_yield = true` with no budget decrease):
    // `apply_session_gpu_policy` must automatically queue a staging release
    // even when `enforce_total_budget` sees no budget shrink!
    for manual_yield in [false, true] {
        let mut session = SessionStreamTask::from_health(
            HealthResponse {
                status: "ok".into(),
                capabilities: vec![
                    CAPABILITY_DELTA_STREAM.to_owned(),
                    CAPABILITY_ACTIVITY_EVENTS.to_owned(),
                    CAPABILITY_GPU_YIELD_ACK.to_owned(),
                ],
            },
            Some(512),
        )
        .expect("session");
        session.accept_frame(SessionFrame {
            id: "session-1".into(),
            epoch: 1,
            coord_revision: 1,
        });
        session.lend_gpu_to_plugins = true;
        if manual_yield {
            session.manual_yield = true;
        } else {
            // Same-budget server yield: target_mib == slider (512 MiB).
            session.accept_activity("session-1", 1, 11, true, Some(512), None, None);
        }

        let bridge = BaseAtlasRenderBridge::default();
        bridge.simulate_staging_ring_bytes_for_test(mib_bytes(24));
        assert_eq!(bridge.staging_ring_bytes(), mib_bytes(24));
        assert!(!bridge.has_pending_staging_release());

        let mut app = App::new();
        let hud = SessionHudState {
            lend_gpu_to_plugins: true,
            ..Default::default()
        };
        app.insert_resource(session)
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .insert_resource(PauseMenuState::default())
            .insert_resource(BillboardControls::new(512, 0))
            .insert_resource(hud)
            .insert_resource(ImageLoadingState::new(Vec::new(), mib_bytes(512), 4, 0))
            .insert_resource(bridge)
            .insert_resource(crate::tier_classifier::BillboardTierStore::default())
            .add_systems(Update, apply_session_gpu_policy);

        // Run `apply_session_gpu_policy` — NO manual `queue_staging_release()`!
        app.update();

        let bridge = app.world().resource::<BaseAtlasRenderBridge>();
        assert!(
            bridge.has_pending_staging_release(),
            "same-budget yield (manual={manual_yield}) must automatically queue staging release"
        );
        assert!(
            bridge.has_pending_gpu_release(),
            "queued staging release must gate yield ack until RenderApp processes it"
        );

        // Before RenderApp processes the release, `update_yield_ack` must NOT ack.
        app.world_mut()
            .resource_scope(|world, mut session: Mut<SessionStreamTask>| {
                let loading = world.resource::<ImageLoadingState>();
                let bridge = world.resource::<BaseAtlasRenderBridge>();
                session.update_yield_ack(loading, None, Some(bridge), None, None, None);
                assert!(
                    !session.yielded,
                    "yield must wait for RenderApp staging release before acking"
                );
            });

        // Simulate one RenderApp step (drops staging ONLY if pending_staging_release was true).
        app.world_mut()
            .resource_mut::<BaseAtlasRenderBridge>()
            .simulate_render_app_step_for_test();
        assert_eq!(
            app.world()
                .resource::<BaseAtlasRenderBridge>()
                .staging_ring_bytes(),
            0,
            "staging ring bytes must drop to 0 on the very next RenderApp pass"
        );

        app.world_mut()
            .resource_scope(|world, mut session: Mut<SessionStreamTask>| {
                let loading = world.resource::<ImageLoadingState>();
                let bridge = world.resource::<BaseAtlasRenderBridge>();
                session.update_yield_ack(loading, None, Some(bridge), None, None, None);
                assert!(
                    session.yielded,
                    "yield must ack cleanly once RenderApp drops staging ring (manual={manual_yield})"
                );
                if !manual_yield {
                    assert_eq!(session.yield_ack_seq, 11);
                }
            });
    }
}

/// Points 1 to `count` in a row, more than fit into one frame.
fn row(count: usize) -> Vec<(usize, [f32; 3])> {
    assert!(count > INLINE_PAGE_POINTS);
    row_at(count, 0.0)
}

/// Points 1 to `count` in a row at `height`.
fn row_at(count: usize, height: f32) -> Vec<(usize, [f32; 3])> {
    (1..=count)
        .map(|id| (id, [id as f32, height, 0.0]))
        .collect()
}

/// Waits for the page being laid out and leaves it for the next frame.
/// Returns what it was laid out under.
fn finish_pending_page(app: &mut App) -> Option<FolderLayoutInput> {
    let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
    let pending = session
        .pending_page
        .as_mut()
        .expect("a page is being laid out");
    let next = pending
        .next
        .recv_timeout(Duration::from_secs(10))
        .expect("the page is laid out");
    let forecast = match &next.points {
        NextPoints::LaidOut(page) => Some(page.forecast.clone()),
        NextPoints::SameScene(_) => None,
    };
    let (send, receive) = bounded(1);
    assert!(send.send(next).is_ok());
    pending.next = receive;
    forecast
}

/// What the scene would be laid out under if nothing changed it.
fn current_layout(app: &App) -> FolderLayoutInput {
    let scene = app.world().resource::<ExplorerScene>();
    FolderViewState::clone(app.world().resource()).layout_input(
        scene.billboard_world_size,
        &scene.folders,
        &app.world().resource::<CatalogLoadTask>().arrangement(),
    )
}

fn shown_points(app: &App) -> usize {
    app.world()
        .resource::<ExplorerScene>()
        .projection
        .points
        .len()
}

#[test]
fn a_large_page_reaches_the_scene_whole_in_a_later_frame() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(
        &stream,
        viewed("session-1", "shapes", snapshot(1, 1, &[(1, [0.0; 3])])),
    );
    app.update();
    let view = |app: &App| {
        app.world()
            .resource::<ArrangementStore>()
            .current_view()
            .map(str::to_owned)
    };
    let first_view = view(&app);

    let mut large = snapshot(2, 7, &row(600));
    if let CatalogStreamEvent::Snapshot { panel, .. } = &mut large {
        panel.revision = 11;
        panel.summary = "Second panel".into();
    }
    send(&stream, viewed("session-1", "dimensions", large));
    // Read only once the page is on show, so it cannot overtake it.
    let mut remove = delta(2, 7);
    if let CatalogStreamEvent::Delta { removals, .. } = &mut remove {
        removals.push("key-600".to_owned());
    }
    app.update();
    send(&stream, remove);
    assert_eq!(shown_points(&app), 1);
    assert_eq!(view(&app), first_view);
    assert_eq!(
        app.world().resource::<ControlPanelState>().panel().summary,
        "Stream panel"
    );
    let session = app.world().resource::<SessionStreamTask>();
    assert_eq!(session.coord_revision(), 1);
    assert!(session.page_pending());
    finish_pending_page(&mut app);

    app.update();
    assert_eq!(shown_points(&app), 600);
    assert_ne!(view(&app), first_view);
    assert_eq!(
        app.world().resource::<ControlPanelState>().panel().summary,
        "Second panel"
    );
    let scene = app.world().resource::<ExplorerScene>();
    assert_eq!(scene.image_points.len(), 600);
    let session = app.world().resource::<SessionStreamTask>();
    assert_eq!(session.coord_revision(), 7);
    assert!(session.index.is_coherent_with(&scene.projection.points));

    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .last_projection_rebuild = None;
    app.update();
    finish_pending_page(&mut app);
    app.update();
    assert_eq!(shown_points(&app), 599);
    let scene = app.world().resource::<ExplorerScene>();
    assert!(app
        .world()
        .resource::<SessionStreamTask>()
        .index
        .is_coherent_with(&scene.projection.points));
}

#[test]
fn a_large_page_swap_keeps_what_the_user_has_going() {
    let mut app = session_app();
    app.init_resource::<crate::arrangement_history::ArrangementHistory>()
        .init_resource::<crate::live_windows::WindowArrangement>()
        .init_resource::<SelectionState>();
    let stream = install_test_stream(&mut app);
    send(
        &stream,
        viewed("session-1", "shapes", snapshot(1, 1, &row(600))),
    );
    app.update();
    finish_pending_page(&mut app);
    app.update();
    let point = app.world().resource::<ExplorerScene>().image_points[0].clone();
    let (entity, texture) = make_test_resident(app.world_mut(), point);
    app.world_mut()
        .resource_mut::<SelectionState>()
        .select_only_images([1, 2]);
    let record = |app: &mut App| {
        app.world_mut()
            .run_system_cached(
                |mut history: ResMut<crate::arrangement_history::ArrangementHistory>,
                 task: Res<CatalogLoadTask>,
                 windows: Res<crate::live_windows::WindowArrangement>| {
                    history.record(&task.arrangement(), &windows);
                },
            )
            .unwrap();
    };
    record(&mut app);

    send(&stream, upsert(added_point(900)));
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .last_projection_rebuild = None;
    app.update();
    finish_pending_page(&mut app);
    // The user moves an image and opens a folder while the page is laid out.
    let folder = crate::folders::FolderKey::group("elsewhere");
    app.world()
        .resource::<CatalogLoadTask>()
        .arrangement()
        .place(3, ManualPlacement::Loose(Vec3::new(5.0, 6.0, 7.0)));
    record(&mut app);
    app.world_mut()
        .resource_mut::<FolderViewState>()
        .toggle(&folder, 1.0);
    app.update();

    assert_eq!(shown_points(&app), 601);
    let scene = app.world().resource::<ExplorerScene>();
    let moved = scene.image_points.iter().find(|point| point.image_id == 3);
    assert_eq!(moved.unwrap().position, Vec3::new(5.0, 6.0, 7.0));
    let folder_view = app.world().resource::<FolderViewState>();
    assert!(folder_view.is_open(&folder));
    assert_eq!(scene.folders.revision, folder_view.revision());
    let selected: HashSet<_> = app
        .world()
        .resource::<SelectionState>()
        .selected()
        .collect();
    assert_eq!(selected, HashSet::from([1, 2]));
    let loading = app.world().resource::<ImageLoadingState>();
    assert_eq!(loading.loaded_entity(1), Some(entity));
    assert!(app.world().resource::<Assets<Image>>().contains(texture));
    let history = app
        .world()
        .resource::<crate::arrangement_history::ArrangementHistory>();
    assert!(history.can_undo());
}

#[test]
fn a_large_page_is_laid_out_once_for_the_view_it_opens() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let show = |app: &mut App, layout: &str, epoch: u64| {
        send(
            &stream,
            viewed("session-1", layout, snapshot(epoch, epoch, &row(600))),
        );
        app.update();
        let forecast = finish_pending_page(app).expect("a new layout");
        app.update();
        assert_eq!(shown_points(app), 600);
        assert!(
            forecast.same_layout(&current_layout(app)),
            "{layout} was laid out under something else"
        );
    };
    show(&mut app, "shapes", 1);
    place_key_1(&mut app, Vec3::X);
    show(&mut app, "dimensions", 2);
    assert_eq!(key_1_placement(&app), None);
    show(&mut app, "shapes", 3);
    assert_eq!(key_1_placement(&app), Some(ManualPlacement::Loose(Vec3::X)));
}

#[test]
fn a_large_page_brings_what_its_media_probes_go_by() {
    let mut app = session_app();
    app.init_resource::<MediaProbes>();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &row(600)));
    app.update();
    finish_pending_page(&mut app);
    app.update();
    let scene = app.world().resource::<ExplorerScene>();
    let probes = app.world().resource::<MediaProbes>();
    assert_eq!(
        probes.media(),
        &probed_media(&scene.projection.points, Some("session-1"))
    );
    // Nothing is left for `sync_media_probes` to do.
    assert_eq!(probes.scene_generation, Some(scene.folder_generation));
}

#[test]
fn a_page_of_a_session_that_ended_never_reaches_the_scene() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();
    send(&stream, snapshot(1, 1, &row(600)));
    app.update();
    finish_pending_page(&mut app);
    let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
    session.reset_session();
    session.reset_scene = true;
    app.update();
    assert_eq!(shown_points(&app), 0);
    let session = app.world().resource::<SessionStreamTask>();
    assert!(!session.page_pending());
    assert!(session.stable_positions.is_empty());
}

#[test]
fn stopping_a_load_keeps_the_page_that_had_arrived() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &row(600)));
    app.update();
    let client = SpatialApiClient::new("http://127.0.0.1:1");
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .stop_loading(&client);
    finish_pending_page(&mut app);
    app.update();
    assert_eq!(shown_points(&app), 600);
}

#[test]
fn no_viewport_is_reported_in_coordinates_that_are_not_on_show_yet() {
    let mut app = session_app();
    app.init_resource::<PauseMenuState>()
        .init_resource::<spatial_viewer_ui::ControlBindings>()
        .init_resource::<spatial_viewer_ui::ControlInputState>()
        .init_resource::<spatial_viewer_ui::TypingFocus>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_systems(Update, report_session_viewport.after(poll_session_stream));
    let stream = install_test_stream(&mut app);
    app.world_mut().resource_mut::<SessionStreamTask>().viewport = Some(ViewportSender::start(
        SpatialApiClient::new("http://127.0.0.1:1"),
    ));
    let reported = |app: &App| {
        let session = app.world().resource::<SessionStreamTask>();
        let last = session.cadence.last_state.as_ref();
        last.map(|state| state.frame.coord_revision)
    };
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();
    assert_eq!(reported(&app), Some(1));
    send(&stream, snapshot(2, 2, &row(600)));
    app.update();
    assert_eq!(reported(&app), Some(1));
    finish_pending_page(&mut app);
    app.update();
    assert_eq!(reported(&app), Some(2));
}

/// Runs frames until the stream is read and nothing is being laid out.
fn settle(app: &mut App) {
    loop {
        app.update();
        let session = app.world().resource::<SessionStreamTask>();
        if session.page_pending() {
            finish_pending_page(app);
        } else if session
            .stream
            .as_ref()
            .is_none_or(|stream| stream.updates.is_empty())
        {
            return;
        }
    }
}

/// The heights the points stand at.
fn shown_heights(app: &App) -> std::collections::BTreeSet<i32> {
    let points = &app.world().resource::<ExplorerScene>().projection.points;
    points
        .iter()
        .map(|point| point.position[1] as i32)
        .collect()
}

#[test]
fn of_two_coordinate_revisions_in_one_frame_the_newer_one_shows() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &row_at(3, 0.0)));
    app.update();
    send(&stream, snapshot(1, 2, &row_at(3, 20.0)));
    send(&stream, snapshot(1, 3, &row_at(3, 30.0)));
    app.update();
    assert_eq!(shown_heights(&app), [30].into());
}

#[test]
fn of_the_coordinate_revisions_that_arrive_during_a_layout_the_newest_shows() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &row_at(600, 10.0)));
    app.update();
    send(&stream, snapshot(1, 2, &row_at(600, 20.0)));
    send(&stream, snapshot(1, 3, &row_at(600, 30.0)));
    settle(&mut app);
    assert_eq!(shown_heights(&app), [30].into());
    send(&stream, snapshot(1, 3, &row_at(600, 30.0)));
    settle(&mut app);
    assert_eq!(shown_heights(&app), [30].into());
}

/// A number below `limit`, the next of the sequence `state` is at.
fn random(state: &mut u64, limit: usize) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize % limit
}

/// Sends random snapshots and deltas, read in random batches. Where a point
/// stands follows from the revision, so what must show in the end is known.
fn show_random_pages(seed: u64, revisions_change: bool) {
    let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    let mut expected = std::collections::BTreeSet::new();
    let mut revision = 1;
    let height = |revision: u64| revision as f32 * 10.0;
    for step in 0..60 {
        if step == 0 || random(&mut rng, 4) == 0 {
            revision += u64::from(revisions_change && random(&mut rng, 2) == 0);
            let count = [3, 40, 501, 900][random(&mut rng, 4)];
            send(
                &stream,
                snapshot(1, revision, &row_at(count, height(revision))),
            );
            expected = (1..=count).collect();
        } else {
            let mut event = delta(1, revision);
            if let CatalogStreamEvent::Delta {
                upserts, removals, ..
            } = &mut event
            {
                let ids: std::collections::BTreeSet<_> = (0..random(&mut rng, 30))
                    .map(|_| 1 + random(&mut rng, 1200))
                    .collect();
                for id in ids {
                    if random(&mut rng, 2) == 0 {
                        let mut point = added_point(id);
                        point.position = [id as f32, height(revision), 0.0];
                        upserts.push(point);
                        expected.insert(id);
                    } else {
                        removals.push(format!("key-{id}"));
                        expected.remove(&id);
                    }
                }
            }
            send(&stream, event);
        }
        if random(&mut rng, 5) == 0 {
            app.world_mut()
                .resource_mut::<FolderViewState>()
                .toggle(&crate::folders::FolderKey::group("elsewhere"), 1.0);
        }
        for _ in 0..random(&mut rng, 3) {
            app.update();
        }
        if stream.len() > 25 {
            settle(&mut app);
        }
    }
    let mut last = delta(1, revision);
    if let CatalogStreamEvent::Delta { complete, .. } = &mut last {
        *complete = Some(true);
    }
    send(&stream, last);
    settle(&mut app);

    let scene = app.world().resource::<ExplorerScene>();
    let points = &scene.projection.points;
    let shown: std::collections::BTreeSet<_> = points.iter().map(|point| point.image_id).collect();
    assert_eq!(shown, expected, "seed {seed}");
    assert_eq!(scene.image_points.len(), expected.len(), "seed {seed}");
    let session = app.world().resource::<SessionStreamTask>();
    assert!(session.index.is_coherent_with(points), "seed {seed}");
    let heights = expected.iter().map(|_| height(revision) as i32).collect();
    assert_eq!(shown_heights(&app), heights, "seed {seed}");
}

#[test]
fn random_pages_end_in_the_newest_points_and_coordinates() {
    for seed in 1..=20 {
        show_random_pages(seed, false);
        show_random_pages(seed, true);
    }
}

/// Stops the load and loads the same sources again. Returns the stream of
/// the session that opens.
fn stop_and_load_again(app: &mut App) -> crossbeam_channel::Sender<StreamUpdate> {
    let client = SpatialApiClient::new("http://127.0.0.1:1");
    let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
    let capability = CAPABILITY_SESSION_LOAD_CONTROL.to_owned();
    session.capabilities.insert(capability);
    session.stop_loading(&client);
    session.start(client, ProjectionRequest::new(10), None);
    connect_test_stream(&mut session)
}

/// `event` as a session named `id` sends it.
fn from_session(id: &str, mut event: CatalogStreamEvent) -> CatalogStreamEvent {
    if let CatalogStreamEvent::Snapshot { session_id, .. } = &mut event {
        *session_id = Some(id.to_owned());
    }
    event
}

#[test]
fn a_page_of_a_stopped_session_stays_out_of_the_next_one() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
    app.update();
    let mut page = snapshot(1, 1, &row(600));
    if let CatalogStreamEvent::Snapshot {
        submit_rejections, ..
    } = &mut page
    {
        submit_rejections.push(spatial_api::SubmitRejection {
            serial: 5,
            submit_seq: 1,
            message: "Not now".to_owned(),
            clear_drafts: false,
        });
    }
    send(&stream, page);
    app.update();
    assert!(app.world().resource::<SessionStreamTask>().page_pending());

    let stream = stop_and_load_again(&mut app);
    settle(&mut app);
    assert_eq!(shown_points(&app), 1);
    // The next session counts its rejections from one again.
    assert_eq!(app.world().resource::<SessionStreamTask>().rejection_ack, 0);

    send(
        &stream,
        from_session("session-2", snapshot(1, 1, &row(700))),
    );
    settle(&mut app);
    assert_eq!(shown_points(&app), 700);
}

#[test]
fn streamed_media_is_not_marked_with_a_session_whose_page_does_not_show_yet() {
    let mut app = session_app();
    app.init_resource::<MediaProbes>().add_systems(
        Update,
        crate::download_folder::sync_media_probes.after(poll_session_stream),
    );
    let streamed = |mut event| {
        if let CatalogStreamEvent::Snapshot { projection, .. } = &mut event {
            for point in &mut projection.points {
                point.web = Some(spatial_api::WebMedia {
                    source_url: "https://example.com/v".to_owned(),
                    streamed: true,
                    links_to: None,
                });
            }
        }
        event
    };
    let sessions = |app: &App| -> HashSet<Option<String>> {
        let media = app.world().resource::<MediaProbes>().media().values();
        media
            .map(|media| media.session_id.as_deref().map(str::to_owned))
            .collect()
    };
    let stream = install_test_stream(&mut app);
    send(&stream, streamed(snapshot(1, 1, &[(1, [0.0; 3])])));
    app.update();
    assert_eq!(sessions(&app), [Some("session-1".to_owned())].into());

    let stream = stop_and_load_again(&mut app);
    let page = from_session("session-2", streamed(snapshot(1, 1, &row(600))));
    send(&stream, page);
    // Something lays the points on show out again meanwhile.
    app.world_mut()
        .resource_mut::<ExplorerScene>()
        .folder_generation += 1;
    app.update();
    assert_eq!(shown_points(&app), 1);
    assert!(!sessions(&app).contains(&Some("session-2".to_owned())));

    settle(&mut app);
    assert_eq!(shown_points(&app), 600);
    assert_eq!(sessions(&app), [Some("session-2".to_owned())].into());
}

#[test]
fn a_change_to_a_small_page_copies_none_of_it() {
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, snapshot(1, 1, &row_at(3, 0.0)));
    app.update();
    let parts = |app: &App| {
        let session = app.world().resource::<SessionStreamTask>();
        let scene = app.world().resource::<ExplorerScene>();
        (
            scene.projection.points.as_ptr() as usize,
            Arc::as_ptr(&session.index) as usize,
            Arc::as_ptr(&session.stable_positions) as usize,
        )
    };
    let before = parts(&app);
    let mut changed = added_point(2);
    changed.path = "elsewhere.png".to_owned();
    let mut event = upsert(changed);
    if let CatalogStreamEvent::Delta { complete, .. } = &mut event {
        *complete = Some(true);
    }
    send(&stream, event);
    app.update();
    let scene = app.world().resource::<ExplorerScene>();
    let paths = scene.projection.points.iter().map(|point| &point.path);
    assert!(paths.into_iter().any(|path| path == "elsewhere.png"));
    assert_eq!(parts(&app), before);
}

#[test]
fn a_source_the_host_added_outlives_the_page_it_came_with() {
    for expired in [false, true] {
        let mut app = session_app();
        let stream = install_test_stream(&mut app);
        send(&stream, snapshot(1, 1, &[(1, [0.0; 3])]));
        app.update();
        send(&stream, snapshot(1, 1, &row(600)));
        let sources = vec![source_entry("old", "/old"), source_entry("added", "/added")];
        send(
            &stream,
            CatalogStreamEvent::SourcesUpdated {
                session_id: "session-1".to_owned(),
                sources: sources.clone(),
                roots: vec!["/old".to_owned(), "/added".to_owned()],
                added_entry_id: None,
                persist: false,
            },
        );
        app.update();

        // The page is dropped before it is laid out.
        let client = SpatialApiClient::new("http://127.0.0.1:1");
        let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
        assert!(session.page_pending());
        if expired {
            session.reset_scene = true;
            session.reopen_expired_session(&client, "");
        } else {
            let mut request = ProjectionRequest::new(10);
            request.force_reload = true;
            session.start(client, request, None);
        }
        assert!(!session.page_pending());
        let _stream = connect_test_stream(&mut session);
        settle(&mut app);

        assert_eq!(app.world().resource::<StartMenuState>().sources, sources);
    }
}

#[test]
fn a_large_page_settles_the_submit_it_reports_applied() {
    let sized = |size, applied_submit_seq, epoch| {
        let mut event = sized_snapshot(size, applied_submit_seq);
        let CatalogStreamEvent::Snapshot {
            projection: large, ..
        } = snapshot(1, 1, &row(600))
        else {
            unreachable!()
        };
        if let CatalogStreamEvent::Snapshot {
            projection,
            stream_epoch,
            ..
        } = &mut event
        {
            *projection = large;
            *stream_epoch = epoch;
        }
        event
    };
    let mut app = session_app();
    app.add_systems(
        Update,
        apply_control_submit_requests.before(poll_session_stream),
    );
    let stream = install_test_stream(&mut app);
    send(&stream, sized(1.0, 0, 1));
    settle(&mut app);
    let seq = {
        let mut controls = app.world_mut().resource_mut::<ControlPanelState>();
        controls.set_value("size", ControlValue::Number(4.4));
        controls.submit(Some("size".to_owned()));
        controls.take_pending_submit().unwrap().seq
    };
    let (_unanswered, reply) = bounded(1);
    let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
    let frame = session.frame.clone().unwrap();
    session.submission = Some(ControlRequest {
        reply,
        frame,
        seq,
        sequenced: true,
        values: ControlValues::new(),
    });

    // The stream resumes under a new epoch, which gives the request up, and
    // its first page says the server applied it, rounded.
    send(&stream, sized(4.0, seq, 2));
    app.update();
    assert!(app.world().resource::<SessionStreamTask>().page_pending());
    settle(&mut app);
    app.update();

    let controls = app.world().resource::<ControlPanelState>();
    assert_eq!(controls.value("size"), Some(&ControlValue::Number(4.0)));
    assert!(!controls.is_edited("size"));
}

#[test]
fn a_folder_change_landing_before_the_page_counts_its_labels_once() {
    let labelled = |label: &str| {
        let mut event = snapshot(1, 1, &row(600));
        if let CatalogStreamEvent::Snapshot { projection, .. } = &mut event {
            for point in &mut projection.points {
                point.group = Some(spatial_api::PointGroup {
                    key: "album".to_owned(),
                    index: [0; 3],
                    offset: point.position,
                });
                point.coordinate_labels[0] = Some(label.to_owned());
            }
        }
        event
    };
    let shared = |app: &App| {
        app.world().resource::<ExplorerScene>().folders.folders[0].shared_coordinates[0].clone()
    };
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, labelled("before"));
    settle(&mut app);
    assert_eq!(shared(&app).as_deref(), Some("before"));

    // Every image in the folder gets a new label, along with a change that
    // needs a new page.
    let before = app.world().resource::<ExplorerScene>().projection.clone();
    let CatalogStreamEvent::Snapshot { projection, .. } = labelled("after") else {
        unreachable!()
    };
    let mut labels = delta(1, 1);
    if let CatalogStreamEvent::Delta { upserts, .. } = &mut labels {
        *upserts = projection.points;
    }
    send(&stream, labels);
    let mut unknown = delta(1, 1);
    if let CatalogStreamEvent::Delta { removals, .. } = &mut unknown {
        removals.push("key-unknown".to_owned());
    }
    send(&stream, unknown);
    let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
    session.last_projection_rebuild = None;
    app.update();

    assert!(app.world().resource::<SessionStreamTask>().page_pending());

    // The folder was being opened meanwhile, from the images as they were, and
    // that lands first.
    let mut folder_view = app.world_mut().resource_mut::<FolderViewState>();
    folder_view.toggle(&FolderKey::group("album"), 1.0);
    let mut folder_view = folder_view.clone();
    let scene = app.world().resource::<ExplorerScene>();
    let task = app.world().resource::<CatalogLoadTask>();
    let opened = folder_view.layout_input(
        scene.billboard_world_size,
        &scene.folders,
        &task.arrangement(),
    );
    let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
    let pending = session.pending_page.as_mut().unwrap();
    let (send_page, receive) = bounded(1);
    let page = std::mem::replace(&mut pending.next, receive);
    let mut task = app.world_mut().resource_mut::<CatalogLoadTask>();
    task.start_relayout(before, opened);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !app.world_mut().resource_mut::<CatalogLoadTask>().is_idle() {
        assert!(Instant::now() < deadline, "the folder never opened");
        std::thread::sleep(Duration::from_millis(1));
        app.update();
    }
    let page = page.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(send_page.send(page).is_ok());
    settle(&mut app);

    assert_eq!(shared(&app).as_deref(), Some("after"));
}

#[test]
fn a_stopped_sessions_rejections_do_not_hide_the_next_ones() {
    let rejected = |serial, message: &str, mut event| {
        if let CatalogStreamEvent::Snapshot {
            submit_rejections, ..
        } = &mut event
        {
            submit_rejections.push(spatial_api::SubmitRejection {
                serial,
                submit_seq: 1,
                message: message.to_owned(),
                clear_drafts: false,
            });
        }
        event
    };
    let mut app = session_app();
    let stream = install_test_stream(&mut app);
    send(&stream, rejected(5, "old", snapshot(1, 1, &row(600))));
    app.update();
    let client = SpatialApiClient::new("http://127.0.0.1:1");
    app.world_mut()
        .resource_mut::<SessionStreamTask>()
        .stop_loading(&client);
    settle(&mut app);

    let mut session = app.world_mut().resource_mut::<SessionStreamTask>();
    session.start(client, ProjectionRequest::new(10), None);
    let stream = connect_test_stream(&mut session);
    let page = from_session("session-2", snapshot(1, 1, &[(1, [0.0; 3])]));
    send(&stream, rejected(1, "new", page));
    settle(&mut app);

    let controls = app.world().resource::<ControlPanelState>();
    assert_eq!(controls.last_error.as_deref(), Some("new"));
}
