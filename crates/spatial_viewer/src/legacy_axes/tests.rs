use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

use bevy::prelude::Vec3;
use spatial_api::{ControlValue, ControlValues, PluginsListResponse, ProjectionPage};

use super::*;
use crate::arrangement_store::{LegacyViewSources, SavedCamera};

const FACETS: [&str; 3] = ["std.hierarchy", "std.created_at", "std.media_length_bucket"];

fn local_source() -> SourceEntry {
    SourceEntry {
        plugin_id: "core.local_fs".to_owned(),
        entry_id: "one".to_owned(),
        config: ControlValues::from([(
            "path".to_owned(),
            ControlValue::Text("/media/photos".to_owned()),
        )]),
    }
}

fn legacy_sources() -> LegacyViewSources {
    LegacyViewSources {
        roots: vec!["/media/photos".to_owned()],
        url_catalogs: Vec::new(),
        ..Default::default()
    }
}

/// The view as it opens: the axes the layout starts with, not the saved ones.
fn view_input() -> ViewKeyInput {
    ViewKeyInput {
        sources: vec![local_source()],
        layout_id: "dimensions".to_owned(),
        view_values: ControlValues::from([
            (
                "dimensions::x_axis".to_owned(),
                ControlValue::Text("std.created_at".to_owned()),
            ),
            (
                "dimensions::y_axis".to_owned(),
                ControlValue::Text("std.hierarchy".to_owned()),
            ),
        ]),
    }
}

fn legacy_key() -> String {
    let values = ControlValues::from([
        ("x".to_owned(), ControlValue::Number(0.0)),
        ("y".to_owned(), ControlValue::Number(1.0)),
        ("z".to_owned(), ControlValue::Number(2.0)),
    ]);
    ArrangementStore::view_key(&["/media/photos".to_owned()], &[], &values)
}

fn camera() -> SavedCamera {
    SavedCamera {
        position: [4.0, 5.0, 6.0],
        yaw: 0.5,
        pitch: 0.25,
        base_speed: 2.0,
    }
}

fn store_with_legacy_entry() -> ArrangementStore {
    let mut store = ArrangementStore::in_memory();
    store.insert_test_view(legacy_key());
    store.insert_test_camera(legacy_key(), camera());
    store
}

fn pending(store: &mut ArrangementStore) -> PendingAxes {
    let input = view_input();
    let view = input.canonical_json();
    let probes = store.legacy_axes_probes(&view, &legacy_sources());
    assert_eq!(probes.len(), 1);
    PendingAxes {
        view,
        input,
        probes,
        reply: bounded(1).1,
    }
}

fn answer(axes: [Option<&str>; 3]) -> LegacyAxesResponse {
    LegacyAxesResponse {
        axes: axes.map(|axis| axis.map(str::to_owned)).to_vec(),
        ambiguous: Vec::new(),
    }
}

fn resolved() -> LegacyAxesResponse {
    answer(FACETS.map(Some))
}

fn target_of(pending: &PendingAxes) -> String {
    let mut input = pending.input.clone();
    for (id, facet) in [
        ("dimensions::x_axis", FACETS[0]),
        ("dimensions::y_axis", FACETS[1]),
    ] {
        input
            .view_values
            .insert(id.to_owned(), ControlValue::Text(facet.to_owned()));
    }
    input.view_values.insert(
        "z_axis".to_owned(),
        ControlValue::Text(FACETS[2].to_owned()),
    );
    input.canonical_json()
}

#[test]
fn an_unambiguous_answer_copies_placements_folders_and_camera_and_keeps_the_old_entry() {
    let mut store = store_with_legacy_entry();
    let pending = pending(&mut store);
    assert_eq!(pending.probes[0].indices, [Some(0), Some(1), Some(2)]);
    let target = target_of(&pending);
    assert_ne!(
        target, pending.view,
        "the saved axes are not the opened ones"
    );

    let settled = settle_answer(&mut store, &pending, vec![Ok(Some(resolved()))], true);
    assert_eq!(
        settled,
        AxesSettled::Migrated {
            target: target.clone(),
            live: false
        }
    );
    // One image placed, one manual folder, and the camera came along.
    assert_eq!(store.test_contents(&target), Some((1, 1, Some(camera()))));
    // The older entry is as it was.
    assert_eq!(
        store.test_contents(&legacy_key()),
        Some((1, 1, Some(camera())))
    );
    // The view that was opened keeps whatever it had: nothing.
    assert_eq!(store.test_contents(&pending.view), None);
}

#[test]
fn an_ambiguous_answer_names_the_candidates_and_changes_nothing() {
    let mut store = store_with_legacy_entry();
    let pending = pending(&mut store);
    let target = target_of(&pending);
    let ambiguous = LegacyAxesResponse {
        axes: vec![Some(FACETS[0].to_owned()), None, Some(FACETS[2].to_owned())],
        ambiguous: vec![LegacyAxisAmbiguity {
            index: 1,
            candidates: vec!["std.created_at".to_owned(), "std.modified_at".to_owned()],
            reason: "two facets tie".to_owned(),
        }],
    };
    let AxesSettled::Ambiguous {
        notice,
        live: false,
    } = settle_answer(&mut store, &pending, vec![Ok(Some(ambiguous))], true)
    else {
        panic!("an ambiguous answer is reported");
    };
    for expected in [
        "Y axis",
        "std.created_at",
        "std.modified_at",
        "two facets tie",
    ] {
        assert!(notice.contains(expected), "{notice}");
    }
    assert_eq!(store.test_contents(&target), None);
    assert_eq!(store.test_contents(&pending.view), None);
    assert_eq!(
        store.test_contents(&legacy_key()),
        Some((1, 1, Some(camera())))
    );
}

#[test]
fn an_answer_that_leaves_a_needed_axis_open_or_no_answer_copies_nothing() {
    let mut store = store_with_legacy_entry();
    let pending = pending(&mut store);
    let target = target_of(&pending);
    for answer in [
        Ok(Some(answer([Some(FACETS[0]), None, Some(FACETS[2])]))),
        Ok(Some(answer([Some(FACETS[0]), Some(""), Some(FACETS[2])]))),
        Ok(None),
        Err("refused".to_owned()),
    ] {
        assert_eq!(
            settle_answer(&mut store, &pending, vec![answer], true),
            AxesSettled::Nothing
        );
        assert_eq!(store.test_contents(&target), None);
    }
}

#[test]
fn a_view_with_its_own_arrangement_or_one_already_answered_is_not_looked_up() {
    let mut store = store_with_legacy_entry();
    let own = view_input().canonical_json();
    store.insert_test_view(own.clone());
    assert!(store.legacy_axes_probes(&own, &legacy_sources()).is_empty());

    let mut store = store_with_legacy_entry();
    let first = pending(&mut store);
    store.mark_axes_asked(&first.view);
    assert!(
        store
            .legacy_axes_probes(&first.view, &legacy_sources())
            .is_empty(),
        "answered once per run"
    );
}

#[test]
fn an_arrangement_without_numbered_axes_is_not_a_candidate() {
    let mut store = ArrangementStore::in_memory();
    store.insert_test_view(ArrangementStore::view_key(
        &["/media/photos".to_owned()],
        &[],
        &ControlValues::new(),
    ));
    let view = view_input().canonical_json();
    assert!(store
        .legacy_axes_probes(&view, &legacy_sources())
        .is_empty());
}

fn read_request(socket: &mut TcpStream) -> (String, String, Vec<u8>) {
    let mut reader = BufReader::new(socket);
    let mut request = String::new();
    reader.read_line(&mut request).unwrap();
    let mut length = 0;
    let mut headers = String::new();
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
        headers.push_str(&line.to_ascii_lowercase());
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    (request, headers, body)
}

fn reply(socket: &mut TcpStream, status: &str, body: &str) {
    write!(
        socket,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
}

fn summary(id: &str, enabled: bool) -> spatial_api::PluginSummary {
    serde_json::from_value(serde_json::json!({
        "id": id, "alias": "a", "name": id, "version": "1", "runtime": "rust",
        "enabled": enabled, "builtin": false, "status": "running"
    }))
    .unwrap()
}

#[test]
fn the_lookup_skips_core_disabled_and_unsupporting_plugins_and_sends_the_token() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()))
        .with_token("launch-token");
    let server = std::thread::spawn(move || {
        let mut requests = Vec::new();
        for turn in 0..3 {
            let (mut socket, _) = listener.accept().unwrap();
            let (request, headers, body) = read_request(&mut socket);
            assert!(
                headers.contains("x-spatial-token: launch-token"),
                "{headers}"
            );
            match turn {
                0 => {
                    let list = PluginsListResponse {
                        plugins: vec![
                            summary("core.local_fs", true),
                            summary("example.off", false),
                            summary("example.plain", true),
                            summary("example.layout", true),
                            spatial_api::PluginSummary {
                                alias: "web-pages".into(),
                                ..summary("builtin:url-catalog", true)
                            },
                        ],
                        rollback_available: false,
                    };
                    reply(
                        &mut socket,
                        "200 OK",
                        &serde_json::to_string(&list).unwrap(),
                    );
                }
                1 => reply(&mut socket, "404 Not Found", "{}"),
                _ => reply(
                    &mut socket,
                    "200 OK",
                    r#"{"axes":["std.hierarchy",null,"std.media_length_bucket"],"ambiguous":[{"index":1,"candidates":["std.created_at","std.modified_at"],"reason":"tie"}]}"#,
                ),
            }
            requests.push((request, body));
        }
        requests
    });
    let url = spatial_api::UrlCatalog::new("https://example.test/gallery").to_source_entry();
    let found = lookup(&client, &[Some(0), Some(1), None], &[local_source(), url]).unwrap();
    let requests = server.join().unwrap();
    assert!(
        requests[0].0.starts_with("GET /plugins "),
        "{}",
        requests[0].0
    );
    assert!(
        requests[1]
            .0
            .starts_with("POST /plugins/example.plain/legacy-axes "),
        "{}",
        requests[1].0
    );
    assert!(
        requests[2]
            .0
            .starts_with("POST /plugins/example.layout/legacy-axes "),
        "{}",
        requests[2].0
    );
    let body: serde_json::Value = serde_json::from_slice(&requests[2].1).unwrap();
    assert_eq!(body["axes"], serde_json::json!({"x": 0.0, "y": 1.0}));
    assert_eq!(body["source_entries"][0]["plugin_id"], "core.local_fs");
    assert_eq!(body["has_url_sources"], true);
    assert_eq!(body["url_alias"], "web-pages");
    let found = found.expect("the second plugin answered");
    assert_eq!(found.ambiguous[0].candidates.len(), 2);
    assert_eq!(found.axes[0].as_deref(), Some("std.hierarchy"));
}

#[test]
fn an_answer_for_the_view_on_show_fills_it_unless_the_user_has_arranged_it() {
    let opened_as_saved = || {
        let mut input = view_input();
        for (id, facet) in [
            ("dimensions::x_axis", FACETS[0]),
            ("dimensions::y_axis", FACETS[1]),
            ("dimensions::z_axis", FACETS[2]),
        ] {
            input
                .view_values
                .insert(id.to_owned(), ControlValue::Text(facet.to_owned()));
        }
        input
    };
    for arranged_meanwhile in [false, true] {
        let mut store = store_with_legacy_entry();
        let mut arrangement = ManualArrangement::default();
        let input = opened_as_saved();
        let view = input.canonical_json();
        store.switch_view(
            view.clone(),
            &mut arrangement,
            &ProjectionPage::default(),
            Vec3::ZERO,
        );
        let probes = store.legacy_axes_probes(&view, &legacy_sources());
        assert_eq!(probes.len(), 1);
        let (send, reply) = bounded(1);
        send.send(vec![Ok(Some(resolved()))]).unwrap();
        let mut lookup = LegacyAxesLookup {
            pending: vec![PendingAxes {
                view: view.clone(),
                input,
                probes,
                reply,
            }],
        };
        if arranged_meanwhile {
            arrangement.start_view(Default::default(), 7);
        }
        let settled = lookup.settle(&mut store, &mut arrangement, true, Vec3::ZERO);
        if arranged_meanwhile {
            assert_eq!(arrangement.folders_made(), 7, "the user's work stays");
        } else {
            assert_eq!(
                settled,
                Some(AxesSettled::Migrated {
                    target: view.clone(),
                    live: true
                })
            );
            assert_eq!(arrangement.folders_made(), 1);
        }
        assert_eq!(
            store.test_contents(&legacy_key()),
            Some((1, 1, Some(camera())))
        );
    }
}

/// Answers each request in turn with the next of `replies`; an empty status
/// drops the connection unanswered.
fn serve(replies: Vec<(&'static str, String)>) -> (SpatialApiClient, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
    let server = std::thread::spawn(move || {
        for (status, body) in replies {
            let (mut socket, _) = listener.accept().unwrap();
            read_request(&mut socket);
            if !status.is_empty() {
                reply(&mut socket, status, &body);
            }
        }
    });
    (client, server)
}

fn listed(plugins: Vec<spatial_api::PluginSummary>) -> (&'static str, String) {
    let list = PluginsListResponse {
        plugins,
        rollback_available: false,
    };
    ("200 OK", serde_json::to_string(&list).unwrap())
}

fn settled(lookup: &mut LegacyAxesLookup, store: &mut ArrangementStore) -> AxesSettled {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(settled) =
            lookup.settle(store, &mut ManualArrangement::default(), true, Vec3::ZERO)
        {
            return settled;
        }
        assert!(std::time::Instant::now() < deadline, "no answer arrived");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Asks about the view `view_input` opens, as the session does, and waits.
fn ask_once(client: &SpatialApiClient, store: &mut ArrangementStore) -> AxesSettled {
    let input = view_input();
    let view = input.canonical_json();
    let probes = store.legacy_axes_probes(&view, &legacy_sources());
    assert_eq!(probes.len(), 1);
    let mut lookup = LegacyAxesLookup::default();
    lookup.start(client.clone(), view, input, probes, || {});
    settled(&mut lookup, store)
}

fn still_to_ask(store: &ArrangementStore) -> bool {
    !store
        .legacy_axes_probes(&view_input().canonical_json(), &legacy_sources())
        .is_empty()
}

#[test]
fn a_passing_failure_is_asked_again_and_the_retry_migrates() {
    let plugin = || listed(vec![summary("example.layout", true)]);
    let answered = serde_json::to_string(&resolved()).unwrap();
    let (client, server) = serve(vec![
        // The list fails, then comes empty, then the plugin is busy, then hangs up.
        ("503 Service Unavailable", "{}".to_owned()),
        listed(Vec::new()),
        plugin(),
        ("503 Service Unavailable", "{}".to_owned()),
        plugin(),
        ("", String::new()),
        plugin(),
        ("200 OK", answered),
    ]);
    let mut store = store_with_legacy_entry();
    for attempt in 0..4 {
        assert_eq!(ask_once(&client, &mut store), AxesSettled::Nothing);
        assert!(still_to_ask(&store), "attempt {attempt} was not final");
    }
    assert!(matches!(
        ask_once(&client, &mut store),
        AxesSettled::Migrated { .. }
    ));
    assert!(!still_to_ask(&store));
    server.join().unwrap();
}

#[test]
fn a_host_whose_plugins_do_not_offer_the_route_is_a_final_answer() {
    let mut starting = summary("example.other", true);
    starting.status = spatial_api::PluginStatus::Starting;
    let (client, server) = serve(vec![
        listed(vec![summary("example.plain", true), starting]),
        ("404 Not Found", "{}".to_owned()),
        ("501 Not Implemented", "{}".to_owned()),
    ]);
    let mut store = store_with_legacy_entry();
    assert_eq!(ask_once(&client, &mut store), AxesSettled::Nothing);
    assert!(!still_to_ask(&store));
    server.join().unwrap();
}

#[test]
fn a_view_being_asked_about_is_not_asked_about_twice() {
    let (client, server) = serve(vec![
        listed(vec![summary("example.layout", true)]),
        ("200 OK", serde_json::to_string(&resolved()).unwrap()),
    ]);
    let mut store = store_with_legacy_entry();
    let input = view_input();
    let view = input.canonical_json();
    let probes = store.legacy_axes_probes(&view, &legacy_sources());
    assert_eq!(probes.len(), 1);
    let mut lookup = LegacyAxesLookup::default();
    for _ in 0..2 {
        lookup.start(
            client.clone(),
            view.clone(),
            input.clone(),
            probes.clone(),
            || {},
        );
    }
    assert_eq!(lookup.pending.len(), 1);
    assert!(matches!(
        settled(&mut lookup, &mut store),
        AxesSettled::Migrated { .. }
    ));
    server.join().unwrap();
}

#[test]
fn legacy_web_facets_use_the_active_source_alias() {
    assert_eq!(
        resolve_url_axis("std.url_catalog", "web-pages"),
        "web-pages.catalog"
    );
    assert_eq!(
        resolve_url_axis("url-catalog.page", "web-pages"),
        "web-pages.page"
    );
    assert_eq!(
        resolve_url_axis("web-pages.linked_page", "web-pages"),
        "web-pages.linked_page"
    );
    assert_eq!(
        resolve_url_axis("std.hierarchy", "web-pages"),
        "std.hierarchy"
    );
}

#[test]
fn the_worker_inspects_every_numbered_arrangement_before_migrating() {
    let mut store = store_with_legacy_entry();
    let second = ArrangementStore::view_key(
        &legacy_sources().roots,
        &[],
        &ControlValues::from([("x".to_owned(), ControlValue::Number(7.0))]),
    );
    store.insert_test_camera(second, camera());
    let input = view_input();
    let view = input.canonical_json();
    let probes = store.legacy_axes_probes(&view, &legacy_sources());
    assert_eq!(probes.len(), 2);
    let wanted = [Some("std.created_at".to_owned()), None, None];
    let (client, server) = serve(vec![
        listed(vec![summary("example.layout", true)]),
        ("200 OK", serde_json::to_string(&resolved()).unwrap()),
        listed(vec![summary("example.layout", true)]),
        (
            "200 OK",
            serde_json::to_string(&answer([Some("std.created_at"), None, None])).unwrap(),
        ),
    ]);
    let mut lookup = LegacyAxesLookup::default();
    lookup.start(client, view, input.clone(), probes, || {});
    assert!(matches!(
        settled(&mut lookup, &mut store),
        AxesSettled::Migrated { .. }
    ));
    let target = legacy_axes_target(&input, &wanted);
    let mut arrangement = ManualArrangement::default();
    store.switch_view(
        target,
        &mut arrangement,
        &ProjectionPage::default(),
        Vec3::ZERO,
    );
    assert_eq!(store.current_camera(), Some(camera()));
    server.join().unwrap();
}

#[test]
fn ambiguous_axes_clear_an_unchanged_provisional_copy_on_screen() {
    let mut store = store_with_legacy_entry();
    let mut pending = pending(&mut store);
    store.insert_test_partial(&pending.view, &legacy_key());
    let mut arrangement = ManualArrangement::default();
    store.switch_view(
        pending.view.clone(),
        &mut arrangement,
        &ProjectionPage::default(),
        Vec3::ZERO,
    );
    assert_eq!(arrangement.folders_made(), 1);
    let (send, reply) = bounded(1);
    pending.reply = reply;
    send.send(vec![Ok(Some(LegacyAxesResponse {
        axes: vec![None, None, None],
        ambiguous: vec![LegacyAxisAmbiguity {
            index: 0,
            candidates: vec!["one".into(), "two".into()],
            reason: String::new(),
        }],
    }))])
    .unwrap();
    let mut lookup = LegacyAxesLookup {
        pending: vec![pending],
    };
    assert!(matches!(
        lookup.settle(&mut store, &mut arrangement, true, Vec3::ZERO),
        Some(AxesSettled::Ambiguous { live: true, .. })
    ));
    assert!(arrangement.snapshot().contents.made_folders.is_empty());
    assert_eq!(store.current_camera(), None);
    assert!(store.test_contents(&legacy_key()).is_some());
}

#[test]
fn a_source_match_with_named_axes_waits_for_the_matching_view() {
    let mut store = ArrangementStore::in_memory();
    let named = ArrangementStore::view_key(
        &legacy_sources().roots,
        &[],
        &ControlValues::from([
            ("x".into(), ControlValue::Text("std.created_at".into())),
            ("y".into(), ControlValue::Text("std.hierarchy".into())),
        ]),
    );
    store.insert_test_camera(named, camera());
    let input = view_input();
    let view = input.canonical_json();
    let mut arrangement = ManualArrangement::default();
    store.switch_view_migrating(
        view.clone(),
        &legacy_sources(),
        &Default::default(),
        &mut arrangement,
        &ProjectionPage::default(),
        Vec3::ZERO,
    );
    assert_eq!(store.current_camera(), None);
    let probes = store.legacy_axes_probes(&view, &legacy_sources());
    assert_eq!(probes.len(), 1);
    assert_eq!(probes[0].indices, [None; 3]);
    let mut lookup = LegacyAxesLookup::default();
    lookup.start(
        SpatialApiClient::new("http://127.0.0.1:1"),
        view.clone(),
        input,
        probes,
        || {},
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(settled) = lookup.settle(&mut store, &mut arrangement, true, Vec3::ZERO) {
            assert_eq!(
                settled,
                AxesSettled::Migrated {
                    target: view,
                    live: true
                }
            );
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(store.current_camera(), Some(camera()));
}

#[test]
fn the_lookup_does_not_follow_a_plugin_redirect_with_the_token() {
    let elsewhere = TcpListener::bind("127.0.0.1:0").unwrap();
    elsewhere.set_nonblocking(true).unwrap();
    let target = format!("http://{}/stolen", elsewhere.local_addr().unwrap());
    // `reply` writes the status line as given, so the header rides along.
    let redirect: &'static str = format!("307 Temporary Redirect\r\nLocation: {target}").leak();
    let (client, server) = serve(vec![
        listed(vec![summary("example.plain", true)]),
        (redirect, String::new()),
    ]);
    let client = client.with_token("launch-token");
    let found = lookup(&client, &[Some(0), Some(1), None], &[local_source()]);
    server.join().unwrap();
    assert!(found.is_err(), "{found:?}");
    assert!(
        elsewhere.accept().is_err(),
        "the redirect was followed with the token"
    );
}
