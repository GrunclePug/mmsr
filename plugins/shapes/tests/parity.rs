use std::fs;

use serde::Deserialize;
use spatial_plugin_shapes::Shapes;
use spatial_sdk::api::{
    ControlPanel, ControlPersist, ControlSection, ControlValue, ControlValues, ControlWidget,
    PointGroup, StatLine,
};
use spatial_sdk::protocol::{
    FacetColumn, LayoutProjectParams, LayoutProjectResult, PluginManifest, ScoreAxisPolicy,
};
use spatial_sdk::{AttachmentMap, CancelToken};

#[derive(Deserialize)]
struct LegacyFixture {
    files: Vec<String>,
    cases: Vec<LegacyProjection>,
}

#[derive(Deserialize)]
struct LegacyProjection {
    controls: ControlValues,
    activated: Option<String>,
    axis_labels: [Option<String>; 3],
    summary: String,
    stats: Vec<StatLine>,
    points: Vec<LegacyPoint>,
}

#[derive(Deserialize)]
struct LegacyPoint {
    image_id: u64,
    position: [f32; 3],
    group: Option<PointGroup>,
    coordinate_labels: [Option<String>; 3],
}

fn params(count: usize) -> LayoutProjectParams {
    LayoutProjectParams {
        catalog_id: String::new(),
        session: 0,
        projection_seq: 0,
        catalog_complete: true,
        enrichment_settled: true,
        source_warnings: Default::default(),
        layout_id: "shapes".into(),
        item_ids: (0..count as u64).collect(),
        facet_columns: vec![],
        control_values: ControlValues::new(),
        activated: None,
        offset: 0,
        limit: count,
        place_score_channel: None,
    }
}

fn run(shapes: &Shapes, params: &LayoutProjectParams) -> LayoutProjectResult {
    shapes
        .project_layout(params, &AttachmentMap::default(), &CancelToken::default())
        .unwrap()
}

fn panel(result: &LayoutProjectResult) -> ControlPanel {
    ControlPanel {
        widgets: vec![ControlWidget::Sections {
            id: "plugin".into(),
            sections: result
                .sections
                .iter()
                .map(|v| serde_json::from_value::<ControlSection>(v.clone()).unwrap())
                .collect(),
        }],
        ..Default::default()
    }
}

#[test]
fn all_shapes_match_the_legacy_local_folder_projections() {
    // Captured from shape_api's /projection on these empty media files.
    let fixture: LegacyFixture = serde_json::from_str(include_str!("legacy-layouts.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("media");
    let paths: Vec<_> = fixture
        .files
        .iter()
        .map(|name| {
            let path = root.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, []).unwrap();
            path.to_str().unwrap().to_owned()
        })
        .collect();
    let mut params = params(paths.len());
    params.facet_columns.push(FacetColumn::CategoricalInline {
        key: "std.path".into(),
        display_name: "Path".into(),
        codes: (0..paths.len() as u32).collect(),
        dict: paths,
        null_code: u32::MAX,
        is_list: false,
    });

    params.facet_columns.push(FacetColumn::CategoricalInline {
        key: "std.media_type".into(),
        display_name: "Media type".into(),
        codes: fixture
            .files
            .iter()
            .map(|path| u32::from(path.ends_with(".mp4")))
            .collect(),
        dict: vec!["image".into(), "video".into()],
        null_code: u32::MAX,
        is_list: false,
    });

    let shapes = Shapes::default();
    for legacy in fixture.cases {
        params.control_values = legacy.controls;
        params.activated = legacy.activated;
        let result = run(&shapes, &params);
        let shape = params.control_values["shape"].as_text();
        assert_eq!(result.axis_labels, legacy.axis_labels, "{shape}");
        assert_eq!(result.summary, legacy.summary, "{shape}");
        let mut stats = legacy.stats.clone();
        if !stats.iter().any(|stat| stat.label == "URL warnings") {
            stats.push(StatLine {
                label: "URL warnings".into(),
                value: "0".into(),
            });
        }
        assert_eq!(result.stats, stats, "{shape}");
        let policy = if shape == "folders" {
            ScoreAxisPolicy::Unsupported
        } else {
            ScoreAxisPolicy::ZOverride
        };
        assert_eq!(result.score_axis, policy);
        assert_eq!(result.points.len(), legacy.points.len());
        for (point, legacy) in result.points.iter().zip(legacy.points) {
            assert_eq!(point.item_id, legacy.image_id, "{shape}");
            for (actual, expected) in point.position.into_iter().zip(legacy.position) {
                assert!(
                    (actual - expected).abs() <= 1e-5,
                    "{shape}: {actual} != {expected}"
                );
            }
            assert_eq!(point.group, legacy.group, "{shape}");
            assert_eq!(point.coordinate_labels, legacy.coordinate_labels, "{shape}");
        }
    }
}

#[test]
fn frame_tracks_coordinates_and_ignores_debug_and_page_changes() {
    let mut params = params(16);
    let shapes = Shapes::default();
    let first = run(&shapes, &params);
    let first_panel = panel(&first);
    for id in ["seed", "shape", "fill", "radius", "jitter"] {
        assert_eq!(
            first_panel.find(id).unwrap().own_persist(),
            ControlPersist::View,
            "{id}"
        );
    }
    assert_eq!(
        first_panel.find("debug_scores").unwrap().own_persist(),
        ControlPersist::None
    );

    params
        .control_values
        .insert("debug_scores".into(), ControlValue::Bool(true));
    params.activated = Some("debug_scores".into());
    params.offset = 3;
    params.limit = 5;
    let second = run(&shapes, &params);
    assert_eq!(second.frame_id, first.frame_id);
    assert_eq!(second.points, first.points[3..8]);
    assert!(second.clear_drafts);
    assert_eq!(
        panel(&second).find("debug_scores").unwrap().value(),
        Some(ControlValue::Bool(true))
    );

    params
        .control_values
        .insert("radius".into(), ControlValue::Number(8.0));
    let third = run(&shapes, &params);
    assert_ne!(third.frame_id, first.frame_id);
    assert_ne!(third.points, second.points);

    params.activated = Some("randomize".into());
    let fourth = run(&shapes, &params);
    assert_ne!(fourth.frame_id, third.frame_id);
    assert_ne!(fourth.points, third.points);
    params.activated = None;
    let repeated = run(&shapes, &params);
    assert_eq!(fourth.frame_id, repeated.frame_id);
    assert_eq!(fourth.points, repeated.points);
}

#[test]
fn an_append_preserves_the_frame_and_capped_page_after_randomizing() {
    let shapes = Shapes::default();
    let mut params = params(20);
    params.limit = 8;
    let plain = run(&shapes, &params);
    params.item_ids.push(20);
    assert_eq!(run(&shapes, &params).frame_id, plain.frame_id);

    params.activated = Some("randomize".into());
    let randomized = run(&shapes, &params);
    params.activated = None;
    params.item_ids.push(21);
    let appended = run(&shapes, &params);
    assert_eq!(appended.frame_id, randomized.frame_id);
    let ids = |result: LayoutProjectResult| {
        result
            .points
            .into_iter()
            .map(|point| point.item_id)
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(appended), ids(randomized));
}

#[test]
fn invalid_submission_is_rejected_without_randomizing() {
    let mut params = params(9);
    let shapes = Shapes::default();
    let initial = run(&shapes, &params);
    params
        .control_values
        .insert("fill".into(), ControlValue::Text("bogus".into()));
    params.activated = Some("randomize".into());
    let rejected = run(&shapes, &params);
    assert_eq!(rejected.error.as_deref(), Some("Unknown fill 'bogus'."));
    assert!(!rejected.clear_drafts);
    params.activated = None;
    let projected = run(&shapes, &params);
    assert!(projected.error.is_none());
    assert_eq!(projected.frame_id, initial.frame_id);
    assert_eq!(projected.points, initial.points);
}

#[test]
fn folder_levels_use_the_host_dictionary_and_preserve_rank_order() {
    let mut params = params(4);
    params.facet_columns.push(FacetColumn::Categorical {
        key: "std.hierarchy".into(),
        display_name: "Hierarchy".into(),
        dict: vec![
            "Z / C / Two".into(),
            "A / First / Last".into(),
            "Z / B / Two".into(),
        ],
        codes_attachment_id: 7,
        null_code: u32::MAX,
        len: 4,
        is_list: false,
    });
    params
        .control_values
        .insert("shape".into(), ControlValue::Text("folders".into()));
    let mut attachments = AttachmentMap::default();
    attachments.insert(7, spatial_sdk::encode_u32_le(&[0, 1, 0, 2]));
    let result = Shapes::default()
        .project_layout(&params, &attachments, &CancelToken::default())
        .unwrap();
    let groups: Vec<_> = result
        .points
        .iter()
        .map(|point| point.group.as_ref().unwrap())
        .collect();
    assert_eq!(groups[0].index, [0, 0, 0]);
    assert_eq!(groups[1].index, [1, 1, 1]);
    assert_eq!(groups[3].index, [0, 2, 0]);
    assert_eq!(groups[0].key, "Z\u{1f}C\u{1f}Two");
    assert_eq!(groups[0].key, groups[2].key);
    assert_eq!(groups[0].offset, [-0.5, 0.0, 0.0]);
    assert_eq!(groups[2].offset, [0.5, 0.0, 0.0]);
}

#[test]
fn manifest_declares_every_legacy_control() {
    let manifest = PluginManifest::parse_toml(include_str!("../spatial-plugin.toml")).unwrap();
    assert_eq!(manifest.id, "shapes");
    assert_eq!(manifest.entry, "spatial-plugin-shapes");
    assert_eq!(manifest.layouts[0].id, "shapes");
    assert_eq!(manifest.layouts[0].score_axis, ScoreAxisPolicy::ZOverride);
    assert_eq!(
        manifest.layouts[0].legacy_control_map,
        [
            "shape",
            "fill",
            "radius",
            "debug_scores",
            "jitter",
            "seed",
            "randomize"
        ]
        .into_iter()
        .map(|id| (id.into(), format!("shapes::{id}")))
        .collect()
    );
}

#[cfg(unix)]
#[test]
fn projects_over_the_sdk_streams() {
    use std::net::Shutdown;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use serde_json::{json, Value};
    use spatial_sdk::protocol::{
        read_frame, write_json_rpc, RpcMessage, RpcRequest, PROTOCOL_VERSION,
    };
    use spatial_sdk::{PluginIdentity, PluginServer};

    let (mut client, stream) = UnixStream::pair().unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let reader = stream.try_clone().unwrap();
    let server = std::thread::spawn(move || {
        PluginServer::new(Shapes::default())
            .with_identity(PluginIdentity::default())
            .with_layout(Shapes::default())
            .run_over_streams(reader, stream)
    });
    let mut request = |id: u64, method, params| {
        write_json_rpc(
            &mut client,
            &RpcMessage::Request(RpcRequest::new(id, method, params)),
        )
        .unwrap();
        let RpcMessage::Response(response) = read_frame(&mut client, None)
            .unwrap()
            .unwrap()
            .decode_json_rpc()
            .unwrap()
        else {
            panic!("expected a response");
        };
        assert_eq!(response.id, spatial_sdk::protocol::RpcId::Number(id));
        assert!(response.error.is_none(), "{:?}", response.error);
        response.result.unwrap_or(Value::Null)
    };
    let hello = request(
        1,
        "plugin.hello",
        json!({
            "protocol_version": PROTOCOL_VERSION,
            "host_version": "fixture",
            "plugin_id": "builtin:shapes",
            "alias": "shapes",
            "data_dir": ""
        }),
    );
    assert_eq!(hello["capabilities"], json!(["layout"]));
    let expected = params(9);
    let projected = request(
        2,
        "layout.project",
        serde_json::to_value(&expected).unwrap(),
    );
    let projected: LayoutProjectResult = serde_json::from_value(projected).unwrap();
    assert_eq!(projected, run(&Shapes::default(), &expected));
    client.shutdown(Shutdown::Write).unwrap();
    server.join().unwrap().unwrap();
}

#[test]
fn debug_scores_are_stable_across_pages_and_clear_when_disabled() {
    let shapes = Shapes::default();
    let mut params = params(6);
    params
        .control_values
        .insert("debug_scores".into(), ControlValue::Bool(true));
    let first = run(&shapes, &params);
    let scores = first.scores.as_ref().unwrap();
    assert_eq!(scores.label, "Debug scores");
    assert_eq!(scores.values[&1].score, 0.37);
    assert_eq!(scores.values[&4].score, 0.47);
    assert!(!scores.values.contains_key(&3));
    params.offset = 2;
    params.limit = 2;
    assert_eq!(run(&shapes, &params).scores, first.scores);
    params
        .control_values
        .insert("debug_scores".into(), ControlValue::Bool(false));
    assert!(run(&shapes, &params).scores.is_none());
}

#[test]
fn requested_sources_choose_shape_before_discovery_and_count_url_videos() {
    let shapes = Shapes::default();
    let mut empty = params(0);
    empty
        .source_warnings
        .insert("builtin:url-catalog".into(), 0);
    let before = run(&shapes, &empty);
    assert_eq!(before.score_axis, ScoreAxisPolicy::Unsupported);
    let mut page = params(1);
    page.source_warnings.insert("builtin:url-catalog".into(), 2);
    for (key, value) in [
        ("std.media_type", "video"),
        ("std.source_url", "https://example.com/video"),
    ] {
        page.facet_columns.push(FacetColumn::CategoricalInline {
            key: key.into(),
            display_name: key.into(),
            dict: vec![value.into()],
            codes: vec![0],
            null_code: u32::MAX,
            is_list: false,
        });
    }
    let after = run(&shapes, &page);
    assert_eq!(before.frame_id, after.frame_id);
    for (label, expected) in [("videos", "1"), ("URL warnings", "2")] {
        assert_eq!(
            after
                .stats
                .iter()
                .find(|stat| stat.label == label)
                .unwrap()
                .value,
            expected
        );
    }
    page.control_values
        .insert("shape".into(), ControlValue::Text("sphere".into()));
    assert_eq!(run(&shapes, &page).score_axis, ScoreAxisPolicy::ZOverride);
    assert_eq!(
        run(&shapes, &params(0)).score_axis,
        ScoreAxisPolicy::ZOverride
    );
}
