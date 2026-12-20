use serde_json::json;
use spatial_plugin_dimensions::project_layout;
use spatial_sdk::api::{
    ControlPanel, ControlPersist, ControlSection, ControlValue, ControlWidget, LocalActionKind,
};
use spatial_sdk::protocol::{
    FacetColumn, LayoutProjectParams, LayoutProjectResult, PluginManifest, ScoreAxisPolicy,
};
use spatial_sdk::{encode_f32_le, encode_u32_le, AttachmentMap, CancelToken};

const MISSING: u32 = 99;

fn text(value: &str) -> ControlValue {
    ControlValue::Text(value.into())
}

fn inline(key: &str, name: &str, dict: &[&str], codes: &[u32]) -> FacetColumn {
    FacetColumn::CategoricalInline {
        key: key.into(),
        display_name: name.into(),
        dict: dict.iter().map(|value| (*value).into()).collect(),
        codes: codes.into(),
        null_code: MISSING,
        is_list: false,
    }
}

fn numeric(key: &str, attachment_id: u32, len: usize) -> FacetColumn {
    FacetColumn::NumericF32 {
        key: key.into(),
        display_name: key.into(),
        attachment_id,
        len,
    }
}

fn mixed() -> (LayoutProjectParams, AttachmentMap) {
    let mut attachments = AttachmentMap::default();
    attachments.insert(3, encode_u32_le(&[0, 0, 1, 0, MISSING, 1]));
    attachments.insert(4, encode_f32_le(&[1.0, 1.0, -10.0, f32::NAN, -0.5, -10.0]));
    attachments.insert(5, encode_f32_le(&[0.2, 0.2, 0.9, 0.6, f32::NAN, 0.9]));
    let params = LayoutProjectParams {
        catalog_id: String::new(),
        session: 0,
        projection_seq: 0,
        catalog_complete: true,
        enrichment_settled: true,
        source_warnings: Default::default(),
        layout_id: "dimensions".into(),
        item_ids: (10..16).collect(),
        facet_columns: vec![
            FacetColumn::Categorical {
                key: "library.collection".into(),
                display_name: "Collection".into(),
                dict: vec!["Winter".into(), "Autumn".into()],
                codes_attachment_id: 3,
                null_code: MISSING,
                len: 6,
                is_list: false,
            },
            inline(
                "std.created_at",
                "Created at",
                &["2025-11-07", "2025-09-05"],
                &[0, 0, 1, 1, 0, 1],
            ),
            inline(
                "std.media_length_bucket",
                "Media length",
                &["5-15 s"],
                &[0, 0, 0, MISSING, 0, 0],
            ),
            numeric("camera.exposure", 4, 6),
            numeric("score:quality:Sharpness", 5, 6),
        ],
        control_values: [
            ("x_axis".into(), text("library.collection")),
            ("y_axis".into(), text("std.created_at")),
            ("z_axis".into(), text("std.media_length_bucket")),
        ]
        .into(),
        activated: None,
        offset: 0,
        limit: 6,
        place_score_channel: None,
    };
    (params, attachments)
}

fn run(params: &LayoutProjectParams, attachments: &AttachmentMap) -> LayoutProjectResult {
    project_layout(params, attachments, &CancelToken::default()).unwrap()
}

fn panel(result: &LayoutProjectResult) -> ControlPanel {
    ControlPanel {
        widgets: vec![ControlWidget::Sections {
            id: "plugin".into(),
            sections: result
                .sections
                .iter()
                .map(|section| serde_json::from_value::<ControlSection>(section.clone()).unwrap())
                .collect(),
        }],
        ..Default::default()
    }
}

#[test]
fn mixed_columns_pack_cuboids_and_axes_swap_by_facet_key() {
    let (mut params, attachments) = mixed();
    let first = run(&params, &attachments);
    assert_eq!(
        first.axis_labels,
        ["Collection", "Created at", "Media length"].map(|label| Some(label.into()))
    );
    assert_eq!(
        first.points[0].coordinate_labels,
        ["Winter", "2025-11-07", "5-15 s"].map(|label| Some(label.into()))
    );
    assert_eq!(
        first.points[2].coordinate_labels,
        ["Autumn", "2025-09-05", "5-15 s"].map(|label| Some(label.into()))
    );
    let first_group = first.points[0].group.as_ref().unwrap();
    assert_eq!(first_group.index, [2, 1, 2]);
    assert_eq!(first_group.offset, [-0.5, 0.0, 0.0]);
    let second_group = first.points[1].group.as_ref().unwrap();
    assert_eq!(first_group.key, second_group.key);
    assert_eq!(second_group.offset, [0.5, 0.0, 0.0]);
    assert_eq!(first.points[0].position, [3.0, 1.0, 2.0]);
    assert_eq!(first.points[1].position, [4.0, 1.0, 2.0]);
    assert_eq!(
        first
            .stats
            .iter()
            .find(|line| line.label == "groups")
            .unwrap()
            .value,
        "4"
    );

    let widgets = panel(&first);
    for id in [
        "x_axis",
        "y_axis",
        "z_axis",
        "packing",
        "spacing",
        "bucket_count",
        "unmapped_missing",
    ] {
        assert_eq!(
            widgets.find(id).unwrap().own_persist(),
            ControlPersist::View,
            "{id}"
        );
        assert_eq!(widgets.submit_action_for(id), Some("apply"));
    }
    for (button, a, b) in [
        ("swap_xy", "x_axis", "y_axis"),
        ("swap_yz", "y_axis", "z_axis"),
        ("swap_xz", "x_axis", "z_axis"),
    ] {
        let ControlWidget::LocalAction {
            action: LocalActionKind::SwapValues { first, second },
            ..
        } = widgets.find(button).unwrap()
        else {
            panic!("expected SwapValues for {button}");
        };
        assert_eq!((first.as_str(), second.as_str()), (a, b));
    }
    let ControlWidget::Select { value, options, .. } = widgets.find("x_axis").unwrap() else {
        panic!("expected an axis choice");
    };
    assert_eq!(value, "library.collection");
    assert!(options
        .iter()
        .any(|option| option.value == "score:quality:Sharpness"));
    assert!(options.iter().any(|option| option.value == "none"));
    assert!(options
        .iter()
        .all(|option| option.value.parse::<u32>().is_err()));

    params.facet_columns.reverse();
    assert_eq!(run(&params, &attachments), first);
    params
        .control_values
        .insert("x_axis".into(), text("std.created_at"));
    params
        .control_values
        .insert("y_axis".into(), text("library.collection"));
    params.activated = Some("apply".into());
    let swapped = run(&params, &attachments);
    assert_eq!(
        swapped.points[0].coordinate_labels,
        ["2025-11-07", "Winter", "5-15 s"].map(|label| Some(label.into()))
    );
    assert_ne!(swapped.frame_id, first.frame_id);
    assert!(swapped.clear_drafts);
}

#[test]
fn missing_values_are_grouped_or_docked_by_control() {
    let (mut params, attachments) = mixed();
    let first = run(&params, &attachments);
    assert_eq!(
        first.points[3].coordinate_labels[2].as_deref(),
        Some("no length")
    );
    assert_eq!(
        first.points[4].coordinate_labels[0].as_deref(),
        Some("(unset)")
    );
    assert!(first.unmapped_reasons.is_empty());

    params
        .control_values
        .insert("y_axis".into(), text("camera.exposure"));
    let numeric = run(&params, &attachments);
    assert_eq!(
        numeric.points[3].coordinate_labels[1].as_deref(),
        Some("(unset)")
    );
    assert!(
        numeric.points[2].group.as_ref().unwrap().index[1]
            < numeric.points[0].group.as_ref().unwrap().index[1]
    );
    assert_eq!(
        numeric.points[2].coordinate_labels[1].as_deref(),
        Some("[-10, -7.8)")
    );

    params
        .control_values
        .insert("unmapped_missing".into(), ControlValue::Bool(true));
    let docked = run(&params, &attachments);
    assert_eq!(docked.unmapped_reasons[&13], "Missing camera.exposure");
    assert_eq!(docked.unmapped_reasons[&14], "Missing Collection");
    assert_eq!(docked.points.len(), 4);
    assert!(docked
        .points
        .iter()
        .all(|point| !docked.unmapped_reasons.contains_key(&point.item_id)));
}

#[test]
fn score_placement_overrides_z_and_preserves_its_saved_facet_key() {
    let (mut params, attachments) = mixed();
    let original = run(&params, &attachments);
    params.place_score_channel = Some("score:quality:Sharpness".into());
    params
        .control_values
        .insert("bucket_count".into(), ControlValue::Number(2.0));
    let score = run(&params, &attachments);
    assert_eq!(score.score_axis, ScoreAxisPolicy::Axis);
    assert_eq!(score.axis_labels[2].as_deref(), Some("Sharpness"));
    assert_ne!(score.frame_id, original.frame_id);
    assert_eq!(
        panel(&score).find("z_axis").unwrap().value(),
        Some(text("std.media_length_bucket"))
    );
    assert!(score.points[0].coordinate_labels[2]
        .as_deref()
        .unwrap()
        .starts_with('['));
    assert_eq!(
        score.points[0].coordinate_labels[2],
        score.points[1].coordinate_labels[2]
    );
    assert_eq!(
        score.points[0].group,
        score.points[1].group.clone().map(|mut group| {
            group.offset = [-0.5, 0.0, 0.0];
            group
        })
    );
    assert_ne!(
        score.points[0].coordinate_labels[2],
        score.points[2].coordinate_labels[2]
    );
    assert_eq!(
        score.points[4].coordinate_labels[2].as_deref(),
        Some("(unset)")
    );
    assert!(score.points.iter().all(|point| !point.mutable_position));

    params.offset = 1;
    params.limit = 2;
    let second = run(&params, &attachments);
    assert_eq!(score.frame_id, second.frame_id);
    assert_eq!(second.points, score.points[1..3]);

    params.offset = 0;
    params.limit = 6;
    params.place_score_channel = None;
    let restored = run(&params, &attachments);
    assert_eq!(restored.axis_labels, original.axis_labels);
    assert_eq!(restored.points, original.points);
    assert_eq!(restored.frame_id, original.frame_id);
}

#[test]
fn numeric_timestamps_and_durations_use_calendar_and_length_buckets() {
    let (mut params, mut attachments) = mixed();
    params
        .facet_columns
        .retain(|column| !matches!(column, FacetColumn::CategoricalInline { .. }));
    params.facet_columns.push(numeric("std.created_at", 10, 6));
    params.facet_columns.push(numeric("std.duration_s", 11, 6));
    attachments.insert(
        10,
        encode_f32_le(&[3600.0, 86399.0, 86400.0, -1.0, 0.0, f32::NAN]),
    );
    attachments.insert(11, encode_f32_le(&[4.99, 5.0, 15.0, 1200.0, f32::NAN, 0.0]));
    let projection = run(&params, &attachments);
    let lengths = [
        "under 5 s",
        "5-15 s",
        "15-30 s",
        "20-40 min",
        "no length",
        "no length",
    ];
    for (point, length) in projection.points.iter().zip(lengths) {
        assert_eq!(point.coordinate_labels[2].as_deref(), Some(length));
    }
    assert_eq!(
        projection.points[5].coordinate_labels[1].as_deref(),
        Some("(unset)")
    );
    let ranks: Vec<_> = projection
        .points
        .iter()
        .map(|point| point.group.as_ref().unwrap().index[2])
        .collect();
    assert_eq!(ranks, [1, 2, 3, 9, 0, 0]);
    let widgets = panel(&projection);
    let ControlWidget::Select { options, .. } = widgets.find("z_axis").unwrap() else {
        panic!("expected axis options")
    };
    assert!(options
        .iter()
        .any(|option| option.value == "std.media_length_bucket"
            && option.detail.as_deref() == Some("12 coords")));
}

#[test]
fn unavailable_facet_keys_survive_but_numeric_axis_indices_are_rejected() {
    let (mut params, attachments) = mixed();
    params
        .control_values
        .insert("x_axis".into(), text("custom.absent"));
    let unavailable = run(&params, &attachments);
    assert_eq!(
        panel(&unavailable).find("x_axis").unwrap().value(),
        Some(text("custom.absent"))
    );
    assert_eq!(
        unavailable.points[0].coordinate_labels[0].as_deref(),
        Some("(unset)")
    );
    params.activated = Some("apply".into());
    params
        .control_values
        .insert("x_axis".into(), ControlValue::Number(1.0));
    let rejected = run(&params, &attachments);
    assert!(rejected.error.is_some());
    assert!(!rejected.clear_drafts);
    params.activated = None;
    let initial = run(&params, &attachments);
    assert!(initial.error.is_none());
    assert_eq!(
        panel(&initial).find("x_axis").unwrap().value(),
        Some(text("none"))
    );
}

#[test]
fn membership_growth_preserves_the_coordinate_frame() {
    let (mut params, _) = mixed();
    params.control_values.clear();
    params.facet_columns.clear();
    let before = run(&params, &AttachmentMap::default());
    params.item_ids.push(99);
    let after = run(&params, &AttachmentMap::default());
    assert_eq!(before.frame_id, after.frame_id);
}

#[test]
fn packing_and_spacing_change_the_block_frame() {
    let (mut params, attachments) = mixed();
    for axis in params.control_values.values_mut() {
        *axis = text("none");
    }
    let compact = run(&params, &attachments);
    let points = &compact.points;
    assert!(points.iter().any(|point| point.position[2] != 0.0));
    params.control_values.insert("packing".into(), text("flat"));
    params
        .control_values
        .insert("spacing".into(), ControlValue::Number(2.0));
    let flat = run(&params, &attachments);
    assert_ne!(flat.frame_id, compact.frame_id);
    assert!(flat.points.iter().all(|point| point.position[2] == 0.0));
    assert_eq!(flat.points[1].position[0] - flat.points[0].position[0], 2.0);
    assert_eq!(flat.points[0].coordinate_labels, [None, None, None]);
}

#[test]
fn manifest_declares_the_dimensions_layout() {
    let manifest = PluginManifest::parse_toml(include_str!("../spatial-plugin.toml")).unwrap();
    assert_eq!(manifest.id, "dimensions");
    assert_eq!(manifest.entry, "spatial-plugin-dimensions");
    assert_eq!(manifest.layouts[0].id, "dimensions");
    assert_eq!(manifest.layouts[0].score_axis, ScoreAxisPolicy::Axis);
}

#[test]
fn malformed_binary_attachment_is_an_rpc_error() {
    let (mut params, mut attachments) = mixed();
    params
        .control_values
        .insert("x_axis".into(), text("camera.exposure"));
    attachments.insert(4, vec![0; 3]);
    let result = project_layout(&params, &attachments, &CancelToken::default());
    assert!(result
        .unwrap_err()
        .to_string()
        .contains("attachment length"));
    assert!(serde_json::from_value::<LayoutProjectParams>(json!({"item_ids": []})).is_err());
}

fn axis_values(result: &LayoutProjectResult) -> [String; 3] {
    let panel = panel(result);
    ["x_axis", "y_axis", "z_axis"].map(|axis| panel.find(axis).unwrap().value().unwrap().as_text())
}

#[test]
fn url_hierarchy_defaults_use_the_emitting_alias_and_keep_cleared_axes() {
    let (mut params, _) = mixed();
    params.control_values.clear();
    params.facet_columns = vec![
        inline("gallery.catalog", "Catalog", &["example.test"], &[0; 6]),
        inline("gallery.page", "Page", &["1", "2"], &[0, 0, 1, 1, 1, 1]),
        inline("gallery.linked_page", "Linked page", &["Page A"], &[0; 6]),
    ];
    assert_eq!(
        axis_values(&run(&params, &AttachmentMap::default())),
        ["gallery.catalog", "gallery.page", "gallery.linked_page"]
    );
    params.control_values.extend([
        ("x_axis".into(), text("none")),
        ("y_axis".into(), text("std.url_linked_page")),
        ("z_axis".into(), text("gallery.catalog")),
    ]);
    assert_eq!(
        axis_values(&run(&params, &AttachmentMap::default())),
        ["none", "gallery.linked_page", "gallery.catalog"]
    );
}

#[test]
fn a_single_plot_supplies_axes_in_annotation_order() {
    let (mut params, _) = mixed();
    params.control_values.clear();
    params.facet_columns = vec![
        inline(
            "workflow.xyz_y",
            "Sampler",
            &["Euler", "Heun"],
            &[0, 0, 0, 1, 1, 1],
        ),
        inline("workflow.xyz_plot", "Plot", &["Run"], &[0; 6]),
        inline(
            "workflow.xyz_x",
            "Steps",
            &["10", "20"],
            &[0, 1, 1, 0, 0, 1],
        ),
    ];
    assert_eq!(
        axis_values(&run(&params, &AttachmentMap::default())),
        ["workflow.xyz_x", "workflow.xyz_y", "none"]
    );
}

#[test]
fn varying_metadata_rank_by_prevalence_then_fall_back_to_standard_dimensions() {
    let (mut params, mut attachments) = mixed();
    params.control_values.clear();
    params.facet_columns = vec![
        inline(
            "workflow.sampler",
            "Sampler",
            &["Euler", "Heun"],
            &[0, MISSING, 1, MISSING, 0, 0],
        ),
        inline(
            "workflow.checkpoint",
            "Checkpoint",
            &["A", "B"],
            &[0, 0, 1, 0, 1, 1],
        ),
        inline("workflow.constant", "Constant", &["Yes"], &[0; 6]),
        numeric("std.width", 6, 6),
        numeric("std.height", 7, 6),
        inline("std.media_type", "Media type", &["image"], &[0; 6]),
    ];
    attachments.insert(6, encode_f32_le(&[100., 200., 300., 400., 200., 100.]));
    attachments.insert(7, encode_f32_le(&[100., 100., 200., 200., 300., 400.]));
    assert_eq!(
        axis_values(&run(&params, &attachments)),
        ["workflow.checkpoint", "workflow.sampler", "std.height"]
    );
    params.facet_columns.drain(..3);
    assert_eq!(
        axis_values(&run(&params, &attachments)),
        ["std.height", "std.width", "none"]
    );
}

#[test]
fn malformed_unselected_facets_do_not_prevent_automatic_axes() {
    let (mut params, _) = mixed();
    params.control_values.clear();
    params.facet_columns = vec![
        inline("gallery.catalog", "Catalog", &["Gallery"], &[0; 6]),
        inline("gallery.page", "Page", &["1"], &[0; 6]),
        numeric("gallery.linked_page", 11, 6),
        inline("workflow.xyz_plot", "Plot", &["Run"], &[0; 6]),
        numeric("workflow.xyz_x", 12, 6),
        numeric("other.invalid", 13, 6),
        inline("std.width", "Width", &["100", "200"], &[0, 0, 0, 1, 1, 1]),
    ];
    assert_eq!(
        axis_values(&run(&params, &AttachmentMap::default())),
        ["std.width", "none", "none"]
    );
}

#[test]
fn url_pages_sort_naturally_with_unset_first_and_report_density() {
    let (mut params, _) = mixed();
    params.facet_columns = vec![inline(
        "url.page",
        "Page",
        &["page 10", "page 2"],
        &[0, 1, MISSING, 1, 0, 1],
    )];
    params.control_values = [("x_axis".into(), text("url.page"))].into();
    params.limit = 3;
    let result = run(&params, &AttachmentMap::default());
    let ranks: Vec<_> = result
        .points
        .iter()
        .map(|point| point.group.as_ref().unwrap().index[0])
        .collect();
    assert_eq!(ranks, [2, 1, 0]);
    assert_eq!(
        result.points[2].coordinate_labels[0].as_deref(),
        Some("(unset)")
    );
    let stats = |name: &str| {
        result
            .stats
            .iter()
            .find(|stat| stat.label == name)
            .map(|stat| stat.value.as_str())
    };
    assert_eq!(stats("X Page"), Some("2 / 100.0%"));
    assert_eq!(stats("shown"), Some("3 / 6"));
    assert_eq!(stats("per cell"), Some("2.0000"));
    let panel = panel(&result);
    let ControlWidget::Select { options, .. } = panel.find("x_axis").unwrap() else {
        panic!("expected axis options")
    };
    assert!(options
        .iter()
        .any(|option| option.value == "url.page" && option.detail.as_deref() == Some("2 coords")));
}

#[test]
fn axis_activations_reject_duplicate_facets_with_a_usable_panel() {
    let (mut params, _) = mixed();
    params.facet_columns = vec![inline("url.page", "Page", &["page 2"], &[0; 6])];
    params.control_values = [
        ("x".into(), ControlValue::Number(1.0)),
        ("y_axis".into(), text("url.page")),
    ]
    .into();
    for activation in ["y_axis", "y"] {
        params.activated = Some(activation.into());
        let result = run(&params, &AttachmentMap::default());
        assert_eq!(
            result.error.as_deref(),
            Some("Each axis needs its own dimension.")
        );
        assert_eq!(axis_values(&result), ["url.page", "none", "none"]);
        assert!(result.stats.iter().any(|stat| {
            stat.label == "Dimensions axes" && Some(stat.value.as_str()) == result.error.as_deref()
        }));
    }
}

#[test]
fn saved_and_cli_axes_clear_later_duplicates() {
    let (mut params, _) = mixed();
    params.facet_columns = vec![inline("url.page", "Page", &["page 2"], &[0; 6])];
    for later_axis in ["y", "y_axis"] {
        params.control_values = [
            ("x".into(), ControlValue::Number(1.0)),
            (later_axis.into(), text("url.page")),
            ("z_axis".into(), text("url.page")),
        ]
        .into();
        for active in [None, Some("packing".into())] {
            params.activated = active;
            let result = run(&params, &AttachmentMap::default());
            assert_eq!(result.error, None);
            assert_eq!(result.points.len(), params.item_ids.len());
            assert_eq!(axis_values(&result), ["url.page", "none", "none"]);
            for axis in ["Y", "Z"] {
                assert!(result.stats.iter().any(|stat| {
                    stat.label == "Dimensions axes"
                        && stat
                            .value
                            .contains(&format!("Cleared {axis} because X already uses Page."))
                }));
            }
        }
    }
}

#[test]
fn non_numeric_duration_is_missing_when_deriving_media_length() {
    let (mut params, _) = mixed();
    params.facet_columns = vec![inline("std.duration_s", "Duration", &["5.0"], &[0; 6])];
    params.control_values = [("x_axis".into(), text("std.media_length_bucket"))].into();
    let result = run(&params, &AttachmentMap::default());
    assert_eq!(result.points.len(), params.item_ids.len());
    assert!(result
        .points
        .iter()
        .all(|point| point.coordinate_labels[0].as_deref() == Some("no length")));
}

#[cfg(unix)]
#[test]
fn fractional_timestamps_use_local_calendar_days() {
    const CHILD: &str = "DIMENSIONS_LOCAL_DAY_TEST";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "fractional_timestamps_use_local_calendar_days"])
            .env(CHILD, "1")
            .env("TZ", "America/Toronto")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (mut params, _) = mixed();
    params.facet_columns = vec![FacetColumn::NumericF64 {
        key: "std.created_at".into(),
        display_name: "Created at".into(),
        attachment_id: 0,
        len: 6,
    }];
    let mut attachments = AttachmentMap::default();
    attachments.insert(
        0,
        [1_735_707_599.875_f64, 1_735_707_600.125]
            .into_iter()
            .cycle()
            .take(6)
            .flat_map(f64::to_le_bytes)
            .collect(),
    );
    params.control_values = [("x_axis".into(), text("std.created_at"))].into();
    let result = run(&params, &attachments);
    assert_eq!(
        result.points[0].coordinate_labels[0].as_deref(),
        Some("2024-12-31")
    );
    assert_eq!(
        result.points[1].coordinate_labels[0].as_deref(),
        Some("2025-01-01")
    );
    let widgets = panel(&result);
    let ControlWidget::Select { options, .. } = widgets.find("x_axis").unwrap() else {
        panic!("expected axis options")
    };
    assert!(options
        .iter()
        .any(|option| option.value == "std.media_length_bucket"
            && option.detail.as_deref() == Some("0 coords")));
}

fn unproject_params(
    frame_id: &str,
    session: u64,
    projection_seq: u64,
    position_cube: [f32; 3],
    hint: Option<spatial_sdk::protocol::UnprojectHint>,
) -> spatial_sdk::protocol::LayoutUnprojectParams {
    spatial_sdk::protocol::LayoutUnprojectParams {
        session,
        layout_id: "dimensions".into(),
        frame_id: frame_id.into(),
        projection_seq,
        coord_revision: 1,
        position_cube,
        hint,
        k: 8,
        neighbor_metric: Default::default(),
        nullspace_prior: Default::default(),
        include_embedding: false,
        include_neighbor_embeddings: false,
    }
}

#[test]
fn unproject_round_trip_empty_cell_and_frame_not_cached() {
    use spatial_plugin_dimensions::Dimensions;
    use spatial_sdk::protocol::{RpcError, UnprojectAxisKind, UnprojectHint};

    let plugin = Dimensions::new();
    let cancel = CancelToken::default();

    // Cold cache returns FRAME_NOT_CACHED (-32015).
    let cold_err = plugin
        .unproject_query(
            &unproject_params("dimensions:missing", 1, 1, [0.0; 3], None),
            &cancel,
        )
        .unwrap_err();
    assert_eq!(
        cold_err
            .downcast_ref::<spatial_sdk::RpcFailure>()
            .map(|e| e.code),
        Some(RpcError::FRAME_NOT_CACHED)
    );

    let (mut params, attachments) = mixed();
    params.session = 7;
    params.projection_seq = 1;
    // Slice 1 (`offset = 0`, `limit = 2`) caches full cohort; Slice 2 (`offset = 2`) does not evict it.
    params.offset = 0;
    params.limit = 2;
    let first = plugin
        .project_and_cache(&params, &attachments, &cancel)
        .unwrap();
    params.offset = 2;
    params.limit = 4;
    let second = plugin
        .project_and_cache(&params, &attachments, &cancel)
        .unwrap();
    assert_eq!(first.frame_id, second.frame_id);
    assert_eq!(first.points.len() + second.points.len(), 6);

    // Round-trip an occupied cell (`Winter` / `2025-11-07` / `5-15 s`).
    let occupied_pt = &first.points[0];
    let occupied = plugin
        .unproject_query(
            &unproject_params(&first.frame_id, 7, 1, occupied_pt.position, None),
            &cancel,
        )
        .unwrap();
    assert!(occupied.in_bounds);
    assert!(occupied.cell_occupied);
    assert_eq!(occupied.cell_item_count, 2);
    assert_eq!(
        occupied.suggested_group.as_ref().unwrap().key,
        occupied_pt.group.as_ref().unwrap().key
    );
    assert_eq!(
        occupied.suggested_group.as_ref().unwrap().index,
        occupied_pt.group.as_ref().unwrap().index
    );
    let dims = occupied.dimensions.as_ref().unwrap();
    assert_eq!(dims.axes[0].kind, UnprojectAxisKind::Categorical);
    assert_eq!(dims.axes[0].value.as_deref(), Some("Winter"));
    assert_eq!(dims.axes[1].kind, UnprojectAxisKind::TimestampDay);
    assert_eq!(dims.axes[1].date_value.as_deref(), Some("2025-11-07"));
    assert_eq!(dims.axes[2].kind, UnprojectAxisKind::MediaLength);
    assert_eq!(dims.axes[2].value.as_deref(), Some("5-15 s"));
    assert_eq!(dims.axes[2].bin_bounds, Some([Some(5.0), Some(15.0)]));
    // Full cohort cached across slices -> all 6 items available as weighted kNN!
    assert_eq!(occupied.neighbors.len(), 6);
    let weight_sum: f32 = occupied.neighbors.iter().map(|n| n.weight).sum();
    assert!((weight_sum - 1.0).abs() < 1e-4);

    // Query an EMPTY in-bounds cross-product cell via slot_hint (`Autumn` [1] x `2025-11-07` [1] x `5-15 s` [2]).
    let empty_cell = plugin
        .unproject_query(
            &unproject_params(
                &first.frame_id,
                7,
                1,
                [99.0, 99.0, 99.0],
                Some(UnprojectHint {
                    slot: Some([1, 1, 2]),
                    slot_fraction: Some([0.0, 0.0, 0.0]),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap();
    assert!(empty_cell.in_bounds);
    assert!(!empty_cell.cell_occupied);
    assert_eq!(empty_cell.cell_item_count, 0);
    assert!(empty_cell.suggested_group.is_some());
    assert_eq!(
        empty_cell.dimensions.as_ref().unwrap().axes[0]
            .value
            .as_deref(),
        Some("Autumn")
    );

    // Stale projection_seq returns STALE_COORD_REVISION (-32010).
    let stale_err = plugin
        .unproject_query(
            &unproject_params(&first.frame_id, 7, 999, occupied_pt.position, None),
            &cancel,
        )
        .unwrap_err();
    assert_eq!(
        stale_err
            .downcast_ref::<spatial_sdk::RpcFailure>()
            .map(|e| e.code),
        Some(RpcError::STALE_COORD_REVISION)
    );

    // Mismatched anchor_group_key (rank shift drift) also returns STALE_COORD_REVISION (-32010).
    let drift_err = plugin
        .unproject_query(
            &unproject_params(
                &first.frame_id,
                7,
                1,
                occupied_pt.position,
                Some(UnprojectHint {
                    slot: Some([2, 1, 2]),
                    slot_fraction: Some([0.0, 0.0, 0.0]),
                    anchor_group_key: Some("wrong-group-key".into()),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap_err();
    assert_eq!(
        drift_err
            .downcast_ref::<spatial_sdk::RpcFailure>()
            .map(|e| e.code),
        Some(RpcError::STALE_COORD_REVISION)
    );
}

#[test]
fn unproject_numeric_continuous_upper_and_lower_extrapolation_and_open_media_length() {
    use spatial_plugin_dimensions::Dimensions;
    use spatial_sdk::protocol::{UnprojectAxisKind, UnprojectHint};

    let plugin = Dimensions::new();
    let cancel = CancelToken::default();

    let mut attachments = AttachmentMap::default();
    // Numeric column spanning [0.0, 100.0] with 4 buckets -> width = 25.0.
    attachments.insert(1, encode_f32_le(&[0.0, 25.0, 75.0, 100.0]));
    // Duration column including open-ended >= 2h (>= 7200 s).
    attachments.insert(2, encode_f32_le(&[10.0, 45.0, 900.0, 9_000.0]));

    let params = LayoutProjectParams {
        catalog_id: "num".into(),
        session: 2,
        projection_seq: 1,
        catalog_complete: true,
        enrichment_settled: true,
        source_warnings: Default::default(),
        layout_id: "dimensions".into(),
        item_ids: vec![1, 2, 3, 4],
        facet_columns: vec![
            numeric("sensor.temp", 1, 4),
            numeric("std.duration_s", 2, 4),
            FacetColumn::CategoricalInline {
                key: "custom.tags".into(),
                display_name: "Tags".into(),
                dict: vec!["forest / night / fog".into(), "day / clear".into()],
                codes: vec![0, 0, 1, 1],
                null_code: MISSING,
                is_list: true,
            },
        ],
        control_values: [
            ("x_axis".into(), text("sensor.temp")),
            ("y_axis".into(), text("std.media_length_bucket")),
            ("z_axis".into(), text("custom.tags")),
            ("bucket_count".into(), ControlValue::Number(4.0)),
        ]
        .into(),
        activated: None,
        offset: 0,
        limit: 4,
        place_score_channel: None,
    };

    let projected = plugin
        .project_and_cache(&params, &attachments, &cancel)
        .unwrap();

    // Check list facet token splitting (`is_list = true`).
    let in_cell = plugin
        .unproject_query(
            &unproject_params(
                &projected.frame_id,
                2,
                1,
                [0.0; 3],
                Some(UnprojectHint {
                    slot: Some([0, 2, 1]), // temp bin 0, "5-15 s" (rank 2), "forest / night / fog"
                    slot_fraction: Some([0.0, 0.0, 0.0]),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap();
    let dims = in_cell.dimensions.as_ref().unwrap();
    assert_eq!(dims.axes[2].tokens, vec!["forest", "night", "fog"]);
    assert_eq!(dims.axes[1].value.as_deref(), Some("5-15 s"));
    assert_eq!(dims.axes[1].bin_bounds, Some([Some(5.0), Some(15.0)]));
    assert!((dims.axes[1].numeric_value.unwrap() - 10.0).abs() < 1e-6);

    // Check open-ended MediaLength bucket ("2 h or more", rank 12 -> [Some(7200.0), None]).
    let open_end = plugin
        .unproject_query(
            &unproject_params(
                &projected.frame_id,
                2,
                1,
                [0.0; 3],
                Some(UnprojectHint {
                    slot: Some([0, 12, 0]),
                    slot_fraction: Some([0.0, 0.0, 0.0]),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap();
    let len_axis = &open_end.dimensions.as_ref().unwrap().axes[1];
    assert_eq!(len_axis.kind, UnprojectAxisKind::MediaLength);
    assert_eq!(len_axis.value.as_deref(), Some("2 h or more"));
    assert_eq!(len_axis.bin_bounds, Some([Some(7200.0), None]));
    assert_eq!(len_axis.numeric_value, None);

    // Continuous upper extrapolation across the last numeric rank boundary!
    let rank_count = dims.axes[0].rank_count as i64;
    let at_top_edge = plugin
        .unproject_query(
            &unproject_params(
                &projected.frame_id,
                2,
                1,
                [0.0; 3],
                Some(UnprojectHint {
                    slot: Some([rank_count - 1, 2, 0]),
                    slot_fraction: Some([0.5, 0.0, 0.0]),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap();
    let just_past_top = plugin
        .unproject_query(
            &unproject_params(
                &projected.frame_id,
                2,
                1,
                [0.0; 3],
                Some(UnprojectHint {
                    slot: Some([rank_count, 2, 0]),
                    slot_fraction: Some([-0.5, 0.0, 0.0]),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap();
    let one_bin_above = plugin
        .unproject_query(
            &unproject_params(
                &projected.frame_id,
                2,
                1,
                [0.0; 3],
                Some(UnprojectHint {
                    slot: Some([rank_count, 2, 0]),
                    slot_fraction: Some([0.5, 0.0, 0.0]),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap();

    let v_edge = at_top_edge.dimensions.as_ref().unwrap().axes[0]
        .numeric_value
        .unwrap();
    let v_past = just_past_top.dimensions.as_ref().unwrap().axes[0]
        .numeric_value
        .unwrap();
    let v_above = one_bin_above.dimensions.as_ref().unwrap().axes[0]
        .numeric_value
        .unwrap();
    assert!((v_edge - 100.0).abs() < 1e-6);
    // ZERO jump discontinuity at the boundary!
    assert!((v_past - 100.0).abs() < 1e-6);
    assert!((v_above - 125.0).abs() < 1e-6);
    assert!(just_past_top.dimensions.as_ref().unwrap().axes[0].extrapolated);
    assert!(just_past_top.suggested_group.is_none());

    // Lower extrapolation (`rank = -1`) returns `suggested_group = None` and clamps to `min`.
    let below = plugin
        .unproject_query(
            &unproject_params(
                &projected.frame_id,
                2,
                1,
                [0.0; 3],
                Some(UnprojectHint {
                    slot: Some([-1, 2, 0]),
                    slot_fraction: Some([0.0, 0.0, 0.0]),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap();
    let below_axis = &below.dimensions.as_ref().unwrap().axes[0];
    assert!(below_axis.extrapolated);
    assert!(!below_axis.in_bounds);
    assert!(below.suggested_group.is_none());
    assert!((below_axis.numeric_value.unwrap() - (-12.5)).abs() < 1e-6);
    assert!((below_axis.numeric_clamped.unwrap() - 0.0).abs() < 1e-6);

    // Out-of-bounds slot with an `anchor_group_key` MUST return STALE_COORD_REVISION (#14).
    let oob_stale_err = plugin
        .unproject_query(
            &unproject_params(
                &projected.frame_id,
                2,
                1,
                [0.0; 3],
                Some(UnprojectHint {
                    slot: Some([-1, 2, 0]),
                    slot_fraction: Some([0.0, 0.0, 0.0]),
                    anchor_group_key: Some("stale-group".into()),
                    ..Default::default()
                }),
            ),
            &cancel,
        )
        .unwrap_err();
    assert_eq!(
        oob_stale_err
            .downcast_ref::<spatial_sdk::RpcFailure>()
            .map(|e| e.code),
        Some(spatial_sdk::protocol::RpcError::STALE_COORD_REVISION)
    );

    // Huge query coordinate uses f64 distance clamped to f32::MAX (never Inf) and
    // fallback weights sum to 1.0 even when k > cohort.len() (#15a).
    let mut far_req = unproject_params(&projected.frame_id, 2, 1, [f32::MAX * 0.5, 0.0, 0.0], None);
    far_req.k = 32; // > cohort.len()
    let far = plugin.unproject_query(&far_req, &cancel).unwrap();
    assert!(!far.neighbors.is_empty());
    assert!(far.neighbors.iter().all(|n| n.distance_cube.is_finite()));
    let weight_sum: f32 = far.neighbors.iter().map(|n| n.weight).sum();
    assert!(
        (weight_sum - 1.0).abs() < 1e-4,
        "fallback weights must sum to 1.0, got {weight_sum}"
    );
}
