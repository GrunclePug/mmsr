use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde_json::{json, Value};
use spatial_api::{ControlValue, ControlValues, PluginStatus, PointStatus};
use spatial_host::catalog::{
    columns, generation, Catalog, Enricher, Fence, Origin, ScoreBindings, ScoreFilter,
};
use spatial_host::composer::{compose, filter_id, status, PanelInput, Rejection, HIGHLIGHT, PLACE};
use spatial_host::core_builtin::{self, file_stamp, GRID, LOCAL_FS};
use spatial_plugin_protocol::panel_ast::PluginSectionInput;
use spatial_plugin_protocol::{
    ContentStamp, EnrichItemOutput, EnricherItemState, FacetColumn, FacetValue, ItemKey,
    LayoutPointOutput, LayoutProjectResult, PluginAlias, Representation, RepresentationAccess,
    RepresentationRole, ScoreAxisPolicy, SourceItem,
};

fn origin(order: usize, alias: &str) -> Origin {
    Origin {
        order,
        plugin_id: alias.into(),
        alias: alias.into(),
    }
}

fn source(key: &str, local: Option<&Path>, representations: Vec<Representation>) -> SourceItem {
    SourceItem {
        item_key: ItemKey::parse(key).unwrap(),
        primary_kind: "image".into(),
        status: PointStatus::Ready,
        local_file: local.map(|path| path.to_string_lossy().into_owned()),
        face_label: Some("Fixture".into()),
        representations,
        facets: BTreeMap::new(),
        caps: vec!["fixture".into()],
    }
}

fn repr(path: &Path) -> Representation {
    Representation {
        role: RepresentationRole::Primary,
        mime: "image/png".into(),
        access: RepresentationAccess::FilePath {
            path: path.to_string_lossy().into_owned(),
        },
        stamp: Some(file_stamp(path).unwrap()),
        width: Some(1),
        height: Some(1),
        duration_seconds: None,
    }
}

fn layout_point(item_id: u64) -> LayoutPointOutput {
    LayoutPointOutput {
        item_id,
        position: [0.0; 3],
        metric_position: None,
        group: None,
        coordinate_labels: [None, None, None],
        semantic_target_eligible: false,
        mutable_position: false,
    }
}

#[test]
fn a_video_poster_keeps_primary_path_kind_dimensions_and_duration() {
    let root = tempfile::tempdir().unwrap();
    let video = root.path().join("movie.mp4");
    let poster = root.path().join("poster.jpg");
    fs::write(&video, b"video").unwrap();
    fs::write(&poster, b"poster").unwrap();
    let mut catalog = Catalog::default();
    catalog.roots.push(root.path().canonicalize().unwrap());
    let mut item = core_builtin::source_item(&video, &BTreeSet::new()).unwrap();
    let owner = origin(0, LOCAL_FS);
    let id = catalog.upsert(&owner, item.clone());
    let initial_rev = catalog.item(id).unwrap().media_rev;
    let initial_primary = catalog.item(id).unwrap().primary_rev;
    let face = Representation {
        role: RepresentationRole::Poster,
        mime: "image/jpeg".into(),
        width: Some(512),
        ..repr(&poster)
    };
    catalog.probe(
        id,
        BTreeMap::from([
            ("std.width".into(), FacetValue::Int(1920)),
            ("std.height".into(), FacetValue::Int(1080)),
            ("std.duration_s".into(), FacetValue::Float(9.5)),
        ]),
        vec![face],
    );
    let project =
        |catalog: &Catalog| catalog.point(catalog.item(id).unwrap(), &layout_point(id), None);
    let point = project(&catalog);
    assert_eq!(point.path, video.to_str().unwrap());
    assert_eq!(point.face_path.as_deref(), poster.to_str());
    assert_eq!(point.media_type, "video");
    assert_eq!((point.width, point.height), (Some(1920), Some(1080)));
    assert_eq!(point.duration_seconds, Some(9.5));
    assert_eq!(point.media_rev, initial_rev + 1);
    assert_eq!(point.primary_rev, initial_primary);

    item.facets.insert("std.year".into(), FacetValue::Int(2026));
    catalog.upsert(&owner, item.clone());
    assert_eq!(project(&catalog), point);
    assert_eq!(catalog.upsert(&origin(1, "other"), item), id);
    assert_eq!(project(&catalog), point);
    assert!(catalog
        .item(id)
        .unwrap()
        .representations()
        .iter()
        .any(|(_, _, repr)| repr.role == RepresentationRole::Poster));

    fs::write(&video, b"replacement video").unwrap();
    let replacement = core_builtin::source_item(&video, &BTreeSet::new()).unwrap();
    catalog.upsert(&owner, replacement);
    let replaced = project(&catalog);
    assert_eq!(replaced.path, point.path);
    assert_eq!(replaced.face_path, None);
    assert_eq!(replaced.duration_seconds, None);
    assert_eq!(replaced.media_rev, point.media_rev + 1);
    assert_eq!(replaced.primary_rev, point.primary_rev + 1);
}

#[test]
fn probing_image_dimensions_does_not_change_the_display_revision() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("image.gif");
    fs::write(&path, b"GIF89a\x02\x00\x03\x00\x00\x00\x00").unwrap();
    let mut catalog = Catalog::default();
    let item = core_builtin::source_item(&path, &BTreeSet::new()).unwrap();
    let (facets, representations) = core_builtin::probe_file(&item.representations[0], root.path());
    let id = catalog.upsert(&origin(0, LOCAL_FS), item);
    let initial_rev = catalog.item(id).unwrap().media_rev;
    assert!(representations.is_empty());
    catalog.probe(id, facets, representations);
    let point = catalog.point(catalog.item(id).unwrap(), &layout_point(id), None);
    assert_eq!(point.media_rev, initial_rev);
    assert_eq!((point.width, point.height), (Some(2), Some(3)));
}

#[test]
fn streams_use_a_real_face_or_a_title_and_keep_web_provenance() {
    let root = tempfile::tempdir().unwrap();
    let thumbnail = root.path().join("thumb.jpg");
    let downloaded = root.path().join("copy.mp4");
    fs::write(&thumbnail, b"thumbnail").unwrap();
    fs::write(&downloaded, b"video").unwrap();
    let owner = origin(0, "remote");
    let mut catalog = Catalog::default();
    let mut item = source(
        "url:video",
        None,
        vec![Representation {
            role: RepresentationRole::Primary,
            mime: "video/mp4".into(),
            access: RepresentationAccess::PluginStream {
                handle: "first".into(),
            },
            stamp: Some(ContentStamp::Stream {
                version: "video".into(),
            }),
            width: Some(1920),
            height: Some(1080),
            duration_seconds: Some(19.0),
        }],
    );
    item.primary_kind = "video".into();
    item.face_label = Some("A stream title".into());
    item.facets.insert(
        "std.source_url".into(),
        FacetValue::Text("https://example.com/video".into()),
    );
    let id = catalog.upsert(&owner, item.clone());
    let point =
        |catalog: &Catalog| catalog.point(catalog.item(id).unwrap(), &layout_point(id), None);
    let bare = point(&catalog);
    assert!(bare.path.is_empty());
    assert_eq!(bare.display_face_path(), None);
    assert_eq!(bare.face_label.as_deref(), Some("A stream title"));
    assert!(bare.web.unwrap().streamed);

    item.representations.push(Representation {
        role: RepresentationRole::Thumbnail,
        ..repr(&thumbnail)
    });
    catalog.upsert(&owner, item.clone());
    let pictured = point(&catalog);
    assert!(pictured.path.is_empty());
    assert_eq!(pictured.face_path.as_deref(), thumbnail.to_str());
    assert_eq!(pictured.media_type, "video");
    assert_eq!(
        (pictured.width, pictured.height, pictured.duration_seconds),
        (Some(1920), Some(1080), Some(19.0))
    );
    item.representations[0].access = RepresentationAccess::PluginStream {
        handle: "renewed".into(),
    };
    catalog.upsert(&owner, item.clone());
    assert_eq!(point(&catalog).media_rev, pictured.media_rev);

    item.representations[0].access = RepresentationAccess::FilePath {
        path: downloaded.to_str().unwrap().into(),
    };
    catalog.upsert(&owner, item);
    let local = point(&catalog);
    assert_eq!(local.path, downloaded.to_str().unwrap());
    let web = local.web.unwrap();
    assert_eq!(web.source_url, "https://example.com/video");
    assert!(!web.streamed);
    assert_eq!(local.media_rev, pictured.media_rev);
}

#[test]
fn local_non_picture_media_keeps_its_kind_path_and_kind_tile_label() {
    let root = tempfile::tempdir().unwrap();
    let owner = origin(0, LOCAL_FS);
    let extensions = BTreeSet::from(["mp3".into(), "pdf".into(), "docx".into(), "txt".into()]);
    let mut catalog = Catalog::default();
    for (file, kind) in [
        ("track.mp3", "audio"),
        ("article.pdf", "pdf"),
        ("letter.docx", "document"),
        ("notes.txt", "text"),
    ] {
        let path = root.path().join(file);
        fs::write(&path, b"media").unwrap();
        let item = core_builtin::source_item(&path, &extensions).unwrap();
        let id = catalog.upsert(&owner, item);
        let point = catalog.point(catalog.item(id).unwrap(), &layout_point(id), None);
        assert_eq!(point.media_type, kind);
        assert_eq!(point.path, path.to_str().unwrap());
        assert_eq!(point.face_label.as_deref(), Some(file));
        assert!(point.display_face_path().is_none());
    }
}

#[test]
fn a_later_scan_keeps_earlier_admissions_on_a_full_page() {
    let root = tempfile::tempdir().unwrap();
    // Scan the root by the name the catalog keeps, as the host does.
    let canonical = root.path().canonicalize().unwrap();
    let owner = origin(0, LOCAL_FS);
    let mut catalog = Catalog::default();
    catalog.roots.push(canonical.clone());
    let scan = |catalog: &mut Catalog| {
        core_builtin::walk_local(
            &canonical,
            &BTreeSet::new(),
            &BTreeSet::new(),
            || false,
            |item| {
                catalog.upsert(&owner, item);
                true
            },
        );
    };
    for name in ["z.png", "a.png", "t.png"] {
        fs::write(root.path().join(name), b"image").unwrap();
    }
    scan(&mut catalog);
    let page = |catalog: &Catalog| {
        let ids = catalog
            .ordered_items()
            .iter()
            .map(|item| item.id)
            .collect::<Vec<_>>();
        core_builtin::grid(&ids, &ControlValues::new(), 0)
            .points
            .into_iter()
            .skip(1)
            .take(2)
            .map(|point| catalog.item(point.item_id).unwrap().key.to_string())
            .collect::<Vec<_>>()
    };
    let before = page(&catalog);
    let file = |name| format!("{}{name}", std::path::MAIN_SEPARATOR);
    assert!(before[0].ends_with(&file("t.png")), "{before:?}");
    assert!(before[1].ends_with(&file("z.png")), "{before:?}");
    fs::write(root.path().join("000_early.png"), b"image").unwrap();
    scan(&mut catalog);
    assert_eq!(catalog.items().count(), 4);
    assert_eq!(page(&catalog), before);
}

#[test]
fn merge_requires_explicit_local_file_inside_a_user_root() {
    let root = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();
    let inside = root.path().join("inside.png");
    let outside = other.path().join("outside.png");
    fs::write(&inside, b"image").unwrap();
    fs::write(&outside, b"image").unwrap();
    let mut catalog = Catalog::default();
    catalog.roots.push(root.path().canonicalize().unwrap());
    let local = origin(0, LOCAL_FS);
    let remote = origin(1, "remote");
    let local_key = ItemKey::file(&inside.canonicalize().unwrap());
    let id = catalog.upsert(
        &local,
        source(local_key.as_str(), Some(&inside), vec![repr(&inside)]),
    );
    let mut merged = source("remote:inside", Some(&inside), vec![]);
    merged
        .facets
        .insert("std.title".into(), FacetValue::Text("remote title".into()));
    assert_eq!(catalog.upsert(&remote, merged), id);
    assert_eq!(
        catalog.item(id).unwrap().facets()["std.title"],
        FacetValue::Text("remote title".into())
    );
    assert_ne!(
        catalog.upsert(
            &remote,
            source("remote:implicit", None, vec![repr(&inside)])
        ),
        id
    );
    let outside_id = catalog.upsert(
        &remote,
        source("remote:outside", Some(&outside), vec![repr(&outside)]),
    );
    assert_eq!(
        catalog.item(outside_id).unwrap().key.as_str(),
        "remote:outside"
    );
    let forged = catalog.upsert(&origin(2, "file"), source(local_key.as_str(), None, vec![]));
    assert_ne!(forged, id);

    #[cfg(unix)]
    {
        let link = root.path().join("escape.png");
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        let link_id = catalog.upsert(&remote, source("remote:escape", Some(&link), vec![]));
        assert_eq!(catalog.item(link_id).unwrap().key.as_str(), "remote:escape");
    }
    catalog.reconcile(&remote, &BTreeSet::new());
    assert!(!catalog.item(id).unwrap().facets().contains_key("std.title"));
    catalog.remove(&local, &local_key);
    assert!(catalog.item(id).is_none());
    assert_eq!(
        catalog.upsert(
            &local,
            source(local_key.as_str(), Some(&inside), vec![repr(&inside)])
        ),
        id
    );
}

fn enricher(alias: &str, priority: i32) -> Enricher {
    Enricher {
        alias: alias.into(),
        id: "rank".into(),
        priority,
    }
}

fn fence(request_id: u64, version: u64, stamp: Option<ContentStamp>) -> Fence {
    Fence {
        request_id,
        worker_gen: version,
        gen: generation(version, 1, &ControlValues::new(), &0, 1),
        repr_index: 0,
        stamp,
    }
}

fn scored(
    id: u64,
    fence: &Fence,
    state: Option<EnricherItemState>,
    score: Option<f32>,
) -> EnrichItemOutput {
    EnrichItemOutput {
        item_id: id,
        request_id: fence.request_id,
        gen: fence.gen.clone(),
        state,
        scores: score
            .map(|score| BTreeMap::from([("rank".into(), score)]))
            .unwrap_or_default(),
        attributes: BTreeMap::from([("std.title".into(), FacetValue::Text("Enriched".into()))]),
        representations: vec![],
        background_pending: false,
    }
}

#[test]
fn only_current_request_generation_and_file_stamp_can_commit() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("fixture.png");
    fs::write(&path, b"initial").unwrap();
    let mut catalog = Catalog::default();
    let origin = origin(0, "source");
    let ranker = enricher("ranker", 5);
    let representation = repr(&path);
    let id = catalog.upsert(
        &origin,
        source("source:item", None, vec![representation.clone()]),
    );
    let first = fence(10, 1, representation.stamp.clone());
    let next = fence(11, 2, representation.stamp.clone());
    assert!(catalog.begin(id, &ranker, first.clone()));
    let mut settled = scored(id, &first, None, Some(0.5));
    let poster = root.path().join("cover.jpg");
    fs::write(&poster, b"poster").unwrap();
    settled.representations.push(Representation {
        role: RepresentationRole::Poster,
        ..repr(&poster)
    });
    assert!(catalog.settle(&ranker, settled));
    let rev = catalog.item(id).unwrap().media_rev;
    assert_eq!(
        catalog.item(id).unwrap().score("score:ranker:rank"),
        Some(0.5)
    );
    assert!(catalog.begin(id, &ranker, next.clone()));
    let item = catalog.item(id).unwrap();
    assert_eq!(item.score("score:ranker:rank"), Some(0.5));
    assert_eq!(
        item.facets()["std.title"],
        FacetValue::Text("Enriched".into())
    );
    assert_eq!(item.media_rev, rev);
    assert_eq!(
        catalog
            .point(item, &layout_point(id), None)
            .face_path
            .as_deref(),
        poster.to_str()
    );
    let mut stale = scored(id, &next, None, Some(0.8));
    stale.request_id = first.request_id;
    assert!(!catalog.settle(&ranker, stale));
    let mut stale = scored(id, &next, None, Some(0.8));
    stale.gen = first.gen.clone();
    assert!(!catalog.settle(&ranker, stale));
    fs::write(&path, b"changed size").unwrap();
    assert!(!catalog.settle(&ranker, scored(id, &next, None, Some(0.8))));
    assert!(catalog.item(id).unwrap().item_rev > 1);
}

#[test]
fn score_modes_and_unmapped_reasons_follow_item_state() {
    let mut catalog = Catalog::default();
    let owner = origin(0, "source");
    let ranker = enricher("ranker", 1);
    let done = catalog.upsert(&owner, source("source:done", None, vec![]));
    let above = catalog.upsert(&owner, source("source:above", None, vec![]));
    let pending = catalog.upsert(&owner, source("source:pending", None, vec![]));
    let na = catalog.upsert(&owner, source("source:na", None, vec![]));
    let failed = catalog.upsert(&owner, source("source:failed", None, vec![]));
    let fence = fence(1, 1, None);
    for id in [done, above, pending, na, failed] {
        assert!(catalog.begin(id, &ranker, fence.clone()));
    }
    assert!(catalog.settle(&ranker, scored(done, &fence, None, Some(0.6))));
    assert!(catalog.settle(&ranker, scored(above, &fence, None, Some(0.9))));
    assert!(catalog.settle(
        &ranker,
        scored(
            na,
            &fence,
            Some(EnricherItemState::NotApplicable {
                reason: "unsupported".into()
            }),
            None
        )
    ));
    assert!(catalog.settle(
        &ranker,
        scored(
            failed,
            &fence,
            Some(EnricherItemState::Failed {
                reason: "poison".into()
            }),
            None
        )
    ));
    let channel = "score:ranker:rank";
    let mut bindings = ScoreBindings {
        highlight: Some(channel.into()),
        place: Some(channel.into()),
        filters: BTreeMap::from([(channel.into(), ScoreFilter::Top(1))]),
    };
    let mut layout = LayoutPointOutput {
        item_id: above,
        position: [1.0, 2.0, 3.0],
        metric_position: None,
        group: None,
        coordinate_labels: [None, None, None],
        semantic_target_eligible: false,
        mutable_position: true,
    };
    let item = catalog.item(above).unwrap();
    assert_eq!(
        catalog
            .point(item, &layout, bindings.highlight.as_deref())
            .score,
        Some(0.9)
    );
    let items: Vec<_> = catalog.items().collect();
    let filtered = bindings.filter(&items);
    assert_eq!(filtered[&pending], "Score pending");
    assert_eq!(filtered[&na], "Not applicable: unsupported");
    assert_eq!(filtered[&failed], "Failed: poison");
    assert_eq!(filtered[&done], "Outside top scores");
    assert!(!filtered.contains_key(&above));
    bindings
        .filters
        .insert(channel.into(), ScoreFilter::Threshold(0.7));
    assert_eq!(bindings.filter(&items)[&done], "Below score threshold");
    bindings.place(item, &mut layout, ScoreAxisPolicy::Axis);
    assert_eq!(layout.position, [1.0, 2.0, 3.0]);
    assert_eq!(
        bindings.axis_channel(ScoreAxisPolicy::Axis).as_deref(),
        Some(channel)
    );
    assert!(bindings
        .axis_channel(ScoreAxisPolicy::Unsupported)
        .is_none());
    bindings.place(item, &mut layout, ScoreAxisPolicy::Unsupported);
    assert_eq!(layout.position[2], 3.0);
    bindings.place(item, &mut layout, ScoreAxisPolicy::ZOverride);
    assert_eq!(layout.position, [1.0, 2.0, 0.9]);
    layout.mutable_position = false;
    layout.position[2] = 2.0;
    bindings.place(item, &mut layout, ScoreAxisPolicy::ZOverride);
    assert_eq!(layout.position[2], 0.9);
    assert!(layout.mutable_position);
}

#[test]
fn facet_columns_keep_stable_dictionary_and_explicit_nulls() {
    let mut catalog = Catalog::default();
    let owner = origin(0, "column");
    for index in 0..40 {
        let mut item = source(&format!("column:{index:02}"), None, vec![]);
        if index % 2 == 0 {
            item.facets
                .insert("std.category".into(), FacetValue::Text("a".into()));
            item.facets.insert("std.value".into(), FacetValue::Int(5));
        }
        catalog.upsert(&owner, item);
    }
    let items: Vec<_> = catalog.items().collect();
    let (large, attached) = columns(&items, &BTreeMap::new());
    assert!(matches!(
        &large[0],
        FacetColumn::Categorical {
            null_code: u32::MAX,
            len: 40,
            ..
        }
    ));
    assert!(matches!(&large[1], FacetColumn::NumericF32 { len: 40, .. }));
    assert_eq!(&attached[0].1[..8], &[0, 0, 0, 0, 255, 255, 255, 255]);
    assert!(f32::from_le_bytes(attached[1].1[4..8].try_into().unwrap()).is_nan());
    let (inline, _) = columns(&items[..2], &BTreeMap::new());
    assert!(
        matches!(&inline[0], FacetColumn::CategoricalInline { codes, null_code: u32::MAX, .. } if codes == &[0, u32::MAX])
    );
}

fn section(id: &str, widget: &str) -> Value {
    json!({"id": id, "label": id, "error": "arbitrary plugin error", "children": [
        {"kind":"text","id":widget,"label":"Input","value":"","submits":false,"persist":"view"},
        {"kind":"future_widget","id":format!("{widget}-future"),"arbitrary":{"preserved":true}},
    ]})
}

#[test]
fn section_errors_and_apply_drafts_stay_in_the_target_scope() {
    let a = PluginAlias::new("alpha").unwrap();
    let b = PluginAlias::new("beta").unwrap();
    let inputs = vec![
        PluginSectionInput {
            alias: a.clone(),
            sections: vec![section("first", "query"), section("second", "other")],
            submit_rejection: None,
            status: status(&a, PluginStatus::Error, false, Some("Offline")),
            extra_stats: vec![],
        },
        PluginSectionInput {
            alias: b.clone(),
            sections: vec![section("first", "query")],
            submit_rejection: None,
            status: None,
            extra_stats: vec![],
        },
    ];
    let layouts = BTreeMap::from([(GRID.into(), "Grid".into())]);
    let scores = BTreeSet::from(["score:alpha:rank".into()]);
    let values =
        ControlValues::from([("alpha::query".into(), ControlValue::Text("original".into()))]);
    let frame = LayoutProjectResult::default();
    let rejection = Rejection {
        submit_seq: 0,
        section: "alpha::second".into(),
        message: "Invalid value".into(),
        clear_drafts: true,
    };
    let render = |rejection| {
        compose(PanelInput {
            layouts: &layouts,
            active_layout: GRID,
            frame: &frame,
            score_policy: ScoreAxisPolicy::Unsupported,
            scores: &scores,
            values: &values,
            plugins: inputs.clone(),
            rejection,
        })
        .unwrap()
    };
    let panel = render(Some(&rejection));
    assert_eq!(
        panel.submit_scope("alpha::__apply::second").unwrap(),
        ("alpha::second", BTreeSet::from(["alpha::other".into()]))
    );
    assert_eq!(
        panel.submit_scope("beta::__apply::first").unwrap(),
        ("beta::first", BTreeSet::from(["beta::query".into()]))
    );
    let wire = panel.wire();
    let sections = wire["widgets"][0]["sections"].as_array().unwrap();
    let find = |id| sections.iter().find(|section| section["id"] == id).unwrap();
    let score_controls = find("__scores")["children"].as_array().unwrap();
    let persist = |id: &str| {
        &score_controls
            .iter()
            .find(|control| control["id"] == id)
            .unwrap()["persist"]
    };
    assert_eq!(persist(HIGHLIGHT), "none");
    assert_eq!(persist(PLACE), "view");
    assert_eq!(persist(&filter_id("score:alpha:rank")), "view");
    assert_eq!(find("alpha::first")["badge"], "Error");
    assert_eq!(find("alpha::first")["children"][0]["kind"], "info");
    assert!(find("alpha::first").get("error").is_none());
    assert_eq!(find("alpha::second")["error"], "Invalid value");
    assert!(find("beta::first").get("error").is_none());
    assert_eq!(
        find("beta::first")["children"][1]["arbitrary"]["preserved"],
        true
    );
    assert!(panel.typed.clear_drafts);
    let clean = render(None);
    assert!(!clean.typed.clear_drafts);
    assert!(clean.typed.rejection().is_none());
    assert_eq!(panel.typed.revision, clean.typed.revision);
}

#[test]
fn generic_layouts_receive_numeric_timestamp_columns() {
    let origin = origin(0, LOCAL_FS);
    let mut catalog = Catalog::default();
    let times = [1_735_707_599.875, 1_735_707_600.125];
    for (index, time) in times.into_iter().enumerate() {
        let mut item = source(&format!("file:/precision/{index}"), None, Vec::new());
        item.facets
            .insert("std.created_at".into(), FacetValue::Float(time));
        catalog.upsert(&origin, item);
    }
    let (columns, attachments) = columns(&catalog.ordered_items(), &BTreeMap::new());
    let (id, len) = columns
        .iter()
        .find_map(|column| match column {
            FacetColumn::NumericF32 {
                key,
                attachment_id,
                len,
                ..
            } if key == "std.created_at" => Some((*attachment_id, *len)),
            _ => None,
        })
        .expect("expected a numeric_f32 timestamp column");
    assert_eq!(len, times.len());
    assert_eq!(
        attachments[id as usize].1,
        times
            .into_iter()
            .flat_map(|time| (time as f32).to_le_bytes())
            .collect::<Vec<_>>()
    );
}

#[test]
fn scores_controls_use_human_labels_and_option_tooltips() {
    let layouts = BTreeMap::from([(GRID.into(), "Grid".into())]);
    let frame = LayoutProjectResult::default();
    let values = ControlValues::new();
    let single_scores = BTreeSet::from(["score:embeddings:similarity".into()]);
    let panel = compose(PanelInput {
        layouts: &layouts,
        active_layout: GRID,
        frame: &frame,
        score_policy: ScoreAxisPolicy::ZOverride,
        scores: &single_scores,
        values: &values,
        plugins: Vec::new(),
        rejection: None,
    })
    .unwrap();
    let wire = panel.wire();
    let sections = wire["widgets"][0]["sections"].as_array().unwrap();
    let scores_section = sections.iter().find(|s| s["id"] == "__scores").unwrap();
    let controls = scores_section["children"].as_array().unwrap();
    let highlight = controls.iter().find(|c| c["id"] == HIGHLIGHT).unwrap();
    let highlight_opts = highlight["options"].as_array().unwrap();
    assert_eq!(highlight_opts[1]["value"], "score:embeddings:similarity");
    assert_eq!(highlight_opts[1]["label"], "Similarity");
    assert!(highlight_opts
        .iter()
        .all(|opt| opt["detail"].as_str().is_some_and(|d| !d.is_empty())));
    let place = controls.iter().find(|c| c["id"] == PLACE).unwrap();
    assert!(place["options"]
        .as_array()
        .unwrap()
        .iter()
        .all(|opt| opt["detail"].as_str().is_some_and(|d| !d.is_empty())));
    let filter = controls
        .iter()
        .find(|c| c["id"] == filter_id("score:embeddings:similarity"))
        .unwrap();
    assert_eq!(filter["label"], "Filter");
    assert!(filter["options"]
        .as_array()
        .unwrap()
        .iter()
        .all(|opt| opt["detail"].as_str().is_some_and(|d| !d.is_empty())));

    // Duplicate score names across plugins disambiguate with the plugin alias.
    let dup_scores = BTreeSet::from(["score:alpha:rank".into(), "score:beta:rank".into()]);
    let dup_panel = compose(PanelInput {
        layouts: &layouts,
        active_layout: GRID,
        frame: &frame,
        score_policy: ScoreAxisPolicy::Axis,
        scores: &dup_scores,
        values: &values,
        plugins: Vec::new(),
        rejection: None,
    })
    .unwrap();
    let dup_wire = dup_panel.wire();
    let dup_controls = dup_wire["widgets"][0]["sections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "__scores")
        .unwrap()["children"]
        .as_array()
        .unwrap();
    let dup_labels: Vec<_> = dup_controls.iter().find(|c| c["id"] == HIGHLIGHT).unwrap()["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|opt| opt["label"].as_str().unwrap())
        .collect();
    assert_eq!(dup_labels, ["None", "Alpha · Rank", "Beta · Rank"]);
}
