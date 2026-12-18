//! Context-menu billboard actions for refining embedding axes.
//!
//! Actions stay hidden until the active layout is `embeddings` and the hovered
//! item belongs to an embedded view with active Text or Examples axes:
//! - On active Text axes: `Exclude from X / Y / Z` toggles the item in
//!   `text_axis_{x,y,z}_exclude`, projecting its direction out of the text axis
//!   via Gram-Schmidt orthogonalization.
//! - On active Examples axes: `Use as X+ / X- example` toggles the item in
//!   `text_axis_{x,y,z}_{pos,neg}` without hand-typing paths or IDs.

use std::collections::BTreeSet;

use spatial_plugin_protocol::{
    ActionCancelParams, ActionExecuteParams, ActionExecuteResult, ActionListResult,
    ActionStateParams,
};
use spatial_sdk::api::{
    ActionDescriptor, ActionEntryKind, ActionTargetScope, CapPredicate, ControlValue,
    ControlValues, EffectKind, TypedEffect,
};
use spatial_sdk::{ActionHandler, CancelToken, PluginContext, Result};

use crate::exemplar::{remove_entry, toggle_entry, ExampleIndex};
use crate::panel::Axis;
use crate::{Embeddings, Runtime};

const LAYOUT_ID: &str = "embeddings";
const SECTION: &str = "Axes";
const MAX_LABEL_CHARS: usize = 28;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AxisAction {
    Exclude(usize),
    Example { axis: usize, positive: bool },
}

const ALL_ACTIONS: [(&str, &str, AxisAction); 9] = [
    ("exclude_axis_x", "Exclude from X", AxisAction::Exclude(0)),
    ("exclude_axis_y", "Exclude from Y", AxisAction::Exclude(1)),
    ("exclude_axis_z", "Exclude from Z", AxisAction::Exclude(2)),
    (
        "example_axis_x_pos",
        "Use as X+ example",
        AxisAction::Example {
            axis: 0,
            positive: true,
        },
    ),
    (
        "example_axis_x_neg",
        "Use as X- example",
        AxisAction::Example {
            axis: 0,
            positive: false,
        },
    ),
    (
        "example_axis_y_pos",
        "Use as Y+ example",
        AxisAction::Example {
            axis: 1,
            positive: true,
        },
    ),
    (
        "example_axis_y_neg",
        "Use as Y- example",
        AxisAction::Example {
            axis: 1,
            positive: false,
        },
    ),
    (
        "example_axis_z_pos",
        "Use as Z+ example",
        AxisAction::Example {
            axis: 2,
            positive: true,
        },
    ),
    (
        "example_axis_z_neg",
        "Use as Z- example",
        AxisAction::Example {
            axis: 2,
            positive: false,
        },
    ),
];

const AXIS_LETTERS: [&str; 3] = ["x", "y", "z"];
const AXIS_NAMES: [&str; 3] = ["X", "Y", "Z"];

fn parse_action(id: &str) -> Option<AxisAction> {
    ALL_ACTIONS
        .iter()
        .find(|(action_id, _, _)| *action_id == id)
        .map(|(_, _, action)| *action)
}

fn descriptor(id: &str, label: String, hidden: bool, checked: Option<bool>) -> ActionDescriptor {
    ActionDescriptor {
        id: id.to_owned(),
        plugin_id: LAYOUT_ID.to_owned(),
        label,
        section: SECTION.to_owned(),
        kind: ActionEntryKind::Toggle,
        scope: ActionTargetScope::SingleBillboard,
        when: CapPredicate::Always,
        effects: vec![EffectKind::PatchLayoutControls, EffectKind::Toast],
        dynamic_state: true,
        value: checked.map(|on| if on { "true" } else { "false" }.to_owned()),
        disabled: false,
        hidden,
        state_authoritative: false,
        job_state: None,
    }
}

fn static_descriptors() -> Vec<ActionDescriptor> {
    ALL_ACTIONS
        .iter()
        .map(|(id, label, _)| descriptor(id, (*label).to_owned(), true, None))
        .collect()
}

fn active_layout_is_embeddings(active_layout_id: Option<&str>) -> bool {
    match active_layout_id {
        Some(layout) => layout == LAYOUT_ID || layout.ends_with(&format!("::{LAYOUT_ID}")),
        None => true,
    }
}

fn truncate_label(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}\u{2026}")
    } else {
        prefix
    }
}

fn text_axis_title(negative: &str, positive: &str) -> String {
    let raw = match (negative.is_empty(), positive.is_empty()) {
        (false, false) => format!("{negative} \u{2194} {positive}"),
        (true, false) => positive.to_owned(),
        (false, true) => format!("not {negative}"),
        (true, true) => String::new(),
    };
    truncate_label(&raw, MAX_LABEL_CHARS)
}

fn item_path(item: &crate::store::StoredItem) -> Option<&str> {
    #[cfg(unix)]
    {
        item.search_path.as_ref().map(|path| path.path.as_str())
    }
    #[cfg(not(unix))]
    {
        let _ = item;
        None
    }
}

fn state_for_runtime(runtime: &Runtime, params: &ActionStateParams) -> ActionListResult {
    let mut actions = static_descriptors();
    if !active_layout_is_embeddings(params.active_layout_id.as_deref()) {
        return ActionListResult { actions };
    }
    let Some(item_id) = params.item_id else {
        return ActionListResult { actions };
    };
    let snapshot = {
        let layout = runtime.layout.lock().unwrap();
        layout.resolve_session_axes(params.session, &params.control_values)
    };
    let Some(snapshot) = snapshot else {
        return ActionListResult { actions };
    };
    let store = runtime.store.lock().unwrap();
    if store
        .items
        .get(&item_id)
        .and_then(|item| item.vector.as_ref())
        .is_none()
    {
        return ActionListResult { actions };
    }
    let index = ExampleIndex::from_optional(store.items.iter().filter_map(|(id, item)| {
        item.vector.as_ref()?;
        Some((*id, item_path(item)))
    }));
    let view: BTreeSet<u64> = snapshot.view_item_ids.iter().copied().collect();
    let active_count = snapshot.dimensions.min(if snapshot.place { 2 } else { 3 });

    for ((_, _, kind), desc) in ALL_ACTIONS.iter().zip(&mut actions) {
        match *kind {
            AxisAction::Exclude(axis_idx) if axis_idx < active_count => {
                if let Axis::Text {
                    negative,
                    positive,
                    exclude,
                } = &snapshot.axes[axis_idx]
                {
                    if !negative.is_empty() || !positive.is_empty() {
                        let entries = index.parse_entries(exclude, |id| view.contains(&id));
                        let excluded = entries.iter().any(|(_, id)| *id == Some(item_id));
                        let title = text_axis_title(negative, positive);
                        desc.label = format!("Exclude from {} (\"{title}\")", AXIS_NAMES[axis_idx]);
                        desc.hidden = false;
                        desc.value = Some(if excluded { "true" } else { "false" }.to_owned());
                    }
                }
            }
            AxisAction::Example { axis, positive } if axis < active_count => {
                if let Axis::Exemplar {
                    negative,
                    positive: pos_text,
                } = &snapshot.axes[axis]
                {
                    let pole = if positive { pos_text } else { negative };
                    let entries = index.parse_entries(pole, |id| view.contains(&id));
                    let present = entries.iter().any(|(_, id)| *id == Some(item_id));
                    desc.hidden = false;
                    desc.value = Some(if present { "true" } else { "false" }.to_owned());
                }
            }
            _ => {}
        }
    }

    ActionListResult { actions }
}

fn execute_for_runtime(
    runtime: &Runtime,
    params: &ActionExecuteParams,
) -> Result<ActionExecuteResult> {
    let Some(action) = parse_action(&params.action_id) else {
        anyhow::bail!("Unknown embeddings action '{}'", params.action_id);
    };
    if !active_layout_is_embeddings(params.active_layout_id.as_deref()) {
        anyhow::bail!("Embeddings layout is not active");
    }
    let Some(&item_id) = params.item_ids.first() else {
        anyhow::bail!("Missing target item for action");
    };
    let snapshot = {
        let layout = runtime.layout.lock().unwrap();
        layout.resolve_session_axes(params.session, &params.control_values)
    }
    .ok_or_else(|| anyhow::anyhow!("No active embeddings layout session"))?;

    let active_count = snapshot.dimensions.min(if snapshot.place { 2 } else { 3 });
    let desired = params.value.as_ref().map(ControlValue::as_bool);

    let store = runtime.store.lock().unwrap();
    let Some(target) = store
        .items
        .get(&item_id)
        .filter(|item| item.vector.is_some())
    else {
        anyhow::bail!("Item does not have an embedding yet");
    };
    let index = ExampleIndex::from_optional(store.items.iter().filter_map(|(id, item)| {
        item.vector.as_ref()?;
        Some((*id, item_path(item)))
    }));
    let token = index.preferred_token(item_id, item_path(target));
    let view: BTreeSet<u64> = snapshot.view_item_ids.iter().copied().collect();
    let preferred = |id: u64| view.contains(&id);

    let mut values = ControlValues::new();
    let toast = match action {
        AxisAction::Exclude(axis_idx) => {
            anyhow::ensure!(axis_idx < active_count, "Axis is not active");
            let Axis::Text {
                negative,
                positive,
                exclude,
            } = &snapshot.axes[axis_idx]
            else {
                anyhow::bail!("Axis {} is not a text axis", AXIS_NAMES[axis_idx]);
            };
            anyhow::ensure!(
                !negative.is_empty() || !positive.is_empty(),
                "Axis {} has no active text prompt",
                AXIS_NAMES[axis_idx]
            );
            let (updated, included) =
                toggle_entry(exclude, &index, preferred, item_id, &token, desired);
            let letter = AXIS_LETTERS[axis_idx];
            values.insert(
                format!("text_axis_{letter}_exclude"),
                ControlValue::Text(updated),
            );
            if included {
                format!("Excluded {token} from {} axis", AXIS_NAMES[axis_idx])
            } else {
                format!("Removed {token} from {} exclusions", AXIS_NAMES[axis_idx])
            }
        }
        AxisAction::Example { axis, positive } => {
            anyhow::ensure!(axis < active_count, "Axis is not active");
            let Axis::Exemplar {
                negative,
                positive: pos_text,
            } = &snapshot.axes[axis]
            else {
                anyhow::bail!("Axis {} is not an examples axis", AXIS_NAMES[axis]);
            };
            let letter = AXIS_LETTERS[axis];
            let (target_text, target_key, other_text, other_key, pole_label) = if positive {
                (
                    pos_text,
                    format!("text_axis_{letter}_pos"),
                    negative,
                    format!("text_axis_{letter}_neg"),
                    format!("{}+", AXIS_NAMES[axis]),
                )
            } else {
                (
                    negative,
                    format!("text_axis_{letter}_neg"),
                    pos_text,
                    format!("text_axis_{letter}_pos"),
                    format!("{}-", AXIS_NAMES[axis]),
                )
            };
            let (updated, included) =
                toggle_entry(target_text, &index, preferred, item_id, &token, desired);
            values.insert(target_key, ControlValue::Text(updated));
            if included {
                let cleaned_other = remove_entry(other_text, &index, preferred, item_id);
                if cleaned_other != *other_text {
                    values.insert(other_key, ControlValue::Text(cleaned_other));
                }
                format!("Added {token} to {pole_label} examples")
            } else {
                format!("Removed {token} from {pole_label} examples")
            }
        }
    };

    drop(store);
    {
        let mut layout = runtime.layout.lock().unwrap();
        layout.apply_optimistic_patch(params.session, &values);
    }

    Ok(ActionExecuteResult {
        effects: vec![
            TypedEffect::PatchLayoutControls {
                layout_id: LAYOUT_ID.to_owned(),
                values,
            },
            TypedEffect::Toast {
                message: toast,
                is_error: false,
            },
        ],
        state: None,
    })
}

impl ActionHandler for Embeddings {
    fn list(&self, _ctx: &PluginContext) -> Result<ActionListResult> {
        Ok(ActionListResult {
            actions: static_descriptors(),
        })
    }

    fn state(&self, _ctx: &PluginContext, params: ActionStateParams) -> Result<ActionListResult> {
        Ok(state_for_runtime(&self.runtime(), &params))
    }

    fn execute(
        &self,
        _ctx: &PluginContext,
        cancel: &CancelToken,
        params: ActionExecuteParams,
    ) -> Result<ActionExecuteResult> {
        cancel.check()?;
        execute_for_runtime(&self.runtime(), &params)
    }

    fn cancel(&self, _ctx: &PluginContext, _params: ActionCancelParams) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use spatial_plugin_protocol::{EnricherItemState, ItemKey};

    use super::*;
    use crate::layout::SessionAxisSnapshot;
    use crate::store::{MediaKind, Space, StoredItem, Vector};
    use crate::Config;

    fn test_runtime() -> Runtime {
        Runtime::new(
            Config::read(&ControlValues::new()).unwrap(),
            #[cfg(unix)]
            Arc::default(),
        )
    }

    /// The token that names an item in an exclusion or exemplar list: its file
    /// name where items carry search paths (Unix), its id elsewhere.
    fn token(id: u64, file_name: &str) -> String {
        if cfg!(unix) {
            file_name.to_owned()
        } else {
            id.to_string()
        }
    }

    fn insert_item(runtime: &Runtime, id: u64, path: &str, values: Vec<f32>) {
        #[cfg(not(unix))]
        let _ = path;
        let space = Space {
            id: "visual".into(),
            dim: values.len(),
        };
        let vector = Arc::new(Vector::normalized(space, values, None).unwrap());
        let item = StoredItem {
            #[cfg(unix)]
            request_id: 1,
            #[cfg(unix)]
            gen: "g".into(),
            #[cfg(unix)]
            item_rev: 1,
            #[cfg(unix)]
            repr: spatial_plugin_protocol::Representation {
                role: spatial_plugin_protocol::RepresentationRole::Primary,
                mime: "image/png".into(),
                access: spatial_plugin_protocol::RepresentationAccess::FilePath {
                    path: path.to_owned(),
                },
                width: None,
                height: None,
                duration_seconds: None,
                stamp: None,
            },
            #[cfg(unix)]
            search_path: Some(crate::store::SearchPath {
                path: path.to_owned(),
                root: None,
            }),
            kind: MediaKind::Image,
            state: EnricherItemState::Done,
            vector: Some(vector),
        };
        runtime.store.lock().unwrap().items.insert(id, item);
    }

    fn set_session_axes(runtime: &Runtime, session: u64, snapshot: SessionAxisSnapshot) {
        runtime
            .layout
            .lock()
            .unwrap()
            .set_session_axes_for_test(session, snapshot);
    }

    #[test]
    fn actions_stay_hidden_for_non_embeddings_layout_or_blank_axes() {
        let runtime = test_runtime();
        insert_item(&runtime, 7, "/photos/frog.png", vec![1.0, 0.0, 0.0]);
        set_session_axes(
            &runtime,
            1,
            SessionAxisSnapshot {
                dimensions: 3,
                place: false,
                axes: [
                    Axis::Text {
                        negative: String::new(),
                        positive: "forest".into(),
                        exclude: String::new(),
                    },
                    Axis::Text {
                        negative: String::new(),
                        positive: String::new(),
                        exclude: String::new(),
                    },
                    Axis::Pc(0),
                ],
                view_item_ids: vec![7],
            },
        );

        let grid_state = state_for_runtime(
            &runtime,
            &ActionStateParams {
                item_key: ItemKey::parse("fs:7").unwrap(),
                ingest_id: None,
                session: Some(1),
                item_id: Some(7),
                active_layout_id: Some("core::grid".into()),
                control_values: ControlValues::new(),
            },
        );
        assert!(grid_state.actions.iter().all(|a| a.hidden));

        let emb_state = state_for_runtime(
            &runtime,
            &ActionStateParams {
                item_key: ItemKey::parse("fs:7").unwrap(),
                ingest_id: None,
                session: Some(1),
                item_id: Some(7),
                active_layout_id: Some("embeddings::embeddings".into()),
                control_values: ControlValues::new(),
            },
        );
        let visible: Vec<_> = emb_state.actions.iter().filter(|a| !a.hidden).collect();
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].id, "exclude_axis_x");
        assert_eq!(visible[0].label, "Exclude from X (\"forest\")");
        assert_eq!(visible[0].value.as_deref(), Some("false"));
    }

    #[test]
    fn execute_toggles_exclusion_and_example_poles_via_patch_layout_controls() {
        let runtime = test_runtime();
        insert_item(&runtime, 7, "/photos/frog.png", vec![1.0, 0.0, 0.0]);
        insert_item(&runtime, 8, "/photos/tree.png", vec![0.0, 1.0, 0.0]);
        set_session_axes(
            &runtime,
            1,
            SessionAxisSnapshot {
                dimensions: 2,
                place: false,
                axes: [
                    Axis::Text {
                        negative: String::new(),
                        positive: "forest".into(),
                        exclude: String::new(),
                    },
                    Axis::Exemplar {
                        negative: token(7, "frog.png"),
                        positive: String::new(),
                    },
                    Axis::Text {
                        negative: String::new(),
                        positive: "ignored_3d".into(),
                        exclude: String::new(),
                    },
                ],
                view_item_ids: vec![7, 8],
            },
        );

        let res = execute_for_runtime(
            &runtime,
            &ActionExecuteParams {
                action_id: "exclude_axis_x".into(),
                job_id: "j1".into(),
                item_keys: vec![ItemKey::parse("fs:7").unwrap()],
                ingest_ids: vec![],
                current_entries: vec![],
                download_directory: None,
                value: Some(ControlValue::Bool(true)),
                session_id: Some("s1".into()),
                session: Some(1),
                item_ids: vec![7],
                active_layout_id: Some("embeddings::embeddings".into()),
                control_values: ControlValues::new(),
                space_position: None,
            },
        )
        .unwrap();
        let expected_token = token(7, "frog.png");
        assert!(matches!(
            &res.effects[0],
            TypedEffect::PatchLayoutControls { layout_id, values }
                if layout_id == "embeddings"
                    && values.get("text_axis_x_exclude")
                        == Some(&ControlValue::Text(expected_token.clone()))
        ));

        // Adding frog.png to Y+ examples removes it from Y- examples simultaneously.
        let ex_res = execute_for_runtime(
            &runtime,
            &ActionExecuteParams {
                action_id: "example_axis_y_pos".into(),
                job_id: "j2".into(),
                item_keys: vec![ItemKey::parse("fs:7").unwrap()],
                ingest_ids: vec![],
                current_entries: vec![],
                download_directory: None,
                value: Some(ControlValue::Bool(true)),
                session_id: Some("s1".into()),
                session: Some(1),
                item_ids: vec![7],
                active_layout_id: Some("embeddings::embeddings".into()),
                control_values: ControlValues::new(),
                space_position: None,
            },
        )
        .unwrap();
        let TypedEffect::PatchLayoutControls { values, .. } = &ex_res.effects[0] else {
            panic!("expected PatchLayoutControls");
        };
        assert_eq!(
            values.get("text_axis_y_pos"),
            Some(&ControlValue::Text(expected_token))
        );
        assert_eq!(
            values.get("text_axis_y_neg"),
            Some(&ControlValue::Text(String::new()))
        );
    }

    #[test]
    fn rapid_exclusions_compose_from_host_controls_and_optimistic_snapshot() {
        let runtime = test_runtime();
        insert_item(&runtime, 7, "/photos/frog.png", vec![1.0, 0.0, 0.0]);
        insert_item(&runtime, 8, "/photos/tree.png", vec![0.0, 1.0, 0.0]);

        // 1) Host-forwarded control_values work even before any layout projection has
        //    recorded a SessionAxisSnapshot (or after a failed / offset!=0 projection).
        let host_controls = ControlValues::from([
            (
                "text_axis_x_source".to_owned(),
                ControlValue::Text("text".into()),
            ),
            (
                "text_axis_x_pos".to_owned(),
                ControlValue::Text("forest".into()),
            ),
            (
                "text_axis_x_exclude".to_owned(),
                ControlValue::Text(token(7, "frog.png")),
            ),
        ]);
        let state = state_for_runtime(
            &runtime,
            &ActionStateParams {
                item_key: ItemKey::parse("fs:7").unwrap(),
                ingest_id: None,
                session: Some(99),
                item_id: Some(7),
                active_layout_id: Some("embeddings::embeddings".into()),
                control_values: host_controls.clone(),
            },
        );
        let exclude_x = state
            .actions
            .iter()
            .find(|a| a.id == "exclude_axis_x")
            .unwrap();
        assert!(!exclude_x.hidden);
        assert_eq!(exclude_x.value.as_deref(), Some("true"));

        let res_second = execute_for_runtime(
            &runtime,
            &ActionExecuteParams {
                action_id: "exclude_axis_x".into(),
                job_id: "j-host".into(),
                item_keys: vec![ItemKey::parse("fs:8").unwrap()],
                ingest_ids: vec![],
                current_entries: vec![],
                download_directory: None,
                value: Some(ControlValue::Bool(true)),
                session_id: None,
                session: Some(99),
                item_ids: vec![8],
                active_layout_id: Some("embeddings::embeddings".into()),
                control_values: host_controls,
                space_position: None,
            },
        )
        .unwrap();
        let TypedEffect::PatchLayoutControls { values, .. } = &res_second.effects[0] else {
            panic!("expected PatchLayoutControls");
        };
        let both = format!("{}, {}", token(7, "frog.png"), token(8, "tree.png"));
        assert_eq!(
            values.get("text_axis_x_exclude"),
            Some(&ControlValue::Text(both.clone()))
        );

        // 2) Two back-to-back exclusions without host control_values still compose
        //    through the optimistic session snapshot before reprojection completes.
        let blank = || Axis::Text {
            negative: String::new(),
            positive: String::new(),
            exclude: String::new(),
        };
        set_session_axes(
            &runtime,
            1,
            SessionAxisSnapshot {
                dimensions: 2,
                place: false,
                axes: [
                    Axis::Text {
                        negative: String::new(),
                        positive: "forest".into(),
                        exclude: String::new(),
                    },
                    blank(),
                    blank(),
                ],
                view_item_ids: vec![7, 8],
            },
        );
        let run = |id: u64| {
            let r = execute_for_runtime(
                &runtime,
                &ActionExecuteParams {
                    action_id: "exclude_axis_x".into(),
                    job_id: "j".into(),
                    item_keys: vec![ItemKey::parse(format!("fs:{id}")).unwrap()],
                    ingest_ids: vec![],
                    current_entries: vec![],
                    download_directory: None,
                    value: Some(ControlValue::Bool(true)),
                    session_id: None,
                    session: Some(1),
                    item_ids: vec![id],
                    active_layout_id: Some("embeddings::embeddings".into()),
                    control_values: ControlValues::new(),
                    space_position: None,
                },
            )
            .unwrap();
            let TypedEffect::PatchLayoutControls { values, .. } = &r.effects[0] else {
                panic!("expected PatchLayoutControls");
            };
            values["text_axis_x_exclude"].clone()
        };
        let _first = run(7);
        let second = run(8);
        assert_eq!(second, ControlValue::Text(both));
    }
}
