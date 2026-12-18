//! Builds the Schema v2 panel and resolves the effective submit scope.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};
use spatial_api::{
    structural_revision, ControlPanel, ControlSection, ControlValue, ControlValues, ControlWidget,
    LocalActionKind, PluginStatus, WidgetAccent,
};
use spatial_plugin_protocol::panel_ast::{
    compose_plugin_sections, PluginSectionInput, PluginSectionStatus,
};
use spatial_plugin_protocol::{LayoutProjectResult, PanelAstError, PluginAlias, ScoreAxisPolicy};

use crate::core_builtin::{grid_section, GRID};

pub const LAYOUT: &str = "__layout";
pub const UNMAPPED: &str = "__unmapped";
pub const HIGHLIGHT: &str = "__score_highlight";
pub const PLACE: &str = "__score_place";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection {
    pub submit_seq: u64,
    pub section: String,
    pub message: String,
    pub clear_drafts: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub typed: ControlPanel,
    raw_sections: Vec<Value>,
}

impl Panel {
    pub fn wire(&self) -> Value {
        let mut panel = serde_json::to_value(&self.typed).expect("serializable panel");
        panel["widgets"][0]["sections"] = Value::Array(self.raw_sections.clone());
        panel
    }

    /// The section holding the control `activated`, and the ids of the values
    /// its submit applies. A swap applies exactly the two it exchanges.
    pub fn submit_scope(&self, activated: &str) -> Option<(&str, BTreeSet<String>)> {
        let [ControlWidget::Sections { sections, .. }] = &self.typed.widgets[..] else {
            return None;
        };
        for section in sections {
            let section_panel = ControlPanel {
                widgets: vec![ControlWidget::Sections {
                    id: String::new(),
                    sections: vec![section.clone()],
                }],
                ..Default::default()
            };
            if let Some(widget) = section_panel.find(activated) {
                if let ControlWidget::LocalAction {
                    action: LocalActionKind::SwapValues { first, second },
                    ..
                } = widget
                {
                    let values = BTreeSet::from([first.clone(), second.clone()]);
                    return Some((&section.id, values));
                }
                let values = section_panel
                    .walk_with_scope()
                    .into_iter()
                    .filter_map(|entry| {
                        let id = entry.widget.id();
                        (id == activated || entry.submit_action == Some(activated))
                            .then(|| entry.widget.value().map(|_| id.to_owned()))
                            .flatten()
                    })
                    .collect();
                return Some((&section.id, values));
            }
        }
        None
    }
}

pub struct PanelInput<'a> {
    pub layouts: &'a BTreeMap<String, String>,
    pub active_layout: &'a str,
    pub frame: &'a LayoutProjectResult,
    pub score_policy: ScoreAxisPolicy,
    pub scores: &'a BTreeSet<String>,
    pub values: &'a ControlValues,
    pub plugins: Vec<PluginSectionInput>,
    pub rejection: Option<&'a Rejection>,
}

pub fn text_value<'a>(values: &'a ControlValues, id: &str, default: &'a str) -> &'a str {
    match values.get(id) {
        Some(ControlValue::Text(value)) => value,
        _ => default,
    }
}

pub fn filter_id(channel: &str) -> String {
    format!("__filter:{channel}")
}

pub fn filter_value_id(channel: &str) -> String {
    format!("__filter_value:{channel}")
}

fn option(value: &str, label: &str) -> Value {
    json!({"value": value, "label": label})
}

fn option_with_detail(value: &str, label: &str, detail: impl Into<String>) -> Value {
    json!({"value": value, "label": label, "detail": detail.into()})
}

fn humanize_identifier(raw: &str) -> String {
    let words: Vec<_> = raw
        .split(['_', '-', '.'])
        .filter(|part| !part.is_empty())
        .collect();
    if words.is_empty() {
        return raw.to_owned();
    }
    let joined = words.join(" ");
    let mut chars = joined.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => joined,
    }
}

fn parse_score_channel(channel: &str) -> Option<(&str, &str)> {
    let rest = channel.strip_prefix("score:")?;
    rest.split_once(':')
}

/// User-facing label for a score channel (`score:<alias>:<name>`), disambiguated
/// with the plugin alias only when multiple channels share the same name.
pub fn score_label(channel: &str, all_scores: &BTreeSet<String>) -> String {
    let Some((alias, name)) = parse_score_channel(channel) else {
        return channel.to_owned();
    };
    let nice_name = humanize_identifier(name);
    let duplicate = all_scores
        .iter()
        .filter_map(|other| parse_score_channel(other))
        .filter(|(_, other_name)| humanize_identifier(other_name) == nice_name)
        .count()
        > 1;
    if duplicate {
        format!("{} · {nice_name}", humanize_identifier(alias))
    } else {
        nice_name
    }
}

fn score_source_label(channel: &str) -> Option<String> {
    parse_score_channel(channel).map(|(alias, _)| humanize_identifier(alias))
}

fn select(id: &str, label: &str, value: &str, options: Vec<Value>, persist: &str) -> Value {
    json!({"kind": "select", "id": id, "label": label, "value": value, "options": options,
          "submits": true, "persist": persist})
}

pub fn compose(mut input: PanelInput<'_>) -> Result<Panel, PanelAstError> {
    let host = json!({
        "id": "__view", "label": "View", "children": [
            select(LAYOUT, "Layout", input.active_layout, input.layouts.iter().map(|(id, label)| option(id, label)).collect(), "view"),
            select(
                UNMAPPED,
                "Unmapped items",
                text_value(input.values, UNMAPPED, "dock"),
                vec![
                    option_with_detail(
                        "dock",
                        "Dock",
                        "Collect items without a layout position into compact dock blocks below the scene.",
                    ),
                    option_with_detail(
                        "hide",
                        "Hide",
                        "Hide items that have no position in the active layout.",
                    ),
                ],
                "view",
            )
        ]
    });
    let mut host_sections = vec![host];
    if input.active_layout == GRID {
        host_sections.push(grid_section(input.values));
    }
    if !input.scores.is_empty() {
        let channel_labels: Vec<(&String, String, Option<String>)> = input
            .scores
            .iter()
            .map(|channel| {
                (
                    channel,
                    score_label(channel, input.scores),
                    score_source_label(channel),
                )
            })
            .collect();
        let describe_channel = |label: &str, source: Option<&str>| match source {
            Some(source) => format!("{label} ({source})"),
            None => label.to_owned(),
        };
        let highlight_options: Vec<_> = std::iter::once(option_with_detail(
            "",
            "None",
            "Show all items without score-based color emphasis.",
        ))
        .chain(channel_labels.iter().map(|(channel, label, source)| {
            let subject = describe_channel(label, source.as_deref());
            option_with_detail(
                channel,
                label,
                format!(
                    "Color and emphasize items by {subject}. Higher scores stand out and load with higher priority."
                ),
            )
        }))
        .collect();
        let place_options: Vec<_> = std::iter::once(option_with_detail(
            "",
            "None",
            "Keep the layout's default positions without mapping a score onto an axis.",
        ))
        .chain(channel_labels.iter().map(|(channel, label, source)| {
            let subject = describe_channel(label, source.as_deref());
            let detail = match input.score_policy {
                ScoreAxisPolicy::ZOverride => {
                    format!("Move items along the Z axis by {subject} so higher-scoring items sit forward.")
                }
                ScoreAxisPolicy::Axis => {
                    format!("Expose {subject} as an axis in the active layout.")
                }
                ScoreAxisPolicy::Unsupported => {
                    "This layout does not support placing items by score.".to_owned()
                }
            };
            option_with_detail(channel, label, detail)
        }))
        .collect();
        let mut place = select(
            PLACE,
            "Place",
            text_value(input.values, PLACE, ""),
            place_options,
            "view",
        );
        if input.score_policy == ScoreAxisPolicy::Unsupported {
            place["disabled"] = json!(true);
            place["detail"] = json!("This layout does not support score placement");
        }
        let mut controls = vec![
            select(
                HIGHLIGHT,
                "Highlight",
                text_value(input.values, HIGHLIGHT, ""),
                highlight_options,
                "none",
            ),
            place,
        ];
        let single_score = channel_labels.len() == 1;
        for (channel, label, source) in &channel_labels {
            let id = filter_id(channel);
            let setting = text_value(input.values, &id, "");
            let row_label = if single_score {
                "Filter"
            } else {
                label.as_str()
            };
            let subject = describe_channel(label, source.as_deref());
            controls.push(select(
                &id,
                row_label,
                setting,
                vec![
                    option_with_detail(
                        "",
                        "No filter",
                        format!("Keep all items regardless of their {subject} score."),
                    ),
                    option_with_detail(
                        "threshold",
                        "Minimum score",
                        format!("Keep only items whose {subject} score meets or exceeds a minimum threshold."),
                    ),
                    option_with_detail(
                        "top",
                        "Top items",
                        format!("Keep only the highest-scoring items ranked by {subject}."),
                    ),
                ],
                "view",
            ));
            if !setting.is_empty() {
                let (label, min, max, step, default) = if setting == "top" {
                    ("Top items", 1.0, 100_000.0, 1.0, 100.0)
                } else {
                    ("Minimum score", -100.0, 100.0, 0.01, 0.0)
                };
                let id = filter_value_id(channel);
                controls.push(json!({
                    "kind": "slider", "id": id, "label": label, "minimum": min, "maximum": max,
                    "step": step, "value": crate::core_builtin::number(input.values, &id, default).clamp(min, max),
                    "submits": true, "persist": "view"
                }));
            }
        }
        host_sections.push(json!({"id": "__scores", "label": "Scores", "children": controls}));
    }
    for plugin in &mut input.plugins {
        plugin.submit_rejection = input
            .rejection
            .filter(|reason| reason.section.starts_with(&format!("{}::", plugin.alias)))
            .map(|reason| (reason.section.clone(), reason.message.clone()));
    }
    if let Some(reason) = input.rejection {
        if let Some(section) = host_sections
            .iter_mut()
            .find(|section| section["id"] == reason.section)
        {
            section["error"] = json!(reason.message);
        }
    }
    let host_typed = serde_json::from_value::<Vec<ControlSection>>(json!(host_sections))
        .map_err(|error| PanelAstError::Deserialize(error.to_string()))?;
    let mut composed = compose_plugin_sections(
        "Catalog".into(),
        input.frame.summary.clone(),
        input.frame.layout_hint,
        input.frame.stats.clone(),
        vec![ControlWidget::Sections {
            id: "__host_panel".into(),
            sections: host_typed,
        }],
        input.plugins,
        None,
        input
            .rejection
            .is_some_and(|rejection| rejection.clear_drafts),
    )?;
    host_sections.append(&mut composed.raw_sections_json);
    let sections = serde_json::from_value(Value::Array(host_sections.clone()))
        .map_err(|error| PanelAstError::Deserialize(error.to_string()))?;
    composed.panel.widgets = vec![ControlWidget::Sections {
        id: "__host_panel".into(),
        sections,
    }];
    composed.panel.revision = structural_revision(&composed.panel.widgets);
    // Unknown widget kinds survive in the wire AST and also participate in the structure key.
    use sha2::{Digest, Sha256};
    let structure = serde_json::to_vec(&structure(&host_sections)).expect("serializable structure");
    let digest = Sha256::digest(structure);
    composed.panel.revision ^= u64::from_le_bytes(digest[..8].try_into().expect("eight bytes"));
    Ok(Panel {
        typed: composed.panel,
        raw_sections: host_sections,
    })
}

fn structure(widgets: &[Value]) -> Vec<Value> {
    widgets
        .iter()
        .map(|widget| {
            json!([
                widget["kind"],
                widget["id"],
                widget["children"]
                    .as_array()
                    .map(|children| structure(children)),
                widget
                    .get("header_widget")
                    .map(|header| structure(std::slice::from_ref(header))),
            ])
        })
        .collect()
}

pub fn status(
    alias: &PluginAlias,
    state: PluginStatus,
    not_responding: bool,
    message: Option<&str>,
) -> Option<PluginSectionStatus> {
    let (badge, accent) = match state {
        _ if not_responding => ("Not responding", WidgetAccent::Red),
        PluginStatus::Starting | PluginStatus::Building => ("Starting", WidgetAccent::Hardware),
        PluginStatus::Crashed | PluginStatus::Error => ("Error", WidgetAccent::Red),
        _ => return None,
    };
    Some(PluginSectionStatus {
        badge: badge.into(),
        accent,
        info_label: "Plugin status".into(),
        info_value: message.map_or_else(
            || format!("{alias} is {}", badge.to_ascii_lowercase()),
            str::to_owned,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_running_plugin_that_is_not_responding_shows_a_badge() {
        let alias = PluginAlias::new("fixture").unwrap();
        assert_eq!(status(&alias, PluginStatus::Running, false, None), None);
        let message = "Not responding: missed 3 health checks in a row, last at 14:03:12 UTC";
        let shown = status(&alias, PluginStatus::Running, true, Some(message)).unwrap();
        assert_eq!(shown.badge, "Not responding");
        assert_eq!(shown.accent, WidgetAccent::Red);
        assert_eq!(shown.info_value, message);
    }
}
