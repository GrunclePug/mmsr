use spatial_sdk::api::{
    ButtonVariant, ControlOption, ControlPersist, ControlSection, ControlValue, ControlValues,
    ControlWidget, LocalActionKind, WidgetAccent,
};

use crate::facets::{Facets, NONE};

pub(crate) const AXIS_IDS: [&str; 3] = ["x_axis", "y_axis", "z_axis"];
pub(crate) const AXIS_ALIASES: [&str; 3] = ["x", "y", "z"];
pub(crate) const AXIS_LABELS: [&str; 3] = ["X", "Y", "Z"];
const APPLY: &str = "apply";
const MAX_BUCKETS: f64 = 32.0;
const MAX_SPACING: f64 = 8.0;

#[derive(Clone, Copy)]
pub(crate) enum Packing {
    Compact,
    Flat,
}

impl Packing {
    pub fn id(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Flat => "flat",
        }
    }
}

pub(crate) struct Controls {
    pub axes: [String; 3],
    pub packing: Packing,
    pub spacing: f32,
    pub bucket_count: usize,
    pub unmapped_missing: bool,
}

impl Controls {
    pub fn read(values: &ControlValues, facets: &Facets<'_>) -> (Self, Option<String>) {
        let mut error = None;
        let specified = std::array::from_fn::<_, 3, _>(|index| {
            let id = AXIS_IDS[index];
            values
                .get(id)
                .map(|value| (value, false))
                .or_else(|| values.get(AXIS_ALIASES[index]).map(|value| (value, true)))
        });
        let mut axes = std::array::from_fn(|index| {
            let id = AXIS_IDS[index];
            let (key, legacy) = specified[index].map_or((NONE.into(), false), |(value, legacy)| {
                (value.as_text(), legacy)
            });
            let key = key.trim();
            let key = if key.is_empty() || key.eq_ignore_ascii_case(NONE) || (legacy && key == "-1")
            {
                NONE
            } else if legacy {
                key.parse::<usize>()
                    .ok()
                    .and_then(|index| facets.key_at(index))
                    .unwrap_or(key)
            } else {
                key
            };
            let key = facets.resolve_key(key).to_owned();
            if facets.has_key(&key) || is_facet_key(&key) {
                key
            } else {
                error.get_or_insert_with(|| format!("Choose a facet key for {id}."));
                NONE.into()
            }
        });
        let packing = match values
            .get("packing")
            .map(|value| value.as_text())
            .as_deref()
        {
            None | Some("compact") => Packing::Compact,
            Some("flat") => Packing::Flat,
            Some(_) => {
                error.get_or_insert_with(|| "Unknown packing style.".into());
                Packing::Compact
            }
        };
        let mut number = |id: &str, default: f64, max: f64, integer: bool| {
            values.get(id).map_or(default, |value| {
                if let Some(value) = value.as_number().filter(|value| {
                    (1.0..=max).contains(value) && (!integer || value.fract() == 0.0)
                }) {
                    value
                } else {
                    error.get_or_insert_with(|| format!("Invalid value for {id}."));
                    default
                }
            })
        };
        let spacing = number("spacing", 1.0, MAX_SPACING, false) as f32;
        let bucket_count = number("bucket_count", 5.0, MAX_BUCKETS, true) as usize;
        let unmapped_missing = values
            .get("unmapped_missing")
            .is_some_and(|value| match value {
                ControlValue::Bool(value) => *value,
                ControlValue::Text(text)
                    if matches!(
                        text.as_str(),
                        "true" | "false" | "1" | "0" | "yes" | "no" | "on" | "off"
                    ) =>
                {
                    value.as_bool()
                }
                _ => {
                    error.get_or_insert_with(|| "Missing-value docking must be on or off.".into());
                    false
                }
            });
        if specified.iter().any(Option::is_none) {
            for (index, default) in facets.default_axes(bucket_count).into_iter().enumerate() {
                if specified[index].is_none() && !axes.iter().any(|axis| axis == default) {
                    axes[index] = default.to_owned();
                }
            }
        }
        (
            Self {
                axes,
                packing,
                spacing,
                bucket_count,
                unmapped_missing,
            },
            error,
        )
    }

    pub fn accepts_activation(activated: &str) -> bool {
        AXIS_IDS.contains(&activated)
            || AXIS_ALIASES.contains(&activated)
            || matches!(
                activated,
                APPLY | "packing" | "spacing" | "bucket_count" | "unmapped_missing"
            )
    }

    pub fn section(
        &self,
        options: Vec<ControlOption>,
        place_score: Option<String>,
    ) -> ControlSection {
        let mut children: Vec<_> = (0..3)
            .map(|axis| ControlWidget::Select {
                id: AXIS_IDS[axis].into(),
                label: format!("{} axis", AXIS_LABELS[axis]),
                detail: place_score
                    .as_deref()
                    .filter(|_| axis == 2)
                    .map(|key| format!("Score placement uses {key}")),
                value: self.axes[axis].clone(),
                options: options.clone(),
                disabled: false,
                submits: false,
                searchable: true,
                compact: false,
                placeholder: None,
                submit_action: None,
                persist: ControlPersist::View,
            })
            .collect();
        children.push(ControlWidget::Row {
            id: "swap_axes".into(),
            weights: vec![],
            children: vec![
                swap("swap_xy", "Swap X/Y", 0, 1),
                swap("swap_yz", "Swap Y/Z", 1, 2),
                swap("swap_xz", "Swap X/Z", 0, 2),
            ],
        });
        children.push(ControlWidget::Segmented {
            id: "packing".into(),
            label: "Packing".into(),
            detail: None,
            value: self.packing.id().into(),
            options: [(Packing::Compact, "Cuboid"), (Packing::Flat, "Flat")]
                .into_iter()
                .map(|(packing, label)| ControlOption {
                    value: packing.id().into(),
                    label: label.into(),
                    detail: None,
                })
                .collect(),
            disabled: false,
            submits: false,
            accent: WidgetAccent::None,
            submit_action: None,
            persist: ControlPersist::View,
        });
        children.extend([
            slider(
                "spacing",
                "Item spacing",
                f64::from(self.spacing),
                MAX_SPACING,
                0.25,
            ),
            slider(
                "bucket_count",
                "Numeric buckets",
                self.bucket_count as f64,
                MAX_BUCKETS,
                1.0,
            ),
            ControlWidget::Toggle {
                id: "unmapped_missing".into(),
                label: "Dock items with missing values".into(),
                detail: None,
                value: self.unmapped_missing,
                disabled: false,
                submits: false,
                submit_action: None,
                persist: ControlPersist::View,
            },
            ControlWidget::Button {
                id: APPLY.into(),
                label: "Apply".into(),
                detail: None,
                disabled: false,
                submits: true,
                variant: ButtonVariant::Primary,
                icon: None,
                compact: true,
            },
        ]);
        ControlSection {
            id: "dimension_controls".into(),
            label: "Dimensions".into(),
            badge: None,
            error: None,
            accent: WidgetAccent::None,
            submit_action: Some(APPLY.into()),
            children,
        }
    }
}

fn is_facet_key(key: &str) -> bool {
    if let Some(channel) = key.strip_prefix("score:") {
        return channel
            .split_once(':')
            .is_some_and(|(alias, name)| !alias.is_empty() && !name.is_empty());
    }
    key.split_once('.').is_some_and(|(alias, name)| {
        alias.starts_with(|c: char| c.is_ascii_alphabetic()) && !name.is_empty()
    })
}

fn swap(id: &str, label: &str, first: usize, second: usize) -> ControlWidget {
    ControlWidget::LocalAction {
        id: id.into(),
        label: label.into(),
        icon: None,
        action: LocalActionKind::SwapValues {
            first: AXIS_IDS[first].into(),
            second: AXIS_IDS[second].into(),
        },
        disabled: false,
    }
}

fn slider(id: &str, label: &str, value: f64, maximum: f64, step: f64) -> ControlWidget {
    ControlWidget::Slider {
        id: id.into(),
        label: label.into(),
        detail: None,
        value,
        minimum: 1.0,
        maximum,
        step,
        disabled: false,
        submits: false,
        unit: None,
        editable: true,
        submit_action: None,
        meter_style: None,
        persist: ControlPersist::View,
    }
}
