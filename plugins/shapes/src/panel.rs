use spatial_sdk::api::{
    ButtonVariant, ControlOption, ControlPersist, ControlSection, ControlValue, ControlValues,
    ControlWidget, MeterDisplayStyle, WidgetAccent,
};

use crate::geometry::{seed_from_text, Fill, Shape};

const MIN_RADIUS: f64 = 1.0;
const MAX_RADIUS: f64 = 40.0;
const DEFAULT_RADIUS: f64 = 5.0;

pub(crate) const RANDOMIZE: &str = "randomize";

pub(crate) struct Controls {
    pub shape: Shape,
    pub fill: Fill,
    pub radius: f64,
    pub jitter: bool,
    pub debug_scores: bool,
    pub seed: String,
}

impl Controls {
    pub fn read(values: &ControlValues, from_urls: bool) -> (Self, Option<String>) {
        let mut error = None;
        let default_shape = if from_urls {
            Shape::Folders
        } else {
            Shape::Sphere
        };
        let shape = values.get("shape").map_or(default_shape, |value| {
            let text = value.as_text();
            Shape::from_id(&text).unwrap_or_else(|| {
                error = Some(format!("Unknown shape '{text}'."));
                default_shape
            })
        });
        let fill = values.get("fill").map_or(Fill::Surface, |value| {
            let text = value.as_text();
            Fill::from_id(&text).unwrap_or_else(|| {
                error.get_or_insert_with(|| format!("Unknown fill '{text}'."));
                Fill::Surface
            })
        });
        let radius = values.get("radius").map_or(DEFAULT_RADIUS, |value| {
            value
                .as_number()
                .filter(|number| number.is_finite())
                .map_or_else(
                    || {
                        error.get_or_insert_with(|| "Radius must be a number.".into());
                        DEFAULT_RADIUS
                    },
                    |number| number.clamp(MIN_RADIUS, MAX_RADIUS),
                )
        });
        let mut toggle = |id: &str, label: &str| {
            values.get(id).is_some_and(|value| match value {
                ControlValue::Bool(_) => value.as_bool(),
                ControlValue::Number(number) if number.is_finite() => value.as_bool(),
                ControlValue::Text(text) => match text.as_str() {
                    "true" | "1" | "yes" | "on" => true,
                    "false" | "0" | "no" | "off" => false,
                    _ => {
                        error.get_or_insert_with(|| format!("{label} must be on or off."));
                        false
                    }
                },
                _ => {
                    error.get_or_insert_with(|| format!("{label} must be on or off."));
                    false
                }
            })
        };
        let jitter = toggle("jitter", "Jitter");
        let debug_scores = toggle("debug_scores", "Debug scores");

        (
            Self {
                shape,
                fill,
                radius,
                jitter,
                debug_scores,
                seed: values
                    .get("seed")
                    .map_or_else(|| "1".into(), ControlValue::as_text),
            },
            error,
        )
    }

    pub fn seed_value(&self) -> u64 {
        seed_from_text(&self.seed)
    }

    pub fn description(&self) -> String {
        if self.shape.has_fill() {
            format!("{} ({})", self.shape.label(), self.fill.id())
        } else {
            self.shape.label().into()
        }
    }

    pub fn section(&self, total: usize) -> ControlSection {
        let children = vec![
            ControlWidget::Select {
                id: "shape".into(),
                label: "Shape".into(),
                detail: Some(self.shape.detail().into()),
                value: self.shape.id().into(),
                options: Shape::ALL
                    .into_iter()
                    .map(|shape| ControlOption {
                        value: shape.id().into(),
                        label: shape.label().into(),
                        detail: Some(shape.detail().into()),
                    })
                    .collect(),
                disabled: false,
                submits: true,
                searchable: false,
                compact: true,
                placeholder: None,
                submit_action: None,
                persist: ControlPersist::View,
            },
            ControlWidget::Segmented {
                id: "fill".into(),
                label: "Fill".into(),
                detail: self.shape.fill_detail(self.fill).map(str::to_owned),
                value: self.fill.id().into(),
                options: Fill::ALL
                    .into_iter()
                    .map(|fill| ControlOption {
                        value: fill.id().into(),
                        label: fill.label().into(),
                        detail: self.shape.fill_detail(fill).map(str::to_owned),
                    })
                    .collect(),
                disabled: !self.shape.has_fill(),
                submits: true,
                accent: WidgetAccent::Hardware,
                submit_action: None,
                persist: ControlPersist::View,
            },
            ControlWidget::Slider {
                id: "radius".into(),
                label: "Radius".into(),
                detail: None,
                value: self.radius,
                minimum: MIN_RADIUS,
                maximum: MAX_RADIUS,
                step: 0.5,
                disabled: self.shape == Shape::Folders,
                submits: true,
                unit: Some("u".into()),
                editable: true,
                submit_action: None,
                meter_style: Some(MeterDisplayStyle::Matrix),
                persist: ControlPersist::View,
            },
            toggle(
                "jitter",
                "Jitter lattice",
                self.jitter,
                self.shape == Shape::Folders,
                ControlPersist::View,
            ),
            toggle(
                "debug_scores",
                "Debug scores",
                self.debug_scores,
                false,
                ControlPersist::None,
            ),
            ControlWidget::Row {
                id: "seed_row".into(),
                weights: vec![1.0, 0.0],
                children: vec![
                    ControlWidget::Text {
                        id: "seed".into(),
                        label: "Seed".into(),
                        detail: None,
                        value: self.seed.clone(),
                        disabled: false,
                        submits: false,
                        placeholder: Some("Seed".into()),
                        prefix: Some("#".into()),
                        clearable: false,
                        submit_on_enter: true,
                        commit_mode: Default::default(),
                        submit_action: Some(RANDOMIZE.into()),
                        persist: ControlPersist::View,
                    },
                    ControlWidget::Button {
                        id: RANDOMIZE.into(),
                        label: "Randomize".into(),
                        detail: None,
                        disabled: total == 0,
                        submits: true,
                        variant: ButtonVariant::Primary,
                        icon: Some("refresh".into()),
                        compact: true,
                    },
                ],
            },
        ];
        ControlSection {
            id: "shape_controls".into(),
            label: "Shapes".into(),
            badge: None,
            error: None,
            accent: WidgetAccent::Hardware,
            submit_action: None,
            children,
        }
    }
}

fn toggle(
    id: &str,
    label: &str,
    value: bool,
    disabled: bool,
    persist: ControlPersist,
) -> ControlWidget {
    ControlWidget::Toggle {
        id: id.into(),
        label: label.into(),
        detail: None,
        value,
        disabled,
        submits: true,
        submit_action: None,
        persist,
    }
}
