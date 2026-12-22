//! The control-panel schema: how a server describes the controls and stats
//! the viewer renders in its panel.
//!
//! The viewer knows nothing about what a control *means*. A server sends a
//! tree of widgets and a list of stat lines; the viewer draws them, collects
//! values, and sends values back on each request. That is the whole contract,
//! and it is what lets an API with no concept of "dimensions" drive the same
//! viewer as one built entirely around them.
//!
//! Schema v2 extends the v1 widget set with adaptive layout containers
//! (`sections`, `row`, `grid`), specialized generic controls (`segmented`,
//! `meter`, `local_action`, `divider`), scoped draft actions (`submit_action`),
//! and optional server-provided [`ThemeSpec`] overrides. New fields are
//! optional with serde defaults: v1 peers ignore them, and servers emit v1
//! flat widgets unless the viewer advertises `panel_layout_v2`.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::theme::{
    deserialize_lenient_meter_style, deserialize_lenient_theme, MeterDisplayStyle, ThemeSpec,
};

/// A control's current value. Untagged, so the wire form is the bare JSON
/// value (`"sphere"`, `12.5`, `true`) rather than a wrapper object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ControlValue {
    Bool(bool),
    Number(f64),
    Text(String),
}

impl ControlValue {
    /// Text form, used for select values and for display.
    pub fn as_text(&self) -> String {
        match self {
            Self::Bool(value) => value.to_string(),
            Self::Number(value) => format_number(*value),
            Self::Text(value) => value.clone(),
        }
    }

    pub fn as_number(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            Self::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
            Self::Text(value) => value.parse().ok(),
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(value) => *value,
            Self::Number(value) => *value != 0.0,
            Self::Text(value) => matches!(value.as_str(), "true" | "1" | "yes" | "on"),
        }
    }
}

/// Trailing zeros are dropped so a slider at 12.0 reads "12", not "12.0000".
fn format_number(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{value:.0}")
    } else {
        let text = format!("{value:.4}");
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Values keyed by control id. Ordered so a request body serializes
/// identically for identical state, which keeps tests and logs readable.
pub type ControlValues = BTreeMap<String, ControlValue>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlOption {
    pub value: String,
    pub label: String,
    /// Secondary text shown after the label (e.g. "8 coords").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// One line of read-only status the panel renders above its controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatLine {
    pub label: String,
    pub value: String,
}

/// Persistence scope for a control's accepted value.
///
/// `Auto` lets the host apply its default rule: layout controls that move
/// items default to `View`, everything else defaults to `None`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlPersist {
    #[default]
    Auto,
    View,
    Session,
    None,
    #[serde(other)]
    Unknown,
}

impl ControlPersist {
    fn is_default(&self) -> bool {
        *self == Self::Auto
    }

    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::View => "view",
            Self::Session => "session",
            Self::None => "none",
            Self::Unknown => "unknown",
        }
    }
}

/// Shell layout density hint for a [`ControlPanel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanelLayoutHint {
    Compact,
    #[default]
    Standard,
    Wide,
    #[serde(other)]
    Unknown,
}

impl PanelLayoutHint {
    fn is_default(&self) -> bool {
        *self == Self::Standard
    }
}

/// Visual framing style for a [`ControlWidget::Group`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupStyle {
    #[default]
    Default,
    Card,
    Inline,
    #[serde(other)]
    Unknown,
}

impl GroupStyle {
    fn is_default(&self) -> bool {
        *self == Self::Default
    }

    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Card => "card",
            Self::Inline => "inline",
            Self::Unknown => "unknown",
        }
    }
}

/// Semantic accent hint for groups, segmented controls, and indicators.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WidgetAccent {
    #[default]
    None,
    Hardware,
    Search,
    Meter,
    Red,
    Green,
    Blue,
    #[serde(other)]
    Unknown,
}

impl WidgetAccent {
    fn is_default(&self) -> bool {
        *self == Self::None
    }

    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Hardware => "hardware",
            Self::Search => "search",
            Self::Meter => "meter",
            Self::Red => "red",
            Self::Green => "green",
            Self::Blue => "blue",
            Self::Unknown => "unknown",
        }
    }
}

/// Visual emphasis for a [`ControlWidget::Button`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ButtonVariant {
    #[default]
    Secondary,
    Primary,
    Ghost,
    Danger,
    #[serde(other)]
    Unknown,
}

impl ButtonVariant {
    fn is_default(&self) -> bool {
        *self == Self::Secondary
    }

    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Secondary => "secondary",
            Self::Primary => "primary",
            Self::Ghost => "ghost",
            Self::Danger => "danger",
            Self::Unknown => "unknown",
        }
    }
}

/// Column count for a [`ControlWidget::Grid`] (2 or 3).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum GridColumns {
    #[default]
    Two = 2,
    Three = 3,
}

impl GridColumns {
    pub const fn count(self) -> u8 {
        self as u8
    }
}

impl Serialize for GridColumns {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.count())
    }
}

impl<'de> Deserialize<'de> for GridColumns {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match u8::deserialize(deserializer)? {
            2 => Ok(Self::Two),
            3 => Ok(Self::Three),
            other => Err(serde::de::Error::custom(format!(
                "invalid grid columns {other}: expected 2 or 3"
            ))),
        }
    }
}

/// Tone slot for one segment inside a [`ControlWidget::Meter`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeterTone {
    #[default]
    Primary,
    Secondary,
    Tertiary,
    Cyan,
    Emerald,
    Slate,
    Hardware,
    Search,
    #[serde(other)]
    Unknown,
}

/// One labeled slice in a [`ControlWidget::Meter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeterSegment {
    pub label: String,
    pub fraction: f32,
    #[serde(default)]
    pub tone: MeterTone,
}

impl MeterSegment {
    /// Returns a finite fraction clamped to `0.0..=1.0`.
    pub fn clamped_fraction(&self) -> f32 {
        if self.fraction.is_finite() {
            self.fraction.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// When edits to a [`ControlWidget::Text`] are committed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextCommitMode {
    /// Legacy default: commit on Enter or explicit submit button.
    #[default]
    Enter,
    /// Commit on Enter or when the field loses focus.
    Blur,
    /// Commit on Enter, when the field loses focus, or after a brief typing pause.
    BlurOrIdle,
    /// Commit on every keypress (as well as Enter and focus loss).
    Keypress,
    #[serde(other)]
    Unknown,
}

impl TextCommitMode {
    fn is_default(&self) -> bool {
        *self == Self::Enter
    }

    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Enter => "enter",
            Self::Blur => "blur",
            Self::BlurOrIdle => "blur_or_idle",
            Self::Keypress => "keypress",
            Self::Unknown => "unknown",
        }
    }
}

/// Client-side draft action executed without a server round-trip.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LocalActionKind {
    /// Atomically exchange the current draft values of two controls in the
    /// same `submit_action` scope.
    SwapValues { first: String, second: String },
    /// Offer to install a component the server found missing, by the id the
    /// viewer knows it under, such as `media-index`. The id is all the viewer
    /// takes from the server: what an install runs is the viewer's own.
    MissingComponent { component: String },
    #[serde(other)]
    Unknown,
}

/// One independent workflow section inside [`ControlWidget::Sections`].
///
/// The viewer presents sections adaptively (side-by-side bays on widescreen,
/// stacked trays or tabs on square/compact viewports) without domain logic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlSection {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub badge: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "WidgetAccent::is_default",
        deserialize_with = "deserialize_null_default"
    )]
    pub accent: WidgetAccent,
    /// Inherited by non-submitting descendant controls unless overridden.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submit_action: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub children: Vec<ControlWidget>,
}

/// One control or layout container.
///
/// `submits` is how a server declares its apply model: interacting with a
/// submitting widget sends the request immediately, while a non-submitting
/// one updates the viewer's scoped draft until its `submit_action` (or any
/// submitting button for unscoped v1 controls) submits.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlWidget {
    Sections {
        id: String,
        #[serde(default)]
        sections: Vec<ControlSection>,
    },
    Group {
        id: String,
        label: String,
        #[serde(default)]
        detail: Option<String>,
        /// Whether the viewer offers a collapse toggle. Collapsed state is
        /// the viewer's own; it never travels back to the server.
        #[serde(default)]
        collapsible: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        default_collapsed: bool,
        #[serde(default, skip_serializing_if = "GroupStyle::is_default")]
        style: GroupStyle,
        #[serde(default, skip_serializing_if = "WidgetAccent::is_default")]
        accent: WidgetAccent,
        /// Optional inline control rendered on the right side of the group header.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        header_widget: Option<Box<ControlWidget>>,
        /// Inherited by non-submitting descendant controls unless overridden.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        submit_action: Option<String>,
        #[serde(default)]
        children: Vec<ControlWidget>,
    },
    Row {
        id: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        weights: Vec<f32>,
        #[serde(default)]
        children: Vec<ControlWidget>,
    },
    Grid {
        id: String,
        #[serde(default)]
        columns: GridColumns,
        #[serde(default)]
        children: Vec<ControlWidget>,
    },
    Select {
        id: String,
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: String,
        #[serde(default)]
        options: Vec<ControlOption>,
        #[serde(default)]
        disabled: bool,
        #[serde(default = "submits_by_default")]
        submits: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        searchable: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        compact: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        placeholder: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        submit_action: Option<String>,
        #[serde(default, skip_serializing_if = "ControlPersist::is_default")]
        persist: ControlPersist,
    },
    Segmented {
        id: String,
        #[serde(default)]
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        value: String,
        #[serde(default)]
        options: Vec<ControlOption>,
        #[serde(default, skip_serializing_if = "is_false")]
        disabled: bool,
        #[serde(default = "submits_by_default")]
        submits: bool,
        #[serde(default, skip_serializing_if = "WidgetAccent::is_default")]
        accent: WidgetAccent,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        submit_action: Option<String>,
        #[serde(default, skip_serializing_if = "ControlPersist::is_default")]
        persist: ControlPersist,
    },
    Button {
        id: String,
        label: String,
        #[serde(default)]
        detail: Option<String>,
        #[serde(default)]
        disabled: bool,
        #[serde(default = "submits_by_default")]
        submits: bool,
        #[serde(default, skip_serializing_if = "ButtonVariant::is_default")]
        variant: ButtonVariant,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        icon: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        compact: bool,
    },
    Slider {
        id: String,
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: f64,
        minimum: f64,
        maximum: f64,
        /// Granularity a drag snaps to; `0` means continuous.
        #[serde(default)]
        step: f64,
        #[serde(default)]
        disabled: bool,
        #[serde(default = "submits_by_default")]
        submits: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        editable: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        submit_action: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        meter_style: Option<MeterDisplayStyle>,
        #[serde(default, skip_serializing_if = "ControlPersist::is_default")]
        persist: ControlPersist,
    },
    Text {
        id: String,
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: String,
        #[serde(default)]
        disabled: bool,
        #[serde(default = "submits_by_default")]
        submits: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        placeholder: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefix: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        clearable: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        submit_on_enter: bool,
        #[serde(default, skip_serializing_if = "TextCommitMode::is_default")]
        commit_mode: TextCommitMode,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        submit_action: Option<String>,
        #[serde(default, skip_serializing_if = "ControlPersist::is_default")]
        persist: ControlPersist,
    },
    Toggle {
        id: String,
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: bool,
        #[serde(default)]
        disabled: bool,
        #[serde(default = "submits_by_default")]
        submits: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        submit_action: Option<String>,
        #[serde(default, skip_serializing_if = "ControlPersist::is_default")]
        persist: ControlPersist,
    },
    Meter {
        id: String,
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_text: Option<String>,
        #[serde(default)]
        segments: Vec<MeterSegment>,
        #[serde(default)]
        style: MeterDisplayStyle,
    },
    LocalAction {
        id: String,
        #[serde(default)]
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        icon: Option<String>,
        action: LocalActionKind,
        #[serde(default, skip_serializing_if = "is_false")]
        disabled: bool,
    },
    Divider {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    /// Read-only status or stat line rendered inside a section without
    /// triggering submit rejection or participating in `control_values`.
    Info {
        id: String,
        #[serde(default)]
        label: String,
        #[serde(default)]
        value: String,
        #[serde(default, skip_serializing_if = "WidgetAccent::is_default")]
        accent: WidgetAccent,
    },
    /// Forward-compatibility catch-all for widget kinds introduced by newer
    /// servers. Rendered as a no-op and ignored by `walk()`.
    Unknown,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum KnownControlWidget {
    Sections {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        sections: Vec<ControlSection>,
    },
    Group {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        detail: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        collapsible: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        default_collapsed: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        style: GroupStyle,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        accent: WidgetAccent,
        #[serde(default)]
        header_widget: Option<Box<ControlWidget>>,
        #[serde(default)]
        submit_action: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        children: Vec<ControlWidget>,
    },
    Row {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        weights: Vec<f32>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        children: Vec<ControlWidget>,
    },
    Grid {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        columns: GridColumns,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        children: Vec<ControlWidget>,
    },
    Select {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        options: Vec<ControlOption>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        disabled: bool,
        #[serde(
            default = "submits_by_default",
            deserialize_with = "deserialize_null_true"
        )]
        submits: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        searchable: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        compact: bool,
        #[serde(default)]
        placeholder: Option<String>,
        #[serde(default)]
        submit_action: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        persist: ControlPersist,
    },
    Segmented {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        options: Vec<ControlOption>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        disabled: bool,
        #[serde(
            default = "submits_by_default",
            deserialize_with = "deserialize_null_true"
        )]
        submits: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        accent: WidgetAccent,
        #[serde(default)]
        submit_action: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        persist: ControlPersist,
    },
    Button {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        detail: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        disabled: bool,
        #[serde(
            default = "submits_by_default",
            deserialize_with = "deserialize_null_true"
        )]
        submits: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        variant: ButtonVariant,
        #[serde(default)]
        icon: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        compact: bool,
    },
    Slider {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: f64,
        minimum: f64,
        maximum: f64,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        step: f64,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        disabled: bool,
        #[serde(
            default = "submits_by_default",
            deserialize_with = "deserialize_null_true"
        )]
        submits: bool,
        #[serde(default)]
        unit: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        editable: bool,
        #[serde(default)]
        submit_action: Option<String>,
        #[serde(default, deserialize_with = "deserialize_lenient_meter_style")]
        meter_style: Option<MeterDisplayStyle>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        persist: ControlPersist,
    },
    Text {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        disabled: bool,
        #[serde(
            default = "submits_by_default",
            deserialize_with = "deserialize_null_true"
        )]
        submits: bool,
        #[serde(default)]
        placeholder: Option<String>,
        #[serde(default)]
        prefix: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        clearable: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        submit_on_enter: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        commit_mode: TextCommitMode,
        #[serde(default)]
        submit_action: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        persist: ControlPersist,
    },
    Toggle {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        detail: Option<String>,
        value: bool,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        disabled: bool,
        #[serde(
            default = "submits_by_default",
            deserialize_with = "deserialize_null_true"
        )]
        submits: bool,
        #[serde(default)]
        submit_action: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        persist: ControlPersist,
    },
    Meter {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        value_text: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        segments: Vec<MeterSegment>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        style: MeterDisplayStyle,
    },
    LocalAction {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default)]
        icon: Option<String>,
        action: LocalActionKind,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        disabled: bool,
    },
    Divider {
        id: String,
        #[serde(default)]
        label: Option<String>,
    },
    Info {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        label: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        value: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        accent: WidgetAccent,
    },
}

const KNOWN_WIDGET_KINDS: &[&str] = &[
    "sections",
    "group",
    "row",
    "grid",
    "select",
    "segmented",
    "button",
    "slider",
    "text",
    "toggle",
    "meter",
    "local_action",
    "divider",
    "info",
];

impl<'de> Deserialize<'de> for ControlWidget {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        let kind = value
            .as_object()
            .and_then(|object| object.get("kind"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| serde::de::Error::missing_field("kind"))?;
        if !KNOWN_WIDGET_KINDS.contains(&kind) {
            return Ok(Self::Unknown);
        }
        let known: KnownControlWidget =
            serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(match known {
            KnownControlWidget::Sections { id, sections } => Self::Sections { id, sections },
            KnownControlWidget::Group {
                id,
                label,
                detail,
                collapsible,
                default_collapsed,
                style,
                accent,
                header_widget,
                submit_action,
                children,
            } => Self::Group {
                id,
                label,
                detail,
                collapsible,
                default_collapsed,
                style,
                accent,
                header_widget,
                submit_action,
                children,
            },
            KnownControlWidget::Row {
                id,
                weights,
                children,
            } => Self::Row {
                id,
                weights,
                children,
            },
            KnownControlWidget::Grid {
                id,
                columns,
                children,
            } => Self::Grid {
                id,
                columns,
                children,
            },
            KnownControlWidget::Select {
                id,
                label,
                detail,
                value,
                options,
                disabled,
                submits,
                searchable,
                compact,
                placeholder,
                submit_action,
                persist,
            } => Self::Select {
                id,
                label,
                detail,
                value,
                options,
                disabled,
                submits,
                searchable,
                compact,
                placeholder,
                submit_action,
                persist,
            },
            KnownControlWidget::Segmented {
                id,
                label,
                detail,
                value,
                options,
                disabled,
                submits,
                accent,
                submit_action,
                persist,
            } => Self::Segmented {
                id,
                label,
                detail,
                value,
                options,
                disabled,
                submits,
                accent,
                submit_action,
                persist,
            },
            KnownControlWidget::Button {
                id,
                label,
                detail,
                disabled,
                submits,
                variant,
                icon,
                compact,
            } => Self::Button {
                id,
                label,
                detail,
                disabled,
                submits,
                variant,
                icon,
                compact,
            },
            KnownControlWidget::Slider {
                id,
                label,
                detail,
                value,
                minimum,
                maximum,
                step,
                disabled,
                submits,
                unit,
                editable,
                submit_action,
                meter_style,
                persist,
            } => Self::Slider {
                id,
                label,
                detail,
                value,
                minimum,
                maximum,
                step,
                disabled,
                submits,
                unit,
                editable,
                submit_action,
                meter_style,
                persist,
            },
            KnownControlWidget::Text {
                id,
                label,
                detail,
                value,
                disabled,
                submits,
                placeholder,
                prefix,
                clearable,
                submit_on_enter,
                commit_mode,
                submit_action,
                persist,
            } => Self::Text {
                id,
                label,
                detail,
                value,
                disabled,
                submits,
                placeholder,
                prefix,
                clearable,
                submit_on_enter,
                commit_mode,
                submit_action,
                persist,
            },
            KnownControlWidget::Toggle {
                id,
                label,
                detail,
                value,
                disabled,
                submits,
                submit_action,
                persist,
            } => Self::Toggle {
                id,
                label,
                detail,
                value,
                disabled,
                submits,
                submit_action,
                persist,
            },
            KnownControlWidget::Meter {
                id,
                label,
                value_text,
                segments,
                style,
            } => Self::Meter {
                id,
                label,
                value_text,
                segments,
                style,
            },
            KnownControlWidget::LocalAction {
                id,
                label,
                icon,
                action,
                disabled,
            } => Self::LocalAction {
                id,
                label,
                icon,
                action,
                disabled,
            },
            KnownControlWidget::Divider { id, label } => Self::Divider { id, label },
            KnownControlWidget::Info {
                id,
                label,
                value,
                accent,
            } => Self::Info {
                id,
                label,
                value,
                accent,
            },
        })
    }
}

/// Apply-on-change, so a minimal server can omit the field entirely.
fn submits_by_default() -> bool {
    true
}

pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn deserialize_null_true<'de, D: Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(true))
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl ControlWidget {
    pub fn id(&self) -> &str {
        match self {
            Self::Sections { id, .. }
            | Self::Group { id, .. }
            | Self::Row { id, .. }
            | Self::Grid { id, .. }
            | Self::Select { id, .. }
            | Self::Segmented { id, .. }
            | Self::Button { id, .. }
            | Self::Slider { id, .. }
            | Self::Text { id, .. }
            | Self::Toggle { id, .. }
            | Self::Meter { id, .. }
            | Self::LocalAction { id, .. }
            | Self::Divider { id, .. }
            | Self::Info { id, .. } => id,
            Self::Unknown => "",
        }
    }

    pub fn label(&self) -> &str {
        match self {
            Self::Group { label, .. }
            | Self::Select { label, .. }
            | Self::Segmented { label, .. }
            | Self::Button { label, .. }
            | Self::Slider { label, .. }
            | Self::Text { label, .. }
            | Self::Toggle { label, .. }
            | Self::Meter { label, .. }
            | Self::LocalAction { label, .. }
            | Self::Info { label, .. } => label,
            Self::Divider { label, .. } => label.as_deref().unwrap_or(""),
            Self::Sections { .. } | Self::Row { .. } | Self::Grid { .. } | Self::Unknown => "",
        }
    }

    pub fn detail(&self) -> Option<&str> {
        match self {
            Self::Group { detail, .. }
            | Self::Select { detail, .. }
            | Self::Segmented { detail, .. }
            | Self::Button { detail, .. }
            | Self::Slider { detail, .. }
            | Self::Text { detail, .. }
            | Self::Toggle { detail, .. } => detail.as_deref(),
            Self::Sections { .. }
            | Self::Row { .. }
            | Self::Grid { .. }
            | Self::Meter { .. }
            | Self::LocalAction { .. }
            | Self::Divider { .. }
            | Self::Info { .. }
            | Self::Unknown => None,
        }
    }

    pub fn disabled(&self) -> bool {
        match self {
            Self::Select { disabled, .. }
            | Self::Segmented { disabled, .. }
            | Self::Button { disabled, .. }
            | Self::Slider { disabled, .. }
            | Self::Text { disabled, .. }
            | Self::Toggle { disabled, .. }
            | Self::LocalAction { disabled, .. } => *disabled,
            Self::Sections { .. }
            | Self::Group { .. }
            | Self::Row { .. }
            | Self::Grid { .. }
            | Self::Meter { .. }
            | Self::Divider { .. }
            | Self::Info { .. }
            | Self::Unknown => false,
        }
    }

    /// Whether interacting with this control sends the request. Containers,
    /// meters, dividers, info rows, and local actions never submit.
    pub fn submits(&self) -> bool {
        match self {
            Self::Select { submits, .. }
            | Self::Segmented { submits, .. }
            | Self::Button { submits, .. }
            | Self::Slider { submits, .. }
            | Self::Text { submits, .. }
            | Self::Toggle { submits, .. } => *submits,
            Self::Sections { .. }
            | Self::Group { .. }
            | Self::Row { .. }
            | Self::Grid { .. }
            | Self::Meter { .. }
            | Self::LocalAction { .. }
            | Self::Divider { .. }
            | Self::Info { .. }
            | Self::Unknown => false,
        }
    }

    /// Explicit `submit_action` declared directly on this widget, before
    /// considering any enclosing group or section scope.
    pub fn own_submit_action(&self) -> Option<&str> {
        match self {
            Self::Group { submit_action, .. }
            | Self::Select { submit_action, .. }
            | Self::Segmented { submit_action, .. }
            | Self::Slider { submit_action, .. }
            | Self::Text { submit_action, .. }
            | Self::Toggle { submit_action, .. } => submit_action.as_deref(),
            _ => None,
        }
    }

    /// Explicit `persist` scope declared on this control.
    pub fn own_persist(&self) -> ControlPersist {
        match self {
            Self::Select { persist, .. }
            | Self::Segmented { persist, .. }
            | Self::Slider { persist, .. }
            | Self::Text { persist, .. }
            | Self::Toggle { persist, .. } => *persist,
            _ => ControlPersist::None,
        }
    }

    /// The value the server currently holds for this control, or `None` for
    /// kinds that carry no interactive value.
    pub fn value(&self) -> Option<ControlValue> {
        match self {
            Self::Select { value, .. }
            | Self::Segmented { value, .. }
            | Self::Text { value, .. } => Some(ControlValue::Text(value.clone())),
            Self::Slider { value, .. } => Some(ControlValue::Number(*value)),
            Self::Toggle { value, .. } => Some(ControlValue::Bool(*value)),
            Self::Sections { .. }
            | Self::Group { .. }
            | Self::Row { .. }
            | Self::Grid { .. }
            | Self::Button { .. }
            | Self::Meter { .. }
            | Self::LocalAction { .. }
            | Self::Divider { .. }
            | Self::Info { .. }
            | Self::Unknown => None,
        }
    }

    pub fn children(&self) -> &[ControlWidget] {
        match self {
            Self::Group { children, .. }
            | Self::Row { children, .. }
            | Self::Grid { children, .. } => children,
            _ => &[],
        }
    }

    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    fn kind_tag(&self) -> &'static str {
        match self {
            Self::Sections { .. } => "sections",
            Self::Group { .. } => "group",
            Self::Row { .. } => "row",
            Self::Grid { .. } => "grid",
            Self::Select { .. } => "select",
            Self::Segmented { .. } => "segmented",
            Self::Button { .. } => "button",
            Self::Slider { .. } => "slider",
            Self::Text { .. } => "text",
            Self::Toggle { .. } => "toggle",
            Self::Meter { .. } => "meter",
            Self::LocalAction { .. } => "local_action",
            Self::Divider { .. } => "divider",
            Self::Info { .. } => "info",
            Self::Unknown => "unknown",
        }
    }
}

/// One visited widget with its nesting depth and inherited `submit_action`
/// scope from enclosing sections and groups.
#[derive(Debug, Clone, Copy)]
pub struct WalkedWidget<'a> {
    pub widget: &'a ControlWidget,
    pub depth: usize,
    pub submit_action: Option<&'a str>,
}

/// Everything the panel displays, as the server describes it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ControlPanel {
    /// Bumped by the server only when the widget *structure* changes — a
    /// widget added, removed, reordered, or its kind changed. Values,
    /// labels, stats and errors change freely without it, so the viewer can
    /// key its (comparatively expensive) widget rebuild on this alone.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub revision: u64,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub title: String,
    /// One line for the collapsed pill header.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub summary: String,
    #[serde(
        default,
        skip_serializing_if = "PanelLayoutHint::is_default",
        deserialize_with = "deserialize_null_default"
    )]
    pub layout_hint: PanelLayoutHint,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stats: Vec<StatLine>,
    /// The server rejecting the submitted values (a bad shape name, two axes
    /// on the same dimension). The scene stays as it was; the panel shows
    /// this. Distinct from a failed request, which ends the stream.
    #[serde(default)]
    pub error: Option<String>,
    /// When `true` alongside `error`, instructs the viewer to clear drafts in
    /// the submitted scope rather than preserving them for correction.
    #[serde(
        default,
        skip_serializing_if = "is_false",
        deserialize_with = "deserialize_null_default"
    )]
    pub clear_drafts: bool,
    /// Optional theme preset or token overrides supplied by the API server.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_lenient_theme"
    )]
    pub theme: Option<ThemeSpec>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub widgets: Vec<ControlWidget>,
}

impl ControlPanel {
    /// Depth-first walk over every known widget, containers and inline group
    /// header widgets included. `Unknown` forward-compat sentinels are skipped.
    pub fn walk(&self) -> Vec<(&ControlWidget, usize)> {
        self.walk_with_scope()
            .into_iter()
            .map(|entry| (entry.widget, entry.depth))
            .collect()
    }

    /// Depth-first walk carrying each widget's inherited `submit_action` scope.
    pub fn walk_with_scope(&self) -> Vec<WalkedWidget<'_>> {
        let mut flattened = Vec::new();
        collect_widgets(&self.widgets, 0, None, &mut flattened);
        flattened
    }

    /// Why the server rejected the submitted values: the panel-level error,
    /// else the first section-level one. `None` means the submit was accepted.
    pub fn rejection(&self) -> Option<&str> {
        self.error
            .as_deref()
            .or_else(|| first_section_error(&self.widgets))
    }

    /// Effective `submit_action` scope for a control id, inheriting from
    /// enclosing groups and sections when the control does not specify one.
    pub fn submit_action_for(&self, control_id: &str) -> Option<&str> {
        self.walk_with_scope()
            .into_iter()
            .find(|entry| entry.widget.id() == control_id)
            .and_then(|entry| entry.submit_action)
    }

    /// The server's own values for every control that has one, used to seed
    /// the viewer's value map when a panel first arrives.
    pub fn values(&self) -> ControlValues {
        self.walk()
            .into_iter()
            .filter_map(|(widget, _)| widget.value().map(|value| (widget.id().to_owned(), value)))
            .collect()
    }

    pub fn find(&self, control_id: &str) -> Option<&ControlWidget> {
        self.walk()
            .into_iter()
            .find(|(widget, _)| widget.id() == control_id)
            .map(|(widget, _)| widget)
    }

    /// Returns any non-empty widget or section IDs that appear more than once.
    pub fn duplicate_ids(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut dupes = Vec::new();
        for (widget, _) in self.walk() {
            let id = widget.id();
            if !id.is_empty() && !seen.insert(id) && !dupes.iter().any(|d| d == id) {
                dupes.push(id.to_owned());
            }
            if let ControlWidget::Sections { sections, .. } = widget {
                for section in sections {
                    let sid = section.id.as_str();
                    if !sid.is_empty() && !seen.insert(sid) && !dupes.iter().any(|d| d == sid) {
                        dupes.push(sid.to_owned());
                    }
                }
            }
        }
        dupes
    }
}

fn collect_widgets<'a>(
    widgets: &'a [ControlWidget],
    depth: usize,
    inherited_scope: Option<&'a str>,
    flattened: &mut Vec<WalkedWidget<'a>>,
) {
    for widget in widgets {
        if widget.is_unknown() {
            continue;
        }
        let effective_scope = widget.own_submit_action().or(inherited_scope);
        flattened.push(WalkedWidget {
            widget,
            depth,
            submit_action: effective_scope,
        });
        match widget {
            ControlWidget::Sections { sections, .. } => {
                for section in sections {
                    let section_scope = section.submit_action.as_deref().or(inherited_scope);
                    collect_widgets(&section.children, depth + 1, section_scope, flattened);
                }
            }
            ControlWidget::Group {
                header_widget,
                children,
                ..
            } => {
                if let Some(header) = header_widget.as_deref() {
                    collect_widgets(
                        std::slice::from_ref(header),
                        depth + 1,
                        effective_scope,
                        flattened,
                    );
                }
                collect_widgets(children, depth + 1, effective_scope, flattened);
            }
            ControlWidget::Row { children, .. } | ControlWidget::Grid { children, .. } => {
                collect_widgets(children, depth + 1, effective_scope, flattened);
            }
            _ => {}
        }
    }
}

/// Deterministic recursive structural revision hash (FNV-1a 64-bit).
///
/// Covers the nested widget topology, IDs, container layout structure,
/// interactive flags, and submit scopes — while excluding mutable runtime
/// state (`value`, `label`, `detail`, `options`, `disabled`, `segments`,
/// `badge`, `error`) so live updates never force a UI rebuild.
pub fn structural_revision(widgets: &[ControlWidget]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    hash_widgets(widgets, 0, &mut hash);
    hash
}

fn fnv_bytes(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn fnv_str(hash: &mut u64, text: &str) {
    fnv_bytes(hash, &(text.len() as u64).to_le_bytes());
    fnv_bytes(hash, text.as_bytes());
}

fn fnv_opt_str(hash: &mut u64, text: Option<&str>) {
    match text {
        Some(value) => {
            fnv_bytes(hash, &[1]);
            fnv_str(hash, value);
        }
        None => fnv_bytes(hash, &[0]),
    }
}

fn hash_widgets(widgets: &[ControlWidget], depth: u32, hash: &mut u64) {
    fnv_bytes(hash, &(widgets.len() as u64).to_le_bytes());
    for widget in widgets {
        fnv_bytes(hash, &depth.to_le_bytes());
        fnv_str(hash, widget.kind_tag());
        fnv_str(hash, widget.id());
        match widget {
            ControlWidget::Sections { sections, .. } => {
                fnv_bytes(hash, &(sections.len() as u64).to_le_bytes());
                for section in sections {
                    fnv_str(hash, &section.id);
                    fnv_opt_str(hash, section.submit_action.as_deref());
                    fnv_str(hash, section.accent.as_wire_str());
                    hash_widgets(&section.children, depth + 1, hash);
                }
            }
            ControlWidget::Group {
                collapsible,
                default_collapsed,
                style,
                accent,
                header_widget,
                submit_action,
                children,
                ..
            } => {
                fnv_bytes(
                    hash,
                    &[
                        u8::from(*collapsible),
                        u8::from(*default_collapsed),
                        u8::from(header_widget.is_some()),
                    ],
                );
                fnv_str(hash, style.as_wire_str());
                fnv_str(hash, accent.as_wire_str());
                fnv_opt_str(hash, submit_action.as_deref());
                if let Some(header) = header_widget.as_deref() {
                    hash_widgets(std::slice::from_ref(header), depth + 1, hash);
                }
                hash_widgets(children, depth + 1, hash);
            }
            ControlWidget::Row {
                weights, children, ..
            } => {
                fnv_bytes(hash, &(weights.len() as u64).to_le_bytes());
                for &weight in weights {
                    let bits = if weight.is_finite() {
                        let canonical = if weight == 0.0 { 0.0f32 } else { weight };
                        canonical.to_bits()
                    } else {
                        0
                    };
                    fnv_bytes(hash, &bits.to_le_bytes());
                }
                hash_widgets(children, depth + 1, hash);
            }
            ControlWidget::Grid {
                columns, children, ..
            } => {
                fnv_bytes(hash, &[columns.count()]);
                hash_widgets(children, depth + 1, hash);
            }
            ControlWidget::Select {
                submits,
                searchable,
                compact,
                submit_action,
                ..
            } => {
                fnv_bytes(
                    hash,
                    &[
                        u8::from(*submits),
                        u8::from(*searchable),
                        u8::from(*compact),
                    ],
                );
                fnv_opt_str(hash, submit_action.as_deref());
            }
            ControlWidget::Segmented {
                submits,
                accent,
                submit_action,
                ..
            } => {
                fnv_bytes(hash, &[u8::from(*submits)]);
                fnv_str(hash, accent.as_wire_str());
                fnv_opt_str(hash, submit_action.as_deref());
            }
            ControlWidget::Button {
                submits,
                variant,
                icon,
                compact,
                ..
            } => {
                fnv_bytes(hash, &[u8::from(*submits), u8::from(*compact)]);
                fnv_str(hash, variant.as_wire_str());
                fnv_opt_str(hash, icon.as_deref());
            }
            ControlWidget::Slider {
                submits,
                editable,
                unit,
                submit_action,
                meter_style,
                ..
            } => {
                fnv_bytes(hash, &[u8::from(*submits), u8::from(*editable)]);
                fnv_opt_str(hash, meter_style.map(MeterDisplayStyle::as_wire_str));
                fnv_opt_str(hash, unit.as_deref());
                fnv_opt_str(hash, submit_action.as_deref());
            }
            ControlWidget::Text {
                submits,
                prefix,
                clearable,
                submit_on_enter,
                submit_action,
                ..
            } => {
                fnv_bytes(
                    hash,
                    &[
                        u8::from(*submits),
                        u8::from(*clearable),
                        u8::from(*submit_on_enter),
                    ],
                );
                fnv_opt_str(hash, prefix.as_deref());
                fnv_opt_str(hash, submit_action.as_deref());
            }
            ControlWidget::Toggle {
                submits,
                submit_action,
                ..
            } => {
                fnv_bytes(hash, &[u8::from(*submits)]);
                fnv_opt_str(hash, submit_action.as_deref());
            }
            ControlWidget::Meter { style, .. } => {
                fnv_str(hash, style.as_wire_str());
            }
            ControlWidget::LocalAction { icon, action, .. } => {
                fnv_opt_str(hash, icon.as_deref());
                match action {
                    LocalActionKind::SwapValues { first, second } => {
                        fnv_str(hash, "swap_values");
                        fnv_str(hash, first);
                        fnv_str(hash, second);
                    }
                    LocalActionKind::MissingComponent { component } => {
                        fnv_str(hash, "missing_component");
                        fnv_str(hash, component);
                    }
                    LocalActionKind::Unknown => fnv_str(hash, "unknown"),
                }
            }
            ControlWidget::Info { accent, .. } => {
                fnv_str(hash, accent.as_wire_str());
            }
            ControlWidget::Divider { .. } | ControlWidget::Unknown => {}
        }
    }
}

/// The first section-level error at any depth, in panel order.
pub fn first_section_error(widgets: &[ControlWidget]) -> Option<&str> {
    for widget in widgets {
        match widget {
            ControlWidget::Sections { sections, .. } => {
                for section in sections {
                    if let Some(error) = section.error.as_deref() {
                        return Some(error);
                    }
                    if let Some(error) = first_section_error(&section.children) {
                        return Some(error);
                    }
                }
            }
            ControlWidget::Group {
                header_widget,
                children,
                ..
            } => {
                if let Some(error) = header_widget
                    .as_deref()
                    .and_then(|header| first_section_error(std::slice::from_ref(header)))
                {
                    return Some(error);
                }
                if let Some(error) = first_section_error(children) {
                    return Some(error);
                }
            }
            ControlWidget::Row { children, .. } | ControlWidget::Grid { children, .. } => {
                if let Some(error) = first_section_error(children) {
                    return Some(error);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panel_json() -> &'static str {
        r#"{
            "revision": 2,
            "title": "Shape",
            "summary": "sphere  120 pts",
            "stats": [{"label": "shown", "value": "120"}],
            "widgets": [
                {"kind": "select", "id": "shape", "label": "Shape", "value": "sphere",
                 "options": [{"value": "sphere", "label": "Sphere"}]},
                {"kind": "group", "id": "layout", "label": "Layout", "collapsible": true,
                 "children": [
                    {"kind": "slider", "id": "radius", "label": "Radius",
                     "value": 12.0, "minimum": 1.0, "maximum": 50.0, "step": 0.5},
                    {"kind": "toggle", "id": "jitter", "label": "Jitter", "value": true},
                    {"kind": "text", "id": "seed", "label": "Seed", "value": "42",
                     "submits": false}
                 ]},
                {"kind": "button", "id": "randomize", "label": "Randomize"}
            ]
        }"#
    }

    #[test]
    fn panel_round_trips_through_json() {
        let panel: ControlPanel = serde_json::from_str(panel_json()).unwrap();
        let reencoded = serde_json::to_string(&panel).unwrap();
        let reparsed: ControlPanel = serde_json::from_str(&reencoded).unwrap();
        assert_eq!(panel, reparsed);
    }

    #[test]
    fn walk_visits_nested_widgets_with_their_depth() {
        let panel: ControlPanel = serde_json::from_str(panel_json()).unwrap();
        let walked: Vec<(&str, usize)> = panel
            .walk()
            .into_iter()
            .map(|(widget, depth)| (widget.id(), depth))
            .collect();
        assert_eq!(
            walked,
            vec![
                ("shape", 0),
                ("layout", 0),
                ("radius", 1),
                ("jitter", 1),
                ("seed", 1),
                ("randomize", 0),
            ]
        );
    }

    #[test]
    fn values_cover_every_valued_control_and_skip_the_rest() {
        let panel: ControlPanel = serde_json::from_str(panel_json()).unwrap();
        let values = panel.values();
        assert_eq!(
            values.get("shape"),
            Some(&ControlValue::Text("sphere".to_owned()))
        );
        assert_eq!(values.get("radius"), Some(&ControlValue::Number(12.0)));
        assert_eq!(values.get("jitter"), Some(&ControlValue::Bool(true)));
        assert!(!values.contains_key("layout"));
        assert!(!values.contains_key("randomize"));
    }

    #[test]
    fn submits_defaults_to_apply_on_change_and_is_honored_when_set() {
        let panel: ControlPanel = serde_json::from_str(panel_json()).unwrap();
        assert!(panel.find("shape").unwrap().submits());
        assert!(panel.find("randomize").unwrap().submits());
        assert!(!panel.find("seed").unwrap().submits());
        assert!(!panel.find("layout").unwrap().submits());
    }

    #[test]
    fn control_values_keep_their_json_shape() {
        let encoded = serde_json::to_string(&ControlValues::from([
            ("shape".to_owned(), ControlValue::Text("cube".to_owned())),
            ("radius".to_owned(), ControlValue::Number(12.5)),
            ("jitter".to_owned(), ControlValue::Bool(false)),
        ]))
        .unwrap();
        assert_eq!(
            encoded, r#"{"jitter":false,"radius":12.5,"shape":"cube"}"#,
            "values serialize as bare JSON scalars in a deterministic order"
        );
    }

    #[test]
    fn numbers_render_without_trailing_noise() {
        assert_eq!(ControlValue::Number(12.0).as_text(), "12");
        assert_eq!(ControlValue::Number(12.5).as_text(), "12.5");
        assert_eq!(ControlValue::Bool(true).as_text(), "true");
    }

    #[test]
    fn v2_sections_header_widgets_and_submit_scope_inheritance_work() {
        let json = r#"{
            "title": "Embeddings",
            "layout_hint": "wide",
            "widgets": [
                {
                    "kind": "sections",
                    "id": "main_sections",
                    "sections": [
                        {
                            "id": "axes",
                            "label": "Axes",
                            "submit_action": "apply_axes",
                            "children": [
                                {
                                    "kind": "segmented",
                                    "id": "layout",
                                    "value": "text_axes",
                                    "options": [
                                        {"value": "pca_3d", "label": "PCA 3D"},
                                        {"value": "text_axes", "label": "Text Axes"}
                                    ]
                                },
                                {
                                    "kind": "group",
                                    "id": "x_axis",
                                    "label": "X Axis",
                                    "style": "card",
                                    "accent": "red",
                                    "header_widget": {
                                        "kind": "select",
                                        "id": "x_source",
                                        "label": "X source",
                                        "value": "text",
                                        "options": [{"value": "text", "label": "Text"}]
                                    },
                                    "children": [
                                        {
                                            "kind": "row",
                                            "id": "x_poles",
                                            "weights": [1.0, 0.0, 1.0],
                                            "children": [
                                                {"kind": "text", "id": "x_neg", "label": "X neg", "prefix": "-", "value": "dark", "submits": false, "submit_on_enter": true},
                                                {"kind": "local_action", "id": "x_swap", "icon": "swap", "action": {"kind": "swap_values", "first": "x_neg", "second": "x_pos"}},
                                                {"kind": "text", "id": "x_pos", "label": "X pos", "prefix": "+", "value": "bright", "submits": false, "submit_on_enter": true}
                                            ]
                                        }
                                    ]
                                },
                                {"kind": "meter", "id": "pca_var", "label": "PCA", "value_text": "51.8%", "segments": [{"label": "PC1", "fraction": 0.243, "tone": "cyan"}]},
                                {"kind": "future_sparkline_v3", "id": "ignored_future"}
                            ]
                        }
                    ]
                }
            ]
        }"#;
        let panel: ControlPanel = serde_json::from_str(json).unwrap();
        assert_eq!(panel.layout_hint, PanelLayoutHint::Wide);
        assert!(panel.find("x_source").is_some());
        assert_eq!(panel.submit_action_for("x_neg"), Some("apply_axes"));
        assert_eq!(panel.submit_action_for("x_pos"), Some("apply_axes"));
        assert_eq!(panel.submit_action_for("x_source"), Some("apply_axes"));
        assert_eq!(
            panel.values().get("x_neg"),
            Some(&ControlValue::Text("dark".to_owned()))
        );
        assert_eq!(
            panel.values().get("layout"),
            Some(&ControlValue::Text("text_axes".to_owned()))
        );
        assert!(panel.duplicate_ids().is_empty());
        // Unknown future widget deserializes without error and is skipped in walk().
        assert!(panel.find("ignored_future").is_none());
    }

    #[test]
    fn known_widget_with_malformed_fields_still_errors_on_deserialize() {
        let bad = r#"{"kind": "slider", "id": "r", "label": "R", "value": "not-a-number"}"#;
        assert!(serde_json::from_str::<ControlWidget>(bad).is_err());
    }

    #[test]
    fn structural_revision_ignores_values_and_labels_but_tracks_topology() {
        let mut a: ControlPanel = serde_json::from_str(panel_json()).unwrap();
        let mut b = a.clone();
        if let ControlWidget::Select { value, label, .. } = &mut b.widgets[0] {
            *value = "cube".to_owned();
            *label = "Renamed Shape".to_owned();
        }
        assert_eq!(
            structural_revision(&a.widgets),
            structural_revision(&b.widgets)
        );

        a.widgets.push(ControlWidget::Divider {
            id: "sep".to_owned(),
            label: None,
        });
        assert_ne!(
            structural_revision(&a.widgets),
            structural_revision(&b.widgets)
        );
    }

    #[test]
    fn null_optional_fields_deserialize_to_defaults() {
        let json = r#"{
            "revision": 1,
            "title": "Dimensions",
            "summary": "Dims 0/1/2",
            "layout_hint": null,
            "stats": [],
            "error": null,
            "clear_drafts": null,
            "theme": null,
            "widgets": [
                {
                    "kind": "group",
                    "id": "axes",
                    "label": "Axes",
                    "collapsible": true,
                    "default_collapsed": null,
                    "style": null,
                    "accent": null,
                    "header_widget": null,
                    "submit_action": null,
                    "children": [
                        {
                            "kind": "select",
                            "id": "x",
                            "label": "X",
                            "value": "0",
                            "options": [{"value": "0", "label": "Seed"}],
                            "disabled": null,
                            "submits": null,
                            "searchable": null,
                            "compact": null
                        }
                    ]
                }
            ]
        }"#;
        let panel: ControlPanel = serde_json::from_str(json).unwrap();
        assert_eq!(panel.layout_hint, PanelLayoutHint::Standard);
        assert!(panel.find("x").unwrap().submits());
    }

    #[test]
    fn grid_columns_only_accepts_two_or_three() {
        let two: ControlWidget =
            serde_json::from_str(r#"{"kind": "grid", "id": "g2", "columns": 2}"#).unwrap();
        assert!(matches!(
            two,
            ControlWidget::Grid {
                columns: GridColumns::Two,
                ..
            }
        ));
        let three: ControlWidget =
            serde_json::from_str(r#"{"kind": "grid", "id": "g3", "columns": 3}"#).unwrap();
        assert!(matches!(
            three,
            ControlWidget::Grid {
                columns: GridColumns::Three,
                ..
            }
        ));
        for bad in [0, 1, 4] {
            let payload = format!(r#"{{"kind": "grid", "id": "bad", "columns": {bad}}}"#);
            assert!(
                serde_json::from_str::<ControlWidget>(&payload).is_err(),
                "columns={bad} must be rejected"
            );
        }
    }

    #[test]
    fn structural_revision_matches_golden_cross_language_vector() {
        let json = r#"{
            "title": "Golden",
            "widgets": [
                {
                    "kind": "sections",
                    "id": "root_sections",
                    "sections": [
                        {
                            "id": "axes",
                            "label": "Axes",
                            "accent": "hardware",
                            "submit_action": "apply_axes",
                            "children": [
                                {
                                    "kind": "row",
                                    "id": "mode_row",
                                    "weights": [1.0, 0.0],
                                    "children": [
                                        {
                                            "kind": "segmented",
                                            "id": "layout",
                                            "label": "Layout",
                                            "value": "text_axes",
                                            "accent": "hardware",
                                            "options": [
                                                {"value": "pca_3d", "label": "PCA 3D"},
                                                {"value": "text_axes", "label": "Text Axes"}
                                            ]
                                        },
                                        {
                                            "kind": "button",
                                            "id": "refit",
                                            "label": "Refit",
                                            "variant": "ghost",
                                            "icon": "refresh",
                                            "compact": true
                                        }
                                    ]
                                },
                                {
                                    "kind": "group",
                                    "id": "x_axis",
                                    "label": "X Axis",
                                    "collapsible": true,
                                    "default_collapsed": false,
                                    "style": "card",
                                    "accent": "red",
                                    "header_widget": {
                                        "kind": "select",
                                        "id": "x_src",
                                        "label": "Source",
                                        "value": "text",
                                        "searchable": true,
                                        "compact": true,
                                        "options": [{"value": "text", "label": "Text"}]
                                    },
                                    "children": [
                                        {
                                            "kind": "row",
                                            "id": "x_poles",
                                            "weights": [1.0, 0.0, 1.0],
                                            "children": [
                                                {
                                                    "kind": "text",
                                                    "id": "x_neg",
                                                    "label": "Neg",
                                                    "value": "dark",
                                                    "submits": false,
                                                    "prefix": "-",
                                                    "clearable": true,
                                                    "submit_on_enter": true
                                                },
                                                {
                                                    "kind": "local_action",
                                                    "id": "x_swap",
                                                    "label": "Swap",
                                                    "icon": "swap",
                                                    "action": {"kind": "swap_values", "first": "x_neg", "second": "x_pos"}
                                                },
                                                {
                                                    "kind": "text",
                                                    "id": "x_pos",
                                                    "label": "Pos",
                                                    "value": "bright",
                                                    "submits": false,
                                                    "prefix": "+",
                                                    "submit_on_enter": true
                                                }
                                            ]
                                        }
                                    ]
                                },
                                {
                                    "kind": "grid",
                                    "id": "toggles_grid",
                                    "columns": 2,
                                    "children": [
                                        {"kind": "toggle", "id": "jitter", "label": "Jitter", "value": true},
                                        {
                                            "kind": "slider",
                                            "id": "radius",
                                            "label": "Radius",
                                            "value": 12.0,
                                            "minimum": 1.0,
                                            "maximum": 40.0,
                                            "step": 0.5,
                                            "unit": "u",
                                            "editable": true,
                                            "meter_style": "matrix"
                                        }
                                    ]
                                },
                                {
                                    "kind": "meter",
                                    "id": "pca_var",
                                    "label": "PCA",
                                    "value_text": "51.8%",
                                    "style": "matrix",
                                    "segments": [{"label": "PC1", "fraction": 0.243, "tone": "cyan"}]
                                },
                                {"kind": "divider", "id": "sep", "label": "More"}
                            ]
                        }
                    ]
                }
            ]
        }"#;
        let panel: ControlPanel = serde_json::from_str(json).unwrap();
        assert_eq!(
            structural_revision(&panel.widgets),
            8_640_637_367_207_636_309
        );
    }

    #[test]
    fn info_widget_round_trips_and_is_excluded_from_interactive_values() {
        let json = r#"{
            "revision": 1,
            "widgets": [
                {"kind": "info", "id": "status", "label": "Plugin", "value": "degraded: timeout", "accent": "hardware"},
                {"kind": "slider", "id": "radius", "label": "Radius", "value": 8.0, "minimum": 1.0, "maximum": 20.0, "persist": "view"},
                {"kind": "text", "id": "query", "label": "Query", "value": "cat", "persist": "future_scope"}
            ]
        }"#;
        let panel: ControlPanel = serde_json::from_str(json).unwrap();
        let status = panel.find("status").expect("info widget");
        assert_eq!(status.label(), "Plugin");
        assert!(!status.submits());
        assert!(status.value().is_none());
        assert!(!panel.values().contains_key("status"));
        assert_eq!(
            panel.find("radius").unwrap().own_persist(),
            ControlPersist::View
        );
        assert_eq!(
            panel.find("query").unwrap().own_persist(),
            ControlPersist::Unknown
        );

        let rev_a = structural_revision(&panel.widgets);
        let mut updated = panel.clone();
        if let ControlWidget::Info { value, .. } = &mut updated.widgets[0] {
            *value = "healthy".to_owned();
        }
        assert_eq!(
            structural_revision(&updated.widgets),
            rev_a,
            "updating info value text must not change structural revision"
        );
        if let ControlWidget::Info { accent, .. } = &mut updated.widgets[0] {
            *accent = WidgetAccent::Search;
        }
        assert_ne!(structural_revision(&updated.widgets), rev_a);
    }
}
