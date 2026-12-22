//! Choice controls that adapt to how many options there are, and the
//! combobox they become past two.
//!
//! [`choice_form`] picks the control: nothing to pick shows a muted well, a
//! single option a checkbox, two options a two-segment switch, and three or
//! more a combobox. Every choice in the viewer follows the same rule, in the
//! control panel and in the menus alike.
//!
//! A combobox opens a pooled, filterable list ([`ComboList`]) sized to its
//! widest option, kept inside the HUD frame, with a hover tooltip
//! ([`ComboTip`]) for options that carry a description or whose label does
//! not fit. The menus' comboboxes share one popup through [`MenuCombobox`];
//! the control panel keeps its own list in its state.
//!
//! The decisions and the geometry are plain functions, so they are tested
//! without a window.

use bevy::ecs::system::SystemParam;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::ui::{FocusPolicy, UiGlobalTransform};
use bevy::window::PrimaryWindow;
use spatial_api::{ControlOption, ControlValue};

use crate::control_panel::{
    ControlAction, ControlPanelState, ControlTextRole, ControlWidgetButton, ControlWidgetText,
    PanelFill,
};
use crate::hud_frame::{hud_dock_rect, hud_safe_frame, HUD_GAP, HUD_INSET};
use crate::hud_style::{
    floating_drop_shadow, Chassis, FontSettings, HudFonts, HudIcon, HudKey, HudKeyLabel, HudKeyPip,
    HudSegmented, HudTheme, HudToggle, TextRole,
};
use crate::menu_style::{MenuInk, MenuText, SMALL_KEY_HEIGHT};
use crate::plugins_panel::{ConfigField, FieldKind, PluginsPanel};
use crate::text_edit::{TextEditBuffer, TextKeyOutcome, TextShortcutInput};
use crate::text_field_view::{spawn_text_field_viewport_with_extra, TextFieldBinding};
use crate::{
    display_if, set_field, HudVisibility, PauseMenuState, PauseScreen, SourcesForm, ViewerUiButton,
    ViewerUiPanel, ViewerUiText,
};

/// Option rows a combobox list shows at once.
pub const COMBO_VISIBLE_ROWS: usize = 9;
/// Longest filter a combobox takes.
const COMBO_FILTER_MAX_CHARS: usize = 24;
/// Narrowest a combobox popup gets.
pub const DROPDOWN_MIN_WIDTH: f32 = 268.0;
/// Gap between the opening control and its popup.
pub const DROPDOWN_GAP: f32 = 6.0;
/// Above the HUD's pills and the menus, below the context menu and prompts.
pub const DROPDOWN_Z_INDEX: i32 = 20;
/// The menus' combobox scrim: above the menus, right under the popup, so a
/// click beside the popup lands on it and nothing under it.
pub const SCRIM_Z_INDEX: i32 = DROPDOWN_Z_INDEX - 1;
/// Room a popup row needs around its label: the popup's padding, the row's
/// padding, the selection pip, the info dot and their gaps, and some air.
pub const COMBO_ROW_CHROME: f32 = 16.0 + 20.0 + 4.0 + 10.0 + 10.0 + 4.0 + 16.0;
/// Room a combobox trigger needs around its label: padding, chevron, gap.
pub const TRIGGER_CHROME: f32 = 24.0 + 12.0 + 8.0;
/// Narrowest a combobox trigger gets.
pub const TRIGGER_MIN_WIDTH: f32 = 96.0;
/// Widest a hover tooltip gets before its text wraps.
pub const TIP_MAX_WIDTH: f32 = 320.0;
/// Gap between a popup and its tooltip.
pub const TIP_GAP: f32 = 8.0;
/// How long the pointer rests on a row before its tooltip shows.
pub const TIP_DWELL_SECS: f32 = 0.35;
/// Height of a popup row.
const COMBO_ROW_HEIGHT: f32 = 28.0;
/// Pixels the wheel scrolls per row of a popup list.
const WHEEL_PIXELS_PER_ROW: f32 = 20.0;

// ---------------------------------------------------------------------------
// Form
// ---------------------------------------------------------------------------

/// The control a choice is drawn as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceForm {
    /// Nothing to pick: a muted, disabled well.
    Unavailable,
    /// One option: a checkbox labelled with it. A `clearable` choice may be
    /// left empty, so the box turns it on and off; otherwise the only option
    /// is required and the box shows it checked and disabled.
    Checkbox { clearable: bool },
    /// Two options: a two-segment switch.
    Toggle,
    /// Three or more: a key showing the choice, opening a filterable list.
    Combobox,
}

/// The control for a choice among `option_count` options. `clearable` is
/// whether the choice may be left empty, which only a single option needs.
pub fn choice_form(option_count: usize, clearable: bool) -> ChoiceForm {
    match option_count {
        0 => ChoiceForm::Unavailable,
        1 => ChoiceForm::Checkbox { clearable },
        2 => ChoiceForm::Toggle,
        _ => ChoiceForm::Combobox,
    }
}

/// How a settings field is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldForm {
    /// A well that takes typing.
    Text,
    /// A well with `−` and `+` steppers.
    Number,
    /// An on/off switch.
    Switch,
    /// A choice among options.
    Choice(ChoiceForm),
}

/// A part of a field's controls, shown only for the forms that use it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldPart {
    /// The value well, for text, numbers and an unavailable choice.
    Well,
    /// The `−` and `+` steppers of a number.
    Steps,
    /// A switch, with the single option's label beside it.
    Check,
    /// The two-segment switch.
    Segments,
    /// The combobox key.
    Combo,
}

impl FieldForm {
    /// Whether this form shows `part`.
    pub fn shows(self, part: FieldPart) -> bool {
        matches!(
            (self, part),
            (Self::Text | Self::Number, FieldPart::Well)
                | (Self::Choice(ChoiceForm::Unavailable), FieldPart::Well)
                | (Self::Number, FieldPart::Steps)
                | (
                    Self::Switch | Self::Choice(ChoiceForm::Checkbox { .. }),
                    FieldPart::Check
                )
                | (Self::Choice(ChoiceForm::Toggle), FieldPart::Segments)
                | (Self::Choice(ChoiceForm::Combobox), FieldPart::Combo)
        )
    }
}

/// Whether a choice field may be left empty: its saved value is.
pub fn field_clearable(field: &ConfigField) -> bool {
    field.saved.as_text().is_empty()
}

/// How `field` is drawn.
pub fn field_form(field: &ConfigField) -> FieldForm {
    match &field.kind {
        FieldKind::Text => FieldForm::Text,
        FieldKind::Number { .. } => FieldForm::Number,
        FieldKind::Toggle => FieldForm::Switch,
        FieldKind::Choice(options) => {
            FieldForm::Choice(choice_form(options.len(), field_clearable(field)))
        }
    }
}

/// The value a press on choice key `index` gives `field`, which holds
/// `current`, or `None` when the press changes nothing: a required single
/// option, or a key the field does not have.
pub fn choice_press(
    field: &ConfigField,
    current: &ControlValue,
    index: usize,
) -> Option<ControlValue> {
    match (&field.kind, field_form(field)) {
        (FieldKind::Toggle, _) => Some(ControlValue::Bool(!current.as_bool())),
        (
            FieldKind::Choice(options),
            FieldForm::Choice(ChoiceForm::Checkbox { clearable: true }),
        ) => {
            let option = options.first()?;
            Some(ControlValue::Text(if current.as_text() == option.value {
                String::new()
            } else {
                option.value.clone()
            }))
        }
        (
            FieldKind::Choice(options),
            FieldForm::Choice(ChoiceForm::Toggle | ChoiceForm::Combobox),
        ) => options
            .get(index)
            .map(|option| ControlValue::Text(option.value.clone())),
        _ => None,
    }
}

/// Whether choice key `index` of `field`, which holds `current`, shows as
/// selected: a switch that is on, a checked box, or the picked segment. A
/// required single option always shows checked.
pub fn choice_active(field: &ConfigField, current: &ControlValue, index: usize) -> bool {
    match (&field.kind, field_form(field)) {
        (FieldKind::Toggle, _) => current.as_bool(),
        (FieldKind::Choice(_), FieldForm::Choice(ChoiceForm::Checkbox { clearable: false })) => {
            true
        }
        (FieldKind::Choice(options), _) => options
            .get(index)
            .is_some_and(|option| option.value == current.as_text()),
        _ => false,
    }
}

/// Whether a press on choice key `index` of `field` does anything.
pub fn choice_key_enabled(field: &ConfigField, index: usize) -> bool {
    if field.disabled {
        return false;
    }
    match field_form(field) {
        FieldForm::Switch => index == 0,
        FieldForm::Choice(ChoiceForm::Checkbox { clearable }) => clearable && index == 0,
        FieldForm::Choice(ChoiceForm::Toggle) => index < 2,
        FieldForm::Choice(ChoiceForm::Combobox) => true,
        _ => false,
    }
}

/// The label of option `index` of a choice `field`.
pub fn choice_option_label(field: &ConfigField, index: usize) -> String {
    match &field.kind {
        FieldKind::Choice(options) => options
            .get(index)
            .map(|option| option.label.clone())
            .unwrap_or_default(),
        _ => String::new(),
    }
}

/// What a well shows for a choice with nothing to pick.
pub const NO_OPTIONS: &str = "No options";

// ---------------------------------------------------------------------------
// List
// ---------------------------------------------------------------------------

/// The filter and scroll position of an open combobox list. The options
/// themselves stay with their owner, so a list never holds stale copies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComboList {
    filter: TextEditBuffer,
    start: usize,
}

impl Default for ComboList {
    fn default() -> Self {
        Self {
            filter: TextEditBuffer::new("", COMBO_FILTER_MAX_CHARS, false),
            start: 0,
        }
    }
}

impl ComboList {
    /// What has been typed to narrow the list.
    pub fn filter(&self) -> &str {
        self.filter.text()
    }

    /// The filter's [`TextEditBuffer`].
    pub(crate) fn filter_buffer(&self) -> &TextEditBuffer {
        &self.filter
    }

    /// Mutable access to the filter's [`TextEditBuffer`] for shortcut dispatch.
    pub(crate) fn filter_buffer_mut(&mut self) -> &mut TextEditBuffer {
        &mut self.filter
    }

    /// Scrolls back to the top after a filter text change.
    pub(crate) fn reset_scroll(&mut self) {
        self.start = 0;
    }

    /// Index, among the filtered options, of the first row shown.
    pub fn start(&self) -> usize {
        self.start
    }

    /// Back to no filter, scrolled to the top.
    pub fn reset(&mut self) {
        self.filter.reset("", COMBO_FILTER_MAX_CHARS, false);
        self.start = 0;
    }

    /// Whether `option` passes the filter, by label or by value.
    pub fn matches(&self, option: &ControlOption) -> bool {
        let filter = self.filter.text();
        if filter.is_empty() {
            return true;
        }
        let needle = filter.to_lowercase();
        option.label.to_lowercase().contains(&needle)
            || option.value.to_lowercase().contains(&needle)
    }

    /// The options that pass the filter, in order.
    pub fn filtered<'a>(&self, options: &'a [ControlOption]) -> Vec<&'a ControlOption> {
        options
            .iter()
            .filter(|option| self.matches(option))
            .collect()
    }

    /// The option on visible row `row`, if the list reaches it.
    pub fn row<'a>(&self, options: &'a [ControlOption], row: usize) -> Option<&'a ControlOption> {
        if row >= COMBO_VISIBLE_ROWS {
            return None;
        }
        options
            .iter()
            .filter(|option| self.matches(option))
            .nth(self.start + row)
    }

    /// Types `character` into the filter, back at the top of the list.
    pub fn push_char(&mut self, character: char) {
        if self.filter.insert_char(character) {
            self.start = 0;
        }
    }

    /// Deletes the filter's last character, back at the top of the list.
    pub fn pop_char(&mut self) {
        self.filter.backspace();
        self.start = 0;
    }

    /// Scrolls `rows` rows down (negative: up), within the filtered list.
    pub fn scroll(&mut self, rows: i32, options: &[ControlOption]) {
        let start = if rows < 0 {
            self.start.saturating_sub(rows.unsigned_abs() as usize)
        } else {
            self.start.saturating_add(rows as usize)
        };
        self.start = start.min(self.max_start(options));
    }

    /// Scrolls so the option whose value is `selected` sits mid-list.
    pub fn center_on(&mut self, options: &[ControlOption], selected: Option<&str>) {
        let position = selected
            .and_then(|selected| {
                self.filtered(options)
                    .iter()
                    .position(|option| option.value == selected)
            })
            .unwrap_or(0);
        self.start = position
            .saturating_sub(COMBO_VISIBLE_ROWS / 2)
            .min(self.max_start(options));
    }

    fn max_start(&self, options: &[ControlOption]) -> usize {
        self.filtered(options)
            .len()
            .saturating_sub(COMBO_VISIBLE_ROWS)
    }

    /// Which rows show, as "first-last of count".
    pub fn range_label(&self, options: &[ControlOption]) -> String {
        let count = self.filtered(options).len();
        if count == 0 {
            return "0 of 0".to_owned();
        }
        let first = self.start + 1;
        let last = (self.start + COMBO_VISIBLE_ROWS).min(count);
        format!("{first}-{last} of {count}")
    }

    /// Whether the popup needs its heading and filter lines: not for a list
    /// that shows every option at once, until something is typed.
    pub fn shows_head(&self, options: &[ControlOption]) -> bool {
        options.len() > COMBO_VISIBLE_ROWS || !self.filter.text().is_empty()
    }

    /// The popup's heading line: the choice's name and visible range.
    pub fn heading(&self, label: &str, options: &[ControlOption]) -> String {
        format!(
            "{}  {}",
            crate::truncate_ui_label(label, 14),
            self.range_label(options)
        )
    }

    /// The popup's two title lines: the choice's name and range, then the
    /// filter or how to use it.
    pub fn title(&self, label: &str, options: &[ControlOption]) -> String {
        let filter_line = if self.filter.text().is_empty() {
            "type to filter, scroll to browse".to_owned()
        } else {
            let (before, selected, after) = self.filter.display_parts();
            if !selected.is_empty() {
                format!("filter: {before}[{selected}]{after}")
            } else if !after.is_empty() {
                format!("filter: {before}|{after}")
            } else {
                format!("filter: {before}_")
            }
        };
        format!("{}\n{filter_line}", self.heading(label, options))
    }
}

/// Every option label on its own line, for a hidden text whose laid-out
/// width is the widest label's.
pub fn measure_text(options: &[ControlOption]) -> String {
    options
        .iter()
        .map(|option| option.label.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Whether an option carries a description worth a tooltip.
pub fn has_detail(option: &ControlOption) -> bool {
    option
        .detail
        .as_deref()
        .is_some_and(|detail| !detail.trim().is_empty())
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// The part of a window popups and tooltips stay inside: the HUD frame, less
/// its inset, above the dock.
pub fn combo_bounds(window: Vec2) -> Rect {
    let frame = hud_safe_frame(window);
    let top = HUD_INSET.min(window.y * 0.5);
    let bottom = (hud_dock_rect(window).min.y - HUD_GAP).max(top);
    let left = frame.min.x + HUD_INSET.min(frame.width() * 0.5);
    let right = (frame.max.x - HUD_INSET).max(left);
    Rect::new(left, top, right, bottom)
}

/// The width of a combobox trigger whose widest option label is `widest`,
/// inside a container `container` wide.
pub fn trigger_min_width(widest: f32, container: f32) -> f32 {
    (widest + TRIGGER_CHROME).clamp(TRIGGER_MIN_WIDTH, container.max(TRIGGER_MIN_WIDTH))
}

/// The width of a popup opened from a trigger `anchor_width` wide whose
/// widest option label is `widest`, in bounds `room` wide: wide enough for
/// every label (not only those scrolled into view, so it holds still while
/// scrolling), never narrower than the trigger or the minimum, and never
/// wider than the room.
pub fn popup_width(anchor_width: f32, widest: f32, room: f32) -> f32 {
    anchor_width
        .max(widest + COMBO_ROW_CHROME)
        .max(DROPDOWN_MIN_WIDTH)
        .min(room.max(0.0))
}

/// Where a popup of `size` opened from `anchor` goes: under it, or above it
/// when only that fits, shifted left to stay inside `bounds`.
pub fn popup_rect(anchor: Rect, size: Vec2, bounds: Rect) -> Rect {
    let width = size.x.min(bounds.width());
    let left = anchor.min.x.min(bounds.max.x - width).max(bounds.min.x);
    let below = anchor.max.y + DROPDOWN_GAP;
    let above = anchor.min.y - DROPDOWN_GAP - size.y;
    let fits_below = below + size.y <= bounds.max.y;
    let fits_above = above >= bounds.min.y;
    let top = if fits_below {
        below
    } else if fits_above {
        above
    } else {
        // Neither side holds it: as far up as it must go, never past the
        // top of the bounds; it scrolls inside its capped height.
        below.min(bounds.max.y - size.y).max(bounds.min.y)
    };
    Rect::from_corners(Vec2::new(left, top), Vec2::new(left + width, top + size.y))
}

/// Where a tooltip of `tip` size for `row` of `popup` goes: to the right of
/// the popup at the row's height, flipped to its left when the right has no
/// room, and kept inside `bounds`.
pub fn tip_rect(popup: Rect, row: Rect, tip: Vec2, bounds: Rect) -> Rect {
    let tip = tip.min(bounds.size().max(Vec2::ZERO));
    let right = popup.max.x + TIP_GAP;
    let left_side = popup.min.x - TIP_GAP - tip.x;
    let x = if right + tip.x <= bounds.max.x || left_side < bounds.min.x {
        right
    } else {
        left_side
    };
    let x = x.min(bounds.max.x - tip.x).max(bounds.min.x);
    let y = row.min.y.min(bounds.max.y - tip.y).max(bounds.min.y);
    Rect::from_corners(Vec2::new(x, y), Vec2::new(x, y) + tip)
}

/// A node's laid-out rectangle in logical pixels.
pub(crate) fn logical_rect(node: &ComputedNode, transform: &UiGlobalTransform) -> Rect {
    let scale = node.inverse_scale_factor();
    Rect::from_center_size(transform.translation * scale, node.size() * scale)
}

/// [`logical_rect`] with the scale the node is drawn at, for a node its
/// `UiTransform` may shrink.
pub(crate) fn drawn_rect(node: &ComputedNode, transform: &UiGlobalTransform) -> Rect {
    let drawn = Vec2::new(
        transform.matrix2.x_axis.length(),
        transform.matrix2.y_axis.length(),
    );
    let rect = logical_rect(node, transform);
    Rect::from_center_size(rect.center(), rect.size() * drawn)
}

fn logical_width(node: &ComputedNode) -> f32 {
    node.size().x * node.inverse_scale_factor()
}

// ---------------------------------------------------------------------------
// Pooled rows and the tooltip
// ---------------------------------------------------------------------------

/// Which popup a pooled row, label or measure belongs to.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComboSource {
    /// The control panel's dropdown.
    Control,
    /// The menus' shared combobox.
    Menu,
}

/// A popup's row button, by visible row.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComboRow {
    pub source: ComboSource,
    pub row: usize,
}

/// The clipped viewport around a row's label.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComboRowViewport(pub ComboRow);

/// A row's label text.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComboRowLabel(pub ComboRow);

/// A popup: its rect places the tooltip.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComboPopup(pub ComboSource);

/// The heading and filter lines at the top of a combobox popup, hidden while
/// [`ComboList::shows_head`] says the list does without.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComboHead(pub ComboSource);

/// Parts of a combobox popup's live filter line toggled by whether filter text
/// is present.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComboFilterPart {
    Prefix(ComboSource),
    Placeholder(ComboSource),
}

/// Spawns the clipped, scrollable filter row shared by both menu and
/// control-panel combobox popups so cursor movement and selection highlight
/// are always visible.
pub(crate) fn spawn_combo_filter_row(
    popup: &mut ChildSpawnerCommands,
    source: ComboSource,
    prefix_style: impl Bundle,
    value_style: impl Bundle,
    placeholder_style: impl Bundle,
) {
    popup
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Px(18.0),
                padding: UiRect::horizontal(Val::Px(4.0)),
                margin: UiRect::bottom(Val::Px(3.0)),
                align_items: AlignItems::Center,
                overflow: Overflow::clip(),
                ..default()
            },
            ComboHead(source),
        ))
        .with_children(|row| {
            row.spawn((
                Text::new("filter: "),
                prefix_style,
                TextLayout::new_with_no_wrap(),
                Node {
                    display: Display::None,
                    flex_shrink: 0.0,
                    ..default()
                },
                ComboFilterPart::Prefix(source),
            ));
            spawn_text_field_viewport_with_extra(
                row,
                TextFieldBinding::ComboFilter(source),
                (Text::default(), value_style),
                |viewport| {
                    viewport.spawn((
                        Text::new("type to filter, scroll to browse"),
                        placeholder_style,
                        TextLayout::new_with_no_wrap(),
                        Node {
                            flex_shrink: 0.0,
                            ..default()
                        },
                        ComboFilterPart::Placeholder(source),
                    ));
                },
            );
        });
}

/// A hidden single-line text holding every option label, one per line, so
/// its laid-out width is the widest label's.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptionMeasure;

/// The floating chip that describes the hovered row of an open popup.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct ComboTip;

/// The tooltip's lines: the full label when it was cut short, then the
/// option's description.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComboTipText {
    Title,
    Body,
}

/// A hidden no-wrap text in `font`'s role, positioned out of the layout,
/// whose width the popup and trigger sizing read.
pub(crate) fn option_measure(font: impl Bundle) -> impl Bundle {
    (
        Text::default(),
        TextLayout::new_with_no_wrap(),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            ..default()
        },
        Visibility::Hidden,
        OptionMeasure,
        font,
    )
}

/// One pooled popup row: the selection pip, the full label in a clipped
/// viewport, and a muted dot when the option has a tooltip. `markers` name
/// the row for its owner's systems, `label` its text.
pub(crate) fn spawn_combo_row(
    parent: &mut ChildSpawnerCommands,
    row: ComboRow,
    markers: impl Bundle,
    label: impl Bundle,
    info: impl Bundle,
) {
    parent
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                min_width: Val::Px(0.0),
                height: Val::Px(COMBO_ROW_HEIGHT),
                padding: UiRect::horizontal(Val::Px(10.0)),
                column_gap: Val::Px(10.0),
                justify_content: JustifyContent::FlexStart,
                align_items: AlignItems::Center,
                overflow: Overflow::clip(),
                flex_shrink: 0.0,
                ..default()
            },
            HudKey::flat(),
            row,
            markers,
        ))
        .with_children(|key| {
            key.spawn((
                Node {
                    width: Val::Px(4.0),
                    height: Val::Px(4.0),
                    flex_shrink: 0.0,
                    ..default()
                },
                HudKeyPip,
            ));
            key.spawn((
                Node {
                    flex_grow: 1.0,
                    flex_basis: Val::Px(0.0),
                    min_width: Val::Px(0.0),
                    height: Val::Percent(100.0),
                    align_items: AlignItems::Center,
                    overflow: Overflow::clip(),
                    ..default()
                },
                ComboRowViewport(row),
            ))
            .with_child((
                Node {
                    flex_shrink: 0.0,
                    ..default()
                },
                Text::new(""),
                TextLayout::new_with_no_wrap(),
                HudKeyLabel,
                ComboRowLabel(row),
                label,
            ));
            key.spawn((
                Node {
                    display: Display::None,
                    width: Val::Px(4.0),
                    height: Val::Px(4.0),
                    flex_shrink: 0.0,
                    border_radius: BorderRadius::all(Val::Px(2.0)),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                PanelFill::InfoDot,
                info,
            ));
        });
}

/// The tooltip chip, spawned once at the window root above every popup.
pub(crate) fn spawn_combo_tip(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                max_width: Val::Px(TIP_MAX_WIDTH),
                padding: UiRect::axes(Val::Px(10.0), Val::Px(7.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(3.0),
                overflow: Overflow::clip(),
                ..default()
            },
            // Placed once laid out, so it never shows where it was last.
            Visibility::Hidden,
            Chassis::tip(),
            floating_drop_shadow(),
            GlobalZIndex(DROPDOWN_Z_INDEX + 1),
            // Takes the pointer over its pixels, as the popup does, so the
            // wheel and clicks there never reach the scene.
            Interaction::default(),
            FocusPolicy::Block,
            ComboTip,
        ))
        .with_children(|tip| {
            tip.spawn((
                Text::default(),
                MenuText::new(TextRole::Mono, MenuInk::PRIMARY),
                Node {
                    display: Display::None,
                    ..default()
                },
                ComboTipText::Title,
            ));
            tip.spawn((
                Text::default(),
                MenuText::body(MenuInk::SECONDARY),
                Node {
                    display: Display::None,
                    ..default()
                },
                ComboTipText::Body,
            ));
        });
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TipKey {
    ComboRow(ComboSource, usize, usize, String),
    ControlButton(String, u8, usize),
}

/// The row or control button under the pointer and how long it has been there.
#[derive(Default)]
pub(crate) struct TipDwell {
    key: Option<TipKey>,
    elapsed: f32,
}

/// What the tooltip shows for an option: the full label when the row cut it
/// short, and the description. `None` when it has neither.
pub fn tip_content(option: &ControlOption, clamped: bool) -> Option<(String, String)> {
    let detail = option
        .detail
        .as_deref()
        .unwrap_or_default()
        .trim()
        .to_owned();
    if detail.is_empty() && !clamped {
        return None;
    }
    let title = if clamped {
        option.label.clone()
    } else {
        String::new()
    };
    Some((title, detail))
}

#[derive(SystemParam)]
#[allow(clippy::type_complexity)]
pub struct ControlTipWidgets<'w, 's> {
    buttons: Query<
        'w,
        's,
        (
            &'static ControlWidgetButton,
            &'static Interaction,
            &'static ComputedNode,
            &'static UiGlobalTransform,
        ),
        (Without<ComboTip>, Without<ComboRow>),
    >,
    texts: Query<'w, 's, (&'static ControlWidgetText, &'static ComputedNode)>,
}

fn control_button_key(button: &ControlWidgetButton) -> Option<(u8, usize)> {
    match button.action {
        ControlAction::SelectOption(index) => Some((0, index)),
        ControlAction::ToggleDropdown => Some((1, 0)),
        ControlAction::ToggleChoice { .. } => Some((2, 0)),
        _ => None,
    }
}

type TipQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Node,
        &'static mut Visibility,
        &'static ComputedNode,
        &'static Interaction,
    ),
    (With<ComboTip>, Without<ComboTipText>),
>;
type TipTextQuery<'w, 's> =
    Query<'w, 's, (&'static ComboTipText, &'static mut Text, &'static mut Node), Without<ComboTip>>;

/// Shows the tooltip of the hovered open-popup row or control-panel option
/// button, and hides it when the popup closes, the list filters or scrolls,
/// or the pointer leaves.
#[allow(clippy::too_many_arguments)]
pub fn update_combo_tip(
    time: Option<Res<Time<Real>>>,
    control: Option<Res<ControlPanelState>>,
    menu: Option<Res<MenuCombobox>>,
    hud: Option<Res<HudVisibility>>,
    pause_menu: Option<Res<PauseMenuState>>,
    in_world: Option<Res<crate::DiscoverInWorld>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    rows: Query<(&ComboRow, &Interaction, &ComputedNode, &UiGlobalTransform)>,
    viewports: Query<(&ComboRowViewport, &ComputedNode)>,
    labels: Query<(&ComboRowLabel, &ComputedNode)>,
    popups: Query<(&ComboPopup, &ComputedNode, &UiGlobalTransform)>,
    control_widgets: ControlTipWidgets,
    mut tips: TipQuery,
    mut texts: TipTextQuery,
    mut dwell: Local<TipDwell>,
) {
    let menu_open = menu.as_deref().is_some_and(MenuCombobox::is_open);
    let hud_hidden = hud.as_deref().is_some_and(|hud| hud.hidden);
    let control_open = control
        .as_deref()
        .is_some_and(|state| state.pill_expanded && state.dropdown_active())
        && !hud_hidden;
    let source = if menu_open {
        Some(ComboSource::Menu)
    } else if control_open {
        Some(ComboSource::Control)
    } else {
        None
    };
    let list = |source: ComboSource| match source {
        ComboSource::Menu => menu.as_deref().map(|menu| menu.list.clone()),
        ComboSource::Control => control.as_deref().map(|state| state.combo_list().clone()),
    };
    let tip_owns_pointer = tips.iter().any(|(_, visibility, _, interaction)| {
        *visibility != Visibility::Hidden
            && matches!(*interaction, Interaction::Hovered | Interaction::Pressed)
    });
    let hovered = source.and_then(|source| {
        rows.iter()
            .find(|(row, interaction, ..)| {
                row.source == source && **interaction == Interaction::Hovered
            })
            .map(|(row, _, node, transform)| (*row, logical_rect(node, transform)))
            .or_else(|| {
                if !tip_owns_pointer {
                    return None;
                }
                let Some(TipKey::ComboRow(saved_source, saved_row, saved_start, saved_filter)) =
                    dwell.key.as_ref()
                else {
                    return None;
                };
                if *saved_source != source {
                    return None;
                }
                let current = list(source)?;
                if current.start() != *saved_start || current.filter() != saved_filter {
                    return None;
                }
                rows.iter()
                    .find(|(row, ..)| row.source == source && row.row == *saved_row)
                    .map(|(row, _, node, transform)| (*row, logical_rect(node, transform)))
            })
    });
    let option = |row: ComboRow| -> Option<ControlOption> {
        match row.source {
            ComboSource::Menu => menu.as_deref()?.row_option(row.row).cloned(),
            ComboSource::Control => control.as_deref()?.dropdown_option(row.row).cloned(),
        }
    };
    let clamped = |row: ComboRow| {
        let view = viewports
            .iter()
            .find(|(viewport, _)| viewport.0 == row)
            .map(|(_, node)| logical_width(node));
        let text = labels
            .iter()
            .find(|(label, _)| label.0 == row)
            .map(|(_, node)| logical_width(node));
        matches!((view, text), (Some(view), Some(text)) if view > 0.0 && text > view + 0.5)
    };
    let combo_content = hovered.and_then(|(row, rect)| {
        let option = option(row)?;
        let (title, body) = tip_content(&option, clamped(row))?;
        let list = list(row.source).unwrap_or_default();
        let anchor = popups
            .iter()
            .find(|(popup, ..)| popup.0 == row.source)
            .map(|(_, node, transform)| logical_rect(node, transform));
        Some((
            TipKey::ComboRow(row.source, row.row, list.start(), list.filter().to_owned()),
            anchor,
            rect,
            title,
            body,
        ))
    });

    let control_content = if source.is_none() && !hud_hidden {
        control
            .as_deref()
            .filter(|state| state.pill_expanded)
            .and_then(|state| {
                let hovered_button = control_widgets
                    .buttons
                    .iter()
                    .find(|(button, interaction, ..)| {
                        **interaction == Interaction::Hovered
                            && control_button_key(button).is_some()
                    })
                    .or_else(|| {
                        if !tip_owns_pointer {
                            return None;
                        }
                        let Some(TipKey::ControlButton(saved_id, saved_kind, saved_index)) =
                            dwell.key.as_ref()
                        else {
                            return None;
                        };
                        control_widgets.buttons.iter().find(|(button, ..)| {
                            button.control_id == *saved_id
                                && control_button_key(button) == Some((*saved_kind, *saved_index))
                        })
                    });
                let (button, _, node, transform) = hovered_button?;
                let (kind, index) = control_button_key(button)?;
                let option = state.hovered_button_option(&button.control_id, &button.action)?;
                let button_width = logical_width(node);
                let button_clamped = match button.action {
                    ControlAction::SelectOption(opt_index) => {
                        let available = (button_width - 16.0).max(0.0);
                        let text_width = control_widgets
                            .texts
                            .iter()
                            .find(|(text, _)| {
                                text.control_id == button.control_id
                                    && text.role == ControlTextRole::OptionLabel(opt_index)
                            })
                            .map(|(_, text_node)| logical_width(text_node));
                        option.label.chars().count() > 24
                            || text_width.is_some_and(|w| available > 0.0 && w > available + 0.5)
                    }
                    ControlAction::ToggleDropdown => {
                        let available = (button_width - TRIGGER_CHROME).max(0.0);
                        let text_width = control_widgets
                            .texts
                            .iter()
                            .find(|(text, _)| {
                                text.control_id == button.control_id
                                    && text.role == ControlTextRole::Value
                            })
                            .map(|(_, text_node)| logical_width(text_node));
                        text_width.is_some_and(|w| available > 0.0 && w > available + 0.5)
                    }
                    _ => false,
                };
                let (title, body) = tip_content(option, button_clamped)?;
                let rect = logical_rect(node, transform);
                Some((
                    TipKey::ControlButton(button.control_id.clone(), kind, index),
                    Some(rect),
                    rect,
                    title,
                    body,
                ))
            })
    } else {
        None
    };

    let Some((key, anchor, row_rect, title, body)) = combo_content.or(control_content) else {
        dwell.key = None;
        dwell.elapsed = 0.0;
        for (mut node, mut visibility, _, _) in &mut tips {
            set_field(&mut node, |node| &mut node.display, Display::None);
            set_field(&mut visibility, |visibility| visibility, Visibility::Hidden);
        }
        return;
    };
    if dwell.key.as_ref() != Some(&key) {
        dwell.key = Some(key);
        dwell.elapsed = 0.0;
    } else if let Some(time) = time.as_deref() {
        dwell.elapsed += time.delta_secs();
    }
    let shown = dwell.elapsed >= TIP_DWELL_SECS;
    // The lines go in first: a tip whose text changes now is laid out
    // with it only at the end of this frame.
    let mut retexted = false;
    if shown {
        for (part, mut text, mut node) in &mut texts {
            let value = match part {
                ComboTipText::Title => &title,
                ComboTipText::Body => &body,
            };
            set_field(
                &mut node,
                |node| &mut node.display,
                display_if(!value.is_empty()),
            );
            if text.0 != *value {
                text.0.clone_from(value);
                retexted = true;
            }
        }
    }
    let in_world_size = in_world
        .as_deref()
        .filter(|world| {
            crate::discover_in_world_active(
                Some(world),
                pause_menu.as_deref().unwrap_or(&PauseMenuState::default()),
            )
        })
        .map(|world| world.size);
    let bounds = match in_world_size {
        Some(size) => Some(combo_bounds(size.as_vec2())),
        None => windows
            .single()
            .ok()
            .map(|window| combo_bounds(window.resolution.size())),
    };
    for (mut node, mut visibility, computed, _) in &mut tips {
        // Laid out as it is now: shown in the last layout, with these lines.
        let laid_out = node.display == Display::Flex && !retexted && computed.size().y > 0.0;
        set_field(&mut node, |node| &mut node.display, display_if(shown));
        let placed = match (shown && laid_out, anchor, bounds) {
            (true, Some(anchor), Some(bounds)) => {
                let size = computed.size() * computed.inverse_scale_factor();
                let rect = tip_rect(anchor, row_rect, size, bounds);
                set_field(&mut node, |node| &mut node.left, Val::Px(rect.min.x));
                set_field(&mut node, |node| &mut node.top, Val::Px(rect.min.y));
                true
            }
            _ => false,
        };
        if let Some(bounds) = bounds {
            let (width, height) = tip_limits(bounds);
            set_field(&mut node, |node| &mut node.max_width, Val::Px(width));
            set_field(&mut node, |node| &mut node.max_height, Val::Px(height));
        }
        let next = if placed {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        set_field(&mut visibility, |visibility| visibility, next);
    }
}

/// The widest and tallest a tooltip gets inside `bounds`: never past the
/// frame's edges or down over the dock, however long its description.
pub fn tip_limits(bounds: Rect) -> (f32, f32) {
    (
        TIP_MAX_WIDTH.min(bounds.width()).max(0.0),
        bounds.height().max(0.0),
    )
}

// ---------------------------------------------------------------------------
// The menus' combobox
// ---------------------------------------------------------------------------

/// Which menu control opened the shared combobox: where its key is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComboOwner {
    /// The source form's type picker.
    SourceType,
    /// A visible field of the source form.
    SourceField(usize),
    /// A field of the open plugin's settings form.
    PluginField(usize),
    /// The Review workspace's "Save to" destination picker on Discover.
    DiscoverDestination,
    /// The Target workspace's overflow sampler picker on Discover.
    DiscoverSampler,
    /// The Settings > Display > Font picker.
    SettingsFont,
}

impl ComboOwner {
    /// The key that opens the combobox for this owner.
    fn opened_by(self, button: &ViewerUiButton) -> bool {
        match (self, *button) {
            (Self::SourceType, ViewerUiButton::SourceTypeOpen)
            | (Self::DiscoverDestination, ViewerUiButton::DiscoverDestinationOpen)
            | (Self::DiscoverSampler, ViewerUiButton::DiscoverSamplerOpen)
            | (Self::SettingsFont, ViewerUiButton::SettingsFontOpen) => true,
            (Self::SourceField(owner), ViewerUiButton::SourceFieldOpen(index))
            | (Self::PluginField(owner), ViewerUiButton::PluginFieldOpen(index)) => owner == index,
            _ => false,
        }
    }

    /// Whether this owner's screen is on show.
    fn on_screen(self, pause_menu: &PauseMenuState) -> bool {
        match self {
            Self::SourceType | Self::SourceField(_) => {
                pause_menu.catalog_options_open() || pause_menu.discovering()
            }
            Self::PluginField(_) => pause_menu.paused && pause_menu.screen == PauseScreen::Plugins,
            Self::DiscoverDestination | Self::DiscoverSampler => pause_menu.discovering(),
            Self::SettingsFont => pause_menu.paused && pause_menu.screen == PauseScreen::Settings,
        }
    }
}

/// Current combobox choices offered by the Discover screen, populated by
/// `discovery_panel` so [`close_stale_menu_combobox`] closes an open popup
/// whenever destinations or sampler options change under it.
#[derive(Resource, Default, Clone, Debug, PartialEq)]
pub struct DiscoverComboState {
    /// Current writable destination choices for [`ComboOwner::DiscoverDestination`].
    pub destination: Option<ComboChoices>,
    /// Current sampler choices for [`ComboOwner::DiscoverSampler`].
    pub sampler: Option<ComboChoices>,
}

/// What a menu choice offers its combobox.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComboChoices {
    /// Names the field apart from its place in the form: the form it belongs
    /// to (the source type or plugin) and the field's id. A form refreshed
    /// under an open list can put another field in the same place.
    pub identity: String,
    /// The choice's name.
    pub title: String,
    /// The options, in order.
    pub options: Vec<ControlOption>,
    /// The value the field holds.
    pub selected: String,
    /// Option values shown as disabled (non-selectable, tooltip still active).
    pub disabled: Vec<String>,
}

/// The one combobox popup the menus share: which control opened it, what
/// that control offered, and the list's filter and scroll.
#[derive(Resource, Default, Debug)]
pub struct MenuCombobox {
    owner: Option<ComboOwner>,
    choices: ComboChoices,
    list: ComboList,
    /// The value each row shows, as last drawn: a press on a row picks what
    /// it showed, even when the wheel or the filter moved the list since.
    shown: Vec<Option<String>>,
    /// Counts openings, so a list opened again is laid out again before it
    /// shows.
    opened: u64,
}

impl MenuCombobox {
    /// Whether the popup is open.
    pub fn is_open(&self) -> bool {
        self.owner.is_some()
    }

    /// The control that opened it.
    pub fn owner(&self) -> Option<ComboOwner> {
        self.owner
    }

    /// Closes the popup. `Escape` calls this before anything else.
    pub fn close(&mut self) {
        self.owner = None;
        self.choices = ComboChoices::default();
        self.list.reset();
        self.shown.clear();
    }

    /// Opens the popup for `owner` with what it offers, or closes it when
    /// `owner` has it open.
    pub fn toggle(&mut self, owner: ComboOwner, choices: ComboChoices) {
        if self.owner == Some(owner) {
            self.close();
            return;
        }
        self.owner = Some(owner);
        self.choices = choices;
        self.opened += 1;
        self.list.reset();
        self.list
            .center_on(&self.choices.options, Some(&self.choices.selected));
        self.mark_shown();
    }

    /// Whether `current`, what the owner offers now, is still what the open
    /// list was opened with: the same field with the same options.
    pub fn still_offered(&self, current: Option<&ComboChoices>) -> bool {
        current.is_some_and(|current| {
            current.identity == self.choices.identity
                && current.options == self.choices.options
                && current.disabled == self.choices.disabled
        })
    }

    /// Whether option `value` is disabled in the currently open popup.
    pub fn is_option_disabled(&self, value: &str) -> bool {
        self.choices.disabled.iter().any(|d| d == value)
    }

    /// The options.
    pub fn options(&self) -> &[ControlOption] {
        &self.choices.options
    }

    /// The value the control holds.
    pub fn selected(&self) -> &str {
        &self.choices.selected
    }

    /// The filter and scroll.
    pub fn list(&self) -> &ComboList {
        &self.list
    }

    /// Mutable access to the filter and scroll.
    pub(crate) fn list_mut(&mut self) -> &mut ComboList {
        &mut self.list
    }

    /// The option on visible row `row`, as the list stands now.
    pub fn row_option(&self, row: usize) -> Option<&ControlOption> {
        self.list.row(&self.choices.options, row)
    }

    /// Records what each row shows, when the rows are drawn.
    fn mark_shown(&mut self) {
        let shown: Vec<Option<String>> = (0..COMBO_VISIBLE_ROWS)
            .map(|row| self.row_option(row).map(|option| option.value.clone()))
            .collect();
        if self.shown != shown {
            self.shown = shown;
        }
    }

    /// Picks the option visible row `row` showed and closes: the owner and
    /// the picked value, for the owner's screen to apply. Disabled options
    /// cannot be picked and leave the popup open.
    pub fn pick(&mut self, row: usize) -> Option<(ComboOwner, String)> {
        let owner = self.owner?;
        let value = self.shown.get(row).cloned().flatten()?;
        if self.is_option_disabled(&value) {
            return None;
        }
        self.close();
        Some((owner, value))
    }

    /// Types `character` into the filter.
    pub fn push_char(&mut self, character: char) {
        if self.is_open() {
            self.list.push_char(character);
        }
    }

    /// Deletes the filter's last character.
    pub fn pop_char(&mut self) {
        if self.is_open() {
            self.list.pop_char();
        }
    }

    /// Scrolls the list.
    pub fn scroll(&mut self, rows: i32) {
        self.list.scroll(rows, &self.choices.options);
    }

    /// The popup's heading line.
    pub fn heading_text(&self) -> String {
        self.list
            .heading(&self.choices.title, &self.choices.options)
    }

    /// The popup's two title lines.
    pub fn title_text(&self) -> String {
        self.list.title(&self.choices.title, &self.choices.options)
    }
}

/// The full-window layer under the menus' open combobox: a click beside the
/// popup lands here, closes the list, and reaches no key or scene under it.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct ComboScrim;

/// The shared popup the menus' comboboxes open, spawned once at the window
/// root above the menus, with the scrim under it.
pub(crate) fn spawn_menu_combobox(parent: &mut ChildSpawnerCommands) {
    parent.spawn((
        Node {
            display: Display::None,
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        },
        GlobalZIndex(SCRIM_Z_INDEX),
        Button,
        Interaction::default(),
        FocusPolicy::Block,
        ComboScrim,
    ));
    parent
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                width: Val::Px(DROPDOWN_MIN_WIDTH),
                padding: UiRect::all(Val::Px(8.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(3.0),
                overflow: Overflow::clip(),
                ..default()
            },
            // Shown once laid out at its real size, so it opens in place.
            Visibility::Hidden,
            // Opaque, like the control panel's: Bevy UI cannot blur what is
            // behind it, so the menu would show through the options.
            Chassis::panel().with_chamfer(None).with_glow(false),
            floating_drop_shadow(),
            GlobalZIndex(DROPDOWN_Z_INDEX),
            ViewerUiPanel::MenuCombobox,
            ComboPopup(ComboSource::Menu),
            Interaction::default(),
            FocusPolicy::Block,
        ))
        .with_children(|popup| {
            popup.spawn((
                Text::default(),
                MenuText::new(TextRole::Label, MenuInk::SECONDARY),
                Node {
                    margin: UiRect::new(Val::Px(4.0), Val::Px(4.0), Val::Px(2.0), Val::Px(1.0)),
                    ..default()
                },
                ViewerUiText::MenuComboTitle,
                ComboHead(ComboSource::Menu),
            ));
            spawn_combo_filter_row(
                popup,
                ComboSource::Menu,
                MenuText::new(TextRole::Label, MenuInk::SECONDARY),
                MenuText::new(TextRole::Label, MenuInk::PRIMARY),
                MenuText::new(TextRole::Label, MenuInk::SECONDARY),
            );
            popup.spawn(option_measure((
                MenuText::font_only(TextRole::Control),
                ComboSource::Menu,
            )));
            for row in 0..COMBO_VISIBLE_ROWS {
                let combo_row = ComboRow {
                    source: ComboSource::Menu,
                    row,
                };
                spawn_combo_row(
                    popup,
                    combo_row,
                    (
                        ViewerUiButton::MenuComboOption(row),
                        ViewerUiPanel::MenuComboOption(row),
                    ),
                    ViewerUiText::MenuComboOption(row),
                    ViewerUiPanel::MenuComboOptionInfo(row),
                );
            }
        });
}

/// While the menus' combobox is open, typing filters it, the wheel
/// scrolls it, and a click anywhere but on it closes it: on the scrim, or
/// on anything drawn above the scrim but beside the popup.
#[allow(clippy::too_many_arguments)]
pub fn handle_menu_combobox_input(
    mut combo: ResMut<MenuCombobox>,
    mut text_input: TextShortcutInput,
    mut wheel: MessageReader<MouseWheel>,
    mouse: Option<Res<ButtonInput<MouseButton>>>,
    pause_menu: Option<Res<PauseMenuState>>,
    in_world: Option<Res<crate::DiscoverInWorld>>,
    discover_pointer: Option<Res<crate::DiscoverUiPointer>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    popups: Query<(&ComboPopup, &ComputedNode, &UiGlobalTransform)>,
    anchors: Query<(&ViewerUiButton, &ComputedNode, &UiGlobalTransform)>,
    scrims: Query<&Interaction, With<ComboScrim>>,
    mut accumulated: Local<f32>,
) {
    let events = text_input.drain_events();
    if !combo.is_open() || text_input.capturing_binding() {
        text_input.observe_inactive(&events);
        wheel.clear();
        *accumulated = 0.0;
        return;
    }
    let clicked = mouse
        .as_deref()
        .is_some_and(|mouse| mouse.just_pressed(MouseButton::Left));
    // The scrim lies over the key that opened the list too, so a click on
    // that key closes it here: the key itself never sees the press.
    let on_scrim = scrims
        .iter()
        .any(|interaction| *interaction == Interaction::Pressed);
    let cursor = crate::interface_cursor_position(
        &windows,
        in_world.as_deref(),
        discover_pointer.as_deref(),
        pause_menu.as_deref().unwrap_or(&PauseMenuState::default()),
    );
    let beside = match (cursor, combo.owner()) {
        (Some(cursor), Some(owner)) => {
            let on_popup = popups.iter().any(|(popup, node, transform)| {
                popup.0 == ComboSource::Menu && logical_rect(node, transform).contains(cursor)
            });
            // The press that opened the list is on its key, this frame.
            let on_key = anchors.iter().any(|(button, node, transform)| {
                owner.opened_by(button) && logical_rect(node, transform).contains(cursor)
            });
            !on_popup && !on_key
        }
        _ => false,
    };
    if clicked && (on_scrim || beside) {
        combo.close();
        text_input.observe_inactive(&events);
        wheel.clear();
        *accumulated = 0.0;
        return;
    }
    for event in &events {
        if let TextKeyOutcome::Edited { text_changed: true } =
            text_input.dispatch(combo.list.filter_buffer_mut(), event)
        {
            combo.list.reset_scroll();
        }
    }
    for event in wheel.read() {
        *accumulated += match event.unit {
            MouseScrollUnit::Line => event.y,
            MouseScrollUnit::Pixel => event.y / WHEEL_PIXELS_PER_ROW,
        };
    }
    let rows = accumulated.trunc() as i32;
    if rows != 0 {
        *accumulated -= rows as f32;
        combo.scroll(-rows);
    }
}

/// Closes the menus' combobox when the field that opened it is gone, is
/// now another field, or offers other options: a schema or plugin refresh
/// under the open list. A form not in the app is not judged.
pub fn close_stale_menu_combobox(
    mut combo: ResMut<MenuCombobox>,
    sources: Option<Res<SourcesForm>>,
    plugins: Option<Res<PluginsPanel>>,
    discover: Option<Res<DiscoverComboState>>,
    font_settings: Option<Res<FontSettings>>,
    hud_fonts: Option<Res<HudFonts>>,
    theme: Option<Res<HudTheme>>,
) {
    let Some(owner) = combo.owner() else {
        return;
    };
    let current = match owner {
        ComboOwner::SourceType => sources.as_deref().map(|form| Some(form.type_choices())),
        ComboOwner::SourceField(index) => sources.as_deref().map(|form| form.field_choices(index)),
        ComboOwner::PluginField(index) => {
            plugins.as_deref().map(|panel| panel.field_choices(index))
        }
        ComboOwner::DiscoverDestination => {
            discover.as_deref().map(|state| state.destination.clone())
        }
        ComboOwner::DiscoverSampler => discover.as_deref().map(|state| state.sampler.clone()),
        ComboOwner::SettingsFont => match (
            font_settings.as_deref(),
            hud_fonts.as_deref(),
            theme.as_deref(),
        ) {
            (Some(settings), Some(fonts), Some(theme)) => {
                Some(Some(fonts.font_choices(settings, theme)))
            }
            _ => None,
        },
    };
    if let Some(current) = current {
        if !combo.still_offered(current.as_ref()) {
            combo.close();
        }
    }
}

type MeasureTextQuery<'w, 's> = Query<
    'w,
    's,
    (&'static ComboSource, &'static mut Text),
    (With<OptionMeasure>, Without<ViewerUiText>),
>;
type MenuPopupQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Node,
        &'static mut Visibility,
        &'static ViewerUiPanel,
        &'static ComputedNode,
    ),
    (Without<OptionMeasure>, Without<ComboScrim>),
>;
type ScrimQuery<'w, 's> =
    Query<'w, 's, &'static mut Node, (With<ComboScrim>, Without<ViewerUiPanel>)>;

/// Which opening and laid-out geometry `(opening, width_bits, visible_rows)`
/// the menus' combobox last settled on before revealing.
#[derive(Default)]
#[doc(hidden)]
pub struct PopupReveal {
    layout: Option<(u64, u32, usize)>,
    revealed: Option<u64>,
}

/// Shows the menus' combobox under the key that opened it, sized to its
/// widest option, and fills in its rows; closes it when that key's screen
/// or the key itself is gone. A list just opened is laid out once, hidden,
/// so it first shows at its real size and place.
#[allow(clippy::too_many_arguments)]
pub fn update_menu_combobox(
    mut combo: ResMut<MenuCombobox>,
    pause_menu: Option<Res<PauseMenuState>>,
    in_world: Option<Res<crate::DiscoverInWorld>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    anchors: Query<(&ViewerUiButton, &ComputedNode, &UiGlobalTransform)>,
    measures: Query<(&ComboSource, &ComputedNode), With<OptionMeasure>>,
    mut measure_texts: MeasureTextQuery,
    mut panels: MenuPopupQuery,
    mut scrims: ScrimQuery,
    mut texts: Query<(&ViewerUiText, &mut Text), Without<OptionMeasure>>,
    mut keys: Query<(&ViewerUiButton, &mut HudKey), With<ComboRow>>,
    mut reveal: Local<PopupReveal>,
) {
    if let Some(owner) = combo.owner() {
        let on_screen = pause_menu
            .as_deref()
            .is_none_or(|pause_menu| owner.on_screen(pause_menu));
        let anchored = anchors
            .iter()
            .any(|(button, node, _)| owner.opened_by(button) && node.size().x > 0.0);
        if !on_screen || !anchored {
            combo.close();
        }
    }
    let open = combo.is_open();
    let opening = open.then_some(combo.opened);
    if reveal.revealed != opening {
        reveal.revealed = None;
    }
    let visible_rows = if open {
        (0..COMBO_VISIBLE_ROWS)
            .filter(|&row| combo.row_option(row).is_some())
            .count()
    } else {
        0
    };
    for mut node in &mut scrims {
        set_field(&mut node, |node| &mut node.display, display_if(open));
    }
    let anchor = combo.owner().and_then(|owner| {
        anchors
            .iter()
            // The shared source form has an anchor on each screen.
            .filter(|(button, ..)| owner.opened_by(button))
            .max_by_key(|(_, node, _)| node.size().min_element() > 0.0)
            .map(|(_, node, transform)| logical_rect(node, transform))
    });
    let widest = measures
        .iter()
        .find(|(source, _)| **source == ComboSource::Menu)
        .map_or(0.0, |(_, node)| logical_width(node));
    let measured = widest > 0.0 || combo.options().iter().all(|o| o.label.is_empty());
    let in_world_size = in_world
        .as_deref()
        .filter(|world| {
            crate::discover_in_world_active(
                Some(world),
                pause_menu.as_deref().unwrap_or(&PauseMenuState::default()),
            )
        })
        .map(|world| world.size);
    let bounds = match in_world_size {
        Some(size) => Some(combo_bounds(size.as_vec2())),
        None => windows
            .single()
            .ok()
            .map(|window| combo_bounds(window.resolution.size())),
    };
    let mut next_layout = None;
    for (mut node, mut visibility, panel, computed) in &mut panels {
        match *panel {
            ViewerUiPanel::MenuCombobox => {
                set_field(&mut node, |node| &mut node.display, display_if(open));
                let height = computed.size().y * computed.inverse_scale_factor();
                let mut placed = false;
                if let (true, Some(anchor), Some(bounds), Some(id)) =
                    (open, anchor, bounds, opening)
                {
                    let width = popup_width(anchor.width(), widest, bounds.width());
                    let current_layout = measured.then_some((id, width.to_bits(), visible_rows));
                    let settled = current_layout.is_some() && reveal.layout == current_layout;
                    next_layout = current_layout;
                    let rect = popup_rect(anchor, Vec2::new(width, height), bounds);
                    set_field(&mut node, |node| &mut node.width, Val::Px(rect.width()));
                    set_field(&mut node, |node| &mut node.left, Val::Px(rect.min.x));
                    set_field(&mut node, |node| &mut node.top, Val::Px(rect.min.y));
                    set_field(
                        &mut node,
                        |node| &mut node.max_height,
                        Val::Px(bounds.height()),
                    );
                    if height > 0.0 && (reveal.revealed == Some(id) || settled) {
                        placed = true;
                        reveal.revealed = Some(id);
                    }
                }
                let next = if placed {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
                set_field(&mut visibility, |visibility| visibility, next);
            }
            ViewerUiPanel::MenuComboOption(row) => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(open && combo.row_option(row).is_some()),
                );
            }
            ViewerUiPanel::MenuComboOptionInfo(row) => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(open && combo.row_option(row).is_some_and(has_detail)),
                );
            }
            _ => {}
        }
    }
    reveal.layout = next_layout;
    if !open {
        return;
    }
    for (source, mut text) in &mut measure_texts {
        if *source == ComboSource::Menu {
            let value = measure_text(combo.options());
            if text.0 != value {
                text.0 = value;
            }
        }
    }
    for (kind, mut text) in &mut texts {
        let value = match *kind {
            ViewerUiText::MenuComboTitle => combo.heading_text(),
            ViewerUiText::MenuComboOption(row) => combo
                .row_option(row)
                .map(|option| option.label.clone())
                .unwrap_or_default(),
            _ => continue,
        };
        if text.0 != value {
            text.0 = value;
        }
    }
    // Read through a plain borrow first: an unchanged list stays unchanged.
    let stale = (0..COMBO_VISIBLE_ROWS).any(|row| {
        combo.shown.get(row).cloned().flatten()
            != combo.row_option(row).map(|option| option.value.clone())
    });
    if stale {
        combo.mark_shown();
    }
    for (button, mut key) in &mut keys {
        if let ViewerUiButton::MenuComboOption(row) = *button {
            let opt = combo.row_option(row);
            let selected = opt.is_some_and(|option| option.value == combo.selected());
            let disabled = opt.is_some_and(|option| combo.is_option_disabled(&option.value));
            let next = key.with_selected(selected).with_disabled(disabled);
            key.set_if_neq(next);
        }
    }
}

/// Shows each open popup's heading and filter lines only when its list needs
/// them.
fn show_combo_heads(
    menu: Res<MenuCombobox>,
    control: Option<Res<ControlPanelState>>,
    mut heads: Query<(&ComboHead, &mut Node)>,
) {
    for (head, mut node) in &mut heads {
        let shown = match head.0 {
            ComboSource::Menu => menu.list.shows_head(&menu.choices.options),
            ComboSource::Control => control
                .as_deref()
                .is_some_and(ControlPanelState::dropdown_shows_head),
        };
        set_field(&mut node, |node| &mut node.display, display_if(shown));
    }
}

/// Registers the menus' combobox and the popups' tooltip.
pub struct ComboboxPlugin;

impl Plugin for ComboboxPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<MenuCombobox>()
            .init_resource::<DiscoverComboState>()
            .add_systems(
                Update,
                (
                    handle_menu_combobox_input,
                    close_stale_menu_combobox,
                    update_menu_combobox,
                    show_combo_heads.after(crate::handle_control_buttons),
                    update_combo_tip,
                )
                    .chain()
                    // Presses on rows resolve first, against the rows as drawn,
                    // before the wheel or typing moves the list this frame.
                    .after(crate::handle_start_menu_buttons)
                    .after(crate::handle_font_settings_buttons)
                    .after(crate::plugins_panel::handle_plugins_buttons),
            );
    }
}

// ---------------------------------------------------------------------------
// Menu choice parts
// ---------------------------------------------------------------------------

/// The markers one choice's parts carry in a menu form.
pub(crate) struct ChoiceKeys<'a> {
    /// The key of option or switch `index`.
    pub pick: &'a dyn Fn(usize) -> ViewerUiButton,
    /// The combobox key.
    pub open: ViewerUiButton,
    /// The panel of each part.
    pub part: &'a dyn Fn(FieldPart) -> ViewerUiPanel,
    /// The label of segment `index`.
    pub option_text: &'a dyn Fn(usize) -> ViewerUiText,
    /// The checkbox's label, and the combobox key's value.
    pub choice_text: ViewerUiText,
}

/// The switch, two-segment and combobox parts of a menu choice, each hidden
/// until the form shows it. The well and steppers, which text and numbers
/// share, are their owner's.
pub(crate) fn spawn_choice_parts(controls: &mut ChildSpawnerCommands, keys: &ChoiceKeys) {
    controls
        .spawn((
            Node {
                display: Display::None,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            },
            (keys.part)(FieldPart::Check),
        ))
        .with_children(|check| {
            check.spawn((
                Button,
                Node {
                    width: Val::Px(crate::menu_style::TOGGLE_SIZE.x),
                    height: Val::Px(crate::menu_style::TOGGLE_SIZE.y),
                    flex_shrink: 0.0,
                    ..default()
                },
                HudToggle::default(),
                (keys.pick)(0),
            ));
            check.spawn((
                Text::default(),
                MenuText::body(MenuInk::PRIMARY),
                keys.choice_text,
            ));
        });
    controls
        .spawn((
            Node {
                display: Display::None,
                min_width: Val::Px(180.0),
                padding: UiRect::all(Val::Px(3.0)),
                column_gap: Val::Px(2.0),
                ..default()
            },
            HudSegmented::default(),
            (keys.part)(FieldPart::Segments),
        ))
        .with_children(|track| {
            for index in 0..2 {
                track
                    .spawn((
                        Button,
                        Node {
                            flex_grow: 1.0,
                            flex_basis: Val::Px(0.0),
                            height: Val::Px(SMALL_KEY_HEIGHT - 2.0),
                            padding: UiRect::horizontal(Val::Px(10.0)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        HudKey::flat(),
                        (keys.pick)(index),
                    ))
                    .with_child((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        HudKeyLabel,
                        (keys.option_text)(index),
                    ));
            }
        });
    controls
        .spawn((
            Button,
            Node {
                display: Display::None,
                min_width: Val::Px(180.0),
                max_width: Val::Px(360.0),
                height: Val::Px(SMALL_KEY_HEIGHT),
                padding: UiRect::horizontal(Val::Px(12.0)),
                column_gap: Val::Px(8.0),
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                overflow: Overflow::clip(),
                flex_shrink: 0.0,
                ..default()
            },
            HudKey::raised(),
            keys.open,
            (keys.part)(FieldPart::Combo),
        ))
        .with_children(|key| {
            key.spawn(Node {
                flex_grow: 1.0,
                min_width: Val::Px(0.0),
                overflow: Overflow::clip(),
                align_items: AlignItems::Center,
                ..default()
            })
            .with_child((
                Text::default(),
                TextLayout::new_with_no_wrap(),
                HudKeyLabel,
                keys.choice_text,
            ));
            key.spawn((
                ImageNode::new(HudIcon::ChevronDown.handle()),
                Node {
                    width: Val::Px(12.0),
                    height: Val::Px(12.0),
                    flex_shrink: 0.0,
                    ..default()
                },
                HudKeyLabel,
            ));
        });
}

/// Whether a menu key takes presses, and whether it shows as selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KeyState {
    pub enabled: bool,
    pub active: bool,
}

impl KeyState {
    pub(crate) const fn enabled(enabled: bool) -> Self {
        Self {
            enabled,
            active: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn option(value: &str, label: &str, detail: Option<&str>) -> ControlOption {
        ControlOption {
            value: value.to_owned(),
            label: label.to_owned(),
            detail: detail.map(str::to_owned),
        }
    }

    fn options(count: usize) -> Vec<ControlOption> {
        (0..count)
            .map(|index| option(&format!("v{index}"), &format!("Option {index}"), None))
            .collect()
    }

    fn choices(title: &str, options: Vec<ControlOption>, selected: &str) -> ComboChoices {
        ComboChoices {
            identity: format!("test:{title}"),
            title: title.to_owned(),
            options,
            selected: selected.to_owned(),
            disabled: Vec::new(),
        }
    }

    fn choice_field(count: usize, saved: &str) -> ConfigField {
        ConfigField {
            id: "pick".to_owned(),
            label: "Pick".to_owned(),
            detail: String::new(),
            placeholder: None,
            kind: FieldKind::Choice(options(count)),
            disabled: false,
            submit_on_enter: false,
            saved: ControlValue::Text(saved.to_owned()),
        }
    }

    #[test]
    fn the_form_follows_the_option_count() {
        assert_eq!(choice_form(0, false), ChoiceForm::Unavailable);
        assert_eq!(choice_form(0, true), ChoiceForm::Unavailable);
        assert_eq!(
            choice_form(1, true),
            ChoiceForm::Checkbox { clearable: true }
        );
        assert_eq!(
            choice_form(1, false),
            ChoiceForm::Checkbox { clearable: false }
        );
        assert_eq!(choice_form(2, false), ChoiceForm::Toggle);
        assert_eq!(choice_form(3, false), ChoiceForm::Combobox);
        assert_eq!(choice_form(40, true), ChoiceForm::Combobox);
    }

    #[test]
    fn a_field_shows_exactly_the_parts_its_form_uses() {
        let parts = [
            FieldPart::Well,
            FieldPart::Steps,
            FieldPart::Check,
            FieldPart::Segments,
            FieldPart::Combo,
        ];
        let shown = |form: FieldForm| -> Vec<FieldPart> {
            parts.into_iter().filter(|&part| form.shows(part)).collect()
        };
        assert_eq!(shown(FieldForm::Text), [FieldPart::Well]);
        assert_eq!(
            shown(FieldForm::Number),
            [FieldPart::Well, FieldPart::Steps]
        );
        assert_eq!(shown(FieldForm::Switch), [FieldPart::Check]);
        assert_eq!(
            shown(FieldForm::Choice(ChoiceForm::Unavailable)),
            [FieldPart::Well]
        );
        assert_eq!(
            shown(FieldForm::Choice(ChoiceForm::Checkbox { clearable: false })),
            [FieldPart::Check]
        );
        assert_eq!(
            shown(FieldForm::Choice(ChoiceForm::Toggle)),
            [FieldPart::Segments]
        );
        assert_eq!(
            shown(FieldForm::Choice(ChoiceForm::Combobox)),
            [FieldPart::Combo]
        );
    }

    #[test]
    fn a_clearable_checkbox_turns_its_option_on_and_off() {
        let field = choice_field(1, "");
        assert_eq!(
            field_form(&field),
            FieldForm::Choice(ChoiceForm::Checkbox { clearable: true })
        );
        let empty = ControlValue::Text(String::new());
        let on = choice_press(&field, &empty, 0).unwrap();
        assert_eq!(on, ControlValue::Text("v0".to_owned()));
        assert!(choice_active(&field, &on, 0));
        assert!(!choice_active(&field, &empty, 0));
        assert_eq!(choice_press(&field, &on, 0), Some(empty));
        assert!(choice_key_enabled(&field, 0));
    }

    #[test]
    fn a_required_single_option_shows_checked_and_takes_no_press() {
        let field = choice_field(1, "v0");
        let held = ControlValue::Text("v0".to_owned());
        assert_eq!(
            field_form(&field),
            FieldForm::Choice(ChoiceForm::Checkbox { clearable: false })
        );
        assert_eq!(choice_press(&field, &held, 0), None);
        assert!(choice_active(&field, &held, 0));
        assert!(!choice_key_enabled(&field, 0));
    }

    #[test]
    fn two_options_pick_by_segment_and_more_by_list() {
        let field = choice_field(2, "v0");
        let held = ControlValue::Text("v0".to_owned());
        assert_eq!(
            choice_press(&field, &held, 1),
            Some(ControlValue::Text("v1".to_owned()))
        );
        assert!(choice_active(&field, &held, 0));
        assert!(!choice_active(&field, &held, 1));
        assert_eq!(choice_press(&field, &held, 2), None);
        let field = choice_field(5, "v0");
        assert_eq!(field_form(&field), FieldForm::Choice(ChoiceForm::Combobox));
        assert_eq!(
            choice_press(&field, &held, 4),
            Some(ControlValue::Text("v4".to_owned()))
        );
        let none = choice_field(0, "");
        assert_eq!(choice_press(&none, &held, 0), None);
        assert!(!choice_key_enabled(&none, 0));
    }

    #[test]
    fn a_disabled_field_takes_no_choice_press() {
        let mut field = choice_field(2, "v0");
        field.disabled = true;
        assert!(!choice_key_enabled(&field, 0));
    }

    #[test]
    fn combo_list_filters_scrolls_and_labels_its_range() {
        let options = options(20);
        let mut list = ComboList::default();
        assert_eq!(list.range_label(&options), "1-9 of 20");
        list.scroll(5, &options);
        assert_eq!(list.start(), 5);
        assert_eq!(list.row(&options, 0).unwrap().value, "v5");
        list.scroll(100, &options);
        assert_eq!(list.start(), 11, "stops with the last row at the bottom");
        assert_eq!(list.range_label(&options), "12-20 of 20");
        list.scroll(-100, &options);
        assert_eq!(list.start(), 0);
        assert!(list.row(&options, COMBO_VISIBLE_ROWS).is_none());

        list.scroll(3, &options);
        list.push_char('1');
        assert_eq!(list.start(), 0, "typing returns to the top");
        let labels: Vec<_> = list
            .filtered(&options)
            .iter()
            .map(|option| option.value.as_str())
            .collect();
        assert_eq!(
            labels,
            ["v1", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19"]
        );
        list.push_char('9');
        assert_eq!(list.filtered(&options).len(), 1);
        list.pop_char();
        list.pop_char();
        // No label holds "v1": these match by value.
        list.push_char('v');
        list.push_char('1');
        assert_eq!(list.filtered(&options).len(), 11, "matches values too");
        list.pop_char();
        list.pop_char();
        assert_eq!(list.filtered(&options).len(), 20);
        assert!(list
            .title("Shape", &options)
            .ends_with("type to filter, scroll to browse"));
        list.push_char('z');
        assert_eq!(list.range_label(&options), "0 of 0");
        assert!(list.title("Shape", &options).ends_with("filter: z_"));
    }

    #[test]
    fn combo_list_centers_the_selection() {
        let options = options(30);
        let mut list = ComboList::default();
        list.center_on(&options, Some("v15"));
        assert_eq!(list.start(), 15 - COMBO_VISIBLE_ROWS / 2);
        list.center_on(&options, Some("v29"));
        assert_eq!(list.start(), 30 - COMBO_VISIBLE_ROWS);
        list.center_on(&options, Some("missing"));
        assert_eq!(list.start(), 0);
    }

    #[test]
    fn the_filter_has_a_length_limit() {
        let mut list = ComboList::default();
        for _ in 0..100 {
            list.push_char('a');
        }
        assert_eq!(list.filter().chars().count(), COMBO_FILTER_MAX_CHARS);
    }

    #[test]
    fn popup_width_fits_the_widest_label_within_the_room() {
        assert_eq!(popup_width(100.0, 50.0, 1000.0), DROPDOWN_MIN_WIDTH);
        assert_eq!(popup_width(400.0, 50.0, 1000.0), 400.0);
        assert_eq!(popup_width(100.0, 300.0, 1000.0), 300.0 + COMBO_ROW_CHROME);
        assert_eq!(popup_width(100.0, 3000.0, 900.0), 900.0);
        assert_eq!(
            popup_width(100.0, 50.0, 200.0),
            200.0,
            "never wider than the room"
        );
    }

    #[test]
    fn trigger_width_tracks_the_widest_label_within_its_container() {
        assert_eq!(trigger_min_width(10.0, 500.0), TRIGGER_MIN_WIDTH);
        assert_eq!(trigger_min_width(120.0, 500.0), 120.0 + TRIGGER_CHROME);
        assert_eq!(trigger_min_width(900.0, 500.0), 500.0);
        assert_eq!(trigger_min_width(900.0, 40.0), TRIGGER_MIN_WIDTH);
    }

    #[test]
    fn a_popup_opens_below_shifts_left_and_flips_above_when_only_that_fits() {
        let bounds = Rect::new(18.0, 18.0, 1262.0, 600.0);
        let anchor = Rect::new(100.0, 100.0, 220.0, 128.0);
        let below = popup_rect(anchor, Vec2::new(300.0, 200.0), bounds);
        assert_eq!(below.min, Vec2::new(100.0, 128.0 + DROPDOWN_GAP));
        assert_eq!(below.width(), 300.0);

        let near_right = Rect::new(1100.0, 100.0, 1220.0, 128.0);
        let shifted = popup_rect(near_right, Vec2::new(300.0, 200.0), bounds);
        assert_eq!(shifted.max.x, bounds.max.x);

        let near_bottom = Rect::new(100.0, 500.0, 220.0, 528.0);
        let above = popup_rect(near_bottom, Vec2::new(300.0, 200.0), bounds);
        assert_eq!(above.max.y, 500.0 - DROPDOWN_GAP);

        let huge = popup_rect(near_bottom, Vec2::new(5000.0, 5000.0), bounds);
        assert!(huge.min.x >= bounds.min.x && huge.max.x <= bounds.max.x);
        assert!(huge.min.y >= bounds.min.y);
    }

    #[test]
    fn a_tip_sits_right_of_the_popup_and_flips_left_at_the_frame_edge() {
        let bounds = Rect::new(18.0, 18.0, 1262.0, 600.0);
        let popup = Rect::new(100.0, 100.0, 400.0, 400.0);
        let row = Rect::new(108.0, 160.0, 392.0, 188.0);
        let tip = Vec2::new(240.0, 60.0);
        let right = tip_rect(popup, row, tip, bounds);
        assert_eq!(right.min, Vec2::new(400.0 + TIP_GAP, 160.0));
        assert_eq!(right.size(), tip);

        let popup = Rect::new(900.0, 100.0, 1200.0, 400.0);
        let row = Rect::new(908.0, 160.0, 1192.0, 188.0);
        let left = tip_rect(popup, row, tip, bounds);
        assert_eq!(left.max.x, 900.0 - TIP_GAP);

        let low_row = Rect::new(908.0, 580.0, 1192.0, 608.0);
        let clamped = tip_rect(popup, low_row, tip, bounds);
        assert_eq!(clamped.max.y, bounds.max.y, "kept above the dock");

        let wide = Rect::new(20.0, 100.0, 1250.0, 400.0);
        let squeezed = tip_rect(wide, row, tip, bounds);
        assert!(squeezed.min.x >= bounds.min.x && squeezed.max.x <= bounds.max.x);
    }

    #[test]
    fn combo_bounds_stay_inside_the_frame_and_above_the_dock() {
        let window = Vec2::new(1920.0, 1080.0);
        let bounds = combo_bounds(window);
        let frame = hud_safe_frame(window);
        assert_eq!(bounds.min.x, frame.min.x + HUD_INSET);
        assert_eq!(bounds.max.x, frame.max.x - HUD_INSET);
        assert_eq!(bounds.max.y, hud_dock_rect(window).min.y - HUD_GAP);
        let tiny = combo_bounds(Vec2::new(10.0, 10.0));
        assert!(tiny.width() >= 0.0 && tiny.height() >= 0.0);
    }

    #[test]
    fn a_tip_shows_a_cut_label_and_any_description() {
        let plain = option("a", "Sphere", None);
        assert_eq!(tip_content(&plain, false), None);
        assert_eq!(
            tip_content(&plain, true),
            Some(("Sphere".to_owned(), String::new()))
        );
        let described = option("a", "Sphere", Some("Fibonacci lattice on a sphere"));
        assert_eq!(
            tip_content(&described, false),
            Some((String::new(), "Fibonacci lattice on a sphere".to_owned()))
        );
        assert_eq!(tip_content(&option("a", "A", Some("  ")), false), None);
        assert!(has_detail(&described) && !has_detail(&plain));
    }

    #[test]
    fn the_menu_combobox_opens_picks_and_closes() {
        let mut combo = MenuCombobox::default();
        assert!(!combo.is_open());
        combo.toggle(
            ComboOwner::SourceField(2),
            choices("Shape", options(12), "v10"),
        );
        assert!(combo.is_open());
        assert_eq!(combo.owner(), Some(ComboOwner::SourceField(2)));
        assert_eq!(combo.list().start(), 12 - COMBO_VISIBLE_ROWS);
        combo.push_char('1');
        assert_eq!(combo.row_option(0).unwrap().value, "v1");
        // The rows are drawn with the filter before they can be pressed.
        combo.mark_shown();
        assert_eq!(
            combo.pick(1),
            Some((ComboOwner::SourceField(2), "v10".to_owned()))
        );
        assert!(!combo.is_open());
        assert_eq!(combo.list().filter(), "", "closing resets the filter");

        combo.toggle(ComboOwner::SourceType, choices("Type", options(3), "v0"));
        combo.toggle(ComboOwner::SourceType, choices("Type", options(3), "v0"));
        assert!(!combo.is_open(), "the same key closes it again");
        combo.toggle(
            ComboOwner::PluginField(0),
            choices("Mode", options(3), "v0"),
        );
        combo.toggle(
            ComboOwner::PluginField(1),
            choices("Mode", options(3), "v0"),
        );
        assert_eq!(combo.owner(), Some(ComboOwner::PluginField(1)));
        combo.close();
        assert_eq!(combo.pick(0), None);
        combo.push_char('x');
        assert_eq!(combo.list().filter(), "", "a closed list takes no typing");
    }

    #[test]
    fn the_measure_text_holds_every_label_on_its_own_line() {
        assert_eq!(measure_text(&options(3)), "Option 0\nOption 1\nOption 2");
        assert_eq!(measure_text(&[]), "");
    }
}

#[cfg(test)]
mod tip_tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    fn tip_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                50,
            )))
            .init_resource::<MenuCombobox>()
            .add_systems(Update, update_combo_tip);
        let world = app.world_mut();
        world.spawn((
            Window {
                resolution: (1280, 720).into(),
                ..default()
            },
            PrimaryWindow,
        ));
        let row = ComboRow {
            source: ComboSource::Menu,
            row: 0,
        };
        world.spawn((ComboPopup(ComboSource::Menu), Node::default()));
        world.spawn((row, Interaction::None, Node::default()));
        world.spawn((ComboRowViewport(row), Node::default()));
        world.spawn((ComboRowLabel(row), Node::default()));
        world
            .commands()
            .spawn(Node::default())
            .with_children(spawn_combo_tip);
        world.flush();
        world.resource_mut::<MenuCombobox>().toggle(
            ComboOwner::SourceType,
            ComboChoices {
                identity: "source-type".to_owned(),
                title: "Type".to_owned(),
                options: vec![
                    ControlOption {
                        value: "a".to_owned(),
                        label: "Alpha".to_owned(),
                        detail: Some("The first type".to_owned()),
                    },
                    ControlOption {
                        value: "b".to_owned(),
                        label: "Beta".to_owned(),
                        detail: None,
                    },
                    ControlOption {
                        value: "c".to_owned(),
                        label: "Gamma".to_owned(),
                        detail: None,
                    },
                ],
                selected: "a".to_owned(),
                disabled: Vec::new(),
            },
        );
        app.update();
        app
    }

    fn hover(app: &mut App, interaction: Interaction) {
        let world = app.world_mut();
        let mut rows = world.query::<&mut Interaction>();
        for mut row in rows.iter_mut(world) {
            *row = interaction;
        }
    }

    fn tip(app: &mut App) -> (Display, String) {
        let world = app.world_mut();
        let display = world
            .query_filtered::<&Node, With<ComboTip>>()
            .single(world)
            .unwrap()
            .display;
        let body = world
            .query::<(&ComboTipText, &Text)>()
            .iter(world)
            .find(|(part, _)| **part == ComboTipText::Body)
            .map(|(_, text)| text.0.clone())
            .unwrap();
        (display, body)
    }

    #[test]
    fn a_tip_shows_after_the_dwell_and_hides_when_the_list_changes() {
        let mut app = tip_app();
        hover(&mut app, Interaction::Hovered);
        app.update();
        assert_eq!(tip(&mut app).0, Display::None, "not before the dwell");
        for _ in 0..8 {
            app.update();
        }
        assert_eq!(tip(&mut app), (Display::Flex, "The first type".to_owned()));

        // Filtering moves another option under the pointer: the dwell starts
        // over, and an option with nothing to say shows no tip.
        app.world_mut()
            .resource_mut::<MenuCombobox>()
            .push_char('e');
        app.update();
        assert_eq!(tip(&mut app).0, Display::None);

        app.world_mut().resource_mut::<MenuCombobox>().pop_char();
        for _ in 0..9 {
            app.update();
        }
        assert_eq!(tip(&mut app).0, Display::Flex);
        hover(&mut app, Interaction::None);
        app.update();
        assert_eq!(tip(&mut app).0, Display::None, "hides when hover leaves");

        hover(&mut app, Interaction::Hovered);
        for _ in 0..9 {
            app.update();
        }
        assert_eq!(tip(&mut app).0, Display::Flex);
        app.world_mut().resource_mut::<MenuCombobox>().close();
        app.update();
        assert_eq!(tip(&mut app).0, Display::None, "hides when the list closes");
    }

    #[test]
    fn control_panel_segmented_and_dropdown_options_show_hover_tooltips() {
        use spatial_api::{ControlPanel, ControlWidget};

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                50,
            )))
            .init_resource::<MenuCombobox>()
            .init_resource::<ControlPanelState>()
            .add_systems(Update, update_combo_tip);
        let panel = ControlPanel {
            revision: 1,
            widgets: vec![
                ControlWidget::Select {
                    id: "__score_highlight".to_owned(),
                    label: "Highlight".to_owned(),
                    value: String::new(),
                    options: vec![
                        ControlOption {
                            value: String::new(),
                            label: "None".to_owned(),
                            detail: Some("No highlight".to_owned()),
                        },
                        ControlOption {
                            value: "score:embeddings:similarity".to_owned(),
                            label: "Similarity".to_owned(),
                            detail: Some("Color items by similarity".to_owned()),
                        },
                    ],
                    submits: true,
                    detail: None,
                    placeholder: None,
                    searchable: false,
                    compact: false,
                    disabled: false,
                    submit_action: None,
                    persist: Default::default(),
                },
                ControlWidget::Select {
                    id: "__filter:score:embeddings:similarity".to_owned(),
                    label: "Filter".to_owned(),
                    value: String::new(),
                    options: vec![
                        ControlOption {
                            value: String::new(),
                            label: "No filter".to_owned(),
                            detail: Some("Keep all items".to_owned()),
                        },
                        ControlOption {
                            value: "threshold".to_owned(),
                            label: "Minimum score".to_owned(),
                            detail: Some("Keep items above threshold".to_owned()),
                        },
                        ControlOption {
                            value: "top".to_owned(),
                            label: "Top items".to_owned(),
                            detail: Some("Keep highest scores".to_owned()),
                        },
                    ],
                    submits: true,
                    detail: None,
                    placeholder: None,
                    searchable: false,
                    compact: false,
                    disabled: false,
                    submit_action: None,
                    persist: Default::default(),
                },
            ],
            ..ControlPanel::default()
        };
        {
            let mut state = app.world_mut().resource_mut::<ControlPanelState>();
            state.apply_panel(panel, 10, 10);
            state.pill_expanded = true;
        }
        let world = app.world_mut();
        world.spawn((
            Window {
                resolution: (1280, 720).into(),
                ..default()
            },
            PrimaryWindow,
        ));
        let seg_btn = world
            .spawn((
                ControlWidgetButton {
                    control_id: "__score_highlight".to_owned(),
                    action: ControlAction::SelectOption(1),
                },
                Interaction::None,
                Node::default(),
            ))
            .id();
        let drop_btn = world
            .spawn((
                ControlWidgetButton {
                    control_id: "__filter:score:embeddings:similarity".to_owned(),
                    action: ControlAction::ToggleDropdown,
                },
                Interaction::None,
                Node::default(),
            ))
            .id();
        world
            .commands()
            .spawn(Node::default())
            .with_children(spawn_combo_tip);
        world.flush();
        app.update();

        *app.world_mut().get_mut::<Interaction>(seg_btn).unwrap() = Interaction::Hovered;
        for _ in 0..9 {
            app.update();
        }
        assert_eq!(
            tip(&mut app),
            (Display::Flex, "Color items by similarity".to_owned())
        );

        // Moving hover to a closed dropdown trigger resets dwell and shows its selected option detail.
        *app.world_mut().get_mut::<Interaction>(seg_btn).unwrap() = Interaction::None;
        *app.world_mut().get_mut::<Interaction>(drop_btn).unwrap() = Interaction::Hovered;
        app.update();
        assert_eq!(
            tip(&mut app).0,
            Display::None,
            "dwell resets on new control"
        );
        for _ in 0..9 {
            app.update();
        }
        assert_eq!(tip(&mut app), (Display::Flex, "Keep all items".to_owned()));

        *app.world_mut().get_mut::<Interaction>(drop_btn).unwrap() = Interaction::None;
        app.update();
        assert_eq!(tip(&mut app).0, Display::None, "hides when hover leaves");
    }
}

#[cfg(test)]
mod menu_combo_tests {
    use super::*;

    fn options(count: usize) -> Vec<ControlOption> {
        (0..count)
            .map(|index| ControlOption {
                value: format!("v{index}"),
                label: format!("Option {index}"),
                detail: None,
            })
            .collect()
    }

    fn choices(identity: &str, options: Vec<ControlOption>) -> ComboChoices {
        ComboChoices {
            identity: identity.to_owned(),
            title: "Pick".to_owned(),
            options,
            selected: String::new(),
            disabled: Vec::new(),
        }
    }

    /// Picked by [`press_first_row`], the stand-in for a screen's press
    /// handler.
    #[derive(Resource, Default)]
    struct Picked(Option<(ComboOwner, String)>);

    /// Presses row 0 when asked, after the wheel and typing of this frame:
    /// the order the press must survive.
    fn press_first_row(mut combo: ResMut<MenuCombobox>, mut picked: ResMut<Picked>) {
        if picked.0.is_none() && combo.is_open() {
            picked.0 = combo.pick(0);
        }
    }

    /// The menus' combobox and its scrim at the window root, a key that
    /// opens it, and the combobox's systems.
    fn combo_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<bevy::input::keyboard::KeyboardInput>()
            .add_message::<MouseWheel>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<MenuCombobox>()
            .add_systems(
                Update,
                (
                    handle_menu_combobox_input,
                    close_stale_menu_combobox,
                    update_menu_combobox,
                    show_combo_heads,
                    update_combo_tip,
                )
                    .chain(),
            );
        let world = app.world_mut();
        world.spawn((
            Window {
                resolution: (1280, 720).into(),
                ..default()
            },
            PrimaryWindow,
        ));
        world.spawn((
            ViewerUiButton::SourceTypeOpen,
            Node::default(),
            ComputedNode {
                size: Vec2::new(200.0, 28.0),
                ..default()
            },
            UiGlobalTransform::from_translation(Vec2::new(300.0, 214.0)),
        ));
        world
            .commands()
            .spawn(Node::default())
            .with_children(|root| {
                spawn_menu_combobox(root);
                spawn_combo_tip(root);
            });
        world.flush();
        app
    }

    fn open(app: &mut App, count: usize) {
        app.world_mut().resource_mut::<MenuCombobox>().toggle(
            ComboOwner::SourceType,
            choices("source-type", options(count)),
        );
    }

    fn scrim(app: &mut App) -> (Entity, Node) {
        let world = app.world_mut();
        world
            .query_filtered::<(Entity, &Node), With<ComboScrim>>()
            .single(world)
            .map(|(entity, node)| (entity, node.clone()))
            .unwrap()
    }

    /// How many of the open list's heading and filter lines show.
    fn head_lines(app: &mut App) -> usize {
        let world = app.world_mut();
        world
            .query_filtered::<&Node, With<ComboHead>>()
            .iter(world)
            .filter(|node| node.display != Display::None)
            .count()
    }

    #[test]
    fn a_list_shown_whole_has_no_heading_until_it_is_filtered() {
        for (count, lines) in [(4, 0), (COMBO_VISIBLE_ROWS, 0), (COMBO_VISIBLE_ROWS + 1, 2)] {
            let mut app = combo_app();
            open(&mut app, count);
            app.update();
            assert_eq!(head_lines(&mut app), lines, "{count} options");

            app.world_mut()
                .resource_mut::<MenuCombobox>()
                .push_char('1');
            app.update();
            assert_eq!(head_lines(&mut app), 2, "typing shows what filters");
        }
    }

    fn row_text(app: &mut App, wanted: usize) -> String {
        let world = app.world_mut();
        world
            .query::<(&ViewerUiText, &Text)>()
            .iter(world)
            .find(|(kind, _)| matches!(kind, ViewerUiText::MenuComboOption(row) if *row == wanted))
            .map(|(_, text)| text.0.clone())
            .unwrap()
    }

    fn popup(app: &mut App) -> (Entity, Node, Visibility) {
        let world = app.world_mut();
        world
            .query::<(Entity, &ViewerUiPanel, &Node, &Visibility)>()
            .iter(world)
            .find(|(_, panel, ..)| matches!(panel, ViewerUiPanel::MenuCombobox))
            .map(|(entity, _, node, visibility)| (entity, node.clone(), *visibility))
            .unwrap()
    }

    fn click(app: &mut App, at: Vec2) {
        let world = app.world_mut();
        let mut windows = world.query_filtered::<&mut Window, With<PrimaryWindow>>();
        windows
            .single_mut(world)
            .unwrap()
            .set_cursor_position(Some(at));
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
    }

    fn release(app: &mut App) {
        let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
        mouse.release(MouseButton::Left);
        mouse.clear();
    }

    #[test]
    fn the_scrim_lies_over_the_whole_window_between_the_menus_and_the_popup() {
        let mut app = combo_app();
        app.update();
        let (entity, node) = scrim(&mut app);
        assert_eq!(node.display, Display::None, "no scrim with the list shut");
        let world = app.world();
        assert_eq!(node.position_type, PositionType::Absolute);
        assert_eq!(
            (node.width, node.height),
            (Val::Percent(100.0), Val::Percent(100.0))
        );
        assert_eq!(world.get::<FocusPolicy>(entity), Some(&FocusPolicy::Block));
        assert!(world.get::<Interaction>(entity).is_some());
        let z = world.get::<GlobalZIndex>(entity).unwrap().0;
        assert!(z < DROPDOWN_Z_INDEX, "under the popup");
        assert!(z > 0, "over the menus, which sit at the root's own level");

        open(&mut app, 5);
        app.update();
        assert_eq!(scrim(&mut app).1.display, Display::Flex);
    }

    #[test]
    fn a_click_on_the_scrim_closes_the_list_even_over_its_key() {
        let mut app = combo_app();
        open(&mut app, 5);
        app.update();
        app.update();
        assert!(app.world().resource::<MenuCombobox>().is_open());

        // The key's rect is under the scrim: the press goes to the scrim.
        let (scrim, _) = scrim(&mut app);
        *app.world_mut().get_mut::<Interaction>(scrim).unwrap() = Interaction::Pressed;
        click(&mut app, Vec2::new(300.0, 214.0));
        app.update();
        assert!(!app.world().resource::<MenuCombobox>().is_open());
        release(&mut app);
        *app.world_mut().get_mut::<Interaction>(scrim).unwrap() = Interaction::None;
        app.update();
        assert_eq!(self::scrim(&mut app).1.display, Display::None);
    }

    #[test]
    fn the_press_that_opens_the_list_does_not_close_it() {
        let mut app = combo_app();
        click(&mut app, Vec2::new(300.0, 214.0));
        open(&mut app, 5);
        app.update();
        assert!(app.world().resource::<MenuCombobox>().is_open());
    }

    #[test]
    fn a_row_press_picks_what_the_row_showed_when_the_wheel_moved_the_list() {
        let mut app = combo_app();
        app.init_resource::<Picked>()
            .add_systems(Update, press_first_row.after(handle_menu_combobox_input));
        // Hold the press until the rows are drawn.
        app.world_mut().resource_mut::<Picked>().0 = Some((ComboOwner::SourceType, String::new()));
        open(&mut app, 30);
        app.update();
        let shown = row_text(&mut app, 0);
        assert_eq!(shown, "Option 0");

        // The same frame: the wheel scrolls the list, then the row is
        // pressed. The press picks what the row showed.
        app.world_mut().resource_mut::<Picked>().0 = None;
        let window = app
            .world_mut()
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap();
        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: -5.0,
            window,
        });
        app.update();
        assert_eq!(
            app.world().resource::<Picked>().0,
            Some((ComboOwner::SourceType, "v0".to_owned()))
        );
    }

    #[test]
    fn the_combobox_runs_after_the_screens_that_press_its_rows() {
        let mut app = App::new();
        app.add_plugins(ComboboxPlugin).add_systems(
            Update,
            (
                crate::handle_start_menu_buttons,
                crate::plugins_panel::handle_plugins_buttons,
            ),
        );
        let mut schedule = app
            .world_mut()
            .resource_mut::<Schedules>()
            .remove(Update)
            .unwrap();
        schedule
            .initialize(app.world_mut())
            .expect("the order builds");
    }

    #[test]
    fn typing_then_pressing_picks_the_row_as_drawn() {
        let mut combo = MenuCombobox::default();
        combo.toggle(ComboOwner::SourceType, choices("source-type", options(20)));
        let drawn = combo.row_option(1).unwrap().value.clone();
        combo.push_char('1');
        combo.scroll(4);
        assert_ne!(combo.row_option(1).unwrap().value, drawn);
        assert_eq!(combo.pick(1), Some((ComboOwner::SourceType, drawn)));

        combo.toggle(ComboOwner::SourceType, choices("source-type", options(20)));
        combo.push_char('1');
        combo.mark_shown();
        assert_eq!(
            combo.pick(1).map(|(_, value)| value),
            Some("v10".to_owned()),
            "once drawn, the filtered rows are what a press picks"
        );
    }

    #[test]
    fn a_list_closes_when_its_field_moves_changes_or_goes() {
        let open = || {
            let mut combo = MenuCombobox::default();
            combo.toggle(
                ComboOwner::PluginField(1),
                choices("plugin:p:mode", options(4)),
            );
            combo
        };
        let combo = open();
        assert!(combo.still_offered(Some(&choices("plugin:p:mode", options(4)))));
        assert!(
            !combo.still_offered(Some(&choices("plugin:p:size", options(4)))),
            "another field in the same place"
        );
        assert!(
            !combo.still_offered(Some(&choices("plugin:q:mode", options(4)))),
            "the same field of another plugin"
        );
        assert!(
            !combo.still_offered(Some(&choices("plugin:p:mode", options(5)))),
            "other options"
        );
        assert!(!combo.still_offered(None), "the field is gone");
    }

    #[test]
    fn a_refreshed_plugin_form_closes_the_open_list() {
        use crate::plugins_panel::PluginDetail;
        use spatial_api::{
            ControlPanel, ControlWidget, PluginRuntimeKind, PluginStatus, PluginSummary,
            PluginsListResponse,
        };

        let select = |id: &str, count: usize| ControlWidget::Select {
            id: id.to_owned(),
            label: id.to_owned(),
            value: "v0".to_owned(),
            options: options(count),
            submits: false,
            detail: None,
            placeholder: None,
            searchable: false,
            compact: false,
            disabled: false,
            submit_action: None,
            persist: Default::default(),
        };
        let list = |widgets: Vec<ControlWidget>| PluginsListResponse {
            plugins: vec![PluginSummary {
                id: "p".to_owned(),
                alias: "p".to_owned(),
                name: "p".to_owned(),
                version: "1.0.0".to_owned(),
                description: String::new(),
                runtime: PluginRuntimeKind::Rust,
                roles: Vec::new(),
                enabled: true,
                builtin: false,
                status: PluginStatus::Running,
                status_message: None,
                not_responding: false,
                dependencies: Vec::new(),
                dependents: Vec::new(),
                permissions: Vec::new(),
                os_trusted: false,
                config_panel: Some(ControlPanel {
                    revision: 1,
                    widgets,
                    ..ControlPanel::default()
                }),
                can_rollback: false,
                updatable: false,
                bundled_override: false,
                viewer_modules: Vec::new(),
            }],
            rollback_available: false,
        };
        let mut panel = PluginsPanel::default();
        panel.show_list(list(vec![select("mode", 4), select("size", 4)]));
        panel.toggle_detail(0, PluginDetail::Config);
        let choices = panel.field_choices(0).unwrap();
        assert_eq!(choices.identity, "plugin:p:mode");
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<MenuCombobox>()
            .insert_resource(panel)
            .add_systems(Update, close_stale_menu_combobox);
        app.world_mut()
            .resource_mut::<MenuCombobox>()
            .toggle(ComboOwner::PluginField(0), choices);
        app.update();
        assert!(
            app.world().resource::<MenuCombobox>().is_open(),
            "unchanged"
        );

        // The refresh drops "mode": "size" now sits in field 0.
        app.world_mut()
            .resource_mut::<PluginsPanel>()
            .show_list(list(vec![select("size", 4)]));
        app.update();
        assert!(!app.world().resource::<MenuCombobox>().is_open());
    }

    #[test]
    fn a_list_opens_hidden_and_shows_once_laid_out() {
        let mut app = combo_app();
        open(&mut app, 5);
        app.update();
        let (entity, node, visibility) = popup(&mut app);
        assert_eq!(node.display, Display::Flex, "laid out from the first frame");
        assert_eq!(visibility, Visibility::Hidden, "but not drawn at a guess");

        // What the layout gives it: a real height and a measured label.
        // The first frame that observes the measured width waits one layout
        // pass before revealing so height reflects the settled width and rows.
        let world = app.world_mut();
        world.get_mut::<ComputedNode>(entity).unwrap().size = Vec2::new(268.0, 200.0);
        let mut measures = world.query_filtered::<&mut ComputedNode, With<OptionMeasure>>();
        measures.single_mut(world).unwrap().size = Vec2::new(90.0, 18.0);
        app.update();
        assert_eq!(popup(&mut app).2, Visibility::Hidden);
        app.update();
        assert_eq!(popup(&mut app).2, Visibility::Inherited);

        // Closed and opened again: typing a filter on the reveal frame waits
        // one more layout pass so the popup reveals at its filtered height.
        app.world_mut().resource_mut::<MenuCombobox>().close();
        app.update();
        open(&mut app, 5);
        app.update();
        assert_eq!(popup(&mut app).2, Visibility::Hidden);
        app.world_mut()
            .resource_mut::<MenuCombobox>()
            .list
            .push_char('1');
        app.update();
        assert_eq!(popup(&mut app).2, Visibility::Hidden);
        app.update();
        assert_eq!(popup(&mut app).2, Visibility::Inherited);
    }

    #[test]
    fn an_unchanged_list_leaves_its_nodes_unchanged() {
        /// Nodes of the combobox marked changed in the last frame.
        #[derive(Resource, Default)]
        struct Changed(usize);

        type ComboNodes<'w, 's> = Query<
            'w,
            's,
            Ref<'static, Node>,
            Or<(
                With<ComboScrim>,
                With<ComboPopup>,
                With<ComboRow>,
                With<ComboTip>,
            )>,
        >;

        fn count(mut changed: ResMut<Changed>, nodes: ComboNodes) {
            changed.0 = nodes.iter().filter(|node| node.is_changed()).count();
        }

        let mut app = combo_app();
        app.init_resource::<Changed>().add_systems(Last, count);
        app.update();
        app.update();
        assert_eq!(app.world().resource::<Changed>().0, 0, "shut and idle");
        open(&mut app, 5);
        app.update();
        assert!(app.world().resource::<Changed>().0 > 0, "opening shows it");
        app.update();
        app.update();
        assert_eq!(
            app.world().resource::<Changed>().0,
            0,
            "an open list with nothing new is not laid out again"
        );
    }

    #[test]
    fn the_tip_blocks_the_pointer_and_stays_inside_the_frame() {
        let mut app = combo_app();
        let world = app.world_mut();
        let (entity, node) = world
            .query_filtered::<(Entity, &Node), With<ComboTip>>()
            .single(world)
            .map(|(entity, node)| (entity, node.clone()))
            .unwrap();
        assert_eq!(world.get::<FocusPolicy>(entity), Some(&FocusPolicy::Block));
        assert!(world.get::<Interaction>(entity).is_some());
        assert_eq!(node.overflow, Overflow::clip());

        let bounds = combo_bounds(Vec2::new(1280.0, 540.0));
        let (width, height) = tip_limits(bounds);
        assert!(width <= TIP_MAX_WIDTH && height <= bounds.height());
        let popup = Rect::new(100.0, 100.0, 400.0, 400.0);
        let row = Rect::new(108.0, 300.0, 392.0, 328.0);
        let tall = tip_rect(popup, row, Vec2::new(300.0, 5000.0), bounds);
        assert!(tall.min.y >= bounds.min.y, "{tall:?}");
        assert!(tall.max.y <= bounds.max.y, "never over the dock: {tall:?}");
    }

    #[test]
    fn tip_stays_visible_while_hovered_and_closes_when_list_changes() {
        let mut app = combo_app();
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(400),
        ));
        let choices = ComboChoices {
            identity: "test:detail".into(),
            title: "Detail".into(),
            options: (0..4)
                .map(|i| ControlOption {
                    value: format!("v{i}"),
                    label: format!("Option {i}"),
                    detail: Some(format!("Full explanation for option {i}")),
                })
                .collect(),
            selected: "v0".into(),
            disabled: Vec::new(),
        };
        app.world_mut()
            .resource_mut::<MenuCombobox>()
            .toggle(ComboOwner::SourceType, choices);
        app.update();
        let row_entity = {
            let world = app.world_mut();
            let mut q = world.query::<(Entity, &ComboRow)>();
            q.iter(world)
                .find(|(_, row)| row.source == ComboSource::Menu && row.row == 0)
                .unwrap()
                .0
        };
        let tip_entity = {
            let world = app.world_mut();
            world
                .query_filtered::<Entity, With<ComboTip>>()
                .single(world)
                .unwrap()
        };
        {
            let world = app.world_mut();
            *world.get_mut::<Interaction>(row_entity).unwrap() = Interaction::Hovered;
            world.get_mut::<ComputedNode>(tip_entity).unwrap().size = Vec2::new(200.0, 48.0);
        }
        // Pass 1 registers dwell key, pass 2 crosses 350ms and writes text,
        // pass 3 observes settled layout and reveals tooltip.
        app.update();
        app.update();
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(tip_entity).unwrap(),
            Visibility::Inherited
        );

        // Tooltip covers the pointer: row stops being hovered while tip takes hover.
        {
            let world = app.world_mut();
            *world.get_mut::<Interaction>(row_entity).unwrap() = Interaction::None;
            *world.get_mut::<Interaction>(tip_entity).unwrap() = Interaction::Hovered;
        }
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(tip_entity).unwrap(),
            Visibility::Inherited
        );

        // Filtering invalidates the active tooltip even while pointer stays on it.
        app.world_mut()
            .resource_mut::<MenuCombobox>()
            .list
            .push_char('9');
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(tip_entity).unwrap(),
            Visibility::Hidden
        );
    }

    #[test]
    fn pressing_stale_plugin_combo_option_closes_without_writing_replacement_field() {
        use crate::plugins_panel::{handle_plugins_buttons, PluginDetail, PluginsPanel};
        use spatial_api::{
            ControlPanel, ControlWidget, PluginRuntimeKind, PluginStatus, PluginSummary,
            PluginsListResponse,
        };
        let make_select = |id: &str| ControlWidget::Select {
            id: id.to_owned(),
            label: id.to_owned(),
            value: "v0".to_owned(),
            options: options(4),
            submits: false,
            detail: None,
            placeholder: None,
            searchable: false,
            compact: false,
            disabled: false,
            submit_action: None,
            persist: Default::default(),
        };
        let make_list = |widgets: Vec<ControlWidget>| PluginsListResponse {
            plugins: vec![PluginSummary {
                id: "p".to_owned(),
                alias: "p".to_owned(),
                name: "p".to_owned(),
                version: "1.0.0".to_owned(),
                description: String::new(),
                runtime: PluginRuntimeKind::Rust,
                roles: Vec::new(),
                enabled: true,
                builtin: false,
                status: PluginStatus::Running,
                status_message: None,
                not_responding: false,
                dependencies: Vec::new(),
                dependents: Vec::new(),
                permissions: Vec::new(),
                os_trusted: false,
                config_panel: Some(ControlPanel {
                    revision: 1,
                    widgets,
                    ..ControlPanel::default()
                }),
                can_rollback: false,
                updatable: false,
                bundled_override: false,
                viewer_modules: Vec::new(),
            }],
            rollback_available: false,
        };
        let mut panel = PluginsPanel::default();
        panel.show_list(make_list(vec![make_select("alpha"), make_select("beta")]));
        panel.toggle_detail(0, PluginDetail::Config);
        let choices = panel.field_choices(0).unwrap();

        let mut app = combo_app();
        app.init_resource::<PauseMenuState>();
        app.init_resource::<crate::TextEntry>();
        app.insert_resource(panel);
        app.add_systems(
            Update,
            handle_plugins_buttons.before(close_stale_menu_combobox),
        );
        app.world_mut()
            .resource_mut::<MenuCombobox>()
            .toggle(ComboOwner::PluginField(0), choices);
        app.world_mut().resource_mut::<MenuCombobox>().mark_shown();

        // Refresh swaps field 0 from "alpha" to "beta" with identical option values.
        app.world_mut()
            .resource_mut::<PluginsPanel>()
            .show_list(make_list(vec![make_select("beta")]));
        let row_entity = {
            let world = app.world_mut();
            let mut q = world.query::<(Entity, &ViewerUiButton)>();
            q.iter(world)
                .find(|(_, button)| matches!(button, ViewerUiButton::MenuComboOption(1)))
                .unwrap()
                .0
        };
        *app.world_mut().get_mut::<Interaction>(row_entity).unwrap() = Interaction::Pressed;
        app.update();
        assert!(!app.world().resource::<MenuCombobox>().is_open());
        let beta = app
            .world()
            .resource::<PluginsPanel>()
            .field_choices(0)
            .unwrap();
        assert_eq!(
            beta.selected, "v0",
            "replacement field must remain unchanged"
        );
    }
}

#[test]
fn discovery_combo_owners_follow_active_screen() {
    let mut pause = PauseMenuState::default();
    for owner in [ComboOwner::SourceType, ComboOwner::SourceField(0)] {
        pause.open_discovery();
        assert!(owner.on_screen(&pause));
        assert!(!ComboOwner::PluginField(0).on_screen(&pause));
        pause.back();
        assert!(!pause.paused && !owner.on_screen(&pause));
        pause.open_catalog_options_screen();
        assert!(owner.on_screen(&pause));
        pause.back();
    }
    for owner in [ComboOwner::DiscoverDestination, ComboOwner::DiscoverSampler] {
        pause.open_discovery();
        assert!(owner.on_screen(&pause));
        pause.open_catalog_options_screen();
        assert!(!owner.on_screen(&pause));
        pause.back();
        assert!(!owner.on_screen(&pause));
    }
    assert!(ComboOwner::DiscoverDestination.opened_by(&ViewerUiButton::DiscoverDestinationOpen));
    assert!(ComboOwner::DiscoverSampler.opened_by(&ViewerUiButton::DiscoverSamplerOpen));
}

#[test]
fn close_stale_menu_combobox_closes_discover_owners_when_options_change() {
    let mut app = App::new();
    app.init_resource::<MenuCombobox>()
        .init_resource::<DiscoverComboState>()
        .add_systems(Update, close_stale_menu_combobox);

    let dest_choices = ComboChoices {
        identity: "discover::destination".into(),
        title: "Save to".into(),
        options: vec![
            ControlOption {
                value: "a".into(),
                label: "Pictures/a".into(),
                detail: None,
            },
            ControlOption {
                value: "b".into(),
                label: "Pictures/b".into(),
                detail: None,
            },
            ControlOption {
                value: "c".into(),
                label: "Pictures/c".into(),
                detail: None,
            },
        ],
        selected: "a".into(),
        disabled: Vec::new(),
    };
    app.world_mut()
        .resource_mut::<DiscoverComboState>()
        .destination = Some(dest_choices.clone());
    app.world_mut()
        .resource_mut::<MenuCombobox>()
        .toggle(ComboOwner::DiscoverDestination, dest_choices.clone());
    app.update();
    assert!(app.world().resource::<MenuCombobox>().is_open());

    // Changing the offered destinations closes the stale popup.
    let mut updated = dest_choices;
    updated.options.pop();
    app.world_mut()
        .resource_mut::<DiscoverComboState>()
        .destination = Some(updated);
    app.update();
    assert!(!app.world().resource::<MenuCombobox>().is_open());

    // Clearing sampler choices closes an open DiscoverSampler popup.
    let sampler_choices = ComboChoices {
        identity: "discover::sampler".into(),
        title: "Sampler".into(),
        options: vec![ControlOption {
            value: "umap".into(),
            label: "UMAP".into(),
            detail: None,
        }],
        selected: "umap".into(),
        disabled: Vec::new(),
    };
    app.world_mut().resource_mut::<DiscoverComboState>().sampler = Some(sampler_choices.clone());
    app.world_mut()
        .resource_mut::<MenuCombobox>()
        .toggle(ComboOwner::DiscoverSampler, sampler_choices);
    app.update();
    assert!(app.world().resource::<MenuCombobox>().is_open());

    app.world_mut().resource_mut::<DiscoverComboState>().sampler = None;
    app.update();
    assert!(!app.world().resource::<MenuCombobox>().is_open());
}
