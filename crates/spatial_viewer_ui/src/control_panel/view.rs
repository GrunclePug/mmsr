//! How the control panel looks: the shell and the server's widgets, built
//! from the themed HUD primitives, and the theme inks their text takes.
//!
//! Spawning only lays out entities and tags them; the update systems in the
//! parent module fill in text, show and hide parts, and bring each widget's
//! spec (selected, on, slider fraction) in step with the panel state.

use bevy::prelude::*;
use bevy::ui::{FocusPolicy, RelativeCursorPosition, UiTransform};
use spatial_api::{
    ButtonVariant, ControlOption, ControlSection, ControlWidget, GridColumns, GroupStyle,
    MeterSegment, MeterTone, WidgetAccent,
};
use spatial_theme::{Rgba, Theme};

use super::{
    ControlAction, ControlTextRole, ControlWidgetButton, ControlWidgetPanel,
    ControlWidgetPanelRole, ControlWidgetRoot, CONTROL_DROPDOWN_VISIBLE_OPTIONS,
    CONTROL_STAT_LINES,
};
use crate::choice_control::{
    choice_form, option_measure, spawn_combo_filter_row, spawn_combo_row, ChoiceForm, ComboHead,
    ComboPopup, ComboRow, ComboSource, DROPDOWN_MIN_WIDTH, DROPDOWN_Z_INDEX, NO_OPTIONS,
};
use crate::hud_chrome::{spawn_expand_arrow, spawn_hud_icon, ExpandArrowTarget};
use crate::hud_style::{
    chassis_drop_shadow, floating_drop_shadow, ui_color, Chassis, ColumnLevel, DotMatrix,
    EngravedLabel, GrilleSlot, HudAccent, HudFonts, HudIcon, HudInteraction, HudKey, HudKeyLabel,
    HudSegment, HudSegmented, HudToggle, LabelInk, TextRole, MAX_LEVEL_COLUMNS, NEEDLE_OVERHANG_PX,
};
use crate::text_field_view::{spawn_text_field_viewport_with_extra, TextFieldBinding};
use crate::{ViewerUiButton, ViewerUiPanel, ViewerUiText};

/// Indent per group nesting level, in pixels.
const GROUP_INDENT: f32 = 10.0;
/// Width of the label column beside a select, text field or segmented row.
const LABEL_WIDTH: f32 = 84.0;
/// Height of keys, wells and selects.
const CONTROL_HEIGHT: f32 = 28.0;
/// Height of a slider's display glass, without the needle overhang.
const SLIDER_GLASS: f32 = 22.0;
/// Height of a meter's display.
const METER_HEIGHT: f32 = 16.0;
/// LED columns a multi-segment meter spreads its segments over.
const METER_COLUMNS: usize = 48;
/// Narrowest a section tray gets before trays wrap onto their own rows.
const TRAY_MIN_WIDTH: f32 = 270.0;
/// Narrowest a weighted child of a row gets before the row wraps, so side
/// by side fields go onto two lines instead of clipping their values.
const ROW_SLOT_MIN_WIDTH: f32 = 130.0;
/// Gap between the children of a row.
const ROW_GAP: f32 = 6.0;
/// Horizontal padding inside a text well.
const WELL_PADDING: f32 = 10.0;
/// Uniform width share given to select header widgets inside a group header
/// so every axis dropdown trigger has identical length.
const HEADER_SELECT_WIDTH_PERCENT: f32 = 64.0;
/// Vertical padding inside the panel chassis.
pub(super) const PILL_PADDING_Y: f32 = 10.0;
/// Gap between the panel's header and its body.
pub(super) const PILL_ROW_GAP: f32 = 10.0;
/// From the panel's top edge to the top of its body.
pub(super) const PILL_BODY_TOP: f32 = PILL_PADDING_Y + CONTROL_HEIGHT + PILL_ROW_GAP;
/// Glyph for a value swap.
const SWAP_GLYPH: &str = "↔";

/// Theme color a control-panel text or fill takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelTone {
    Primary,
    Secondary,
    Muted,
    /// Numeric readouts beside dot-matrix displays.
    Readout,
    /// Section and group headings.
    Header,
    /// A section's badge.
    Badge,
    /// Staged, unapplied edits.
    Dirty,
    /// Rejections.
    Error,
    /// A widget's semantic accent.
    Accent(WidgetAccent),
}

impl PanelTone {
    pub(crate) fn color(self, theme: &Theme) -> Rgba {
        match self {
            Self::Primary => theme.ink.primary,
            Self::Secondary => theme.ink.secondary,
            Self::Muted => theme.ink.muted,
            Self::Readout => theme.meter.matrix.readout,
            Self::Header => theme.section.header,
            Self::Badge => theme.section.badge,
            Self::Dirty => theme.section.dirty,
            Self::Error => theme.section.error,
            Self::Accent(accent) => accent_color(theme, accent),
        }
    }
}

/// The theme color of a server's accent hint.
pub(crate) fn accent_color(theme: &Theme, accent: WidgetAccent) -> Rgba {
    match accent {
        WidgetAccent::Hardware => theme.hardware.domain.accent,
        WidgetAccent::Search => theme.search.domain.accent,
        WidgetAccent::Meter => theme.meter.ramp[0],
        WidgetAccent::Red => theme.axes.colors[0],
        WidgetAccent::Green => theme.axes.colors[1],
        WidgetAccent::Blue => theme.axes.colors[2],
        WidgetAccent::None | WidgetAccent::Unknown => theme.section.header,
    }
}

/// The HUD accent a server's accent hint selects: search and selection
/// controls glow in the search domain, everything else in hardware.
pub(crate) fn hud_accent(accent: WidgetAccent) -> HudAccent {
    match accent {
        WidgetAccent::Search => HudAccent::Search,
        _ => HudAccent::Hardware,
    }
}

/// Text whose font and color follow the theme.
#[derive(Component, Debug, Clone, Copy, PartialEq)]
pub struct PanelInk {
    pub role: TextRole,
    pub tone: PanelTone,
}

impl PanelInk {
    const fn new(role: TextRole, tone: PanelTone) -> Self {
        Self { role, tone }
    }

    pub(crate) fn style(&self, theme: &Theme, fonts: &HudFonts) -> (TextFont, TextColor) {
        (
            fonts.text_font(theme, self.role),
            TextColor(ui_color(self.tone.color(theme))),
        )
    }
}

/// A plain node painted from the theme: a rule, a wash or an accent bar.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelFill {
    /// A hairline rule.
    Rule,
    /// The staged-edits strip.
    DirtyWash,
    /// The rejection line.
    ErrorWash,
    /// A card group's left edge, in its accent.
    AccentBar(WidgetAccent),
    /// The muted dot marking a combobox row that has a tooltip.
    InfoDot,
    /// The groove a progress bar runs in.
    Track,
    /// A progress bar's fill.
    Progress,
}

impl PanelFill {
    /// Background and border colors.
    pub(crate) fn colors(self, theme: &Theme) -> (Color, Color) {
        let clear = Color::NONE;
        match self {
            Self::Rule => (ui_color(theme.border.subtle), clear),
            Self::DirtyWash => (
                ui_color(theme.section.dirty.with_alpha(0.07)),
                ui_color(theme.section.dirty.with_alpha(0.32)),
            ),
            Self::ErrorWash => (
                ui_color(theme.section.error.with_alpha(0.08)),
                ui_color(theme.section.error.with_alpha(0.30)),
            ),
            Self::AccentBar(accent) => (clear, ui_color(accent_color(theme, accent))),
            Self::InfoDot => (ui_color(theme.ink.muted), clear),
            Self::Track => (ui_color(theme.border.subtle), clear),
            Self::Progress => (ui_color(theme.hardware.domain.accent), clear),
        }
    }
}

/// The open panel's scrolling body.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct ControlPanelBody;

/// A section's engraved heading, kept in step with the server's label.
#[derive(Component, Debug, Clone)]
pub struct SectionHeading(pub String);

/// A compact select key that sizes itself to its widest option.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct FitToOptions;

fn text(value: &str, ink: PanelInk) -> impl Bundle {
    (
        Text::new(value),
        TextFont::default(),
        TextColor::default(),
        ink,
    )
}

fn widget_text(control_id: &str, role: ControlTextRole, ink: PanelInk) -> impl Bundle {
    (
        text("", ink),
        super::ControlWidgetText {
            control_id: control_id.to_owned(),
            role,
        },
    )
}

fn widget_panel(control_id: &str, role: ControlWidgetPanelRole) -> ControlWidgetPanel {
    ControlWidgetPanel {
        control_id: control_id.to_owned(),
        role,
    }
}

fn widget_button(control_id: &str, action: ControlAction) -> ControlWidgetButton {
    ControlWidgetButton {
        control_id: control_id.to_owned(),
        action,
    }
}

fn spacer() -> Node {
    Node {
        flex_grow: 1.0,
        ..default()
    }
}

fn key_node(grow: bool) -> Node {
    Node {
        flex_grow: if grow { 1.0 } else { 0.0 },
        min_width: Val::Px(0.0),
        height: Val::Px(CONTROL_HEIGHT),
        padding: UiRect::horizontal(Val::Px(12.0)),
        column_gap: Val::Px(8.0),
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        overflow: Overflow::clip(),
        ..default()
    }
}

/// A row that grows with wrapped labels rather than overlapping what is
/// below it.
fn control_row(min_height: f32) -> Node {
    Node {
        width: Val::Percent(100.0),
        min_height: Val::Px(min_height),
        align_items: AlignItems::Center,
        column_gap: Val::Px(10.0),
        ..default()
    }
}

fn label_column(control_id: &str) -> impl Bundle {
    (
        widget_text(
            control_id,
            ControlTextRole::Label,
            PanelInk::new(TextRole::Control, PanelTone::Secondary),
        ),
        Node {
            width: Val::Px(LABEL_WIDTH),
            flex_shrink: 0.0,
            overflow: Overflow::clip_x(),
            ..default()
        },
    )
}

// ---------------------------------------------------------------------------
// Shell
// ---------------------------------------------------------------------------

/// The panel: a chassis whose header toggles it open, holding the server's
/// widgets, the stats, the viewer's own slice depth and the floating
/// dropdown.
pub(crate) fn spawn_control_panel_pill(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                width: Val::Px(super::PILL_COLLAPSED_WIDTH),
                max_width: Val::Vw(94.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(PILL_PADDING_Y)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(PILL_ROW_GAP),
                ..default()
            },
            Chassis::panel(),
            chassis_drop_shadow(),
            ViewerUiPanel::ControlPanelPill,
            // Panels join UI focus so `UiInputCapture` sees the cursor over
            // them and world click handlers stand down, even between the
            // buttons.
            Interaction::default(),
            FocusPolicy::Block,
        ))
        .with_children(|pill| {
            spawn_pill_header(pill);
            // The body scrolls inside the height left above the dock; the
            // dropdown is the pill's child, so the scroll never clips it.
            pill.spawn((
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    min_width: Val::Px(0.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(12.0),
                    overflow: Overflow::scroll_y(),
                    ..default()
                },
                ScrollPosition::default(),
                RelativeCursorPosition::default(),
                ControlPanelBody,
                ViewerUiPanel::ControlPanelExpanded,
            ))
            .with_children(|expanded| {
                spawn_sources_key(expanded);
                expanded.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(10.0),
                        ..default()
                    },
                    ControlWidgetRoot,
                ));
                spawn_status_strip(expanded);
            });
            spawn_control_dropdown_menu(pill);
        });
}

/// The key that opens the catalog's sources, at the top of the open panel
/// whatever the server's widgets are.
fn spawn_sources_key(expanded: &mut ChildSpawnerCommands) {
    expanded
        .spawn(Node {
            width: Val::Percent(100.0),
            flex_shrink: 0.0,
            ..default()
        })
        .with_children(|row| {
            row.spawn((
                key_node(false),
                HudKey::raised(),
                ViewerUiButton::OpenCatalogSources,
            ))
            .with_children(|key| {
                key.spawn((
                    ImageNode::new(HudIcon::Folders.handle()),
                    Node {
                        width: Val::Px(14.0),
                        height: Val::Px(14.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    HudKeyLabel,
                ));
                key.spawn((Text::new("Sources"), HudKeyLabel));
            });
            crate::discovery_panel::spawn_entry(row);
        });
}

fn spawn_pill_header(pill: &mut ChildSpawnerCommands) {
    pill.spawn((
        Button,
        Node {
            width: Val::Percent(100.0),
            height: Val::Px(CONTROL_HEIGHT),
            padding: UiRect::horizontal(Val::Px(4.0)),
            column_gap: Val::Px(8.0),
            align_items: AlignItems::Center,
            overflow: Overflow::clip(),
            ..default()
        },
        ViewerUiButton::ToggleControlPanelPill,
    ))
    .with_children(|header| {
        spawn_expand_arrow(header, ExpandArrowTarget::ControlPanel);
        header.spawn((
            text("", PanelInk::new(TextRole::Mono, PanelTone::Primary)),
            Node {
                flex_shrink: 0.0,
                ..default()
            },
            ViewerUiText::ControlPanelSummary,
        ));
        header.spawn((
            Node {
                flex_grow: 1.0,
                height: Val::Px(12.0),
                ..default()
            },
            GrilleSlot { edge_fade: 0.15 },
        ));
    });
}

/// The stats readout beside the viewer's own slice depth, under the
/// server's widgets.
fn spawn_status_strip(expanded: &mut ChildSpawnerCommands) {
    expanded
        .spawn(Node {
            width: Val::Percent(100.0),
            flex_wrap: FlexWrap::Wrap,
            column_gap: Val::Px(12.0),
            row_gap: Val::Px(10.0),
            ..default()
        })
        .with_children(|strip| {
            strip
                .spawn((
                    Node {
                        flex_grow: 1.0,
                        flex_basis: Val::Px(220.0),
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(3.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    Chassis::well(),
                ))
                .with_children(|well| {
                    for index in 0..CONTROL_STAT_LINES {
                        well.spawn((
                            Node {
                                display: Display::None,
                                width: Val::Percent(100.0),
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                column_gap: Val::Px(12.0),
                                ..default()
                            },
                            ViewerUiPanel::ControlStatRow(index),
                        ))
                        .with_children(|row| {
                            row.spawn((
                                text("", PanelInk::new(TextRole::Label, PanelTone::Secondary)),
                                TextLayout::new_with_no_wrap(),
                                ViewerUiText::ControlStatLabel(index),
                            ));
                            row.spawn((
                                text("", PanelInk::new(TextRole::Mono, PanelTone::Primary)),
                                TextLayout::new_with_no_wrap(),
                                Node {
                                    flex_shrink: 0.0,
                                    ..default()
                                },
                                ViewerUiText::ControlStatValue(index),
                            ));
                        });
                    }
                    well.spawn(Node {
                        width: Val::Percent(100.0),
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(12.0),
                        ..default()
                    })
                    .with_children(|row| {
                        row.spawn((
                            text(
                                "slice",
                                PanelInk::new(TextRole::Label, PanelTone::Secondary),
                            ),
                            TextLayout::new_with_no_wrap(),
                        ));
                        row.spawn((
                            text("", PanelInk::new(TextRole::Mono, PanelTone::Primary)),
                            TextLayout::new_with_no_wrap(),
                            Node {
                                flex_shrink: 0.0,
                                ..default()
                            },
                            ViewerUiText::ControlStatSlice,
                        ));
                    });
                    well.spawn((
                        Node {
                            display: Display::None,
                            width: Val::Percent(100.0),
                            justify_content: JustifyContent::SpaceBetween,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(12.0),
                            ..default()
                        },
                        ViewerUiPanel::ControlStatErrorRow,
                    ))
                    .with_children(|row| {
                        row.spawn((
                            text("error", PanelInk::new(TextRole::Label, PanelTone::Error)),
                            TextLayout::new_with_no_wrap(),
                        ));
                        row.spawn((
                            text("", PanelInk::new(TextRole::Mono, PanelTone::Error)),
                            TextLayout::new_with_no_wrap(),
                            ViewerUiText::ControlStatError,
                        ));
                    });
                });
            strip
                .spawn(Node {
                    flex_direction: FlexDirection::Column,
                    justify_content: JustifyContent::Center,
                    row_gap: Val::Px(8.0),
                    padding: UiRect::horizontal(Val::Px(2.0)),
                    ..default()
                })
                .with_children(|slice| {
                    slice.spawn(EngravedLabel::new("Slice depth").with_ink(LabelInk::Header));
                    slice
                        .spawn(Node {
                            column_gap: Val::Px(6.0),
                            ..default()
                        })
                        .with_children(|keys| {
                            for (action, label) in [
                                (ViewerUiButton::SliceDepthLower, "Slice −"),
                                (ViewerUiButton::SliceDepthHigher, "Slice +"),
                            ] {
                                keys.spawn((key_node(false), HudKey::raised(), action))
                                    .with_child((Text::new(label), HudKeyLabel));
                            }
                        });
                });
        });
}

/// The pooled option list, floating under the select that opened it.
fn spawn_control_dropdown_menu(pill: &mut ChildSpawnerCommands) {
    pill.spawn((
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
        // Opaque, unlike the translucent floating chips: Bevy UI cannot blur
        // what is behind it, so the panel would show through the options.
        Chassis::panel().with_chamfer(None).with_glow(false),
        floating_drop_shadow(),
        GlobalZIndex(DROPDOWN_Z_INDEX),
        ViewerUiPanel::ControlDropdown,
        ComboPopup(ComboSource::Control),
        Interaction::default(),
        FocusPolicy::Block,
    ))
    .with_children(|dropdown| {
        dropdown.spawn((
            text("", PanelInk::new(TextRole::Label, PanelTone::Secondary)),
            Node {
                margin: UiRect::new(Val::Px(4.0), Val::Px(4.0), Val::Px(2.0), Val::Px(1.0)),
                ..default()
            },
            ViewerUiText::ControlDropdownTitle,
            ComboHead(ComboSource::Control),
        ));
        spawn_combo_filter_row(
            dropdown,
            ComboSource::Control,
            PanelInk::new(TextRole::Label, PanelTone::Secondary),
            PanelInk::new(TextRole::Label, PanelTone::Primary),
            PanelInk::new(TextRole::Label, PanelTone::Muted),
        );
        for row_index in 0..CONTROL_DROPDOWN_VISIBLE_OPTIONS {
            // The full label: a description shows in the row's tooltip, so
            // nothing crowds the name.
            spawn_combo_row(
                dropdown,
                ComboRow {
                    source: ComboSource::Control,
                    row: row_index,
                },
                (
                    ViewerUiButton::SelectControlDropdownOption(row_index),
                    ViewerUiPanel::ControlDropdownOption(row_index),
                ),
                (
                    UiTransform::default(),
                    ViewerUiText::ControlDropdownOption(row_index),
                ),
                ViewerUiPanel::ControlDropdownOptionInfo(row_index),
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Widgets
// ---------------------------------------------------------------------------

/// Spawn one server widget and its descendants. `accent` is the enclosing
/// section's, which keys and segments without their own take.
pub(super) fn spawn_widget(
    parent: &mut ChildSpawnerCommands,
    widget: &ControlWidget,
    depth: usize,
    accent: WidgetAccent,
) {
    spawn_widget_in(parent, widget, depth, accent, false);
}

/// Spawn one widget. `inline` widgets share a row with others, so fields
/// leave out their label column, as the poles of an axis do.
fn spawn_widget_in(
    parent: &mut ChildSpawnerCommands,
    widget: &ControlWidget,
    depth: usize,
    accent: WidgetAccent,
    inline: bool,
) {
    match widget {
        ControlWidget::Sections { sections, .. } => spawn_sections(parent, sections),
        ControlWidget::Group {
            id,
            collapsible,
            style,
            accent: group_accent,
            header_widget,
            children,
            ..
        } => {
            let accent = match group_accent {
                WidgetAccent::None => accent,
                own => *own,
            };
            spawn_group(
                parent,
                GroupSpec {
                    id,
                    collapsible: *collapsible,
                    style: *style,
                    accent,
                    header: header_widget.as_deref(),
                    children,
                },
                depth,
            );
        }
        ControlWidget::Row {
            weights, children, ..
        } => spawn_row(parent, weights, children, depth, accent),
        ControlWidget::Grid {
            columns, children, ..
        } => spawn_grid(parent, *columns, children, depth, accent),
        ControlWidget::Select {
            id,
            value,
            options,
            disabled,
            compact,
            ..
        } => {
            let compact = *compact || inline;
            let choice = Choice {
                id,
                labelled: !compact,
                value,
                options,
                disabled: *disabled,
                // Only a choice whose default is empty may be left empty; a
                // placeholder is what an empty well says, not leave to clear.
                clearable: value.is_empty(),
                accent,
            };
            spawn_choice(parent, choice, depth);
        }
        ControlWidget::Segmented {
            id,
            label,
            value,
            options,
            disabled,
            accent: own,
            ..
        } => {
            let accent = if *own == WidgetAccent::None {
                accent
            } else {
                *own
            };
            let choice = Choice {
                id,
                labelled: !label.is_empty() && !inline,
                value,
                options,
                disabled: *disabled,
                clearable: value.is_empty(),
                accent,
            };
            spawn_choice(parent, choice, depth);
        }
        ControlWidget::Text { id, .. } => spawn_text_row(parent, id, !inline, depth),
        ControlWidget::Button {
            id,
            variant,
            compact,
            ..
        } => {
            let key = button_key(*variant, accent);
            spawn_action_button(parent, id, key, *compact, ControlAction::Activate, depth);
        }
        ControlWidget::Toggle { id, value, .. } => spawn_toggle_row(parent, id, *value, depth),
        ControlWidget::Slider { id, .. } => spawn_slider_row(parent, id, depth),
        ControlWidget::Meter { id, segments, .. } => spawn_meter(parent, id, segments, depth),
        ControlWidget::LocalAction { id, .. } => spawn_action_button(
            parent,
            id,
            HudKey::raised(),
            true,
            ControlAction::LocalAction,
            depth,
        ),
        ControlWidget::Divider { id, .. } => spawn_divider(parent, id, depth),
        ControlWidget::Info {
            id, accent: own, ..
        } => {
            let tone = if *own == WidgetAccent::None {
                PanelTone::Primary
            } else {
                PanelTone::Accent(*own)
            };
            spawn_info_row(parent, id, tone, depth);
        }
        ControlWidget::Unknown => {}
    }
}

/// The key a server button variant draws as.
pub(super) fn button_key(variant: ButtonVariant, accent: WidgetAccent) -> HudKey {
    match variant {
        ButtonVariant::Primary => HudKey::flat()
            .with_accent(HudAccent::Search)
            .with_selected(true),
        ButtonVariant::Danger => HudKey::flat()
            .with_accent(HudAccent::Hardware)
            .with_selected(true),
        ButtonVariant::Ghost => HudKey::flat().with_accent(hud_accent(accent)),
        ButtonVariant::Secondary | ButtonVariant::Unknown => {
            HudKey::raised().with_accent(hud_accent(accent))
        }
    }
}

/// Section trays side by side, wrapping onto their own rows when the panel
/// is too narrow for both.
fn spawn_sections(parent: &mut ChildSpawnerCommands, sections: &[ControlSection]) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            flex_wrap: FlexWrap::Wrap,
            column_gap: Val::Px(12.0),
            row_gap: Val::Px(12.0),
            align_items: AlignItems::Stretch,
            ..default()
        })
        .with_children(|bays| {
            for section in sections {
                spawn_section(bays, section);
            }
        });
}

fn spawn_section(bays: &mut ChildSpawnerCommands, section: &ControlSection) {
    let accent = section.accent;
    bays.spawn((
        Node {
            flex_grow: 1.0,
            flex_basis: Val::Px(TRAY_MIN_WIDTH),
            min_width: Val::Px(TRAY_MIN_WIDTH),
            flex_direction: FlexDirection::Column,
            padding: UiRect::all(Val::Px(12.0)),
            row_gap: Val::Px(10.0),
            ..default()
        },
        Chassis::tray(),
    ))
    .with_children(|tray| {
        tray.spawn(control_row(20.0)).with_children(|head| {
            head.spawn((
                EngravedLabel::new(&section.label).with_ink(LabelInk::Header),
                SectionHeading(section.id.clone()),
            ));
            head.spawn(spacer());
            head.spawn((
                Node {
                    display: Display::None,
                    height: Val::Px(18.0),
                    padding: UiRect::horizontal(Val::Px(9.0)),
                    align_items: AlignItems::Center,
                    ..default()
                },
                Chassis::well().with_radius(9.0),
                widget_panel(&section.id, ControlWidgetPanelRole::SectionBadge),
            ))
            .with_child(widget_text(
                &section.id,
                ControlTextRole::SectionBadge,
                PanelInk::new(TextRole::Mono, PanelTone::Badge),
            ));
        });
        for child in &section.children {
            spawn_widget(tray, child, 0, accent);
        }
        spawn_section_error(tray, &section.id);
        if let Some(scope) = &section.submit_action {
            spawn_staged_strip(tray, &section.id, scope);
        }
    });
}

fn spawn_section_error(tray: &mut ChildSpawnerCommands, section_id: &str) {
    tray.spawn((
        Node {
            display: Display::None,
            width: Val::Percent(100.0),
            padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
            column_gap: Val::Px(8.0),
            align_items: AlignItems::Center,
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(8.0)),
            ..default()
        },
        PanelFill::ErrorWash,
        widget_panel(section_id, ControlWidgetPanelRole::SectionError),
    ))
    .with_children(|line| {
        line.spawn(widget_text(
            section_id,
            ControlTextRole::SectionError,
            PanelInk::new(TextRole::Body, PanelTone::Error),
        ));
    });
}

/// Shown while the section's scope holds unapplied edits: how many, and
/// keys that apply or discard them.
fn spawn_staged_strip(tray: &mut ChildSpawnerCommands, section_id: &str, scope: &str) {
    tray.spawn((
        Node {
            display: Display::None,
            width: Val::Percent(100.0),
            padding: UiRect::new(Val::Px(10.0), Val::Px(5.0), Val::Px(4.0), Val::Px(4.0)),
            column_gap: Val::Px(8.0),
            align_items: AlignItems::Center,
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(10.0)),
            ..default()
        },
        PanelFill::DirtyWash,
        widget_panel(section_id, ControlWidgetPanelRole::SectionStaged),
    ))
    .with_children(|strip| {
        strip.spawn(widget_text(
            section_id,
            ControlTextRole::StagedCount,
            PanelInk::new(TextRole::Label, PanelTone::Dirty),
        ));
        strip.spawn(spacer());
        strip
            .spawn((
                key_node(false),
                HudKey::raised(),
                widget_button(scope, ControlAction::DiscardScope),
            ))
            .with_child((Text::new("Discard"), HudKeyLabel));
        strip
            .spawn((
                key_node(false),
                HudKey::flat()
                    .with_accent(HudAccent::Search)
                    .with_selected(true),
                widget_button(scope, ControlAction::Activate),
            ))
            .with_child((Text::new("Apply"), HudKeyLabel));
    });
}

struct GroupSpec<'a> {
    id: &'a str,
    collapsible: bool,
    style: GroupStyle,
    accent: WidgetAccent,
    header: Option<&'a ControlWidget>,
    children: &'a [ControlWidget],
}

fn spawn_group(parent: &mut ChildSpawnerCommands, group: GroupSpec, depth: usize) {
    let card = group.style == GroupStyle::Card;
    let mut column = indented_column(depth);
    column.row_gap = Val::Px(8.0);
    if card {
        column.padding.left = Val::Px(depth as f32 * GROUP_INDENT + 10.0);
        column.border = UiRect::left(Val::Px(2.0));
    }
    let mut entity = parent.spawn(column);
    if card {
        entity.insert(PanelFill::AccentBar(group.accent));
    }
    entity.with_children(|column| {
        spawn_group_header(column, &group, card);
        spawn_widget_detail(column, group.id);
        let mut body = Node {
            width: Val::Percent(100.0),
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(8.0),
            ..default()
        };
        if group.style == GroupStyle::Inline {
            body.flex_direction = FlexDirection::Row;
            body.flex_wrap = FlexWrap::Wrap;
            body.column_gap = Val::Px(10.0);
            body.align_items = AlignItems::Center;
        }
        column
            .spawn((
                body,
                widget_panel(group.id, ControlWidgetPanelRole::GroupChildren),
            ))
            .with_children(|body| {
                for child in group.children {
                    spawn_widget(body, child, depth + 1, group.accent);
                }
            });
    });
}

/// A group's heading row: its label (with an animated chevron when
/// collapsible) and the server's header widget on the right.
fn spawn_group_header(column: &mut ChildSpawnerCommands, group: &GroupSpec, card: bool) {
    let tone = if card {
        PanelTone::Accent(group.accent)
    } else {
        PanelTone::Header
    };
    let heading = PanelInk::new(TextRole::Label, tone);
    column.spawn(control_row(26.0)).with_children(|row| {
        if group.collapsible {
            row.spawn((
                Button,
                Node {
                    flex_grow: 1.0,
                    min_width: Val::Px(0.0),
                    height: Val::Px(CONTROL_HEIGHT),
                    padding: UiRect::horizontal(Val::Px(4.0)),
                    column_gap: Val::Px(6.0),
                    justify_content: JustifyContent::FlexStart,
                    align_items: AlignItems::Center,
                    overflow: Overflow::clip(),
                    ..default()
                },
                widget_button(group.id, ControlAction::ToggleGroup),
            ))
            .with_children(|header| {
                spawn_expand_arrow(header, ExpandArrowTarget::ControlGroup(group.id.to_owned()));
                header.spawn(widget_text(group.id, ControlTextRole::Heading, heading));
            });
        } else {
            row.spawn((
                widget_text(group.id, ControlTextRole::Heading, heading),
                Node {
                    flex_grow: 1.0,
                    min_width: Val::Px(0.0),
                    ..default()
                },
            ));
        }
        if let Some(header) = group.header {
            match header {
                ControlWidget::Select { id, options, .. } if options.len() >= 3 => {
                    // Uniform width across sibling groups (e.g. X/Y/Z axis cards)
                    // so every dropdown trigger aligns vertically.
                    row.spawn(Node {
                        width: Val::Percent(HEADER_SELECT_WIDTH_PERCENT),
                        flex_shrink: 0.0,
                        min_width: Val::Px(0.0),
                        ..default()
                    })
                    .with_children(|slot| spawn_select_row(slot, id, true, true, 0));
                }
                _ => {
                    row.spawn(Node {
                        flex_shrink: 0.0,
                        min_width: Val::Px(0.0),
                        ..default()
                    })
                    .with_children(|slot| spawn_widget(slot, header, 0, group.accent));
                }
            }
        }
    });
}

/// Children side by side, sharing the width by the server's weights; a
/// zero weight keeps a child at its own size.
fn spawn_row(
    parent: &mut ChildSpawnerCommands,
    weights: &[f32],
    children: &[ControlWidget],
    depth: usize,
    accent: WidgetAccent,
) {
    parent
        .spawn(Node {
            padding: UiRect::left(Val::Px(depth as f32 * GROUP_INDENT)),
            flex_wrap: FlexWrap::Wrap,
            column_gap: Val::Px(ROW_GAP),
            row_gap: Val::Px(ROW_GAP),
            ..control_row(CONTROL_HEIGHT)
        })
        .with_children(|row| {
            for (index, child) in children.iter().enumerate() {
                let weight = weights.get(index).copied().unwrap_or(1.0).max(0.0);
                let weighted = weight > 0.0;
                row.spawn(Node {
                    flex_grow: weight,
                    flex_shrink: if weighted { 1.0 } else { 0.0 },
                    flex_basis: if weighted { Val::Px(0.0) } else { Val::Auto },
                    min_width: Val::Px(if weighted { ROW_SLOT_MIN_WIDTH } else { 0.0 }),
                    ..default()
                })
                .with_children(|slot| spawn_widget_in(slot, child, 0, accent, true));
            }
        });
}

fn spawn_grid(
    parent: &mut ChildSpawnerCommands,
    columns: GridColumns,
    children: &[ControlWidget],
    depth: usize,
    accent: WidgetAccent,
) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            display: Display::Grid,
            grid_template_columns: RepeatedGridTrack::flex(u16::from(columns.count()), 1.0),
            column_gap: Val::Px(10.0),
            row_gap: Val::Px(8.0),
            padding: UiRect::left(Val::Px(depth as f32 * GROUP_INDENT)),
            ..default()
        })
        .with_children(|grid| {
            for child in children {
                grid.spawn(Node {
                    min_width: Val::Px(0.0),
                    ..default()
                })
                .with_children(|cell| spawn_widget(cell, child, 0, accent));
            }
        });
}

/// A server choice (select or segmented), drawn by how many options it has.
struct Choice<'a> {
    id: &'a str,
    labelled: bool,
    value: &'a str,
    options: &'a [ControlOption],
    disabled: bool,
    /// The choice may be left empty: a single option can be unchecked.
    clearable: bool,
    accent: WidgetAccent,
}

/// A choice as [`choice_form`] picks: a muted well with nothing to pick, a
/// checkbox for one option, a two-segment switch for two, and a combobox
/// past that. The server's kind is only a hint.
fn spawn_choice(parent: &mut ChildSpawnerCommands, choice: Choice, depth: usize) {
    match choice_form(choice.options.len(), choice.clearable) {
        ChoiceForm::Unavailable => spawn_unavailable_row(parent, choice.id, choice.labelled, depth),
        ChoiceForm::Checkbox { clearable } => {
            spawn_choice_checkbox_row(parent, choice.id, choice.labelled, clearable, depth);
        }
        ChoiceForm::Toggle => {
            let selected = choice
                .options
                .iter()
                .position(|option| option.value == choice.value)
                .unwrap_or(0);
            let group = HudSegmented {
                selected,
                accent: hud_accent(choice.accent),
                disabled: choice.disabled,
            };
            spawn_segmented_row(parent, choice.id, choice.labelled, group, 2, depth);
        }
        ChoiceForm::Combobox => {
            spawn_select_row(parent, choice.id, !choice.labelled, choice.labelled, depth);
        }
    }
}

/// A choice with nothing to pick: a muted, disabled well that says so.
fn spawn_unavailable_row(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    labelled: bool,
    depth: usize,
) {
    parent
        .spawn(indented_column(depth))
        .with_children(|column| {
            column
                .spawn(control_row(CONTROL_HEIGHT))
                .with_children(|row| {
                    if labelled {
                        row.spawn(label_column(control_id));
                    }
                    row.spawn((
                        Node {
                            justify_content: JustifyContent::FlexStart,
                            padding: UiRect::horizontal(Val::Px(WELL_PADDING)),
                            ..key_node(true)
                        },
                        Chassis::well(),
                    ))
                    .with_child((
                        text(NO_OPTIONS, PanelInk::new(TextRole::Body, PanelTone::Muted)),
                        TextLayout::new_with_no_wrap(),
                    ));
                });
            spawn_widget_detail(column, control_id);
        });
}

/// A choice of one option: a checkbox labelled with it. A required option
/// shows checked and disabled.
fn spawn_choice_checkbox_row(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    labelled: bool,
    clearable: bool,
    depth: usize,
) {
    parent
        .spawn(indented_column(depth))
        .with_children(|column| {
            column.spawn(control_row(26.0)).with_children(|row| {
                if labelled {
                    row.spawn(label_column(control_id));
                }
                row.spawn((
                    Node {
                        width: Val::Px(38.0),
                        height: Val::Px(20.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    HudToggle::default(),
                    widget_button(control_id, ControlAction::ToggleChoice { clearable }),
                ));
                row.spawn((
                    widget_text(
                        control_id,
                        ControlTextRole::OptionLabel(0),
                        PanelInk::new(TextRole::Control, PanelTone::Primary),
                    ),
                    Node {
                        flex_grow: 1.0,
                        min_width: Val::Px(0.0),
                        ..default()
                    },
                ));
            });
            spawn_widget_detail(column, control_id);
        });
}

/// A label beside a raised key showing the selected option; the key opens
/// the floating dropdown. A compact select is the key alone.
pub(super) fn spawn_select_row(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    compact: bool,
    fill_width: bool,
    depth: usize,
) {
    parent
        .spawn(indented_column(depth))
        .with_children(|column| {
            column
                .spawn(control_row(CONTROL_HEIGHT))
                .with_children(|row| {
                    if !compact {
                        row.spawn(label_column(control_id));
                    }
                    let mut button_node = Node {
                        justify_content: JustifyContent::SpaceBetween,
                        max_width: Val::Percent(100.0),
                        ..key_node(fill_width)
                    };
                    if fill_width && compact {
                        button_node.width = Val::Percent(100.0);
                    }
                    let mut key = row.spawn((
                        button_node,
                        HudKey::raised(),
                        widget_button(control_id, ControlAction::ToggleDropdown),
                    ));
                    // A key that is not stretched to its row grows to its
                    // widest option, so the value it shows is never cut.
                    if !fill_width {
                        key.insert(FitToOptions);
                    }
                    key.with_children(|key| {
                        key.spawn(option_measure((
                            HudKeyLabel,
                            super::ControlWidgetText {
                                control_id: control_id.to_owned(),
                                role: ControlTextRole::OptionMeasure,
                            },
                        )));
                        key.spawn(Node {
                            flex_grow: 1.0,
                            min_width: Val::Px(0.0),
                            overflow: Overflow::clip(),
                            align_items: AlignItems::Center,
                            ..default()
                        })
                        .with_child((
                            Text::new(""),
                            TextLayout::new_with_no_wrap(),
                            HudKeyLabel,
                            super::ControlWidgetText {
                                control_id: control_id.to_owned(),
                                role: ControlTextRole::Value,
                            },
                        ));
                        spawn_hud_icon(key, HudIcon::ChevronDown, 12.0, LabelInk::Muted);
                    });
                });
            spawn_widget_detail(column, control_id);
        });
}

/// A recessed track of keys, one per option; a press picks that option.
fn spawn_segmented_row(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    labelled: bool,
    group: HudSegmented,
    count: usize,
    depth: usize,
) {
    parent
        .spawn(indented_column(depth))
        .with_children(|column| {
            column
                .spawn(control_row(CONTROL_HEIGHT + 6.0))
                .with_children(|row| {
                    if labelled {
                        row.spawn(label_column(control_id));
                    }
                    row.spawn((
                        Node {
                            flex_grow: 1.0,
                            min_width: Val::Px(0.0),
                            padding: UiRect::all(Val::Px(3.0)),
                            column_gap: Val::Px(3.0),
                            ..default()
                        },
                        group,
                        widget_panel(control_id, ControlWidgetPanelRole::SegmentedTrack),
                    ))
                    .with_children(|track| {
                        for index in 0..count {
                            track
                                .spawn((
                                    Node {
                                        flex_basis: Val::Px(0.0),
                                        height: Val::Px(CONTROL_HEIGHT - 2.0),
                                        padding: UiRect::horizontal(Val::Px(8.0)),
                                        column_gap: Val::Px(6.0),
                                        ..key_node(true)
                                    },
                                    HudKey::flat(),
                                    HudSegment(index),
                                    widget_button(control_id, ControlAction::SelectOption(index)),
                                ))
                                .with_children(|key| {
                                    key.spawn((
                                        Text::new(""),
                                        TextLayout::new_with_no_wrap(),
                                        HudKeyLabel,
                                        super::ControlWidgetText {
                                            control_id: control_id.to_owned(),
                                            role: ControlTextRole::OptionLabel(index),
                                        },
                                    ));
                                });
                        }
                    });
                });
            spawn_widget_detail(column, control_id);
        });
}

/// A label beside a recessed well showing the value; pressing the well
/// takes keyboard focus for typing.
pub(super) fn spawn_text_row(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    labelled: bool,
    depth: usize,
) {
    parent
        .spawn(indented_column(depth))
        .with_children(|column| {
            column
                .spawn(control_row(CONTROL_HEIGHT + 2.0))
                .with_children(|row| {
                    if labelled {
                        row.spawn(label_column(control_id));
                    }
                    row.spawn((
                        Node {
                            justify_content: JustifyContent::FlexStart,
                            column_gap: Val::Px(4.0),
                            height: Val::Px(CONTROL_HEIGHT + 2.0),
                            padding: UiRect::horizontal(Val::Px(WELL_PADDING)),
                            ..key_node(true)
                        },
                        Chassis::well(),
                        Outline::new(Val::Px(0.0), Val::Px(1.0), Color::NONE),
                        Button,
                        widget_button(control_id, ControlAction::FocusText),
                    ))
                    .with_children(|well| {
                        well.spawn((
                            widget_text(
                                control_id,
                                ControlTextRole::Prefix,
                                PanelInk::new(TextRole::Mono, PanelTone::Muted),
                            ),
                            TextLayout::new_with_no_wrap(),
                            Node {
                                flex_shrink: 0.0,
                                ..default()
                            },
                        ));
                        spawn_text_field_viewport_with_extra(
                            well,
                            TextFieldBinding::ControlPanel(control_id.to_owned()),
                            widget_text(
                                control_id,
                                ControlTextRole::Value,
                                PanelInk::new(TextRole::Body, PanelTone::Primary),
                            ),
                            |viewport| {
                                viewport.spawn((
                                    widget_text(
                                        control_id,
                                        ControlTextRole::Placeholder,
                                        PanelInk::new(TextRole::Body, PanelTone::Muted),
                                    ),
                                    TextLayout::new_with_no_wrap(),
                                    Node {
                                        flex_shrink: 0.0,
                                        ..default()
                                    },
                                ));
                            },
                        );
                    });
                });
            spawn_widget_detail(column, control_id);
        });
}

/// A key: a server button, a local action, or the swap between two poles.
pub(super) fn spawn_action_button(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    key: HudKey,
    compact: bool,
    action: ControlAction,
    depth: usize,
) {
    let local = action == ControlAction::LocalAction;
    let role = if local {
        ControlTextRole::ActionCaption
    } else {
        ControlTextRole::Label
    };
    // A local action is a small glyph key, such as the swap between poles.
    let padding = if local { 8.0 } else { 12.0 };
    let mut column = indented_column(depth);
    if compact {
        column.width = Val::Auto;
        column.align_items = AlignItems::FlexStart;
    }
    parent.spawn(column).with_children(|column| {
        column
            .spawn((
                Node {
                    width: if compact {
                        Val::Auto
                    } else {
                        Val::Percent(100.0)
                    },
                    padding: UiRect::horizontal(Val::Px(padding)),
                    ..key_node(false)
                },
                key,
                widget_button(control_id, action),
            ))
            .with_child((
                Text::new(""),
                HudKeyLabel,
                super::ControlWidgetText {
                    control_id: control_id.to_owned(),
                    role,
                },
            ));
        spawn_widget_detail(column, control_id);
    });
}

/// A label beside an on/off switch.
pub(super) fn spawn_toggle_row(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    on: bool,
    depth: usize,
) {
    parent
        .spawn(indented_column(depth))
        .with_children(|column| {
            column.spawn(control_row(26.0)).with_children(|row| {
                row.spawn((
                    widget_text(
                        control_id,
                        ControlTextRole::Label,
                        PanelInk::new(TextRole::Control, PanelTone::Secondary),
                    ),
                    Node {
                        flex_grow: 1.0,
                        ..default()
                    },
                ));
                row.spawn((
                    Node {
                        width: Val::Px(38.0),
                        height: Val::Px(20.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    HudToggle { on, ..default() },
                    widget_button(control_id, ControlAction::ToggleBool),
                ));
            });
            spawn_widget_detail(column, control_id);
        });
}

/// A label and value readout over a dot-matrix display with a needle; the
/// display is the drag target.
fn spawn_slider_row(parent: &mut ChildSpawnerCommands, control_id: &str, depth: usize) {
    let mut column = indented_column(depth);
    column.row_gap = Val::Px(6.0 - NEEDLE_OVERHANG_PX);
    parent.spawn(column).with_children(|column| {
        column
            .spawn(Node {
                width: Val::Percent(100.0),
                column_gap: Val::Px(6.0),
                align_items: AlignItems::Baseline,
                ..default()
            })
            .with_children(|head| {
                head.spawn((
                    widget_text(
                        control_id,
                        ControlTextRole::Label,
                        PanelInk::new(TextRole::Control, PanelTone::Secondary),
                    ),
                    Node {
                        flex_grow: 1.0,
                        ..default()
                    },
                ));
                head.spawn(widget_text(
                    control_id,
                    ControlTextRole::Value,
                    PanelInk::new(TextRole::Mono, PanelTone::Readout),
                ));
                head.spawn(widget_text(
                    control_id,
                    ControlTextRole::Unit,
                    PanelInk::new(TextRole::Mono, PanelTone::Muted),
                ));
            });
        column.spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Px(SLIDER_GLASS + 2.0 * NEEDLE_OVERHANG_PX),
                ..default()
            },
            DotMatrix::slider(0.0),
            HudInteraction::default(),
            RelativeCursorPosition::default(),
            widget_button(control_id, ControlAction::SliderDrag),
            widget_panel(control_id, ControlWidgetPanelRole::SliderFill),
        ));
        spawn_widget_detail(column, control_id);
    });
}

/// A labelled dot-matrix meter with a readout, and a legend of its
/// segments.
fn spawn_meter(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    segments: &[MeterSegment],
    depth: usize,
) {
    let mut column = indented_column(depth);
    column.row_gap = Val::Px(5.0);
    parent.spawn(column).with_children(|column| {
        column.spawn(control_row(20.0)).with_children(|row| {
            row.spawn((
                widget_text(
                    control_id,
                    ControlTextRole::Heading,
                    PanelInk::new(TextRole::Label, PanelTone::Secondary),
                ),
                Node {
                    flex_shrink: 0.0,
                    ..default()
                },
            ));
            row.spawn((
                Node {
                    flex_grow: 1.0,
                    min_width: Val::Px(40.0),
                    height: Val::Px(METER_HEIGHT),
                    ..default()
                },
                meter_display(segments),
                widget_panel(control_id, ControlWidgetPanelRole::MeterDisplay),
            ));
            row.spawn(widget_text(
                control_id,
                ControlTextRole::MeterValue,
                PanelInk::new(TextRole::Mono, PanelTone::Readout),
            ));
        });
        column.spawn((
            widget_text(
                control_id,
                ControlTextRole::MeterLegend,
                PanelInk::new(TextRole::Label, PanelTone::Muted),
            ),
            widget_panel(control_id, ControlWidgetPanelRole::Detail),
        ));
    });
}

/// What a meter's display shows: one segment as a filled meter, several as
/// adjacent runs of columns in their ramp tones.
pub(super) fn meter_display(segments: &[MeterSegment]) -> DotMatrix {
    if let [segment] = segments {
        return DotMatrix::meter(segment.clamped_fraction());
    }
    let mut levels = Vec::new();
    for segment in segments {
        let columns = (segment.clamped_fraction() * METER_COLUMNS as f32).round() as usize;
        if columns == 0 {
            continue;
        }
        let tone = meter_tone(segment.tone);
        levels.extend(std::iter::repeat_n(
            ColumnLevel { level: 1.0, tone },
            columns,
        ));
        levels.push(ColumnLevel {
            level: 0.0,
            tone: 0,
        });
    }
    let total = (METER_COLUMNS + segments.len()).min(MAX_LEVEL_COLUMNS);
    levels.truncate(total);
    levels.resize(
        total,
        ColumnLevel {
            level: 0.0,
            tone: 0,
        },
    );
    DotMatrix::levels(levels)
}

/// Which of the theme's three meter ramp colors a tone uses.
fn meter_tone(tone: MeterTone) -> u8 {
    match tone {
        MeterTone::Primary | MeterTone::Cyan | MeterTone::Hardware | MeterTone::Unknown => 0,
        MeterTone::Secondary | MeterTone::Emerald | MeterTone::Search => 1,
        MeterTone::Tertiary | MeterTone::Slate => 2,
    }
}

/// A hairline rule, with the server's label in the middle when it has one.
fn spawn_divider(parent: &mut ChildSpawnerCommands, control_id: &str, depth: usize) {
    let rule = || {
        (
            Node {
                flex_grow: 1.0,
                height: Val::Px(1.0),
                ..default()
            },
            PanelFill::Rule,
        )
    };
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            padding: UiRect::left(Val::Px(depth as f32 * GROUP_INDENT)),
            margin: UiRect::vertical(Val::Px(2.0)),
            column_gap: Val::Px(8.0),
            align_items: AlignItems::Center,
            ..default()
        })
        .with_children(|line| {
            line.spawn(rule());
            line.spawn(widget_text(
                control_id,
                ControlTextRole::Heading,
                PanelInk::new(TextRole::Label, PanelTone::Muted),
            ));
            line.spawn(rule());
        });
}

/// A non-interactive status or diagnostic row showing a label and read-only value.
fn spawn_info_row(
    parent: &mut ChildSpawnerCommands,
    control_id: &str,
    tone: PanelTone,
    depth: usize,
) {
    parent
        .spawn(indented_column(depth))
        .with_children(|column| {
            column.spawn(control_row(20.0)).with_children(|row| {
                row.spawn(label_column(control_id));
                row.spawn((
                    widget_text(
                        control_id,
                        ControlTextRole::InfoValue,
                        PanelInk::new(TextRole::Body, tone),
                    ),
                    Node {
                        flex_grow: 1.0,
                        min_width: Val::Px(0.0),
                        ..default()
                    },
                ));
            });
        });
}

/// The server's secondary line, hidden while the widget has none, so a
/// server adding one needs no structural change.
fn spawn_widget_detail(parent: &mut ChildSpawnerCommands, control_id: &str) {
    parent.spawn((
        widget_text(
            control_id,
            ControlTextRole::Detail,
            PanelInk::new(TextRole::Body, PanelTone::Muted),
        ),
        widget_panel(control_id, ControlWidgetPanelRole::Detail),
    ));
}

fn indented_column(depth: usize) -> Node {
    Node {
        width: Val::Percent(100.0),
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(4.0),
        padding: UiRect::left(Val::Px(depth as f32 * GROUP_INDENT)),
        ..default()
    }
}

/// The swap glyph for a local action with the swap icon, else its label.
pub(super) fn action_caption(icon: Option<&str>, label: &str) -> String {
    match icon {
        Some("swap") => SWAP_GLYPH.to_owned(),
        _ => label.to_owned(),
    }
}
