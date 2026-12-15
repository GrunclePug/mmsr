//! The controls sheet: a pause-menu screen listing every [`Action`] with
//! what it is bound to, built from the bindings table itself so it lists
//! exactly what the viewer answers to. Each action's slots rebind it (see
//! [`BindingEditor`]), a held one can be made to toggle, and a filter box
//! narrows the list.

use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::ui::{FocusPolicy, RelativeCursorPosition};

use crate::hud_style::{Chassis, EngravedLabel, HudKey, HudKeyLabel, HudTheme, LabelInk, TextRole};
use crate::input_bindings::{
    Action, ActionCategory, BindingEditor, BindingSlot, ControlBindings, HoldMode, SLOT_COUNT,
};
use crate::menu_style::{
    key_node, menu_chassis, spawn_key, spawn_menu_head, spawn_menu_key, MenuInk, MenuText,
};
use crate::text_entry::{TextEntry, TextEntryBox, TextEntryTarget};
use crate::text_field_view::{spawn_text_field_viewport, TextFieldBinding};
use crate::{
    display_if, set_button_color, set_disabled_button_color, ButtonFace, PauseMenuState,
    PauseScreen, ViewerUiButton, ViewerUiPanel,
};

const SHEET_WIDTH: f32 = 860.0;
const SLOT_WIDTH: f32 = 124.0;
const MODE_WIDTH: f32 = 62.0;
const RESET_WIDTH: f32 = 52.0;
const CELL_GAP: f32 = 6.0;
const CELL_HEIGHT: f32 = 22.0;
/// The slots side by side, where a row without its own shows what it
/// follows.
const BINDINGS_WIDTH: f32 = SLOT_WIDTH * SLOT_COUNT as f32 + CELL_GAP * (SLOT_COUNT as f32 - 1.0);
/// Pixels one line of a mouse wheel scrolls the list.
const WHEEL_LINE_PIXELS: f32 = 28.0;
const SCROLLBAR_WIDTH: f32 = 8.0;
/// Shortest the scrollbar's thumb gets, as a fraction of its track.
const MIN_THUMB_FRACTION: f32 = 0.08;
/// Most conflicts listed at once.
const SHOWN_CONFLICTS: usize = 3;

const EXPLAINER: &str = "Click a slot, then press a key, a mouse button or a combination \
such as Ctrl+Z; press it twice quickly to bind a double-tap. Esc cancels and Backspace \
empties the slot. Hold / Toggle picks whether a held control stays on until pressed \
again. Greyed rows follow the control they name. Changes are saved as you make them.";

const TEXT_INK: MenuInk = MenuInk::PRIMARY;
const MUTED_INK: MenuInk = MenuInk::MUTED;
const BINDING_INK: MenuInk = MenuInk::Highlight;
const CONFLICT_INK: MenuInk = MenuInk::Error;
const CAPTURING_INK: MenuInk = MenuInk::PRIMARY;

/// The filter the list is narrowed by, and whether it is being typed.
#[derive(Resource, Default)]
pub struct ControlsSheetState {
    filter: String,
    editing_filter: bool,
    session_viewport: bool,
}

impl ControlsSheetState {
    pub fn with_session_viewport(session_viewport: bool) -> Self {
        Self {
            session_viewport,
            ..Self::default()
        }
    }

    fn shows_action(&self, bindings: &ControlBindings, action: Action, needle: &str) -> bool {
        (action != Action::SessionGenerateHere || self.session_viewport)
            && (needle.is_empty() || matches_filter(bindings, action, needle))
    }
}

/// A button on the sheet.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlsSheetButton {
    /// Captures a new binding for one slot.
    Slot(BindingSlot),
    HoldMode(Action),
    Reset(Action),
    ResetAll,
    Filter,
}

/// A text the sheet keeps current.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlsSheetText {
    Slot(BindingSlot),
    HoldMode(Action),
    /// What an action without slots of its own is bound to.
    Follows(Action),
    Filter,
    /// Conflicts, and why the last change was not made.
    Warnings,
    NoMatches,
}

/// A part of the sheet that shows only at times.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlsSheetPart {
    /// An action's row, shown while it matches the filter.
    Row(Action),
    /// A category's title, shown while any of its rows is.
    Category(ActionCategory),
    /// Covers the screen while a binding is captured, so the click that
    /// binds a mouse button presses nothing under it.
    CaptureShield,
}

/// The list the mouse wheel scrolls: a window onto its content.
#[derive(Component)]
pub struct ControlsSheetList;

/// Everything the list holds, as tall as all of it.
#[derive(Component)]
pub struct ControlsSheetListContent;

/// The scrollbar beside the list: its track, which a press or drag scrolls
/// to, and the thumb showing which part of the list is in view.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlsSheetScrollbar {
    Track,
    Thumb,
}

pub(crate) fn spawn_controls_sheet(overlay: &mut ChildSpawnerCommands) {
    let mut panel = menu_chassis(ViewerUiPanel::PauseControls, SHEET_WIDTH);
    panel.0.height = Val::Percent(100.0);
    overlay.spawn(panel).with_children(|sheet| {
        spawn_menu_head(sheet, "Controls", &[]);
        sheet.spawn((Text::new(EXPLAINER), MenuText::body(MUTED_INK)));
        sheet
            .spawn((
                Button,
                Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Px(30.0),
                    padding: UiRect::horizontal(Val::Px(12.0)),
                    align_items: AlignItems::Center,
                    overflow: Overflow::clip(),
                    ..default()
                },
                Chassis::well(),
                ControlsSheetButton::Filter,
                TextEntryBox(TextEntryTarget::ControlsFilter),
            ))
            .with_children(|well| {
                spawn_text_field_viewport(
                    well,
                    TextFieldBinding::Entry(TextEntryTarget::ControlsFilter),
                    (
                        Text::default(),
                        MenuText::body(TEXT_INK),
                        ControlsSheetText::Filter,
                    ),
                );
            });
        sheet.spawn((
            Text::default(),
            MenuText::body(CONFLICT_INK),
            ControlsSheetText::Warnings,
        ));
        sheet
            .spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_grow: 1.0,
                    flex_shrink: 1.0,
                    min_height: Val::Px(0.0),
                    padding: UiRect::all(Val::Px(8.0)),
                    column_gap: Val::Px(CELL_GAP),
                    ..default()
                },
                Chassis::tray(),
            ))
            .with_children(|list_area| {
                list_area
                    .spawn((
                        Node {
                            flex_grow: 1.0,
                            flex_direction: FlexDirection::Column,
                            overflow: Overflow::scroll_y(),
                            ..default()
                        },
                        ScrollPosition::default(),
                        ControlsSheetList,
                    ))
                    .with_children(|list| {
                        // Never shrunk to the window, so rows keep their
                        // height and the window scrolls over them.
                        list.spawn((
                            Node {
                                width: Val::Percent(100.0),
                                flex_shrink: 0.0,
                                flex_direction: FlexDirection::Column,
                                row_gap: Val::Px(2.0),
                                padding: UiRect::horizontal(Val::Px(4.0)),
                                ..default()
                            },
                            ControlsSheetListContent,
                        ))
                        .with_children(|content| {
                            for category in ActionCategory::ALL {
                                spawn_category(content, category);
                            }
                            content.spawn((
                                Text::new("No control matches the filter."),
                                MenuText::body(MUTED_INK),
                                ControlsSheetText::NoMatches,
                            ));
                        });
                    });
                list_area
                    .spawn((
                        Node {
                            width: Val::Px(SCROLLBAR_WIDTH),
                            height: Val::Percent(100.0),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        Chassis::well().with_radius(SCROLLBAR_WIDTH * 0.5),
                        Interaction::default(),
                        FocusPolicy::Block,
                        RelativeCursorPosition::default(),
                        ControlsSheetScrollbar::Track,
                    ))
                    .with_child((
                        Node {
                            position_type: PositionType::Absolute,
                            width: Val::Percent(100.0),
                            ..default()
                        },
                        Chassis::raised().with_radius(SCROLLBAR_WIDTH * 0.5),
                        ControlsSheetScrollbar::Thumb,
                    ));
            });
        sheet
            .spawn(Node {
                width: Val::Percent(100.0),
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|footer| {
                spawn_key(
                    footer,
                    HudKey::raised(),
                    Node {
                        flex_grow: 1.0,
                        flex_basis: Val::Px(0.0),
                        ..key_node()
                    },
                    ControlsSheetButton::ResetAll,
                    Text::new("Reset all"),
                );
                footer
                    .spawn(Node {
                        flex_grow: 1.0,
                        flex_basis: Val::Px(0.0),
                        ..default()
                    })
                    .with_children(|back| {
                        spawn_menu_key(back, ViewerUiButton::PauseBack, "Back");
                    });
            });
    });
    overlay.spawn((
        Node {
            display: Display::None,
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            top: Val::Px(0.0),
            bottom: Val::Px(0.0),
            ..default()
        },
        ZIndex(1),
        Interaction::default(),
        FocusPolicy::Block,
        ControlsSheetPart::CaptureShield,
    ));
}

fn spawn_category(list: &mut ChildSpawnerCommands, category: ActionCategory) {
    list.spawn((
        EngravedLabel::new(category.title()).with_ink(LabelInk::Header),
        Node {
            margin: UiRect::new(Val::Px(2.0), Val::Px(0.0), Val::Px(10.0), Val::Px(4.0)),
            ..default()
        },
        ControlsSheetPart::Category(category),
    ));
    for &action in Action::ALL
        .iter()
        .filter(|action| action.category() == category)
    {
        list.spawn((
            Node {
                width: Val::Percent(100.0),
                min_height: Val::Px(CELL_HEIGHT + 4.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(CELL_GAP),
                ..default()
            },
            ControlsSheetPart::Row(action),
        ))
        .with_children(|row| spawn_row(row, action));
    }
}

fn spawn_row(row: &mut ChildSpawnerCommands, action: Action) {
    let own_row = action.rebindable() || action.shares_with().is_none();
    row.spawn((
        Text::new(action.description()),
        MenuText::body(if own_row { TEXT_INK } else { MUTED_INK }),
        Node {
            flex_grow: 1.0,
            flex_shrink: 1.0,
            ..default()
        },
    ));
    if action.rebindable() {
        for slot in 0..SLOT_COUNT {
            let slot = BindingSlot { action, slot };
            spawn_cell_button(
                row,
                ControlsSheetButton::Slot(slot),
                "",
                Some(ControlsSheetText::Slot(slot)),
                cell_node(SLOT_WIDTH),
            );
        }
    } else {
        row.spawn(Node {
            width: Val::Px(BINDINGS_WIDTH),
            flex_shrink: 0.0,
            flex_direction: FlexDirection::Column,
            ..default()
        })
        .with_children(|cell| {
            cell.spawn((
                Text::default(),
                MenuText::font_only(TextRole::Mono),
                ControlsSheetText::Follows(action),
            ));
            if let Some(other) = action.shares_with() {
                cell.spawn((
                    Text::new(format!("same as: {}", other.description())),
                    MenuText::new(TextRole::Label, MUTED_INK),
                ));
            }
        });
    }
    if action.can_toggle() {
        spawn_cell_button(
            row,
            ControlsSheetButton::HoldMode(action),
            "",
            Some(ControlsSheetText::HoldMode(action)),
            cell_node(MODE_WIDTH),
        );
    } else {
        row.spawn(cell_node(MODE_WIDTH));
    }
    if action.rebindable() || action.can_toggle() {
        spawn_cell_button(
            row,
            ControlsSheetButton::Reset(action),
            "Reset",
            None,
            cell_node(RESET_WIDTH),
        );
    } else {
        row.spawn(cell_node(RESET_WIDTH));
    }
}

fn cell_node(width: f32) -> Node {
    Node {
        width: Val::Px(width),
        min_height: Val::Px(CELL_HEIGHT),
        flex_shrink: 0.0,
        ..default()
    }
}

/// A keycap cell. A cell whose text the sheet keeps current colors it by
/// what it shows; any other takes the key's own ink.
fn spawn_cell_button(
    parent: &mut ChildSpawnerCommands,
    button: ControlsSheetButton,
    label: &str,
    text_kind: Option<ControlsSheetText>,
    node: Node,
) {
    let key = match button {
        ControlsSheetButton::Reset(_) => HudKey::flat(),
        _ => HudKey::raised(),
    };
    let mut entity = parent.spawn((
        Button,
        Node {
            padding: UiRect::horizontal(Val::Px(6.0)),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            overflow: Overflow::clip(),
            ..node
        },
        key,
        button,
    ));
    entity.with_children(|cell| match text_kind {
        Some(text_kind) => {
            cell.spawn((
                Text::new(label),
                MenuText::font_only(TextRole::Mono),
                text_kind,
            ));
        }
        None => {
            cell.spawn((Text::new(label), HudKeyLabel));
        }
    });
}

/// Carries out the sheet's buttons and takes the filter as it is typed.
/// While a binding is being captured, presses belong to the capture.
pub fn handle_controls_sheet_buttons(
    buttons: Query<(&Interaction, &ControlsSheetButton), Changed<Interaction>>,
    mut bindings: ResMut<ControlBindings>,
    mut editor: ResMut<BindingEditor>,
    mut text_entry: ResMut<TextEntry>,
    mut sheet: ResMut<ControlsSheetState>,
) {
    let pressed = buttons
        .iter()
        .filter(|(interaction, _)| **interaction == Interaction::Pressed)
        .map(|(_, button)| *button);
    for button in pressed {
        if editor.holds_input() {
            break;
        }
        match button {
            ControlsSheetButton::Slot(slot) => editor.begin(slot),
            ControlsSheetButton::HoldMode(action) => {
                bindings.switch_hold_mode(action);
                editor.set_notice(None);
            }
            ControlsSheetButton::Reset(action) if !bindings.is_default(action) => {
                bindings.reset(action);
                editor.set_notice(None);
            }
            ControlsSheetButton::Reset(_) => {}
            ControlsSheetButton::ResetAll if !bindings.all_default() => {
                bindings.reset_all();
                editor.set_notice(None);
            }
            ControlsSheetButton::ResetAll => {}
            ControlsSheetButton::Filter => {
                if text_entry.editing() != Some(TextEntryTarget::ControlsFilter) {
                    text_entry.begin(TextEntryTarget::ControlsFilter, &sheet.filter);
                }
            }
        }
    }
    if let Some(text) = text_entry.text(TextEntryTarget::ControlsFilter) {
        if sheet.filter != text {
            sheet.filter = text.to_owned();
        }
    }
    let editing_filter = text_entry.editing() == Some(TextEntryTarget::ControlsFilter);
    if sheet.editing_filter != editing_filter {
        sheet.editing_filter = editing_filter;
    }
}

/// How much of the list is in view and how far down it is scrolled, from
/// the last layout.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ListView {
    /// The window's height over the content's, at most 1.
    shown_fraction: f32,
    /// Farthest the list scrolls, in logical pixels.
    max_offset: f32,
}

impl ListView {
    fn of(window: &ComputedNode, content: &ComputedNode) -> Self {
        let (window_height, content_height) = (window.size().y, content.size().y);
        Self {
            shown_fraction: if content_height > 0.0 {
                (window_height / content_height).min(1.0)
            } else {
                1.0
            },
            max_offset: (content_height - window_height).max(0.0) * window.inverse_scale_factor(),
        }
    }

    fn scrolls(self) -> bool {
        self.max_offset >= 1.0
    }

    fn thumb_fraction(self) -> f32 {
        self.shown_fraction.max(MIN_THUMB_FRACTION)
    }

    /// Where the thumb's top stands down its track, as a fraction of it.
    fn thumb_top(self, offset: f32) -> f32 {
        if !self.scrolls() {
            return 0.0;
        }
        (offset / self.max_offset).clamp(0.0, 1.0) * (1.0 - self.thumb_fraction())
    }

    /// The offset that centers the thumb on `track_position` (0 at the
    /// track's top, 1 at its bottom).
    fn offset_at(self, track_position: f32) -> f32 {
        let travel = 1.0 - self.thumb_fraction();
        if travel <= 0.0 {
            return 0.0;
        }
        let top = track_position - self.thumb_fraction() * 0.5;
        (top / travel).clamp(0.0, 1.0) * self.max_offset
    }
}

type ListQuery<'w, 's> =
    Query<'w, 's, (&'static ComputedNode, &'static mut ScrollPosition), With<ControlsSheetList>>;

/// Scrolls the list with the mouse wheel while the sheet shows, and to
/// wherever its scrollbar's track is pressed or dragged; shows the
/// scrollbar while the list is taller than its window, its thumb over the
/// part in view.
pub fn scroll_controls_sheet(
    mut wheel: MessageReader<MouseWheel>,
    pause_menu: Res<PauseMenuState>,
    mut lists: ListQuery,
    contents: Query<&ComputedNode, With<ControlsSheetListContent>>,
    mut scrollbars: Query<(
        &mut Node,
        &ControlsSheetScrollbar,
        Option<&Interaction>,
        Option<&RelativeCursorPosition>,
    )>,
) {
    let pixels: f32 = wheel
        .read()
        .map(|event| match event.unit {
            MouseScrollUnit::Line => event.y * WHEEL_LINE_PIXELS,
            MouseScrollUnit::Pixel => event.y,
        })
        .sum();
    let showing = pause_menu.paused && pause_menu.screen == PauseScreen::Controls;
    let (Ok((window, mut position)), Ok(content)) = (lists.single_mut(), contents.single()) else {
        return;
    };
    let view = ListView::of(window, content);
    let dragged_to = scrollbars
        .iter()
        .find_map(|(_, part, interaction, cursor)| {
            (*part == ControlsSheetScrollbar::Track && interaction == Some(&Interaction::Pressed))
                .then(|| cursor.and_then(crate::cursor_fraction))
                .flatten()
        });
    let offset = match dragged_to {
        Some(cursor) if showing => view.offset_at(cursor.y),
        _ if showing => (position.y - pixels).clamp(0.0, view.max_offset),
        _ => position.y,
    };
    if position.y != offset {
        position.y = offset;
    }
    for (mut node, part, _, _) in &mut scrollbars {
        match part {
            ControlsSheetScrollbar::Track => {
                let display = display_if(view.scrolls());
                if node.display != display {
                    node.display = display;
                }
            }
            ControlsSheetScrollbar::Thumb => {
                let (top, height) = (
                    Val::Percent(view.thumb_top(offset) * 100.0),
                    Val::Percent(view.thumb_fraction() * 100.0),
                );
                if node.top != top || node.height != height {
                    node.top = top;
                    node.height = height;
                }
            }
        }
    }
}

/// Everything the sheet's texts and rows are drawn from.
type SheetTextQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Text,
        &'static mut TextColor,
        &'static mut Node,
        &'static ControlsSheetText,
    ),
>;

/// Writes the bindings, the filter and the warnings into the sheet, and
/// shows the rows the filter matches.
pub fn update_controls_sheet(
    bindings: Res<ControlBindings>,
    editor: Res<BindingEditor>,
    sheet: Res<ControlsSheetState>,
    theme: Res<HudTheme>,
    added: Query<(), Added<ControlsSheetText>>,
    mut texts: SheetTextQuery,
    mut parts: Query<(&mut Node, &ControlsSheetPart), Without<ControlsSheetText>>,
) {
    let changed =
        bindings.is_changed() || editor.is_changed() || sheet.is_changed() || theme.is_changed();
    if !changed && added.is_empty() {
        return;
    }
    let conflicts = bindings.conflicts();
    let conflicted = |slot: BindingSlot| {
        bindings.slots(slot.action)[slot.slot].is_some_and(|chord| {
            conflicts.iter().any(|conflict| {
                conflict.actions.contains(&slot.action) && conflict.chord.overlaps(chord)
            })
        })
    };
    let needle = sheet.filter.trim().to_lowercase();
    let shown = |action: Action| sheet.shows_action(&bindings, action, &needle);
    let any_shown = Action::ALL.iter().any(|&action| shown(action));

    for (mut text, mut color, mut node, kind) in &mut texts {
        let (shown_text, shown_ink) = match *kind {
            ControlsSheetText::Slot(slot) => {
                let (text, ink) = slot_text(&bindings, &editor, slot, conflicted(slot));
                (text, Some(ink))
            }
            ControlsSheetText::HoldMode(action) => (
                match bindings.hold_mode(action) {
                    HoldMode::Hold => "Hold".to_owned(),
                    HoldMode::Toggle => "Toggle".to_owned(),
                },
                Some(TEXT_INK),
            ),
            ControlsSheetText::Follows(action) => (bindings.label(action), Some(MUTED_INK)),
            // Colored by their own ink.
            ControlsSheetText::Filter => (filter_text(&sheet.filter, sheet.editing_filter), None),
            ControlsSheetText::Warnings => {
                let warnings = warnings_text(&editor, &conflicts);
                set_display(&mut node, !warnings.is_empty());
                (warnings, None)
            }
            ControlsSheetText::NoMatches => {
                set_display(&mut node, !any_shown);
                continue;
            }
        };
        if text.0 != shown_text {
            text.0 = shown_text;
        }
        if let Some(ink) = shown_ink {
            color.set_if_neq(TextColor(ink.color(&theme)));
        }
    }
    for (mut node, part) in &mut parts {
        let part_shown = match *part {
            ControlsSheetPart::Row(action) => shown(action),
            ControlsSheetPart::Category(category) => Action::ALL
                .iter()
                .any(|&action| action.category() == category && shown(action)),
            ControlsSheetPart::CaptureShield => editor.capturing().is_some(),
        };
        set_display(&mut node, part_shown);
    }
}

fn set_display(node: &mut Mut<Node>, shown: bool) {
    let display = display_if(shown);
    if node.display != display {
        node.display = display;
    }
}

/// Whether `action`'s description, category, binding or the action it
/// follows holds `needle` (lower case).
fn matches_filter(bindings: &ControlBindings, action: Action, needle: &str) -> bool {
    let follows = action.shares_with().map(Action::description);
    [
        Some(action.description()),
        Some(action.category().title()),
        follows,
    ]
    .into_iter()
    .flatten()
    .map(str::to_lowercase)
    .chain([bindings.label(action).to_lowercase()])
    .any(|haystack| haystack.contains(needle))
}

fn slot_text(
    bindings: &ControlBindings,
    editor: &BindingEditor,
    slot: BindingSlot,
    conflicted: bool,
) -> (String, MenuInk) {
    if editor.capturing() == Some(slot) {
        let prompt = match editor.pending() {
            Some(chord) => format!("{}, again?", chord.name()),
            None => "Press an input".to_owned(),
        };
        return (prompt, CAPTURING_INK);
    }
    match bindings.slots(slot.action)[slot.slot] {
        None => ("-".to_owned(), MUTED_INK),
        Some(chord) if conflicted => (chord.name(), CONFLICT_INK),
        Some(chord) => (chord.name(), BINDING_INK),
    }
}

fn filter_text(filter: &str, editing: bool) -> String {
    match (editing, filter.is_empty()) {
        (true, _) => filter.to_owned(),
        (false, true) => "Click to search the controls".to_owned(),
        (false, false) => filter.to_owned(),
    }
}

fn warnings_text(
    editor: &BindingEditor,
    conflicts: &[crate::input_bindings::BindingConflict],
) -> String {
    let conflict_lines = conflicts.iter().take(SHOWN_CONFLICTS).map(|conflict| {
        let [first, second] = conflict.actions;
        format!(
            "{} does both \"{}\" and \"{}\".",
            conflict.chord.name(),
            first.description(),
            second.description()
        )
    });
    let more = conflicts
        .len()
        .checked_sub(SHOWN_CONFLICTS)
        .filter(|&more| more > 0)
        .map(|more| format!("{more} more conflicts."));
    editor
        .notice()
        .map(str::to_owned)
        .into_iter()
        .chain(conflict_lines)
        .chain(more)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Colors the sheet's buttons: the slot being captured and a held action
/// that toggles show as active, and a reset with nothing to undo as
/// disabled.
pub fn update_controls_sheet_colors(
    bindings: Res<ControlBindings>,
    editor: Res<BindingEditor>,
    changed_interactions: Query<(), (With<ControlsSheetButton>, Changed<Interaction>)>,
    added: Query<(), Added<ControlsSheetButton>>,
    mut initialized: Local<bool>,
    mut buttons: Query<(&ControlsSheetButton, &Interaction, ButtonFace), With<Button>>,
) {
    if *initialized
        && !bindings.is_changed()
        && !editor.is_changed()
        && changed_interactions.is_empty()
        && added.is_empty()
    {
        return;
    }
    *initialized = true;

    for (button, interaction, color) in &mut buttons {
        let (available, active) = match *button {
            ControlsSheetButton::Slot(slot) => (true, editor.capturing() == Some(slot)),
            ControlsSheetButton::HoldMode(action) => {
                (true, bindings.hold_mode(action) == HoldMode::Toggle)
            }
            ControlsSheetButton::Reset(action) => (!bindings.is_default(action), false),
            ControlsSheetButton::ResetAll => (!bindings.all_default(), false),
            ControlsSheetButton::Filter => continue,
        };
        if available {
            set_button_color(color, active, interaction);
        } else {
            set_disabled_button_color(color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_work_appears_only_when_camera_paging_is_advertised() {
        let bindings = ControlBindings::default();
        for supported in [false, true] {
            let sheet = ControlsSheetState::with_session_viewport(supported);
            assert_eq!(
                sheet.shows_action(&bindings, Action::SessionGenerateHere, "request work"),
                supported
            );
            assert!(sheet.shows_action(&bindings, Action::ToggleGpuYield, ""));
        }
    }

    #[test]
    fn the_filter_matches_descriptions_categories_and_bindings() {
        let bindings = ControlBindings::default();
        assert!(matches_filter(&bindings, Action::Undo, "undo"));
        assert!(matches_filter(&bindings, Action::Undo, "editing"));
        assert!(matches_filter(&bindings, Action::Undo, "ctrl+z"));
        assert!(!matches_filter(&bindings, Action::Undo, "folder"));
        // A shared row is found by what it follows.
        assert!(matches_filter(
            &bindings,
            Action::AddToSelection,
            "move faster"
        ));
    }

    #[test]
    fn the_thumb_spans_the_part_in_view_and_a_drag_scrolls_to_it() {
        let view = ListView {
            shown_fraction: 0.25,
            max_offset: 300.0,
        };
        assert!(view.scrolls());
        assert_eq!(view.thumb_top(0.0), 0.0);
        assert_eq!(view.thumb_top(300.0), 0.75);
        assert_eq!(view.thumb_top(150.0), 0.375);
        // Pressing the track centers the thumb there.
        assert_eq!(view.offset_at(0.5), 150.0);
        assert_eq!(view.offset_at(0.0), 0.0);
        assert_eq!(view.offset_at(1.0), 300.0);

        let short = ListView {
            shown_fraction: 1.0,
            max_offset: 0.0,
        };
        assert!(!short.scrolls());
        assert_eq!(short.offset_at(0.7), 0.0);
    }

    #[test]
    fn every_category_has_a_row() {
        for category in ActionCategory::ALL {
            assert!(
                Action::ALL
                    .iter()
                    .any(|action| action.category() == category),
                "{category:?} has nothing to list"
            );
        }
    }
}
