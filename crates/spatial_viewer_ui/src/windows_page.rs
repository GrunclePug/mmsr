//! The windows screen of the pause menu: the desktop windows that can be
//! brought into the world, each with where to put it. The viewer lists the
//! windows when the screen opens and places the one picked; this screen
//! shows the list and passes the choice on. Also the hint that names the
//! window holding the keyboard.

use bevy::prelude::*;

use crate::hud_style::{floating_drop_shadow, Chassis, HudKey, TextRole};
use crate::menu_style::{
    key_node, menu_chassis, spawn_key, spawn_key_row, spawn_menu_body, spawn_menu_head,
    spawn_menu_text, well_row, KeyRow, MenuInk, MenuText, SMALL_KEY_HEIGHT,
};
use crate::text_field_view::{spawn_text_field_viewport, TextFieldBinding};
use crate::{
    set_button_color, set_field, set_text_if_neq, Action, ButtonInteractionQuery, ControlBindings,
    PauseMenuState, PauseScreen, TextEntry, TextEntryBox, TextEntryTarget, UiButtonColorQuery,
    UiPanelQuery, UiTextQuery, ViewerUiButton, ViewerUiPanel, ViewerUiText, WindowKeyboardFocus,
};

/// Rows the screen has room for; the rest are counted below them.
pub const WINDOW_PICKER_ROWS: usize = 14;
const TITLE_MAX_CHARS: usize = 54;

#[derive(Clone, Debug, PartialEq)]
pub struct WindowPickerEntry {
    pub title: String,
    pub executable: Option<String>,
}

/// Where a picked window goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowPlacement {
    /// Free in the world, in front of the view.
    PinAhead,
    /// On the screen, the panel that holds windows side by side.
    AddToScreen,
}

/// What the windows screen shows, and what was picked on it.
#[derive(Resource, Default)]
pub struct WindowPicker {
    entries: Vec<WindowPickerEntry>,
    status: String,
    list_requested: bool,
    placement_requested: Option<(usize, WindowPlacement)>,
    session_supported: bool,
    session_status: String,
    session_command: String,
    start_session_requested: bool,
    launch_requested: Option<(String, WindowPlacement)>,
}

impl WindowPicker {
    /// Replaces the list, in the order placement requests refer to it.
    pub fn show(&mut self, entries: Vec<WindowPickerEntry>, status: String) {
        self.entries = entries;
        self.status = status;
    }

    /// Replaces the line above the list, keeping the list.
    pub fn set_status(&mut self, status: String) {
        self.status = status;
    }

    /// Configures whether the built-in unprivileged Wayland session bar is
    /// shown and its status line (for example its `WAYLAND_DISPLAY` socket).
    pub fn set_session_state(&mut self, supported: bool, status: String) {
        self.session_supported = supported;
        self.session_status = status;
    }

    /// The screen opened or asked for a fresh list.
    pub fn take_list_request(&mut self) -> bool {
        std::mem::take(&mut self.list_requested)
    }

    /// The row picked, by its index in the list last shown, and where to.
    pub fn take_placement_request(&mut self) -> Option<(usize, WindowPlacement)> {
        self.placement_requested.take()
    }

    /// User clicked "Start session" to expose a socket without launching yet.
    pub fn take_start_session_request(&mut self) -> bool {
        std::mem::take(&mut self.start_session_requested)
    }

    /// User launched a command in the built-in session, and where its first
    /// window should be placed.
    pub fn take_launch_request(&mut self) -> Option<(String, WindowPlacement)> {
        self.launch_requested.take()
    }
}

pub(crate) fn spawn_windows_screen(overlay: &mut ChildSpawnerCommands) {
    overlay
        .spawn(menu_chassis(ViewerUiPanel::PauseWindows, 640.0))
        .with_children(|screen| {
            spawn_menu_head(screen, "Windows", &[]);
            spawn_menu_body(screen, PauseScreen::Windows, |body| {
                spawn_session_bar(body);
                spawn_menu_text(body, ViewerUiText::WindowListStatus, MenuInk::SECONDARY);
                body.spawn(Node {
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|rows| {
                    for row_index in 0..WINDOW_PICKER_ROWS {
                        spawn_window_row(rows, row_index);
                    }
                });
            });
            spawn_key_row(
                screen,
                &[
                    (ViewerUiButton::PauseBack, "Back"),
                    (ViewerUiButton::RefreshWindowList, "Refresh"),
                ],
                KeyRow::Raised,
            );
        });
}

fn spawn_session_bar(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                padding: UiRect::all(Val::Px(10.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                ..default()
            },
            Chassis::tray(),
            ViewerUiPanel::WindowSessionBar,
        ))
        .with_children(|bar| {
            bar.spawn((
                Text::default(),
                MenuText::new(TextRole::Mono, MenuInk::SECONDARY),
                ViewerUiText::WindowSessionStatus,
            ));
            bar.spawn((
                Button,
                Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Px(SMALL_KEY_HEIGHT),
                    padding: UiRect::horizontal(Val::Px(10.0)),
                    align_items: AlignItems::Center,
                    overflow: Overflow::clip(),
                    ..default()
                },
                Chassis::well(),
                ViewerUiButton::SessionCommandEdit,
                TextEntryBox(TextEntryTarget::SessionCommand),
            ))
            .with_children(|well| {
                spawn_text_field_viewport(
                    well,
                    TextFieldBinding::Entry(TextEntryTarget::SessionCommand),
                    (
                        Text::default(),
                        MenuText::new(TextRole::Mono, MenuInk::PRIMARY),
                        ViewerUiText::WindowSessionCommandValue,
                    ),
                );
            });
            bar.spawn(Node {
                flex_wrap: FlexWrap::Wrap,
                column_gap: Val::Px(6.0),
                row_gap: Val::Px(6.0),
                ..default()
            })
            .with_children(|keys| {
                for (button, label) in [
                    (
                        ViewerUiButton::LaunchSessionApp(WindowPlacement::PinAhead),
                        "Launch ahead",
                    ),
                    (
                        ViewerUiButton::LaunchSessionApp(WindowPlacement::AddToScreen),
                        "Launch on screen",
                    ),
                    (ViewerUiButton::StartWindowSession, "Start session"),
                ] {
                    spawn_key(
                        keys,
                        HudKey::raised(),
                        Node {
                            min_width: Val::Px(112.0),
                            height: Val::Px(SMALL_KEY_HEIGHT),
                            flex_shrink: 0.0,
                            ..key_node()
                        },
                        button,
                        Text::new(label),
                    );
                }
            });
        });
}

/// One window: its title and program, and the two ways to place it. Hidden
/// while the list has no window for the row.
fn spawn_window_row(parent: &mut ChildSpawnerCommands, row_index: usize) {
    parent
        .spawn(well_row(ViewerUiPanel::WindowRow(row_index)))
        .with_children(|row| {
            row.spawn(Node {
                flex_direction: FlexDirection::Column,
                flex_grow: 1.0,
                flex_shrink: 1.0,
                overflow: Overflow::clip_x(),
                ..default()
            })
            .with_children(|labels| {
                labels.spawn((
                    Text::default(),
                    MenuText::body(MenuInk::PRIMARY),
                    ViewerUiText::WindowRowTitle(row_index),
                ));
                labels.spawn((
                    Text::default(),
                    MenuText::new(TextRole::Mono, MenuInk::MUTED),
                    ViewerUiText::WindowRowExecutable(row_index),
                ));
            });
            for (placement, label) in [
                (WindowPlacement::PinAhead, "Pin ahead"),
                (WindowPlacement::AddToScreen, "Add to screen"),
            ] {
                spawn_key(
                    row,
                    HudKey::raised(),
                    Node {
                        min_width: Val::Px(98.0),
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        flex_shrink: 0.0,
                        ..key_node()
                    },
                    ViewerUiButton::PlaceWindow(row_index, placement),
                    Text::new(label),
                );
            }
        });
}

/// The line naming the window that has the keyboard, at the top of the
/// view. Shown even with the interface hidden: it is why keys do nothing
/// else.
pub(crate) fn spawn_window_keyboard_hint(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                top: Val::Px(14.0),
                padding: UiRect::axes(Val::Px(16.0), Val::Px(7.0)),
                ..default()
            },
            Chassis::floating().with_radius(f32::MAX),
            floating_drop_shadow(),
            ViewerUiPanel::WindowKeyboardHint,
        ))
        .with_child((
            Text::default(),
            MenuText::body(MenuInk::PRIMARY),
            ViewerUiText::WindowKeyboardHint,
        ));
}

/// Opening the screen asks for the list; picking a row closes the menu, so
/// the window is in view as it arrives.
pub fn handle_window_picker_buttons(
    mut pause_menu: ResMut<PauseMenuState>,
    mut picker: ResMut<WindowPicker>,
    mut text_entry: ResMut<TextEntry>,
    interaction_query: ButtonInteractionQuery,
) {
    if let Some(typed) = text_entry.text(TextEntryTarget::SessionCommand) {
        picker.session_command = typed.to_owned();
    }
    if let Some(submitted) = text_entry.take_submitted(TextEntryTarget::SessionCommand) {
        let trimmed = submitted.trim().to_owned();
        picker.session_command = trimmed.clone();
        if !trimmed.is_empty() {
            picker.launch_requested = Some((trimmed, WindowPlacement::PinAhead));
            pause_menu.resume();
        }
    }
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match *button {
            ViewerUiButton::PauseWindows => {
                pause_menu.open_windows();
                picker.list_requested = true;
            }
            ViewerUiButton::RefreshWindowList => picker.list_requested = true,
            ViewerUiButton::PlaceWindow(row_index, placement)
                if row_index < picker.entries.len() =>
            {
                picker.placement_requested = Some((row_index, placement));
                pause_menu.resume();
            }
            ViewerUiButton::SessionCommandEdit => {
                if text_entry.editing() != Some(TextEntryTarget::SessionCommand) {
                    let current = picker.session_command.clone();
                    text_entry.begin(TextEntryTarget::SessionCommand, &current);
                }
            }
            ViewerUiButton::LaunchSessionApp(placement) => {
                if text_entry.editing() == Some(TextEntryTarget::SessionCommand) {
                    if let Some(typed) = text_entry.text(TextEntryTarget::SessionCommand) {
                        picker.session_command = typed.to_owned();
                    }
                    text_entry.cancel();
                }
                let command = picker.session_command.trim().to_owned();
                if !command.is_empty() {
                    picker.launch_requested = Some((command, placement));
                    pause_menu.resume();
                }
            }
            ViewerUiButton::StartWindowSession => {
                picker.start_session_requested = true;
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_window_picker_text(
    picker: Res<WindowPicker>,
    text_entry: Res<TextEntry>,
    window_focus: Res<WindowKeyboardFocus>,
    bindings: Res<ControlBindings>,
    pause_menu: Option<Res<PauseMenuState>>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut was_open: Local<bool>,
    mut text_query: UiTextQuery,
) {
    let open = pause_menu
        .as_deref()
        .is_none_or(|menu| menu.paused && menu.screen == PauseScreen::Windows);
    let just_opened = open && !*was_open;
    let hint_changed = window_focus.is_changed() || bindings.is_changed();
    let page_changed = open && (just_opened || picker.is_changed() || text_entry.is_changed());
    if *initialized && !page_changed && !hint_changed && added.is_empty() {
        *was_open = open;
        return;
    }
    *initialized = true;
    *was_open = open;

    let editing_command = text_entry.before_text(TextEntryTarget::SessionCommand);
    for (mut text, text_kind) in &mut text_query {
        match *text_kind {
            ViewerUiText::WindowListStatus if open => {
                let hidden = picker.entries.len().saturating_sub(WINDOW_PICKER_ROWS);
                let value = if hidden > 0 {
                    format!("{} (+{hidden} more not shown)", picker.status)
                } else {
                    picker.status.clone()
                };
                set_text_if_neq(&mut text, value);
            }
            ViewerUiText::WindowSessionStatus if open => {
                set_text_if_neq(&mut text, &picker.session_status);
            }
            ViewerUiText::WindowSessionCommandValue if open => {
                let value = if let Some(editing) = editing_command {
                    editing
                } else if picker.session_command.is_empty() {
                    "Click to type a command (e.g. foot, firefox, krita)…"
                } else {
                    picker.session_command.as_str()
                };
                set_text_if_neq(&mut text, value);
            }
            ViewerUiText::WindowRowTitle(row_index) if open => {
                let value = picker
                    .entries
                    .get(row_index)
                    .map(|entry| truncated(&entry.title, TITLE_MAX_CHARS))
                    .unwrap_or_default();
                set_text_if_neq(&mut text, value);
            }
            ViewerUiText::WindowRowExecutable(row_index) if open => {
                let value = picker
                    .entries
                    .get(row_index)
                    .and_then(|entry| entry.executable.as_deref())
                    .unwrap_or_default();
                set_text_if_neq(&mut text, value);
            }
            ViewerUiText::WindowKeyboardHint => {
                if let Some(holder) = &window_focus.holder {
                    set_text_if_neq(
                        &mut text,
                        format!(
                            "Keys go to {}  ·  {} or a click on empty space takes them back",
                            truncated(holder, TITLE_MAX_CHARS),
                            bindings.label(Action::ReleaseWindowKeyboard)
                        ),
                    );
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_window_picker_panels(
    pause_menu: Res<PauseMenuState>,
    picker: Res<WindowPicker>,
    window_focus: Res<WindowKeyboardFocus>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut initialized: Local<bool>,
    mut was_open: Local<bool>,
    mut panel_query: UiPanelQuery,
) {
    let open = pause_menu.paused && pause_menu.screen == PauseScreen::Windows;
    let open_edge = open != *was_open;
    let changed =
        pause_menu.is_changed() || window_focus.is_changed() || (open && picker.is_changed());
    if *initialized && !open_edge && !changed && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_open = open;

    for (mut node, panel) in &mut panel_query {
        match *panel {
            ViewerUiPanel::PauseWindows => {
                set_field(&mut node, |node| &mut node.display, crate::display_if(open));
            }
            ViewerUiPanel::WindowSessionBar if open => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    crate::display_if(picker.session_supported),
                );
            }
            ViewerUiPanel::WindowRow(row_index) if open => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    crate::display_if(row_index < picker.entries.len()),
                );
            }
            ViewerUiPanel::WindowKeyboardHint => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    crate::display_if(window_focus.holder.is_some()),
                );
            }
            _ => {}
        }
    }
}

pub fn update_window_picker_button_colors(
    changed_interactions: Query<(), (With<ViewerUiButton>, Changed<Interaction>)>,
    added: Query<(), Added<ViewerUiButton>>,
    mut initialized: Local<bool>,
    mut button_query: UiButtonColorQuery,
) {
    if *initialized && changed_interactions.is_empty() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (button, interaction, color) in &mut button_query {
        if matches!(
            button,
            ViewerUiButton::PauseWindows
                | ViewerUiButton::RefreshWindowList
                | ViewerUiButton::PlaceWindow(..)
                | ViewerUiButton::LaunchSessionApp(..)
                | ViewerUiButton::StartWindowSession
        ) {
            set_button_color(color, false, interaction);
        }
    }
}

/// `text` cut to `max_chars` characters, with an ellipsis when cut.
fn truncated(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let kept: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{kept}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_titles_are_cut_on_characters_with_an_ellipsis() {
        assert_eq!(truncated("short", 10), "short");
        assert_eq!(truncated("ünïcödé title", 6), "ünïcö…");
    }

    #[test]
    fn requests_are_taken_once() {
        let mut picker = WindowPicker {
            list_requested: true,
            placement_requested: Some((2, WindowPlacement::PinAhead)),
            ..default()
        };
        assert!(picker.take_list_request());
        assert!(!picker.take_list_request());
        assert_eq!(
            picker.take_placement_request(),
            Some((2, WindowPlacement::PinAhead))
        );
        assert_eq!(picker.take_placement_request(), None);

        picker.start_session_requested = true;
        picker.launch_requested = Some(("foot".to_owned(), WindowPlacement::AddToScreen));
        assert!(picker.take_start_session_request());
        assert!(!picker.take_start_session_request());
        assert_eq!(
            picker.take_launch_request(),
            Some(("foot".to_owned(), WindowPlacement::AddToScreen))
        );
        assert_eq!(picker.take_launch_request(), None);
    }

    #[test]
    fn session_launch_button_trims_command_cancels_edit_and_resumes_pause_menu() {
        let mut app = App::new();
        app.insert_resource(PauseMenuState {
            paused: true,
            screen: PauseScreen::Windows,
            ..default()
        });
        app.init_resource::<WindowPicker>();
        let mut entry = TextEntry::default();
        entry.begin(TextEntryTarget::SessionCommand, "  foot -a demo  ");
        app.insert_resource(entry);
        app.world_mut().spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::LaunchSessionApp(WindowPlacement::PinAhead),
        ));
        app.add_systems(Update, handle_window_picker_buttons);

        app.update();

        let mut picker = app.world_mut().resource_mut::<WindowPicker>();
        assert_eq!(
            picker.take_launch_request(),
            Some(("foot -a demo".to_owned(), WindowPlacement::PinAhead))
        );
        assert!(!app.world().resource::<PauseMenuState>().paused);
        assert!(!app.world().resource::<TextEntry>().is_active());
    }
}
