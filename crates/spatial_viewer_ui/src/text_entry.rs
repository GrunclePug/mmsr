//! Typing outside the control panel: renaming a folder in a small prompt,
//! the search box, the controls sheet's filter, and a URL catalog's address.
//!
//! One [`TextEntry`] edits one piece of text at a time, for one
//! [`TextEntryTarget`]. The viewer starts an edit, reads the text as it is
//! typed ([`TextEntry::text`]) and takes what Enter submits
//! ([`TextEntry::take_submitted`]). Escape ends an edit (see the viewer's
//! escape handling), and so does a press anywhere outside the box it is
//! typed into ([`TextEntryBox`]). Ctrl+V pastes the clipboard's text.

use bevy::input::keyboard::{Key, KeyboardFocusLost, KeyboardInput};
use bevy::prelude::*;
use bevy::ui::FocusPolicy;

use crate::Modifier;

/// Enough for any name or filter; addresses get [`MAX_LONG_CHARS`].
const MAX_CHARS: usize = 80;
const MAX_LONG_CHARS: usize = 2048;
const MAX_PLUGIN_CHARS: usize = 4096;
/// Hard per-field character ceiling for sandboxed plugin HUD text inputs.
pub const MAX_PLUGIN_SURFACE_CHARS: usize = 1024;
const PROMPT_WIDTH: f32 = 360.0;
const PROMPT_Z_INDEX: i32 = 90;

/// What an edit is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextEntryTarget {
    /// A folder's name, typed into the rename prompt. Enter submits it and
    /// ends the edit.
    FolderName,
    /// The search box. The text applies as it is typed; Enter submits it and
    /// keeps editing.
    Search,
    /// The controls sheet's filter. The text applies as it is typed; Enter
    /// ends the edit.
    ControlsFilter,
    /// A text field of the source form on the catalog options screen. The
    /// text applies as it is typed; Enter hands it over and ends the edit.
    SourceField,
    /// A text setting in a plugin's settings form. Enter hands the text
    /// over and ends the edit.
    PluginField,
    /// The plugin install bar's GitHub specifier or local path. Enter hands
    /// it over and ends the edit.
    PluginSpec,
    /// A text input rendered inside a sandboxed plugin Surface A HUD panel.
    /// The owning `(module_key, node_id)` lives in [`ActivePluginTextInput`].
    PluginSurface,
    /// A command to launch inside the built-in Wayland session on the Windows
    /// pause screen. Enter submits and launches it.
    SessionCommand,
}

/// Which sandboxed plugin module and node currently own
/// [`TextEntryTarget::PluginSurface`], as `Some((module_key, node_id))`.
#[derive(Resource, Default, Clone, Debug, PartialEq, Eq)]
pub struct ActivePluginTextInput(pub Option<(String, String)>);

/// Marks a specific plugin HUD text-input box so clicking from one plugin's
/// text box into another immediately ends the previous owner's edit.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct PluginTextEntryBox {
    pub module_key: String,
    pub node_id: String,
}

impl TextEntryTarget {
    fn ends_on_submit(self) -> bool {
        match self {
            Self::FolderName
            | Self::ControlsFilter
            | Self::SourceField
            | Self::PluginField
            | Self::PluginSpec
            | Self::PluginSurface
            | Self::SessionCommand => true,
            Self::Search => false,
        }
    }

    /// Enter hands the text over, rather than only ending the edit.
    fn submits(self) -> bool {
        match self {
            Self::FolderName
            | Self::Search
            | Self::SourceField
            | Self::PluginField
            | Self::PluginSpec
            | Self::PluginSurface
            | Self::SessionCommand => true,
            Self::ControlsFilter => false,
        }
    }

    fn max_chars(self) -> usize {
        match self {
            Self::PluginSpec | Self::SessionCommand => MAX_LONG_CHARS,
            Self::PluginField | Self::SourceField => MAX_PLUGIN_CHARS,
            Self::PluginSurface => MAX_PLUGIN_SURFACE_CHARS,
            Self::FolderName | Self::Search | Self::ControlsFilter => MAX_CHARS,
        }
    }
}

/// The UI node an edit for its target is typed into: a press anywhere else
/// ends the edit.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub struct TextEntryBox(pub TextEntryTarget);

#[derive(Resource, Default)]
pub struct TextEntry {
    editing: Option<TextEntryTarget>,
    multiline: bool,
    max_chars_override: Option<usize>,
    text: String,
    submitted: Option<(TextEntryTarget, String)>,
}

impl TextEntry {
    /// Starts editing `initial` for `target`, replacing any other edit.
    pub fn begin(&mut self, target: TextEntryTarget, initial: &str) {
        self.editing = Some(target);
        self.multiline = false;
        self.max_chars_override = None;
        self.text = initial.chars().take(target.max_chars()).collect();
    }

    /// Starts editing `initial` for `target` with a tighter character cap
    /// (`max_chars` is clamped to `1..=target.max_chars()`).
    pub fn begin_with_limit(&mut self, target: TextEntryTarget, initial: &str, max_chars: usize) {
        let limit = max_chars.clamp(1, target.max_chars());
        self.editing = Some(target);
        self.multiline = false;
        self.max_chars_override = Some(limit);
        self.text = initial.chars().take(limit).collect();
    }

    /// Allows line breaks from paste or Shift+Enter; Enter commits the field.
    pub(crate) fn begin_multiline(&mut self, target: TextEntryTarget, initial: &str) {
        self.begin(target, initial);
        self.multiline = true;
    }

    /// Ends the edit without submitting it.
    pub fn cancel(&mut self) {
        self.editing = None;
        self.max_chars_override = None;
    }

    fn active_limit(&self, target: TextEntryTarget) -> usize {
        self.max_chars_override
            .map_or(target.max_chars(), |limit| limit.min(target.max_chars()))
    }

    pub fn is_active(&self) -> bool {
        self.editing.is_some()
    }

    pub fn editing(&self) -> Option<TextEntryTarget> {
        self.editing
    }

    /// The text being typed for `target`, while it is being edited.
    pub fn text(&self, target: TextEntryTarget) -> Option<&str> {
        (self.editing == Some(target)).then_some(self.text.as_str())
    }

    /// What Enter submitted for `target` since this was last called.
    pub fn take_submitted(&mut self, target: TextEntryTarget) -> Option<String> {
        if self
            .submitted
            .as_ref()
            .is_some_and(|(submitted, _)| *submitted == target)
        {
            return self.submitted.take().map(|(_, text)| text);
        }
        None
    }

    fn push(&mut self, character: char) {
        let Some(target) = self.editing else {
            return;
        };
        if self.text.chars().count() < self.active_limit(target) {
            self.text.push(character);
        }
    }

    pub(crate) fn paste(&mut self, text: &str) {
        let Some(target) = self.editing else {
            return;
        };
        let remaining = self
            .active_limit(target)
            .saturating_sub(self.text.chars().count());
        let text = if self.multiline {
            text
        } else {
            text.lines().next().unwrap_or_default().trim()
        };
        self.text.extend(
            text.chars()
                .filter(|character| {
                    !character.is_control() || (self.multiline && *character == '\n')
                })
                .take(remaining),
        );
    }

    fn enter(&mut self, shift_held: bool) {
        if self.multiline && shift_held {
            self.push('\n');
        } else {
            self.submit();
        }
    }

    fn submit(&mut self) {
        let Some(target) = self.editing else {
            return;
        };
        if target.submits() {
            self.submitted = Some((target, self.text.clone()));
        }
        if target.ends_on_submit() {
            self.editing = None;
            self.max_chars_override = None;
        }
    }

    #[cfg(test)]
    pub(crate) fn submit_for_test(&mut self) {
        self.submit();
    }
}

/// Types into the edit in progress, and ends it when a press lands outside
/// its box.
///
/// Ctrl is followed through the key events themselves, as every other key
/// here is: whether it is held is read from its presses and releases even
/// between edits, and forgotten when the window loses the keyboard.
#[allow(clippy::too_many_arguments)]
pub fn handle_text_entry_keyboard(
    mut entry: ResMut<TextEntry>,
    mut active_plugin: Option<ResMut<ActivePluginTextInput>>,
    mut keyboard_events: MessageReader<KeyboardInput>,
    mut focus_lost: MessageReader<KeyboardFocusLost>,
    mut control_held: Local<bool>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    boxes: Query<(&Interaction, &TextEntryBox)>,
    plugin_boxes: Query<(&Interaction, &PluginTextEntryBox)>,
) {
    if focus_lost.read().count() > 0 {
        *control_held = false;
    }
    let events: Vec<&KeyboardInput> = keyboard_events.read().collect();
    let Some(editing) = entry.editing else {
        follow_control(&events, &mut control_held);
        return;
    };
    let pressed = [MouseButton::Left, MouseButton::Right]
        .into_iter()
        .any(|button| mouse_buttons.just_pressed(button));
    let on_box = if editing == TextEntryTarget::PluginSurface {
        match active_plugin.as_deref().and_then(|owner| owner.0.as_ref()) {
            Some((module_key, node_id)) if !plugin_boxes.is_empty() => {
                plugin_boxes.iter().any(|(interaction, plugin_box)| {
                    plugin_box.module_key == *module_key
                        && plugin_box.node_id == *node_id
                        && *interaction != Interaction::None
                })
            }
            _ => boxes.iter().any(|(interaction, text_box)| {
                text_box.0 == editing && *interaction != Interaction::None
            }),
        }
    } else {
        boxes.iter().any(|(interaction, text_box)| {
            text_box.0 == editing && *interaction != Interaction::None
        })
    };
    if pressed && !on_box {
        entry.cancel();
        if editing == TextEntryTarget::PluginSurface {
            if let Some(owner) = active_plugin.as_deref_mut() {
                owner.0 = None;
            }
        }
        follow_control(&events, &mut control_held);
        return;
    }
    for event in events {
        if event.logical_key == Key::Control {
            *control_held = event.state.is_pressed();
            continue;
        }
        if !event.state.is_pressed() {
            continue;
        }
        // A held Ctrl turns letters into shortcuts; only paste is one here.
        if *control_held {
            if is_letter(&event.logical_key, "v") {
                match arboard::Clipboard::new().and_then(|mut clipboard| clipboard.get_text()) {
                    Ok(text) => entry.paste(&text),
                    Err(error) => warn!("Could not paste: {error}"),
                }
            }
            continue;
        }
        match &event.logical_key {
            Key::Character(characters) => {
                for character in characters
                    .chars()
                    .filter(|character| !character.is_control())
                {
                    entry.push(character);
                }
            }
            Key::Space => entry.push(' '),
            Key::Backspace => {
                entry.text.pop();
            }
            Key::Enter => entry.enter(keys.any_pressed(Modifier::Shift.keys())),
            _ => {}
        }
    }
}

/// Keeps track of Ctrl through events that type nothing.
fn follow_control(events: &[&KeyboardInput], control_held: &mut bool) {
    for event in events {
        if event.logical_key == Key::Control {
            *control_held = event.state.is_pressed();
        }
    }
}

/// Whether `key` is the letter `letter` (lowercase), in either case.
fn is_letter(key: &Key, letter: &str) -> bool {
    matches!(key, Key::Character(characters) if characters.eq_ignore_ascii_case(letter))
}

/// The rename prompt's parts.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum RenamePromptPart {
    Panel,
    Text,
}

pub(crate) fn spawn_rename_prompt(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                top: Val::Percent(18.0),
                left: Val::Percent(50.0),
                width: Val::Px(PROMPT_WIDTH),
                margin: UiRect::left(Val::Px(-PROMPT_WIDTH * 0.5)),
                padding: UiRect::all(Val::Px(14.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(8.0),
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(8.0)),
                ..default()
            },
            BorderColor::all(Color::srgba(0.78, 0.84, 0.92, 0.60)),
            BackgroundColor(Color::srgba(0.035, 0.040, 0.052, 0.97)),
            ZIndex(PROMPT_Z_INDEX),
            Interaction::default(),
            FocusPolicy::Block,
            RenamePromptPart::Panel,
            TextEntryBox(TextEntryTarget::FolderName),
        ))
        .with_children(|prompt| {
            prompt.spawn((
                Text::new("Rename folder"),
                TextFont {
                    font_size: 15.0,
                    ..default()
                },
                TextColor(Color::srgb(0.96, 0.97, 0.99)),
            ));
            prompt
                .spawn((
                    Node {
                        width: Val::Percent(100.0),
                        min_height: Val::Px(30.0),
                        padding: UiRect::horizontal(Val::Px(8.0)),
                        align_items: AlignItems::Center,
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(6.0)),
                        ..default()
                    },
                    BorderColor::all(Color::srgb(0.22, 0.68, 1.0)),
                    BackgroundColor(Color::srgba(0.06, 0.07, 0.09, 0.95)),
                ))
                .with_child((
                    Text::new(""),
                    TextFont {
                        font_size: 13.0,
                        ..default()
                    },
                    TextColor(Color::srgb(0.94, 0.96, 0.98)),
                    RenamePromptPart::Text,
                ));
            prompt.spawn((
                Text::new("Enter to save, Esc to cancel. Empty restores the default name."),
                TextFont {
                    font_size: 11.0,
                    ..default()
                },
                TextColor(Color::srgba(0.70, 0.76, 0.84, 0.85)),
            ));
        });
}

pub fn update_rename_prompt(
    entry: Res<TextEntry>,
    mut panels: Query<(&mut Node, &RenamePromptPart)>,
    mut texts: Query<(&mut Text, &RenamePromptPart)>,
) {
    let text = entry.text(TextEntryTarget::FolderName);
    for (mut node, part) in &mut panels {
        if *part == RenamePromptPart::Panel {
            node.display = crate::display_if(text.is_some());
        }
    }
    let Some(text) = text else {
        return;
    };
    for (mut shown, part) in &mut texts {
        if *part == RenamePromptPart::Text {
            let with_caret = format!("{text}|");
            if **shown != with_caret {
                **shown = with_caret;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_name_ends_on_submit_and_search_keeps_editing() {
        let mut entry = TextEntry::default();
        entry.begin(TextEntryTarget::FolderName, "Old");
        entry.push('!');
        entry.submit();
        assert!(!entry.is_active());
        assert_eq!(
            entry.take_submitted(TextEntryTarget::FolderName).as_deref(),
            Some("Old!")
        );
        assert_eq!(entry.take_submitted(TextEntryTarget::FolderName), None);

        entry.begin(TextEntryTarget::Search, "cat");
        entry.submit();
        assert_eq!(entry.text(TextEntryTarget::Search), Some("cat"));
        assert_eq!(entry.take_submitted(TextEntryTarget::FolderName), None);
        assert_eq!(
            entry.take_submitted(TextEntryTarget::Search).as_deref(),
            Some("cat")
        );

        entry.begin(TextEntryTarget::ControlsFilter, "zoom");
        entry.submit();
        assert!(!entry.is_active());
        assert_eq!(entry.take_submitted(TextEntryTarget::ControlsFilter), None);
    }

    #[test]
    fn a_pasted_url_keeps_its_length_and_only_its_first_line() {
        let mut entry = TextEntry::default();
        let long_url = format!("https://example.com/{}", "a".repeat(200));
        entry.begin(TextEntryTarget::SourceField, "");
        entry.paste(&format!("  {long_url}\nsecond line"));
        assert_eq!(
            entry.text(TextEntryTarget::SourceField),
            Some(long_url.as_str())
        );
        entry.submit();
        assert!(!entry.is_active());
        assert_eq!(
            entry
                .take_submitted(TextEntryTarget::SourceField)
                .as_deref(),
            Some(long_url.as_str())
        );

        // Names stay short however much is pasted.
        entry.begin(TextEntryTarget::FolderName, "");
        entry.paste(&long_url);
        assert_eq!(
            entry
                .text(TextEntryTarget::FolderName)
                .map(|text| text.chars().count()),
            Some(MAX_CHARS)
        );
    }

    #[test]
    fn plugin_edits_keep_long_multiline_text_and_shift_enter_inserts_a_line() {
        let mut entry = TextEntry::default();
        let target = TextEntryTarget::PluginField;
        let first = "a".repeat(160);
        entry.begin_multiline(target, "");
        entry.paste(&format!("{first}\r\nsecond"));
        entry.enter(true);
        entry.paste("third");
        entry.enter(false);
        assert_eq!(
            entry.take_submitted(target).unwrap(),
            format!("{first}\nsecond\nthird")
        );

        entry.begin(TextEntryTarget::SourceField, "");
        entry.paste("https://example.test\nignored");
        entry.enter(true);
        assert_eq!(
            entry
                .take_submitted(TextEntryTarget::SourceField)
                .as_deref(),
            Some("https://example.test")
        );
    }

    #[test]
    fn plugin_surface_respects_custom_limit_and_cancels_across_plugin_boxes() {
        let mut entry = TextEntry::default();
        entry.begin_with_limit(TextEntryTarget::PluginSurface, "hello world", 5);
        assert_eq!(entry.text(TextEntryTarget::PluginSurface), Some("hello"));
        entry.push('!');
        assert_eq!(entry.text(TextEntryTarget::PluginSurface), Some("hello"));
        entry.submit();
        assert!(!entry.is_active());
        assert_eq!(
            entry
                .take_submitted(TextEntryTarget::PluginSurface)
                .as_deref(),
            Some("hello")
        );

        // Clicking Plugin B's text box while Plugin A owns PluginSurface cancels A's edit.
        let mut app = App::new();
        app.add_message::<KeyboardInput>()
            .add_message::<KeyboardFocusLost>()
            .init_resource::<TextEntry>()
            .init_resource::<ActivePluginTextInput>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(Update, handle_text_entry_keyboard);
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin_with_limit(TextEntryTarget::PluginSurface, "secret-a", 32);
        app.world_mut().resource_mut::<ActivePluginTextInput>().0 =
            Some(("plugin-a::mod".to_owned(), "input-1".to_owned()));
        app.world_mut().spawn((
            Interaction::None,
            TextEntryBox(TextEntryTarget::PluginSurface),
            PluginTextEntryBox {
                module_key: "plugin-a::mod".to_owned(),
                node_id: "input-1".to_owned(),
            },
        ));
        app.world_mut().spawn((
            Interaction::Pressed,
            TextEntryBox(TextEntryTarget::PluginSurface),
            PluginTextEntryBox {
                module_key: "plugin-b::mod".to_owned(),
                node_id: "input-2".to_owned(),
            },
        ));
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        assert!(!app.world().resource::<TextEntry>().is_active());
        assert_eq!(app.world().resource::<ActivePluginTextInput>().0, None);
    }
}
