//! Typing outside the control panel: renaming a folder in a small prompt,
//! the search box, the controls sheet's filter, and a URL catalog's address.
//!
//! One [`TextEntry`] edits one piece of text at a time, for one
//! [`TextEntryTarget`]. The viewer starts an edit, reads the text as it is
//! typed ([`TextEntry::text`]) and takes what Enter submits
//! ([`TextEntry::take_submitted`]). Escape ends an edit (see the viewer's
//! escape handling), and so does a press anywhere outside the box it is
//! typed into ([`TextEntryBox`]). Ctrl+V pastes the clipboard's text.

use bevy::prelude::*;
use bevy::ui::FocusPolicy;

use crate::text_edit::{TextEditBuffer, TextKeyOutcome, TextShortcutInput};
use crate::text_field_view::{spawn_text_field_viewport, TextFieldBinding};

/// Enough for any name or filter; addresses get [`MAX_LONG_CHARS`].
const MAX_CHARS: usize = 80;
const MAX_LONG_CHARS: usize = 2048;
const MAX_PLUGIN_CHARS: usize = 4096;
/// Hard per-field character ceiling for sandboxed plugin HUD text inputs.
pub const MAX_PLUGIN_SURFACE_CHARS: usize = 1024;
/// Character ceiling for Discover semantic target axis pole fields.
pub const MAX_TARGET_POLE_CHARS: usize = 1024;
/// Number of semantic target axis pole fields (`X-, X+, Y-, Y+, Z-, Z+`).
pub const TARGET_POLE_COUNT: u8 = 6;
/// Idle delay before a text field with "On leave or idle" commit mode
/// submits its draft without waiting for Enter or blur.
pub const TEXT_IDLE_COMMIT_SECS: f32 = 0.55;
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
    /// One of the six semantic target axis pole fields (`0..6`: X−, X+, Y−, Y+,
    /// Z−, Z+) on the Discover screen. Enter commits while keeping focus, an
    /// outside click commits on blur, Tab / Shift+Tab cycles through `0..6`
    /// committing the leaving pole, and Escape cancels back to the accepted text.
    TargetPole(u8),
    /// The search query box on the Discover Pools & Search workspace. Applies
    /// as typed; Enter starts the search.
    DiscoveryQuery,
}

/// Per-pole draft tracking state driving the "not applied yet" indicator on
/// Discover target pole fields: set on the first keystroke and cleared once a
/// frame at or past `sent_revision` is acknowledged.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PoleDraftState {
    /// Draft text not yet acknowledged by the provider.
    pub draft: String,
    /// Frame revision against which this draft was sent, if in flight.
    pub sent_revision: Option<u64>,
    /// Whether the pole currently holds an unacknowledged edit.
    pub pending: bool,
}

impl PoleDraftState {
    pub fn mark_draft(&mut self, draft: impl Into<String>) {
        self.draft = draft.into();
        self.pending = true;
    }

    pub fn mark_sent(&mut self, frame_revision: u64) {
        self.sent_revision = Some(frame_revision);
    }

    /// Clears the pending state once the provider acknowledges a frame at or
    /// past `sent_revision`.
    pub fn acknowledge(&mut self, acknowledged_revision: u64) {
        if self
            .sent_revision
            .is_some_and(|sent| acknowledged_revision >= sent)
        {
            self.pending = false;
            self.sent_revision = None;
        }
    }

    pub fn clear(&mut self) {
        self.draft.clear();
        self.sent_revision = None;
        self.pending = false;
    }

    pub fn is_pending(&self) -> bool {
        self.pending
    }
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
            | Self::SessionCommand
            | Self::DiscoveryQuery => true,
            Self::Search | Self::TargetPole(_) => false,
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
            | Self::SessionCommand
            | Self::TargetPole(_)
            | Self::DiscoveryQuery => true,
            Self::ControlsFilter => false,
        }
    }

    /// Whether a pointer press outside this field's box commits its draft
    /// instead of cancelling it (Escape remains the cancel path).
    fn commits_on_blur(self) -> bool {
        matches!(self, Self::TargetPole(_))
    }

    fn max_chars(self) -> usize {
        match self {
            Self::PluginSpec | Self::SessionCommand | Self::DiscoveryQuery => MAX_LONG_CHARS,
            Self::PluginField | Self::SourceField => MAX_PLUGIN_CHARS,
            Self::PluginSurface => MAX_PLUGIN_SURFACE_CHARS,
            Self::TargetPole(_) => MAX_TARGET_POLE_CHARS,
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
    buffer: TextEditBuffer,
    submitted: Vec<(TextEntryTarget, String)>,
    cancelled_poles: Vec<u8>,
    pole_values: [String; TARGET_POLE_COUNT as usize],
    dirty: bool,
    idle_secs: f32,
}

impl TextEntry {
    /// Starts editing `initial` for `target`, replacing any other edit.
    pub fn begin(&mut self, target: TextEntryTarget, initial: &str) {
        self.editing = Some(target);
        self.buffer.reset(initial, target.max_chars(), false);
        self.dirty = false;
        self.idle_secs = 0.0;
        if let TextEntryTarget::TargetPole(index) = target {
            if let Some(slot) = self.pole_values.get_mut(index as usize) {
                slot.clear();
                slot.push_str(self.buffer.text());
            }
        }
    }

    /// Starts editing `initial` for `target` with a tighter character cap
    /// (`max_chars` is clamped to `1..=target.max_chars()`).
    pub fn begin_with_limit(&mut self, target: TextEntryTarget, initial: &str, max_chars: usize) {
        let limit = max_chars.clamp(1, target.max_chars());
        self.editing = Some(target);
        self.buffer.reset(initial, limit, false);
        self.dirty = false;
        self.idle_secs = 0.0;
    }

    /// Allows line breaks from paste or Shift+Enter; Enter commits the field.
    pub(crate) fn begin_multiline(&mut self, target: TextEntryTarget, initial: &str) {
        self.editing = Some(target);
        self.buffer.reset(initial, target.max_chars(), true);
        self.dirty = false;
        self.idle_secs = 0.0;
    }

    /// Ends the edit without submitting it.
    pub fn cancel(&mut self) {
        if let Some(TextEntryTarget::TargetPole(index)) = self.editing {
            self.cancelled_poles.push(index);
        }
        self.editing = None;
        self.buffer.clear();
        self.dirty = false;
        self.idle_secs = 0.0;
    }

    /// Drains any [`TextEntryTarget::TargetPole`] indices cancelled via [`Self::cancel`].
    pub fn drain_cancelled_poles(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.cancelled_poles)
    }

    /// Synchronizes all six pole field values so `Tab` / `Shift+Tab` cycling
    /// loads the destination pole's current text immediately.
    pub fn set_pole_values(&mut self, values: [String; TARGET_POLE_COUNT as usize]) {
        self.pole_values = values;
    }

    /// Synchronizes a single pole field's current value for `Tab` cycling.
    pub fn set_pole_value(&mut self, index: u8, value: impl Into<String>) {
        if let Some(slot) = self.pole_values.get_mut(index as usize) {
            *slot = value.into();
        }
    }

    /// Cached value for pole `index`, used when cycling focus with `Tab`.
    pub fn pole_value(&self, index: u8) -> Option<&str> {
        self.pole_values.get(index as usize).map(String::as_str)
    }

    /// Ends the current edit, committing its draft when the target commits on
    /// blur (e.g. [`TextEntryTarget::TargetPole`]) or cancelling otherwise.
    pub fn commit_on_blur(&mut self) -> Option<(TextEntryTarget, String)> {
        let target = self.editing?;
        if target.commits_on_blur() {
            let text = self.buffer.text().to_owned();
            if let TextEntryTarget::TargetPole(index) = target {
                if let Some(slot) = self.pole_values.get_mut(index as usize) {
                    slot.clone_from(&text);
                }
            }
            self.submitted.push((target, text.clone()));
            self.editing = None;
            self.buffer.clear();
            self.dirty = false;
            self.idle_secs = 0.0;
            Some((target, text))
        } else {
            self.cancel();
            None
        }
    }

    /// Advances the idle timer for a focused [`TextEntryTarget::TargetPole`].
    /// When `TEXT_IDLE_COMMIT_SECS` have elapsed without a keystroke since the
    /// last edit, records the draft as submitted (keeping focus) and returns
    /// `Some((pole_index, text))`.
    pub fn tick_pole_idle(&mut self, dt_secs: f32) -> Option<(u8, String)> {
        let Some(TextEntryTarget::TargetPole(index)) = self.editing else {
            return None;
        };
        if !self.dirty {
            return None;
        }
        self.idle_secs += dt_secs.max(0.0);
        if self.idle_secs >= TEXT_IDLE_COMMIT_SECS {
            let text = self.buffer.text().to_owned();
            if let Some(slot) = self.pole_values.get_mut(index as usize) {
                slot.clone_from(&text);
            }
            self.submitted
                .push((TextEntryTarget::TargetPole(index), text.clone()));
            self.dirty = false;
            self.idle_secs = 0.0;
            Some((index, text))
        } else {
            None
        }
    }

    /// Whether the active field has uncommitted keystrokes since its last
    /// `begin`, `submit`, or idle commit.
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    fn note_edited(&mut self) {
        self.dirty = true;
        self.idle_secs = 0.0;
    }

    fn tab_cycle_pole(&mut self, shift: bool) {
        let Some(TextEntryTarget::TargetPole(index)) = self.editing else {
            return;
        };
        if index >= TARGET_POLE_COUNT {
            return;
        }
        let leaving_text = self.buffer.text().to_owned();
        self.pole_values[index as usize].clone_from(&leaving_text);
        self.submitted
            .push((TextEntryTarget::TargetPole(index), leaving_text));

        let next = if shift {
            (index + TARGET_POLE_COUNT - 1) % TARGET_POLE_COUNT
        } else {
            (index + 1) % TARGET_POLE_COUNT
        };
        let next_text = self.pole_values[next as usize].clone();
        let next_target = TextEntryTarget::TargetPole(next);
        self.editing = Some(next_target);
        self.buffer
            .reset(&next_text, next_target.max_chars(), false);
        self.dirty = false;
        self.idle_secs = 0.0;
    }

    pub fn is_active(&self) -> bool {
        self.editing.is_some()
    }

    pub fn editing(&self) -> Option<TextEntryTarget> {
        self.editing
    }

    /// The text being typed for `target`, while it is being edited.
    pub fn text(&self, target: TextEntryTarget) -> Option<&str> {
        (self.editing == Some(target)).then_some(self.buffer.text())
    }

    /// The root-span prefix text for `target`, while it is being edited.
    pub(crate) fn before_text(&self, target: TextEntryTarget) -> Option<&str> {
        (self.editing == Some(target)).then_some(self.buffer.before_part())
    }

    /// The active [`TextEditBuffer`] if `target` is currently being edited.
    pub fn buffer_for(&self, target: TextEntryTarget) -> Option<&TextEditBuffer> {
        (self.editing == Some(target)).then_some(&self.buffer)
    }

    /// Mutable access to the active [`TextEditBuffer`] if `target` is being edited.
    pub fn buffer_for_mut(&mut self, target: TextEntryTarget) -> Option<&mut TextEditBuffer> {
        (self.editing == Some(target)).then_some(&mut self.buffer)
    }

    /// What Enter (or blur/Tab commit for [`TextEntryTarget::TargetPole`])
    /// submitted for `target` since this was last called.
    pub fn take_submitted(&mut self, target: TextEntryTarget) -> Option<String> {
        let pos = self
            .submitted
            .iter()
            .position(|(submitted, _)| *submitted == target)?;
        Some(self.submitted.remove(pos).1)
    }

    /// Drains all committed [`TextEntryTarget::TargetPole`] drafts in order.
    pub fn drain_submitted_poles(&mut self) -> Vec<(u8, String)> {
        let mut poles = Vec::new();
        let mut remaining = Vec::new();
        for (target, text) in self.submitted.drain(..) {
            if let TextEntryTarget::TargetPole(index) = target {
                poles.push((index, text));
            } else {
                remaining.push((target, text));
            }
        }
        self.submitted = remaining;
        poles
    }

    #[cfg(test)]
    fn push(&mut self, character: char) {
        if self.editing.is_some() && self.buffer.insert_char(character) {
            self.note_edited();
        }
    }

    #[cfg(test)]
    pub(crate) fn paste(&mut self, text: &str) {
        if self.editing.is_some() && self.buffer.paste(text) {
            self.note_edited();
        }
    }

    fn enter(&mut self, shift_held: bool) {
        if self.buffer.multiline() && shift_held {
            if self.buffer.insert_char('\n') {
                self.note_edited();
            }
        } else {
            self.submit();
        }
    }

    fn submit(&mut self) {
        let Some(target) = self.editing else {
            return;
        };
        if target.submits() {
            let text = self.buffer.text().to_owned();
            if let TextEntryTarget::TargetPole(index) = target {
                if let Some(slot) = self.pole_values.get_mut(index as usize) {
                    slot.clone_from(&text);
                }
            }
            self.submitted.push((target, text));
        }
        self.dirty = false;
        self.idle_secs = 0.0;
        if target.ends_on_submit() {
            self.editing = None;
            self.buffer.clear();
        }
    }

    #[cfg(test)]
    pub(crate) fn submit_for_test(&mut self) {
        self.submit();
    }
}

/// Types into the edit in progress using [`ControlBindings`] for all text
/// editing shortcuts, and ends the edit when a press lands outside its box.
pub fn handle_text_entry_keyboard(
    mut entry: ResMut<TextEntry>,
    mut active_plugin: Option<ResMut<ActivePluginTextInput>>,
    mut text_input: TextShortcutInput,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    boxes: Query<(&Interaction, &TextEntryBox)>,
    plugin_boxes: Query<(&Interaction, &PluginTextEntryBox)>,
) {
    let events = text_input.drain_events();
    if text_input.capturing_binding() {
        text_input.observe_inactive(&events);
        return;
    }
    let Some(editing) = entry.editing else {
        text_input.observe_inactive(&events);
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
        if editing.commits_on_blur() {
            entry.commit_on_blur();
        } else {
            entry.cancel();
        }
        if editing == TextEntryTarget::PluginSurface {
            if let Some(owner) = active_plugin.as_deref_mut() {
                owner.0 = None;
            }
        }
        text_input.observe_inactive(&events);
        return;
    }
    for event in &events {
        if entry.editing.is_none() {
            text_input.observe_one(event);
            continue;
        }
        match text_input.dispatch(&mut entry.buffer, event) {
            TextKeyOutcome::Enter { shift } => entry.enter(shift),
            TextKeyOutcome::Edited { text_changed } => {
                if text_changed {
                    entry.note_edited();
                }
            }
            TextKeyOutcome::Tab { shift } => entry.tab_cycle_pole(shift),
            TextKeyOutcome::Ignored => {}
        }
    }
}

/// The rename prompt's parts.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum RenamePromptPart {
    Panel,
    Text,
}

#[allow(clippy::disallowed_methods)]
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
                crate::menu_style::MenuText::font_only(crate::hud_style::TextRole::Title),
                TextColor(Color::srgb(0.96, 0.97, 0.99)),
            ));
            prompt
                .spawn((
                    Node {
                        width: Val::Percent(100.0),
                        min_height: Val::Px(30.0),
                        padding: UiRect::horizontal(Val::Px(8.0)),
                        align_items: AlignItems::Center,
                        overflow: Overflow::clip(),
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(6.0)),
                        ..default()
                    },
                    BorderColor::all(Color::srgb(0.22, 0.68, 1.0)),
                    BackgroundColor(Color::srgba(0.06, 0.07, 0.09, 0.95)),
                ))
                .with_children(|well| {
                    spawn_text_field_viewport(
                        well,
                        TextFieldBinding::Entry(TextEntryTarget::FolderName),
                        (
                            Text::new(""),
                            crate::menu_style::MenuText::font_only(
                                crate::hud_style::TextRole::Body,
                            ),
                            TextColor(Color::srgb(0.94, 0.96, 0.98)),
                            RenamePromptPart::Text,
                        ),
                    );
                });
            prompt.spawn((
                Text::new("Enter to save, Esc to cancel. Empty restores the default name."),
                crate::menu_style::MenuText::font_only(crate::hud_style::TextRole::Control),
                TextColor(Color::srgba(0.70, 0.76, 0.84, 0.85)),
            ));
        });
}

pub fn update_rename_prompt(
    entry: Res<TextEntry>,
    added: Query<(), Added<RenamePromptPart>>,
    mut initialized: Local<bool>,
    mut panels: Query<(&mut Node, &RenamePromptPart)>,
    mut texts: Query<(&mut Text, &RenamePromptPart)>,
) {
    if *initialized && !entry.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;

    let text = entry.before_text(TextEntryTarget::FolderName);
    for (mut node, part) in &mut panels {
        if *part == RenamePromptPart::Panel {
            crate::set_field(
                &mut node,
                |node| &mut node.display,
                crate::display_if(text.is_some()),
            );
        }
    }
    let Some(text) = text else {
        return;
    };
    for (mut shown, part) in &mut texts {
        if *part == RenamePromptPart::Text {
            crate::set_text_if_neq(&mut shown, text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::input::keyboard::{KeyboardFocusLost, KeyboardInput};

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

    #[test]
    fn target_pole_commits_on_blur_enter_and_idle_while_escape_cancels() {
        let mut app = App::new();
        app.add_message::<KeyboardInput>()
            .add_message::<KeyboardFocusLost>()
            .init_resource::<TextEntry>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(Update, handle_text_entry_keyboard);

        // Spawn pole 0 box (not hovered) so a left click lands outside.
        app.world_mut().spawn((
            Interaction::None,
            TextEntryBox(TextEntryTarget::TargetPole(0)),
        ));
        {
            let mut entry = app.world_mut().resource_mut::<TextEntry>();
            entry.begin(TextEntryTarget::TargetPole(0), "dark");
            entry.push('!');
            // Enter commits and keeps focus.
            entry.submit();
            assert_eq!(entry.editing(), Some(TextEntryTarget::TargetPole(0)));
            assert_eq!(
                entry
                    .take_submitted(TextEntryTarget::TargetPole(0))
                    .as_deref(),
                Some("dark!")
            );

            // Typing marks dirty and idle commit fires at TEXT_IDLE_COMMIT_SECS.
            entry.push('?');
            assert!(entry.is_dirty());
            assert_eq!(entry.tick_pole_idle(TEXT_IDLE_COMMIT_SECS * 0.5), None);
            assert_eq!(
                entry.tick_pole_idle(TEXT_IDLE_COMMIT_SECS * 0.6),
                Some((0, "dark!?".to_owned()))
            );
            assert_eq!(
                entry
                    .take_submitted(TextEntryTarget::TargetPole(0))
                    .as_deref(),
                Some("dark!?")
            );
            entry.push('x');
        }

        // Outside pointer press commits on blur instead of cancelling.
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        let mut entry = app.world_mut().resource_mut::<TextEntry>();
        assert!(!entry.is_active());
        assert_eq!(
            entry
                .take_submitted(TextEntryTarget::TargetPole(0))
                .as_deref(),
            Some("dark!?x")
        );

        // Escape cancels without emitting a submission.
        entry.begin(TextEntryTarget::TargetPole(0), "accepted");
        entry.push('9');
        entry.cancel();
        assert!(!entry.is_active());
        assert_eq!(entry.take_submitted(TextEntryTarget::TargetPole(0)), None);
    }

    #[test]
    fn target_pole_tab_and_shift_tab_cycle_and_wrap_committing_each_leaving_pole() {
        use crate::input_bindings::{test_shift_key, test_tab_key};
        use bevy::input::keyboard::Key;
        use bevy::input::ButtonState;

        let mut app = App::new();
        app.add_message::<KeyboardInput>()
            .add_message::<KeyboardFocusLost>()
            .init_resource::<TextEntry>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(Update, handle_text_entry_keyboard);

        {
            let mut entry = app.world_mut().resource_mut::<TextEntry>();
            entry.set_pole_values([
                "dark".into(),
                "bright".into(),
                "empty".into(),
                "crowded".into(),
                "sketch".into(),
                "photo".into(),
            ]);
            entry.begin(TextEntryTarget::TargetPole(5), "photo");
            entry.push('s');
        }

        // Tab from pole 5 wraps to pole 0 and commits "photos" for pole 5.
        app.world_mut().write_message(KeyboardInput {
            key_code: test_tab_key(),
            logical_key: Key::Tab,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        {
            let mut entry = app.world_mut().resource_mut::<TextEntry>();
            assert_eq!(entry.editing(), Some(TextEntryTarget::TargetPole(0)));
            assert_eq!(entry.text(TextEntryTarget::TargetPole(0)), Some("dark"));
            assert_eq!(
                entry.drain_submitted_poles(),
                vec![(5, "photos".to_owned())]
            );
        }

        // Shift+Tab from pole 0 wraps back to pole 5 with "photos" preserved.
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(test_shift_key());
        app.world_mut().write_message(KeyboardInput {
            key_code: test_tab_key(),
            logical_key: Key::Tab,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        {
            let mut entry = app.world_mut().resource_mut::<TextEntry>();
            assert_eq!(entry.editing(), Some(TextEntryTarget::TargetPole(5)));
            assert_eq!(entry.text(TextEntryTarget::TargetPole(5)), Some("photos"));
            assert_eq!(entry.drain_submitted_poles(), vec![(0, "dark".to_owned())]);
        }
    }

    #[test]
    fn target_pole_and_discovery_query_respect_character_limits() {
        let mut entry = TextEntry::default();
        let huge = "a".repeat(3000);
        entry.begin(TextEntryTarget::TargetPole(2), "");
        entry.paste(&huge);
        assert_eq!(
            entry
                .text(TextEntryTarget::TargetPole(2))
                .map(|s| s.chars().count()),
            Some(MAX_TARGET_POLE_CHARS)
        );

        entry.begin(TextEntryTarget::DiscoveryQuery, "");
        entry.paste(&huge);
        assert_eq!(
            entry
                .text(TextEntryTarget::DiscoveryQuery)
                .map(|s| s.chars().count()),
            Some(MAX_LONG_CHARS)
        );
        entry.submit();
        assert!(!entry.is_active());
        assert_eq!(
            entry
                .take_submitted(TextEntryTarget::DiscoveryQuery)
                .map(|s| s.chars().count()),
            Some(MAX_LONG_CHARS)
        );
    }
}
