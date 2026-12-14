//! Shared text-editing buffer, clipboard handle, and keyboard shortcut
//! dispatcher used by every text field and combobox filter in the viewer.
//!
//! All editing shortcuts resolve through [`ControlBindings`] (`ActionContext::TextEntry`)
//! so every shortcut is listed, conflict-checked, rebindable, and persisted in
//! the same controls table as the rest of the viewer.

use std::ops::Range;

use bevy::ecs::message::MessageCursor;
use bevy::ecs::system::SystemParam;
use bevy::input::keyboard::{Key, KeyboardFocusLost, KeyboardInput};
use bevy::prelude::*;

use crate::input_bindings::{
    Action, BindingEditor, ControlBindings, ControlInputState, Modifier, TextModifierState,
};

/// Maximum undo snapshots kept per edit session.
const MAX_UNDO_HISTORY: usize = 128;

/// Persistent clipboard handle kept alive across frames so X11/Wayland
/// clipboard ownership survives after Ctrl+C / Ctrl+X.
pub struct TextClipboard {
    backend: ClipboardBackend,
}

enum ClipboardBackend {
    System(Option<arboard::Clipboard>),
    InMemory(String),
    #[cfg(test)]
    Failing,
}

impl Default for TextClipboard {
    fn default() -> Self {
        Self::system()
    }
}

impl TextClipboard {
    /// Uses the operating system clipboard, opened lazily on first access.
    pub fn system() -> Self {
        Self {
            backend: ClipboardBackend::System(None),
        }
    }

    /// Isolated in-memory clipboard for tests and headless runs.
    pub fn in_memory() -> Self {
        Self {
            backend: ClipboardBackend::InMemory(String::new()),
        }
    }

    #[cfg(test)]
    fn failing() -> Self {
        Self {
            backend: ClipboardBackend::Failing,
        }
    }

    pub fn get_text(&mut self) -> Option<String> {
        match &mut self.backend {
            ClipboardBackend::InMemory(text) => (!text.is_empty()).then(|| text.clone()),
            #[cfg(test)]
            ClipboardBackend::Failing => None,
            ClipboardBackend::System(slot) => {
                let clipboard = match slot.as_mut() {
                    Some(clipboard) => clipboard,
                    None => match arboard::Clipboard::new() {
                        Ok(clipboard) => slot.insert(clipboard),
                        Err(error) => {
                            warn!("Could not open clipboard to paste: {error}");
                            return None;
                        }
                    },
                };
                match clipboard.get_text() {
                    Ok(text) => Some(text),
                    Err(error) => {
                        warn!("Could not paste: {error}");
                        None
                    }
                }
            }
        }
    }

    /// Writes `text` to the clipboard, returning `true` when the write succeeded.
    pub fn set_text(&mut self, text: &str) -> bool {
        match &mut self.backend {
            ClipboardBackend::InMemory(stored) => {
                stored.clear();
                stored.push_str(text);
                true
            }
            #[cfg(test)]
            ClipboardBackend::Failing => false,
            ClipboardBackend::System(slot) => {
                let clipboard = match slot.as_mut() {
                    Some(clipboard) => clipboard,
                    None => match arboard::Clipboard::new() {
                        Ok(clipboard) => slot.insert(clipboard),
                        Err(error) => {
                            warn!("Could not open clipboard to copy: {error}");
                            return false;
                        }
                    },
                };
                match clipboard.set_text(text) {
                    Ok(()) => true,
                    Err(error) => {
                        warn!("Could not copy: {error}");
                        false
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct EditSnapshot {
    text: String,
    cursor: usize,
    anchor: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoalesceKind {
    InsertWord,
    InsertSpace,
    DeleteBack,
    DeleteForward,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CharClass {
    Word,
    Whitespace,
    Symbol,
}

fn char_class(ch: char) -> CharClass {
    if ch.is_whitespace() {
        CharClass::Whitespace
    } else if ch.is_alphanumeric() || ch == '_' {
        CharClass::Word
    } else {
        CharClass::Symbol
    }
}

/// Outcome of applying a [`ActionContext::TextEntry`](crate::ActionContext::TextEntry)
/// action to a [`TextEditBuffer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TextActionOutcome {
    pub handled: bool,
    pub text_changed: bool,
}

/// Outcome of dispatching a single [`KeyboardInput`] event against a
/// [`TextEditBuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextKeyOutcome {
    Edited { text_changed: bool },
    Enter { shift: bool },
    Tab { shift: bool },
    Ignored,
}

/// Editable UTF-8 text buffer with caret, selection, word navigation, and
/// bounded undo/redo history.
#[derive(Clone, Debug)]
pub struct TextEditBuffer {
    text: String,
    /// Byte offset of the caret, always on a UTF-8 char boundary.
    cursor: usize,
    /// Byte offset of the selection anchor, always on a UTF-8 char boundary
    /// and never equal to `cursor`.
    anchor: Option<usize>,
    max_chars: usize,
    multiline: bool,
    undo_stack: Vec<EditSnapshot>,
    redo_stack: Vec<EditSnapshot>,
    last_coalesce: Option<CoalesceKind>,
    revision: u64,
}

impl Default for TextEditBuffer {
    fn default() -> Self {
        Self {
            text: String::new(),
            cursor: 0,
            anchor: None,
            max_chars: 256,
            multiline: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            last_coalesce: None,
            revision: 0,
        }
    }
}

impl PartialEq for TextEditBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
            && self.cursor == other.cursor
            && self.anchor == other.anchor
            && self.max_chars == other.max_chars
            && self.multiline == other.multiline
    }
}

impl Eq for TextEditBuffer {}

impl TextEditBuffer {
    pub fn new(initial: &str, max_chars: usize, multiline: bool) -> Self {
        let mut buffer = Self::default();
        buffer.reset(initial, max_chars, multiline);
        buffer
    }

    pub fn reset(&mut self, initial: &str, max_chars: usize, multiline: bool) {
        self.max_chars = max_chars.max(1);
        self.multiline = multiline;
        self.text = initial.chars().take(self.max_chars).collect();
        self.cursor = self.text.len();
        self.anchor = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.last_coalesce = None;
        self.bump_revision();
    }

    /// Resets the buffer to `initial` without truncating an existing value that
    /// already exceeds `max_chars`; `max_chars` still caps subsequent
    /// insertions and pastes.
    pub fn reset_preserving_initial(&mut self, initial: &str, max_chars: usize, multiline: bool) {
        self.max_chars = max_chars.max(1);
        self.multiline = multiline;
        self.text = initial.to_owned();
        self.cursor = self.text.len();
        self.anchor = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.last_coalesce = None;
        self.bump_revision();
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.anchor = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.last_coalesce = None;
        self.bump_revision();
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn anchor(&self) -> Option<usize> {
        self.anchor
    }

    pub fn multiline(&self) -> bool {
        self.multiline
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Active selection byte range, or `None` when the caret is collapsed.
    pub fn selection(&self) -> Option<Range<usize>> {
        let anchor = self.anchor?;
        (anchor != self.cursor).then(|| anchor.min(self.cursor)..anchor.max(self.cursor))
    }

    /// Selected slice, or `None` when nothing is selected.
    pub fn selected_text(&self) -> Option<&str> {
        self.selection().map(|range| &self.text[range])
    }

    /// Splits the text into `(before, selected, after)` spans for rendering.
    ///
    /// When nothing is selected, `selected` is empty and `before`/`after` split
    /// at the caret so the end of `before` gives the caret's exact layout X.
    pub fn display_parts(&self) -> (&str, &str, &str) {
        if let Some(range) = self.selection() {
            (
                &self.text[..range.start],
                &self.text[range.start..range.end],
                &self.text[range.end..],
            )
        } else {
            (&self.text[..self.cursor], "", &self.text[self.cursor..])
        }
    }

    /// Prefix span shown in the root `Text` node while editing.
    pub fn before_part(&self) -> &str {
        self.display_parts().0
    }

    /// Inserts a single character at the caret, replacing any selection.
    pub fn insert_char(&mut self, character: char) -> bool {
        if character.is_control() && !(self.multiline && character == '\n') {
            return false;
        }
        let selected_chars = self
            .selected_text()
            .map_or(0, |selected| selected.chars().count());
        let current_chars = self.text.chars().count();
        if current_chars.saturating_sub(selected_chars) >= self.max_chars {
            return false;
        }
        let kind = if character.is_whitespace() {
            CoalesceKind::InsertSpace
        } else {
            CoalesceKind::InsertWord
        };
        let has_selection = self.selection().is_some();
        self.record_undo(if has_selection { None } else { Some(kind) });
        self.delete_selection_raw();
        self.text.insert(self.cursor, character);
        self.cursor += character.len_utf8();
        self.anchor = None;
        self.bump_revision();
        true
    }

    /// Pastes `raw` at the caret, replacing any active selection and enforcing
    /// single-line / character-limit rules.
    pub fn paste(&mut self, raw: &str) -> bool {
        let prepared = if self.multiline {
            raw
        } else if raw.contains('\n') || raw.contains('\r') {
            raw.lines().next().unwrap_or_default().trim()
        } else {
            raw
        };
        let selected_chars = self
            .selected_text()
            .map_or(0, |selected| selected.chars().count());
        let remaining = self
            .max_chars
            .saturating_sub(self.text.chars().count().saturating_sub(selected_chars));
        let filtered: String = prepared
            .chars()
            .filter(|character| !character.is_control() || (self.multiline && *character == '\n'))
            .take(remaining)
            .collect();
        if filtered.is_empty() {
            return false;
        }
        self.record_undo(None);
        self.delete_selection_raw();
        self.text.insert_str(self.cursor, &filtered);
        self.cursor += filtered.len();
        self.anchor = None;
        self.bump_revision();
        true
    }

    pub fn select_all(&mut self) -> bool {
        if self.text.is_empty() {
            return false;
        }
        let next_anchor = Some(0);
        let next_cursor = self.text.len();
        if self.anchor == next_anchor && self.cursor == next_cursor {
            return false;
        }
        self.anchor = next_anchor;
        self.cursor = next_cursor;
        self.last_coalesce = None;
        self.bump_revision();
        true
    }

    /// Selects the word (or contiguous whitespace/symbol run) at `byte_index`.
    pub fn select_word_at(&mut self, byte_index: usize) -> bool {
        if self.text.is_empty() {
            return false;
        }
        let clamped = self.snap_boundary(byte_index);
        let target_start = if clamped < self.text.len() {
            clamped
        } else {
            self.prev_char_boundary(self.text.len())
        };
        let Some(target_char) = self.text[target_start..].chars().next() else {
            return false;
        };
        let target_class = char_class(target_char);

        let mut start = target_start;
        while start > 0 {
            let prev = self.prev_char_boundary(start);
            let ch = self.text[prev..start].chars().next().unwrap();
            if char_class(ch) != target_class {
                break;
            }
            start = prev;
        }

        let mut end = target_start + target_char.len_utf8();
        while end < self.text.len() {
            let ch = self.text[end..].chars().next().unwrap();
            if char_class(ch) != target_class {
                break;
            }
            end += ch.len_utf8();
        }

        self.anchor = Some(start);
        self.cursor = end;
        self.normalize_anchor();
        self.last_coalesce = None;
        self.bump_revision();
        true
    }

    /// Selects the word around the current caret (used when `TextSelectWord`
    /// is invoked via a keyboard shortcut).
    pub fn select_word_at_cursor(&mut self) -> bool {
        if self.text.is_empty() {
            return false;
        }
        // Prefer a word char immediately under or before the caret when the
        // caret sits at the end of a word before whitespace/punctuation.
        let at_word = self.text[self.cursor..]
            .chars()
            .next()
            .is_some_and(|ch| char_class(ch) == CharClass::Word);
        let target = if at_word || self.cursor == 0 {
            self.cursor
        } else {
            let prev = self.prev_char_boundary(self.cursor);
            if self.text[prev..self.cursor]
                .chars()
                .next()
                .is_some_and(|ch| char_class(ch) == CharClass::Word)
            {
                prev
            } else {
                self.cursor
            }
        };
        self.select_word_at(target)
    }

    /// Places the caret at `byte_index`, optionally extending the selection.
    pub fn set_cursor(&mut self, byte_index: usize, extend_selection: bool) -> bool {
        let next = self.snap_boundary(byte_index);
        let prev_cursor = self.cursor;
        let prev_anchor = self.anchor;
        if extend_selection {
            self.anchor.get_or_insert(self.cursor);
        } else {
            self.anchor = None;
        }
        self.cursor = next;
        self.normalize_anchor();
        let changed = self.cursor != prev_cursor || self.anchor != prev_anchor;
        if changed {
            self.last_coalesce = None;
            self.bump_revision();
        }
        changed
    }

    /// Sets selection from `anchor_byte` to `cursor_byte` during a pointer drag.
    pub fn drag_select_to(&mut self, anchor_byte: usize, cursor_byte: usize) -> bool {
        let next_anchor = self.snap_boundary(anchor_byte);
        let next_cursor = self.snap_boundary(cursor_byte);
        let prev_cursor = self.cursor;
        let prev_anchor = self.anchor;
        self.anchor = (next_anchor != next_cursor).then_some(next_anchor);
        self.cursor = next_cursor;
        let changed = self.cursor != prev_cursor || self.anchor != prev_anchor;
        if changed {
            self.last_coalesce = None;
            self.bump_revision();
        }
        changed
    }

    pub fn move_left(&mut self, extend: bool) -> bool {
        if !extend {
            if let Some(range) = self.selection() {
                self.cursor = range.start;
                self.anchor = None;
                self.last_coalesce = None;
                self.bump_revision();
                return true;
            }
        }
        let target = self.prev_char_boundary(self.cursor);
        self.move_to(target, extend)
    }

    pub fn move_right(&mut self, extend: bool) -> bool {
        if !extend {
            if let Some(range) = self.selection() {
                self.cursor = range.end;
                self.anchor = None;
                self.last_coalesce = None;
                self.bump_revision();
                return true;
            }
        }
        let target = self.next_char_boundary(self.cursor);
        self.move_to(target, extend)
    }

    pub fn move_word_left(&mut self, extend: bool) -> bool {
        let target = self.prev_word_boundary(self.cursor);
        self.move_to(target, extend)
    }

    pub fn move_word_right(&mut self, extend: bool) -> bool {
        let target = self.next_word_boundary(self.cursor);
        self.move_to(target, extend)
    }

    pub fn move_line_start(&mut self, extend: bool) -> bool {
        let target = if self.multiline {
            self.text[..self.cursor]
                .rfind('\n')
                .map_or(0, |index| index + 1)
        } else {
            0
        };
        self.move_to(target, extend)
    }

    pub fn move_line_end(&mut self, extend: bool) -> bool {
        let target = if self.multiline {
            self.text[self.cursor..]
                .find('\n')
                .map_or(self.text.len(), |offset| self.cursor + offset)
        } else {
            self.text.len()
        };
        self.move_to(target, extend)
    }

    pub fn backspace(&mut self) -> bool {
        if self.selection().is_some() {
            self.record_undo(None);
            self.delete_selection_raw();
            self.bump_revision();
            return true;
        }
        if self.cursor == 0 {
            return false;
        }
        self.record_undo(Some(CoalesceKind::DeleteBack));
        let prev = self.prev_char_boundary(self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
        self.anchor = None;
        self.bump_revision();
        true
    }

    pub fn delete(&mut self) -> bool {
        if self.selection().is_some() {
            self.record_undo(None);
            self.delete_selection_raw();
            self.bump_revision();
            return true;
        }
        if self.cursor >= self.text.len() {
            return false;
        }
        self.record_undo(Some(CoalesceKind::DeleteForward));
        let next = self.next_char_boundary(self.cursor);
        self.text.drain(self.cursor..next);
        self.anchor = None;
        self.bump_revision();
        true
    }

    pub fn delete_word_back(&mut self) -> bool {
        if self.selection().is_some() {
            return self.backspace();
        }
        if self.cursor == 0 {
            return false;
        }
        self.record_undo(None);
        let prev = self.prev_word_boundary(self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
        self.anchor = None;
        self.bump_revision();
        true
    }

    pub fn delete_word_forward(&mut self) -> bool {
        if self.selection().is_some() {
            return self.delete();
        }
        if self.cursor >= self.text.len() {
            return false;
        }
        self.record_undo(None);
        let next = self.next_word_boundary(self.cursor);
        self.text.drain(self.cursor..next);
        self.anchor = None;
        self.bump_revision();
        true
    }

    pub fn copy(&self) -> Option<String> {
        self.selected_text().map(str::to_owned)
    }

    pub fn cut(&mut self) -> Option<String> {
        let selected = self.copy()?;
        self.record_undo(None);
        self.delete_selection_raw();
        self.bump_revision();
        Some(selected)
    }

    pub fn undo(&mut self) -> bool {
        let Some(previous) = self.undo_stack.pop() else {
            return false;
        };
        let current = self.snapshot();
        self.redo_stack.push(current);
        let text_changed = self.text != previous.text;
        self.apply_snapshot(previous);
        self.last_coalesce = None;
        self.bump_revision();
        text_changed
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        let current = self.snapshot();
        self.undo_stack.push(current);
        let text_changed = self.text != next.text;
        self.apply_snapshot(next);
        self.last_coalesce = None;
        self.bump_revision();
        text_changed
    }

    /// Applies one [`ActionContext::TextEntry`](crate::ActionContext::TextEntry)
    /// action to this buffer.
    pub(crate) fn apply_action(
        &mut self,
        action: Action,
        clipboard: Option<&mut TextClipboard>,
    ) -> TextActionOutcome {
        let text_changed = match action {
            Action::TextSelectAll => {
                self.select_all();
                false
            }
            Action::TextCopy => {
                if let (Some(text), Some(clipboard)) = (self.copy(), clipboard) {
                    clipboard.set_text(&text);
                }
                false
            }
            Action::TextCut => {
                if let Some(text) = self.copy() {
                    if let Some(clipboard) = clipboard {
                        if !clipboard.set_text(&text) {
                            return TextActionOutcome {
                                handled: true,
                                text_changed: false,
                            };
                        }
                    }
                    self.cut().is_some()
                } else {
                    false
                }
            }
            Action::TextPaste => clipboard
                .and_then(TextClipboard::get_text)
                .is_some_and(|text| self.paste(&text)),
            Action::TextUndo => self.undo(),
            Action::TextRedo => self.redo(),
            Action::TextSelectWord => {
                self.select_word_at_cursor();
                false
            }
            Action::TextMoveLeft => {
                self.move_left(false);
                false
            }
            Action::TextMoveRight => {
                self.move_right(false);
                false
            }
            Action::TextMoveWordLeft => {
                self.move_word_left(false);
                false
            }
            Action::TextMoveWordRight => {
                self.move_word_right(false);
                false
            }
            Action::TextMoveLineStart => {
                self.move_line_start(false);
                false
            }
            Action::TextMoveLineEnd => {
                self.move_line_end(false);
                false
            }
            Action::TextSelectLeft => {
                self.move_left(true);
                false
            }
            Action::TextSelectRight => {
                self.move_right(true);
                false
            }
            Action::TextSelectWordLeft => {
                self.move_word_left(true);
                false
            }
            Action::TextSelectWordRight => {
                self.move_word_right(true);
                false
            }
            Action::TextSelectLineStart => {
                self.move_line_start(true);
                false
            }
            Action::TextSelectLineEnd => {
                self.move_line_end(true);
                false
            }
            Action::TextBackspace => self.backspace(),
            Action::TextDelete => self.delete(),
            Action::TextDeleteWordBack => self.delete_word_back(),
            Action::TextDeleteWordForward => self.delete_word_forward(),
            _ => {
                return TextActionOutcome {
                    handled: false,
                    text_changed: false,
                };
            }
        };
        TextActionOutcome {
            handled: true,
            text_changed,
        }
    }

    fn move_to(&mut self, target: usize, extend: bool) -> bool {
        let prev_cursor = self.cursor;
        let prev_anchor = self.anchor;
        if extend {
            self.anchor.get_or_insert(self.cursor);
        } else {
            self.anchor = None;
        }
        self.cursor = target;
        self.normalize_anchor();
        let changed = self.cursor != prev_cursor || self.anchor != prev_anchor;
        if changed {
            self.last_coalesce = None;
            self.bump_revision();
        }
        changed
    }

    fn delete_selection_raw(&mut self) {
        if let Some(range) = self.selection() {
            self.text.drain(range.clone());
            self.cursor = range.start;
            self.anchor = None;
        }
    }

    fn snapshot(&self) -> EditSnapshot {
        EditSnapshot {
            text: self.text.clone(),
            cursor: self.cursor,
            anchor: self.anchor,
        }
    }

    fn apply_snapshot(&mut self, snapshot: EditSnapshot) {
        self.text = snapshot.text;
        self.cursor = self.snap_boundary(snapshot.cursor);
        self.anchor = snapshot.anchor.map(|anchor| self.snap_boundary(anchor));
        self.normalize_anchor();
    }

    fn record_undo(&mut self, coalesce: Option<CoalesceKind>) {
        self.redo_stack.clear();
        if let Some(kind) = coalesce {
            if self.last_coalesce == Some(kind) && !self.undo_stack.is_empty() {
                return;
            }
        }
        self.last_coalesce = coalesce;
        if self.undo_stack.len() >= MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.snapshot());
    }

    fn normalize_anchor(&mut self) {
        if self.anchor == Some(self.cursor) {
            self.anchor = None;
        }
    }

    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    fn snap_boundary(&self, index: usize) -> usize {
        let mut clamped = index.min(self.text.len());
        while clamped > 0 && !self.text.is_char_boundary(clamped) {
            clamped -= 1;
        }
        clamped
    }

    fn prev_char_boundary(&self, pos: usize) -> usize {
        let pos = self.snap_boundary(pos);
        self.text[..pos]
            .char_indices()
            .next_back()
            .map_or(0, |(index, _)| index)
    }

    fn next_char_boundary(&self, pos: usize) -> usize {
        let pos = self.snap_boundary(pos);
        self.text[pos..]
            .chars()
            .next()
            .map_or(self.text.len(), |ch| pos + ch.len_utf8())
    }

    fn prev_word_boundary(&self, pos: usize) -> usize {
        let mut idx = self.snap_boundary(pos);
        while idx > 0 {
            let prev = self.prev_char_boundary(idx);
            let ch = self.text[prev..idx].chars().next().unwrap();
            if char_class(ch) != CharClass::Whitespace {
                break;
            }
            idx = prev;
        }
        if idx == 0 {
            return 0;
        }
        let prev = self.prev_char_boundary(idx);
        let target_class = char_class(self.text[prev..idx].chars().next().unwrap());
        idx = prev;
        while idx > 0 {
            let prev = self.prev_char_boundary(idx);
            let ch = self.text[prev..idx].chars().next().unwrap();
            if char_class(ch) != target_class {
                break;
            }
            idx = prev;
        }
        idx
    }

    fn next_word_boundary(&self, pos: usize) -> usize {
        let mut idx = self.snap_boundary(pos);
        while idx < self.text.len() {
            let ch = self.text[idx..].chars().next().unwrap();
            if char_class(ch) != CharClass::Whitespace {
                break;
            }
            idx += ch.len_utf8();
        }
        if idx >= self.text.len() {
            return self.text.len();
        }
        let target_class = char_class(self.text[idx..].chars().next().unwrap());
        while idx < self.text.len() {
            let ch = self.text[idx..].chars().next().unwrap();
            if char_class(ch) != target_class {
                break;
            }
            idx += ch.len_utf8();
        }
        idx
    }
}

/// Bundled Bevy system parameters for reading keyboard events, shortcut
/// bindings, focus-loss resets, modifier tracking, and clipboard access in any
/// text-editing system.
#[derive(SystemParam)]
pub struct TextShortcutInput<'w, 's> {
    keyboard: MessageReader<'w, 's, KeyboardInput>,
    focus_lost: Option<Res<'w, Messages<KeyboardFocusLost>>>,
    focus_lost_cursor: Local<'s, MessageCursor<KeyboardFocusLost>>,
    modifiers: Local<'s, TextModifierState>,
    keys: Option<Res<'w, ButtonInput<KeyCode>>>,
    bindings: Option<Res<'w, ControlBindings>>,
    input_state: Option<Res<'w, ControlInputState>>,
    editor: Option<Res<'w, BindingEditor>>,
    clipboard: Option<NonSendMut<'w, TextClipboard>>,
}

impl TextShortcutInput<'_, '_> {
    /// Clears tracked modifiers on focus loss and drains this frame's
    /// [`KeyboardInput`] events.
    pub(crate) fn drain_events(&mut self) -> Vec<KeyboardInput> {
        if let Some(messages) = self.focus_lost.as_deref() {
            if self.focus_lost_cursor.read(messages).count() > 0 {
                self.modifiers.clear();
            }
        }
        self.keyboard.read().cloned().collect()
    }

    pub(crate) fn capturing_binding(&self) -> bool {
        self.editor
            .as_deref()
            .is_some_and(BindingEditor::holds_input)
    }

    pub(crate) fn observe_inactive(&mut self, events: &[KeyboardInput]) {
        for event in events {
            self.modifiers.observe_key_event(event);
        }
    }

    pub(crate) fn observe_one(&mut self, event: &KeyboardInput) {
        self.modifiers.observe_key_event(event);
    }

    pub(crate) fn dispatch(
        &mut self,
        buffer: &mut TextEditBuffer,
        event: &KeyboardInput,
    ) -> TextKeyOutcome {
        let default_bindings = ControlBindings::default();
        let bindings = self.bindings.as_deref().unwrap_or(&default_bindings);
        dispatch_text_key_event(
            buffer,
            event,
            &mut self.modifiers,
            self.keys.as_deref(),
            bindings,
            self.input_state.as_deref(),
            self.clipboard.as_deref_mut(),
        )
    }
}

/// Dispatches one [`KeyboardInput`] event against `buffer` using `bindings`
/// for every text-editing shortcut, then falling back to printable character
/// insertion when no shortcut or command modifier applies.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_text_key_event(
    buffer: &mut TextEditBuffer,
    event: &KeyboardInput,
    modifiers: &mut TextModifierState,
    keys: Option<&ButtonInput<KeyCode>>,
    bindings: &ControlBindings,
    input_state: Option<&ControlInputState>,
    clipboard: Option<&mut TextClipboard>,
) -> TextKeyOutcome {
    if modifiers.observe_key_event(event) || !event.state.is_pressed() {
        return TextKeyOutcome::Ignored;
    }
    let held = modifiers.effective_modifiers(keys);
    let doubled = !event.repeat && input_state.is_some_and(|s| s.is_key_doubled(event.key_code));
    if let Some(action) = bindings.text_action_for_key(event.key_code, held, doubled) {
        let outcome = buffer.apply_action(action, clipboard);
        if outcome.handled {
            return TextKeyOutcome::Edited {
                text_changed: outcome.text_changed,
            };
        }
    }
    match &event.logical_key {
        Key::Enter => TextKeyOutcome::Enter {
            shift: held.contains(Modifier::Shift),
        },
        Key::Tab => TextKeyOutcome::Tab {
            shift: held.contains(Modifier::Shift),
        },
        Key::Character(characters) if !modifiers.blocks_character_input(keys) => {
            let mut text_changed = false;
            for character in characters.chars() {
                text_changed |= buffer.insert_char(character);
            }
            TextKeyOutcome::Edited { text_changed }
        }
        Key::Space if !modifiers.blocks_character_input(keys) => {
            let text_changed = buffer.insert_char(' ');
            TextKeyOutcome::Edited { text_changed }
        }
        _ => TextKeyOutcome::Ignored,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input_bindings::{Chord, Input, Modifiers};
    use bevy::input::ButtonState;

    fn key_for(bindings: &ControlBindings, action: Action) -> KeyCode {
        bindings
            .chords(action)
            .find_map(|chord| match chord.input {
                Input::Key(code) => Some(code),
                _ => None,
            })
            .expect("keyboard chord")
    }

    fn press_event(key_code: KeyCode, logical_key: Key) -> KeyboardInput {
        KeyboardInput {
            key_code,
            logical_key,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        }
    }

    fn release_event(key_code: KeyCode, logical_key: Key) -> KeyboardInput {
        KeyboardInput {
            key_code,
            logical_key,
            state: ButtonState::Released,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        }
    }

    #[test]
    fn cursor_navigation_selection_and_word_jumps_work_on_unicode() {
        let mut buf = TextEditBuffer::new("café world_42!  end", 128, false);
        assert_eq!(buf.cursor(), buf.text().len());

        // Word-left skips spaces and jumps across words and punctuation cleanly.
        buf.move_word_left(false);
        assert_eq!(&buf.text()[buf.cursor()..], "end");
        buf.move_word_left(false);
        assert_eq!(&buf.text()[buf.cursor()..], "!  end");
        buf.move_word_left(false);
        assert_eq!(&buf.text()[buf.cursor()..], "world_42!  end");

        // Shift+word-right selects "world_42".
        buf.move_word_right(true);
        assert_eq!(buf.selected_text(), Some("world_42"));
        assert_eq!(buf.display_parts(), ("café ", "world_42", "!  end"));

        // Plain left collapses selection to its start; plain right to its end.
        buf.move_left(false);
        assert_eq!(buf.selection(), None);
        assert_eq!(&buf.text()[buf.cursor()..], "world_42!  end");

        buf.move_word_right(true);
        buf.move_right(false);
        assert_eq!(buf.selection(), None);
        assert_eq!(&buf.text()[buf.cursor()..], "!  end");

        // Home and Shift+End select the entire string.
        buf.move_line_start(false);
        assert_eq!(buf.cursor(), 0);
        buf.move_line_end(true);
        assert_eq!(buf.selected_text(), Some("café world_42!  end"));
    }

    #[test]
    fn word_selection_classifies_words_whitespace_and_symbols() {
        let mut buf = TextEditBuffer::new("https://example.com/foo_bar baz", 128, false);
        let foo_pos = buf.text().find("bar").unwrap();
        buf.select_word_at(foo_pos);
        assert_eq!(buf.selected_text(), Some("foo_bar"));

        let slash_pos = buf.text().find("//").unwrap();
        buf.select_word_at(slash_pos);
        assert_eq!(buf.selected_text(), Some("://"));

        let space_pos = buf.text().find(' ').unwrap();
        buf.select_word_at(space_pos);
        assert_eq!(buf.selected_text(), Some(" "));

        // Selecting word at end of string picks the trailing word.
        buf.move_line_end(false);
        buf.select_word_at_cursor();
        assert_eq!(buf.selected_text(), Some("baz"));
    }

    #[test]
    fn copy_cut_paste_and_undo_redo_round_trip() {
        let mut buf = TextEditBuffer::new("alpha beta gamma", 64, false);
        let mut clip = TextClipboard::in_memory();

        // Select "beta" and copy.
        let beta_pos = buf.text().find("beta").unwrap();
        buf.select_word_at(beta_pos);
        buf.apply_action(Action::TextCopy, Some(&mut clip));
        assert_eq!(clip.get_text().as_deref(), Some("beta"));
        assert_eq!(buf.text(), "alpha beta gamma");

        // Cut "beta", move to end, insert space, paste "beta".
        let outcome = buf.apply_action(Action::TextCut, Some(&mut clip));
        assert!(outcome.text_changed);
        assert_eq!(buf.text(), "alpha  gamma");
        assert_eq!(clip.get_text().as_deref(), Some("beta"));

        buf.apply_action(Action::TextMoveLineEnd, Some(&mut clip));
        buf.insert_char(' ');
        let outcome = buf.apply_action(Action::TextPaste, Some(&mut clip));
        assert!(outcome.text_changed);
        assert_eq!(buf.text(), "alpha  gamma beta");

        // Undo paste -> undo space -> undo cut restores original text.
        assert!(
            buf.apply_action(Action::TextUndo, Some(&mut clip))
                .text_changed
        );
        assert_eq!(buf.text(), "alpha  gamma ");
        assert!(
            buf.apply_action(Action::TextUndo, Some(&mut clip))
                .text_changed
        );
        assert_eq!(buf.text(), "alpha  gamma");
        assert!(
            buf.apply_action(Action::TextUndo, Some(&mut clip))
                .text_changed
        );
        assert_eq!(buf.text(), "alpha beta gamma");

        // Redo replays the cut.
        assert!(
            buf.apply_action(Action::TextRedo, Some(&mut clip))
                .text_changed
        );
        assert_eq!(buf.text(), "alpha  gamma");
    }

    #[test]
    fn paste_replaces_selection_respecting_max_chars_and_empty_paste_keeps_selection() {
        let mut buf = TextEditBuffer::new("hello", 5, false);
        buf.select_all();
        // Empty clipboard must NOT delete the selection.
        let mut empty_clip = TextClipboard::in_memory();
        let outcome = buf.apply_action(Action::TextPaste, Some(&mut empty_clip));
        assert!(!outcome.text_changed);
        assert_eq!(buf.text(), "hello");
        assert_eq!(buf.selected_text(), Some("hello"));

        // Replacing a full-capacity selection fits up to max_chars.
        empty_clip.set_text("world!!!");
        let outcome = buf.apply_action(Action::TextPaste, Some(&mut empty_clip));
        assert!(outcome.text_changed);
        assert_eq!(buf.text(), "world");
    }

    #[test]
    fn delete_and_word_deletions_work_with_and_without_selection() {
        let mut buf = TextEditBuffer::new("one two three", 64, false);
        buf.delete_word_back();
        assert_eq!(buf.text(), "one two ");
        buf.move_line_start(false);
        buf.delete_word_forward();
        assert_eq!(buf.text(), " two ");
        buf.delete();
        assert_eq!(buf.text(), "two ");
        buf.select_all();
        buf.delete();
        assert_eq!(buf.text(), "");
    }

    #[test]
    fn dispatch_honors_rebound_shortcuts_and_ignores_unbound_ctrl_chords() {
        let mut bindings = ControlBindings::default();
        let mut buf = TextEditBuffer::new("hello world", 64, false);
        let mut clip = TextClipboard::in_memory();
        let mut mods = TextModifierState::default();

        let ctrl_key = Modifier::Ctrl.keys()[0];
        let select_all_key = key_for(&bindings, Action::TextSelectAll);
        let alt_select_key = key_for(&bindings, Action::SeekForward); // KeyL

        // Rebind TextSelectAll from Ctrl+A to Ctrl+L.
        bindings
            .set_slot(
                Action::TextSelectAll,
                0,
                Some(Chord {
                    modifiers: Modifiers::NONE.with(Modifier::Ctrl),
                    input: Input::Key(alt_select_key),
                    double_tap: false,
                }),
            )
            .unwrap();

        // Press Ctrl, then old A (unbound): must NOT select all AND must NOT insert 'a'.
        dispatch_text_key_event(
            &mut buf,
            &press_event(ctrl_key, Key::Control),
            &mut mods,
            None,
            &bindings,
            None,
            Some(&mut clip),
        );
        dispatch_text_key_event(
            &mut buf,
            &press_event(select_all_key, Key::Character("a".into())),
            &mut mods,
            None,
            &bindings,
            None,
            Some(&mut clip),
        );
        assert_eq!(buf.text(), "hello world");
        assert_eq!(buf.selected_text(), None);

        // Press rebound Ctrl+L: selects all without inserting 'l'.
        dispatch_text_key_event(
            &mut buf,
            &press_event(alt_select_key, Key::Character("l".into())),
            &mut mods,
            None,
            &bindings,
            None,
            Some(&mut clip),
        );
        assert_eq!(buf.text(), "hello world");
        assert_eq!(buf.selected_text(), Some("hello world"));

        // Release Ctrl, type 'X': replaces the entire selection.
        dispatch_text_key_event(
            &mut buf,
            &release_event(ctrl_key, Key::Control),
            &mut mods,
            None,
            &bindings,
            None,
            Some(&mut clip),
        );
        let outcome = dispatch_text_key_event(
            &mut buf,
            &press_event(
                key_for(&bindings, Action::TextCut),
                Key::Character("X".into()),
            ),
            &mut mods,
            None,
            &bindings,
            None,
            Some(&mut clip),
        );
        assert_eq!(outcome, TextKeyOutcome::Edited { text_changed: true });
        assert_eq!(buf.text(), "X");
    }

    #[test]
    fn failed_clipboard_write_preserves_text_on_cut_and_long_initial_values_stay_intact() {
        let mut buf = TextEditBuffer::default();
        buf.reset_preserving_initial("abcdef", 4, false);
        assert_eq!(buf.text(), "abcdef");
        // Insertions are still capped at max_chars.
        assert!(!buf.insert_char('g'));
        assert_eq!(buf.text(), "abcdef");
        // Deleting still trims one character from the preserved value.
        assert!(buf.backspace());
        assert_eq!(buf.text(), "abcde");

        buf.select_all();
        let mut failing = TextClipboard::failing();
        let outcome = buf.apply_action(Action::TextCut, Some(&mut failing));
        assert_eq!(
            outcome,
            TextActionOutcome {
                handled: true,
                text_changed: false
            }
        );
        assert_eq!(buf.text(), "abcde");
        assert_eq!(buf.selected_text(), Some("abcde"));
    }
}
