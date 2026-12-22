//! The server-driven control panel pill.
//!
//! The viewer does not know what any control means. A server sends a
//! [`ControlPanel`] — a tree of widgets, a list of stat lines, a summary —
//! and this module renders it, collects values, and hands a submission back
//! to the loader, which sends every value to the server on each request.
//!
//! Two pieces of state are deliberately the viewer's own and never travel to
//! the server: the cutaway slice depth, which is a property of how the scene
//! is drawn rather than of the data, and which groups are collapsed, which is
//! pure display.
//!
//! **Widget lifetime.** The pill's shell (header, stats, slice-depth row, the
//! pooled dropdown menu) is spawned once and lives forever. The widgets
//! inside it are despawned and respawned when — and only when — the panel's
//! `revision` changes, which a server bumps only for a genuine structural
//! change. Everything that happens during normal use (values, labels, stats,
//! errors, collapsing a group) leaves the entities alone, so the interactive
//! path never despawns anything a click could be in flight to.

use std::collections::{BTreeMap, HashSet, VecDeque};

use bevy::ecs::message::MessageCursor;
use bevy::ecs::system::SystemParam;
#[cfg(test)]
use bevy::input::keyboard::Key;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::ui::{RelativeCursorPosition, UiGlobalTransform, UiTransform, Val2};
use bevy::window::PrimaryWindow;

use spatial_api::{
    ControlPanel, ControlSection, ControlValue, ControlValues, ControlWidget, LocalActionKind,
    PanelLayoutHint, TextCommitMode, WidgetAccent,
};

use crate::choice_control::{
    combo_bounds, popup_rect, popup_width, trigger_min_width, ComboList, MenuCombobox,
    COMBO_VISIBLE_ROWS,
};
use crate::hud_chrome::{open_drawers, DockDrawers};
use crate::hud_frame::{
    hud_dock_rect, hud_gizmo_rect, hud_safe_frame, HudRightColumn, HUD_GAP, HUD_INSET,
    WHEEL_LINE_PIXELS,
};
use crate::hud_style::{
    set_slider_fraction, DotMatrix, EngravedLabel, HudFonts, HudKey, HudSegmented, HudTheme,
    HudToggle,
};
use crate::text_edit::{TextEditBuffer, TextKeyOutcome, TextShortcutInput};
use crate::{display_if, truncate_ui_label, ViewerUiButton, ViewerUiPanel, ViewerUiText};

mod view;

use crate::choice_control::{ComboRowLabel, ComboRowViewport, ComboSource};
pub(crate) use view::spawn_control_panel_pill;
use view::FitToOptions;
pub use view::{ControlPanelBody, PanelFill, PanelInk, SectionHeading};

/// Option rows the dropdown menu can show at once.
pub(crate) const CONTROL_DROPDOWN_VISIBLE_OPTIONS: usize = COMBO_VISIBLE_ROWS;
const CONTROL_TEXT_MAX_CHARS: usize = 512;
/// How long typing must pause before a [`TextCommitMode::BlurOrIdle`] field
/// commits what it holds. Shared with [`crate::text_entry::TEXT_IDLE_COMMIT_SECS`].
pub use crate::text_entry::TEXT_IDLE_COMMIT_SECS;
/// Slice depth granularity and cap, in coordinate cells (multiples of the
/// projection's coordinate spacing).
const CONTROL_SLICE_STEP_CELLS: f32 = 0.5;
const CONTROL_SLICE_MAX_CELLS: f32 = 24.0;
/// Stat lines the pill reserves room for, so the widgets below never move as
/// a server's numbers change.
pub(super) const CONTROL_STAT_LINES: usize = 6;
/// Marquee dwell time at each end of an overflowing dropdown option label.
const DROPDOWN_MARQUEE_PAUSE_SECS: f32 = 0.9;
/// Forward horizontal scroll speed for overflowing dropdown option labels (logical px/s).
const DROPDOWN_MARQUEE_SPEED_PX: f32 = 36.0;
/// Return scroll speed back to the start of an overflowing dropdown option label (logical px/s).
const DROPDOWN_MARQUEE_RETURN_PX: f32 = 72.0;
/// Width of the panel while collapsed to its header.
const PILL_COLLAPSED_WIDTH: f32 = 250.0;
/// Width of the open panel for a flat list of widgets.
const PILL_NARROW_WIDTH: f32 = 360.0;
/// Width of the open panel when it holds section bays or the server asks
/// for a wide layout: room for two trays side by side.
const PILL_WIDE_WIDTH: f32 = 760.0;

/// What a rebuilt widget's button does when pressed. Carries the control id
/// rather than an index, so a rebuild cannot leave a stale row pointing at a
/// different control.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlAction {
    /// A button widget: submit, with this control named as the activated one.
    Activate,
    /// A select widget: open or close its option dropdown.
    ToggleDropdown,
    ToggleBool,
    SliderDrag,
    FocusText,
    ToggleGroup,
    /// A client-side draft action executed without hitting the server.
    LocalAction,
    /// A segment of a two-option choice: pick the option at this index in
    /// the current panel, which may have renamed it since the key spawned.
    SelectOption(usize),
    /// The checkbox of a single-option choice: sets the option, or clears
    /// the choice when it may be left empty.
    ToggleChoice {
        clearable: bool,
    },
    /// Drop the unapplied edits of the submit scope named by the button's
    /// control id.
    DiscardScope,
}

/// A button belonging to a server-described widget.
#[derive(Component, Debug, Clone)]
pub struct ControlWidgetButton {
    pub control_id: String,
    pub action: ControlAction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlTextRole {
    /// The widget's name.
    Label,
    /// Its current value, as text.
    Value,
    /// A checkbox's mark.
    Mark,
    /// The server's secondary line.
    Detail,
    /// The label as an uppercase heading.
    Heading,
    /// A text field's fixed prefix.
    Prefix,
    /// A text field's placeholder, shown while it is empty.
    Placeholder,
    /// A slider's unit.
    Unit,
    /// A meter's value text.
    MeterValue,
    /// A meter's segment labels.
    MeterLegend,
    /// The label of a choice widget's option, by index.
    OptionLabel(usize),
    /// Every option label of a choice, one per line, in a hidden text whose
    /// width sizes the combobox.
    OptionMeasure,
    /// A local action's key caption: its icon glyph or label.
    ActionCaption,
    /// A section's badge; the id is the section's.
    SectionBadge,
    /// A section's rejection; the id is the section's.
    SectionError,
    /// How many edits a section's scope holds; the id is the section's.
    StagedCount,
    /// An info row's read-only value text.
    InfoValue,
}

#[derive(Component, Debug, Clone)]
pub struct ControlWidgetText {
    pub control_id: String,
    pub role: ControlTextRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlWidgetPanelRole {
    /// A group's children, hidden while the group is collapsed.
    GroupChildren,
    /// A slider's dot-matrix display.
    SliderFill,
    /// A widget's secondary line, hidden while empty.
    Detail,
    /// A segmented widget's track.
    SegmentedTrack,
    /// A meter's dot-matrix display.
    MeterDisplay,
    /// A section's badge, hidden while it has none; the id is the section's.
    SectionBadge,
    /// A section's rejection line; the id is the section's.
    SectionError,
    /// A section's staged-edits strip; the id is the section's.
    SectionStaged,
}

#[derive(Component, Debug, Clone)]
pub struct ControlWidgetPanel {
    pub control_id: String,
    pub role: ControlWidgetPanelRole,
}

/// Marks the node the server's widgets are spawned into.
#[derive(Component)]
pub struct ControlWidgetRoot;

/// What currently owns the keyboard and mouse wheel.
///
/// One enum rather than independent flags, because Escape, the wheel, and
/// WASD each have to respect every mode: with two booleans, typing into a
/// text field would still fly the camera.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum FocusOwner {
    #[default]
    None,
    Dropdown(String),
    TextField(String),
}

/// A submission waiting for the viewer's loader to turn into a request.
#[derive(Debug, Clone)]
pub struct PendingSubmit {
    pub values: ControlValues,
    /// Targeted plugin control patch (from `PatchLayoutControls`). When
    /// non-empty, the host merges only these keys into the active layout as a
    /// deferred submit instead of overwriting unrelated controls.
    pub patch: ControlValues,
    /// The control the user interacted with, which is what tells a server a
    /// button was pressed rather than a value merely changed.
    pub activated: Option<String>,
    /// Identifies this submission when its outcome is reported back through
    /// [`ControlPanelState::apply_submit_response`],
    /// [`ControlPanelState::acknowledge_submit`] or
    /// [`ControlPanelState::fail_submit`]. Later submits have larger numbers.
    /// A submit's values include every earlier one still unanswered, for
    /// servers that keep no state of their own.
    pub seq: u64,
}

/// A value sent to the server and not yet answered, kept so a transport error
/// or validation rejection can restore it as a draft. It belongs to the submit
/// that sent the edit, not to later ones that merely repeat the value.
#[derive(Debug, Clone)]
struct InFlightDraft {
    seq: u64,
    control_id: String,
    submitted: ControlValue,
    /// The server accepted it and the stream has yet to report it applied,
    /// so only that report settles it: a later rejection or cancellation
    /// leaves it alone.
    accepted: bool,
    /// Patched controls may not exist in the panel until the patch's layout
    /// projection finishes; keep them in flight until settled by `seq`.
    allow_unlisted: bool,
}

#[derive(Resource)]
pub struct ControlPanelState {
    panel: ControlPanel,
    /// Last server-reported control values (plus one-time `--control`
    /// overrides on the first panel). Submitted values never land here until
    /// a panel from the server carries them.
    committed: ControlValues,
    /// Unsubmitted edits grouped by effective `submit_action` scope (`None` is
    /// the legacy unscoped v1 bucket that travels with every submit).
    drafts: BTreeMap<Option<String>, ControlValues>,
    /// Values of unanswered submits in ascending `seq` order, kept until the
    /// server answers so rejections or network errors never lose input.
    in_flight_drafts: Vec<InFlightDraft>,
    /// Sequence number the next [`PendingSubmit`] gets.
    next_submit_seq: u64,
    /// Effective values (`committed`, then in-flight values, then active
    /// `drafts`), kept in sync for read-only lookups.
    values: ControlValues,
    /// Submits waiting for the loader, oldest first. One gesture can queue
    /// two, such as a click that blurs a text field and presses a button. A
    /// server may apply only the activated control's scope, so the second
    /// must not replace the first.
    pending_submits: VecDeque<PendingSubmit>,
    focus: FocusOwner,
    /// The open dropdown's filter and scroll.
    combo: ComboList,
    text_edit: TextEditBuffer,
    /// The value the focused text field's edits start from: what it last
    /// committed, or the control's value when that changed since.
    text_last_committed: String,
    /// Seconds since the last edit of a focused [`TextCommitMode::BlurOrIdle`]
    /// field that has text to commit.
    text_idle_elapsed: Option<f32>,
    /// Slider being dragged, submitted when the drag ends rather than on
    /// every cursor sample, so one drag is one request.
    dragging_slider: Option<String>,
    collapsed_groups: HashSet<String>,
    component_request: Option<String>,
    /// Control values from `--control` still waiting for their control. Each is
    /// applied over the first panel that has it, which may come after a panel
    /// the server shows while the plugin starts, so a scripted run starts
    /// where it asked to.
    pending_initial_values: ControlValues,
    /// Revision the spawned widget entities were built for; `None` until the
    /// first build. Drives the despawn/respawn in [`rebuild_control_widgets`].
    rendered_revision: Option<u64>,
    pub pill_expanded: bool,
    pub projected_points: usize,
    pub projected_total: usize,
    /// A failed request, as opposed to the server rejecting the values it was
    /// sent (which arrives as `panel.error`).
    pub last_error: Option<String>,
    slice_depth_cells: f32,
}

/// Whether the plugin owning `control_id` (`<alias>::<control>`) is in `panel`
/// with nothing but the status line the host adds while the plugin starts or
/// after it failed.
fn shows_only_plugin_status(panel: &ControlPanel, control_id: &str) -> bool {
    let Some((alias, _)) = control_id.split_once("::") else {
        return false;
    };
    let mut has_status = false;
    for (widget, _) in panel.walk() {
        match widget.id().split_once("::") {
            Some((owner, "__status")) if owner == alias => has_status = true,
            Some((owner, id)) if owner == alias && !id.starts_with("__stat_") => return false,
            _ => {}
        }
    }
    has_status
}

impl Default for ControlPanelState {
    fn default() -> Self {
        Self::new(ControlValues::new())
    }
}

impl ControlPanelState {
    pub fn new(initial_values: ControlValues) -> Self {
        Self {
            panel: ControlPanel::default(),
            committed: ControlValues::new(),
            drafts: BTreeMap::new(),
            in_flight_drafts: Vec::new(),
            next_submit_seq: 1,
            values: ControlValues::new(),
            pending_submits: VecDeque::new(),
            focus: FocusOwner::None,
            combo: ComboList::default(),
            text_edit: TextEditBuffer::new("", CONTROL_TEXT_MAX_CHARS, false),
            text_last_committed: String::new(),
            text_idle_elapsed: None,
            dragging_slider: None,
            collapsed_groups: HashSet::new(),
            component_request: None,
            pending_initial_values: initial_values,
            rendered_revision: None,
            pill_expanded: false,
            projected_points: 0,
            projected_total: 0,
            last_error: None,
            slice_depth_cells: 0.0,
        }
    }

    pub fn reset_session(&mut self) {
        *self = Self {
            pill_expanded: self.pill_expanded,
            slice_depth_cells: self.slice_depth_cells,
            // Never reuse a number, so a late answer to a submit from the
            // previous session cannot settle one from this session.
            next_submit_seq: self.next_submit_seq,
            ..Self::new(self.pending_initial_values.clone())
        };
    }

    pub fn panel(&self) -> &ControlPanel {
        &self.panel
    }

    pub fn values(&self) -> &ControlValues {
        &self.values
    }

    /// What the server holds or has been sent, and initial `--control` values
    /// whose control has not shown up yet, without unsubmitted drafts: the
    /// values a fresh load should start from.
    pub fn submitted_values(&self) -> ControlValues {
        self.baseline()
    }

    pub fn committed_values(&self) -> &ControlValues {
        &self.committed
    }

    /// Control ids `--control` named that the server turns out not to offer.
    /// Call this once the load has settled, with its panel applied: until then
    /// a control may still be on its way. Ids of a plugin that shows only its
    /// status, because it is still starting or failed, keep waiting.
    ///
    /// Each id is reported once, not per snapshot: a streaming load delivers
    /// many, and the same warning on each would bury the rest of the output.
    pub fn take_unknown_initial_controls(&mut self) -> Vec<String> {
        let panel = &self.panel;
        let unknown: Vec<String> = self
            .pending_initial_values
            .keys()
            .filter(|id| !shows_only_plugin_status(panel, id))
            .cloned()
            .collect();
        if !unknown.is_empty() {
            self.pending_initial_values
                .retain(|id, _| !unknown.contains(id));
            self.sync_effective_values();
        }
        unknown
    }

    /// Server values and still waiting initial `--control` values, overlaid
    /// with every unanswered submitted value: what the controls hold once the
    /// server accepts what it was sent.
    fn baseline(&self) -> ControlValues {
        let mut baseline = self.committed.clone();
        baseline.extend(self.pending_initial_values.clone());
        for entry in &self.in_flight_drafts {
            baseline.insert(entry.control_id.clone(), entry.submitted.clone());
        }
        baseline
    }

    fn baseline_value(&self, control_id: &str) -> Option<&ControlValue> {
        self.in_flight_drafts
            .iter()
            .rev()
            .find(|entry| entry.control_id == control_id)
            .map(|entry| &entry.submitted)
            .or_else(|| self.pending_initial_values.get(control_id))
            .or_else(|| self.committed.get(control_id))
    }

    fn sync_effective_values(&mut self) {
        let mut effective = self.baseline();
        for scope_drafts in self.drafts.values() {
            for (control_id, value) in scope_drafts {
                effective.insert(control_id.clone(), value.clone());
            }
        }
        self.values = effective;
        self.rebase_focused_text();
    }

    /// Moves the focused text field onto its control's value when that changed
    /// under it, so leaving the field or pressing Enter cannot send back text
    /// from before the change. Text typed since the last commit stays.
    fn rebase_focused_text(&mut self) {
        self.rebase_focused_text_with(true);
    }

    fn rebase_focused_text_exact(&mut self) {
        self.rebase_focused_text_with(false);
    }

    fn rebase_focused_text_with(&mut self, preserve_trimmed: bool) {
        let Some(control_id) = self.focused_text_id() else {
            return;
        };
        let value = self
            .values
            .get(control_id)
            .map(ControlValue::as_text)
            .unwrap_or_default();
        // A server that trims what it was sent must not take away the space
        // typed before the next word, unless a rejection explicitly cleared it.
        if preserve_trimmed && value.trim() == self.text_last_committed.trim() {
            return;
        }
        if !self.has_uncommitted_text() && self.text_edit.text() != value {
            self.text_edit
                .reset_preserving_initial(&value, CONTROL_TEXT_MAX_CHARS, false);
        }
        self.text_last_committed = value;
    }

    fn effective_scope(&self, control_id: &str) -> Option<String> {
        self.panel.submit_action_for(control_id).map(str::to_owned)
    }

    fn remove_draft_entry(&mut self, control_id: &str) -> Option<(Option<String>, ControlValue)> {
        let mut found = None;
        for (scope, entries) in &mut self.drafts {
            if let Some(value) = entries.remove(control_id) {
                found = Some((scope.clone(), value));
                break;
            }
        }
        self.drafts.retain(|_, entries| !entries.is_empty());
        found
    }

    fn set_draft_value(&mut self, control_id: &str, value: ControlValue) {
        let scope = self.effective_scope(control_id);
        self.remove_draft_entry(control_id);
        if self.baseline_value(control_id) != Some(&value) {
            self.drafts
                .entry(scope)
                .or_default()
                .insert(control_id.to_owned(), value);
        }
        self.sync_effective_values();
    }

    /// Adopts a panel the server pushed on its own, not as the answer to a
    /// submit.
    ///
    /// Server values update `committed`; drafts and unanswered submitted
    /// values stay intact unless their control was removed.
    pub fn apply_panel(&mut self, panel: ControlPanel, points: usize, total: usize) {
        self.committed = panel.values();
        for (control_id, value) in std::mem::take(&mut self.pending_initial_values) {
            if panel.find(&control_id).is_some() {
                self.committed.insert(control_id, value);
            } else {
                self.pending_initial_values.insert(control_id, value);
            }
        }

        // Reconcile existing drafts against the incoming panel's controls and scopes.
        let mut next_drafts: BTreeMap<Option<String>, ControlValues> = BTreeMap::new();
        for (_, entries) in std::mem::take(&mut self.drafts) {
            for (control_id, value) in entries {
                if panel.find(&control_id).is_some() {
                    let scope = panel.submit_action_for(&control_id).map(str::to_owned);
                    next_drafts
                        .entry(scope)
                        .or_default()
                        .insert(control_id, value);
                }
            }
        }
        self.drafts = next_drafts;
        self.in_flight_drafts
            .retain(|entry| entry.allow_unlisted || panel.find(&entry.control_id).is_some());

        // Every piece of state naming a control id is reconciled here, so
        // none can outlive the control it points at.
        if matches!(&self.focus, FocusOwner::Dropdown(id) | FocusOwner::TextField(id) if panel.find(id).is_none())
        {
            self.clear_focus();
        }
        if self
            .dragging_slider
            .as_ref()
            .is_some_and(|id| panel.find(id).is_none())
        {
            self.dragging_slider = None;
        }
        self.panel = panel;
        self.projected_points = points;
        self.projected_total = total;
        self.last_error = None;
        self.sync_effective_values();
    }

    /// Adopts the panel that answers submit `seq`; see [`Self::settle_submit`].
    pub fn apply_submit_response(
        &mut self,
        seq: u64,
        panel: ControlPanel,
        points: usize,
        total: usize,
    ) {
        self.apply_panel(panel, points, total);
        self.settle_submit(seq);
    }

    /// Settles submit `seq` against the panel that answered it, which must
    /// already be applied.
    ///
    /// A panel carrying an error (panel-level or on any section) rejects the
    /// submit: its values come back as drafts for correction, unless the
    /// server set `clear_drafts`. Otherwise the submit is accepted, and the
    /// panel already holds the values the server kept.
    pub fn settle_submit(&mut self, seq: u64) {
        if self.panel.rejection().is_some() && !self.panel.clear_drafts {
            self.restore_in_flight(seq);
        } else {
            self.drop_in_flight(seq);
        }
    }

    /// The server accepted submit `seq` (and so every earlier one) without
    /// sending the resulting panel. The submitted values become the server
    /// values until the next panel it pushes, so a later submit keeps sending
    /// them.
    pub fn acknowledge_submit(&mut self, seq: u64) {
        let accepted: ControlValues = self
            .in_flight_drafts
            .iter()
            .filter(|entry| entry.seq <= seq)
            .map(|entry| (entry.control_id.clone(), entry.submitted.clone()))
            .collect();
        self.committed.extend(accepted);
        self.drop_in_flight(seq);
    }

    /// A pushed panel, already applied, reflects every accepted submit up to
    /// `seq`: their values are now the server values it carries.
    pub fn settle_applied_submits(&mut self, seq: u64) {
        self.drop_in_flight(seq);
    }

    /// The server accepted submit `seq` (and so every earlier one), and a
    /// stream event will report it applied through
    /// [`Self::settle_applied_submits`]. Until then its values stay shown and
    /// sent.
    pub fn mark_submit_accepted(&mut self, seq: u64) {
        for entry in &mut self.in_flight_drafts {
            if entry.seq <= seq {
                entry.accepted = true;
            }
        }
    }

    /// The server rejected submit `seq` without sending the resulting panel:
    /// its values come back as drafts for correction unless `clear_drafts`,
    /// and `error` is shown.
    pub fn reject_submit(&mut self, seq: u64, error: impl Into<String>, clear_drafts: bool) {
        if clear_drafts {
            self.in_flight_drafts
                .retain(|entry| entry.seq > seq || entry.accepted);
            self.prune_settled_drafts();
            self.rebase_focused_text_exact();
        } else {
            self.restore_in_flight(seq);
        }
        self.last_error = Some(error.into());
    }

    /// Settles one deferred plugin rejection, including a submit the host had queued.
    pub fn reject_deferred_submit(&mut self, seq: u64, error: String, clear_drafts: bool) {
        let (rejected, pending): (Vec<_>, Vec<_>) = std::mem::take(&mut self.in_flight_drafts)
            .into_iter()
            .partition(|entry| entry.seq == seq);
        self.in_flight_drafts = pending;
        if clear_drafts {
            self.prune_settled_drafts();
            self.rebase_focused_text_exact();
        } else {
            self.restore_submitted_values(seq, rejected);
        }
        self.last_error = Some(error);
    }

    /// Submit `seq` never reached an answer: its values come back as drafts
    /// and `error` is shown.
    pub fn fail_submit(&mut self, seq: u64, error: impl Into<String>) {
        self.reject_submit(seq, error, false);
    }

    /// Submit `seq` was dropped before it was answered, by a stopped or
    /// replaced load or session: its values come back as drafts, without an
    /// error, so they never mask what the server holds.
    pub fn abandon_submit(&mut self, seq: u64) {
        self.restore_in_flight(seq);
    }

    fn drop_in_flight(&mut self, seq: u64) {
        self.in_flight_drafts.retain(|entry| entry.seq > seq);
        self.prune_settled_drafts();
    }

    /// After a submit settles, drops drafts that now equal what their control
    /// holds without them, which would mark a scope dirty with nothing to
    /// apply. The control being dragged or typed into keeps its draft: the
    /// gesture is still producing it.
    fn prune_settled_drafts(&mut self) {
        let baseline = self.baseline();
        let active = match &self.focus {
            FocusOwner::TextField(id) => Some(id.as_str()),
            _ => self.dragging_slider.as_deref(),
        };
        for scope_drafts in self.drafts.values_mut() {
            scope_drafts.retain(|control_id, value| {
                Some(control_id.as_str()) == active || baseline.get(control_id) != Some(value)
            });
        }
        self.drafts.retain(|_, entries| !entries.is_empty());
        self.sync_effective_values();
    }

    /// Shows an error that is not the outcome of a submit.
    pub fn set_request_error(&mut self, error: impl Into<String>) {
        self.last_error = Some(error.into());
    }

    /// Turns the values of submit `seq` and every earlier one back into
    /// drafts, in the scope their control has now. A value a later unanswered
    /// submit also carries stays in flight with that submit, and a draft the
    /// user made since wins over the restored value.
    /// Accepted values awaiting their stream report are left in flight.
    fn restore_in_flight(&mut self, seq: u64) {
        let (settled, pending): (Vec<_>, Vec<_>) = std::mem::take(&mut self.in_flight_drafts)
            .into_iter()
            .partition(|entry| entry.seq <= seq && !entry.accepted);
        self.in_flight_drafts = pending;
        self.restore_submitted_values(seq, settled);
    }

    fn restore_submitted_values(&mut self, seq: u64, settled: Vec<InFlightDraft>) {
        let mut restored = ControlValues::new();
        for entry in settled {
            restored.insert(entry.control_id, entry.submitted);
        }
        for (control_id, value) in restored {
            // A later submit carrying the control holds a newer value.
            let still_in_flight = self
                .in_flight_drafts
                .iter()
                .any(|entry| entry.seq > seq && entry.control_id == control_id);
            if still_in_flight
                || self.panel.find(&control_id).is_none()
                || self.committed.get(&control_id) == Some(&value)
            {
                continue;
            }
            let scope = self.effective_scope(&control_id);
            self.drafts
                .entry(scope)
                .or_default()
                .entry(control_id)
                .or_insert(value);
        }
        self.prune_settled_drafts();
    }

    /// The error to show: a failed request first, then a panel-level rejection,
    /// then the first section-level rejection.
    pub fn error(&self) -> Option<&str> {
        self.last_error
            .as_deref()
            .or_else(|| self.panel.rejection())
    }

    pub fn take_pending_submit(&mut self) -> Option<PendingSubmit> {
        self.pending_submits.pop_front()
    }

    /// Moves every queued submit to the end of `queue`, the loader's own line
    /// of submits it has yet to send. One that names the same control as the
    /// newest there replaces it.
    pub fn drain_pending_submits(&mut self, queue: &mut VecDeque<PendingSubmit>) {
        while let Some(submit) = self.take_pending_submit() {
            self.push_submit(queue, submit);
        }
    }

    /// Queues `submit`, replacing the newest one when it names the same
    /// control: its values include that one's.
    fn push_submit(&mut self, queue: &mut VecDeque<PendingSubmit>, mut submit: PendingSubmit) {
        let newer = submit.seq;
        match queue.back_mut().filter(|newest| {
            newest.activated == submit.activated
                && newest.patch.is_empty() == submit.patch.is_empty()
        }) {
            Some(newest) => {
                if !newest.patch.is_empty() {
                    let mut merged = std::mem::take(&mut newest.patch);
                    merged.extend(submit.patch);
                    submit.patch = merged;
                }
                let superseded = std::mem::replace(newest, submit).seq;
                self.retire_superseded_submit(superseded, newer);
            }
            None => queue.push_back(submit),
        }
    }

    /// Submit `superseded` was replaced by `newer` before it was sent, so it
    /// gets no outcome of its own. Values sent again since are dropped; the
    /// rest, which `newer` carries too, now wait for the outcome of `newer`.
    pub fn retire_superseded_submit(&mut self, superseded: u64, newer: u64) {
        let resent: HashSet<String> = self
            .in_flight_drafts
            .iter()
            .filter(|entry| entry.seq > superseded)
            .map(|entry| entry.control_id.clone())
            .collect();
        self.in_flight_drafts
            .retain(|entry| entry.seq != superseded || !resent.contains(&entry.control_id));
        for entry in &mut self.in_flight_drafts {
            if entry.seq == superseded {
                entry.seq = newer;
            }
        }
        self.in_flight_drafts.sort_by_key(|entry| entry.seq);
    }

    /// Queues a scoped submission.
    ///
    /// Every submit sends the server values overlaid with earlier unanswered
    /// submitted values and unscoped legacy drafts (`None`). On top of that:
    /// - a named action (`Some(action)`) adds `drafts[Some(action)]`, leaving
    ///   unrelated named scopes unsent and dirty;
    /// - an immediate value widget (`submits: true`, non-button) adds only
    ///   its own value, leaving all named scopes untouched;
    /// - a swap adds only the two values it exchanges, without the unscoped
    ///   drafts.
    ///
    /// Submitting ends typing. A field that commits on blur commits first, as
    /// its own submission when it submits.
    /// Rebuilds a queued submit's payload from the latest accepted/in-flight
    /// baseline plus the controls tracked for `submit.seq`, so an earlier
    /// rejection's dropped values never leak into a later stateless request.
    pub fn refresh_queued_submit(&self, submit: &mut PendingSubmit) {
        let mut payload = self.baseline();
        for entry in &self.in_flight_drafts {
            if entry.seq == submit.seq {
                payload.insert(entry.control_id.clone(), entry.submitted.clone());
            }
        }
        submit.values = payload;
    }

    pub fn submit(&mut self, activated: Option<String>) {
        if self.focused_commit_mode() != TextCommitMode::Enter {
            self.blur_text();
        }
        // Text still being typed belongs to the action that applies it: its
        // own scope's action, or any button for an unscoped field.
        let pressed_button = activated
            .as_deref()
            .is_some_and(|id| matches!(self.panel.find(id), Some(ControlWidget::Button { .. })));
        let mut applies = false;
        if let Some(control_id) = self.focused_text_id().map(str::to_owned) {
            let scope = self.effective_scope(&control_id);
            applies = match &scope {
                Some(action) => activated.as_ref() == Some(action),
                None => pressed_button,
            };
            if applies {
                let typed = ControlValue::Text(self.text_edit.text().to_owned());
                self.set_draft_value(&control_id, typed);
            }
        }
        self.queue_values(activated, &[]);
        if applies || !matches!(self.focus, FocusOwner::TextField(_)) {
            self.clear_focus();
        }
    }

    /// Queues a submission without touching focus or the text being typed.
    /// The edits of `also` travel with it, whatever their scope.
    fn queue_values(&mut self, activated: Option<String>, also: &[&str]) {
        let is_immediate_value_widget = activated.as_deref().is_some_and(|id| {
            self.panel.find(id).is_some_and(|widget| {
                !matches!(widget, ControlWidget::Button { .. }) && widget.submits()
            })
        });

        let is_swap = activated.as_deref().is_some_and(|id| {
            matches!(
                self.panel.find(id),
                Some(ControlWidget::LocalAction {
                    action: LocalActionKind::SwapValues { .. },
                    ..
                })
            )
        });

        let seq = self.next_submit_seq;
        self.next_submit_seq += 1;
        // Earlier unanswered values travel again for servers that keep no
        // state, but still wait for the outcome of their own submit: a server
        // may apply only the activated control's scope, so this one's outcome
        // says nothing about them.
        let mut payload = self.baseline();
        let mut sent: Vec<(String, ControlValue)> = Vec::new();

        // Unscoped legacy v1 drafts travel with every submit. A control that
        // submits its own edits holds a draft only once its submit failed, or
        // while it is being dragged: another control's outcome does not cover
        // it, so it stays a draft.
        if !is_swap {
            if let Some(unscoped) = self.drafts.remove(&None) {
                let (own, legacy): (ControlValues, ControlValues) =
                    unscoped.into_iter().partition(|(id, _)| {
                        activated.as_deref() != Some(id)
                            && (self.control_submits(id) || self.is_live_swap_target(id))
                    });
                sent.extend(legacy);
                if !own.is_empty() {
                    payload.extend(own.clone());
                    self.drafts.insert(None, own);
                }
            }
        }
        for control_id in also {
            if let Some((_, value)) = self.remove_draft_entry(control_id) {
                sent.push(((*control_id).to_owned(), value));
            }
        }

        if is_immediate_value_widget {
            if let Some(control_id) = activated.as_deref() {
                if let Some((_, value)) = self.remove_draft_entry(control_id) {
                    sent.push((control_id.to_owned(), value));
                } else if let Some(value) = self.values.get(control_id).cloned() {
                    payload.insert(control_id.to_owned(), value);
                }
            }
        } else if let Some(action) = activated.as_ref().filter(|_| !is_swap) {
            if let Some(scoped) = self.drafts.remove(&Some(action.clone())) {
                sent.extend(scoped);
            }
        }

        for (control_id, submitted) in sent {
            payload.insert(control_id.clone(), submitted.clone());
            self.in_flight_drafts.push(InFlightDraft {
                seq,
                control_id,
                submitted,
                accepted: false,
                allow_unlisted: false,
            });
        }
        let mut queue = std::mem::take(&mut self.pending_submits);
        self.push_submit(
            &mut queue,
            PendingSubmit {
                values: payload,
                patch: ControlValues::new(),
                activated,
                seq,
            },
        );
        self.pending_submits = queue;
        self.last_error = None;
        self.sync_effective_values();
    }

    /// Discards unsubmitted edits for one submit scope (`None` for unscoped
    /// legacy controls, `Some(action)` for a named section/group scope).
    pub fn discard_scope(&mut self, scope: Option<&str>) {
        self.drafts.remove(&scope.map(str::to_owned));
        // Text being typed into the scope is an edit too: the field goes
        // back to the value it holds without it.
        if let Some(control_id) = self.focused_text_id() {
            if self.effective_scope(control_id).as_deref() == scope {
                self.clear_focus();
            }
        }
        self.sync_effective_values();
    }

    /// Whether the given submit scope holds at least one unsubmitted draft.
    pub fn has_dirty_scope(&self, scope: Option<&str>) -> bool {
        self.drafts
            .get(&scope.map(str::to_owned))
            .is_some_and(|entries| !entries.is_empty())
    }

    /// Executes a client-side [`ControlWidget::LocalAction`].
    ///
    /// Swapping takes in text still being typed into either control. The
    /// result stays a draft for the scope's action, unless one of the controls
    /// submits its own edits: then both values go to the server together.
    pub fn apply_local_action(&mut self, control_id: &str) {
        let Some(ControlWidget::LocalAction { action, .. }) = self.panel.find(control_id) else {
            return;
        };
        match action.clone() {
            LocalActionKind::SwapValues { first, second } => {
                if self.effective_scope(&first) != self.effective_scope(&second) {
                    return;
                }
                let typed = self.take_typed_text(&[&first, &second]);
                if let Some((id, text)) = &typed {
                    self.set_draft_value(id, text.clone());
                }
                let (Some(first_val), Some(second_val)) = (
                    self.values.get(&first).cloned(),
                    self.values.get(&second).cloned(),
                ) else {
                    return;
                };
                if first_val != second_val {
                    self.set_draft_value(&first, second_val);
                    self.set_draft_value(&second, first_val);
                } else if typed.is_none() {
                    return;
                }
                if self.control_submits(&first) || self.control_submits(&second) {
                    // Naming the swap itself gives the server exactly these
                    // two values to apply together. Naming one control would
                    // leave the other out, and naming none applies them all.
                    self.queue_values(Some(control_id.to_owned()), &[&first, &second]);
                }
            }
            LocalActionKind::MissingComponent { component } => {
                self.component_request = Some(component);
            }
            LocalActionKind::Unknown => {}
        }
    }

    /// The component a pressed key asked to set up.
    pub fn take_component_request(&mut self) -> Option<String> {
        self.component_request.take()
    }

    /// The components the server reports missing for what the panel shows.
    pub fn missing_components(&self) -> Vec<&str> {
        self.panel
            .walk()
            .into_iter()
            .filter_map(|(widget, _)| match widget {
                ControlWidget::LocalAction {
                    action: LocalActionKind::MissingComponent { component },
                    ..
                } => Some(component.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Ends typing into one of `control_ids`, returning the text it has yet
    /// to commit.
    fn take_typed_text(&mut self, control_ids: &[&str]) -> Option<(String, ControlValue)> {
        let control_id = self
            .focused_text_id()
            .filter(|id| control_ids.contains(id))?
            .to_owned();
        let typed = self
            .has_uncommitted_text()
            .then(|| ControlValue::Text(self.text_edit.text().to_owned()));
        self.clear_focus();
        typed.map(|value| (control_id, value))
    }

    fn control_submits(&self, control_id: &str) -> bool {
        self.panel
            .find(control_id)
            .is_some_and(ControlWidget::submits)
    }

    fn is_live_swap_target(&self, control_id: &str) -> bool {
        self.panel.walk().iter().any(|(widget, _)| {
            matches!(
                widget,
                ControlWidget::LocalAction {
                    action: LocalActionKind::SwapValues { first, second },
                    ..
                } if (first == control_id || second == control_id)
                    && (self.control_submits(first) || self.control_submits(second))
            )
        })
    }

    /// Records a value, then submits if the widget declared that it submits.
    pub fn set_value(&mut self, control_id: &str, value: ControlValue) {
        if self.values.get(control_id) == Some(&value) {
            return;
        }
        self.set_draft_value(control_id, value);
        if self.control_submits(control_id) {
            self.submit(Some(control_id.to_owned()));
        }
    }

    /// Applies a plugin-emitted layout control patch when `layout_id` is active
    /// and queues a single submission for those values.
    pub fn patch_layout_controls(&mut self, layout_id: &str, values: &ControlValues) -> bool {
        if values.is_empty() {
            return false;
        }
        let active_layout = self
            .values
            .get("__layout")
            .map(ControlValue::as_text)
            .unwrap_or_default();
        if active_layout != layout_id {
            return false;
        }
        let seq = self.next_submit_seq;
        self.next_submit_seq += 1;
        let mut payload = self.baseline();
        for (control_id, value) in values {
            self.remove_draft_entry(control_id);
            if self.focused_text_id() == Some(control_id.as_str()) {
                self.clear_focus();
            }
            payload.insert(control_id.clone(), value.clone());
            self.in_flight_drafts.push(InFlightDraft {
                seq,
                control_id: control_id.clone(),
                submitted: value.clone(),
                accepted: false,
                allow_unlisted: true,
            });
        }
        let mut queue = std::mem::take(&mut self.pending_submits);
        self.push_submit(
            &mut queue,
            PendingSubmit {
                values: payload,
                patch: values.clone(),
                activated: None,
                seq,
            },
        );
        self.pending_submits = queue;
        self.last_error = None;
        self.sync_effective_values();
        true
    }

    pub fn value(&self, control_id: &str) -> Option<&ControlValue> {
        self.values.get(control_id)
    }

    /// The option represented by a hovered control button: an indexed segment
    /// of a two-option switch, the sole option of a checkbox choice, or the
    /// currently selected option of a closed dropdown trigger.
    pub(crate) fn hovered_button_option(
        &self,
        control_id: &str,
        action: &ControlAction,
    ) -> Option<&spatial_api::ControlOption> {
        let widget = self.panel.find(control_id)?;
        let options = match widget {
            ControlWidget::Select { options, .. } | ControlWidget::Segmented { options, .. } => {
                options
            }
            _ => return None,
        };
        match action {
            ControlAction::SelectOption(index) => options.get(*index),
            ControlAction::ToggleChoice { .. } => options.first(),
            ControlAction::ToggleDropdown => {
                let current = self
                    .values
                    .get(control_id)
                    .map(ControlValue::as_text)
                    .or_else(|| widget.value().map(|value| value.as_text()))
                    .unwrap_or_default();
                options.iter().find(|option| option.value == current)
            }
            _ => None,
        }
    }

    /// How many edits wait for the named submit scope's action: its drafts,
    /// plus text being typed into one of its fields. A slider being dragged
    /// is still producing its value, so it counts once released.
    pub fn staged_count(&self, scope: &str) -> usize {
        let drafts = self.drafts.get(&Some(scope.to_owned()));
        let dragging = self.dragging_slider.as_deref();
        let settled = drafts.map_or(0, |entries| {
            entries
                .keys()
                .filter(|id| Some(id.as_str()) != dragging)
                .count()
        });
        let typing = self.focused_text_id().is_some_and(|id| {
            self.effective_scope(id).as_deref() == Some(scope)
                && !drafts.is_some_and(|entries| entries.contains_key(id))
                && self.values.get(id).map(ControlValue::as_text).as_deref()
                    != Some(self.text_edit.text())
        });
        settled + usize::from(typing)
    }

    /// Whether this control has an edit that has not been sent yet.
    pub fn is_edited(&self, control_id: &str) -> bool {
        self.drafts
            .values()
            .any(|entries| entries.contains_key(control_id))
    }

    pub fn focus(&self) -> &FocusOwner {
        &self.focus
    }

    /// Whether the keyboard and wheel belong to the panel, so camera controls
    /// stand down.
    pub fn input_focused(&self) -> bool {
        self.focus != FocusOwner::None
    }

    /// Releases the keyboard, discarding typed text that was not committed.
    /// See [`Self::blur_text`] for leaving a field without cancelling it.
    pub fn clear_focus(&mut self) {
        self.focus = FocusOwner::None;
        self.combo.reset();
        self.text_edit.clear();
        self.text_last_committed.clear();
        self.text_idle_elapsed = None;
    }

    /// Releases the keyboard because attention moved elsewhere: a focused
    /// text field commits what was typed if its [`TextCommitMode`] does so on
    /// focus loss, and discards it otherwise.
    pub fn blur_text(&mut self) {
        if self.focused_commit_mode() != TextCommitMode::Enter && self.has_uncommitted_text() {
            self.commit_text();
        } else {
            self.clear_focus();
        }
    }

    /// How the focused text field commits; [`TextCommitMode::Enter`] when no
    /// text field is focused or the server named a mode this viewer lacks.
    fn focused_commit_mode(&self) -> TextCommitMode {
        match self.focused_text_id().and_then(|id| self.panel.find(id)) {
            Some(ControlWidget::Text { commit_mode, .. })
                if *commit_mode != TextCommitMode::Unknown =>
            {
                *commit_mode
            }
            _ => TextCommitMode::Enter,
        }
    }

    fn has_uncommitted_text(&self) -> bool {
        self.focused_text_id().is_some() && self.text_edit.text() != self.text_last_committed
    }

    /// The focused text field's [`TextEditBuffer`], if `control_id` is focused.
    pub fn focused_text_buffer(&self, control_id: &str) -> Option<&TextEditBuffer> {
        (self.focused_text_id() == Some(control_id)).then_some(&self.text_edit)
    }

    /// Mutable access to the focused text field's [`TextEditBuffer`], if
    /// `control_id` is focused.
    pub fn focused_text_buffer_mut(&mut self, control_id: &str) -> Option<&mut TextEditBuffer> {
        (self.focused_text_id() == Some(control_id)).then_some(&mut self.text_edit)
    }

    /// The open dropdown's filter and scroll.
    pub(crate) fn combo_list(&self) -> &ComboList {
        &self.combo
    }

    /// Mutable access to the open dropdown's filter and scroll.
    pub(crate) fn combo_list_mut(&mut self) -> &mut ComboList {
        &mut self.combo
    }

    pub fn dropdown_active(&self) -> bool {
        matches!(self.focus, FocusOwner::Dropdown(_))
    }

    fn open_dropdown_id(&self) -> Option<&str> {
        match &self.focus {
            FocusOwner::Dropdown(control_id) => Some(control_id),
            _ => None,
        }
    }

    fn focused_text_id(&self) -> Option<&str> {
        match &self.focus {
            FocusOwner::TextField(control_id) => Some(control_id),
            _ => None,
        }
    }

    pub(crate) fn toggle_pill(&mut self) {
        self.pill_expanded = !self.pill_expanded;
        if !self.pill_expanded {
            self.blur_text();
        }
    }

    pub(crate) fn toggle_dropdown(&mut self, control_id: &str) {
        if self.open_dropdown_id() == Some(control_id) {
            self.clear_focus();
            return;
        }
        self.blur_text();
        self.focus = FocusOwner::Dropdown(control_id.to_owned());
        self.center_dropdown_on_selection();
    }

    /// Moves typing to this text field. Clicking a field that already has the
    /// keyboard keeps focus so pointer clicks reposition the caret and
    /// double-clicks select words.
    pub(crate) fn focus_text(&mut self, control_id: &str) {
        if self.focused_text_id() == Some(control_id) {
            return;
        }
        self.blur_text();
        let current = self
            .values
            .get(control_id)
            .map(ControlValue::as_text)
            .unwrap_or_default();
        self.text_edit
            .reset_preserving_initial(&current, CONTROL_TEXT_MAX_CHARS, false);
        self.text_last_committed = self.text_edit.text().to_owned();
        self.focus = FocusOwner::TextField(control_id.to_owned());
    }

    /// The action a commit of this text field applies: its scope's, when it
    /// carries `submit_on_enter` and does not submit on its own.
    fn text_commit_action(&self, control_id: &str) -> Option<String> {
        match self.panel.find(control_id) {
            Some(ControlWidget::Text {
                submits: false,
                submit_on_enter: true,
                ..
            }) => self.effective_scope(control_id),
            _ => None,
        }
    }

    /// Commits the focused text field's buffer and releases the keyboard,
    /// submitting if it submits or carries `submit_on_enter` within a
    /// `submit_action` scope.
    pub(crate) fn commit_text(&mut self) {
        let Some(control_id) = self.focused_text_id().map(str::to_owned) else {
            return;
        };
        let action = self.text_commit_action(&control_id);
        let value = ControlValue::Text(self.text_edit.text().to_owned());
        self.clear_focus();
        self.set_value(&control_id, value);
        if action.is_some() {
            self.submit(action);
        }
    }

    /// Commits what was typed so far while the field keeps the keyboard, so
    /// typing goes on uninterrupted. Does nothing when nothing changed since
    /// the last commit.
    fn commit_text_keep_focus(&mut self) {
        self.text_idle_elapsed = None;
        if !self.has_uncommitted_text() {
            return;
        }
        let Some(control_id) = self.focused_text_id().map(str::to_owned) else {
            return;
        };
        self.text_last_committed = self.text_edit.text().to_owned();
        let value = ControlValue::Text(self.text_edit.text().to_owned());
        if self.values.get(&control_id) == Some(&value) {
            return;
        }
        self.set_draft_value(&control_id, value);
        if self.control_submits(&control_id) {
            self.queue_values(Some(control_id), &[]);
        } else if let Some(action) = self.text_commit_action(&control_id) {
            self.queue_values(Some(action), &[]);
        }
    }

    /// Follows an edit of the focused text field as its mode asks.
    fn text_edited(&mut self) {
        match self.focused_commit_mode() {
            TextCommitMode::Keypress => self.commit_text_keep_focus(),
            TextCommitMode::BlurOrIdle => {
                self.text_idle_elapsed = self.has_uncommitted_text().then_some(0.0);
            }
            _ => {}
        }
    }

    /// Counts `dt_secs` towards the typing pause that commits a
    /// [`TextCommitMode::BlurOrIdle`] field.
    pub(crate) fn tick_text_idle(&mut self, dt_secs: f32) {
        let Some(elapsed) = self.text_idle_elapsed else {
            return;
        };
        if self.focused_commit_mode() != TextCommitMode::BlurOrIdle {
            self.text_idle_elapsed = None;
        } else if elapsed + dt_secs >= TEXT_IDLE_COMMIT_SECS {
            self.commit_text_keep_focus();
        } else {
            self.text_idle_elapsed = Some(elapsed + dt_secs);
        }
    }

    /// Whether pressing this button deals with the text being typed itself,
    /// so it must not be blurred beforehand: an action may apply it, a swap
    /// takes it along, and discarding its scope must not commit it first.
    fn press_handles_typed_text(&self, button: &ControlWidgetButton) -> bool {
        let Some(focused) = self.focused_text_id() else {
            return false;
        };
        match &button.action {
            ControlAction::FocusText => button.control_id == focused,
            ControlAction::Activate => true,
            ControlAction::DiscardScope => {
                self.effective_scope(focused).as_deref() == Some(button.control_id.as_str())
            }
            ControlAction::LocalAction => matches!(
                self.panel.find(&button.control_id),
                Some(ControlWidget::LocalAction {
                    action: LocalActionKind::SwapValues { first, second },
                    ..
                }) if first == focused || second == focused
            ),
            _ => false,
        }
    }

    pub(crate) fn toggle_group(&mut self, group_id: &str) {
        if !self.collapsed_groups.remove(group_id) {
            self.collapsed_groups.insert(group_id.to_owned());
        }
    }

    pub fn group_collapsed(&self, group_id: &str) -> bool {
        self.collapsed_groups.contains(group_id)
    }

    /// Whether every enclosing group of this widget is expanded.
    pub fn widget_visible(&self, control_id: &str) -> bool {
        self.ancestors(control_id)
            .iter()
            .all(|group_id| !self.group_collapsed(group_id))
    }

    fn ancestors(&self, control_id: &str) -> Vec<String> {
        let mut path = Vec::new();
        find_ancestors(&self.panel.widgets, control_id, &mut path);
        path
    }

    pub fn slice_depth_cells(&self) -> f32 {
        self.slice_depth_cells
    }

    fn set_slice_depth_from_slider(&mut self, normalized_x: f32) {
        let cells = normalized_x.clamp(0.0, 1.0) * CONTROL_SLICE_MAX_CELLS;
        self.slice_depth_cells =
            (cells / CONTROL_SLICE_STEP_CELLS).round() * CONTROL_SLICE_STEP_CELLS;
    }

    /// Inverse of [`Self::set_slice_depth_from_slider`], for the fill bar.
    fn slice_depth_percent(&self) -> f32 {
        self.slice_depth_cells / CONTROL_SLICE_MAX_CELLS * 100.0
    }

    pub(crate) fn drag_slider(&mut self, control_id: &str, normalized_x: f32) {
        let Some(ControlWidget::Slider {
            minimum,
            maximum,
            step,
            ..
        }) = self.panel.find(control_id)
        else {
            return;
        };
        let (minimum, maximum, step) = (*minimum, *maximum, *step);
        let span = maximum - minimum;
        if span <= 0.0 {
            return;
        }
        let raw = minimum + span * f64::from(normalized_x.clamp(0.0, 1.0));
        let snapped = if step > 0.0 {
            minimum + ((raw - minimum) / step).round() * step
        } else {
            raw
        };
        let value = ControlValue::Number(snapped.clamp(minimum, maximum));
        // A drag is one gesture: the value tracks the cursor locally and the
        // submission waits for release, so dragging is not one request per
        // frame.
        if self.values.get(control_id) != Some(&value) {
            self.set_draft_value(control_id, value);
        }
        self.dragging_slider = Some(control_id.to_owned());
    }

    /// Ends a slider drag, submitting the value it landed on.
    pub(crate) fn release_slider(&mut self) {
        let Some(control_id) = self.dragging_slider.take() else {
            return;
        };
        if self
            .panel
            .find(&control_id)
            .is_some_and(ControlWidget::submits)
        {
            self.submit(Some(control_id));
        }
    }

    /// Where a slider's fill bar ends, as a percentage of its track.
    pub fn slider_percent(&self, control_id: &str) -> f32 {
        let Some(ControlWidget::Slider {
            minimum, maximum, ..
        }) = self.panel.find(control_id)
        else {
            return 0.0;
        };
        let span = maximum - minimum;
        if span <= 0.0 {
            return 0.0;
        }
        let value = self
            .values
            .get(control_id)
            .and_then(ControlValue::as_number)
            .unwrap_or(*minimum);
        (((value - minimum) / span) as f32).clamp(0.0, 1.0) * 100.0
    }

    #[cfg(test)]
    pub(crate) fn push_filter_char(&mut self, character: char) {
        match &self.focus {
            FocusOwner::Dropdown(_) => self.combo.push_char(character),
            FocusOwner::TextField(_) => {
                if self.text_edit.insert_char(character) {
                    self.text_edited();
                }
            }
            FocusOwner::None => {}
        }
    }

    #[cfg(test)]
    pub(crate) fn pop_filter_char(&mut self) {
        match &self.focus {
            FocusOwner::Dropdown(_) => self.combo.pop_char(),
            FocusOwner::TextField(_) => {
                if self.text_edit.backspace() {
                    self.text_edited();
                }
            }
            FocusOwner::None => {}
        }
    }

    /// Applies a key press directly (used by unit tests); runtime keyboard
    /// input flows through [`handle_control_keyboard`] and [`ControlBindings`].
    #[cfg(test)]
    fn press_key(&mut self, key: &Key) {
        match key {
            Key::Character(characters) => {
                for character in characters.chars() {
                    if !character.is_control() {
                        self.push_filter_char(character);
                    }
                }
            }
            Key::Space => self.push_filter_char(' '),
            Key::Backspace => self.pop_filter_char(),
            Key::Enter => self.commit_text(),
            Key::Tab if self.focused_text_id().is_some() => self.blur_text(),
            _ => {}
        }
    }

    pub(crate) fn scroll_dropdown(&mut self, rows: i32) {
        let mut combo = std::mem::take(&mut self.combo);
        combo.scroll(rows, self.open_options());
        self.combo = combo;
    }

    /// Every option of the open select or segmented dropdown.
    /// Whether the open dropdown needs its heading and filter lines.
    pub(crate) fn dropdown_shows_head(&self) -> bool {
        self.combo.shows_head(self.open_options())
    }

    fn open_options(&self) -> &[spatial_api::ControlOption] {
        match self.open_dropdown_id().and_then(|id| self.panel.find(id)) {
            Some(
                ControlWidget::Select { options, .. } | ControlWidget::Segmented { options, .. },
            ) => options,
            _ => &[],
        }
    }

    /// Options of the open select or segmented dropdown, narrowed by the live filter.
    #[cfg(test)]
    fn filtered_options(&self) -> Vec<&spatial_api::ControlOption> {
        self.combo.filtered(self.open_options())
    }

    pub(crate) fn dropdown_option(&self, row_index: usize) -> Option<&spatial_api::ControlOption> {
        self.combo.row(self.open_options(), row_index)
    }

    pub(crate) fn select_dropdown_option(&mut self, row_index: usize) {
        let Some(control_id) = self.open_dropdown_id().map(str::to_owned) else {
            return;
        };
        let Some(value) = self
            .dropdown_option(row_index)
            .map(|option| option.value.clone())
        else {
            return;
        };
        self.clear_focus();
        self.set_value(&control_id, ControlValue::Text(value));
    }

    fn center_dropdown_on_selection(&mut self) {
        let selected = self
            .open_dropdown_id()
            .and_then(|id| self.values.get(id))
            .map(ControlValue::as_text);
        let mut combo = std::mem::take(&mut self.combo);
        combo.center_on(self.open_options(), selected.as_deref());
        self.combo = combo;
    }

    /// Text shown on a widget's value button.
    fn display_value(&self, control_id: &str) -> String {
        if self.focused_text_id() == Some(control_id) {
            return self.text_edit.text().to_owned();
        }
        let Some(value) = self.values.get(control_id) else {
            return String::new();
        };
        match self.panel.find(control_id) {
            // A choice shows the option's label, not the raw value a server
            // keys it by.
            Some(
                ControlWidget::Select { options, .. } | ControlWidget::Segmented { options, .. },
            ) => {
                let text = value.as_text();
                options
                    .iter()
                    .find(|option| option.value == text)
                    .map(|option| option.label.clone())
                    .unwrap_or(text)
            }
            _ => value.as_text(),
        }
    }
}

fn find_ancestors(widgets: &[ControlWidget], control_id: &str, path: &mut Vec<String>) -> bool {
    for widget in widgets {
        if widget.id() == control_id {
            return true;
        }
        match widget {
            ControlWidget::Sections { sections, .. } => {
                for section in sections {
                    if find_ancestors(&section.children, control_id, path) {
                        return true;
                    }
                }
            }
            ControlWidget::Group {
                id,
                header_widget,
                children,
                ..
            } => {
                if let Some(header) = header_widget.as_deref() {
                    if find_ancestors(std::slice::from_ref(header), control_id, path) {
                        return true;
                    }
                }
                path.push(id.clone());
                if find_ancestors(children, control_id, path) {
                    return true;
                }
                path.pop();
            }
            ControlWidget::Row { children, .. } | ControlWidget::Grid { children, .. }
                if find_ancestors(children, control_id, path) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Fixed-height stat block, so the widgets below never move as a server's
/// numbers change. Ends with a reserved error line.
pub(crate) fn control_stats_text(state: &ControlPanelState) -> String {
    let mut lines: Vec<String> = state
        .panel
        .stats
        .iter()
        .take(CONTROL_STAT_LINES)
        .map(|stat| {
            format!(
                "{:<14}{:>14}",
                truncate_ui_label(&stat.label, 14),
                truncate_ui_label(&stat.value, 14)
            )
        })
        .collect();
    while lines.len() < CONTROL_STAT_LINES {
        lines.push(" ".to_owned());
    }
    lines.push(if state.slice_depth_cells > 0.0 {
        format!("slice: hide nearest {:.1} cells", state.slice_depth_cells)
    } else {
        "slice: off".to_owned()
    });
    lines.push(
        state
            .error()
            .map(|error| format!("error: {}", truncate_ui_label(error, 28)))
            .unwrap_or_else(|| " ".to_owned()),
    );
    lines.join("\n")
}

pub(crate) fn control_summary_text(state: &ControlPanelState) -> String {
    if !state.panel.title.is_empty() {
        return truncate_ui_label(&state.panel.title, 30);
    }
    if !state.panel.summary.is_empty() {
        return truncate_ui_label(&state.panel.summary, 30);
    }
    format!("{:>6} pts", crate::compact_usize(state.projected_points))
}

pub(crate) fn control_slice_depth_text(state: &ControlPanelState) -> String {
    if state.slice_depth_cells > 0.0 {
        let cells = state.slice_depth_cells;
        let unit = if cells == 1.0 { "cell" } else { "cells" };
        format!("Nearest {cells} {unit} hidden")
    } else {
        "Off".to_owned()
    }
}

/// Heading line: choice label and visible range. The live filter renders in
/// its own clipped viewport row beneath this heading.
pub(crate) fn control_dropdown_title(state: &ControlPanelState) -> String {
    let Some(control_id) = state.open_dropdown_id() else {
        return "Select value".to_owned();
    };
    let label = state
        .panel
        .find(control_id)
        .map(|widget| widget.label().to_owned())
        .unwrap_or_else(|| control_id.to_owned());
    state.combo.heading(&label, state.open_options())
}

pub(crate) fn control_dropdown_option_label(state: &ControlPanelState, row_index: usize) -> String {
    let Some(option) = state.dropdown_option(row_index) else {
        return String::new();
    };
    option.label.clone()
}

/// Horizontal marquee offset (logical pixels to shift left) for an overflowing
/// single-line dropdown option label at `elapsed` seconds since the menu opened.
pub(crate) fn marquee_offset(elapsed: f32, overflow: f32) -> f32 {
    if overflow <= 1.0 || elapsed <= 0.0 {
        return 0.0;
    }
    let forward = overflow / DROPDOWN_MARQUEE_SPEED_PX;
    let backward = overflow / DROPDOWN_MARQUEE_RETURN_PX;
    let cycle = DROPDOWN_MARQUEE_PAUSE_SECS + forward + DROPDOWN_MARQUEE_PAUSE_SECS + backward;
    let t = elapsed.rem_euclid(cycle);
    if t < DROPDOWN_MARQUEE_PAUSE_SECS {
        0.0
    } else if t < DROPDOWN_MARQUEE_PAUSE_SECS + forward {
        ((t - DROPDOWN_MARQUEE_PAUSE_SECS) / forward) * overflow
    } else if t < DROPDOWN_MARQUEE_PAUSE_SECS * 2.0 + forward {
        overflow
    } else {
        let back_t = (t - (DROPDOWN_MARQUEE_PAUSE_SECS * 2.0 + forward)) / backward;
        overflow * (1.0 - back_t).clamp(0.0, 1.0)
    }
}

#[derive(Default)]
pub(crate) struct DropdownMarqueeClock {
    open_id: Option<String>,
    filter: String,
    start: usize,
    elapsed: f32,
}

/// Scrolls overflowing option labels inside an open control-panel dropdown.
pub(crate) fn animate_dropdown_option_marquee(
    state: Option<Res<ControlPanelState>>,
    time: Option<Res<Time>>,
    mut clock: Local<DropdownMarqueeClock>,
    viewports: Query<(&ComboRowViewport, &ComputedNode)>,
    mut texts: Query<(&ComboRowLabel, &ComputedNode, &mut UiTransform)>,
) {
    let active = state
        .as_deref()
        .filter(|state| state.pill_expanded && state.dropdown_active());
    let Some(state) = active else {
        clock.open_id = None;
        clock.filter.clear();
        clock.start = 0;
        clock.elapsed = 0.0;
        for (_, _, mut transform) in &mut texts {
            if transform.translation != Val2::ZERO {
                transform.translation = Val2::ZERO;
            }
        }
        return;
    };
    let open_id = state.open_dropdown_id().map(str::to_owned);
    if clock.open_id != open_id
        || clock.filter != state.combo.filter()
        || clock.start != state.combo.start()
    {
        clock.open_id = open_id;
        state.combo.filter().clone_into(&mut clock.filter);
        clock.start = state.combo.start();
        clock.elapsed = 0.0;
    } else if let Some(time) = time.as_deref() {
        clock.elapsed += time.delta_secs();
    }

    let mut viewport_widths = [0.0f32; CONTROL_DROPDOWN_VISIBLE_OPTIONS];
    for (viewport, computed) in &viewports {
        let row = viewport.0;
        if row.source == ComboSource::Control && row.row < viewport_widths.len() {
            viewport_widths[row.row] = computed.size().x * computed.inverse_scale_factor();
        }
    }
    for (text, computed, mut transform) in &mut texts {
        if text.0.source != ComboSource::Control {
            continue;
        }
        let Some(&view_width) = viewport_widths.get(text.0.row) else {
            continue;
        };
        let text_width = computed.size().x * computed.inverse_scale_factor();
        let overflow = if view_width > 0.0 {
            (text_width - view_width).max(0.0)
        } else {
            0.0
        };
        let offset = marquee_offset(clock.elapsed, overflow);
        let translation = if offset > 0.0 {
            Val2::px(-offset, 0.0)
        } else {
            Val2::ZERO
        };
        if transform.translation != translation {
            transform.translation = translation;
        }
    }
}

/// Label on a widget's own row: the server's label, marked when the control
/// holds an edit that has not been submitted.
pub(crate) fn control_widget_label(state: &ControlPanelState, control_id: &str) -> String {
    let Some(widget) = state.panel.find(control_id) else {
        return String::new();
    };
    format!(
        "{}{}",
        truncate_ui_label(widget.label(), 22),
        if state.is_edited(control_id) {
            " *"
        } else {
            ""
        }
    )
}

/// Longest value a widget's key shows before it is cut short; a combobox
/// key also sizes itself to its widest option, so this is a backstop.
const CONTROL_VALUE_MAX_CHARS: usize = 48;

pub(crate) fn control_widget_value(state: &ControlPanelState, control_id: &str) -> String {
    let value = state.display_value(control_id);
    if matches!(
        state.panel.find(control_id),
        Some(ControlWidget::Text { .. })
    ) {
        value
    } else {
        truncate_ui_label(&value, CONTROL_VALUE_MAX_CHARS)
    }
}

pub(crate) fn control_widget_detail(state: &ControlPanelState, control_id: &str) -> String {
    state
        .panel
        .find(control_id)
        .and_then(ControlWidget::detail)
        .map(|detail| truncate_ui_label(detail, 34))
        .unwrap_or_default()
}

/// A group header shows its collapse state; other marks are checkbox ticks.
pub(crate) fn control_widget_mark(state: &ControlPanelState, control_id: &str) -> String {
    match state.panel.find(control_id) {
        Some(ControlWidget::Group { .. }) => {
            if state.group_collapsed(control_id) {
                "+".to_owned()
            } else {
                "-".to_owned()
            }
        }
        Some(ControlWidget::Toggle { .. }) => {
            if state
                .values
                .get(control_id)
                .is_some_and(ControlValue::as_bool)
            {
                "X".to_owned()
            } else {
                String::new()
            }
        }
        _ => String::new(),
    }
}

/// A section anywhere in the panel's widget tree, by id.
fn find_section<'a>(widgets: &'a [ControlWidget], section_id: &str) -> Option<&'a ControlSection> {
    widgets.iter().find_map(|widget| match widget {
        ControlWidget::Sections { sections, .. } => sections.iter().find_map(|section| {
            if section.id == section_id {
                Some(section)
            } else {
                find_section(&section.children, section_id)
            }
        }),
        ControlWidget::Group { children, .. }
        | ControlWidget::Row { children, .. }
        | ControlWidget::Grid { children, .. } => find_section(children, section_id),
        _ => None,
    })
}

/// The text a widget's text node shows in `role`. Section roles take a
/// section id.
pub(crate) fn control_widget_text(
    state: &ControlPanelState,
    control_id: &str,
    role: ControlTextRole,
) -> String {
    let widget = || state.panel.find(control_id);
    let section = || find_section(&state.panel.widgets, control_id);
    match role {
        ControlTextRole::Label => control_widget_label(state, control_id),
        ControlTextRole::Value => control_widget_value(state, control_id),
        ControlTextRole::Mark => control_widget_mark(state, control_id),
        ControlTextRole::Detail => control_widget_detail(state, control_id),
        ControlTextRole::Heading => control_widget_label(state, control_id).to_uppercase(),
        ControlTextRole::Prefix => match widget() {
            Some(ControlWidget::Text {
                prefix: Some(prefix),
                ..
            }) => prefix.clone(),
            _ => String::new(),
        },
        ControlTextRole::Placeholder => match widget() {
            Some(ControlWidget::Text {
                placeholder: Some(placeholder),
                ..
            }) if state.focused_text_id() != Some(control_id)
                && state.display_value(control_id).is_empty() =>
            {
                truncate_ui_label(placeholder, CONTROL_VALUE_MAX_CHARS)
            }
            _ => String::new(),
        },
        ControlTextRole::Unit => match widget() {
            Some(ControlWidget::Slider {
                unit: Some(unit), ..
            }) => unit.clone(),
            _ => String::new(),
        },
        ControlTextRole::MeterValue => match widget() {
            Some(ControlWidget::Meter {
                value_text: Some(value),
                ..
            }) => value.clone(),
            _ => String::new(),
        },
        ControlTextRole::MeterLegend => match widget() {
            Some(ControlWidget::Meter { segments, .. }) => segments
                .iter()
                .map(|segment| segment.label.as_str())
                .collect::<Vec<_>>()
                .join("   "),
            _ => String::new(),
        },
        ControlTextRole::OptionLabel(index) => match widget() {
            Some(
                ControlWidget::Select { options, .. } | ControlWidget::Segmented { options, .. },
            ) => options
                .get(index)
                .map(|option| truncate_ui_label(&option.label, 24))
                .unwrap_or_default(),
            _ => String::new(),
        },
        ControlTextRole::OptionMeasure => match widget() {
            Some(
                ControlWidget::Select { options, .. } | ControlWidget::Segmented { options, .. },
            ) => crate::choice_control::measure_text(options),
            _ => String::new(),
        },
        ControlTextRole::ActionCaption => match widget() {
            Some(ControlWidget::LocalAction { icon, label, .. }) => {
                view::action_caption(icon.as_deref(), label)
            }
            _ => control_widget_label(state, control_id),
        },
        ControlTextRole::SectionBadge => section()
            .and_then(|section| section.badge.clone())
            .unwrap_or_default(),
        ControlTextRole::SectionError => section()
            .and_then(|section| section.error.as_deref())
            .map(|error| truncate_ui_label(error, 60))
            .unwrap_or_default(),
        ControlTextRole::StagedCount => section()
            .and_then(|section| section.submit_action.as_deref())
            .map(|scope| format!("{} staged", state.staged_count(scope)).to_uppercase())
            .unwrap_or_default(),
        ControlTextRole::InfoValue => match widget() {
            Some(ControlWidget::Info { value, .. }) => truncate_ui_label(value, 64),
            _ => String::new(),
        },
    }
}

// ---------------------------------------------------------------------------
// Systems
// ---------------------------------------------------------------------------

/// The pill's own buttons (header, slice depth, dropdown rows), which keep
/// the statically-typed `ViewerUiButton` of the shell.
type ShellButtonQuery<'w, 's> = Query<
    'w,
    's,
    (&'static Interaction, &'static ViewerUiButton),
    (Changed<Interaction>, With<Button>),
>;
/// Buttons belonging to server-described widgets, which carry a control id
/// rather than a compile-time variant.
type WidgetButtonQuery<'w, 's> = Query<
    'w,
    's,
    (&'static Interaction, &'static ControlWidgetButton),
    (Changed<Interaction>, With<Button>),
>;
/// Sliders track the held cursor, so they are read every frame rather than
/// only when their interaction changes.
type WidgetSliderQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Interaction,
        &'static ControlWidgetButton,
        Option<&'static RelativeCursorPosition>,
        Option<&'static ComputedNode>,
        Option<&'static DotMatrix>,
    ),
    With<Button>,
>;

pub fn handle_control_buttons(
    mut state: ResMut<ControlPanelState>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    active_slider: Option<Res<crate::menu_style::ActiveMenuSlider>>,
    slider_query: WidgetSliderQuery,
    shell_sliders: crate::MenuSliderQuery,
    shell_query: ShellButtonQuery,
    widget_query: WidgetButtonQuery,
) {
    // A press anywhere but on the field being typed into takes its focus,
    // before the press itself acts. Only presses that handle the typed text
    // themselves leave it to their own action. A field that commits on Enter
    // alone keeps its focus, since blurring it would discard the text.
    if state.focused_commit_mode() != TextCommitMode::Enter {
        let enabled = |button: &ControlWidgetButton| {
            !state
                .panel()
                .find(&button.control_id)
                .is_some_and(ControlWidget::disabled)
        };
        let mut pressed = mouse_buttons.just_pressed(MouseButton::Left)
            || shell_query
                .iter()
                .any(|(interaction, _)| *interaction == Interaction::Pressed);
        let mut handled = false;
        for (interaction, button) in &widget_query {
            if *interaction == Interaction::Pressed {
                pressed = true;
                handled |= enabled(button) && state.press_handles_typed_text(button);
            }
        }
        if pressed && !handled {
            state.blur_text();
        }
    }

    // A slider follows the held cursor rather than discrete presses, so it is
    // read before the press-driven buttons below.
    if mouse_buttons.pressed(MouseButton::Left) {
        for (interaction, button, cursor_position, node, display) in &slider_query {
            if *interaction != Interaction::Pressed || button.action != ControlAction::SliderDrag {
                continue;
            }
            let Some(position) = cursor_position.and_then(crate::cursor_fraction) else {
                continue;
            };
            let fraction = position.x;
            // A dot-matrix display maps the pointer through its LED grid, so
            // the needle lands under the cursor.
            let fraction = match (node, display) {
                (Some(node), Some(display)) => {
                    let width = node.size().x * node.inverse_scale_factor();
                    display.fraction_at(width, fraction * width)
                }
                _ => fraction,
            };
            state.drag_slider(&button.control_id, fraction);
        }
    } else {
        state.release_slider();
    }
    for (button, fraction) in crate::dragged_sliders(
        &shell_sliders,
        Some(&mouse_buttons),
        active_slider.as_deref(),
    ) {
        if matches!(button, ViewerUiButton::SetSliceDepthFromSlider) {
            state.set_slice_depth_from_slider(fraction);
        }
    }

    for (interaction, button) in &shell_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match button {
            ViewerUiButton::ToggleControlPanelPill => state.toggle_pill(),
            ViewerUiButton::SelectControlDropdownOption(row_index) => {
                state.select_dropdown_option(*row_index);
            }
            _ => {}
        }
    }

    for (interaction, button) in &widget_query {
        if *interaction != Interaction::Pressed
            || state
                .panel()
                .find(&button.control_id)
                .is_some_and(ControlWidget::disabled)
        {
            continue;
        }
        let control_id = button.control_id.clone();
        match &button.action {
            ControlAction::Activate => state.submit(Some(control_id)),
            ControlAction::ToggleDropdown => state.toggle_dropdown(&control_id),
            ControlAction::ToggleGroup => state.toggle_group(&control_id),
            ControlAction::FocusText => state.focus_text(&control_id),
            ControlAction::ToggleBool => {
                let toggled = !state.value(&control_id).is_some_and(ControlValue::as_bool);
                state.set_value(&control_id, ControlValue::Bool(toggled));
            }
            ControlAction::LocalAction => state.apply_local_action(&control_id),
            ControlAction::SelectOption(index) => {
                let value = choice_options(state.panel(), &control_id)
                    .get(*index)
                    .map(|option| option.value.clone());
                if let Some(value) = value {
                    state.set_value(&control_id, ControlValue::Text(value));
                }
            }
            // A required single option is checked and disabled: its box
            // takes no press, whatever value is held.
            ControlAction::ToggleChoice { clearable: false } => {}
            ControlAction::ToggleChoice { clearable: true } => {
                let Some(option) = choice_options(state.panel(), &control_id).first() else {
                    continue;
                };
                let value = option.value.clone();
                let checked = state
                    .value(&control_id)
                    .is_some_and(|current| current.as_text() == value);
                let next = if checked { String::new() } else { value };
                state.set_value(&control_id, ControlValue::Text(next));
            }
            ControlAction::DiscardScope => state.discard_scope(Some(&control_id)),
            // Handled above, against the held cursor rather than a press.
            ControlAction::SliderDrag => {}
        }
    }
}

/// While a dropdown is open or a text field focused, typing and shortcuts edit
/// it through [`ControlBindings`]. Escape handling stays with the pause menu
/// system so a single keypress cannot both close a control and open the pause
/// menu.
pub fn handle_control_keyboard(
    mut state: ResMut<ControlPanelState>,
    text_entry: Option<Res<crate::text_entry::TextEntry>>,
    menu_combo: Option<Res<MenuCombobox>>,
    mut text_input: TextShortcutInput,
) {
    let events = text_input.drain_events();
    let superseded = text_entry
        .as_deref()
        .is_some_and(crate::text_entry::TextEntry::is_active)
        || menu_combo.as_deref().is_some_and(MenuCombobox::is_open);
    if superseded {
        // Another text owner (e.g. Search, FolderName rename, or MenuCombobox)
        // is active, so skip dispatching keystrokes to the control panel.
        // `handle_text_field_pointer` clears stale control-panel focus in the
        // full app; this also blurs it in standalone schedules where no button
        // mutated `state` this frame.
        if state.input_focused() && !state.is_changed() {
            state.blur_text();
        }
        text_input.observe_inactive(&events);
        return;
    }
    if !state.input_focused() || text_input.capturing_binding() {
        text_input.observe_inactive(&events);
        return;
    }
    for event in &events {
        match state.focus {
            FocusOwner::TextField(_) => match text_input.dispatch(&mut state.text_edit, event) {
                TextKeyOutcome::Edited { text_changed: true } => state.text_edited(),
                TextKeyOutcome::Enter { .. } => state.commit_text(),
                TextKeyOutcome::Tab { .. } => state.blur_text(),
                TextKeyOutcome::Edited {
                    text_changed: false,
                }
                | TextKeyOutcome::Ignored => {}
            },
            FocusOwner::Dropdown(_) => {
                if let TextKeyOutcome::Edited { text_changed: true } =
                    text_input.dispatch(state.combo.filter_buffer_mut(), event)
                {
                    state.combo.reset_scroll();
                }
            }
            FocusOwner::None => text_input.observe_one(event),
        }
    }
}

/// Commits the focused text field once typing pauses, when its mode asks for
/// that. Runs after the frame's typing, which restarts the pause.
pub fn tick_control_text_idle(time: Res<Time>, mut state: ResMut<ControlPanelState>) {
    if state.text_idle_elapsed.is_some() {
        state.tick_text_idle(time.delta_secs());
    }
}

/// While a dropdown is open, the mouse wheel scrolls its option list instead
/// of adjusting navigation speed.
pub fn handle_control_dropdown_scroll(
    mut state: ResMut<ControlPanelState>,
    mut wheel_events: MessageReader<bevy::input::mouse::MouseWheel>,
    mut scroll_accumulator: Local<f32>,
) {
    use bevy::input::mouse::MouseScrollUnit;

    if !state.dropdown_active() {
        wheel_events.clear();
        *scroll_accumulator = 0.0;
        return;
    }
    for wheel in wheel_events.read() {
        *scroll_accumulator += match wheel.unit {
            MouseScrollUnit::Line => wheel.y,
            MouseScrollUnit::Pixel => wheel.y / 20.0,
        };
    }
    let rows = scroll_accumulator.trunc() as i32;
    if rows != 0 {
        *scroll_accumulator -= rows as f32;
        state.scroll_dropdown(-rows);
    }
}

/// Despawns and respawns the widget subtree when the server's panel revision
/// changes.
///
/// Ordered inside the button-handling chain and before the update systems, so
/// a click is fully applied to [`ControlPanelState`] before the entities it
/// landed on are torn down, and the respawned entities are populated the same
/// frame. Nothing else rebuilds: a value change, a new stat, or collapsing a
/// group leaves these entities alone.
pub fn rebuild_control_widgets(
    mut commands: Commands,
    mut state: ResMut<ControlPanelState>,
    root_query: Query<Entity, With<ControlWidgetRoot>>,
) {
    if state.rendered_revision == Some(state.panel.revision) {
        return;
    }
    let Ok(root) = root_query.single() else {
        return;
    };
    state.rendered_revision = Some(state.panel.revision);
    let widgets = state.panel.widgets.clone();
    commands.entity(root).despawn_related::<Children>();
    commands.entity(root).with_children(|parent| {
        for widget in &widgets {
            view::spawn_widget(parent, widget, 0, WidgetAccent::None);
        }
    });
}

/// Replace a text's content only when it differs, so unchanged text is not
/// laid out again.
fn set_text(text: &mut Mut<Text>, value: String) {
    if text.0 != value {
        text.0 = value;
    }
}

type AddedControlTextQuery<'w, 's> = Query<
    'w,
    's,
    (),
    Or<(
        Added<ViewerUiText>,
        Added<ControlWidgetText>,
        Added<PanelInk>,
        Added<SectionHeading>,
    )>,
>;

/// Fills in the panel's text and keeps its inks in step with the theme.
#[allow(clippy::too_many_arguments)]
pub fn update_control_text(
    state: Res<ControlPanelState>,
    theme: Option<Res<HudTheme>>,
    fonts: Option<Res<HudFonts>>,
    added: AddedControlTextQuery,
    changed_inks: Query<(), Changed<PanelInk>>,
    mut initialized: Local<bool>,
    mut shell_text: Query<(&mut Text, &ViewerUiText), Without<ControlWidgetText>>,
    mut widget_text: Query<(&mut Text, &ControlWidgetText)>,
    mut inks: Query<(Ref<PanelInk>, &mut TextFont, &mut TextColor)>,
    mut headings: Query<(&SectionHeading, &mut EngravedLabel)>,
) {
    let theme_changed = theme.as_ref().is_some_and(|theme| theme.is_changed());
    let fonts_changed = fonts.as_ref().is_some_and(|fonts| fonts.is_changed());
    if *initialized
        && !state.is_changed()
        && !theme_changed
        && !fonts_changed
        && added.is_empty()
        && changed_inks.is_empty()
    {
        return;
    }
    *initialized = true;

    for (mut text, text_kind) in &mut shell_text {
        let value = match text_kind {
            ViewerUiText::ControlPanelSummary => control_summary_text(&state),
            ViewerUiText::ControlPanelStats => control_stats_text(&state),
            ViewerUiText::ControlStatLabel(index) => state
                .panel
                .stats
                .get(*index)
                .map(|stat| truncate_ui_label(&stat.label, 20))
                .unwrap_or_default(),
            ViewerUiText::ControlStatValue(index) => state
                .panel
                .stats
                .get(*index)
                .map(|stat| truncate_ui_label(&stat.value, 24))
                .unwrap_or_default(),
            ViewerUiText::ControlSliceDepth => control_slice_depth_text(&state),
            ViewerUiText::ControlStatError => state
                .error()
                .map(|error| truncate_ui_label(error, 28))
                .unwrap_or_default(),
            ViewerUiText::ControlDropdownTitle => control_dropdown_title(&state),
            ViewerUiText::ControlDropdownOption(row_index) => {
                control_dropdown_option_label(&state, *row_index)
            }
            _ => continue,
        };
        set_text(&mut text, value);
    }
    for (mut text, widget) in &mut widget_text {
        let value = if widget.role == ControlTextRole::Value {
            if let Some(buffer) = state.focused_text_buffer(&widget.control_id) {
                buffer.before_part().to_owned()
            } else {
                control_widget_text(&state, &widget.control_id, widget.role)
            }
        } else {
            control_widget_text(&state, &widget.control_id, widget.role)
        };
        set_text(&mut text, value);
    }
    for (heading, mut label) in &mut headings {
        if let Some(section) = find_section(&state.panel.widgets, &heading.0) {
            if label.text != section.label {
                label.text = section.label.clone();
            }
        }
    }
    let (Some(theme), Some(fonts)) = (theme, fonts) else {
        return;
    };
    let style_changed = theme.is_changed() || fonts.is_changed();
    for (ink, mut font, mut color) in &mut inks {
        if style_changed || ink.is_added() || ink.is_changed() {
            let (next_font, next_color) = ink.style(&theme, &fonts);
            font.set_if_neq(next_font);
            color.set_if_neq(next_color);
        }
    }
}

use crate::choice_control::logical_rect;

/// The options of a select or segmented widget, or none.
pub(crate) fn choice_options<'a>(
    panel: &'a ControlPanel,
    control_id: &str,
) -> &'a [spatial_api::ControlOption] {
    match panel.find(control_id) {
        Some(ControlWidget::Select { options, .. } | ControlWidget::Segmented { options, .. }) => {
            options
        }
        _ => &[],
    }
}

/// Assign a `Node` field only when it differs, bypassing `DerefMut` until the
/// comparison fails so unchanged nodes are not marked dirty for layout.
fn set_if_differs<T: PartialEq>(
    node: &mut Mut<Node>,
    field: impl FnOnce(&mut Node) -> &mut T,
    value: T,
) {
    let slot = field(node.bypass_change_detection());
    if *slot != value {
        *slot = value;
        node.set_changed();
    }
}

/// Whether the open panel should be wide enough for side-by-side trays.
fn panel_is_wide(panel: &ControlPanel) -> bool {
    panel.layout_hint == PanelLayoutHint::Wide
        || panel
            .widgets
            .iter()
            .any(|widget| matches!(widget, ControlWidget::Sections { .. }))
}

/// Index of the selected option of a select or segmented widget.
fn selected_option(state: &ControlPanelState, control_id: &str) -> Option<usize> {
    let options = choice_options(&state.panel, control_id);
    let value = state.values.get(control_id).map(ControlValue::as_text)?;
    options.iter().position(|option| option.value == value)
}

type ShellPanelQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Node,
        &'static ViewerUiPanel,
        &'static ComputedNode,
        &'static UiGlobalTransform,
    ),
    Without<ControlWidgetPanel>,
>;
type WidgetPanelQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Node,
        &'static ControlWidgetPanel,
        Option<&'static mut DotMatrix>,
        Option<&'static mut HudSegmented>,
    ),
>;
/// Widget buttons that are neither shell panels nor widget panels: the
/// select keys a dropdown anchors to and sizes.
type AnchorQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static ControlWidgetButton,
        &'static mut Node,
        &'static ComputedNode,
        &'static UiGlobalTransform,
        Has<FitToOptions>,
        Option<&'static ChildOf>,
    ),
    (Without<ControlWidgetPanel>, Without<ViewerUiPanel>),
>;
/// The hidden texts holding each choice's option labels.
type MeasureQuery<'w, 's> = Query<
    'w,
    's,
    (&'static ControlWidgetText, &'static ComputedNode),
    With<crate::choice_control::OptionMeasure>,
>;
type FillQuery<'w, 's> = Query<
    'w,
    's,
    (
        Ref<'static, PanelFill>,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
>;

/// What the open panel may cover: its width, and the height of its
/// scrolling body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PanelRoom {
    pub width: f32,
    pub body_height: f32,
}

/// The room a panel whose top-left corner sits at `pill.min` has in a
/// window of `window` logical pixels: up to the right-hand `column` or the
/// gizmo, whichever it would reach first, less `trailing` for what follows
/// it in its row, and down to just above the dock or its open `drawers`.
pub(crate) fn panel_room(
    window: Vec2,
    pill: Rect,
    column: Option<Rect>,
    drawers: Option<Rect>,
    trailing: f32,
) -> PanelRoom {
    let frame = hud_safe_frame(window);
    let dock = hud_dock_rect(window).min.y;
    let bottom = drawers.map_or(dock, |drawers| drawers.min.y.min(dock)) - HUD_GAP;
    let mut right = frame.max.x - HUD_INSET;
    for obstacle in column.into_iter().chain(hud_gizmo_rect(window)) {
        let beside = obstacle.min.y < bottom && obstacle.max.y > pill.min.y;
        if beside && !obstacle.is_empty() && obstacle.min.x > pill.min.x {
            right = right.min(obstacle.min.x - HUD_GAP);
        }
    }
    PanelRoom {
        width: (right - pill.min.x - trailing).max(0.0),
        body_height: (bottom - view::PILL_PADDING_Y - pill.min.y - view::PILL_BODY_TOP).max(0.0),
    }
}

/// The window, the right-hand column and the panel body's scroll, which
/// fit the open panel between the HUD's other elements.
#[derive(SystemParam)]
pub struct PanelFit<'w, 's> {
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    wheel: Option<Res<'w, Messages<MouseWheel>>>,
    wheel_cursor: Local<'s, MessageCursor<MouseWheel>>,
    columns:
        Query<'w, 's, (&'static ComputedNode, &'static UiGlobalTransform), With<HudRightColumn>>,
    drawers: Query<'w, 's, (&'static ComputedNode, &'static UiGlobalTransform), With<DockDrawers>>,
    bodies: Query<
        'w,
        's,
        (
            &'static mut ScrollPosition,
            &'static RelativeCursorPosition,
            &'static ComputedNode,
        ),
        With<ControlPanelBody>,
    >,
}

impl PanelFit<'_, '_> {
    /// The window's size in logical pixels.
    fn window_size(&self) -> Option<Vec2> {
        Some(self.windows.single().ok()?.resolution.size())
    }

    /// The room a panel at `pill` has, once the window is known.
    fn room(&self, pill: Rect, trailing: f32) -> Option<PanelRoom> {
        let window = self.windows.single().ok()?.resolution.size();
        let column = self
            .columns
            .iter()
            .map(|(node, transform)| logical_rect(node, transform))
            .next();
        let drawers = open_drawers(self.drawers.iter());
        Some(panel_room(window, pill, column, drawers, trailing))
    }

    /// Scroll the body with the wheel while the pointer is over it, as the
    /// right-hand column does, and keep it within its content.
    fn scroll(&mut self, active: bool) {
        let pixels: f32 = match &self.wheel {
            Some(messages) => self
                .wheel_cursor
                .read(messages)
                .map(|event| match event.unit {
                    MouseScrollUnit::Line => event.y * WHEEL_LINE_PIXELS,
                    MouseScrollUnit::Pixel => event.y,
                })
                .sum(),
            None => 0.0,
        };
        for (mut scroll, cursor, computed) in &mut self.bodies {
            let scale = computed.inverse_scale_factor();
            let max_scroll = ((computed.content_size.y - computed.size().y) * scale).max(0.0);
            let delta = if active && cursor.cursor_over() {
                pixels
            } else {
                0.0
            };
            let y = (scroll.y - delta).clamp(0.0, max_scroll);
            if scroll.y != y {
                scroll.y = y;
            }
        }
    }
}

/// Shows, hides and sizes the panel's parts, and brings displays and
/// segmented tracks in step with the panel state.
#[allow(clippy::too_many_arguments)]
pub fn update_control_panels(
    state: Res<ControlPanelState>,
    theme: Option<Res<HudTheme>>,
    mut shell_panels: ShellPanelQuery,
    mut widget_panels: WidgetPanelQuery,
    mut anchors: AnchorQuery,
    measures: MeasureQuery,
    containers: Query<&ComputedNode>,
    mut fills: FillQuery,
    mut fit: PanelFit,
) {
    let pill_rect = shell_panels
        .iter()
        .find(|(_, panel, ..)| matches!(panel, ViewerUiPanel::ControlPanelPill))
        .map(|(_, _, node, transform)| logical_rect(node, transform));
    // The edit pill shares the panel's row, so the panel leaves it room.
    let trailing = shell_panels
        .iter()
        .find(|(node, panel, ..)| {
            matches!(panel, ViewerUiPanel::EditPill) && node.display != Display::None
        })
        .map_or(0.0, |(_, _, computed, _)| {
            computed.size().x * computed.inverse_scale_factor() + HUD_GAP
        });
    let room = pill_rect.and_then(|pill| fit.room(pill, trailing));
    let anchor_rect = state.open_dropdown_id().and_then(|open| {
        anchors
            .iter()
            .find(|(button, ..)| {
                button.control_id == open && button.action == ControlAction::ToggleDropdown
            })
            .map(|(_, _, node, transform, ..)| logical_rect(node, transform))
    });
    // The widest option label of each choice, from its hidden measure.
    let widest = |control_id: &str| {
        measures
            .iter()
            .find(|(text, _)| text.control_id == control_id)
            .map(|(_, node)| node.size().x * node.inverse_scale_factor())
            .filter(|width| *width > 0.0)
    };
    let bounds = fit.window_size().map(combo_bounds);
    let dropdown_open = state.pill_expanded && state.dropdown_active();
    for (mut node, panel, computed, _) in &mut shell_panels {
        match panel {
            ViewerUiPanel::ControlPanelPill => {
                let wanted = if !state.pill_expanded {
                    PILL_COLLAPSED_WIDTH
                } else if panel_is_wide(&state.panel) {
                    PILL_WIDE_WIDTH
                } else {
                    PILL_NARROW_WIDTH
                };
                let width = room.map_or(wanted, |room| room.width.min(wanted));
                set_if_differs(&mut node, |n| &mut n.width, Val::Px(width));
            }
            ViewerUiPanel::ControlPanelExpanded => {
                set_if_differs(
                    &mut node,
                    |n| &mut n.display,
                    display_if(state.pill_expanded),
                );
                let max_height = room.map_or(Val::Auto, |room| Val::Px(room.body_height));
                set_if_differs(&mut node, |n| &mut n.max_height, max_height);
            }
            ViewerUiPanel::ControlStatRow(index) => {
                set_if_differs(
                    &mut node,
                    |n| &mut n.display,
                    display_if(*index < state.panel.stats.len()),
                );
            }
            ViewerUiPanel::ControlStats => {
                let shown = !state.panel.stats.is_empty() || state.error().is_some();
                set_if_differs(&mut node, |n| &mut n.display, display_if(shown));
            }
            ViewerUiPanel::ControlSliceFill => {
                set_if_differs(
                    &mut node,
                    |n| &mut n.width,
                    Val::Percent(state.slice_depth_percent()),
                );
            }
            ViewerUiPanel::ControlStatErrorRow => {
                set_if_differs(
                    &mut node,
                    |n| &mut n.display,
                    display_if(state.error().is_some()),
                );
            }
            ViewerUiPanel::ControlDropdown => {
                set_if_differs(&mut node, |n| &mut n.display, display_if(dropdown_open));
                // Float under the control that opened it, as wide as its
                // widest option and inside the HUD frame above the dock.
                if let (true, Some(pill), Some(anchor), Some(bounds)) =
                    (dropdown_open, pill_rect, anchor_rect, bounds)
                {
                    let widest = state.open_dropdown_id().and_then(widest).unwrap_or(0.0);
                    let width = popup_width(anchor.width(), widest, bounds.width());
                    let height = computed.size().y * computed.inverse_scale_factor();
                    let rect = popup_rect(anchor, Vec2::new(width, height), bounds);
                    set_if_differs(&mut node, |n| &mut n.left, Val::Px(rect.min.x - pill.min.x));
                    set_if_differs(&mut node, |n| &mut n.top, Val::Px(rect.min.y - pill.min.y));
                    set_if_differs(&mut node, |n| &mut n.width, Val::Px(rect.width()));
                    set_if_differs(&mut node, |n| &mut n.max_height, Val::Px(bounds.height()));
                }
            }
            ViewerUiPanel::ControlDropdownOption(row_index) => {
                set_if_differs(
                    &mut node,
                    |n| &mut n.display,
                    display_if(
                        state.pill_expanded
                            && state.dropdown_active()
                            && state.dropdown_option(*row_index).is_some(),
                    ),
                );
            }
            ViewerUiPanel::ControlDropdownOptionInfo(row_index) => {
                let has_detail = dropdown_open
                    && state
                        .dropdown_option(*row_index)
                        .is_some_and(crate::choice_control::has_detail);
                set_if_differs(&mut node, |n| &mut n.display, display_if(has_detail));
            }
            _ => {}
        }
    }
    for (mut node, panel, display, group) in &mut widget_panels {
        let id = panel.control_id.as_str();
        let section = || find_section(&state.panel.widgets, id);
        match panel.role {
            ControlWidgetPanelRole::GroupChildren => {
                set_if_differs(
                    &mut node,
                    |n| &mut n.display,
                    display_if(!state.group_collapsed(id)),
                );
            }
            ControlWidgetPanelRole::SliderFill => {
                if let Some(mut display) = display {
                    set_slider_fraction(&mut display, state.slider_percent(id) / 100.0);
                }
            }
            ControlWidgetPanelRole::Detail => {
                let shown = match state.panel.find(id) {
                    Some(ControlWidget::Meter { segments, .. }) => !segments.is_empty(),
                    Some(widget) => widget.detail().is_some_and(|detail| !detail.is_empty()),
                    None => false,
                };
                set_if_differs(&mut node, |n| &mut n.display, display_if(shown));
            }
            ControlWidgetPanelRole::SegmentedTrack => {
                if let Some(mut group) = group {
                    let next = HudSegmented {
                        selected: selected_option(&state, id).unwrap_or(group.selected),
                        disabled: state.panel.find(id).is_some_and(ControlWidget::disabled),
                        ..*group
                    };
                    group.set_if_neq(next);
                }
            }
            ControlWidgetPanelRole::MeterDisplay => {
                if let (Some(mut display), Some(ControlWidget::Meter { segments, .. })) =
                    (display, state.panel.find(id))
                {
                    display.set_if_neq(view::meter_display(segments));
                }
            }
            ControlWidgetPanelRole::SectionBadge => {
                let shown = section()
                    .and_then(|section| section.badge.as_deref())
                    .is_some_and(|badge| !badge.is_empty());
                set_if_differs(&mut node, |n| &mut n.display, display_if(shown));
            }
            ControlWidgetPanelRole::SectionError => {
                let shown = section().is_some_and(|section| section.error.is_some());
                set_if_differs(&mut node, |n| &mut n.display, display_if(shown));
            }
            ControlWidgetPanelRole::SectionStaged => {
                let shown = section()
                    .and_then(|section| section.submit_action.as_deref())
                    .is_some_and(|scope| state.staged_count(scope) > 0);
                set_if_differs(&mut node, |n| &mut n.display, display_if(shown));
            }
        }
    }
    // A compact select key grows to its widest option, within its row.
    for (button, mut node, _, _, fits, parent) in &mut anchors {
        if !fits || button.action != ControlAction::ToggleDropdown {
            continue;
        }
        let Some(widest) = widest(&button.control_id) else {
            continue;
        };
        let container = parent
            .and_then(|parent| containers.get(parent.parent()).ok())
            .map_or(f32::MAX, |node| node.size().x * node.inverse_scale_factor());
        set_if_differs(
            &mut node,
            |n| &mut n.min_width,
            Val::Px(trigger_min_width(widest, container)),
        );
    }
    // The dropdown owns the wheel while it is open.
    fit.scroll(state.pill_expanded && !state.dropdown_active());
    if let Some(theme) = theme {
        for (fill, mut background, mut border) in &mut fills {
            if theme.is_changed() || fill.is_added() {
                let (fill_color, edge) = fill.colors(&theme);
                background.set_if_neq(BackgroundColor(fill_color));
                border.set_if_neq(BorderColor::all(edge));
            }
        }
    }
}

type WidgetKeyQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static ControlWidgetButton,
        Option<&'static mut HudKey>,
        Option<&'static mut HudToggle>,
        Option<&'static mut Outline>,
    ),
>;

/// Brings each key's, toggle's and text well's look in step with the panel
/// state: an open select glows, a toggle shows its value, a focused field
/// takes the focus ring, and disabled controls dim. Hover and press come
/// from Bevy's `Interaction` through the HUD style systems.
type AddedControlButtonsQuery<'w, 's> =
    Query<'w, 's, (), Or<(Added<ViewerUiButton>, Added<ControlWidgetButton>)>>;

pub fn update_control_button_colors(
    state: Res<ControlPanelState>,
    theme: Option<Res<HudTheme>>,
    added: AddedControlButtonsQuery,
    mut initialized: Local<bool>,
    mut shell_keys: Query<(&ViewerUiButton, &mut HudKey), Without<ControlWidgetButton>>,
    mut widget_keys: WidgetKeyQuery,
) {
    let theme_changed = theme.as_ref().is_some_and(|theme| theme.is_changed());
    if *initialized && !state.is_changed() && !theme_changed && added.is_empty() {
        return;
    }
    *initialized = true;

    let selected_value = state.open_dropdown_id().and_then(|id| state.values.get(id));
    let is_row_selected = |row_index: usize| {
        state
            .dropdown_option(row_index)
            .zip(selected_value)
            .is_some_and(|(option, value)| option.value == value.as_text())
    };
    for (button, mut key) in &mut shell_keys {
        if let ViewerUiButton::SelectControlDropdownOption(row_index) = button {
            let next = key.with_selected(is_row_selected(*row_index));
            key.set_if_neq(next);
        }
    }
    for (button, key, toggle, outline) in &mut widget_keys {
        let id = button.control_id.as_str();
        let disabled = state.panel().find(id).is_some_and(ControlWidget::disabled);
        if let Some(mut key) = key {
            let next = match button.action {
                // Segments take their selection from their track.
                ControlAction::SelectOption(_) => *key,
                ControlAction::ToggleDropdown => key
                    .with_selected(state.open_dropdown_id() == Some(id))
                    .with_disabled(disabled),
                _ => key.with_disabled(disabled),
            };
            key.set_if_neq(next);
        }
        if let Some(mut toggle) = toggle {
            let next = match button.action {
                // A single option's checkbox shows whether it is picked; a
                // required one cannot be cleared, so it shows disabled.
                ControlAction::ToggleChoice { clearable } => HudToggle {
                    on: !clearable
                        || choice_options(&state.panel, id)
                            .first()
                            .is_some_and(|option| {
                                state
                                    .value(id)
                                    .is_some_and(|value| value.as_text() == option.value)
                            }),
                    disabled: disabled || !clearable,
                    ..*toggle
                },
                _ => HudToggle {
                    on: state.value(id).is_some_and(ControlValue::as_bool),
                    disabled,
                    ..*toggle
                },
            };
            toggle.set_if_neq(next);
        }
        if let (Some(mut outline), Some(theme)) = (outline, theme.as_deref()) {
            let focused = state.focused_text_id() == Some(id);
            let next = Outline {
                width: Val::Px(if focused { theme.focus.width_px } else { 0.0 }),
                offset: Val::Px(theme.focus.offset_px),
                color: if focused {
                    crate::hud_style::ui_color(theme.focus.ring)
                } else {
                    Color::NONE
                },
            };
            outline.set_if_neq(next);
        }
    }
}

/// Parses `--control id=value` pairs. Numbers and booleans are recognized so
/// a slider or toggle can be pinned from the command line without quoting
/// rules; everything else stays text.
pub fn parse_control_assignment(assignment: &str) -> Result<(String, ControlValue), String> {
    let Some((control_id, raw)) = assignment.split_once('=') else {
        return Err(format!("Expected id=value, got '{assignment}'"));
    };
    let control_id = control_id.trim();
    if control_id.is_empty() {
        return Err(format!("Missing control id in '{assignment}'"));
    }
    Ok((control_id.to_owned(), parse_control_value(raw.trim())))
}

fn parse_control_value(raw: &str) -> ControlValue {
    match raw {
        "true" => ControlValue::Bool(true),
        "false" => ControlValue::Bool(false),
        _ => raw
            .parse::<f64>()
            .map(ControlValue::Number)
            .unwrap_or_else(|_| ControlValue::Text(raw.to_owned())),
    }
}

/// Builds the value map for a run's `--control` flags.
pub fn control_values_from_assignments<'a>(
    assignments: impl IntoIterator<Item = &'a str>,
) -> Result<ControlValues, String> {
    let mut values = BTreeMap::new();
    for assignment in assignments {
        let (control_id, value) = parse_control_assignment(assignment)?;
        values.insert(control_id, value);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{ControlOption, StatLine};

    fn sample_panel(revision: u64) -> ControlPanel {
        ControlPanel {
            revision,
            title: "View".to_owned(),
            summary: "sphere  120 pts".to_owned(),
            stats: vec![StatLine {
                label: "shown".to_owned(),
                value: "120".to_owned(),
            }],
            error: None,
            widgets: vec![
                ControlWidget::Select {
                    id: "shape".to_owned(),
                    label: "Shape".to_owned(),
                    detail: None,
                    value: "sphere".to_owned(),
                    options: vec![
                        ControlOption {
                            value: "sphere".to_owned(),
                            label: "Sphere".to_owned(),
                            detail: None,
                        },
                        ControlOption {
                            value: "cube".to_owned(),
                            label: "Cube".to_owned(),
                            detail: None,
                        },
                        ControlOption {
                            value: "spiral".to_owned(),
                            label: "Spiral".to_owned(),
                            detail: None,
                        },
                    ],
                    disabled: false,
                    submits: true,
                    searchable: false,
                    compact: false,
                    placeholder: None,
                    submit_action: None,
                    persist: Default::default(),
                },
                ControlWidget::Group {
                    id: "layout".to_owned(),
                    label: "Layout".to_owned(),
                    detail: None,
                    collapsible: true,
                    default_collapsed: false,
                    style: spatial_api::GroupStyle::Default,
                    accent: spatial_api::WidgetAccent::None,
                    header_widget: None,
                    submit_action: None,
                    children: vec![
                        ControlWidget::Slider {
                            id: "radius".to_owned(),
                            label: "Radius".to_owned(),
                            detail: None,
                            value: 10.0,
                            minimum: 0.0,
                            maximum: 100.0,
                            step: 5.0,
                            disabled: false,
                            submits: true,
                            unit: None,
                            editable: false,
                            submit_action: None,
                            meter_style: None,
                            persist: Default::default(),
                        },
                        ControlWidget::Text {
                            id: "seed".to_owned(),
                            label: "Seed".to_owned(),
                            detail: None,
                            value: "42".to_owned(),
                            disabled: false,
                            // A form field: edits wait for a submitting control.
                            submits: false,
                            placeholder: None,
                            prefix: None,
                            clearable: false,
                            submit_on_enter: false,
                            commit_mode: Default::default(),
                            submit_action: None,
                            persist: Default::default(),
                        },
                    ],
                },
                ControlWidget::Button {
                    id: "randomize".to_owned(),
                    label: "Randomize".to_owned(),
                    detail: None,
                    disabled: false,
                    submits: true,
                    variant: spatial_api::ButtonVariant::Secondary,
                    icon: None,
                    compact: false,
                },
            ],
            ..ControlPanel::default()
        }
    }

    fn sample_state() -> ControlPanelState {
        let mut state = ControlPanelState::default();
        state.apply_panel(sample_panel(1), 120, 500);
        state
    }

    #[test]
    fn panel_seeds_values_from_the_server() {
        let state = sample_state();
        assert_eq!(
            state.value("shape"),
            Some(&ControlValue::Text("sphere".to_owned()))
        );
        assert_eq!(state.value("radius"), Some(&ControlValue::Number(10.0)));
        assert_eq!(state.projected_points, 120);
    }

    #[test]
    fn submitting_control_sends_every_value_and_names_what_was_activated() {
        let mut state = sample_state();
        state.set_value("shape", ControlValue::Text("cube".to_owned()));

        let submit = state.take_pending_submit().expect("change submitted");
        assert_eq!(submit.activated.as_deref(), Some("shape"));
        assert_eq!(
            submit.values.get("shape"),
            Some(&ControlValue::Text("cube".to_owned()))
        );
        // Unchanged controls travel too, so the server needs no session state.
        assert_eq!(
            submit.values.get("radius"),
            Some(&ControlValue::Number(10.0))
        );
        assert!(state.take_pending_submit().is_none());
    }

    #[test]
    fn non_submitting_control_waits_for_a_submitting_one() {
        let mut state = sample_state();
        state.set_value("seed", ControlValue::Text("7".to_owned()));

        assert!(
            state.take_pending_submit().is_none(),
            "a form field must not send on its own"
        );
        assert!(state.is_edited("seed"), "the pending edit is marked");

        // The button carries the accumulated edits with it.
        state.submit(Some("randomize".to_owned()));
        let submit = state.take_pending_submit().expect("button submitted");
        assert_eq!(submit.activated.as_deref(), Some("randomize"));
        assert_eq!(
            submit.values.get("seed"),
            Some(&ControlValue::Text("7".to_owned()))
        );
        assert!(!state.is_edited("seed"));
    }

    #[test]
    fn a_streamed_panel_does_not_overwrite_an_unsubmitted_edit() {
        let mut state = sample_state();
        state.set_value("seed", ControlValue::Text("7".to_owned()));

        state.apply_panel(sample_panel(1), 240, 500);

        assert_eq!(
            state.value("seed"),
            Some(&ControlValue::Text("7".to_owned())),
            "a snapshot arriving mid-edit must not reset the field"
        );
        assert_eq!(
            state.value("shape"),
            Some(&ControlValue::Text("sphere".to_owned())),
            "untouched controls still follow the server"
        );
    }

    #[test]
    fn dropping_a_control_stops_it_being_sent() {
        let mut state = sample_state();
        let mut panel = sample_panel(2);
        panel.widgets.retain(|widget| widget.id() != "shape");

        state.apply_panel(panel, 120, 500);

        assert!(state.value("shape").is_none());
    }

    /// Nothing may keep naming a control the server dropped — including a
    /// drag or a focus that was live when the panel changed under it.
    #[test]
    fn dropping_a_control_releases_a_drag_or_focus_on_it() {
        let mut state = sample_state();
        state.toggle_dropdown("shape");
        state.drag_slider("radius", 0.5);

        let mut panel = sample_panel(2);
        panel.widgets.clear();
        state.apply_panel(panel, 0, 0);

        assert_eq!(state.focus(), &FocusOwner::None);
        assert_eq!(
            state.dragging_slider, None,
            "a drag must not outlive the control it names"
        );
    }

    #[test]
    fn dropdown_filters_scrolls_and_selects() {
        let mut state = sample_state();
        state.toggle_dropdown("shape");
        assert!(state.dropdown_active());
        assert!(state.input_focused());

        for character in "sp".chars() {
            state.push_filter_char(character);
        }
        let labels: Vec<String> = (0..CONTROL_DROPDOWN_VISIBLE_OPTIONS)
            .filter_map(|row| state.dropdown_option(row).map(|o| o.label.clone()))
            .collect();
        assert_eq!(labels, vec!["Sphere".to_owned(), "Spiral".to_owned()]);

        state.pop_filter_char();
        state.pop_filter_char();
        assert_eq!(state.filtered_options().len(), 3);

        state.scroll_dropdown(100);
        assert_eq!(
            state.combo_list().start(),
            state
                .filtered_options()
                .len()
                .saturating_sub(CONTROL_DROPDOWN_VISIBLE_OPTIONS)
        );
        state.scroll_dropdown(-100);
        assert_eq!(state.combo_list().start(), 0);

        state.select_dropdown_option(1);
        assert_eq!(
            state.value("shape"),
            Some(&ControlValue::Text("cube".to_owned()))
        );
        assert!(!state.dropdown_active(), "selecting closes the dropdown");
        assert_eq!(
            state.take_pending_submit().unwrap().activated.as_deref(),
            Some("shape")
        );
    }

    #[test]
    fn typing_into_a_text_field_commits_on_enter() {
        let mut state = sample_state();
        state.focus_text("seed");
        assert!(state.input_focused(), "camera controls must stand down");
        state.pop_filter_char();
        state.pop_filter_char();
        for character in "99".chars() {
            state.push_filter_char(character);
        }
        // Focused fields keep the live buffer text (caret renders separately).
        assert_eq!(control_widget_value(&state, "seed"), "99");

        state.commit_text();

        assert_eq!(
            state.value("seed"),
            Some(&ControlValue::Text("99".to_owned()))
        );
        assert!(!state.input_focused());
    }

    #[test]
    fn opening_a_dropdown_releases_a_focused_text_field() {
        let mut state = sample_state();
        state.focus_text("seed");
        state.toggle_dropdown("shape");

        assert!(state.dropdown_active());
        assert_eq!(
            state.focus(),
            &FocusOwner::Dropdown("shape".to_owned()),
            "one owner at a time, so Escape and the wheel have one thing to check"
        );
    }

    #[test]
    fn slider_drag_snaps_to_step_and_submits_once_on_release() {
        let mut state = sample_state();

        state.drag_slider("radius", 0.42);
        assert_eq!(state.value("radius"), Some(&ControlValue::Number(40.0)));
        assert!(
            state.take_pending_submit().is_none(),
            "a drag is one gesture, not one request per frame"
        );
        state.drag_slider("radius", 0.47);
        assert_eq!(state.value("radius"), Some(&ControlValue::Number(45.0)));

        state.release_slider();
        let submit = state.take_pending_submit().expect("release submitted");
        assert_eq!(submit.activated.as_deref(), Some("radius"));
        assert_eq!(state.slider_percent("radius"), 45.0);
    }

    #[test]
    fn slider_drag_clamps_outside_the_track() {
        let mut state = sample_state();
        state.drag_slider("radius", -3.0);
        assert_eq!(state.value("radius"), Some(&ControlValue::Number(0.0)));
        state.drag_slider("radius", 9.0);
        assert_eq!(state.value("radius"), Some(&ControlValue::Number(100.0)));
    }

    /// The radius slider's value after holding a press at normalized cursor
    /// position `x`, in Bevy's centered coordinates (-0.5 left, 0.5 right).
    fn radius_after_press_at(x: f32) -> Option<ControlValue> {
        use bevy::ecs::system::RunSystemOnce;

        let mut world = World::new();
        world.insert_resource(sample_state());
        let mut mouse = ButtonInput::<MouseButton>::default();
        mouse.press(MouseButton::Left);
        world.insert_resource(mouse);
        world.spawn((
            Button,
            Interaction::Pressed,
            RelativeCursorPosition {
                cursor_over: true,
                normalized: Some(Vec2::new(x, 0.0)),
            },
            ControlWidgetButton {
                control_id: "radius".to_owned(),
                action: ControlAction::SliderDrag,
            },
        ));
        world
            .run_system_once(handle_control_buttons)
            .expect("system runs");
        world
            .resource::<ControlPanelState>()
            .value("radius")
            .cloned()
    }

    #[test]
    fn slider_press_maps_the_whole_track_onto_the_range() {
        assert_eq!(radius_after_press_at(-0.5), Some(ControlValue::Number(0.0)));
        assert_eq!(radius_after_press_at(0.0), Some(ControlValue::Number(50.0)));
        assert_eq!(
            radius_after_press_at(0.5),
            Some(ControlValue::Number(100.0))
        );
    }

    #[test]
    fn collapsing_a_group_is_local_and_hides_its_children() {
        let mut state = sample_state();
        assert!(state.widget_visible("radius"));

        state.toggle_group("layout");

        assert!(state.group_collapsed("layout"));
        assert!(!state.widget_visible("radius"));
        assert!(
            state.take_pending_submit().is_none(),
            "collapsing is display state and must never hit the server"
        );
        assert_eq!(
            state.rendered_revision, None,
            "nor may it trigger a widget rebuild"
        );
    }

    #[test]
    fn initial_control_values_override_the_first_panel_only() {
        let mut state = ControlPanelState::new(ControlValues::from([(
            "shape".to_owned(),
            ControlValue::Text("cube".to_owned()),
        )]));

        state.apply_panel(sample_panel(1), 10, 10);
        assert_eq!(
            state.value("shape"),
            Some(&ControlValue::Text("cube".to_owned()))
        );

        // Once applied, the server owns the value again.
        state.apply_panel(sample_panel(1), 10, 10);
        assert_eq!(
            state.value("shape"),
            Some(&ControlValue::Text("sphere".to_owned()))
        );
    }

    #[test]
    fn unknown_initial_controls_are_reported() {
        let mut state = ControlPanelState::new(ControlValues::from([(
            "nope".to_owned(),
            ControlValue::Text("1".to_owned()),
        )]));
        state.apply_panel(sample_panel(1), 10, 10);

        assert_eq!(
            state.take_unknown_initial_controls(),
            vec!["nope".to_owned()]
        );
        assert!(
            state.take_unknown_initial_controls().is_empty(),
            "a streaming load delivers many snapshots; the warning is reported once"
        );
    }

    #[test]
    fn an_initial_control_waits_for_its_plugin_and_applies_once() {
        let panel = |children: serde_json::Value| -> ControlPanel {
            serde_json::from_value(serde_json::json!({"widgets": [
                {"kind": "sections", "id": "__host_panel", "sections": [
                    {"id": "shapes::section", "label": "shapes", "children": children}
                ]}
            ]}))
            .expect("test panel parses")
        };
        let status = serde_json::json!({
            "kind": "info", "id": "shapes::__status", "label": "Plugin status", "value": "Starting"
        });
        let stat = serde_json::json!({
            "kind": "info", "id": "shapes::__stat_0", "label": "Items", "value": "3"
        });
        let seed = serde_json::json!({
            "kind": "text", "id": "shapes::seed", "label": "Seed", "value": "server"
        });
        let text = |value: &str| ControlValue::Text(value.to_owned());
        let mut state = ControlPanelState::new(ControlValues::from([
            ("shapes::seed".to_owned(), text("mine")),
            ("shapes::nope".to_owned(), text("1")),
            ("typo::seed".to_owned(), text("1")),
        ]));

        state.apply_panel(panel(serde_json::json!([status, stat])), 0, 0);
        assert_eq!(
            state.take_unknown_initial_controls(),
            vec!["typo::seed".to_owned()],
            "a plugin the server does not show cannot be waited for"
        );
        assert_eq!(state.submitted_values()["shapes::seed"], text("mine"));
        assert!(!state.submitted_values().contains_key("typo::seed"));

        state.apply_panel(panel(serde_json::json!([status, seed])), 0, 0);
        assert_eq!(state.value("shapes::seed"), Some(&text("mine")));
        assert_eq!(
            state.take_unknown_initial_controls(),
            vec!["shapes::nope".to_owned()]
        );

        state.apply_panel(panel(serde_json::json!([seed])), 0, 0);
        assert_eq!(state.value("shapes::seed"), Some(&text("server")));
        assert!(state.take_unknown_initial_controls().is_empty());
    }

    #[test]
    fn submitted_values_include_unapplied_initial_controls() {
        let initial = ControlValues::from([
            ("shape".to_owned(), ControlValue::Text("cube".to_owned())),
            ("unknown".to_owned(), ControlValue::Text("1".to_owned())),
        ]);
        let mut state = ControlPanelState::new(initial.clone());
        assert_eq!(state.submitted_values(), initial);

        let mut echoed = sample_panel(1);
        for widget in &mut echoed.widgets {
            if let ControlWidget::Select { id, value, .. } = widget {
                if id == "shape" {
                    *value = state.submitted_values()[id].as_text();
                }
            }
        }
        state.apply_panel(echoed.clone(), 10, 10);
        assert_eq!(
            state.take_unknown_initial_controls(),
            vec!["unknown".to_owned()]
        );

        echoed.revision = 2;
        state.apply_panel(echoed, 10, 10);
        assert_eq!(
            state.value("shape"),
            Some(&ControlValue::Text("cube".to_owned()))
        );
        assert_eq!(
            state.submitted_values().get("shape"),
            Some(&ControlValue::Text("cube".to_owned()))
        );
        assert!(!state.submitted_values().contains_key("unknown"));

        // A new session does not start over from values already applied, and
        // keeps those still waiting for their control.
        state.reset_session();
        assert!(state.submitted_values().is_empty());

        let mut waiting = ControlPanelState::new(initial.clone());
        waiting.reset_session();
        assert_eq!(waiting.submitted_values(), initial);
    }

    #[test]
    fn a_request_failure_outranks_a_server_rejection_then_clears() {
        let mut state = sample_state();
        let mut rejected = sample_panel(1);
        rejected.error = Some("two axes on one dimension".to_owned());
        state.apply_panel(rejected, 120, 500);
        assert_eq!(state.error(), Some("two axes on one dimension"));

        state.set_request_error("Projection reload failed");
        assert_eq!(state.error(), Some("Projection reload failed"));

        state.apply_panel(sample_panel(1), 120, 500);
        assert_eq!(state.error(), None);
    }

    #[test]
    fn stat_block_height_is_fixed_so_widgets_below_never_move() {
        let mut state = sample_state();
        let one_stat = control_stats_text(&state).lines().count();

        let mut panel = sample_panel(1);
        panel.stats = (0..4)
            .map(|index| StatLine {
                label: format!("stat {index}"),
                value: index.to_string(),
            })
            .collect();
        state.apply_panel(panel, 120, 500);

        assert_eq!(control_stats_text(&state).lines().count(), one_stat);
    }

    #[test]
    fn the_slice_slider_covers_its_range_in_half_cells() {
        let mut state = sample_state();
        assert_eq!(state.slice_depth_cells(), 0.0);
        assert_eq!(control_slice_depth_text(&state), "Off");

        for (position, cells) in [(-1.0, 0.0), (0.26, 6.0), (0.5, 12.0), (2.0, 24.0)] {
            state.set_slice_depth_from_slider(position);
            assert_eq!(state.slice_depth_cells(), cells);
            assert_eq!(state.slice_depth_percent(), cells / 24.0 * 100.0);
        }
        assert_eq!(control_slice_depth_text(&state), "Nearest 24 cells hidden");
    }

    #[test]
    fn control_assignments_parse_into_typed_values() {
        let values =
            control_values_from_assignments(["shape=cube", "radius=12.5", "jitter=true"]).unwrap();
        assert_eq!(
            values.get("shape"),
            Some(&ControlValue::Text("cube".to_owned()))
        );
        assert_eq!(values.get("radius"), Some(&ControlValue::Number(12.5)));
        assert_eq!(values.get("jitter"), Some(&ControlValue::Bool(true)));

        let error = control_values_from_assignments(["shape"]).unwrap_err();
        assert!(error.contains("id=value"), "{error}");
    }

    #[test]
    fn spawned_control_widgets_bound_buttons_and_allow_wrapping_rows() {
        use crate::hud_style::{Chassis, ChassisSurface};

        let mut world = World::new();
        let root = world.spawn(Node::default()).id();
        world.commands().entity(root).with_children(|parent| {
            view::spawn_text_row(parent, "seed_binding", true, 0);
            view::spawn_action_button(
                parent,
                "branch",
                HudKey::raised(),
                false,
                ControlAction::Activate,
                0,
            );
            view::spawn_toggle_row(parent, "warm_start", false, 0);
        });
        world.flush();

        let mut button_query = world.query::<(
            &Node,
            &ControlWidgetButton,
            Option<&Chassis>,
            Option<&HudKey>,
            Option<&HudToggle>,
        )>();
        let mut seen_buttons = 0;
        for (node, widget_button, chassis, key, toggle) in button_query.iter(&world) {
            seen_buttons += 1;
            match widget_button.action {
                ControlAction::FocusText => {
                    let surface = chassis.map(|chassis| chassis.surface);
                    assert_eq!(surface, Some(ChassisSurface::Well));
                    assert_eq!(node.overflow, Overflow::clip());
                }
                ControlAction::Activate => {
                    assert!(key.is_some());
                    assert_eq!(node.overflow, Overflow::clip());
                }
                ControlAction::ToggleBool => {
                    assert!(toggle.is_some());
                    assert_eq!(node.flex_shrink, 0.0);
                }
                _ => {}
            }
        }
        assert_eq!(seen_buttons, 3);

        // Labelled rows must grow vertically when labels wrap rather than
        // pinning a fixed height that overlaps adjacent controls.
        let mut label_rows = world.query::<(&ChildOf, &ControlWidgetText)>();
        for (parent, text) in label_rows.iter(&world) {
            if matches!(text.role, ControlTextRole::Label)
                && matches!(text.control_id.as_str(), "seed_binding" | "warm_start")
            {
                let row_node = world.get::<Node>(parent.parent()).expect("row node");
                assert_eq!(row_node.height, Val::Auto);
                assert!(matches!(row_node.min_height, Val::Px(h) if h >= 26.0));
            }
        }
    }

    fn scoped_v2_panel() -> ControlPanel {
        use spatial_api::{ControlSection, WidgetAccent};

        let text_field = |id: &str, value: &str| ControlWidget::Text {
            id: id.into(),
            label: id.into(),
            detail: None,
            value: value.into(),
            disabled: false,
            submits: false,
            placeholder: None,
            prefix: None,
            clearable: false,
            submit_on_enter: true,
            commit_mode: Default::default(),
            submit_action: None,
            persist: Default::default(),
        };
        let submit_button = |id: &str| ControlWidget::Button {
            id: id.into(),
            label: id.into(),
            detail: None,
            disabled: false,
            submits: true,
            variant: Default::default(),
            icon: None,
            compact: false,
        };
        ControlPanel {
            revision: 10,
            widgets: vec![
                ControlWidget::Sections {
                    id: "controls".into(),
                    sections: vec![
                        ControlSection {
                            id: "axes".into(),
                            label: "Axes".into(),
                            badge: None,
                            error: None,
                            accent: WidgetAccent::Hardware,
                            submit_action: Some("apply_axes".into()),
                            children: vec![
                                text_field("pole_neg", "dark"),
                                text_field("pole_pos", "bright"),
                                ControlWidget::LocalAction {
                                    id: "swap_poles".into(),
                                    label: "Swap".into(),
                                    icon: Some("swap".into()),
                                    action: LocalActionKind::SwapValues {
                                        first: "pole_neg".into(),
                                        second: "pole_pos".into(),
                                    },
                                    disabled: false,
                                },
                                submit_button("apply_axes"),
                            ],
                        },
                        ControlSection {
                            id: "search".into(),
                            label: "Search".into(),
                            badge: None,
                            error: None,
                            accent: WidgetAccent::Search,
                            submit_action: Some("apply_search".into()),
                            children: vec![
                                text_field("query", ""),
                                ControlWidget::Segmented {
                                    id: "search_mode".into(),
                                    label: "Mode".into(),
                                    detail: None,
                                    value: "highlight".into(),
                                    options: ["highlight", "filter", "place", "only", "off"]
                                        .map(|name| ControlOption {
                                            value: name.into(),
                                            label: name.to_uppercase(),
                                            detail: None,
                                        })
                                        .into(),
                                    disabled: false,
                                    submits: true,
                                    accent: WidgetAccent::Search,
                                    submit_action: None,
                                    persist: Default::default(),
                                },
                                submit_button("apply_search"),
                            ],
                        },
                    ],
                },
                text_field("legacy", ""),
            ],
            ..ControlPanel::default()
        }
    }

    #[test]
    fn scoped_submit_leaves_unrelated_drafts_unsent_and_dirty() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("pole_neg", ControlValue::Text("moody".into()));
        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.set_value("legacy", ControlValue::Text("legacy draft".into()));

        state.submit(Some("apply_search".into()));
        let submit = state.take_pending_submit().unwrap();
        assert_eq!(submit.values["query"], ControlValue::Text("sunlit".into()));
        assert_eq!(
            submit.values["legacy"],
            ControlValue::Text("legacy draft".into())
        );
        assert_eq!(submit.values["pole_neg"], ControlValue::Text("dark".into()));
        assert!(state.is_edited("pole_neg"));
        assert!(!state.is_edited("query"));
        assert!(!state.is_edited("legacy"));
        assert!(state.has_dirty_scope(Some("apply_axes")));
        assert!(!state.has_dirty_scope(Some("apply_search")));
    }

    #[test]
    fn immediate_widget_submit_preserves_named_dirty_scopes() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("pole_neg", ControlValue::Text("moody".into()));
        state.set_value("query", ControlValue::Text("sunlit".into()));

        state.set_value("search_mode", ControlValue::Text("filter".into()));
        let submit = state.take_pending_submit().unwrap();
        assert_eq!(submit.activated.as_deref(), Some("search_mode"));
        assert_eq!(
            submit.values["search_mode"],
            ControlValue::Text("filter".into())
        );
        assert_eq!(submit.values["pole_neg"], ControlValue::Text("dark".into()));
        assert_eq!(submit.values["query"], ControlValue::Text("".into()));
        assert!(state.is_edited("pole_neg"));
        assert!(state.is_edited("query"));
    }

    #[test]
    fn rejection_and_request_error_restore_submitted_drafts_unless_clear_drafts() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("query", ControlValue::Text("bad query".into()));
        state.submit(Some("apply_search".into()));
        let seq = state.take_pending_submit().unwrap().seq;

        // Transport failure restores the draft and keeps the server value.
        state.fail_submit(seq, "timeout");
        assert!(state.is_edited("query"));
        assert_eq!(
            state.value("query"),
            Some(&ControlValue::Text("bad query".into()))
        );
        assert_eq!(
            state.committed_values().get("query"),
            Some(&ControlValue::Text("".into()))
        );

        // Server validation rejection preserves draft when clear_drafts is false.
        state.submit(Some("apply_search".into()));
        let seq = state.take_pending_submit().unwrap().seq;
        let mut rejected = scoped_v2_panel();
        rejected.error = Some("unknown query".into());
        state.apply_submit_response(seq, rejected, 0, 0);
        assert!(state.is_edited("query"));
        assert_eq!(
            state.value("query"),
            Some(&ControlValue::Text("bad query".into()))
        );

        // When clear_drafts is true, the rejected scope's drafts are discarded.
        state.submit(Some("apply_search".into()));
        let seq = state.take_pending_submit().unwrap().seq;
        let mut cleared = scoped_v2_panel();
        cleared.error = Some("reset".into());
        cleared.clear_drafts = true;
        state.apply_submit_response(seq, cleared, 0, 0);
        assert!(!state.is_edited("query"));
        assert_eq!(state.value("query"), Some(&ControlValue::Text("".into())));
    }

    #[test]
    fn local_swap_action_and_discard_scope_operate_without_server_round_trip() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.apply_local_action("swap_poles");
        assert!(state.take_pending_submit().is_none());
        assert_eq!(
            state.value("pole_neg"),
            Some(&ControlValue::Text("bright".into()))
        );
        assert_eq!(
            state.value("pole_pos"),
            Some(&ControlValue::Text("dark".into()))
        );
        assert!(state.has_dirty_scope(Some("apply_axes")));

        state.discard_scope(Some("apply_axes"));
        assert!(!state.has_dirty_scope(Some("apply_axes")));
        assert_eq!(
            state.value("pole_neg"),
            Some(&ControlValue::Text("dark".into()))
        );
    }

    #[test]
    fn segmented_widget_dropdown_lists_and_selects_options() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        assert_eq!(control_widget_value(&state, "search_mode"), "HIGHLIGHT");

        state.toggle_dropdown("search_mode");
        assert!(state.dropdown_active());
        assert_eq!(state.filtered_options().len(), 5);
        state.select_dropdown_option(1);
        assert_eq!(
            state.value("search_mode"),
            Some(&ControlValue::Text("filter".into()))
        );
        assert_eq!(
            state.take_pending_submit().unwrap().activated.as_deref(),
            Some("search_mode")
        );
    }

    #[test]
    fn queued_submits_preserve_earlier_in_flight_scope_on_request_error() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("pole_neg", ControlValue::Text("moody".into()));
        state.submit(Some("apply_axes".into()));
        let _first = state.take_pending_submit().unwrap();

        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.submit(Some("apply_search".into()));
        let second = state.take_pending_submit().unwrap();

        state.fail_submit(second.seq, "timeout");
        assert!(state.has_dirty_scope(Some("apply_axes")));
        assert!(state.has_dirty_scope(Some("apply_search")));
        assert_eq!(
            state.value("pole_neg"),
            Some(&ControlValue::Text("moody".into()))
        );
        assert_eq!(
            state.value("query"),
            Some(&ControlValue::Text("sunlit".into()))
        );
    }

    #[test]
    fn section_level_error_is_surfaced_by_panel_error_and_stats_text() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.submit(Some("apply_search".into()));
        let seq = state.take_pending_submit().unwrap().seq;

        let mut rejected = scoped_v2_panel();
        let ControlWidget::Sections { sections, .. } = &mut rejected.widgets[0] else {
            panic!("expected sections widget");
        };
        sections[1].error = Some("Search rejected".into());
        state.apply_submit_response(seq, rejected, 0, 0);

        assert!(state.has_dirty_scope(Some("apply_search")));
        assert_eq!(state.error(), Some("Search rejected"));
        assert!(control_stats_text(&state).contains("Search rejected"));
    }

    /// `scoped_v2_panel` with server values replaced.
    fn panel_with(values: &[(&str, &str)]) -> ControlPanel {
        let mut panel = scoped_v2_panel();
        fn set(widgets: &mut [ControlWidget], id: &str, text: &str) {
            for widget in widgets {
                match widget {
                    ControlWidget::Text { id: own, value, .. } if own == id => {
                        *value = text.into();
                    }
                    ControlWidget::Sections { sections, .. } => {
                        for section in sections {
                            set(&mut section.children, id, text);
                        }
                    }
                    _ => {}
                }
            }
        }
        for (id, text) in values {
            set(&mut panel.widgets, id, text);
        }
        panel
    }

    fn text(value: &str) -> ControlValue {
        ControlValue::Text(value.into())
    }

    #[test]
    fn an_answer_settles_only_its_own_submit_and_earlier_ones() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("pole_neg", ControlValue::Text("moody".into()));
        state.submit(Some("apply_axes".into()));
        let first = state.take_pending_submit().unwrap();
        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.submit(Some("apply_search".into()));
        let second = state.take_pending_submit().unwrap();
        assert!(second.seq > first.seq);
        // The later submit re-sends the unanswered earlier value.
        assert_eq!(
            second.values["pole_neg"],
            ControlValue::Text("moody".into())
        );

        // The first answer lands with only the first submit applied.
        state.apply_submit_response(first.seq, panel_with(&[("pole_neg", "moody")]), 0, 0);
        assert_eq!(state.value("query"), Some(&text("sunlit")));

        // The second never arrives: its edit comes back as a draft.
        state.fail_submit(second.seq, "timeout");
        assert_eq!(state.value("query"), Some(&text("sunlit")));
        assert!(state.has_dirty_scope(Some("apply_search")));
        assert!(!state.has_dirty_scope(Some("apply_axes")));
    }

    #[test]
    fn rejecting_a_resubmitted_control_restores_the_newest_value() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("query", ControlValue::Text("first".into()));
        state.submit(Some("apply_search".into()));
        let first = state.take_pending_submit().unwrap();
        state.set_value("query", ControlValue::Text("second".into()));
        state.submit(Some("apply_search".into()));
        let second = state.take_pending_submit().unwrap();

        state.apply_submit_response(first.seq, panel_with(&[("query", "first")]), 0, 0);
        assert_eq!(state.value("query"), Some(&text("second")));

        let mut rejected = panel_with(&[("query", "first")]);
        rejected.error = Some("no results".into());
        state.apply_submit_response(second.seq, rejected, 0, 0);
        assert_eq!(state.value("query"), Some(&text("second")));
        assert!(state.is_edited("query"));
    }

    #[test]
    fn a_later_accepted_submit_is_not_left_dirty_by_an_earlier_failure() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("pole_neg", ControlValue::Text("moody".into()));
        state.submit(Some("apply_axes".into()));
        let first = state.take_pending_submit().unwrap();
        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.submit(Some("apply_search".into()));
        let second = state.take_pending_submit().unwrap();

        // The first times out: its edit is a draft again, whatever comes of
        // the second.
        state.fail_submit(first.seq, "timeout");
        assert!(state.has_dirty_scope(Some("apply_axes")));
        assert_eq!(state.value("pole_neg"), Some(&text("moody")));

        // This server read every value the second sent, the first's included.

        state.apply_submit_response(
            second.seq,
            panel_with(&[("pole_neg", "moody"), ("query", "sunlit")]),
            0,
            0,
        );
        assert!(!state.has_dirty_scope(Some("apply_axes")));
        assert!(!state.has_dirty_scope(Some("apply_search")));
        assert!(!state.is_edited("query"));
    }

    #[test]
    fn a_pushed_panel_keeps_unanswered_values_visible() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.submit(Some("apply_search".into()));
        let submit = state.take_pending_submit().unwrap();

        state.apply_panel(scoped_v2_panel(), 0, 0);
        assert_eq!(state.value("query"), Some(&text("sunlit")));
        assert_eq!(state.committed_values().get("query"), Some(&text("")));

        // Accepted: shown until the server's next panel says otherwise.
        state.acknowledge_submit(submit.seq);
        assert_eq!(state.value("query"), Some(&text("sunlit")));
        state.apply_panel(panel_with(&[("query", "normalized")]), 0, 0);
        assert_eq!(state.value("query"), Some(&text("normalized")));
    }

    #[test]
    fn an_accept_without_a_panel_keeps_sending_the_accepted_value() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("pole_neg", ControlValue::Text("moody".into()));
        state.submit(Some("apply_axes".into()));
        let first = state.take_pending_submit().unwrap();

        // The session accepts before its stream pushes the new panel.
        state.acknowledge_submit(first.seq);
        assert_eq!(state.value("pole_neg"), Some(&text("moody")));
        assert!(!state.has_dirty_scope(Some("apply_axes")));

        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.submit(Some("apply_search".into()));
        let second = state.take_pending_submit().unwrap();
        assert_eq!(second.values["pole_neg"], text("moody"));
    }

    #[test]
    fn a_session_rejection_restores_drafts_unless_told_to_clear_them() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("query", ControlValue::Text("bad".into()));
        state.submit(Some("apply_search".into()));
        let seq = state.take_pending_submit().unwrap().seq;
        state.reject_submit(seq, "no results", false);
        assert_eq!(state.value("query"), Some(&text("bad")));
        assert!(state.has_dirty_scope(Some("apply_search")));
        assert_eq!(state.error(), Some("no results"));

        state.submit(Some("apply_search".into()));
        let seq = state.take_pending_submit().unwrap().seq;
        state.reject_submit(seq, "reset", true);
        assert_eq!(state.value("query"), Some(&text("")));
        assert!(!state.has_dirty_scope(Some("apply_search")));
    }

    #[test]
    fn an_abandoned_submit_comes_back_as_a_discardable_draft() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.submit(Some("apply_search".into()));
        let seq = state.take_pending_submit().unwrap().seq;

        state.abandon_submit(seq);
        assert!(state.has_dirty_scope(Some("apply_search")));
        assert_eq!(state.error(), None);
        state.discard_scope(Some("apply_search"));
        assert_eq!(state.value("query"), Some(&text("")));
        // A later server value is no longer masked.
        state.apply_panel(panel_with(&[("query", "server")]), 0, 0);
        assert_eq!(state.value("query"), Some(&text("server")));
    }

    #[test]
    fn a_restored_submit_does_not_dirty_a_scope_edited_back_to_the_server_value() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("query", ControlValue::Text("sunlit".into()));
        state.submit(Some("apply_search".into()));
        let seq = state.take_pending_submit().unwrap().seq;
        state.set_value("query", ControlValue::Text("".into()));

        state.fail_submit(seq, "timeout");
        assert_eq!(state.value("query"), Some(&text("")));
        assert!(!state.has_dirty_scope(Some("apply_search")));
    }

    #[test]
    fn a_pushed_panel_matching_a_draft_keeps_it() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("query", ControlValue::Text("sunlit".into()));
        // The server happens to report the draft's value, then changes again.
        state.apply_panel(panel_with(&[("query", "sunlit")]), 0, 0);
        state.apply_panel(panel_with(&[("query", "other")]), 0, 0);
        assert_eq!(state.value("query"), Some(&text("sunlit")));
    }

    #[test]
    fn a_rejection_leaves_an_accepted_submit_awaiting_its_stream_report() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("pole_neg", ControlValue::Text("moody".into()));
        state.submit(Some("apply_axes".into()));
        let accepted = state.take_pending_submit().unwrap().seq;
        state.mark_submit_accepted(accepted);

        state.set_value("query", ControlValue::Text("bad".into()));
        state.submit(Some("apply_search".into()));
        let rejected = state.take_pending_submit().unwrap().seq;
        state.reject_submit(rejected, "reset", true);
        assert_eq!(state.value("pole_neg"), Some(&text("moody")));
        state.fail_submit(rejected, "timeout");
        state.abandon_submit(rejected);
        assert_eq!(state.value("pole_neg"), Some(&text("moody")));
        assert!(!state.has_dirty_scope(Some("apply_axes")));

        state.apply_panel(panel_with(&[("pole_neg", "moody")]), 0, 0);
        state.settle_applied_submits(accepted);
        assert_eq!(state.value("pole_neg"), Some(&text("moody")));
        assert!(!state.is_edited("pole_neg"));
    }

    #[test]
    fn deferred_rejection_restores_only_the_named_accepted_submit() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.set_value("pole_neg", text("moody"));
        state.submit(Some("apply_axes".into()));
        let first = state.take_pending_submit().unwrap().seq;
        state.mark_submit_accepted(first);

        state.set_value("query", text("bad"));
        state.submit(Some("apply_search".into()));
        let rejected = state.take_pending_submit().unwrap().seq;
        state.mark_submit_accepted(rejected);
        state.reject_deferred_submit(rejected, "Rejected search".into(), false);

        assert_eq!(state.value("pole_neg"), Some(&text("moody")));
        assert!(!state.has_dirty_scope(Some("apply_axes")));
        assert!(state.has_dirty_scope(Some("apply_search")));
        assert_eq!(state.last_error.as_deref(), Some("Rejected search"));
        assert!(state
            .in_flight_drafts
            .iter()
            .all(|entry| entry.seq == first));
    }

    #[test]
    fn applying_a_scope_sends_text_still_being_typed_in_it() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.focus_text("query");
        for character in "moon".chars() {
            state.push_filter_char(character);
        }
        state.submit(Some("apply_search".into()));
        let submit = state.take_pending_submit().unwrap();
        assert_eq!(submit.values["query"], text("moon"));
        assert_eq!(state.value("query"), Some(&text("moon")));
    }

    #[test]
    fn typing_in_one_scope_is_not_sent_by_another_scopes_action() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.focus_text("query");
        state.push_filter_char('m');
        state.submit(Some("apply_axes".into()));
        let submit = state.take_pending_submit().unwrap();
        assert_eq!(submit.values["query"], text(""));
    }

    #[test]
    fn submitted_values_leave_out_unapplied_drafts() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.apply_local_action("swap_poles");
        assert_eq!(state.value("pole_neg"), Some(&text("bright")));
        assert_eq!(state.submitted_values()["pole_neg"], text("dark"));
    }

    #[test]
    fn swap_values_ignores_controls_in_different_submit_scopes() {
        let mut panel = scoped_v2_panel();
        panel.widgets.push(ControlWidget::LocalAction {
            id: "cross_swap".into(),
            label: "Cross swap".into(),
            icon: None,
            action: LocalActionKind::SwapValues {
                first: "pole_neg".into(),
                second: "query".into(),
            },
            disabled: false,
        });
        let mut state = ControlPanelState::default();
        state.apply_panel(panel, 0, 0);
        state.apply_local_action("cross_swap");
        assert_eq!(
            state.value("pole_neg"),
            Some(&ControlValue::Text("dark".into()))
        );
        assert_eq!(state.value("query"), Some(&ControlValue::Text("".into())));
    }

    /// A panel of live text fields outside any submit scope, with a swap key,
    /// a choice and a button beside them.
    fn live_panel(mode: &str) -> ControlPanel {
        serde_json::from_str(&format!(
            r#"{{"revision": 1, "widgets": [{{"kind": "sections", "id": "bays", "sections": [
                {{"id": "axes", "label": "Axes", "children": [
                    {{"kind": "text", "id": "neg", "label": "Neg", "value": "dark",
                      "submits": true, "commit_mode": "{mode}"}},
                    {{"kind": "text", "id": "pos", "label": "Pos", "value": "bright",
                      "submits": true, "commit_mode": "{mode}"}},
                    {{"kind": "local_action", "id": "swap", "label": "Swap", "action":
                      {{"kind": "swap_values", "first": "neg", "second": "pos"}}}},
                    {{"kind": "select", "id": "source", "label": "Source", "value": "a",
                      "options": [{{"value": "a", "label": "A"}}, {{"value": "b", "label": "B"}}],
                      "submits": true}},
                    {{"kind": "button", "id": "refit", "label": "Refit", "submits": true}}
                ]}}]}}]}}"#
        ))
        .expect("test panel parses")
    }

    fn live_state(mode: &str) -> ControlPanelState {
        let mut state = ControlPanelState::default();
        state.apply_panel(live_panel(mode), 0, 0);
        state
    }

    fn type_text(state: &mut ControlPanelState, typed: &str) {
        for character in typed.chars() {
            state.push_filter_char(character);
        }
    }

    fn typing_in(control_id: &str) -> FocusOwner {
        FocusOwner::TextField(control_id.to_owned())
    }

    /// The next queued submit, as its activated control and one value of it.
    fn next_submit(
        state: &mut ControlPanelState,
        control_id: &str,
    ) -> Option<(Option<String>, String)> {
        state
            .take_pending_submit()
            .map(|submit| (submit.activated, submit.values[control_id].as_text()))
    }

    fn sent(activated: &str, value: &str) -> Option<(Option<String>, String)> {
        Some((Some(activated.to_owned()), value.to_owned()))
    }

    /// Runs the button system on `state` for one frame with a left click,
    /// landing on the button of `target` if any.
    fn click(state: &mut ControlPanelState, target: Option<(&str, ControlAction)>) {
        let mut app = App::new();
        let mut mouse = ButtonInput::<MouseButton>::default();
        mouse.press(MouseButton::Left);
        if let Some((control_id, action)) = target {
            app.world_mut().spawn((
                Button,
                Interaction::Pressed,
                ControlWidgetButton {
                    control_id: control_id.to_owned(),
                    action,
                },
            ));
        }
        app.insert_resource(mouse)
            .insert_resource(std::mem::take(state))
            .add_systems(Update, handle_control_buttons);
        app.update();
        *state = app
            .world_mut()
            .remove_resource::<ControlPanelState>()
            .expect("state");
    }

    #[test]
    fn an_enter_field_commits_on_enter_alone() {
        // A mode this viewer does not know falls back to Enter.
        for mode in ["enter", "from_the_future"] {
            let leave: [fn(&mut ControlPanelState); 5] = [
                |state| state.clear_focus(),
                |state| state.focus_text("pos"),
                |state| state.toggle_dropdown("source"),
                |state| state.press_key(&Key::Tab),
                |state| {
                    state.pill_expanded = true;
                    state.toggle_pill();
                },
            ];
            for leave in leave {
                let mut state = live_state(mode);
                state.focus_text("neg");
                type_text(&mut state, "er");
                state.tick_text_idle(10.0);
                assert_eq!(state.focus(), &typing_in("neg"));
                leave(&mut state);
                assert_ne!(state.focus(), &typing_in("neg"));
                assert_eq!(state.value("neg"), Some(&text("dark")));
                assert!(state.take_pending_submit().is_none());
            }

            // Clicks outside the field, in the scene or on a group header,
            // leave the typed text to be finished.
            let mut state = live_state(mode);
            state.focus_text("neg");
            state.press_key(&Key::Character("er".into()));
            click(&mut state, None);
            click(&mut state, Some(("axes", ControlAction::ToggleGroup)));
            assert_eq!(state.focus(), &typing_in("neg"));
            assert_eq!(control_widget_value(&state, "neg"), "darker");
            assert!(state.take_pending_submit().is_none());
            state.press_key(&Key::Enter);
            assert!(!state.input_focused());
            assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darker"));
        }
    }

    #[test]
    fn applying_still_takes_text_typed_into_an_enter_field() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.focus_text("query");
        type_text(&mut state, "moon");
        let apply = ("apply_search", ControlAction::Activate);
        click(&mut state, Some(apply));
        assert_eq!(
            next_submit(&mut state, "query"),
            sent("apply_search", "moon")
        );
        assert!(!state.input_focused());
    }

    #[test]
    fn a_blur_field_commits_whenever_focus_leaves_it() {
        type Leave = fn(&mut ControlPanelState);
        let leave: [(Leave, FocusOwner); 7] = [
            (|state| state.focus_text("pos"), typing_in("pos")),
            (
                |state| state.toggle_dropdown("source"),
                FocusOwner::Dropdown("source".to_owned()),
            ),
            (|state| state.press_key(&Key::Tab), FocusOwner::None),
            (|state| state.press_key(&Key::Enter), FocusOwner::None),
            // A click on no button at all, such as in the scene, or on one
            // that does not submit.
            (|state| click(state, None), FocusOwner::None),
            (
                |state| click(state, Some(("axes", ControlAction::ToggleGroup))),
                FocusOwner::None,
            ),
            (
                |state| {
                    state.pill_expanded = true;
                    state.toggle_pill();
                },
                FocusOwner::None,
            ),
        ];
        for mode in ["blur", "blur_or_idle", "keypress"] {
            for (leave, focus) in &leave {
                let mut state = live_state(mode);
                state.focus_text("neg");
                type_text(&mut state, "er");
                if mode != "keypress" {
                    assert!(state.take_pending_submit().is_none(), "typing alone waits");
                }
                leave(&mut state);
                assert_eq!(state.focus(), focus);
                assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darker"));
                assert!(state.take_pending_submit().is_none());

                // Leaving a field that was not edited sends nothing.
                state.clear_focus();
                state.focus_text("neg");
                leave(&mut state);
                assert!(state.take_pending_submit().is_none());
            }
        }

        let mut state = live_state("blur");
        state.focus_text("neg");
        type_text(&mut state, "er");
        state.tick_text_idle(10.0);
        assert!(state.take_pending_submit().is_none(), "a pause is no blur");
        state.clear_focus();
        assert!(state.take_pending_submit().is_none(), "Escape cancels");
        assert_eq!(state.value("neg"), Some(&text("dark")));
    }

    /// The server applies only the activated control's scope, so the text and
    /// the press each need their own submit.
    #[test]
    fn a_press_that_blurs_a_field_sends_the_text_before_its_own_submit() {
        for (control_id, action) in [
            ("source", ControlAction::SelectOption(1)),
            ("refit", ControlAction::Activate),
        ] {
            let mut state = live_state("blur");
            state.focus_text("neg");
            type_text(&mut state, "er");
            click(&mut state, Some((control_id, action)));
            assert!(!state.input_focused());
            assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darker"));
            assert_eq!(next_submit(&mut state, "neg"), sent(control_id, "darker"));
            assert!(state.take_pending_submit().is_none());
        }
    }

    #[test]
    fn clicking_another_field_commits_and_moves_typing_there() {
        let mut state = live_state("blur");
        state.focus_text("neg");
        type_text(&mut state, "er");
        let other = ("pos", ControlAction::FocusText);
        click(&mut state, Some(other));
        assert_eq!(state.focus(), &typing_in("pos"));
        assert_eq!(control_widget_value(&state, "pos"), "bright");
        assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darker"));

        let same = ("pos", ControlAction::FocusText);
        click(&mut state, Some(same));
        assert_eq!(
            state.focus(),
            &typing_in("pos"),
            "clicking inside the focused field keeps typing so caret placement and double-click work"
        );
    }

    #[test]
    fn a_blurred_scoped_field_applies_its_scope_or_stays_a_draft() {
        for submit_on_enter in [true, false] {
            let mut panel = scoped_v2_panel();
            let Some(ControlWidget::Sections { sections, .. }) = panel.widgets.first_mut() else {
                panic!("test panel starts with sections");
            };
            let ControlWidget::Text {
                commit_mode,
                submit_on_enter: applies,
                ..
            } = &mut sections[1].children[0]
            else {
                panic!("the search section starts with its query");
            };
            *commit_mode = TextCommitMode::BlurOrIdle;
            *applies = submit_on_enter;
            let mut state = ControlPanelState::default();
            state.apply_panel(panel, 0, 0);

            let expected = |value| submit_on_enter.then(|| sent("apply_search", value).unwrap());
            state.focus_text("query");
            type_text(&mut state, "moon");
            state.tick_text_idle(TEXT_IDLE_COMMIT_SECS);
            assert_eq!(next_submit(&mut state, "query"), expected("moon"));
            assert_eq!(state.focus(), &typing_in("query"));
            type_text(&mut state, "s");
            state.blur_text();
            assert_eq!(next_submit(&mut state, "query"), expected("moons"));
            assert_eq!(state.value("query"), Some(&text("moons")));
            assert_eq!(
                state.has_dirty_scope(Some("apply_search")),
                !submit_on_enter
            );

            // Discarding the scope must not commit what is being typed first.
            state.focus_text("query");
            type_text(&mut state, "!");
            let discard = ("apply_search", ControlAction::DiscardScope);
            click(&mut state, Some(discard));
            assert!(!state.input_focused());
            assert!(state.take_pending_submit().is_none());
            assert!(!state.has_dirty_scope(Some("apply_search")));
        }
    }

    #[test]
    fn a_typing_pause_commits_without_interrupting_typing() {
        let mut state = live_state("blur_or_idle");
        state.focus_text("neg");
        state.tick_text_idle(10.0);
        assert!(state.take_pending_submit().is_none(), "nothing was typed");

        type_text(&mut state, "e");
        state.tick_text_idle(TEXT_IDLE_COMMIT_SECS * 0.8);
        type_text(&mut state, "r");
        state.tick_text_idle(TEXT_IDLE_COMMIT_SECS * 0.8);
        assert!(state.take_pending_submit().is_none(), "typing restarts it");
        state.tick_text_idle(TEXT_IDLE_COMMIT_SECS * 0.8);
        let submit = state.take_pending_submit().expect("the pause commits");
        assert_eq!(submit.activated.as_deref(), Some("neg"));
        assert_eq!(submit.values["neg"], text("darker"));
        assert_eq!(state.focus(), &typing_in("neg"));
        assert_eq!(control_widget_value(&state, "neg"), "darker");

        state.tick_text_idle(10.0);
        assert!(state.take_pending_submit().is_none(), "sent once");

        // The answer arrives while typing goes on, with the text as the
        // server normalized it.
        type_text(&mut state, " red");
        let mut answer = live_panel("blur_or_idle");
        let Some(ControlWidget::Sections { sections, .. }) = answer.widgets.first_mut() else {
            panic!("test panel starts with sections");
        };
        let ControlWidget::Text { value, .. } = &mut sections[0].children[0] else {
            panic!("the section starts with a text field");
        };
        *value = "Darker".to_owned();
        answer.revision += 1;
        state.apply_submit_response(submit.seq, answer, 0, 0);
        assert_eq!(state.focus(), &typing_in("neg"));
        assert_eq!(control_widget_value(&state, "neg"), "darker red");
        assert!(state.take_pending_submit().is_none());

        state.blur_text();
        assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darker red"));

        // Undoing an edit leaves nothing to commit.
        state.focus_text("neg");
        type_text(&mut state, "!");
        state.pop_filter_char();
        state.tick_text_idle(10.0);
        state.blur_text();
        assert!(state.take_pending_submit().is_none());

        // Escape keeps what a pause committed and drops the rest.
        state.focus_text("neg");
        type_text(&mut state, "!");
        state.tick_text_idle(10.0);
        type_text(&mut state, "?");
        state.clear_focus();
        assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darker red!"));
        assert!(state.take_pending_submit().is_none());
        assert_eq!(state.value("neg"), Some(&text("darker red!")));

        // Nothing is left running for a field whose control went away.
        state.focus_text("neg");
        type_text(&mut state, "!");
        state.apply_panel(sample_panel(9), 0, 0);
        assert!(!state.input_focused());
        state.tick_text_idle(10.0);
        assert!(state.take_pending_submit().is_none());
    }

    #[test]
    fn a_rejected_pause_commit_keeps_the_text_being_typed() {
        let mut state = live_state("blur_or_idle");
        state.focus_text("neg");
        type_text(&mut state, "er");
        state.tick_text_idle(TEXT_IDLE_COMMIT_SECS);
        let rejected = state.take_pending_submit().unwrap().seq;
        type_text(&mut state, " red");
        state.reject_submit(rejected, "No such word", false);
        assert_eq!(control_widget_value(&state, "neg"), "darker red");
        state.tick_text_idle(TEXT_IDLE_COMMIT_SECS);
        assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darker red"));
        assert!(!state.is_edited("neg"));
    }

    #[test]
    fn a_keypress_field_commits_every_edit_and_keeps_focus() {
        let mut state = live_state("keypress");
        state.focus_text("neg");
        for (character, shown) in [('e', "darke"), ('r', "darker")] {
            state.push_filter_char(character);
            assert_eq!(next_submit(&mut state, "neg"), sent("neg", shown));
            assert_eq!(state.focus(), &typing_in("neg"));
            assert_eq!(control_widget_value(&state, "neg"), shown);
        }
        state.pop_filter_char();
        assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darke"));
        assert_eq!(state.focus(), &typing_in("neg"));

        // Several edits in one frame are one submit with the newest text.
        type_text(&mut state, "ned");
        assert_eq!(next_submit(&mut state, "neg"), sent("neg", "darkened"));
        assert!(state.take_pending_submit().is_none());

        for _ in 0..20 {
            state.pop_filter_char();
        }
        assert_eq!(next_submit(&mut state, "neg"), sent("neg", ""));
        state.pop_filter_char();
        assert!(state.take_pending_submit().is_none(), "nothing to delete");

        state.clear_focus();
        assert!(!state.input_focused());
        assert!(state.take_pending_submit().is_none());
    }

    #[test]
    fn swapping_live_fields_submits_both_values_together() {
        let swap = || Some(("swap", ControlAction::LocalAction));
        let poles = |submit: &PendingSubmit| {
            (
                submit.values["neg"].as_text(),
                submit.values["pos"].as_text(),
            )
        };

        let mut state = live_state("enter");
        click(&mut state, swap());
        let submit = state.take_pending_submit().expect("a swap submits");
        assert_eq!(submit.activated.as_deref(), Some("swap"));
        assert_eq!(poles(&submit), ("bright".to_owned(), "dark".to_owned()));
        assert!(state.take_pending_submit().is_none());
        assert!(!state.is_edited("neg") && !state.is_edited("pos"));

        // Text being typed into either field swaps along, in every mode.
        for mode in ["enter", "blur", "blur_or_idle", "keypress"] {
            let mut state = live_state(mode);
            state.focus_text("neg");
            type_text(&mut state, "er");
            let _ = state.take_pending_submit();
            click(&mut state, swap());
            assert!(!state.input_focused());
            let submit = state.take_pending_submit().expect("a swap submits");
            assert_eq!(poles(&submit), ("bright".to_owned(), "darker".to_owned()));
        }

        // Typing the other field's value makes the swap a plain commit.
        let mut state = live_state("blur");
        state.focus_text("neg");
        for _ in 0..4 {
            state.pop_filter_char();
        }
        type_text(&mut state, "bright");
        click(&mut state, swap());
        let submit = state.take_pending_submit().expect("the edit submits");
        assert_eq!(poles(&submit), ("bright".to_owned(), "bright".to_owned()));
    }

    /// The controls waiting for the outcome of submit `seq`.
    fn in_flight(state: &ControlPanelState, seq: u64) -> Vec<&str> {
        state
            .in_flight_drafts
            .iter()
            .filter(|entry| entry.seq == seq)
            .map(|entry| entry.control_id.as_str())
            .collect()
    }

    /// `live_panel` with the value of one of its text fields replaced.
    fn live_panel_with(mode: &str, id: &str, text: &str) -> ControlPanel {
        let mut panel = live_panel(mode);
        let Some(ControlWidget::Sections { sections, .. }) = panel.widgets.first_mut() else {
            panic!("test panel starts with sections");
        };
        for widget in &mut sections[0].children {
            match widget {
                ControlWidget::Text { id: own, value, .. } if own == id => *value = text.into(),
                _ => {}
            }
        }
        panel
    }

    #[test]
    fn a_rejected_edit_survives_the_next_controls_success() {
        for deferred in [false, true] {
            let mut state = live_state("blur");
            state.focus_text("neg");
            type_text(&mut state, "x");
            click(&mut state, Some(("source", ControlAction::SelectOption(1))));
            let edit = state.take_pending_submit().unwrap();
            let choice = state.take_pending_submit().unwrap();
            assert_eq!(choice.values["neg"], text("darkx"), "sent for v1 servers");
            assert_eq!(in_flight(&state, edit.seq), ["neg"]);
            assert_eq!(in_flight(&state, choice.seq), ["source"]);

            if deferred {
                state.mark_submit_accepted(choice.seq);
                state.reject_deferred_submit(edit.seq, "No such word".into(), false);
            } else {
                state.reject_submit(edit.seq, "No such word", false);
            }
            assert!(state.is_edited("neg"));
            assert_eq!(state.value("source"), Some(&text("b")));
            state.settle_applied_submits(choice.seq);
            assert_eq!(state.value("neg"), Some(&text("darkx")));
            assert!(state.is_edited("neg"));

            // Nor does a control used after the rejection take the edit along.
            // No panel carried the choice, so it is back to its first value.
            click(&mut state, Some(("source", ControlAction::SelectOption(1))));
            let later = state.take_pending_submit().unwrap();
            assert_eq!(in_flight(&state, later.seq), ["source"]);
            state.settle_applied_submits(later.seq);
            assert_eq!(state.value("neg"), Some(&text("darkx")));
            assert!(state.is_edited("neg"));

            // A server that did read every value settles it.
            state.set_value("source", text("b"));
            let last = state.take_pending_submit().unwrap();
            assert_eq!(last.values["neg"], text("darkx"));
            let answer = live_panel_with("blur", "neg", "darkx");
            state.apply_submit_response(last.seq, answer, 0, 0);
            assert!(!state.is_edited("neg"));
        }
    }

    #[test]
    fn a_later_submit_applied_settles_every_earlier_one() {
        let mut state = live_state("blur");
        state.focus_text("neg");
        type_text(&mut state, "x");
        click(&mut state, Some(("source", ControlAction::SelectOption(1))));
        let edit = state.take_pending_submit().unwrap();
        let choice = state.take_pending_submit().unwrap();
        state.mark_submit_accepted(edit.seq);
        state.mark_submit_accepted(choice.seq);

        state.apply_panel(live_panel_with("blur", "neg", "darkx"), 0, 0);
        state.settle_applied_submits(choice.seq);
        assert!(state.in_flight_drafts.is_empty());
        assert_eq!(state.value("neg"), Some(&text("darkx")));
        assert!(!state.is_edited("neg"));
    }

    /// `live_state` with a third live field beside the two that swap.
    fn swap_beside_another_field() -> ControlPanelState {
        let mut panel = live_panel("blur");
        let Some(ControlWidget::Sections { sections, .. }) = panel.widgets.first_mut() else {
            panic!("test panel starts with sections");
        };
        let mut other = sections[0].children[0].clone();
        if let ControlWidget::Text { id, value, .. } = &mut other {
            *id = "other".into();
            value.clear();
        }
        sections[0].children.push(other);
        let mut state = ControlPanelState::default();
        state.apply_panel(panel, 0, 0);
        state
    }

    #[test]
    fn a_swap_sends_only_its_two_controls_beside_a_rejected_edit() {
        let swap = || Some(("swap", ControlAction::LocalAction));
        let mut state = swap_beside_another_field();
        state.focus_text("other");
        type_text(&mut state, "x");
        click(&mut state, swap());
        let edit = state.take_pending_submit().unwrap();
        let swapped = state.take_pending_submit().unwrap();
        assert_eq!(edit.activated.as_deref(), Some("other"));
        assert_eq!(swapped.activated.as_deref(), Some("swap"));
        assert_eq!(in_flight(&state, swapped.seq), ["neg", "pos"]);

        state.reject_submit(edit.seq, "No such word", false);
        assert_eq!(state.value("other"), Some(&text("x")));
        assert_eq!(in_flight(&state, swapped.seq), ["neg", "pos"]);

        // A swap made after the rejection leaves the rejected edit out too.
        click(&mut state, swap());
        let again = state.take_pending_submit().unwrap();
        assert_eq!(again.values["other"], text(""));
        assert_eq!(in_flight(&state, again.seq), ["neg", "pos"]);
        assert_eq!(
            (&again.values["neg"], &again.values["pos"]),
            (&text("dark"), &text("bright"))
        );
        state.settle_applied_submits(again.seq);
        assert!(state.in_flight_drafts.is_empty());
        assert_eq!(state.value("other"), Some(&text("x")));
        assert!(state.is_edited("other"));
    }

    #[test]
    fn a_swap_follows_a_commit_still_in_flight() {
        for mode in ["blur_or_idle", "keypress"] {
            let mut state = live_state(mode);
            state.focus_text("neg");
            type_text(&mut state, "er");
            state.tick_text_idle(TEXT_IDLE_COMMIT_SECS);
            let typed = state.take_pending_submit().unwrap();
            assert_eq!(typed.activated.as_deref(), Some("neg"));
            assert_eq!(typed.values["neg"], text("darker"));

            click(&mut state, Some(("swap", ControlAction::LocalAction)));
            let swapped = state.take_pending_submit().unwrap();
            assert!(swapped.seq > typed.seq);
            assert_eq!(swapped.activated.as_deref(), Some("swap"));
            assert_eq!(swapped.values["neg"], text("bright"));
            assert_eq!(swapped.values["pos"], text("darker"));

            // Whatever becomes of the commit, the swapped poles stand.
            state.reject_submit(typed.seq, "No such word", false);
            assert_eq!(state.value("neg"), Some(&text("bright")));
            assert_eq!(state.value("pos"), Some(&text("darker")));
            assert!(!state.is_edited("neg"));
        }
    }

    #[test]
    fn an_unedited_focused_field_follows_the_server() {
        for mode in ["enter", "blur", "blur_or_idle", "keypress"] {
            let mut state = live_state(mode);
            state.focus_text("neg");
            state.apply_panel(live_panel_with(mode, "neg", "gloomy"), 0, 0);
            assert_eq!(control_widget_value(&state, "neg"), "gloomy");
            state.press_key(&Key::Enter);
            assert!(state.take_pending_submit().is_none());
            assert_eq!(state.value("neg"), Some(&text("gloomy")));
        }

        // Text typed since stays, and typing the new value is no edit.
        let mut state = live_state("blur");
        state.focus_text("neg");
        type_text(&mut state, "er");
        state.apply_panel(live_panel_with("blur", "neg", "darke"), 0, 0);
        assert_eq!(control_widget_value(&state, "neg"), "darker");
        state.pop_filter_char();
        state.blur_text();
        assert!(state.take_pending_submit().is_none());
    }

    #[test]
    fn a_trimmed_answer_keeps_the_space_before_the_next_word() {
        let mut state = live_state("blur_or_idle");
        state.focus_text("neg");
        type_text(&mut state, "er ");
        state.tick_text_idle(TEXT_IDLE_COMMIT_SECS);
        let seq = state.take_pending_submit().unwrap().seq;
        let answer = live_panel_with("blur_or_idle", "neg", "darker");
        state.apply_submit_response(seq, answer.clone(), 0, 0);
        state.apply_panel(answer, 0, 0);
        type_text(&mut state, "red");
        assert_eq!(control_widget_value(&state, "neg"), "darker red");
    }

    #[test]
    fn a_cleared_rejection_resets_the_focused_field_unless_edited_since() {
        for deferred in [false, true] {
            for edited in [false, true] {
                let mut state = live_state("blur_or_idle");
                state.focus_text("neg");
                type_text(&mut state, "er");
                state.tick_text_idle(TEXT_IDLE_COMMIT_SECS);
                let seq = state.take_pending_submit().unwrap().seq;
                if edited {
                    type_text(&mut state, "!");
                }
                if deferred {
                    state.mark_submit_accepted(seq);
                    state.reject_deferred_submit(seq, "No such word".into(), true);
                } else {
                    state.reject_submit(seq, "No such word", true);
                }
                assert_eq!(state.value("neg"), Some(&text("dark")));
                let shown = if edited { "darker!" } else { "dark" };
                assert_eq!(control_widget_value(&state, "neg"), shown);
                state.press_key(&Key::Enter);
                let expected = edited.then(|| sent("neg", "darker!").unwrap());
                assert_eq!(next_submit(&mut state, "neg"), expected);
            }
        }
    }

    #[test]
    fn rapid_keypress_edits_leave_one_submit_in_flight() {
        let mut state = live_state("keypress");
        state.focus_text("neg");
        let mut queue = VecDeque::new();
        for cycle in 0..1000 {
            state.push_filter_char('x');
            state.pop_filter_char();
            // The loader drains some edits into its own queue and not others.
            if cycle % 3 == 0 {
                state.drain_pending_submits(&mut queue);
            }
            assert!(state.in_flight_drafts.len() <= 2);
        }
        type_text(&mut state, "er");
        state.drain_pending_submits(&mut queue);
        assert_eq!(queue.len(), 1);
        assert_eq!(queue[0].values["neg"], text("darker"));
        assert_eq!(state.in_flight_drafts.len(), 1);
        assert_eq!(in_flight(&state, queue[0].seq), ["neg"]);
    }

    #[test]
    fn a_replaced_submit_hands_its_other_edits_to_the_newer_one() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        let mut queue = VecDeque::new();
        for (control_id, value) in [("pole_neg", "moody"), ("pole_pos", "sunny")] {
            state.set_value(control_id, text(value));
            state.submit(Some("apply_axes".into()));
            state.drain_pending_submits(&mut queue);
        }
        let [submit] = queue.make_contiguous() else {
            panic!("one press replaces the other");
        };
        assert_eq!(submit.values["pole_neg"], text("moody"));
        assert_eq!(in_flight(&state, submit.seq), ["pole_neg", "pole_pos"]);

        state.reject_deferred_submit(submit.seq, "No such word".into(), false);
        assert!(state.in_flight_drafts.is_empty());
        assert!(state.is_edited("pole_neg") && state.is_edited("pole_pos"));
    }

    #[test]
    fn swapping_scoped_drafts_waits_for_the_action_and_takes_typed_text() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.focus_text("pole_neg");
        type_text(&mut state, "er");
        let swap = ("swap_poles", ControlAction::LocalAction);
        click(&mut state, Some(swap));
        assert!(state.take_pending_submit().is_none());
        assert_eq!(state.value("pole_neg"), Some(&text("bright")));
        assert_eq!(state.value("pole_pos"), Some(&text("darker")));
        assert_eq!(state.staged_count("apply_axes"), 2);
    }

    #[test]
    fn the_idle_system_commits_on_the_frame_clock() {
        use std::time::Duration;

        let mut state = live_state("blur_or_idle");
        state.focus_text("neg");
        type_text(&mut state, "er");
        let mut app = App::new();
        app.insert_resource(state)
            .init_resource::<Time>()
            .add_systems(Update, tick_control_text_idle);
        let mut frames = 0;
        let submit = loop {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_millis(100));
            app.update();
            frames += 1;
            let mut state = app.world_mut().resource_mut::<ControlPanelState>();
            if let Some(submit) = state.take_pending_submit() {
                break submit;
            }
            assert!(frames < 20, "the pause never ended");
        };
        assert_eq!(frames, 6);
        assert_eq!(submit.values["neg"], text("darker"));
    }

    #[test]
    fn staged_count_follows_drafts_and_typing() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        assert_eq!(state.staged_count("apply_axes"), 0);

        state.apply_local_action("swap_poles");
        assert_eq!(state.staged_count("apply_axes"), 2);
        assert_eq!(state.staged_count("apply_search"), 0);

        // Focusing a field stages nothing until its text differs.
        state.focus_text("query");
        assert_eq!(state.staged_count("apply_search"), 0);
        state.push_filter_char('x');
        assert_eq!(state.staged_count("apply_search"), 1);

        state.discard_scope(Some("apply_axes"));
        assert_eq!(state.staged_count("apply_axes"), 0);
    }

    /// A panel with one scoped section holding each stateful widget kind.
    fn visual_panel() -> ControlPanel {
        serde_json::from_str(
            r#"{"revision": 3, "widgets": [{"kind": "sections", "id": "bays", "sections": [
                {"id": "search", "label": "Search", "submit_action": "go",
                 "error": "too slow", "badge": "3 / 14", "children": [
                    {"kind": "segmented", "id": "mode", "label": "", "value": "b",
                     "options": [{"value": "a", "label": "A"}, {"value": "b", "label": "B"}]},
                    {"kind": "toggle", "id": "live", "label": "Live", "value": true},
                    {"kind": "slider", "id": "k", "label": "K", "value": 25, "minimum": 0,
                     "maximum": 100, "step": 1, "submits": false},
                    {"kind": "meter", "id": "m", "label": "M",
                     "segments": [{"label": "half", "fraction": 0.5}]},
                    {"kind": "button", "id": "go", "label": "Go"}
                ]}]}]}"#,
        )
        .expect("test panel parses")
    }

    fn visual_world() -> World {
        use bevy::ecs::system::RunSystemOnce;

        let mut world = World::new();
        let mut state = ControlPanelState::default();
        state.apply_panel(visual_panel(), 0, 0);
        world.insert_resource(state);
        world.spawn((Node::default(), ControlWidgetRoot));
        world
            .run_system_once(rebuild_control_widgets)
            .expect("rebuild runs");
        world.flush();
        refresh_visuals(&mut world);
        world
    }

    fn refresh_visuals(world: &mut World) {
        use bevy::ecs::system::RunSystemOnce;

        world
            .run_system_once(update_control_text)
            .expect("text runs");
        world
            .run_system_once(update_control_panels)
            .expect("panels run");
        world
            .run_system_once(update_control_button_colors)
            .expect("keys run");
    }

    fn panel_display(world: &mut World, id: &str, role: ControlWidgetPanelRole) -> Display {
        let mut panels = world.query::<(&Node, &ControlWidgetPanel)>();
        panels
            .iter(world)
            .find(|(_, panel)| panel.control_id == id && panel.role == role)
            .map(|(node, _)| node.display)
            .expect("panel node spawned")
    }

    fn widget_text_value(world: &mut World, id: &str, role: ControlTextRole) -> String {
        let mut texts = world.query::<(&Text, &ControlWidgetText)>();
        texts
            .iter(world)
            .find(|(_, text)| text.control_id == id && text.role == role)
            .map(|(text, _)| text.0.clone())
            .expect("text node spawned")
    }

    #[test]
    fn widget_visuals_follow_the_panel_state() {
        let mut world = visual_world();

        let mut tracks = world.query::<&HudSegmented>();
        assert_eq!(tracks.single(&world).expect("one track").selected, 1);
        let mut toggles = world.query::<&HudToggle>();
        assert!(toggles.single(&world).expect("one toggle").on);
        let mut displays = world.query::<(&DotMatrix, &ControlWidgetPanel)>();
        let slider = displays
            .iter(&world)
            .find(|(_, panel)| panel.role == ControlWidgetPanelRole::SliderFill)
            .map(|(display, _)| display.marker)
            .expect("slider display");
        assert_eq!(slider, Some(0.25));
        let search = ControlWidgetPanelRole::SectionError;
        assert_eq!(panel_display(&mut world, "search", search), Display::Flex);
        let badge = ControlWidgetPanelRole::SectionBadge;
        assert_eq!(panel_display(&mut world, "search", badge), Display::Flex);
        let staged = ControlWidgetPanelRole::SectionStaged;
        assert_eq!(panel_display(&mut world, "search", staged), Display::None);
        let badge_text = widget_text_value(&mut world, "search", ControlTextRole::SectionBadge);
        assert_eq!(badge_text, "3 / 14");

        {
            let mut state = world.resource_mut::<ControlPanelState>();
            state.set_value("live", ControlValue::Bool(false));
            state.set_value("mode", ControlValue::Text("a".into()));
            state.drag_slider("k", 0.5);
            state.release_slider();
        }
        refresh_visuals(&mut world);

        assert_eq!(tracks.single(&world).expect("one track").selected, 0);
        assert!(!toggles.single(&world).expect("one toggle").on);
        let slider = displays
            .iter(&world)
            .find(|(_, panel)| panel.role == ControlWidgetPanelRole::SliderFill)
            .map(|(display, _)| display.marker)
            .expect("slider display");
        assert_eq!(slider, Some(0.5));
        // The slider does not submit, so its value waits for the action.
        assert_eq!(panel_display(&mut world, "search", staged), Display::Flex);
        let count = widget_text_value(&mut world, "search", ControlTextRole::StagedCount);
        assert_eq!(count, "1 STAGED");
    }

    #[test]
    fn segment_apply_and_discard_keys_act_on_the_panel() {
        use bevy::ecs::system::RunSystemOnce;

        let press = |world: &mut World, control_id: &str, action: ControlAction| {
            world.insert_resource(ButtonInput::<MouseButton>::default());
            let key = world
                .spawn((
                    Button,
                    Interaction::Pressed,
                    ControlWidgetButton {
                        control_id: control_id.to_owned(),
                        action,
                    },
                ))
                .id();
            world
                .run_system_once(handle_control_buttons)
                .expect("system runs");
            world.despawn(key);
        };
        let mut world = World::new();
        let mut state = ControlPanelState::default();
        state.apply_panel(visual_panel(), 0, 0);
        world.insert_resource(state);

        press(&mut world, "mode", ControlAction::SelectOption(0));
        let submit = world
            .resource_mut::<ControlPanelState>()
            .take_pending_submit()
            .expect("a segment submits");
        assert_eq!(submit.activated.as_deref(), Some("mode"));
        assert_eq!(
            submit.values.get("mode"),
            Some(&ControlValue::Text("a".into()))
        );

        world
            .resource_mut::<ControlPanelState>()
            .drag_slider("k", 0.9);
        world.resource_mut::<ControlPanelState>().release_slider();
        press(&mut world, "go", ControlAction::DiscardScope);
        let state = world.resource::<ControlPanelState>();
        assert_eq!(state.staged_count("go"), 0);
        assert_eq!(state.value("k"), Some(&ControlValue::Number(25.0)));

        world
            .resource_mut::<ControlPanelState>()
            .drag_slider("k", 0.9);
        world.resource_mut::<ControlPanelState>().release_slider();
        press(&mut world, "go", ControlAction::Activate);
        let submit = world
            .resource_mut::<ControlPanelState>()
            .take_pending_submit()
            .expect("apply submits the scope");
        assert_eq!(submit.activated.as_deref(), Some("go"));
        assert_eq!(submit.values.get("k"), Some(&ControlValue::Number(90.0)));
    }

    #[test]
    fn meters_spread_segments_over_ramp_tones() {
        use crate::hud_style::MatrixFill;
        use spatial_api::{MeterSegment, MeterTone};

        let segment = |fraction, tone| MeterSegment {
            label: String::new(),
            fraction,
            tone,
        };
        let single = view::meter_display(&[segment(0.62, MeterTone::Primary)]);
        assert!(matches!(single.fill, MatrixFill::Fraction { fraction, .. } if fraction == 0.62));

        let split = view::meter_display(&[
            segment(0.25, MeterTone::Primary),
            segment(0.25, MeterTone::Secondary),
        ]);
        let MatrixFill::Levels(levels) = split.fill else {
            panic!("several segments show as levels");
        };
        let lit = |tone| {
            levels
                .iter()
                .filter(|column| column.level > 0.0 && column.tone == tone)
                .count()
        };
        assert_eq!(lit(0), lit(1));
        assert!(lit(0) > 0);
        assert!(levels.len() <= crate::hud_style::MAX_LEVEL_COLUMNS);
    }

    #[test]
    fn discard_resets_a_field_being_typed_in_its_scope() {
        let mut state = ControlPanelState::default();
        state.apply_panel(scoped_v2_panel(), 0, 0);
        state.focus_text("pole_neg");
        state.push_filter_char('x');
        assert_eq!(state.staged_count("apply_axes"), 1);

        state.discard_scope(Some("apply_axes"));
        assert_eq!(state.staged_count("apply_axes"), 0);
        assert_eq!(control_widget_value(&state, "pole_neg"), "dark");
        state.submit(Some("apply_axes".to_owned()));
        let submit = state.take_pending_submit().expect("apply submits");
        assert_eq!(submit.values.get("pole_neg"), Some(&text("dark")));

        // Typing in another scope survives the discard.
        state.focus_text("query");
        state.push_filter_char('q');
        state.discard_scope(Some("apply_axes"));
        assert_eq!(state.staged_count("apply_search"), 1);
        assert_eq!(control_widget_value(&state, "query"), "q");
    }

    #[test]
    fn a_segment_picks_the_option_the_current_panel_names() {
        use crate::hud_style::HudSegment;

        let mut world = visual_world();
        // A refresh renames option 1 without a structural revision change.
        let mut refreshed = visual_panel();
        let mut walk = refreshed.widgets.iter_mut();
        let Some(ControlWidget::Sections { sections, .. }) = walk.next() else {
            panic!("test panel starts with sections");
        };
        let Some(ControlWidget::Segmented { options, .. }) = sections[0].children.first_mut()
        else {
            panic!("the section starts with the segmented widget");
        };
        options[1].value = "c".to_owned();
        options[1].label = "C".to_owned();
        world
            .resource_mut::<ControlPanelState>()
            .apply_panel(refreshed, 0, 0);
        refresh_visuals(&mut world);
        assert_eq!(
            widget_text_value(&mut world, "mode", ControlTextRole::OptionLabel(1)),
            "C"
        );

        let mut keys = world.query::<(Entity, &ControlWidgetButton, &HudSegment)>();
        let key = keys
            .iter(&world)
            .find(|(_, button, segment)| button.control_id == "mode" && segment.0 == 1)
            .map(|(entity, ..)| entity)
            .expect("segment key spawned");
        world.entity_mut(key).insert(Interaction::Pressed);
        world.insert_resource(ButtonInput::<MouseButton>::default());
        {
            use bevy::ecs::system::RunSystemOnce;
            world
                .run_system_once(handle_control_buttons)
                .expect("system runs");
        }
        let submit = world
            .resource_mut::<ControlPanelState>()
            .take_pending_submit()
            .expect("the segment submits");
        assert_eq!(submit.values.get("mode"), Some(&text("c")));
    }

    /// Two section bays like a widescreen patchbay: axis cards whose poles
    /// sit side by side, beside a search section.
    fn patchbay_panel() -> ControlPanel {
        let axis = |prefix: &str, accent: &str, neg: &str, pos: &str| {
            format!(
                r#"{{"kind": "group", "id": "{prefix}_axis", "label": "{prefix} axis",
                    "style": "card", "accent": "{accent}",
                    "header_widget": {{"kind": "select", "id": "{prefix}_source", "label": "Source",
                        "value": "text", "compact": true,
                        "options": [{{"value": "text", "label": "Text"}}]}},
                    "children": [{{"kind": "row", "id": "{prefix}_poles", "weights": [1, 0, 1],
                        "children": [
                            {{"kind": "text", "id": "{prefix}_neg", "label": "Neg", "value": "{neg}",
                              "prefix": "−", "submits": false}},
                            {{"kind": "local_action", "id": "{prefix}_swap", "label": "Swap",
                              "icon": "swap", "action": {{"kind": "swap_values",
                              "first": "{prefix}_neg", "second": "{prefix}_pos"}}}},
                            {{"kind": "text", "id": "{prefix}_pos", "label": "Pos", "value": "{pos}",
                              "prefix": "+", "submits": false}}]}}]}}"#
            )
        };
        let json = format!(
            r#"{{"revision": 1, "layout_hint": "wide", "widgets": [{{"kind": "sections",
                "id": "bays", "sections": [
                {{"id": "axes", "label": "Axes", "accent": "hardware",
                  "submit_action": "apply_axes",
                  "children": [{}, {}]}},
                {{"id": "search", "label": "Search", "accent": "search", "children": [
                    {{"kind": "slider", "id": "top_k", "label": "Top K", "value": 25,
                      "minimum": 1, "maximum": 50, "step": 1}}]}}]}}]}}"#,
            axis("x", "red", "dark moody", "golden hour glow"),
            axis("y", "green", "illustrative", "photorealistic"),
        );
        serde_json::from_str(&json).expect("patchbay panel parses")
    }

    /// Lay the open panel out with Bevy's own text measurement and layout in
    /// a window of `size`, as the viewer places it in its left column.
    fn laid_out_patchbay(size: UVec2) -> App {
        ui_layout_app(size, patchbay_panel(), |world| {
            world
                .commands()
                .spawn(Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(18.0),
                    left: Val::Px(18.0),
                    width: Val::Px(300.0),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::FlexStart,
                    ..default()
                })
                .with_children(spawn_control_panel_pill);
        })
    }

    /// Lay out the viewer's whole HUD, with `panel` open in the control
    /// panel, in a window of `size`.
    fn laid_out_viewer_ui(size: UVec2, panel: ControlPanel) -> App {
        ui_layout_app(size, panel, |world| {
            crate::spawn_viewer_ui(&mut world.commands());
        })
    }

    /// An app that lays UI out headlessly with Bevy's own text measurement
    /// and layout, in a window and UI camera of `size`, with `panel` open.
    /// `spawn` adds the UI under test.
    fn ui_layout_app(size: UVec2, panel: ControlPanel, spawn: impl FnOnce(&mut World)) -> App {
        use crate::hud_frame::fit_hud_right_column;
        use crate::hud_style::{
            add_embedded_fonts, layout_engraved_labels, style_key_labels, HudTheme,
        };
        use bevy::app::{HierarchyPropagatePlugin, PropagateSet};
        use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
        use bevy::input::mouse::MouseWheel;
        use bevy::text::{
            detect_text_needs_rerender, CosmicFontSystem, Font, SwashCache, TextPipeline,
        };
        use bevy::ui::ui_surface::UiSurface;
        use bevy::ui::update::propagate_ui_target_cameras;
        use bevy::ui::widget::measure_text_system;
        use bevy::ui::{ui_layout_system, ComputedUiRenderTargetInfo, ComputedUiTargetCamera};
        use bevy::window::PrimaryWindow;

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Font>()
            .add_message::<MouseWheel>();
        add_embedded_fonts(&mut app);
        {
            let built_in = Font::try_from_bytes(bevy::text::DEFAULT_FONT_DATA.to_vec())
                .expect("built-in font parses");
            app.world_mut()
                .resource_mut::<Assets<Font>>()
                .insert(Handle::<Font>::default().id(), built_in)
                .expect("built-in font inserts");
        }
        app.add_plugins((
            HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
            HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(PostUpdate),
        ))
        .init_resource::<UiScale>()
        .init_resource::<UiSurface>()
        .init_resource::<TextPipeline>()
        .init_resource::<CosmicFontSystem>()
        .init_resource::<SwashCache>()
        .init_resource::<HudTheme>();
        let mut state = ControlPanelState::default();
        state.apply_panel(panel, 0, 0);
        state.pill_expanded = true;
        app.insert_resource(state);
        app.add_systems(
            Update,
            (
                rebuild_control_widgets,
                update_control_text,
                update_control_panels,
                style_key_labels,
                fit_hud_right_column,
            )
                .chain(),
        )
        .add_systems(
            PostUpdate,
            (
                layout_engraved_labels,
                ApplyDeferred,
                propagate_ui_target_cameras,
                detect_text_needs_rerender::<Text>,
                measure_text_system,
                ui_layout_system,
            )
                .chain(),
        )
        .configure_sets(
            PostUpdate,
            (
                PropagateSet::<ComputedUiTargetCamera>::default(),
                PropagateSet::<ComputedUiRenderTargetInfo>::default(),
            )
                .after(propagate_ui_target_cameras)
                .before(ui_layout_system),
        );
        let world = app.world_mut();
        world.spawn((
            Window {
                resolution: (size.x, size.y).into(),
                ..default()
            },
            PrimaryWindow,
        ));
        spawn(world);
        world.flush();
        let target = ComputedCameraValues {
            target_info: Some(RenderTargetInfo {
                physical_size: size,
                scale_factor: 1.0,
            }),
            ..default()
        };
        let viewport = Some(Viewport {
            physical_size: size,
            ..default()
        });
        let mut cameras = world.query::<&mut Camera>();
        if cameras.iter(world).next().is_none() {
            world.spawn((Camera2d, Camera::default()));
        }
        for mut camera in cameras.iter_mut(world) {
            camera.computed = target.clone();
            camera.viewport = viewport.clone();
        }
        // Layout reads the previous frame's placement to fit the panel, so
        // let it settle.
        for _ in 0..8 {
            app.update();
        }
        app
    }

    /// The border box of a laid-out node, in window pixels.
    fn outer_rect(world: &World, entity: Entity) -> Rect {
        let node = world.get::<ComputedNode>(entity).expect("laid out");
        let transform = world.get::<UiGlobalTransform>(entity).expect("placed");
        Rect::from_center_size(transform.translation, node.size())
    }

    /// A panel taller than any of the test windows: the patchbay with a
    /// long search section.
    fn tall_patchbay_panel() -> ControlPanel {
        let mut panel = patchbay_panel();
        let Some(ControlWidget::Sections { sections, .. }) = panel.widgets.first_mut() else {
            panic!("the patchbay starts with sections");
        };
        let slider = sections[1].children[0].clone();
        for index in 0..10 {
            let mut more = slider.clone();
            if let ControlWidget::Slider { id, .. } = &mut more {
                *id = format!("extra_{index}");
            }
            sections[1].children.push(more);
        }
        panel
    }

    #[test]
    fn the_open_panel_fits_between_the_hud_elements() {
        use crate::hud_frame::{hud_dock_rect, hud_gizmo_rect, HudRightColumn};

        let sizes = [
            UVec2::new(960, 540),
            UVec2::new(1440, 900),
            UVec2::new(1000, 1000),
            UVec2::new(960, 1440),
            UVec2::new(2560, 1080),
        ];
        for size in sizes {
            let mut app = laid_out_viewer_ui(size, tall_patchbay_panel());
            let world = app.world_mut();
            let window = Rect::from_corners(Vec2::ZERO, size.as_vec2());
            let mut panels = world.query::<(Entity, &ViewerUiPanel)>();
            let mut find = |world: &World, wanted: fn(&ViewerUiPanel) -> bool| {
                panels
                    .iter(world)
                    .find(|(_, panel)| wanted(panel))
                    .map(|(entity, _)| entity)
                    .expect("panel spawned")
            };
            let pill = outer_rect(
                world,
                find(world, |panel| {
                    matches!(panel, ViewerUiPanel::ControlPanelPill)
                }),
            );
            let edit = outer_rect(
                world,
                find(world, |panel| matches!(panel, ViewerUiPanel::EditPill)),
            );
            let mut columns = world.query_filtered::<Entity, With<HudRightColumn>>();
            let column_entity = columns.single(world).expect("one right column");
            let column = outer_rect(world, column_entity);
            let dock = hud_dock_rect(size.as_vec2());

            assert!(
                pill.width() > 300.0,
                "the panel is open at {size}: {pill:?}"
            );
            assert_eq!(
                window.union(pill),
                window,
                "the panel {pill:?} leaves the window at {size}"
            );
            assert!(
                pill.max.y <= dock.min.y,
                "the panel {pill:?} reaches the dock {dock:?} at {size}"
            );
            if let Some(gizmo) = hud_gizmo_rect(size.as_vec2()) {
                assert!(
                    pill.intersect(gizmo).is_empty(),
                    "the panel {pill:?} covers the gizmo {gizmo:?} at {size}"
                );
            }
            for (name, rect) in [("panel", pill), ("edit pill", edit)] {
                assert!(
                    rect.intersect(column).is_empty(),
                    "the {name} {rect:?} covers the right column {column:?} at {size}"
                );
            }
        }
    }

    /// An open drawer shortens the panel above it. Where that leaves too
    /// little of the panel, the one opened last stays.
    #[test]
    fn dock_drawers_never_cover_the_open_panel() {
        use crate::hud_chrome::{share_height_with_drawers, sync_caps};
        use crate::{BillboardControls, FolderControls, SearchControls};

        fn rects(app: &mut App) -> (Rect, Option<Rect>) {
            for _ in 0..5 {
                app.update();
            }
            let world = app.world_mut();
            let pill = world
                .query::<(Entity, &ViewerUiPanel)>()
                .iter(world)
                .find(|(_, panel)| matches!(panel, ViewerUiPanel::ControlPanelPill))
                .map(|(entity, _)| entity)
                .expect("panel spawned");
            let mut groups =
                world.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<DockDrawers>>();
            let drawers = open_drawers(groups.iter(world));
            (outer_rect(world, pill), drawers)
        }
        fn open(app: &App) -> [bool; 4] {
            let world = app.world();
            [
                world.resource::<ControlPanelState>().pill_expanded,
                world
                    .resource::<BillboardControls>()
                    .billboards_pill_expanded,
                world.resource::<FolderControls>().pill_expanded,
                world.resource::<SearchControls>().pill_expanded,
            ]
        }

        for size in [UVec2::new(1280, 720), UVec2::new(960, 540)] {
            let mut app = laid_out_viewer_ui(size, tall_patchbay_panel());
            app.insert_resource(BillboardControls::new(1024, 0))
                .init_resource::<FolderControls>()
                .init_resource::<SearchControls>()
                .init_resource::<crate::ScoreHudState>()
                .init_resource::<crate::PauseMenuState>()
                .add_systems(
                    Update,
                    (
                        crate::update_billboard_panels,
                        crate::update_folder_panels,
                        crate::update_search_panels,
                    ),
                )
                .add_systems(
                    Update,
                    share_height_with_drawers.before(update_control_panels),
                )
                .add_systems(PostUpdate, sync_caps.before(bevy::ui::ui_layout_system));
            let (alone, drawers) = rects(&mut app);
            assert_eq!(drawers, None);

            let mut search = app.world_mut().resource_mut::<SearchControls>();
            search.pill_expanded = true;
            let (pill, drawers) = rects(&mut app);
            let drawers = drawers.expect("the search drawer is open");
            assert_eq!(open(&app), [true, false, false, true], "{size}");
            assert!(
                pill.max.y < drawers.min.y && pill.height() > 200.0,
                "{size}: {pill:?} and {drawers:?}"
            );

            app.world_mut()
                .resource_mut::<SearchControls>()
                .pill_expanded = false;
            assert_eq!(rects(&mut app), (alone, None), "the panel grows back");
        }

        // The Billboards drawer nearly fills a 540 pixel window.
        let mut app = laid_out_viewer_ui(UVec2::new(960, 540), tall_patchbay_panel());
        app.insert_resource(BillboardControls::new(1024, 0))
            .init_resource::<FolderControls>()
            .init_resource::<SearchControls>()
            .init_resource::<crate::ScoreHudState>()
            .init_resource::<crate::PauseMenuState>()
            .add_systems(Update, crate::update_billboard_panels)
            .add_systems(
                Update,
                share_height_with_drawers.before(update_control_panels),
            )
            .add_systems(PostUpdate, sync_caps.before(bevy::ui::ui_layout_system));
        rects(&mut app);
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .billboards_pill_expanded = true;
        rects(&mut app);
        assert_eq!(open(&app), [false, true, false, false]);
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .toggle_pill();
        rects(&mut app);
        assert_eq!(open(&app), [true, false, false, false]);

        // Only the drawer that is too tall closes for the Catalog panel.
        app.add_systems(Update, crate::update_search_panels);
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .toggle_pill();
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .billboards_pill_expanded = true;
        app.world_mut()
            .resource_mut::<SearchControls>()
            .pill_expanded = true;
        rects(&mut app);
        assert_eq!(open(&app), [false, true, false, true]);
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .toggle_pill();
        rects(&mut app);
        assert_eq!(open(&app), [true, false, false, true]);
    }

    /// Content past the end of the open panel shows as a scroll bar.
    #[test]
    fn a_panel_cut_short_shows_a_scroll_bar() {
        use crate::hud_frame::{sync_panel_scroll_bar, PanelScrollBar};

        for (height, cut_short) in [(540, true), (1440, false)] {
            let mut app = laid_out_viewer_ui(UVec2::new(1280, height), tall_patchbay_panel());
            app.add_systems(
                PostUpdate,
                sync_panel_scroll_bar::<ControlPanelBody>.before(bevy::ui::ui_layout_system),
            );
            for _ in 0..4 {
                app.update();
            }
            let world = app.world_mut();
            let shown = world
                .query::<(&PanelScrollBar<ControlPanelBody>, &ComputedNode)>()
                .iter(world)
                .find(|(part, _)| matches!(part, PanelScrollBar::Track(_)))
                .map(|(_, node)| node.size().y > 0.0);
            assert_eq!(shown, Some(cut_short), "{height}");
        }
    }

    /// The physical rect of a laid-out node.
    fn node_rect(world: &World, entity: Entity) -> Rect {
        let node = world.get::<ComputedNode>(entity).expect("laid out");
        let transform = world.get::<UiGlobalTransform>(entity).expect("placed");
        let content = node.content_box();
        Rect::from_corners(
            transform.translation + content.min,
            transform.translation + content.max,
        )
    }

    #[test]
    fn axis_pole_fields_show_common_values_in_full() {
        for size in [UVec2::new(1440, 900), UVec2::new(960, 540)] {
            let mut app = laid_out_patchbay(size);
            let world = app.world_mut();
            let mut values = world.query::<(Entity, &ControlWidgetText, &Text, &ChildOf)>();
            let fields: Vec<_> = values
                .iter(world)
                .filter(|(_, text, ..)| {
                    text.role == ControlTextRole::Value
                        && (text.control_id.ends_with("_neg") || text.control_id.ends_with("_pos"))
                })
                .map(|(entity, text, value, parent)| {
                    (
                        entity,
                        text.control_id.clone(),
                        value.0.clone(),
                        parent.parent(),
                    )
                })
                .collect();
            assert_eq!(fields.len(), 4, "every pole value is spawned");
            for (entity, id, value, well) in fields {
                let text = node_rect(world, entity);
                let inside = node_rect(world, well);
                assert!(text.width() > 0.0, "{id} was measured at {size}");
                assert!(
                    text.max.x <= inside.max.x + 0.5 && text.min.x >= inside.min.x - 0.5,
                    "{id} = {value:?} spans {text:?}, past its field {inside:?} at {size}"
                );
            }
        }
    }

    #[test]
    fn the_wheel_scrolls_the_hovered_panel_unless_the_dropdown_owns_it() {
        use bevy::input::mouse::{MouseScrollUnit, MouseWheel};

        let mut app = laid_out_viewer_ui(UVec2::new(960, 540), tall_patchbay_panel());
        let mut bodies = app
            .world_mut()
            .query_filtered::<Entity, With<ControlPanelBody>>();
        let body = bodies.single(app.world()).expect("one panel body");
        let wheel_down = |app: &mut App, over: bool| {
            app.world_mut()
                .entity_mut(body)
                .insert(RelativeCursorPosition {
                    cursor_over: over,
                    normalized: None,
                });
            app.world_mut().write_message(MouseWheel {
                unit: MouseScrollUnit::Line,
                x: 0.0,
                y: -2.0,
                window: Entity::PLACEHOLDER,
            });
            app.update();
            app.world().get::<ScrollPosition>(body).expect("scrolls").y
        };
        assert_eq!(wheel_down(&mut app, false), 0.0, "not hovered");
        let scrolled = wheel_down(&mut app, true);
        assert!(scrolled > 0.0, "hovered: {scrolled}");

        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .toggle_dropdown("x_source");
        assert_eq!(wheel_down(&mut app, true), scrolled, "the dropdown owns it");
    }

    #[test]
    fn control_summary_uses_panel_title_instead_of_dims_summary() {
        let mut state = ControlPanelState::default();
        let mut panel = sample_panel(1);
        panel.title = "Dimensions".to_owned();
        panel.summary = "Dims 0/1/2  1.2K pts".to_owned();
        state.apply_panel(panel, 1200, 1200);
        assert_eq!(control_summary_text(&state), "Dimensions");
    }

    #[test]
    fn dropdown_rows_show_the_full_label_and_mark_described_options() {
        let mut state = ControlPanelState::default();
        let options = vec![
            ControlOption {
                value: "0".to_owned(),
                label: "very_long_dimension_name_that_exceeds_twenty_characters".to_owned(),
                detail: Some("14 coords".to_owned()),
            },
            ControlOption {
                value: "none".to_owned(),
                label: "None".to_owned(),
                detail: None,
            },
        ];
        let panel = ControlPanel {
            revision: 1,
            title: "Dimensions".to_owned(),
            summary: "Dims 0/1/2".to_owned(),
            layout_hint: PanelLayoutHint::Compact,
            stats: vec![
                StatLine {
                    label: "X".to_owned(),
                    value: "dim 0 (14 coords)".to_owned(),
                },
                StatLine {
                    label: "shown".to_owned(),
                    value: "1.2K / 1.2K".to_owned(),
                },
            ],
            error: None,
            clear_drafts: false,
            theme: None,
            widgets: vec![ControlWidget::Select {
                id: "x".to_owned(),
                label: "X Axis".to_owned(),
                value: "0".to_owned(),
                options,
                submits: true,
                detail: None,
                placeholder: None,
                searchable: true,
                compact: false,
                disabled: false,
                submit_action: None,
                persist: Default::default(),
            }],
        };
        state.apply_panel(panel, 1200, 1200);
        state.pill_expanded = true;
        state.toggle_dropdown("x");

        let label = control_dropdown_option_label(&state, 0);
        assert_eq!(
            label,
            "very_long_dimension_name_that_exceeds_twenty_characters"
        );
        assert!(
            !label.contains("[selected]"),
            "selected suffix must not appear: {label}"
        );
        assert!(!label.contains("14 coords"));
        // The description moves to the row's tooltip; the row only marks it.
        assert!(crate::choice_control::has_detail(
            state.dropdown_option(0).unwrap()
        ));
        assert!(!crate::choice_control::has_detail(
            state.dropdown_option(1).unwrap()
        ));
    }

    #[test]
    fn marquee_offset_pauses_scrolls_and_returns_for_overflowing_text() {
        assert_eq!(marquee_offset(0.0, 80.0), 0.0);
        assert_eq!(marquee_offset(2.0, 0.5), 0.0);
        assert_eq!(marquee_offset(0.5, 72.0), 0.0);
        let mid = marquee_offset(DROPDOWN_MARQUEE_PAUSE_SECS + 1.0, 72.0);
        assert!((mid - 36.0).abs() < 1e-3, "mid = {mid}");
        let end = marquee_offset(DROPDOWN_MARQUEE_PAUSE_SECS + 2.2, 72.0);
        assert!((end - 72.0).abs() < 1e-3, "end = {end}");
    }

    #[test]
    fn axis_group_header_selects_share_equal_width_across_dims() {
        let make_group = |id: &str, label: &str, selected_label: &str| ControlWidget::Group {
            id: format!("{id}_group"),
            label: label.to_owned(),
            detail: None,
            collapsible: false,
            default_collapsed: false,
            style: spatial_api::GroupStyle::Card,
            accent: WidgetAccent::Red,
            submit_action: None,
            header_widget: Some(Box::new(ControlWidget::Select {
                id: id.to_owned(),
                label: id.to_uppercase(),
                value: "v".to_owned(),
                // Three options, so each header is a combobox.
                options: vec![
                    ControlOption {
                        value: "v".to_owned(),
                        label: selected_label.to_owned(),
                        detail: Some("14 coords".to_owned()),
                    },
                    ControlOption {
                        value: "w".to_owned(),
                        label: "Other".to_owned(),
                        detail: None,
                    },
                    ControlOption {
                        value: "none".to_owned(),
                        label: "None".to_owned(),
                        detail: None,
                    },
                ],
                submits: true,
                detail: None,
                placeholder: None,
                searchable: true,
                compact: true,
                disabled: false,
                submit_action: None,
                persist: Default::default(),
            })),
            children: vec![],
        };
        let panel = ControlPanel {
            revision: 1,
            title: "Dimensions".to_owned(),
            summary: "Dims 0/1/2".to_owned(),
            layout_hint: PanelLayoutHint::Compact,
            stats: vec![
                StatLine {
                    label: "X".to_owned(),
                    value: "14 coords".to_owned(),
                },
                StatLine {
                    label: "shown".to_owned(),
                    value: "42 / 42".to_owned(),
                },
            ],
            error: None,
            clear_drafts: false,
            theme: None,
            widgets: vec![
                make_group("x", "X Axis", "None"),
                make_group(
                    "y",
                    "Y Axis",
                    "extremely_long_dimension_label_name_for_width_test",
                ),
                make_group("z", "Z Axis", "Seed"),
            ],
        };
        let mut app = laid_out_viewer_ui(UVec2::new(1440, 900), panel);
        let world = app.world_mut();
        let mut buttons = world.query::<(Entity, &ControlWidgetButton)>();
        let rects: Vec<(String, Rect)> = buttons
            .iter(world)
            .filter(|(_, b)| b.action == ControlAction::ToggleDropdown)
            .map(|(entity, b)| (b.control_id.clone(), outer_rect(world, entity)))
            .collect();
        assert_eq!(rects.len(), 3);
        let first_width = rects[0].1.width();
        assert!(first_width > 120.0, "select width too small: {first_width}");
        for (id, rect) in &rects[1..] {
            assert!(
                (rect.width() - first_width).abs() < 0.5,
                "{id} width {} differs from {} ({})",
                rect.width(),
                rects[0].0,
                first_width
            );
            assert!(
                (rect.min.x - rects[0].1.min.x).abs() < 0.5,
                "{id} left edge {} differs from {}",
                rect.min.x,
                rects[0].1.min.x
            );
        }
    }

    /// Laid-out rects and widths of the open dropdown's rows, by row.
    struct DropdownLayout {
        popup: Rect,
        viewports: [f32; CONTROL_DROPDOWN_VISIBLE_OPTIONS],
        labels: [f32; CONTROL_DROPDOWN_VISIBLE_OPTIONS],
        info_shown: [bool; CONTROL_DROPDOWN_VISIBLE_OPTIONS],
        texts: Vec<String>,
    }

    fn dropdown_layout(world: &mut World) -> DropdownLayout {
        let mut layout = DropdownLayout {
            popup: Rect::default(),
            viewports: [0.0; CONTROL_DROPDOWN_VISIBLE_OPTIONS],
            labels: [0.0; CONTROL_DROPDOWN_VISIBLE_OPTIONS],
            info_shown: [false; CONTROL_DROPDOWN_VISIBLE_OPTIONS],
            texts: Vec::new(),
        };
        for (viewport, node) in world
            .query::<(&ComboRowViewport, &ComputedNode)>()
            .iter(world)
        {
            if viewport.0.source == ComboSource::Control {
                layout.viewports[viewport.0.row] = node.size().x;
            }
        }
        for (label, node) in world.query::<(&ComboRowLabel, &ComputedNode)>().iter(world) {
            if label.0.source == ComboSource::Control {
                layout.labels[label.0.row] = node.size().x;
            }
        }
        let mut popup = None;
        for (entity, panel, node) in world.query::<(Entity, &ViewerUiPanel, &Node)>().iter(world) {
            match *panel {
                ViewerUiPanel::ControlDropdown => popup = Some(entity),
                ViewerUiPanel::ControlDropdownOptionInfo(row) => {
                    layout.info_shown[row] = node.display != Display::None;
                }
                _ => {}
            }
        }
        layout.popup = outer_rect(world, popup.expect("dropdown"));
        let popup = popup.unwrap();
        let mut stack = vec![popup];
        while let Some(entity) = stack.pop() {
            if let Some(text) = world.get::<Text>(entity) {
                layout.texts.push(text.0.clone());
            }
            if let Some(children) = world.get::<Children>(entity) {
                stack.extend(children.iter());
            }
        }
        layout
    }

    fn shape_panel(options: Vec<ControlOption>) -> ControlPanel {
        ControlPanel {
            revision: 1,
            title: "Shapes".to_owned(),
            summary: String::new(),
            layout_hint: PanelLayoutHint::Compact,
            stats: vec![],
            error: None,
            clear_drafts: false,
            theme: None,
            widgets: vec![ControlWidget::Select {
                id: "shape".to_owned(),
                label: "Shape".to_owned(),
                value: options[0].value.clone(),
                options,
                submits: true,
                detail: None,
                placeholder: None,
                searchable: false,
                compact: true,
                disabled: false,
                submit_action: None,
                persist: Default::default(),
            }],
        }
    }

    fn described(value: &str, label: &str, detail: Option<&str>) -> ControlOption {
        ControlOption {
            value: value.to_owned(),
            label: label.to_owned(),
            detail: detail.map(str::to_owned),
        }
    }

    #[test]
    fn dropdown_rows_drop_the_cut_description_for_a_tooltip_marker() {
        let shape_options = vec![
            described(
                "sphere",
                "Sphere",
                Some("Fibonacci lattice, shell or solid"),
            ),
            described("cube", "Cube", Some("cubic lattice, faces or solid")),
            described("ring", "Ring", Some("single flat circle")),
            described("spiral", "Spiral", Some("rising helix")),
            described(
                "folders",
                "Folders",
                Some("nested by source, page and linked page"),
            ),
        ];
        let mut app = laid_out_viewer_ui(UVec2::new(1440, 900), shape_panel(shape_options.clone()));
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .toggle_dropdown("shape");
        for _ in 0..6 {
            app.update();
        }
        let layout = dropdown_layout(app.world_mut());
        for (index, option) in shape_options.iter().enumerate() {
            assert!(
                layout.labels[index] > 0.0,
                "{} text measured empty",
                option.label
            );
            assert!(
                layout.viewports[index] >= layout.labels[index],
                "{} viewport ({}) narrower than label ({})",
                option.label,
                layout.viewports[index],
                layout.labels[index]
            );
            assert!(
                layout.info_shown[index],
                "{} has a tooltip marker",
                option.label
            );
            let detail = option.detail.as_deref().unwrap();
            assert!(
                !layout.texts.iter().any(|text| text.contains(detail)),
                "no row prints the description inline: {detail}"
            );
        }
        let bounds = crate::choice_control::combo_bounds(Vec2::new(1440.0, 900.0));
        assert!(
            layout.popup.min.x >= bounds.min.x - 0.5 && layout.popup.max.x <= bounds.max.x + 0.5,
            "popup {:?} inside {bounds:?}",
            layout.popup
        );
        assert!(layout.popup.width() >= crate::choice_control::DROPDOWN_MIN_WIDTH - 0.5);
    }

    #[test]
    fn a_long_option_label_widens_the_dropdown_and_its_trigger_within_the_frame() {
        let long = "extremely_long_dimension_name_that_needs_room";
        let options = vec![
            described("0", long, Some("14 coords")),
            described("1", "Seed", Some("8 coords")),
            described("none", "None", None),
        ];
        let mut app = laid_out_viewer_ui(UVec2::new(1440, 900), shape_panel(options));
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .toggle_dropdown("shape");
        for _ in 0..6 {
            app.update();
        }
        let world = app.world_mut();
        let layout = dropdown_layout(world);
        assert!(
            layout.labels[0] > 200.0 && layout.viewports[0] + 0.5 >= layout.labels[0],
            "the long label fits whole: viewport {} label {}",
            layout.viewports[0],
            layout.labels[0]
        );
        assert!(
            layout.popup.width() > crate::choice_control::DROPDOWN_MIN_WIDTH,
            "the popup grew past its minimum: {}",
            layout.popup.width()
        );
        assert_eq!(layout.info_shown[..3], [true, true, false]);
        let bounds = crate::choice_control::combo_bounds(Vec2::new(1440.0, 900.0));
        assert!(layout.popup.max.x <= bounds.max.x + 0.5);

        // The compact trigger grows to show the widest option too.
        let mut triggers = world.query::<(&ControlWidgetButton, &Node, &ComputedNode)>();
        let (_, node, computed) = triggers
            .iter(world)
            .find(|(button, ..)| {
                button.control_id == "shape" && button.action == ControlAction::ToggleDropdown
            })
            .expect("trigger");
        let Val::Px(min_width) = node.min_width else {
            panic!("a fitted trigger has a pixel minimum: {:?}", node.min_width);
        };
        assert!(
            min_width >= layout.labels[0],
            "trigger {min_width} fits the label"
        );
        assert!(computed.size().x + 0.5 >= min_width);
    }

    #[test]
    fn choices_take_their_form_from_the_option_count() {
        use bevy::ecs::system::RunSystemOnce;
        let choice = |id: &str, count: usize, value: &str, segmented: bool| {
            let options: Vec<_> = (0..count)
                .map(|index| described(&format!("v{index}"), &format!("Option {index}"), None))
                .collect();
            if segmented {
                ControlWidget::Segmented {
                    id: id.to_owned(),
                    label: id.to_owned(),
                    detail: None,
                    value: value.to_owned(),
                    options,
                    disabled: false,
                    submits: false,
                    accent: WidgetAccent::None,
                    submit_action: None,
                    persist: Default::default(),
                }
            } else {
                ControlWidget::Select {
                    id: id.to_owned(),
                    label: id.to_owned(),
                    value: value.to_owned(),
                    options,
                    submits: false,
                    detail: None,
                    placeholder: None,
                    searchable: false,
                    compact: false,
                    disabled: false,
                    submit_action: None,
                    persist: Default::default(),
                }
            }
        };
        let panel = ControlPanel {
            revision: 1,
            widgets: vec![
                choice("none", 0, "", false),
                choice("optional", 1, "", false),
                choice("required", 1, "v0", false),
                choice("pair", 2, "v0", false),
                choice("many_segments", 4, "v0", true),
            ],
            ..ControlPanel::default()
        };
        let mut world = World::new();
        let mut state = ControlPanelState::default();
        state.apply_panel(panel, 0, 0);
        world.insert_resource(state);
        world.spawn(ControlWidgetRoot);
        world.run_system_once(rebuild_control_widgets).unwrap();
        let mut buttons = world.query::<&ControlWidgetButton>();
        let mut actions = |id: &str, world: &mut World| -> Vec<ControlAction> {
            buttons
                .iter(world)
                .filter(|button| button.control_id == id)
                .map(|button| button.action.clone())
                .collect()
        };
        assert!(actions("none", &mut world).is_empty(), "nothing to press");
        assert_eq!(
            actions("optional", &mut world),
            [ControlAction::ToggleChoice { clearable: true }]
        );
        assert_eq!(
            actions("required", &mut world),
            [ControlAction::ToggleChoice { clearable: false }]
        );
        let mut pair = actions("pair", &mut world);
        pair.sort_by_key(|action| format!("{action:?}"));
        assert_eq!(
            pair,
            [
                ControlAction::SelectOption(0),
                ControlAction::SelectOption(1)
            ]
        );
        assert_eq!(
            actions("many_segments", &mut world),
            [ControlAction::ToggleDropdown]
        );
        let mut texts = world.query::<&Text>();
        assert!(texts
            .iter(&world)
            .any(|text| text.0 == crate::choice_control::NO_OPTIONS));
    }

    #[test]
    fn a_single_option_checkbox_sets_and_clears_only_when_clearable() {
        let single = |id: &str, value: &str| ControlWidget::Select {
            id: id.to_owned(),
            label: id.to_owned(),
            value: value.to_owned(),
            options: vec![described("on", "Only", None)],
            submits: false,
            detail: None,
            placeholder: None,
            searchable: false,
            compact: false,
            disabled: false,
            submit_action: None,
            persist: Default::default(),
        };
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(Update, handle_control_buttons);
        let mut state = ControlPanelState::default();
        state.apply_panel(
            ControlPanel {
                revision: 1,
                widgets: vec![single("free", ""), single("fixed", "on")],
                ..ControlPanel::default()
            },
            0,
            0,
        );
        app.insert_resource(state);
        let press = |app: &mut App, id: &str, clearable: bool| {
            app.world_mut().spawn((
                Button,
                Interaction::Pressed,
                ControlWidgetButton {
                    control_id: id.to_owned(),
                    action: ControlAction::ToggleChoice { clearable },
                },
            ));
            app.update();
            let world = app.world_mut();
            let mut pressed = world.query_filtered::<Entity, With<ControlWidgetButton>>();
            let spawned: Vec<_> = pressed.iter(world).collect();
            for entity in spawned {
                world.despawn(entity);
            }
            app.world()
                .resource::<ControlPanelState>()
                .value(id)
                .map(ControlValue::as_text)
        };
        assert_eq!(press(&mut app, "free", true).as_deref(), Some("on"));
        assert_eq!(press(&mut app, "free", true).as_deref(), Some(""));
        assert_eq!(press(&mut app, "fixed", false).as_deref(), Some("on"));
        assert_eq!(
            press(&mut app, "fixed", false).as_deref(),
            Some("on"),
            "a required option stays checked"
        );
    }

    #[test]
    fn a_required_single_option_shows_checked_and_disabled_and_takes_no_press() {
        use bevy::ecs::system::RunSystemOnce;

        let single = |id: &str, value: &str| ControlWidget::Select {
            id: id.to_owned(),
            label: id.to_owned(),
            value: value.to_owned(),
            options: vec![described("on", "Only", None)],
            submits: false,
            detail: None,
            // A placeholder says what an empty well shows; it does not
            // make a required choice clearable.
            placeholder: Some("Pick one".to_owned()),
            searchable: false,
            compact: false,
            disabled: false,
            submit_action: None,
            persist: Default::default(),
        };
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(Update, handle_control_buttons);
        let mut state = ControlPanelState::default();
        state.apply_panel(
            ControlPanel {
                revision: 1,
                widgets: vec![single("required", "on"), single("optional", "")],
                ..ControlPanel::default()
            },
            0,
            0,
        );
        // A value held from before, which the only option is not.
        state.set_value("required", ControlValue::Text("stale".to_owned()));
        app.insert_resource(state);
        app.world_mut().spawn(ControlWidgetRoot);
        app.world_mut()
            .run_system_once(rebuild_control_widgets)
            .unwrap();
        app.world_mut()
            .run_system_once(update_control_button_colors)
            .unwrap();
        let world = app.world_mut();
        let toggles: Vec<(String, ControlAction, HudToggle)> = world
            .query::<(&ControlWidgetButton, &HudToggle)>()
            .iter(world)
            .map(|(button, toggle)| (button.control_id.clone(), button.action.clone(), *toggle))
            .collect();
        let toggle = |id: &str| {
            toggles
                .iter()
                .find(|(control, ..)| control == id)
                .cloned()
                .unwrap()
        };
        let (_, action, required) = toggle("required");
        assert_eq!(action, ControlAction::ToggleChoice { clearable: false });
        assert!(required.on && required.disabled, "checked and disabled");
        let (_, action, optional) = toggle("optional");
        assert_eq!(action, ControlAction::ToggleChoice { clearable: true });
        assert!(!optional.on && !optional.disabled);

        // A press on the required box changes nothing, stale value or not.
        let world = app.world_mut();
        let mut buttons = world.query::<(&ControlWidgetButton, &mut Interaction)>();
        for (button, mut interaction) in buttons.iter_mut(world) {
            if button.control_id == "required" {
                *interaction = Interaction::Pressed;
            }
        }
        app.update();
        assert_eq!(
            app.world()
                .resource::<ControlPanelState>()
                .value("required")
                .map(ControlValue::as_text)
                .as_deref(),
            Some("stale")
        );
    }

    #[test]
    fn update_control_panels_leaves_unchanged_nodes_clean() {
        #[derive(Resource, Default)]
        struct ChangedPanelNodes(usize);

        type PanelNode = Or<(
            With<ViewerUiPanel>,
            With<ControlWidgetPanel>,
            With<ControlWidgetButton>,
        )>;

        fn count_changed_nodes(
            mut count: ResMut<ChangedPanelNodes>,
            changed: Query<Entity, (Changed<Node>, PanelNode)>,
        ) {
            count.0 = changed.iter().count();
        }

        let mut app = laid_out_viewer_ui(UVec2::new(960, 540), tall_patchbay_panel());
        app.init_resource::<ChangedPanelNodes>();
        app.add_systems(Update, count_changed_nodes.after(update_control_panels));

        // Prime the observer's change tick, then run a steady-state frame.
        app.update();
        app.update();
        assert_eq!(
            app.world().resource::<ChangedPanelNodes>().0,
            0,
            "steady-state update_control_panels must not mark unchanged Nodes dirty"
        );

        // A real state transition must still mark the affected Nodes changed.
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .pill_expanded = false;
        app.update();
        assert!(
            app.world().resource::<ChangedPanelNodes>().0 > 0,
            "collapsing the pill must mark changed Nodes dirty"
        );
    }

    #[test]
    fn text_placeholder_does_not_truncate_readable_instruction_hints() {
        let mut state = ControlPanelState::default();
        let placeholder = "How to judge axis prompts";
        let panel = ControlPanel {
            revision: 1,
            title: "Embeddings".into(),
            widgets: vec![ControlWidget::Text {
                id: "text_instruction".into(),
                label: "Instruction".into(),
                value: String::new(),
                disabled: false,
                submits: false,
                placeholder: Some(placeholder.into()),
                prefix: None,
                clearable: true,
                submit_on_enter: true,
                commit_mode: Default::default(),
                detail: None,
                submit_action: None,
                persist: Default::default(),
            }],
            ..ControlPanel::default()
        };
        state.apply_panel(panel, 0, 0);
        assert_eq!(
            control_widget_text(&state, "text_instruction", ControlTextRole::Placeholder),
            placeholder
        );
    }

    #[test]
    fn rejected_mixed_swap_drafts_survive_an_unrelated_submit() {
        let mut state = ControlPanelState::default();
        let panel: ControlPanel = serde_json::from_value(serde_json::json!({
            "revision": 1,
            "widgets": [{
                "kind": "sections",
                "id": "root",
                "sections": [{
                    "id": "axes",
                    "label": "Axes",
                    "children": [
                        { "kind": "text", "id": "neg", "label": "Neg", "value": "a", "submits": true },
                        { "kind": "text", "id": "pos", "label": "Pos", "value": "b", "submits": false },
                        { "kind": "local_action", "id": "swap", "label": "Swap",
                          "action": { "kind": "swap_values", "first": "neg", "second": "pos" } },
                        { "kind": "select", "id": "source", "label": "Source", "value": "text",
                          "options": [
                            { "value": "text", "label": "Text" },
                            { "value": "pc:0", "label": "PC1" }
                          ], "submits": true }
                    ]
                }]
            }]
        }))
        .unwrap();
        state.apply_panel(panel, 0, 0);
        state.apply_local_action("swap");
        let swap = state.take_pending_submit().expect("swap submitted");
        state.reject_deferred_submit(swap.seq, "rejected".into(), false);
        assert_eq!(state.value("neg"), Some(&ControlValue::Text("b".into())));
        assert_eq!(state.value("pos"), Some(&ControlValue::Text("a".into())));

        // An unrelated immediate submit must not swallow or clear either restored draft.
        state.set_value("source", ControlValue::Text("pc:0".into()));
        let source = state.take_pending_submit().expect("source submitted");
        state.acknowledge_submit(source.seq);
        assert_eq!(state.value("neg"), Some(&ControlValue::Text("b".into())));
        assert_eq!(state.value("pos"), Some(&ControlValue::Text("a".into())));
    }

    #[test]
    fn enter_mode_text_survives_clicking_an_unrelated_submitting_control() {
        let mut state = ControlPanelState::default();
        let panel: ControlPanel = serde_json::from_value(serde_json::json!({
            "revision": 1,
            "widgets": [{
                "kind": "sections",
                "id": "root",
                "sections": [{
                    "id": "search",
                    "label": "Search",
                    "submit_action": "apply_search",
                    "children": [
                        { "kind": "text", "id": "query", "label": "Query", "value": "",
                          "submits": false, "submit_on_enter": true, "commit_mode": "enter" },
                        { "kind": "button", "id": "apply_search", "label": "Apply", "submits": true },
                        { "kind": "select", "id": "mode", "label": "Mode", "value": "highlight",
                          "options": [
                            { "value": "highlight", "label": "Highlight" },
                            { "value": "filter", "label": "Filter" }
                          ], "submits": true }
                    ]
                }]
            }]
        }))
        .unwrap();
        state.apply_panel(panel, 0, 0);
        state.focus_text("query");
        for ch in "sunset".chars() {
            state.push_filter_char(ch);
        }
        state.set_value("mode", ControlValue::Text("filter".into()));
        let _ = state.take_pending_submit().expect("mode submitted");
        assert_eq!(state.focus(), &FocusOwner::TextField("query".into()));
        assert_eq!(state.display_value("query"), "sunset");
    }

    #[test]
    fn clear_drafts_rejection_rebases_rejected_trailing_whitespace() {
        let mut state = ControlPanelState::default();
        let panel: ControlPanel = serde_json::from_value(serde_json::json!({
            "revision": 1,
            "widgets": [{
                "kind": "sections",
                "id": "root",
                "sections": [{
                    "id": "axes",
                    "label": "Axes",
                    "children": [
                        { "kind": "text", "id": "neg", "label": "Neg", "value": "dark",
                          "submits": true, "commit_mode": "keypress" }
                    ]
                }]
            }]
        }))
        .unwrap();
        state.apply_panel(panel, 0, 0);
        state.focus_text("neg");
        state.push_filter_char(' ');
        let submit = state.take_pending_submit().expect("space submitted");
        assert_eq!(state.display_value("neg"), "dark ");
        state.reject_deferred_submit(submit.seq, "invalid".into(), true);
        assert_eq!(state.display_value("neg"), "dark");
    }

    #[test]
    fn refresh_queued_submit_drops_earlier_rejected_value() {
        let mut state = ControlPanelState::default();
        let panel: ControlPanel = serde_json::from_value(serde_json::json!({
            "revision": 1,
            "widgets": [{
                "kind": "sections",
                "id": "root",
                "sections": [{
                    "id": "axes",
                    "label": "Axes",
                    "children": [
                        { "kind": "text", "id": "a", "label": "A", "value": "", "submits": true, "commit_mode": "blur" },
                        { "kind": "text", "id": "b", "label": "B", "value": "left", "submits": true, "commit_mode": "blur" },
                        { "kind": "text", "id": "c", "label": "C", "value": "right", "submits": true, "commit_mode": "blur" },
                        { "kind": "local_action", "id": "swap", "label": "Swap",
                          "action": { "kind": "swap_values", "first": "b", "second": "c" } }
                    ]
                }]
            }]
        }))
        .unwrap();
        state.apply_panel(panel, 0, 0);
        state.focus_text("a");
        state.push_filter_char('x');
        state.blur_text();
        let first = state.take_pending_submit().expect("first submitted");
        state.apply_local_action("swap");
        let mut swap = state.take_pending_submit().expect("swap queued");
        assert_eq!(swap.values.get("a"), Some(&ControlValue::Text("x".into())));

        // First submit fails/rejects before the stateless loader sends `swap`.
        state.reject_submit(first.seq, "bad a", false);
        state.refresh_queued_submit(&mut swap);
        assert_eq!(
            swap.values.get("a"),
            Some(&ControlValue::Text(String::new()))
        );
        assert_eq!(
            swap.values.get("b"),
            Some(&ControlValue::Text("right".into()))
        );
        assert_eq!(
            swap.values.get("c"),
            Some(&ControlValue::Text("left".into()))
        );
    }

    #[test]
    fn patch_layout_controls_applies_only_to_active_layout_and_queues_submit() {
        let mut state = ControlPanelState::default();
        let panel: ControlPanel = serde_json::from_value(serde_json::json!({
            "revision": 1,
            "widgets": [{
                "kind": "sections",
                "id": "root",
                "sections": [{
                    "id": "__view",
                    "label": "View",
                    "children": [
                        {
                            "kind": "select",
                            "id": "__layout",
                            "label": "Layout",
                            "value": "embeddings::embeddings",
                            "options": [
                                { "value": "core::grid", "label": "Grid" },
                                { "value": "embeddings::embeddings", "label": "Embeddings" }
                            ],
                            "submits": true
                        }
                    ]
                }]
            }]
        }))
        .unwrap();
        state.apply_panel(panel, 0, 0);

        let mut patch = ControlValues::new();
        patch.insert(
            "embeddings::text_axis_x_exclude".into(),
            ControlValue::Text("sample.png".into()),
        );
        assert!(!state.patch_layout_controls("core::grid", &patch));
        assert!(state.take_pending_submit().is_none());

        assert!(state.patch_layout_controls("embeddings::embeddings", &patch));
        let submit = state.take_pending_submit().expect("patch queued submit");
        assert!(submit.activated.is_none());
        assert_eq!(submit.patch, patch);
        assert_eq!(
            submit.values.get("embeddings::text_axis_x_exclude"),
            Some(&ControlValue::Text("sample.png".into()))
        );
        assert_eq!(
            state.value("embeddings::text_axis_x_exclude"),
            Some(&ControlValue::Text("sample.png".into()))
        );

        // An unrelated panel refresh before the patch settles keeps the unlisted
        // patched value in flight, and a second patch merges cleanly without
        // reverting the first.
        let mut patch2 = ControlValues::new();
        patch2.insert(
            "embeddings::text_axis_y_pos".into(),
            ControlValue::Text("old.png, new.png".into()),
        );
        assert!(state.patch_layout_controls("embeddings::embeddings", &patch2));
        let submit2 = state.take_pending_submit().expect("second patch queued");
        assert_eq!(submit2.patch, patch2);
        assert_eq!(
            submit2.values.get("embeddings::text_axis_x_exclude"),
            Some(&ControlValue::Text("sample.png".into()))
        );
        assert_eq!(
            submit2.values.get("embeddings::text_axis_y_pos"),
            Some(&ControlValue::Text("old.png, new.png".into()))
        );
    }

    #[test]
    fn coalesced_patches_merge_distinct_keys() {
        let mut state = ControlPanelState::default();
        let panel: ControlPanel = serde_json::from_value(serde_json::json!({
            "revision": 1,
            "widgets": [{
                "kind": "sections",
                "id": "root",
                "sections": [{
                    "id": "__view",
                    "label": "View",
                    "children": [{
                        "kind": "select",
                        "id": "__layout",
                        "label": "Layout",
                        "value": "e::e",
                        "options": [{ "value": "e::e", "label": "E" }],
                        "submits": true
                    }]
                }]
            }]
        }))
        .unwrap();
        state.apply_panel(panel.clone(), 0, 0);

        let p1 = ControlValues::from([(
            "e::text_axis_x_exclude".to_owned(),
            ControlValue::Text("a.png".into()),
        )]);
        let p2 = ControlValues::from([(
            "e::text_axis_y_pos".to_owned(),
            ControlValue::Text("b.png".into()),
        )]);
        assert!(state.patch_layout_controls("e::e", &p1));
        // An unrelated streaming panel update must not drop an unlisted in-flight patch.
        state.apply_panel(panel, 0, 0);
        assert!(state.patch_layout_controls("e::e", &p2));
        let merged = state.take_pending_submit().expect("merged patch");
        assert!(state.take_pending_submit().is_none());
        assert_eq!(
            merged.patch.get("e::text_axis_x_exclude"),
            Some(&ControlValue::Text("a.png".into()))
        );
        assert_eq!(
            merged.patch.get("e::text_axis_y_pos"),
            Some(&ControlValue::Text("b.png".into()))
        );
    }
}
