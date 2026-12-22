//! The session pill between the dock and the axis gizmo: the host's status
//! and its background task queue, with a slim progress bar along the pill's
//! bottom edge and, on a click, a popover listing the tasks with their
//! controls.
//!
//! Every node is spawned once. Updates show, hide and fill the pooled rows
//! in place, and do nothing at all while the queue's revision, the status
//! and the popover's state are unchanged, apart from sliding the bar of a
//! queue that runs without a known total.

use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::ui::{RelativeCursorPosition, UiGlobalTransform};
use bevy::window::PrimaryWindow;
use bevy::{prelude::*, ui::FocusPolicy};
use spatial_api::{
    ResourceSummary, TaskControlAction, TaskEntry, TaskProgressDetail, TaskState, TaskSummary,
};

use crate::control_panel::PanelFill;
use crate::hud_chrome::HudInk;
use crate::hud_frame::{hud_safe_frame, HUD_DOCK_HEIGHT, HUD_GAP, HUD_INSET, WHEEL_LINE_PIXELS};
use crate::hud_style::{
    floating_drop_shadow, Chassis, EngravedLabel, HudKey, HudKeyLabel, HudKeyPip, LabelInk,
    TextRole,
};
use crate::{display_if, set_field, HudVisibility, PauseMenuState, ViewerUiPanel};

/// Task rows the popover holds inside its scrollable list; matches the host's
/// 16-entry summary cap so every reported task stays reachable by scrolling.
pub const MAX_POPOVER_ROWS: usize = 16;
/// Pooled per-category detail rows inside each task card.
pub const MAX_DETAIL_ROWS: usize = 6;
/// Height of the bar along the pill's bottom edge.
const BAR_HEIGHT: f32 = 3.0;
/// Height of a task row's bar.
const ROW_BAR_HEIGHT: f32 = 2.0;
/// Width of the popover, when the frame has room for it.
const POPOVER_WIDTH: f32 = 400.0;
/// Minimum width of the bottom status pill so brief task changes don't jitter it.
const PILL_MIN_WIDTH: f32 = 220.0;
/// Width of the sliding segment of a bar with no known total.
const PULSE_WIDTH_PERCENT: f32 = 30.0;
/// Seconds the sliding segment takes to cross and come back.
const PULSE_PERIOD_SECS: f32 = 1.6;
/// Above the HUD's pills, below the comboboxes.
const POPOVER_Z_INDEX: i32 = 10;
/// Height of a task row's keys.
const TASK_KEY_HEIGHT: f32 = 20.0;
/// Longest task label shown whole.
const TASK_LABEL_CHARS: usize = 40;
/// Longest reason shown whole.
const TASK_REASON_CHARS: usize = 60;

#[derive(Resource, Default)]
pub struct SessionHudState {
    pub status: Option<String>,
    pub tasks: Option<spatial_api::TaskSummary>,
    pub lend_gpu_to_plugins: bool,
    pub popover_open: bool,
    pub pending_task_controls: Vec<(String, spatial_api::TaskControlAction)>,
}

impl SessionHudState {
    pub fn drain_task_controls(&mut self) -> Vec<(String, spatial_api::TaskControlAction)> {
        std::mem::take(&mut self.pending_task_controls)
    }

    pub fn has_visible_tasks(&self) -> bool {
        self.tasks.as_ref().is_some_and(summary_visible)
    }

    /// The pill's click: opens or closes the task list, when there is one.
    pub fn toggle_popover(&mut self) {
        if self.has_visible_tasks() {
            self.popover_open = !self.popover_open;
        }
    }

    /// A press on `key` of task row `row`: queues its action for the viewer
    /// to send, when the task offers it.
    pub fn press_task(&mut self, row: usize, key: TaskKey) {
        let Some(entry) = self.tasks.as_ref().and_then(|tasks| tasks.tasks.get(row)) else {
            return;
        };
        if let Some(action) = task_action(entry, key) {
            let id = entry.id.clone();
            self.pending_task_controls.push((id, action));
        }
    }

    /// A press bound to the rendered task id `id`: ignores stale presses if the
    /// task disappeared or moved out before input ran.
    pub fn press_task_id(&mut self, id: &str, key: TaskKey) {
        let Some(entry) = self
            .tasks
            .as_ref()
            .and_then(|tasks| tasks.tasks.iter().find(|task| task.id == id))
        else {
            return;
        };
        if let Some(action) = task_action(entry, key) {
            self.pending_task_controls.push((entry.id.clone(), action));
        }
    }
}

/// Whether a summary has anything to show.
fn summary_visible(summary: &TaskSummary) -> bool {
    summary.running > 0 || summary.queued > 0 || summary.paused > 0 || !summary.tasks.is_empty()
}

/// A task row's keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskKey {
    /// Pauses a task, or resumes a paused one.
    PauseResume,
    /// Runs a waiting task, or a paused GPU task, now.
    Run,
    /// Cancels the task.
    Cancel,
}

const TASK_KEYS: [TaskKey; 3] = [TaskKey::PauseResume, TaskKey::Run, TaskKey::Cancel];

/// Whether `entry` is paused strictly due to scheduler preemption for another owner.
pub fn is_preempted(entry: &TaskEntry) -> bool {
    entry
        .paused_for
        .as_deref()
        .is_some_and(|owner| !owner.trim().is_empty())
}

/// What `key` asks of the host for `entry`, or `None` when the task does
/// not offer it.
pub fn task_action(entry: &TaskEntry, key: TaskKey) -> Option<TaskControlAction> {
    match key {
        TaskKey::PauseResume if entry.can_pause => {
            if entry.state == TaskState::Paused {
                if is_preempted(entry) {
                    None
                } else {
                    Some(TaskControlAction::Resume)
                }
            } else {
                Some(TaskControlAction::Pause)
            }
        }
        TaskKey::Run
            if (entry.can_pause || entry.can_cancel)
                && (entry.state == TaskState::Waiting
                    || (entry.state == TaskState::Paused
                        && entry.lane.eq_ignore_ascii_case("gpu"))) =>
        {
            Some(TaskControlAction::RunNow)
        }
        TaskKey::Cancel if entry.can_cancel => Some(TaskControlAction::Cancel),
        _ => None,
    }
}

/// Effective reason line shown beneath a task row, distinguishing preemption from
/// user pause and surfacing parallel GPU execution.
pub fn task_reason_text(entry: &TaskEntry, summary: Option<&TaskSummary>) -> Option<String> {
    if let Some(owner) = entry
        .paused_for
        .as_deref()
        .map(str::trim)
        .filter(|owner| !owner.is_empty())
    {
        return Some(format!("Paused for {owner}"));
    }
    if let Some(reason) = entry
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|reason| !reason.is_empty())
    {
        return Some(reason.to_owned());
    }
    if entry.state == TaskState::Running
        && entry.lane.eq_ignore_ascii_case("gpu")
        && summary
            .and_then(|summary| summary.resources.as_ref())
            .is_some_and(|resources| resources.parallel_gpu_tasks >= 2)
    {
        return Some("Running in parallel".to_owned());
    }
    None
}

/// Formats a MiB memory value compactly (`512 MiB`, `2.0 GiB`).
pub fn format_mib(mib: u32) -> String {
    if mib >= 1024 {
        format!("{:.1} GiB", mib as f64 / 1024.0)
    } else {
        format!("{mib} MiB")
    }
}

/// Formats the deterministic VRAM/RAM resource header strip inside the Tasks popover,
/// splitting secondary parallel-GPU and RAM metrics onto a second line so narrow popovers never clip.
pub fn format_resource_header(resources: &ResourceSummary) -> String {
    let mut primary = Vec::with_capacity(3);
    let mut secondary = Vec::with_capacity(2);
    if let Some(total) = resources.gpu_vram_total_mib {
        let used = resources
            .viewer_vram_mib
            .saturating_add(resources.plugins_vram_mib);
        primary.push(format!("VRAM {} / {}", format_mib(used), format_mib(total)));
        primary.push(format!("Viewer {}", format_mib(resources.viewer_vram_mib)));
        primary.push(format!(
            "Plugins {}",
            format_mib(resources.plugins_vram_mib)
        ));
        if resources.parallel_gpu_tasks >= 2 {
            secondary.push(format!("{} GPU parallel", resources.parallel_gpu_tasks));
        }
    } else {
        primary.push("VRAM unknown \u{00b7} serial GPU mode".to_owned());
    }
    if resources.plugins_ram_mib > 0 {
        if let Some(ram_total) = resources.ram_total_mib {
            secondary.push(format!(
                "RAM {} / {}",
                format_mib(resources.plugins_ram_mib),
                format_mib(ram_total)
            ));
        } else {
            secondary.push(format!("RAM {}", format_mib(resources.plugins_ram_mib)));
        }
    }
    let first = primary.join(" \u{00b7} ");
    if secondary.is_empty() {
        first
    } else {
        format!("{first}\n{}", secondary.join(" \u{00b7} "))
    }
}

/// Fill fraction (`0.0..=1.0`) for the popover's deterministic VRAM budget bar.
pub fn resource_vram_fraction(resources: &ResourceSummary) -> Option<f32> {
    let total = resources.gpu_vram_total_mib?;
    let usable = total.saturating_sub(resources.gpu_headroom_mib);
    let used =
        u64::from(resources.viewer_vram_mib).saturating_add(u64::from(resources.plugins_vram_mib));
    if usable == 0 {
        return Some(if used > 0 { 1.0 } else { 0.0 });
    }
    Some((used as f64 / usable as f64).clamp(0.0, 1.0) as f32)
}

/// Formats the compact per-task resource chip (`vram_mib`, `gpu_exclusive`, `priority`).
pub fn task_resource_chip(entry: &TaskEntry) -> Option<String> {
    let mut parts = Vec::with_capacity(3);
    if let Some(vram) = entry.vram_mib.filter(|&v| v > 0) {
        parts.push(format_mib(vram));
    }
    if entry.gpu_exclusive {
        parts.push("EXCL".to_owned());
    }
    if parts.is_empty() {
        if let Some(ram) = entry.ram_mib.filter(|&r| r > 0) {
            parts.push(format!("RAM {}", format_mib(ram)));
        }
    }
    if let Some(priority) = entry
        .priority
        .as_deref()
        .map(str::trim)
        .filter(|priority| !priority.is_empty())
    {
        let tag = match priority.to_ascii_lowercase().as_str() {
            "background" => "BG".to_owned(),
            "active" => "ACTIVE".to_owned(),
            "interactive" => "INTERACTIVE".to_owned(),
            other => other.to_uppercase(),
        };
        parts.push(tag);
    }
    (!parts.is_empty()).then(|| parts.join(" \u{00b7} "))
}

/// The caption of `key` for `entry`.
pub fn task_key_label(entry: &TaskEntry, key: TaskKey) -> &'static str {
    match key {
        TaskKey::PauseResume if entry.state == TaskState::Paused => "Resume",
        TaskKey::PauseResume => "Pause",
        TaskKey::Run => "Run",
        TaskKey::Cancel => "\u{00d7}",
    }
}

fn state_label(state: TaskState) -> &'static str {
    match state {
        TaskState::Running => "Running",
        TaskState::Paused => "Paused",
        TaskState::Waiting => "Waiting",
        TaskState::Failed => "Failed",
        TaskState::Queued => "Queued",
    }
}

/// Formats a remaining duration in seconds for the task header (e.g. `1h 2m 30s left`).
pub fn format_eta(seconds: u64) -> String {
    if seconds == 0 {
        return "<1s left".to_owned();
    }
    let hours = seconds / 3600;
    let minutes = (seconds % 3600) / 60;
    let secs = seconds % 60;
    if hours > 0 {
        format!("{hours}h {minutes}m {secs}s left")
    } else if minutes > 0 {
        format!("{minutes}m {secs}s left")
    } else {
        format!("{secs}s left")
    }
}

/// Formats a byte quantity compactly using decimal units (`B`, `KB`, `MB`, `GB`, `TB`).
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1_000.0;
    const MB: f64 = 1_000_000.0;
    const GB: f64 = 1_000_000_000.0;
    const TB: f64 = 1_000_000_000_000.0;
    let value = bytes as f64;
    if value >= TB {
        format!("{:.1} TB", value / TB)
    } else if value >= GB {
        format!("{:.1} GB", value / GB)
    } else if value >= MB {
        format!("{:.1} MB", value / MB)
    } else if value >= KB {
        format!("{:.0} KB", value / KB)
    } else {
        format!("{bytes} B")
    }
}

fn format_byte_progress(done: u64, total: u64) -> String {
    const KB: f64 = 1_000.0;
    const MB: f64 = 1_000_000.0;
    const GB: f64 = 1_000_000_000.0;
    const TB: f64 = 1_000_000_000_000.0;
    let done = done.min(total);
    let total_f = total as f64;
    let (unit, suffix, decimals) = if total_f >= TB {
        (TB, "TB", 1)
    } else if total_f >= GB {
        (GB, "GB", 1)
    } else if total_f >= MB {
        (MB, "MB", 1)
    } else if total_f >= KB {
        (KB, "KB", 0)
    } else {
        return format!("{done} / {total} B");
    };
    let done_f = done as f64;
    if done == 0 || done_f >= unit * 0.1 {
        if decimals == 1 {
            format!("{:.1} / {:.1} {suffix}", done_f / unit, total_f / unit)
        } else {
            format!("{:.0} / {:.0} {suffix}", done_f / unit, total_f / unit)
        }
    } else {
        format!("{} / {}", format_bytes(done), format_bytes(total))
    }
}

fn format_count(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (idx, ch) in digits.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

/// Whether a per-category breakdown row has finished all of its work.
pub fn detail_is_complete(detail: &TaskProgressDetail) -> bool {
    (detail.total_count > 0 && detail.done_count >= detail.total_count)
        || (detail.total_count == 0
            && detail.total_bytes > 0
            && detail.done_bytes >= detail.total_bytes)
}

/// Formats a per-category detail line's right-hand stats (`size · speed · count`).
pub fn format_detail_stats(detail: &TaskProgressDetail) -> String {
    let mut parts = Vec::with_capacity(3);
    if detail.total_bytes > 0 {
        parts.push(format_byte_progress(detail.done_bytes, detail.total_bytes));
    }
    if let Some(bps) = detail.bytes_per_sec.filter(|bps| *bps > 0) {
        parts.push(format!("{}/s", format_bytes(bps)));
    }
    if detail.total_count > 0 {
        parts.push(format!(
            "{} / {}",
            format_count(detail.done_count.min(detail.total_count)),
            format_count(detail.total_count)
        ));
    }
    parts.join(" \u{00b7} ")
}

/// A task's right-hand header readout: live ETA while running when reported,
/// otherwise "done / total" or its state when the total is not known.
pub fn task_count_text(entry: &TaskEntry) -> String {
    if entry.state == TaskState::Running && (entry.total == 0 || entry.done < entry.total) {
        if let Some(eta) = entry.eta_seconds {
            return format_eta(eta);
        }
    }
    if entry.total > 0 {
        format!("{} / {}", entry.done.min(entry.total), entry.total)
    } else {
        state_label(entry.state).to_owned()
    }
}

/// The lane badge: the lane's name in capitals, such as GPU, CPU or SCAN.
pub fn lane_badge(lane: &str) -> String {
    lane.trim()
        .chars()
        .take(6)
        .collect::<String>()
        .to_uppercase()
}

/// How much of a task is done, when it has a known total.
pub fn task_fraction(entry: &TaskEntry) -> Option<f32> {
    (entry.total > 0).then(|| (entry.done.min(entry.total) as f64 / entry.total as f64) as f32)
}

/// What the pill says: the status (or the active task), then how many
/// tasks run, wait in the queue and are paused. When none do, what the user
/// has to do for the one that is stuck.
pub fn pill_summary(status: Option<&str>, tasks: Option<&TaskSummary>) -> String {
    let status = status.map(str::trim).filter(|status| !status.is_empty());
    let Some(summary) = tasks.filter(|summary| summary_visible(summary)) else {
        return status.unwrap_or_default().to_owned();
    };
    // A task that waits uncounted goes nowhere until the user does something.
    let blocked = (status.is_none() && summary.running + summary.queued + summary.paused == 0)
        .then(|| {
            let mut tasks = summary.tasks.iter();
            tasks.find(|task| task.state == TaskState::Waiting)
        })
        .flatten();
    let lead = status.map(str::to_owned).or_else(|| {
        summary
            .tasks
            .iter()
            .find(|task| task.state == TaskState::Running)
            .or(blocked)
            .or(summary.tasks.first())
            .map(|task| crate::truncate_ui_label(&task.label, TASK_LABEL_CHARS))
    });
    let mut parts: Vec<String> = lead.into_iter().filter(|lead| !lead.is_empty()).collect();
    for (count, what) in [
        (summary.running, "running"),
        (summary.queued, "queued"),
        (summary.paused, "paused"),
    ] {
        if count > 0 {
            parts.push(format!("{count} {what}"));
        }
    }
    if let (Some(task), Some(lead)) = (blocked, parts.first_mut()) {
        lead.push_str(" paused");
        parts.extend(task.reason.clone());
    }
    parts.join(" \u{00b7} ")
}

/// How the pill's bar shows the queue.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BarFill {
    /// No queue, or nothing to measure.
    Hidden,
    /// This fraction of the known total is done.
    Fraction(f32),
    /// Work runs with no known total: a segment slides back and forth.
    Pulse,
}

/// The pill's bar for `tasks`.
pub fn bar_fill(tasks: Option<&TaskSummary>) -> BarFill {
    match tasks.filter(|summary| summary_visible(summary)) {
        Some(summary) if summary.total > 0 => BarFill::Fraction(
            (summary.done.min(summary.total) as f64 / summary.total as f64) as f32,
        ),
        Some(summary) if summary.running > 0 => BarFill::Pulse,
        _ => BarFill::Hidden,
    }
}

/// Where the sliding segment starts, in percent of the bar, `elapsed`
/// seconds in: across and back once per period.
pub fn pulse_left_percent(elapsed: f32) -> f32 {
    let phase = (elapsed / PULSE_PERIOD_SECS).rem_euclid(1.0);
    let there_and_back = 1.0 - (2.0 * phase - 1.0).abs();
    there_and_back * (100.0 - PULSE_WIDTH_PERCENT)
}

#[derive(Component)]
pub struct SessionPill;

#[derive(Component)]
pub struct SessionPillText;

/// The popover's task rows: they scroll when the window is too short for
/// them, so the footer below them stays in reach.
#[derive(Component)]
#[doc(hidden)]
pub struct SessionTaskList;

/// Space between the dock and gizmo, sized by the HUD frame.
#[derive(Component)]
pub(crate) struct SessionPillLane;

/// A press target of the session HUD.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionHudButton {
    /// The pill: opens and closes the task list.
    Pill,
    /// A key of a task row.
    Task { row: usize, key: TaskKey },
    /// Lends the GPU to plugins, or takes it back.
    LendGpu,
    /// Closes the task list.
    Close,
}

/// The task id last rendered onto a row's control key, so a press never hits
/// a neighbour if the list shifts in the same frame.
#[derive(Component, Default)]
#[doc(hidden)]
pub struct RenderedTaskId(Option<String>);

/// A node the session HUD shows, hides or sizes.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum SessionPart {
    Bar,
    BarFill,
    Popover,
    ResourceStrip,
    ResourceBar,
    ResourceBarFill,
    Row(usize),
    Reason(usize),
    RowBar(usize),
    RowBarFill(usize),
    Badge(usize),
    ResourceChip(usize),
    Key(usize, TaskKey),
    DetailRow(usize, usize),
    More,
}

/// A text the session HUD writes.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum SessionText {
    ResourceHeader,
    Label(usize),
    Count(usize),
    Reason(usize),
    Badge(usize),
    ResourceChip(usize),
    Key(usize, TaskKey),
    DetailLabel(usize, usize),
    DetailStats(usize, usize),
    More,
}

fn hud_text(role: TextRole, ink: LabelInk) -> impl Bundle {
    (
        Text::default(),
        TextFont::default(),
        TextColor::default(),
        HudInk::new(role, ink),
    )
}

pub(crate) fn spawn_session_hud(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            SessionPillLane,
            Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(HUD_INSET),
                height: Val::Px(HUD_DOCK_HEIGHT),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
        ))
        .with_children(|center| {
            // Anchor the popover to the fixed pill lane rather than the pill
            // itself so changing pill summary text never shifts the task list.
            spawn_popover(center);
            center
                .spawn(Node {
                    max_width: Val::Percent(100.0),
                    max_height: Val::Percent(100.0),
                    ..default()
                })
                .with_children(spawn_pill);
        });
}

fn spawn_pill(anchor: &mut ChildSpawnerCommands) {
    anchor
        .spawn((
            SessionPill,
            Button,
            Node {
                display: Display::None,
                min_width: Val::Px(PILL_MIN_WIDTH),
                max_width: Val::Percent(100.0),
                max_height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                padding: UiRect::axes(Val::Px(12.0), Val::Px(5.0)),
                overflow: Overflow::clip(),
                ..default()
            },
            Interaction::default(),
            FocusPolicy::Block,
            SessionHudButton::Pill,
            Chassis::floating(),
            floating_drop_shadow(),
        ))
        .with_children(|pill| {
            pill.spawn((
                SessionPillText,
                TextLayout::new_with_no_wrap(),
                hud_text(TextRole::Body, LabelInk::Secondary),
            ));
            pill.spawn((
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    left: Val::Px(10.0),
                    right: Val::Px(10.0),
                    bottom: Val::Px(1.0),
                    height: Val::Px(BAR_HEIGHT),
                    overflow: Overflow::clip(),
                    border_radius: BorderRadius::all(Val::Px(BAR_HEIGHT * 0.5)),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                PanelFill::Track,
                SessionPart::Bar,
            ))
            .with_child((
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(0.0),
                    bottom: Val::Px(0.0),
                    left: Val::Percent(0.0),
                    width: Val::Percent(0.0),
                    border_radius: BorderRadius::all(Val::Px(BAR_HEIGHT * 0.5)),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                PanelFill::Progress,
                SessionPart::BarFill,
            ));
        });
}

fn spawn_popover(anchor: &mut ChildSpawnerCommands) {
    anchor
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                width: Val::Px(POPOVER_WIDTH),
                min_width: Val::Px(POPOVER_WIDTH),
                max_width: Val::Px(POPOVER_WIDTH),
                padding: UiRect::all(Val::Px(10.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                overflow: Overflow::clip(),
                ..default()
            },
            Chassis::floating(),
            floating_drop_shadow(),
            GlobalZIndex(POPOVER_Z_INDEX),
            Interaction::default(),
            FocusPolicy::Block,
            SessionPart::Popover,
        ))
        .with_children(|popover| {
            popover.spawn((
                EngravedLabel::new("Tasks").with_ink(LabelInk::Header),
                Node {
                    flex_shrink: 0.0,
                    ..default()
                },
            ));
            popover
                .spawn((
                    Node {
                        display: Display::None,
                        width: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(4.0),
                        flex_shrink: 0.0,
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    SessionPart::ResourceStrip,
                ))
                .with_children(|strip| {
                    strip.spawn((
                        hud_text(TextRole::Mono, LabelInk::Secondary),
                        TextLayout::new_with_linebreak(LineBreak::WordOrCharacter),
                        Node {
                            width: Val::Percent(100.0),
                            ..default()
                        },
                        SessionText::ResourceHeader,
                    ));
                    strip
                        .spawn((
                            Node {
                                display: Display::None,
                                width: Val::Percent(100.0),
                                height: Val::Px(ROW_BAR_HEIGHT),
                                overflow: Overflow::clip(),
                                ..default()
                            },
                            BackgroundColor(Color::NONE),
                            PanelFill::Track,
                            SessionPart::ResourceBar,
                        ))
                        .with_child((
                            Node {
                                width: Val::Percent(0.0),
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(Color::NONE),
                            PanelFill::Progress,
                            SessionPart::ResourceBarFill,
                        ));
                });
            popover
                .spawn((
                    Node {
                        width: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(6.0),
                        flex_shrink: 1.0,
                        min_height: Val::Px(0.0),
                        overflow: Overflow::scroll_y(),
                        ..default()
                    },
                    ScrollPosition::default(),
                    RelativeCursorPosition::default(),
                    SessionTaskList,
                ))
                .with_children(|list| {
                    for row in 0..MAX_POPOVER_ROWS {
                        spawn_task_row(list, row);
                    }
                    list.spawn((
                        hud_text(TextRole::Label, LabelInk::Muted),
                        Node {
                            display: Display::None,
                            flex_shrink: 0.0,
                            ..default()
                        },
                        SessionPart::More,
                        SessionText::More,
                    ));
                });
            popover
                .spawn(Node {
                    width: Val::Percent(100.0),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    column_gap: Val::Px(8.0),
                    flex_shrink: 0.0,
                    ..default()
                })
                .with_children(|footer| {
                    footer
                        .spawn((task_key_node(), HudKey::flat(), SessionHudButton::LendGpu))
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
                            key.spawn((Text::new("Lend GPU to plugins"), HudKeyLabel));
                        });
                    footer
                        .spawn((task_key_node(), HudKey::raised(), SessionHudButton::Close))
                        .with_child((Text::new("\u{00d7}"), HudKeyLabel));
                });
        });
}

fn task_key_node() -> Node {
    Node {
        height: Val::Px(TASK_KEY_HEIGHT),
        padding: UiRect::horizontal(Val::Px(8.0)),
        column_gap: Val::Px(6.0),
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        flex_shrink: 0.0,
        ..default()
    }
}

/// One pooled task row: label, lane and count; the reason it waits; its bar
/// and keys.
fn spawn_task_row(popover: &mut ChildSpawnerCommands, row: usize) {
    popover
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                min_width: Val::Px(0.0),
                padding: UiRect::axes(Val::Px(8.0), Val::Px(6.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(4.0),
                flex_shrink: 0.0,
                overflow: Overflow::clip(),
                ..default()
            },
            Chassis::well(),
            SessionPart::Row(row),
        ))
        .with_children(|task| {
            task.spawn(Node {
                width: Val::Percent(100.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|line| {
                line.spawn((
                    hud_text(TextRole::Body, LabelInk::Primary),
                    TextLayout::new_with_no_wrap(),
                    Node {
                        flex_grow: 1.0,
                        min_width: Val::Px(0.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    SessionText::Label(row),
                ));
                line.spawn((
                    Node {
                        display: Display::None,
                        padding: UiRect::horizontal(Val::Px(6.0)),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    Chassis::raised().with_radius(6.0),
                    SessionPart::Badge(row),
                ))
                .with_child((
                    hud_text(TextRole::Mono, LabelInk::Muted),
                    SessionText::Badge(row),
                ));
                line.spawn((
                    Node {
                        display: Display::None,
                        padding: UiRect::horizontal(Val::Px(6.0)),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    Chassis::raised().with_radius(6.0),
                    SessionPart::ResourceChip(row),
                ))
                .with_child((
                    hud_text(TextRole::Mono, LabelInk::Secondary),
                    TextLayout::new_with_no_wrap(),
                    SessionText::ResourceChip(row),
                ));
                line.spawn((
                    hud_text(TextRole::Mono, LabelInk::Secondary),
                    TextLayout::new_with_no_wrap(),
                    Node {
                        flex_shrink: 0.0,
                        ..default()
                    },
                    SessionText::Count(row),
                ));
            });
            task.spawn((
                hud_text(TextRole::Body, LabelInk::Muted),
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    min_width: Val::Px(0.0),
                    overflow: Overflow::clip(),
                    ..default()
                },
                SessionPart::Reason(row),
                SessionText::Reason(row),
            ));
            task.spawn(Node {
                width: Val::Percent(100.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                ..default()
            })
            .with_children(|line| {
                line.spawn((
                    Node {
                        flex_grow: 1.0,
                        height: Val::Px(ROW_BAR_HEIGHT),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    PanelFill::Track,
                    SessionPart::RowBar(row),
                ))
                .with_child((
                    Node {
                        width: Val::Percent(0.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    PanelFill::Progress,
                    SessionPart::RowBarFill(row),
                ));
                for key in TASK_KEYS {
                    line.spawn((
                        Node {
                            display: Display::None,
                            ..task_key_node()
                        },
                        HudKey::raised(),
                        SessionHudButton::Task { row, key },
                        RenderedTaskId::default(),
                        SessionPart::Key(row, key),
                    ))
                    .with_child((
                        Text::default(),
                        HudKeyLabel,
                        SessionText::Key(row, key),
                    ));
                }
            });
            for detail in 0..MAX_DETAIL_ROWS {
                task.spawn((
                    Node {
                        display: Display::None,
                        width: Val::Percent(100.0),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::SpaceBetween,
                        column_gap: Val::Px(8.0),
                        ..default()
                    },
                    SessionPart::DetailRow(row, detail),
                ))
                .with_children(|line| {
                    line.spawn((
                        hud_text(TextRole::Label, LabelInk::Secondary),
                        TextLayout::new_with_no_wrap(),
                        Node {
                            flex_shrink: 0.0,
                            ..default()
                        },
                        SessionText::DetailLabel(row, detail),
                    ));
                    line.spawn((
                        hud_text(TextRole::Label, LabelInk::Secondary),
                        TextLayout::new_with_no_wrap(),
                        Node {
                            min_width: Val::Px(0.0),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        SessionText::DetailStats(row, detail),
                    ));
                });
            }
        });
}

/// What the HUD last drew: while it matches the state, nothing is redrawn.
#[derive(Default)]
#[doc(hidden)]
pub struct SessionHudSeen {
    primed: bool,
    rev: Option<u64>,
    status: Option<String>,
    popover_open: bool,
    lend_gpu: bool,
    paused: bool,
}

impl SessionHudSeen {
    fn matches(&self, state: &SessionHudState, paused: bool) -> bool {
        self.primed
            && self.rev == state.tasks.as_ref().map(|tasks| tasks.rev)
            && self.status == state.status
            && self.popover_open == state.popover_open
            && self.lend_gpu == state.lend_gpu_to_plugins
            && self.paused == paused
    }

    fn remember(&mut self, state: &SessionHudState, paused: bool) {
        self.primed = true;
        self.rev = state.tasks.as_ref().map(|tasks| tasks.rev);
        self.status.clone_from(&state.status);
        self.popover_open = state.popover_open;
        self.lend_gpu = state.lend_gpu_to_plugins;
        self.paused = paused;
    }
}

/// Whether a menu covers the HUD: the task list then neither shows nor
/// takes clicks meant for the menu.
fn menu_open(pause_menu: Option<&PauseMenuState>) -> bool {
    pause_menu.is_some_and(|pause_menu| pause_menu.paused)
}

type PillQuery<'w, 's> = Query<'w, 's, &'static mut Node, With<SessionPill>>;
type PartQuery<'w, 's> =
    Query<'w, 's, (&'static SessionPart, &'static mut Node), Without<SessionPill>>;
type PillTextQuery<'w, 's> = Query<'w, 's, &'static mut Text, With<SessionPillText>>;
type PartTextQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static SessionText,
        &'static mut Text,
        Option<&'static mut HudInk>,
    ),
    Without<SessionPillText>,
>;

/// Brings the pill, its bar and the popover in step with the state, and
/// only when the queue's revision, the status, the popover or the menu
/// changed. The bar slides only while the pill can be seen.
#[allow(clippy::too_many_arguments)]
pub fn update_session_hud(
    state: Res<SessionHudState>,
    time: Option<Res<Time<Real>>>,
    hud: Option<Res<HudVisibility>>,
    pause_menu: Option<Res<PauseMenuState>>,
    mut seen: Local<SessionHudSeen>,
    mut pills: PillQuery,
    mut parts: PartQuery,
    mut labels: PillTextQuery,
    mut texts: PartTextQuery,
    mut keys: Query<(&SessionHudButton, &mut HudKey, Option<&mut RenderedTaskId>)>,
    fresh: Query<(), Added<SessionPill>>,
) {
    let fill = bar_fill(state.tasks.as_ref());
    let paused = menu_open(pause_menu.as_deref());
    // Nodes spawned since the last draw have never been filled in.
    if seen.matches(&state, paused) && fresh.is_empty() {
        // The one thing that moves with nothing new: a bar sliding while
        // work runs with no known total, and only where it can be seen.
        let pill_seen = !paused
            && !hud.as_deref().is_some_and(|hud| hud.hidden)
            && pills.iter().any(|pill| pill.display != Display::None);
        if fill == BarFill::Pulse && pill_seen {
            let elapsed = time.as_deref().map_or(0.0, Time::elapsed_secs);
            for (part, mut node) in &mut parts {
                if *part == SessionPart::BarFill {
                    let left = Val::Percent(pulse_left_percent(elapsed));
                    set_field(&mut node, |node| &mut node.left, left);
                }
            }
        }
        return;
    }
    seen.remember(&state, paused);

    let summary = pill_summary(state.status.as_deref(), state.tasks.as_ref());
    for mut pill in &mut pills {
        set_field(
            &mut pill,
            |pill| &mut pill.display,
            display_if(!summary.is_empty()),
        );
    }
    for mut label in &mut labels {
        if label.0 != summary {
            label.0.clone_from(&summary);
        }
    }
    let tasks: &[TaskEntry] = state
        .tasks
        .as_ref()
        .map_or(&[], |summary| summary.tasks.as_slice());
    let popover = state.popover_open && state.has_visible_tasks() && !paused;
    let pill_seen = !paused && !hud.as_deref().is_some_and(|hud| hud.hidden) && !summary.is_empty();
    let elapsed = time.as_deref().map_or(0.0, Time::elapsed_secs);
    for (part, mut node) in &mut parts {
        match *part {
            SessionPart::Bar => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(fill != BarFill::Hidden),
                );
            }
            SessionPart::BarFill => match fill {
                BarFill::Fraction(fraction) => {
                    set_field(&mut node, |node| &mut node.left, Val::Percent(0.0));
                    set_field(
                        &mut node,
                        |node| &mut node.width,
                        Val::Percent(fraction * 100.0),
                    );
                }
                BarFill::Pulse => {
                    if pill_seen {
                        set_field(
                            &mut node,
                            |node| &mut node.left,
                            Val::Percent(pulse_left_percent(elapsed)),
                        );
                    }
                    set_field(
                        &mut node,
                        |node| &mut node.width,
                        Val::Percent(PULSE_WIDTH_PERCENT),
                    );
                }
                BarFill::Hidden => {
                    set_field(&mut node, |node| &mut node.left, Val::Percent(0.0));
                    set_field(&mut node, |node| &mut node.width, Val::Percent(0.0));
                }
            },
            SessionPart::Popover => {
                set_field(&mut node, |node| &mut node.display, display_if(popover))
            }
            SessionPart::ResourceStrip => {
                let shown = state
                    .tasks
                    .as_ref()
                    .and_then(|summary| summary.resources.as_ref())
                    .is_some();
                set_field(&mut node, |node| &mut node.display, display_if(shown));
            }
            SessionPart::ResourceBar => {
                let shown = state
                    .tasks
                    .as_ref()
                    .and_then(|summary| summary.resources.as_ref())
                    .and_then(resource_vram_fraction)
                    .is_some();
                set_field(&mut node, |node| &mut node.display, display_if(shown));
            }
            SessionPart::ResourceBarFill => {
                let fraction = state
                    .tasks
                    .as_ref()
                    .and_then(|summary| summary.resources.as_ref())
                    .and_then(resource_vram_fraction)
                    .unwrap_or(0.0);
                set_field(
                    &mut node,
                    |node| &mut node.width,
                    Val::Percent(fraction * 100.0),
                );
            }
            SessionPart::Row(row) => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(row < tasks.len()),
                );
            }
            SessionPart::Reason(row) => {
                let shown = tasks
                    .get(row)
                    .and_then(|task| task_reason_text(task, state.tasks.as_ref()))
                    .is_some();
                set_field(&mut node, |node| &mut node.display, display_if(shown));
            }
            SessionPart::RowBar(row) => {
                let shown = tasks.get(row).and_then(task_fraction).is_some();
                set_field(&mut node, |node| &mut node.display, display_if(shown));
            }
            SessionPart::RowBarFill(row) => {
                let fraction = tasks.get(row).and_then(task_fraction).unwrap_or(0.0);
                set_field(
                    &mut node,
                    |node| &mut node.width,
                    Val::Percent(fraction * 100.0),
                );
            }
            SessionPart::Badge(row) => {
                let shown = tasks
                    .get(row)
                    .is_some_and(|task| !task.lane.trim().is_empty());
                set_field(&mut node, |node| &mut node.display, display_if(shown));
            }
            SessionPart::ResourceChip(row) => {
                let shown = tasks.get(row).and_then(task_resource_chip).is_some();
                set_field(&mut node, |node| &mut node.display, display_if(shown));
            }
            SessionPart::Key(row, key) => {
                let shown = tasks
                    .get(row)
                    .is_some_and(|task| task_action(task, key).is_some());
                set_field(&mut node, |node| &mut node.display, display_if(shown));
            }
            SessionPart::DetailRow(row, idx) => {
                let shown = tasks
                    .get(row)
                    .and_then(|task| task.details.get(idx))
                    .is_some();
                set_field(&mut node, |node| &mut node.display, display_if(shown));
            }
            SessionPart::More => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(tasks.len() > MAX_POPOVER_ROWS),
                );
            }
        }
    }
    for (kind, mut text, ink) in &mut texts {
        let mut detail_ink = None;
        let value = match *kind {
            SessionText::ResourceHeader => state
                .tasks
                .as_ref()
                .and_then(|summary| summary.resources.as_ref())
                .map(format_resource_header)
                .unwrap_or_default(),
            SessionText::Label(row) => tasks
                .get(row)
                .map(|task| crate::truncate_ui_label(&task.label, TASK_LABEL_CHARS))
                .unwrap_or_default(),
            SessionText::Count(row) => tasks.get(row).map(task_count_text).unwrap_or_default(),
            SessionText::Reason(row) => tasks
                .get(row)
                .and_then(|task| task_reason_text(task, state.tasks.as_ref()))
                .map(|reason| crate::truncate_ui_label(&reason, TASK_REASON_CHARS))
                .unwrap_or_default(),
            SessionText::Badge(row) => tasks
                .get(row)
                .map(|task| lane_badge(&task.lane))
                .unwrap_or_default(),
            SessionText::ResourceChip(row) => tasks
                .get(row)
                .and_then(task_resource_chip)
                .unwrap_or_default(),
            SessionText::Key(row, key) => tasks
                .get(row)
                .map(|task| task_key_label(task, key).to_owned())
                .unwrap_or_default(),
            SessionText::DetailLabel(row, idx) => tasks
                .get(row)
                .and_then(|task| task.details.get(idx))
                .map(|detail| {
                    detail_ink = Some(if detail_is_complete(detail) {
                        LabelInk::Muted
                    } else {
                        LabelInk::Secondary
                    });
                    detail.label.clone()
                })
                .unwrap_or_default(),
            SessionText::DetailStats(row, idx) => tasks
                .get(row)
                .and_then(|task| task.details.get(idx))
                .map(|detail| {
                    detail_ink = Some(if detail_is_complete(detail) {
                        LabelInk::Muted
                    } else {
                        LabelInk::Secondary
                    });
                    format_detail_stats(detail)
                })
                .unwrap_or_default(),
            SessionText::More => tasks
                .len()
                .checked_sub(MAX_POPOVER_ROWS)
                .filter(|more| *more > 0)
                .map(|more| format!("+{more} more"))
                .unwrap_or_default(),
        };
        if text.0 != value {
            text.0 = value;
        }
        if let (Some(target_ink), Some(mut hud_ink)) = (detail_ink, ink) {
            hud_ink.set_if_neq(HudInk::new(TextRole::Label, target_ink));
        }
    }
    for (button, mut key, rendered) in &mut keys {
        match *button {
            SessionHudButton::LendGpu => {
                let next = key.with_selected(state.lend_gpu_to_plugins);
                key.set_if_neq(next);
            }
            SessionHudButton::Task { row, .. } => {
                if let Some(mut rendered) = rendered {
                    let next = tasks.get(row).map(|task| task.id.as_str());
                    if rendered.0.as_deref() != next {
                        rendered.0 = next.map(str::to_owned);
                    }
                }
            }
            SessionHudButton::Pill | SessionHudButton::Close => {}
        }
    }
}

type SessionButtonQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Interaction,
        &'static SessionHudButton,
        Option<&'static RenderedTaskId>,
    ),
    (Changed<Interaction>, With<Button>),
>;

/// Carries presses on the pill, the task keys, the GPU lending key and the
/// close key into the state; task actions wait in
/// [`SessionHudState::pending_task_controls`] for the viewer to send.
pub fn handle_session_hud_buttons(
    mut state: ResMut<SessionHudState>,
    pause_menu: Option<Res<PauseMenuState>>,
    buttons: SessionButtonQuery,
) {
    // A menu over the HUD closes the task list, so it is shut when the
    // menu goes rather than back over the scene.
    if menu_open(pause_menu.as_deref()) {
        if state.popover_open {
            state.popover_open = false;
        }
        return;
    }
    for (interaction, button, rendered) in &buttons {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match *button {
            SessionHudButton::Pill => state.toggle_popover(),
            SessionHudButton::Task { row, key } => match rendered {
                Some(rendered) => {
                    if let Some(id) = rendered.0.as_deref() {
                        state.press_task_id(id, key);
                    }
                }
                None => state.press_task(row, key),
            },
            SessionHudButton::LendGpu => {
                state.lend_gpu_to_plugins = !state.lend_gpu_to_plugins;
            }
            SessionHudButton::Close => state.popover_open = false,
        }
    }
}

/// Scrolls the task list with the wheel while the pointer is over it, and
/// keeps it within its rows.
pub(crate) fn scroll_session_tasks(
    mut wheel: MessageReader<MouseWheel>,
    mut lists: Query<
        (&mut ScrollPosition, &RelativeCursorPosition, &ComputedNode),
        With<SessionTaskList>,
    >,
) {
    let pixels: f32 = wheel
        .read()
        .map(|event| match event.unit {
            MouseScrollUnit::Line => event.y * WHEEL_LINE_PIXELS,
            MouseScrollUnit::Pixel => event.y,
        })
        .sum();
    for (mut scroll, cursor, computed) in &mut lists {
        let scale = computed.inverse_scale_factor();
        let max_scroll = ((computed.content_size.y - computed.size().y) * scale).max(0.0);
        let delta = if cursor.cursor_over() { pixels } else { 0.0 };
        let y = (scroll.y - delta).clamp(0.0, max_scroll);
        if scroll.y != y {
            scroll.y = y;
        }
    }
}

type LaneRectQuery<'w, 's> = Query<
    'w,
    's,
    (&'static ComputedNode, &'static UiGlobalTransform),
    (With<SessionPillLane>, Without<SessionPill>),
>;

/// Holds the popover right above the pill, centered on its fixed lane and
/// locked to a stable width inside the HUD frame.
pub(crate) fn fit_session_popover(
    windows: Query<&Window, With<PrimaryWindow>>,
    lanes: LaneRectQuery,
    pills: Query<(&ComputedNode, &UiGlobalTransform), With<SessionPill>>,
    mut popovers: Query<(&SessionPart, &mut Node)>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let Ok((pill, transform)) = pills.single() else {
        return;
    };
    let frame = hud_safe_frame(window.resolution.size());
    let pill = crate::choice_control::logical_rect(pill, transform);
    let anchor = lanes
        .single()
        .ok()
        .map(|(lane, lane_transform)| crate::choice_control::logical_rect(lane, lane_transform))
        .unwrap_or(pill);
    for (part, mut node) in &mut popovers {
        if *part != SessionPart::Popover || node.display == Display::None {
            continue;
        }
        let room = (frame.width() - 2.0 * HUD_INSET).max(0.0);
        let width = POPOVER_WIDTH.min(room);
        let left = (anchor.center().x - width * 0.5)
            .min(frame.max.x - HUD_INSET - width)
            .max(frame.min.x + HUD_INSET);
        set_field(&mut node, |node| &mut node.width, Val::Px(width));
        set_field(&mut node, |node| &mut node.min_width, Val::Px(width));
        set_field(&mut node, |node| &mut node.max_width, Val::Px(width));
        set_field(
            &mut node,
            |node| &mut node.left,
            Val::Px(left - anchor.min.x),
        );
        set_field(
            &mut node,
            |node| &mut node.bottom,
            Val::Px((anchor.max.y - pill.min.y + HUD_GAP).max(0.0)),
        );
        set_field(
            &mut node,
            |node| &mut node.max_height,
            Val::Px((pill.min.y - HUD_GAP - HUD_INSET).max(0.0)),
        );
    }
}

// Notices live outside HudPanels so feedback still shows with the HUD hidden.
pub(crate) fn style_viewer_notices(
    mut commands: Commands,
    mut panels: Query<(Entity, &ViewerUiPanel, &Children, &mut Node), Added<ViewerUiPanel>>,
) {
    for (entity, kind, children, mut node) in &mut panels {
        if !matches!(kind, ViewerUiPanel::Notices) {
            continue;
        }
        node.border = UiRect::ZERO;
        commands
            .entity(entity)
            .remove::<(BackgroundColor, BorderColor)>()
            .insert((Chassis::floating(), floating_drop_shadow()));
        for child in children.iter() {
            commands
                .entity(child)
                .insert(HudInk::new(TextRole::Body, LabelInk::Primary));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    fn entry(id: &str, state: TaskState, done: u64, total: u64, lane: &str) -> TaskEntry {
        TaskEntry {
            id: id.to_owned(),
            label: format!("Task {id}"),
            state,
            reason: None,
            done,
            total,
            lane: lane.to_owned(),
            can_pause: true,
            can_cancel: true,
            ..Default::default()
        }
    }

    fn summary(rev: u64, tasks: Vec<TaskEntry>) -> TaskSummary {
        let count = |state| tasks.iter().filter(|task| task.state == state).count() as u32;
        TaskSummary {
            rev,
            running: count(TaskState::Running),
            queued: count(TaskState::Queued),
            paused: count(TaskState::Paused),
            done: tasks.iter().map(|task| task.done).sum(),
            total: tasks.iter().map(|task| task.total).sum(),
            tasks,
            resources: None,
        }
    }

    /// How many session HUD texts and nodes changed in the last update.
    #[derive(Resource, Default)]
    struct Churn {
        texts: usize,
        nodes: Vec<SessionPart>,
        pill: usize,
    }

    type ChurnTextQuery<'w, 's> =
        Query<'w, 's, Ref<'static, Text>, Or<(With<SessionText>, With<SessionPillText>)>>;

    fn count_churn(
        mut churn: ResMut<Churn>,
        texts: ChurnTextQuery,
        parts: Query<(&SessionPart, Ref<Node>)>,
        pills: Query<Ref<Node>, With<SessionPill>>,
    ) {
        churn.texts = texts.iter().filter(|text| text.is_changed()).count();
        churn.nodes = parts
            .iter()
            .filter(|(_, node)| node.is_changed())
            .map(|(part, _)| *part)
            .collect();
        churn.pill = pills.iter().filter(|node| node.is_changed()).count();
    }

    fn hud_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                100,
            )))
            .init_resource::<SessionHudState>()
            .init_resource::<Churn>()
            .add_systems(
                Update,
                (handle_session_hud_buttons, update_session_hud, count_churn).chain(),
            );
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(spawn_session_hud);
        app.world_mut().flush();
        app.update();
        app
    }

    fn part_node(app: &mut App, wanted: SessionPart) -> Node {
        let world = app.world_mut();
        let mut parts = world.query::<(&SessionPart, &Node)>();
        parts
            .iter(world)
            .find(|(part, _)| **part == wanted)
            .map(|(_, node)| node.clone())
            .expect("part spawned")
    }

    fn text_of(app: &mut App, wanted: SessionText) -> String {
        let world = app.world_mut();
        let mut texts = world.query::<(&SessionText, &Text)>();
        texts
            .iter(world)
            .find(|(text, _)| **text == wanted)
            .map(|(_, text)| text.0.clone())
            .expect("text spawned")
    }

    fn pill(app: &mut App) -> (Display, String) {
        let world = app.world_mut();
        let display = world
            .query_filtered::<&Node, With<SessionPill>>()
            .single(world)
            .unwrap()
            .display;
        let text = world
            .query_filtered::<&Text, With<SessionPillText>>()
            .single(world)
            .unwrap()
            .0
            .clone();
        (display, text)
    }

    fn assert_percent(value: Val, expected: f32) {
        let Val::Percent(percent) = value else {
            panic!("expected a percentage, got {value:?}");
        };
        assert!((percent - expected).abs() < 1e-3, "{percent} != {expected}");
    }

    fn press(app: &mut App, wanted: SessionHudButton) {
        let world = app.world_mut();
        let mut buttons = world.query::<(&SessionHudButton, &mut Interaction)>();
        for (button, mut interaction) in buttons.iter_mut(world) {
            if *button == wanted {
                *interaction = Interaction::Pressed;
            }
        }
        app.update();
        let world = app.world_mut();
        let mut buttons = world.query::<&mut Interaction>();
        for mut interaction in buttons.iter_mut(world) {
            *interaction = Interaction::None;
        }
    }

    #[test]
    fn the_pill_hides_with_nothing_to_say_and_summarizes_the_queue() {
        let mut app = hud_app();
        assert_eq!(pill(&mut app).0, Display::None);

        app.world_mut().resource_mut::<SessionHudState>().status = Some("Loading".to_owned());
        app.update();
        assert_eq!(pill(&mut app), (Display::Flex, "Loading".to_owned()));
        assert_eq!(part_node(&mut app, SessionPart::Bar).display, Display::None);

        {
            let mut state = app.world_mut().resource_mut::<SessionHudState>();
            state.status = None;
            state.tasks = Some(summary(
                1,
                vec![
                    entry("a", TaskState::Running, 120, 400, "gpu"),
                    entry("b", TaskState::Queued, 0, 0, "cpu"),
                    entry("c", TaskState::Queued, 0, 0, "scan"),
                ],
            ));
        }
        app.update();
        assert_eq!(
            pill(&mut app),
            (
                Display::Flex,
                "Task a \u{00b7} 1 running \u{00b7} 2 queued".to_owned()
            )
        );
        assert_eq!(part_node(&mut app, SessionPart::Bar).display, Display::Flex);
        assert_percent(part_node(&mut app, SessionPart::BarFill).width, 30.0);
    }

    #[test]
    fn an_unchanged_revision_touches_no_text_or_node() {
        let mut app = hud_app();
        {
            let mut state = app.world_mut().resource_mut::<SessionHudState>();
            state.status = Some("Scanning".to_owned());
            state.tasks = Some(summary(
                7,
                vec![entry("a", TaskState::Running, 1, 4, "gpu")],
            ));
        }
        app.update();
        assert!(
            app.world().resource::<Churn>().texts > 0,
            "the first draw writes"
        );

        // The state is touched but says the same: nothing is redrawn.
        for _ in 0..3 {
            let mut state = app.world_mut().resource_mut::<SessionHudState>();
            state.status = Some("Scanning".to_owned());
            if let Some(tasks) = state.tasks.as_mut() {
                tasks.tasks[0].label = "renamed without a new revision".to_owned();
            }
            app.update();
            let churn = app.world().resource::<Churn>();
            assert_eq!(churn.texts, 0);
            assert!(churn.nodes.is_empty(), "{:?}", churn.nodes);
            assert_eq!(churn.pill, 0);
        }

        // A new revision redraws.
        app.world_mut()
            .resource_mut::<SessionHudState>()
            .tasks
            .as_mut()
            .unwrap()
            .rev = 8;
        app.update();
        assert!(app.world().resource::<Churn>().texts > 0);
        assert_eq!(
            text_of(&mut app, SessionText::Label(0)),
            "renamed without a new revision"
        );
    }

    #[test]
    fn work_without_a_total_slides_only_the_bar() {
        let mut app = hud_app();
        app.world_mut().resource_mut::<SessionHudState>().tasks = Some(summary(
            1,
            vec![entry("a", TaskState::Running, 0, 0, "cpu")],
        ));
        app.update();
        assert_eq!(
            part_node(&mut app, SessionPart::BarFill).width,
            Val::Percent(PULSE_WIDTH_PERCENT)
        );
        let before = part_node(&mut app, SessionPart::BarFill).left;
        app.update();
        let churn = app.world().resource::<Churn>();
        assert_eq!(churn.texts, 0);
        assert_eq!(churn.nodes, [SessionPart::BarFill]);
        assert_ne!(part_node(&mut app, SessionPart::BarFill).left, before);
    }

    #[test]
    fn progress_math_and_labels() {
        assert_eq!(bar_fill(None), BarFill::Hidden);
        assert_eq!(bar_fill(Some(&summary(1, Vec::new()))), BarFill::Hidden);
        let half = summary(1, vec![entry("a", TaskState::Running, 50, 100, "gpu")]);
        assert_eq!(bar_fill(Some(&half)), BarFill::Fraction(0.5));
        let over = summary(1, vec![entry("a", TaskState::Running, 500, 100, "gpu")]);
        assert_eq!(bar_fill(Some(&over)), BarFill::Fraction(1.0));
        let open = summary(1, vec![entry("a", TaskState::Running, 3, 0, "gpu")]);
        assert_eq!(bar_fill(Some(&open)), BarFill::Pulse);
        let waiting = summary(1, vec![entry("a", TaskState::Queued, 0, 0, "gpu")]);
        assert_eq!(bar_fill(Some(&waiting)), BarFill::Hidden);

        assert_eq!(pulse_left_percent(0.0), 0.0);
        let far = 100.0 - PULSE_WIDTH_PERCENT;
        assert!((pulse_left_percent(PULSE_PERIOD_SECS * 0.5) - far).abs() < 1e-3);
        for step in 0..40 {
            let left = pulse_left_percent(step as f32 * 0.13);
            assert!((0.0..=far).contains(&left));
        }

        let task = entry("a", TaskState::Running, 120, 400, "gpu");
        assert_eq!(task_count_text(&task), "120 / 400");
        assert_eq!(task_fraction(&task), Some(0.3));
        let queued = entry("b", TaskState::Queued, 0, 0, "scan");
        assert_eq!(task_count_text(&queued), "Queued");
        assert_eq!(task_fraction(&queued), None);
        assert_eq!(lane_badge(" scan "), "SCAN");
        assert_eq!(pill_summary(Some("  "), None), "");
        let paused = summary(1, vec![entry("a", TaskState::Paused, 0, 0, "gpu")]);
        assert_eq!(
            pill_summary(Some("Busy"), Some(&paused)),
            "Busy \u{00b7} 1 paused"
        );
        let stuck = TaskEntry {
            label: "Embedding media".to_owned(),
            reason: Some("media-index is not installed".to_owned()),
            ..entry("a", TaskState::Waiting, 0, 0, "gpu")
        };
        let blocked = summary(1, vec![stuck.clone()]);
        assert_eq!(
            pill_summary(None, Some(&blocked)),
            "Embedding media paused \u{00b7} media-index is not installed"
        );
        let queued = TaskSummary {
            queued: 1,
            ..blocked
        };
        assert_eq!(
            pill_summary(None, Some(&queued)),
            "Embedding media \u{00b7} 1 queued"
        );
    }

    #[test]
    fn task_keys_follow_what_each_task_allows() {
        let running = entry("a", TaskState::Running, 0, 0, "gpu");
        assert_eq!(
            task_action(&running, TaskKey::PauseResume),
            Some(TaskControlAction::Pause)
        );
        assert_eq!(task_key_label(&running, TaskKey::PauseResume), "Pause");
        assert_eq!(task_action(&running, TaskKey::Run), None);
        assert_eq!(
            task_action(&running, TaskKey::Cancel),
            Some(TaskControlAction::Cancel)
        );
        let paused_gpu = entry("b", TaskState::Paused, 0, 0, "GPU");
        assert_eq!(
            task_action(&paused_gpu, TaskKey::PauseResume),
            Some(TaskControlAction::Resume)
        );
        assert_eq!(task_key_label(&paused_gpu, TaskKey::PauseResume), "Resume");
        assert_eq!(
            task_action(&paused_gpu, TaskKey::Run),
            Some(TaskControlAction::RunNow)
        );
        let paused_cpu = entry("c", TaskState::Paused, 0, 0, "cpu");
        assert_eq!(task_action(&paused_cpu, TaskKey::Run), None);
        let waiting = entry("d", TaskState::Waiting, 0, 0, "cpu");
        assert_eq!(
            task_action(&waiting, TaskKey::Run),
            Some(TaskControlAction::RunNow)
        );
        let fixed = TaskEntry {
            can_pause: false,
            can_cancel: false,
            ..entry("e", TaskState::Running, 0, 0, "cpu")
        };
        assert_eq!(task_action(&fixed, TaskKey::PauseResume), None);
        assert_eq!(task_action(&fixed, TaskKey::Cancel), None);
    }

    #[test]
    fn the_popover_lists_tasks_and_queues_their_controls() {
        let mut app = hud_app();
        let mut tasks: Vec<_> = (0..MAX_POPOVER_ROWS + 2)
            .map(|index| entry(&format!("t{index}"), TaskState::Queued, 0, 0, "cpu"))
            .collect();
        tasks[0] = TaskEntry {
            reason: Some("Waiting for GPU memory".to_owned()),
            ..entry("t0", TaskState::Waiting, 120, 400, "gpu")
        };
        app.world_mut().resource_mut::<SessionHudState>().tasks = Some(summary(1, tasks));
        app.update();
        assert_eq!(
            part_node(&mut app, SessionPart::Popover).display,
            Display::None
        );

        press(&mut app, SessionHudButton::Pill);
        assert!(app.world().resource::<SessionHudState>().popover_open);
        assert_eq!(
            part_node(&mut app, SessionPart::Popover).display,
            Display::Flex
        );
        for row in 0..MAX_POPOVER_ROWS {
            assert_eq!(
                part_node(&mut app, SessionPart::Row(row)).display,
                Display::Flex
            );
        }
        assert_eq!(text_of(&mut app, SessionText::More), "+2 more");
        assert_eq!(text_of(&mut app, SessionText::Count(0)), "120 / 400");
        assert_eq!(text_of(&mut app, SessionText::Badge(0)), "GPU");
        assert_eq!(
            text_of(&mut app, SessionText::Reason(0)),
            "Waiting for GPU memory"
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Reason(0)).display,
            Display::Flex
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Reason(1)).display,
            Display::None
        );
        assert_percent(part_node(&mut app, SessionPart::RowBarFill(0)).width, 30.0);
        assert_eq!(
            part_node(&mut app, SessionPart::Key(0, TaskKey::Run)).display,
            Display::Flex
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Key(1, TaskKey::Run)).display,
            Display::None
        );

        press(
            &mut app,
            SessionHudButton::Task {
                row: 0,
                key: TaskKey::Run,
            },
        );
        press(
            &mut app,
            SessionHudButton::Task {
                row: 1,
                key: TaskKey::Cancel,
            },
        );
        // A key the task does not offer queues nothing.
        press(
            &mut app,
            SessionHudButton::Task {
                row: 1,
                key: TaskKey::Run,
            },
        );
        let controls = app
            .world_mut()
            .resource_mut::<SessionHudState>()
            .drain_task_controls();
        assert_eq!(
            controls,
            [
                ("t0".to_owned(), TaskControlAction::RunNow),
                ("t1".to_owned(), TaskControlAction::Cancel),
            ]
        );
        assert!(app
            .world()
            .resource::<SessionHudState>()
            .pending_task_controls
            .is_empty());

        press(&mut app, SessionHudButton::Close);
        assert!(!app.world().resource::<SessionHudState>().popover_open);
        assert_eq!(
            part_node(&mut app, SessionPart::Popover).display,
            Display::None
        );
    }

    #[test]
    fn lending_the_gpu_is_off_by_default_and_toggles() {
        let mut app = hud_app();
        assert!(
            !app.world()
                .resource::<SessionHudState>()
                .lend_gpu_to_plugins
        );
        let lend_key = |app: &mut App| {
            let world = app.world_mut();
            let mut keys = world.query::<(&SessionHudButton, &HudKey)>();
            keys.iter(world)
                .find(|(button, _)| **button == SessionHudButton::LendGpu)
                .map(|(_, key)| key.selected)
                .unwrap()
        };
        assert!(!lend_key(&mut app));
        press(&mut app, SessionHudButton::LendGpu);
        assert!(
            app.world()
                .resource::<SessionHudState>()
                .lend_gpu_to_plugins
        );
        assert!(lend_key(&mut app), "the key glows while lending");
        press(&mut app, SessionHudButton::LendGpu);
        assert!(
            !app.world()
                .resource::<SessionHudState>()
                .lend_gpu_to_plugins
        );
        assert!(!lend_key(&mut app));
    }

    fn open_with_tasks(app: &mut App, tasks: Vec<TaskEntry>) {
        app.world_mut().resource_mut::<SessionHudState>().tasks = Some(summary(1, tasks));
        app.update();
        press(app, SessionHudButton::Pill);
    }

    #[test]
    fn a_menu_closes_the_task_list_and_keeps_it_shut() {
        let mut app = hud_app();
        app.init_resource::<PauseMenuState>();
        open_with_tasks(&mut app, vec![entry("a", TaskState::Queued, 0, 0, "cpu")]);
        assert_eq!(
            part_node(&mut app, SessionPart::Popover).display,
            Display::Flex
        );

        app.world_mut().resource_mut::<PauseMenuState>().paused = true;
        app.update();
        assert!(!app.world().resource::<SessionHudState>().popover_open);
        assert_eq!(
            part_node(&mut app, SessionPart::Popover).display,
            Display::None,
            "never drawn over the menu"
        );
        // The pill under the menu opens nothing, and a list opened another
        // way is not drawn while the menu is up.
        press(&mut app, SessionHudButton::Pill);
        assert!(!app.world().resource::<SessionHudState>().popover_open);
        app.world_mut()
            .resource_mut::<SessionHudState>()
            .popover_open = true;
        app.world_mut()
            .run_system_cached(update_session_hud)
            .unwrap();
        assert_eq!(
            part_node(&mut app, SessionPart::Popover).display,
            Display::None
        );

        app.world_mut()
            .resource_mut::<SessionHudState>()
            .popover_open = false;
        app.world_mut().resource_mut::<PauseMenuState>().paused = false;
        app.update();
        press(&mut app, SessionHudButton::Pill);
        assert_eq!(
            part_node(&mut app, SessionPart::Popover).display,
            Display::Flex,
            "opens again once the menu is gone"
        );
    }

    #[test]
    fn the_bar_slides_only_while_the_pill_can_be_seen() {
        let mut app = hud_app();
        app.world_mut().resource_mut::<SessionHudState>().tasks = Some(summary(
            1,
            vec![entry("a", TaskState::Running, 0, 0, "cpu")],
        ));
        app.update();
        app.update();
        assert_eq!(
            app.world().resource::<Churn>().nodes,
            [SessionPart::BarFill]
        );

        app.insert_resource(HudVisibility { hidden: true });
        for _ in 0..3 {
            app.update();
            assert!(
                app.world().resource::<Churn>().nodes.is_empty(),
                "hidden with the HUD"
            );
        }
        app.insert_resource(HudVisibility { hidden: false });
        app.update();
        assert_eq!(
            app.world().resource::<Churn>().nodes,
            [SessionPart::BarFill]
        );

        app.insert_resource(PauseMenuState {
            paused: true,
            ..default()
        });
        app.update();
        app.update();
        assert!(
            app.world().resource::<Churn>().nodes.is_empty(),
            "under the menu"
        );
    }

    #[test]
    fn fitting_an_open_popover_marks_it_changed_only_when_it_moves() {
        #[derive(Resource, Default)]
        struct PopoverChanged(bool);

        fn watch(mut changed: ResMut<PopoverChanged>, parts: Query<(&SessionPart, Ref<Node>)>) {
            changed.0 = parts
                .iter()
                .any(|(part, node)| *part == SessionPart::Popover && node.is_changed());
        }

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<PopoverChanged>()
            .add_systems(Update, (fit_session_popover, watch).chain());
        let world = app.world_mut();
        let window = world
            .spawn((
                Window {
                    resolution: (1280, 720).into(),
                    ..default()
                },
                PrimaryWindow,
            ))
            .id();
        let pill = world
            .spawn((
                SessionPill,
                Node::default(),
                ComputedNode {
                    size: Vec2::new(200.0, 28.0),
                    ..default()
                },
                UiGlobalTransform::from_translation(Vec2::new(640.0, 680.0)),
            ))
            .id();
        world.spawn((SessionPart::Popover, Node::default()));
        app.update();
        assert!(app.world().resource::<PopoverChanged>().0, "placed once");
        for _ in 0..3 {
            app.update();
            assert!(
                !app.world().resource::<PopoverChanged>().0,
                "held in place, it is not laid out again"
            );
        }
        // The pill rises: the popover has less room above it.
        *app.world_mut().get_mut::<UiGlobalTransform>(pill).unwrap() =
            UiGlobalTransform::from_translation(Vec2::new(640.0, 600.0));
        app.update();
        assert!(app.world().resource::<PopoverChanged>().0);
        let _ = window;
    }

    #[test]
    fn the_pill_opens_nothing_without_tasks() {
        let mut state = SessionHudState {
            status: Some("Idle".to_owned()),
            ..default()
        };
        state.toggle_popover();
        assert!(!state.popover_open);
        state.press_task(0, TaskKey::Cancel);
        assert!(state.drain_task_controls().is_empty());
    }

    #[test]
    fn pulse_left_does_not_advance_on_redraw_while_hud_is_hidden() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(HudVisibility { hidden: true });
        app.insert_resource(SessionHudState {
            tasks: Some(TaskSummary {
                rev: 1,
                running: 1,
                ..default()
            }),
            ..default()
        });
        app.add_systems(Startup, |mut commands: Commands| {
            commands
                .spawn(Node::default())
                .with_children(spawn_session_hud);
        });
        app.add_systems(Update, update_session_hud);
        app.update();
        let initial_left = {
            let world = app.world_mut();
            let mut q = world.query::<(&SessionPart, &Node)>();
            q.iter(world)
                .find(|(part, _)| **part == SessionPart::BarFill)
                .unwrap()
                .1
                .left
        };
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(std::time::Duration::from_millis(700));
        app.world_mut().resource_mut::<SessionHudState>().tasks = Some(TaskSummary {
            rev: 2,
            running: 1,
            ..default()
        });
        app.update();
        let after_left = {
            let world = app.world_mut();
            let mut q = world.query::<(&SessionPart, &Node)>();
            q.iter(world)
                .find(|(part, _)| **part == SessionPart::BarFill)
                .unwrap()
                .1
                .left
        };
        assert_eq!(after_left, initial_left);
    }

    #[test]
    fn task_key_press_targets_rendered_task_id_after_list_shifts() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SessionHudState {
                tasks: Some(TaskSummary {
                    rev: 1,
                    running: 2,
                    tasks: vec![
                        entry("first", TaskState::Running, 1, 10, "cpu"),
                        entry("second", TaskState::Running, 2, 10, "gpu"),
                    ],
                    ..default()
                }),
                popover_open: true,
                ..default()
            })
            .add_systems(
                Update,
                (handle_session_hud_buttons, update_session_hud).chain(),
            );
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(spawn_session_hud);
        app.update();

        // First task disappears and second shifts into row 0 before row 0's click runs.
        app.world_mut().resource_mut::<SessionHudState>().tasks = Some(TaskSummary {
            rev: 2,
            running: 1,
            tasks: vec![entry("second", TaskState::Running, 3, 10, "gpu")],
            ..default()
        });
        let world = app.world_mut();
        let mut buttons = world.query::<(&SessionHudButton, &mut Interaction)>();
        for (button, mut interaction) in buttons.iter_mut(world) {
            if *button
                == (SessionHudButton::Task {
                    row: 0,
                    key: TaskKey::PauseResume,
                })
            {
                *interaction = Interaction::Pressed;
            }
        }
        app.update();
        assert!(
            app.world_mut()
                .resource_mut::<SessionHudState>()
                .drain_task_controls()
                .is_empty(),
            "stale press on vanished row 0 must not pause the neighbor task"
        );
    }

    #[test]
    fn eta_and_per_category_detail_rows_render_active_and_muted_completed_lines() {
        assert_eq!(format_eta(0), "<1s left");
        assert_eq!(format_eta(42), "42s left");
        assert_eq!(format_eta(14 * 60 + 8), "14m 8s left");
        assert_eq!(format_eta(3600 + 2 * 60 + 30), "1h 2m 30s left");

        let images_done = TaskProgressDetail {
            label: "Images".into(),
            done_bytes: 48_360_000_000,
            total_bytes: 48_360_000_000,
            bytes_per_sec: Some(128_000_000),
            done_count: 8668,
            total_count: 8668,
        };
        let videos_active = TaskProgressDetail {
            label: "Videos".into(),
            done_bytes: 79_580_000_000,
            total_bytes: 84_350_000_000,
            bytes_per_sec: Some(112_000_000),
            done_count: 396,
            total_count: 406,
        };
        assert!(detail_is_complete(&images_done));
        assert!(!detail_is_complete(&videos_active));
        assert_eq!(
            format_detail_stats(&images_done),
            "48.4 / 48.4 GB \u{00b7} 128.0 MB/s \u{00b7} 8,668 / 8,668"
        );
        assert_eq!(
            format_detail_stats(&videos_active),
            "79.6 / 84.3 GB \u{00b7} 112.0 MB/s \u{00b7} 396 / 406"
        );

        let running = TaskEntry {
            eta_seconds: Some(3600 + 2 * 60 + 30),
            details: vec![images_done.clone(), videos_active.clone()],
            ..entry("embed", TaskState::Running, 9064, 9121, "gpu")
        };
        assert_eq!(task_count_text(&running), "1h 2m 30s left");

        let paused = TaskEntry {
            eta_seconds: Some(120),
            ..entry("embed", TaskState::Paused, 9064, 9121, "gpu")
        };
        assert_eq!(task_count_text(&paused), "9064 / 9121");

        let mut app = hud_app();
        open_with_tasks(&mut app, vec![running]);
        assert_eq!(text_of(&mut app, SessionText::Count(0)), "1h 2m 30s left");
        assert_eq!(
            part_node(&mut app, SessionPart::DetailRow(0, 0)).display,
            Display::Flex
        );
        assert_eq!(
            part_node(&mut app, SessionPart::DetailRow(0, 1)).display,
            Display::Flex
        );
        assert_eq!(
            part_node(&mut app, SessionPart::DetailRow(0, 2)).display,
            Display::None
        );
        assert_eq!(text_of(&mut app, SessionText::DetailLabel(0, 0)), "Images");
        assert_eq!(text_of(&mut app, SessionText::DetailLabel(0, 1)), "Videos");

        let ink_of = |app: &mut App, wanted: SessionText| {
            let world = app.world_mut();
            let mut query = world.query::<(&SessionText, &HudInk)>();
            query
                .iter(world)
                .find(|(text, _)| **text == wanted)
                .map(|(_, ink)| *ink)
                .expect("detail ink spawned")
        };
        assert_eq!(
            ink_of(&mut app, SessionText::DetailLabel(0, 0)),
            HudInk::new(TextRole::Label, LabelInk::Muted)
        );
        assert_eq!(
            ink_of(&mut app, SessionText::DetailStats(0, 0)),
            HudInk::new(TextRole::Label, LabelInk::Muted)
        );
        assert_eq!(
            ink_of(&mut app, SessionText::DetailLabel(0, 1)),
            HudInk::new(TextRole::Label, LabelInk::Secondary)
        );
        assert_eq!(
            ink_of(&mut app, SessionText::DetailStats(0, 1)),
            HudInk::new(TextRole::Label, LabelInk::Secondary)
        );
    }

    #[test]
    fn resource_strip_formatting_chips_and_backward_compat_when_none() {
        let mut app = hud_app();
        // When `resources` is None, the strip stays hidden and existing rows work unchanged.
        open_with_tasks(
            &mut app,
            vec![entry("scan", TaskState::Running, 1, 4, "cpu")],
        );
        assert_eq!(
            part_node(&mut app, SessionPart::ResourceStrip).display,
            Display::None
        );
        assert_eq!(
            part_node(&mut app, SessionPart::ResourceChip(0)).display,
            Display::None
        );

        let known = ResourceSummary {
            gpu_vram_total_mib: Some(24576),
            gpu_vram_source: "nvml".into(),
            gpu_headroom_mib: 2048,
            viewer_vram_mib: 6144,
            plugins_vram_mib: 2048,
            available_vram_mib: 14336,
            parallel_gpu_tasks: 2,
            ram_total_mib: Some(65536),
            plugins_ram_mib: 1024,
        };
        assert_eq!(
            format_resource_header(&known),
            "VRAM 8.0 GiB / 24.0 GiB \u{00b7} Viewer 6.0 GiB \u{00b7} Plugins 2.0 GiB\n2 GPU parallel \u{00b7} RAM 1.0 GiB / 64.0 GiB"
        );
        {
            let world = app.world_mut();
            let mut layouts = world.query::<(&SessionText, &TextLayout)>();
            let header_layout = layouts
                .iter(world)
                .find(|(kind, _)| **kind == SessionText::ResourceHeader)
                .map(|(_, layout)| layout.linebreak)
                .expect("ResourceHeader layout");
            assert_eq!(header_layout, LineBreak::WordOrCharacter);
        }
        let frac = resource_vram_fraction(&known).unwrap();
        assert!((frac - (8192.0 / 22528.0)).abs() < 1e-4);

        let unknown = ResourceSummary {
            gpu_vram_total_mib: None,
            gpu_vram_source: "unknown".into(),
            ..Default::default()
        };
        assert_eq!(
            format_resource_header(&unknown),
            "VRAM unknown \u{00b7} serial GPU mode"
        );
        assert_eq!(resource_vram_fraction(&unknown), None);

        let parallel_emb = TaskEntry {
            vram_mib: Some(2048),
            priority: Some("background".into()),
            ..entry("embeddings:embeddings", TaskState::Running, 10, 50, "gpu")
        };
        let exclusive_job = TaskEntry {
            vram_mib: Some(10240),
            gpu_exclusive: true,
            priority: Some("active".into()),
            can_pause: false,
            can_cancel: false,
            ..entry("runner:lease:r1", TaskState::Running, 0, 0, "gpu")
        };
        assert_eq!(
            task_resource_chip(&parallel_emb).as_deref(),
            Some("2.0 GiB \u{00b7} BG")
        );
        assert_eq!(
            task_resource_chip(&exclusive_job).as_deref(),
            Some("10.0 GiB \u{00b7} EXCL \u{00b7} ACTIVE")
        );

        let mut s = summary(2, vec![parallel_emb, exclusive_job]);
        s.resources = Some(known);
        app.world_mut().resource_mut::<SessionHudState>().tasks = Some(s);
        app.update();

        assert_eq!(
            part_node(&mut app, SessionPart::ResourceStrip).display,
            Display::Flex
        );
        assert_eq!(
            part_node(&mut app, SessionPart::ResourceBar).display,
            Display::Flex
        );
        assert_percent(
            part_node(&mut app, SessionPart::ResourceBarFill).width,
            (8192.0 / 22528.0) * 100.0,
        );
        assert_eq!(
            text_of(&mut app, SessionText::ResourceChip(0)),
            "2.0 GiB \u{00b7} BG"
        );
        assert_eq!(
            text_of(&mut app, SessionText::ResourceChip(1)),
            "10.0 GiB \u{00b7} EXCL \u{00b7} ACTIVE"
        );
        assert_eq!(
            text_of(&mut app, SessionText::Reason(0)),
            "Running in parallel"
        );

        // Unchanged revision produces zero churn on the new resource strip & chips too.
        app.update();
        let churn = app.world().resource::<Churn>();
        assert_eq!(churn.texts, 0);
        assert!(churn.nodes.is_empty(), "{:?}", churn.nodes);
    }

    #[test]
    fn preempted_disables_manual_resume_while_user_paused_allows_it_and_synthesized_hides_controls()
    {
        let user_paused = TaskEntry {
            reason: Some("Paused".into()),
            paused_for: None,
            ..entry("user_paused", TaskState::Paused, 10, 100, "gpu")
        };
        assert_eq!(
            task_action(&user_paused, TaskKey::PauseResume),
            Some(TaskControlAction::Resume)
        );
        assert_eq!(
            task_action(&user_paused, TaskKey::Run),
            Some(TaskControlAction::RunNow)
        );

        let preempted = TaskEntry {
            reason: None,
            paused_for: Some("Workflow runner".into()),
            ..entry("preempted", TaskState::Paused, 10, 100, "gpu")
        };
        assert!(is_preempted(&preempted));
        assert_eq!(
            task_action(&preempted, TaskKey::PauseResume),
            None,
            "manual Resume must be disabled while only preempted"
        );
        assert_eq!(
            task_action(&preempted, TaskKey::Run),
            Some(TaskControlAction::RunNow)
        );
        assert_eq!(
            task_action(&preempted, TaskKey::Cancel),
            Some(TaskControlAction::Cancel)
        );
        assert_eq!(
            task_reason_text(&preempted, None).as_deref(),
            Some("Paused for Workflow runner")
        );

        let synthesized = TaskEntry {
            can_pause: false,
            can_cancel: false,
            vram_mib: Some(8192),
            ..entry("runner:lease:1", TaskState::Waiting, 0, 0, "gpu")
        };
        assert_eq!(task_action(&synthesized, TaskKey::PauseResume), None);
        assert_eq!(task_action(&synthesized, TaskKey::Run), None);
        assert_eq!(task_action(&synthesized, TaskKey::Cancel), None);

        let mut app = hud_app();
        open_with_tasks(&mut app, vec![preempted, user_paused, synthesized]);
        assert_eq!(
            text_of(&mut app, SessionText::Reason(0)),
            "Paused for Workflow runner"
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Key(0, TaskKey::PauseResume)).display,
            Display::None
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Key(0, TaskKey::Run)).display,
            Display::Flex
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Key(1, TaskKey::PauseResume)).display,
            Display::Flex
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Key(2, TaskKey::PauseResume)).display,
            Display::None
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Key(2, TaskKey::Run)).display,
            Display::None
        );
        assert_eq!(
            part_node(&mut app, SessionPart::Key(2, TaskKey::Cancel)).display,
            Display::None
        );
    }
}
