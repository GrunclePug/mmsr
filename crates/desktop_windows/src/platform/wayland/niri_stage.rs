//! Manages outer desktop windows on niri for passthrough on a worker thread.
//!
//! When outer niri guest windows are active, this creates a dedicated off-screen
//! virtual output (`CreateVirtualOutput`, supported on niri DRM sessions) and
//! parks each guest floating at `(0, 0)` there so clicking or focusing a guest
//! never covers the viewer on the user's monitor. Removing a guest or dropping
//! the stage moves every window back to its original output, workspace, and
//! floating/tiling state and removes the virtual output.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::niri::{Niri, WorkspaceReference};
use super::RawWindowId;
use crate::{Foreground, WindowId};

const STAGE_OUTPUT_NAME: &str = "desktop-windows-stage";
const STAGE_MIN_WIDTH: u16 = 3840;
const STAGE_MIN_HEIGHT: u16 = 2160;
const STAGE_MAX_WIDTH: u16 = 7680;
const STAGE_MAX_HEIGHT: u16 = 4320;
const STAGE_REFRESH_HZ: u32 = 60;
const POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Logical geometry of a staged outer guest window on its output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct GuestRect {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) width: f64,
    pub(super) height: f64,
}

/// Logical geometry of the host viewer window on its physical output.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct HostOutputInfo {
    pub(super) output_name: String,
    pub(super) output_width: u32,
    pub(super) output_height: u32,
    pub(super) output_scale: f64,
    /// Exact top-left logical coordinates of the host window on its output,
    /// when known (floating or fullscreen). `None` when tiled non-fullscreen.
    pub(super) known_origin: Option<[f64; 2]>,
    pub(super) window_width: f64,
    pub(super) window_height: f64,
}

/// Immutable snapshot shared between the niri stage worker and the evdev thread.
#[derive(Clone, Debug)]
pub(super) struct StageSnapshot {
    pub(super) compositor_pid: u32,
    pub(super) host_window_id: Option<u64>,
    pub(super) host_output: Option<HostOutputInfo>,
    pub(super) stage_output_name: Option<String>,
    pub(super) stage_output_size: (u32, u32),
    /// Monotonically incremented every time a staging virtual output is created
    /// or torn down so the evdev/virtual-pointer worker never reuses a pointer
    /// bound to a destroyed `wl_output` with the same name.
    pub(super) stage_output_generation: u64,
    pub(super) stage_failed: bool,
    pub(super) active_stage_window: Option<u64>,
    pub(super) guest_rects: HashMap<u64, GuestRect>,
    pub(super) foreground: Foreground,
    pub(super) stage_notice: Option<String>,
}

impl Default for StageSnapshot {
    fn default() -> Self {
        Self {
            compositor_pid: 0,
            host_window_id: None,
            host_output: None,
            stage_output_name: None,
            stage_output_size: (0, 0),
            stage_output_generation: 0,
            stage_failed: false,
            active_stage_window: None,
            guest_rects: HashMap::new(),
            foreground: Foreground::None,
            stage_notice: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SavedPlacement {
    output: Option<String>,
    workspace_id: Option<u64>,
    workspace_idx: Option<u8>,
    was_floating: bool,
    floating_pos: Option<(f64, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StageRecoveryFile {
    owner_pid: i32,
    staged: HashMap<u64, SavedPlacement>,
}

#[derive(Default)]
struct StageControl {
    desired_guests: HashSet<u64>,
    desired_aim: Option<u64>,
    focus_request: Option<u64>,
    dirty: bool,
    stopping: bool,
}

pub(super) struct NiriStage {
    control: Arc<(Mutex<StageControl>, Condvar)>,
    snapshot: Arc<Mutex<StageSnapshot>>,
    worker: Option<JoinHandle<()>>,
}

impl NiriStage {
    pub(super) fn start(niri: Niri) -> Self {
        let control = Arc::new((Mutex::new(StageControl::default()), Condvar::new()));
        let snapshot = Arc::new(Mutex::new(StageSnapshot {
            compositor_pid: niri.pid,
            ..StageSnapshot::default()
        }));
        let worker_control = Arc::clone(&control);
        let worker_snapshot = Arc::clone(&snapshot);
        let worker = thread::Builder::new()
            .name("desktop_windows niri stage".into())
            .spawn(move || run_stage(niri, worker_control, worker_snapshot))
            .ok();
        Self {
            control,
            snapshot,
            worker,
        }
    }

    pub(super) fn set_outer_guests(&self, guests: HashSet<u64>) {
        let mut ctrl = self.control.0.lock().unwrap_or_else(|p| p.into_inner());
        if ctrl.desired_guests != guests {
            ctrl.desired_guests = guests;
            ctrl.dirty = true;
            self.control.1.notify_one();
        }
    }

    pub(super) fn set_aimed_guest(&self, aimed: Option<u64>) {
        let mut ctrl = self.control.0.lock().unwrap_or_else(|p| p.into_inner());
        if ctrl.desired_aim != aimed {
            ctrl.desired_aim = aimed;
            ctrl.dirty = true;
            self.control.1.notify_one();
        }
    }

    pub(super) fn request_focus_host(&self) {
        let host_id = self
            .snapshot
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .host_window_id;
        if let Some(id) = host_id {
            let mut ctrl = self.control.0.lock().unwrap_or_else(|p| p.into_inner());
            ctrl.focus_request = Some(id);
            ctrl.dirty = true;
            self.control.1.notify_one();
        }
    }

    pub(super) fn snapshot(&self) -> StageSnapshot {
        self.snapshot
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub(super) fn take_notice(&self) -> Option<String> {
        self.snapshot
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .stage_notice
            .take()
    }
}

impl Drop for NiriStage {
    fn drop(&mut self) {
        {
            let mut ctrl = self.control.0.lock().unwrap_or_else(|p| p.into_inner());
            ctrl.desired_guests.clear();
            ctrl.stopping = true;
            ctrl.dirty = true;
            self.control.1.notify_one();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

struct WorkerState {
    niri: Niri,
    own_pid: i32,
    host_window_id: Option<u64>,
    stage_output: Option<String>,
    stage_size: (u32, u32),
    stage_generation: u64,
    virtual_output_failed: bool,
    staged: HashMap<u64, SavedPlacement>,
    active_stage_window: Option<u64>,
    pending_notice: Option<String>,
}

impl WorkerState {
    fn new(niri: Niri) -> Self {
        Self {
            niri,
            own_pid: std::process::id() as i32,
            host_window_id: None,
            stage_output: None,
            stage_size: (0, 0),
            stage_generation: 0,
            virtual_output_failed: false,
            staged: HashMap::new(),
            active_stage_window: None,
            pending_notice: None,
        }
    }

    fn sync(
        &mut self,
        desired_guests: &HashSet<u64>,
        desired_aim: Option<u64>,
        focus_request: Option<u64>,
        snapshot: &Arc<Mutex<StageSnapshot>>,
    ) {
        if let Some(id) = focus_request {
            let _ = self.niri.focus_unchecked(id);
        }

        let Ok(windows) = self.niri.all_windows() else {
            return;
        };
        let workspaces = self.niri.all_workspaces().unwrap_or_default();
        let outputs = self.niri.all_outputs().unwrap_or_default();

        // Discover our own viewer window id.
        if self
            .host_window_id
            .is_none_or(|id| !windows.iter().any(|w| w.id == id))
        {
            self.host_window_id = windows
                .iter()
                .find(|w| w.pid == Some(self.own_pid))
                .map(|w| w.id);
        }

        let ws_by_id: HashMap<u64, (Option<String>, u8)> = workspaces
            .iter()
            .map(|ws| (ws.id, (ws.output.clone(), ws.idx)))
            .collect();

        // Determine a real (non-stage) fallback output and scale from our host
        // window or any real connected output.
        let host_output_name: Option<String> = self
            .host_window_id
            .and_then(|hid| windows.iter().find(|w| w.id == hid))
            .and_then(|w| w.workspace_id)
            .and_then(|ws| ws_by_id.get(&ws))
            .and_then(|(out, _)| out.clone())
            .filter(|out| !is_stage_output_name(out))
            .or_else(|| pick_fallback_output(&outputs));
        let host_scale = host_output_name
            .as_deref()
            .and_then(|name| outputs.get(name))
            .and_then(|out| out.logical)
            .map(|l| l.scale)
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(1.0);

        let mut staged_changed = false;
        let mut just_restored = HashMap::new();
        // Restore any guest that left the viewer or closed.
        let to_restore: Vec<u64> = self
            .staged
            .keys()
            .copied()
            .filter(|id| !desired_guests.contains(id) || !windows.iter().any(|w| w.id == *id))
            .collect();
        for id in to_restore {
            if let Some(saved) = self.staged.remove(&id) {
                staged_changed = true;
                if windows.iter().any(|w| w.id == id) {
                    self.restore_window(id, &saved, host_output_name.as_deref());
                    just_restored.insert(id, saved);
                }
            }
            if self.active_stage_window == Some(id) {
                self.active_stage_window = None;
            }
        }

        // Tear down virtual output once no outer guests remain.
        if desired_guests.is_empty() {
            self.teardown_stage_output(false, &just_restored);
            self.virtual_output_failed = false;
        } else {
            // Stage newly added outer guests onto the virtual output if supported.
            let new_guests: Vec<u64> = desired_guests
                .iter()
                .copied()
                .filter(|id| !self.staged.contains_key(id))
                .filter(|id| windows.iter().any(|w| w.id == *id))
                .collect();
            if !new_guests.is_empty() {
                if self.stage_output.is_none() && !self.virtual_output_failed {
                    self.ensure_stage_output(host_scale);
                }
                if let Some(stage_output) = self.stage_output.clone() {
                    let host_was_focused = self
                        .host_window_id
                        .is_some_and(|hid| windows.iter().any(|w| w.id == hid && w.is_focused));
                    for id in new_guests {
                        if let Some(win) = windows.iter().find(|w| w.id == id) {
                            let (orig_output, orig_idx) = win
                                .workspace_id
                                .and_then(|ws| ws_by_id.get(&ws))
                                .cloned()
                                .unwrap_or((None, 1));
                            let saved = build_saved_placement(
                                win,
                                orig_output,
                                orig_idx,
                                host_output_name.as_deref(),
                            );
                            if self.stage_window(id, &stage_output, win.is_floating) {
                                self.staged.insert(id, saved);
                                staged_changed = true;
                            }
                        }
                    }
                    if staged_changed {
                        // Force parking recomputation so newly staged guests
                        // never remain stacked on top of the aimed guest at (0, 0).
                        self.active_stage_window = None;
                    }
                    // Keep keyboard focus on the viewer after parking new guests.
                    if host_was_focused {
                        if let Some(hid) = self.host_window_id {
                            let _ = self.niri.focus_unchecked(hid);
                        }
                    }
                }
            }

            // If multiple guests are staged on the virtual output, move the aimed
            // guest to (0, 0) and push other staged guests aside so they never
            // overlap under the aimed window's virtual pointer coordinates.
            if self.stage_output.is_some() {
                if let Some(aimed) = desired_aim.filter(|id| self.staged.contains_key(id)) {
                    if self.active_stage_window != Some(aimed) || staged_changed {
                        let (park_x, park_y) = windows
                            .iter()
                            .find(|w| w.id == aimed)
                            .and_then(|w| w.layout.as_ref())
                            .map_or((2560.0, 1440.0), |l| {
                                (
                                    f64::from(l.window_size.0.max(0)) + 64.0,
                                    f64::from(l.window_size.1.max(0)) + 64.0,
                                )
                            });
                        for &other in self.staged.keys() {
                            if other != aimed {
                                let _ = self.niri.move_floating_window(other, park_x, park_y);
                            }
                        }
                        let _ = self.niri.move_floating_window(aimed, 0.0, 0.0);
                        self.active_stage_window = Some(aimed);
                    }
                }
            }
        }
        if staged_changed {
            self.persist_recovery_state();
        }

        // Refresh geometry & focus snapshot after any moves.
        let fresh_windows = self.niri.all_windows().unwrap_or(windows);
        let fresh_workspaces = self.niri.all_workspaces().unwrap_or(workspaces);
        let fresh_outputs = self.niri.all_outputs().unwrap_or(outputs);
        let fresh_ws_by_id: HashMap<u64, (Option<String>, u8)> = fresh_workspaces
            .iter()
            .map(|ws| (ws.id, (ws.output.clone(), ws.idx)))
            .collect();

        if let Some(stage_name) = &self.stage_output {
            if let Some(logical) = fresh_outputs.get(stage_name).and_then(|o| o.logical) {
                self.stage_size = (logical.width, logical.height);
            }
        }

        let host_output = self.host_window_id.and_then(|hid| {
            let host = fresh_windows.iter().find(|w| w.id == hid)?;
            let output_name = host
                .workspace_id
                .and_then(|ws| fresh_ws_by_id.get(&ws))
                .and_then(|(out, _)| out.clone())?;
            let logical = fresh_outputs.get(&output_name)?.logical?;
            let (win_w, win_h) = host.layout.as_ref().map_or((0.0, 0.0), |l| {
                (f64::from(l.window_size.0), f64::from(l.window_size.1))
            });
            let known_origin = if host.is_floating {
                host.layout.as_ref().and_then(|l| {
                    let (tx, ty) = l.tile_pos_in_workspace_view?;
                    Some([
                        tx + l.window_offset_in_tile.0,
                        ty + l.window_offset_in_tile.1,
                    ])
                })
            } else if (win_w - f64::from(logical.width)).abs() <= 2.0
                && (win_h - f64::from(logical.height)).abs() <= 2.0
            {
                Some([0.0, 0.0])
            } else {
                None
            };
            Some(HostOutputInfo {
                output_name,
                output_width: logical.width,
                output_height: logical.height,
                output_scale: logical.scale,
                known_origin,
                window_width: win_w,
                window_height: win_h,
            })
        });

        // Publish rects ONLY for windows confirmed staged onto the virtual
        // staging output so the router can never fall back onto the user's real
        // monitor if staging failed.
        let mut guest_rects = HashMap::new();
        if let Some(stage_name) = &self.stage_output {
            for win in &fresh_windows {
                if !self.staged.contains_key(&win.id) {
                    continue;
                }
                let on_stage_output = win
                    .workspace_id
                    .and_then(|ws| fresh_ws_by_id.get(&ws))
                    .and_then(|(out, _)| out.as_deref())
                    == Some(stage_name.as_str());
                if !on_stage_output {
                    continue;
                }
                let Some(layout) = &win.layout else {
                    continue;
                };
                let (tx, ty) = layout.tile_pos_in_workspace_view.unwrap_or((0.0, 0.0));
                let x = tx + layout.window_offset_in_tile.0;
                let y = ty + layout.window_offset_in_tile.1;
                let width = f64::from(layout.window_size.0.max(1));
                let height = f64::from(layout.window_size.1.max(1));
                guest_rects.insert(
                    win.id,
                    GuestRect {
                        x,
                        y,
                        width,
                        height,
                    },
                );
            }
        }

        let focused = fresh_windows.iter().find(|w| w.is_focused).map(|w| w.id);
        let foreground = match (focused, self.host_window_id) {
            (Some(id), Some(host)) if id == host => Foreground::Host,
            (Some(id), _) => Foreground::Window(WindowId(RawWindowId::Niri {
                compositor: self.niri.pid,
                id,
            })),
            (None, _) => Foreground::None,
        };

        let mut guard = snapshot.lock().unwrap_or_else(|p| p.into_inner());
        guard.host_window_id = self.host_window_id;
        guard.host_output = host_output;
        guard.stage_output_name = self.stage_output.clone();
        guard.stage_output_size = self.stage_size;
        guard.stage_output_generation = self.stage_generation;
        guard.stage_failed = self.virtual_output_failed;
        guard.active_stage_window = self.active_stage_window;
        guard.guest_rects = guest_rects;
        guard.foreground = foreground;
        if let Some(notice) = self.pending_notice.take() {
            guard.stage_notice = Some(notice);
        }
    }

    fn ensure_stage_output(&mut self, host_scale: f64) {
        let scale = if host_scale.is_finite() && host_scale > 0.0 {
            host_scale
        } else {
            1.0
        };
        let (phys_w, phys_h) = stage_mode_for_scale(scale);
        let created = match self.niri.create_virtual_output(
            STAGE_OUTPUT_NAME,
            phys_w,
            phys_h,
            STAGE_REFRESH_HZ,
        ) {
            Ok(name) => Ok((name, phys_w, phys_h, false)),
            Err(err) if (phys_w, phys_h) != (STAGE_MIN_WIDTH, STAGE_MIN_HEIGHT) => {
                log::debug!(
                    "retrying virtual staging output at default mode after {phys_w}x{phys_h} failed: {err}"
                );
                self.niri
                    .create_virtual_output(
                        STAGE_OUTPUT_NAME,
                        STAGE_MIN_WIDTH,
                        STAGE_MIN_HEIGHT,
                        STAGE_REFRESH_HZ,
                    )
                    .map(|name| (name, STAGE_MIN_WIDTH, STAGE_MIN_HEIGHT, false))
            }
            Err(err) => Err(err),
        };
        let resolved = match created {
            Ok(ok) => Ok(ok),
            Err(err) => {
                // If an earlier create timed out after succeeding or a previous
                // teardown failed to remove our own virtual output, adopt it
                // instead of failing with a misleading "already exists" error.
                if let Some((existing, w, h)) = self.find_adoptable_stage_output() {
                    log::info!(
                        "adopting existing niri virtual staging output {existing:?} after create error: {err}"
                    );
                    Ok((existing, w, h, true))
                } else {
                    Err(err)
                }
            }
        };
        match resolved {
            Ok((name, actual_w, actual_h, adopted)) => {
                // Always apply scale explicitly (including 1.0) because niri
                // retains IPC output scale settings in memory by output name.
                let applied_scale = match self.niri.set_output_scale(&name, scale) {
                    Ok(()) => scale,
                    Err(error) => {
                        log::warn!(
                            "could not set staging output {name:?} scale to {scale}: {error}"
                        );
                        1.0
                    }
                };
                if !adopted || self.stage_generation == 0 {
                    self.stage_generation = self.stage_generation.wrapping_add(1).max(1);
                }
                log::info!(
                    "staging output {name:?} ready (gen {}, scale {applied_scale})",
                    self.stage_generation
                );
                self.stage_output = Some(name);
                self.stage_size = (
                    (f64::from(actual_w) / applied_scale).round().max(1.0) as u32,
                    (f64::from(actual_h) / applied_scale).round().max(1.0) as u32,
                );
            }
            Err(error) => {
                log::warn!("niri virtual staging output unavailable: {error}");
                self.virtual_output_failed = true;
                self.pending_notice = Some(
                    "Outer niri windows cannot use an off-screen virtual output here; \
                     use built-in session windows or a niri DRM session with virtual outputs."
                        .to_owned(),
                );
            }
        }
    }

    fn stage_window(&self, id: u64, stage_output: &str, was_floating: bool) -> bool {
        // Float BEFORE moving onto the tall virtual staging output so tiled
        // windows keep their original desktop dimensions instead of stretching
        // to the stage's full height.
        if !was_floating {
            if let Err(error) = self.niri.move_window_to_floating(id) {
                log::warn!("could not float outer guest {id} before staging: {error}");
                return false;
            }
        }
        if let Err(error) = self.niri.move_window_to_monitor(id, stage_output) {
            log::warn!("could not move outer guest {id} to staging output: {error}");
            if !was_floating {
                let _ = self.niri.move_window_to_tiling(id);
            }
            return false;
        }
        if let Err(error) = self.niri.move_floating_window(id, 0.0, 0.0) {
            log::warn!("could not park outer guest {id} at stage origin: {error}");
        }
        true
    }

    fn restore_window(&self, id: u64, saved: &SavedPlacement, fallback_output: Option<&str>) {
        let target_output = saved
            .output
            .as_deref()
            .filter(|out| !is_stage_output_name(out))
            .or(fallback_output);
        if let Some(output) = target_output {
            if let Err(error) = self.niri.move_window_to_monitor(id, output) {
                log::warn!("could not move restored window {id} back to {output:?}: {error}");
            }
        }
        if let Some(ws_id) = saved.workspace_id {
            if self
                .niri
                .move_window_to_workspace(id, WorkspaceReference::Id(ws_id), false)
                .is_err()
            {
                if let Some(idx) = saved.workspace_idx {
                    if let Err(error) = self.niri.move_window_to_workspace(
                        id,
                        WorkspaceReference::Index(idx),
                        false,
                    ) {
                        log::warn!(
                            "could not move restored window {id} to workspace index {idx}: {error}"
                        );
                    }
                }
            }
        }
        if saved.was_floating {
            if let Err(error) = self.niri.move_window_to_floating(id) {
                log::warn!("could not re-float restored window {id}: {error}");
            }
            if let Some((x, y)) = saved.floating_pos {
                if let Err(error) = self.niri.move_floating_window(id, x, y) {
                    log::warn!("could not restore floating position for window {id}: {error}");
                }
            }
        } else if let Err(error) = self.niri.move_window_to_tiling(id) {
            log::warn!("could not re-tile restored window {id}: {error}");
        }
    }

    fn find_adoptable_stage_output(&self) -> Option<(String, u16, u16)> {
        if let Some(file) = self
            .recovery_path()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| serde_json::from_slice::<StageRecoveryFile>(&bytes).ok())
        {
            if file.owner_pid != self.own_pid && process_is_alive(file.owner_pid) {
                return None;
            }
        }
        let outputs = self.niri.all_outputs().ok()?;
        let (name, output) = outputs
            .iter()
            .filter(|(name, _)| is_stage_output_name(name))
            .min_by(|(a, _), (b, _)| a.cmp(b))?;
        let (w, h) = output
            .logical
            .map_or((STAGE_MIN_WIDTH, STAGE_MIN_HEIGHT), |logical| {
                let scale = if logical.scale.is_finite() && logical.scale > 0.0 {
                    logical.scale
                } else {
                    1.0
                };
                (
                    (f64::from(logical.width) * scale)
                        .round()
                        .clamp(1.0, f64::from(u16::MAX)) as u16,
                    (f64::from(logical.height) * scale)
                        .round()
                        .clamp(1.0, f64::from(u16::MAX)) as u16,
                )
            });
        Some((name.clone(), w, h))
    }

    fn find_fallback_output(&self) -> Option<String> {
        let outputs = self.niri.all_outputs().ok()?;
        if let (Some(hid), Ok(windows), Ok(workspaces)) = (
            self.host_window_id,
            self.niri.all_windows(),
            self.niri.all_workspaces(),
        ) {
            if let Some(ws_id) = windows
                .iter()
                .find(|w| w.id == hid)
                .and_then(|w| w.workspace_id)
            {
                if let Some(out) = workspaces
                    .iter()
                    .find(|ws| ws.id == ws_id)
                    .and_then(|ws| ws.output.as_ref())
                    .filter(|out| {
                        !is_stage_output_name(out)
                            && outputs.get(*out).is_some_and(|o| o.logical.is_some())
                    })
                {
                    return Some(out.clone());
                }
            }
        }
        pick_fallback_output(&outputs)
    }

    /// Evacuates any windows still remaining on `stage_name` (including any
    /// retry of a failed restore or child windows opened while staged) and
    /// re-queries niri to confirm zero windows remain before removing the
    /// virtual output.
    ///
    /// Returns `Some(still_on_stage)` with the exact IDs remaining on the
    /// stage (`empty` means verified evacuated), or `None` if niri could not
    /// be queried to verify evacuation.
    fn evacuate_stage_output(
        &self,
        stage_name: &str,
        fallback_output: Option<&str>,
        restored_guests: &HashMap<u64, SavedPlacement>,
    ) -> Option<HashSet<u64>> {
        let windows_on_stage = || -> Option<Vec<(u64, bool)>> {
            let windows = self.niri.all_windows().ok()?;
            let workspaces = self.niri.all_workspaces().ok()?;
            let ws_output: HashMap<u64, Option<String>> = workspaces
                .into_iter()
                .map(|ws| (ws.id, ws.output))
                .collect();
            Some(
                windows
                    .into_iter()
                    .filter(|win| {
                        win.workspace_id
                            .and_then(|ws| ws_output.get(&ws))
                            .and_then(|o| o.as_deref())
                            == Some(stage_name)
                    })
                    .map(|win| (win.id, win.is_floating))
                    .collect(),
            )
        };
        let Some(remaining) = windows_on_stage() else {
            log::warn!("could not verify evacuation of staging output {stage_name:?}");
            return None;
        };
        if remaining.is_empty() {
            return Some(HashSet::new());
        }
        let Some(fallback) = fallback_output else {
            log::warn!(
                "cannot evacuate {} window(s) from staging output {stage_name:?}: no active fallback output",
                remaining.len()
            );
            return Some(remaining.into_iter().map(|(id, _)| id).collect());
        };
        for (win_id, is_floating) in remaining {
            log::warn!(
                "evacuating window {win_id} still on staging output {stage_name:?} to {fallback:?}"
            );
            if let Some(saved) = restored_guests.get(&win_id) {
                self.restore_window(win_id, saved, Some(fallback));
            } else {
                if let Err(error) = self.niri.move_window_to_monitor(win_id, fallback) {
                    log::warn!("evacuating window {win_id} to {fallback:?} failed: {error}");
                }
                if !is_floating {
                    if let Err(error) = self.niri.move_window_to_tiling(win_id) {
                        log::debug!("tiling evacuated window {win_id} failed: {error}");
                    }
                }
            }
        }
        match windows_on_stage() {
            Some(still_left) if still_left.is_empty() => Some(HashSet::new()),
            Some(still_left) => {
                log::warn!(
                    "{} window(s) still remain on staging output {stage_name:?} after evacuation",
                    still_left.len()
                );
                Some(still_left.into_iter().map(|(id, _)| id).collect())
            }
            None => {
                log::warn!("could not re-verify evacuation of staging output {stage_name:?}");
                None
            }
        }
    }

    fn teardown_stage_output(
        &mut self,
        force_remove: bool,
        previously_restored: &HashMap<u64, SavedPlacement>,
    ) {
        let owned = !self.staged.is_empty() || self.stage_output.is_some();
        let fallback_output = if owned {
            self.find_fallback_output()
        } else {
            None
        };
        let mut restored_guests = previously_restored.clone();
        let all: Vec<(u64, SavedPlacement)> = self.staged.drain().collect();
        for (id, saved) in all {
            self.restore_window(id, &saved, fallback_output.as_deref());
            restored_guests.insert(id, saved);
        }
        self.active_stage_window = None;
        let mut removed = true;
        if let Some(name) = self.stage_output.clone() {
            let evacuation =
                self.evacuate_stage_output(&name, fallback_output.as_deref(), &restored_guests);
            let evacuated = matches!(&evacuation, Some(left) if left.is_empty());
            if evacuated || force_remove {
                match self.niri.remove_virtual_output(&name) {
                    Ok(()) => {
                        self.stage_output = None;
                        self.stage_generation = self.stage_generation.wrapping_add(1).max(1);
                    }
                    Err(error) => {
                        let still_exists = self
                            .niri
                            .all_outputs()
                            .map_or(true, |outputs| outputs.contains_key(&name));
                        if still_exists {
                            log::warn!(
                                "failed to remove niri virtual staging output {name:?}; will retry: {error}"
                            );
                            removed = false;
                        } else {
                            self.stage_output = None;
                            self.stage_generation = self.stage_generation.wrapping_add(1).max(1);
                        }
                    }
                }
            } else {
                // Only keep recovery entries for windows confirmed still on the
                // stage (or all restored guests if the verification query
                // itself failed) so already-restored windows are never moved
                // repeatedly on later retries.
                match evacuation {
                    Some(still_on_stage) => {
                        for (id, saved) in restored_guests {
                            if still_on_stage.contains(&id) {
                                self.staged.insert(id, saved);
                            }
                        }
                    }
                    None => {
                        for (id, saved) in restored_guests {
                            self.staged.insert(id, saved);
                        }
                    }
                }
                removed = false;
            }
        }
        if owned && removed {
            self.clear_recovery_state();
        }
    }

    fn recovery_path(&self) -> Option<PathBuf> {
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())?;
        Some(runtime.join(format!("desktop-windows-stage-{}.json", self.niri.pid)))
    }

    fn persist_recovery_state(&self) {
        let Some(path) = self.recovery_path() else {
            return;
        };
        if self.staged.is_empty() {
            self.clear_recovery_state();
            return;
        }
        let payload = StageRecoveryFile {
            owner_pid: self.own_pid,
            staged: self.staged.clone(),
        };
        if let Ok(json) = serde_json::to_vec(&payload) {
            let tmp = path.with_extension(format!("json.{}.tmp", self.own_pid));
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
        }
    }

    fn clear_recovery_state(&self) {
        let Some(path) = self.recovery_path() else {
            return;
        };
        // Only remove the recovery file if it belongs to this process (or is
        // unreadable/corrupt), so an idle second viewer never deletes an active
        // viewer's recovery state.
        let remove = match std::fs::read(&path) {
            Ok(bytes) => match serde_json::from_slice::<StageRecoveryFile>(&bytes) {
                Ok(file) => file.owner_pid == self.own_pid,
                Err(_) => true,
            },
            Err(_) => false,
        };
        if remove {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Recovers any windows left behind on an orphaned `desktop-windows-stage`
    /// virtual output after an unclean exit (e.g. `SIGKILL` or crash). If
    /// another live viewer process currently owns the stage, leaves it alone.
    fn recover_orphaned_stage(&mut self) {
        let Ok(outputs) = self.niri.all_outputs() else {
            return;
        };
        let orphaned_stage: Option<String> = outputs
            .keys()
            .find(|name| name.contains(STAGE_OUTPUT_NAME))
            .cloned();
        let saved_file = self
            .recovery_path()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| serde_json::from_slice::<StageRecoveryFile>(&bytes).ok());

        if let Some(ref file) = saved_file {
            if file.owner_pid != self.own_pid && process_is_alive(file.owner_pid) {
                return;
            }
        }

        let Some(stage_name) = orphaned_stage else {
            if saved_file.is_some() {
                if let Some(path) = self.recovery_path() {
                    let _ = std::fs::remove_file(path);
                }
            }
            return;
        };
        let fallback_output = pick_fallback_output(&outputs);
        let saved_map = saved_file.map(|f| f.staged).unwrap_or_default();

        if let (Ok(windows), Ok(workspaces)) = (self.niri.all_windows(), self.niri.all_workspaces())
        {
            let ws_output: HashMap<u64, Option<String>> = workspaces
                .into_iter()
                .map(|ws| (ws.id, ws.output))
                .collect();
            for win in windows {
                let on_stage = win
                    .workspace_id
                    .and_then(|ws| ws_output.get(&ws))
                    .and_then(|o| o.as_deref())
                    == Some(stage_name.as_str());
                if !on_stage {
                    continue;
                }
                if let Some(saved) = saved_map.get(&win.id) {
                    self.restore_window(win.id, saved, fallback_output.as_deref());
                } else if let Some(ref fallback) = fallback_output {
                    let _ = self.niri.move_window_to_monitor(win.id, fallback);
                    if !win.is_floating {
                        let _ = self.niri.move_window_to_tiling(win.id);
                    }
                }
            }
        }
        let _ = self.niri.remove_virtual_output(&stage_name);
        if let Some(path) = self.recovery_path() {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn is_stage_output_name(name: &str) -> bool {
    name.contains(STAGE_OUTPUT_NAME)
}

fn pick_fallback_output(outputs: &HashMap<String, super::niri::Output>) -> Option<String> {
    outputs
        .iter()
        .filter(|(name, out)| !is_stage_output_name(name) && out.logical.is_some())
        .map(|(name, _)| name)
        .min()
        .cloned()
}

fn build_saved_placement(
    win: &super::niri::Window,
    orig_output: Option<String>,
    orig_idx: u8,
    fallback_output: Option<&str>,
) -> SavedPlacement {
    let from_real_output = orig_output
        .as_deref()
        .is_some_and(|out| !is_stage_output_name(out));
    SavedPlacement {
        output: if from_real_output {
            orig_output
        } else {
            fallback_output.map(str::to_owned)
        },
        workspace_id: from_real_output.then_some(win.workspace_id).flatten(),
        workspace_idx: from_real_output.then_some(orig_idx),
        was_floating: win.is_floating,
        floating_pos: from_real_output
            .then(|| {
                win.layout
                    .as_ref()
                    .and_then(|l| l.tile_pos_in_workspace_view)
            })
            .flatten(),
    }
}

fn stage_mode_for_scale(scale: f64) -> (u16, u16) {
    let scale = if scale.is_finite() && scale > 1.0 {
        scale
    } else {
        1.0
    };
    let width = (f64::from(STAGE_MIN_WIDTH) * scale)
        .round()
        .clamp(f64::from(STAGE_MIN_WIDTH), f64::from(STAGE_MAX_WIDTH)) as u16;
    let height = (f64::from(STAGE_MIN_HEIGHT) * scale)
        .round()
        .clamp(f64::from(STAGE_MIN_HEIGHT), f64::from(STAGE_MAX_HEIGHT)) as u16;
    (width, height)
}

fn process_is_alive(pid: i32) -> bool {
    pid > 0 && std::path::Path::new(&format!("/proc/{pid}")).exists()
}

fn run_stage(
    niri: Niri,
    control: Arc<(Mutex<StageControl>, Condvar)>,
    snapshot: Arc<Mutex<StageSnapshot>>,
) {
    let mut worker = WorkerState::new(niri);
    worker.recover_orphaned_stage();
    loop {
        let (desired_guests, desired_aim, focus_request, stopping) = {
            let mut ctrl = control.0.lock().unwrap_or_else(|p| p.into_inner());
            if !ctrl.dirty && !ctrl.stopping {
                let (next, _) = control
                    .1
                    .wait_timeout(ctrl, POLL_INTERVAL)
                    .unwrap_or_else(|p| p.into_inner());
                ctrl = next;
            }
            ctrl.dirty = false;
            (
                ctrl.desired_guests.clone(),
                ctrl.desired_aim,
                ctrl.focus_request.take(),
                ctrl.stopping,
            )
        };
        if stopping {
            worker.teardown_stage_output(true, &HashMap::new());
            return;
        }
        worker.sync(&desired_guests, desired_aim, focus_request, &snapshot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_mode_scales_with_host_dpi_within_bounds() {
        assert_eq!(stage_mode_for_scale(1.0), (3840, 2160));
        assert_eq!(stage_mode_for_scale(1.25), (4800, 2700));
        assert_eq!(stage_mode_for_scale(2.0), (7680, 4320));
        assert_eq!(stage_mode_for_scale(3.0), (7680, 4320));
        assert_eq!(stage_mode_for_scale(f64::NAN), (3840, 2160));
    }

    #[test]
    fn pick_fallback_output_is_deterministic_and_skips_stage_and_disabled() {
        let enabled = || super::super::niri::Output {
            logical: Some(super::super::niri::LogicalOutput {
                width: 1920,
                height: 1080,
                scale: 1.0,
            }),
        };
        let disabled = super::super::niri::Output { logical: None };
        let outputs = HashMap::from([
            ("desktop-windows-stage".to_owned(), enabled()),
            ("DP-1".to_owned(), disabled),
            ("HDMI-A-1".to_owned(), enabled()),
            ("DP-6".to_owned(), enabled()),
        ]);
        assert_eq!(pick_fallback_output(&outputs).as_deref(), Some("DP-6"));
    }

    #[test]
    fn saved_placement_never_targets_stage_output_workspace_or_stage_coords() {
        let win: super::super::niri::Window = serde_json::from_str(
            r#"{"id":4,"title":"App","app_id":"app","pid":1,"workspace_id":99,"is_focused":false,"is_floating":true,"layout":{"window_size":[800,600],"tile_pos_in_workspace_view":[12.0,34.0],"window_offset_in_tile":[0.0,0.0]}}"#,
        )
        .unwrap();
        let on_stage =
            build_saved_placement(&win, Some("desktop-windows-stage".into()), 1, Some("DP-6"));
        assert_eq!(on_stage.output.as_deref(), Some("DP-6"));
        assert_eq!(on_stage.workspace_id, None);
        assert_eq!(on_stage.workspace_idx, None);
        assert_eq!(on_stage.floating_pos, None);

        let on_real = build_saved_placement(&win, Some("DP-6".into()), 2, Some("DP-6"));
        assert_eq!(on_real.output.as_deref(), Some("DP-6"));
        assert_eq!(on_real.workspace_id, Some(99));
        assert_eq!(on_real.workspace_idx, Some(2));
        assert_eq!(on_real.floating_pos, Some((12.0, 34.0)));
    }
}
