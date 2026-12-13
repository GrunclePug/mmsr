//! Unified Wayland passthrough for both:
//! - built-in unprivileged session windows (`RawWindowId::Embedded`), which
//!   receive 3D-projected pointer, wheel, and keyboard input directly from the
//!   host with zero privilege and no cursor warping; and
//! - outer niri desktop windows (`RawWindowId::Niri`), which lazily acquire
//!   `/dev/input/event*` and `/dev/uinput` access once (directly if permitted,
//!   else via the short-lived `pkexec` fd helper), park outer guests on a niri
//!   virtual output only once input is ready, and route input through a
//!   bounded-deadline evdev/uinput + `zwlr_virtual_pointer_v1` worker thread.

use std::collections::{HashMap, HashSet, VecDeque};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use evdev::{Device, EventSummary, EventType, InputEvent, KeyCode, RelativeAxisCode};
use raw_window_handle::RawWindowHandle;

use super::input_helper::{acquire_input_handles, UinputMirror};
use super::niri::Niri;
use super::niri_stage::{GuestRect, HostOutputInfo, NiriStage, StageSnapshot};
use super::virtual_pointer::{VirtualPointerClient, VirtualPointerError};
use super::{connect, embedded, RawWindowId};
use crate::passthrough::{Foreground, FrameProjection, PassthroughAim, PassthroughEvent, ScanCode};
use crate::{Error, PointerButton, WindowId};

const CALIBRATION_TOLERANCE_PX: f64 = 2.0;
const WARP_SYNC_TIMEOUT: Duration = Duration::from_millis(150);
const GRABBED_MOTION_FRESHNESS: Duration = Duration::from_millis(250);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum KeptKey {
    Released,
    Reported,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum KeptButton {
    Reported,
    InWindow,
    HeldForHost,
}

struct SharedState {
    guests: HashSet<RawWindowId>,
    aim: Option<PassthroughAim>,
    reserved_buttons: Vec<PointerButton>,
    release_keys: Vec<ScanCode>,
    host_holds_input: bool,
    host_hit_test: bool,
    host_pointer: Option<[f64; 2]>,
    host_size: [u32; 2],
    host_scale: f64,
    /// Active built-in session window holding logical keyboard focus.
    embedded_foreground: Option<u64>,
    /// Held host buttons routed into an embedded window: maps each button to
    /// `(window_id, last_surface_x, last_surface_y)` so releases are ALWAYS
    /// delivered even if the window loses aim or leaves mid-drag.
    embedded_pressed_buttons: HashMap<PointerButton, (u64, f64, f64)>,
    /// Host keys currently pressed inside the embedded compositor so every
    /// focus-loss or look-around path releases them cleanly without sticking.
    embedded_pressed_keys: HashSet<ScanCode>,
    embedded_kept_keys: HashMap<ScanCode, KeptKey>,
    embedded_aimed: Option<u64>,
    /// Outer evdev passthrough state shared with the evdev thread.
    outer_active: bool,
    outer_grabbed: bool,
    /// Whether `VirtualPointerClient` has bound the live `wl_output` global
    /// for the current `stage_output_generation`. Click-through and stage
    /// routing remain disabled until this is true.
    stage_output_bound: bool,
    outer_starting: bool,
    outer_failed: bool,
    outer_notice: Option<String>,
    last_grabbed_motion: Option<Instant>,
    using_ungrabbed_pointer: bool,
    outer_router: OuterRouter,
    /// Queued synthetic outer clicks tagged with the aimed niri window ID so
    /// clicks queued while binding never land on a different guest later.
    pending_outer_clicks: VecDeque<(u64, PointerButton)>,
    events: Vec<PassthroughEvent>,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            guests: HashSet::new(),
            aim: None,
            reserved_buttons: Vec::new(),
            release_keys: Vec::new(),
            host_holds_input: false,
            host_hit_test: true,
            host_pointer: None,
            host_size: [0, 0],
            host_scale: 1.0,
            embedded_foreground: None,
            embedded_pressed_buttons: HashMap::new(),
            embedded_pressed_keys: HashSet::new(),
            embedded_kept_keys: HashMap::new(),
            embedded_aimed: None,
            outer_active: false,
            outer_grabbed: false,
            stage_output_bound: false,
            outer_starting: false,
            outer_failed: false,
            outer_notice: None,
            last_grabbed_motion: None,
            using_ungrabbed_pointer: false,
            outer_router: OuterRouter::default(),
            pending_outer_clicks: VecDeque::new(),
            events: Vec::new(),
        }
    }
}

impl SharedState {
    fn outer_guest_ids(&self) -> HashSet<u64> {
        self.guests
            .iter()
            .filter_map(|id| match *id {
                RawWindowId::Niri { id, .. } => Some(id),
                _ => None,
            })
            .collect()
    }
}

pub(crate) struct PassthroughSession {
    shared: Arc<Mutex<SharedState>>,
    niri_stage: Option<Arc<NiriStage>>,
    stop_outer: Arc<AtomicBool>,
    outer_worker: Mutex<Option<JoinHandle<()>>>,
}

impl PassthroughSession {
    pub(crate) fn start(host: RawWindowHandle) -> Result<Self, Error> {
        if !matches!(host, RawWindowHandle::Wayland(_)) {
            return Err(Error::Platform(
                "Wayland passthrough needs a Wayland host window".to_owned(),
            ));
        }
        let niri_stage = connect()
            .ok()
            .and_then(|conn| Niri::for_connection(&conn).ok().flatten())
            .map(|niri| Arc::new(NiriStage::start(niri)));

        Ok(Self {
            shared: Arc::new(Mutex::new(SharedState::default())),
            niri_stage,
            stop_outer: Arc::new(AtomicBool::new(false)),
            outer_worker: Mutex::new(None),
        })
    }

    pub(crate) fn set_guest_windows(&self, guests: HashSet<RawWindowId>) {
        let outer_ids: HashSet<u64> = guests
            .iter()
            .filter_map(|id| match *id {
                RawWindowId::Niri { id, .. } => Some(id),
                _ => None,
            })
            .collect();

        let (
            should_start_outer,
            outer_is_active,
            release_keys,
            release_buttons,
            clear_embedded_focus,
            send_embedded_leave,
        ) = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            let mut send_leave = false;
            if state
                .aim
                .as_ref()
                .is_some_and(|aim| !guests.contains(&aim.window.0))
            {
                if state.embedded_aimed.take().is_some() {
                    send_leave = true;
                }
                state.aim = None;
            }
            // Release any held button whose embedded window left the world so
            // Smithay's implicit pointer grab never strands future clicks.
            let mut stale_buttons = Vec::new();
            state.embedded_pressed_buttons.retain(|&button, value| {
                let (id, x, y) = *value;
                let keep = guests.contains(&RawWindowId::Embedded(id));
                if !keep {
                    stale_buttons.push((id, x, y, button));
                }
                keep
            });
            let mut stale_keys = Vec::new();
            let mut clear_focus = false;
            if state
                .embedded_foreground
                .is_some_and(|id| !guests.contains(&RawWindowId::Embedded(id)))
            {
                stale_keys = state.embedded_pressed_keys.drain().collect();
                state.embedded_foreground = None;
                clear_focus = true;
            }
            // Allow retrying outer authorization if the user removed all outer
            // windows and later adds one again.
            if outer_ids.is_empty() {
                state.outer_failed = false;
            }
            state.guests = guests;
            let should_start = !outer_ids.is_empty()
                && !state.outer_active
                && !state.outer_starting
                && !state.outer_failed;
            (
                should_start,
                state.outer_active,
                stale_keys,
                stale_buttons,
                clear_focus,
                send_leave,
            )
        };

        for (id, x, y, button) in release_buttons {
            embedded::send_pointer_button(id, x, y, button, false);
        }
        for key in release_keys {
            embedded::send_key(key.0, false);
        }
        if clear_embedded_focus {
            embedded::focus_window(None);
        }
        if send_embedded_leave {
            embedded::send_pointer_leave();
        }

        // Only stage outer windows onto the virtual output once the outer
        // input worker is actually active; clearing guests always restores
        // anything previously staged.
        if let Some(stage) = &self.niri_stage {
            if outer_ids.is_empty() || outer_is_active {
                stage.set_outer_guests(outer_ids);
            }
        }

        if should_start_outer {
            self.start_outer_worker_lazily();
        }
    }

    fn start_outer_worker_lazily(&self) {
        let Some(stage) = self.niri_stage.clone() else {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            state.outer_failed = true;
            state.outer_notice = Some(
                "Outer desktop window input requires niri; use built-in session windows on this compositor."
                    .to_owned(),
            );
            return;
        };

        // Reap any previously finished worker before spawning a retry.
        // Drop the lock guard BEFORE inspecting `prev` so re-inserting cannot
        // deadlock in Rust 2021 `if let` temporary drop order.
        let prev_worker = self
            .outer_worker
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(prev) = prev_worker {
            if prev.is_finished() {
                let _ = prev.join();
            } else {
                *self.outer_worker.lock().unwrap_or_else(|p| p.into_inner()) = Some(prev);
                return;
            }
        }

        {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            if state.outer_starting || state.outer_active || state.outer_failed {
                return;
            }
            state.outer_starting = true;
        }

        self.stop_outer.store(false, Ordering::Release);
        let shared = Arc::clone(&self.shared);
        let stop = Arc::clone(&self.stop_outer);
        let handle = thread::Builder::new()
            .name("desktop_windows evdev passthrough".into())
            .spawn(move || run_outer_worker(shared, stage, stop));

        match handle {
            Ok(worker) => {
                *self.outer_worker.lock().unwrap_or_else(|p| p.into_inner()) = Some(worker);
            }
            Err(error) => {
                let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
                state.outer_starting = false;
                state.outer_failed = true;
                state.outer_notice = Some(format!(
                    "Could not start outer-window input thread: {error}"
                ));
            }
        }
    }

    pub(crate) fn set_reserved_buttons(&self, buttons: Vec<PointerButton>) {
        self.shared
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .reserved_buttons = buttons;
    }

    pub(crate) fn set_host_holds_input(&self, holds: bool) {
        let release_embedded: Vec<ScanCode> = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            state.host_holds_input = holds;
            if holds {
                // Release any keys currently held in the embedded compositor so
                // the guest stops repeating while the user looks around.
                state.embedded_pressed_keys.drain().collect()
            } else {
                let stale: Vec<ScanCode> = state
                    .embedded_kept_keys
                    .iter()
                    .filter_map(|(&key, &kind)| (kind == KeptKey::Reported).then_some(key))
                    .collect();
                for key in stale {
                    state.embedded_kept_keys.remove(&key);
                }
                Vec::new()
            }
        };
        for key in release_embedded {
            embedded::send_key(key.0, false);
        }
    }

    pub(crate) fn aim(&self, aim: Option<PassthroughAim>) {
        let outer_aim_id = aim.as_ref().and_then(|a| match a.window.0 {
            RawWindowId::Niri { id, .. } => Some(id),
            _ => None,
        });
        if let Some(stage) = &self.niri_stage {
            stage.set_aimed_guest(outer_aim_id);
        }

        let (send_leave, embedded_motion) = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            let prev_embedded = state.embedded_aimed;
            let next_embedded = aim.as_ref().and_then(|a| match a.window.0 {
                RawWindowId::Embedded(id) => Some(id),
                _ => None,
            });
            state
                .pending_outer_clicks
                .retain(|&(target_id, _)| outer_aim_id == Some(target_id));
            state.aim = aim.clone();
            state.embedded_aimed = next_embedded;
            let leave = prev_embedded.is_some() && next_embedded != prev_embedded;
            let motion = if let (Some(id), Some(aim), Some(pos)) =
                (next_embedded, aim.as_ref(), state.host_pointer)
            {
                if !state.host_holds_input {
                    project_embedded_point(id, &aim.projection, pos).map(|(x, y)| {
                        for (held_id, hx, hy) in state.embedded_pressed_buttons.values_mut() {
                            if *held_id == id {
                                *hx = x;
                                *hy = y;
                            }
                        }
                        (id, x, y)
                    })
                } else {
                    None
                }
            } else {
                None
            };
            (leave, motion)
        };

        if send_leave {
            embedded::send_pointer_leave();
        }
        if let Some((id, x, y)) = embedded_motion {
            embedded::send_pointer_motion(id, x, y);
        }
    }

    pub(crate) fn pointer_on_host(&self) -> Option<[f64; 2]> {
        let state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
        state
            .outer_router
            .virtual_host_pointer()
            .or(state.host_pointer)
    }

    pub(crate) fn window_holds_pointer(&self) -> bool {
        let state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
        !state.embedded_pressed_buttons.is_empty() || state.outer_router.window_holds_pointer()
    }

    pub(crate) fn holding_back(&self) -> bool {
        let state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
        state.outer_router.holding_back()
    }

    pub(crate) fn in_front(&self) -> bool {
        let state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
        let Some(stage) = &self.niri_stage else {
            return true;
        };
        let snap = stage.snapshot();
        match snap.foreground {
            Foreground::Host => true,
            Foreground::Window(id) => state.guests.contains(&id.0),
            Foreground::None => {
                // On a headless/non-host test without a niri host window, allow
                // purely-embedded sessions to stay interactive.
                state.guests.is_empty()
                    || state
                        .guests
                        .iter()
                        .all(|id| matches!(id, RawWindowId::Embedded(_)))
            }
        }
    }

    pub(crate) fn foreground(&self) -> Foreground {
        let embedded_fg = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(id) = state.embedded_foreground {
                if embedded::window_size(id).is_some() {
                    Some(id)
                } else {
                    state.embedded_foreground = None;
                    None
                }
            } else {
                None
            }
        };
        if let Some(id) = embedded_fg {
            return Foreground::Window(WindowId(RawWindowId::Embedded(id)));
        }
        if let Some(stage) = &self.niri_stage {
            return stage.snapshot().foreground;
        }
        Foreground::Host
    }

    pub(crate) fn set_release_keys(&self, keys: Vec<ScanCode>) {
        self.shared
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .release_keys = keys;
    }

    pub(crate) fn take_events(&self) -> Vec<PassthroughEvent> {
        let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
        std::mem::take(&mut state.events)
    }

    pub(crate) fn take_foreground(&self) {
        let (release_keys, had_embedded) = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            let keys: Vec<ScanCode> = state.embedded_pressed_keys.drain().collect();
            let had = state.embedded_foreground.take().is_some();
            (keys, had)
        };
        for key in release_keys {
            embedded::send_key(key.0, false);
        }
        if had_embedded {
            embedded::focus_window(None);
        }
        if let Some(stage) = &self.niri_stage {
            stage.request_focus_host();
        }
    }

    pub(crate) fn release_host_input(&self) {
        let (release_keys, release_buttons, had_embedded) = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            let keys: Vec<ScanCode> = state.embedded_pressed_keys.drain().collect();
            let buttons: Vec<(u64, f64, f64, PointerButton)> = state
                .embedded_pressed_buttons
                .drain()
                .map(|(btn, (id, x, y))| (id, x, y, btn))
                .collect();
            state.embedded_kept_keys.clear();
            let had = state.embedded_foreground.take().is_some();
            (keys, buttons, had)
        };
        for (id, x, y, button) in release_buttons {
            embedded::send_pointer_button(id, x, y, button, false);
        }
        for key in release_keys {
            embedded::send_key(key.0, false);
        }
        if had_embedded {
            embedded::focus_window(None);
        }
    }

    pub(crate) fn click(&self, button: PointerButton) {
        let embedded_click = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            match state.aim.as_ref() {
                Some(aim) => match aim.window.0 {
                    RawWindowId::Embedded(id) => {
                        let pointer = effective_host_pointer(&state);
                        project_embedded_point(id, &aim.projection, pointer)
                            .map(|(x, y)| (id, x, y))
                    }
                    RawWindowId::Niri { id, .. } => {
                        state.pending_outer_clicks.push_back((id, button));
                        None
                    }
                    _ => None,
                },
                None => None,
            }
        };

        if let Some((id, x, y)) = embedded_click {
            embedded::send_pointer_button(id, x, y, button, true);
            embedded::send_pointer_button(id, x, y, button, false);
        }
    }

    pub(crate) fn wants_host_click_through(&self) -> bool {
        let aimed_outer = {
            let state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            if !state.outer_active
                || !state.outer_grabbed
                || !state.stage_output_bound
                || state.using_ungrabbed_pointer
            {
                return false;
            }
            state.aim.as_ref().and_then(|aim| match aim.window.0 {
                RawWindowId::Niri { id, .. } => Some(id),
                _ => None,
            })
        };
        let Some(id) = aimed_outer else {
            return false;
        };
        let Some(stage) = &self.niri_stage else {
            return false;
        };
        let snap = stage.snapshot();
        snap.stage_output_name.is_some() && snap.guest_rects.contains_key(&id)
    }

    pub(crate) fn set_host_hit_test(&self, hit_test: bool) {
        self.shared
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .host_hit_test = hit_test;
    }

    pub(crate) fn notify_host_pointer(
        &self,
        physical_pos: Option<[f64; 2]>,
        physical_size: [u32; 2],
        scale_factor: f64,
    ) {
        let scale = if scale_factor > 0.0 {
            scale_factor
        } else {
            1.0
        };
        let embedded_motion = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            if physical_size[0] > 0 && physical_size[1] > 0 {
                state.host_size = physical_size;
            }
            state.host_scale = scale;
            if let Some(pos) = physical_pos {
                let moved = state.host_pointer.is_some_and(|prev| {
                    (prev[0] - pos[0]).abs() > 0.5 || (prev[1] - pos[1]).abs() > 0.5
                });
                if moved
                    && state.outer_grabbed
                    && !state.outer_router.on_stage
                    && state
                        .last_grabbed_motion
                        .is_none_or(|t| t.elapsed() > GRABBED_MOTION_FRESHNESS)
                {
                    // Pointer motion arrived at the host without matching
                    // grabbed relative-mouse motion (e.g. a laptop touchpad
                    // left ungrabbed for native desktop use): keep click-through
                    // disabled and stay off the staging output until a grabbed
                    // mouse moves again.
                    state.using_ungrabbed_pointer = true;
                }
                state.host_pointer = Some(pos);
                state.outer_router.observe_host_pointer(pos, scale);
            }
            if !state.host_holds_input {
                if let (Some(aim), Some(pos)) = (state.aim.as_ref(), physical_pos) {
                    if let RawWindowId::Embedded(id) = aim.window.0 {
                        project_embedded_point(id, &aim.projection, pos).map(|(x, y)| {
                            for (held_id, hx, hy) in state.embedded_pressed_buttons.values_mut() {
                                if *held_id == id {
                                    *hx = x;
                                    *hy = y;
                                }
                            }
                            (id, x, y)
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some((id, x, y)) = embedded_motion {
            embedded::send_pointer_motion(id, x, y);
        }
    }

    pub(crate) fn forward_host_button(&self, button: PointerButton, pressed: bool) -> bool {
        let mut send_to_embedded: Option<(u64, f64, f64, bool)> = None;
        let mut release_keys = Vec::new();
        let mut clear_focus = false;
        let consumed = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            if !pressed {
                if let Some((held_id, last_x, last_y)) =
                    state.embedded_pressed_buttons.remove(&button)
                {
                    let (rx, ry) = state
                        .aim
                        .as_ref()
                        .filter(|aim| aim.window.0 == RawWindowId::Embedded(held_id))
                        .and_then(|aim| {
                            project_embedded_point(
                                held_id,
                                &aim.projection,
                                effective_host_pointer(&state),
                            )
                        })
                        .unwrap_or((last_x, last_y));
                    send_to_embedded = Some((held_id, rx, ry, false));
                    true
                } else {
                    false
                }
            } else if state.reserved_buttons.contains(&button) {
                false
            } else {
                let pointer = effective_host_pointer(&state);
                let hit_embedded = state.aim.as_ref().and_then(|aim| {
                    let RawWindowId::Embedded(id) = aim.window.0 else {
                        return None;
                    };
                    let point = aim.projection.frame_point_at(pointer)?;
                    let inside = (0.0..1.0).contains(&point[0]) && (0.0..1.0).contains(&point[1]);
                    if !inside {
                        return None;
                    }
                    let (w, h) = embedded::window_size(id)?;
                    Some((id, point[0] * f64::from(w), point[1] * f64::from(h)))
                });
                if let Some((id, x, y)) = hit_embedded {
                    // Switching keyboard focus from one embedded window to
                    // another releases any keys held in the previous one.
                    if state.embedded_foreground.is_some_and(|prev| prev != id) {
                        release_keys = state.embedded_pressed_keys.drain().collect();
                    }
                    state.embedded_pressed_buttons.insert(button, (id, x, y));
                    state.embedded_foreground = Some(id);
                    state.events.push(PassthroughEvent::WindowPressed(WindowId(
                        RawWindowId::Embedded(id),
                    )));
                    send_to_embedded = Some((id, x, y, true));
                    true
                } else {
                    // Clicking outside an embedded window returns keyboard focus to the host.
                    if !state.host_holds_input && state.embedded_foreground.take().is_some() {
                        release_keys = state.embedded_pressed_keys.drain().collect();
                        clear_focus = true;
                    }
                    false
                }
            }
        };

        for key in release_keys {
            embedded::send_key(key.0, false);
        }
        if clear_focus {
            embedded::focus_window(None);
        }
        if let Some((id, x, y, down)) = send_to_embedded {
            embedded::send_pointer_button(id, x, y, button, down);
        }
        consumed
    }

    pub(crate) fn forward_host_wheel(&self, dx: f64, dy: f64, discrete: bool) -> bool {
        let send = {
            let state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            if state.host_holds_input {
                return false;
            }
            let Some(aim) = state.aim.as_ref() else {
                return false;
            };
            let RawWindowId::Embedded(id) = aim.window.0 else {
                return false;
            };
            let pointer = effective_host_pointer(&state);
            let point = aim.projection.frame_point_at(pointer);
            let inside =
                point.is_some_and(|p| (0.0..1.0).contains(&p[0]) && (0.0..1.0).contains(&p[1]));
            let holds_button = state
                .embedded_pressed_buttons
                .values()
                .any(|&(held_id, _, _)| held_id == id);
            if !inside && !holds_button {
                return false;
            }
            let (w, h) = embedded::window_size(id).unwrap_or((0, 0));
            if w == 0 || h == 0 {
                return false;
            }
            point.map(|p| (id, p[0] * f64::from(w), p[1] * f64::from(h)))
        };
        if let Some((id, x, y)) = send {
            embedded::send_pointer_axis(id, x, y, dx, dy, discrete);
            true
        } else {
            false
        }
    }

    pub(crate) fn forward_host_key(&self, key: ScanCode, pressed: bool) -> bool {
        let mut forward_key = false;
        let mut release_all_keys = Vec::new();
        let mut clear_focus = false;
        let consumed = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            if state.embedded_kept_keys.contains_key(&key) {
                if !pressed {
                    state.embedded_kept_keys.remove(&key);
                }
                return true;
            }
            if !pressed {
                if state.embedded_pressed_keys.remove(&key) {
                    forward_key = true;
                    true
                } else {
                    false
                }
            } else if state.embedded_foreground.is_none() || state.host_holds_input {
                false
            } else if state.release_keys.contains(&key) {
                state.embedded_kept_keys.insert(key, KeptKey::Released);
                release_all_keys = state.embedded_pressed_keys.drain().collect();
                state.embedded_foreground = None;
                clear_focus = true;
                state.events.push(PassthroughEvent::ReleaseKeyPressed);
                true
            } else if !state.embedded_pressed_keys.insert(key) {
                // Ignore duplicate press/repeat events while already held so
                // client-side Wayland key repeat does not double-fire.
                true
            } else {
                forward_key = true;
                true
            }
        };
        for held in release_all_keys {
            embedded::send_key(held.0, false);
        }
        if clear_focus {
            embedded::focus_window(None);
        }
        if forward_key {
            embedded::send_key(key.0, pressed);
        }
        consumed
    }

    pub(crate) fn take_outer_input_notice(&self) -> Option<String> {
        let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(notice) = state.outer_notice.take() {
            return Some(notice);
        }
        drop(state);
        self.niri_stage
            .as_ref()
            .and_then(|stage| stage.take_notice())
    }
}

impl Drop for PassthroughSession {
    fn drop(&mut self) {
        self.stop_outer.store(true, Ordering::Release);
        if let Some(worker) = self
            .outer_worker
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            let _ = worker.join();
        }
        let (release_keys, release_buttons, had_embedded, send_leave) = {
            let mut state = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            let leave = state.embedded_aimed.take().is_some();
            let keys: Vec<ScanCode> = state.embedded_pressed_keys.drain().collect();
            let buttons: Vec<(u64, f64, f64, PointerButton)> = state
                .embedded_pressed_buttons
                .drain()
                .map(|(btn, (id, x, y))| (id, x, y, btn))
                .collect();
            let had = state.embedded_foreground.take().is_some();
            (keys, buttons, had, leave)
        };
        for (id, x, y, button) in release_buttons {
            embedded::send_pointer_button(id, x, y, button, false);
        }
        for key in release_keys {
            embedded::send_key(key.0, false);
        }
        if had_embedded {
            embedded::focus_window(None);
        }
        if send_leave {
            embedded::send_pointer_leave();
        }
    }
}

fn effective_host_pointer(state: &SharedState) -> [f64; 2] {
    state.host_pointer.unwrap_or([
        f64::from(state.host_size[0]) * 0.5,
        f64::from(state.host_size[1]) * 0.5,
    ])
}

fn project_embedded_point(
    id: u64,
    projection: &FrameProjection,
    host_px: [f64; 2],
) -> Option<(f64, f64)> {
    let point = projection.frame_point_at(host_px)?;
    let (w, h) = embedded::window_size(id)?;
    Some((point[0] * f64::from(w), point[1] * f64::from(h)))
}

// ---------------------------------------------------------------------------
// Pure outer-window routing state machine (unit-tested without hardware)
// ---------------------------------------------------------------------------

/// Read-only context supplied to [`OuterRouter`] for each decision.
#[derive(Clone, Debug)]
struct OuterContext {
    aim: Option<(u64, FrameProjection)>,
    guest_rect: Option<GuestRect>,
    stage_output: Option<(String, u32, u32)>,
    host_output: Option<HostOutputInfo>,
    host_size: [u32; 2],
    host_scale: f64,
    host_pointer: Option<[f64; 2]>,
    host_holds_input: bool,
    host_hit_test: bool,
    pointer_grabbed: bool,
    stage_output_bound: bool,
    another_has_keyboard: bool,
    guest_has_keyboard: bool,
    compositor_pid: u32,
    reserved_buttons: Vec<PointerButton>,
    release_keys: Vec<ScanCode>,
}

/// Side effects emitted by [`OuterRouter`] and executed by the evdev thread.
#[derive(Clone, Debug, PartialEq)]
enum OuterAction {
    ForwardUinput,
    StageMotion {
        output: Option<String>,
        x: f64,
        y: f64,
        out_w: u32,
        out_h: u32,
    },
    StageButton {
        output: Option<String>,
        button: PointerButton,
        pressed: bool,
    },
    StageWheel {
        output: Option<String>,
        horizontal: bool,
        steps: i32,
    },
    HostWarp {
        output: Option<String>,
        x: f64,
        y: f64,
        out_w: u32,
        out_h: u32,
    },
    ReplayHostButton {
        button: PointerButton,
        pressed: bool,
    },
    Emit(PassthroughEvent),
}

/// Pure routing state machine for outer niri windows.
#[derive(Default)]
struct OuterRouter {
    /// Whether normal hover/drag is currently routed onto the staging output.
    on_stage: bool,
    /// Whether the real compositor seat cursor currently sits on the staging
    /// output (true during normal `on_stage` OR during a crosshair click while
    /// looking around) so it is always warped back to the host monitor.
    cursor_on_stage: bool,
    /// Host physical coordinates to warp the seat cursor back to upon leaving
    /// the staging output.
    return_host_pointer: Option<[f64; 2]>,
    /// Virtual cursor position in host physical pixels while `on_stage` is true.
    virtual_host_pointer: Option<[f64; 2]>,
    /// Last staged `(guest_id, rect)` projected onto the stage while `on_stage`
    /// is true, so switching aimed guests or moving a staged guest immediately
    /// reprojects the seat cursor onto the new guest.
    last_stage_target: Option<(u64, GuestRect)>,
    /// Which output each held in-window button was pressed on so releases
    /// always target the right output even if aim disappears mid-drag.
    pressed_in_window: HashMap<PointerButton, Option<String>>,
    kept_buttons: HashMap<PointerButton, KeptButton>,
    kept_keys: HashMap<ScanCode, KeptKey>,
    held_for_host: VecDeque<(PointerButton, bool)>,
    /// Self-calibrated top-left logical coordinates of a tiled host window on
    /// its physical output.
    calibrated_host_origin: Option<[f64; 2]>,
    pending_return_warp: Option<([f64; 2], [f64; 2])>,
    corrective_warp: Option<[f64; 2]>,
}

impl OuterRouter {
    fn virtual_host_pointer(&self) -> Option<[f64; 2]> {
        self.virtual_host_pointer
    }

    fn window_holds_pointer(&self) -> bool {
        !self.pressed_in_window.is_empty()
    }

    fn holding_back(&self) -> bool {
        !self.held_for_host.is_empty()
    }

    /// Observes a real pointer position delivered to the host window. Used to
    /// self-calibrate a tiled host window's exact logical origin on its output.
    fn observe_host_pointer(&mut self, actual_phys: [f64; 2], scale: f64) {
        let Some((sent_output_logical, desired_local_logical)) = self.pending_return_warp.take()
        else {
            return;
        };
        let scale = if scale > 0.0 { scale } else { 1.0 };
        let actual_local = [actual_phys[0] / scale, actual_phys[1] / scale];
        let origin = [
            sent_output_logical[0] - actual_local[0],
            sent_output_logical[1] - actual_local[1],
        ];
        self.calibrated_host_origin = Some(origin);
        let dx = (actual_local[0] - desired_local_logical[0]).abs();
        let dy = (actual_local[1] - desired_local_logical[1]).abs();
        if dx > CALIBRATION_TOLERANCE_PX || dy > CALIBRATION_TOLERANCE_PX {
            self.corrective_warp = Some([
                origin[0] + desired_local_logical[0],
                origin[1] + desired_local_logical[1],
            ]);
        }
    }

    fn host_origin_logical(&self, host: &HostOutputInfo) -> [f64; 2] {
        if let Some(known) = host.known_origin {
            return known;
        }
        if let Some(calibrated) = self.calibrated_host_origin {
            return calibrated;
        }
        [
            ((f64::from(host.output_width) - host.window_width) * 0.5).max(0.0),
            ((f64::from(host.output_height) - host.window_height) * 0.5).max(0.0),
        ]
    }

    fn build_host_warp(&mut self, host_px: [f64; 2], ctx: &OuterContext) -> Option<OuterAction> {
        let host = ctx.host_output.as_ref()?;
        let scale = if host.output_scale > 0.0 {
            host.output_scale
        } else {
            ctx.host_scale
        };
        let local = [host_px[0] / scale, host_px[1] / scale];
        let origin = self.host_origin_logical(host);
        let target = [origin[0] + local[0], origin[1] + local[1]];
        if host.known_origin.is_none() {
            self.pending_return_warp = Some((target, local));
        }
        Some(OuterAction::HostWarp {
            output: Some(host.output_name.clone()),
            x: target[0],
            y: target[1],
            out_w: host.output_width,
            out_h: host.output_height,
        })
    }

    /// Leaves the staging output, releasing any buttons still held in a guest
    /// window and returning the seat cursor to the host monitor. Used before
    /// ungrabbing or exiting the worker.
    fn force_leave_stage(&mut self, ctx: &OuterContext) -> Vec<OuterAction> {
        let mut actions = Vec::new();
        for (button, output) in self.pressed_in_window.drain() {
            actions.push(OuterAction::StageButton {
                output,
                button,
                pressed: false,
            });
            self.kept_buttons.remove(&button);
        }
        for (button, kind) in self.kept_buttons.drain() {
            if kind == KeptButton::Reported {
                actions.push(OuterAction::Emit(PassthroughEvent::HostButton {
                    button,
                    pressed: false,
                }));
            }
        }
        for (key, kind) in self.kept_keys.drain() {
            if kind == KeptKey::Reported {
                actions.push(OuterAction::Emit(PassthroughEvent::Key {
                    key,
                    pressed: false,
                }));
            }
        }
        self.on_stage = false;
        self.last_stage_target = None;
        let return_pos = self
            .virtual_host_pointer
            .take()
            .or_else(|| self.return_host_pointer.take());
        if self.cursor_on_stage {
            self.cursor_on_stage = false;
            if let Some(pos) = return_pos {
                if let Some(warp) = self.build_host_warp(pos, ctx) {
                    actions.push(warp);
                }
            }
        }
        self.held_for_host.clear();
        actions
    }

    /// Synchronizes cursor placement when aiming begins, switches target, ends,
    /// or a held-back host click is ready to replay.
    fn sync_aim(&mut self, ctx: &OuterContext) -> Vec<OuterAction> {
        let mut actions = Vec::new();
        let should_be_on_stage = ctx.pointer_grabbed
            && ctx.stage_output_bound
            && ctx.stage_output.is_some()
            && ctx.aim.is_some()
            && ctx.guest_rect.is_some()
            && !ctx.host_holds_input;

        if should_be_on_stage && !self.on_stage {
            let start = ctx.host_pointer.unwrap_or([
                f64::from(ctx.host_size[0]) * 0.5,
                f64::from(ctx.host_size[1]) * 0.5,
            ]);
            self.virtual_host_pointer = Some(start);
            self.return_host_pointer = Some(start);
            self.on_stage = true;
            self.cursor_on_stage = true;
            self.last_stage_target = ctx
                .aim
                .zip(ctx.guest_rect)
                .map(|((id, _), rect)| (id, rect));
            if let Some(motion) = self.project_stage_motion(ctx, start) {
                actions.push(motion);
            }
        } else if should_be_on_stage && self.on_stage {
            let current_target = ctx
                .aim
                .zip(ctx.guest_rect)
                .map(|((id, _), rect)| (id, rect));
            if current_target != self.last_stage_target {
                self.last_stage_target = current_target;
                if let Some(pos) = self.virtual_host_pointer {
                    if let Some(motion) = self.project_stage_motion(ctx, pos) {
                        actions.push(motion);
                    }
                }
            }
        } else if !should_be_on_stage && self.on_stage {
            self.on_stage = false;
            self.last_stage_target = None;
            // If aim vanished while a button was still held in the removed
            // guest, release that virtual-pointer button cleanly.
            if ctx.aim.is_none() || ctx.stage_output.is_none() || ctx.guest_rect.is_none() {
                for (button, output) in self.pressed_in_window.drain() {
                    actions.push(OuterAction::StageButton {
                        output,
                        button,
                        pressed: false,
                    });
                    self.kept_buttons.remove(&button);
                }
            }
            let return_pos = self
                .virtual_host_pointer
                .take()
                .or_else(|| self.return_host_pointer.take());
            if self.cursor_on_stage {
                self.cursor_on_stage = false;
                if let Some(pos) = return_pos {
                    if let Some(warp) = self.build_host_warp(pos, ctx) {
                        actions.push(warp);
                    }
                }
            }
        } else if !should_be_on_stage && self.cursor_on_stage && self.pressed_in_window.is_empty() {
            // A crosshair click while looking moved the seat cursor onto the
            // staging output without entering normal hover mode: warp back
            // once the click finishes so the cursor is never stranded off-screen.
            self.cursor_on_stage = false;
            let return_pos = self
                .return_host_pointer
                .take()
                .or(ctx.host_pointer)
                .unwrap_or([
                    f64::from(ctx.host_size[0]) * 0.5,
                    f64::from(ctx.host_size[1]) * 0.5,
                ]);
            if let Some(warp) = self.build_host_warp(return_pos, ctx) {
                actions.push(warp);
            }
        } else if !self.on_stage {
            if let (Some(target), Some(host)) =
                (self.corrective_warp.take(), ctx.host_output.as_ref())
            {
                actions.push(OuterAction::HostWarp {
                    output: Some(host.output_name.clone()),
                    x: target[0],
                    y: target[1],
                    out_w: host.output_width,
                    out_h: host.output_height,
                });
            }
        }

        // Only replay clicks held back for the host once we are off the stage
        // AND the host window has restored hit-testing, so replayed clicks
        // never fall through to a surface behind the viewer.
        if !self.on_stage && !self.cursor_on_stage && ctx.host_hit_test {
            while let Some((button, pressed)) = self.held_for_host.pop_front() {
                actions.push(OuterAction::ReplayHostButton { button, pressed });
            }
        }

        actions
    }

    fn on_relative_motion(&mut self, dx: f64, dy: f64, ctx: &OuterContext) -> Vec<OuterAction> {
        if ctx.host_holds_input && ctx.another_has_keyboard {
            return vec![OuterAction::Emit(PassthroughEvent::PointerMotion {
                dx: dx as f32,
                dy: dy as f32,
            })];
        }
        if !self.on_stage {
            return vec![OuterAction::ForwardUinput];
        }
        let max_x = f64::from(ctx.host_size[0].saturating_sub(1)).max(1.0);
        let max_y = f64::from(ctx.host_size[1].saturating_sub(1)).max(1.0);
        let mut pos = self
            .virtual_host_pointer
            .unwrap_or([max_x * 0.5, max_y * 0.5]);
        pos[0] = (pos[0] + dx * ctx.host_scale).clamp(0.0, max_x);
        pos[1] = (pos[1] + dy * ctx.host_scale).clamp(0.0, max_y);
        self.virtual_host_pointer = Some(pos);
        self.return_host_pointer = Some(pos);

        if let Some(motion) = self.project_stage_motion(ctx, pos) {
            vec![motion]
        } else {
            Vec::new()
        }
    }

    fn on_button(
        &mut self,
        button: PointerButton,
        pressed: bool,
        ctx: &OuterContext,
    ) -> Vec<OuterAction> {
        if !pressed {
            return match self.kept_buttons.remove(&button) {
                Some(KeptButton::Reported) => {
                    vec![OuterAction::Emit(PassthroughEvent::HostButton {
                        button,
                        pressed: false,
                    })]
                }
                Some(KeptButton::InWindow) => {
                    let output = self
                        .pressed_in_window
                        .remove(&button)
                        .flatten()
                        .or_else(|| ctx.stage_output.as_ref().map(|(n, _, _)| n.clone()));
                    let mut actions = vec![OuterAction::StageButton {
                        output,
                        button,
                        pressed: false,
                    }];
                    // If this was a crosshair click while looking (so `on_stage`
                    // is false), immediately warp the cursor back to the host
                    // monitor once the last button releases.
                    if !self.on_stage && self.cursor_on_stage && self.pressed_in_window.is_empty() {
                        self.cursor_on_stage = false;
                        if let Some(pos) = self.return_host_pointer.take().or(ctx.host_pointer) {
                            if let Some(warp) = self.build_host_warp(pos, ctx) {
                                actions.push(warp);
                            }
                        }
                    }
                    actions
                }
                Some(KeptButton::HeldForHost) => {
                    if self.on_stage || !ctx.host_hit_test || !self.held_for_host.is_empty() {
                        self.held_for_host.push_back((button, false));
                        Vec::new()
                    } else {
                        vec![OuterAction::ForwardUinput]
                    }
                }
                None => vec![OuterAction::ForwardUinput],
            };
        }

        // Button press
        let reserved = ctx.reserved_buttons.contains(&button);
        if reserved && (self.on_stage || (ctx.host_holds_input && ctx.aim.is_some())) {
            self.kept_buttons.insert(button, KeptButton::Reported);
            return vec![OuterAction::Emit(PassthroughEvent::HostButton {
                button,
                pressed: true,
            })];
        }

        // Click under crosshair while looking around.
        if ctx.host_holds_input && !reserved {
            if !ctx.stage_output_bound {
                return vec![OuterAction::ForwardUinput];
            }
            if let Some((window_id, projection)) = ctx.aim {
                let crosshair = [
                    f64::from(ctx.host_size[0]) * 0.5,
                    f64::from(ctx.host_size[1]) * 0.5,
                ];
                if let Some(point) = projection.frame_point_at(crosshair) {
                    if (0.0..1.0).contains(&point[0]) && (0.0..1.0).contains(&point[1]) {
                        if let Some(motion) = self.project_stage_motion(ctx, crosshair) {
                            let stage_out = ctx.stage_output.as_ref().map(|(n, _, _)| n.clone());
                            self.cursor_on_stage = true;
                            self.return_host_pointer = Some(crosshair);
                            self.kept_buttons.insert(button, KeptButton::InWindow);
                            self.pressed_in_window.insert(button, stage_out.clone());
                            return vec![
                                motion,
                                OuterAction::StageButton {
                                    output: stage_out,
                                    button,
                                    pressed: true,
                                },
                                OuterAction::Emit(PassthroughEvent::WindowPressed(WindowId(
                                    RawWindowId::Niri {
                                        compositor: ctx.compositor_pid,
                                        id: window_id,
                                    },
                                ))),
                            ];
                        }
                    }
                }
            }
            return vec![OuterAction::ForwardUinput];
        }

        if !self.on_stage {
            return vec![OuterAction::ForwardUinput];
        }

        let pos = self.virtual_host_pointer.unwrap_or([
            f64::from(ctx.host_size[0]) * 0.5,
            f64::from(ctx.host_size[1]) * 0.5,
        ]);
        if let Some((window_id, projection)) = ctx.aim {
            let inside = projection
                .frame_point_at(pos)
                .is_some_and(|p| (0.0..1.0).contains(&p[0]) && (0.0..1.0).contains(&p[1]));
            if inside {
                if let Some(motion) = self.project_stage_motion(ctx, pos) {
                    let stage_out = ctx.stage_output.as_ref().map(|(n, _, _)| n.clone());
                    self.kept_buttons.insert(button, KeptButton::InWindow);
                    self.pressed_in_window.insert(button, stage_out.clone());
                    return vec![
                        motion,
                        OuterAction::StageButton {
                            output: stage_out,
                            button,
                            pressed: true,
                        },
                        OuterAction::Emit(PassthroughEvent::WindowPressed(WindowId(
                            RawWindowId::Niri {
                                compositor: ctx.compositor_pid,
                                id: window_id,
                            },
                        ))),
                    ];
                }
            }
        }

        // Pointer crossed the quad edge before Bevy finished its frame: hold
        // back for Host so nothing reaches behind the viewer.
        self.kept_buttons.insert(button, KeptButton::HeldForHost);
        self.held_for_host.push_back((button, true));
        Vec::new()
    }

    fn on_wheel(&self, horizontal: bool, steps: i32, ctx: &OuterContext) -> Vec<OuterAction> {
        if !self.on_stage || steps == 0 {
            return vec![OuterAction::ForwardUinput];
        }
        let pos = self.virtual_host_pointer.unwrap_or([
            f64::from(ctx.host_size[0]) * 0.5,
            f64::from(ctx.host_size[1]) * 0.5,
        ]);
        let inside = ctx.aim.is_some_and(|(_, projection)| {
            projection
                .frame_point_at(pos)
                .is_some_and(|p| (0.0..1.0).contains(&p[0]) && (0.0..1.0).contains(&p[1]))
        });
        if !inside && self.pressed_in_window.is_empty() {
            return vec![OuterAction::ForwardUinput];
        }
        let Some((stage_name, _, _)) = &ctx.stage_output else {
            return vec![OuterAction::ForwardUinput];
        };
        vec![OuterAction::StageWheel {
            output: Some(stage_name.clone()),
            horizontal,
            steps,
        }]
    }

    fn on_key(&mut self, key: ScanCode, value: i32, ctx: &OuterContext) -> Vec<OuterAction> {
        let released = value == 0;
        let pressed = value == 1;
        if let Some(kept) = self.kept_keys.get(&key).copied() {
            if released {
                self.kept_keys.remove(&key);
                if kept == KeptKey::Reported {
                    return vec![OuterAction::Emit(PassthroughEvent::Key {
                        key,
                        pressed: false,
                    })];
                }
            }
            return Vec::new();
        }
        if !pressed {
            return vec![OuterAction::ForwardUinput];
        }
        if ctx.host_holds_input && ctx.another_has_keyboard {
            self.kept_keys.insert(key, KeptKey::Reported);
            return vec![OuterAction::Emit(PassthroughEvent::Key {
                key,
                pressed: true,
            })];
        }
        if ctx.guest_has_keyboard && ctx.release_keys.contains(&key) {
            self.kept_keys.insert(key, KeptKey::Released);
            return vec![OuterAction::Emit(PassthroughEvent::ReleaseKeyPressed)];
        }
        vec![OuterAction::ForwardUinput]
    }

    fn on_synthetic_click(
        &mut self,
        button: PointerButton,
        ctx: &OuterContext,
    ) -> Vec<OuterAction> {
        if !ctx.stage_output_bound {
            return Vec::new();
        }
        let pos = self.virtual_host_pointer.or(ctx.host_pointer).unwrap_or([
            f64::from(ctx.host_size[0]) * 0.5,
            f64::from(ctx.host_size[1]) * 0.5,
        ]);
        let Some(motion) = self.project_stage_motion(ctx, pos) else {
            return Vec::new();
        };
        let Some((stage_name, _, _)) = &ctx.stage_output else {
            return Vec::new();
        };
        let output = Some(stage_name.clone());
        let mut actions = vec![
            motion,
            OuterAction::StageButton {
                output: output.clone(),
                button,
                pressed: true,
            },
            OuterAction::StageButton {
                output,
                button,
                pressed: false,
            },
        ];
        // If we are not currently hovering on stage, warp back to the host
        // monitor immediately after the synthetic right-click so the cursor
        // is not left stranded on the hidden staging output.
        if !self.on_stage {
            if let Some(warp) = self.build_host_warp(pos, ctx) {
                actions.push(warp);
            }
        }
        actions
    }

    fn project_stage_motion(&self, ctx: &OuterContext, host_px: [f64; 2]) -> Option<OuterAction> {
        let (_, projection) = ctx.aim?;
        let rect = ctx.guest_rect?;
        let (stage_name, out_w, out_h) = ctx.stage_output.as_ref()?;
        let point = projection.frame_point_at(host_px)?;
        let inside = (0.0..1.0).contains(&point[0]) && (0.0..1.0).contains(&point[1]);
        if !inside && self.pressed_in_window.is_empty() {
            return None;
        }
        let gx = rect.x + point[0] * rect.width;
        let gy = rect.y + point[1] * rect.height;
        Some(OuterAction::StageMotion {
            output: Some(stage_name.clone()),
            x: gx,
            y: gy,
            out_w: *out_w,
            out_h: *out_h,
        })
    }
}

// ---------------------------------------------------------------------------
// Dedicated evdev + uinput + virtual-pointer worker thread
// ---------------------------------------------------------------------------

struct TrackedOutputs {
    uinput_pressed: HashSet<u16>,
    vptr_pressed: HashMap<PointerButton, Option<String>>,
}

impl TrackedOutputs {
    fn new() -> Self {
        Self {
            uinput_pressed: HashSet::new(),
            vptr_pressed: HashMap::new(),
        }
    }

    fn emit_uinput(&mut self, uinput: &UinputMirror, events: &[InputEvent]) -> std::io::Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        for ev in events {
            if ev.event_type() == EventType::KEY {
                if ev.value() == 0 {
                    self.uinput_pressed.remove(&ev.code());
                } else {
                    self.uinput_pressed.insert(ev.code());
                }
            }
        }
        uinput.emit(events)
    }

    fn release_vptr_for_output(&mut self, output_name: &str, vptr: &mut VirtualPointerClient) {
        let to_release: Vec<(PointerButton, Option<String>)> = self
            .vptr_pressed
            .iter()
            .filter(|(_, out)| out.as_deref() == Some(output_name))
            .map(|(&button, out)| (button, out.clone()))
            .collect();
        for (button, output) in to_release {
            if matches!(vptr.button(output.as_deref(), button, false), Ok(true)) {
                self.vptr_pressed.remove(&button);
            }
        }
    }

    fn release_all(&mut self, uinput: &UinputMirror, vptr: &mut VirtualPointerClient) {
        for (button, output) in self.vptr_pressed.drain() {
            let _ = vptr.button(output.as_deref(), button, false);
        }
        if !self.uinput_pressed.is_empty() {
            let releases: Vec<InputEvent> = self
                .uinput_pressed
                .drain()
                .map(|code| InputEvent::new(EventType::KEY.0, code, 0))
                .collect();
            let _ = uinput.emit(&releases);
        }
    }
}

/// Pure state machine tracking which `wl_output` instance is bound for the
/// current niri virtual staging output generation.
///
/// Re-checking `latest_gen` in [`finish_bind`] guarantees a stage teardown/
/// recreate racing with a blocking Wayland sync can never record an old
/// generation alongside a new output instance (which would otherwise retire
/// the live instance on the next tick).
#[derive(Default, Debug, PartialEq, Eq)]
struct StageBindingTracker {
    bound_gen: u64,
    bound_name: Option<String>,
    active_instance: Option<u64>,
    retired_instance: Option<u64>,
}

impl StageBindingTracker {
    /// Reconciles against a fresh `StageSnapshot`. Returns `(output_name, inst)`
    /// if a previously bound output instance must now be retired.
    fn reconcile_snapshot(
        &mut self,
        stage_name: Option<&str>,
        stage_gen: u64,
    ) -> Option<(String, u64)> {
        let changed = stage_name.is_none()
            || stage_gen != self.bound_gen
            || self.bound_name.as_deref() != stage_name;
        if !changed {
            return None;
        }
        let prev_inst = self.active_instance.take()?;
        self.retired_instance = Some(prev_inst);
        self.bound_name.take().map(|name| (name, prev_inst))
    }

    fn needs_bind(&self, stage_name: &str, stage_gen: u64) -> bool {
        self.active_instance.is_none()
            || self.bound_gen != stage_gen
            || self.bound_name.as_deref() != Some(stage_name)
    }

    fn retired_instance(&self) -> Option<u64> {
        self.retired_instance
    }

    fn active_instance(&self) -> Option<u64> {
        self.active_instance
    }

    /// Commits a bind only if the stage snapshot generation and name did not
    /// advance while waiting for the Wayland roundtrip.
    fn finish_bind(
        &mut self,
        attempt_gen: u64,
        attempt_name: &str,
        instance: u64,
        latest_gen: u64,
        latest_name: Option<&str>,
    ) -> bool {
        if latest_gen != attempt_gen || latest_name != Some(attempt_name) {
            return false;
        }
        self.active_instance = Some(instance);
        self.bound_gen = attempt_gen;
        self.bound_name = Some(attempt_name.to_owned());
        self.retired_instance = None;
        true
    }

    fn on_instance_lost(&mut self) -> Option<(String, u64)> {
        let prev_inst = self.active_instance.take()?;
        self.retired_instance = Some(prev_inst);
        self.bound_name.take().map(|name| (name, prev_inst))
    }
}

fn run_outer_worker(shared: Arc<Mutex<SharedState>>, stage: Arc<NiriStage>, stop: Arc<AtomicBool>) {
    let acquired = match acquire_input_handles(&stop) {
        Ok(handles) => handles,
        Err(error) => {
            log::warn!("outer Wayland window input unavailable: {error}");
            let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
            state.outer_starting = false;
            state.outer_failed = true;
            if !stop.load(Ordering::Acquire) {
                state.outer_notice = Some(format!(
                    "Outer desktop windows cannot take input ({error}). Built-in session windows work without authorization."
                ));
            }
            return;
        }
    };
    let mut devices = acquired.devices;
    let uinput = acquired.uinput;

    let mut vptr = match VirtualPointerClient::connect() {
        Ok(client) => client,
        Err(error) => {
            log::warn!("virtual pointer unavailable for outer Wayland passthrough: {error}");
            let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
            state.outer_starting = false;
            state.outer_failed = true;
            state.outer_notice = Some(format!("Compositor virtual pointer unavailable: {error}"));
            return;
        }
    };

    for device in &devices {
        let _ = set_nonblocking(device.as_raw_fd());
    }
    let mut device_pressed: Vec<HashSet<u16>> =
        (0..devices.len()).map(|_| HashSet::new()).collect();
    let mut tracked = TrackedOutputs::new();

    // Activate outer passthrough and NOW stage any currently placed outer
    // guests onto the virtual output (never moving windows before input works).
    let initial_outer_guests = {
        let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
        state.outer_starting = false;
        state.outer_active = true;
        state.outer_guest_ids()
    };
    stage.set_outer_guests(initial_outer_guests);

    let mut grabbed = false;
    let mut exit_notice: Option<String> = None;
    let mut stage_binding = StageBindingTracker::default();

    while !stop.load(Ordering::Acquire) {
        if devices.is_empty() {
            log::warn!(
                "all grabbed evdev devices disconnected; stopping outer Wayland passthrough"
            );
            exit_notice = Some(
                "Outer desktop window input stopped because all grabbed input devices disconnected."
                    .to_owned(),
            );
            break;
        }

        // Continuously drain queued Wayland events (including `global_remove`
        // and new `wl_output` globals) even while ungrabbed so recreated
        // staging outputs never reuse stale `zwlr_virtual_pointer_v1` handles.
        if let Err(VirtualPointerError::Disconnected(error)) = vptr.poll_events() {
            log::warn!("virtual pointer lost Wayland connection: {error}");
            exit_notice = Some(format!(
                "Outer desktop window input stopped: compositor connection lost ({error})."
            ));
            break;
        }

        let snap = stage.snapshot();
        // If the staging output was torn down or recreated, release any buttons
        // still held on that output BEFORE retiring its virtual pointer so the
        // compositor never strands a held button / ClickGrab.
        if let Some((prev_name, prev_inst)) = stage_binding.reconcile_snapshot(
            snap.stage_output_name.as_deref(),
            snap.stage_output_generation,
        ) {
            tracked.release_vptr_for_output(&prev_name, &mut vptr);
            vptr.retire_output_pointer(&prev_name, prev_inst);
            shared
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .stage_output_bound = false;
        } else if snap.stage_output_name.is_none() || stage_binding.active_instance().is_none() {
            shared
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .stage_output_bound = false;
        }

        // If an outer desktop guest took niri foreground focus, clear any
        // stale embedded session focus so `foreground()` stays consistent.
        if matches!(snap.foreground, Foreground::Window(id) if !id.is_embedded()) {
            clear_embedded_focus(&shared);
        }
        let (has_outer_guests, viewer_in_front, ctx) = build_context(&shared, &snap);
        let stage_ready = snap.stage_output_name.is_some() && !snap.stage_failed;
        let active_outer_drag = shared
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .outer_router
            .window_holds_pointer();

        // Grab ONLY while outer guests exist, the staging virtual output is
        // live, AND the viewer or one of its guests is in front (or finishing
        // an active drag). Switching to another app or a lock screen ungrabs
        // immediately so private typing never passes through this process.
        let should_grab = has_outer_guests && stage_ready && (viewer_in_front || active_outer_drag);

        if should_grab && !grabbed {
            // Wait until every physical key/button is released before grabbing
            // so we never trap a held key's release event.
            if !any_keys_pressed(&devices) {
                let mut busy_indices = Vec::new();
                for (idx, device) in devices.iter_mut().enumerate() {
                    if let Err(error) = device.grab() {
                        log::debug!("skipping busy evdev device {:?}: {error}", device.name());
                        busy_indices.push(idx);
                    }
                }
                for idx in busy_indices.into_iter().rev() {
                    devices.remove(idx);
                    device_pressed.remove(idx);
                }
                let has_grabbed_pointer = devices.iter().any(|d| {
                    d.supported_relative_axes().is_some_and(|axes| {
                        axes.contains(RelativeAxisCode::REL_X)
                            && axes.contains(RelativeAxisCode::REL_Y)
                    })
                });
                if has_grabbed_pointer {
                    grabbed = true;
                    let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
                    state.outer_grabbed = true;
                    state.using_ungrabbed_pointer = false;
                    // Refresh freshness timestamp so in-flight Wayland pointer
                    // motion queued right before EVIOCGRAB does not falsely
                    // mark the pointer as ungrabbed.
                    state.last_grabbed_motion = Some(Instant::now());
                } else {
                    for device in &mut devices {
                        let _ = device.ungrab();
                    }
                    exit_notice = Some(
                        "Outer desktop window input unavailable: mouse devices are exclusively grabbed by another program."
                            .to_owned(),
                    );
                    break;
                }
            }
        } else if !should_grab && grabbed {
            ungrab_and_release_all(
                &shared,
                &ctx,
                &mut devices,
                &mut device_pressed,
                &uinput,
                &mut vptr,
                &mut tracked,
            );
            grabbed = false;
            let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
            state.outer_grabbed = false;
            state.stage_output_bound = false;
        }

        // Never enter the staging output or run virtual-pointer routing while
        // devices are ungrabbed, or the cursor would warp off-screen without
        // evdev motion to track or return it.
        if !grabbed {
            thread::sleep(Duration::from_millis(20));
            continue;
        }

        if let Some((stage_name, _, _)) = &ctx.stage_output {
            if stage_binding.needs_bind(stage_name, snap.stage_output_generation) {
                let attempt_gen = snap.stage_output_generation;
                match vptr.ensure_output(stage_name, stage_binding.retired_instance()) {
                    Ok(Some(inst)) => {
                        let latest = stage.snapshot();
                        let bound = stage_binding.finish_bind(
                            attempt_gen,
                            stage_name,
                            inst,
                            latest.stage_output_generation,
                            latest.stage_output_name.as_deref(),
                        );
                        shared
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .stage_output_bound = bound;
                    }
                    Ok(None) => {
                        shared
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .stage_output_bound = false;
                    }
                    Err(VirtualPointerError::TimedOut) => {
                        log::debug!("virtual pointer output query timed out; retrying");
                        shared
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .stage_output_bound = false;
                    }
                    Err(VirtualPointerError::Disconnected(error)) => {
                        log::warn!("virtual pointer lost Wayland connection: {error}");
                        exit_notice = Some(format!(
                            "Outer desktop window input stopped: compositor connection lost ({error})."
                        ));
                        break;
                    }
                }
            } else {
                match vptr.output_instance(stage_name) {
                    Ok(cur) if cur == stage_binding.active_instance() && cur.is_some() => {
                        shared
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .stage_output_bound = true;
                    }
                    Ok(_) => {
                        if let Some((prev_name, prev_inst)) = stage_binding.on_instance_lost() {
                            tracked.release_vptr_for_output(&prev_name, &mut vptr);
                            vptr.retire_output_pointer(&prev_name, prev_inst);
                        }
                        shared
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .stage_output_bound = false;
                    }
                    Err(VirtualPointerError::TimedOut) => {}
                    Err(VirtualPointerError::Disconnected(error)) => {
                        log::warn!("virtual pointer lost Wayland connection: {error}");
                        exit_notice = Some(format!(
                            "Outer desktop window input stopped: compositor connection lost ({error})."
                        ));
                        break;
                    }
                }
            }
        } else {
            shared
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .stage_output_bound = false;
        }

        // Rebuild context after `outer_grabbed` and `stage_output_bound` updates.
        let (_, _, ctx) = build_context(&shared, &snap);

        // Sync aim transitions and execute any queued synthetic right-clicks
        // (drained ONLY here and ONLY once the staging output is bound so
        // clicks are never discarded while binding or after poll).
        let actions = {
            let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(vhp) = state.outer_router.virtual_host_pointer() {
                state.host_pointer = Some(vhp);
            }
            let mut list = state.outer_router.sync_aim(&ctx);
            if ctx.stage_output_bound {
                let synthetic_clicks: Vec<(u64, PointerButton)> =
                    state.pending_outer_clicks.drain(..).collect();
                if !synthetic_clicks.is_empty() {
                    let mut click_ctx = ctx.clone();
                    click_ctx.host_pointer = state.host_pointer;
                    let aimed_id = click_ctx.aim.map(|(id, _)| id);
                    for (target_id, button) in synthetic_clicks {
                        if aimed_id == Some(target_id) {
                            list.extend(state.outer_router.on_synthetic_click(button, &click_ctx));
                        }
                    }
                }
            }
            list
        };
        if let Err(error) = execute_actions(&actions, &uinput, &mut vptr, &shared, &mut tracked) {
            exit_notice = Some(format!(
                "Outer desktop window input stopped: compositor connection lost ({error})."
            ));
            break;
        }

        let mut pollfds: Vec<libc::pollfd> = devices
            .iter()
            .map(|dev| libc::pollfd {
                fd: dev.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        let ready = unsafe { libc::poll(pollfds.as_mut_ptr(), pollfds.len() as libc::nfds_t, 8) };
        if ready <= 0 {
            continue;
        }

        let snap = stage.snapshot();
        let (_, _, ctx) = build_context(&shared, &snap);

        let mut dead_indices = Vec::new();
        let mut wayland_failed = false;

        for idx in 0..devices.len() {
            let revents = pollfds[idx].revents;
            if (revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
                && (revents & libc::POLLIN) == 0
            {
                dead_indices.push(idx);
                continue;
            }
            if revents & libc::POLLIN == 0 {
                continue;
            }
            let batch: Vec<InputEvent> = match devices[idx].fetch_events() {
                Ok(iter) => iter.collect(),
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => continue,
                Err(_) => {
                    dead_indices.push(idx);
                    continue;
                }
            };
            let mut passthrough_batch = Vec::new();
            let mut dx = 0i32;
            let mut dy = 0i32;

            for ev in batch {
                match ev.destructure() {
                    EventSummary::RelativeAxis(_, RelativeAxisCode::REL_X, value) => {
                        dx = dx.saturating_add(value);
                    }
                    EventSummary::RelativeAxis(_, RelativeAxisCode::REL_Y, value) => {
                        dy = dy.saturating_add(value);
                    }
                    EventSummary::RelativeAxis(_, RelativeAxisCode::REL_WHEEL, steps) => {
                        let acts = {
                            let state = shared.lock().unwrap_or_else(|p| p.into_inner());
                            state.outer_router.on_wheel(false, -steps, &ctx)
                        };
                        if matches!(acts.as_slice(), [OuterAction::ForwardUinput]) {
                            passthrough_batch.push(ev);
                        } else if execute_actions(&acts, &uinput, &mut vptr, &shared, &mut tracked)
                            .is_err()
                        {
                            wayland_failed = true;
                            break;
                        }
                    }
                    EventSummary::RelativeAxis(_, RelativeAxisCode::REL_HWHEEL, steps) => {
                        let acts = {
                            let state = shared.lock().unwrap_or_else(|p| p.into_inner());
                            state.outer_router.on_wheel(true, steps, &ctx)
                        };
                        if matches!(acts.as_slice(), [OuterAction::ForwardUinput]) {
                            passthrough_batch.push(ev);
                        } else if execute_actions(&acts, &uinput, &mut vptr, &shared, &mut tracked)
                            .is_err()
                        {
                            wayland_failed = true;
                            break;
                        }
                    }
                    EventSummary::RelativeAxis(
                        _,
                        RelativeAxisCode::REL_WHEEL_HI_RES | RelativeAxisCode::REL_HWHEEL_HI_RES,
                        _,
                    ) => {
                        let on_stage = shared
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .outer_router
                            .on_stage;
                        if !on_stage {
                            passthrough_batch.push(ev);
                        }
                    }
                    EventSummary::Key(_, code, value) => {
                        if value == 0 {
                            device_pressed[idx].remove(&code.0);
                        } else {
                            device_pressed[idx].insert(code.0);
                        }
                        if let Some(button) = pointer_button_from_evdev(code) {
                            let pressed = value != 0;
                            let acts = {
                                let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
                                state.outer_router.on_button(button, pressed, &ctx)
                            };
                            if matches!(acts.as_slice(), [OuterAction::ForwardUinput]) {
                                passthrough_batch.push(ev);
                            } else if execute_actions(
                                &acts,
                                &uinput,
                                &mut vptr,
                                &shared,
                                &mut tracked,
                            )
                            .is_err()
                            {
                                wayland_failed = true;
                                break;
                            }
                        } else {
                            let acts = {
                                let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
                                state
                                    .outer_router
                                    .on_key(ScanCode(u32::from(code.0)), value, &ctx)
                            };
                            if matches!(acts.as_slice(), [OuterAction::ForwardUinput]) {
                                passthrough_batch.push(ev);
                            } else if execute_actions(
                                &acts,
                                &uinput,
                                &mut vptr,
                                &shared,
                                &mut tracked,
                            )
                            .is_err()
                            {
                                wayland_failed = true;
                                break;
                            }
                        }
                    }
                    EventSummary::Synchronization(_, _, _) => {
                        if dx != 0 || dy != 0 {
                            let acts = {
                                let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
                                state.last_grabbed_motion = Some(Instant::now());
                                state.using_ungrabbed_pointer = false;
                                let list = state.outer_router.on_relative_motion(
                                    f64::from(dx),
                                    f64::from(dy),
                                    &ctx,
                                );
                                if let Some(vhp) = state.outer_router.virtual_host_pointer() {
                                    state.host_pointer = Some(vhp);
                                }
                                list
                            };
                            if matches!(acts.as_slice(), [OuterAction::ForwardUinput]) {
                                if dx != 0 {
                                    passthrough_batch.push(InputEvent::new(
                                        EventType::RELATIVE.0,
                                        RelativeAxisCode::REL_X.0,
                                        dx,
                                    ));
                                }
                                if dy != 0 {
                                    passthrough_batch.push(InputEvent::new(
                                        EventType::RELATIVE.0,
                                        RelativeAxisCode::REL_Y.0,
                                        dy,
                                    ));
                                }
                            } else if execute_actions(
                                &acts,
                                &uinput,
                                &mut vptr,
                                &shared,
                                &mut tracked,
                            )
                            .is_err()
                            {
                                wayland_failed = true;
                                break;
                            }
                            dx = 0;
                            dy = 0;
                        }
                        if !passthrough_batch.is_empty() {
                            let _ = tracked.emit_uinput(&uinput, &passthrough_batch);
                            passthrough_batch.clear();
                        }
                    }
                    _ => {
                        passthrough_batch.push(ev);
                    }
                }
            }

            if wayland_failed {
                break;
            }

            if dx != 0 || dy != 0 {
                let acts = {
                    let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
                    state.last_grabbed_motion = Some(Instant::now());
                    state.using_ungrabbed_pointer = false;
                    let list =
                        state
                            .outer_router
                            .on_relative_motion(f64::from(dx), f64::from(dy), &ctx);
                    if let Some(vhp) = state.outer_router.virtual_host_pointer() {
                        state.host_pointer = Some(vhp);
                    }
                    list
                };
                if matches!(acts.as_slice(), [OuterAction::ForwardUinput]) {
                    if dx != 0 {
                        passthrough_batch.push(InputEvent::new(
                            EventType::RELATIVE.0,
                            RelativeAxisCode::REL_X.0,
                            dx,
                        ));
                    }
                    if dy != 0 {
                        passthrough_batch.push(InputEvent::new(
                            EventType::RELATIVE.0,
                            RelativeAxisCode::REL_Y.0,
                            dy,
                        ));
                    }
                } else if execute_actions(&acts, &uinput, &mut vptr, &shared, &mut tracked).is_err()
                {
                    wayland_failed = true;
                    break;
                }
            }
            if !passthrough_batch.is_empty() {
                let _ = tracked.emit_uinput(&uinput, &passthrough_batch);
            }
        }

        if wayland_failed {
            exit_notice =
                Some("Outer desktop window input stopped: compositor connection lost.".to_owned());
            break;
        }

        // Cleanly release every key/button held by unplugged devices and drop
        // their descriptors so `poll` never spins on `POLLHUP`.
        for idx in dead_indices.into_iter().rev() {
            let held_codes: Vec<u16> = device_pressed.remove(idx).into_iter().collect();
            let mut dead_dev = devices.remove(idx);
            if grabbed {
                let _ = dead_dev.ungrab();
            }
            for code in held_codes {
                if let Some(button) = pointer_button_from_evdev(KeyCode::new(code)) {
                    let acts = {
                        let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
                        state.outer_router.on_button(button, false, &ctx)
                    };
                    if matches!(acts.as_slice(), [OuterAction::ForwardUinput]) {
                        if tracked.uinput_pressed.contains(&code) {
                            let _ = tracked.emit_uinput(
                                &uinput,
                                &[InputEvent::new(EventType::KEY.0, code, 0)],
                            );
                        }
                    } else {
                        let _ = execute_actions(&acts, &uinput, &mut vptr, &shared, &mut tracked);
                    }
                } else {
                    let acts = {
                        let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
                        state
                            .outer_router
                            .on_key(ScanCode(u32::from(code)), 0, &ctx)
                    };
                    if matches!(acts.as_slice(), [OuterAction::ForwardUinput]) {
                        if tracked.uinput_pressed.contains(&code) {
                            let _ = tracked.emit_uinput(
                                &uinput,
                                &[InputEvent::new(EventType::KEY.0, code, 0)],
                            );
                        }
                    } else {
                        let _ = execute_actions(&acts, &uinput, &mut vptr, &shared, &mut tracked);
                    }
                }
            }
        }
    }

    let snap = stage.snapshot();
    let (_, _, final_ctx) = build_context(&shared, &snap);
    if grabbed {
        ungrab_and_release_all(
            &shared,
            &final_ctx,
            &mut devices,
            &mut device_pressed,
            &uinput,
            &mut vptr,
            &mut tracked,
        );
    } else {
        tracked.release_all(&uinput, &mut vptr);
    }

    // Restore any staged outer guests whenever the outer worker exits.
    stage.set_outer_guests(HashSet::new());
    let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
    state.outer_active = false;
    state.outer_grabbed = false;
    state.stage_output_bound = false;
    state.pending_outer_clicks.clear();
    if let Some(notice) = exit_notice {
        state.outer_failed = true;
        if state.outer_notice.is_none() {
            state.outer_notice = Some(notice);
        }
    }
}

fn clear_embedded_focus(shared: &Arc<Mutex<SharedState>>) {
    let (release_keys, had_embedded) = {
        let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
        let had = state.embedded_foreground.take().is_some();
        let keys: Vec<ScanCode> = if had {
            state.embedded_pressed_keys.drain().collect()
        } else {
            Vec::new()
        };
        (keys, had)
    };
    for key in release_keys {
        embedded::send_key(key.0, false);
    }
    if had_embedded {
        embedded::focus_window(None);
    }
}

fn ungrab_and_release_all(
    shared: &Arc<Mutex<SharedState>>,
    ctx: &OuterContext,
    devices: &mut [Device],
    device_pressed: &mut [HashSet<u16>],
    uinput: &UinputMirror,
    vptr: &mut VirtualPointerClient,
    tracked: &mut TrackedOutputs,
) {
    let leave_actions = {
        let mut state = shared.lock().unwrap_or_else(|p| p.into_inner());
        state.outer_router.force_leave_stage(ctx)
    };
    let _ = execute_actions(&leave_actions, uinput, vptr, shared, tracked);
    if leave_actions
        .iter()
        .any(|a| matches!(a, OuterAction::HostWarp { .. }))
    {
        let _ = vptr.sync_timeout(WARP_SYNC_TIMEOUT);
    }
    tracked.release_all(uinput, vptr);
    for set in device_pressed.iter_mut() {
        set.clear();
    }
    for device in devices.iter_mut() {
        let _ = device.ungrab();
    }
}

fn build_context(
    shared: &Arc<Mutex<SharedState>>,
    snap: &StageSnapshot,
) -> (bool, bool, OuterContext) {
    let state = shared.lock().unwrap_or_else(|p| p.into_inner());
    let has_outer_guests = state
        .guests
        .iter()
        .any(|id| matches!(id, RawWindowId::Niri { .. }));
    let aim = state.aim.as_ref().and_then(|a| match a.window.0 {
        RawWindowId::Niri { id, .. } => Some((id, a.projection)),
        _ => None,
    });
    let guest_rect = aim.and_then(|(id, _)| snap.guest_rects.get(&id).copied());
    let stage_output = snap.stage_output_name.as_ref().map(|name| {
        (
            name.clone(),
            snap.stage_output_size.0,
            snap.stage_output_size.1,
        )
    });
    let (another_has_keyboard, guest_has_keyboard, viewer_in_front) = match snap.foreground {
        Foreground::Host => (false, false, true),
        Foreground::Window(win) => {
            let is_guest = state.guests.contains(&win.0);
            (true, is_guest, is_guest)
        }
        Foreground::None => (false, false, state.embedded_foreground.is_some()),
    };
    let ctx = OuterContext {
        aim,
        guest_rect,
        stage_output,
        host_output: snap.host_output.clone(),
        host_size: state.host_size,
        host_scale: state.host_scale,
        host_pointer: state.host_pointer,
        host_holds_input: state.host_holds_input,
        host_hit_test: state.host_hit_test,
        pointer_grabbed: state.outer_grabbed && !state.using_ungrabbed_pointer,
        stage_output_bound: state.stage_output_bound,
        another_has_keyboard,
        guest_has_keyboard,
        compositor_pid: snap.compositor_pid,
        reserved_buttons: state.reserved_buttons.clone(),
        release_keys: state.release_keys.clone(),
    };
    (has_outer_guests, viewer_in_front, ctx)
}

fn execute_actions(
    actions: &[OuterAction],
    uinput: &UinputMirror,
    vptr: &mut VirtualPointerClient,
    shared: &Arc<Mutex<SharedState>>,
    tracked: &mut TrackedOutputs,
) -> Result<(), Error> {
    let map_vp = |res: Result<bool, VirtualPointerError>| -> Result<(), Error> {
        match res {
            Ok(_) => Ok(()),
            Err(VirtualPointerError::TimedOut) => {
                log::debug!("virtual pointer sync timed out; continuing");
                Ok(())
            }
            Err(VirtualPointerError::Disconnected(err)) => Err(err),
        }
    };
    for (idx, action) in actions.iter().enumerate() {
        match action {
            OuterAction::ForwardUinput => {}
            OuterAction::StageMotion {
                output,
                x,
                y,
                out_w,
                out_h,
            } => {
                map_vp(vptr.motion_absolute(output.as_deref(), *x, *y, *out_w, *out_h))?;
            }
            OuterAction::StageButton {
                output,
                button,
                pressed,
            } => match vptr.button(output.as_deref(), *button, *pressed) {
                Ok(true) => {
                    if *pressed {
                        tracked.vptr_pressed.insert(*button, output.clone());
                    } else {
                        tracked.vptr_pressed.remove(button);
                    }
                }
                Ok(false) => {
                    if !*pressed {
                        log::warn!(
                                "virtual pointer release for {button:?} on {output:?} was not delivered"
                            );
                    }
                }
                Err(VirtualPointerError::TimedOut) => {
                    log::debug!("virtual pointer sync timed out; continuing");
                }
                Err(VirtualPointerError::Disconnected(err)) => return Err(err),
            },
            OuterAction::StageWheel {
                output,
                horizontal,
                steps,
            } => {
                map_vp(vptr.axis_wheel(output.as_deref(), *horizontal, *steps))?;
            }
            OuterAction::HostWarp {
                output,
                x,
                y,
                out_w,
                out_h,
            } => {
                map_vp(vptr.motion_absolute(output.as_deref(), *x, *y, *out_w, *out_h))?;
                // If a host button replay follows this warp, wait for the
                // compositor to acknowledge the warp before injecting the
                // uinput click so the click lands at the warped position.
                let replay_follows = actions[idx + 1..]
                    .iter()
                    .any(|a| matches!(a, OuterAction::ReplayHostButton { .. }));
                if replay_follows {
                    match vptr.sync_timeout(WARP_SYNC_TIMEOUT) {
                        Ok(()) => {}
                        Err(VirtualPointerError::TimedOut) => {
                            log::debug!("return-warp sync timed out before click replay");
                        }
                        Err(VirtualPointerError::Disconnected(err)) => return Err(err),
                    }
                }
            }
            OuterAction::ReplayHostButton { button, pressed } => {
                let code = evdev_key_from_button(*button);
                let _ = tracked.emit_uinput(
                    uinput,
                    &[InputEvent::new(
                        EventType::KEY.0,
                        code.0,
                        i32::from(*pressed),
                    )],
                );
            }
            OuterAction::Emit(event) => {
                if matches!(event, PassthroughEvent::WindowPressed(id) if !id.is_embedded()) {
                    clear_embedded_focus(shared);
                }
                shared
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .events
                    .push(*event);
            }
        }
    }
    Ok(())
}

fn any_keys_pressed(devices: &[Device]) -> bool {
    devices.iter().any(|dev| {
        dev.get_key_state()
            .ok()
            .is_some_and(|keys| keys.iter().next().is_some())
    })
}

fn set_nonblocking(fd: std::os::fd::RawFd) -> std::io::Result<()> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error());
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

fn pointer_button_from_evdev(code: KeyCode) -> Option<PointerButton> {
    match code {
        KeyCode::BTN_LEFT => Some(PointerButton::Primary),
        KeyCode::BTN_RIGHT => Some(PointerButton::Secondary),
        KeyCode::BTN_MIDDLE => Some(PointerButton::Middle),
        KeyCode::BTN_SIDE => Some(PointerButton::Back),
        KeyCode::BTN_EXTRA => Some(PointerButton::Forward),
        _ => None,
    }
}

fn evdev_key_from_button(button: PointerButton) -> KeyCode {
    match button {
        PointerButton::Primary => KeyCode::BTN_LEFT,
        PointerButton::Secondary => KeyCode::BTN_RIGHT,
        PointerButton::Middle => KeyCode::BTN_MIDDLE,
        PointerButton::Back => KeyCode::BTN_SIDE,
        PointerButton::Forward => KeyCode::BTN_EXTRA,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_projection() -> FrameProjection {
        // Guest frame drawn at host physical pixels [100..500, 50..350] (400x300).
        FrameProjection {
            host_from_frame: [[400.0, 0.0, 100.0], [0.0, 300.0, 50.0], [0.0, 0.0, 1.0]],
        }
    }

    fn base_ctx() -> OuterContext {
        OuterContext {
            aim: Some((42, flat_projection())),
            guest_rect: Some(GuestRect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            }),
            stage_output: Some(("desktop-windows-stage".into(), 3840, 2160)),
            host_output: Some(HostOutputInfo {
                output_name: "DP-6".into(),
                output_width: 1920,
                output_height: 1080,
                output_scale: 1.0,
                known_origin: Some([100.0, 40.0]),
                window_width: 1200.0,
                window_height: 800.0,
            }),
            host_size: [1200, 800],
            host_scale: 1.0,
            host_pointer: Some([300.0, 200.0]), // center of flat_projection -> (0.5, 0.5)
            host_holds_input: false,
            host_hit_test: true,
            pointer_grabbed: true,
            stage_output_bound: true,
            another_has_keyboard: false,
            guest_has_keyboard: false,
            compositor_pid: 99,
            reserved_buttons: vec![PointerButton::Secondary],
            release_keys: vec![ScanCode(97)], // KEY_RIGHTCTRL
        }
    }

    #[test]
    fn hover_and_projected_drag_route_to_stage_and_warp_back_on_leave() {
        let mut router = OuterRouter::default();
        let ctx = base_ctx();

        let enter = router.sync_aim(&ctx);
        match enter.as_slice() {
            [OuterAction::StageMotion {
                output,
                x,
                y,
                out_w: 3840,
                out_h: 2160,
            }] => {
                assert_eq!(output.as_deref(), Some("desktop-windows-stage"));
                assert!(
                    (x - 400.0).abs() < 1e-6 && (y - 300.0).abs() < 1e-6,
                    "{x}, {y}"
                );
            }
            other => panic!("unexpected enter actions: {other:?}"),
        }

        let press = router.on_button(PointerButton::Primary, true, &ctx);
        assert!(router.window_holds_pointer());
        assert!(press.iter().any(|a| matches!(
            a,
            OuterAction::StageButton {
                button: PointerButton::Primary,
                pressed: true,
                ..
            }
        )));
        assert!(press
            .iter()
            .any(|a| matches!(a, OuterAction::Emit(PassthroughEvent::WindowPressed(_)))));

        let drag = router.on_relative_motion(400.0, 0.0, &ctx);
        match drag.as_slice() {
            [OuterAction::StageMotion {
                output,
                x,
                y,
                out_w: 3840,
                out_h: 2160,
            }] => {
                assert_eq!(output.as_deref(), Some("desktop-windows-stage"));
                assert!(
                    (x - 1200.0).abs() < 1e-6 && (y - 300.0).abs() < 1e-6,
                    "{x}, {y}"
                );
            }
            other => panic!("unexpected drag actions: {other:?}"),
        }

        let release = router.on_button(PointerButton::Primary, false, &ctx);
        assert!(!router.window_holds_pointer());
        assert_eq!(
            release,
            vec![OuterAction::StageButton {
                output: Some("desktop-windows-stage".into()),
                button: PointerButton::Primary,
                pressed: false,
            }]
        );

        let mut left_ctx = ctx.clone();
        left_ctx.aim = None;
        let leave = router.sync_aim(&left_ctx);
        assert_eq!(
            leave,
            vec![OuterAction::HostWarp {
                output: Some("DP-6".into()),
                x: 800.0,
                y: 240.0,
                out_w: 1920,
                out_h: 1080,
            }]
        );
    }

    #[test]
    fn reserved_right_button_and_release_key_and_look_keys_are_intercepted() {
        let mut router = OuterRouter::default();
        let mut ctx = base_ctx();
        router.sync_aim(&ctx);

        assert_eq!(
            router.on_button(PointerButton::Secondary, true, &ctx),
            vec![OuterAction::Emit(PassthroughEvent::HostButton {
                button: PointerButton::Secondary,
                pressed: true,
            })]
        );
        assert_eq!(
            router.on_button(PointerButton::Secondary, false, &ctx),
            vec![OuterAction::Emit(PassthroughEvent::HostButton {
                button: PointerButton::Secondary,
                pressed: false,
            })]
        );

        ctx.another_has_keyboard = true;
        ctx.guest_has_keyboard = true;
        assert_eq!(
            router.on_key(ScanCode(97), 1, &ctx),
            vec![OuterAction::Emit(PassthroughEvent::ReleaseKeyPressed)]
        );
        assert!(router.on_key(ScanCode(97), 2, &ctx).is_empty());
        assert!(router.on_key(ScanCode(97), 0, &ctx).is_empty());

        assert_eq!(
            router.on_key(ScanCode(17), 1, &ctx),
            vec![OuterAction::ForwardUinput]
        );

        ctx.host_holds_input = true;
        assert_eq!(
            router.on_key(ScanCode(17), 1, &ctx),
            vec![OuterAction::Emit(PassthroughEvent::Key {
                key: ScanCode(17),
                pressed: true,
            })]
        );
        assert_eq!(
            router.on_relative_motion(12.0, -4.0, &ctx),
            vec![OuterAction::Emit(PassthroughEvent::PointerMotion {
                dx: 12.0,
                dy: -4.0,
            })]
        );
        assert_eq!(
            router.on_key(ScanCode(17), 0, &ctx),
            vec![OuterAction::Emit(PassthroughEvent::Key {
                key: ScanCode(17),
                pressed: false,
            })]
        );
    }

    #[test]
    fn tiled_host_origin_self_calibrates_after_return_warp() {
        let mut router = OuterRouter::default();
        let mut ctx = base_ctx();
        ctx.host_output.as_mut().unwrap().known_origin = None;
        router.sync_aim(&ctx);

        let mut left_ctx = ctx.clone();
        left_ctx.aim = None;
        let leave = router.sync_aim(&left_ctx);
        assert_eq!(
            leave,
            vec![OuterAction::HostWarp {
                output: Some("DP-6".into()),
                x: 660.0,
                y: 340.0,
                out_w: 1920,
                out_h: 1080,
            }]
        );

        router.observe_host_pointer([460.0, 240.0], 1.0);
        assert_eq!(router.calibrated_host_origin, Some([200.0, 100.0]));

        assert_eq!(
            router.sync_aim(&left_ctx),
            vec![OuterAction::HostWarp {
                output: Some("DP-6".into()),
                x: 500.0,
                y: 300.0,
                out_w: 1920,
                out_h: 1080,
            }]
        );
    }

    #[test]
    fn edge_crossing_press_waits_for_host_hit_test_before_replaying() {
        let mut router = OuterRouter::default();
        let mut ctx = base_ctx();
        ctx.host_hit_test = false;
        router.sync_aim(&ctx);
        // Move off the right edge of the quad (host x=600 -> u=1.25).
        assert!(router.on_relative_motion(300.0, 0.0, &ctx).is_empty());
        // Wheel off the quad also returns to uinput instead of the guest.
        assert_eq!(
            router.on_wheel(false, 1, &ctx),
            vec![OuterAction::ForwardUinput]
        );
        assert!(router
            .on_button(PointerButton::Primary, true, &ctx)
            .is_empty());
        assert!(router.holding_back());
        assert!(router
            .on_button(PointerButton::Primary, false, &ctx)
            .is_empty());

        // Aim ends while host_hit_test is still false: warps back but waits
        // before replaying so the click cannot fall through behind the viewer.
        let mut left_ctx = ctx.clone();
        left_ctx.aim = None;
        let warp_only = router.sync_aim(&left_ctx);
        assert_eq!(warp_only.len(), 1);
        assert!(matches!(warp_only[0], OuterAction::HostWarp { .. }));
        assert!(router.holding_back());

        // Once Bevy commits host_hit_test = true, the held click replays in order.
        left_ctx.host_hit_test = true;
        let replayed = router.sync_aim(&left_ctx);
        assert_eq!(
            replayed,
            vec![
                OuterAction::ReplayHostButton {
                    button: PointerButton::Primary,
                    pressed: true,
                },
                OuterAction::ReplayHostButton {
                    button: PointerButton::Primary,
                    pressed: false,
                },
            ]
        );
        assert!(!router.holding_back());
    }

    #[test]
    fn without_staging_output_router_never_enters_stage_or_targets_host_monitor() {
        let mut router = OuterRouter::default();
        let mut ctx = base_ctx();
        ctx.stage_output = None;
        assert!(router.sync_aim(&ctx).is_empty());
        assert!(!router.on_stage);
        assert_eq!(
            router.on_relative_motion(10.0, 5.0, &ctx),
            vec![OuterAction::ForwardUinput]
        );
        assert_eq!(
            router.on_button(PointerButton::Primary, true, &ctx),
            vec![OuterAction::ForwardUinput]
        );
    }

    #[test]
    fn crosshair_click_while_looking_warps_cursor_back_on_release() {
        let mut router = OuterRouter::default();
        let mut ctx = base_ctx();
        // Put the quad around the view center [600, 400].
        ctx.aim = Some((
            42,
            FrameProjection {
                host_from_frame: [[400.0, 0.0, 400.0], [0.0, 300.0, 250.0], [0.0, 0.0, 1.0]],
            },
        ));
        ctx.host_holds_input = true;

        let press = router.on_button(PointerButton::Primary, true, &ctx);
        assert!(press
            .iter()
            .any(|a| matches!(a, OuterAction::StageMotion { .. })));
        assert!(press.iter().any(|a| matches!(
            a,
            OuterAction::StageButton {
                button: PointerButton::Primary,
                pressed: true,
                ..
            }
        )));
        assert!(router.cursor_on_stage);

        let release = router.on_button(PointerButton::Primary, false, &ctx);
        assert!(matches!(
            release.as_slice(),
            [
                OuterAction::StageButton {
                    button: PointerButton::Primary,
                    pressed: false,
                    ..
                },
                OuterAction::HostWarp { .. }
            ]
        ));
        assert!(!router.cursor_on_stage);
    }

    #[test]
    fn switching_aimed_guest_reprojects_and_removing_mid_drag_releases_button() {
        let mut router = OuterRouter::default();
        let ctx = base_ctx();
        router.sync_aim(&ctx);
        router.on_button(PointerButton::Primary, true, &ctx);
        assert!(router.window_holds_pointer());

        // Switching to a second guest while staying on stage emits fresh motion.
        let mut ctx2 = ctx.clone();
        ctx2.aim = Some((99, flat_projection()));
        ctx2.guest_rect = Some(GuestRect {
            x: 100.0,
            y: 50.0,
            width: 800.0,
            height: 600.0,
        });
        let switched = router.sync_aim(&ctx2);
        assert!(matches!(
            switched.as_slice(),
            [OuterAction::StageMotion { x, y, .. }]
                if (*x - 500.0).abs() < 1e-6 && (*y - 350.0).abs() < 1e-6
        ));

        // Removing the guest mid-drag releases the held button AND warps back.
        let mut removed = ctx2.clone();
        removed.aim = None;
        removed.guest_rect = None;
        let left = router.sync_aim(&removed);
        assert!(left.iter().any(|a| matches!(
            a,
            OuterAction::StageButton {
                button: PointerButton::Primary,
                pressed: false,
                ..
            }
        )));
        assert!(left
            .iter()
            .any(|a| matches!(a, OuterAction::HostWarp { .. })));
        assert!(!router.window_holds_pointer());
    }

    #[test]
    fn build_context_is_read_only_and_preserves_pending_outer_clicks() {
        let shared = Arc::new(Mutex::new(SharedState::default()));
        shared
            .lock()
            .unwrap()
            .pending_outer_clicks
            .push_back((42, PointerButton::Secondary));
        let snap = StageSnapshot::default();
        let _ = build_context(&shared, &snap);
        let _ = build_context(&shared, &snap);
        assert_eq!(shared.lock().unwrap().pending_outer_clicks.len(), 1);
    }

    #[test]
    fn ungrabbed_pointer_never_enters_stage_and_held_release_preserves_order() {
        let mut router = OuterRouter::default();
        let mut ctx = base_ctx();
        ctx.pointer_grabbed = false;
        assert!(router.sync_aim(&ctx).is_empty());
        assert!(!router.on_stage);
        assert!(!router.cursor_on_stage);

        // Now grab, enter stage, move off quad, press (held), leave aim while
        // hit_test flips true before sync_aim drains held_for_host: release
        // MUST stay queued after the press rather than jumping ahead via uinput.
        ctx.pointer_grabbed = true;
        ctx.host_hit_test = false;
        router.sync_aim(&ctx);
        router.on_relative_motion(300.0, 0.0, &ctx);
        assert!(router
            .on_button(PointerButton::Primary, true, &ctx)
            .is_empty());
        let mut mid_ctx = ctx.clone();
        mid_ctx.aim = None;
        mid_ctx.host_hit_test = true;
        // Release arrives when host_hit_test is already true, before sync_aim ran.
        assert!(router
            .on_button(PointerButton::Primary, false, &mid_ctx)
            .is_empty());
        let actions = router.sync_aim(&mid_ctx);
        assert!(matches!(actions[0], OuterAction::HostWarp { .. }));
        assert_eq!(
            &actions[1..],
            &[
                OuterAction::ReplayHostButton {
                    button: PointerButton::Primary,
                    pressed: true,
                },
                OuterAction::ReplayHostButton {
                    button: PointerButton::Primary,
                    pressed: false,
                },
            ]
        );
    }

    #[test]
    fn unbound_stage_output_blocks_entering_stage_and_synthetic_clicks() {
        let mut router = OuterRouter::default();
        let mut ctx = base_ctx();
        ctx.stage_output_bound = false;
        assert!(router.sync_aim(&ctx).is_empty());
        assert!(!router.on_stage);
        assert!(!router.cursor_on_stage);
        assert!(router
            .on_synthetic_click(PointerButton::Secondary, &ctx)
            .is_empty());

        // Crosshair click while looking must also not warp onto an unbound stage.
        ctx.host_holds_input = true;
        assert_eq!(
            router.on_button(PointerButton::Primary, true, &ctx),
            vec![OuterAction::ForwardUinput]
        );
        assert!(!router.cursor_on_stage);
    }

    #[test]
    fn stage_binding_tracker_retires_old_instance_and_rejects_mid_bind_gen_race() {
        let mut tracker = StageBindingTracker::default();
        assert!(tracker.needs_bind("desktop-windows-stage", 1));
        assert!(tracker.finish_bind(
            1,
            "desktop-windows-stage",
            10,
            1,
            Some("desktop-windows-stage")
        ));
        assert!(!tracker.needs_bind("desktop-windows-stage", 1));
        assert_eq!(tracker.active_instance(), Some(10));

        // Teardown retires instance 10 so the next bind must not reuse it.
        assert_eq!(
            tracker.reconcile_snapshot(None, 2),
            Some(("desktop-windows-stage".to_owned(), 10))
        );
        assert_eq!(tracker.active_instance(), None);
        assert_eq!(tracker.retired_instance(), Some(10));

        // Mid-bind generation race (M1): worker starts binding gen 3, but while
        // `ensure_output` waits, stage tears down and recreates as gen 5 with
        // new instance 20. `finish_bind` MUST discard rather than binding
        // instance 20 to stale gen 3 (which would wrongly retire instance 20!).
        assert!(tracker.needs_bind("desktop-windows-stage", 3));
        assert!(!tracker.finish_bind(
            3,
            "desktop-windows-stage",
            20,
            5,
            Some("desktop-windows-stage")
        ));
        assert_eq!(tracker.active_instance(), None);
        assert_eq!(tracker.retired_instance(), Some(10));

        // Next tick sees gen 5 and binds instance 20 cleanly.
        assert_eq!(
            tracker.reconcile_snapshot(Some("desktop-windows-stage"), 5),
            None
        );
        assert!(tracker.finish_bind(
            5,
            "desktop-windows-stage",
            20,
            5,
            Some("desktop-windows-stage")
        ));
        assert_eq!(tracker.active_instance(), Some(20));
        assert_eq!(tracker.retired_instance(), None);
    }
}
