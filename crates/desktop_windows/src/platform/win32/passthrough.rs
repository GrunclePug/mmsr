//! Passthrough on Windows. Low-level mouse and keyboard hooks see every input
//! event before any window does, on a thread of their own:
//!
//! - each real pointer move lines the aimed window up under the pointer;
//! - presses that land off the aimed window, while the host lets the pointer
//!   through, are held back and replayed with `SendInput` (by the helper
//!   thread, below) once the host takes the pointer again;
//! - presses that land on it before it is ready for them are held for it,
//!   and replayed once it is (see stacking, below);
//! - the host's reserved buttons are kept from the window and reported;
//! - while the host holds the input (the user looks around in it), presses
//!   that land on the aimed window are held for it, and, whenever another
//!   window has the keyboard, pointer moves are kept (motion still reaches
//!   the host as raw input) and keys are kept and reported;
//! - the release keys are kept from the guest window that has the keyboard.
//!
//! While the host or one of its guests has the foreground, the host is kept
//! in front of every other window, and the window it last aimed at right
//! below it, asked for again on a timer whatever the windows' state, so no
//! other window can come between them for long, if at all. That window is
//! in the topmost band, where no window outside the band can come between,
//! unless it has the foreground or is about to be activated by a press:
//! activation raises a window to the top of its band, which, in the topmost
//! band, is above the host, so a press waits for the window to leave the
//! band first. Once neither the host nor a guest has the foreground, both go
//! back behind the window that has it.
//!
//! Nothing a hook does may wait on another application: a hook that keeps
//! the system waiting is removed, silently. So the hooks never send a window
//! a message (no `WindowFromPoint`, which asks windows to hit test), nor ask
//! DWM anything (a window's frame bounds are measured by the caller's
//! thread); windows are moved by the window mover's thread, and the work
//! that may wait (taking the foreground, keeping the stack, replaying held
//! input) runs on a helper thread, never the hooks' own, whose message loop
//! the hooks are called from. Input sent from the hooks' thread would wait
//! on the hooks themselves: Windows runs it through them. Should the hooks be removed anyway, the helper notices the pointer
//! moving where the mouse hook never saw it go, and has them installed
//! again.
//!
//! The application keeps its window where passthrough moved it while it is
//! shown; it goes back where it was once it is no longer a guest, or
//! passthrough stops.
//!
//! Positions are physical pixels throughout, the unit the hooks report and
//! the frame bounds use.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{mpsc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use raw_window_handle::RawWindowHandle;
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{ClientToScreen, PtInRect};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::SystemInformation::GetTickCount;
use windows::Win32::System::Threading::{
    AttachThreadInput, GetCurrentThread, GetCurrentThreadId, SetThreadPriority,
    THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_TIME_CRITICAL,
};
use windows::Win32::UI::HiDpi::{
    SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, SendInput, INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN,
    MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
    MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEEVENTF_XDOWN, MOUSEEVENTF_XUP, MOUSEINPUT,
    MOUSE_EVENT_FLAGS, VIRTUAL_KEY, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON, VK_XBUTTON1, VK_XBUTTON2,
};
use windows::Win32::UI::Input::{
    GetRegisteredRawInputDevices, RegisterRawInputDevices, RAWINPUTDEVICE, RIDEV_INPUTSINK,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, GetAncestor, GetClassNameW, GetCursorPos, GetForegroundWindow,
    GetGUIThreadInfo, GetMessageW, GetShellWindow, GetSystemMetrics, GetWindowLongPtrW,
    GetWindowRect, GetWindowThreadProcessId, IsIconic, IsWindow, KillTimer, PeekMessageW,
    PostMessageW, PostThreadMessageW, SetForegroundWindow, SetTimer, SetWindowsHookExW,
    UnhookWindowsHookEx, GA_ROOT, GUITHREADINFO, GWL_EXSTYLE, HC_ACTION, HHOOK, KBDLLHOOKSTRUCT,
    LLKHF_EXTENDED, LLKHF_UP, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE, SM_CXVIRTUALSCREEN,
    SM_CYVIRTUALSCREEN, SM_SWAPBUTTON, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, WH_KEYBOARD_LL,
    WH_MOUSE_LL, WM_APP, WM_CANCELMODE, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MBUTTONDOWN, WM_MBUTTONUP,
    WM_MOUSEHWHEEL, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_QUIT, WM_RBUTTONDOWN, WM_RBUTTONUP, WM_TIMER,
    WM_XBUTTONDOWN, WM_XBUTTONUP, WS_EX_TRANSPARENT, XBUTTON1, XBUTTON2,
};

use super::window_mover::{is_topmost, notched, Band, HostShape, SentBack, Stack, WindowMover};
use super::{frame_bounds, hwnd, RawWindowId};
use crate::passthrough::{Foreground, FrameProjection, PassthroughAim, PassthroughEvent, ScanCode};
use crate::{Error, PointerButton, WindowId};

/// Marks the input this sends (`dwExtraInfo`), so the hook lets it through.
const SENT_BY_PASSTHROUGH: usize = 0x6465_736b;
/// How often held input is seen to while any is waiting.
const SERVICE_INTERVAL: Duration = Duration::from_millis(4);
/// How long held input waits for where it goes to be ready (the host to
/// take the pointer, or the window to be under it) before it is dropped.
const PATIENCE: Duration = Duration::from_millis(500);
/// How often the stack in front is asked for again, and the foreground
/// looked at, to keep other windows from between the host and its window,
/// and to send both back once the user goes to another window.
const STACK_INTERVAL: Duration = Duration::from_millis(10);
/// Asks the helper thread to send what held input can go.
const WM_SERVICE: u32 = WM_APP + 1;
/// Asks the helper thread to give the host the foreground.
const WM_TAKE_FOREGROUND: u32 = WM_APP + 2;
/// Asks the helper thread to let raw mouse input reach the host while it is
/// in the background (`wparam` 1), or no longer (0).
const WM_SINK_RAW_MOUSE: u32 = WM_APP + 3;
/// Asks the hook thread to install its hooks again.
const WM_REINSTALL_HOOKS: u32 = WM_APP + 4;
/// How long the pointer may sit where the mouse hook never saw it go before
/// the hooks count as removed.
const HOOK_SILENCE: Duration = Duration::from_millis(500);
/// A hook call taking longer is logged. Windows removes a low-level hook
/// that takes longer than `LowLevelHooksTimeout` (300 ms to 1 s) once.
const SLOW_HOOK: Duration = Duration::from_millis(50);
const HID_USAGE_PAGE_GENERIC: u16 = 0x01;
const HID_USAGE_GENERIC_MOUSE: u16 = 0x02;

static SHARED: Mutex<Option<Shared>> = Mutex::new(None);

thread_local! {
    /// The helper thread's service timer, 0 while none runs.
    static SERVICE_TIMER: Cell<usize> = const { Cell::new(0) };
    /// The host's raw mouse registration as it was before passthrough let
    /// it reach the host in the background; set while it does.
    static SUNK_RAW_MOUSE: Cell<Option<RAWINPUTDEVICE>> = const { Cell::new(None) };
}

fn shared() -> MutexGuard<'static, Option<Shared>> {
    // Holders replace whole fields, which a panic cannot leave half-done.
    SHARED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Where held input goes once it can.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Destination {
    /// The host, once it takes the pointer again.
    Host,
    /// The aimed window, once the host lets the pointer through and nothing
    /// lies between them under the pointer.
    Window,
}

/// What became of a press the hook kept; its release goes the same way.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum KeptPress {
    HeldFor(Destination),
    /// A reserved button, reported to the host.
    Reported,
    /// Held, then dropped when where it went was not ready in time: no
    /// window got the press, so none may get the release alone.
    Dropped,
}

/// What became of a key press the hook kept; its release is kept too.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum KeptKey {
    Released,
    Reported,
}

struct Shared {
    host: RawWindowId,
    hook_thread: u32,
    helper_thread: u32,
    mover: WindowMover,
    guests: HashSet<RawWindowId>,
    aim: Option<Aim>,
    reserved_buttons: Vec<PointerButton>,
    host_holds_input: bool,
    /// The shape last asked of the host.
    host_shape: HostShape,
    /// The guest last aimed at, kept right below the host.
    stacked_window: Option<RawWindowId>,
    /// The stack last asked for, `None` once its windows were sent back.
    requested_stack: Option<Stack>,
    /// A press went to a guest that did not have the foreground, which
    /// activates it, unless the window does not take activation.
    activation: Option<Activation>,
    /// Buttons whose press reached the aimed window, until released.
    pressed_in_window: HashSet<PointerButton>,
    /// Buttons whose press reached the host itself, until released.
    pressed_on_host: HashSet<PointerButton>,
    kept_presses: HashMap<PointerButton, KeptPress>,
    /// Held input, in order.
    held: VecDeque<Held>,
    held_since: Option<Instant>,
    /// Where each moved window was before passthrough first moved it.
    original_origins: HashMap<RawWindowId, POINT>,
    release_keys: Vec<ScanCode>,
    kept_keys: HashMap<ScanCode, KeptKey>,
    events: Vec<PassthroughEvent>,
    pointer_seen: PointerSeen,
    /// Log lines from the hooks' thread, logged by the helper thread: a log
    /// write may wait (on a console, a file), and a hook must not.
    notes: Vec<(log::Level, String)>,
}

/// The mouse hook's last event, and where it left the pointer.
#[derive(Clone, Copy, Debug)]
struct PointerSeen {
    at: Instant,
    point: POINT,
}

#[derive(Clone, Copy, Debug)]
struct Activation {
    window: RawWindowId,
    since: Instant,
}

#[derive(Clone)]
struct Aim {
    window: RawWindowId,
    projection: FrameProjection,
    /// Measured by the caller's thread, so the hooks never ask DWM.
    frame: Option<FrameGeometry>,
}

/// How a window's frame (what its capture shows) sits in its window
/// rectangle, which is larger by its invisible resize borders.
#[derive(Clone, Copy, PartialEq, Debug)]
struct FrameGeometry {
    width: i32,
    height: i32,
    /// The window rectangle's top left corner, from the frame's.
    window_offset: POINT,
}

impl FrameGeometry {
    fn of(bounds: RECT, window: RECT) -> Self {
        Self {
            width: bounds.right - bounds.left,
            height: bounds.bottom - bounds.top,
            window_offset: POINT {
                x: window.left - bounds.left,
                y: window.top - bounds.top,
            },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Held {
    input: HeldInput,
    to: Destination,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum HeldInput {
    Button {
        button: PointerButton,
        pressed: bool,
    },
    Wheel {
        delta: i32,
        horizontal: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum PointerInput {
    Moved,
    Button {
        button: PointerButton,
        pressed: bool,
    },
    Wheel {
        delta: i32,
        horizontal: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Verdict {
    Pass,
    /// Kept from every window; the hook has dealt with it.
    Keep,
}

/// What lies under the pointer, for an input.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Landing {
    /// The aimed window's frame, the window ready for the input.
    Window,
    /// The aimed window's frame, the window not ready for the input yet:
    /// not yet right below the host, or, for a press that would activate
    /// it, still in the topmost band.
    WindowNotReady,
    Elsewhere,
}

pub(crate) struct PassthroughSession {
    hook_thread: u32,
    helper_thread: u32,
    hooks: Option<JoinHandle<()>>,
    helper: Option<JoinHandle<()>>,
}

impl PassthroughSession {
    pub(crate) fn start(host: RawWindowHandle) -> Result<Self, Error> {
        let RawWindowHandle::Win32(host) = host else {
            return Err(Error::Platform(
                "passthrough needs a Win32 host window".to_owned(),
            ));
        };
        let mover = WindowMover::start().map_err(|error| {
            Error::Platform(format!("cannot start the window mover thread: {error}"))
        })?;
        {
            let mut shared = shared();
            if shared.is_some() {
                return Err(Error::Platform(
                    "passthrough is already running for another window".to_owned(),
                ));
            }
            *shared = Some(Shared::new(host.hwnd.get(), mover));
        }
        let started = spawn_thread("desktop_windows passthrough hooks", run_hooks).and_then(
            |(hook_thread, hooks)| match spawn_thread("desktop_windows passthrough", run_helper) {
                Ok((helper_thread, helper)) => Ok(Self {
                    hook_thread,
                    helper_thread,
                    hooks: Some(hooks),
                    helper: Some(helper),
                }),
                Err(error) => {
                    stop_thread(hook_thread, hooks);
                    Err(error)
                }
            },
        );
        match started {
            Ok(session) => Ok(session),
            Err(error) => {
                *shared() = None;
                Err(error)
            }
        }
    }

    pub(crate) fn set_guest_windows(&self, guests: HashSet<RawWindowId>) {
        let mut shared = shared();
        let Some(state) = shared.as_mut() else {
            return;
        };
        if state
            .aim
            .as_ref()
            .is_some_and(|aim| !guests.contains(&aim.window))
        {
            state.aim = None;
        }
        if state
            .stacked_window
            .is_some_and(|window| !guests.contains(&window))
        {
            state.stacked_window = None;
        }
        let mover = &state.mover;
        state.original_origins.retain(|window, origin| {
            let shown = guests.contains(window);
            if !shown {
                mover.move_to(*window, *origin);
            }
            shown
        });
        state.guests = guests;
        state.keep_host_shape();
        state.keep_stack(false);
    }

    pub(crate) fn set_reserved_buttons(&self, buttons: Vec<PointerButton>) {
        if let Some(state) = shared().as_mut() {
            state.reserved_buttons = buttons;
        }
    }

    pub(crate) fn set_host_holds_input(&self, holds: bool) {
        let changed = shared().as_mut().is_some_and(|state| {
            let changed = state.host_holds_input != holds;
            state.host_holds_input = holds;
            changed
        });
        if changed {
            let _ = unsafe {
                PostThreadMessageW(
                    self.helper_thread,
                    WM_SINK_RAW_MOUSE,
                    WPARAM(usize::from(holds)),
                    LPARAM(0),
                )
            };
        }
    }

    pub(crate) fn aim(&self, aim: Option<PassthroughAim>) {
        // DWM may take a while to answer: asked before taking the lock the
        // hooks wait on.
        let aim = aim.map(|aim| Aim {
            window: aim.window.0,
            projection: aim.projection,
            frame: in_physical_pixels(|| frame_geometry(aim.window.0)),
        });
        let mut shared = shared();
        let Some(state) = shared.as_mut() else {
            return;
        };
        state.keep_host_shape();
        let previous = std::mem::replace(&mut state.aim, aim);
        let Some(aim) = state.aim.clone() else {
            return;
        };
        let newly_aimed = previous
            .as_ref()
            .is_none_or(|previous| previous.window != aim.window);
        if newly_aimed {
            state.stacked_window = Some(aim.window);
            state.keep_stack(false);
        }
        let moved = previous.as_ref().is_none_or(|previous| {
            previous.projection != aim.projection || previous.frame != aim.frame
        });
        if moved || newly_aimed {
            if let Some(pointer) = in_physical_pixels(cursor_position) {
                in_physical_pixels(|| state.line_up(&aim, pointer));
            }
        }
    }

    pub(crate) fn pointer_on_host(&self) -> Option<[f64; 2]> {
        let host = shared().as_ref()?.host;
        in_physical_pixels(|| host_point(host, cursor_position()?))
    }

    pub(crate) fn window_holds_pointer(&self) -> bool {
        let mut shared = shared();
        let Some(state) = shared.as_mut() else {
            return false;
        };
        // A release the hook missed (it was skipped while the system was
        // busy) would keep the window aimed at for good.
        state
            .pressed_in_window
            .retain(|button| button_is_down(*button));
        !state.pressed_in_window.is_empty()
            || state
                .kept_presses
                .values()
                .any(|kept| *kept == KeptPress::HeldFor(Destination::Window))
    }

    pub(crate) fn holding_back(&self) -> bool {
        shared().as_ref().is_some_and(|state| {
            state.held.iter().any(|held| held.to == Destination::Host)
                || state
                    .kept_presses
                    .values()
                    .any(|kept| *kept == KeptPress::HeldFor(Destination::Host))
        })
    }

    pub(crate) fn in_front(&self) -> bool {
        shared()
            .as_ref()
            .is_some_and(|state| state.mover.stacked().is_some())
    }

    pub(crate) fn foreground(&self) -> Foreground {
        let Some(host) = shared().as_ref().map(|state| state.host) else {
            return Foreground::None;
        };
        match foreground_window() {
            None => Foreground::None,
            Some(window) if window == host => Foreground::Host,
            Some(window) => Foreground::Window(WindowId(window)),
        }
    }

    pub(crate) fn set_release_keys(&self, keys: Vec<ScanCode>) {
        if let Some(state) = shared().as_mut() {
            state.release_keys = keys;
        }
    }

    pub(crate) fn take_events(&self) -> Vec<PassthroughEvent> {
        shared()
            .as_mut()
            .map(|state| std::mem::take(&mut state.events))
            .unwrap_or_default()
    }

    pub(crate) fn take_foreground(&self) {
        // On the helper thread: it has a message queue, which attaching to
        // the foreground thread's input needs, and it may wait on that
        // thread.
        let _ = unsafe {
            PostThreadMessageW(self.helper_thread, WM_TAKE_FOREGROUND, WPARAM(0), LPARAM(0))
        };
    }

    pub(crate) fn click(&self, button: PointerButton) {
        if let Some(state) = shared().as_mut() {
            for pressed in [true, false] {
                state.hold(HeldInput::Button { button, pressed }, Destination::Window);
            }
        }
        let _ = unsafe { PostThreadMessageW(self.helper_thread, WM_SERVICE, WPARAM(0), LPARAM(0)) };
    }

    pub(crate) fn wants_host_click_through(&self) -> bool {
        true
    }

    pub(crate) fn notify_host_pointer(
        &self,
        _physical_pos: Option<[f64; 2]>,
        _physical_size: [u32; 2],
        _scale_factor: f64,
    ) {
    }

    pub(crate) fn forward_host_button(&self, _button: PointerButton, _pressed: bool) -> bool {
        false
    }

    pub(crate) fn forward_host_wheel(&self, _dx: f64, _dy: f64, _discrete: bool) -> bool {
        false
    }

    pub(crate) fn forward_host_key(&self, _key: ScanCode, _pressed: bool) -> bool {
        false
    }

    pub(crate) fn set_host_hit_test(&self, _hit_test: bool) {}

    pub(crate) fn release_host_input(&self) {}

    pub(crate) fn take_outer_input_notice(&self) -> Option<String> {
        None
    }
}

impl Drop for PassthroughSession {
    fn drop(&mut self) {
        if let Some(helper) = self.helper.take() {
            stop_thread(self.helper_thread, helper);
        }
        if let Some(hooks) = self.hooks.take() {
            stop_thread(self.hook_thread, hooks);
        }
        let state = shared().take();
        if let Some(mut state) = state {
            state.send_back(foreground_window());
            for (level, message) in std::mem::take(&mut state.notes) {
                log::log!(level, "{message}");
            }
            for (window, origin) in state.original_origins {
                state.mover.move_to(window, origin);
            }
            if state.host_shape != HostShape::Rectangle {
                state.mover.shape_host(state.host, HostShape::Rectangle);
            }
        }
    }
}

impl Shared {
    fn new(host: RawWindowId, mover: WindowMover) -> Self {
        Self {
            host,
            hook_thread: 0,
            helper_thread: 0,
            mover,
            guests: HashSet::new(),
            aim: None,
            reserved_buttons: Vec::new(),
            host_holds_input: false,
            host_shape: HostShape::Rectangle,
            stacked_window: None,
            requested_stack: None,
            activation: None,
            pressed_in_window: HashSet::new(),
            pressed_on_host: HashSet::new(),
            kept_presses: HashMap::new(),
            held: VecDeque::new(),
            held_since: None,
            original_origins: HashMap::new(),
            release_keys: Vec::new(),
            kept_keys: HashMap::new(),
            events: Vec::new(),
            pointer_seen: PointerSeen {
                at: Instant::now(),
                point: cursor_position().unwrap_or_default(),
            },
            notes: Vec::new(),
        }
    }

    /// Logs `message` from the helper thread, whichever thread notes it.
    fn note(&mut self, level: log::Level, message: impl FnOnce() -> String) {
        if log::log_enabled!(level) {
            self.notes.push((level, message()));
        }
    }

    fn host_lets_pointer_through(&self) -> bool {
        let style = unsafe { GetWindowLongPtrW(hwnd(self.host), GWL_EXSTYLE) } as u32;
        style & WS_EX_TRANSPARENT.0 != 0
    }

    /// Whether the host's thread holds the mouse capture: then every pointer
    /// event goes to it, wherever the pointer is, through it or not. winit
    /// takes it on every press the host gets (the press that starts a look
    /// around), until the release.
    fn host_holds_capture(&self) -> bool {
        self.host_capture().is_some()
    }

    /// The window of the host's thread that holds the mouse capture.
    fn host_capture(&self) -> Option<HWND> {
        let thread = unsafe { GetWindowThreadProcessId(hwnd(self.host), None) };
        let mut gui = GUITHREADINFO {
            cbSize: size_of::<GUITHREADINFO>() as u32,
            ..GUITHREADINFO::default()
        };
        unsafe { GetGUIThreadInfo(thread, &mut gui) }.ok()?;
        (!gui.hwndCapture.is_invalid()).then_some(gui.hwndCapture)
    }

    /// Has the host give up the mouse capture, for a press meant for the
    /// window. The host's default handling of `WM_CANCELMODE` releases it
    /// (winit then forgets it held it); the releases of the presses the host
    /// got are reported to it instead (see `release`).
    fn release_host_capture(&self) {
        if let Some(capture) = self.host_capture() {
            let _ = unsafe { PostMessageW(Some(capture), WM_CANCELMODE, WPARAM(0), LPARAM(0)) };
        }
    }

    fn another_window_has_keyboard(&self) -> bool {
        foreground_window().is_some_and(|window| window != self.host)
    }

    /// Notched while the host shows guests, its rectangle otherwise; kept to
    /// the host's size.
    fn keep_host_shape(&mut self) {
        let mut rect = RECT::default();
        let shape = if self.guests.is_empty() {
            HostShape::Rectangle
        } else if unsafe { GetWindowRect(hwnd(self.host), &mut rect) }.is_ok() {
            notched(rect)
        } else {
            return;
        };
        if shape != self.host_shape {
            self.host_shape = shape;
            self.mover.shape_host(self.host, shape);
        }
    }

    /// Keeps the host in front of every other window, and the guest it last
    /// aimed at right below it, while the host or a guest has the
    /// foreground; sends both back behind the window that has it otherwise.
    /// `again` asks for the stack even when it is the one asked for last:
    /// other windows may have come between since.
    fn keep_stack(&mut self, again: bool) {
        let foreground = foreground_window();
        if let Some(activation) = self.activation {
            if foreground == Some(activation.window) {
                self.note(log::Level::Debug, || {
                    format!(
                        "window {:x} became active {} ms after the press",
                        activation.window,
                        activation.since.elapsed().as_millis()
                    )
                });
                self.activation = None;
            } else if activation.since.elapsed() > PATIENCE {
                self.note(log::Level::Debug, || {
                    format!(
                        "window {:x} did not become active after a press (the foreground is \
                         {foreground:?})",
                        activation.window,
                    )
                });
                self.activation = None;
            }
        }
        let in_front =
            foreground.is_some_and(|window| window == self.host || self.guests.contains(&window));
        if !in_front {
            self.send_back(foreground);
            return;
        }
        let band = match self.stacked_window {
            Some(window)
                if foreground == Some(window)
                    || self
                        .activation
                        .is_some_and(|activation| activation.window == window) =>
            {
                Band::TopOfOthers
            }
            _ => Band::Topmost,
        };
        let stack = Stack {
            host: self.host,
            window: self.stacked_window,
            band,
        };
        if self.requested_stack != Some(stack) {
            self.note(log::Level::Debug, || format!("keeping in front: {stack:?}"));
        } else if !again {
            return;
        }
        self.requested_stack = Some(stack);
        self.mover.keep_in_front(stack);
    }

    /// Whether the pointer moved where the mouse hook never saw it go, and
    /// has stayed there: Windows removed the hooks. The pointer counts as
    /// seen from here on, so this is told once.
    fn hooks_went_quiet(&mut self) -> bool {
        let Some(pointer) = cursor_position() else {
            return false;
        };
        if pointer == self.pointer_seen.point || self.pointer_seen.at.elapsed() < HOOK_SILENCE {
            return false;
        }
        log::debug!(
            "the pointer is at ({}, {}); the mouse hook last saw it at ({}, {}), {} ms ago",
            pointer.x,
            pointer.y,
            self.pointer_seen.point.x,
            self.pointer_seen.point.y,
            self.pointer_seen.at.elapsed().as_millis()
        );
        self.pointer_seen = PointerSeen {
            at: Instant::now(),
            point: pointer,
        };
        true
    }

    /// Sends the stacked windows back behind `foreground`, where the user
    /// went, if they are in front.
    fn send_back(&mut self, foreground: Option<RawWindowId>) {
        let Some(stack) = self.requested_stack.take() else {
            return;
        };
        let windows: Vec<RawWindowId> = std::iter::once(stack.host).chain(stack.window).collect();
        // Behind a topmost window they would stay in the topmost band, and
        // behind the desktop no one would see them.
        let behind = foreground.filter(|window| {
            !windows.contains(window) && !is_topmost(hwnd(*window)) && !is_desktop(*window)
        });
        let sent_back = SentBack { windows, behind };
        self.note(log::Level::Debug, || format!("sending back: {sent_back:?}"));
        self.mover.send_back(sent_back);
    }

    /// A press is going to the aimed window: unless it has the foreground,
    /// the press activates it, and it stays out of the topmost band until
    /// it is active.
    fn expect_activation(&mut self) {
        let Some(window) = self.aim.as_ref().map(|aim| aim.window) else {
            return;
        };
        if foreground_window() != Some(window) {
            self.activation = Some(Activation {
                window,
                since: Instant::now(),
            });
        }
    }

    /// Where `pointer` is on the aimed window's frame, if it is on it.
    fn frame_point_under(&self, aim: &Aim, pointer: POINT) -> Option<[f64; 2]> {
        let window = hwnd(aim.window);
        if !unsafe { IsWindow(Some(window)) }.as_bool() || unsafe { IsIconic(window) }.as_bool() {
            return None;
        }
        let point = aim
            .projection
            .frame_point_at(host_point(self.host, pointer)?)?;
        point
            .iter()
            .all(|coordinate| (0.0..1.0).contains(coordinate))
            .then_some(point)
    }

    /// Where `pointer` lands for an input: a press if `activates`.
    fn landing(&self, pointer: POINT, activates: bool) -> Landing {
        let Some(aim) = &self.aim else {
            return Landing::Elsewhere;
        };
        if self.frame_point_under(aim, pointer).is_none() {
            return Landing::Elsewhere;
        }
        let ready = !self.host_holds_capture()
            && self.mover.stacked().is_some_and(|stack| {
                stack.window == Some(aim.window)
                    && (!activates
                        || stack.band == Band::TopOfOthers
                        || foreground_window() == Some(aim.window))
            });
        if ready {
            Landing::Window
        } else {
            Landing::WindowNotReady
        }
    }

    /// Moves the aimed window so the frame point drawn under `pointer` is
    /// the window's point under it.
    fn line_up(&mut self, aim: &Aim, pointer: POINT) {
        let (Some(frame), Some(frame_point)) = (
            aim.frame,
            host_point(self.host, pointer).and_then(|host| aim.projection.frame_point_at(host)),
        ) else {
            return;
        };
        let mut rect = RECT::default();
        if unsafe { GetWindowRect(hwnd(aim.window), &mut rect) }.is_err() {
            return;
        }
        let origin = aligned_origin(frame_point, pointer, frame);
        let current = POINT {
            x: rect.left,
            y: rect.top,
        };
        if origin == current {
            return;
        }
        self.original_origins.entry(aim.window).or_insert(current);
        self.mover.move_to(aim.window, origin);
    }

    fn hold(&mut self, input: HeldInput, to: Destination) {
        if self.held.is_empty() {
            self.held_since = Some(Instant::now());
        }
        self.held.push_back(Held { input, to });
    }

    fn pointer_input(&mut self, input: PointerInput, pointer: POINT) -> Verdict {
        match input {
            PointerInput::Moved => {
                if self.host_holds_input && self.another_window_has_keyboard() {
                    // The pointer stays where the host holds it; the host
                    // reads the motion as raw input.
                    return Verdict::Keep;
                }
                if let Some(aim) = self.aim.clone() {
                    self.line_up(&aim, pointer);
                }
                Verdict::Pass
            }
            PointerInput::Button {
                button,
                pressed: true,
            } => self.press(button, pointer),
            PointerInput::Button {
                button,
                pressed: false,
            } => self.release(button),
            PointerInput::Wheel { delta, horizontal } => {
                let wheel = HeldInput::Wheel { delta, horizontal };
                let through = self.host_lets_pointer_through();
                if self.held.is_empty() && !through {
                    return Verdict::Pass;
                }
                let to = match self.landing(pointer, false) {
                    Landing::Window if self.held.is_empty() && through => return Verdict::Pass,
                    Landing::Window | Landing::WindowNotReady if through => Destination::Window,
                    _ => Destination::Host,
                };
                self.hold(wheel, to);
                Verdict::Keep
            }
        }
    }

    fn press(&mut self, button: PointerButton, pointer: POINT) -> Verdict {
        // Measured before the decision changes it, and only when logged.
        let landing = log::log_enabled!(log::Level::Debug).then(|| self.landing(pointer, true));
        let through = self.host_lets_pointer_through();
        let verdict = self.decide_press(button, pointer);
        // A release the hook missed would keep a button here for good.
        self.pressed_on_host
            .retain(|button| button_is_down(*button));
        if verdict == Verdict::Pass && !through && self.press_lands_on_host(pointer) {
            self.pressed_on_host.insert(button);
        }
        let kept = self.kept_presses.get(&button).copied();
        let holds_input = self.host_holds_input;
        self.note(log::Level::Debug, || {
            format!(
                "press of {button:?} at ({}, {}) on {landing:?}, host lets the pointer through: \
                 {through}, host holds input: {holds_input}: {verdict:?}, kept as {kept:?}",
                pointer.x, pointer.y,
            )
        });
        verdict
    }

    fn decide_press(&mut self, button: PointerButton, pointer: POINT) -> Verdict {
        let through = self.host_lets_pointer_through();
        let landing = self.landing(pointer, true);
        let on_window = landing != Landing::Elsewhere;
        let reserved = self.reserved_buttons.contains(&button);
        if reserved && on_window && (through || self.host_holds_input) {
            self.kept_presses.insert(button, KeptPress::Reported);
            self.events.push(PassthroughEvent::HostButton {
                button,
                pressed: true,
            });
            return Verdict::Keep;
        }
        let to = if through {
            if landing == Landing::Window && self.held.is_empty() && !reserved {
                self.press_reached_window(button);
                return Verdict::Pass;
            }
            // Out of its place in front, the window may lie under another
            // one: the press is the host's then.
            if on_window && !reserved && self.requested_stack.is_some() {
                Destination::Window
            } else {
                Destination::Host
            }
        } else if self.host_holds_input && on_window && !reserved {
            // A click while the host holds the input goes to the window the
            // host points at; it lets the pointer through to send it.
            Destination::Window
        } else if self.held.is_empty() {
            return Verdict::Pass;
        } else {
            // Behind earlier held input, in order.
            Destination::Host
        };
        self.kept_presses.insert(button, KeptPress::HeldFor(to));
        self.hold(
            HeldInput::Button {
                button,
                pressed: true,
            },
            to,
        );
        if to == Destination::Window {
            self.expect_activation();
            self.keep_stack(false);
            self.release_host_capture();
        }
        Verdict::Keep
    }

    /// Whether a press passed at `pointer`, the host not letting it through,
    /// reaches the host: it is in front of every other window, and the
    /// pointer is over it.
    fn press_lands_on_host(&self, pointer: POINT) -> bool {
        let mut rect = RECT::default();
        self.requested_stack.is_some()
            && unsafe { GetWindowRect(hwnd(self.host), &mut rect) }.is_ok()
            && unsafe { PtInRect(&rect, pointer) }.as_bool()
    }

    fn press_reached_window(&mut self, button: PointerButton) {
        self.expect_activation();
        self.pressed_in_window.insert(button);
        if let Some(aim) = &self.aim {
            self.events
                .push(PassthroughEvent::WindowPressed(WindowId(aim.window)));
        }
    }

    fn release(&mut self, button: PointerButton) -> Verdict {
        let released = HeldInput::Button {
            button,
            pressed: false,
        };
        match self.kept_presses.remove(&button) {
            Some(KeptPress::Dropped) => Verdict::Keep,
            Some(KeptPress::Reported) => {
                self.events.push(PassthroughEvent::HostButton {
                    button,
                    pressed: false,
                });
                Verdict::Keep
            }
            Some(KeptPress::HeldFor(to)) => {
                let press_waits = self.held.iter().any(|held| {
                    held.input
                        == HeldInput::Button {
                            button,
                            pressed: true,
                        }
                });
                let ready = match to {
                    Destination::Host => !self.host_lets_pointer_through(),
                    // The window took the press, and with it the pointer
                    // until this release, wherever the pointer is.
                    Destination::Window => true,
                };
                if self.held.is_empty() && !press_waits && ready {
                    if to == Destination::Window {
                        self.pressed_in_window.remove(&button);
                    }
                    return Verdict::Pass;
                }
                self.hold(released, to);
                Verdict::Keep
            }
            None => {
                // The release of a press the host got itself is the host's.
                // It reaches the host by itself while the host holds the
                // capture (it took it with the press) or takes the pointer;
                // otherwise (the host gave up the capture for a press meant
                // for the window, and lets the pointer through) it is
                // reported. Passed on, the host would never see the button
                // come up.
                if self.pressed_on_host.remove(&button)
                    && self.host_lets_pointer_through()
                    && !self.host_holds_capture()
                {
                    self.events.push(PassthroughEvent::HostButton {
                        button,
                        pressed: false,
                    });
                    return Verdict::Keep;
                }
                self.pressed_in_window.remove(&button);
                Verdict::Pass
            }
        }
    }

    fn key_input(&mut self, key: ScanCode, released: bool) -> Verdict {
        if let Some(kept) = self.kept_keys.get(&key).copied() {
            if released {
                self.kept_keys.remove(&key);
                if kept == KeptKey::Reported {
                    self.events.push(PassthroughEvent::Key {
                        key,
                        pressed: false,
                    });
                }
            }
            // Auto-repeat of a press already kept, or its release.
            return Verdict::Keep;
        }
        if released {
            return Verdict::Pass;
        }
        if self.host_holds_input && self.another_window_has_keyboard() {
            self.kept_keys.insert(key, KeptKey::Reported);
            self.events
                .push(PassthroughEvent::Key { key, pressed: true });
            return Verdict::Keep;
        }
        let guest_has_keyboard =
            foreground_window().is_some_and(|window| self.guests.contains(&window));
        if self.release_keys.contains(&key) && guest_has_keyboard {
            self.kept_keys.insert(key, KeptKey::Released);
            self.events.push(PassthroughEvent::ReleaseKeyPressed);
            return Verdict::Keep;
        }
        Verdict::Pass
    }

    /// Whether `held` can go now.
    fn ready_for(&self, held: Held, pointer: Option<POINT>) -> bool {
        let through = self.host_lets_pointer_through();
        let activates = matches!(held.input, HeldInput::Button { pressed: true, .. });
        match held.to {
            Destination::Host => !through,
            Destination::Window => {
                through
                    && pointer
                        .is_some_and(|pointer| self.landing(pointer, activates) == Landing::Window)
            }
        }
    }

    /// Sends what held input can go, in order; returns the input to send,
    /// and whether any is still waiting.
    ///
    /// In order across destinations too, though the window may be ready
    /// while the host is not: a button's release must follow its press, and
    /// presses of different buttons make chords and drags whose order the
    /// receiver reads.
    fn service(&mut self) -> (Vec<INPUT>, bool) {
        let mut inputs = Vec::new();
        let pointer = cursor_position();
        let mut moved_for_host = false;
        let mut advanced = false;
        while let Some(&held) = self.held.front() {
            if !self.ready_for(held, pointer) {
                if held.to == Destination::Window {
                    self.release_host_capture();
                }
                break;
            }
            self.held.pop_front();
            advanced = true;
            if held.to == Destination::Host && !moved_for_host {
                // A move first: the host learns where the pointer is (it saw
                // it leave) before the presses arrive.
                inputs.extend(pointer.and_then(absolute_move));
                moved_for_host = true;
            }
            if let (
                Destination::Window,
                HeldInput::Button {
                    button,
                    pressed: true,
                },
            ) = (held.to, held.input)
            {
                log::debug!(
                    "sending a held press of {button:?} to the window, {} ms after holding began",
                    self.held_since
                        .map_or(0, |since| since.elapsed().as_millis())
                );
                self.press_reached_window(button);
            }
            inputs.push(mouse_input(held.input));
        }
        if self.held.is_empty() {
            self.held_since = None;
        } else if advanced {
            // Patience runs for what waits now, not what went.
            self.held_since = Some(Instant::now());
        } else if self
            .held_since
            .is_some_and(|since| since.elapsed() > PATIENCE)
        {
            log::warn!(
                "dropped held pointer events, where they go was not ready in time \
                 (host lets the pointer through: {}, stacked: {:?}): {:?}",
                self.host_lets_pointer_through(),
                self.mover.stacked(),
                self.held
            );
            self.held_since = None;
            let mut dropped_presses = HashSet::new();
            for held in std::mem::take(&mut self.held) {
                let HeldInput::Button { button, pressed } = held.input else {
                    continue;
                };
                if pressed {
                    dropped_presses.insert(button);
                    // Still held: its release is kept when it comes.
                    if let Some(kept) = self.kept_presses.get_mut(&button) {
                        *kept = KeptPress::Dropped;
                    }
                } else if dropped_presses.contains(&button) {
                    // Neither press nor release goes: kept as `Dropped`.
                } else if held.to == Destination::Window {
                    // Its press went out, and the window that got it holds
                    // the pointer until the release, wherever the pointer
                    // is: the release reaches it.
                    inputs.push(mouse_input(held.input));
                    self.pressed_in_window.remove(&button);
                } else {
                    // The host got the press; sent while it lets the pointer
                    // through, the release would land behind it.
                    self.events.push(PassthroughEvent::HostButton {
                        button,
                        pressed: false,
                    });
                }
            }
        }
        (inputs, !self.held.is_empty())
    }
}

/// The desktop's own windows lie below every other window.
fn is_desktop(window: RawWindowId) -> bool {
    let window = hwnd(window);
    if unsafe { GetShellWindow() } == window {
        return true;
    }
    // With a wallpaper slideshow, the desktop draws in these.
    let mut class = [0u16; 8];
    let length = unsafe { GetClassNameW(window, &mut class) } as usize;
    String::from_utf16_lossy(&class[..length]) == "WorkerW"
}

/// Where the window goes so that the frame pixel at `frame_point` is the
/// screen pixel at `pointer`.
fn aligned_origin(frame_point: [f64; 2], pointer: POINT, frame: FrameGeometry) -> POINT {
    let frame_left = pointer.x - (frame_point[0] * f64::from(frame.width)).floor() as i32;
    let frame_top = pointer.y - (frame_point[1] * f64::from(frame.height)).floor() as i32;
    POINT {
        x: frame_left + frame.window_offset.x,
        y: frame_top + frame.window_offset.y,
    }
}

/// Asks DWM, which may take a while when it is busy: never from a hook.
fn frame_geometry(window: RawWindowId) -> Option<FrameGeometry> {
    let window = hwnd(window);
    let bounds = frame_bounds(window)?;
    let mut rect = RECT::default();
    unsafe { GetWindowRect(window, &mut rect) }.ok()?;
    Some(FrameGeometry::of(bounds, rect))
}

/// `pointer` in the host's client area, at the pixel's center, in the units
/// a [`FrameProjection`] takes.
fn host_point(host: RawWindowId, pointer: POINT) -> Option<[f64; 2]> {
    let mut origin = POINT::default();
    unsafe { ClientToScreen(hwnd(host), &mut origin) }
        .as_bool()
        .then(|| {
            [
                f64::from(pointer.x - origin.x) + 0.5,
                f64::from(pointer.y - origin.y) + 0.5,
            ]
        })
}

fn cursor_position() -> Option<POINT> {
    let mut pointer = POINT::default();
    unsafe { GetCursorPos(&mut pointer) }.ok()?;
    Some(pointer)
}

/// Runs `work` with this thread's coordinates in physical pixels, whatever
/// the calling thread uses.
fn in_physical_pixels<T>(work: impl FnOnce() -> T) -> T {
    let previous: DPI_AWARENESS_CONTEXT =
        unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let result = work();
    if !previous.is_invalid() {
        unsafe { SetThreadDpiAwarenessContext(previous) };
    }
    result
}

fn foreground_window() -> Option<RawWindowId> {
    let foreground = unsafe { GetForegroundWindow() };
    if foreground.is_invalid() {
        return None;
    }
    Some(unsafe { GetAncestor(foreground, GA_ROOT) }.0 as RawWindowId)
}

/// The buttons as the user's hand presses them, where Windows swaps the
/// primary and secondary buttons for left-handed use. The hooks see presses
/// already swapped (the system swaps a button event before it calls the
/// low-level hooks, as ReactOS's `UserSendMouseInput` does too), while
/// `GetAsyncKeyState` reads the physical buttons (as its documentation
/// says), and `SendInput` takes physical buttons, which the system then
/// swaps like the mouse's own. Not yet tried with swapped buttons: were the
/// hooks to see physical buttons, a held button would be checked on the
/// wrong key, which only ends or keeps an aim early or late, until the next
/// release the hook sees.
fn physical_button(button: PointerButton) -> PointerButton {
    let swapped = unsafe { GetSystemMetrics(SM_SWAPBUTTON) } != 0;
    match button {
        PointerButton::Primary if swapped => PointerButton::Secondary,
        PointerButton::Secondary if swapped => PointerButton::Primary,
        other => other,
    }
}

fn button_is_down(button: PointerButton) -> bool {
    let key: VIRTUAL_KEY = match physical_button(button) {
        PointerButton::Primary => VK_LBUTTON,
        PointerButton::Secondary => VK_RBUTTON,
        PointerButton::Middle => VK_MBUTTON,
        PointerButton::Back => VK_XBUTTON1,
        PointerButton::Forward => VK_XBUTTON2,
    };
    let state = unsafe { GetAsyncKeyState(i32::from(key.0)) };
    state < 0
}

impl PointerInput {
    fn read(message: u32, data: u32) -> Option<Self> {
        let button = |button, pressed| Some(Self::Button { button, pressed });
        let x_button = || {
            if (data >> 16) as u16 == XBUTTON1 {
                PointerButton::Back
            } else {
                PointerButton::Forward
            }
        };
        let wheel_delta = i32::from((data >> 16) as i16);
        match message {
            WM_MOUSEMOVE => Some(Self::Moved),
            WM_LBUTTONDOWN => button(PointerButton::Primary, true),
            WM_LBUTTONUP => button(PointerButton::Primary, false),
            WM_RBUTTONDOWN => button(PointerButton::Secondary, true),
            WM_RBUTTONUP => button(PointerButton::Secondary, false),
            WM_MBUTTONDOWN => button(PointerButton::Middle, true),
            WM_MBUTTONUP => button(PointerButton::Middle, false),
            WM_XBUTTONDOWN => button(x_button(), true),
            WM_XBUTTONUP => button(x_button(), false),
            WM_MOUSEWHEEL => Some(Self::Wheel {
                delta: wheel_delta,
                horizontal: false,
            }),
            WM_MOUSEHWHEEL => Some(Self::Wheel {
                delta: wheel_delta,
                horizontal: true,
            }),
            _ => None,
        }
    }
}

fn mouse_input(input: HeldInput) -> INPUT {
    let (flags, data) = match input {
        HeldInput::Button { button, pressed } => match (physical_button(button), pressed) {
            (PointerButton::Primary, true) => (MOUSEEVENTF_LEFTDOWN, 0),
            (PointerButton::Primary, false) => (MOUSEEVENTF_LEFTUP, 0),
            (PointerButton::Secondary, true) => (MOUSEEVENTF_RIGHTDOWN, 0),
            (PointerButton::Secondary, false) => (MOUSEEVENTF_RIGHTUP, 0),
            (PointerButton::Middle, true) => (MOUSEEVENTF_MIDDLEDOWN, 0),
            (PointerButton::Middle, false) => (MOUSEEVENTF_MIDDLEUP, 0),
            (PointerButton::Back, true) => (MOUSEEVENTF_XDOWN, u32::from(XBUTTON1)),
            (PointerButton::Back, false) => (MOUSEEVENTF_XUP, u32::from(XBUTTON1)),
            (PointerButton::Forward, true) => (MOUSEEVENTF_XDOWN, u32::from(XBUTTON2)),
            (PointerButton::Forward, false) => (MOUSEEVENTF_XUP, u32::from(XBUTTON2)),
        },
        HeldInput::Wheel { delta, horizontal } => (
            if horizontal {
                MOUSEEVENTF_HWHEEL
            } else {
                MOUSEEVENTF_WHEEL
            },
            delta as u32,
        ),
    };
    pointer_event(0, 0, flags, data)
}

/// A move to where the pointer already is.
fn absolute_move(pointer: POINT) -> Option<INPUT> {
    let (left, top, width, height) = unsafe {
        (
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        )
    };
    if width <= 1 || height <= 1 {
        return None;
    }
    // Absolute positions span the virtual desktop as 0..=65535.
    let normalized = |offset: i32, extent: i32| {
        ((i64::from(offset) * 65535 + i64::from(extent - 1) / 2) / i64::from(extent - 1)) as i32
    };
    Some(pointer_event(
        normalized(pointer.x - left, width),
        normalized(pointer.y - top, height),
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        0,
    ))
}

fn pointer_event(dx: i32, dy: i32, flags: MOUSE_EVENT_FLAGS, data: u32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: data,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: SENT_BY_PASSTHROUGH,
            },
        },
    }
}

fn send(inputs: &[INPUT]) {
    if inputs.is_empty() {
        return;
    }
    let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
    if sent as usize != inputs.len() {
        log::warn!(
            "sent {sent} of {} pointer events: {}",
            inputs.len(),
            windows::core::Error::from_thread()
        );
    }
}

/// Runs `run` on a thread of its own named `name`, once it reports its
/// thread id.
fn spawn_thread(
    name: &str,
    run: fn(mpsc::SyncSender<Result<u32, Error>>),
) -> Result<(u32, JoinHandle<()>), Error> {
    let (started_sender, started) = mpsc::sync_channel(1);
    let worker = thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || run(started_sender))
        .map_err(|error| Error::Platform(format!("cannot start the {name} thread: {error}")))?;
    match started.recv() {
        Ok(Ok(thread_id)) => Ok((thread_id, worker)),
        Ok(Err(error)) => Err(error),
        Err(mpsc::RecvError) => Err(Error::Platform(format!(
            "the {name} thread stopped during setup"
        ))),
    }
}

fn stop_thread(thread_id: u32, worker: JoinHandle<()>) {
    let _ = unsafe { PostThreadMessageW(thread_id, WM_QUIT, WPARAM(0), LPARAM(0)) };
    let _ = worker.join();
}

/// Gives the calling thread a message queue (thread messages need one; the
/// first message call creates it) and the physical pixels the hooks report
/// and the windows are measured in.
fn prepare_thread() {
    unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let mut message = MSG::default();
    let _ = unsafe { PeekMessageW(&mut message, None, 0, 0, PM_NOREMOVE) };
}

fn install_hooks() -> windows::core::Result<[HHOOK; 2]> {
    let module = unsafe { GetModuleHandleW(None) }?;
    let mouse =
        unsafe { SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook), Some(module.into()), 0) }?;
    match unsafe { SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_hook), Some(module.into()), 0) }
    {
        Ok(keyboard) => Ok([mouse, keyboard]),
        Err(error) => {
            let _ = unsafe { UnhookWindowsHookEx(mouse) };
            Err(error)
        }
    }
}

/// Whether every hook was still installed.
fn remove_hooks(hooks: &[HHOOK]) -> bool {
    // Every hook is removed, whatever the others' outcome.
    let removed: Vec<bool> = hooks
        .iter()
        .map(|hook| unsafe { UnhookWindowsHookEx(*hook) }.is_ok())
        .collect();
    removed.into_iter().all(|removed| removed)
}

fn reinstall_hooks(hooks: &[HHOOK]) -> Vec<HHOOK> {
    let still_installed = remove_hooks(hooks);
    match install_hooks() {
        Ok(installed) => {
            if still_installed {
                log::info!(
                    "installed the pointer and keyboard hooks again, though they were still \
                     installed: something else moved the pointer"
                );
            } else {
                log::warn!(
                    "Windows had removed the pointer or keyboard hook (it removes a hook that \
                     is slow to answer); installed them again"
                );
            }
            installed.to_vec()
        }
        Err(error) => {
            log::error!("could not install the pointer and keyboard hooks again: {error}");
            Vec::new()
        }
    }
}

/// The hooks' thread: its loop calls the hooks, so it does nothing that may
/// wait.
fn run_hooks(started: mpsc::SyncSender<Result<u32, Error>>) {
    prepare_thread();
    // Windows waits for the hooks before any window gets input, and removes
    // one that is late: they must run even while every core is busy.
    if let Err(error) =
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) }
    {
        log::warn!("could not raise the hooks' thread priority: {error}");
    }
    let mut hooks: Vec<HHOOK> = match install_hooks() {
        Ok(hooks) => hooks.to_vec(),
        Err(error) => {
            let _ = started.send(Err(Error::Platform(format!(
                "cannot watch the pointer and keyboard: {error}"
            ))));
            return;
        }
    };
    if let Some(state) = shared().as_mut() {
        state.hook_thread = unsafe { GetCurrentThreadId() };
    }
    if started.send(Ok(unsafe { GetCurrentThreadId() })).is_err() {
        let _ = remove_hooks(&hooks);
        return;
    }
    let mut message = MSG::default();
    while unsafe { GetMessageW(&mut message, None, 0, 0) }.as_bool() {
        if message.message == WM_REINSTALL_HOOKS {
            hooks = reinstall_hooks(&hooks);
        }
    }
    let _ = remove_hooks(&hooks);
}

/// The helper thread: keeps the stack, watches that the hooks are still
/// called, and does the work that may wait on another application.
fn run_helper(started: mpsc::SyncSender<Result<u32, Error>>) {
    prepare_thread();
    if let Some(state) = shared().as_mut() {
        state.helper_thread = unsafe { GetCurrentThreadId() };
    }
    if started.send(Ok(unsafe { GetCurrentThreadId() })).is_err() {
        return;
    }
    // Held input is replayed from here, as soon as it can go.
    if let Err(error) = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) } {
        log::warn!("could not raise the passthrough helper thread's priority: {error}");
    }
    // A thread timer: arrives as `WM_TIMER` in this thread's loop.
    let stack_timer = unsafe { SetTimer(None, 0, STACK_INTERVAL.as_millis() as u32, None) };
    let mut message = MSG::default();
    while unsafe { GetMessageW(&mut message, None, 0, 0) }.as_bool() {
        match message.message {
            WM_TIMER if message.wParam.0 == stack_timer => tend(),
            WM_TIMER | WM_SERVICE => service(),
            WM_TAKE_FOREGROUND => give_host_the_foreground(),
            WM_SINK_RAW_MOUSE => sink_raw_mouse(message.wParam.0 != 0),
            _ => {}
        }
    }
    let _ = unsafe { KillTimer(None, stack_timer) };
    sink_raw_mouse(false);
}

fn tend() {
    let (quiet_hook_thread, notes) = match shared().as_mut() {
        Some(state) => {
            state.keep_stack(true);
            let quiet = state.hooks_went_quiet().then_some(state.hook_thread);
            (quiet, std::mem::take(&mut state.notes))
        }
        None => (None, Vec::new()),
    };
    // Outside the lock: a log write may wait.
    for (level, message) in notes {
        log::log!(level, "{message}");
    }
    if let Some(hook_thread) = quiet_hook_thread {
        let _ =
            unsafe { PostThreadMessageW(hook_thread, WM_REINSTALL_HOOKS, WPARAM(0), LPARAM(0)) };
    }
}

fn service() {
    let (inputs, waiting) = match shared().as_mut() {
        Some(state) => state.service(),
        None => (Vec::new(), false),
    };
    // Outside the lock: the hook sees what this sends (and lets it pass).
    send(&inputs);
    let timer = SERVICE_TIMER.get();
    if waiting && timer == 0 {
        let timer = unsafe { SetTimer(None, 0, SERVICE_INTERVAL.as_millis() as u32, None) };
        SERVICE_TIMER.set(timer);
    } else if !waiting && timer != 0 {
        let _ = unsafe { KillTimer(None, timer) };
        SERVICE_TIMER.set(0);
    }
}

/// The foreground thread decides who may take the foreground; sharing its
/// input state for the call makes this thread one that may.
fn give_host_the_foreground() {
    let Some(host) = shared().as_ref().map(|state| hwnd(state.host)) else {
        return;
    };
    let this_thread = unsafe { GetCurrentThreadId() };
    let foreground_thread = unsafe { GetWindowThreadProcessId(GetForegroundWindow(), None) };
    let attached = foreground_thread != 0
        && foreground_thread != this_thread
        && unsafe { AttachThreadInput(this_thread, foreground_thread, true) }.as_bool();
    if !unsafe { SetForegroundWindow(host) }.as_bool() {
        log::warn!("could not give the keyboard back to the viewer");
    }
    if attached {
        let _ = unsafe { AttachThreadInput(this_thread, foreground_thread, false) };
    }
}

/// Lets the process's raw mouse input (registered by whatever library made
/// the host, as winit does for Bevy's mouse motion) arrive while another
/// window has the foreground, or restores it as it was. Pointer moves the
/// hook keeps still arrive as raw input.
///
/// Windows does not report whether a registration asked for device arrival
/// and removal notices (`RIDEV_DEVNOTIFY`), so registering again drops that
/// request; the motion, which is what the host reads (Bevy reads nothing
/// else from raw input), is unaffected.
fn sink_raw_mouse(sink: bool) {
    match (sink, SUNK_RAW_MOUSE.get()) {
        (true, None) => {
            let Some(registered) = registered_raw_mouse() else {
                return;
            };
            if registered.dwFlags.0 & RIDEV_INPUTSINK.0 != 0 {
                return;
            }
            let sinking = RAWINPUTDEVICE {
                dwFlags: registered.dwFlags | RIDEV_INPUTSINK,
                ..registered
            };
            match register_raw_mouse(sinking) {
                Ok(()) => SUNK_RAW_MOUSE.set(Some(registered)),
                Err(error) => {
                    log::warn!("mouse motion stops while another window has the keyboard: {error}")
                }
            }
        }
        (false, Some(registered)) => {
            if let Err(error) = register_raw_mouse(registered) {
                log::warn!("could not restore the raw mouse registration: {error}");
            }
            SUNK_RAW_MOUSE.set(None);
        }
        _ => {}
    }
}

fn registered_raw_mouse() -> Option<RAWINPUTDEVICE> {
    let size = size_of::<RAWINPUTDEVICE>() as u32;
    let mut count = 0;
    unsafe { GetRegisteredRawInputDevices(None, &mut count, size) };
    let mut devices = vec![RAWINPUTDEVICE::default(); count as usize];
    let read =
        unsafe { GetRegisteredRawInputDevices(Some(devices.as_mut_ptr()), &mut count, size) };
    if read == u32::MAX {
        return None;
    }
    devices.truncate(read as usize);
    devices.into_iter().find(|device| {
        device.usUsagePage == HID_USAGE_PAGE_GENERIC
            && device.usUsage == HID_USAGE_GENERIC_MOUSE
            && !device.hwndTarget.is_invalid()
    })
}

fn register_raw_mouse(device: RAWINPUTDEVICE) -> windows::core::Result<()> {
    unsafe { RegisterRawInputDevices(&[device], size_of::<RAWINPUTDEVICE>() as u32) }
}

unsafe extern "system" fn mouse_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 {
        // Valid for this call, as the hook contract guarantees.
        let event = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
        let started = Instant::now();
        report_late_hook("pointer", event.time);
        let verdict = see_pointer_event(wparam.0 as u32, event);
        report_slow_hook("pointer", started);
        if verdict == Verdict::Keep {
            return LRESULT(1);
        }
    }
    unsafe { CallNextHookEx(None, code, wparam, lparam) }
}

fn see_pointer_event(message: u32, event: &MSLLHOOKSTRUCT) -> Verdict {
    let input = if event.dwExtraInfo == SENT_BY_PASSTHROUGH {
        None
    } else {
        PointerInput::read(message, event.mouseData)
    };
    let (verdict, waiting) = {
        let mut shared = shared();
        let Some(state) = shared.as_mut() else {
            return Verdict::Pass;
        };
        let verdict = input.map_or(Verdict::Pass, |input| state.pointer_input(input, event.pt));
        // A kept move leaves the pointer where it was.
        let point = if verdict == Verdict::Keep && input == Some(PointerInput::Moved) {
            cursor_position().unwrap_or(event.pt)
        } else {
            event.pt
        };
        state.pointer_seen = PointerSeen {
            at: Instant::now(),
            point,
        };
        (
            verdict,
            (!state.held.is_empty()).then_some(state.helper_thread),
        )
    };
    if let Some(helper_thread) = waiting {
        // Never sent from this thread: Windows runs sent input through the
        // hooks, and holds it until this call returns, so `SendInput` here
        // waits until the hook times out (and is removed).
        let _ = unsafe { PostThreadMessageW(helper_thread, WM_SERVICE, WPARAM(0), LPARAM(0)) };
    }
    verdict
}

unsafe extern "system" fn keyboard_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 {
        // Valid for this call, as the hook contract guarantees.
        let event = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
        let started = Instant::now();
        report_late_hook("keyboard", event.time);
        let extended = if event.flags.0 & LLKHF_EXTENDED.0 != 0 {
            0xE000
        } else {
            0
        };
        let released = event.flags.0 & LLKHF_UP.0 != 0;
        let verdict = match shared().as_mut() {
            Some(state) => state.key_input(ScanCode(event.scanCode | extended), released),
            None => Verdict::Pass,
        };
        report_slow_hook("keyboard", started);
        if verdict == Verdict::Keep {
            return LRESULT(1);
        }
    }
    unsafe { CallNextHookEx(None, code, wparam, lparam) }
}

/// The hook is called once the hooks' thread runs; time the event waited
/// for it counts toward Windows' limit too. `event_time` is the event's
/// tick count, as the hook is given it.
fn report_late_hook(hook: &str, event_time: u32) {
    let waited = unsafe { GetTickCount() }.wrapping_sub(event_time);
    // Injected events carry the time they were made, or none.
    if (SLOW_HOOK.as_millis() as u32..60_000).contains(&waited) {
        note_from_hook(format!(
            "the {hook} hook was called {waited} ms after the event"
        ));
    }
}

fn report_slow_hook(hook: &str, started: Instant) {
    let took = started.elapsed();
    if took > SLOW_HOOK {
        note_from_hook(format!(
            "the {hook} hook took {} ms to decide",
            took.as_millis()
        ));
    }
}

fn note_from_hook(warning: String) {
    if let Some(state) = shared().as_mut() {
        state.note(log::Level::Warn, || warning);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(left: i32, top: i32, right: i32, bottom: i32) -> RECT {
        RECT {
            left,
            top,
            right,
            bottom,
        }
    }

    #[test]
    fn the_frame_point_lands_under_the_pointer() {
        // A 1000x500 frame inside a window with 7px invisible borders on the
        // sides and bottom.
        let bounds = rect(100, 200, 1100, 700);
        let window = rect(93, 200, 1107, 707);
        let origin = aligned_origin(
            [0.25, 0.5],
            POINT { x: 900, y: 400 },
            FrameGeometry::of(bounds, window),
        );
        // Frame pixel (250, 250) under the pointer: the frame starts at
        // (650, 150), the window 7px further left.
        assert_eq!(origin, POINT { x: 643, y: 150 });
    }

    #[test]
    fn a_point_anywhere_in_a_pixel_picks_that_pixel() {
        let bounds = rect(0, 0, 10, 10);
        let pointer = POINT { x: 50, y: 50 };
        for inside in [0.30, 0.35, 0.399] {
            let origin =
                aligned_origin([inside, inside], pointer, FrameGeometry::of(bounds, bounds));
            assert_eq!(origin, POINT { x: 47, y: 47 });
        }
    }

    #[test]
    fn x_buttons_and_wheels_read_their_data() {
        assert_eq!(
            PointerInput::read(WM_XBUTTONDOWN, u32::from(XBUTTON2) << 16),
            Some(PointerInput::Button {
                button: PointerButton::Forward,
                pressed: true
            })
        );
        assert_eq!(
            PointerInput::read(WM_MOUSEWHEEL, (-120i16 as u16 as u32) << 16),
            Some(PointerInput::Wheel {
                delta: -120,
                horizontal: false
            })
        );
    }
}
