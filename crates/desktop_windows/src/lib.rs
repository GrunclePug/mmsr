//! Live capture of, and input into, other applications' top-level windows.
//!
//! One API over each operating system's own facilities:
//!
//! | Platform | Capture | Input |
//! |---|---|---|
//! | Windows 10 1903+ | Windows.Graphics.Capture | passthrough: low-level hooks, the window lined up under the pointer |
//! | macOS | not yet implemented | not yet implemented |
//! | Linux (Wayland) | built-in Wayland session (unprivileged) + niri PipeWire capture for outer desktop windows | direct unprivileged input for built-in session windows; lazy-elevated evdev + niri virtual-output passthrough for outer desktop windows |
//! | Linux (X11) | not yet implemented | not yet implemented |
//!
//! Unimplemented platforms compile and return [`Error::UnsupportedPlatform`]
//! from every entry point, so callers can be written once.
//!
//! Input is the user's own: while the pointer is over a captured window the
//! caller shows, [`Passthrough`] routes hover, clicks, drags, wheel, and
//! keyboard focus to the application. The caller describes how it draws the
//! frame ([`FrameProjection`]), so it may show it on any surface, at any scale.

// The shared plumbing backends feed (frame mailbox, delivery failures) has no
// producer until a platform has a backend.
#![cfg_attr(not(any(windows, target_os = "linux")), allow(dead_code))]

use std::path::PathBuf;

mod capture;
mod pacing;
mod passthrough;
mod platform;

pub use capture::{CaptureEnd, CaptureIndicator, CaptureOptions, CapturedFrame, WindowCapture};
pub use pacing::FramePacing;
pub use passthrough::{
    Foreground, FrameProjection, Passthrough, PassthroughAim, PassthroughEvent, PointerButton,
    ScanCode,
};

/// Connection details for the built-in unprivileged Wayland session hosted by
/// this process. Applications launched with `WAYLAND_DISPLAY` set to
/// [`Self::wayland_display`] appear in [`list_windows`] and accept direct
/// pointer and keyboard input with no elevated permissions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedSessionInfo {
    pub wayland_display: String,
    pub socket_path: PathBuf,
    /// Optional X11 display when `xwayland-satellite` is running for the session.
    pub x11_display: Option<String>,
}

/// Identifies one top-level window for as long as it stays open. The
/// operating system may hand the same id to a window opened after this one
/// closes, so ids are not kept across sessions.
///
/// Ordered only so collections of ids can be kept in a stable order; the
/// order means nothing about the windows.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct WindowId(platform::RawWindowId);

impl WindowId {
    /// An id that names no particular window, for tests of code that keeps
    /// ids.
    #[doc(hidden)]
    pub fn for_tests(value: u32) -> Self {
        #[cfg(target_os = "linux")]
        let id = platform::RawWindowId::Synthetic(value);
        #[cfg(not(target_os = "linux"))]
        let id = value as platform::RawWindowId;
        Self(id)
    }

    /// Whether this window runs inside the built-in unprivileged Wayland
    /// session rather than the outer desktop compositor.
    pub fn is_embedded(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            matches!(self.0, platform::RawWindowId::Embedded(_))
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

/// A window that can be captured, as [`list_windows`] reports it.
#[derive(Clone, Debug)]
pub struct WindowInfo {
    pub id: WindowId,
    pub title: String,
    /// File name of the executable that owns the window (`notepad.exe`),
    /// when the OS lets this process see it.
    pub executable_name: Option<String>,
    /// The process that owns the window, or 0 if the compositor doesn't report it.
    pub process_id: u32,
    /// Estimated frame size in physical pixels. Either dimension is 0 if
    /// unknown. The dimensions of a delivered frame are authoritative.
    pub width: u32,
    pub height: u32,
}

/// Lists top-level windows in the order the backend can determine. Windows
/// of the calling process are included. Filter on [`WindowInfo::process_id`]
/// to avoid capturing your own windows when the backend reports their PID.
pub fn list_windows() -> Result<Vec<WindowInfo>, Error> {
    platform::list_windows()
}

/// Starts (or returns the already-running) built-in unprivileged Wayland
/// session hosted inside this process.
pub fn start_embedded_session() -> Result<EmbeddedSessionInfo, Error> {
    platform::start_embedded_session()
}

/// Connection details for the built-in Wayland session if it has been started.
pub fn embedded_session_info() -> Option<EmbeddedSessionInfo> {
    platform::embedded_session_info()
}

/// Launches `command` (via `sh -c`) inside the built-in Wayland session,
/// starting the session first if needed. Returns the spawned child's PID.
pub fn launch_in_embedded_session(command: &str) -> Result<u32, Error> {
    platform::launch_in_embedded_session(command)
}

/// Call at the very start of `main()` in binaries that use outer-window
/// Wayland passthrough. When invoked as the short-lived `pkexec` input-fd
/// helper, this serves the requested `/dev/input` fds over `SCM_RIGHTS` and
/// exits immediately without starting the caller's UI.
pub fn maybe_run_input_helper_from_args() {
    platform::maybe_run_input_helper_from_args();
}

/// Queries the focused window in the current niri session.
#[cfg(target_os = "linux")]
pub fn focused_window() -> Result<Option<WindowId>, Error> {
    platform::focused_window()
}

/// Asks the current niri session to focus a listed window.
#[cfg(target_os = "linux")]
pub fn focus_window(window: WindowId) -> Result<(), Error> {
    platform::focus_window(window.0)
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("live windows are unavailable on this platform or compositor")]
    UnsupportedPlatform,
    /// The compositor or OS cannot satisfy the requested capability.
    #[error("unsupported live-window feature: {0}")]
    UnsupportedFeature(&'static str),
    #[error("the window no longer exists")]
    WindowClosed,
    /// The OS refused or failed a call; the message carries its reason.
    #[error("{0}")]
    Platform(String),
}
