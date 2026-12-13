//! Windows backend: Windows.Graphics.Capture for frames, low-level hooks for
//! passthrough (`passthrough.rs`).

mod capture;
mod passthrough;
mod window_mover;

use std::ffi::c_void;
use std::path::Path;

use windows::core::PWSTR;
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Dwm::{
    DwmGetWindowAttribute, DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS,
};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::UI::WindowsAndMessaging::{GetWindowThreadProcessId, InternalGetWindowText};

use crate::{EmbeddedSessionInfo, Error, WindowId, WindowInfo};

pub(crate) use capture::CaptureSession;
pub(crate) use passthrough::PassthroughSession;

pub(crate) fn start_embedded_session() -> Result<EmbeddedSessionInfo, Error> {
    Err(Error::UnsupportedPlatform)
}

pub(crate) fn embedded_session_info() -> Option<EmbeddedSessionInfo> {
    None
}

pub(crate) fn launch_in_embedded_session(_command: &str) -> Result<u32, Error> {
    Err(Error::UnsupportedPlatform)
}

pub(crate) fn maybe_run_input_helper_from_args() {}

/// An `HWND`'s value. Kept as an integer so ids are `Send` and hashable;
/// turned back into an `HWND` only where a call needs one.
pub(crate) type RawWindowId = isize;

fn hwnd(raw: RawWindowId) -> HWND {
    HWND(raw as *mut c_void)
}

/// The process that owns `window`, `None` for no window.
fn window_process(window: HWND) -> Option<u32> {
    let mut process = 0;
    (unsafe { GetWindowThreadProcessId(window, Some(&mut process)) } != 0).then_some(process)
}

fn platform_error(context: &str, error: impl std::fmt::Display) -> Error {
    Error::Platform(format!("{context}: {error}"))
}

pub(crate) fn list_windows() -> Result<Vec<WindowInfo>, Error> {
    // `enumerate` already keeps only visible top-level windows that are not
    // tool windows, front to back.
    let candidates = windows_capture::window::Window::enumerate()
        .map_err(|error| platform_error("listing windows", error))?;
    let mut listed = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let window = HWND(candidate.as_raw_hwnd());
        // Cloaked windows are "visible" but not shown: suspended store apps
        // and windows on other virtual desktops. They capture as black.
        if is_cloaked(window) {
            continue;
        }
        let Some(bounds) = frame_bounds(window).filter(|bounds| !is_empty(bounds)) else {
            continue;
        };
        let Some(title) = window_title(window) else {
            continue;
        };
        // Untitled top-level windows are helper surfaces (input-method
        // candidates, shell overlays), not windows a user would pick.
        if title.is_empty() {
            continue;
        }
        // A window that closed while listing has no process.
        let Some(process_id) = window_process(window) else {
            continue;
        };
        listed.push(WindowInfo {
            id: WindowId(window.0 as RawWindowId),
            title,
            executable_name: executable_name(process_id),
            process_id,
            width: (bounds.right - bounds.left) as u32,
            height: (bounds.bottom - bounds.top) as u32,
        });
    }
    Ok(listed)
}

/// The window's title, read without sending it a message. `GetWindowTextW`
/// sends `WM_GETTEXT` to windows of the calling process, which deadlocks
/// when the thread that owns the window is waiting on the caller (a UI
/// thread waiting for its worker threads, as game engines' are).
fn window_title(window: HWND) -> Option<String> {
    let mut title = [0u16; 512];
    let length = unsafe { InternalGetWindowText(window, &mut title) };
    String::from_utf16(&title[..usize::try_from(length).ok()?]).ok()
}

fn is_cloaked(window: HWND) -> bool {
    let mut cloaked: u32 = 0;
    let queried = unsafe {
        DwmGetWindowAttribute(
            window,
            DWMWA_CLOAKED,
            (&raw mut cloaked).cast(),
            size_of::<u32>() as u32,
        )
    };
    queried.is_ok() && cloaked != 0
}

/// The window's visible bounds in physical screen pixels, without the drop
/// shadow: exactly the area a window capture's frames show.
fn frame_bounds(window: HWND) -> Option<RECT> {
    let mut bounds = RECT::default();
    unsafe {
        DwmGetWindowAttribute(
            window,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            (&raw mut bounds).cast(),
            size_of::<RECT>() as u32,
        )
    }
    .ok()?;
    Some(bounds)
}

fn is_empty(rect: &RECT) -> bool {
    rect.right <= rect.left || rect.bottom <= rect.top
}

fn executable_name(process_id: u32) -> Option<String> {
    let process =
        unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, process_id) }.ok()?;
    let process = unsafe { windows::core::Owned::new(process) };
    let mut path = [0u16; 1024];
    let mut length = path.len() as u32;
    unsafe {
        QueryFullProcessImageNameW(
            *process,
            PROCESS_NAME_WIN32,
            PWSTR(path.as_mut_ptr()),
            &mut length,
        )
    }
    .ok()?;
    let path = String::from_utf16(&path[..length as usize]).ok()?;
    Path::new(&path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
}
