//! Wayland backend:
//! - Built-in unprivileged Smithay Wayland session (`embedded.rs`) for
//!   applications launched directly inside the viewer;
//! - Niri IPC + PipeWire ScreenCast for capturing outer desktop windows;
//! - Lazy-elevated evdev + uinput + niri virtual-output staging +
//!   `zwlr_virtual_pointer_v1` for outer desktop window passthrough;
//! - Foreign-toplevel enumeration and per-toplevel image copy on other compositors.

mod capture;
mod embedded;
mod foreign_toplevel;
mod image_copy;
mod input_helper;
mod niri;
mod niri_stage;
mod passthrough;
mod pipewire;
mod screen_cast;
mod virtual_pointer;

use std::os::unix::net::UnixStream;

use rustix::net::sockopt::socket_peercred;
use wayland_client::Connection;

use crate::{EmbeddedSessionInfo, Error, WindowId, WindowInfo};

pub(crate) use capture::CaptureSession;
pub(crate) use passthrough::PassthroughSession;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum RawWindowId {
    Embedded(u64),
    Niri { compositor: u32, id: u64 },
    ForeignToplevel(ForeignWindow),
    Synthetic(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct ForeignWindow {
    compositor: u32,
    // The protocol limits identifiers to 32 printable ASCII bytes. Keep the
    // entire identifier so capture can resolve exactly the selected toplevel.
    identifier: [u8; 32],
}

pub(crate) fn start_embedded_session() -> Result<EmbeddedSessionInfo, Error> {
    embedded::start()
}

pub(crate) fn embedded_session_info() -> Option<EmbeddedSessionInfo> {
    embedded::info()
}

pub(crate) fn launch_in_embedded_session(command: &str) -> Result<u32, Error> {
    embedded::launch(command)
}

pub(crate) fn maybe_run_input_helper_from_args() {
    input_helper::maybe_run_from_args();
}

pub(crate) fn list_windows() -> Result<Vec<WindowInfo>, Error> {
    let mut windows = embedded::list_windows();
    match connect() {
        Ok(session) => {
            if let Some(niri) = niri::Niri::for_connection(&session)? {
                windows.extend(niri.list_windows()?);
            } else if let Ok(foreign) = foreign_toplevel::list_windows(session) {
                windows.extend(foreign);
            } else if windows.is_empty() {
                return Err(Error::UnsupportedPlatform);
            }
        }
        Err(error) => {
            if windows.is_empty() {
                return Err(error);
            }
        }
    }
    Ok(windows)
}

pub(crate) fn focused_window() -> Result<Option<WindowId>, Error> {
    if let Some(id) = embedded::focused_window() {
        return Ok(Some(WindowId(RawWindowId::Embedded(id))));
    }
    niri::Niri::current()?.focused()
}

pub(crate) fn focus_window(window: RawWindowId) -> Result<(), Error> {
    if let RawWindowId::Embedded(id) = window {
        if embedded::window_size(id).is_none() {
            return Err(Error::WindowClosed);
        }
        embedded::focus_window(Some(id));
        return Ok(());
    }
    let (niri, id) = niri::Niri::for_window(window)?;
    niri.focus(id)
}

fn connect() -> Result<Connection, Error> {
    // Open our own connection. WAYLAND_SOCKET is a one-shot inherited fd
    // that the application's window toolkit may need.
    let display = std::env::var_os("WAYLAND_DISPLAY").ok_or(Error::UnsupportedPlatform)?;
    let path = std::path::PathBuf::from(display);
    let path = if path.is_absolute() {
        path
    } else {
        std::env::var_os("XDG_RUNTIME_DIR")
            .map(std::path::PathBuf::from)
            .ok_or(Error::UnsupportedPlatform)?
            .join(path)
    };
    let socket = UnixStream::connect(path)
        .map_err(|error| platform_error("connecting to the Wayland compositor", error))?;
    Connection::from_socket(socket)
        .map_err(|error| platform_error("opening a Wayland connection", error))
}

fn platform_error(context: &str, error: impl std::fmt::Display) -> Error {
    Error::Platform(format!("{context}: {error}"))
}

fn peer_pid(socket: impl std::os::fd::AsFd) -> Result<u32, Error> {
    let credentials = socket_peercred(socket)
        .map_err(|error| platform_error("reading compositor socket credentials", error))?;
    Ok(credentials.pid.as_raw_nonzero().get() as u32)
}
