//! One backend per operating system. Each exposes the same items:
//! `RawWindowId`, `list_windows`, `CaptureSession`, `PassthroughSession`, and
//! the embedded-session / input-helper entry points.

#[cfg(windows)]
mod win32;
#[cfg(windows)]
pub(crate) use win32::*;

#[cfg(target_os = "linux")]
mod wayland;
#[cfg(target_os = "linux")]
pub(crate) use wayland::*;

#[cfg(not(any(windows, target_os = "linux")))]
mod unsupported;
#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) use unsupported::*;
