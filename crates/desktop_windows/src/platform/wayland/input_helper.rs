//! Acquires `/dev/input/event*` file descriptors and a `/dev/uinput` mirror
//! device for outer-window Wayland passthrough.
//!
//! Direct unprivileged access is tried first (succeeding with zero prompt when
//! the user has permissions on both `/dev/input/event*` and `/dev/uinput`).
//! Only on `PermissionDenied` does this invoke `pkexec` on the current binary
//! with `--desktop-windows-input-helper`, which opens only supported keyboard
//! and relative-pointer evdev nodes, builds the `/dev/uinput` mirror device,
//! validates the caller's UID via `PKEXEC_UID` and `SO_PEERCRED`, passes the
//! descriptors back over `SCM_RIGHTS`, and exits immediately.

use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, IoSlice, IoSliceMut};
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use evdev::uinput::VirtualDevice;
use evdev::{AttributeSet, Device, InputEvent, KeyCode, RelativeAxisCode};
use rustix::net::sockopt::socket_peercred;
use rustix::net::{
    recvmsg, sendmsg, RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, SendAncillaryBuffer,
    SendAncillaryMessage, SendFlags,
};

use super::platform_error;
use crate::Error;

pub(super) const VIRTUAL_DEVICE_NAME: &str = "desktop_windows passthrough";
const HELPER_FLAG: &str = "--desktop-windows-input-helper";
const MAX_FDS_PER_MSG: usize = 16;
const ELEVATION_TIMEOUT: Duration = Duration::from_secs(120);

const MSG_DONE: u8 = 0;
const MSG_EVDEV: u8 = 1;
const MSG_UINPUT: u8 = 2;

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

/// Open input device handles acquired for outer-window passthrough.
pub(super) struct AcquiredInput {
    pub(super) devices: Vec<Device>,
    pub(super) uinput: UinputMirror,
}

/// Thin wrapper around an initialized `/dev/uinput` device fd (either created
/// unprivileged or received over `SCM_RIGHTS` from the short-lived helper).
/// Closing the last fd destroys the kernel uinput device cleanly.
pub(super) struct UinputMirror {
    fd: OwnedFd,
}

impl UinputMirror {
    pub(super) fn from_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    /// Writes `events` followed by a `SYN_REPORT` frame to the uinput device.
    pub(super) fn emit(&self, events: &[InputEvent]) -> io::Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let mut raw = Vec::with_capacity(events.len() + 1);
        for ev in events {
            raw.push(libc::input_event {
                time: libc::timeval {
                    tv_sec: 0,
                    tv_usec: 0,
                },
                type_: ev.event_type().0,
                code: ev.code(),
                value: ev.value(),
            });
        }
        raw.push(libc::input_event {
            time: libc::timeval {
                tv_sec: 0,
                tv_usec: 0,
            },
            type_: 0, // EV_SYN
            code: 0,  // SYN_REPORT
            value: 0,
        });
        // SAFETY: `raw` is a contiguous initialized slice of POD `libc::input_event` structs.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                raw.as_ptr().cast::<u8>(),
                raw.len() * std::mem::size_of::<libc::input_event>(),
            )
        };
        let mut written = 0;
        while written < bytes.len() {
            match rustix::io::write(&self.fd, &bytes[written..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "short write to uinput device",
                    ));
                }
                Ok(n) => written += n,
                Err(rustix::io::Errno::INTR) => continue,
                Err(err) => return Err(io::Error::from(err)),
            }
        }
        Ok(())
    }
}

/// Entry point called at the very start of `main()`. If invoked as the
/// short-lived `pkexec` fd helper, serves the requested evdev and uinput fds
/// and exits.
pub(crate) fn maybe_run_from_args() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) != Some(HELPER_FLAG) {
        return;
    }
    let exit_code = match run_helper(&args) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("desktop_windows input helper failed: {error}");
            1
        }
    };
    std::process::exit(exit_code);
}

fn run_helper(args: &[String]) -> Result<(), String> {
    if args.len() != 4 {
        return Err("expected <socket_path> <caller_uid>".into());
    }
    let socket_path = Path::new(&args[2]);
    let expected_uid: u32 = args[3]
        .parse()
        .map_err(|_| "invalid caller uid".to_owned())?;

    // When running elevated under pkexec, bind the authorization to the user
    // that polkit actually authenticated (`PKEXEC_UID`), not an untrusted arg.
    if rustix::process::geteuid().as_raw() == 0 {
        let pkexec_uid: u32 = std::env::var("PKEXEC_UID")
            .map_err(|_| "missing PKEXEC_UID in elevated helper environment".to_owned())?
            .parse()
            .map_err(|_| "invalid PKEXEC_UID".to_owned())?;
        if pkexec_uid != expected_uid {
            return Err(format!(
                "PKEXEC_UID ({pkexec_uid}) does not match expected caller uid ({expected_uid})"
            ));
        }
    }

    let stream = UnixStream::connect(socket_path)
        .map_err(|error| format!("connecting to helper socket: {error}"))?;
    let peer = socket_peercred(&stream)
        .map_err(|error| format!("reading socket peer credentials: {error}"))?;
    if peer.uid.as_raw() != expected_uid {
        return Err(format!(
            "socket peer uid {} does not match expected caller uid {expected_uid}",
            peer.uid.as_raw()
        ));
    }

    let (fds, _denied) = open_local_evdev_fds();
    let devices = wrap_devices_for_inspection(&fds);
    let uinput_dev = create_uinput_device(&devices)
        .map_err(|error| format!("creating /dev/uinput mirror device: {error}"))?;
    let uinput_fd = uinput_dev.as_fd();
    send_fds(&stream, MSG_UINPUT, &[uinput_fd])
        .map_err(|error| format!("sending uinput fd: {error}"))?;
    // Keep `uinput_dev` alive until after `send_fds` duplicates the fd into
    // the kernel socket buffer; dropping it here only closes our copy while
    // the parent's received fd keeps the uinput device alive.
    drop(uinput_dev);

    for chunk in fds.chunks(MAX_FDS_PER_MSG) {
        let borrowed: Vec<BorrowedFd<'_>> = chunk.iter().map(AsFd::as_fd).collect();
        send_fds(&stream, MSG_EVDEV, &borrowed)
            .map_err(|error| format!("sending evdev fds: {error}"))?;
    }
    send_fds(&stream, MSG_DONE, &[]).map_err(|error| format!("sending done marker: {error}"))?;
    Ok(())
}

/// Acquires open `/dev/input/event*` devices and a `/dev/uinput` mirror device,
/// escalating via `pkexec` at most once when either resource returns
/// `PermissionDenied`. Checks `stop` while waiting on authorization so viewer
/// shutdown never hangs.
pub(super) fn acquire_input_handles(stop: &AtomicBool) -> Result<AcquiredInput, Error> {
    let (direct_fds, evdev_denied) = open_local_evdev_fds();
    if !evdev_denied && !direct_fds.is_empty() {
        let devices = wrap_devices(direct_fds)?;
        if devices.is_empty() {
            return Err(Error::Platform(
                "no supported keyboard or relative-pointer input devices found under /dev/input"
                    .into(),
            ));
        }
        match create_uinput_device(&devices) {
            Ok(vdev) => {
                let dup = vdev
                    .as_fd()
                    .try_clone_to_owned()
                    .map_err(|error| platform_error("duplicating uinput fd", error))?;
                drop(vdev);
                return Ok(AcquiredInput {
                    devices,
                    uinput: UinputMirror::from_fd(dup),
                });
            }
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                // Fall through to the single pkexec helper so one prompt covers
                // both evdev and /dev/uinput.
            }
            Err(error) => {
                return Err(platform_error("creating /dev/uinput mirror device", error));
            }
        }
    } else if !evdev_denied {
        return Err(Error::Platform(
            "no supported keyboard or relative-pointer input devices found under /dev/input".into(),
        ));
    }

    let (uinput_fd, elevated_fds) = request_elevated_handles(stop)?;
    if elevated_fds.is_empty() {
        return Err(Error::Platform(
            "privileged helper returned no supported keyboard or relative-pointer devices".into(),
        ));
    }
    let devices = wrap_devices(elevated_fds)?;
    if devices.is_empty() {
        return Err(Error::Platform(
            "no supported keyboard or relative-pointer devices remained after filtering".into(),
        ));
    }
    Ok(AcquiredInput {
        devices,
        uinput: UinputMirror::from_fd(uinput_fd),
    })
}

fn wrap_devices(fds: Vec<OwnedFd>) -> Result<Vec<Device>, Error> {
    let mut devices = Vec::with_capacity(fds.len());
    for fd in fds {
        match Device::from_fd(fd) {
            Ok(device) => {
                if is_relevant_input_device(&device) {
                    devices.push(device);
                }
            }
            Err(error) => log::debug!("skipping evdev fd: {error}"),
        }
    }
    Ok(devices)
}

fn wrap_devices_for_inspection(fds: &[OwnedFd]) -> Vec<Device> {
    let mut devices = Vec::with_capacity(fds.len());
    for fd in fds {
        let Ok(cloned) = fd.try_clone() else {
            continue;
        };
        if let Ok(device) = Device::from_fd(cloned) {
            devices.push(device);
        }
    }
    devices
}

fn create_uinput_device(devices: &[Device]) -> io::Result<VirtualDevice> {
    let mut keys = AttributeSet::<KeyCode>::new();
    let mut rel_axes = AttributeSet::<RelativeAxisCode>::new();
    for device in devices {
        if let Some(supported) = device.supported_keys() {
            for key in supported.iter() {
                keys.insert(key);
            }
        }
        if let Some(supported) = device.supported_relative_axes() {
            for axis in supported.iter() {
                rel_axes.insert(axis);
            }
        }
    }
    for btn in [
        KeyCode::BTN_LEFT,
        KeyCode::BTN_RIGHT,
        KeyCode::BTN_MIDDLE,
        KeyCode::BTN_SIDE,
        KeyCode::BTN_EXTRA,
    ] {
        keys.insert(btn);
    }
    for axis in [
        RelativeAxisCode::REL_X,
        RelativeAxisCode::REL_Y,
        RelativeAxisCode::REL_WHEEL,
        RelativeAxisCode::REL_HWHEEL,
        RelativeAxisCode::REL_WHEEL_HI_RES,
        RelativeAxisCode::REL_HWHEEL_HI_RES,
    ] {
        rel_axes.insert(axis);
    }
    VirtualDevice::builder()?
        .name(VIRTUAL_DEVICE_NAME)
        .with_keys(&keys)?
        .with_relative_axes(&rel_axes)?
        .build()
}

fn open_local_evdev_fds() -> (Vec<OwnedFd>, bool) {
    let mut fds = Vec::new();
    let mut denied = false;
    let Ok(entries) = fs::read_dir("/dev/input") else {
        return (fds, false);
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| is_event_node(path))
        .collect();
    paths.sort();

    for path in paths {
        match OpenOptions::new().read(true).open(&path) {
            Ok(file) => {
                let fd: OwnedFd = file.into();
                // Inspect capabilities before keeping the fd so we never open
                // unrelated sensors, touchpads/absolute devices, or our own
                // virtual uinput device.
                let Ok(probe_fd) = fd.try_clone() else {
                    continue;
                };
                match Device::from_fd(probe_fd) {
                    Ok(device) if is_relevant_input_device(&device) => fds.push(fd),
                    _ => {}
                }
            }
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                denied = true;
            }
            Err(_) => {}
        }
    }
    (fds, denied)
}

fn is_event_node(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let Some(suffix) = name.strip_prefix("event") else {
        return false;
    };
    !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
}

/// Selects only devices whose entire event stream our `EV_KEY` + `EV_REL`
/// uinput mirror can faithfully forward: keyboards and relative mice.
/// Touchpads, clickpads, touchscreens, and tablets (`EV_ABS`) are explicitly
/// skipped so they keep working natively without ever losing absolute motion.
fn is_relevant_input_device(device: &Device) -> bool {
    if device
        .name()
        .is_some_and(|name| name == VIRTUAL_DEVICE_NAME)
    {
        return false;
    }
    let has_abs = device
        .supported_absolute_axes()
        .is_some_and(|axes| axes.iter().next().is_some());
    if has_abs {
        return false;
    }
    let has_rel_pointer = device.supported_relative_axes().is_some_and(|axes| {
        axes.contains(RelativeAxisCode::REL_X) && axes.contains(RelativeAxisCode::REL_Y)
    });
    let has_keyboard = device.supported_keys().is_some_and(|keys| {
        keys.contains(KeyCode::KEY_A)
            && keys.contains(KeyCode::KEY_ENTER)
            && keys.contains(KeyCode::KEY_ESC)
    });
    has_rel_pointer || has_keyboard
}

fn create_private_helper_dir() -> Result<PathBuf, Error> {
    let base_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
        .unwrap_or_else(std::env::temp_dir);
    for _ in 0..16 {
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let candidate = base_dir.join(format!(
            "desktop-windows-helper-{}-{seq}-{nanos}",
            std::process::id()
        ));
        match DirBuilder::new().mode(0o700).create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(platform_error(
                    "creating private input helper directory",
                    err,
                ))
            }
        }
    }
    Err(Error::Platform(
        "could not create a unique private input helper directory".into(),
    ))
}

fn request_elevated_handles(stop: &AtomicBool) -> Result<(OwnedFd, Vec<OwnedFd>), Error> {
    let exe = std::env::current_exe()
        .map_err(|error| platform_error("locating current executable for pkexec helper", error))?;
    let caller_uid = rustix::process::geteuid().as_raw();

    let temp_dir = create_private_helper_dir()?;
    let _cleanup = DirGuard(temp_dir.clone());

    let socket_path = temp_dir.join("helper.sock");
    let listener = UnixListener::bind(&socket_path)
        .map_err(|error| platform_error("binding input helper socket", error))?;
    listener
        .set_nonblocking(true)
        .map_err(|error| platform_error("configuring input helper socket", error))?;

    let mut child = Command::new("pkexec")
        .arg(&exe)
        .arg(HELPER_FLAG)
        .arg(&socket_path)
        .arg(caller_uid.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            platform_error(
                "launching pkexec for outer-window input (install polkit or join the input group)",
                error,
            )
        })?;

    let deadline = Instant::now() + ELEVATION_TIMEOUT;
    let stream = loop {
        if stop.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::Platform(
                "outer-window input authorization cancelled on shutdown".into(),
            ));
        }
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if let Ok(Some(status)) = child.try_wait() {
                    let stderr = child
                        .stderr
                        .take()
                        .and_then(|mut s| {
                            let mut buf = String::new();
                            io::Read::read_to_string(&mut s, &mut buf).ok().map(|_| buf)
                        })
                        .unwrap_or_default();
                    let detail = stderr.trim();
                    return Err(Error::Platform(if detail.is_empty() {
                        format!("outer-window input authorization failed ({status})")
                    } else {
                        format!("outer-window input authorization failed: {detail}")
                    }));
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(Error::Platform(
                        "timed out waiting for outer-window input authorization".into(),
                    ));
                }
                std::thread::sleep(Duration::from_millis(40));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(platform_error("accepting input helper connection", error));
            }
        }
    };

    let peer = socket_peercred(&stream)
        .map_err(|error| platform_error("verifying input helper credentials", error))?;
    if peer.uid.as_raw() != 0 && peer.uid.as_raw() != caller_uid {
        let _ = child.kill();
        let _ = child.wait();
        return Err(Error::Platform(format!(
            "unexpected helper peer uid {}",
            peer.uid.as_raw()
        )));
    }

    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|error| platform_error("setting helper socket timeout", error))?;

    let mut uinput_fd: Option<OwnedFd> = None;
    let mut evdev_fds = Vec::new();
    loop {
        let (kind, mut batch) = recv_fds(&stream)
            .map_err(|error| platform_error("receiving input fds from helper", error))?;
        match kind {
            MSG_UINPUT => {
                if batch.len() != 1 || uinput_fd.is_some() {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(Error::Platform(
                        "input helper sent invalid uinput descriptor batch".into(),
                    ));
                }
                uinput_fd = batch.pop();
            }
            MSG_EVDEV => evdev_fds.append(&mut batch),
            MSG_DONE => break,
            other => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::Platform(format!(
                    "unexpected message kind {other} from input helper"
                )));
            }
        }
    }
    let _ = child.wait();
    let Some(uinput_fd) = uinput_fd else {
        return Err(Error::Platform(
            "input helper did not provide a /dev/uinput descriptor".into(),
        ));
    };
    Ok((uinput_fd, evdev_fds))
}

fn send_fds(stream: &UnixStream, kind: u8, fds: &[BorrowedFd<'_>]) -> io::Result<()> {
    let count = u8::try_from(fds.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many fds in one message"))?;
    let header = [kind, count];
    let iov = [IoSlice::new(&header)];
    let mut cmsg_space = vec![MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(fds.len()))];
    let mut control = SendAncillaryBuffer::new(&mut cmsg_space);
    if !fds.is_empty() && !control.push(SendAncillaryMessage::ScmRights(fds)) {
        return Err(io::Error::other("ancillary buffer too small"));
    }
    sendmsg(stream, &iov, &mut control, SendFlags::NOSIGNAL)
        .map(|_| ())
        .map_err(io::Error::from)
}

fn recv_fds(stream: &UnixStream) -> io::Result<(u8, Vec<OwnedFd>)> {
    let mut header = [0u8; 2];
    let mut iov = [IoSliceMut::new(&mut header)];
    let mut cmsg_space =
        vec![MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_FDS_PER_MSG))];
    let mut control = RecvAncillaryBuffer::new(&mut cmsg_space);
    let received = recvmsg(stream, &mut iov, &mut control, RecvFlags::CMSG_CLOEXEC)
        .map_err(io::Error::from)?;
    let mut fds = Vec::new();
    for message in control.drain() {
        if let RecvAncillaryMessage::ScmRights(iter) = message {
            fds.extend(iter);
        }
    }
    if received.bytes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "input helper disconnected before completion",
        ));
    }
    if received.bytes != header.len() {
        drop(fds);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated header from input helper",
        ));
    }
    if (received.flags.bits() & (libc::MSG_CTRUNC as u32)) != 0 {
        drop(fds);
        return Err(io::Error::other(
            "input helper descriptor transfer was truncated (MSG_CTRUNC)",
        ));
    }
    let expected_count = usize::from(header[1]);
    if fds.len() != expected_count {
        let got = fds.len();
        drop(fds);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("input helper sent {got} fds, expected {expected_count}"),
        ));
    }
    Ok((header[0], fds))
}

struct DirGuard(PathBuf);

impl Drop for DirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_node_filter_accepts_only_numbered_event_devices() {
        assert!(is_event_node(Path::new("/dev/input/event0")));
        assert!(is_event_node(Path::new("/dev/input/event23")));
        assert!(!is_event_node(Path::new("/dev/input/mice")));
        assert!(!is_event_node(Path::new("/dev/input/event")));
        assert!(!is_event_node(Path::new("/dev/input/event1a")));
    }

    #[test]
    fn scm_rights_roundtrips_file_descriptors() {
        let (a, b) = UnixStream::pair().unwrap();
        let memfd = rustix::fs::memfd_create("scm-test", rustix::fs::MemfdFlags::CLOEXEC).unwrap();
        let borrowed = [memfd.as_fd()];
        send_fds(&a, MSG_EVDEV, &borrowed).unwrap();
        send_fds(&a, MSG_DONE, &[]).unwrap();
        let (kind, fds) = recv_fds(&b).unwrap();
        assert_eq!(kind, MSG_EVDEV);
        assert_eq!(fds.len(), 1);
        let (done, empty) = recv_fds(&b).unwrap();
        assert_eq!(done, MSG_DONE);
        assert!(empty.is_empty());
    }

    #[test]
    fn scm_rights_rejects_fd_count_mismatch() {
        let (a, b) = UnixStream::pair().unwrap();
        // Send header claiming 2 fds with 0 fds attached.
        let header = [MSG_EVDEV, 2u8];
        let iov = [IoSlice::new(&header)];
        let mut cmsg_space = [];
        let mut control = SendAncillaryBuffer::new(&mut cmsg_space);
        sendmsg(&a, &iov, &mut control, SendFlags::NOSIGNAL).unwrap();
        let err = recv_fds(&b).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn private_helper_dir_is_mode_0700_and_unique() {
        use std::os::unix::fs::PermissionsExt;
        let dir1 = create_private_helper_dir().unwrap();
        let dir2 = create_private_helper_dir().unwrap();
        let _g1 = DirGuard(dir1.clone());
        let _g2 = DirGuard(dir2.clone());
        assert_ne!(dir1, dir2);
        let mode = fs::metadata(&dir1).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
    }
}
