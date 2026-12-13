//! Unprivileged embedded Wayland compositor hosted inside this process.
//!
//! Applications launched against the session's `WAYLAND_DISPLAY` socket render
//! directly into [`FrameMailbox`]es and receive 3D-projected pointer, scroll,
//! and keyboard input straight from the viewer with no elevated privileges and
//! no interaction with the host desktop compositor.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::Fourcc;
use smithay::backend::egl::{EGLContext, EGLDisplay};
use smithay::backend::renderer::element::surface::{
    render_elements_from_surface_tree, WaylandSurfaceRenderElement,
};
use smithay::backend::renderer::element::Kind;
use smithay::backend::renderer::gles::{GlesRenderbuffer, GlesRenderer};
use smithay::backend::renderer::utils::{
    draw_render_elements, on_commit_buffer_handler, RendererSurfaceStateUserData,
};
use smithay::backend::renderer::{
    Bind, Color32F, ExportMem, Frame, ImportDma, Offscreen, Renderer, TextureMapping,
};
use smithay::desktop::{
    find_popup_root_surface, get_popup_toplevel_coords, PopupKind, PopupManager, Window,
    WindowSurfaceType,
};
use smithay::input::keyboard::{FilterResult, Keycode, XkbConfig};
use smithay::input::pointer::{AxisFrame, ButtonEvent, MotionEvent};
use smithay::input::{Seat, SeatHandler, SeatState};
use smithay::output::{Mode, Output, PhysicalProperties, Subpixel};
use smithay::reexports::calloop::channel::{self, Channel, Event as ChannelEvent, Sender};
use smithay::reexports::calloop::generic::Generic;
use smithay::reexports::calloop::timer::{TimeoutAction, Timer};
use smithay::reexports::calloop::{EventLoop, Interest, Mode as TriggerMode, PostAction};
use smithay::reexports::gbm::Device as GbmDevice;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_server::backend::{ClientData, ClientId, DisconnectReason};
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use smithay::reexports::wayland_server::protocol::wl_shm::Format as ShmFormat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{Display, DisplayHandle, Resource};
use smithay::utils::{
    Buffer as BufferCoords, IsAlive, Logical, Physical, Point, Rectangle, Scale, Serial, Size,
    Transform, SERIAL_COUNTER,
};
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor::{
    self, with_states, CompositorClientState, CompositorHandler, CompositorState,
};
use smithay::wayland::dmabuf::{
    DmabufFeedbackBuilder, DmabufGlobal, DmabufHandler, DmabufState, ImportNotifier,
};
use smithay::wayland::fractional_scale::{
    with_fractional_scale, FractionalScaleHandler, FractionalScaleManagerState,
};
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::selection::data_device::{
    ClientDndGrabHandler, DataDeviceHandler, DataDeviceState, ServerDndGrabHandler,
};
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::shell::xdg::decoration::{XdgDecorationHandler, XdgDecorationState};
use smithay::wayland::shell::xdg::{
    PopupSurface, PositionerState, ToplevelSurface, XdgShellHandler, XdgShellState,
    XdgToplevelSurfaceData,
};
use smithay::wayland::shm::{with_buffer_contents, ShmHandler, ShmState};
use smithay::wayland::socket::ListeningSocketSource;
use smithay::wayland::viewporter::ViewporterState;
use smithay::wayland::xdg_activation::{
    XdgActivationHandler, XdgActivationState, XdgActivationToken, XdgActivationTokenData,
};
use smithay::{
    delegate_compositor, delegate_data_device, delegate_dmabuf, delegate_fractional_scale,
    delegate_output, delegate_seat, delegate_shm, delegate_viewporter, delegate_xdg_activation,
    delegate_xdg_decoration, delegate_xdg_shell,
};

use super::niri::executable_name_for_pid;
use super::{platform_error, RawWindowId};
use crate::capture::{CaptureEnd, FrameMailbox};
use crate::{EmbeddedSessionInfo, Error, PointerButton, WindowId, WindowInfo};

const FRAME_TICK: Duration = Duration::from_millis(16);
const DEFAULT_OUTPUT_SIZE: (i32, i32) = (1920, 1080);
const DEFAULT_REFRESH_MILLIHZ: i32 = 60_000;

static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);
static EMBEDDED: Mutex<Option<EmbeddedSessionHandle>> = Mutex::new(None);

struct EmbeddedSnapshot {
    window_sizes: HashMap<u64, (u32, u32)>,
    focused_window: Option<u64>,
    alive: bool,
}

impl Default for EmbeddedSnapshot {
    fn default() -> Self {
        Self {
            window_sizes: HashMap::new(),
            focused_window: None,
            alive: true,
        }
    }
}

struct EmbeddedSessionHandle {
    info: EmbeddedSessionInfo,
    commands: Sender<CompositorCommand>,
    snapshot: Arc<Mutex<EmbeddedSnapshot>>,
    launched_children: Vec<Child>,
    _worker: JoinHandle<()>,
}

impl EmbeddedSessionHandle {
    fn reap_finished_children(&mut self) {
        self.launched_children
            .retain_mut(|child| !matches!(child.try_wait(), Ok(Some(_)) | Err(_)));
    }
}

impl Drop for EmbeddedSessionHandle {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.info.socket_path);
    }
}

/// Active capture subscription for an embedded window. Dropping it detaches
/// the mailbox without closing the application window.
pub(super) struct EmbeddedCapture {
    id: u64,
    commands: Sender<CompositorCommand>,
}

impl EmbeddedCapture {
    pub(super) fn request_fresh_frame(&self) {
        let _ = self.commands.send(CompositorCommand::RefreshFrame(self.id));
    }

    pub(super) fn is_focused(&self) -> bool {
        focused_window() == Some(self.id)
    }
}

impl Drop for EmbeddedCapture {
    fn drop(&mut self) {
        let _ = self
            .commands
            .send(CompositorCommand::DetachCapture(self.id));
    }
}

enum CompositorCommand {
    ListWindows(mpsc::SyncSender<Vec<WindowInfo>>),
    AttachCapture {
        id: u64,
        mailbox: Arc<FrameMailbox>,
        reply: mpsc::SyncSender<Result<(), Error>>,
    },
    DetachCapture(u64),
    RefreshFrame(u64),
    FocusWindow(Option<u64>),
    PointerMotion {
        id: u64,
        x: f64,
        y: f64,
    },
    PointerLeave,
    PointerButton {
        id: u64,
        x: f64,
        y: f64,
        button: PointerButton,
        pressed: bool,
    },
    PointerAxis {
        id: u64,
        x: f64,
        y: f64,
        dx: f64,
        dy: f64,
        discrete: bool,
    },
    Key {
        evdev_keycode: u32,
        pressed: bool,
    },
}

pub(super) fn start() -> Result<EmbeddedSessionInfo, Error> {
    let mut guard = EMBEDDED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(handle) = guard.as_mut() {
        handle.reap_finished_children();
        let alive = handle
            .snapshot
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .alive;
        if alive {
            return Ok(handle.info.clone());
        }
        *guard = None;
    }
    let handle = spawn_session()?;
    let info = handle.info.clone();
    *guard = Some(handle);
    Ok(info)
}

pub(super) fn info() -> Option<EmbeddedSessionInfo> {
    let mut guard = EMBEDDED.lock().unwrap_or_else(|p| p.into_inner());
    let handle = guard.as_mut()?;
    handle.reap_finished_children();
    let alive = handle
        .snapshot
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .alive;
    if !alive {
        *guard = None;
        return None;
    }
    Some(handle.info.clone())
}

pub(super) fn launch(command: &str) -> Result<u32, Error> {
    let command = command.trim();
    if command.is_empty() {
        return Err(Error::Platform("launch command is empty".into()));
    }
    let info = start()?;
    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .env("WAYLAND_DISPLAY", &info.wayland_display)
        .env("XDG_SESSION_TYPE", "wayland")
        .env_remove("WAYLAND_SOCKET")
        .env_remove("NIRI_SOCKET")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(display) = &info.x11_display {
        cmd.env("DISPLAY", display);
    } else {
        cmd.env_remove("DISPLAY");
    }
    let child = cmd
        .spawn()
        .map_err(|error| platform_error("launching app in embedded Wayland session", error))?;
    let pid = child.id();
    let mut guard = EMBEDDED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(handle) = guard.as_mut() {
        handle.reap_finished_children();
        handle.launched_children.push(child);
    }
    Ok(pid)
}

pub(super) fn list_windows() -> Vec<WindowInfo> {
    let sender = {
        let mut guard = EMBEDDED.lock().unwrap_or_else(|p| p.into_inner());
        let Some(handle) = guard.as_mut() else {
            return Vec::new();
        };
        handle.reap_finished_children();
        handle.commands.clone()
    };
    let (reply, rx) = mpsc::sync_channel(1);
    if sender.send(CompositorCommand::ListWindows(reply)).is_err() {
        return Vec::new();
    }
    rx.recv_timeout(Duration::from_millis(500))
        .unwrap_or_default()
}

pub(super) fn attach_capture(
    id: u64,
    mailbox: Arc<FrameMailbox>,
) -> Result<EmbeddedCapture, Error> {
    let sender = command_sender().ok_or(Error::WindowClosed)?;
    let (reply, rx) = mpsc::sync_channel(1);
    sender
        .send(CompositorCommand::AttachCapture { id, mailbox, reply })
        .map_err(|_| Error::WindowClosed)?;
    rx.recv_timeout(Duration::from_secs(2))
        .map_err(|_| Error::Platform("embedded Wayland session did not respond".into()))??;
    Ok(EmbeddedCapture {
        id,
        commands: sender,
    })
}

pub(super) fn window_size(id: u64) -> Option<(u32, u32)> {
    let snapshot = snapshot_handle()?;
    let guard = snapshot.lock().unwrap_or_else(|p| p.into_inner());
    guard.alive.then(|| guard.window_sizes.get(&id).copied())?
}

pub(super) fn focused_window() -> Option<u64> {
    let snapshot = snapshot_handle()?;
    let guard = snapshot.lock().unwrap_or_else(|p| p.into_inner());
    guard.alive.then_some(guard.focused_window)?
}

pub(super) fn focus_window(id: Option<u64>) {
    if let Some(sender) = command_sender() {
        let _ = sender.send(CompositorCommand::FocusWindow(id));
    }
}

pub(super) fn send_pointer_motion(id: u64, x: f64, y: f64) {
    if let Some(sender) = command_sender() {
        let _ = sender.send(CompositorCommand::PointerMotion { id, x, y });
    }
}

pub(super) fn send_pointer_leave() {
    if let Some(sender) = command_sender() {
        let _ = sender.send(CompositorCommand::PointerLeave);
    }
}

pub(super) fn send_pointer_button(id: u64, x: f64, y: f64, button: PointerButton, pressed: bool) {
    if let Some(sender) = command_sender() {
        let _ = sender.send(CompositorCommand::PointerButton {
            id,
            x,
            y,
            button,
            pressed,
        });
    }
}

pub(super) fn send_pointer_axis(id: u64, x: f64, y: f64, dx: f64, dy: f64, discrete: bool) {
    if let Some(sender) = command_sender() {
        let _ = sender.send(CompositorCommand::PointerAxis {
            id,
            x,
            y,
            dx,
            dy,
            discrete,
        });
    }
}

pub(super) fn send_key(evdev_keycode: u32, pressed: bool) {
    if let Some(sender) = command_sender() {
        let _ = sender.send(CompositorCommand::Key {
            evdev_keycode,
            pressed,
        });
    }
}

fn command_sender() -> Option<Sender<CompositorCommand>> {
    EMBEDDED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .map(|handle| handle.commands.clone())
}

fn snapshot_handle() -> Option<Arc<Mutex<EmbeddedSnapshot>>> {
    EMBEDDED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .map(|handle| Arc::clone(&handle.snapshot))
}

fn spawn_session() -> Result<EmbeddedSessionHandle, Error> {
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
        .ok_or_else(|| Error::Platform("XDG_RUNTIME_DIR is unset or missing".into()))?;
    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let socket_name = format!("spatial-viewer-{}-{seq}", std::process::id());
    let socket_path = runtime_dir.join(&socket_name);
    if socket_path.exists() {
        let _ = std::fs::remove_file(&socket_path);
    }

    let snapshot = Arc::new(Mutex::new(EmbeddedSnapshot::default()));
    let (cmd_tx, cmd_rx) = channel::channel::<CompositorCommand>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<Option<String>, Error>>(1);
    let thread_socket_name = socket_name.clone();
    let thread_snapshot = Arc::clone(&snapshot);

    let worker = thread::Builder::new()
        .name("desktop_windows wayland session".into())
        .spawn(move || run_compositor(thread_socket_name, cmd_rx, thread_snapshot, ready_tx))
        .map_err(|error| platform_error("starting embedded Wayland session thread", error))?;

    let x11_display = ready_rx
        .recv_timeout(Duration::from_secs(5))
        .map_err(|_| Error::Platform("embedded Wayland session exited during startup".into()))??;

    Ok(EmbeddedSessionHandle {
        info: EmbeddedSessionInfo {
            wayland_display: socket_name,
            socket_path,
            x11_display,
        },
        commands: cmd_tx,
        snapshot,
        launched_children: Vec::new(),
        _worker: worker,
    })
}

fn maybe_start_xwayland_satellite(wayland_display: &str) -> (Option<String>, Option<Child>) {
    use std::os::unix::process::CommandExt;

    if std::env::var_os("DESKTOP_WINDOWS_NO_XWAYLAND").is_some() {
        return (None, None);
    }
    let Some(display_num) = find_free_x11_display() else {
        return (None, None);
    };
    let display = format!(":{display_num}");
    let parent_pid = std::process::id() as libc::pid_t;
    let mut cmd = Command::new("xwayland-satellite");
    cmd.arg(&display)
        .env("WAYLAND_DISPLAY", wayland_display)
        .env_remove("WAYLAND_SOCKET")
        .env_remove("DISPLAY")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: `pre_exec` runs between `fork` and `exec` and only invokes
    // async-signal-safe syscalls (`prctl`, `getppid`, `_exit`) so the helper
    // never stays orphaned if the viewer exits or crashes.
    unsafe {
        cmd.pre_exec(move || {
            let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            if libc::getppid() != parent_pid {
                libc::_exit(0);
            }
            Ok(())
        });
    }
    match cmd.spawn() {
        Ok(child) => (Some(display), Some(child)),
        Err(error) => {
            log::debug!("xwayland-satellite unavailable for embedded session: {error}");
            (None, None)
        }
    }
}

fn find_free_x11_display() -> Option<u32> {
    for num in 40..120 {
        let lock = PathBuf::from(format!("/tmp/.X{num}-lock"));
        let sock = PathBuf::from(format!("/tmp/.X11-unix/X{num}"));
        if !lock.exists() && !sock.exists() {
            return Some(num);
        }
    }
    None
}

#[derive(Default)]
struct ClientState {
    compositor_state: CompositorClientState,
}

impl ClientData for ClientState {
    fn initialized(&self, _client_id: ClientId) {}
    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
}

struct EmbeddedWindow {
    id: u64,
    window: Window,
    pid: u32,
    executable_name: Option<String>,
    size: (u32, u32),
    mailbox: Option<Arc<FrameMailbox>>,
    dirty: bool,
}

impl EmbeddedWindow {
    fn title(&self) -> String {
        let Some(toplevel) = self.window.toplevel() else {
            return String::new();
        };
        with_states(toplevel.wl_surface(), |states| {
            let guard = states
                .data_map
                .get::<XdgToplevelSurfaceData>()
                .and_then(|data| data.lock().ok());
            if let Some(attrs) = guard {
                if let Some(title) = attrs.title.as_deref().filter(|t| !t.is_empty()) {
                    return title.to_owned();
                }
                if let Some(app_id) = attrs.app_id.as_deref().filter(|a| !a.is_empty()) {
                    return app_id.to_owned();
                }
            }
            self.executable_name
                .clone()
                .unwrap_or_else(|| format!("Window {}", self.id))
        })
    }

    fn info(&self) -> WindowInfo {
        WindowInfo {
            id: WindowId(RawWindowId::Embedded(self.id)),
            title: self.title(),
            executable_name: self.executable_name.clone(),
            process_id: self.pid,
            width: self.size.0,
            height: self.size.1,
        }
    }
}

struct CompositorStateData {
    display_handle: DisplayHandle,
    started_at: Instant,
    compositor_state: CompositorState,
    xdg_shell_state: XdgShellState,
    _xdg_decoration_state: XdgDecorationState,
    shm_state: ShmState,
    dmabuf_state: DmabufState,
    _dmabuf_global: Option<DmabufGlobal>,
    _output_manager_state: OutputManagerState,
    seat_state: SeatState<Self>,
    data_device_state: DataDeviceState,
    _viewporter_state: ViewporterState,
    _fractional_scale_state: FractionalScaleManagerState,
    xdg_activation_state: XdgActivationState,
    seat: Seat<Self>,
    output: Output,
    popups: PopupManager,
    renderer: Option<GlesRenderer>,
    render_targets: HashMap<(u32, u32), GlesRenderbuffer>,
    next_window_id: u64,
    windows: Vec<EmbeddedWindow>,
    focused_window: Option<u64>,
    snapshot: Arc<Mutex<EmbeddedSnapshot>>,
}

impl CompositorStateData {
    fn sync_snapshot(&self) {
        let mut snap = self.snapshot.lock().unwrap_or_else(|p| p.into_inner());
        snap.window_sizes.clear();
        for win in &self.windows {
            if win.size.0 > 0 && win.size.1 > 0 {
                snap.window_sizes.insert(win.id, win.size);
            }
        }
        snap.focused_window = self.focused_window;
    }
    fn timestamp_ms(&self) -> u32 {
        self.started_at.elapsed().as_millis() as u32
    }

    fn window_by_id(&self, id: u64) -> Option<&EmbeddedWindow> {
        self.windows.iter().find(|w| w.id == id)
    }

    fn window_by_id_mut(&mut self, id: u64) -> Option<&mut EmbeddedWindow> {
        self.windows.iter_mut().find(|w| w.id == id)
    }

    fn window_index_for_surface(&self, surface: &WlSurface) -> Option<usize> {
        // Check direct toplevel match, ancestor subsurface match, or popup root.
        let root = compositor::get_parent(surface)
            .map(|mut parent| {
                while let Some(next) = compositor::get_parent(&parent) {
                    parent = next;
                }
                parent
            })
            .unwrap_or_else(|| surface.clone());

        if let Some(index) = self
            .windows
            .iter()
            .position(|w| w.window.toplevel().is_some_and(|t| t.wl_surface() == &root))
        {
            return Some(index);
        }

        if let Some(popup) = self.popups.find_popup(&root) {
            if let Ok(popup_root) = find_popup_root_surface(&popup) {
                return self.windows.iter().position(|w| {
                    w.window
                        .toplevel()
                        .is_some_and(|t| t.wl_surface() == &popup_root)
                });
            }
        }
        None
    }

    fn prune_dead_windows(&mut self) {
        let mut removed_focused = false;
        self.windows.retain(|entry| {
            let alive = entry.window.alive();
            if !alive {
                if let Some(mailbox) = &entry.mailbox {
                    mailbox.end(CaptureEnd::WindowClosed);
                }
                if self.focused_window == Some(entry.id) {
                    removed_focused = true;
                }
            }
            alive
        });
        if removed_focused {
            self.set_focus(None);
        }
        self.popups.cleanup();
        self.sync_snapshot();
    }

    fn set_focus(&mut self, target: Option<u64>) {
        if self.focused_window == target {
            return;
        }
        if let Some(previous) = self.focused_window {
            if let Some(entry) = self.window_by_id(previous) {
                if let Some(toplevel) = entry.window.toplevel() {
                    toplevel.with_pending_state(|state| {
                        state.states.unset(xdg_toplevel::State::Activated);
                    });
                    toplevel.send_pending_configure();
                }
            }
        }
        self.focused_window = target;
        self.sync_snapshot();
        let focus_surface = target.and_then(|id| {
            let entry = self.window_by_id(id)?;
            let toplevel = entry.window.toplevel()?;
            toplevel.with_pending_state(|state| {
                state.states.set(xdg_toplevel::State::Activated);
            });
            toplevel.send_pending_configure();
            Some(toplevel.wl_surface().clone())
        });
        let serial = SERIAL_COUNTER.next_serial();
        if let Some(keyboard) = self.seat.get_keyboard() {
            keyboard.set_focus(self, focus_surface, serial);
        }
    }

    fn constrain_popup_geometry(
        &self,
        surface: &PopupSurface,
        positioner: PositionerState,
    ) -> Rectangle<i32, Logical> {
        let kind = PopupKind::Xdg(surface.clone());
        let parent_bounds = find_popup_root_surface(&kind)
            .ok()
            .and_then(|root| self.window_index_for_surface(&root))
            .map(|idx| {
                let win_geo = self.windows[idx].window.geometry();
                let size = if win_geo.size.w > 0 && win_geo.size.h > 0 {
                    win_geo.size
                } else {
                    Size::from((
                        self.windows[idx].size.0 as i32,
                        self.windows[idx].size.1 as i32,
                    ))
                };
                // Convert toplevel bounds into the popup's parent-surface local space.
                let parent_offset = get_popup_toplevel_coords(&kind);
                Rectangle::new(Point::from((-parent_offset.x, -parent_offset.y)), size)
            });
        match parent_bounds {
            Some(target) if target.size.w > 0 && target.size.h > 0 => {
                positioner.get_unconstrained_geometry(target)
            }
            _ => positioner.get_geometry(),
        }
    }

    fn pointer_surface_under(
        &self,
        id: u64,
        x: f64,
        y: f64,
    ) -> Option<(WlSurface, Point<f64, Logical>)> {
        let entry = self.window_by_id(id)?;
        let toplevel = entry.window.toplevel()?;
        let root_surface = toplevel.wl_surface();
        let win_geo = entry.window.geometry();
        let lookup = Point::<f64, Logical>::from((
            x + f64::from(win_geo.loc.x),
            y + f64::from(win_geo.loc.y),
        ));
        if let Some((surface, surface_loc)) =
            entry.window.surface_under(lookup, WindowSurfaceType::ALL)
        {
            let origin = Point::<f64, Logical>::from((
                f64::from(surface_loc.x - win_geo.loc.x),
                f64::from(surface_loc.y - win_geo.loc.y),
            ));
            return Some((surface, origin));
        }
        // Fallback when dragging outside the surface's input region: keep
        // coordinates aligned to the root surface.
        Some((
            root_surface.clone(),
            Point::from((-f64::from(win_geo.loc.x), -f64::from(win_geo.loc.y))),
        ))
    }

    fn handle_command(&mut self, command: CompositorCommand) {
        self.prune_dead_windows();
        match command {
            CompositorCommand::ListWindows(reply) => {
                let list = self
                    .windows
                    .iter()
                    .filter(|w| w.size.0 > 0 && w.size.1 > 0)
                    .map(EmbeddedWindow::info)
                    .collect();
                let _ = reply.send(list);
            }
            CompositorCommand::AttachCapture { id, mailbox, reply } => {
                let result = if let Some(entry) = self.window_by_id_mut(id) {
                    entry.mailbox = Some(mailbox);
                    entry.dirty = true;
                    Ok(())
                } else {
                    Err(Error::WindowClosed)
                };
                if result.is_ok() {
                    self.capture_window_if_due(id, true);
                }
                let _ = reply.send(result);
            }
            CompositorCommand::DetachCapture(id) => {
                if let Some(entry) = self.window_by_id_mut(id) {
                    entry.mailbox = None;
                }
            }
            CompositorCommand::RefreshFrame(id) => {
                if let Some(entry) = self.window_by_id_mut(id) {
                    entry.dirty = true;
                }
                self.capture_window_if_due(id, true);
            }
            CompositorCommand::FocusWindow(id) => {
                let valid = id.filter(|id| self.window_by_id(*id).is_some());
                self.set_focus(valid);
            }
            CompositorCommand::PointerMotion { id, x, y } => {
                let under = self.pointer_surface_under(id, x, y);
                let serial = SERIAL_COUNTER.next_serial();
                let time = self.timestamp_ms();
                if let Some(pointer) = self.seat.get_pointer() {
                    pointer.motion(
                        self,
                        under,
                        &MotionEvent {
                            location: Point::from((x, y)),
                            serial,
                            time,
                        },
                    );
                    pointer.frame(self);
                }
            }
            CompositorCommand::PointerLeave => {
                let serial = SERIAL_COUNTER.next_serial();
                let time = self.timestamp_ms();
                if let Some(pointer) = self.seat.get_pointer() {
                    pointer.motion(
                        self,
                        None,
                        &MotionEvent {
                            location: Point::from((0.0, 0.0)),
                            serial,
                            time,
                        },
                    );
                    pointer.frame(self);
                }
            }
            CompositorCommand::PointerButton {
                id,
                x,
                y,
                button,
                pressed,
            } => {
                let under = self.pointer_surface_under(id, x, y);
                let serial = SERIAL_COUNTER.next_serial();
                let time = self.timestamp_ms();
                if pressed {
                    self.set_focus(Some(id));
                }
                if let Some(pointer) = self.seat.get_pointer() {
                    pointer.motion(
                        self,
                        under,
                        &MotionEvent {
                            location: Point::from((x, y)),
                            serial,
                            time,
                        },
                    );
                    pointer.button(
                        self,
                        &ButtonEvent {
                            serial: SERIAL_COUNTER.next_serial(),
                            time,
                            button: evdev_button_code(button),
                            state: if pressed {
                                smithay::backend::input::ButtonState::Pressed
                            } else {
                                smithay::backend::input::ButtonState::Released
                            },
                        },
                    );
                    pointer.frame(self);
                }
            }
            CompositorCommand::PointerAxis {
                id,
                x,
                y,
                dx,
                dy,
                discrete,
            } => {
                let under = self.pointer_surface_under(id, x, y);
                let serial = SERIAL_COUNTER.next_serial();
                let time = self.timestamp_ms();
                if let Some(pointer) = self.seat.get_pointer() {
                    pointer.motion(
                        self,
                        under,
                        &MotionEvent {
                            location: Point::from((x, y)),
                            serial,
                            time,
                        },
                    );
                    let mut frame = AxisFrame::new(time);
                    if discrete {
                        frame = frame
                            .source(smithay::backend::input::AxisSource::Wheel)
                            .value(smithay::backend::input::Axis::Horizontal, dx * 15.0)
                            .value(smithay::backend::input::Axis::Vertical, dy * 15.0)
                            .v120(
                                smithay::backend::input::Axis::Horizontal,
                                (dx * 120.0).round() as i32,
                            )
                            .v120(
                                smithay::backend::input::Axis::Vertical,
                                (dy * 120.0).round() as i32,
                            );
                    } else {
                        frame = frame
                            .source(smithay::backend::input::AxisSource::Continuous)
                            .value(smithay::backend::input::Axis::Horizontal, dx)
                            .value(smithay::backend::input::Axis::Vertical, dy);
                    }
                    pointer.axis(self, frame);
                    pointer.frame(self);
                }
            }
            CompositorCommand::Key {
                evdev_keycode,
                pressed,
            } => {
                let serial = SERIAL_COUNTER.next_serial();
                let time = self.timestamp_ms();
                let state = if pressed {
                    smithay::backend::input::KeyState::Pressed
                } else {
                    smithay::backend::input::KeyState::Released
                };
                if let Some(keyboard) = self.seat.get_keyboard() {
                    // XKB keycodes are Linux evdev keycode + 8.
                    keyboard.input::<(), _>(
                        self,
                        Keycode::new(evdev_keycode + 8),
                        state,
                        serial,
                        time,
                        |_, _, _| FilterResult::Forward,
                    );
                }
            }
        }
    }

    fn tick_frames(&mut self) {
        self.prune_dead_windows();
        let ids: Vec<u64> = self.windows.iter().map(|w| w.id).collect();
        let elapsed = self.started_at.elapsed();
        for id in ids {
            let (should_capture, throttle_refresh) = match self.window_by_id(id) {
                Some(entry) => {
                    let due = entry
                        .mailbox
                        .as_ref()
                        .is_some_and(|mailbox| mailbox.take_throttled_refresh_due());
                    (entry.dirty || due, due)
                }
                None => (false, false),
            };
            if should_capture {
                self.capture_window_if_due(id, throttle_refresh);
            }
            if let Some(entry) = self.window_by_id(id) {
                entry
                    .window
                    .send_frame(&self.output, elapsed, Some(Duration::ZERO), |_, _| {
                        Some(self.output.clone())
                    });
            }
        }
    }

    fn capture_window_if_due(&mut self, id: u64, force: bool) {
        let Some(index) = self.windows.iter().position(|w| w.id == id) else {
            return;
        };
        let Some(mailbox) = self.windows[index].mailbox.clone() else {
            return;
        };
        if !force && !mailbox.admit_frame() {
            return;
        }
        let Some(toplevel) = self.windows[index].window.toplevel().cloned() else {
            return;
        };
        let geo = self.windows[index].window.geometry();
        let (width, height) = if geo.size.w > 0 && geo.size.h > 0 {
            (geo.size.w as u32, geo.size.h as u32)
        } else {
            self.windows[index].size
        };
        if width == 0 || height == 0 {
            return;
        }
        let surface = toplevel.wl_surface().clone();
        let rendered = if self.renderer.is_some() {
            self.render_window_gles(&surface, geo.loc, width, height)
        } else {
            read_shm_surface_rgba(&surface, geo)
        };
        if let Some((w, h, pixels)) = rendered {
            self.windows[index].size = (w, h);
            self.windows[index].dirty = false;
            mailbox.deliver(w, h, pixels);
        }
    }

    fn render_window_gles(
        &mut self,
        root_surface: &WlSurface,
        geo_loc: Point<i32, Logical>,
        width: u32,
        height: u32,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let renderer = self.renderer.as_mut()?;
        let scale = Scale::from(1.0);
        let mut elements: Vec<WaylandSurfaceRenderElement<GlesRenderer>> = Vec::new();

        // Smithay's `PopupManager::popups_for_surface` yields popups in
        // front-to-back order (child submenus before parent popups), which is
        // the exact order `draw_render_elements` expects (first = topmost).
        let popups: Vec<(PopupKind, Point<i32, Logical>)> =
            PopupManager::popups_for_surface(root_surface).collect();
        for (popup, popup_offset) in popups {
            let popup_geo = popup.geometry();
            let loc = Point::<i32, Physical>::from((
                popup_offset.x - popup_geo.loc.x,
                popup_offset.y - popup_geo.loc.y,
            ));
            elements.extend(render_elements_from_surface_tree(
                renderer,
                popup.wl_surface(),
                loc,
                scale,
                1.0,
                Kind::Unspecified,
            ));
        }

        let root_loc = Point::<i32, Physical>::from((-geo_loc.x, -geo_loc.y));
        elements.extend(render_elements_from_surface_tree(
            renderer,
            root_surface,
            root_loc,
            scale,
            1.0,
            Kind::Unspecified,
        ));
        if elements.is_empty() {
            return read_shm_surface_rgba(
                root_surface,
                Rectangle::new(geo_loc, Size::from((width as i32, height as i32))),
            );
        }

        let buf_size = Size::<i32, BufferCoords>::from((width as i32, height as i32));
        let phys_size = Size::<i32, Physical>::from((width as i32, height as i32));
        // Keep the renderbuffer cache bounded so resizes don't leak VRAM.
        if !self.render_targets.contains_key(&(width, height)) {
            if self.render_targets.len() >= 8 {
                self.render_targets.clear();
            }
            let rb = renderer.create_buffer(Fourcc::Abgr8888, buf_size).ok()?;
            self.render_targets.insert((width, height), rb);
        }
        let target_rb = self.render_targets.get_mut(&(width, height))?;
        let mut framebuffer = renderer.bind(target_rb).ok()?;
        let damage = [Rectangle::from_size(phys_size)];
        {
            let mut frame = renderer
                .render(&mut framebuffer, phys_size, Transform::Normal)
                .ok()?;
            frame
                .clear(Color32F::new(0.0, 0.0, 0.0, 0.0), &damage)
                .ok()?;
            draw_render_elements(&mut frame, scale, &elements, &damage).ok()?;
            let _ = frame.finish().ok()?;
        }
        let region = Rectangle::from_size(buf_size);
        let mapping = renderer
            .copy_framebuffer(&framebuffer, region, Fourcc::Abgr8888)
            .ok()?;
        // Smithay's `TextureMapping::flipped()` reports whether the mapped
        // buffer is flipped relative to a lower-left (0, 0) origin — i.e.,
        // `true` is already top-down row order, while `false` is bottom-up.
        let top_down = mapping.flipped();
        let bytes = renderer.map_texture(&mapping).ok()?;
        let row_bytes = width as usize * 4;
        let mut pixels = Vec::with_capacity(row_bytes * height as usize);
        if top_down {
            pixels.extend_from_slice(&bytes[..row_bytes * height as usize]);
        } else {
            for row in (0..height as usize).rev() {
                let start = row * row_bytes;
                pixels.extend_from_slice(&bytes[start..start + row_bytes]);
            }
        }
        Some((width, height, pixels))
    }
}

fn read_shm_surface_rgba(
    surface: &WlSurface,
    crop: Rectangle<i32, Logical>,
) -> Option<(u32, u32, Vec<u8>)> {
    let (width, height, mut out) = read_single_shm_surface_rgba(surface, Some(crop))?;
    // Composite subsurfaces of the root surface on top of the root buffer.
    let root_base = Point::from((-crop.loc.x, -crop.loc.y));
    composite_shm_subsurfaces(
        &mut out,
        width as usize,
        height as usize,
        surface,
        root_base,
    );
    // `PopupManager::popups_for_surface` yields front-to-back; paint back-to-front
    // so child submenus draw over their parent popup.
    let popups: Vec<(PopupKind, Point<i32, Logical>)> =
        PopupManager::popups_for_surface(surface).collect();
    for (popup, popup_offset) in popups.into_iter().rev() {
        let popup_geo = popup.geometry();
        let base = Point::from((
            popup_offset.x - popup_geo.loc.x,
            popup_offset.y - popup_geo.loc.y,
        ));
        composite_shm_surface_tree(
            &mut out,
            width as usize,
            height as usize,
            popup.wl_surface(),
            base,
        );
    }
    Some((width, height, out))
}

fn composite_shm_subsurfaces(
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    root: &WlSurface,
    base_loc: Point<i32, Logical>,
) {
    // `with_surface_tree_upward` traverses bottom-to-top (painter's order).
    // Smithay passes the parent's accumulated location to `processor`, so
    // each subsurface adds its own `SubsurfaceCachedState::location` before
    // blitting.
    compositor::with_surface_tree_upward(
        root,
        base_loc,
        |surf, states, loc| {
            let mut next = *loc;
            if surf != root {
                let mut guard = states
                    .cached_state
                    .get::<compositor::SubsurfaceCachedState>();
                let sub = guard.current();
                next.x += sub.location.x;
                next.y += sub.location.y;
            }
            compositor::TraversalAction::DoChildren(next)
        },
        |surf, states, parent_loc| {
            if surf == root {
                return;
            }
            let mut pos = *parent_loc;
            {
                let mut guard = states
                    .cached_state
                    .get::<compositor::SubsurfaceCachedState>();
                let sub = guard.current();
                pos.x += sub.location.x;
                pos.y += sub.location.y;
            }
            if let Some((sw, sh, pixels)) = read_shm_from_surface_data(states, None) {
                blit_rgba_over(
                    dst,
                    dst_w,
                    dst_h,
                    &pixels,
                    sw as usize,
                    sh as usize,
                    pos.x,
                    pos.y,
                );
            }
        },
        |_, _, _| true,
    );
}

fn composite_shm_surface_tree(
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    root: &WlSurface,
    base_loc: Point<i32, Logical>,
) {
    compositor::with_surface_tree_upward(
        root,
        base_loc,
        |surf, states, loc| {
            let mut next = *loc;
            if surf != root {
                let mut guard = states
                    .cached_state
                    .get::<compositor::SubsurfaceCachedState>();
                let sub = guard.current();
                next.x += sub.location.x;
                next.y += sub.location.y;
            }
            compositor::TraversalAction::DoChildren(next)
        },
        |surf, states, parent_loc| {
            let mut pos = *parent_loc;
            if surf != root {
                let mut guard = states
                    .cached_state
                    .get::<compositor::SubsurfaceCachedState>();
                let sub = guard.current();
                pos.x += sub.location.x;
                pos.y += sub.location.y;
            }
            if let Some((sw, sh, pixels)) = read_shm_from_surface_data(states, None) {
                blit_rgba_over(
                    dst,
                    dst_w,
                    dst_h,
                    &pixels,
                    sw as usize,
                    sh as usize,
                    pos.x,
                    pos.y,
                );
            }
        },
        |_, _, _| true,
    );
}

fn read_single_shm_surface_rgba(
    surface: &WlSurface,
    crop: Option<Rectangle<i32, Logical>>,
) -> Option<(u32, u32, Vec<u8>)> {
    with_states(surface, |states| read_shm_from_surface_data(states, crop))
}

fn read_shm_from_surface_data(
    states: &compositor::SurfaceData,
    crop: Option<Rectangle<i32, Logical>>,
) -> Option<(u32, u32, Vec<u8>)> {
    let surface_state = states.data_map.get::<RendererSurfaceStateUserData>()?;
    let guard = surface_state.lock().ok()?;
    let buffer = guard.buffer()?;
    with_buffer_contents(buffer, |ptr, len, spec| {
        if spec.width <= 0 || spec.height <= 0 || spec.stride <= 0 {
            return None;
        }
        let buf_w = spec.width as usize;
        let buf_h = spec.height as usize;
        let stride = spec.stride as usize;
        let offset = spec.offset.max(0) as usize;
        let row_min = buf_w.checked_mul(4)?;
        if stride < row_min {
            return None;
        }
        let needed = offset.checked_add(stride.checked_mul(buf_h)?)?;
        if needed > len {
            return None;
        }
        let (x0, y0, width, height) = match crop {
            Some(crop)
                if crop.size.w > 0
                    && crop.size.h > 0
                    && (crop.loc.x.max(0) as usize).checked_add(crop.size.w as usize)? <= buf_w
                    && (crop.loc.y.max(0) as usize).checked_add(crop.size.h as usize)? <= buf_h =>
            {
                (
                    crop.loc.x.max(0) as usize,
                    crop.loc.y.max(0) as usize,
                    crop.size.w as usize,
                    crop.size.h as usize,
                )
            }
            _ => (0, 0, buf_w, buf_h),
        };
        // Copy each row out of client-writable shm via raw pointer reads
        // (never forming a Rust `&[u8]` over shared memory the client can
        // mutate concurrently, avoiding Rust aliasing UB).
        let row_bytes = width.checked_mul(4)?;
        let mut row_copy = vec![0u8; row_bytes];
        let mut out = vec![0u8; row_bytes.checked_mul(height)?];
        for y in 0..height {
            let src_off = offset + (y0 + y) * stride + x0 * 4;
            // SAFETY: `offset + stride * buf_h <= len`, `y0 + y < buf_h`,
            // and `x0 * 4 + row_bytes <= buf_w * 4 <= stride`, so every
            // byte in `[src_off, src_off + row_bytes)` lies inside the
            // SIGBUS-guarded shm mapping provided by `with_buffer_contents`.
            // Reading via `ptr::read_volatile` avoids creating a Rust `&[u8]`
            // reference over client-mutable shared memory.
            unsafe {
                let src_ptr = ptr.add(src_off);
                for (i, dst_byte) in row_copy.iter_mut().enumerate() {
                    *dst_byte = std::ptr::read_volatile(src_ptr.add(i));
                }
            }
            let dst = &mut out[y * row_bytes..(y + 1) * row_bytes];
            match spec.format {
                ShmFormat::Argb8888 => {
                    for (s, d) in row_copy
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                    {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                        d[3] = s[3];
                    }
                }
                ShmFormat::Xrgb8888 => {
                    for (s, d) in row_copy
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                    {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                        d[3] = 255;
                    }
                }
                ShmFormat::Abgr8888 => {
                    dst.copy_from_slice(&row_copy);
                }
                ShmFormat::Xbgr8888 => {
                    for (s, d) in row_copy
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                    {
                        d[0] = s[0];
                        d[1] = s[1];
                        d[2] = s[2];
                        d[3] = 255;
                    }
                }
                _ => return None,
            }
        }
        Some((width as u32, height as u32, out))
    })
    .ok()
    .flatten()
}

#[allow(clippy::too_many_arguments)]
fn blit_rgba_over(
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_x0: i32,
    dst_y0: i32,
) {
    for sy in 0..src_h {
        let dy = dst_y0 + sy as i32;
        if dy < 0 || dy as usize >= dst_h {
            continue;
        }
        for sx in 0..src_w {
            let dx = dst_x0 + sx as i32;
            if dx < 0 || dx as usize >= dst_w {
                continue;
            }
            let s_off = (sy * src_w + sx) * 4;
            let d_off = (dy as usize * dst_w + dx as usize) * 4;
            let sa = src[s_off + 3] as u32;
            if sa == 255 {
                dst[d_off..d_off + 4].copy_from_slice(&src[s_off..s_off + 4]);
            } else if sa > 0 {
                let inv = 255 - sa;
                for c in 0..3 {
                    // Wayland shm Argb/Abgr buffers are premultiplied.
                    let blended =
                        (src[s_off + c] as u32) + (dst[d_off + c] as u32 * inv + 127) / 255;
                    dst[d_off + c] = blended.min(255) as u8;
                }
                let out_a = sa + (dst[d_off + 3] as u32 * inv + 127) / 255;
                dst[d_off + 3] = out_a.min(255) as u8;
            }
        }
    }
}

fn init_headless_gles_renderer() -> Option<(GlesRenderer, PathBuf)> {
    if std::env::var_os("DESKTOP_WINDOWS_FORCE_SHM").is_some() {
        return None;
    }
    let dri = PathBuf::from("/dev/dri");
    let mut nodes: Vec<PathBuf> = std::fs::read_dir(&dri)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("renderD"))
        })
        .collect();
    nodes.sort();
    for node in nodes {
        let Ok(file) = OpenOptions::new().read(true).write(true).open(&node) else {
            continue;
        };
        let Ok(gbm) = GbmDevice::new(OwnedFd::from(file)) else {
            continue;
        };
        let Ok(egl_display) = (unsafe { EGLDisplay::new(gbm) }) else {
            continue;
        };
        let Ok(egl_context) = EGLContext::new(&egl_display) else {
            continue;
        };
        let Ok(renderer) = (unsafe { GlesRenderer::new(egl_context) }) else {
            continue;
        };
        log::info!(
            "embedded Wayland session initialized GLES/dmabuf renderer on {}",
            node.display()
        );
        return Some((renderer, node));
    }
    log::info!("embedded Wayland session falling back to wl_shm software capture");
    None
}

fn run_compositor(
    socket_name: String,
    cmd_rx: Channel<CompositorCommand>,
    snapshot: Arc<Mutex<EmbeddedSnapshot>>,
    ready: mpsc::SyncSender<Result<Option<String>, Error>>,
) {
    struct AliveGuard(Arc<Mutex<EmbeddedSnapshot>>);
    impl Drop for AliveGuard {
        fn drop(&mut self) {
            self.0.lock().unwrap_or_else(|p| p.into_inner()).alive = false;
        }
    }
    let _alive_guard = AliveGuard(Arc::clone(&snapshot));
    let mut event_loop: EventLoop<CompositorStateData> = match EventLoop::try_new() {
        Ok(el) => el,
        Err(error) => {
            let _ = ready.send(Err(platform_error(
                "creating embedded Wayland event loop",
                error,
            )));
            return;
        }
    };
    let mut display: Display<CompositorStateData> = match Display::new() {
        Ok(display) => display,
        Err(error) => {
            let _ = ready.send(Err(platform_error(
                "creating embedded Wayland display",
                error,
            )));
            return;
        }
    };
    let dh = display.handle();

    let socket_source = match ListeningSocketSource::with_name(&socket_name) {
        Ok(source) => source,
        Err(error) => {
            let _ = ready.send(Err(platform_error(
                "binding embedded Wayland socket",
                error,
            )));
            return;
        }
    };

    let compositor_state = CompositorState::new::<CompositorStateData>(&dh);
    let xdg_shell_state = XdgShellState::new::<CompositorStateData>(&dh);
    let xdg_decoration_state = XdgDecorationState::new::<CompositorStateData>(&dh);
    let shm_state =
        ShmState::new::<CompositorStateData>(&dh, vec![ShmFormat::Xbgr8888, ShmFormat::Abgr8888]);
    let mut dmabuf_state = DmabufState::new();
    let output_manager_state = OutputManagerState::new_with_xdg_output::<CompositorStateData>(&dh);
    let mut seat_state = SeatState::new();
    let data_device_state = DataDeviceState::new::<CompositorStateData>(&dh);
    let viewporter_state = ViewporterState::new::<CompositorStateData>(&dh);
    let fractional_scale_state = FractionalScaleManagerState::new::<CompositorStateData>(&dh);
    let xdg_activation_state = XdgActivationState::new::<CompositorStateData>(&dh);

    let mut seat = seat_state.new_wl_seat(&dh, "seat0");
    if let Err(error) = seat.add_keyboard(XkbConfig::default(), 200, 25) {
        log::warn!("embedded session could not initialize keyboard layout: {error}");
    }
    seat.add_pointer();

    let output = Output::new(
        "embedded-0".into(),
        PhysicalProperties {
            size: (0, 0).into(),
            subpixel: Subpixel::Unknown,
            make: "SpatialViewer".into(),
            model: "Virtual".into(),
        },
    );
    let mode = Mode {
        size: DEFAULT_OUTPUT_SIZE.into(),
        refresh: DEFAULT_REFRESH_MILLIHZ,
    };
    output.change_current_state(
        Some(mode),
        Some(Transform::Normal),
        None,
        Some((0, 0).into()),
    );
    output.set_preferred(mode);
    output.create_global::<CompositorStateData>(&dh);

    let (renderer, dmabuf_global) = match init_headless_gles_renderer() {
        Some((renderer, render_node)) => {
            let dmabuf_formats = renderer.dmabuf_formats();
            let global = match drm::node::DrmNode::from_path(&render_node)
                .ok()
                .and_then(|node| {
                    DmabufFeedbackBuilder::new(node.dev_id(), dmabuf_formats.clone())
                        .build()
                        .ok()
                }) {
                Some(feedback) => dmabuf_state
                    .create_global_with_default_feedback::<CompositorStateData>(&dh, &feedback),
                None => dmabuf_state.create_global::<CompositorStateData>(&dh, dmabuf_formats),
            };
            (Some(renderer), Some(global))
        }
        None => (None, None),
    };

    let mut state = CompositorStateData {
        display_handle: dh.clone(),
        started_at: Instant::now(),
        compositor_state,
        xdg_shell_state,
        _xdg_decoration_state: xdg_decoration_state,
        shm_state,
        dmabuf_state,
        _dmabuf_global: dmabuf_global,
        _output_manager_state: output_manager_state,
        seat_state,
        data_device_state,
        _viewporter_state: viewporter_state,
        _fractional_scale_state: fractional_scale_state,
        xdg_activation_state,
        seat,
        output,
        popups: PopupManager::default(),
        renderer,
        render_targets: HashMap::new(),
        next_window_id: 1,
        windows: Vec::new(),
        focused_window: None,
        snapshot,
    };

    let loop_handle = event_loop.handle();
    if let Err(error) =
        loop_handle.insert_source(socket_source, move |stream: UnixStream, _, state| {
            if let Err(error) = state
                .display_handle
                .insert_client(stream, Arc::new(ClientState::default()))
            {
                log::debug!("embedded session rejected client: {error}");
            }
        })
    {
        let _ = ready.send(Err(platform_error(
            "registering embedded Wayland socket",
            error,
        )));
        return;
    }

    if let Err(error) = loop_handle.insert_source(cmd_rx, |event, _, state| {
        if let ChannelEvent::Msg(command) = event {
            state.handle_command(command);
        }
    }) {
        let _ = ready.send(Err(platform_error(
            "registering embedded session command channel",
            error,
        )));
        return;
    }

    if let Err(error) =
        loop_handle.insert_source(Timer::from_duration(FRAME_TICK), |_, _, state| {
            state.tick_frames();
            TimeoutAction::ToDuration(FRAME_TICK)
        })
    {
        let _ = ready.send(Err(platform_error(
            "registering embedded session frame timer",
            error,
        )));
        return;
    }

    let display_fd = match display.backend().poll_fd().try_clone_to_owned() {
        Ok(fd) => fd,
        Err(error) => {
            let _ = ready.send(Err(platform_error(
                "cloning embedded Wayland poll fd",
                error,
            )));
            return;
        }
    };
    if let Err(error) = loop_handle.insert_source(
        Generic::new(display_fd, Interest::READ, TriggerMode::Level),
        |_, _, _| Ok(PostAction::Continue),
    ) {
        let _ = ready.send(Err(platform_error(
            "registering embedded Wayland display fd",
            error,
        )));
        return;
    }

    // Spawn xwayland-satellite from the long-lived compositor thread so
    // `PR_SET_PDEATHSIG` tracks this thread's lifetime instead of a transient
    // caller/Bevy worker thread.
    let (x11_display, mut xwayland_child) = maybe_start_xwayland_satellite(&socket_name);
    if ready.send(Ok(x11_display)).is_err() {
        if let Some(mut child) = xwayland_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        return;
    }

    loop {
        if let Err(error) = display.dispatch_clients(&mut state) {
            log::warn!("embedded Wayland dispatch error: {error}");
            break;
        }
        let _ = display.flush_clients();
        if let Err(error) = event_loop.dispatch(Some(FRAME_TICK), &mut state) {
            log::warn!("embedded Wayland event loop error: {error}");
            break;
        }
    }
    if let Some(mut child) = xwayland_child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn evdev_button_code(button: PointerButton) -> u32 {
    match button {
        PointerButton::Primary => 0x110,   // BTN_LEFT
        PointerButton::Secondary => 0x111, // BTN_RIGHT
        PointerButton::Middle => 0x112,    // BTN_MIDDLE
        PointerButton::Back => 0x113,      // BTN_SIDE
        PointerButton::Forward => 0x114,   // BTN_EXTRA
    }
}

impl CompositorHandler for CompositorStateData {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(
        &self,
        client: &'a smithay::reexports::wayland_server::Client,
    ) -> &'a CompositorClientState {
        &client.get_data::<ClientState>().unwrap().compositor_state
    }

    fn commit(&mut self, surface: &WlSurface) {
        on_commit_buffer_handler::<Self>(surface);
        self.popups.commit(surface);

        // Send initial configure if a toplevel committed before being configured.
        let mut matched_id = None;
        if let Some(index) = self.window_index_for_surface(surface) {
            self.windows[index].window.on_commit();
            let geo = self.windows[index].window.geometry();
            let root = self.windows[index]
                .window
                .toplevel()
                .map(|t| t.wl_surface().clone());
            if geo.size.w > 0 && geo.size.h > 0 {
                self.windows[index].size = (geo.size.w as u32, geo.size.h as u32);
            } else if let Some((w, h)) = root.as_ref().and_then(shm_surface_size) {
                self.windows[index].size = (w, h);
            }
            if let Some(toplevel) = self.windows[index].window.toplevel() {
                if !toplevel.is_initial_configure_sent() {
                    toplevel.send_configure();
                }
            }
            self.windows[index].dirty = true;
            self.sync_snapshot();
            matched_id = Some(self.windows[index].id);
        }

        if let Some(id) = matched_id {
            self.capture_window_if_due(id, false);
        }
    }
}

fn shm_surface_size(surface: &WlSurface) -> Option<(u32, u32)> {
    with_states(surface, |states| {
        let surface_state = states.data_map.get::<RendererSurfaceStateUserData>()?;
        let guard = surface_state.lock().ok()?;
        let buffer = guard.buffer()?;
        with_buffer_contents(buffer, |_, _, spec| {
            (spec.width > 0 && spec.height > 0).then_some((spec.width as u32, spec.height as u32))
        })
        .ok()
        .flatten()
    })
}

impl BufferHandler for CompositorStateData {
    fn buffer_destroyed(&mut self, _buffer: &WlBuffer) {}
}

impl ShmHandler for CompositorStateData {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl DmabufHandler for CompositorStateData {
    fn dmabuf_state(&mut self) -> &mut DmabufState {
        &mut self.dmabuf_state
    }

    fn dmabuf_imported(
        &mut self,
        _global: &DmabufGlobal,
        dmabuf: Dmabuf,
        notifier: ImportNotifier,
    ) {
        let ok = self
            .renderer
            .as_mut()
            .is_some_and(|renderer| renderer.import_dmabuf(&dmabuf, None).is_ok());
        if ok {
            let _ = notifier.successful::<Self>();
        } else {
            notifier.failed();
        }
    }
}

impl XdgShellHandler for CompositorStateData {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        let wl_surface = surface.wl_surface().clone();
        let pid = wl_surface
            .client()
            .and_then(|client| client.get_credentials(&self.display_handle).ok())
            .and_then(|creds| u32::try_from(creds.pid).ok())
            .unwrap_or(0);
        let executable_name = (pid != 0).then(|| executable_name_for_pid(pid)).flatten();

        surface.with_pending_state(|state| {
            state.size = None;
            state.decoration_mode = Some(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        });
        surface.send_configure();
        self.output.enter(&wl_surface);

        let id = self.next_window_id;
        self.next_window_id += 1;
        let window = Window::new_wayland_window(surface);
        self.windows.push(EmbeddedWindow {
            id,
            window,
            pid,
            executable_name,
            size: (0, 0),
            mailbox: None,
            dirty: true,
        });
    }

    fn new_popup(&mut self, surface: PopupSurface, positioner: PositionerState) {
        let rect = self.constrain_popup_geometry(&surface, positioner);
        surface.with_pending_state(|state| {
            state.geometry = rect;
        });
        if let Err(error) = self.popups.track_popup(PopupKind::Xdg(surface.clone())) {
            log::debug!("could not track embedded popup: {error}");
        }
        let _ = surface.send_configure();
    }

    fn reposition_request(
        &mut self,
        surface: PopupSurface,
        positioner: PositionerState,
        token: u32,
    ) {
        let rect = self.constrain_popup_geometry(&surface, positioner);
        surface.with_pending_state(|state| {
            state.geometry = rect;
        });
        surface.send_repositioned(token);
    }

    fn grab(&mut self, _surface: PopupSurface, _seat: WlSeat, _serial: Serial) {}

    fn toplevel_destroyed(&mut self, _surface: ToplevelSurface) {
        self.prune_dead_windows();
    }

    fn popup_destroyed(&mut self, _surface: PopupSurface) {
        self.popups.cleanup();
    }
}

impl XdgDecorationHandler for CompositorStateData {
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        });
        toplevel.send_pending_configure();
    }

    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: zxdg_toplevel_decoration_v1::Mode) {
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(mode);
        });
        toplevel.send_pending_configure();
    }

    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        });
        toplevel.send_pending_configure();
    }
}

impl FractionalScaleHandler for CompositorStateData {
    fn new_fractional_scale(&mut self, surface: WlSurface) {
        with_states(&surface, |states| {
            with_fractional_scale(states, |scale| {
                scale.set_preferred_scale(1.0);
            });
        });
    }
}

impl XdgActivationHandler for CompositorStateData {
    fn activation_state(&mut self) -> &mut XdgActivationState {
        &mut self.xdg_activation_state
    }

    fn request_activation(
        &mut self,
        _token: XdgActivationToken,
        _token_data: XdgActivationTokenData,
        _surface: WlSurface,
    ) {
        // Keyboard focus in the embedded session is owned strictly by 3D
        // window interaction (`Passthrough`), so background clients cannot
        // silently steal focus out of sync with the viewer's focus state.
    }
}

impl SeatHandler for CompositorStateData {
    type KeyboardFocus = WlSurface;
    type PointerFocus = WlSurface;
    type TouchFocus = WlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }
}

impl SelectionHandler for CompositorStateData {
    type SelectionUserData = ();
}

impl ClientDndGrabHandler for CompositorStateData {}
impl ServerDndGrabHandler for CompositorStateData {}

impl DataDeviceHandler for CompositorStateData {
    fn data_device_state(&self) -> &DataDeviceState {
        &self.data_device_state
    }
}

impl smithay::wayland::output::OutputHandler for CompositorStateData {}

delegate_compositor!(CompositorStateData);
delegate_shm!(CompositorStateData);
delegate_dmabuf!(CompositorStateData);
delegate_output!(CompositorStateData);
delegate_seat!(CompositorStateData);
delegate_data_device!(CompositorStateData);
delegate_xdg_shell!(CompositorStateData);
delegate_xdg_decoration!(CompositorStateData);
delegate_viewporter!(CompositorStateData);
delegate_fractional_scale!(CompositorStateData);
delegate_xdg_activation!(CompositorStateData);

// Ensure helper function stays referenced even when no popups exist.
#[allow(dead_code)]
fn _popup_coords_check(popup: &PopupKind) -> Point<i32, Logical> {
    get_popup_toplevel_coords(popup)
}
