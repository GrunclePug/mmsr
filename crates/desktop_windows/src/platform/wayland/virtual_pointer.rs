//! Wayland `zwlr_virtual_pointer_manager_v1` client that routes absolute
//! pointer motion, clicks, and wheel events onto named outputs (both the
//! off-screen staging virtual output and the host monitor for cursor return).
//!
//! All synchronization after initial connection uses bounded deadlines so a
//! stalled compositor can never freeze the evdev grab worker indefinitely.

use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use wayland_client::protocol::{wl_callback, wl_output, wl_pointer, wl_registry, wl_seat};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1, zwlr_virtual_pointer_v1,
};

use super::{connect, platform_error};
use crate::{Error, PointerButton};

const DEFAULT_SYNC_TIMEOUT: Duration = Duration::from_millis(250);

/// Distinguishes a transient compositor sync timeout (retryable) from a fatal
/// Wayland connection error (requires releasing grabs and stopping the worker).
#[derive(Debug)]
pub(super) enum VirtualPointerError {
    TimedOut,
    Disconnected(Error),
}

impl From<Error> for VirtualPointerError {
    fn from(error: Error) -> Self {
        Self::Disconnected(error)
    }
}

impl std::fmt::Display for VirtualPointerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimedOut => write!(f, "timed out waiting for Wayland compositor roundtrip"),
            Self::Disconnected(err) => write!(f, "{err}"),
        }
    }
}

pub(super) struct VirtualPointerClient {
    connection: Connection,
    queue: EventQueue<State>,
    state: State,
    started_at: Instant,
    next_sync_seq: u64,
}

struct State {
    seat: Option<wl_seat::WlSeat>,
    manager: Option<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1>,
    outputs_by_global: HashMap<u32, OutputEntry>,
    output_names: HashMap<String, u32>,
    pointers_by_output: HashMap<String, zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1>,
    default_pointer: Option<zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1>,
    completed_sync: u64,
}

struct OutputEntry {
    output: wl_output::WlOutput,
    name: Option<String>,
}

impl VirtualPointerClient {
    pub(super) fn connect() -> Result<Self, Error> {
        let connection = connect()?;
        let display = connection.display();
        let queue = connection.new_event_queue();
        let qh = queue.handle();
        let _registry = display.get_registry(&qh, ());
        let state = State {
            seat: None,
            manager: None,
            outputs_by_global: HashMap::new(),
            output_names: HashMap::new(),
            pointers_by_output: HashMap::new(),
            default_pointer: None,
            completed_sync: 0,
        };
        let mut client = Self {
            connection,
            queue,
            state,
            started_at: Instant::now(),
            next_sync_seq: 1,
        };
        client
            .sync_timeout(Duration::from_secs(2))
            .map_err(|err| Error::Platform(err.to_string()))?;
        // A second roundtrip delivers wl_output::name events for bound outputs.
        client
            .sync_timeout(Duration::from_secs(2))
            .map_err(|err| Error::Platform(err.to_string()))?;
        if client.state.manager.is_none() || client.state.seat.is_none() {
            return Err(Error::UnsupportedFeature(
                "compositor does not expose zwlr_virtual_pointer_manager_v1",
            ));
        }
        Ok(client)
    }

    /// Performs a bounded Wayland roundtrip (`wl_display.sync`) so a stalled
    /// compositor can never block the evdev grab worker indefinitely.
    pub(super) fn sync_timeout(&mut self, timeout: Duration) -> Result<(), VirtualPointerError> {
        self.queue
            .dispatch_pending(&mut self.state)
            .map_err(|error| platform_error("dispatching Wayland virtual pointer queue", error))?;
        let seq = self.next_sync_seq;
        self.next_sync_seq = self.next_sync_seq.wrapping_add(1).max(1);
        let qh = self.queue.handle();
        let _cb = self.connection.display().sync(&qh, seq);
        self.connection.flush().map_err(|error| {
            platform_error("flushing Wayland virtual pointer connection", error)
        })?;

        let deadline = Instant::now() + timeout;
        while self.state.completed_sync < seq {
            self.queue
                .dispatch_pending(&mut self.state)
                .map_err(|error| {
                    platform_error("dispatching Wayland virtual pointer queue", error)
                })?;
            if self.state.completed_sync >= seq {
                break;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Err(VirtualPointerError::TimedOut);
            };
            if let Some(guard) = self.queue.prepare_read() {
                let fd = guard.connection_fd().as_raw_fd();
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let timeout_ms = remaining.as_millis().min(i32::MAX as u128) as i32;
                let ready = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
                if ready < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(
                        platform_error("polling Wayland virtual pointer socket", err).into(),
                    );
                }
                if ready == 0 {
                    return Err(VirtualPointerError::TimedOut);
                }
                if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
                    && (pfd.revents & libc::POLLIN) == 0
                {
                    return Err(VirtualPointerError::Disconnected(Error::Platform(
                        "Wayland compositor disconnected from virtual pointer".into(),
                    )));
                }
                guard.read().map_err(|error| {
                    platform_error("reading Wayland virtual pointer events", error)
                })?;
            }
        }
        Ok(())
    }

    pub(super) fn has_output(&mut self, output_name: &str) -> Result<bool, VirtualPointerError> {
        if self.state.output_names.contains_key(output_name) {
            return Ok(true);
        }
        match self.sync_timeout(DEFAULT_SYNC_TIMEOUT) {
            Ok(()) => {}
            Err(VirtualPointerError::TimedOut) => return Ok(false),
            Err(err) => return Err(err),
        }
        if self.state.output_names.contains_key(output_name) {
            return Ok(true);
        }
        // A newly created virtual output sends `wl_registry.global` in the
        // first sync and `wl_output.name` in the second.
        match self.sync_timeout(DEFAULT_SYNC_TIMEOUT) {
            Ok(()) => Ok(self.state.output_names.contains_key(output_name)),
            Err(VirtualPointerError::TimedOut) => Ok(false),
            Err(err) => Err(err),
        }
    }

    fn time_ms(&self) -> u32 {
        self.started_at.elapsed().as_millis() as u32
    }

    fn pointer_for_output(
        &mut self,
        output_name: Option<&str>,
    ) -> Result<Option<zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1>, VirtualPointerError> {
        self.queue
            .dispatch_pending(&mut self.state)
            .map_err(|error| platform_error("dispatching Wayland virtual pointer queue", error))?;
        if let Some(name) = output_name {
            if let Some(vp) = self.state.pointers_by_output.get(name) {
                return Ok(Some(vp.clone()));
            }
            if !self.state.output_names.contains_key(name) {
                let _ = self.has_output(name)?;
            }
            if let Some(&global_id) = self.state.output_names.get(name) {
                if let (Some(manager), Some(seat), Some(entry)) = (
                    self.state.manager.as_ref(),
                    self.state.seat.as_ref(),
                    self.state.outputs_by_global.get(&global_id),
                ) {
                    let qh = self.queue.handle();
                    let vp = manager.create_virtual_pointer_with_output(
                        Some(seat),
                        Some(&entry.output),
                        &qh,
                        (),
                    );
                    self.state
                        .pointers_by_output
                        .insert(name.to_owned(), vp.clone());
                    return Ok(Some(vp));
                }
            }
            // A named output was explicitly requested and is not available:
            // never silently fall back to the default pointer on the wrong monitor.
            return Ok(None);
        }
        if let Some(vp) = &self.state.default_pointer {
            return Ok(Some(vp.clone()));
        }
        let (Some(manager), Some(seat)) = (self.state.manager.as_ref(), self.state.seat.as_ref())
        else {
            return Ok(None);
        };
        let qh = self.queue.handle();
        let vp = manager.create_virtual_pointer(Some(seat), &qh, ());
        self.state.default_pointer = Some(vp.clone());
        Ok(Some(vp))
    }

    /// Moves the pointer to logical `(x, y)` on `output_name` whose logical
    /// extent is `(width, height)`. Uses sub-pixel precision (`* 256` extent)
    /// so pointer placement is accurate to fractions of a pixel.
    pub(super) fn motion_absolute(
        &mut self,
        output_name: Option<&str>,
        x: f64,
        y: f64,
        width: u32,
        height: u32,
    ) -> Result<bool, VirtualPointerError> {
        if width == 0 || height == 0 {
            return Ok(false);
        }
        let Some(vp) = self.pointer_for_output(output_name)? else {
            return Ok(false);
        };
        let scale = 256.0;
        let x_extent = width.saturating_mul(256).max(1);
        let y_extent = height.saturating_mul(256).max(1);
        let px = (x * scale).round().clamp(0.0, f64::from(x_extent - 1)) as u32;
        let py = (y * scale).round().clamp(0.0, f64::from(y_extent - 1)) as u32;
        vp.motion_absolute(self.time_ms(), px, py, x_extent, y_extent);
        vp.frame();
        self.connection
            .flush()
            .map_err(|error| platform_error("flushing virtual pointer motion", error))?;
        Ok(true)
    }

    pub(super) fn button(
        &mut self,
        output_name: Option<&str>,
        button: PointerButton,
        pressed: bool,
    ) -> Result<bool, VirtualPointerError> {
        let Some(vp) = self.pointer_for_output(output_name)? else {
            return Ok(false);
        };
        let state = if pressed {
            wl_pointer::ButtonState::Pressed
        } else {
            wl_pointer::ButtonState::Released
        };
        vp.button(self.time_ms(), evdev_button_code(button), state);
        vp.frame();
        self.connection
            .flush()
            .map_err(|error| platform_error("flushing virtual pointer button", error))?;
        Ok(true)
    }

    pub(super) fn axis_wheel(
        &mut self,
        output_name: Option<&str>,
        horizontal: bool,
        steps: i32,
    ) -> Result<bool, VirtualPointerError> {
        if steps == 0 {
            return Ok(false);
        }
        let Some(vp) = self.pointer_for_output(output_name)? else {
            return Ok(false);
        };
        let axis = if horizontal {
            wl_pointer::Axis::HorizontalScroll
        } else {
            wl_pointer::Axis::VerticalScroll
        };
        let time = self.time_ms();
        vp.axis_source(wl_pointer::AxisSource::Wheel);
        vp.axis_discrete(time, axis, f64::from(steps) * 15.0, steps);
        vp.frame();
        self.connection
            .flush()
            .map_err(|error| platform_error("flushing virtual pointer axis", error))?;
        Ok(true)
    }
}

impl Drop for VirtualPointerClient {
    fn drop(&mut self) {
        for (_, vp) in self.state.pointers_by_output.drain() {
            vp.destroy();
        }
        if let Some(vp) = self.state.default_pointer.take() {
            vp.destroy();
        }
        let _ = self.connection.flush();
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

impl Dispatch<wl_callback::WlCallback, u64> for State {
    fn event(
        state: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        &seq: &u64,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) && seq > state.completed_sync {
            state.completed_sync = seq;
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for State {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => match interface.as_str() {
                "wl_seat" if state.seat.is_none() => {
                    state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                }
                "zwlr_virtual_pointer_manager_v1" if state.manager.is_none() => {
                    state.manager = Some(registry.bind(name, version.min(2), qh, ()));
                }
                "wl_output" => {
                    let output = registry.bind(name, version.min(4), qh, name);
                    state
                        .outputs_by_global
                        .insert(name, OutputEntry { output, name: None });
                }
                _ => {}
            },
            wl_registry::Event::GlobalRemove { name } => {
                if let Some(entry) = state.outputs_by_global.remove(&name) {
                    if let Some(output_name) = entry.name {
                        state.output_names.remove(&output_name);
                        if let Some(vp) = state.pointers_by_output.remove(&output_name) {
                            vp.destroy();
                        }
                    }
                    entry.output.release();
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_output::WlOutput, u32> for State {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        &global_id: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event {
            if let Some(entry) = state.outputs_by_global.get_mut(&global_id) {
                entry.name = Some(name.clone());
                state.output_names.insert(name, global_id);
            }
        }
    }
}

wayland_client::delegate_noop!(State: ignore wl_seat::WlSeat);
wayland_client::delegate_noop!(State: ignore zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1);
wayland_client::delegate_noop!(State: ignore zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1);
