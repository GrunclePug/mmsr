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
    next_output_instance: u64,
    outputs_by_global: HashMap<u32, OutputEntry>,
    output_names: HashMap<String, u32>,
    /// Maps output name -> `(output_instance, virtual pointer)` so removing or
    /// recreating an output with the same name always destroys the old pointer.
    pointers_by_output: HashMap<String, (u64, zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1)>,
    default_pointer: Option<zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1>,
    completed_sync: u64,
}

struct OutputEntry {
    output: wl_output::WlOutput,
    name: Option<String>,
    instance: u64,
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
            next_output_instance: 1,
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

    /// Non-blockingly reads and dispatches any Wayland events already queued on
    /// the socket (such as `wl_registry.global_remove` and new `wl_output`
    /// globals when the staging output is removed and recreated).
    pub(super) fn poll_events(&mut self) -> Result<(), VirtualPointerError> {
        for _ in 0..64 {
            self.queue
                .dispatch_pending(&mut self.state)
                .map_err(|error| {
                    platform_error("dispatching Wayland virtual pointer queue", error)
                })?;
            let Some(guard) = self.queue.prepare_read() else {
                continue;
            };
            let fd = guard.connection_fd().as_raw_fd();
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 0) };
            if ready < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(platform_error("polling Wayland virtual pointer socket", err).into());
            }
            if ready == 0 {
                break;
            }
            if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
                && (pfd.revents & libc::POLLIN) == 0
            {
                return Err(VirtualPointerError::Disconnected(Error::Platform(
                    "Wayland compositor disconnected from virtual pointer".into(),
                )));
            }
            match guard.read() {
                Ok(_) => {}
                Err(wayland_client::backend::WaylandError::Io(ref err))
                    if err.kind() == std::io::ErrorKind::WouldBlock =>
                {
                    break;
                }
                Err(error) => {
                    return Err(
                        platform_error("reading Wayland virtual pointer events", error).into(),
                    );
                }
            }
        }
        self.queue
            .dispatch_pending(&mut self.state)
            .map_err(|error| platform_error("dispatching Wayland virtual pointer queue", error))?;
        match self.connection.flush() {
            Ok(()) => Ok(()),
            Err(wayland_client::backend::WaylandError::Io(ref err))
                if err.kind() == std::io::ErrorKind::WouldBlock =>
            {
                Ok(())
            }
            Err(error) => {
                Err(platform_error("flushing Wayland virtual pointer connection", error).into())
            }
        }
    }

    fn current_output_instance(&self, output_name: &str) -> Option<u64> {
        let global_id = self.state.output_names.get(output_name)?;
        self.state
            .outputs_by_global
            .get(global_id)
            .map(|entry| entry.instance)
    }

    pub(super) fn output_instance(
        &mut self,
        output_name: &str,
    ) -> Result<Option<u64>, VirtualPointerError> {
        self.poll_events()?;
        Ok(self.current_output_instance(output_name))
    }

    /// Destroys a cached virtual pointer bound to a retired output instance
    /// without discarding any newer `wl_output` global that may already have
    /// been announced under the same name.
    pub(super) fn retire_output_pointer(&mut self, output_name: &str, instance: u64) {
        if self
            .state
            .pointers_by_output
            .get(output_name)
            .is_some_and(|(cached_inst, _)| *cached_inst == instance)
        {
            if let Some((_, vp)) = self.state.pointers_by_output.remove(output_name) {
                vp.destroy();
                let _ = self.connection.flush();
            }
        }
    }

    /// Waits (bounded) for `output_name` to be bound to a live `wl_output`
    /// whose instance differs from `retired_instance` (if any), returning the
    /// live instance id once ready. If two full compositor roundtrips finish
    /// and `retired_instance` is still live (e.g. an adopted output that was
    /// never destroyed), accepts that still-live instance to self-heal.
    pub(super) fn ensure_output(
        &mut self,
        output_name: &str,
        retired_instance: Option<u64>,
    ) -> Result<Option<u64>, VirtualPointerError> {
        self.poll_events()?;
        let fresh = |client: &Self| {
            client
                .current_output_instance(output_name)
                .filter(|&inst| Some(inst) != retired_instance)
        };
        if let Some(inst) = fresh(self) {
            return Ok(Some(inst));
        }
        // First sync drains any queued `global_remove` + new `global` events;
        // second sync delivers `wl_output.name` for newly bound outputs.
        for _ in 0..2 {
            match self.sync_timeout(DEFAULT_SYNC_TIMEOUT) {
                Ok(()) => {}
                Err(VirtualPointerError::TimedOut) => return Ok(None),
                Err(err) => return Err(err),
            }
            if let Some(inst) = fresh(self) {
                return Ok(Some(inst));
            }
        }
        // Both roundtrips completed cleanly: if the output is still present
        // under `retired_instance`, the compositor never removed it (e.g. it
        // was adopted without recreation), so accept the live instance rather
        // than locking out input permanently.
        Ok(self.current_output_instance(output_name))
    }

    #[cfg(test)]
    pub(super) fn has_output(&mut self, output_name: &str) -> Result<bool, VirtualPointerError> {
        Ok(self.ensure_output(output_name, None)?.is_some())
    }

    fn time_ms(&self) -> u32 {
        self.started_at.elapsed().as_millis() as u32
    }

    fn pointer_for_output(
        &mut self,
        output_name: Option<&str>,
        allow_sync: bool,
    ) -> Result<Option<zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1>, VirtualPointerError> {
        self.poll_events()?;
        if let Some(name) = output_name {
            if allow_sync && self.current_output_instance(name).is_none() {
                let _ = self.ensure_output(name, None)?;
            }
            if let Some(&global_id) = self.state.output_names.get(name) {
                if let Some(entry) = self.state.outputs_by_global.get(&global_id) {
                    let instance = entry.instance;
                    if let Some((cached_inst, vp)) = self.state.pointers_by_output.get(name) {
                        if *cached_inst == instance {
                            return Ok(Some(vp.clone()));
                        }
                    }
                    if let Some((_, stale_vp)) = self.state.pointers_by_output.remove(name) {
                        stale_vp.destroy();
                    }
                    if let (Some(manager), Some(seat)) =
                        (self.state.manager.as_ref(), self.state.seat.as_ref())
                    {
                        let qh = self.queue.handle();
                        let vp = manager.create_virtual_pointer_with_output(
                            Some(seat),
                            Some(&entry.output),
                            &qh,
                            (),
                        );
                        self.state
                            .pointers_by_output
                            .insert(name.to_owned(), (instance, vp.clone()));
                        return Ok(Some(vp));
                    }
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
        let Some(vp) = self.pointer_for_output(output_name, true)? else {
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
        let vp = match self.pointer_for_output(output_name, pressed)? {
            Some(vp) => vp,
            // Button presses MUST only go to the requested named output so we
            // never click on the wrong monitor. Releases are seat-wide in the
            // compositor and MUST still be delivered after a staging output is
            // torn down so a held button never leaves a stuck ClickGrab.
            None if !pressed && output_name.is_some() => {
                let Some(fallback) = self.pointer_for_output(None, false)? else {
                    return Ok(false);
                };
                fallback
            }
            None => return Ok(false),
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
        let Some(vp) = self.pointer_for_output(output_name, true)? else {
            return Ok(false);
        };
        let axis = if horizontal {
            wl_pointer::Axis::HorizontalScroll
        } else {
            wl_pointer::Axis::VerticalScroll
        };
        let time = self.time_ms();
        vp.axis_discrete(time, axis, f64::from(steps) * 15.0, steps);
        vp.axis_source(wl_pointer::AxisSource::Wheel);
        vp.frame();
        self.connection
            .flush()
            .map_err(|error| platform_error("flushing virtual pointer axis", error))?;
        Ok(true)
    }
}

impl Drop for VirtualPointerClient {
    fn drop(&mut self) {
        for (_, (_, vp)) in self.state.pointers_by_output.drain() {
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
                    let instance = state.next_output_instance;
                    state.next_output_instance = state.next_output_instance.wrapping_add(1).max(1);
                    let output = registry.bind(name, version.min(4), qh, (name, instance));
                    if let Some(old_entry) = state.outputs_by_global.insert(
                        name,
                        OutputEntry {
                            output,
                            name: None,
                            instance,
                        },
                    ) {
                        if let Some(old_name) = old_entry.name {
                            if state.output_names.get(&old_name) == Some(&name) {
                                state.output_names.remove(&old_name);
                            }
                            if state
                                .pointers_by_output
                                .get(&old_name)
                                .is_some_and(|(cached_inst, _)| *cached_inst == old_entry.instance)
                            {
                                if let Some((_, vp)) = state.pointers_by_output.remove(&old_name) {
                                    vp.destroy();
                                }
                            }
                        }
                        old_entry.output.release();
                    }
                }
                _ => {}
            },
            wl_registry::Event::GlobalRemove { name } => {
                if let Some(entry) = state.outputs_by_global.remove(&name) {
                    if let Some(output_name) = entry.name {
                        if state.output_names.get(&output_name) == Some(&name) {
                            state.output_names.remove(&output_name);
                        }
                        if state
                            .pointers_by_output
                            .get(&output_name)
                            .is_some_and(|(cached_inst, _)| *cached_inst == entry.instance)
                        {
                            if let Some((_, vp)) = state.pointers_by_output.remove(&output_name) {
                                vp.destroy();
                            }
                        }
                    }
                    entry.output.release();
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_output::WlOutput, (u32, u64)> for State {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        &(global_id, instance): &(u32, u64),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event {
            if let Some(entry) = state
                .outputs_by_global
                .get_mut(&global_id)
                .filter(|entry| entry.instance == instance)
            {
                entry.name = Some(name.clone());
                state.output_names.insert(name.clone(), global_id);
                if state
                    .pointers_by_output
                    .get(&name)
                    .is_some_and(|(cached_inst, _)| *cached_inst != instance)
                {
                    if let Some((_, vp)) = state.pointers_by_output.remove(&name) {
                        vp.destroy();
                    }
                }
            }
        }
    }
}

wayland_client::delegate_noop!(State: ignore wl_seat::WlSeat);
wayland_client::delegate_noop!(State: ignore zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1);
wayland_client::delegate_noop!(State: ignore zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1);

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc;
    use std::thread;

    use smithay::reexports::wayland_server as ws;
    use ws::protocol::wl_output as srv_output;
    use ws::{
        Client, DataInit, Dispatch as SrvDispatch, Display, DisplayHandle, GlobalDispatch, Resource,
    };

    use super::*;

    struct TestServerState;

    impl GlobalDispatch<srv_output::WlOutput, String> for TestServerState {
        fn bind(
            _state: &mut Self,
            _handle: &DisplayHandle,
            _client: &Client,
            resource: ws::New<srv_output::WlOutput>,
            global_data: &String,
            data_init: &mut DataInit<'_, Self>,
        ) {
            let output = data_init.init(resource, ());
            if output.version() >= 4 {
                output.name(global_data.clone());
            }
            output.done();
        }
    }

    impl SrvDispatch<srv_output::WlOutput, ()> for TestServerState {
        fn request(
            _state: &mut Self,
            _client: &Client,
            _resource: &srv_output::WlOutput,
            _request: srv_output::Request,
            _data: &(),
            _dhandle: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    struct ClientData;
    impl ws::backend::ClientData for ClientData {}

    fn connect_without_manager(socket: UnixStream) -> VirtualPointerClient {
        let connection = Connection::from_socket(socket).unwrap();
        let display = connection.display();
        let queue = connection.new_event_queue();
        let qh = queue.handle();
        let _registry = display.get_registry(&qh, ());
        let state = State {
            seat: None,
            manager: None,
            next_output_instance: 1,
            outputs_by_global: HashMap::new(),
            output_names: HashMap::new(),
            pointers_by_output: HashMap::new(),
            default_pointer: None,
            completed_sync: 0,
        };
        let mut client = VirtualPointerClient {
            connection,
            queue,
            state,
            started_at: Instant::now(),
            next_sync_seq: 1,
        };
        client.sync_timeout(Duration::from_secs(2)).unwrap();
        client.sync_timeout(Duration::from_secs(2)).unwrap();
        client
    }

    #[test]
    fn recreated_stage_output_replaces_stale_global_id() {
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        let (cmd_tx, cmd_rx) = mpsc::channel::<&'static str>();
        let (ack_tx, ack_rx) = mpsc::channel::<()>();

        let server = thread::spawn(move || {
            let mut display: Display<TestServerState> = Display::new().unwrap();
            let mut dh = display.handle();
            let mut state = TestServerState;
            let mut stage_global = Some(
                dh.create_global::<TestServerState, srv_output::WlOutput, _>(
                    4,
                    "desktop-windows-stage".to_owned(),
                ),
            );
            dh.insert_client(server_sock, std::sync::Arc::new(ClientData))
                .unwrap();

            loop {
                display.dispatch_clients(&mut state).unwrap();
                display.flush_clients().unwrap();
                if let Ok(cmd) = cmd_rx.try_recv() {
                    match cmd {
                        "remove" => {
                            if let Some(old) = stage_global.take() {
                                dh.remove_global::<TestServerState>(old);
                            }
                            display.flush_clients().unwrap();
                            let _ = ack_tx.send(());
                        }
                        "create" => {
                            stage_global = Some(
                                dh.create_global::<TestServerState, srv_output::WlOutput, _>(
                                    4,
                                    "desktop-windows-stage".to_owned(),
                                ),
                            );
                            display.flush_clients().unwrap();
                            let _ = ack_tx.send(());
                        }
                        "recreate" => {
                            if let Some(old) = stage_global.take() {
                                dh.remove_global::<TestServerState>(old);
                            }
                            stage_global = Some(
                                dh.create_global::<TestServerState, srv_output::WlOutput, _>(
                                    4,
                                    "desktop-windows-stage".to_owned(),
                                ),
                            );
                            display.flush_clients().unwrap();
                            let _ = ack_tx.send(());
                        }
                        "stop" => break,
                        _ => {}
                    }
                }
                thread::sleep(Duration::from_millis(2));
            }
        });

        let mut client = connect_without_manager(client_sock);
        let first_instance = client
            .ensure_output("desktop-windows-stage", None)
            .unwrap()
            .expect("initial stage output should be bound");

        // Removing the stage output must be observed by `poll_events` / `output_instance`.
        cmd_tx.send("remove").unwrap();
        ack_rx.recv().unwrap();
        thread::sleep(Duration::from_millis(20));
        assert_eq!(
            client.output_instance("desktop-windows-stage").unwrap(),
            None
        );

        // Recreating under the exact same output name must yield a brand-new instance
        // (even if the Wayland server reuses the numeric wl_registry global ID).
        cmd_tx.send("create").unwrap();
        ack_rx.recv().unwrap();
        let second_instance = client
            .ensure_output("desktop-windows-stage", Some(first_instance))
            .unwrap()
            .expect("recreated stage output should be bound");
        assert_ne!(first_instance, second_instance);

        // Back-to-back remove + recreate without an intermediate idle poll must also
        // invalidate the retired instance and bind the fresh output.
        cmd_tx.send("recreate").unwrap();
        ack_rx.recv().unwrap();
        let third_instance = client
            .ensure_output("desktop-windows-stage", Some(second_instance))
            .unwrap()
            .expect("back-to-back recreated stage output should be bound");
        assert_ne!(second_instance, third_instance);

        // Self-healing: if an output was NOT actually removed by the server
        // (e.g. adopted without recreation), `ensure_output` recovers the still-
        // live instance after completing its roundtrips instead of locking out.
        let recovered = client
            .ensure_output("desktop-windows-stage", Some(third_instance))
            .unwrap()
            .expect("still-live output should self-heal after roundtrips");
        assert_eq!(recovered, third_instance);

        let _ = cmd_tx.send("stop");
        let _ = server.join();
    }

    #[test]
    #[ignore = "requires an active Wayland compositor with zwlr_virtual_pointer_manager_v1 (run in isolated nested niri)"]
    fn compositor_virtual_pointer_wheel_smoke() {
        let mut client = VirtualPointerClient::connect().unwrap();
        assert!(client.has_output("winit").unwrap());
        assert!(client
            .motion_absolute(Some("winit"), 200.0, 200.0, 1280, 800)
            .unwrap());
        assert!(client.axis_wheel(Some("winit"), false, -1).unwrap());
        assert!(client.axis_wheel(Some("winit"), true, 1).unwrap());
        // A button press on a missing/removed output MUST NOT fall back,
        // whereas releasing a button after the output disappears MUST fall back
        // to the seat-wide pointer so Smithay never strands a ClickGrab.
        assert!(!client
            .button(Some("removed-stage-output"), PointerButton::Primary, true)
            .unwrap());
        assert!(client
            .button(Some("winit"), PointerButton::Primary, true)
            .unwrap());
        assert!(client
            .button(Some("removed-stage-output"), PointerButton::Primary, false)
            .unwrap());
        client.sync_timeout(Duration::from_secs(1)).unwrap();
    }
}
