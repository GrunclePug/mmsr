use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::Ordering;
use std::sync::mpsc::SyncSender;
use std::time::{Duration, Instant};

use rustix::event::{poll, PollFd, PollFlags, Timespec};
use rustix::fs::{ftruncate, memfd_create, MemfdFlags};
use rustix::io::Errno;
use wayland_client::backend::WaylandError;
use wayland_client::protocol::{
    wl_buffer, wl_callback, wl_output, wl_registry, wl_shm, wl_shm_pool,
};
use wayland_client::{
    delegate_dispatch, delegate_noop, Connection, Dispatch, EventQueue, QueueHandle, WEnum,
};
use wayland_protocols::ext::foreign_toplevel_list::v1::client::{
    ext_foreign_toplevel_handle_v1 as handle, ext_foreign_toplevel_list_v1 as list,
};
use wayland_protocols::ext::image_capture_source::v1::client::{
    ext_foreign_toplevel_image_capture_source_manager_v1 as source_manager,
    ext_image_capture_source_v1 as source,
};
use wayland_protocols::ext::image_copy_capture::v1::client::{
    ext_image_copy_capture_frame_v1 as frame, ext_image_copy_capture_manager_v1 as manager,
    ext_image_copy_capture_session_v1 as session,
};

use super::capture::{CaptureState, FRAME_TIMEOUT};
use super::foreign_toplevel::{ToplevelEvents, Toplevels};
use super::{connect, peer_pid, platform_error, ForeignWindow};
use crate::capture::FrameMailbox;
use crate::Error;

const POLL_PERIOD: Timespec = Timespec {
    tv_sec: 0,
    tv_nsec: 40_000_000,
};
const MISSING_CAPTURE: Error = Error::UnsupportedFeature("Wayland per-toplevel image capture");

pub(super) fn run(
    target: ForeignWindow,
    include_pointer: bool,
    mailbox: &FrameMailbox,
    control: &CaptureState,
    ready: &mut Option<SyncSender<Result<(), Error>>>,
) -> Result<(), Error> {
    let connection = connect()?;
    if peer_pid(connection.backend().poll_fd())? != target.compositor {
        return Err(Error::WindowClosed);
    }

    let mut queue = connection.new_event_queue();
    let qh = queue.handle();
    let mut state = State::default();
    let registry = connection.display().get_registry(&qh, ());
    sync(&connection, &mut queue, &mut state, FRAME_TIMEOUT)?;

    let shm: wl_shm::WlShm = registry.bind(state.globals.shm.ok_or(MISSING_CAPTURE)?, 1, &qh, ());
    let source_manager: source_manager::ExtForeignToplevelImageCaptureSourceManagerV1 =
        registry.bind(state.globals.source.ok_or(MISSING_CAPTURE)?, 1, &qh, ());
    let manager: manager::ExtImageCopyCaptureManagerV1 =
        registry.bind(state.globals.capture.ok_or(MISSING_CAPTURE)?, 1, &qh, ());
    let _list: list::ExtForeignToplevelListV1 =
        registry.bind(state.globals.list.ok_or(MISSING_CAPTURE)?, 1, &qh, ());
    sync(&connection, &mut queue, &mut state, FRAME_TIMEOUT)?;
    if state.toplevels.finished() {
        return Err(MISSING_CAPTURE);
    }
    let handle = state
        .toplevels
        .find(target.identifier)
        .ok_or(Error::WindowClosed)?;
    let source = source_manager.create_source(&handle, &qh, ());
    let options = if include_pointer {
        manager::Options::PaintCursors
    } else {
        manager::Options::empty()
    };
    let session = manager.create_session(&source, options, &qh, ());
    source.destroy();
    source_manager.destroy();
    manager.destroy();

    let mut pending: Option<(frame::ExtImageCopyCaptureFrameV1, Buffer, u64)> = None;
    // The constraints generation whose buffers the compositor refused.
    let mut rejected = None;
    let mut reusable = None;
    let mut skipped: Option<(Buffer, wl_output::Transform)> = None;
    let deadline = Instant::now() + FRAME_TIMEOUT;
    while !control.stop.load(Ordering::Acquire) {
        if !state.toplevels.contains(&handle) {
            return Err(Error::WindowClosed);
        }
        if state.stopped {
            // Session termination and handle closure can arrive in either order.
            sync(
                &connection,
                &mut queue,
                &mut state,
                Duration::from_millis(250),
            )?;
            return if state.toplevels.contains(&handle) {
                Err(Error::Platform(
                    "the compositor stopped Wayland window capture".into(),
                ))
            } else {
                Err(Error::WindowClosed)
            };
        }

        if let Some(result) = state.frame_result.take() {
            let (frame, buffer, generation) =
                pending.take().expect("only one capture frame is requested");
            frame.destroy();
            match result {
                FrameResult::Ready => {
                    let transform = state
                        .transform
                        .take()
                        .unwrap_or(wl_output::Transform::Normal);
                    if mailbox.admit_frame() {
                        buffer.deliver(mailbox, transform)?;
                        skipped = None;
                        reusable = Some(buffer);
                    } else {
                        reusable = skipped
                            .replace((buffer, transform))
                            .map(|(buffer, _)| buffer);
                    }
                    if let Some(ready) = ready.take() {
                        let _ = ready.send(Ok(()));
                    }
                }
                FrameResult::Resize => {
                    // Retry only once constraints newer than this buffer's arrive.
                    rejected = Some(generation);
                    drop(buffer);
                }
                FrameResult::Stopped => {
                    state.stopped = true;
                    continue;
                }
                FrameResult::UnsupportedTransform => {
                    return Err(Error::UnsupportedFeature(
                        "unknown Wayland capture buffer transform",
                    ));
                }
                FrameResult::Failed => {
                    return Err(Error::Platform(
                        "the compositor could not copy the Wayland window frame".into(),
                    ));
                }
            }
        }

        if control.refresh.swap(false, Ordering::AcqRel) || mailbox.take_throttled_refresh_due() {
            if let Some((buffer, transform)) = skipped.take() {
                if mailbox.admit_frame() {
                    buffer.deliver(mailbox, transform)?;
                    reusable = Some(buffer);
                } else {
                    skipped = Some((buffer, transform));
                }
            }
        }

        if ready.is_some() && Instant::now() >= deadline {
            return Err(Error::Platform(
                "timed out waiting for a Wayland window frame".into(),
            ));
        }
        if pending.is_none() && rejected != Some(state.generation) {
            if let Some(constraints) = state.constraints {
                let layout = constraints.layout()?;
                let buffer = match reusable.take() {
                    Some(buffer) if buffer.layout == layout => buffer,
                    _ => Buffer::new(&shm, &qh, layout)?,
                };
                let frame = session.create_frame(&qh, ());
                frame.attach_buffer(&buffer.proxy);
                frame.damage_buffer(0, 0, layout.width, layout.height);
                frame.capture();
                state.transform = None;
                pending = Some((frame, buffer, state.generation));
            }
        }
        dispatch(&mut queue, &mut state)?;
    }

    // The dedicated connection owns the capture objects and releases them even
    // when a static toplevel leaves an outstanding copy request.
    Ok(())
}

#[derive(Default)]
struct Globals {
    shm: Option<u32>,
    list: Option<u32>,
    source: Option<u32>,
    capture: Option<u32>,
}

#[derive(Default)]
struct State {
    globals: Globals,
    synchronized: bool,
    toplevels: Toplevels,
    pending_constraints: Constraints,
    constraints: Option<Constraints>,
    /// Counts committed constraint batches.
    generation: u64,
    stopped: bool,
    transform: Option<wl_output::Transform>,
    frame_result: Option<FrameResult>,
}

impl AsMut<Toplevels> for State {
    fn as_mut(&mut self) -> &mut Toplevels {
        &mut self.toplevels
    }
}

delegate_dispatch!(State: [list::ExtForeignToplevelListV1: ()] => ToplevelEvents);
delegate_dispatch!(State: [handle::ExtForeignToplevelHandleV1: ()] => ToplevelEvents);
delegate_noop!(State: ignore wl_shm::WlShm);
delegate_noop!(State: ignore wl_shm_pool::WlShmPool);
delegate_noop!(State: ignore wl_buffer::WlBuffer);
delegate_noop!(State: ignore source_manager::ExtForeignToplevelImageCaptureSourceManagerV1);
delegate_noop!(State: ignore source::ExtImageCaptureSourceV1);
delegate_noop!(State: ignore manager::ExtImageCopyCaptureManagerV1);

impl Dispatch<wl_registry::WlRegistry, ()> for State {
    fn event(
        state: &mut Self,
        _: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name, interface, ..
            } => {
                let slot = match interface.as_str() {
                    "wl_shm" => &mut state.globals.shm,
                    "ext_foreign_toplevel_list_v1" => &mut state.globals.list,
                    "ext_foreign_toplevel_image_capture_source_manager_v1" => {
                        &mut state.globals.source
                    }
                    "ext_image_copy_capture_manager_v1" => &mut state.globals.capture,
                    _ => return,
                };
                if slot.is_none() {
                    *slot = Some(name);
                }
            }
            wl_registry::Event::GlobalRemove { name } => {
                for slot in [
                    &mut state.globals.shm,
                    &mut state.globals.list,
                    &mut state.globals.source,
                    &mut state.globals.capture,
                ] {
                    if *slot == Some(name) {
                        *slot = None;
                    }
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_callback::WlCallback, ()> for State {
    fn event(
        state: &mut Self,
        _: &wl_callback::WlCallback,
        _: wl_callback::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        state.synchronized = true;
    }
}

impl Dispatch<session::ExtImageCopyCaptureSessionV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &session::ExtImageCopyCaptureSessionV1,
        event: session::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            session::Event::BufferSize { width, height } => {
                state.pending_constraints.size = [width, height];
            }
            session::Event::ShmFormat {
                format: WEnum::Value(format),
            } if packed_format(format).is_some() => {
                state.pending_constraints.format.get_or_insert(format);
            }
            session::Event::Done => {
                state.constraints = Some(std::mem::take(&mut state.pending_constraints));
                state.generation += 1;
            }
            session::Event::Stopped => state.stopped = true,
            _ => {}
        }
    }
}

enum FrameResult {
    Ready,
    Resize,
    Stopped,
    UnsupportedTransform,
    Failed,
}

impl Dispatch<frame::ExtImageCopyCaptureFrameV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &frame::ExtImageCopyCaptureFrameV1,
        event: frame::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            frame::Event::Transform {
                transform: WEnum::Value(transform),
            } => {
                state.transform = Some(transform);
            }
            frame::Event::Transform { .. } => {
                state.frame_result = Some(FrameResult::UnsupportedTransform)
            }
            frame::Event::Ready => {
                state.frame_result.get_or_insert(FrameResult::Ready);
            }
            frame::Event::Failed { reason } => {
                state.frame_result = Some(match reason {
                    WEnum::Value(frame::FailureReason::BufferConstraints) => FrameResult::Resize,
                    WEnum::Value(frame::FailureReason::Stopped) => FrameResult::Stopped,
                    _ => FrameResult::Failed,
                });
            }
            _ => {}
        }
    }
}

fn sync(
    connection: &Connection,
    queue: &mut EventQueue<State>,
    state: &mut State,
    timeout: Duration,
) -> Result<(), Error> {
    let _callback = connection.display().sync(&queue.handle(), ());
    state.synchronized = false;
    let deadline = Instant::now() + timeout;
    while !state.synchronized {
        if Instant::now() >= deadline {
            return Err(Error::Platform(
                "timed out waiting for the Wayland compositor".into(),
            ));
        }
        dispatch(queue, state)?;
    }
    Ok(())
}

fn dispatch(queue: &mut EventQueue<State>, state: &mut State) -> Result<(), Error> {
    let writable = match queue.flush() {
        Ok(()) => PollFlags::empty(),
        Err(WaylandError::Io(error)) if error.kind() == std::io::ErrorKind::WouldBlock => {
            PollFlags::OUT
        }
        Err(error) => return Err(platform_error("flushing Wayland capture requests", error)),
    };
    if let Some(guard) = queue.prepare_read() {
        let mut fds = [PollFd::new(queue, PollFlags::IN | writable)];
        match poll(&mut fds, Some(&POLL_PERIOD)) {
            Ok(_) => {
                if fds[0]
                    .revents()
                    .intersects(PollFlags::IN | PollFlags::HUP | PollFlags::ERR)
                {
                    match guard.read() {
                        Ok(_) => {}
                        // Only part of a message has arrived so far.
                        Err(WaylandError::Io(error))
                            if error.kind() == std::io::ErrorKind::WouldBlock => {}
                        Err(error) => {
                            return Err(platform_error("reading Wayland capture events", error))
                        }
                    }
                }
            }
            Err(Errno::INTR) => {}
            Err(error) => return Err(platform_error("polling Wayland capture events", error)),
        }
    }
    queue
        .dispatch_pending(state)
        .map_err(|error| platform_error("dispatching Wayland capture events", error))?;
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Constraints {
    size: [u32; 2],
    format: Option<wl_shm::Format>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Layout {
    width: i32,
    height: i32,
    stride: i32,
    length: i32,
    format: wl_shm::Format,
}

impl Constraints {
    fn layout(self) -> Result<Layout, Error> {
        let [width, height] = self.size;
        let [Some(width), Some(height)] =
            [width, height].map(|size| i32::try_from(size).ok().filter(|size| *size > 0))
        else {
            return Err(invalid_size());
        };
        let stride = width.checked_mul(4).ok_or_else(invalid_size)?;
        let length = stride.checked_mul(height).ok_or_else(invalid_size)?;
        let format = self.format.ok_or(Error::UnsupportedFeature(
            "Wayland per-toplevel capture needs packed RGB shared-memory buffers",
        ))?;
        Ok(Layout {
            width,
            height,
            stride,
            length,
            format,
        })
    }
}

struct Buffer {
    proxy: wl_buffer::WlBuffer,
    file: File,
    layout: Layout,
}

impl Buffer {
    fn new(shm: &wl_shm::WlShm, qh: &QueueHandle<State>, layout: Layout) -> Result<Self, Error> {
        let file = memfd_create("viewer-window-capture", MemfdFlags::CLOEXEC)
            .and_then(|fd| {
                ftruncate(&fd, layout.length as u64)?;
                Ok(fd)
            })
            .map(File::from)
            .map_err(|error| platform_error("allocating a Wayland capture buffer", error))?;
        let pool = shm.create_pool(std::os::fd::AsFd::as_fd(&file), layout.length, qh, ());
        let proxy = pool.create_buffer(
            0,
            layout.width,
            layout.height,
            layout.stride,
            layout.format,
            qh,
            (),
        );
        pool.destroy();
        Ok(Self {
            proxy,
            file,
            layout,
        })
    }

    fn deliver(
        &self,
        mailbox: &FrameMailbox,
        transform: wl_output::Transform,
    ) -> Result<(), Error> {
        let mut pixels = vec![0; self.layout.length as usize];
        self.file
            .read_exact_at(&mut pixels, 0)
            .map_err(|error| platform_error("reading a Wayland capture buffer", error))?;
        let (swap, opaque) =
            packed_format(self.layout.format).expect("capture selected a packed format");
        for pixel in pixels.as_chunks_mut::<4>().0 {
            let [alpha, first, green, last] = u32::from_ne_bytes(*pixel).to_be_bytes();
            let (red, blue) = if swap { (last, first) } else { (first, last) };
            *pixel = [red, green, blue, if opaque { 255 } else { alpha }];
        }
        let (width, height, pixels) = orient(
            self.layout.width as usize,
            self.layout.height as usize,
            pixels,
            transform,
        )?;
        mailbox.deliver(width as u32, height as u32, pixels);
        Ok(())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.proxy.destroy();
    }
}

fn packed_format(format: wl_shm::Format) -> Option<(bool, bool)> {
    match format {
        wl_shm::Format::Argb8888 => Some((false, false)),
        wl_shm::Format::Xrgb8888 => Some((false, true)),
        wl_shm::Format::Abgr8888 => Some((true, false)),
        wl_shm::Format::Xbgr8888 => Some((true, true)),
        _ => None,
    }
}

fn orient(
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    transform: wl_output::Transform,
) -> Result<(usize, usize, Vec<u8>), Error> {
    use wl_output::Transform as T;
    let (out_width, out_height) = match transform {
        T::Normal => return Ok((width, height, pixels)),
        T::_90 | T::_270 | T::Flipped90 | T::Flipped270 => (height, width),
        T::_180 | T::Flipped | T::Flipped180 => (width, height),
        _ => {
            return Err(Error::UnsupportedFeature(
                "unknown Wayland capture buffer transform",
            ))
        }
    };
    let mut output = vec![0; pixels.len()];
    let output_pixels = output.as_chunks_mut::<4>().0;
    for (index, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (index % width, index / width);
        let (out_x, out_y) = match transform {
            T::_90 => (y, width - 1 - x),
            T::_180 => (width - 1 - x, height - 1 - y),
            T::_270 => (height - 1 - y, x),
            T::Flipped => (width - 1 - x, y),
            T::Flipped90 => (y, x),
            T::Flipped180 => (x, height - 1 - y),
            T::Flipped270 => (height - 1 - y, width - 1 - x),
            _ => unreachable!("normal and unknown transforms were handled above"),
        };
        output_pixels[out_y * out_width + out_x] = *pixel;
    }
    Ok((out_width, out_height, output))
}

fn invalid_size() -> Error {
    Error::Platform("invalid Wayland capture buffer size".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presents_rotated_and_reflected_buffers_top_row_first() {
        let pixels: Vec<_> = (1u8..=6).flat_map(|value| [value, 0, 0, 255]).collect();
        for (transform, expected) in [
            (wl_output::Transform::_90, [3, 6, 2, 5, 1, 4]),
            (wl_output::Transform::Flipped270, [6, 3, 5, 2, 4, 1]),
        ] {
            let (width, height, actual) = orient(3, 2, pixels.clone(), transform).unwrap();
            assert_eq!((width, height), (2, 3));
            assert_eq!(actual.into_iter().step_by(4).collect::<Vec<_>>(), expected);
        }
    }
}
