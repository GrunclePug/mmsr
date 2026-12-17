//! Ignored fixture tests for outer Wayland windows. Each needs its own private
//! headless compositor and must never run against a desktop session. Run each
//! by exact name with `--ignored --exact`, with `DESKTOP_WINDOWS_ISOLATED_TEST=1`,
//! a private `XDG_RUNTIME_DIR` holding the compositor socket in
//! `WAYLAND_DISPLAY`, and no inherited `WAYLAND_SOCKET`:
//!
//! - `captures_and_focuses_niri_windows`: a nested niri with its `NIRI_SOCKET`
//!   in the private runtime dir, plus a private D-Bus session, PipeWire and
//!   xdg-desktop-portal for its ScreenCast.
//! - `captures_portable_wayland_toplevels`: headless Sway 1.12 or newer
//!   (`WLR_BACKENDS=headless`), without `NIRI_SOCKET`.
//! - `declines_capture_without_portable_toplevel_source`: the same Sway with
//!   the `ext_foreign_toplevel_image_capture_source_manager_v1` global removed,
//!   for example by an `LD_PRELOAD` shim around `wl_global_create` that calls
//!   `wl_global_remove` on that interface.

#![cfg(target_os = "linux")]

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use desktop_windows::{
    focus_window, focused_window, list_windows, CaptureEnd, CaptureIndicator, CaptureOptions,
    CapturedFrame, Error, FramePacing, FrameProjection, Passthrough, PassthroughAim, PointerButton,
    ScanCode, WindowCapture, WindowInfo,
};
use raw_window_handle::{RawWindowHandle, WaylandWindowHandle};
use rustix::fs::{memfd_create, MemfdFlags};
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_registry, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

const RED: [u8; 4] = [193, 45, 17, 255];
const BLUE: [u8; 4] = [38, 91, 211, 255];
const GREEN: [u8; 4] = [41, 167, 74, 255];

#[test]
#[ignore = "requires a private Wayland compositor, niri ScreenCast and PipeWire"]
fn captures_and_focuses_niri_windows() {
    let runtime = private_wayland();
    let niri = PathBuf::from(std::env::var_os("NIRI_SOCKET").expect("isolated niri IPC socket"));
    assert!(niri.starts_with(runtime));
    let mut client = Client::connect();
    let first = client.open("Desktop Windows red fixture");
    let second = client.open("Desktop Windows blue fixture");
    client.draw(&first, 320, 240, RED);
    client.draw(&second, 320, 240, BLUE);

    let first_info = wait_for(|| listed("Desktop Windows red fixture"));
    let second_info = wait_for(|| listed("Desktop Windows blue fixture"));
    assert_eq!(first_info.process_id, std::process::id());
    assert!(first_info.executable_name.is_some());
    assert!(first_info.width > 0 && first_info.height > 0);

    focus_window(first_info.id).unwrap();
    wait_for(|| (focused_window().unwrap() == Some(first_info.id)).then_some(()));
    focus_window(second_info.id).unwrap();
    wait_for(|| (focused_window().unwrap() == Some(second_info.id)).then_some(()));

    let raw = RawWindowHandle::Wayland(WaylandWindowHandle::new(std::ptr::NonNull::dangling()));
    let passthrough = Passthrough::start(raw).expect("Wayland passthrough starts unprivileged");
    // Both fixture windows belong to this test process, so niri stage treats
    // one of them as the host window and the other as a distinct window.
    wait_for(|| {
        matches!(
            passthrough.foreground(),
            desktop_windows::Foreground::Host | desktop_windows::Foreground::Window(_)
        )
        .then_some(())
    });
    drop(passthrough);

    let capture = WindowCapture::start(
        first_info.id,
        &CaptureOptions {
            pacing: FramePacing::Paused,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(capture.take_frame().is_none());
    capture.set_pacing(FramePacing::Native);
    let initial = wait_for(|| capture.take_frame());
    assert_center(&initial, RED);

    let other = WindowCapture::start(
        second_info.id,
        &CaptureOptions {
            include_pointer: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_center(&wait_for(|| other.take_frame()), BLUE);
    assert!(other.is_focused());
    assert!(!capture.is_focused());
    focus_window(first_info.id).unwrap();
    wait_for(|| (capture.is_focused() && !other.is_focused()).then_some(()));

    capture.set_pacing(FramePacing::Paused);
    client.draw(&first, 480, 320, GREEN);
    wait_for(|| {
        listed("Desktop Windows red fixture")
            .filter(|info| info.width != first_info.width || info.height != first_info.height)
    });
    // Let the compositor send the changed frame before resuming.
    thread::sleep(Duration::from_millis(500));
    assert!(capture.take_frame().is_none());
    capture.set_pacing(FramePacing::frames_per_second(30));
    let resized = wait_for(|| capture.take_frame());
    assert_center(&resized, GREEN);
    assert_ne!(
        (resized.width, resized.height),
        (initial.width, initial.height)
    );
    assert!(resized.sequence > initial.sequence);

    client.close(first);
    assert_eq!(wait_for(|| capture.ended()), CaptureEnd::WindowClosed);
    assert!(matches!(
        WindowCapture::start(first_info.id, &CaptureOptions::default()),
        Err(Error::WindowClosed)
    ));
    assert!(matches!(
        focus_window(first_info.id),
        Err(Error::WindowClosed)
    ));
    let hidden = CaptureOptions {
        indicator: CaptureIndicator::Hidden,
        ..Default::default()
    };
    assert!(matches!(
        WindowCapture::start(second_info.id, &hidden),
        Err(Error::UnsupportedFeature(_))
    ));
    assert!(other.ended().is_none());
    client.close(second);
}

#[test]
#[ignore = "requires a private Wayland compositor with per-toplevel image-copy capture"]
fn captures_portable_wayland_toplevels() {
    private_wayland();
    assert!(std::env::var_os("NIRI_SOCKET").is_none());
    let mut client = Client::connect();
    let title = "Desktop Windows portable fixture";
    let fixture = client.open(title);
    client.draw(&fixture, 320, 240, RED);
    let info = wait_for(|| listed(title));
    let other = client.open(title);
    client.draw(&other, 320, 240, BLUE);
    let other_info = wait_for(|| {
        list_windows()
            .unwrap()
            .into_iter()
            .find(|window| window.title == title && window.id != info.id)
    });
    assert_eq!((info.process_id, info.width, info.height), (0, 0, 0));
    assert_eq!(info.executable_name, None);
    let raw = RawWindowHandle::Wayland(WaylandWindowHandle::new(std::ptr::NonNull::dangling()));
    let passthrough = Passthrough::start(raw).unwrap();
    assert!(matches!(
        passthrough.aim(Some(PassthroughAim {
            window: info.id,
            projection: FrameProjection {
                host_from_frame: [[320.0, 0.0, 0.0], [0.0, 240.0, 0.0], [0.0, 0.0, 1.0]],
            },
        })),
        Err(Error::UnsupportedFeature(_))
    ));
    assert!(!passthrough.wants_host_click_through());
    assert!(!passthrough.forward_host_button(PointerButton::Primary, true));
    assert!(!passthrough.forward_host_key(ScanCode(30), true));
    let capture = WindowCapture::start(info.id, &CaptureOptions::default()).unwrap();
    let other_capture = WindowCapture::start(other_info.id, &CaptureOptions::default()).unwrap();
    let initial = wait_for(|| capture.take_frame());
    assert_center(&initial, RED);
    assert_center(&wait_for(|| other_capture.take_frame()), BLUE);

    capture.set_pacing(FramePacing::Paused);
    client.draw_split(&fixture, 480, 320, GREEN, RED);
    // Leave the source quiet after this update, including after resume.
    thread::sleep(Duration::from_millis(500));
    assert!(capture.take_frame().is_none());
    capture.set_pacing(FramePacing::Native);
    let resized = wait_for(|| capture.take_frame());
    assert_pixel(&resized, resized.width / 2, resized.height / 4, GREEN);
    assert_pixel(&resized, resized.width / 2, resized.height * 3 / 4, RED);
    assert_ne!(
        (resized.width, resized.height),
        (initial.width, initial.height)
    );

    capture.set_pacing(FramePacing::frames_per_second(2));
    // Frames of earlier contents may still be queued or in flight.
    client.draw(&fixture, 480, 320, BLUE);
    wait_for_center(&capture, BLUE);
    client.draw(&fixture, 480, 320, GREEN);
    wait_for_center(&capture, GREEN);

    capture.set_pacing(FramePacing::Paused);
    client.close(fixture);
    assert_eq!(wait_for(|| capture.ended()), CaptureEnd::WindowClosed);
    let replacement = client.open(title);
    client.draw(&replacement, 320, 240, RED);
    wait_for(|| {
        list_windows().unwrap().into_iter().find(|window| {
            window.title == title && window.id != info.id && window.id != other_info.id
        })
    });
    assert!(matches!(
        WindowCapture::start(info.id, &CaptureOptions::default()),
        Err(Error::WindowClosed)
    ));
    assert!(other_capture.ended().is_none());
    let idle_since = Instant::now();
    drop(other_capture);
    assert!(idle_since.elapsed() < Duration::from_secs(1));
    client.close(replacement);
    client.close(other);
}

#[test]
#[ignore = "requires a private compositor with the list but without per-toplevel image capture"]
fn declines_capture_without_portable_toplevel_source() {
    private_wayland();
    assert!(std::env::var_os("NIRI_SOCKET").is_none());
    let mut client = Client::connect();
    let title = "Desktop Windows listing-only fixture";
    let fixture = client.open(title);
    client.draw(&fixture, 320, 240, RED);
    let info = wait_for(|| listed(title));
    assert!(matches!(
        WindowCapture::start(info.id, &CaptureOptions::default()),
        Err(Error::UnsupportedFeature(
            "Wayland per-toplevel image capture"
        ))
    ));
    client.close(fixture);
}

fn private_wayland() -> PathBuf {
    assert_eq!(
        std::env::var("DESKTOP_WINDOWS_ISOLATED_TEST").as_deref(),
        Ok("1")
    );
    assert!(std::env::var_os("WAYLAND_SOCKET").is_none());
    let runtime = PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").expect("private runtime dir"));
    let display = runtime.join(std::env::var_os("WAYLAND_DISPLAY").expect("private display"));
    assert!(display.starts_with(&runtime) && display.exists());
    runtime
}

fn listed(title: &str) -> Option<WindowInfo> {
    list_windows()
        .unwrap()
        .into_iter()
        .find(|window| window.title == title)
}

#[track_caller]
fn wait_for<T>(mut sample: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(value) = sample() {
            return value;
        }
        assert!(Instant::now() < deadline, "fixture operation timed out");
        thread::sleep(Duration::from_millis(20));
    }
}

fn wait_for_center(capture: &WindowCapture, color: [u8; 4]) {
    let frame = wait_for(|| {
        capture.take_frame().filter(|frame| {
            let offset = (frame.width * (frame.height / 2) + frame.width / 2) as usize * 4;
            frame.pixels.get(offset..offset + 4) == Some(&color[..])
        })
    });
    assert_center(&frame, color);
}

fn assert_center(frame: &CapturedFrame, color: [u8; 4]) {
    assert_pixel(frame, frame.width / 2, frame.height / 2, color);
}

fn assert_pixel(frame: &CapturedFrame, x: u32, y: u32, color: [u8; 4]) {
    assert!(frame.width > 0 && frame.height > 0);
    assert_eq!(
        frame.pixels.len(),
        (frame.width * frame.height * 4) as usize
    );
    let offset = (frame.width * y + x) as usize * 4;
    assert_eq!(frame.pixels[offset..offset + 4], color);
}

struct Client {
    queue: EventQueue<FixtureState>,
    state: FixtureState,
    compositor: wl_compositor::WlCompositor,
    shm: wl_shm::WlShm,
    shell: xdg_wm_base::XdgWmBase,
}

#[derive(Default)]
struct FixtureState {
    configured: bool,
}

struct Fixture {
    surface: wl_surface::WlSurface,
    xdg_surface: xdg_surface::XdgSurface,
    toplevel: xdg_toplevel::XdgToplevel,
}

impl Client {
    fn connect() -> Self {
        let connection = Connection::connect_to_env().unwrap();
        let (globals, queue) = registry_queue_init(&connection).unwrap();
        let handle = queue.handle();
        Self {
            queue,
            state: FixtureState::default(),
            compositor: globals.bind(&handle, 1..=1, ()).unwrap(),
            shm: globals.bind(&handle, 1..=1, ()).unwrap(),
            shell: globals.bind(&handle, 1..=1, ()).unwrap(),
        }
    }

    fn open(&mut self, title: &str) -> Fixture {
        let handle = self.queue.handle();
        let surface = self.compositor.create_surface(&handle, ());
        let xdg_surface = self.shell.get_xdg_surface(&surface, &handle, ());
        let toplevel = xdg_surface.get_toplevel(&handle, ());
        toplevel.set_title(title.into());
        toplevel.set_app_id("desktop-windows-fixture".into());
        self.state.configured = false;
        surface.commit();
        wait_for(|| {
            self.roundtrip();
            self.state.configured.then_some(())
        });
        Fixture {
            surface,
            xdg_surface,
            toplevel,
        }
    }

    fn draw(&mut self, fixture: &Fixture, width: i32, height: i32, rgba: [u8; 4]) {
        self.draw_split(fixture, width, height, rgba, rgba);
    }

    fn draw_split(
        &mut self,
        fixture: &Fixture,
        width: i32,
        height: i32,
        top: [u8; 4],
        bottom: [u8; 4],
    ) {
        let fd = memfd_create("desktop-windows-fixture", MemfdFlags::CLOEXEC).unwrap();
        let len = width * height * 4;
        let mut file = File::from(fd);
        for (rgba, rows) in [(top, height / 2), (bottom, height - height / 2)] {
            let argb = u32::from_be_bytes([rgba[3], rgba[0], rgba[1], rgba[2]]);
            file.write_all(&argb.to_ne_bytes().repeat((width * rows) as usize))
                .unwrap();
        }

        let handle = self.queue.handle();
        let pool = self
            .shm
            .create_pool(std::os::fd::AsFd::as_fd(&file), len, &handle, ());
        let buffer = pool.create_buffer(
            0,
            width,
            height,
            width * 4,
            wl_shm::Format::Xrgb8888,
            &handle,
            (),
        );
        fixture.xdg_surface.set_window_geometry(0, 0, width, height);
        fixture.surface.attach(Some(&buffer), 0, 0);
        fixture.surface.damage(0, 0, width, height);
        fixture.surface.commit();
        pool.destroy();
        self.roundtrip();
    }

    fn close(&mut self, fixture: Fixture) {
        fixture.toplevel.destroy();
        fixture.xdg_surface.destroy();
        fixture.surface.destroy();
        self.roundtrip();
    }

    fn roundtrip(&mut self) {
        self.queue.roundtrip(&mut self.state).unwrap();
    }
}

delegate_noop!(FixtureState: ignore wl_compositor::WlCompositor);
delegate_noop!(FixtureState: ignore wl_surface::WlSurface);
delegate_noop!(FixtureState: ignore wl_shm::WlShm);
delegate_noop!(FixtureState: ignore wl_shm_pool::WlShmPool);
delegate_noop!(FixtureState: ignore wl_buffer::WlBuffer);
delegate_noop!(FixtureState: ignore xdg_toplevel::XdgToplevel);

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for FixtureState {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for FixtureState {
    fn event(
        _: &mut Self,
        shell: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            shell.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for FixtureState {
    fn event(
        state: &mut Self,
        surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            surface.ack_configure(serial);
            state.configured = true;
        }
    }
}
