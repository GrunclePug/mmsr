#![cfg(target_os = "linux")]

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use desktop_windows::{
    focus_window, focused_window, list_windows, CaptureEnd, CaptureIndicator, CaptureOptions,
    CapturedFrame, Error, FramePacing, Passthrough, WindowCapture, WindowInfo,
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
#[ignore = "requires a private Wayland compositor with ext-foreign-toplevel-list"]
fn lists_portable_wayland_toplevels() {
    private_wayland();
    let mut client = Client::connect();
    let fixture = client.open("Desktop Windows portable fixture");
    client.draw(&fixture, 320, 240, RED);
    let info = wait_for(|| listed("Desktop Windows portable fixture"));
    assert_eq!(
        info.id,
        listed("Desktop Windows portable fixture").unwrap().id
    );
    assert_eq!((info.process_id, info.width, info.height), (0, 0, 0));
    assert_eq!(info.executable_name, None);
    assert!(matches!(
        WindowCapture::start(info.id, &CaptureOptions::default()),
        Err(Error::UnsupportedFeature(_))
    ));
    client.close(fixture);
    wait_for(|| {
        listed("Desktop Windows portable fixture")
            .is_none()
            .then_some(())
    });
}

fn private_wayland() -> PathBuf {
    assert_eq!(
        std::env::var("DESKTOP_WINDOWS_ISOLATED_TEST").as_deref(),
        Ok("1")
    );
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

fn assert_center(frame: &CapturedFrame, color: [u8; 4]) {
    assert!(frame.width > 0 && frame.height > 0);
    assert_eq!(
        frame.pixels.len(),
        (frame.width * frame.height * 4) as usize
    );
    let center = (frame.width * (frame.height / 2) + frame.width / 2) as usize * 4;
    assert_eq!(frame.pixels[center..center + 4], color);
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
        let fd = memfd_create("desktop-windows-fixture", MemfdFlags::CLOEXEC).unwrap();
        let len = width * height * 4;
        let argb = u32::from_be_bytes([rgba[3], rgba[0], rgba[1], rgba[2]]);
        let mut file = File::from(fd);
        file.write_all(&argb.to_ne_bytes().repeat((width * height) as usize))
            .unwrap();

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
