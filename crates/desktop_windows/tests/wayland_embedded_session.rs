//! End-to-end tests of the unprivileged embedded Wayland session and its
//! 3D-projected pointer, scroll, drag, right-click, look-around, and keyboard
//! passthrough using a real `wayland-client` fixture application over the real
//! Unix socket.
#![cfg(target_os = "linux")]

use std::fs::File;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::ptr::NonNull;
use std::thread;
use std::time::{Duration, Instant};

use desktop_windows::{
    list_windows, start_embedded_session, CaptureEnd, CaptureOptions, CapturedFrame, Foreground,
    FramePacing, FrameProjection, Passthrough, PassthroughAim, PassthroughEvent, PointerButton,
    ScanCode, WindowCapture, WindowInfo,
};
use raw_window_handle::{RawWindowHandle, WaylandWindowHandle};
use rustix::fs::{memfd_create, MemfdFlags};
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_keyboard, wl_pointer, wl_registry, wl_seat, wl_shm, wl_shm_pool,
    wl_surface,
};
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, QueueHandle, WEnum};
use wayland_protocols::xdg::shell::client::{
    xdg_popup, xdg_positioner, xdg_surface, xdg_toplevel, xdg_wm_base,
};

const TOP_RED: [u8; 4] = [210, 40, 30, 255];
const BOTTOM_BLUE: [u8; 4] = [30, 80, 220, 255];
const GREEN: [u8; 4] = [40, 180, 75, 255];
const POPUP_YELLOW: [u8; 4] = [240, 210, 40, 255];

const BTN_LEFT: u32 = 0x110;
const BTN_RIGHT: u32 = 0x111;
const KEY_W: u32 = 17;
const KEY_A: u32 = 30;
const KEY_LEFTSHIFT: u32 = 42;
const KEY_RIGHTCTRL: u32 = 97;

#[test]
fn embedded_session_captures_and_passes_pointer_wheel_and_keyboard_parity() {
    // Keep the test strictly isolated from the user's live desktop session
    // and self-contained without spawning xwayland-satellite.
    std::env::set_var("DESKTOP_WINDOWS_NO_XWAYLAND", "1");
    std::env::remove_var("WAYLAND_DISPLAY");
    std::env::remove_var("DISPLAY");
    std::env::remove_var("NIRI_SOCKET");
    let _runtime = TempRuntimeDir::new();

    let session = start_embedded_session().expect("embedded Wayland session starts unprivileged");
    assert!(session.socket_path.exists());

    let mut client = EmbeddedClient::connect(&session.socket_path);
    let win = client.open("Embedded Parity Fixture");
    client.draw_split(&win, 400, 200, TOP_RED, BOTTOM_BLUE);

    let info = wait_for(&mut client, |_| listed_embedded("Embedded Parity Fixture"));
    assert!(info.id.is_embedded());
    assert_eq!(info.process_id, std::process::id());
    assert_eq!((info.width, info.height), (400, 200));

    // Verify capture frame orientation (top red, bottom blue) and RGBA channels.
    let capture = WindowCapture::start(
        info.id,
        &CaptureOptions {
            pacing: FramePacing::Native,
            ..Default::default()
        },
    )
    .expect("embedded capture starts");
    let frame = wait_for(&mut client, |_| capture.take_frame());
    assert_eq!((frame.width, frame.height), (400, 200));
    assert_pixel(&frame, 200, 40, TOP_RED);
    assert_pixel(&frame, 200, 160, BOTTOM_BLUE);

    // Start unprivileged passthrough and register the embedded window as guest.
    let raw = RawWindowHandle::Wayland(WaylandWindowHandle::new(NonNull::dangling()));
    let passthrough = Passthrough::start(raw).expect("Wayland passthrough starts unprivileged");
    passthrough.set_guest_windows(&[info.id]);
    passthrough.set_reserved_buttons(&[PointerButton::Secondary]);
    passthrough.set_release_keys(&[ScanCode(KEY_RIGHTCTRL)]);

    // Host draws the 400x200 window scaled 0.5x at host pixels [100..300, 50..150].
    let projection = FrameProjection {
        host_from_frame: [[200.0, 0.0, 100.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
    };
    passthrough.notify_host_pointer(Some([200.0, 100.0]), [1280, 720], 1.0);
    passthrough
        .aim(Some(PassthroughAim {
            window: info.id,
            projection,
        }))
        .unwrap();
    // Embedded windows keep host hit-testing on (no click-through or cursor warping).
    assert!(!passthrough.wants_host_click_through());
    assert!(passthrough.in_front());

    // 1. Hover lands at exact 3D-projected center (0.5, 0.5) -> (200, 100) on 400x200 window.
    wait_for(&mut client, |state| {
        state
            .pointer_pos
            .filter(|&(x, y)| (x - 200.0).abs() < 1.0 && (y - 100.0).abs() < 1.0)
    });

    // 2. Primary click focuses the window, emits WindowPressed, and holds pointer during drag.
    assert!(passthrough.forward_host_button(PointerButton::Primary, true));
    assert!(passthrough.window_holds_pointer());
    assert_eq!(passthrough.foreground(), Foreground::Window(info.id));
    assert!(passthrough
        .take_events()
        .contains(&PassthroughEvent::WindowPressed(info.id)));
    wait_for(&mut client, |state| {
        state
            .buttons
            .iter()
            .any(|&(b, p)| b == BTN_LEFT && p)
            .then_some(())
    });

    // 3. Drag off the right edge of the quad (host x=350 -> u=1.25 -> guest x=500)
    //    keeps routing to the window until release.
    passthrough.notify_host_pointer(Some([350.0, 100.0]), [1280, 720], 1.0);
    wait_for(&mut client, |state| {
        state
            .pointer_pos
            .filter(|&(x, y)| (x - 500.0).abs() < 1.0 && (y - 100.0).abs() < 1.0)
    });
    assert!(passthrough.forward_host_button(PointerButton::Primary, false));
    assert!(!passthrough.window_holds_pointer());
    wait_for(&mut client, |state| {
        state
            .buttons
            .iter()
            .any(|&(b, p)| b == BTN_LEFT && !p)
            .then_some(())
    });

    // 4. Scroll wheel over the window reaches the application.
    passthrough.notify_host_pointer(Some([150.0, 75.0]), [1280, 720], 1.0);
    assert!(passthrough.forward_host_wheel(0.0, 1.0, true));
    wait_for(&mut client, |state| {
        (!state.axis_events.is_empty()).then_some(())
    });

    // 5. Right button stays reserved for the viewer (not consumed by forward_host_button);
    //    a plain right-click passed via `click(Secondary)` lands at the off-center cursor
    //    (host 150, 75 -> guest 100, 50) even if `host_holds_input` is still set from the
    //    press frame before PostUpdate clears it.
    assert!(!passthrough.forward_host_button(PointerButton::Secondary, true));
    passthrough.set_host_holds_input(true);
    assert!(!passthrough.forward_host_button(PointerButton::Secondary, false));
    passthrough.click(PointerButton::Secondary);
    passthrough.set_host_holds_input(false);
    wait_for(&mut client, |state| {
        (state.buttons.iter().any(|&(b, p)| b == BTN_RIGHT && p)
            && state.buttons.iter().any(|&(b, p)| b == BTN_RIGHT && !p)
            && state
                .pointer_pos
                .is_some_and(|(x, y)| (x - 100.0).abs() < 1.0 && (y - 50.0).abs() < 1.0))
        .then_some(())
    });

    // 6. Typing reaches the focused embedded window; holding a key into look-around
    //    releases it in the embedded compositor so it never sticks; WASD during look-around
    //    stays with the viewer without taking keyboard focus away; and `Right Ctrl`
    //    is swallowed and returns keyboard focus to the host.
    assert!(passthrough.forward_host_key(ScanCode(KEY_A), true));
    wait_for(&mut client, |state| {
        state
            .keys
            .iter()
            .any(|&(k, p)| k == KEY_A && p)
            .then_some(())
    });

    passthrough.set_host_holds_input(true);
    // Held KEY_A is automatically released in the embedded client when look begins.
    wait_for(&mut client, |state| {
        state
            .keys
            .iter()
            .any(|&(k, p)| k == KEY_A && !p)
            .then_some(())
    });
    assert!(!passthrough.forward_host_key(ScanCode(KEY_W), true));
    assert!(!passthrough.forward_host_key(ScanCode(KEY_W), false));
    passthrough.set_host_holds_input(false);
    // Still focused after look ends.
    assert_eq!(passthrough.foreground(), Foreground::Window(info.id));
    assert!(!client.state.keys.iter().any(|&(k, _)| k == KEY_W));

    // Holding Shift when pressing Right Ctrl releases Shift in the embedded
    // compositor before clearing focus so modifiers never stick.
    client.state.keys.clear();
    assert!(passthrough.forward_host_key(ScanCode(KEY_LEFTSHIFT), true));
    // Duplicate press while already held is ignored (no double-repeat).
    assert!(passthrough.forward_host_key(ScanCode(KEY_LEFTSHIFT), true));
    wait_for(&mut client, |state| {
        state
            .keys
            .iter()
            .any(|&(k, p)| k == KEY_LEFTSHIFT && p)
            .then_some(())
    });
    assert_eq!(
        client
            .state
            .keys
            .iter()
            .filter(|&&(k, p)| k == KEY_LEFTSHIFT && p)
            .count(),
        1
    );

    assert!(passthrough.forward_host_key(ScanCode(KEY_RIGHTCTRL), true));
    assert!(passthrough.forward_host_key(ScanCode(KEY_RIGHTCTRL), false));
    assert_eq!(passthrough.foreground(), Foreground::Host);
    assert!(passthrough
        .take_events()
        .contains(&PassthroughEvent::ReleaseKeyPressed));
    wait_for(&mut client, |state| {
        state
            .keys
            .iter()
            .any(|&(k, p)| k == KEY_LEFTSHIFT && !p)
            .then_some(())
    });
    assert!(!client.state.keys.iter().any(|&(k, _)| k == KEY_RIGHTCTRL));

    // Wheel outside the quad when not dragging is NOT forwarded to the window.
    passthrough.notify_host_pointer(Some([600.0, 100.0]), [1280, 720], 1.0);
    assert!(!passthrough.forward_host_wheel(0.0, 1.0, true));

    // Re-focus, hold Shift, and verify `take_foreground()` releases Shift too.
    passthrough.notify_host_pointer(Some([200.0, 100.0]), [1280, 720], 1.0);
    assert!(passthrough.forward_host_button(PointerButton::Primary, true));
    assert!(passthrough.forward_host_button(PointerButton::Primary, false));
    client.state.keys.clear();
    assert!(passthrough.forward_host_key(ScanCode(KEY_LEFTSHIFT), true));
    wait_for(&mut client, |state| {
        state
            .keys
            .iter()
            .any(|&(k, p)| k == KEY_LEFTSHIFT && p)
            .then_some(())
    });
    passthrough.take_foreground();
    wait_for(&mut client, |state| {
        state
            .keys
            .iter()
            .any(|&(k, p)| k == KEY_LEFTSHIFT && !p)
            .then_some(())
    });

    // Re-focus, hold Shift, and verify `release_host_input()` (host OS focus
    // loss) releases Shift AND clears embedded foreground focus.
    assert!(passthrough.forward_host_button(PointerButton::Primary, true));
    assert!(passthrough.forward_host_button(PointerButton::Primary, false));
    assert_eq!(passthrough.foreground(), Foreground::Window(info.id));
    client.state.keys.clear();
    assert!(passthrough.forward_host_key(ScanCode(KEY_LEFTSHIFT), true));
    wait_for(&mut client, |state| {
        state
            .keys
            .iter()
            .any(|&(k, p)| k == KEY_LEFTSHIFT && p)
            .then_some(())
    });
    passthrough.release_host_input();
    assert_eq!(passthrough.foreground(), Foreground::Host);
    wait_for(&mut client, |state| {
        state
            .keys
            .iter()
            .any(|&(k, p)| k == KEY_LEFTSHIFT && !p)
            .then_some(())
    });

    // Mid-drag aim loss STILL delivers the button release cleanly.
    client.state.buttons.clear();
    assert!(passthrough.forward_host_button(PointerButton::Primary, true));
    wait_for(&mut client, |state| {
        state
            .buttons
            .iter()
            .any(|&(b, p)| b == BTN_LEFT && p)
            .then_some(())
    });
    passthrough.aim(None).unwrap();
    assert!(passthrough.forward_host_button(PointerButton::Primary, false));
    wait_for(&mut client, |state| {
        state
            .buttons
            .iter()
            .any(|&(b, p)| b == BTN_LEFT && !p)
            .then_some(())
    });
    passthrough
        .aim(Some(PassthroughAim {
            window: info.id,
            projection,
        }))
        .unwrap();

    // 7. Nested xdg_popups composite in front-to-back order (child over parent)
    //    and receive pointer clicks.
    let popup = client.open_popup(&win.xdg_surface, 60, 40, 120, 80, POPUP_YELLOW);
    let child_popup = client.open_popup(&popup.xdg_surface, 20, 15, 60, 40, GREEN);
    let with_popup = wait_for(&mut client, |_| {
        capture.take_frame().filter(|f| {
            let parent_off = (50 * f.width + 70) as usize * 4;
            let child_off = (70 * f.width + 100) as usize * 4;
            f.pixels.get(parent_off..parent_off + 4) == Some(&POPUP_YELLOW)
                && f.pixels.get(child_off..child_off + 4) == Some(&GREEN)
        })
    });
    assert_pixel(&with_popup, 70, 50, POPUP_YELLOW);
    assert_pixel(&with_popup, 100, 70, GREEN);
    // Click inside child popup at guest (100, 70) -> u=0.25, v=0.35 -> host (150, 85).
    passthrough.notify_host_pointer(Some([150.0, 85.0]), [1280, 720], 1.0);
    assert!(passthrough.forward_host_button(PointerButton::Primary, true));
    assert!(passthrough.forward_host_button(PointerButton::Primary, false));
    wait_for(&mut client, |state| {
        state
            .last_entered_surface
            .as_ref()
            .is_some_and(|entered| entered == &child_popup.surface)
            .then_some(())
    });
    client.close_popup(child_popup);
    client.close_popup(popup);

    // 8. Resize and closure are reported cleanly through WindowCapture.
    client.draw_split(&win, 320, 160, GREEN, GREEN);
    let resized = wait_for(&mut client, |_| {
        capture
            .take_frame()
            .filter(|f| (f.width, f.height) == (320, 160))
    });
    assert_pixel(&resized, 160, 80, GREEN);

    client.close(win);
    assert_eq!(
        wait_for(&mut client, |_| capture.ended()),
        CaptureEnd::WindowClosed
    );
}

struct TempRuntimeDir(std::path::PathBuf);

impl TempRuntimeDir {
    fn new() -> Self {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("desktop-windows-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::env::set_var("XDG_RUNTIME_DIR", &dir);
        Self(dir)
    }
}

impl Drop for TempRuntimeDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn listed_embedded(title: &str) -> Option<WindowInfo> {
    list_windows()
        .ok()?
        .into_iter()
        .find(|w| w.id.is_embedded() && w.title == title)
}

#[track_caller]
fn wait_for<T>(
    client: &mut EmbeddedClient,
    mut sample: impl FnMut(&ClientState) -> Option<T>,
) -> T {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        client.pump();
        if let Some(value) = sample(&client.state) {
            return value;
        }
        assert!(Instant::now() < deadline, "embedded fixture timed out");
        thread::sleep(Duration::from_millis(15));
    }
}

fn assert_pixel(frame: &CapturedFrame, x: u32, y: u32, expected: [u8; 4]) {
    let offset = (y * frame.width + x) as usize * 4;
    let actual = &frame.pixels[offset..offset + 4];
    assert_eq!(actual, expected, "pixel at ({x}, {y})");
}

struct EmbeddedClient {
    queue: EventQueue<ClientState>,
    state: ClientState,
    compositor: wl_compositor::WlCompositor,
    shm: wl_shm::WlShm,
    shell: xdg_wm_base::XdgWmBase,
    _seat: wl_seat::WlSeat,
    _pointer: wl_pointer::WlPointer,
    _keyboard: wl_keyboard::WlKeyboard,
}

#[derive(Default)]
struct ClientState {
    configured: bool,
    pointer_pos: Option<(f64, f64)>,
    last_entered_surface: Option<wl_surface::WlSurface>,
    buttons: Vec<(u32, bool)>,
    axis_events: Vec<(u32, f64)>,
    keys: Vec<(u32, bool)>,
}

struct FixtureWin {
    surface: wl_surface::WlSurface,
    xdg_surface: xdg_surface::XdgSurface,
    toplevel: xdg_toplevel::XdgToplevel,
}

struct FixturePopup {
    surface: wl_surface::WlSurface,
    xdg_surface: xdg_surface::XdgSurface,
    popup: xdg_popup::XdgPopup,
}

impl EmbeddedClient {
    fn connect(socket_path: &std::path::Path) -> Self {
        let stream = UnixStream::connect(socket_path).expect("connect to embedded Wayland socket");
        let connection = Connection::from_socket(stream).expect("open Wayland connection");
        let (globals, mut queue) = registry_queue_init(&connection).unwrap();
        let qh = queue.handle();
        let compositor: wl_compositor::WlCompositor = globals.bind(&qh, 1..=4, ()).unwrap();
        let shm: wl_shm::WlShm = globals.bind(&qh, 1..=1, ()).unwrap();
        let shell: xdg_wm_base::XdgWmBase = globals.bind(&qh, 1..=2, ()).unwrap();
        let seat: wl_seat::WlSeat = globals.bind(&qh, 1..=7, ()).unwrap();
        let pointer = seat.get_pointer(&qh, ());
        let keyboard = seat.get_keyboard(&qh, ());
        let mut state = ClientState::default();
        queue.roundtrip(&mut state).unwrap();
        Self {
            queue,
            state,
            compositor,
            shm,
            shell,
            _seat: seat,
            _pointer: pointer,
            _keyboard: keyboard,
        }
    }

    fn open(&mut self, title: &str) -> FixtureWin {
        let qh = self.queue.handle();
        let surface = self.compositor.create_surface(&qh, ());
        let xdg_surface = self.shell.get_xdg_surface(&surface, &qh, ());
        let toplevel = xdg_surface.get_toplevel(&qh, ());
        toplevel.set_title(title.into());
        toplevel.set_app_id("embedded-parity-fixture".into());
        self.state.configured = false;
        surface.commit();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.state.configured {
            assert!(Instant::now() < deadline, "xdg configure timed out");
            self.pump();
            thread::sleep(Duration::from_millis(10));
        }
        FixtureWin {
            surface,
            xdg_surface,
            toplevel,
        }
    }

    fn draw_split(
        &mut self,
        win: &FixtureWin,
        width: i32,
        height: i32,
        top_rgba: [u8; 4],
        bottom_rgba: [u8; 4],
    ) {
        let fd = memfd_create("embedded-fixture", MemfdFlags::CLOEXEC).unwrap();
        let len = width * height * 4;
        let top_px =
            u32::from_be_bytes([top_rgba[3], top_rgba[0], top_rgba[1], top_rgba[2]]).to_ne_bytes();
        let bot_px = u32::from_be_bytes([
            bottom_rgba[3],
            bottom_rgba[0],
            bottom_rgba[1],
            bottom_rgba[2],
        ])
        .to_ne_bytes();
        let half = (height / 2) as usize;
        let mut bytes = Vec::with_capacity(len as usize);
        for y in 0..height as usize {
            let px = if y < half { top_px } else { bot_px };
            for _ in 0..width as usize {
                bytes.extend_from_slice(&px);
            }
        }
        let mut file = File::from(fd);
        file.write_all(&bytes).unwrap();

        let qh = self.queue.handle();
        let pool = self
            .shm
            .create_pool(std::os::fd::AsFd::as_fd(&file), len, &qh, ());
        let buffer = pool.create_buffer(
            0,
            width,
            height,
            width * 4,
            wl_shm::Format::Xrgb8888,
            &qh,
            (),
        );
        win.xdg_surface.set_window_geometry(0, 0, width, height);
        win.surface.attach(Some(&buffer), 0, 0);
        win.surface.damage(0, 0, width, height);
        win.surface.commit();
        pool.destroy();
        self.pump();
    }

    fn open_popup(
        &mut self,
        parent: &xdg_surface::XdgSurface,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        color: [u8; 4],
    ) -> FixturePopup {
        let qh = self.queue.handle();
        let positioner = self.shell.create_positioner(&qh, ());
        positioner.set_size(width, height);
        positioner.set_anchor_rect(x, y, 1, 1);
        positioner.set_anchor(xdg_positioner::Anchor::TopLeft);
        positioner.set_gravity(xdg_positioner::Gravity::BottomRight);

        let surface = self.compositor.create_surface(&qh, ());
        let xdg_surface = self.shell.get_xdg_surface(&surface, &qh, ());
        let popup = xdg_surface.get_popup(Some(parent), &positioner, &qh, ());
        positioner.destroy();

        self.state.configured = false;
        surface.commit();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.state.configured {
            assert!(Instant::now() < deadline, "xdg_popup configure timed out");
            self.pump();
            thread::sleep(Duration::from_millis(10));
        }

        let fd = memfd_create("embedded-popup", MemfdFlags::CLOEXEC).unwrap();
        let len = width * height * 4;
        let px = u32::from_be_bytes([color[3], color[0], color[1], color[2]]).to_ne_bytes();
        let mut bytes = Vec::with_capacity(len as usize);
        for _ in 0..(width * height) as usize {
            bytes.extend_from_slice(&px);
        }
        let mut file = File::from(fd);
        file.write_all(&bytes).unwrap();

        let pool = self
            .shm
            .create_pool(std::os::fd::AsFd::as_fd(&file), len, &qh, ());
        let buffer = pool.create_buffer(
            0,
            width,
            height,
            width * 4,
            wl_shm::Format::Xrgb8888,
            &qh,
            (),
        );
        surface.attach(Some(&buffer), 0, 0);
        surface.damage(0, 0, width, height);
        surface.commit();
        pool.destroy();
        self.pump();

        FixturePopup {
            surface,
            xdg_surface,
            popup,
        }
    }

    fn close_popup(&mut self, popup: FixturePopup) {
        popup.popup.destroy();
        popup.xdg_surface.destroy();
        popup.surface.destroy();
        self.pump();
    }

    fn close(&mut self, win: FixtureWin) {
        win.toplevel.destroy();
        win.xdg_surface.destroy();
        win.surface.destroy();
        self.pump();
    }

    fn pump(&mut self) {
        let _ = self.queue.roundtrip(&mut self.state);
    }
}

delegate_noop!(ClientState: ignore wl_compositor::WlCompositor);
delegate_noop!(ClientState: ignore wl_surface::WlSurface);
delegate_noop!(ClientState: ignore wl_shm::WlShm);
delegate_noop!(ClientState: ignore wl_shm_pool::WlShmPool);
delegate_noop!(ClientState: ignore wl_buffer::WlBuffer);
delegate_noop!(ClientState: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(ClientState: ignore xdg_positioner::XdgPositioner);
delegate_noop!(ClientState: ignore xdg_popup::XdgPopup);
delegate_noop!(ClientState: ignore wl_seat::WlSeat);

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for ClientState {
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

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for ClientState {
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

impl Dispatch<xdg_surface::XdgSurface, ()> for ClientState {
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

impl Dispatch<wl_pointer::WlPointer, ()> for ClientState {
    fn event(
        state: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                surface,
                surface_x,
                surface_y,
                ..
            } => {
                state.last_entered_surface = Some(surface);
                state.pointer_pos = Some((surface_x, surface_y));
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state.pointer_pos = Some((surface_x, surface_y));
            }
            wl_pointer::Event::Button {
                button,
                state: btn_state,
                ..
            } => {
                let pressed = matches!(btn_state, WEnum::Value(wl_pointer::ButtonState::Pressed));
                state.buttons.push((button, pressed));
            }
            wl_pointer::Event::Axis { axis, value, .. } => {
                let axis_id = match axis {
                    WEnum::Value(wl_pointer::Axis::VerticalScroll) => 0,
                    WEnum::Value(wl_pointer::Axis::HorizontalScroll) => 1,
                    _ => 2,
                };
                state.axis_events.push((axis_id, value));
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for ClientState {
    fn event(
        state: &mut Self,
        _: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_keyboard::Event::Key {
            key,
            state: key_state,
            ..
        } = event
        {
            let pressed = matches!(key_state, WEnum::Value(wl_keyboard::KeyState::Pressed));
            state.keys.push((key, pressed));
        }
    }
}
