//! Captures and uses a real window this test builds: a red top-level window
//! holding a push button, run on its own thread like another application's
//! would be. Needs an interactive desktop.
//!
//! The passthrough tests move the real pointer and click with it, so they
//! only run when asked, with nobody using the desktop:
//! `cargo test -p desktop_windows --test win32_fixture_window -- --ignored`.
#![cfg(windows)]

use std::ffi::c_void;
use std::num::NonZeroIsize;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex, Once};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use desktop_windows::{
    list_windows, CaptureEnd, CaptureOptions, Foreground, FrameProjection, Passthrough,
    PassthroughAim, PassthroughEvent, PointerButton, WindowCapture, WindowId,
};
use raw_window_handle::{RawWindowHandle, Win32WindowHandle};
use windows::core::{w, HSTRING};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
use windows::Win32::Graphics::Gdi::{
    ClientToScreen, CreateRectRgn, CreateSolidBrush, DeleteObject, GetWindowRgn, COMPLEXREGION,
    GDI_REGION_TYPE,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    SendInput, INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEINPUT, MOUSE_EVENT_FLAGS,
};
use windows::Win32::UI::Input::{
    GetRegisteredRawInputDevices, RegisterRawInputDevices, RAWINPUTDEVICE, RIDEV_DEVNOTIFY,
    RIDEV_INPUTSINK, RIDEV_REMOVE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
    GetWindowLongPtrW, GetWindowRect, GetWindowThreadProcessId, PostMessageW, PostQuitMessage,
    PostThreadMessageW, RegisterClassW, SetCursorPos, SetLayeredWindowAttributes,
    SetWindowLongPtrW, TranslateMessage, BN_CLICKED, BS_PUSHBUTTON, GWL_EXSTYLE, HMENU, LWA_ALPHA,
    MSG, WINDOW_EX_STYLE, WINDOW_STYLE, WM_CLOSE, WM_COMMAND, WM_DESTROY, WM_QUIT, WM_RBUTTONDOWN,
    WNDCLASSW, WS_CHILD, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT, WS_OVERLAPPEDWINDOW, WS_POPUP, WS_VISIBLE,
};

const BUTTON_ID: usize = 1001;
/// What `GetWindowRgn` answers for a window without a region of its own.
const GDI_ERROR_REGION: GDI_REGION_TYPE = GDI_REGION_TYPE(0);
const FIXTURE_CLASS: windows::core::PCWSTR = w!("desktop_windows_test_fixture");
const HOST_CLASS: windows::core::PCWSTR = w!("desktop_windows_test_host");
const WAIT_LIMIT: Duration = Duration::from_secs(5);
/// The host stands in for the caller's window: here, and this large.
const HOST_RECT: RECT = RECT {
    left: 200,
    top: 160,
    right: 900,
    bottom: 660,
};
/// Where the host draws the fixture's frame, and at what scale.
const DRAWN_AT: (f64, f64) = (60.0, 40.0);
const DRAWN_SCALE: f64 = 0.5;

static BUTTON_CLICKS: AtomicU32 = AtomicU32::new(0);
static HOST_RIGHT_PRESSES: AtomicU32 = AtomicU32::new(0);
static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);
/// One fixture at a time: they share the counters, and two windows fighting
/// over the foreground would make focus nondeterministic.
static ONE_FIXTURE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// HWNDs as integers, so they can cross threads.
struct Fixture {
    title: String,
    window: isize,
    button: isize,
    thread: Option<JoinHandle<()>>,
}

impl Fixture {
    fn open() -> Self {
        let title = format!(
            "desktop_windows fixture {} {}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        );
        BUTTON_CLICKS.store(0, Ordering::SeqCst);
        let (sender, receiver) = mpsc::channel();
        let thread_title = title.clone();
        let thread = thread::spawn(move || run_fixture_window(&thread_title, sender));
        let (window, button) = receiver.recv().expect("the fixture window opens");
        Self {
            title,
            window,
            button,
            thread: Some(thread),
        }
    }

    fn id(&self) -> WindowId {
        list_windows()
            .expect("windows can be listed")
            .into_iter()
            .find(|info| info.title == self.title)
            .expect("the fixture window is listed")
            .id
    }

    /// Where the center of `child` is in the captured frame.
    fn frame_point_of(&self, child: isize) -> [f64; 2] {
        let mut child_rect = RECT::default();
        unsafe { GetWindowRect(hwnd(child), &mut child_rect) }.expect("the child has a rect");
        let center = POINT {
            x: (child_rect.left + child_rect.right) / 2,
            y: (child_rect.top + child_rect.bottom) / 2,
        };
        self.frame_point_of_screen(center)
    }

    fn frame_point_of_screen(&self, screen: POINT) -> [f64; 2] {
        let bounds = self.frame_bounds();
        [
            f64::from(screen.x - bounds.left) / f64::from(bounds.right - bounds.left),
            f64::from(screen.y - bounds.top) / f64::from(bounds.bottom - bounds.top),
        ]
    }

    fn frame_bounds(&self) -> RECT {
        let mut bounds = RECT::default();
        unsafe {
            DwmGetWindowAttribute(
                hwnd(self.window),
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&raw mut bounds).cast(),
                size_of::<RECT>() as u32,
            )
        }
        .expect("the fixture has frame bounds");
        bounds
    }

    fn origin(&self) -> POINT {
        let mut rect = RECT::default();
        unsafe { GetWindowRect(hwnd(self.window), &mut rect) }.expect("the fixture has a rect");
        POINT {
            x: rect.left,
            y: rect.top,
        }
    }

    fn close(&mut self) {
        if let Some(thread) = self.thread.take() {
            unsafe { PostMessageW(Some(hwnd(self.window)), WM_CLOSE, WPARAM(0), LPARAM(0)) }
                .expect("the fixture accepts WM_CLOSE");
            thread.join().expect("the fixture thread exits cleanly");
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.close();
    }
}

/// A topmost window of this process that stands in for the caller's: all but
/// transparent, and letting the pointer through until told otherwise.
struct Host {
    window: isize,
    thread: Option<JoinHandle<()>>,
}

impl Host {
    fn open() -> Self {
        HOST_RIGHT_PRESSES.store(0, Ordering::SeqCst);
        let (sender, receiver) = mpsc::channel();
        let thread = thread::spawn(move || run_host_window(sender));
        let window = receiver.recv().expect("the host window opens");
        Self {
            window,
            thread: Some(thread),
        }
    }

    fn handle(&self) -> RawWindowHandle {
        let window = NonZeroIsize::new(self.window).expect("the host has a handle");
        RawWindowHandle::Win32(Win32WindowHandle::new(window))
    }

    fn let_pointer_through(&self, through: bool) {
        let style = unsafe { GetWindowLongPtrW(hwnd(self.window), GWL_EXSTYLE) };
        let transparent = WS_EX_TRANSPARENT.0 as isize;
        let style = if through {
            style | transparent
        } else {
            style & !transparent
        };
        unsafe { SetWindowLongPtrW(hwnd(self.window), GWL_EXSTYLE, style) };
    }

    /// The fixture's frame as this host draws it.
    fn projection(fixture: &Fixture) -> FrameProjection {
        let bounds = fixture.frame_bounds();
        let width = f64::from(bounds.right - bounds.left) * DRAWN_SCALE;
        let height = f64::from(bounds.bottom - bounds.top) * DRAWN_SCALE;
        FrameProjection {
            host_from_frame: [
                [width, 0.0, DRAWN_AT.0],
                [0.0, height, DRAWN_AT.1],
                [0.0, 0.0, 1.0],
            ],
        }
    }

    /// The screen pixel where this host draws `frame_point` of the fixture.
    fn screen_point(&self, fixture: &Fixture, frame_point: [f64; 2]) -> POINT {
        let [[width, _, left], [_, height, top], _] = Self::projection(fixture).host_from_frame;
        let mut origin = POINT::default();
        let _ = unsafe { ClientToScreen(hwnd(self.window), &mut origin) };
        POINT {
            x: origin.x + (left + frame_point[0] * width) as i32,
            y: origin.y + (top + frame_point[1] * height) as i32,
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ =
                unsafe { PostMessageW(Some(hwnd(self.window)), WM_CLOSE, WPARAM(0), LPARAM(0)) };
            let _ = thread.join();
        }
    }
}

/// Puts the pointer back where the user left it.
struct PointerRestorer(POINT);

impl PointerRestorer {
    fn save() -> Self {
        let mut pointer = POINT::default();
        unsafe { GetCursorPos(&mut pointer) }.expect("the pointer can be read");
        Self(pointer)
    }
}

impl Drop for PointerRestorer {
    fn drop(&mut self) {
        let _ = unsafe { SetCursorPos(self.0.x, self.0.y) };
    }
}

fn hwnd(raw: isize) -> HWND {
    HWND(raw as *mut c_void)
}

fn run_fixture_window(title: &str, opened: mpsc::Sender<(isize, isize)>) {
    // Physical pixels everywhere, so the test's geometry matches the
    // capture's without rescaling.
    unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let instance = unsafe { GetModuleHandleW(None) }.expect("the module handle is available");
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        let class = WNDCLASSW {
            lpfnWndProc: Some(fixture_window_procedure),
            hInstance: instance.into(),
            lpszClassName: FIXTURE_CLASS,
            // COLORREF is 0x00BBGGRR: pure red.
            hbrBackground: unsafe { CreateSolidBrush(COLORREF(0x0000_00ff)) },
            ..Default::default()
        };
        assert_ne!(
            unsafe { RegisterClassW(&class) },
            0,
            "the fixture class registers"
        );
    });
    let create = |class: windows::core::PCWSTR,
                  text: &HSTRING,
                  style: WINDOW_STYLE,
                  rect: (i32, i32, i32, i32),
                  parent: Option<HWND>,
                  id: usize| {
        unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                class,
                text,
                style,
                rect.0,
                rect.1,
                rect.2,
                rect.3,
                parent,
                Some(HMENU(id as *mut c_void)),
                Some(instance.into()),
                None,
            )
        }
        .expect("a fixture window is created")
    };
    let window = create(
        FIXTURE_CLASS,
        &HSTRING::from(title),
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        (120, 120, 640, 420),
        None,
        0,
    );
    let button = create(
        w!("BUTTON"),
        &HSTRING::from("Press"),
        WS_CHILD | WS_VISIBLE | WINDOW_STYLE(BS_PUSHBUTTON as u32),
        (20, 80, 140, 44),
        Some(window),
        BUTTON_ID,
    );
    opened
        .send((window.0 as isize, button.0 as isize))
        .expect("the test waits for the window");
    pump_messages();
}

fn run_host_window(opened: mpsc::Sender<isize>) {
    unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let instance = unsafe { GetModuleHandleW(None) }.expect("the module handle is available");
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        let class = WNDCLASSW {
            lpfnWndProc: Some(host_window_procedure),
            hInstance: instance.into(),
            lpszClassName: HOST_CLASS,
            ..Default::default()
        };
        assert_ne!(
            unsafe { RegisterClassW(&class) },
            0,
            "the host class registers"
        );
    });
    let window = unsafe {
        CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW,
            HOST_CLASS,
            &HSTRING::from("desktop_windows test host"),
            WS_POPUP | WS_VISIBLE,
            HOST_RECT.left,
            HOST_RECT.top,
            HOST_RECT.right - HOST_RECT.left,
            HOST_RECT.bottom - HOST_RECT.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
    .expect("the host window is created");
    // Not quite invisible: a layered window whose alpha is zero never takes
    // the pointer, whatever its style says.
    unsafe { SetLayeredWindowAttributes(window, COLORREF(0), 1, LWA_ALPHA) }
        .expect("the host is layered");
    opened
        .send(window.0 as isize)
        .expect("the test waits for the host");
    pump_messages();
}

fn pump_messages() {
    let mut message = MSG::default();
    while unsafe { GetMessageW(&mut message, None, 0, 0) }.as_bool() {
        unsafe {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

unsafe extern "system" fn fixture_window_procedure(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match message {
        WM_COMMAND if wparam.0 & 0xffff == BUTTON_ID && (wparam.0 >> 16) as u32 == BN_CLICKED => {
            BUTTON_CLICKS.fetch_add(1, Ordering::SeqCst);
            LRESULT(0)
        }
        WM_DESTROY => {
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(window, message, wparam, lparam) },
    }
}

unsafe extern "system" fn host_window_procedure(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match message {
        WM_RBUTTONDOWN => {
            HOST_RIGHT_PRESSES.fetch_add(1, Ordering::SeqCst);
            LRESULT(0)
        }
        WM_DESTROY => {
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(window, message, wparam, lparam) },
    }
}

fn wait_until(mut condition: impl FnMut() -> bool) -> bool {
    let started = Instant::now();
    while started.elapsed() < WAIT_LIMIT {
        if condition() {
            return true;
        }
        thread::sleep(Duration::from_millis(10));
    }
    condition()
}

fn this_thread_in_physical_pixels() {
    unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
}

/// Presses and releases, as the user's own mouse would.
fn click_as_the_user(down: MOUSE_EVENT_FLAGS, up: MOUSE_EVENT_FLAGS) {
    let event = |flags| INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dwFlags: flags,
                ..Default::default()
            },
        },
    };
    let sent = unsafe { SendInput(&[event(down), event(up)], size_of::<INPUT>() as i32) };
    assert_eq!(sent, 2, "the click is sent");
}

#[test]
fn lists_the_window_with_its_process() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fixture = Fixture::open();
    let info = list_windows()
        .expect("windows can be listed")
        .into_iter()
        .find(|info| info.title == fixture.title)
        .expect("the fixture window is listed");
    assert_eq!(info.process_id, std::process::id());
    let executable = info
        .executable_name
        .expect("our own executable is readable");
    assert!(executable.ends_with(".exe"), "{executable}");
}

#[test]
fn captured_frames_show_the_window_at_its_frame_bounds() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    this_thread_in_physical_pixels();
    let fixture = Fixture::open();
    let capture =
        WindowCapture::start(fixture.id(), &CaptureOptions::default()).expect("capture starts");
    let mut frame = None;
    assert!(
        wait_until(|| {
            frame = capture.take_frame().or(frame.take());
            frame.is_some()
        }),
        "a frame arrives"
    );
    let frame = frame.expect("checked above");
    let bounds = fixture.frame_bounds();
    assert_eq!(
        (frame.width as i32, frame.height as i32),
        (bounds.right - bounds.left, bounds.bottom - bounds.top),
        "frames are exactly the frame bounds"
    );
    assert_eq!(
        frame.pixels.len(),
        frame.width as usize * frame.height as usize * 4
    );

    // A spot of bare client area, right of the button, must be the class's
    // red background at the matching frame pixel.
    let mut background = POINT { x: 500, y: 300 };
    let _ = unsafe { ClientToScreen(hwnd(fixture.window), &mut background) };
    let [x, y] = fixture.frame_point_of_screen(background);
    let x = (x * f64::from(frame.width)) as usize;
    let y = (y * f64::from(frame.height)) as usize;
    let offset = (y * frame.width as usize + x) * 4;
    let [red, green, blue, _] = frame.pixels[offset..offset + 4] else {
        unreachable!("four channels were sliced")
    };
    assert!(
        red > 200 && green < 60 && blue < 60,
        "expected red background, got {:?}",
        (red, green, blue)
    );
}

#[test]
fn capture_reports_when_the_window_closes() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let mut fixture = Fixture::open();
    let capture =
        WindowCapture::start(fixture.id(), &CaptureOptions::default()).expect("capture starts");
    fixture.close();
    assert!(wait_until(
        || capture.ended() == Some(CaptureEnd::WindowClosed)
    ));
}

/// Stopping the last active capture drops `windows-capture`'s per-thread MTA
/// guard; repeating active start/stop cycles with a quiet pause exercises the
/// asynchronous WGC teardown window that previously crashed with
/// `STATUS_ACCESS_VIOLATION`.
#[test]
fn repeated_capture_start_and_stop_survives_teardown() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fixture = Fixture::open();
    let window = fixture.id();
    for _ in 0..5 {
        let capture =
            WindowCapture::start(window, &CaptureOptions::default()).expect("capture starts");
        assert!(
            wait_until(|| capture.take_frame().is_some()),
            "a frame arrives"
        );
        drop(capture);
        // Leave the process with no active capture so any asynchronous WGC
        // teardown runs while the capture thread is already gone.
        thread::sleep(Duration::from_millis(50));
    }
}

/// A window of this process whose thread is busy (not handling messages),
/// as a game engine's window is while its main thread waits for systems
/// running on other threads: listing must neither wait on it nor skip it.
#[test]
fn listing_does_not_wait_on_a_busy_window_of_this_process() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let title = format!("desktop_windows busy fixture {}", std::process::id());
    let (opened_sender, opened) = mpsc::channel();
    let (release_sender, release) = mpsc::channel::<()>();
    let thread_title = title.clone();
    let owner = thread::spawn(move || {
        let instance = unsafe { GetModuleHandleW(None) }.expect("the module handle is available");
        let window = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                &HSTRING::from(thread_title.as_str()),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                160,
                160,
                420,
                260,
                None,
                None,
                Some(instance.into()),
                None,
            )
        }
        .expect("the busy window is created");
        opened_sender
            .send(window.0 as isize)
            .expect("the test waits for the window");
        // Busy: no message is handled until the test is done.
        let _ = release.recv();
        let _ = unsafe { DestroyWindow(window) };
    });
    opened.recv().expect("the busy window opens");

    let (listed_sender, listed) = mpsc::channel();
    thread::spawn(move || {
        let _ = listed_sender.send(list_windows());
    });
    let result = listed.recv_timeout(Duration::from_secs(5));
    release_sender.send(()).expect("the owner is waiting");
    owner.join().expect("the owner exits cleanly");

    let windows = result
        .expect("listing returns while the window's thread is busy")
        .expect("windows can be listed");
    assert!(windows.iter().any(|info| info.title == title));
}

/// A plain window of this process, run on its own thread so the system can
/// hit test it, put down over `rect` above the windows below the topmost.
struct Cover {
    window: isize,
    thread: Option<JoinHandle<()>>,
}

impl Cover {
    fn open(rect: RECT) -> Self {
        let (sender, receiver) = mpsc::channel();
        let thread = thread::spawn(move || {
            this_thread_in_physical_pixels();
            let instance =
                unsafe { GetModuleHandleW(None) }.expect("the module handle is available");
            let window = unsafe {
                CreateWindowExW(
                    WS_EX_NOACTIVATE,
                    w!("STATIC"),
                    &HSTRING::from("desktop_windows test cover"),
                    WS_POPUP | WS_VISIBLE,
                    rect.left,
                    rect.top,
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    None,
                    None,
                    Some(instance.into()),
                    None,
                )
            }
            .expect("the cover is created");
            sender
                .send(window.0 as isize)
                .expect("the test waits for the cover");
            pump_messages();
        });
        let window = receiver.recv().expect("the cover opens");
        Self {
            window,
            thread: Some(thread),
        }
    }
}

impl Drop for Cover {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            // A `STATIC` window does not end its thread's message loop when
            // it closes, as the test's own window classes do: that is asked
            // for separately.
            let owner = unsafe { GetWindowThreadProcessId(hwnd(self.window), None) };
            let _ =
                unsafe { PostMessageW(Some(hwnd(self.window)), WM_CLOSE, WPARAM(0), LPARAM(0)) };
            let _ = unsafe { PostThreadMessageW(owner, WM_QUIT, WPARAM(0), LPARAM(0)) };
            let _ = thread.join();
        }
    }
}

/// Prints what passthrough logs (why it holds a click, what lies between
/// windows) with the test's output.
struct StderrLog;

impl log::Log for StderrLog {
    fn enabled(&self, _metadata: &log::Metadata) -> bool {
        true
    }

    fn log(&self, record: &log::Record) {
        eprintln!("{} {}", record.level(), record.args());
    }

    fn flush(&self) {}
}

fn log_to_stderr() {
    static LOGGER: StderrLog = StderrLog;
    if log::set_logger(&LOGGER).is_ok() {
        log::set_max_level(log::LevelFilter::Debug);
    }
}

/// Ends the whole test run if a test that drives the real pointer is still
/// going after [`WATCHDOG_LIMIT`]: nobody should have to close its windows
/// by hand while the pointer is not theirs.
struct Watchdog {
    disarm: Option<mpsc::Sender<()>>,
}

const WATCHDOG_LIMIT: Duration = Duration::from_secs(20);

impl Watchdog {
    fn arm() -> Self {
        let (disarm, disarmed) = mpsc::channel::<()>();
        thread::spawn(move || {
            if let Err(mpsc::RecvTimeoutError::Timeout) = disarmed.recv_timeout(WATCHDOG_LIMIT) {
                eprintln!("a pointer test ran past {WATCHDOG_LIMIT:?}; stopping the test run");
                std::process::exit(1);
            }
        });
        Self {
            disarm: Some(disarm),
        }
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        if let Some(disarm) = self.disarm.take() {
            let _ = disarm.send(());
        }
    }
}

/// A fixture, a host drawing it, and passthrough aimed at it with the
/// pointer on the drawn button: what the pointer tests start from.
struct Aimed {
    passthrough: Passthrough,
    host: Host,
    fixture: Fixture,
    window: WindowId,
    drawn_button: POINT,
    /// Where the fixture was before passthrough moved it.
    original_origin: POINT,
    _pointer: PointerRestorer,
    _watchdog: Watchdog,
}

impl Aimed {
    fn open() -> Self {
        let watchdog = Watchdog::arm();
        log_to_stderr();
        let pointer = PointerRestorer::save();
        let fixture = Fixture::open();
        let original_origin = fixture.origin();
        let host = Host::open();
        let passthrough = Passthrough::start(host.handle()).expect("passthrough starts");
        // As the viewer is while the user uses its windows: only then does
        // passthrough keep them in front.
        passthrough.take_foreground();
        assert!(
            wait_until(|| passthrough.foreground() == Foreground::Host),
            "the host takes the foreground"
        );
        let window = fixture.id();
        passthrough.set_guest_windows(&[window]);
        assert!(
            wait_until(|| passthrough.in_front()),
            "the host is kept in front"
        );
        let button = fixture.frame_point_of(fixture.button);
        let drawn_button = host.screen_point(&fixture, button);
        unsafe { SetCursorPos(drawn_button.x, drawn_button.y) }.expect("the pointer moves");
        let aimed = Self {
            passthrough,
            host,
            fixture,
            window,
            drawn_button,
            original_origin,
            _pointer: pointer,
            _watchdog: watchdog,
        };
        aimed.aim();
        assert!(
            wait_until(|| {
                let point = aimed.fixture.frame_point_of_screen(drawn_button);
                (point[0] - button[0]).abs() < 0.01 && (point[1] - button[1]).abs() < 0.01
            }),
            "the button is lined up under the pointer"
        );
        aimed
    }

    fn aim(&self) {
        self.passthrough
            .aim(Some(PassthroughAim {
                window: self.window,
                projection: Host::projection(&self.fixture),
            }))
            .unwrap();
    }
}

/// The host draws the fixture at half size; a click where the host draws
/// the button reaches the button, because passthrough lines the real window
/// up under the pointer. Once passthrough stops, the window is back.
#[test]
#[ignore = "moves the real pointer and clicks; run with --ignored while nobody uses the desktop"]
fn a_click_through_the_host_lands_where_the_frame_is_drawn() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    this_thread_in_physical_pixels();
    let aimed = Aimed::open();
    click_as_the_user(MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP);
    assert!(
        wait_until(|| BUTTON_CLICKS.load(Ordering::SeqCst) == 1),
        "the click reaches the button"
    );
    assert!(!aimed.passthrough.holding_back());

    let Aimed {
        passthrough,
        fixture,
        original_origin,
        ..
    } = aimed;
    drop(passthrough);
    assert!(
        wait_until(|| fixture.origin() == original_origin),
        "the window is back where it was"
    );
}

/// Another window put down between the host and the window does not take
/// the click: the window is raised above it again.
#[test]
#[ignore = "moves the real pointer and clicks; run with --ignored while nobody uses the desktop"]
fn a_click_reaches_the_window_when_another_comes_between() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    this_thread_in_physical_pixels();
    let aimed = Aimed::open();
    let pointer = aimed.drawn_button;
    let _cover = Cover::open(RECT {
        left: pointer.x - 40,
        top: pointer.y - 40,
        right: pointer.x + 40,
        bottom: pointer.y + 40,
    });
    // Passthrough keeps the aimed window right below the host, in a band the
    // cover cannot enter.
    aimed.aim();
    click_as_the_user(MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP);
    assert!(
        wait_until(|| BUTTON_CLICKS.load(Ordering::SeqCst) == 1),
        "the click reaches the button, not the cover"
    );
}

/// A press of a button the host keeps is reported to the host, and reaches
/// no window.
#[test]
#[ignore = "moves the real pointer and clicks; run with --ignored while nobody uses the desktop"]
fn a_reserved_press_over_the_window_is_reported() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    this_thread_in_physical_pixels();
    let aimed = Aimed::open();
    aimed
        .passthrough
        .set_reserved_buttons(&[PointerButton::Secondary]);
    click_as_the_user(MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP);
    let mut events = Vec::new();
    assert!(
        wait_until(|| {
            events.extend(aimed.passthrough.take_events());
            events.len() >= 2
        }),
        "the press and release are reported, got {events:?}"
    );
    assert_eq!(
        events,
        [true, false].map(|pressed| PassthroughEvent::HostButton {
            button: PointerButton::Secondary,
            pressed,
        })
    );
    thread::sleep(Duration::from_millis(100));
    assert_eq!(HOST_RIGHT_PRESSES.load(Ordering::SeqCst), 0);
    assert_eq!(BUTTON_CLICKS.load(Ordering::SeqCst), 0);
}

/// A press off the window while the host lets the pointer through is held
/// back, and replayed to the host once it takes the pointer again.
#[test]
#[ignore = "moves the real pointer and clicks; run with --ignored while nobody uses the desktop"]
fn a_press_off_the_window_is_replayed_to_the_host() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    this_thread_in_physical_pixels();
    let aimed = Aimed::open();
    // Inside the host, left of where it draws the frame.
    let mut beside = POINT { x: 10, y: 200 };
    let _ = unsafe { ClientToScreen(hwnd(aimed.host.window), &mut beside) };
    unsafe { SetCursorPos(beside.x, beside.y) }.expect("the pointer moves");
    click_as_the_user(MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP);
    assert!(
        wait_until(|| aimed.passthrough.holding_back()),
        "the press is held back"
    );
    // What the caller does on seeing input held back.
    aimed.passthrough.aim(None).unwrap();
    aimed.host.let_pointer_through(false);
    assert!(
        wait_until(|| HOST_RIGHT_PRESSES.load(Ordering::SeqCst) == 1),
        "the press is replayed to the host"
    );
    assert!(wait_until(|| !aimed.passthrough.holding_back()));
    assert_eq!(BUTTON_CLICKS.load(Ordering::SeqCst), 0);
}

/// While the host shows guests it is not a plain rectangle, so Chromium-based
/// guests behind it keep drawing; without guests it is one again.
#[test]
fn the_host_is_notched_while_it_shows_guests() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fixture = Fixture::open();
    let host = Host::open();
    let passthrough = Passthrough::start(host.handle()).expect("passthrough starts");
    let region_kind = || unsafe {
        let region = CreateRectRgn(0, 0, 0, 0);
        let kind = GetWindowRgn(hwnd(host.window), region);
        let _ = DeleteObject(region.into());
        kind
    };
    assert_eq!(region_kind(), GDI_ERROR_REGION, "no region of its own");
    passthrough.set_guest_windows(&[fixture.id()]);
    assert!(
        wait_until(|| region_kind() == COMPLEXREGION),
        "notched while showing a guest"
    );
    passthrough.set_guest_windows(&[]);
    assert!(
        wait_until(|| region_kind() == GDI_ERROR_REGION),
        "a plain rectangle again"
    );
}

/// While the host holds the input, the process's raw mouse input reaches it
/// in the background too; afterwards it is registered as before.
#[test]
fn raw_mouse_input_reaches_the_host_in_the_background_while_it_holds_input() {
    let _serial = ONE_FIXTURE_AT_A_TIME
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Host::open();
    let mouse = |flags, target: Option<HWND>| RAWINPUTDEVICE {
        usUsagePage: 0x01,
        usUsage: 0x02,
        dwFlags: flags,
        hwndTarget: target.unwrap_or_default(),
    };
    let size = size_of::<RAWINPUTDEVICE>() as u32;
    // As winit registers it for Bevy: from another thread than the window's.
    unsafe { RegisterRawInputDevices(&[mouse(RIDEV_DEVNOTIFY, Some(hwnd(host.window)))], size) }
        .expect("the host registers for raw mouse input");
    // Whether the mouse is registered with the host as its target, and if
    // so, whether in the background too. (Windows does not report the
    // arrival notice flag back.)
    let registration = || {
        let mut devices = [RAWINPUTDEVICE::default(); 8];
        let mut count = devices.len() as u32;
        let read =
            unsafe { GetRegisteredRawInputDevices(Some(devices.as_mut_ptr()), &mut count, size) };
        devices[..read as usize]
            .iter()
            .find(|device| device.usUsagePage == 0x01 && device.usUsage == 0x02)
            .filter(|device| device.hwndTarget == hwnd(host.window))
            .map(|device| device.dwFlags.0 & RIDEV_INPUTSINK.0 != 0)
    };
    assert_eq!(registration(), Some(false));
    let passthrough = Passthrough::start(host.handle()).expect("passthrough starts");
    passthrough.set_host_holds_input(true);
    assert!(
        wait_until(|| registration() == Some(true)),
        "raw mouse input reaches the host in the background"
    );
    passthrough.set_host_holds_input(false);
    assert!(
        wait_until(|| registration() == Some(false)),
        "only in the foreground again"
    );
    drop(passthrough);
    let _ = unsafe { RegisterRawInputDevices(&[mouse(RIDEV_REMOVE, None)], size) };
}
