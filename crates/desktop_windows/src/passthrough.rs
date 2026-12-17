//! Passthrough: the user's own pointer and keyboard used directly on a
//! captured window that the caller shows inside one of its windows (the
//! host).
//!
//! While the caller aims at a window ([`Passthrough::aim`]), it makes the
//! host let the pointer through (on Bevy and winit, `hit_test` off), and the
//! real window is kept under the real pointer, behind the host, lined up so
//! the spot of the frame under the pointer is that window's spot under it.
//! The application then gets real input: hover, the wheel, drags, raw input,
//! and the keyboard once a click makes it the foreground window, the way a
//! click on any window does.
//!
//! Presses that land off the window (the pointer crossed its edge before the
//! caller stopped aiming) are held back and replayed to the host once it
//! takes the pointer again, so no press reaches whatever lies behind the
//! host; presses of the buttons the caller keeps for itself
//! ([`Passthrough::set_reserved_buttons`]) are reported to it instead. While
//! the caller holds the input itself ([`Passthrough::set_host_holds_input`],
//! as when the user looks around in it), it keeps the pointer and keyboard
//! even while a guest window has the keyboard, and a click on the window it
//! points at still reaches that window.
//!
//! While the host or one of its guests has the foreground, passthrough keeps
//! the host in front of every other window and the guest last aimed at right
//! below it, so no other window comes between them; once neither has it,
//! both go back behind the window that has it.
//!
//! While guests are shown the host is cut to its rectangle less one corner
//! pixel: Chromium-based applications stop drawing a window they find
//! covered by an opaque rectangular window, and the host covers its guests.

use crate::{platform, Error, WindowId};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PointerButton {
    Primary,
    Secondary,
    Middle,
    Back,
    Forward,
}

/// Where a captured window's frame is drawn in the host: the projective map
/// from a frame point `(u, v, 1)` (`0..1` across its width and height, origin
/// at the top left) to homogeneous host
/// client coordinates in physical pixels. Row-major: `host = m * frame`.
///
/// A flat frame drawn through any perspective camera is such a map; its
/// third row is the depth in front of the camera, positive for what the
/// camera sees.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FrameProjection {
    pub host_from_frame: [[f64; 3]; 3],
}

impl FrameProjection {
    /// The frame point drawn at `host` (client physical pixels), `None` where
    /// no point of the frame's plane in front of the camera is drawn there.
    /// Points off the frame (outside `0..1`) are returned too.
    pub fn frame_point_at(&self, host: [f64; 2]) -> Option<[f64; 2]> {
        let frame_from_host = inverse(&self.host_from_frame)?;
        let [u, v, w] = apply(&frame_from_host, [host[0], host[1], 1.0]);
        // A point at (or numerically near) infinity on the plane: drawn on
        // its horizon.
        if w.abs() <= RELATIVE_TOLERANCE * (u.abs() + v.abs()) || w == 0.0 {
            return None;
        }
        let point = [u / w, v / w];
        let depth = apply(&self.host_from_frame, [point[0], point[1], 1.0])[2];
        (depth > 0.0).then_some(point)
    }
}

/// How small, next to the values it is computed from, a quantity may get
/// before it counts as zero: past it, the result is mostly rounding error.
const RELATIVE_TOLERANCE: f64 = 1e-9;

fn apply(matrix: &[[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    matrix.map(|row| row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2])
}

fn inverse(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let cofactor = |row: usize, column: usize| {
        let (r0, r1) = ((row + 1) % 3, (row + 2) % 3);
        let (c0, c1) = ((column + 1) % 3, (column + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let determinant = (0..3)
        .map(|column| m[0][column] * cofactor(0, column))
        .sum::<f64>();
    // The determinant is at most the product of the rows' lengths
    // (Hadamard), and as small next to it as the frame is near edge-on.
    let largest_determinant = m
        .iter()
        .map(|row| row.iter().map(|entry| entry * entry).sum::<f64>().sqrt())
        .product::<f64>();
    if determinant.abs() <= RELATIVE_TOLERANCE * largest_determinant || determinant == 0.0 {
        return None;
    }
    // The inverse is the transposed cofactor matrix over the determinant.
    Some(std::array::from_fn(|row| {
        std::array::from_fn(|column| cofactor(column, row) / determinant)
    }))
}

/// The window the pointer is used on, and how it is drawn in the host.
#[derive(Clone, PartialEq, Debug)]
pub struct PassthroughAim {
    pub window: WindowId,
    pub projection: FrameProjection,
}

/// Which window has the keyboard.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Foreground {
    Host,
    /// Another top-level window, the caller's guest or not.
    Window(WindowId),
    /// No window has it (the desktop, or a switch is in progress).
    None,
}

/// A key by its position on the keyboard, in the platform's own scan code:
/// on Windows the set-1 make code, with `0xE000` added for extended keys
/// (Right Ctrl is `0xE01D`), as winit's `PhysicalKeyExtScancode` reads it;
/// on Linux the evdev keycode (Right Ctrl is `97`, `KEY_RIGHTCTRL`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ScanCode(pub u32);

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PassthroughEvent {
    /// A release key ([`Passthrough::set_release_keys`]) was pressed while a
    /// guest window had the keyboard. The key did not reach the window.
    ReleaseKeyPressed,
    /// A press went to this window.
    WindowPressed(WindowId),
    /// A press or release that is the host's, kept from every window: a
    /// reserved button ([`Passthrough::set_reserved_buttons`]) pressed or
    /// released over the aimed window, or the release of a press the host
    /// got itself, once the pointer goes through the host and the host no
    /// longer holds the mouse capture (passthrough has it give the capture
    /// up for a press meant for the aimed window).
    HostButton {
        button: PointerButton,
        pressed: bool,
    },
    /// A key pressed or released while the host holds the input and another
    /// window has the keyboard. It did not reach that window.
    Key { key: ScanCode, pressed: bool },
    /// Raw relative pointer motion while the host holds the input and another
    /// window has the keyboard, on platforms where the host window does not
    /// receive background raw mouse motion on its own.
    PointerMotion { dx: f32, dy: f32 },
}

/// Passthrough for one host window. Only one can run at a time: the platform
/// hooks it relies on are process-wide. Dropping it puts every window it
/// moved back where it was.
pub struct Passthrough {
    session: platform::PassthroughSession,
}

impl Passthrough {
    /// `host` is the caller's window the guests are drawn in.
    pub fn start(host: raw_window_handle::RawWindowHandle) -> Result<Self, Error> {
        Ok(Self {
            session: platform::PassthroughSession::start(host)?,
        })
    }

    /// Whether this backend can route input to this type of window.
    /// Existing backend-specific permission and focus requirements still apply.
    pub fn check_target(window: WindowId) -> Result<(), Error> {
        #[cfg(target_os = "linux")]
        if matches!(window.0, platform::RawWindowId::ForeignToplevel(_)) {
            return Err(Error::UnsupportedFeature(
                "the RemoteDesktop portal cannot confine input to the selected Wayland window",
            ));
        }
        let _ = window;
        Ok(())
    }

    /// The windows shown in the host. The release keys only stand for
    /// themselves while one of them has the keyboard. A window that is no
    /// longer one of them goes back where it was before passthrough first
    /// moved it.
    pub fn set_guest_windows(&self, windows: &[WindowId]) {
        self.session
            .set_guest_windows(windows.iter().map(|window| window.0).collect());
    }

    /// Buttons that stay the host's over the aimed window: their presses
    /// and releases are reported ([`PassthroughEvent::HostButton`]), not
    /// passed to the window. [`Passthrough::click`] still sends them to the
    /// window on purpose.
    pub fn set_reserved_buttons(&self, buttons: &[PointerButton]) {
        self.session.set_reserved_buttons(buttons.to_vec());
    }

    /// The host uses the pointer and keyboard itself (the user looks around
    /// in it). Meanwhile a press on the aimed window is held for it, until
    /// the host lets the pointer through; and while another window has the
    /// keyboard, the pointer stays where it is (the host still gets its
    /// motion as raw input) and keys are reported
    /// ([`PassthroughEvent::Key`]) instead of reaching that window.
    pub fn set_host_holds_input(&self, holds: bool) {
        self.session.set_host_holds_input(holds);
    }

    /// The window to keep under the pointer from now on, `None` for none.
    /// Called every frame while it is aimed at: how it is drawn changes as
    /// the view moves. The window last aimed at stays right below the host
    /// while the host is in front ([`Passthrough::in_front`]).
    /// Aiming at an unsupported target clears the previous aim and returns its error.
    pub fn aim(&self, aim: Option<PassthroughAim>) -> Result<(), Error> {
        if let Some(target) = &aim {
            if let Err(error) = Self::check_target(target.window) {
                self.session.aim(None);
                return Err(error);
            }
        }
        self.session.aim(aim);
        Ok(())
    }

    /// The host is in front of every other window, with the guest last aimed
    /// at right below it, as passthrough keeps them while the host or one
    /// of its guests has the foreground. The host should not set its own
    /// place among the windows (on Bevy and winit, leave `window_level`
    /// alone): passthrough does. Aim only while this holds: otherwise
    /// another window may lie between the host and the guest.
    pub fn in_front(&self) -> bool {
        self.session.in_front()
    }

    /// The pointer in host client coordinates (physical pixels), read from
    /// the system: the host gets no pointer events while it lets them
    /// through.
    pub fn pointer_on_host(&self) -> Option<[f64; 2]> {
        self.session.pointer_on_host()
    }

    /// Buttons were pressed on the aimed window and are still down. Keep
    /// aiming at it until they are released, wherever the pointer goes, as a
    /// drag in the application expects.
    pub fn window_holds_pointer(&self) -> bool {
        self.session.window_holds_pointer()
    }

    /// Input was held back for the host and has not all been replayed yet.
    /// Stop aiming (let the host take the pointer) until it is.
    pub fn holding_back(&self) -> bool {
        self.session.holding_back()
    }

    pub fn foreground(&self) -> Foreground {
        self.session.foreground()
    }

    /// Keys that give the keyboard back to the host while a guest window
    /// has it, by themselves: held modifiers do not matter.
    pub fn set_release_keys(&self, keys: &[ScanCode]) {
        self.session.set_release_keys(keys.to_vec());
    }

    pub fn take_events(&self) -> Vec<PassthroughEvent> {
        self.session.take_events()
    }

    /// Gives the keyboard back to the host.
    pub fn take_foreground(&self) {
        self.session.take_foreground();
    }

    /// A real click of `button` into the aimed window at the pointer, as soon
    /// as the host lets the pointer through. Given up when that does not
    /// happen soon.
    pub fn click(&self, button: PointerButton) {
        self.session.click(button);
    }

    /// Whether the host window should stop taking pointer hit-tests while
    /// aiming at the current target (on Bevy/winit, `cursor_options.hit_test = false`).
    /// True on Windows and for outer desktop windows on Wayland; false when
    /// aiming at a built-in Wayland session window, which receives input
    /// forwarded directly from the host.
    pub fn wants_host_click_through(&self) -> bool {
        self.session.wants_host_click_through()
    }

    /// Updates passthrough with the host window's cursor position in physical
    /// pixels (when the host receives pointer events), physical viewport size,
    /// and DPI scale factor.
    pub fn notify_host_pointer(
        &self,
        physical_pos: Option<[f64; 2]>,
        physical_size: [u32; 2],
        scale_factor: f64,
    ) {
        self.session
            .notify_host_pointer(physical_pos, physical_size, scale_factor);
    }

    /// Forwards a host pointer button event when the host keeps pointer
    /// hit-testing (built-in Wayland session windows). Returns `true` if the
    /// event was consumed by a guest window.
    pub fn forward_host_button(&self, button: PointerButton, pressed: bool) -> bool {
        self.session.forward_host_button(button, pressed)
    }

    /// Forwards a host scroll wheel event when the host keeps pointer
    /// hit-testing. `dx`/`dy` are positive right/down in pixels or wheel
    /// lines when `discrete` is `true`. Returns `true` if consumed.
    pub fn forward_host_wheel(&self, dx: f64, dy: f64, discrete: bool) -> bool {
        self.session.forward_host_wheel(dx, dy, discrete)
    }

    /// Forwards a host key press or release when a built-in session window
    /// holds keyboard focus. Intercepts configured release keys and returns
    /// `true` if the key was consumed.
    pub fn forward_host_key(&self, key: ScanCode, pressed: bool) -> bool {
        self.session.forward_host_key(key, pressed)
    }

    /// Tells passthrough whether the host window currently accepts pointer
    /// hit-tests (so held-back clicks are only replayed once the host input
    /// region is active again).
    pub fn set_host_hit_test(&self, hit_test: bool) {
        self.session.set_host_hit_test(hit_test);
    }

    /// Releases any keys and buttons forwarded from the host into a built-in
    /// session window (for example when the host window loses OS focus).
    pub fn release_host_input(&self) {
        self.session.release_host_input();
    }

    /// Takes a one-shot status or error notice about outer desktop window
    /// input (for example if privilege elevation was cancelled or failed).
    pub fn take_outer_input_notice(&self) -> Option<String> {
        self.session.take_outer_input_notice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame of 800x600 pixels drawn at (100, 50), seen straight on.
    fn flat() -> FrameProjection {
        FrameProjection {
            host_from_frame: [[800.0, 0.0, 100.0], [0.0, 600.0, 50.0], [0.0, 0.0, 1.0]],
        }
    }

    fn assert_near(actual: [f64; 2], expected: [f64; 2]) {
        assert!(
            (actual[0] - expected[0]).abs() < 1e-9 && (actual[1] - expected[1]).abs() < 1e-9,
            "{actual:?} is not {expected:?}"
        );
    }

    #[test]
    fn a_flat_frame_maps_back_to_its_points() {
        assert_near(flat().frame_point_at([500.0, 350.0]).unwrap(), [0.5, 0.5]);
        assert_near(flat().frame_point_at([100.0, 50.0]).unwrap(), [0.0, 0.0]);
        // Off the frame is still a point of its plane.
        assert_near(flat().frame_point_at([0.0, 50.0]).unwrap(), [-0.125, 0.0]);
    }

    #[test]
    fn a_frame_in_perspective_maps_back_to_its_points() {
        // Depth grows across the frame, so its right side is drawn smaller.
        let projection = FrameProjection {
            host_from_frame: [[800.0, 0.0, 100.0], [0.0, 600.0, 50.0], [1.0, 0.0, 1.0]],
        };
        for point in [[0.25, 0.75], [0.9, 0.1], [0.5, 0.5]] {
            let [x, y, w] = apply(&projection.host_from_frame, [point[0], point[1], 1.0]);
            assert_near(projection.frame_point_at([x / w, y / w]).unwrap(), point);
        }
    }

    #[test]
    fn a_plane_behind_the_camera_is_not_hit() {
        let behind = FrameProjection {
            host_from_frame: [[800.0, 0.0, 100.0], [0.0, 600.0, 50.0], [0.0, 0.0, -1.0]],
        };
        assert_eq!(behind.frame_point_at([-500.0, -350.0]), None);
    }

    #[test]
    fn a_frame_seen_edge_on_has_no_points() {
        let edge_on = FrameProjection {
            host_from_frame: [[800.0, 0.0, 100.0], [800.0, 0.0, 100.0], [0.0, 0.0, 1.0]],
        };
        assert_eq!(edge_on.frame_point_at([500.0, 500.0]), None);
    }
}
