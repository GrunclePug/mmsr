//! The pointer over windows. On a window's content it is the application's,
//! for real: the viewer lets the pointer through to the application's own
//! window, which passthrough keeps lined up behind the view, so hover, the
//! wheel, drags and clicks are the system's own. On a window's bar the
//! pointer is the viewer's: the bar is the window's handle for the selection
//! tools, and a right-click on it opens the window's menu.
//!
//! The right button stays the viewer's over content too: passthrough keeps
//! it from the application and reports it, and it reaches the viewer's own
//! input as if pressed on the view. Dragged, it looks around; a plain
//! right-click is passed on to the application as a real click.
//!
//! While the user looks around, the viewer holds the input even when an
//! application has the keyboard: passthrough keeps the pointer still and
//! reports the keys, which reach the viewer's input the same way, and a
//! click on the window under the crosshair still reaches that window.

use bevy::ecs::system::SystemParam;
use std::collections::HashMap;

use bevy::input::keyboard::{Key, KeyboardFocusLost, KeyboardInput, NativeKey};
use bevy::input::mouse::{MouseButtonInput, MouseMotion, MouseScrollUnit, MouseWheel};
use bevy::input::ButtonState;
use bevy::prelude::*;
use bevy::window::{CursorOptions, PrimaryWindow, RawHandleWrapper};
use desktop_windows::{
    Foreground, FrameProjection, Passthrough, PassthroughAim, PassthroughEvent, PointerButton,
    ScanCode, WindowId,
};
use spatial_viewer_ui::{
    Action, ContextMenu, ControlInput, PauseMenuState, RenderResolutionSettings, TextEntry,
    UiInputCapture, ViewerNotices,
};

use super::menu::{window_menu_model, LiveWindowMenuCommand, LiveWindowMenuTarget};
use super::scan_codes::{key_code, scan_code};
use super::{LiveScreen, LiveWindow, LiveWindowBar, LiveWindowContent};
use crate::base_atlas::BasePickContext;
use crate::billboard_menu::WorldRightClick;
use crate::discover_world::{DiscoverCardSurface, DiscoverGalleryBar, DiscoverGallerySurface};
use crate::image_loading::MediaBillboard;
use crate::image_morph::ImageMorph;
use crate::manual_spacing::SelectionState;
use crate::video_controls::ray_rect_hit;
use crate::video_strip::{nearest_strip_hit, VideoStripHitQuery};
use crate::{cursor_to_render_target_position, ExplorerScene, FlyCamera, RightDragCursorState};

/// Every part quad is a unit square scaled to size.
const UNIT_HALF_EXTENTS: Vec2 = Vec2::splat(0.5);
/// The buttons that stay the viewer's over a window's content.
const VIEWER_BUTTONS: [PointerButton; 1] = [PointerButton::Secondary];

#[derive(Clone, Copy, Debug, PartialEq)]
enum WindowPart {
    Content,
    Bar,
}

#[derive(Clone, Copy, Debug)]
struct WindowHit {
    window: Entity,
    part: WindowPart,
    distance: f32,
    accepts_input: bool,
}

#[derive(Resource, Default)]
pub(crate) struct LiveWindowPointer {
    /// The window part under the pointer this frame, unless the interface
    /// or a nearer picture has it.
    hovered: Option<WindowHit>,
}

impl LiveWindowPointer {
    pub(super) fn forget(&mut self, window: Entity) {
        if self.hovered.is_some_and(|hit| hit.window == window) {
            self.hovered = None;
        }
    }

    /// The window's bar is under the pointer.
    pub(super) fn bar_hovered(&self, window: Entity) -> bool {
        self.hovered
            .is_some_and(|hit| hit.window == window && hit.part == WindowPart::Bar)
    }

    /// Any window's content is under the pointer. View-only content takes no
    /// input but still hides the world behind it from clicks.
    fn content_covers_pointer(&self) -> bool {
        self.hovered
            .is_some_and(|hit| hit.part == WindowPart::Content)
    }

    fn content_hovered(&self) -> Option<Entity> {
        self.hovered
            .filter(|hit| hit.part == WindowPart::Content && hit.accepts_input)
            .map(|hit| hit.window)
    }
}

/// Passthrough for the view's window, once it could start.
#[derive(Resource, Default)]
pub(crate) struct LivePassthrough {
    session: Option<Passthrough>,
    start_failed: bool,
    /// The window the pointer is passed through to.
    aimed: Option<Entity>,
    /// The guest windows passthrough was last told about.
    guests: Vec<WindowId>,
    /// The viewer holds the input: the user looks around.
    host_holds_input: bool,
}

impl LivePassthrough {
    pub(super) fn session(&self) -> Option<&Passthrough> {
        self.session.as_ref()
    }

    pub(super) fn host_holds_input(&self) -> bool {
        self.host_holds_input
    }
}

/// The pointer over the view this frame, in logical window coordinates,
/// also while the view lets it through and its window has none.
#[derive(Resource, Default)]
pub(crate) struct ViewPointer(pub(crate) Option<Vec2>);

/// Starts passthrough once the view's window exists. Without it, windows are
/// still shown, but take no input.
pub(super) fn start_passthrough(
    mut passthrough: ResMut<LivePassthrough>,
    host: Query<&RawHandleWrapper, With<PrimaryWindow>>,
    mut notices: ResMut<ViewerNotices>,
) {
    if passthrough.session.is_some() || passthrough.start_failed {
        return;
    }
    let Ok(host) = host.single() else {
        return;
    };
    match Passthrough::start(host.get_window_handle()) {
        Ok(session) => {
            session.set_reserved_buttons(&VIEWER_BUTTONS);
            passthrough.session = Some(session);
        }
        Err(error) => {
            warn!("windows in the world take no input: {error}");
            notices.post(format!("Windows in the world can't take input: {error}"));
            passthrough.start_failed = true;
        }
    }
}

#[derive(SystemParam)]
pub(super) struct PointerRay<'w, 's> {
    render_resolution: Res<'w, RenderResolutionSettings>,
    passthrough: Res<'w, LivePassthrough>,
    right_drag: Res<'w, RightDragCursorState>,
    window: Query<'w, 's, (&'static Window, &'static CursorOptions), With<PrimaryWindow>>,
    camera: Query<
        'w,
        's,
        (
            &'static Camera,
            &'static GlobalTransform,
            &'static Transform,
        ),
        With<FlyCamera>,
    >,
}

/// Logical pointer position on the host window, falling back to the
/// passthrough system pointer while the viewer window lets clicks through
/// to a live window.
fn host_cursor_position(
    window: &Window,
    cursor_options: Option<&CursorOptions>,
    passthrough: Option<&LivePassthrough>,
) -> Option<Vec2> {
    if cursor_options.is_none_or(|options| options.hit_test) {
        return window.cursor_position();
    }
    let [x, y] = passthrough?.session()?.pointer_on_host()?;
    let cursor = Vec2::new(x as f32, y as f32) / window.scale_factor();
    Rect::from_corners(Vec2::ZERO, window.size())
        .contains(cursor)
        .then_some(cursor)
}

/// Logical pointer position on the host window, falling back to the
/// passthrough system pointer while the viewer window lets clicks through
/// to a live window, and pinning to the center crosshair while look-dragging
/// (including on compositors like Wayland where locking does not warp the
/// cursor).
pub(crate) fn view_cursor_position(
    window: &Window,
    cursor_options: Option<&CursorOptions>,
    passthrough: Option<&LivePassthrough>,
    right_drag: Option<&RightDragCursorState>,
) -> Option<Vec2> {
    if right_drag.is_some_and(|drag| drag.look_dragging()) {
        return Some(crate::view_center(window));
    }
    host_cursor_position(window, cursor_options, passthrough)
}

impl PointerRay<'_, '_> {
    /// The pointer over the view, in logical window coordinates. While the
    /// view lets the pointer through, its window gets no pointer events, so
    /// the system's pointer is read instead. While look-dragging, the
    /// crosshair sits at the view center even on compositors (Wayland) where
    /// the window cannot warp the cursor to center itself.
    fn cursor(&self) -> Option<Vec2> {
        let (window, cursor_options) = self.window.single().ok()?;
        view_cursor_position(
            window,
            Some(cursor_options),
            Some(&self.passthrough),
            Some(&self.right_drag),
        )
    }

    /// While the view lets the pointer through: the pointer in physical
    /// pixels of the view's window, as the interface lays itself out.
    fn passed_through_physical_cursor(&self) -> Option<Vec2> {
        let (window, cursor_options) = self.window.single().ok()?;
        if cursor_options.hit_test {
            return None;
        }
        Some(self.cursor()? * window.scale_factor())
    }

    fn ray_through(&self, camera_pose: &GlobalTransform) -> Option<(Vec3, Vec3)> {
        let (window, _) = self.window.single().ok()?;
        let (camera, _, _) = self.camera.single().ok()?;
        let render_position = cursor_to_render_target_position(
            window,
            self.cursor()?,
            self.render_resolution
                .target_size(window.resolution.physical_size()),
        )?;
        let ray = camera
            .viewport_to_world(camera_pose, render_position)
            .ok()?;
        Some((ray.origin, *ray.direction))
    }

    /// The cursor ray through the camera pose the world was last drawn
    /// from, the space hit tests share with every part's global transform.
    fn drawn(&self) -> Option<(Vec3, Vec3)> {
        self.ray_through(self.drawn_camera_pose()?)
    }

    fn drawn_camera_pose(&self) -> Option<&GlobalTransform> {
        let (_, pose, _) = self.camera.single().ok()?;
        Some(pose)
    }

    /// The cursor ray through the camera's pose this frame, for moving
    /// things with the pointer without trailing a moving view.
    pub(super) fn current(&self) -> Option<(Vec3, Vec3)> {
        let (_, _, transform) = self.camera.single().ok()?;
        self.ray_through(&GlobalTransform::from(*transform))
    }
}

type PartQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static GlobalTransform,
        &'static InheritedVisibility,
        Option<&'static LiveWindowContent>,
        Option<&'static LiveWindowBar>,
    ),
    Or<(With<LiveWindowContent>, With<LiveWindowBar>)>,
>;

type InterfaceNodes<'w, 's> = Query<
    'w,
    's,
    (
        &'static ComputedNode,
        &'static GlobalTransform,
        &'static InheritedVisibility,
    ),
    With<Interaction>,
>;

type DiscoverPartQuery<'w, 's> = Query<
    'w,
    's,
    (&'static GlobalTransform, &'static InheritedVisibility),
    Or<(
        With<DiscoverGallerySurface>,
        With<DiscoverGalleryBar>,
        With<DiscoverCardSurface>,
    )>,
>;

/// Finds the window part under the pointer, before anything in the world
/// reads this frame's clicks. Content claims the pointer for its
/// application; a bar leaves presses to the selection and only keeps its
/// right-clicks from the picture menu.
#[allow(clippy::too_many_arguments)]
pub(super) fn track_live_window_pointer(
    pause_menu: Res<PauseMenuState>,
    scene: Res<ExplorerScene>,
    gizmo: Option<Res<crate::manual_spacing::TranslateGizmo>>,
    ray: PointerRay,
    parts: PartQuery,
    discover_parts: DiscoverPartQuery,
    windows: Query<&LiveWindow>,
    billboards: Query<(&MediaBillboard, &GlobalTransform, &Visibility)>,
    base_pick: BasePickContext,
    morph: Res<ImageMorph>,
    video_strips: VideoStripHitQuery,
    interface: InterfaceNodes,
    mut pointer: ResMut<LiveWindowPointer>,
    mut view_pointer: ResMut<ViewPointer>,
    mut capture: ResMut<UiInputCapture>,
) {
    view_pointer.0 = ray.cursor();
    // The interface finds what is under the pointer from the window's
    // pointer events, which stop while the view lets the pointer through.
    if !capture.pointer_over_ui {
        if let Some(cursor) = ray.passed_through_physical_cursor() {
            capture.pointer_over_ui = interface.iter().any(|(node, transform, visible)| {
                visible.get()
                    && Rect::from_center_size(transform.translation().truncate(), node.size())
                        .contains(cursor)
            });
        }
    }
    pointer.hovered = None;
    if !spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&capture))
        && !capture.pointer_over_ui
        && !capture.pointer_over_discover_bar
    {
        if let (Some((origin, direction)), Some(camera_pose)) =
            (ray.drawn(), ray.drawn_camera_pose())
        {
            // A visible translate gizmo draws over the whole scene and owns
            // presses on its arrows even when a live window sits behind it.
            let over_gizmo = gizmo
                .as_deref()
                .and_then(|gizmo| gizmo.axis_under_ray(origin, direction))
                .is_some();
            if !over_gizmo {
                let nearest_window = parts
                    .iter()
                    .filter(|(_, visibility, _, _)| visibility.get())
                    .filter_map(|(transform, _, content, bar)| {
                        let (distance, _) =
                            ray_rect_hit(origin, direction, transform, UNIT_HALF_EXTENTS)?;
                        let (window, part) = match (content, bar) {
                            (Some(content), _) => (content.window, WindowPart::Content),
                            (None, Some(bar)) => (bar.window, WindowPart::Bar),
                            (None, None) => return None,
                        };
                        Some(WindowHit {
                            window,
                            part,
                            distance,
                            accepts_input: windows
                                .get(window)
                                .is_ok_and(|live| Passthrough::check_target(live.id).is_ok()),
                        })
                    })
                    .min_by(|left, right| left.distance.total_cmp(&right.distance));
                // A picture, video strip or Discover gallery surface/bar in
                // front of the window keeps the pointer (even when Discover
                // itself yielded to a closer picture or strip).
                pointer.hovered = nearest_window.filter(|hit| {
                    let nearest_picture = base_pick
                        .nearest_shown_picture(
                            origin,
                            direction,
                            camera_pose,
                            scene.billboard_world_size,
                            &billboards,
                            &morph,
                        )
                        .map(|hit| hit.distance);
                    let nearest_strip = nearest_strip_hit(origin, direction, &video_strips, None)
                        .map(|hit| hit.distance);
                    let nearest_discover = discover_parts
                        .iter()
                        .filter(|(_, visibility)| visibility.get())
                        .filter_map(|(transform, _)| {
                            ray_rect_hit(origin, direction, transform, UNIT_HALF_EXTENTS)
                                .map(|(distance, _)| distance)
                        })
                        .min_by(f32::total_cmp);
                    [nearest_picture, nearest_strip, nearest_discover]
                        .into_iter()
                        .flatten()
                        .all(|other| hit.distance < other)
                });
            }
        }
    }
    let mut window_holds_pointer = false;
    if let (Some(session), Ok((window, cursor_options))) =
        (ray.passthrough.session(), ray.window.single())
    {
        window_holds_pointer = session.window_holds_pointer();
        if !window_holds_pointer
            && !pointer
                .hovered
                .is_some_and(|hit| hit.part == WindowPart::Content && hit.accepts_input)
        {
            // An embedded aim from the last frame must not receive this
            // frame's pointer events once the pointer leaves interactive
            // content (onto Discover, a bar, a gizmo arrow, or a view-only window).
            let _ = session.aim(None);
        }
        let size = window.resolution.physical_size();
        let physical_pos = if ray.right_drag.look_dragging() {
            Some([f64::from(size.x) * 0.5, f64::from(size.y) * 0.5])
        } else {
            cursor_options
                .hit_test
                .then(|| window.physical_cursor_position())
                .flatten()
                .map(|p| [f64::from(p.x), f64::from(p.y)])
        };
        session.set_host_hit_test(cursor_options.hit_test);
        session.notify_host_pointer(
            physical_pos,
            [size.x, size.y],
            f64::from(window.scale_factor()),
        );
    }
    capture.pointer_over_live_window = window_holds_pointer || pointer.content_covers_pointer();
    capture.pointer_over_live_window_bar = pointer
        .hovered
        .is_some_and(|hit| hit.part == WindowPart::Bar);
}

/// Passes a plain right-click on content on to the application, and opens a
/// bar's menu on a right-click there.
#[allow(clippy::too_many_arguments)]
pub(super) fn route_live_window_right_clicks(
    pause_menu: Res<PauseMenuState>,
    capture: Res<UiInputCapture>,
    ray: PointerRay,
    mut right_clicks: MessageReader<WorldRightClick>,
    pointer: Res<LiveWindowPointer>,
    windows: Query<&LiveWindow>,
    screens: Query<&LiveScreen>,
    mut menu: ResMut<ContextMenu<LiveWindowMenuCommand>>,
    mut menu_target: ResMut<LiveWindowMenuTarget>,
) {
    if spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&capture))
        || capture.context_menu_open
    {
        // Those presses belong to the menu.
        right_clicks.clear();
        return;
    }
    for _ in right_clicks.read() {
        let Some(hit) = pointer.hovered else {
            continue;
        };
        match hit.part {
            WindowPart::Content if hit.accepts_input => {
                if let Some(session) = ray.passthrough.session() {
                    session.click(PointerButton::Secondary);
                }
            }
            WindowPart::Content => {}
            WindowPart::Bar => {
                let (Ok(live), Some(cursor)) = (windows.get(hit.window), ray.cursor()) else {
                    continue;
                };
                let docked = screens
                    .iter()
                    .any(|screen| screen.members.contains(&hit.window));
                menu_target.0 = Some(hit.window);
                menu.open(cursor, window_menu_model(&live.title, docked));
            }
        }
    }
}

/// Delivers what passthrough reported, before the viewer reads its input:
/// the viewer's own buttons pressed over a window, and keys while it holds
/// the input, become input of the view's window. A press into a window
/// leaves arranging, as a click on empty world does: it clears the
/// selection. A release key gives the keyboard back.
///
/// Bevy releases every key it holds on a frame the view loses the keyboard
/// (which happens as a click mid-look reaches a window), after reading that
/// frame's key events. So on such a frame the reported keys wait, and the
/// next frame presses again every reported key still held.
#[allow(clippy::too_many_arguments)]
pub(super) fn deliver_passthrough_input(
    passthrough: Res<LivePassthrough>,
    host: Query<Entity, With<PrimaryWindow>>,
    mut selection: ResMut<SelectionState>,
    mut buttons: MessageWriter<MouseButtonInput>,
    mut motion: MessageWriter<MouseMotion>,
    mut keys: MessageWriter<KeyboardInput>,
    mut focus_lost: MessageReader<KeyboardFocusLost>,
    mut notices: ResMut<ViewerNotices>,
    mut reported: Local<ReportedKeys>,
) {
    let Some(session) = passthrough.session() else {
        return;
    };
    if let Some(notice) = session.take_outer_input_notice() {
        notices.post(notice);
    }
    let Ok(window) = host.single() else {
        return;
    };
    let state = |pressed: bool| {
        if pressed {
            ButtonState::Pressed
        } else {
            ButtonState::Released
        }
    };
    let key_event = |key_code: KeyCode, key: ScanCode, pressed: bool| {
        #[cfg(target_os = "linux")]
        let logical_key = Key::Unidentified(NativeKey::Xkb(key.0 + 8));
        #[cfg(not(target_os = "linux"))]
        let logical_key = Key::Unidentified(NativeKey::Windows(key.0 as u16));
        KeyboardInput {
            key_code,
            // The character a key types depends on the application's keyboard
            // layout, which the viewer cannot read; its controls go by key code.
            logical_key,
            state: state(pressed),
            text: None,
            repeat: false,
            window,
        }
    };
    let reported = &mut *reported;
    let mut key_events = Vec::new();
    if std::mem::take(&mut reported.press_held_again) {
        key_events.extend(
            reported
                .held
                .iter()
                .map(|(&key_code, &key)| key_event(key_code, key, true)),
        );
    }
    key_events.append(&mut reported.waiting);
    for event in session.take_events() {
        match event {
            PassthroughEvent::WindowPressed(_) => {
                selection.clear();
            }
            PassthroughEvent::ReleaseKeyPressed => session.take_foreground(),
            PassthroughEvent::HostButton { button, pressed } => {
                buttons.write(MouseButtonInput {
                    button: mouse_button(button),
                    state: state(pressed),
                    window,
                });
            }
            PassthroughEvent::Key { key, pressed } => {
                let Some(key_code) = key_code(key) else {
                    continue;
                };
                if pressed {
                    reported.held.insert(key_code, key);
                } else {
                    reported.held.remove(&key_code);
                }
                key_events.push(key_event(key_code, key, pressed));
            }
            PassthroughEvent::PointerMotion { dx, dy } => {
                motion.write(MouseMotion {
                    delta: Vec2::new(dx, dy),
                });
            }
        }
    }
    if focus_lost.read().count() > 0 {
        reported.waiting = key_events;
        reported.press_held_again = true;
    } else {
        keys.write_batch(key_events);
    }
}

/// Forwards host pointer buttons, wheel, and keyboard input directly to
/// built-in Wayland session windows when the host keeps pointer hit-testing.
/// On Windows (and for outer click-through windows) the backend ignores these
/// calls.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_host_input_to_session(
    mut passthrough: ResMut<LivePassthrough>,
    pointer: Res<LiveWindowPointer>,
    pause_menu: Res<PauseMenuState>,
    capture: Res<UiInputCapture>,
    text_entry: Res<TextEntry>,
    windows: AimWindows,
    contents: Query<&GlobalTransform, With<LiveWindowContent>>,
    camera: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    host: Query<&Window, With<PrimaryWindow>>,
    mut button_events: MessageReader<MouseButtonInput>,
    mut wheel_events: MessageReader<MouseWheel>,
    mut key_events: MessageReader<KeyboardInput>,
    mut focus_lost: MessageReader<KeyboardFocusLost>,
) {
    let passthrough = &mut *passthrough;
    let Some(session) = passthrough.session.as_ref() else {
        button_events.clear();
        wheel_events.clear();
        key_events.clear();
        focus_lost.clear();
        return;
    };
    if focus_lost.read().count() > 0 {
        session.release_host_input();
    }
    let menus_open =
        spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&capture))
            || capture.context_menu_open;

    // Ensure embedded aim is up to date on the very first frame the pointer
    // enters a session window so fast clicks land immediately.
    if !menus_open && !capture.pointer_over_ui && !session.window_holds_pointer() {
        if let Some(hovered) = pointer.content_hovered() {
            if passthrough.aimed != Some(hovered) {
                if let (Ok((_, live)), Ok(content), Ok((camera, camera_pose)), Ok(host_window)) = (
                    windows.get(hovered),
                    contents.get(
                        windows
                            .get(hovered)
                            .map(|(_, w)| w.content)
                            .unwrap_or(Entity::PLACEHOLDER),
                    ),
                    camera.single(),
                    host.single(),
                ) {
                    if live.id.is_embedded() {
                        let _ = session.aim(Some(PassthroughAim {
                            window: live.id,
                            projection: frame_projection(
                                camera.clip_from_view(),
                                camera_pose,
                                content,
                                host_window.resolution.physical_size(),
                            ),
                        }));
                        passthrough.aimed = Some(hovered);
                    }
                }
            }
        }
    }

    for event in button_events.read() {
        let Some(button) = pointer_button(event.button) else {
            continue;
        };
        let pressed = event.state.is_pressed();
        if pressed && (menus_open || capture.pointer_over_ui || capture.pointer_over_discover_bar) {
            if matches!(session.foreground(), Foreground::Window(id) if id.is_embedded()) {
                session.take_foreground();
            }
            continue;
        }
        session.forward_host_button(button, pressed);
    }

    if menus_open || capture.pointer_over_ui || capture.pointer_over_discover_bar {
        wheel_events.clear();
    } else {
        for wheel in wheel_events.read() {
            let discrete = matches!(wheel.unit, MouseScrollUnit::Line);
            // Bevy/winit positive Y scrolls up; Wayland positive vertical axis
            // scrolls down.
            session.forward_host_wheel(-f64::from(wheel.x), -f64::from(wheel.y), discrete);
        }
    }

    let suppress_presses =
        spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&capture))
            || text_entry.is_active();
    for key in key_events.read() {
        // Wayland clients handle key repeat themselves; forwarding Bevy's
        // host repeat events would double-repeat held keys.
        if key.repeat {
            continue;
        }
        let pressed = key.state.is_pressed();
        // Always let releases through so keys never stick if a menu or text
        // field opened while a key was held.
        if pressed && suppress_presses {
            continue;
        }
        if let Some(code) = scan_code(key.key_code) {
            session.forward_host_key(code, pressed);
        }
    }
}

fn pointer_button(button: MouseButton) -> Option<PointerButton> {
    match button {
        MouseButton::Left => Some(PointerButton::Primary),
        MouseButton::Right => Some(PointerButton::Secondary),
        MouseButton::Middle => Some(PointerButton::Middle),
        MouseButton::Back => Some(PointerButton::Back),
        MouseButton::Forward => Some(PointerButton::Forward),
        MouseButton::Other(_) => None,
    }
}

/// The keys passthrough reported, for [`deliver_passthrough_input`].
#[derive(Default)]
pub(super) struct ReportedKeys {
    /// Reported pressed and not yet released, by key code.
    held: HashMap<KeyCode, ScanCode>,
    /// Key events kept back from a frame on which the view lost the
    /// keyboard.
    waiting: Vec<KeyboardInput>,
    /// Bevy released every key last frame: press the held ones again.
    press_held_again: bool,
}

fn mouse_button(button: PointerButton) -> MouseButton {
    match button {
        PointerButton::Primary => MouseButton::Left,
        PointerButton::Secondary => MouseButton::Right,
        PointerButton::Middle => MouseButton::Middle,
        PointerButton::Back => MouseButton::Back,
        PointerButton::Forward => MouseButton::Forward,
    }
}

type AimWindows<'w, 's> = Query<'w, 's, (Entity, &'static LiveWindow)>;

/// Decides where the pointer goes for the frame about to be drawn: through
/// to the window whose content it is over, or to the view. Runs once
/// everything has moved, so the window is lined up with what is drawn.
///
/// The pointer goes through only while passthrough keeps the view in front
/// of every other window (the viewer or one of its windows has the
/// keyboard), and no press of the viewer's own is under way. It stays with a window while buttons pressed on it are
/// held, wherever the pointer goes. While the user looks around, the window
/// under the crosshair is aimed at without letting the pointer through, so a
/// click on it is held for it, and goes through once the view lets it.
#[allow(clippy::too_many_arguments)]
pub(super) fn aim_live_window_pointer(
    mut passthrough: ResMut<LivePassthrough>,
    input: ControlInput,
    pointer: Res<LiveWindowPointer>,
    pause_menu: Res<PauseMenuState>,
    capture: Res<UiInputCapture>,
    selection: Res<SelectionState>,
    buttons: Res<ButtonInput<MouseButton>>,
    windows: AimWindows,
    contents: Query<&GlobalTransform, With<LiveWindowContent>>,
    camera: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    mut host: Query<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
) {
    let Ok((host, mut cursor_options)) = host.single_mut() else {
        return;
    };
    let passthrough = &mut *passthrough;
    let Some(session) = passthrough.session.as_ref() else {
        return;
    };
    let guests: Vec<WindowId> = windows
        .iter()
        .map(|(_, window)| window.id)
        .filter(|id| Passthrough::check_target(*id).is_ok())
        .collect();
    if guests != passthrough.guests {
        session.set_guest_windows(&guests);
        passthrough.guests = guests;
    }
    // Passthrough keeps the view in front, with the window last aimed at
    // right below it, while the viewer or one of its windows has the
    // keyboard.
    let in_front = session.in_front();
    let modal_open =
        spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&capture));
    let menus_open = modal_open || capture.context_menu_open;
    let looking = input.pressed(Action::Look) && !modal_open;
    if looking != passthrough.host_holds_input {
        session.set_host_holds_input(looking);
        passthrough.host_holds_input = looking;
    }
    let kept = passthrough.aimed.filter(|_| session.window_holds_pointer());
    let free = in_front
        && !session.holding_back()
        && buttons.get_pressed().next().is_none()
        && !menus_open
        && !selection.pressing();
    let pointed_at = (free || (looking && in_front))
        .then(|| pointer.content_hovered())
        .flatten();
    let target = kept.or(pointed_at);
    let through = kept.is_some() || (free && pointed_at.is_some());
    let aim = target.and_then(|entity| {
        let (_, window) = windows.get(entity).ok()?;
        let content = contents.get(window.content).ok()?;
        let (camera, camera_pose) = camera.single().ok()?;
        Some(PassthroughAim {
            window: window.id,
            projection: frame_projection(
                camera.clip_from_view(),
                camera_pose,
                content,
                host.resolution.physical_size(),
            ),
        })
    });
    passthrough.aimed = aim.as_ref().and(target);
    let has_aim = aim.is_some();
    let has_aim = session.aim(aim).is_ok() && has_aim;
    let hit_test = !(through && has_aim && session.wants_host_click_through());
    if cursor_options.hit_test != hit_test {
        cursor_options.hit_test = hit_test;
    }
}

/// How a window's content quad is drawn on the view's window: from a frame
/// point (`0..1` from the top left) to physical pixels of the view.
fn frame_projection(
    clip_from_view: Mat4,
    camera_pose: &GlobalTransform,
    content: &GlobalTransform,
    view_size: UVec2,
) -> FrameProjection {
    let clip_from_local = clip_from_view * camera_pose.to_matrix().inverse() * content.to_matrix();
    // The quad is a unit square on its origin, y up; the frame runs from its
    // top left corner, y down.
    let across = clip_from_local * Vec4::new(1.0, 0.0, 0.0, 0.0);
    let down = clip_from_local * Vec4::new(0.0, -1.0, 0.0, 0.0);
    let top_left = clip_from_local * Vec4::new(-0.5, 0.5, 0.0, 1.0);
    let half_width = f64::from(view_size.x) * 0.5;
    let half_height = f64::from(view_size.y) * 0.5;
    // Clip space to pixels, homogeneously: x right and y down from the top
    // left, with the depth `w` kept as the third coordinate.
    let pixels = |clip: Vec4| {
        let (x, y, w) = (f64::from(clip.x), f64::from(clip.y), f64::from(clip.w));
        [half_width * (x + w), half_height * (w - y), w]
    };
    let columns = [pixels(across), pixels(down), pixels(top_left)];
    FrameProjection {
        host_from_frame: std::array::from_fn(|row| {
            std::array::from_fn(|column| columns[column][row])
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_atlas::BaseBillboardAtlas;

    #[test]
    fn view_only_content_takes_no_input_but_hides_the_world() {
        for (accepts_input, routed) in [(true, true), (false, false)] {
            let window = Entity::from_raw_u32(7).unwrap();
            let pointer = LiveWindowPointer {
                hovered: Some(WindowHit {
                    window,
                    part: WindowPart::Content,
                    distance: 1.0,
                    accepts_input,
                }),
            };
            assert!(pointer.content_covers_pointer());
            assert_eq!(pointer.content_hovered().is_some(), routed);
        }
        assert!(!LiveWindowPointer::default().content_covers_pointer());
    }

    /// Something in the world that is not a loaded billboard.
    #[derive(Clone, Copy, Debug)]
    enum Shown {
        BaseTile,
        MidTile,
        MorphItem,
        VideoStrip,
    }

    /// A live window 10 units ahead of the pointer and `shown` at `distance`,
    /// after the pointer was tracked.
    fn app_with_window_and(shown: Shown, distance: f32) -> App {
        use crate::video_controls::VideoControlsOwner;
        use crate::video_strip::VideoStripPart;
        use bevy::camera::RenderTargetInfo;

        let mut app = App::new();
        app.init_resource::<PauseMenuState>()
            .insert_resource(crate::tests::test_scene())
            .init_resource::<RenderResolutionSettings>()
            .init_resource::<LivePassthrough>()
            .init_resource::<RightDragCursorState>()
            .init_resource::<LiveWindowPointer>()
            .init_resource::<ViewPointer>()
            .init_resource::<UiInputCapture>()
            .init_resource::<ImageMorph>()
            .add_systems(Update, track_live_window_pointer);
        let mut window = Window {
            resolution: (800, 600).into(),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        app.world_mut()
            .spawn((window, CursorOptions::default(), PrimaryWindow));
        let projection = Projection::from(PerspectiveProjection::default());
        let mut camera = Camera::default();
        camera.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(800, 600),
            scale_factor: 1.0,
        });
        camera.computed.clip_from_view = projection.get_clip_from_view();
        app.world_mut().spawn((
            camera,
            Transform::IDENTITY,
            GlobalTransform::IDENTITY,
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
        ));
        let quad_at = |distance: f32| {
            let pose = Transform::from_xyz(0.0, 0.0, -distance).with_scale(Vec3::splat(4.0));
            (GlobalTransform::from(pose), InheritedVisibility::VISIBLE)
        };
        let window = app.world_mut().spawn_empty().id();
        app.world_mut()
            .spawn((LiveWindowContent::for_test(window), quad_at(10.0)));

        let position = Vec3::NEG_Z * distance;
        let world_size = crate::BILLBOARD_WORLD_SIZE;
        match shown {
            Shown::BaseTile | Shown::MidTile => {
                let mid = matches!(shown, Shown::MidTile);
                app.insert_resource(BaseBillboardAtlas::showing_picture_at(
                    position, world_size, mid,
                ));
            }
            Shown::MorphItem => {
                let mut points = crate::image_morph::tests::scattered(1);
                points[0].position = position;
                app.insert_resource(ImageMorph::displacing(&points, Transform::IDENTITY));
            }
            Shown::VideoStrip => {
                app.world_mut().spawn((
                    VideoStripPart::Panel,
                    VideoControlsOwner::Billboard(1),
                    quad_at(distance),
                ));
            }
        }
        app.update();
        app
    }

    fn assert_keeps_the_pointer_from_a_window_behind_it(shown: Shown) {
        for (distance, window_has_it) in [(5.0, false), (15.0, true)] {
            let app = app_with_window_and(shown, distance);
            let hovered = app.world().resource::<LiveWindowPointer>().hovered;
            assert_eq!(hovered.is_some(), window_has_it, "{shown:?} at {distance}");
            let capture = app.world().resource::<UiInputCapture>();
            assert_eq!(capture.pointer_over_live_window, window_has_it);
        }
    }

    #[test]
    fn a_base_tile_in_front_of_a_window_keeps_the_pointer() {
        assert_keeps_the_pointer_from_a_window_behind_it(Shown::BaseTile);
    }

    #[test]
    fn a_mid_tile_in_front_of_a_window_keeps_the_pointer() {
        assert_keeps_the_pointer_from_a_window_behind_it(Shown::MidTile);
    }

    #[test]
    fn a_morphing_picture_in_front_of_a_window_keeps_the_pointer() {
        assert_keeps_the_pointer_from_a_window_behind_it(Shown::MorphItem);
    }

    #[test]
    fn a_video_strip_in_front_of_a_window_keeps_the_pointer() {
        assert_keeps_the_pointer_from_a_window_behind_it(Shown::VideoStrip);
    }

    fn project(projection: &FrameProjection, frame: [f64; 2]) -> [f64; 2] {
        let m = projection.host_from_frame;
        let [x, y, w] = m.map(|row| row[0] * frame[0] + row[1] * frame[1] + row[2]);
        [x / w, y / w]
    }

    #[test]
    fn a_window_straight_ahead_is_drawn_around_the_view_center() {
        let clip_from_view = Mat4::perspective_infinite_reverse_rh(1.0, 1.6, 0.1);
        let camera_pose = GlobalTransform::IDENTITY;
        // 4 by 3 world units, 10 ahead.
        let content = GlobalTransform::from(
            Transform::from_xyz(0.0, 0.0, -10.0).with_scale(Vec3::new(4.0, 3.0, 1.0)),
        );
        let projection = frame_projection(
            clip_from_view,
            &camera_pose,
            &content,
            UVec2::new(1600, 1000),
        );
        let center = project(&projection, [0.5, 0.5]);
        assert!((center[0] - 800.0).abs() < 1e-3 && (center[1] - 500.0).abs() < 1e-3);
        let top_left = project(&projection, [0.0, 0.0]);
        assert!(top_left[0] < 800.0 && top_left[1] < 500.0, "{top_left:?}");
        // And back: the pixel under a frame point maps to that point.
        let point = projection
            .frame_point_at(project(&projection, [0.2, 0.7]))
            .unwrap();
        assert!((point[0] - 0.2).abs() < 1e-6 && (point[1] - 0.7).abs() < 1e-6);
    }

    #[test]
    fn a_window_behind_the_camera_is_not_under_the_pointer() {
        let clip_from_view = Mat4::perspective_infinite_reverse_rh(1.0, 1.6, 0.1);
        let content = GlobalTransform::from(Transform::from_xyz(0.0, 0.0, 10.0));
        let projection = frame_projection(
            clip_from_view,
            &GlobalTransform::IDENTITY,
            &content,
            UVec2::new(1600, 1000),
        );
        assert_eq!(projection.frame_point_at([800.0, 500.0]), None);
    }
}
