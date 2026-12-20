//! Other applications' windows, live in the world: captured continuously,
//! shown at their own pixel size and used directly with the mouse and
//! keyboard. See `docs/live_windows.md` for the interaction rules.
//!
//! Each window is a root entity at the center of its bar, the part the
//! viewer owns: it is a [`Placeable`], so the selection tools select, move
//! and frame the window by it. Hanging from it are the content quad (the
//! captured frames) above the bar, the bar's own quad and the outline that
//! marks keyboard focus. Windows are never parented to a screen; a screen
//! lays its windows out by writing their transforms, so docking and
//! undocking only edit its member list.

mod arrangement;
mod input;
mod keyboard;
mod menu;
mod placement;
mod scan_codes;

use bevy::asset::RenderAssetUsages;
use bevy::camera::CameraUpdateSystems;
use bevy::input::InputSystems;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::transform::TransformSystems;
use desktop_windows::{FramePacing, WindowCapture, WindowId};
use spatial_viewer_ui::{
    update_typing_focus, update_ui_input_capture, ContextMenuPlugin, ContextMenuSystems,
    WindowKeyboardFocus, WindowPicker,
};

use crate::manual_spacing::{handle_selection_and_drag, Placeable};
use crate::BILLBOARD_WORLD_SIZE;
pub(crate) use arrangement::{WindowArrangement, WindowArrangementSnapshot};
pub(crate) use input::{view_cursor_position, LivePassthrough, ViewPointer};
use menu::LiveWindowMenuCommand;

/// World size of one window pixel, the same for every window so they keep
/// their relative sizes from the desktop: a 1080-pixel-tall window stands
/// two cubes tall.
const WINDOW_PIXEL_WORLD_SIZE: f32 = BILLBOARD_WORLD_SIZE * 2.0 / 1080.0;
const BAR_HEIGHT_PIXELS: f32 = 22.0;
const BAR_GAP_PIXELS: f32 = 10.0;
const BAR_MIN_WIDTH_PIXELS: f32 = 120.0;
const BAR_MAX_WIDTH_PIXELS: f32 = 320.0;
/// Share of the window's width the bar takes, between the bounds above.
const BAR_WIDTH_SHARE: f32 = 0.3;
const OUTLINE_PIXELS: f32 = 4.0;
/// How far behind the content the outline and the screen's panel sit, so
/// they never fight it for depth.
const OUTLINE_DEPTH: f32 = 0.004;
/// Frames a window keeps while it is in view but unfocused; a window with
/// viewer keyboard focus or niri compositor focus keeps every frame.
const IN_VIEW_FRAMES_PER_SECOND: u32 = 30;

pub(crate) struct LiveWindowsPlugin;

impl Plugin for LiveWindowsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WindowPicker>()
            .init_resource::<WindowKeyboardFocus>()
            .init_resource::<placement::ListedWindows>()
            .init_resource::<placement::PendingSessionLaunches>()
            .init_resource::<input::LiveWindowPointer>()
            .init_resource::<input::LivePassthrough>()
            .init_resource::<ViewPointer>()
            .init_resource::<keyboard::LiveWindowKeyboard>()
            .init_resource::<LiveWindowFrameBytes>()
            .init_resource::<menu::LiveWindowMenuTarget>()
            .init_resource::<WindowArrangement>()
            .add_plugins(ContextMenuPlugin::<LiveWindowMenuCommand>::default())
            .add_systems(Startup, create_live_window_assets)
            // After the UI's own pointer snapshot, which this adds to.
            .add_systems(
                PreUpdate,
                (
                    input::start_passthrough,
                    input::track_live_window_pointer,
                    input::forward_host_input_to_session,
                )
                    .chain()
                    .after(update_ui_input_capture),
            )
            .add_systems(
                PreUpdate,
                input::deliver_passthrough_input.before(InputSystems),
            )
            .add_systems(
                Update,
                (
                    placement::list_and_place_picked_windows,
                    arrangement::restore_window_arrangement,
                    show_live_window_frames,
                    input::route_live_window_right_clicks,
                    placement::follow_placeable_moves,
                    keyboard::follow_keyboard_focus,
                    placement::layout_live_screens,
                    pace_live_windows,
                    style_live_window_chrome,
                    publish_keyboard_focus,
                    // Last, to see every change this frame made.
                    arrangement::track_window_arrangement,
                )
                    .chain()
                    // Reads the keyboard as actions, so after this frame's
                    // typing state is settled; follows what the selection
                    // moved this frame.
                    .after(update_typing_focus)
                    .after(handle_selection_and_drag),
            )
            .add_systems(
                Update,
                menu::live_window_menu_systems()
                    .after(input::route_live_window_right_clicks)
                    .after(ContextMenuSystems::Input)
                    .before(ContextMenuSystems::Render),
            )
            // With every pose of the frame about to be drawn final, so the
            // window is lined up with what the user sees.
            .add_systems(
                PostUpdate,
                input::aim_live_window_pointer
                    .after(TransformSystems::Propagate)
                    .after(CameraUpdateSystems),
            );
    }
}

/// A captured window in the world.
#[derive(Component)]
pub(crate) struct LiveWindow {
    id: WindowId,
    /// The program the window belongs to, which tells a window apart from a
    /// later one the system gave the same id.
    process_id: u32,
    title: String,
    capture: WindowCapture,
    pacing: FramePacing,
    /// Size of the frames shown, in pixels; the content's world size
    /// follows it.
    frame_size: UVec2,
    material: Handle<StandardMaterial>,
    content: Entity,
    bar: Entity,
    outline: Entity,
}

/// The quad showing a window's frames.
#[derive(Component)]
pub(crate) struct LiveWindowContent {
    window: Entity,
}

#[cfg(test)]
impl LiveWindowContent {
    pub(crate) fn for_test(window: Entity) -> Self {
        Self { window }
    }
}

/// The bar under a window, which moves it and opens its menu.
#[derive(Component)]
pub(crate) struct LiveWindowBar {
    window: Entity,
}

/// The frame drawn around the window that has the keyboard.
#[derive(Component)]
struct LiveWindowOutline;

/// A screen: a flat panel holding windows side by side, in `members` order.
#[derive(Component)]
pub(crate) struct LiveScreen {
    members: Vec<Entity>,
    panel: Entity,
}

/// The screen's backdrop, sized by its layout.
#[derive(Component)]
pub(crate) struct LiveScreenPanel {
    screen: Entity,
}

/// Bytes of the frames live windows may upload in one frame, reserved in the
/// GPU upload budget so a window frame is never deferred behind image
/// tiles (a deferred replacement shows blank for a frame).
#[derive(Resource, Default)]
pub(crate) struct LiveWindowFrameBytes(pub(crate) usize);

#[derive(Resource)]
struct LiveWindowAssets {
    quad: Handle<Mesh>,
    bar: Handle<StandardMaterial>,
    bar_hovered: Handle<StandardMaterial>,
    outline: Handle<StandardMaterial>,
    panel: Handle<StandardMaterial>,
}

fn flat_material(color: Color) -> StandardMaterial {
    StandardMaterial {
        base_color: color,
        unlit: true,
        cull_mode: None,
        ..default()
    }
}

fn create_live_window_assets(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    #[allow(clippy::disallowed_methods)]
    let assets = LiveWindowAssets {
        quad: meshes.add(Rectangle::new(1.0, 1.0)),
        bar: materials.add(flat_material(Color::srgb(0.62, 0.66, 0.72))),
        bar_hovered: materials.add(flat_material(Color::srgb(0.86, 0.89, 0.93))),
        outline: materials.add(flat_material(Color::srgb(0.36, 0.72, 1.0))),
        panel: materials.add(flat_material(Color::srgb(0.045, 0.05, 0.062))),
    };
    commands.insert_resource(assets);
}

/// World sizes and offsets of an interactive world surface and its drag bar
/// below it. The root entity's origin sits at the center of the drag bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FramedSurfaceGeometry {
    pub(crate) content: Vec2,
    pub(crate) bar: Vec2,
    /// Height of the content's center above the bar's center.
    pub(crate) bar_drop: f32,
    /// Content and bar together, for laying surfaces out.
    pub(crate) footprint: Vec2,
}

impl FramedSurfaceGeometry {
    /// Builds framed surface geometry from a pixel size and world units per pixel.
    pub(crate) fn from_pixel_size(pixel_size: UVec2, pixel_world_size: f32) -> Self {
        let pixels = pixel_size.as_vec2();
        let bar_width =
            (pixels.x * BAR_WIDTH_SHARE).clamp(BAR_MIN_WIDTH_PIXELS, BAR_MAX_WIDTH_PIXELS);
        let content = pixels * pixel_world_size;
        let bar = Vec2::new(bar_width, BAR_HEIGHT_PIXELS) * pixel_world_size;
        let bar_drop =
            content.y * 0.5 + (BAR_GAP_PIXELS + BAR_HEIGHT_PIXELS * 0.5) * pixel_world_size;
        Self {
            content,
            bar,
            bar_drop,
            footprint: Vec2::new(
                content.x,
                content.y + (BAR_GAP_PIXELS + BAR_HEIGHT_PIXELS) * pixel_world_size,
            ),
        }
    }

    /// Where the content's center is, from the bar's.
    pub(crate) fn content_center(&self) -> Vec2 {
        Vec2::new(0.0, self.bar_drop)
    }

    /// The bar, by which the surface is grabbed, and the whole surface.
    pub(crate) fn placeable(&self) -> Placeable {
        let half_width = self.content.x.max(self.bar.x) * 0.5;
        Placeable {
            grab: Rect::from_center_size(Vec2::ZERO, self.bar),
            bounds: Rect::new(
                -half_width,
                -self.bar.y * 0.5,
                half_width,
                self.bar_drop + self.content.y * 0.5,
            ),
        }
    }

    /// Root pose (bar center) that puts the middle of the whole surface at
    /// `middle`'s place, turned as it is.
    pub(crate) fn pose_with_middle_at(&self, middle: Transform) -> Transform {
        let offset = self.placeable().bounds.center().extend(0.0);
        Transform {
            translation: middle.translation - middle.rotation * offset,
            rotation: middle.rotation,
            scale: Vec3::ONE,
        }
    }

    pub(crate) fn content_pose(&self) -> Transform {
        Transform::from_translation(self.content_center().extend(0.0))
            .with_scale(self.content.extend(1.0))
    }

    pub(crate) fn bar_pose(&self) -> Transform {
        Transform::from_scale(self.bar.extend(1.0))
    }
}

fn window_geometry(frame_size: UVec2) -> FramedSurfaceGeometry {
    FramedSurfaceGeometry::from_pixel_size(frame_size, WINDOW_PIXEL_WORLD_SIZE)
}

type ChromeTransforms<'w, 's> = Query<
    'w,
    's,
    &'static mut Transform,
    Or<(
        With<LiveWindowContent>,
        With<LiveWindowBar>,
        With<LiveWindowOutline>,
    )>,
>;

fn outline_pose(geometry: &FramedSurfaceGeometry) -> Transform {
    let outline = geometry.content + Vec2::splat(2.0 * OUTLINE_PIXELS * WINDOW_PIXEL_WORLD_SIZE);
    Transform::from_translation(geometry.content_center().extend(-OUTLINE_DEPTH))
        .with_scale(outline.extend(1.0))
}

/// Sizes and places a window's parts for its frame size. Its bar stays
/// where it is; the content grows or shrinks above it.
fn apply_window_geometry(
    entity: Entity,
    window: &LiveWindow,
    chrome: &mut ChromeTransforms,
    placeables: &mut Query<&mut Placeable, With<LiveWindow>>,
) {
    let geometry = window_geometry(window.frame_size);
    for (part, pose) in [
        (window.content, geometry.content_pose()),
        (window.bar, geometry.bar_pose()),
        (window.outline, outline_pose(&geometry)),
    ] {
        if let Ok(mut transform) = chrome.get_mut(part) {
            *transform = pose;
        }
    }
    if let Ok(mut placeable) = placeables.get_mut(entity) {
        *placeable = geometry.placeable();
    }
}

/// Spawns a window whose capture has started, at `transform`
/// (the center of its bar).
fn spawn_live_window(
    commands: &mut Commands,
    assets: &LiveWindowAssets,
    materials: &mut Assets<StandardMaterial>,
    started: placement::StartedWindow,
    transform: Transform,
) -> Entity {
    // Dark until the first frame arrives.
    #[allow(clippy::disallowed_methods)]
    let placeholder = Color::srgb(0.08, 0.085, 0.1);
    let material = materials.add(flat_material(placeholder));
    let geometry = window_geometry(started.frame_size);
    let root = commands.spawn_empty().id();
    let content = commands
        .spawn((
            Mesh3d(assets.quad.clone()),
            MeshMaterial3d(material.clone()),
            geometry.content_pose(),
            LiveWindowContent { window: root },
        ))
        .id();
    let bar = commands
        .spawn((
            Mesh3d(assets.quad.clone()),
            MeshMaterial3d(assets.bar.clone()),
            geometry.bar_pose(),
            LiveWindowBar { window: root },
        ))
        .id();
    let outline = commands
        .spawn((
            Mesh3d(assets.quad.clone()),
            MeshMaterial3d(assets.outline.clone()),
            outline_pose(&geometry),
            Visibility::Hidden,
            LiveWindowOutline,
        ))
        .id();
    commands
        .entity(root)
        .insert((
            transform,
            Visibility::default(),
            geometry.placeable(),
            Name::new(format!("live window {}", started.title)),
            LiveWindow {
                id: started.id,
                process_id: started.process_id,
                title: started.title,
                capture: started.capture,
                pacing: placement::STARTING_PACING,
                frame_size: started.frame_size,
                material,
                content,
                bar,
                outline,
            },
        ))
        .add_children(&[content, bar, outline]);
    root
}

/// Takes a window out of the world: forgets every reference to it and
/// despawns it, which ends its capture. Passthrough then puts the
/// application's window back where it was.
fn remove_window(
    window: Entity,
    commands: &mut Commands,
    screens: &mut Query<&mut LiveScreen>,
    keyboard: &mut keyboard::LiveWindowKeyboard,
    pointer: &mut input::LiveWindowPointer,
) {
    for mut screen in screens.iter_mut() {
        screen.members.retain(|member| *member != window);
    }
    if keyboard.focused == Some(window) {
        keyboard.focused = None;
    }
    pointer.forget(window);
    commands.entity(window).despawn();
}

/// Shows each window's newest frame and removes windows whose capture ended
/// (the window closed). A window closing is the application's doing, not an
/// arrangement step to undo.
#[allow(clippy::too_many_arguments)]
fn show_live_window_frames(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut windows: Query<(Entity, &mut LiveWindow)>,
    mut chrome: ChromeTransforms,
    mut placeables: Query<&mut Placeable, With<LiveWindow>>,
    mut screens: Query<&mut LiveScreen>,
    mut keyboard: ResMut<keyboard::LiveWindowKeyboard>,
    mut pointer: ResMut<input::LiveWindowPointer>,
    mut arrangement: ResMut<WindowArrangement>,
) {
    for (entity, mut window) in &mut windows {
        if let Some(end) = window.capture.ended() {
            info!("live window {:?} ended: {end:?}", window.title);
            remove_window(
                entity,
                &mut commands,
                &mut screens,
                &mut keyboard,
                &mut pointer,
            );
            arrangement.adopt_this_frame();
            continue;
        }
        let Some(frame) = window.capture.take_frame() else {
            continue;
        };
        let size = UVec2::new(frame.width, frame.height);
        // A fresh image per frame, as video frames do: the GPU copy of the
        // last one is dropped when this one is extracted.
        let image = images.add(Image::new(
            Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            frame.pixels,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::RENDER_WORLD,
        ));
        if let Some(material) = materials.get_mut(&window.material) {
            material.base_color = Color::WHITE;
            material.base_color_texture = Some(image);
        }
        if size != window.frame_size {
            window.frame_size = size;
            apply_window_geometry(entity, &window, &mut chrome, &mut placeables);
        }
    }
}

/// Every frame for a focused window (viewer keyboard or niri focus), 30 a
/// second for others in view, none for those out of view.
fn pace_live_windows(
    keyboard: Res<keyboard::LiveWindowKeyboard>,
    mut windows: Query<(Entity, &mut LiveWindow)>,
    visibility: Query<&ViewVisibility>,
    mut frame_bytes: ResMut<LiveWindowFrameBytes>,
) {
    let mut bytes = 0;
    for (entity, mut window) in &mut windows {
        let in_view = visibility
            .get(window.content)
            .is_ok_and(|visibility| visibility.get());
        let focused = keyboard.focused == Some(entity);
        #[cfg(target_os = "linux")]
        let focused = focused || window.capture.is_focused();
        let pacing = if focused {
            FramePacing::Native
        } else if in_view {
            FramePacing::frames_per_second(IN_VIEW_FRAMES_PER_SECOND)
        } else {
            FramePacing::Paused
        };
        if pacing != window.pacing {
            window.capture.set_pacing(pacing);
            window.pacing = pacing;
        }
        if pacing != FramePacing::Paused {
            bytes += window.frame_size.x as usize * window.frame_size.y as usize * 4;
        }
    }
    frame_bytes.0 = bytes;
}

/// Lights the hovered bar and outlines the window with the keyboard.
fn style_live_window_chrome(
    assets: Res<LiveWindowAssets>,
    pointer: Res<input::LiveWindowPointer>,
    keyboard: Res<keyboard::LiveWindowKeyboard>,
    windows: Query<(Entity, &LiveWindow)>,
    mut bars: Query<&mut MeshMaterial3d<StandardMaterial>, With<LiveWindowBar>>,
    mut outlines: Query<&mut Visibility, With<LiveWindowOutline>>,
) {
    for (entity, window) in &windows {
        if let Ok(mut material) = bars.get_mut(window.bar) {
            let handle = if pointer.bar_hovered(entity) {
                &assets.bar_hovered
            } else {
                &assets.bar
            };
            if material.0 != *handle {
                material.0 = handle.clone();
            }
        }
        if let Ok(mut visibility) = outlines.get_mut(window.outline) {
            visibility.set_if_neq(if keyboard.focused == Some(entity) {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            });
        }
    }
}

/// Tells the interface which window has the keyboard: keys stand down and a
/// hint names it.
fn publish_keyboard_focus(
    keyboard: Res<keyboard::LiveWindowKeyboard>,
    windows: Query<&LiveWindow>,
    mut focus: ResMut<WindowKeyboardFocus>,
) {
    let holder = keyboard
        .focused
        .and_then(|entity| windows.get(entity).ok())
        .map(|window| window.title.clone());
    if focus.holder != holder {
        match &holder {
            Some(title) => info!("keyboard to the window {title:?}"),
            None => info!("keyboard back to the viewer"),
        }
        focus.holder = holder;
    }
}

/// Initializes every system of the plugin, which is where conflicting
/// parameters surface, for the viewer's test that checks them all.
#[cfg(test)]
pub(crate) fn initialize_systems_for_test(world: &mut World) {
    fn initialize<Marker>(world: &mut World, system: impl IntoSystem<(), (), Marker>) {
        IntoSystem::into_system(system).initialize(world);
    }
    initialize(world, input::start_passthrough);
    initialize(world, input::track_live_window_pointer);
    initialize(world, input::forward_host_input_to_session);
    initialize(world, placement::list_and_place_picked_windows);
    initialize(world, arrangement::restore_window_arrangement);
    initialize(world, show_live_window_frames);
    initialize(world, input::route_live_window_right_clicks);
    initialize(world, input::deliver_passthrough_input);
    initialize(world, placement::follow_placeable_moves);
    initialize(world, keyboard::follow_keyboard_focus);
    initialize(world, placement::layout_live_screens);
    initialize(world, pace_live_windows);
    initialize(world, style_live_window_chrome);
    initialize(world, publish_keyboard_focus);
    initialize(world, input::aim_live_window_pointer);
    initialize(world, arrangement::track_window_arrangement);
    menu::initialize_systems_for_test(world);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bar_hangs_below_the_content_and_stays_within_its_bounds() {
        let geometry = window_geometry(UVec2::new(1920, 1080));
        assert!((geometry.content.y - BILLBOARD_WORLD_SIZE * 2.0).abs() < 1e-4);
        assert!(geometry.bar_drop > geometry.content.y * 0.5 + geometry.bar.y * 0.5);
        assert!(
            (geometry.bar.x - BAR_MAX_WIDTH_PIXELS * WINDOW_PIXEL_WORLD_SIZE).abs() < 1e-5,
            "a wide window's bar stops at its maximum"
        );
        let narrow = window_geometry(UVec2::new(200, 300));
        assert!(
            (narrow.bar.x - BAR_MIN_WIDTH_PIXELS * WINDOW_PIXEL_WORLD_SIZE).abs() < 1e-5,
            "a narrow window's bar keeps its minimum"
        );
        assert!(geometry.footprint.y > geometry.content.y);
    }

    #[test]
    fn a_window_is_grabbed_by_its_bar_and_bounded_by_bar_and_content() {
        let geometry = window_geometry(UVec2::new(1600, 900));
        let placeable = geometry.placeable();
        assert_eq!(placeable.grab.size(), geometry.bar);
        assert!(placeable.grab.contains(Vec2::ZERO));
        assert!(
            !placeable.grab.contains(geometry.content_center()),
            "the content is the application's, not a handle"
        );
        assert!((placeable.bounds.height() - geometry.footprint.y).abs() < 1e-5);
        assert!((placeable.bounds.width() - geometry.content.x).abs() < 1e-5);
        assert!(placeable.bounds.contains(geometry.content_center()));
    }

    #[test]
    fn a_pose_by_the_middle_puts_the_whole_window_there() {
        let geometry = window_geometry(UVec2::new(1600, 900));
        let middle = Transform::from_xyz(1.0, 2.0, -30.0).with_rotation(Quat::from_rotation_y(0.4));
        let pose = geometry.pose_with_middle_at(middle);
        let center = geometry
            .placeable()
            .world_center(&GlobalTransform::from(pose));
        assert!(center.distance(middle.translation) < 1e-4);
        assert_eq!(pose.rotation, middle.rotation);
    }
}
