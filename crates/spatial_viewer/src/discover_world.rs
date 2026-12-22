//! Discover as an interactive billboard in the world (or 2D fullscreen overlay).
//!
//! When Discover is in `3D in-world` mode, opening it keeps flight live and
//! renders the whole Discover panel through a dedicated offscreen UI camera
//! into a texture shown on an interactive world surface with a drag handle bar
//! below it (a [`Placeable`], like OS live windows). Pointer rays hitting the
//! panel surface are mapped from its UVs to UI logical pixels so tabs, buttons,
//! sliders, scrollbars, hover tips, and text fields stay interactive in the
//! world, while the bar below selects and moves the gallery. In `2D overlay`
//! mode, Discover opens as a fullscreen modal overlay while existing popped-out
//! cards remain interactive once the modal closes.
//!
//! Review tiles can also pop out into the world: both the tile pop-out button
//! and double-clicking a tile spawn (or refocus) a full-size [`Placeable`]
//! billboard directly in front of where the player is looking using the
//! viewer's shared `fit_view` framing (without changing selection). Popped-out
//! billboards reuse the exact `manual_spacing` drag, scroll-depth, gizmo,
//! highlight, and fit-view machinery as normal billboards, face the camera
//! according to [`BillboardFacingSettings`], and display a clickable in-world
//! return arrow pointing back to the Discover tab that animates them back into
//! their grid slot and despawns them. World cards stay alive when the gallery
//! billboard closes, and their tile icons keep reflecting the Minimize state.

use std::collections::HashSet;

use bevy::asset::RenderAssetUsages;
use bevy::camera::{ClearColorConfig, ImageRenderTarget, RenderTarget, RenderTargetInfo, Viewport};
use bevy::ecs::system::SystemParam;
use bevy::image::ImageSampler;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::extract_component::ExtractComponent;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::ui::{ComputedUiRenderTargetInfo, UiSystems};
use bevy::window::{CursorOptions, PrimaryWindow, SystemCursorIcon};
use spatial_viewer_ui::discovery_panel::Panel;
use spatial_viewer_ui::hover_tip::{
    present_hover_tip, spawn_hover_tip_with, HoverTipDwell, HoverTipRoot, HoverTipTarget,
};
use spatial_viewer_ui::hud_style::{chassis_drop_shadow, ui_color, HudIcon, HudTheme};
use spatial_viewer_ui::{
    combo_bounds, handle_pause_menu_buttons, update_pause_panels, BillboardFacingAxis,
    BillboardFacingSettings, ComboScrim, ComboTip, ContextMenu, ContextMenuRootMarker,
    ContextMenuSystems, ControlPanelState, DiscoverInWorld, DiscoverTileCommand, DiscoverUiMode,
    DiscoverUiPointer, DiscoverWorldCommand, MenuCombobox, PauseMenuState, PreviewTextureBank,
    RenderResolutionSettings, UiCursor, UiPointerInput, ViewSettings, ViewerUiPanel,
};

use crate::base_atlas::{combine_billboard_hit, BaseBillboardAtlas};
use crate::discover_surface_mips::{
    DiscoverPerspectiveSurfacePlugin, DiscoverSurfaceLook, DiscoverSurfaceMaterial,
    DiscoverSurfacePerspective, DISCOVER_SURFACE_FORMAT,
};
use crate::discovery_previews::discover_trilinear_sampler;
use crate::fit_view::{billboard_view_corners, focused_billboard_pose};
use crate::folders::face_camera;
use crate::image_loading::{content_half_extents, MediaBillboard};
use crate::image_morph::ImageMorph;
use crate::live_windows::{
    view_cursor_position, FramedSurfaceGeometry, LivePassthrough, LiveWindowBar, LiveWindowContent,
};
use crate::manual_spacing::{
    cursor_world_ray_at, handle_selection_and_drag, nearest_billboard_hit, nearest_picture_hit,
    Placeable, PlaceableMoved, SelectionState, TranslateGizmo,
};
use crate::media_decode::hero_mip_level_count;
use crate::point_cloud::ViewBounds;
use crate::scene_obstacles::{allow_for_turning, Obstacle, SceneObstacles};
use crate::video_controls::{ray_plane_hit, ray_rect_hit};
use crate::video_strip::{nearest_strip_hit, VideoStripHitQuery};
use crate::video_strip_layout::clip_polygon_plane;
use crate::{ExplorerScene, FlyCamera, RightDragCursorState, BILLBOARD_WORLD_SIZE};

/// Logical size of the offscreen Discover UI layout (16:9, matching the
/// billboard's content aspect).
pub(crate) const DISCOVER_UI_LOGICAL_SIZE: UVec2 = UVec2::new(1600, 900);
/// Maximum power-of-two virtual glyph/SDF layout scale (`1x, 2x, 4x, 8x`).
/// Geometry and Review images render directly in 3D perspective at native
/// screen resolution; only Bevy's bitmap `FontAtlas` and UI SDF antialiasing
/// use a power-of-two layout scale matched to the near-edge screen pixel density.
const DISCOVER_MAX_GLYPH_SCALE: f32 = 8.0;
/// World scale of the gallery billboard's width relative to `BILLBOARD_WORLD_SIZE`.
const GALLERY_SCALE: f32 = 1.75;
/// Target share of the viewport (height or width, whichever binds first)
/// filled by the Discover gallery when opened in 3D, matching live windows'
/// close, immediately readable framing.
const GALLERY_VIEW_SHARE: f32 = 0.82;
/// Fallback spawn distance when no perspective projection is available
/// (matches 16:9 / 45 deg FOV at `GALLERY_VIEW_SHARE`).
const GALLERY_FALLBACK_DISTANCE: f32 = BILLBOARD_WORLD_SIZE * 1.5;
/// Clearance kept behind a newly popped-out billboard when pushing a
/// conflicting front Discover gallery back out of its way.
const GALLERY_PUSH_CLEARANCE_FRACTION: f32 = 0.08;
/// Clearance kept in front of any overlapping earlier popped-out card when
/// stacking pop-outs so the newest card sits cleanly in front with zero
/// overlap or z-fighting. The gallery keeps the same clearance to the pictures,
/// folders, windows and cards it opens in front of.
const OBSTACLE_CLEARANCE_FRACTION: f32 = 0.016;
/// The same clearance as a share of the depth it is kept at, for where the one
/// above is too few steps of the depth buffer: some 8,000 of them anywhere.
const OBSTACLE_CLEARANCE_DEPTH_SHARE: f32 = 0.001;
/// How much more than the gallery itself is searched for obstacles, so none
/// just beside it touches its edge.
const GALLERY_OBSTACLE_MARGIN: f32 = 1.04;
/// Gentle breathing-room multiplier on top of `focused_billboard_pose`'s
/// edge-to-edge `fit_view` distance so popped-out cards and their top-right
/// return-to-Discover arrow sit clearly inside the viewport and clear of the
/// viewer HUD chrome (including the `> DEVELOPER` pill and its shadow) across
/// square, portrait, and landscape aspects.
const POPOUT_HUD_MARGIN: f32 = 1.35;
/// Duration of the Minimize animation.
const MINIMIZE_SECS: f32 = 0.28;
/// Diameter of a world card's circular return-to-Discover button as a share of
/// its effective viewport-fit height (`height.max(width / 1.6)`), giving a
/// consistent visual diameter across square, portrait, and 16:9 landscape
/// pop-outs while clamping for ultra-wide or narrow strips.
const CARD_RETURN_BUTTON_HEIGHT_SHARE: f32 = 0.072;
const CARD_RETURN_BUTTON_REFERENCE_ASPECT: f32 = 1.6;
const CARD_RETURN_BUTTON_MIN_WORLD_SHARE: f32 = 0.036;
const CARD_RETURN_BUTTON_MAX_SHORT_SIDE_SHARE: f32 = 0.20;
/// Inset from the card's top-right picture corner as a share of button size.
const CARD_RETURN_BUTTON_MARGIN_SHARE: f32 = 0.32;
/// Subtle hover growth factor for the circular return-to-Discover button.
const CARD_RETURN_BUTTON_HOVER_SCALE: f32 = 1.12;
/// Arrow icon size inside the circular return button.
const CARD_RETURN_ARROW_SCALE: f32 = 0.62;
/// Local +Z offsets for a card's return-to-Discover button layers, shared
/// between rendering (`spawn_card`) and near-plane / obstacle depth checks.
const CARD_RETURN_BADGE_Z_SHARE: f32 = 0.002;
const CARD_RETURN_RING_CHILD_Z: f32 = 0.002;
const CARD_RETURN_ARROW_CHILD_Z: f32 = 0.004;
/// Resolution of the smooth anti-aliased disc and ring mask textures.
const BADGE_TEXTURE_PX: u32 = 128;
/// Drag bar texels per UI pixel, so its edge stays crisp when flown up to.
const BAR_TEXELS_PER_PIXEL: f32 = 4.0;
/// Rim thickness of the drag bar, in UI pixels.
const BAR_RIM_PIXELS: f32 = 1.5;
/// Dots of the drag bar's grip, their spacing and their radius in UI pixels.
const BAR_GRIP_DOTS: UVec2 = UVec2::new(9, 2);
const BAR_GRIP_PITCH: f32 = 6.0;
const BAR_GRIP_RADIUS: f32 = 1.4;
/// Default return arrow angle (-135 deg, down-left) when Discover is closed or
/// no gallery direction can be projected into the card's plane.
const CARD_RETURN_FALLBACK_ANGLE: f32 = -3.0 * std::f32::consts::FRAC_PI_4;

pub(crate) struct DiscoverWorldPlugin;

impl Plugin for DiscoverWorldPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<PlaceableMoved>()
            .add_plugins(DiscoverPerspectiveSurfacePlugin)
            .init_resource::<DiscoverWorldAssets>()
            .init_resource::<DiscoverGalleryBarHover>()
            .init_resource::<DiscoverCardReturnHover>()
            .add_systems(Startup, setup_discover_ui_surface)
            .add_systems(
                PreUpdate,
                route_discover_pointer
                    .after(UiSystems::Focus)
                    .before(spatial_viewer_ui::discovery_panel::apply_discover_pointer),
            )
            .add_systems(
                Update,
                sync_discover_ui_mode
                    .after(handle_pause_menu_buttons)
                    .before(update_pause_panels)
                    .before(sync_discover_ui_surface),
            )
            .add_systems(
                Update,
                (
                    sync_discover_ui_surface,
                    sync_gallery_billboard,
                    cancel_minimize_on_lift,
                    face_discover_cards,
                    drain_world_commands,
                    sync_card_textures,
                    animate_minimizing_cards,
                    orient_card_return_arrows,
                    restyle_gallery,
                    style_discover_chrome,
                )
                    .chain()
                    .after(ContextMenuSystems::Render)
                    .after(handle_selection_and_drag),
            )
            .add_systems(
                PostUpdate,
                (
                    sync_discover_perspective_surface
                        .in_set(UiSystems::Prepare)
                        .after(bevy::camera::CameraUpdateSystems)
                        .before(bevy::ui::update::propagate_ui_target_cameras),
                    restore_discover_camera_target_info
                        .in_set(UiSystems::Prepare)
                        .after(bevy::ui::update::propagate_ui_target_cameras),
                    remeasure_rescaled_text
                        .in_set(UiSystems::Content)
                        .before(bevy::text::detect_text_needs_rerender::<Text>),
                ),
            );
    }
}

#[derive(Resource, Default)]
struct DiscoverWorldAssets {
    quad: Option<Handle<Mesh>>,
    surface_quad: Option<Handle<Mesh>>,
    ui_material: Option<Handle<DiscoverSurfaceMaterial>>,
    ui_edge_material: Option<Handle<DiscoverSurfaceMaterial>>,
    rt_image: Option<Handle<Image>>,
    rt_size: UVec2,
    bar_material: Option<Handle<StandardMaterial>>,
    bar_solid_material: Option<Handle<StandardMaterial>>,
    bar_hovered_material: Option<Handle<StandardMaterial>>,
    return_badge_material: Option<Handle<StandardMaterial>>,
    return_badge_hovered_material: Option<Handle<StandardMaterial>>,
    return_ring_material: Option<Handle<StandardMaterial>>,
    return_ring_hovered_material: Option<Handle<StandardMaterial>>,
    return_arrow_material: Option<Handle<StandardMaterial>>,
}

#[derive(Resource, Default)]
struct DiscoverGalleryBarHover {
    hovered: bool,
}

#[derive(Resource, Default)]
struct DiscoverCardReturnHover {
    hovered: Option<Entity>,
    /// Window-space logical rect of the hovered return button, used to anchor
    /// the floating `"Return to Discover"` tooltip.
    anchor: Option<Rect>,
}

/// Window-space floating tooltip chip shown when hovering a popped-out card's
/// in-world return-to-Discover arrow.
#[derive(Component)]
struct DiscoverReturnTipRoot;

#[derive(Component)]
struct DiscoverReturnTipText;

/// The offscreen UI camera that renders the Discover panel into its texture.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub(crate) struct DiscoverUiCamera;

/// Root of the offscreen UI tree that carries Discover and its floating UI.
#[derive(Component)]
pub(crate) struct DiscoverUiRoot;

/// Discover owns its meshes and textures independently of catalog reloads,
/// cutaway slices, and switches between the catalog renderers.
#[derive(Component)]
pub(crate) struct DiscoverBillboard;

/// The single world root displaying the interactive Discover gallery UI and
/// its drag handle bar. Its origin sits at the center of the drag bar, matching
/// OS live windows.
#[derive(Component)]
pub(crate) struct DiscoverGalleryBillboard;

/// The quad showing the offscreen Discover UI texture above the drag bar.
#[derive(Component)]
pub(crate) struct DiscoverGallerySurface;

/// The slim drag handle bar below the Discover gallery surface.
#[derive(Component)]
pub(crate) struct DiscoverGalleryBar;

/// The quad showing a popped-out Review card's image (unit quad scaled to the
/// card's content size), used for depth occlusion against OS live windows.
#[derive(Component)]
pub(crate) struct DiscoverCardSurface;

/// Circular backdrop behind a popped-out card's in-world return-to-Discover arrow.
#[derive(Component)]
struct DiscoverCardReturnBadge {
    card: Entity,
    base_size: f32,
}

/// Crisp circular border ring around the return button (highlights with the
/// theme's warm accent on hover).
#[derive(Component)]
struct DiscoverCardReturnRing {
    card: Entity,
}

/// Directional in-world arrow inside a popped-out card's return button, rotated
/// every frame to point back toward the Discover tab.
#[derive(Component)]
struct DiscoverCardReturnArrow {
    card: Entity,
}

/// One Review image card living in the world as a pure [`Placeable`].
#[derive(Component)]
struct DiscoverWorldCard {
    digest: String,
    material: Handle<StandardMaterial>,
    tile_rect: Rect,
    half_extents: Vec2,
    world_size: f32,
    /// Full un-minimized uniform scale restored if the user lifts the card out
    /// of an in-progress Minimize animation.
    rest_scale: f32,
    has_original: bool,
    requested_hq_fallback: bool,
    /// Longest edge of the texture currently bound to `material` so cache
    /// eviction of a high-res thumbnail never lets a smaller bucket downgrade it.
    displayed_side: u32,
}

/// In-progress Minimize animation for one world card.
#[derive(Component)]
struct DiscoverCardMinimize {
    elapsed: f32,
    start: Transform,
    /// Target slot pose in the gallery root's local frame so moving the gallery
    /// mid-animation still pulls the card into its slot.
    local_end: Transform,
    /// World-space fallback if the gallery closes before the animation finishes.
    fallback_end: Transform,
    /// When Discover was already closed on click, shrink cleanly in place
    /// instead of flying across empty space toward a vanished panel.
    in_place: bool,
}

pub(crate) fn gallery_geometry(size: UVec2, world_size: f32) -> FramedSurfaceGeometry {
    let width = world_size * GALLERY_SCALE;
    let pixel_world = width / size.x.max(1) as f32;
    FramedSurfaceGeometry::from_pixel_size(size, pixel_world)
}

/// The drag bar: a raised key like the panel's own, with a grip in the middle.
/// It is one picture on one quad, so no layer of it can fight another for
/// depth. Each mip level is drawn at its own size rather than filtered down.
fn bar_texture(theme: &HudTheme, hovered: bool) -> Image {
    let bar = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
    let pixel_world = bar.content.x / DISCOVER_UI_LOGICAL_SIZE.x as f32;
    let pixels = bar.bar / pixel_world;
    let size = (pixels * BAR_TEXELS_PER_PIXEL).round().as_uvec2();
    let mip_level_count = hero_mip_level_count(size.x, size.y);

    let opaque = |token| Vec3::from(ui_color(token).to_srgba().to_f32_array_no_alpha());
    let raised = &theme.surface.raised;
    let mark = opaque(if hovered {
        theme.ink.primary
    } else {
        theme.ink.secondary
    });
    // Hovering lights the whole bar a little, and its rim and grip fully.
    let lift = if hovered { 0.12 } else { 0.0 };
    let rim_strength = if hovered { 0.9 } else { 0.45 };
    let (top, bottom) = (opaque(raised.top), opaque(raised.bottom));

    let mut data = Vec::new();
    for mip in 0..mip_level_count {
        let level = UVec2::new((size.x >> mip).max(1), (size.y >> mip).max(1));
        let texel = pixels / level.as_vec2();
        let coverage = |distance: f32| (0.5 - distance / texel.max_element()).clamp(0.0, 1.0);
        for y in 0..level.y {
            for x in 0..level.x {
                let at = (UVec2::new(x, y).as_vec2() + 0.5) * texel - pixels * 0.5;
                let radius = pixels.y * 0.5;
                let along = (at.x.abs() - (pixels.x * 0.5 - radius)).max(0.0);
                let edge = Vec2::new(along, at.y).length() - radius;
                let grid = (BAR_GRIP_DOTS.as_vec2() - 1.0) * 0.5;
                let dot = ((at / BAR_GRIP_PITCH + grid).round())
                    .clamp(Vec2::ZERO, BAR_GRIP_DOTS.as_vec2() - 1.0);
                let grip = at.distance((dot - grid) * BAR_GRIP_PITCH) - BAR_GRIP_RADIUS;

                let color = top
                    .lerp(bottom, at.y / pixels.y + 0.5)
                    .lerp(mark, lift)
                    .lerp(mark, rim_strength * coverage(-(edge + BAR_RIM_PIXELS)))
                    .lerp(mark, coverage(grip));
                let [r, g, b, a] = color
                    .extend(coverage(edge))
                    .to_array()
                    .map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8);
                data.extend_from_slice(&[r, g, b, a]);
            }
        }
    }
    let mut image = Image::new_uninit(
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.mip_level_count = mip_level_count;
    image.data = Some(data);
    image.sampler = discover_trilinear_sampler();
    image
}

fn card_material(texture: Option<Handle<Image>>) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: texture,
        alpha_mode: AlphaMode::Mask(0.05),
        cull_mode: None,
        unlit: true,
        fog_enabled: false,
        ..default()
    }
}

fn create_discover_rt_image(size: UVec2) -> Image {
    let extent = Extent3d {
        width: size.x.max(1),
        height: size.y.max(1),
        depth_or_array_layers: 1,
    };
    let mut image = Image::new_uninit(
        extent,
        TextureDimension::D2,
        DISCOVER_SURFACE_FORMAT,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT;
    image.sampler = ImageSampler::linear();
    image
}

/// Unit quad (`[-0.5, 0.5]^2`) with both front (`+Z`) and back (`-Z`) faces so
/// both the forward pass and opaque depth/motion-vector prepasses render the
/// 3D Discover panel identically from either side.
fn double_sided_unit_quad() -> Mesh {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [-0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, -0.5, 0.0],
            [-0.5, -0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, -0.5, 0.0],
            [-0.5, -0.5, 0.0],
        ],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
        ],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
    );
    mesh.insert_indices(Indices::U16(vec![
        0, 3, 2, 0, 2, 1, // front (+Z)
        4, 6, 7, 4, 5, 6, // back (-Z)
    ]));
    mesh
}

fn desired_discover_rt_size(
    windows: &Query<&Window, With<PrimaryWindow>>,
    render_resolution: Option<&RenderResolutionSettings>,
) -> UVec2 {
    let win_px = windows
        .single()
        .ok()
        .map(|w| w.resolution.physical_size())
        .filter(|s| s.x > 0 && s.y > 0)
        .unwrap_or(DISCOVER_UI_LOGICAL_SIZE);
    render_resolution
        .map_or(win_px, |res| res.target_size(win_px))
        .max(UVec2::ONE)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Generates a smooth anti-aliased white-alpha circular mask texture so
/// circular in-world badges have crisp edges at every zoom without polygon
/// stair-stepping, while staying 100% theme-tinted via `StandardMaterial`.
fn badge_mask_texture(inner_radius: Option<f32>, outer_radius: f32) -> Image {
    let side = BADGE_TEXTURE_PX;
    let center = (side as f32 - 1.0) * 0.5;
    let half = side as f32 * 0.5;
    let aa = 1.6 / half;
    let mut data = vec![255u8; (side * side * 4) as usize];
    for y in 0..side {
        for x in 0..side {
            let dx = (x as f32 - center) / half;
            let dy = (y as f32 - center) / half;
            let r = (dx * dx + dy * dy).sqrt();
            let outer = 1.0 - smoothstep(outer_radius - aa, outer_radius + aa, r);
            let alpha = match inner_radius {
                Some(inner) => outer * smoothstep(inner - aa, inner + aa, r),
                None => outer,
            };
            let idx = ((y * side + x) * 4 + 3) as usize;
            data[idx] = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    image
}

fn icon_material(texture: Handle<Image>, tint: Color) -> StandardMaterial {
    StandardMaterial {
        base_color: tint,
        base_color_texture: Some(texture),
        alpha_mode: AlphaMode::Blend,
        cull_mode: None,
        unlit: true,
        fog_enabled: false,
        ..default()
    }
}

/// The pixels the drag bar covers whole, drawn as solid. Splats are drawn after
/// everything that blends and would hide the bar without the depth this writes.
fn bar_solid_material(texture: Handle<Image>) -> StandardMaterial {
    StandardMaterial {
        alpha_mode: AlphaMode::Mask(0.99),
        ..icon_material(texture, Color::WHITE)
    }
}

fn return_badge_idle_color(theme: &HudTheme) -> Color {
    ui_color(theme.surface.sunken.top.with_alpha(1.0))
}

fn return_badge_hover_color(theme: &HudTheme) -> Color {
    ui_color(theme.surface.raised.top.with_alpha(1.0))
}

fn return_ring_idle_color(theme: &HudTheme) -> Color {
    ui_color(theme.ink.secondary.with_alpha(0.55))
}

fn return_ring_hover_color(theme: &HudTheme) -> Color {
    ui_color(theme.search.domain.accent.with_alpha(1.0))
}

#[allow(clippy::too_many_arguments)]
fn setup_discover_ui_surface(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut surface_materials: ResMut<Assets<DiscoverSurfaceMaterial>>,
    mut in_world: ResMut<DiscoverInWorld>,
    mut assets: ResMut<DiscoverWorldAssets>,
    view_settings: Option<Res<ViewSettings>>,
    render_resolution: Option<Res<RenderResolutionSettings>>,
    mut surface_perspective: ResMut<DiscoverSurfacePerspective>,
    windows: Query<&Window, With<PrimaryWindow>>,
    gallery: Option<Res<crate::ui_gallery::UiGalleryRun>>,
    theme: Res<HudTheme>,
) {
    let size = DISCOVER_UI_LOGICAL_SIZE;
    let rt_size = desired_discover_rt_size(&windows, render_resolution.as_deref());
    let rt_texture = images.add(create_discover_rt_image(rt_size));
    *surface_perspective = DiscoverSurfacePerspective::default();

    let camera = commands
        .spawn((
            Camera2d,
            Camera {
                // Render before the main 3D scene (`order: -2`) so the gallery
                // quad composites this frame's perspective-projected UI 1:1.
                order: -4,
                is_active: false,
                clear_color: ClearColorConfig::Custom(Color::NONE),
                ..default()
            },
            Msaa::Off,
            RenderTarget::Image(ImageRenderTarget {
                handle: rt_texture.clone(),
                scale_factor: 1.0,
            }),
            DiscoverUiCamera,
            Name::new("discover UI camera"),
        ))
        .id();
    let root = commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(Color::NONE),
            UiTargetCamera(camera),
            DiscoverUiRoot,
            Name::new("discover UI root"),
        ))
        .id();
    let badge_disc = images.add(badge_mask_texture(None, 0.94));
    let badge_ring = images.add(badge_mask_texture(Some(0.86), 0.96));
    assets.quad = Some(meshes.add(Rectangle::new(1.0, 1.0)));
    assets.surface_quad = Some(meshes.add(double_sided_unit_quad()));
    let [solid, edge] = surface_looks(&theme).map(|look| {
        surface_materials.add(DiscoverSurfaceMaterial {
            surface_tex: rt_texture.clone(),
            look,
        })
    });
    assets.ui_material = Some(solid);
    assets.ui_edge_material = Some(edge);
    assets.rt_image = Some(rt_texture.clone());
    assets.rt_size = rt_size;
    let [bar, bar_hovered] = [false, true].map(|hovered| images.add(bar_texture(&theme, hovered)));
    assets.bar_solid_material = Some(materials.add(bar_solid_material(bar.clone())));
    assets.bar_material = Some(materials.add(icon_material(bar, Color::WHITE)));
    assets.bar_hovered_material = Some(materials.add(icon_material(bar_hovered, Color::WHITE)));
    assets.return_badge_material = Some(materials.add(icon_material(
        badge_disc.clone(),
        return_badge_idle_color(&theme),
    )));
    assets.return_badge_hovered_material =
        Some(materials.add(icon_material(badge_disc, return_badge_hover_color(&theme))));
    assets.return_ring_material = Some(materials.add(icon_material(
        badge_ring.clone(),
        return_ring_idle_color(&theme),
    )));
    assets.return_ring_hovered_material =
        Some(materials.add(icon_material(badge_ring, return_ring_hover_color(&theme))));
    assets.return_arrow_material = Some(materials.add(icon_material(
        HudIcon::ReturnArrow.handle(),
        ui_color(theme.ink.primary.with_alpha(1.0)),
    )));
    let mode = view_settings
        .as_deref()
        .map_or(DiscoverUiMode::InWorld, |settings| {
            settings.discover_ui_mode
        });
    in_world.enabled = gallery.is_none() && mode.is_in_world();
    in_world.camera = Some(camera);
    in_world.image = Some(rt_texture);
    in_world.root = Some(root);
    in_world.size = size;
    in_world.scale_factor = 1.0;
}

/// Syncs [`DiscoverInWorld::enabled`] with [`ViewSettings::discover_ui_mode`]
/// so users can freely switch between the 3D in-world gallery and the 2D
/// overlay at any time (while UI gallery runs always stay in 2D).
fn sync_discover_ui_mode(
    view_settings: Option<Res<ViewSettings>>,
    gallery: Option<Res<crate::ui_gallery::UiGalleryRun>>,
    mut in_world: ResMut<DiscoverInWorld>,
    mut tile_menu: Option<ResMut<ContextMenu<DiscoverTileCommand>>>,
    mut combo: Option<ResMut<MenuCombobox>>,
) {
    if gallery.is_some() {
        if in_world.enabled {
            in_world.enabled = false;
        }
        return;
    }
    let Some(view_settings) = view_settings else {
        return;
    };
    let wanted = view_settings.discover_ui_mode.is_in_world();
    if in_world.enabled != wanted {
        in_world.enabled = wanted;
        if let Some(menu) = tile_menu.as_deref_mut() {
            menu.close();
        }
        if let Some(combo) = combo.as_deref_mut() {
            combo.close();
        }
    }
}

/// Marks `root` and every descendant's [`Children`] component changed so Bevy's
/// UI layout re-synchronizes Taffy child lists after moving a subtree out of a
/// non-`Node` `ClosedMenu` container (which layout traversals skip while closed).
fn mark_subtree_children_changed(root: Entity, children: &mut Query<&mut Children>) {
    let mut targets = vec![root];
    targets.extend(children.iter_descendants(root));
    let mut parents = children.iter_many_mut(targets);
    while let Some(mut list) = parents.fetch_next() {
        list.set_changed();
    }
}

fn ensure_parent(
    commands: &mut Commands,
    entity: Entity,
    current: Option<&ChildOf>,
    wanted: Entity,
    children: &mut Query<&mut Children>,
) {
    if current.map(ChildOf::parent) != Some(wanted) {
        commands.entity(entity).insert(ChildOf(wanted));
        mark_subtree_children_changed(entity, children);
    }
}

#[derive(SystemParam)]
struct DiscoverSurfaceSyncTargets<'w, 's> {
    assets: Option<ResMut<'w, DiscoverWorldAssets>>,
    images: Option<ResMut<'w, Assets<Image>>>,
    surface_materials: Option<ResMut<'w, Assets<DiscoverSurfaceMaterial>>>,
    surface_perspective: Option<ResMut<'w, DiscoverSurfacePerspective>>,
    render_resolution: Option<Res<'w, RenderResolutionSettings>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
}

/// Moves the Discover UI between the window-root pause overlay and the
/// offscreen UI tree, keeps the perspective-projected offscreen render target
/// matched to the main 3D scene pass size, and activates the camera only while
/// Discover is open in the world.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn sync_discover_ui_surface(
    mut commands: Commands,
    pause: Res<PauseMenuState>,
    mut in_world: ResMut<DiscoverInWorld>,
    mut targets: DiscoverSurfaceSyncTargets,
    mut cameras: Query<(&mut Camera, Option<&mut RenderTarget>), With<DiscoverUiCamera>>,
    roots: Query<(Entity, &UiTargetCamera, Option<&ChildOf>)>,
    panels: Query<(Entity, &ViewerUiPanel, Option<&ChildOf>)>,
    tip_roots: Query<(Entity, Option<&ChildOf>), With<HoverTipRoot>>,
    combo_scrims: Query<(Entity, Option<&ChildOf>), With<ComboScrim>>,
    combo_tips: Query<(Entity, Option<&ChildOf>), With<ComboTip>>,
    context_menus: Query<(Entity, &ContextMenuRootMarker, Option<&ChildOf>)>,
    return_tips: Query<(), With<DiscoverReturnTipRoot>>,
    mut children: Query<&mut Children>,
) {
    let active = in_world.enabled && pause.discovering();
    if !active {
        if (in_world.scale_factor - 1.0).abs() > 1e-4 {
            in_world.scale_factor = 1.0;
        }
        if let Some(perspective) = targets.surface_perspective.as_deref_mut() {
            if perspective.active {
                perspective.active = false;
            }
        }
    }
    let root = in_world.root;
    let main_root = roots
        .iter()
        .find(|(entity, _, child)| child.is_none() && Some(*entity) != root)
        .map(|(entity, _, _)| entity);
    if return_tips.is_empty() {
        if let Some(window_root) = main_root {
            commands.entity(window_root).with_children(|parent| {
                spawn_hover_tip_with(
                    parent,
                    (
                        DiscoverReturnTipRoot,
                        Name::new("discover card return tooltip"),
                    ),
                    DiscoverReturnTipText,
                );
            });
        }
    }
    let pause_overlay = panels
        .iter()
        .find(|(_, panel, _)| matches!(panel, ViewerUiPanel::PauseOverlay))
        .map(|(entity, _, _)| entity);

    if let Some((entity, _, child)) = panels
        .iter()
        .find(|(_, panel, _)| matches!(panel, ViewerUiPanel::Discover))
    {
        if active {
            if let Some(wanted) = root {
                if child.map(ChildOf::parent) != Some(wanted) {
                    // Its surface ends where the panel does: of a shadow only
                    // what falls into the cut corners would show.
                    commands.entity(entity).insert(BoxShadow(Vec::new()));
                }
                ensure_parent(&mut commands, entity, child, wanted, &mut children);
            }
        } else if child.map(ChildOf::parent) == root {
            // Only return Discover from the offscreen root; while closed under
            // `PauseOverlay` or its `ClosedMenu` holder, leave `sync_menu_layout`
            // in control so we never ping-pong across frames.
            if let Some(wanted) = pause_overlay {
                commands.entity(entity).insert(chassis_drop_shadow());
                ensure_parent(&mut commands, entity, child, wanted, &mut children);
            }
        }
    }

    let floating_target = if active { root } else { main_root };
    if let Some(target) = floating_target {
        for (entity, child) in &tip_roots {
            ensure_parent(&mut commands, entity, child, target, &mut children);
        }
        for (entity, child) in &combo_scrims {
            ensure_parent(&mut commands, entity, child, target, &mut children);
        }
        for (entity, child) in &combo_tips {
            ensure_parent(&mut commands, entity, child, target, &mut children);
        }
        for (entity, marker, child) in &context_menus {
            if marker.in_discover_world {
                ensure_parent(&mut commands, entity, child, target, &mut children);
            }
        }
        if let Some((entity, _, child)) = panels
            .iter()
            .find(|(_, panel, _)| matches!(panel, ViewerUiPanel::MenuCombobox))
        {
            ensure_parent(&mut commands, entity, child, target, &mut children);
        }
    }

    if let Ok((mut camera, mut cam_target)) = cameras.single_mut() {
        if camera.is_active != active {
            camera.is_active = active;
        }
        if active {
            let desired_rt =
                desired_discover_rt_size(&targets.windows, targets.render_resolution.as_deref());
            if let (Some(assets), Some(images), Some(surface_materials)) = (
                targets.assets.as_deref_mut(),
                targets.images.as_deref_mut(),
                targets.surface_materials.as_deref_mut(),
            ) {
                if assets.rt_size != desired_rt && assets.rt_image.is_some() {
                    // Replace the RenderTarget Image cleanly rather than resizing
                    // in place (matching `SceneRenderTarget` to avoid Bevy #16159).
                    let old_rt = assets.rt_image.take();
                    let new_rt = images.add(create_discover_rt_image(desired_rt));
                    if let Some(ref mut target) = cam_target {
                        **target = RenderTarget::Image(ImageRenderTarget {
                            handle: new_rt.clone(),
                            scale_factor: 1.0,
                        });
                    }
                    for mat_handle in [&assets.ui_material, &assets.ui_edge_material] {
                        if let Some(mat) = mat_handle
                            .as_ref()
                            .and_then(|it| surface_materials.get_mut(it))
                        {
                            mat.surface_tex = new_rt.clone();
                        }
                    }
                    if let Some(old) = old_rt {
                        images.remove(old.id());
                    }
                    assets.rt_image = Some(new_rt.clone());
                    assets.rt_size = desired_rt;
                    in_world.image = Some(new_rt);
                }
            }
        }
        let rt_size = targets
            .assets
            .as_deref()
            .map(|a| a.rt_size)
            .filter(|s| s.x > 0 && s.y > 0)
            .unwrap_or_else(|| in_world.size.max(UVec2::ONE));
        if camera.computed.target_info.as_ref().is_none_or(|info| {
            info.physical_size != rt_size || (info.scale_factor - 1.0).abs() > 1e-4
        }) {
            camera.computed.target_info = Some(RenderTargetInfo {
                physical_size: rt_size,
                scale_factor: 1.0,
            });
        }
        if camera
            .viewport
            .as_ref()
            .is_none_or(|viewport| viewport.physical_size != rt_size)
        {
            camera.viewport = Some(Viewport {
                physical_size: rt_size,
                ..default()
            });
        }
    }
}

fn clip_polygon_4d(poly: &[(Vec4, Vec2)], signed_dist: impl Fn(Vec4) -> f32) -> Vec<(Vec4, Vec2)> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut prev = poly[poly.len() - 1];
    let mut prev_d = signed_dist(prev.0);
    for &curr in poly {
        let curr_d = signed_dist(curr.0);
        let prev_in = prev_d >= 0.0;
        let curr_in = curr_d >= 0.0;
        if prev_in != curr_in {
            let denom = prev_d - curr_d;
            let t = if denom.abs() > 1e-12 {
                (prev_d / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            out.push((prev.0.lerp(curr.0, t), prev.1.lerp(curr.1, t)));
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_d = curr_d;
    }
    out
}

/// Computes the power-of-two virtual glyph/SDF layout scale (`1, 2, 4, 8`) from
/// the maximum screen-space pixel density across the visible frustum-clipped
/// portion of `DiscoverGallerySurface`.
///
/// Because `DiscoverUiCamera` projects directly in 3D perspective into a
/// screen-resolution buffer, there is no flat-sheet `s_fit` constraint: even at
/// a steep grazing angle where the far edge of the panel remains in view, the
/// near edge's true pixel density drives crisp glyphs and SDF borders.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_discover_glyph_scale(
    logical_size: UVec2,
    current_scale: f32,
    surface_world: &GlobalTransform,
    cam_world: &GlobalTransform,
    clip_from_view: Mat4,
    viewport_physical_size: Vec2,
) -> f32 {
    if logical_size.x == 0
        || logical_size.y == 0
        || viewport_physical_size.x < 1.0
        || viewport_physical_size.y < 1.0
    {
        return 1.0;
    }

    let clip_from_world = clip_from_view * cam_world.to_matrix().inverse();
    let surface_mat = surface_world.to_matrix();
    let quad_clip = |local: Vec3| clip_from_world * (surface_mat * local.extend(1.0));
    let mut poly = vec![
        (quad_clip(Vec3::new(-0.5, 0.5, 0.0)), Vec2::new(0.0, 0.0)),
        (quad_clip(Vec3::new(0.5, 0.5, 0.0)), Vec2::new(1.0, 0.0)),
        (quad_clip(Vec3::new(0.5, -0.5, 0.0)), Vec2::new(1.0, 1.0)),
        (quad_clip(Vec3::new(-0.5, -0.5, 0.0)), Vec2::new(0.0, 1.0)),
    ];
    // Clip in 4D homogeneous space against all 6 wgpu frustum planes
    // (0 <= z <= w works identically for infinite reverse-Z and forward-Z).
    poly = clip_polygon_4d(&poly, |c| c.w - c.z);
    poly = clip_polygon_4d(&poly, |c| c.z);
    poly = clip_polygon_4d(&poly, |c| c.w - 1e-4);
    poly = clip_polygon_4d(&poly, |c| c.x + c.w);
    poly = clip_polygon_4d(&poly, |c| c.w - c.x);
    poly = clip_polygon_4d(&poly, |c| c.y + c.w);
    poly = clip_polygon_4d(&poly, |c| c.w - c.y);
    if poly.len() < 3 {
        return 1.0;
    }

    let logical_w = logical_size.x as f32;
    let logical_h = logical_size.y as f32;
    let d_clip_du = clip_from_world * (surface_mat * Vec4::new(1.0, 0.0, 0.0, 0.0));
    let d_clip_dv = clip_from_world * (surface_mat * Vec4::new(0.0, -1.0, 0.0, 0.0));
    let half_vp = viewport_physical_size * 0.5;

    let mut max_px_per_logical = 0.0f32;
    for &(clip, _) in &poly {
        if !clip.w.is_finite() || clip.w <= 1e-4 {
            continue;
        }
        let inv_w2 = 1.0 / (clip.w * clip.w);
        let d_ndc_du = (d_clip_du.xy() * clip.w - clip.xy() * d_clip_du.w) * inv_w2;
        let d_ndc_dv = (d_clip_dv.xy() * clip.w - clip.xy() * d_clip_dv.w) * inv_w2;
        let px_per_u = (d_ndc_du * half_vp).length();
        let px_per_v = (d_ndc_dv * half_vp).length();
        let density = (px_per_u / logical_w).max(px_per_v / logical_h);
        if density.is_finite() {
            max_px_per_logical = max_px_per_logical.max(density);
        }
    }
    if max_px_per_logical <= 1e-5 {
        return 1.0;
    }

    const OCTAVES: [f32; 4] = [1.0, 2.0, 4.0, DISCOVER_MAX_GLYPH_SCALE];
    let ideal = OCTAVES
        .iter()
        .copied()
        .find(|&octave| octave >= max_px_per_logical - 1e-4)
        .unwrap_or(DISCOVER_MAX_GLYPH_SCALE);

    let current_is_octave = OCTAVES
        .iter()
        .any(|&octave| (octave - current_scale).abs() < 1e-3);
    if !current_is_octave {
        return ideal;
    }
    if ideal > current_scale {
        if max_px_per_logical >= current_scale * 1.15 {
            ideal
        } else {
            current_scale
        }
    } else if ideal < current_scale {
        let prev_octave = (current_scale * 0.5).max(1.0);
        if max_px_per_logical <= prev_octave + 1e-4 {
            ideal
        } else {
            current_scale
        }
    } else {
        current_scale
    }
}

/// Runs in `PostUpdate` (`UiSystems::Prepare`, immediately before
/// `propagate_ui_target_cameras` and paired with
/// `restore_discover_camera_target_info` immediately after) so Bevy's own UI
/// target-camera propagation delivers the near-edge power-of-two glyph scale
/// and logical layout to `DiscoverUiRoot`, while `DiscoverSurfacePerspective`
/// carries this frame's exact `surface_world` and `virtual_size` to the render
/// world for true 3D perspective projection.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_discover_perspective_surface(
    pause: Res<PauseMenuState>,
    mut in_world: ResMut<DiscoverInWorld>,
    ui_scale: Option<Res<UiScale>>,
    assets: Option<Res<DiscoverWorldAssets>>,
    mut surface_perspective: ResMut<DiscoverSurfacePerspective>,
    windows: Query<&Window, With<PrimaryWindow>>,
    fly_cameras: Query<
        (&Camera, &Transform, Option<&Projection>),
        (With<FlyCamera>, Without<DiscoverUiCamera>),
    >,
    mut ui_cameras: Query<&mut Camera, With<DiscoverUiCamera>>,
    gallery: Query<&Transform, (With<DiscoverGalleryBillboard>, Without<FlyCamera>)>,
    surfaces: Query<
        &Transform,
        (
            With<DiscoverGallerySurface>,
            Without<DiscoverGalleryBillboard>,
            Without<FlyCamera>,
        ),
    >,
) {
    let active = in_world.enabled && pause.discovering();
    if !active {
        if surface_perspective.active {
            surface_perspective.active = false;
        }
        return;
    }

    let (glyph_scale, surface_world) =
        if let (Ok((camera, cam_tf, projection)), Ok(gallery_tf), Ok(surface_tf)) =
            (fly_cameras.single(), gallery.single(), surfaces.single())
        {
            let mut clip_from_view = camera.clip_from_view();
            if clip_from_view == Mat4::IDENTITY {
                if let Some(proj) = projection {
                    clip_from_view = proj.get_clip_from_view();
                }
            }
            let rt_vp = assets
                .as_deref()
                .map(|a| a.rt_size)
                .filter(|s| s.x > 0 && s.y > 0)
                .map(|s| s.as_vec2());
            let viewport_px = rt_vp.unwrap_or_else(|| {
                let cam_vp = camera
                    .physical_viewport_size()
                    .map(|size| size.as_vec2())
                    .unwrap_or(Vec2::ZERO);
                let win_vp = windows
                    .single()
                    .ok()
                    .map(|w| Vec2::new(w.physical_width() as f32, w.physical_height() as f32))
                    .unwrap_or(Vec2::ZERO);
                cam_vp.max(win_vp)
            });
            let surface_world = GlobalTransform::from(*gallery_tf * *surface_tf);
            let cam_world = GlobalTransform::from(*cam_tf);
            let scale = compute_discover_glyph_scale(
                in_world.size,
                in_world.effective_scale_factor(),
                &surface_world,
                &cam_world,
                clip_from_view,
                viewport_px,
            );
            (scale, Some(surface_world.to_matrix()))
        } else {
            (1.0, None)
        };

    if (in_world.scale_factor - glyph_scale).abs() > 1e-4 {
        in_world.scale_factor = glyph_scale;
    }
    let virtual_physical_size = (in_world.size.as_vec2() * glyph_scale)
        .round()
        .as_uvec2()
        .max(UVec2::ONE);

    // Temporarily expose the virtual glyph scale & layout size on
    // `DiscoverUiCamera` for `propagate_ui_target_cameras`, which runs
    // immediately next; `restore_discover_camera_target_info` restores the
    // screen-sized render target viewport before extraction and GPU passes.
    let global_ui_scale = ui_scale.as_deref().map_or(1.0, |s| s.0).max(1e-3);
    if let Ok(mut ui_cam) = ui_cameras.single_mut() {
        ui_cam.computed.target_info = Some(RenderTargetInfo {
            physical_size: virtual_physical_size,
            scale_factor: glyph_scale / global_ui_scale,
        });
        ui_cam.viewport = None;
    }

    let next_perspective = match surface_world {
        Some(surface_world) => DiscoverSurfacePerspective {
            surface_world,
            virtual_size: virtual_physical_size.as_vec2(),
            active: true,
        },
        None => DiscoverSurfacePerspective::default(),
    };
    if *surface_perspective != next_perspective {
        *surface_perspective = next_perspective;
    }
}

/// Measures text again whose UI scale reached it only after layout had already
/// used it. That happens in the frame after its panel moves to another root,
/// and Bevy, which compares the two, then sees nothing left to do: labels that
/// nothing else rewrites would keep the size of the scale they came from.
fn remeasure_rescaled_text(
    mut texts: Query<
        (&mut Text, &ComputedNode, &ComputedUiRenderTargetInfo),
        Changed<ComputedUiRenderTargetInfo>,
    >,
) {
    for (mut text, node, target) in &mut texts {
        if (target.scale_factor() * node.inverse_scale_factor() - 1.0).abs() < 1e-4 {
            text.set_changed();
        }
    }
}

/// Restores `DiscoverUiCamera`'s physical `RenderTargetInfo` and `Viewport`
/// strictly back to the allocated `rt_size` immediately after
/// `propagate_ui_target_cameras` has captured the virtual layout scale.
fn restore_discover_camera_target_info(
    in_world: Res<DiscoverInWorld>,
    assets: Res<DiscoverWorldAssets>,
    mut ui_cameras: Query<&mut Camera, With<DiscoverUiCamera>>,
) {
    let rt_size = if assets.rt_size.x > 0 && assets.rt_size.y > 0 {
        assets.rt_size
    } else {
        in_world.size.max(UVec2::ONE)
    };
    if let Ok(mut ui_cam) = ui_cameras.single_mut() {
        let needs_target_info = ui_cam.computed.target_info.as_ref().is_none_or(|info| {
            info.physical_size != rt_size || (info.scale_factor - 1.0).abs() > 1e-4
        });
        let needs_viewport = ui_cam
            .viewport
            .as_ref()
            .is_none_or(|viewport| viewport.physical_size != rt_size);
        if needs_target_info {
            ui_cam.computed.target_info = Some(RenderTargetInfo {
                physical_size: rt_size,
                scale_factor: 1.0,
            });
        }
        if needs_viewport {
            ui_cam.viewport = Some(Viewport {
                physical_size: rt_size,
                ..default()
            });
        }
    }
}

/// Distance in front of the camera at which `geometry` fills
/// `GALLERY_VIEW_SHARE` of the viewport height or width (whichever binds
/// first), matching live windows' close readable framing.
fn gallery_spawn_distance(
    geometry: &FramedSurfaceGeometry,
    perspective: Option<&PerspectiveProjection>,
) -> f32 {
    let Some(perspective) = perspective else {
        return GALLERY_FALLBACK_DISTANCE;
    };
    let tan_half_fov = (perspective.fov * 0.5).tan();
    if !tan_half_fov.is_finite() || tan_half_fov <= 1e-4 {
        return GALLERY_FALLBACK_DISTANCE;
    }
    let aspect = if perspective.aspect_ratio.is_finite() && perspective.aspect_ratio > 1e-4 {
        perspective.aspect_ratio
    } else {
        16.0 / 9.0
    };
    let fits_height = geometry.footprint.y / (2.0 * tan_half_fov * GALLERY_VIEW_SHARE);
    let fits_width = geometry.footprint.x / (2.0 * tan_half_fov * aspect * GALLERY_VIEW_SHARE);
    fits_height.max(fits_width).max(perspective.near * 4.0)
}

/// Least depth anything is placed at: just past the near plane, by more than
/// positions are rounded where the camera is.
fn nearest_place(camera: &Transform, near: f32) -> f32 {
    near * (1.0 + 1e-4) + camera.translation.abs().max_element() * f32::EPSILON * 4.0
}

/// Clearance to keep from an obstacle at `depth`.
fn obstacle_clearance(world_size: f32, depth: f32) -> f32 {
    (world_size * OBSTACLE_CLEARANCE_FRACTION).max(depth * OBSTACLE_CLEARANCE_DEPTH_SHARE)
}

/// Depth in front of the camera at which a panel with half extents `half`,
/// facing it squarely, stands clear of every obstacle it would overlap at
/// `distance`. Something right in front of the camera leaves room for no more
/// than half the way to it from the nearest place there is, which is where the
/// panel goes when something reaches even nearer.
fn clear_panel_depth(
    camera: &Transform,
    near: f32,
    distance: f32,
    half: Vec2,
    obstacles: &[[Vec3; 4]],
    world_size: f32,
) -> f32 {
    let center = camera.translation + camera.forward() * distance;
    let corners = billboard_view_corners(center, camera.rotation, half * GALLERY_OBSTACLE_MARGIN);
    obstacles
        .iter()
        .filter_map(|&quad| nearest_quad_depth_in_card_frustum(camera, near, center, corners, quad))
        .min_by(f32::total_cmp)
        .map_or(distance, |nearest| {
            let floor = nearest_place(camera, near);
            let clearance = obstacle_clearance(world_size, nearest).min((nearest - floor) * 0.5);
            distance.min(nearest - clearance).max(floor)
        })
}

/// Places the gallery squarely in front of the camera at a close readable
/// viewing distance, facing the camera directly independent of catalog
/// billboard facing settings. Where obstacles stand nearer than that, it comes
/// in front of them and shrinks by as much as it comes nearer, so it always
/// fills the same share of the view and stays as readable.
fn gallery_pose(
    camera: Option<(&Transform, Option<&PerspectiveProjection>)>,
    geometry: &FramedSurfaceGeometry,
    obstacles: &[[Vec3; 4]],
    world_size: f32,
) -> Transform {
    let perspective = camera.and_then(|(_, perspective)| perspective);
    let distance = gallery_spawn_distance(geometry, perspective);
    let middle = match camera {
        Some((camera, perspective)) => {
            let depth = clear_panel_depth(
                camera,
                near_plane(perspective),
                distance,
                geometry.footprint * 0.5,
                obstacles,
                world_size,
            );
            Transform {
                translation: camera.translation + camera.forward() * depth,
                rotation: camera.rotation,
                scale: Vec3::splat(depth / distance),
            }
        }
        None => Transform {
            translation: Vec3::new(0.0, 0.0, -distance),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        },
    };
    geometry.pose_with_middle_at(middle)
}

fn near_plane(perspective: Option<&PerspectiveProjection>) -> f32 {
    perspective.map_or_else(
        || PerspectiveProjection::default().near,
        |perspective| perspective.near,
    )
}

/// Keeps the gallery in the world while Discover is open, and places it in
/// front of the camera each time Discover is asked for. In between it stays
/// where the user leaves it.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_gallery_billboard(
    mut commands: Commands,
    pause: Res<PauseMenuState>,
    in_world: Res<DiscoverInWorld>,
    scene: Option<Res<ExplorerScene>>,
    assets: Res<DiscoverWorldAssets>,
    cameras: Query<
        (&Transform, Option<&Projection>),
        (With<FlyCamera>, Without<DiscoverGalleryBillboard>),
    >,
    cards: Query<(&DiscoverWorldCard, &Transform), Without<DiscoverGalleryBillboard>>,
    scene_obstacles: SceneObstacles,
    mut gallery: Query<(Entity, &mut Transform), With<DiscoverGalleryBillboard>>,
    mut answered: Local<u32>,
) {
    let active = in_world.enabled && pause.discovering();
    if !active {
        for (entity, _) in &gallery {
            commands.entity(entity).despawn();
        }
        return;
    }
    if !gallery.is_empty() && *answered == pause.discover_requests {
        return;
    }
    let (Some(quad), Some(ui_mat), Some(bar_mat)) = (
        assets.quad.as_ref(),
        assets.ui_material.as_ref(),
        assets.bar_material.as_ref(),
    ) else {
        return;
    };
    let camera = cameras.single().ok().map(|(transform, projection)| {
        let perspective = projection.and_then(|proj| match proj {
            Projection::Perspective(perspective) => Some(perspective),
            _ => None,
        });
        (transform, perspective)
    });
    let world_size = scene
        .as_deref()
        .map_or(BILLBOARD_WORLD_SIZE, |scene| scene.billboard_world_size);
    let geometry = gallery_geometry(in_world.size, world_size);
    let mut obstacles = Vec::new();
    if let Some((camera, perspective)) = camera {
        let near = near_plane(perspective);
        obstacles = scene_obstacles
            .collect(camera)
            .into_iter()
            .chain(
                cards
                    .iter()
                    .map(|(card, transform)| card_obstacle(card, transform, camera.translation)),
            )
            .map(|obstacle| obstacle.with_room_to_turn(camera, near))
            .collect();
    }
    let pose = gallery_pose(camera, &geometry, &obstacles, world_size);
    *answered = pause.discover_requests;
    if let Ok((_, mut transform)) = gallery.single_mut() {
        *transform = pose;
        return;
    }
    let root = commands
        .spawn((
            pose,
            DiscoverBillboard,
            Visibility::Inherited,
            geometry.placeable(),
            DiscoverGalleryBillboard,
            Name::new("discover gallery billboard"),
        ))
        .id();
    let surface_quad = assets.surface_quad.as_ref().unwrap_or(quad);
    commands.spawn((
        Mesh3d(surface_quad.clone()),
        MeshMaterial3d(ui_mat.clone()),
        geometry.content_pose(),
        DiscoverGallerySurface,
        ChildOf(root),
        Name::new("discover gallery UI surface"),
    ));
    if let Some(edge) = &assets.ui_edge_material {
        commands.spawn((
            Mesh3d(surface_quad.clone()),
            MeshMaterial3d(edge.clone()),
            geometry.content_pose(),
            ChildOf(root),
            Name::new("discover gallery UI edge"),
        ));
    }
    commands.spawn((
        Mesh3d(quad.clone()),
        MeshMaterial3d(bar_mat.clone()),
        geometry.bar_pose(),
        DiscoverGalleryBar,
        ChildOf(root),
        Name::new("discover gallery drag bar"),
    ));
    if let Some(solid) = &assets.bar_solid_material {
        commands.spawn((
            Mesh3d(quad.clone()),
            MeshMaterial3d(solid.clone()),
            geometry.bar_pose(),
            ChildOf(root),
            Name::new("discover gallery drag bar, solid part"),
        ));
    }
}

/// Looks of the panel's solid and edge quads.
fn surface_looks(theme: &HudTheme) -> [DiscoverSurfaceLook; 2] {
    let fill = &theme.surface.chassis;
    let alpha = fill.top.0[3].min(fill.bottom.0[3]) * theme.surface.chassis_alpha;
    let backing = ui_color(theme.void.background.bottom)
        .to_linear()
        .with_alpha(alpha);
    [0.0, 1.0].map(|edge| DiscoverSurfaceLook { backing, edge })
}

/// Follows a change of the theme with the gallery's drag bar and with what
/// shows through its panel.
fn restyle_gallery(
    theme: Res<HudTheme>,
    assets: Res<DiscoverWorldAssets>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut surface_materials: ResMut<Assets<DiscoverSurfaceMaterial>>,
) {
    if !theme.is_changed() {
        return;
    }
    let surfaces = [&assets.ui_material, &assets.ui_edge_material];
    for (material, look) in surfaces.into_iter().zip(surface_looks(&theme)) {
        if let Some(material) = material
            .as_ref()
            .and_then(|it| surface_materials.get_mut(it))
        {
            material.look = look;
        }
    }
    let [bar, bar_hovered] = [false, true].map(|hovered| images.add(bar_texture(&theme, hovered)));
    for (material, texture) in [
        (&assets.bar_solid_material, &bar),
        (&assets.bar_material, &bar),
        (&assets.bar_hovered_material, &bar_hovered),
    ] {
        if let Some(material) = material.as_ref().and_then(|it| materials.get_mut(it)) {
            material.base_color_texture = Some(texture.clone());
        }
    }
}

/// Lights the gallery's drag bar and card return arrows on hover, shows the
/// floating `"Return to Discover"` tooltip + pointer cursor on hover, and keeps
/// chrome materials synced with theme changes.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn style_discover_chrome(
    time: Option<Res<Time<Real>>>,
    theme: Option<Res<HudTheme>>,
    pause: Res<PauseMenuState>,
    assets: Res<DiscoverWorldAssets>,
    bar_hover: Res<DiscoverGalleryBarHover>,
    return_hover: Res<DiscoverCardReturnHover>,
    mut ui_cursor: Option<ResMut<UiCursor>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut bars: Query<
        &mut MeshMaterial3d<StandardMaterial>,
        (
            With<DiscoverGalleryBar>,
            Without<DiscoverCardReturnBadge>,
            Without<DiscoverCardReturnRing>,
        ),
    >,
    mut badges: Query<
        (
            &DiscoverCardReturnBadge,
            &mut MeshMaterial3d<StandardMaterial>,
            &mut Transform,
        ),
        (Without<DiscoverGalleryBar>, Without<DiscoverCardReturnRing>),
    >,
    mut rings: Query<
        (
            &DiscoverCardReturnRing,
            &mut MeshMaterial3d<StandardMaterial>,
        ),
        (
            Without<DiscoverGalleryBar>,
            Without<DiscoverCardReturnBadge>,
        ),
    >,
    mut tip_roots: Query<
        (&mut Node, &mut Visibility, &ComputedNode),
        (With<DiscoverReturnTipRoot>, Without<DiscoverReturnTipText>),
    >,
    mut tip_texts: Query<&mut Text, (With<DiscoverReturnTipText>, Without<DiscoverReturnTipRoot>)>,
    tip_layouts: Query<
        &bevy::text::TextLayoutInfo,
        (With<DiscoverReturnTipText>, Without<DiscoverReturnTipRoot>),
    >,
    mut tip_dwell: Local<HoverTipDwell>,
) {
    if let Some(theme) = theme.filter(|theme| theme.is_changed()) {
        if let Some(badge_handle) = &assets.return_badge_material {
            if let Some(mat) = materials.get_mut(badge_handle) {
                mat.base_color = return_badge_idle_color(&theme);
            }
        }
        if let Some(hovered_badge_handle) = &assets.return_badge_hovered_material {
            if let Some(mat) = materials.get_mut(hovered_badge_handle) {
                mat.base_color = return_badge_hover_color(&theme);
            }
        }
        if let Some(ring_handle) = &assets.return_ring_material {
            if let Some(mat) = materials.get_mut(ring_handle) {
                mat.base_color = return_ring_idle_color(&theme);
            }
        }
        if let Some(hovered_ring_handle) = &assets.return_ring_hovered_material {
            if let Some(mat) = materials.get_mut(hovered_ring_handle) {
                mat.base_color = return_ring_hover_color(&theme);
            }
        }
        if let Some(arrow_handle) = &assets.return_arrow_material {
            if let Some(mat) = materials.get_mut(arrow_handle) {
                mat.base_color = ui_color(theme.ink.primary.with_alpha(1.0));
            }
        }
    }
    if let Some(wanted) = if bar_hover.hovered {
        assets.bar_hovered_material.as_ref()
    } else {
        assets.bar_material.as_ref()
    } {
        for mut material in &mut bars {
            if material.0 != *wanted {
                material.0 = wanted.clone();
            }
        }
    }
    for (badge, mut material, mut transform) in &mut badges {
        let hovered = return_hover.hovered == Some(badge.card);
        let desired_scale = Vec3::splat(if hovered {
            badge.base_size * CARD_RETURN_BUTTON_HOVER_SCALE
        } else {
            badge.base_size
        });
        if !transform.scale.abs_diff_eq(desired_scale, 1e-4) {
            transform.scale = desired_scale;
        }
        let Some(wanted) = (if hovered {
            assets.return_badge_hovered_material.as_ref()
        } else {
            assets.return_badge_material.as_ref()
        }) else {
            continue;
        };
        if material.0 != *wanted {
            material.0 = wanted.clone();
        }
    }
    for (ring, mut material) in &mut rings {
        let hovered = return_hover.hovered == Some(ring.card);
        let Some(wanted) = (if hovered {
            assets.return_ring_hovered_material.as_ref()
        } else {
            assets.return_ring_material.as_ref()
        }) else {
            continue;
        };
        if material.0 != *wanted {
            material.0 = wanted.clone();
        }
    }
    if return_hover.hovered.is_some() {
        if let Some(cursor) = ui_cursor.as_deref_mut() {
            cursor.request(SystemCursorIcon::Pointer);
        }
    } else if bar_hover.hovered {
        if let Some(cursor) = ui_cursor.as_deref_mut() {
            cursor.request(SystemCursorIcon::Grab);
        }
    }
    let label = if pause.discovering() {
        "Return to Discover"
    } else {
        "Dismiss"
    };
    let active_tip = return_hover
        .hovered
        .zip(return_hover.anchor)
        .map(|(entity, anchor)| HoverTipTarget {
            entity,
            text: label.to_owned(),
            keyboard: false,
            anchor,
        });
    let bounds = windows
        .single()
        .ok()
        .map(|window| combo_bounds(window.resolution.size()));
    let dt = time.as_deref().map_or(0.0, |time| time.delta_secs());
    present_hover_tip(
        active_tip,
        bounds,
        dt,
        &mut tip_dwell,
        tip_roots.iter_mut(),
        tip_texts.iter_mut(),
        tip_layouts.iter(),
    );
}

fn request_world_card_media(panel: &mut Panel, bank: &PreviewTextureBank, digest: &str) {
    let is_video = panel
        .review
        .items
        .iter()
        .any(|item| item.digest == digest && spatial_api::review_item_is_video(item));
    if is_video {
        let wanted = spatial_api::MAX_THUMBNAIL_SIDE;
        if !bank.has_at_least(digest, wanted) {
            panel.push_action(spatial_viewer_ui::DiscoveryUiAction::RequestThumbnails {
                requests: vec![(digest.to_owned(), wanted)],
            });
        }
        return;
    }
    // Static images in the Review scroll area + buffer already load full
    // originals directly, so popping one out shares the exact loaded texture
    // without issuing any new fetch; if not loaded yet (e.g. unscrolled item or
    // popped mid-load), request only the original directly unless it already
    // hit a terminal failure (`sync_card_textures` handles fallback).
    let terminal_failure = matches!(
        bank.original_status.get(digest),
        Some(
            spatial_viewer_ui::OriginalLoadStatus::TooLarge(_)
                | spatial_viewer_ui::OriginalLoadStatus::Unavailable(_)
                | spatial_viewer_ui::OriginalLoadStatus::Failed(_)
        )
    );
    if !bank.originals.contains_key(digest) && !terminal_failure {
        panel.push_action(spatial_viewer_ui::DiscoveryUiAction::RequestOriginal {
            digest: digest.to_owned(),
        });
    }
}

/// Pose of a tile slot on the gallery surface, in world space.
fn slot_pose(gallery: &Transform, size: UVec2, tile_rect: Rect, world_size: f32) -> Transform {
    let geometry = gallery_geometry(size, world_size);
    let logical = size.as_vec2();
    let u = (tile_rect.center().x / logical.x.max(1.0)).clamp(0.0, 1.0);
    let v = (tile_rect.center().y / logical.y.max(1.0)).clamp(0.0, 1.0);
    let local = Vec3::new(
        (u - 0.5) * geometry.content.x,
        geometry.bar_drop + (0.5 - v) * geometry.content.y,
        0.0,
    );
    let translation = gallery.transform_point(local);
    let scale_x = gallery.scale.x.max(0.01);
    let width_fraction = (tile_rect.width() / logical.x.max(1.0)).clamp(0.01, 1.0);
    let slot_world = width_fraction * geometry.content.x * scale_x;
    let slot_scale = slot_world / world_size.max(0.001);
    Transform {
        translation,
        rotation: gallery.rotation,
        scale: Vec3::splat(slot_scale),
    }
}

fn gallery_content_world_center(gallery: &Transform, size: UVec2, world_size: f32) -> Vec3 {
    let geometry = gallery_geometry(size, world_size);
    gallery.transform_point(geometry.content_center().extend(0.0))
}

fn unit_quad_corners(transform: &GlobalTransform) -> [Vec3; 4] {
    [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
        .map(|(x, y)| transform.transform_point(Vec3::new(x, y, 0.0)))
}

/// Local +Z offset of a card's front-most return-arrow quad in card-local space
/// (accounting for hover scale growth so hovered badges stay unclipped).
fn card_return_arrow_local_z(half_extents: Vec2, world_size: f32) -> f32 {
    let button_size = card_return_button_size(half_extents, world_size);
    world_size * CARD_RETURN_BADGE_Z_SHARE
        + button_size * CARD_RETURN_BUTTON_HOVER_SCALE * CARD_RETURN_ARROW_CHILD_Z
}

fn card_front_quad(
    transform: &Transform,
    half_extents: Vec2,
    world_size: f32,
    camera_pos: Vec3,
) -> [Vec3; 4] {
    let normal = transform.rotation * Vec3::Z;
    let z_sign = if normal.dot(camera_pos - transform.translation) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let arrow_z = card_return_arrow_local_z(half_extents, world_size);
    let badge_offset = normal * (z_sign * arrow_z * transform.scale.z);
    billboard_view_corners(
        transform.translation + badge_offset,
        transform.rotation,
        half_extents * transform.scale.truncate(),
    )
}

/// A popped-out card as others have to keep clear of it. It turns with the
/// camera as catalog pictures do.
fn card_obstacle(card: &DiscoverWorldCard, transform: &Transform, camera_pos: Vec3) -> Obstacle {
    Obstacle {
        quad: card_front_quad(transform, card.half_extents, card.world_size, camera_pos),
        turns: true,
    }
}

/// Minimum forward depth from `camera` at which `quad` overlaps the 4-plane
/// viewing pyramid of the card quad `card_corners` (clipped against the exact
/// camera near plane so GPU-clipped geometry behind `near` is ignored), or
/// `None` when `quad` lies entirely outside the card's screen silhouette.
fn nearest_quad_depth_in_card_frustum(
    camera: &Transform,
    near: f32,
    card_center: Vec3,
    card_corners: [Vec3; 4],
    quad: [Vec3; 4],
) -> Option<f32> {
    clip_to_card_frustum(camera, near, card_center, card_corners, quad)
        .into_iter()
        .map(|vertex| (vertex - camera.translation).dot(*camera.forward()))
        .min_by(f32::total_cmp)
}

/// The part of `quad` seen through the silhouette of the card quad
/// `card_corners`, as a polygon.
fn clip_to_card_frustum(
    camera: &Transform,
    near: f32,
    card_center: Vec3,
    card_corners: [Vec3; 4],
    quad: [Vec3; 4],
) -> Vec<Vec3> {
    let cam = camera.translation;
    let forward = *camera.forward();
    let mut poly = quad.to_vec();
    poly = clip_polygon_plane(&poly, cam + forward * near, forward);
    for i in 0..4 {
        if poly.is_empty() {
            return poly;
        }
        let a = card_corners[i] - cam;
        let b = card_corners[(i + 1) % 4] - cam;
        let mut normal = a.cross(b);
        if normal.length_squared() <= 1e-12 {
            continue;
        }
        normal = normal.normalize();
        if normal.dot(card_center - cam) < 0.0 {
            normal = -normal;
        }
        poly = clip_polygon_plane(&poly, cam, normal);
    }
    poly
}

/// Focused pose in front of where the player is looking, reusing
/// [`focused_billboard_pose`] without changing selection.
///
/// Uses one unified frustum-overlap depth calculation against every visible
/// obstacle quad (Discover gallery surface, gallery drag bar, and existing
/// non-minimizing popped-out cards of any aspect ratio), then derives uniform
/// scale directly from `final_depth / desired_distance`. Every new card lands
/// monotonically in front of overlapping obstacles, strictly in front of the
/// near plane, and at the exact focused viewport framing.
fn popout_card_pose(
    camera: Option<(&Transform, Option<&PerspectiveProjection>)>,
    obstacles: &[[Vec3; 4]],
    half_extents: Vec2,
    facing: BillboardFacingAxis,
    world_size: f32,
) -> Transform {
    let default_camera = Transform::IDENTITY;
    let default_projection = PerspectiveProjection::default();
    let (camera_transform, perspective) = match camera {
        Some((transform, Some(perspective))) => (transform, perspective),
        Some((transform, None)) => (transform, &default_projection),
        None => (&default_camera, &default_projection),
    };
    let mut pose = focused_billboard_pose(
        camera_transform,
        perspective,
        half_extents,
        facing,
        world_size,
    );
    let cam = camera_transform.translation;
    let forward = *camera_transform.forward();
    let base_fit_distance = (pose.translation - cam).dot(forward);
    let desired_distance = (base_fit_distance * POPOUT_HUD_MARGIN).max(perspective.near * 2.0);
    let desired_center = cam + forward * desired_distance;
    let corner_offsets = billboard_view_corners(Vec3::ZERO, pose.rotation, half_extents);
    let arrow_local_z = card_return_arrow_local_z(half_extents, world_size);
    let arrow_forward_span = arrow_local_z * (pose.rotation * Vec3::Z).dot(forward).abs();
    let front_half_span = corner_offsets
        .iter()
        .map(|offset| (-offset.dot(forward)).max(0.0))
        .fold(0.0_f32, f32::max)
        + arrow_forward_span;
    let back_half_span = corner_offsets
        .iter()
        .map(|offset| offset.dot(forward).max(0.0))
        .fold(0.0_f32, f32::max);
    let span = front_half_span + back_half_span;
    let back_factor = 1.0 + back_half_span / desired_distance;
    let d_min = nearest_place(camera_transform, perspective.near);

    // If an angled obstacle sweeps through the near plane near the edge of the
    // full silhouette, shrink the test silhouette so a smaller card can still
    // sit cleanly past the near plane and in front of the obstacle.
    let mut silhouette_scale = 1.0_f32;
    let mut nearest_obstacle = None;
    for attempt in 0..4 {
        let scaled_corners =
            corner_offsets.map(|offset| desired_center + offset * silhouette_scale);
        nearest_obstacle = obstacles
            .iter()
            .filter_map(|&quad| {
                nearest_quad_depth_in_card_frustum(
                    camera_transform,
                    perspective.near,
                    desired_center,
                    scaled_corners,
                    quad,
                )
            })
            .min_by(f32::total_cmp);
        if nearest_obstacle.is_none_or(|depth| depth > d_min) || attempt == 3 {
            break;
        }
        silhouette_scale *= 0.5;
    }

    let mut final_depth = desired_distance;
    let mut final_scale = silhouette_scale;
    if let Some(obstacle_depth) = nearest_obstacle {
        let desired_clearance = obstacle_clearance(world_size, obstacle_depth);
        let desired_back = desired_distance * back_factor;
        if obstacle_depth < desired_back + desired_clearance || silhouette_scale < 1.0 {
            if obstacle_depth > d_min {
                // Single continuous closed-form solver across both full-frustum
                // and thin-slab regimes: `min(frustum_limit, slab_limit)` has
                // zero discontinuity while keeping `z_back < obstacle_depth`,
                // `z_front > d_min > near`, and NDC strictly inside focused bounds.
                let slab = obstacle_depth - d_min;
                let clearance = desired_clearance.min(slab * 0.25);
                let target_back = (obstacle_depth - clearance).min(desired_back);
                let room = (target_back - d_min).max(0.0);
                let frustum_limit = (silhouette_scale * target_back)
                    / (desired_distance + silhouette_scale * back_half_span);
                let slab_limit = if span > 1e-9 {
                    (room * 0.9) / span
                } else {
                    1.0
                };
                final_scale = frustum_limit.min(slab_limit).clamp(1e-6, 1.0);
                final_depth = target_back - final_scale * back_half_span;
            } else {
                // Obstacle crosses the near plane across the center ray itself:
                // keep the card and its return arrow strictly past `perspective.near`.
                final_scale = (silhouette_scale * d_min / desired_distance).clamp(1e-6, 1.0);
                final_depth = d_min + final_scale * front_half_span;
            }
        }
    }

    pose.translation = cam + forward * final_depth;
    pose.scale = Vec3::splat(final_scale);
    pose
}

fn gallery_surface_local_to_ui_cursor(local: Vec2, logical: Vec2) -> Vec2 {
    let u = (local.x + 0.5).clamp(0.0, 1.0);
    let v = (0.5 - local.y).clamp(0.0, 1.0);
    Vec2::new(u * logical.x, v * logical.y)
}

/// World-space diameter of a card's circular return-to-Discover button, sized
/// from the card's effective viewport-fit height so square, portrait, and 16:9
/// landscape pop-outs present a consistent visual diameter.
fn card_return_button_size(half_extents: Vec2, world_size: f32) -> f32 {
    let width = half_extents.x * 2.0;
    let height = half_extents.y * 2.0;
    let effective_height = height.max(width / CARD_RETURN_BUTTON_REFERENCE_ASPECT);
    let short_side = half_extents.min_element() * 2.0;
    let max_size = (short_side * CARD_RETURN_BUTTON_MAX_SHORT_SIDE_SHARE).max(0.01);
    let min_size = (world_size * CARD_RETURN_BUTTON_MIN_WORLD_SHARE).min(max_size);
    (effective_height * CARD_RETURN_BUTTON_HEIGHT_SHARE)
        .clamp(min_size, max_size)
        .max(0.01)
}

/// Local center of the circular return-to-Discover button, anchored inside the
/// top-right corner of the card's actual picture bounds.
fn card_return_button_center(half_extents: Vec2, world_size: f32) -> Vec2 {
    let size = card_return_button_size(half_extents, world_size);
    let radius = size * 0.5;
    let margin = (size * CARD_RETURN_BUTTON_MARGIN_SHARE).min(radius);
    Vec2::new(
        (half_extents.x - margin - radius).max(0.0),
        (half_extents.y - margin - radius).max(0.0),
    )
}

/// Circular local hit test matching the rendered return-to-Discover badge.
fn card_return_button_contains(half_extents: Vec2, world_size: f32, local: Vec2) -> bool {
    let center = card_return_button_center(half_extents, world_size);
    let radius = card_return_button_size(half_extents, world_size) * 0.5;
    local.distance_squared(center) <= radius * radius
}

/// Angle in `card`'s local XY plane (radians, `0` = `+X`) whose perspective
/// projection at `button_center` points directly toward where `target_world`
/// (the Discover tab) visibly appears from `camera`.
fn return_arrow_angle(
    card: &Transform,
    button_center: Vec2,
    target_world: Option<Vec3>,
    camera: Option<&Transform>,
) -> f32 {
    let Some(target) = target_world else {
        return CARD_RETURN_FALLBACK_ANGLE;
    };
    let button_world = card.transform_point(button_center.extend(0.0));
    if let Some(camera) = camera {
        let inv_cam = camera.rotation.inverse();
        let b_cam = inv_cam * (button_world - camera.translation);
        let t_cam = inv_cam * (target - camera.translation);
        let b_depth = -b_cam.z;
        let t_depth = -t_cam.z;
        let screen_dir = if b_depth > 0.05 && t_depth > 0.05 {
            Vec2::new(
                t_cam.x / t_depth - b_cam.x / b_depth,
                t_cam.y / t_depth - b_cam.y / b_depth,
            )
        } else {
            // Gallery is behind the camera plane: point toward its transverse
            // side relative to the camera view so the player knows which way to turn.
            Vec2::new(t_cam.x, t_cam.y)
        };
        if screen_dir.length_squared() > 1e-8 && b_depth > 0.05 {
            // Exact 2x2 perspective Jacobian of `(x_cam / -z_cam, y_cam / -z_cam)`
            // with respect to card-local `(u, v)` at `button_world`, so even
            // steeply pitched axis-locked cards aim accurately on screen.
            let b_proj = Vec2::new(b_cam.x / b_depth, b_cam.y / b_depth);
            let u_cam = inv_cam * (card.rotation * Vec3::X);
            let v_cam = inv_cam * (card.rotation * Vec3::Y);
            let e_x = Vec2::new(u_cam.x + b_proj.x * u_cam.z, u_cam.y + b_proj.y * u_cam.z);
            let e_y = Vec2::new(v_cam.x + b_proj.x * v_cam.z, v_cam.y + b_proj.y * v_cam.z);
            let det = e_x.x * e_y.y - e_x.y * e_y.x;
            if det.abs() > 1e-8 {
                let dx = (screen_dir.x * e_y.y - screen_dir.y * e_y.x) / det;
                let dy = (e_x.x * screen_dir.y - e_x.y * screen_dir.x) / det;
                if dx * dx + dy * dy > 1e-12 {
                    return dy.atan2(dx);
                }
            }
        }
    }
    let local_delta = card.rotation.inverse() * (target - button_world);
    let in_plane = local_delta.truncate();
    if in_plane.length_squared() <= 1e-6 {
        return CARD_RETURN_FALLBACK_ANGLE;
    }
    in_plane.y.atan2(in_plane.x)
}

fn resolve_tile_rect(
    tiles: &Query<(
        &spatial_viewer_ui::discovery_panel::review::ReviewTileSlot,
        &ComputedNode,
        &UiGlobalTransform,
        &InheritedVisibility,
    )>,
    digest: &str,
    fallback: Rect,
) -> Rect {
    tiles
        .iter()
        .find_map(|(tile, node, pose, visible)| {
            let scale = node.inverse_scale_factor();
            (tile.digest == digest && visible.get() && node.size().min_element() > 0.)
                .then(|| Rect::from_center_size(pose.translation * scale, node.size() * scale))
        })
        .unwrap_or(fallback)
}

#[derive(SystemParam)]
#[allow(clippy::type_complexity)]
struct DiscoverPointerScene<'w, 's> {
    scene: Option<Res<'w, ExplorerScene>>,
    selection: Option<Res<'w, SelectionState>>,
    gizmo: Option<Res<'w, TranslateGizmo>>,
    morph: Option<Res<'w, ImageMorph>>,
    base_atlas: Option<Res<'w, BaseBillboardAtlas>>,
    facing: Option<Res<'w, BillboardFacingSettings>>,
    control_panel: Option<Res<'w, ControlPanelState>>,
    view_bounds: Option<Res<'w, ViewBounds>>,
    passthrough: Option<Res<'w, LivePassthrough>>,
    right_drag: Option<Res<'w, RightDragCursorState>>,
    surfaces: Query<
        'w,
        's,
        (&'static GlobalTransform, &'static InheritedVisibility),
        With<DiscoverGallerySurface>,
    >,
    bars: Query<
        'w,
        's,
        (&'static GlobalTransform, &'static InheritedVisibility),
        With<DiscoverGalleryBar>,
    >,
    billboards: Query<
        'w,
        's,
        (
            &'static MediaBillboard,
            &'static GlobalTransform,
            &'static Visibility,
        ),
    >,
    video_strips: VideoStripHitQuery<'w, 's>,
    live_window_parts: Query<
        'w,
        's,
        (&'static GlobalTransform, &'static InheritedVisibility),
        Or<(With<LiveWindowContent>, With<LiveWindowBar>)>,
    >,
    cards: Query<
        'w,
        's,
        (
            Entity,
            &'static DiscoverWorldCard,
            &'static GlobalTransform,
            &'static InheritedVisibility,
            &'static Placeable,
            Option<&'static DiscoverCardMinimize>,
        ),
    >,
}

/// Maps the camera cursor ray onto the gallery UI surface, its drag handle bar,
/// or a world card's return-to-Discover arrow, feeding the offscreen Discover UI
/// its pointer cursor and queueing Minimize when the return arrow is clicked.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn route_discover_pointer(
    pause: Res<PauseMenuState>,
    in_world: Res<DiscoverInWorld>,
    mut pointer: ResMut<DiscoverUiPointer>,
    mut bar_hover: ResMut<DiscoverGalleryBarHover>,
    mut return_hover: ResMut<DiscoverCardReturnHover>,
    windows: Query<(&Window, Option<&CursorOptions>), With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    render_resolution: Option<Res<RenderResolutionSettings>>,
    main_ui: Query<(&ComputedUiTargetCamera, &Interaction)>,
    world_scene: DiscoverPointerScene,
    pointer_input: UiPointerInput,
    mut panel: ResMut<Panel>,
) {
    let prev_cursor = pointer.cursor;
    pointer.cursor = None;
    pointer.over_ui = false;
    pointer.over_bar = false;
    pointer.ui_click = false;
    bar_hover.hovered = false;
    return_hover.hovered = None;
    return_hover.anchor = None;
    let gallery_active = in_world.enabled && pause.discovering();
    let modal_open =
        pause.paused || spatial_viewer_ui::discover_modal_open(&pause, Some(&in_world));
    if modal_open || (!gallery_active && world_scene.cards.is_empty()) {
        return;
    }
    // Keep offscreen Discover hover/tooltips quiet while right-drag camera look
    // is actively turning the view past the gallery.
    if world_scene
        .right_drag
        .as_deref()
        .is_some_and(RightDragCursorState::look_dragging)
    {
        return;
    }
    let camera_entity = in_world.camera;
    // A window-space HUD control under the pointer keeps its own click unless
    // an in-world UI control (e.g. a slider drag) already holds capture.
    if pointer.pressed.is_none()
        && main_ui.iter().any(|(target, interaction)| {
            target.get() != camera_entity && *interaction != Interaction::None
        })
    {
        return;
    }
    // While a selection drag (including dragging a card, gallery bar, or gizmo)
    // is already underway, keep the offscreen Discover UI quiet.
    if world_scene
        .selection
        .as_deref()
        .is_some_and(SelectionState::is_dragging)
    {
        return;
    }
    let (Ok((window, cursor_options)), Ok((camera, camera_pose))) =
        (windows.single(), camera.single())
    else {
        return;
    };
    let Some(cursor) = view_cursor_position(
        window,
        cursor_options,
        world_scene.passthrough.as_deref(),
        world_scene.right_drag.as_deref(),
    ) else {
        return;
    };
    let default_resolution = RenderResolutionSettings::default();
    let resolution = render_resolution.as_deref().unwrap_or(&default_resolution);
    let Some((origin, direction)) =
        cursor_world_ray_at(window, cursor, camera, camera_pose, resolution)
    else {
        return;
    };
    // Keep an active in-world UI press (such as a slider drag) projected onto
    // the gallery plane through the release frame even if the ray leaves the
    // gallery rect or crosses an occluder.
    let pointer_engaged = pointer_input.primary_pressed() || pointer_input.primary_just_released();
    if pointer.pressed.is_some() && pointer_engaged && gallery_active {
        if let Ok((transform, visibility)) = world_scene.surfaces.single() {
            if visibility.get() {
                pointer.over_ui = true;
                pointer.cursor = ray_plane_hit(origin, direction, transform)
                    .map(|local| gallery_surface_local_to_ui_cursor(local, in_world.size.as_vec2()))
                    .or(prev_cursor);
                return;
            }
        }
    }
    // The translate gizmo renders on top of the scene; yield when the ray aims
    // at a visible gizmo arrow so the user can grab it right over the gallery.
    if world_scene
        .gizmo
        .as_deref()
        .and_then(|gizmo| gizmo.axis_under_ray(origin, direction))
        .is_some()
    {
        return;
    }
    let billboard_size = world_scene
        .scene
        .as_deref()
        .map_or(BILLBOARD_WORLD_SIZE, |scene| scene.billboard_world_size);
    let unit_half = Vec2::splat(0.5);
    let hero_or_morph = match world_scene.morph.as_deref() {
        Some(morph) => nearest_picture_hit(
            origin,
            direction,
            billboard_size,
            &world_scene.billboards,
            morph,
        ),
        None => nearest_billboard_hit(origin, direction, billboard_size, &world_scene.billboards),
    };
    let nearest_picture = if world_scene
        .morph
        .as_deref()
        .is_some_and(ImageMorph::is_displacing)
    {
        hero_or_morph
    } else {
        combine_billboard_hit(
            world_scene.base_atlas.as_deref(),
            world_scene.facing.as_deref(),
            world_scene.control_panel.as_deref(),
            world_scene.view_bounds.as_deref(),
            hero_or_morph,
            origin,
            direction,
            camera_pose,
        )
    }
    .map(|hit| hit.distance);
    let nearest_video_strip = nearest_strip_hit(origin, direction, &world_scene.video_strips, None)
        .map(|hit| hit.distance);
    let nearest_live_window = world_scene
        .live_window_parts
        .iter()
        .filter(|(_, visibility)| visibility.get())
        .filter_map(|(transform, _)| {
            ray_rect_hit(origin, direction, transform, unit_half).map(|(distance, _)| distance)
        })
        .min_by(f32::total_cmp);
    let nearest_occluder = [nearest_picture, nearest_video_strip, nearest_live_window]
        .into_iter()
        .flatten()
        .min_by(f32::total_cmp);
    let surface_hit = world_scene
        .surfaces
        .single()
        .ok()
        .filter(|_| gallery_active)
        .and_then(|(transform, visibility)| {
            visibility
                .get()
                .then(|| ray_rect_hit(origin, direction, transform, unit_half))
                .flatten()
        });
    let bar_hit = world_scene
        .bars
        .single()
        .ok()
        .filter(|_| gallery_active)
        .and_then(|(transform, visibility)| {
            visibility
                .get()
                .then(|| ray_rect_hit(origin, direction, transform, unit_half))
                .flatten()
                .map(|(distance, _)| distance)
        });
    let nearest_gallery_distance = match (surface_hit, bar_hit) {
        (Some((s, _)), Some(b)) => Some(s.min(b)),
        (Some((s, _)), None) => Some(s),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let card_hit = world_scene
        .cards
        .iter()
        .filter(|(_, _, _, visibility, _, _)| visibility.get())
        .filter_map(|(entity, card, transform, _, placeable, minimizing)| {
            let local = ray_plane_hit(origin, direction, transform)?;
            let icon = card_return_button_contains(card.half_extents, card.world_size, local);
            if !(icon || placeable.bounds.contains(local)) {
                return None;
            }
            let distance = transform
                .transform_point(local.extend(0.0))
                .distance(origin);
            Some((distance, entity, icon, card, transform, minimizing))
        })
        .min_by(|left, right| left.0.total_cmp(&right.0));
    if let Some((distance, entity, icon, card, card_global, minimizing)) = card_hit {
        if nearest_gallery_distance.is_none_or(|gallery_distance| distance < gallery_distance)
            && nearest_occluder.is_none_or(|other| distance < other)
        {
            if icon && minimizing.is_none() {
                return_hover.hovered = Some(entity);
                let button_center = card_return_button_center(card.half_extents, card.world_size);
                let button_radius =
                    card_return_button_size(card.half_extents, card.world_size) * 0.5;
                let world_center = card_global.transform_point(button_center.extend(0.0));
                let world_edge = card_global
                    .transform_point((button_center + Vec2::new(button_radius, 0.0)).extend(0.0));
                if let Ok(screen_center) = camera.world_to_viewport(camera_pose, world_center) {
                    let vp_to_window = camera
                        .logical_viewport_size()
                        .filter(|vp| vp.x > 0.0 && vp.y > 0.0)
                        .map_or(Vec2::ONE, |vp| window.resolution.size() / vp);
                    let logical_center = screen_center * vp_to_window;
                    let logical_radius = camera
                        .world_to_viewport(camera_pose, world_edge)
                        .map(|edge| (edge * vp_to_window).distance(logical_center))
                        .unwrap_or(18.0)
                        .max(12.0);
                    return_hover.anchor = Some(Rect::from_center_size(
                        logical_center,
                        Vec2::splat(logical_radius * 2.0),
                    ));
                }
                pointer.ui_click = true;
                pointer.over_ui = true;
                if pointer_input.primary_just_pressed() {
                    panel
                        .world_commands
                        .push_back(DiscoverWorldCommand::Minimize {
                            digest: card.digest.clone(),
                            tile_rect: card.tile_rect,
                        });
                }
            }
            return;
        }
    }
    if let Some(bar_distance) = bar_hit {
        if surface_hit.is_none_or(|(surface_distance, _)| bar_distance < surface_distance)
            && nearest_occluder.is_none_or(|other| bar_distance < other)
        {
            bar_hover.hovered = true;
            pointer.over_bar = true;
            return;
        }
    }
    if let Some((surface_distance, local)) = surface_hit {
        if nearest_occluder.is_none_or(|other| surface_distance < other) {
            pointer.cursor = Some(gallery_surface_local_to_ui_cursor(
                local,
                in_world.size.as_vec2(),
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_card(
    commands: &mut Commands,
    materials: &mut Assets<StandardMaterial>,
    assets: &DiscoverWorldAssets,
    bank: &PreviewTextureBank,
    digest: &str,
    tile_rect: Rect,
    half_extents: Vec2,
    world_size: f32,
    pose: Transform,
    initial_arrow_angle: f32,
) {
    let (texture, has_original) = match bank.best_available_for(digest) {
        Some((handle, is_original)) => (Some(handle), is_original),
        None => (None, false),
    };
    let displayed_side = texture
        .as_ref()
        .and_then(|handle| bank.image_sizes.get(&handle.id()))
        .map(|size| size.max_element())
        .unwrap_or(0);
    let material = materials.add(card_material(texture));
    let bounds = Rect::from_center_size(Vec2::ZERO, half_extents * 2.0);
    let root = commands
        .spawn((
            pose,
            DiscoverBillboard,
            Visibility::Inherited,
            Placeable {
                grab: bounds,
                bounds,
            },
            DiscoverWorldCard {
                digest: digest.to_owned(),
                material: material.clone(),
                tile_rect,
                half_extents,
                world_size,
                rest_scale: pose.scale.x,
                has_original,
                requested_hq_fallback: false,
                displayed_side,
            },
            Name::new(format!("discover card {digest}")),
        ))
        .id();
    if let Some(quad) = assets.quad.as_ref() {
        commands.spawn((
            Mesh3d(quad.clone()),
            MeshMaterial3d(material),
            Transform::from_scale((half_extents * 2.0).extend(1.0)),
            DiscoverCardSurface,
            ChildOf(root),
            Name::new(format!("discover card surface {digest}")),
        ));
        if let (Some(badge_mat), Some(ring_mat), Some(arrow_mat)) = (
            assets.return_badge_material.as_ref(),
            assets.return_ring_material.as_ref(),
            assets.return_arrow_material.as_ref(),
        ) {
            let button_size = card_return_button_size(half_extents, world_size);
            let center = card_return_button_center(half_extents, world_size);
            let badge = commands
                .spawn((
                    Mesh3d(quad.clone()),
                    MeshMaterial3d(badge_mat.clone()),
                    Transform {
                        translation: center.extend(world_size * CARD_RETURN_BADGE_Z_SHARE),
                        scale: Vec3::splat(button_size),
                        ..default()
                    },
                    DiscoverCardReturnBadge {
                        card: root,
                        base_size: button_size,
                    },
                    ChildOf(root),
                    Name::new(format!("discover card return badge {digest}")),
                ))
                .id();
            commands.spawn((
                Mesh3d(quad.clone()),
                MeshMaterial3d(ring_mat.clone()),
                Transform::from_xyz(0.0, 0.0, CARD_RETURN_RING_CHILD_Z),
                DiscoverCardReturnRing { card: root },
                ChildOf(badge),
                Name::new(format!("discover card return ring {digest}")),
            ));
            commands.spawn((
                Mesh3d(quad.clone()),
                MeshMaterial3d(arrow_mat.clone()),
                Transform {
                    translation: Vec3::new(0.0, 0.0, CARD_RETURN_ARROW_CHILD_Z),
                    rotation: Quat::from_rotation_z(initial_arrow_angle),
                    scale: Vec3::splat(CARD_RETURN_ARROW_SCALE),
                },
                DiscoverCardReturnArrow { card: root },
                ChildOf(badge),
                Name::new(format!("discover card return arrow {digest}")),
            ));
        }
    }
}

/// Cancels an in-progress Minimize animation and restores the card's full scale
/// if the user grabs the card mid-flight.
fn cancel_minimize_on_lift(
    mut commands: Commands,
    mut moves: MessageReader<PlaceableMoved>,
    mut minimizing: Query<(&DiscoverWorldCard, &mut Transform), With<DiscoverCardMinimize>>,
) {
    for event in moves.read() {
        if let PlaceableMoved::Lifted(entity) = *event {
            if let Ok((card, mut transform)) = minimizing.get_mut(entity) {
                transform.scale = Vec3::splat(card.rest_scale);
                commands.entity(entity).remove::<DiscoverCardMinimize>();
            }
        }
    }
}

/// The gallery's surface and drag bar, in the world.
/// Where a card popped out into the scene goes: where [`popout_card_pose`] puts
/// it, unless that is so nearly in the plane of something it covers or is
/// covered by that the two would flicker. It comes in front of that then.
fn popout_pose_in_scene(
    camera: Option<(&Transform, Option<&PerspectiveProjection>)>,
    mut obstacles: Vec<[Vec3; 4]>,
    scene: &[Obstacle],
    half_extents: Vec2,
    facing: BillboardFacingAxis,
    world_size: f32,
) -> Transform {
    let mut elsewhere: Vec<[Vec3; 4]> = scene.iter().map(|obstacle| obstacle.quad).collect();
    loop {
        let pose = popout_card_pose(camera, &obstacles, half_extents, facing, world_size);
        let Some((camera, perspective)) = camera else {
            return pose;
        };
        let corners = billboard_view_corners(
            pose.translation,
            pose.rotation,
            half_extents * pose.scale.truncate(),
        );
        let depth = (pose.translation - camera.translation).dot(*camera.forward());
        let clearance = obstacle_clearance(world_size, depth);
        let known = obstacles.len();
        elsewhere.retain(|&quad| {
            let seen = clip_to_card_frustum(
                camera,
                near_plane(perspective),
                pose.translation,
                corners,
                quad,
            );
            let off_plane = |point: &Vec3| (*point - pose.translation).dot(pose.rotation * Vec3::Z);
            let coplanar =
                !seen.is_empty() && seen.iter().all(|point| off_plane(point).abs() < clearance);
            if coplanar {
                obstacles.push(quad);
            }
            !coplanar
        });
        if obstacles.len() == known {
            return pose;
        }
    }
}

fn gallery_quads(gallery_pose: &Transform, geometry: &FramedSurfaceGeometry) -> [[Vec3; 4]; 2] {
    [geometry.content_pose(), geometry.bar_pose()]
        .map(|part| unit_quad_corners(&GlobalTransform::from(*gallery_pose * part)))
}

/// Computes how far backward along `camera.forward()` a live Discover gallery
/// must move so it sits cleanly behind a newly popped-out billboard at
/// `card_pose` when the gallery overlaps the card's viewing frustum in front.
///
/// Returns `0.0` when Discover sits off to the side (no initial frustum
/// overlap) or already lies behind `card_back + clearance`. Otherwise solves
/// for a shift that guarantees the clipped overlap postcondition across both
/// gallery surface and drag bar, even for steeply angled close galleries.
fn gallery_push_distance(
    camera: Option<(&Transform, Option<&PerspectiveProjection>)>,
    gallery_pose: &Transform,
    geometry: &FramedSurfaceGeometry,
    card_pose: &Transform,
    card_half_extents: Vec2,
    world_size: f32,
) -> f32 {
    let default_camera = Transform::IDENTITY;
    let default_projection = PerspectiveProjection::default();
    let (cam_transform, perspective) = match camera {
        Some((transform, Some(perspective))) => (transform, perspective),
        Some((transform, None)) => (transform, &default_projection),
        None => (&default_camera, &default_projection),
    };
    let cam = cam_transform.translation;
    let forward = *cam_transform.forward();
    let scaled_half = card_half_extents * card_pose.scale.truncate();
    let card_corners =
        billboard_view_corners(card_pose.translation, card_pose.rotation, scaled_half);
    let card_back = card_corners
        .iter()
        .map(|corner| (*corner - cam).dot(forward))
        .fold((card_pose.translation - cam).dot(forward), f32::max);
    let required_depth = card_back + world_size * GALLERY_PUSH_CLEARANCE_FRACTION;
    let base_quads = gallery_quads(gallery_pose, geometry);
    let overlap_at = |push: f32| -> Option<f32> {
        let shift = forward * push;
        base_quads
            .iter()
            .filter_map(|quad| {
                let shifted = quad.map(|v| v + shift);
                nearest_quad_depth_in_card_frustum(
                    cam_transform,
                    perspective.near,
                    card_pose.translation,
                    card_corners,
                    shifted,
                )
            })
            .min_by(f32::total_cmp)
    };
    // Initial overlap gate: opening from the side (zero overlap) or behind
    // `required_depth` leaves the Discover gallery completely unmoved.
    let Some(initial_overlap) = overlap_at(0.0) else {
        return 0.0;
    };
    if initial_overlap >= required_depth - 1e-4 {
        return 0.0;
    }
    // Closed-form upper bound placing every vertex of both surface and bar
    // behind `required_depth`, guaranteeing the clearance postcondition.
    let min_vertex_depth = base_quads
        .iter()
        .flatten()
        .map(|v| (*v - cam).dot(forward))
        .fold(f32::INFINITY, f32::min);
    let upper_bound = (required_depth - min_vertex_depth).max(0.0);
    let mut total_push = (required_depth - initial_overlap).min(upper_bound);
    for _ in 0..32 {
        let Some(overlap_depth) = overlap_at(total_push) else {
            return total_push;
        };
        if overlap_depth >= required_depth - 1e-4 {
            return total_push;
        }
        total_push = (total_push + (required_depth - overlap_depth).max(1e-4)).min(upper_bound);
        if total_push >= upper_bound {
            return upper_bound;
        }
    }
    upper_bound
}

/// The gallery at the size it has when nothing nearer makes it shrink, as much
/// further away as it is larger, so it looks the same.
fn grown_to_full_size(gallery: &Transform, camera_pos: Vec3) -> Transform {
    let growth = (1.0 / gallery.scale.x).max(1.0);
    Transform {
        translation: camera_pos + (gallery.translation - camera_pos) * growth,
        rotation: gallery.rotation,
        scale: gallery.scale * growth,
    }
}

/// Whether the gallery can move back from `before` to `after` without reaching
/// any obstacle behind it, now or when that turns. Those already in front of
/// it stay there.
fn gallery_moves_back_clear<'a>(
    camera: &Transform,
    near: f32,
    [before, after]: [&Transform; 2],
    geometry: &FramedSurfaceGeometry,
    mut obstacles: impl Iterator<Item = &'a Obstacle>,
    world_size: f32,
) -> bool {
    let depth = |point: &Vec3| (*point - camera.translation).dot(*camera.forward());
    let parts = gallery_quads(before, geometry)
        .into_iter()
        .zip(gallery_quads(after, geometry));
    let parts: Vec<_> = parts
        .map(|(before, after)| {
            let front = before.iter().map(depth).fold(f32::INFINITY, f32::min);
            let back = after.iter().map(depth).fold(near, f32::max);
            (front, back + obstacle_clearance(world_size, back), after)
        })
        .collect();
    obstacles.all(|obstacle| {
        let turning = obstacle.with_room_to_turn(camera, near);
        parts.iter().all(|&(front, clear, after)| {
            let center = after.iter().sum::<Vec3>() * 0.25;
            let seen = |quad| clip_to_card_frustum(camera, near, center, after, quad);
            seen(turning).iter().all(|point| depth(point) >= clear)
                || seen(obstacle.quad).iter().all(|point| depth(point) < front)
        })
    })
}

/// Spawns, moves, or retires world cards from the commands queued by the
/// Review UI, keeping `Panel.world_cards` in step with the entities that
/// actually exist.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn drain_world_commands(
    mut commands: Commands,
    mut panel: ResMut<Panel>,
    scene: Option<Res<ExplorerScene>>,
    in_world: Option<Res<DiscoverInWorld>>,
    facing: Option<Res<BillboardFacingSettings>>,
    bank: Res<PreviewTextureBank>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    assets: Res<DiscoverWorldAssets>,
    cameras: Query<
        (&Transform, Option<&Projection>),
        (
            With<FlyCamera>,
            Without<DiscoverGalleryBillboard>,
            Without<DiscoverWorldCard>,
        ),
    >,
    cards: Query<
        (
            Entity,
            &DiscoverWorldCard,
            &Transform,
            Option<&DiscoverCardMinimize>,
        ),
        Without<DiscoverGalleryBillboard>,
    >,
    mut gallery: Query<
        (&DiscoverGalleryBillboard, &mut Transform),
        (Without<FlyCamera>, Without<DiscoverWorldCard>),
    >,
    tiles: Query<(
        &spatial_viewer_ui::discovery_panel::review::ReviewTileSlot,
        &ComputedNode,
        &UiGlobalTransform,
        &InheritedVisibility,
    )>,
    scene_obstacles: SceneObstacles,
) {
    let world_size = scene
        .as_deref()
        .map_or(BILLBOARD_WORLD_SIZE, |scene| scene.billboard_world_size);
    let size = in_world
        .as_deref()
        .map(|world| world.size)
        .unwrap_or(DISCOVER_UI_LOGICAL_SIZE);
    let geometry = gallery_geometry(size, world_size);
    let axis = facing
        .as_deref()
        .map(|facing| facing.axis)
        .unwrap_or(BillboardFacingAxis::All);
    let camera = cameras.single().ok().map(|(transform, projection)| {
        let perspective = projection.and_then(|proj| match proj {
            Projection::Perspective(perspective) => Some(perspective),
            _ => None,
        });
        (transform, perspective)
    });
    let camera_transform = camera.map(|(transform, _)| transform);
    let camera_pos = camera_transform.map_or(Vec3::ZERO, |transform| transform.translation);
    let camera_forward = camera_transform.map_or(Vec3::NEG_Z, |transform| *transform.forward());
    let mut gallery_root = gallery.single_mut().ok();
    let mut live_gallery = gallery_root.as_ref().map(|(_, transform)| **transform);
    let pending: Vec<_> = panel.world_commands.drain(..).collect();
    let mut spawned_now: HashSet<String> = HashSet::new();
    let mut scene_now = None;
    let mut active_cards: Vec<(String, Obstacle)> = cards
        .iter()
        .filter(|(_, _, _, minimizing)| minimizing.is_none())
        .map(|(_, card, transform, _)| {
            (
                card.digest.clone(),
                card_obstacle(card, transform, camera_pos),
            )
        })
        .collect();
    for command in pending {
        match command {
            DiscoverWorldCommand::Minimize { digest, tile_rect } => {
                if let Some((entity, _, transform, _)) =
                    cards.iter().find(|(_, card, _, _)| card.digest == digest)
                {
                    active_cards.retain(|(d, _)| d != &digest);
                    let (local_end, fallback_end, in_place) = match live_gallery {
                        Some(gallery_pose) => {
                            // The grid can scroll or reflow while the card is in the world.
                            let tile_rect = resolve_tile_rect(&tiles, &digest, tile_rect);
                            let local_end =
                                slot_pose(&Transform::IDENTITY, size, tile_rect, world_size);
                            let fallback_end = gallery_pose.mul_transform(local_end);
                            (local_end, fallback_end, false)
                        }
                        None => {
                            let end = Transform {
                                translation: transform.translation,
                                rotation: transform.rotation,
                                scale: Vec3::splat(0.05),
                            };
                            (Transform::IDENTITY, end, true)
                        }
                    };
                    commands.entity(entity).insert(DiscoverCardMinimize {
                        elapsed: 0.0,
                        start: *transform,
                        local_end,
                        fallback_end,
                        in_place,
                    });
                } else {
                    panel.world_cards.remove(&digest);
                }
            }
            DiscoverWorldCommand::SpawnBillboard {
                digest,
                tile_rect,
                bucket: _,
            } => {
                panel.world_cards.insert(digest.clone());
                request_world_card_media(&mut panel, &bank, &digest);
                let source_size = panel
                    .review
                    .items
                    .iter()
                    .find(|item| item.digest == digest)
                    .filter(|item| item.width > 0 && item.height > 0)
                    .map(|item| UVec2::new(item.width, item.height))
                    .or_else(|| {
                        bank.best_available_for(&digest)
                            .and_then(|(handle, _)| bank.image_sizes.get(&handle.id()).copied())
                            .filter(|size| size.x > 0 && size.y > 0)
                    });
                let half_extents = content_half_extents(source_size, world_size);
                active_cards.retain(|(d, _)| d != &digest);
                // Frame the popped-out card at its natural full size against
                // other active popped-out cards only; if the Discover gallery
                // sits closely in front of it, push Discover back behind it
                // instead of shrinking the popped-out card (and leave Discover
                // untouched when opened from the side).
                let near = near_plane(camera.and_then(|(_, perspective)| perspective));
                let scene_now = scene_now.get_or_insert_with(|| {
                    camera_transform.map_or_else(Vec::new, |camera| scene_obstacles.collect(camera))
                });
                let card_quads: Vec<_> = active_cards.iter().map(|(_, card)| card.quad).collect();
                let pose_before = |obstacles| {
                    popout_pose_in_scene(
                        camera,
                        obstacles,
                        scene_now,
                        half_extents,
                        axis,
                        world_size,
                    )
                };
                let mut pose = pose_before(card_quads.clone());
                if let Some(current_gallery) = live_gallery.as_mut() {
                    let push = |gallery: &Transform| {
                        gallery_push_distance(
                            camera,
                            gallery,
                            &geometry,
                            &pose,
                            half_extents,
                            world_size,
                        )
                    };
                    if push(current_gallery) > 0.0 {
                        let mut pushed = grown_to_full_size(current_gallery, camera_pos);
                        pushed.translation += camera_forward * push(&pushed);
                        if camera_transform.is_none_or(|camera| {
                            gallery_moves_back_clear(
                                camera,
                                near,
                                [current_gallery, &pushed],
                                &geometry,
                                scene_now
                                    .iter()
                                    .chain(active_cards.iter().map(|(_, card)| card)),
                                world_size,
                            )
                        }) {
                            *current_gallery = pushed;
                            if let Some((_, gallery_transform)) = gallery_root.as_mut() {
                                **gallery_transform = pushed;
                            }
                        } else {
                            // Pushed back, Discover would cut into what is
                            // behind it, so the card comes in front of it
                            // instead, with room to turn with the view.
                            let radius = half_extents.length() * pose.scale.x;
                            let gallery = gallery_quads(current_gallery, &geometry);
                            pose = pose_before(
                                card_quads
                                    .into_iter()
                                    .chain(gallery.map(|quad| {
                                        camera_transform.map_or(quad, |camera| {
                                            allow_for_turning(quad, radius, camera, near)
                                        })
                                    }))
                                    .collect(),
                            );
                        }
                    }
                }
                active_cards.push((
                    digest.clone(),
                    Obstacle {
                        quad: card_front_quad(&pose, half_extents, world_size, camera_pos),
                        turns: true,
                    },
                ));
                let target_world = live_gallery.map(|gallery_pose| {
                    gallery_content_world_center(&gallery_pose, size, world_size)
                });
                let initial_arrow_angle = return_arrow_angle(
                    &pose,
                    card_return_button_center(half_extents, world_size),
                    target_world,
                    camera_transform,
                );
                if let Some((entity, card, _, _)) =
                    cards.iter().find(|(_, card, _, _)| card.digest == digest)
                {
                    commands.entity(entity).remove::<DiscoverCardMinimize>();
                    commands.entity(entity).insert(pose);
                    commands.entity(entity).insert(DiscoverWorldCard {
                        digest: digest.clone(),
                        material: card.material.clone(),
                        tile_rect,
                        half_extents: card.half_extents,
                        world_size: card.world_size,
                        rest_scale: pose.scale.x,
                        has_original: card.has_original,
                        requested_hq_fallback: card.requested_hq_fallback,
                        displayed_side: card.displayed_side,
                    });
                } else {
                    spawn_card(
                        &mut commands,
                        &mut materials,
                        &assets,
                        &bank,
                        &digest,
                        tile_rect,
                        half_extents,
                        world_size,
                        pose,
                        initial_arrow_angle,
                    );
                    spawned_now.insert(digest.clone());
                }
            }
        }
    }
    let mut present: HashSet<String> = cards
        .iter()
        .map(|(_, card, _, _)| card.digest.clone())
        .collect();
    present.extend(spawned_now);
    panel.world_cards.retain(|digest| present.contains(digest));
    for digest in present {
        panel.world_cards.insert(digest);
    }
}

/// Keeps non-minimizing popped-out cards facing the camera identically to
/// catalog billboards, honoring [`BillboardFacingSettings`].
#[allow(clippy::type_complexity)]
fn face_discover_cards(
    pause: Res<PauseMenuState>,
    facing: Option<Res<BillboardFacingSettings>>,
    cameras: Query<&Transform, (With<FlyCamera>, Without<DiscoverWorldCard>)>,
    mut cards: Query<&mut Transform, (With<DiscoverWorldCard>, Without<DiscoverCardMinimize>)>,
) {
    if pause.paused {
        return;
    }
    let Ok(camera) = cameras.single() else {
        return;
    };
    let default_facing = BillboardFacingSettings::default();
    let facing = facing.as_deref().unwrap_or(&default_facing);
    for mut transform in &mut cards {
        let mut faced = *transform;
        face_camera(&mut faced, camera, facing);
        if !transform.rotation.abs_diff_eq(faced.rotation, 1e-5) {
            transform.rotation = faced.rotation;
        }
    }
}

/// Keeps each popped-out card's in-world return arrow aimed straight back at
/// the Discover tab as either the card, camera, or gallery moves (and rests at
/// a steady neutral angle while Discover is closed).
#[allow(clippy::type_complexity)]
fn orient_card_return_arrows(
    in_world: Option<Res<DiscoverInWorld>>,
    scene: Option<Res<ExplorerScene>>,
    cameras: Query<
        &Transform,
        (
            With<FlyCamera>,
            Without<DiscoverCardReturnArrow>,
            Without<DiscoverWorldCard>,
            Without<DiscoverGalleryBillboard>,
        ),
    >,
    gallery: Query<
        &Transform,
        (
            With<DiscoverGalleryBillboard>,
            Without<DiscoverCardReturnArrow>,
            Without<DiscoverWorldCard>,
        ),
    >,
    cards: Query<(&DiscoverWorldCard, &Transform), Without<DiscoverCardReturnArrow>>,
    mut arrows: Query<(&DiscoverCardReturnArrow, &mut Transform)>,
) {
    let world_size = scene
        .as_deref()
        .map_or(BILLBOARD_WORLD_SIZE, |scene| scene.billboard_world_size);
    let size = in_world
        .as_deref()
        .map(|world| world.size)
        .unwrap_or(DISCOVER_UI_LOGICAL_SIZE);
    let camera_transform = cameras.single().ok();
    let target_world = gallery
        .single()
        .ok()
        .copied()
        .map(|gallery_pose| gallery_content_world_center(&gallery_pose, size, world_size));
    for (arrow, mut arrow_transform) in &mut arrows {
        let Ok((card, card_transform)) = cards.get(arrow.card) else {
            continue;
        };
        let button_center = card_return_button_center(card.half_extents, card.world_size);
        let desired = Quat::from_rotation_z(return_arrow_angle(
            card_transform,
            button_center,
            target_world,
            camera_transform,
        ));
        if !arrow_transform.rotation.abs_diff_eq(desired, 1e-4) {
            arrow_transform.rotation = desired;
        }
    }
}

fn sync_card_textures(
    bank: Res<PreviewTextureBank>,
    mut panel: ResMut<Panel>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cards: Query<&mut DiscoverWorldCard>,
) {
    for mut card in &mut cards {
        if !card.has_original
            && !card.requested_hq_fallback
            && matches!(
                bank.original_status.get(&card.digest),
                Some(
                    spatial_viewer_ui::OriginalLoadStatus::TooLarge(_)
                        | spatial_viewer_ui::OriginalLoadStatus::BudgetFull(_)
                        | spatial_viewer_ui::OriginalLoadStatus::Unavailable(_)
                        | spatial_viewer_ui::OriginalLoadStatus::Failed(_)
                )
            )
        {
            card.requested_hq_fallback = true;
            let fallback = spatial_api::MAX_THUMBNAIL_SIDE;
            if !bank.has_at_least(&card.digest, fallback) {
                panel.push_action(spatial_viewer_ui::DiscoveryUiAction::RequestThumbnails {
                    requests: vec![(card.digest.clone(), fallback)],
                });
            }
        }

        let Some((handle, is_original)) = bank.best_available_for(&card.digest) else {
            continue;
        };
        // Never downgrade a world card that already holds its full-resolution
        // original texture if the preview bank later drops the digest.
        if card.has_original && !is_original {
            continue;
        }
        if is_original {
            card.has_original = true;
        }

        let current_texture = materials
            .get(&card.material)
            .and_then(|mat| mat.base_color_texture.as_ref());
        let current_side = card.displayed_side.max(
            current_texture
                .and_then(|tex| bank.image_sizes.get(&tex.id()))
                .map_or(0, |size| size.max_element()),
        );
        let candidate_side = bank
            .image_sizes
            .get(&handle.id())
            .map_or(0, |size| size.max_element());
        if !is_original && current_side > 0 && candidate_side > 0 && candidate_side < current_side {
            continue;
        }

        if current_texture != Some(&handle) {
            if let Some(material) = materials.get_mut(&card.material) {
                material.base_color_texture = Some(handle.clone());
            }
        }
        if candidate_side > card.displayed_side {
            card.displayed_side = candidate_side;
        }
    }
}

fn animate_minimizing_cards(
    time: Option<Res<Time<Real>>>,
    mut commands: Commands,
    mut panel: ResMut<Panel>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    gallery: Query<
        &Transform,
        (
            With<DiscoverGalleryBillboard>,
            Without<DiscoverCardMinimize>,
        ),
    >,
    mut cards: Query<(
        Entity,
        &mut Transform,
        &mut DiscoverCardMinimize,
        &DiscoverWorldCard,
    )>,
) {
    let delta = time.as_deref().map_or(0.0, |time| time.delta_secs());
    let gallery_transform = gallery.single().ok().copied();
    for (entity, mut transform, mut minimize, card) in &mut cards {
        minimize.elapsed += delta;
        let raw = (minimize.elapsed / MINIMIZE_SECS).clamp(0.0, 1.0);
        if raw >= 1.0 {
            commands.entity(entity).despawn();
            materials.remove(card.material.id());
            panel.world_cards.remove(&card.digest);
            continue;
        }
        let end = if minimize.in_place {
            minimize.fallback_end
        } else {
            match gallery_transform {
                Some(gallery) => {
                    let target = gallery.mul_transform(minimize.local_end);
                    minimize.fallback_end = target;
                    target
                }
                None => minimize.fallback_end,
            }
        };
        let t = raw * raw * (3.0 - 2.0 * raw);
        transform.translation = minimize.start.translation.lerp(end.translation, t);
        transform.rotation = minimize.start.rotation.slerp(end.rotation, t);
        transform.scale = minimize.start.scale.lerp(end.scale, t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_loading::{billboard_rotation, BillboardSurfaceAssets, BillboardWorldSize};
    use bevy::input::mouse::MouseButtonInput;
    use bevy::input::{ButtonState, InputPlugin};
    use bevy::prelude::MouseButton as Pointer;
    use bevy::time::TimeUpdateStrategy;
    use bevy::window::WindowResolution;
    use std::sync::Arc;

    fn lifecycle_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<PlaceableMoved>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<Image>>()
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(150),
            ))
            .insert_resource(BillboardWorldSize(BILLBOARD_WORLD_SIZE))
            .init_resource::<BillboardFacingSettings>()
            .init_resource::<RenderResolutionSettings>()
            .init_resource::<SelectionState>()
            .init_resource::<DiscoverWorldAssets>()
            .init_resource::<DiscoverGalleryBarHover>()
            .init_resource::<DiscoverCardReturnHover>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Assets<DiscoverSurfaceMaterial>>()
            .add_systems(
                Update,
                (
                    sync_gallery_billboard,
                    cancel_minimize_on_lift,
                    face_discover_cards,
                    drain_world_commands,
                    animate_minimizing_cards,
                    orient_card_return_arrows,
                    style_discover_chrome,
                )
                    .chain(),
            );
        let quad = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Rectangle::new(1.0, 1.0));
        let badge_disc = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(badge_mask_texture(None, 0.94));
        let badge_ring = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(badge_mask_texture(Some(0.86), 0.96));
        let texture = Handle::<Image>::default();
        let material = app
            .world_mut()
            .resource_mut::<Assets<DiscoverSurfaceMaterial>>()
            .add(DiscoverSurfaceMaterial {
                surface_tex: texture.clone(),
                look: default(),
            });
        let theme = HudTheme::default();
        let bar_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(Handle::default(), Color::WHITE));
        let bar_hovered_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(Handle::default(), Color::WHITE));
        let bar_solid_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(bar_solid_material(Handle::default()));
        let return_badge_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(
                badge_disc.clone(),
                return_badge_idle_color(&theme),
            ));
        let return_badge_hovered_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(badge_disc, return_badge_hover_color(&theme)));
        let return_ring_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(
                badge_ring.clone(),
                return_ring_idle_color(&theme),
            ));
        let return_ring_hovered_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(badge_ring, return_ring_hover_color(&theme)));
        let return_arrow_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(
                HudIcon::ReturnArrow.handle(),
                ui_color(theme.ink.primary.with_alpha(1.0)),
            ));
        {
            let mut assets = app.world_mut().resource_mut::<DiscoverWorldAssets>();
            assets.quad = Some(quad);
            assets.ui_material = Some(material);
            assets.bar_solid_material = Some(bar_solid_mat);
            assets.bar_material = Some(bar_mat);
            assets.bar_hovered_material = Some(bar_hovered_mat);
            assets.return_badge_material = Some(return_badge_mat);
            assets.return_badge_hovered_material = Some(return_badge_hovered_mat);
            assets.return_ring_material = Some(return_ring_mat);
            assets.return_ring_hovered_material = Some(return_ring_hovered_mat);
            assets.return_arrow_material = Some(return_arrow_mat);
        }
        let camera = app
            .world_mut()
            .spawn((
                Transform::from_xyz(0.0, 0.0, 10.0),
                Projection::Perspective(PerspectiveProjection::default()),
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.0025,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
            ))
            .id();
        {
            let mut world = app.world_mut().resource_mut::<DiscoverInWorld>();
            world.enabled = true;
            world.camera = Some(camera);
            world.image = Some(texture);
            world.size = DISCOVER_UI_LOGICAL_SIZE;
        }
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app
    }

    fn gallery_entity(app: &mut App) -> Option<Entity> {
        let world = app.world_mut();
        let mut query = world.query_filtered::<Entity, With<DiscoverGalleryBillboard>>();
        query.iter(world).next()
    }

    fn card_entity(app: &mut App, digest: &str) -> Option<Entity> {
        let world = app.world_mut();
        let mut query = world.query::<(Entity, &DiscoverWorldCard)>();
        query
            .iter(world)
            .find(|(_, card)| card.digest == digest)
            .map(|(entity, _)| entity)
    }

    #[test]
    fn gallery_billboard_spawns_and_despawns_with_discover() {
        let mut app = lifecycle_app();
        app.update();
        let first = gallery_entity(&mut app).expect("gallery billboard spawned");
        let world = app.world_mut();
        let mut catalog_query =
            bevy::ecs::system::SystemState::<crate::BillboardEntitiesQuery>::new(world);
        assert!(
            catalog_query.get(world).get(first).is_err(),
            "renderer handoff must leave Discover assets alive"
        );
        {
            let world = app.world_mut();
            let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
            let transform = world.get::<Transform>(first).unwrap();
            assert_eq!(transform.scale, Vec3::ONE);
            assert!(
                world.get::<MediaBillboard>(first).is_none(),
                "gallery is a pure Placeable so manual_spacing moves it by its drag bar"
            );
            let placeable = world.get::<Placeable>(first).expect("gallery placeable");
            assert_eq!(placeable.grab.size(), geometry.bar);
            assert!(placeable.grab.contains(Vec2::ZERO));
            assert!(
                !placeable.grab.contains(geometry.content_center()),
                "gallery content belongs to the UI, not the drag handle"
            );
            assert!(placeable.bounds.contains(geometry.content_center()));
            assert!(placeable.bounds.contains(Vec2::ZERO));

            let mut surfaces = world
                .query_filtered::<(Entity, &Transform, &ChildOf), With<DiscoverGallerySurface>>();
            let (surface, surface_transform, surface_parent) =
                surfaces.single(world).expect("UI surface child");
            assert_eq!(surface_parent.parent(), first);
            assert!(world.get::<Mesh3d>(surface).is_some());
            assert!(world
                .get::<MeshMaterial3d<DiscoverSurfaceMaterial>>(surface)
                .is_some());
            assert_eq!(*surface_transform, geometry.content_pose());

            let mut bars =
                world.query_filtered::<(Entity, &Transform, &ChildOf), With<DiscoverGalleryBar>>();
            let (bar, bar_transform, bar_parent) = bars.single(world).expect("drag bar child");
            assert_eq!(bar_parent.parent(), first);
            assert!(world.get::<Mesh3d>(bar).is_some());
            assert!(world.get::<MeshMaterial3d<StandardMaterial>>(bar).is_some());
            assert_eq!(*bar_transform, geometry.bar_pose());

            // Part of the bar writes depth, or splats behind it hide it.
            let mut parts =
                world.query::<(&Transform, &MeshMaterial3d<StandardMaterial>, &ChildOf)>();
            let materials = world.resource::<Assets<StandardMaterial>>();
            assert!(parts.iter(world).any(|(transform, material, parent)| {
                parent.parent() == first
                    && *transform == geometry.bar_pose()
                    && matches!(
                        materials.get(&material.0).unwrap().alpha_mode,
                        AlphaMode::Opaque | AlphaMode::Mask(_)
                    )
            }));
        }
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        app.update();
        assert!(
            gallery_entity(&mut app).is_none(),
            "gallery despawns on close"
        );
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.update();
        let second = gallery_entity(&mut app).expect("gallery respawns on reopen");
        assert_ne!(second, first, "fresh gallery entity on reopen");
    }

    #[test]
    fn popout_spawns_focused_in_front_of_camera_without_selecting_and_manages_lifecycle() {
        let mut app = lifecycle_app();
        app.update();
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));

        // Turn the player camera to verify pop-out always spawns directly in
        // front of where the player is looking, not attached to the gallery.
        let camera_pose = Transform::from_xyz(4.0, 2.0, 10.0).with_rotation(Quat::from_euler(
            EulerRot::YXZ,
            -0.55,
            0.2,
            0.0,
        ));
        {
            let world = app.world_mut();
            let mut cameras = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            *cameras.single_mut(world).unwrap() = camera_pose;
        }

        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "dig-popout".into(),
                tile_rect,
                bucket: 256,
            });
        app.update();

        let card = card_entity(&mut app, "dig-popout").expect("popped-out card entity");
        let half_extents = content_half_extents(None, BILLBOARD_WORLD_SIZE);
        let perspective = PerspectiveProjection::default();
        let expected = popout_card_pose(
            Some((&camera_pose, Some(&perspective))),
            &[],
            half_extents,
            BillboardFacingAxis::All,
            BILLBOARD_WORLD_SIZE,
        );
        let base_focused = focused_billboard_pose(
            &camera_pose,
            &perspective,
            half_extents,
            BillboardFacingAxis::All,
            BILLBOARD_WORLD_SIZE,
        );
        let expected_distance =
            (expected.translation - camera_pose.translation).dot(*camera_pose.forward());
        let base_distance =
            (base_focused.translation - camera_pose.translation).dot(*camera_pose.forward());
        assert!((expected_distance - base_distance * POPOUT_HUD_MARGIN).abs() < 1e-4);
        {
            let world = app.world_mut();
            assert!(world.resource::<Panel>().world_cards.contains("dig-popout"));
            assert!(
                world.resource::<SelectionState>().is_empty(),
                "popping out an item must not change SelectionState"
            );
            assert!(
                world.get::<MediaBillboard>(card).is_none(),
                "popped-out card is a pure Placeable so it reuses manual_spacing without fake catalog MediaBillboard state"
            );
            let placeable = world.get::<Placeable>(card).expect("card placeable");
            assert_eq!(placeable.grab, placeable.bounds);
            assert_eq!(placeable.bounds.size(), half_extents * 2.0);

            let transform = world.get::<Transform>(card).unwrap();
            assert!(transform
                .translation
                .abs_diff_eq(expected.translation, 1e-4));
            assert!(transform.rotation.abs_diff_eq(expected.rotation, 1e-4));
            assert_eq!(transform.scale, Vec3::ONE);

            let mut surfaces = world.query_filtered::<&ChildOf, With<DiscoverCardSurface>>();
            assert_eq!(
                surfaces.single(world).expect("card image surface").parent(),
                card
            );
            let mut badges = world.query::<(Entity, &DiscoverCardReturnBadge, &ChildOf)>();
            let (badge_entity, badge, badge_parent) =
                badges.single(world).expect("card return badge");
            assert_eq!(badge.card, card);
            assert_eq!(badge_parent.parent(), card);
            let mut arrows = world.query::<(&DiscoverCardReturnArrow, &ChildOf)>();
            let (arrow, arrow_parent) = arrows.single(world).expect("card return arrow");
            assert_eq!(arrow.card, card);
            assert_eq!(arrow_parent.parent(), badge_entity);
        }

        // Minimize animates shrinking into the tile slot; lifting mid-flight cancels it.
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Minimize {
                digest: "dig-popout".into(),
                tile_rect,
            });
        app.update();
        {
            let world = app.world();
            assert!(world.get::<DiscoverCardMinimize>(card).is_some());
            let scale = world.get::<Transform>(card).unwrap().scale.x;
            assert!(scale < 1.0 && scale > 0.05);
        }
        app.world_mut().write_message(PlaceableMoved::Lifted(card));
        app.update();
        assert!(
            app.world().get::<DiscoverCardMinimize>(card).is_none(),
            "grabbing a minimizing card cancels its minimize animation"
        );
        assert!(
            app.world()
                .get::<Transform>(card)
                .unwrap()
                .scale
                .abs_diff_eq(Vec3::ONE, 1e-4),
            "grabbing a minimizing card restores its full rest scale"
        );

        // Re-popping out cancels an in-progress minimize and refocuses in front of camera.
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Minimize {
                digest: "dig-popout".into(),
                tile_rect,
            });
        app.update();
        assert!(app.world().get::<DiscoverCardMinimize>(card).is_some());
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "dig-popout".into(),
                tile_rect,
                bucket: 256,
            });
        app.update();
        assert_eq!(card_entity(&mut app, "dig-popout"), Some(card));
        {
            let world = app.world();
            assert!(world.get::<DiscoverCardMinimize>(card).is_none());
            let transform = world.get::<Transform>(card).unwrap();
            assert!(transform
                .translation
                .abs_diff_eq(expected.translation, 1e-4));
            assert_eq!(transform.scale, Vec3::ONE);
            assert!(world.resource::<Panel>().world_cards.contains("dig-popout"));
        }

        // Letting Minimize finish despawns the card and clears Panel.world_cards.
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Minimize {
                digest: "dig-popout".into(),
                tile_rect,
            });
        app.update();
        app.update();
        assert!(card_entity(&mut app, "dig-popout").is_none());
        assert!(!app
            .world()
            .resource::<Panel>()
            .world_cards
            .contains("dig-popout"));
    }

    #[test]
    fn popout_card_pose_clears_close_tilted_edge_on_drag_bar_and_offcenter_gallery_in_frame() {
        let perspective = PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            ..default()
        };
        let tan_y = (perspective.fov * 0.5).tan();
        let tan_x = tan_y * perspective.aspect_ratio;
        let half_extents = content_half_extents(None, BILLBOARD_WORLD_SIZE);
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);

        // Gallery pose whose content sits completely ABOVE the card's silhouette
        // while its drag bar below crosses right over the return button ray.
        let bar_blocking_gallery = Transform::from_xyz(0.75, 0.90, -3.21);
        {
            let surface_only =
                GlobalTransform::from(bar_blocking_gallery * geometry.content_pose());
            let bar_only = GlobalTransform::from(bar_blocking_gallery * geometry.bar_pose());
            let unobstructed = popout_card_pose(
                Some((&Transform::IDENTITY, Some(&perspective))),
                &[unit_quad_corners(&surface_only)],
                half_extents,
                BillboardFacingAxis::All,
                BILLBOARD_WORLD_SIZE,
            );
            let btn_world = unobstructed.transform_point(
                card_return_button_center(half_extents, BILLBOARD_WORLD_SIZE).extend(
                    card_return_arrow_local_z(half_extents, BILLBOARD_WORLD_SIZE),
                ),
            );
            let btn_dir = btn_world.normalize();
            assert!(
                ray_rect_hit(Vec3::ZERO, btn_dir, &surface_only, Vec2::splat(0.5)).is_none(),
                "drag-bar fixture must have return ray miss the gallery surface"
            );
            assert!(
                ray_rect_hit(Vec3::ZERO, btn_dir, &bar_only, Vec2::splat(0.5)).is_some(),
                "drag-bar fixture must have return ray hit the gallery drag bar"
            );
            let with_bar = popout_card_pose(
                Some((&Transform::IDENTITY, Some(&perspective))),
                &[
                    unit_quad_corners(&surface_only),
                    unit_quad_corners(&bar_only),
                ],
                half_extents,
                BillboardFacingAxis::All,
                BILLBOARD_WORLD_SIZE,
            );
            assert!(
                -with_bar.translation.z < 3.21 && -unobstructed.translation.z > 3.21,
                "including the drag bar must pull the card in front of 3.21u: with_bar={}, without_bar={}",
                -with_bar.translation.z,
                -unobstructed.translation.z
            );
        }

        let cases = [
            (
                "close tilted gallery (4.0u)",
                Transform::from_xyz(0.0, 0.0, 4.0),
                Transform::from_xyz(0.0, -geometry.bar_drop, 0.0)
                    .with_rotation(Quat::from_rotation_y(0.45)),
            ),
            (
                "off-center close gallery",
                Transform::from_xyz(0.0, 0.0, 4.0),
                Transform::from_xyz(geometry.content.x * 0.55, -geometry.bar_drop, 0.0),
            ),
            (
                "very close parallel gallery (0.45u)",
                Transform::from_xyz(0.0, 0.0, 0.45),
                Transform::from_xyz(0.0, -geometry.bar_drop, 0.0),
            ),
            (
                "ultra close parallel gallery (0.28u)",
                Transform::from_xyz(0.0, 0.0, 0.28),
                Transform::from_xyz(0.0, -geometry.bar_drop, 0.0),
            ),
            (
                "near-plane parallel gallery (0.12u)",
                Transform::from_xyz(0.0, 0.0, 0.12),
                Transform::from_xyz(0.0, -geometry.bar_drop, 0.0),
            ),
            (
                "razor-thin near-plane parallel gallery (0.1004u)",
                Transform::from_xyz(0.0, 0.0, 0.1004),
                Transform::from_xyz(0.0, -geometry.bar_drop, 0.0),
            ),
            (
                "edge-on 90-deg gallery overlapping return button ray",
                Transform::IDENTITY,
                Transform::from_xyz(0.6, -geometry.bar_drop, -6.1)
                    .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)),
            ),
            (
                "75-deg yawed gallery crossing near plane at 0.20u",
                Transform::IDENTITY,
                Transform::from_xyz(0.0, -geometry.bar_drop, -0.20)
                    .with_rotation(Quat::from_rotation_y(75.0_f32.to_radians())),
            ),
            (
                "gallery drag bar crossing return button ray",
                Transform::IDENTITY,
                bar_blocking_gallery,
            ),
        ];

        for (label, camera, gallery_pose) in cases {
            let surface_global = GlobalTransform::from(gallery_pose * geometry.content_pose());
            let bar_global = GlobalTransform::from(gallery_pose * geometry.bar_pose());
            let obstacles = [
                unit_quad_corners(&surface_global),
                unit_quad_corners(&bar_global),
            ];
            let pose = popout_card_pose(
                Some((&camera, Some(&perspective))),
                &obstacles,
                half_extents,
                BillboardFacingAxis::All,
                BILLBOARD_WORLD_SIZE,
            );
            let scaled_half = half_extents * pose.scale.x;
            for corner in billboard_view_corners(pose.translation, pose.rotation, scaled_half) {
                let ray_dir = (corner - camera.translation).normalize();
                let card_t = corner.distance(camera.translation);
                for (part_name, part) in [("surface", &surface_global), ("bar", &bar_global)] {
                    if let Some((gallery_t, _)) =
                        ray_rect_hit(camera.translation, ray_dir, part, Vec2::splat(0.5))
                    {
                        assert!(
                            card_t < gallery_t,
                            "{label}: card corner {corner:?} occluded by gallery {part_name} (card_t={card_t}, gallery_t={gallery_t})"
                        );
                    }
                }
                let cam_local = camera.rotation.inverse() * (corner - camera.translation);
                let depth = -cam_local.z;
                assert!(
                    depth > perspective.near,
                    "{label}: corner clipped near plane: depth={depth}, near={}",
                    perspective.near
                );
                let ndc_x = cam_local.x / (depth * tan_x);
                let ndc_y = cam_local.y / (depth * tan_y);
                assert!(
                    ndc_x.abs() <= 0.85 && ndc_y.abs() <= 0.85,
                    "{label}: corner projected out of focused viewport: ({ndc_x}, {ndc_y})"
                );
            }
            // Verify the return button center (including its exact front z offset) stays
            // strictly past the near plane, unoccluded by both surface and bar, and in frame.
            let button_world = pose.transform_point(
                card_return_button_center(half_extents, BILLBOARD_WORLD_SIZE).extend(
                    card_return_arrow_local_z(half_extents, BILLBOARD_WORLD_SIZE),
                ),
            );
            let btn_ray_dir = (button_world - camera.translation).normalize();
            let btn_t = button_world.distance(camera.translation);
            for (part_name, part) in [("surface", &surface_global), ("bar", &bar_global)] {
                if let Some((gallery_t, _)) =
                    ray_rect_hit(camera.translation, btn_ray_dir, part, Vec2::splat(0.5))
                {
                    assert!(
                        btn_t < gallery_t,
                        "{label}: return button occluded by gallery {part_name} (btn_t={btn_t}, gallery_t={gallery_t})"
                    );
                }
            }
            let btn_cam = camera.rotation.inverse() * (button_world - camera.translation);
            let btn_depth = -btn_cam.z;
            assert!(
                btn_depth > perspective.near,
                "{label}: return button clipped near plane: btn_depth={btn_depth}, near={}",
                perspective.near
            );
            let btn_ndc = Vec2::new(
                btn_cam.x / (btn_depth * tan_x),
                btn_cam.y / (btn_depth * tan_y),
            );
            assert!(
                btn_ndc.x.abs() <= 0.85 && btn_ndc.y.abs() <= 0.85,
                "{label}: return button projected offscreen at {btn_ndc:?}"
            );
        }
    }

    #[test]
    fn successive_popouts_stack_monotonically_across_aspects_and_near_galleries() {
        let perspective = PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            ..default()
        };
        let tan_y = (perspective.fov * 0.5).tan();
        let tan_x = tan_y * perspective.aspect_ratio;
        let square_half = content_half_extents(None, BILLBOARD_WORLD_SIZE);
        let landscape_half =
            content_half_extents(Some(UVec2::new(1920, 1080)), BILLBOARD_WORLD_SIZE);
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);

        // 1. Stationary stack of 20 cards with no gallery: strictly monotonic
        // front-to-back ordering and exact focused framing.
        let camera = Transform::from_xyz(0.0, 0.0, 10.0);
        let mut obstacles = Vec::new();
        let mut prev_depth = f32::INFINITY;
        for index in 0..20 {
            let pose = popout_card_pose(
                Some((&camera, Some(&perspective))),
                &obstacles,
                square_half,
                BillboardFacingAxis::All,
                BILLBOARD_WORLD_SIZE,
            );
            let depth = (pose.translation - camera.translation).dot(*camera.forward());
            assert!(
                depth < prev_depth - 1e-3 && depth > perspective.near,
                "card {index} must land strictly in front of previous ({prev_depth}): got {depth}"
            );
            for corner in
                billboard_view_corners(pose.translation, pose.rotation, square_half * pose.scale.x)
            {
                let c = camera.rotation.inverse() * (corner - camera.translation);
                let ndc_x = c.x / (-c.z * tan_x);
                let ndc_y = c.y / (-c.z * tan_y);
                assert!(
                    ndc_x.abs() <= 0.85 && ndc_y.abs() <= 0.85,
                    "stacked card {index} drifted outside focused framing: ({ndc_x}, {ndc_y})"
                );
            }
            obstacles.push(card_front_quad(
                &pose,
                square_half,
                BILLBOARD_WORLD_SIZE,
                camera.translation,
            ));
            prev_depth = depth;
        }

        // 2. Mixed-aspect stationary pop-outs (16:9 landscape first, then 1:1 square):
        // newer square card must land strictly in front of earlier landscape card
        // with its return button unoccluded.
        let landscape_pose = popout_card_pose(
            Some((&camera, Some(&perspective))),
            &[],
            landscape_half,
            BillboardFacingAxis::All,
            BILLBOARD_WORLD_SIZE,
        );
        let landscape_quad = card_front_quad(
            &landscape_pose,
            landscape_half,
            BILLBOARD_WORLD_SIZE,
            camera.translation,
        );
        let square_pose = popout_card_pose(
            Some((&camera, Some(&perspective))),
            &[landscape_quad],
            square_half,
            BillboardFacingAxis::All,
            BILLBOARD_WORLD_SIZE,
        );
        let landscape_depth =
            (landscape_pose.translation - camera.translation).dot(*camera.forward());
        let square_depth = (square_pose.translation - camera.translation).dot(*camera.forward());
        assert!(
            square_depth < landscape_depth - 1e-3,
            "newer square pop-out must sit strictly in front of earlier landscape pop-out: square={square_depth}, landscape={landscape_depth}"
        );

        // 3. Very close galleries at 0.12u (15 cards), 0.13u (16 alternating
        // square & landscape cards), and 0.19u (4 cards): every stacked card
        // stays strictly in front of both the near plane AND every previous card.
        for (label, gallery_dist, count, alternate_aspects) in [
            ("0.12u same-aspect stack", 0.12_f32, 15_usize, false),
            (
                "0.13u alternating square/landscape stack",
                0.13_f32,
                16_usize,
                true,
            ),
            ("0.19u stack", 0.19_f32, 4_usize, false),
        ] {
            let close_cam = Transform::from_xyz(0.0, 0.0, gallery_dist);
            let close_gallery = GlobalTransform::from(
                Transform::from_xyz(0.0, -geometry.bar_drop, 0.0) * geometry.content_pose(),
            );
            let mut close_obstacles = vec![unit_quad_corners(&close_gallery)];
            let mut last_front = gallery_dist;
            for index in 0..count {
                let half = if alternate_aspects && index % 2 == 1 {
                    landscape_half
                } else {
                    square_half
                };
                let pose = popout_card_pose(
                    Some((&close_cam, Some(&perspective))),
                    &close_obstacles,
                    half,
                    BillboardFacingAxis::All,
                    BILLBOARD_WORLD_SIZE,
                );
                let depth = (pose.translation - close_cam.translation).dot(*close_cam.forward());
                let arrow_z = card_return_arrow_local_z(half, BILLBOARD_WORLD_SIZE) * pose.scale.z;
                let front_depth = depth - arrow_z;
                assert!(
                    front_depth > perspective.near && depth < last_front,
                    "{label} card {index}: expected near ({}) < front ({front_depth}) <= center ({depth}) < prev_front ({last_front})",
                    perspective.near
                );
                close_obstacles.push(card_front_quad(
                    &pose,
                    half,
                    BILLBOARD_WORLD_SIZE,
                    close_cam.translation,
                ));
                last_front = front_depth;
            }
        }

        // 4. Tilted Y-locked cards at a 30 deg downward camera pitch against a
        // 0.12u parallel gallery: both cards fit strictly inside (near, 0.12u)
        // with Card 2 strictly in front of Card 1 and inside focused NDC.
        {
            let pitch_cam = Transform::from_xyz(0.0, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_x(-30.0_f32.to_radians()));
            let gallery_center = *pitch_cam.forward() * 0.12;
            let tilted_gallery = GlobalTransform::from(
                Transform::from_translation(gallery_center).with_rotation(pitch_cam.rotation)
                    * Transform::from_scale(geometry.content.extend(1.0)),
            );
            let mut pitch_obstacles = vec![unit_quad_corners(&tilted_gallery)];
            let mut prev_min_depth = 0.12_f32;
            for index in 0..2 {
                let pose = popout_card_pose(
                    Some((&pitch_cam, Some(&perspective))),
                    &pitch_obstacles,
                    square_half,
                    BillboardFacingAxis::Y,
                    BILLBOARD_WORLD_SIZE,
                );
                let forward = *pitch_cam.forward();
                let mut card_min = f32::INFINITY;
                let mut card_max = f32::NEG_INFINITY;
                for corner in billboard_view_corners(
                    pose.translation,
                    pose.rotation,
                    square_half * pose.scale.x,
                ) {
                    let d = (corner - pitch_cam.translation).dot(forward);
                    card_min = card_min.min(d);
                    card_max = card_max.max(d);
                    let c = pitch_cam.rotation.inverse() * (corner - pitch_cam.translation);
                    let ndc_x = c.x / (-c.z * tan_x);
                    let ndc_y = c.y / (-c.z * tan_y);
                    assert!(
                        ndc_x.abs() <= 0.85 && ndc_y.abs() <= 0.85,
                        "pitched Y-locked card {index} escaped NDC: ({ndc_x}, {ndc_y})"
                    );
                }
                let arrow_world = pose.transform_point(
                    card_return_button_center(square_half, BILLBOARD_WORLD_SIZE)
                        .extend(card_return_arrow_local_z(square_half, BILLBOARD_WORLD_SIZE)),
                );
                let arrow_depth = (arrow_world - pitch_cam.translation).dot(forward);
                card_min = card_min.min(arrow_depth);
                assert!(
                    card_min > perspective.near && card_max < prev_min_depth,
                    "pitched Y-locked card {index} violated ({}, {prev_min_depth}): [{card_min}, {card_max}]",
                    perspective.near
                );
                pitch_obstacles.push(card_front_quad(
                    &pose,
                    square_half,
                    BILLBOARD_WORLD_SIZE,
                    pitch_cam.translation,
                ));
                prev_min_depth = card_min;
            }
        }

        // 4b. Continuity check across the thin-slab / full-frustum boundary for
        // a 30 deg downward-pitched Y-locked square card: tiny obstacle steps
        // across 0.12u..0.20u produce smooth scale changes with zero jump.
        {
            let pitch_cam = Transform::from_xyz(0.0, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_x(-30.0_f32.to_radians()));
            let mut prev_scale: Option<f32> = None;
            for step in 0..=80 {
                let dist = 0.12 + step as f32 * 0.001;
                let gallery_center = *pitch_cam.forward() * dist;
                let g = GlobalTransform::from(
                    Transform::from_translation(gallery_center).with_rotation(pitch_cam.rotation)
                        * Transform::from_scale(geometry.content.extend(1.0)),
                );
                let pose = popout_card_pose(
                    Some((&pitch_cam, Some(&perspective))),
                    &[unit_quad_corners(&g)],
                    square_half,
                    BillboardFacingAxis::Y,
                    BILLBOARD_WORLD_SIZE,
                );
                if let Some(prev) = prev_scale {
                    let ratio = pose.scale.x / prev;
                    assert!(
                        (0.95..=1.10).contains(&ratio),
                        "scale jumped discontinuously at dist={dist}: prev={prev}, next={} (ratio={ratio})",
                        pose.scale.x
                    );
                }
                prev_scale = Some(pose.scale.x);
            }
        }

        // 5. End-to-end ECS check: two commands in one frame separate front-to-back,
        // and turning the camera 20 deg on the spawn frame uses the older card's
        // updated current-frame facing rotation so the new return arrow stays in front.
        let mut app = lifecycle_app();
        app.update();
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel
                .world_commands
                .push_back(DiscoverWorldCommand::SpawnBillboard {
                    digest: "dig-a".into(),
                    tile_rect,
                    bucket: 256,
                });
            panel
                .world_commands
                .push_back(DiscoverWorldCommand::SpawnBillboard {
                    digest: "dig-b".into(),
                    tile_rect,
                    bucket: 256,
                });
        }
        app.update();
        let card_a = card_entity(&mut app, "dig-a").expect("card a");
        let card_b = card_entity(&mut app, "dig-b").expect("card b");
        let z_a = app.world().get::<Transform>(card_a).unwrap().translation.z;
        let z_b = app.world().get::<Transform>(card_b).unwrap().translation.z;
        assert!(
            z_b > z_a + 1e-3,
            "second stationary pop-out must layer cleanly in front of first: z_a={z_a}, z_b={z_b}"
        );

        // Turn camera 20 deg and spawn a third card on the exact same frame;
        // require the return-arrow ray to intersect the older card's rendered
        // surface and verify the new arrow stands strictly closer.
        {
            let world = app.world_mut();
            let mut cams = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut cam = cams.single_mut(world).unwrap();
            cam.rotation = Quat::from_rotation_y(20.0_f32.to_radians());
            world.resource_mut::<Panel>().world_commands.push_back(
                DiscoverWorldCommand::SpawnBillboard {
                    digest: "dig-c".into(),
                    tile_rect,
                    bucket: 256,
                },
            );
        }
        app.update();
        let card_c = card_entity(&mut app, "dig-c").expect("card c");
        let cam_pose = {
            let world = app.world_mut();
            *world
                .query_filtered::<&Transform, With<FlyCamera>>()
                .single(world)
                .unwrap()
        };
        let pose_b = *app.world().get::<Transform>(card_b).unwrap();
        let pose_c = *app.world().get::<Transform>(card_c).unwrap();
        let btn_c = pose_c.transform_point(
            card_return_button_center(square_half, BILLBOARD_WORLD_SIZE)
                .extend(card_return_arrow_local_z(square_half, BILLBOARD_WORLD_SIZE)),
        );
        let btn_dir = (btn_c - cam_pose.translation).normalize();
        let btn_t = btn_c.distance(cam_pose.translation);
        let surface_b =
            GlobalTransform::from(pose_b * Transform::from_scale((square_half * 2.0).extend(1.0)));
        let (hit_b, _) = ray_rect_hit(cam_pose.translation, btn_dir, &surface_b, Vec2::splat(0.5))
            .expect(
                "20 deg turn fixture must aim new return arrow ray across older card's surface",
            );
        assert!(
            btn_t < hit_b,
            "after 20 deg camera turn, newer card's return arrow ({btn_t}) must stand in front of older card's rendered surface ({hit_b})"
        );
    }

    #[test]
    fn return_arrow_uses_perspective_projection_and_handles_closed_discover() {
        let mut app = lifecycle_app();
        app.update();
        let gallery_entity = gallery_entity(&mut app).expect("gallery spawned");
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "dig-arrow".into(),
                tile_rect,
                bucket: 256,
            });
        app.update();
        let card = card_entity(&mut app, "dig-arrow").expect("card spawned");

        let arrow_direction = |app: &mut App| -> Vec2 {
            let world = app.world_mut();
            let mut arrows = world.query_filtered::<&Transform, With<DiscoverCardReturnArrow>>();
            let rot = arrows.single(world).expect("return arrow").rotation;
            (rot * Vec3::X).truncate().normalize()
        };

        // Perspective check: button sits at x ≈ 2.0, depth 7 from camera (x/d = +0.29),
        // while gallery sits further away at x = 3.0, depth 14 (x/d = +0.21 < +0.29).
        // On screen the gallery appears to the LEFT of the button, so the arrow must point left (-X).
        let camera_pose = Transform::from_xyz(0.0, 0.0, 10.0);
        let card_pose = Transform::from_xyz(0.0, 0.0, 3.0);
        let button_center = Vec2::new(2.08, 2.08);
        let angle = return_arrow_angle(
            &card_pose,
            button_center,
            Some(Vec3::new(3.0, 0.0, -4.0)),
            Some(&camera_pose),
        );
        let dir = Vec2::new(angle.cos(), angle.sin());
        assert!(
            dir.x < -0.1,
            "perspective arrow must point left when deeper gallery projects left of button, got {dir:?}"
        );

        // Steeply pitched camera + Y-axis-locked card (60 deg and 75 deg downward):
        // the projected screen-space arrow tip must aim within < 1 deg of the target.
        for (pitch_deg, screen_offset) in [
            (60.0_f32, Vec2::new(0.25, 0.25)),
            (75.0_f32, Vec2::new(0.0, 0.30)),
        ] {
            let pitched_cam = Transform::from_xyz(0.0, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_x(-pitch_deg.to_radians()));
            let card_pos = *pitched_cam.forward() * 10.0;
            let card_rot = billboard_rotation(
                -*pitched_cam.forward(),
                pitched_cam.rotation * Vec3::Z,
                pitched_cam.rotation * Vec3::Y,
                BillboardFacingAxis::Y,
            );
            let tilted_card = Transform::from_translation(card_pos).with_rotation(card_rot);
            let btn_local = Vec2::new(1.8, 1.8);
            let btn_world = tilted_card.transform_point(btn_local.extend(0.0));
            let inv_cam = pitched_cam.rotation.inverse();
            let b_cam = inv_cam * (btn_world - pitched_cam.translation);
            let b_proj = Vec2::new(b_cam.x / -b_cam.z, b_cam.y / -b_cam.z);
            let target_proj = b_proj + screen_offset;
            let target_depth = 12.0_f32;
            let target_world = pitched_cam.translation
                + pitched_cam.rotation
                    * Vec3::new(
                        target_proj.x * target_depth,
                        target_proj.y * target_depth,
                        -target_depth,
                    );
            let angle = return_arrow_angle(
                &tilted_card,
                btn_local,
                Some(target_world),
                Some(&pitched_cam),
            );
            let eps = 1e-3;
            let tip_world = tilted_card.transform_point(
                (btn_local + Vec2::new(angle.cos(), angle.sin()) * eps).extend(0.0),
            );
            let tip_cam = inv_cam * (tip_world - pitched_cam.translation);
            let tip_proj = Vec2::new(tip_cam.x / -tip_cam.z, tip_cam.y / -tip_cam.z);
            let actual_dir = (tip_proj - b_proj).normalize();
            let expected_dir = screen_offset.normalize();
            let angle_err_deg = actual_dir
                .dot(expected_dir)
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            assert!(
                angle_err_deg < 1.0,
                "pitched ({pitch_deg} deg) Y-locked arrow missed target by {angle_err_deg:.2} deg (actual={actual_dir:?}, expected={expected_dir:?})"
            );
        }

        // Move the gallery to the RIGHT of the card -> arrow points right (+X).
        *app.world_mut()
            .get_mut::<Transform>(gallery_entity)
            .unwrap() = Transform::from_xyz(30.0, 0.0, 0.0);
        app.world_mut()
            .get_mut::<Transform>(card)
            .unwrap()
            .translation = Vec3::new(0.0, 0.0, 4.0);
        app.update();
        let right_dir = arrow_direction(&mut app);
        assert!(
            right_dir.x > 0.9,
            "gallery to the right must aim arrow +X, got {right_dir:?}"
        );

        // Move the gallery to the LEFT of the card -> arrow points left (-X).
        *app.world_mut()
            .get_mut::<Transform>(gallery_entity)
            .unwrap() = Transform::from_xyz(-30.0, 0.0, 0.0);
        app.update();
        let left_dir = arrow_direction(&mut app);
        assert!(
            left_dir.x < -0.9,
            "gallery to the left must aim arrow -X, got {left_dir:?}"
        );

        // Move the gallery BELOW the card -> arrow points down (-Y).
        *app.world_mut()
            .get_mut::<Transform>(gallery_entity)
            .unwrap() = Transform::from_xyz(0.0, -30.0, 0.0);
        app.update();
        let down_dir = arrow_direction(&mut app);
        assert!(
            down_dir.y < -0.9,
            "gallery below must aim arrow -Y, got {down_dir:?}"
        );

        // Move the gallery ABOVE the card -> arrow points up (+Y).
        *app.world_mut()
            .get_mut::<Transform>(gallery_entity)
            .unwrap() = Transform::from_xyz(0.0, 30.0, 0.0);
        app.update();
        let up_dir = arrow_direction(&mut app);
        assert!(
            up_dir.y > 0.9,
            "gallery above must aim arrow +Y, got {up_dir:?}"
        );

        // Closing Discover rests the arrow at its neutral angle and shrinks the
        // card cleanly in place when dismissed instead of flying to a ghost panel.
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        app.update();
        let expected_neutral = Vec2::new(
            CARD_RETURN_FALLBACK_ANGLE.cos(),
            CARD_RETURN_FALLBACK_ANGLE.sin(),
        );
        assert!(
            arrow_direction(&mut app).abs_diff_eq(expected_neutral, 1e-3),
            "closed Discover must rest arrow at neutral angle"
        );
        let pos_before = app.world().get::<Transform>(card).unwrap().translation;
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Minimize {
                digest: "dig-arrow".into(),
                tile_rect,
            });
        app.update();
        let during = *app.world().get::<Transform>(card).unwrap();
        assert!(
            during.translation.abs_diff_eq(pos_before, 1e-4),
            "dismissing with Discover closed must shrink in place, moved {:?} -> {:?}",
            pos_before,
            during.translation
        );
        assert!(during.scale.x < 1.0);
    }

    #[test]
    fn camera_missing_and_gallery_close_keep_world_cards_consistent() {
        let mut app = lifecycle_app();
        app.update();
        let tile_rect = Rect::from_center_size(Vec2::new(800.0, 450.0), Vec2::splat(176.0));
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "dig-keep".into(),
                tile_rect,
                bucket: 256,
            });
        app.update();
        assert!(card_entity(&mut app, "dig-keep").is_some());
        assert!(app
            .world()
            .resource::<Panel>()
            .world_cards
            .contains("dig-keep"));

        // Closing the gallery despawns its billboard but keeps the world card
        // and its icon state; reopening the gallery restores the billboard.
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        app.update();
        assert!(gallery_entity(&mut app).is_none());
        assert!(card_entity(&mut app, "dig-keep").is_some());
        assert!(app
            .world()
            .resource::<Panel>()
            .world_cards
            .contains("dig-keep"));
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.update();
        assert!(gallery_entity(&mut app).is_some());
        assert!(card_entity(&mut app, "dig-keep").is_some());
        assert!(app
            .world()
            .resource::<Panel>()
            .world_cards
            .contains("dig-keep"));

        // With no camera the world command still spawns a fallback billboard.
        {
            let world = app.world_mut();
            let cameras: Vec<Entity> = world
                .query_filtered::<Entity, With<FlyCamera>>()
                .iter(world)
                .collect();
            for camera in cameras {
                world.despawn(camera);
            }
            let mut panel = world.resource_mut::<Panel>();
            panel
                .world_commands
                .push_back(DiscoverWorldCommand::SpawnBillboard {
                    digest: "dig-nocam".into(),
                    tile_rect,
                    bucket: 256,
                });
        }
        app.update();
        let fallback = card_entity(&mut app, "dig-nocam").expect("fallback card");
        let half_extents = content_half_extents(None, BILLBOARD_WORLD_SIZE);
        let fallback_pose = popout_card_pose(
            None,
            &[],
            half_extents,
            BillboardFacingAxis::All,
            BILLBOARD_WORLD_SIZE,
        );
        assert!(app
            .world()
            .get::<Transform>(fallback)
            .unwrap()
            .translation
            .abs_diff_eq(fallback_pose.translation, 1e-4));
        assert!(app
            .world()
            .resource::<Panel>()
            .world_cards
            .contains("dig-nocam"));
    }

    #[test]
    fn uv_mapping_roundtrips_billboard_corners_and_return_button_fits_picture_bounds() {
        let logical = DISCOVER_UI_LOGICAL_SIZE.as_vec2();
        let world_size = BILLBOARD_WORLD_SIZE;
        let cases = [
            (Vec2::new(-0.5, 0.5), Vec2::new(0.0, 0.0)),
            (Vec2::new(0.5, 0.5), Vec2::new(logical.x, 0.0)),
            (Vec2::new(-0.5, -0.5), Vec2::new(0.0, logical.y)),
            (Vec2::new(0.5, -0.5), logical),
            (Vec2::ZERO, logical * 0.5),
        ];
        for (local, expected) in cases {
            let cursor = gallery_surface_local_to_ui_cursor(local, logical);
            assert!(
                cursor.abs_diff_eq(expected, 1e-3),
                "{local:?} -> {cursor:?}, expected {expected:?}"
            );
        }
        assert_eq!(
            gallery_surface_local_to_ui_cursor(Vec2::new(-1.5, 1.5), logical),
            Vec2::ZERO
        );

        // Return button stays anchored inside actual picture bounds for square,
        // portrait, and landscape billboards, and uses a circular hit test.
        for source in [
            Some(UVec2::new(1000, 1000)),
            Some(UVec2::new(600, 1600)),
            Some(UVec2::new(1600, 600)),
        ] {
            let half = content_half_extents(source, world_size);
            let bounds = Rect::from_center_size(Vec2::ZERO, half * 2.0);
            let center = card_return_button_center(half, world_size);
            let radius = card_return_button_size(half, world_size) * 0.5;
            let button = Rect::from_center_size(center, Vec2::splat(radius * 2.0));
            assert!(
                bounds.contains(button.min) && bounds.contains(button.max),
                "button {button:?} must stay inside picture bounds {bounds:?} for {source:?}"
            );
            assert!(card_return_button_contains(half, world_size, center));
            assert!(
                !card_return_button_contains(half, world_size, button.min),
                "transparent corner of bounding square must not register as circular button hit"
            );
            assert!(!card_return_button_contains(half, world_size, Vec2::ZERO));
        }
    }

    #[test]
    fn slot_pose_puts_a_card_on_the_gallery_plane_at_its_tile_slot() {
        let gallery = Transform::from_xyz(3.0, 2.0, -4.0)
            .with_rotation(Quat::from_rotation_y(0.4))
            .with_scale(Vec3::ONE);
        let size = DISCOVER_UI_LOGICAL_SIZE;
        let geometry = gallery_geometry(size, BILLBOARD_WORLD_SIZE);
        let logical = size.as_vec2();
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        let pose = slot_pose(&gallery, size, tile_rect, BILLBOARD_WORLD_SIZE);
        let local = Vec3::new(
            (tile_rect.center().x / logical.x - 0.5) * geometry.content.x,
            geometry.bar_drop + (0.5 - tile_rect.center().y / logical.y) * geometry.content.y,
            0.0,
        );
        let expected_center = gallery.transform_point(local);
        assert!(pose.translation.abs_diff_eq(expected_center, 1e-4));
        assert!(pose.rotation.abs_diff_eq(gallery.rotation, 1e-4));
        let expected_scale = (176.0 / 1600.0) * GALLERY_SCALE;
        assert!((pose.scale.x - expected_scale).abs() < 1e-4);
    }

    #[test]
    fn pointer_ray_maps_to_ui_cursor_highlights_chrome_and_return_arrow_queues_minimize() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<DiscoverWorldAssets>()
            .init_resource::<DiscoverGalleryBarHover>()
            .init_resource::<DiscoverCardReturnHover>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<RenderResolutionSettings>()
            .add_systems(
                Update,
                (route_discover_pointer, style_discover_chrome).chain(),
            );
        let theme = HudTheme::default();
        let bar_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(Handle::default(), Color::WHITE));
        let bar_hovered_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(Handle::default(), Color::WHITE));
        let return_badge_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(
                Handle::default(),
                return_badge_idle_color(&theme),
            ));
        let return_badge_hovered_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(
                Handle::default(),
                return_badge_hover_color(&theme),
            ));
        let return_ring_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(
                Handle::default(),
                return_ring_idle_color(&theme),
            ));
        let return_ring_hovered_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(
                Handle::default(),
                return_ring_hover_color(&theme),
            ));
        {
            let mut assets = app.world_mut().resource_mut::<DiscoverWorldAssets>();
            assets.bar_material = Some(bar_mat.clone());
            assets.bar_hovered_material = Some(bar_hovered_mat.clone());
            assets.return_badge_material = Some(return_badge_mat.clone());
            assets.return_badge_hovered_material = Some(return_badge_hovered_mat.clone());
            assets.return_ring_material = Some(return_ring_mat.clone());
            assets.return_ring_hovered_material = Some(return_ring_hovered_mat.clone());
        }
        let mut window = Window {
            resolution: WindowResolution::new(800, 600),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        app.world_mut().spawn((window, PrimaryWindow));
        let camera_pose = Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y);
        let projection = Projection::Perspective(PerspectiveProjection::default());
        let mut camera_component = Camera::default();
        camera_component.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(800, 600),
            scale_factor: 1.0,
        });
        camera_component.computed.clip_from_view = projection.get_clip_from_view();
        let camera = app
            .world_mut()
            .spawn((
                camera_component,
                projection,
                camera_pose,
                GlobalTransform::from(camera_pose),
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.0025,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
            ))
            .id();
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let root_pose = Transform::from_xyz(0.0, -geometry.bar_drop, 0.0);
        let surface_global = GlobalTransform::from(root_pose * geometry.content_pose());
        let bar_global = GlobalTransform::from(root_pose * geometry.bar_pose());
        app.world_mut().spawn((
            DiscoverGallerySurface,
            root_pose * geometry.content_pose(),
            surface_global,
            InheritedVisibility::VISIBLE,
        ));
        let bar_entity = app
            .world_mut()
            .spawn((
                DiscoverGalleryBar,
                MeshMaterial3d(bar_mat.clone()),
                root_pose * geometry.bar_pose(),
                bar_global,
                InheritedVisibility::VISIBLE,
            ))
            .id();
        {
            let mut world = app.world_mut().resource_mut::<DiscoverInWorld>();
            world.enabled = true;
            world.camera = Some(camera);
            world.size = DISCOVER_UI_LOGICAL_SIZE;
        }
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.update();
        {
            let pointer = app.world().resource::<DiscoverUiPointer>();
            assert!(pointer.cursor.is_some());
            let cursor = pointer.cursor.unwrap();
            assert!(
                cursor.abs_diff_eq(Vec2::new(800.0, 450.0), 1.0),
                "center ray maps to UI center, got {cursor:?}"
            );
            assert!(!pointer.over_ui && !pointer.ui_click);
            assert!(!app.world().resource::<DiscoverGalleryBarHover>().hovered);
            assert_eq!(
                app.world()
                    .get::<MeshMaterial3d<StandardMaterial>>(bar_entity)
                    .unwrap()
                    .0,
                bar_mat
            );
        }

        // Aiming at the drag bar highlights it and leaves the pointer to the world.
        let bar_screen = app
            .world()
            .get::<Camera>(camera)
            .unwrap()
            .world_to_viewport(
                &GlobalTransform::from(camera_pose),
                bar_global.translation(),
            )
            .expect("bar projects onto screen");
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(bar_screen));
        }
        app.update();
        {
            let world = app.world();
            let pointer = world.resource::<DiscoverUiPointer>();
            assert!(pointer.cursor.is_none());
            assert!(!pointer.over_ui && !pointer.ui_click);
            assert!(world.resource::<DiscoverGalleryBarHover>().hovered);
            assert_eq!(
                world
                    .get::<MeshMaterial3d<StandardMaterial>>(bar_entity)
                    .unwrap()
                    .0,
                bar_hovered_mat
            );
        }
        // Reset cursor back to center for card occlusion checks below.
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        }

        // A full-scale portrait world card in front of the gallery wins the ray;
        // hovering highlights its return badge and clicking queues Minimize.
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        let card_half = Vec2::new(0.25, 0.5) * BILLBOARD_WORLD_SIZE;
        let card_bounds = Rect::from_center_size(Vec2::ZERO, card_half * 2.0);
        let card_transform = Transform::from_xyz(0.0, 0.0, 3.0);
        let card_global = GlobalTransform::from(card_transform);
        let card_entity = app
            .world_mut()
            .spawn((
                DiscoverWorldCard {
                    digest: "dig-icon".into(),
                    material: Handle::default(),
                    tile_rect,
                    half_extents: card_half,
                    world_size: BILLBOARD_WORLD_SIZE,
                    rest_scale: 1.0,
                    has_original: false,
                    requested_hq_fallback: false,
                    displayed_side: 0,
                },
                Placeable {
                    bounds: card_bounds,
                    grab: card_bounds,
                },
                card_transform,
                card_global,
                InheritedVisibility::VISIBLE,
            ))
            .id();
        let button_base_size = card_return_button_size(card_half, BILLBOARD_WORLD_SIZE);
        let badge_entity = app
            .world_mut()
            .spawn((
                DiscoverCardReturnBadge {
                    card: card_entity,
                    base_size: button_base_size,
                },
                Transform::from_scale(Vec3::splat(button_base_size)),
                MeshMaterial3d(return_badge_mat.clone()),
            ))
            .id();
        let ring_entity = app
            .world_mut()
            .spawn((
                DiscoverCardReturnRing { card: card_entity },
                MeshMaterial3d(return_ring_mat.clone()),
            ))
            .id();
        let empty_margin =
            card_global.transform_point(Vec3::new(BILLBOARD_WORLD_SIZE * 0.4, 0.0, 0.0));
        let screen = app
            .world()
            .get::<Camera>(camera)
            .unwrap()
            .world_to_viewport(&GlobalTransform::from(camera_pose), empty_margin)
            .unwrap();
        let world = app.world_mut();
        world
            .query_filtered::<&mut Window, With<PrimaryWindow>>()
            .single_mut(world)
            .unwrap()
            .set_cursor_position(Some(screen));
        app.update();
        assert!(
            app.world().resource::<DiscoverUiPointer>().cursor.is_some(),
            "empty space beside a portrait card must not block the gallery"
        );
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(badge_entity)
                .unwrap()
                .0,
            return_badge_mat
        );
        let button_center = card_return_button_center(card_half, BILLBOARD_WORLD_SIZE);
        let icon_world = card_global.transform_point(button_center.extend(0.0));
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        let icon_screen = app
            .world()
            .get::<Camera>(camera)
            .unwrap()
            .world_to_viewport(&GlobalTransform::from(camera_pose), icon_world)
            .expect("icon projects onto screen");
        {
            let world = app.world_mut();
            let window_entity = world
                .query_filtered::<Entity, With<PrimaryWindow>>()
                .single(world)
                .unwrap();
            {
                let mut windows = world.query_filtered::<&mut Window, With<PrimaryWindow>>();
                windows
                    .single_mut(world)
                    .unwrap()
                    .set_cursor_position(Some(icon_screen));
            }
            world.write_message(MouseButtonInput {
                button: Pointer::Left,
                state: ButtonState::Pressed,
                window: window_entity,
            });
        }
        app.update();
        {
            let world = app.world();
            let pointer = world.resource::<DiscoverUiPointer>();
            assert!(pointer.ui_click && pointer.over_ui);
            assert!(pointer.cursor.is_none());
            assert_eq!(
                world.resource::<DiscoverCardReturnHover>().hovered,
                Some(card_entity)
            );
            assert!(
                world.resource::<DiscoverCardReturnHover>().anchor.is_some(),
                "hovering return button records viewport anchor for floating tooltip"
            );
            assert_eq!(
                world
                    .get::<MeshMaterial3d<StandardMaterial>>(badge_entity)
                    .unwrap()
                    .0,
                return_badge_hovered_mat
            );
            assert_eq!(
                world
                    .get::<MeshMaterial3d<StandardMaterial>>(ring_entity)
                    .unwrap()
                    .0,
                return_ring_hovered_mat
            );
            assert!(
                world.get::<Transform>(badge_entity).unwrap().scale.x > button_base_size * 1.05,
                "hovering return button scales badge slightly upward"
            );
            let panel = world.resource::<Panel>();
            assert!(
                matches!(
                    panel.world_commands.back(),
                    Some(DiscoverWorldCommand::Minimize { digest, tile_rect: rect })
                        if digest == "dig-icon" && *rect == tile_rect
                ),
                "return arrow click queues minimize: {:?}",
                panel.world_commands
            );
        }

        // Clicking the card's image area leaves the pointer to the world.
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .clear();
        {
            let world = app.world_mut();
            let mut windows = world.query_filtered::<&mut Window, With<PrimaryWindow>>();
            windows
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        }
        app.update();
        {
            let pointer = app.world().resource::<DiscoverUiPointer>();
            assert!(pointer.cursor.is_none());
            assert!(!pointer.ui_click && !pointer.over_ui);
            assert!(app.world().resource::<Panel>().world_commands.is_empty());
        }
    }

    #[test]
    fn discover_pointer_respects_live_window_billboard_and_gizmo_depth_order() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .init_resource::<DiscoverGalleryBarHover>()
            .init_resource::<DiscoverCardReturnHover>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<RenderResolutionSettings>()
            .init_resource::<TranslateGizmo>()
            .init_resource::<SelectionState>()
            .init_resource::<spatial_viewer_ui::UiInputCapture>()
            .add_systems(
                Update,
                (
                    route_discover_pointer,
                    spatial_viewer_ui::update_ui_input_capture,
                )
                    .chain(),
            );

        let mut window = Window {
            resolution: WindowResolution::new(800, 600),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        app.world_mut().spawn((window, PrimaryWindow));
        let camera_pose = Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y);
        let projection = Projection::Perspective(PerspectiveProjection::default());
        let mut camera_component = Camera::default();
        camera_component.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(800, 600),
            scale_factor: 1.0,
        });
        camera_component.computed.clip_from_view = projection.get_clip_from_view();
        let camera = app
            .world_mut()
            .spawn((
                camera_component,
                projection,
                camera_pose,
                GlobalTransform::from(camera_pose),
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.0025,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
            ))
            .id();

        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let root_pose = Transform::from_xyz(0.0, -geometry.bar_drop, 0.0);
        let bar_global = GlobalTransform::from(root_pose * geometry.bar_pose());
        app.world_mut().spawn((
            DiscoverGallerySurface,
            root_pose * geometry.content_pose(),
            GlobalTransform::from(root_pose * geometry.content_pose()),
            InheritedVisibility::VISIBLE,
        ));
        app.world_mut().spawn((
            DiscoverGalleryBar,
            root_pose * geometry.bar_pose(),
            bar_global,
            InheritedVisibility::VISIBLE,
        ));
        {
            let mut world = app.world_mut().resource_mut::<DiscoverInWorld>();
            world.enabled = true;
            world.camera = Some(camera);
            world.size = DISCOVER_UI_LOGICAL_SIZE;
        }
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();

        // 1. LiveWindow BEHIND the Discover drag bar: Discover bar still wins and
        // sets `pointer_over_discover_bar` so LiveWindow routing yields.
        let bar_screen = app
            .world()
            .get::<Camera>(camera)
            .unwrap()
            .world_to_viewport(
                &GlobalTransform::from(camera_pose),
                bar_global.translation(),
            )
            .expect("bar projects onto screen");
        let fake_live_window = app.world_mut().spawn_empty().id();
        let behind_pose = Transform::from_xyz(0.0, -geometry.bar_drop, -2.0)
            .with_scale(Vec3::new(10.0, 10.0, 1.0));
        let live_content = app
            .world_mut()
            .spawn((
                LiveWindowContent::for_test(fake_live_window),
                behind_pose,
                GlobalTransform::from(behind_pose),
                InheritedVisibility::VISIBLE,
            ))
            .id();
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(bar_screen));
        }
        app.update();
        assert!(app.world().resource::<DiscoverGalleryBarHover>().hovered);
        assert!(app.world().resource::<DiscoverUiPointer>().over_bar);
        assert!(
            app.world()
                .resource::<spatial_viewer_ui::UiInputCapture>()
                .pointer_over_discover_bar
        );

        // 2. Move that LiveWindow IN FRONT of the Discover drag bar: Discover yields.
        let in_front_pose = Transform::from_xyz(0.0, -geometry.bar_drop, 2.0)
            .with_scale(Vec3::new(10.0, 10.0, 1.0));
        app.world_mut()
            .entity_mut(live_content)
            .insert((in_front_pose, GlobalTransform::from(in_front_pose)));
        app.update();
        assert!(!app.world().resource::<DiscoverGalleryBarHover>().hovered);
        assert!(!app.world().resource::<DiscoverUiPointer>().over_bar);
        assert!(
            !app.world()
                .resource::<spatial_viewer_ui::UiInputCapture>()
                .pointer_over_discover_bar
        );

        // 3. Aim at the Discover content center with a LiveWindow in front: yields.
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        }
        app.update();
        assert!(
            app.world().resource::<DiscoverUiPointer>().cursor.is_none(),
            "foreground LiveWindow must occlude Discover surface"
        );

        // 4. Despawn the foreground LiveWindow and place a MediaBillboard in front:
        // Discover surface must yield to the foreground picture.
        app.world_mut().entity_mut(live_content).despawn();
        let picture_pose = Transform::from_xyz(0.0, 0.0, 2.0);
        let picture = app
            .world_mut()
            .spawn((
                MediaBillboard {
                    image_id: 1,
                    point_key: None,
                    primary_rev: 0,
                    settings_key: Arc::from("pic:1"),
                    path: Arc::from("pic.png"),
                    is_video: false,
                    duration_seconds: None,
                    source_size: Some(UVec2::splat(256)),
                    texture_side: 256,
                    surface_assets: BillboardSurfaceAssets {
                        entity: None,
                        texture_handle: None,
                        material_handle: None,
                    },
                },
                picture_pose,
                GlobalTransform::from(picture_pose),
                Visibility::Visible,
            ))
            .id();
        app.update();
        assert!(
            app.world().resource::<DiscoverUiPointer>().cursor.is_none(),
            "foreground MediaBillboard must occlude Discover surface"
        );

        // 5. Remove the foreground picture and show a TranslateGizmo at the gallery
        // center: hovering the gizmo's X arrow yields Discover so the arrow can be grabbed.
        app.world_mut().entity_mut(picture).despawn();
        let gizmo_root = app.world_mut().spawn_empty().id();
        app.world_mut()
            .resource_mut::<TranslateGizmo>()
            .set_for_test(gizmo_root, Vec3::ZERO, 2.0);
        let arrow_screen = app
            .world()
            .get::<Camera>(camera)
            .unwrap()
            .world_to_viewport(
                &GlobalTransform::from(camera_pose),
                Vec3::new(1.2, 0.0, 0.0),
            )
            .expect("gizmo arrow projects onto screen");
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(arrow_screen));
        }
        app.update();
        assert!(
            app.world().resource::<DiscoverUiPointer>().cursor.is_none(),
            "visible TranslateGizmo arrow must win over Discover surface"
        );

        // Aiming away from all gizmo arrows onto the Discover surface works again.
        let panel_corner_screen = app
            .world()
            .get::<Camera>(camera)
            .unwrap()
            .world_to_viewport(
                &GlobalTransform::from(camera_pose),
                Vec3::new(-3.0, 2.0, 0.0),
            )
            .expect("panel surface projects onto screen");
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(panel_corner_screen));
        }
        app.update();
        assert!(
            app.world().resource::<DiscoverUiPointer>().cursor.is_some(),
            "Discover surface remains interactive away from gizmo arrows"
        );

        // 6. Video strip behind the Discover drag bar loses to the bar (setting
        // `pointer_over_discover_bar`), whereas a video strip in front of the
        // bar occludes it so playback controls keep their click.
        let strip_behind =
            Transform::from_xyz(0.0, -geometry.bar_drop, -2.0).with_scale(Vec3::new(6.0, 2.0, 1.0));
        let strip = app
            .world_mut()
            .spawn((
                crate::video_strip::VideoStripPart::PlayPauseButton,
                crate::video_controls::VideoControlsOwner::Billboard(99),
                strip_behind,
                GlobalTransform::from(strip_behind),
                InheritedVisibility::VISIBLE,
            ))
            .id();
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(bar_screen));
        }
        app.update();
        assert!(
            app.world().resource::<DiscoverUiPointer>().over_bar,
            "Discover bar wins over a video strip behind it"
        );
        assert!(
            app.world()
                .resource::<spatial_viewer_ui::UiInputCapture>()
                .pointer_over_discover_bar
        );

        let strip_in_front =
            Transform::from_xyz(0.0, -geometry.bar_drop, 2.0).with_scale(Vec3::new(6.0, 2.0, 1.0));
        app.world_mut()
            .entity_mut(strip)
            .insert((strip_in_front, GlobalTransform::from(strip_in_front)));
        app.update();
        assert!(
            !app.world().resource::<DiscoverUiPointer>().over_bar,
            "foreground video strip occludes the Discover drag bar behind it"
        );
        assert!(
            !app.world()
                .resource::<spatial_viewer_ui::UiInputCapture>()
                .pointer_over_discover_bar
        );
    }

    #[test]
    fn minimizing_card_tracks_moved_gallery_slot() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Panel>()
            .add_systems(Update, animate_minimizing_cards);
        app.world_mut()
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(MINIMIZE_SECS * 0.9),
            ));

        let original_gallery = Transform::from_xyz(0.0, 0.0, 0.0);
        let moved_gallery = Transform::from_xyz(18.0, 4.0, -3.0);
        let gallery = app
            .world_mut()
            .spawn((DiscoverGalleryBillboard, original_gallery))
            .id();
        let tile_rect = Rect::new(300.0, 200.0, 500.0, 400.0);
        let local_end = slot_pose(
            &Transform::IDENTITY,
            DISCOVER_UI_LOGICAL_SIZE,
            tile_rect,
            BILLBOARD_WORLD_SIZE,
        );
        let fallback_end = original_gallery.mul_transform(local_end);
        let start = Transform::from_xyz(0.0, 0.0, 5.0);
        let material = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());
        let card = app
            .world_mut()
            .spawn((
                DiscoverWorldCard {
                    digest: "moved-card".into(),
                    material,
                    tile_rect,
                    half_extents: content_half_extents(None, BILLBOARD_WORLD_SIZE),
                    world_size: BILLBOARD_WORLD_SIZE,
                    rest_scale: 1.0,
                    has_original: false,
                    requested_hq_fallback: false,
                    displayed_side: 0,
                },
                DiscoverCardMinimize {
                    elapsed: 0.0,
                    start,
                    local_end,
                    fallback_end,
                    in_place: false,
                },
                start,
            ))
            .id();

        // Move the gallery before advancing the minimize animation.
        *app.world_mut().get_mut::<Transform>(gallery).unwrap() = moved_gallery;
        app.update();
        app.update();

        let expected_end = moved_gallery.mul_transform(local_end);
        let card_pos = app.world().get::<Transform>(card).unwrap().translation;
        assert!(
            card_pos.distance(expected_end.translation)
                < card_pos.distance(fallback_end.translation),
            "minimizing card should track moved gallery slot: got {card_pos:?}, expected near {:?}, old {:?}",
            expected_end.translation,
            fallback_end.translation,
        );
    }

    #[test]
    fn text_moved_to_the_discover_surface_takes_its_scale() {
        use bevy::app::{HierarchyPropagatePlugin, PropagateSet};
        use bevy::text::{
            detect_text_needs_rerender, CosmicFontSystem, Font, SwashCache, TextPipeline,
        };
        use bevy::ui::ui_surface::UiSurface;
        use bevy::ui::widget::measure_text_system;
        use bevy::ui::{
            ui_layout_system, ComputedUiRenderTargetInfo, ComputedUiTargetCamera, UiScale,
        };

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
            HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(PostUpdate),
        ))
        .init_asset::<Font>()
        .init_resource::<UiScale>()
        .init_resource::<UiSurface>()
        .init_resource::<TextPipeline>()
        .init_resource::<CosmicFontSystem>()
        .init_resource::<SwashCache>()
        .configure_sets(
            PostUpdate,
            (
                UiSystems::Prepare,
                (
                    PropagateSet::<ComputedUiTargetCamera>::default(),
                    PropagateSet::<ComputedUiRenderTargetInfo>::default(),
                ),
                UiSystems::Content,
                UiSystems::Layout,
            )
                .chain(),
        )
        .add_systems(
            PostUpdate,
            (
                bevy::ui::update::propagate_ui_target_cameras.in_set(UiSystems::Prepare),
                (
                    remeasure_rescaled_text,
                    detect_text_needs_rerender::<Text>,
                    measure_text_system,
                )
                    .chain()
                    .in_set(UiSystems::Content),
                ui_layout_system.in_set(UiSystems::Layout),
            ),
        );
        app.world_mut()
            .resource_mut::<Assets<Font>>()
            .insert(
                Handle::<Font>::default().id(),
                Font::try_from_bytes(bevy::text::DEFAULT_FONT_DATA.to_vec()).unwrap(),
            )
            .unwrap();
        let target = |scale_factor: f32| {
            Some(RenderTargetInfo {
                physical_size: UVec2::new(1600, 900),
                scale_factor,
            })
        };
        let [window_camera, surface_camera] = [1.25, 1.0].map(|scale_factor| {
            let mut camera = Camera::default();
            camera.computed.target_info = target(scale_factor);
            app.world_mut().spawn((Camera2d, camera)).id()
        });
        let [window, surface] = [window_camera, surface_camera].map(|camera| {
            app.world_mut()
                .spawn((
                    Node {
                        align_items: AlignItems::Start,
                        ..default()
                    },
                    UiTargetCamera(camera),
                ))
                .id()
        });
        let panel = app
            .world_mut()
            .spawn((
                Node {
                    align_items: AlignItems::Start,
                    ..default()
                },
                ChildOf(window),
            ))
            .id();
        let label = app
            .world_mut()
            .spawn((Text::new("Hide near duplicates"), ChildOf(panel)))
            .id();
        let settled = |app: &mut App| {
            for _ in 0..5 {
                app.update();
            }
            let node = app.world().get::<ComputedNode>(label).unwrap();
            (node.size(), node.inverse_scale_factor())
        };
        let (before, scale) = settled(&mut app);
        let before = before * scale;
        assert!(before.x > 50.0 && scale == 0.8, "{before} at {scale}");
        // Opening moves the panel and sets the surface's scale in one frame.
        // Bevy hands out scales in the order of its tables; with the surface's
        // root in the newest, the panel's labels get the old one first.
        app.world_mut().entity_mut(surface).insert(DiscoverUiRoot);
        app.world_mut().entity_mut(panel).insert(ChildOf(surface));
        app.world_mut()
            .get_mut::<Camera>(surface_camera)
            .unwrap()
            .computed
            .target_info = target(2.0);
        let (after, scale) = settled(&mut app);
        assert_eq!(scale, 0.5);
        assert!(
            (after * scale).abs_diff_eq(before, 3.0),
            "{before} became {}",
            after * scale
        );

        app.add_systems(
            Last,
            |texts: Query<(), Changed<Text>>, mut seen: Local<bool>| {
                assert!(!*seen || texts.is_empty(), "measured while idle");
                *seen = true;
            },
        );
        app.update();
        app.update();
    }

    #[test]
    fn reopening_discover_from_closed_menu_holder_lays_out_its_children() {
        use bevy::app::{HierarchyPropagatePlugin, PropagateSet};
        use bevy::text::CosmicFontSystem;
        use bevy::ui::ui_surface::UiSurface;
        use bevy::ui::{
            ui_layout_system, ComputedUiRenderTargetInfo, ComputedUiTargetCamera, UiScale,
            UiSystems,
        };

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
            HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(PostUpdate),
        ))
        .init_resource::<UiScale>()
        .init_resource::<CosmicFontSystem>()
        .init_resource::<UiSurface>()
        .init_resource::<DiscoverInWorld>()
        .init_resource::<PauseMenuState>()
        .configure_sets(
            PostUpdate,
            (
                UiSystems::Prepare,
                PropagateSet::<ComputedUiTargetCamera>::default(),
                PropagateSet::<ComputedUiRenderTargetInfo>::default(),
                UiSystems::Layout,
            )
                .chain(),
        )
        .add_systems(Update, sync_discover_ui_surface)
        .add_systems(
            PostUpdate,
            (
                spatial_viewer_ui::sync_menu_layout.before(UiSystems::Prepare),
                bevy::ui::update::propagate_ui_target_cameras.in_set(UiSystems::Prepare),
                ui_layout_system.in_set(UiSystems::Layout),
            ),
        );

        let main_camera = app
            .world_mut()
            .spawn((
                Camera2d,
                Camera {
                    viewport: Some(Viewport {
                        physical_size: DISCOVER_UI_LOGICAL_SIZE,
                        ..default()
                    }),
                    ..default()
                },
            ))
            .id();
        app.world_mut()
            .get_mut::<Camera>(main_camera)
            .unwrap()
            .computed
            .target_info = Some(RenderTargetInfo {
            physical_size: DISCOVER_UI_LOGICAL_SIZE,
            scale_factor: 1.0,
        });
        let discover_camera = app
            .world_mut()
            .spawn((
                Camera2d,
                Camera {
                    is_active: false,
                    viewport: Some(Viewport {
                        physical_size: DISCOVER_UI_LOGICAL_SIZE,
                        ..default()
                    }),
                    ..default()
                },
                DiscoverUiCamera,
            ))
            .id();
        let main_root = app
            .world_mut()
            .spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    ..default()
                },
                UiTargetCamera(main_camera),
            ))
            .id();
        let discover_root = app
            .world_mut()
            .spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    ..default()
                },
                UiTargetCamera(discover_camera),
                DiscoverUiRoot,
            ))
            .id();
        let pause_overlay = app
            .world_mut()
            .spawn((
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    ..default()
                },
                ViewerUiPanel::PauseOverlay,
                ChildOf(main_root),
            ))
            .id();
        // Real `hud_chrome::ClosedMenu` child: `sync_menu_layout` parks screens here
        // while `PauseOverlay` is `Display::None`.
        let closed_menu = app
            .world_mut()
            .spawn((
                spatial_viewer_ui::ClosedMenu,
                Visibility::Hidden,
                ChildOf(pause_overlay),
            ))
            .id();
        let controls_panel = app
            .world_mut()
            .spawn((
                Node {
                    display: Display::None,
                    width: Val::Px(800.0),
                    height: Val::Px(600.0),
                    ..default()
                },
                ViewerUiPanel::PauseControls,
                ChildOf(pause_overlay),
            ))
            .id();
        let discover_panel = app
            .world_mut()
            .spawn((
                Node {
                    display: Display::None,
                    width: Val::Px(1600.0),
                    height: Val::Px(900.0),
                    flex_direction: FlexDirection::Column,
                    ..default()
                },
                ViewerUiPanel::Discover,
                ChildOf(pause_overlay),
            ))
            .id();
        let header = app
            .world_mut()
            .spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(26.0),
                    ..default()
                },
                ChildOf(discover_panel),
            ))
            .id();
        let title_chip = app
            .world_mut()
            .spawn((
                Node {
                    width: Val::Px(120.0),
                    height: Val::Px(20.0),
                    ..default()
                },
                ChildOf(header),
            ))
            .id();
        let dropdown_popup = app
            .world_mut()
            .spawn((
                Node {
                    position_type: PositionType::Absolute,
                    display: Display::Flex,
                    width: Val::Px(240.0),
                    height: Val::Px(140.0),
                    ..default()
                },
                ViewerUiPanel::MenuCombobox,
                ChildOf(main_root),
            ))
            .id();
        let dropdown_option = app
            .world_mut()
            .spawn((
                Node {
                    width: Val::Px(220.0),
                    height: Val::Px(28.0),
                    ..default()
                },
                ChildOf(dropdown_popup),
            ))
            .id();

        {
            let mut in_world = app.world_mut().resource_mut::<DiscoverInWorld>();
            in_world.enabled = true;
            in_world.camera = Some(discover_camera);
            in_world.root = Some(discover_root);
            in_world.size = DISCOVER_UI_LOGICAL_SIZE;
        }

        // Initial closed frames: real `sync_menu_layout` parks both pause screens in `ClosedMenu`,
        // and `sync_discover_ui_surface` must not ping-pong Discover back out.
        app.update();
        app.update();
        assert_eq!(
            app.world()
                .get::<ChildOf>(discover_panel)
                .map(ChildOf::parent),
            Some(closed_menu),
            "closed Discover stays in ClosedMenu instead of ping-ponging to PauseOverlay"
        );
        assert_eq!(
            app.world()
                .get::<ChildOf>(controls_panel)
                .map(ChildOf::parent),
            Some(closed_menu),
        );
        assert_eq!(
            app.world().get::<ComputedNode>(header).unwrap().size(),
            Vec2::ZERO
        );

        // 1. Open Discover into the world: panel, descendants, and dropdown must all lay out.
        app.world_mut()
            .get_mut::<Node>(discover_panel)
            .unwrap()
            .display = Display::Flex;
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.update();
        app.update();
        assert_eq!(
            app.world()
                .get::<ChildOf>(discover_panel)
                .map(ChildOf::parent),
            Some(discover_root)
        );
        assert_eq!(
            app.world()
                .get::<ChildOf>(dropdown_popup)
                .map(ChildOf::parent),
            Some(discover_root)
        );
        assert_eq!(
            app.world()
                .get::<ComputedNode>(discover_panel)
                .unwrap()
                .size(),
            Vec2::new(1600.0, 900.0)
        );
        assert_eq!(
            app.world().get::<ComputedNode>(header).unwrap().size(),
            Vec2::new(1600.0, 26.0),
            "header child must be laid out, not stuck at 0x0"
        );
        assert_eq!(
            app.world().get::<ComputedNode>(title_chip).unwrap().size(),
            Vec2::new(120.0, 20.0),
            "grandchild must also be laid out"
        );
        assert_eq!(
            app.world()
                .get::<ComputedNode>(dropdown_option)
                .unwrap()
                .size(),
            Vec2::new(220.0, 28.0),
            "floating dropdown child must lay out on DiscoverUiRoot"
        );

        // 2. Switch to Pause -> Controls: Discover returns to PauseOverlay, dropdown returns to
        // main_root, and real `sync_menu_layout` brings Controls out of ClosedMenu.
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .toggle_controls();
        app.world_mut()
            .get_mut::<Node>(pause_overlay)
            .unwrap()
            .display = Display::Flex;
        app.world_mut()
            .get_mut::<Node>(discover_panel)
            .unwrap()
            .display = Display::None;
        app.world_mut()
            .get_mut::<Node>(controls_panel)
            .unwrap()
            .display = Display::Flex;
        app.update();
        app.update();
        assert_eq!(
            app.world()
                .get::<ChildOf>(discover_panel)
                .map(ChildOf::parent),
            Some(pause_overlay)
        );
        assert_eq!(
            app.world()
                .get::<ChildOf>(dropdown_popup)
                .map(ChildOf::parent),
            Some(main_root)
        );
        assert_eq!(
            app.world()
                .get::<ComputedNode>(controls_panel)
                .unwrap()
                .size(),
            Vec2::new(800.0, 600.0)
        );

        // 3. Close Pause: `sync_menu_layout` parks both screens back into ClosedMenu.
        app.world_mut().resource_mut::<PauseMenuState>().resume();
        app.world_mut()
            .get_mut::<Node>(pause_overlay)
            .unwrap()
            .display = Display::None;
        app.world_mut()
            .get_mut::<Node>(controls_panel)
            .unwrap()
            .display = Display::None;
        app.update();
        app.update();
        assert_eq!(
            app.world()
                .get::<ChildOf>(discover_panel)
                .map(ChildOf::parent),
            Some(closed_menu)
        );

        // 4. Reopen Discover from ClosedMenu again: panel, children, and dropdown all lay out.
        app.world_mut()
            .get_mut::<Node>(discover_panel)
            .unwrap()
            .display = Display::Flex;
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.update();
        app.update();
        assert_eq!(
            app.world()
                .get::<ChildOf>(discover_panel)
                .map(ChildOf::parent),
            Some(discover_root)
        );
        assert_eq!(
            app.world().get::<ComputedNode>(header).unwrap().size(),
            Vec2::new(1600.0, 26.0)
        );
        assert_eq!(
            app.world().get::<ComputedNode>(title_chip).unwrap().size(),
            Vec2::new(120.0, 20.0)
        );
        assert_eq!(
            app.world()
                .get::<ComputedNode>(dropdown_option)
                .unwrap()
                .size(),
            Vec2::new(220.0, 28.0)
        );
    }

    #[test]
    fn plugin_registers_and_updates_without_query_conflicts() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<DiscoverSurfaceMaterial>>()
            .init_resource::<HudTheme>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<PreviewTextureBank>()
            .add_plugins(DiscoverWorldPlugin);
        app.update();
        app.update();
        let world = app.world();
        assert!(world.resource::<DiscoverInWorld>().camera.is_some());
        assert!(world.resource::<DiscoverInWorld>().image.is_some());
        assert!(world.resource::<DiscoverInWorld>().root.is_some());
        assert_eq!(
            world.resource::<DiscoverInWorld>().size,
            DISCOVER_UI_LOGICAL_SIZE
        );
    }

    #[test]
    fn gallery_pose_matches_camera_rotation_regardless_of_billboard_facing_axis() {
        let camera_rot = crate::fly_camera_rotation(0.8, -0.2);
        let camera = Transform::from_xyz(3.0, 2.0, 5.0).with_rotation(camera_rot);
        let perspective = PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            ..default()
        };
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let pose = gallery_pose(
            Some((&camera, Some(&perspective))),
            &geometry,
            &[],
            BILLBOARD_WORLD_SIZE,
        );
        assert_eq!(
            pose.rotation, camera_rot,
            "Discover gallery spawns square to the camera, matching live windows"
        );
        // Verify close readable framing (~82% viewport height at 16:9 / 45 deg FOV).
        let middle = pose.transform_point(geometry.placeable().bounds.center().extend(0.0));
        let distance = (middle - camera.translation).dot(*camera.forward());
        let visible_height = 2.0 * distance * (perspective.fov * 0.5).tan();
        let height_share = geometry.footprint.y / visible_height;
        assert!(
            (height_share - GALLERY_VIEW_SHARE).abs() < 1e-3,
            "Discover gallery should fill {GALLERY_VIEW_SHARE:.2} of viewport height, got {height_share:.3} at distance {distance:.2}"
        );
    }

    #[test]
    fn popout_pushes_close_front_gallery_behind_card_and_leaves_side_gallery_untouched() {
        let mut app = lifecycle_app();
        // Use a realistic 16:9 / 45 deg FOV perspective on the test camera.
        let perspective = PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            ..default()
        };
        {
            let world = app.world_mut();
            let mut cams = world.query_filtered::<&mut Projection, With<FlyCamera>>();
            *cams.single_mut(world).unwrap() = Projection::Perspective(perspective.clone());
        }
        app.update();

        let gallery = gallery_entity(&mut app).expect("gallery spawned");
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let camera_pose = *app
            .world_mut()
            .query_filtered::<&Transform, With<FlyCamera>>()
            .single(app.world())
            .unwrap();
        let initial_gallery = *app.world().get::<Transform>(gallery).unwrap();
        let initial_depth =
            (initial_gallery.translation - camera_pose.translation).dot(*camera_pose.forward());
        assert!(
            initial_depth < BILLBOARD_WORLD_SIZE * 1.8,
            "Discover gallery should open close to the user, got {initial_depth:.2}"
        );

        // 1. Popping out an image while Discover sits close in front spawns the
        //    card at FULL natural focused scale (1.0) and pushes Discover cleanly
        //    behind the card.
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "dig-front-conflict".into(),
                tile_rect,
                bucket: 1024,
            });
        app.update();

        let card = card_entity(&mut app, "dig-front-conflict").expect("card spawned");
        let card_transform = *app.world().get::<Transform>(card).unwrap();
        let pushed_gallery = *app.world().get::<Transform>(gallery).unwrap();
        assert_eq!(
            card_transform.scale,
            Vec3::ONE,
            "popped-out card must keep full focused scale instead of shrinking against Discover"
        );
        let card_depth =
            (card_transform.translation - camera_pose.translation).dot(*camera_pose.forward());
        let pushed_depth =
            (pushed_gallery.translation - camera_pose.translation).dot(*camera_pose.forward());
        assert!(
            pushed_depth > card_depth + BILLBOARD_WORLD_SIZE * GALLERY_PUSH_CLEARANCE_FRACTION * 0.5,
            "close front Discover gallery ({initial_depth:.2}) must be pushed behind full-size card ({card_depth:.2}); got {pushed_depth:.2}"
        );

        // Verify zero corners of the popped-out card are occluded by the pushed gallery.
        let half_extents = content_half_extents(None, BILLBOARD_WORLD_SIZE);
        let pushed_surface = GlobalTransform::from(pushed_gallery * geometry.content_pose());
        let pushed_bar = GlobalTransform::from(pushed_gallery * geometry.bar_pose());
        for corner in billboard_view_corners(
            card_transform.translation,
            card_transform.rotation,
            half_extents,
        ) {
            let dir = (corner - camera_pose.translation).normalize();
            let card_t = corner.distance(camera_pose.translation);
            for part in [&pushed_surface, &pushed_bar] {
                if let Some((gallery_t, _)) =
                    ray_rect_hit(camera_pose.translation, dir, part, Vec2::splat(0.5))
                {
                    assert!(
                        card_t < gallery_t,
                        "pushed Discover gallery must sit strictly behind popped-out card"
                    );
                }
            }
        }

        // 2. Drag Discover far off to the side (no frustum conflict) and pop out
        //    a second image: Discover must NOT move at all.
        let side_pose = Transform::from_translation(
            camera_pose.translation + Vec3::new(14.0, -geometry.bar_drop, -3.5),
        );
        *app.world_mut().get_mut::<Transform>(gallery).unwrap() = side_pose;
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "dig-side-no-conflict".into(),
                tile_rect,
                bucket: 1024,
            });
        app.update();

        let after_side_spawn = *app.world().get::<Transform>(gallery).unwrap();
        assert_eq!(
            after_side_spawn.translation, side_pose.translation,
            "popping out an image when Discover is off to the side must leave Discover untouched"
        );
    }

    #[test]
    fn gallery_push_distance_clears_steeply_angled_gallery_clipped_overlap_depth() {
        let perspective = PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            ..default()
        };
        let camera = Transform::IDENTITY;
        let forward = *camera.forward();
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let half_extents = content_half_extents(None, BILLBOARD_WORLD_SIZE);
        let card_pose = popout_card_pose(
            Some((&camera, Some(&perspective))),
            &[],
            half_extents,
            BillboardFacingAxis::All,
            BILLBOARD_WORLD_SIZE,
        );
        let card_corners =
            billboard_view_corners(card_pose.translation, card_pose.rotation, half_extents);
        let card_back = card_corners
            .iter()
            .map(|corner| (*corner - camera.translation).dot(forward))
            .fold(
                (card_pose.translation - camera.translation).dot(forward),
                f32::max,
            );
        let required_depth = card_back + BILLBOARD_WORLD_SIZE * GALLERY_PUSH_CLEARANCE_FRACTION;

        // Steeply angled close galleries where pushing backward brings shallower
        // sections into the card's widening frustum across >4 iterations.
        for (label, yaw_deg, offset) in [
            (
                "60-deg close angled",
                60.0_f32,
                Vec3::new(1.0, -geometry.bar_drop, -3.5),
            ),
            (
                "78-deg widening frustum",
                78.0_f32,
                Vec3::new(1.08, -geometry.bar_drop, -3.9),
            ),
            (
                "82-deg steep angled",
                82.0_f32,
                Vec3::new(0.85, -geometry.bar_drop, -4.0),
            ),
        ] {
            let gallery_pose = Transform::from_translation(offset)
                .with_rotation(Quat::from_rotation_y(yaw_deg.to_radians()));
            let push = gallery_push_distance(
                Some((&camera, Some(&perspective))),
                &gallery_pose,
                &geometry,
                &card_pose,
                half_extents,
                BILLBOARD_WORLD_SIZE,
            );
            assert!(
                push > 0.0,
                "{label}: overlapping angled gallery must be pushed"
            );
            let pushed = Transform {
                translation: gallery_pose.translation + forward * push,
                ..gallery_pose
            };
            let pushed_quads = [
                unit_quad_corners(&GlobalTransform::from(pushed * geometry.content_pose())),
                unit_quad_corners(&GlobalTransform::from(pushed * geometry.bar_pose())),
            ];
            let clipped_overlap = pushed_quads
                .iter()
                .filter_map(|&quad| {
                    nearest_quad_depth_in_card_frustum(
                        &camera,
                        perspective.near,
                        card_pose.translation,
                        card_corners,
                        quad,
                    )
                })
                .min_by(f32::total_cmp);
            assert!(
                clipped_overlap.is_none_or(|depth| depth >= required_depth - 1e-3),
                "{label}: clipped overlap depth ({clipped_overlap:?}) must clear required_depth ({required_depth:.4})"
            );
        }
    }

    #[test]
    fn switching_discover_ui_mode_toggles_3d_gallery_and_2d_overlay_cleanly() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<DiscoverSurfaceMaterial>>()
            .init_resource::<HudTheme>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<ViewSettings>()
            .init_resource::<RenderResolutionSettings>()
            .init_resource::<spatial_viewer_ui::AudioSettings>()
            .init_resource::<ContextMenu<DiscoverTileCommand>>()
            .init_resource::<MenuCombobox>()
            .add_plugins(DiscoverWorldPlugin)
            .add_systems(Update, spatial_viewer_ui::update_pause_panels);

        let main_camera = app.world_mut().spawn((Camera2d, Camera::default())).id();
        let main_root = app
            .world_mut()
            .spawn((Node::default(), UiTargetCamera(main_camera)))
            .id();
        let pause_overlay = app
            .world_mut()
            .spawn((
                Node {
                    display: Display::None,
                    ..default()
                },
                ViewerUiPanel::PauseOverlay,
                ChildOf(main_root),
            ))
            .id();
        let discover_panel = app
            .world_mut()
            .spawn((
                Node {
                    display: Display::None,
                    ..default()
                },
                ViewerUiPanel::Discover,
                ChildOf(pause_overlay),
            ))
            .id();
        app.world_mut().spawn((
            Camera3d::default(),
            Transform::IDENTITY,
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
        ));

        // Open Discover in default 3D in-world mode.
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.update();
        app.update();
        let discover_root = app.world().resource::<DiscoverInWorld>().root.unwrap();
        assert!(app.world().resource::<DiscoverInWorld>().enabled);
        assert!(gallery_entity(&mut app).is_some());
        assert_eq!(
            app.world().get::<ChildOf>(discover_panel).unwrap().parent(),
            discover_root
        );
        assert_eq!(
            app.world().get::<Node>(pause_overlay).unwrap().display,
            Display::None
        );

        // Open a tile context menu, then switch to 2D overlay while Discover is open.
        app.world_mut()
            .resource_mut::<ContextMenu<DiscoverTileCommand>>()
            .open(
                Vec2::new(100.0, 100.0),
                spatial_viewer_ui::ContextMenuModel {
                    title: "Tile".into(),
                    sections: Vec::new(),
                },
            );
        app.world_mut()
            .resource_mut::<ViewSettings>()
            .discover_ui_mode = DiscoverUiMode::Overlay2d;
        app.update();
        app.update();
        assert!(!app.world().resource::<DiscoverInWorld>().enabled);
        assert!(
            !app.world()
                .resource::<ContextMenu<DiscoverTileCommand>>()
                .is_open(),
            "switching Discover mode closes stale tile menus"
        );
        assert!(
            gallery_entity(&mut app).is_none(),
            "3D gallery billboard despawns in 2D overlay mode"
        );
        assert_eq!(
            app.world().get::<ChildOf>(discover_panel).unwrap().parent(),
            pause_overlay
        );
        assert_eq!(
            app.world().get::<Node>(pause_overlay).unwrap().display,
            Display::Flex
        );

        // Switch back to 3D in-world mode freely.
        app.world_mut()
            .resource_mut::<ViewSettings>()
            .discover_ui_mode = DiscoverUiMode::InWorld;
        app.update();
        app.update();
        assert!(app.world().resource::<DiscoverInWorld>().enabled);
        assert!(gallery_entity(&mut app).is_some());
        assert_eq!(
            app.world().get::<ChildOf>(discover_panel).unwrap().parent(),
            discover_root
        );
        assert_eq!(
            app.world().get::<Node>(pause_overlay).unwrap().display,
            Display::None
        );
    }

    #[test]
    fn right_drag_look_works_while_hovering_and_holding_left_click_over_discover_gallery() {
        use bevy::camera::Projection;
        use bevy::input::{
            mouse::{MouseButtonInput, MouseMotion},
            ButtonState,
        };
        use bevy::window::WindowResolution;
        use spatial_viewer_ui::{
            Action, ControlBindings, ControlInputState, Input, NavigationSettings, TypingFocus,
            UiInputCapture, WorldRightClick,
        };

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            InputPlugin,
            spatial_viewer_ui::ContextMenuPlugin::<DiscoverTileCommand>::default(),
        ))
        .add_message::<MouseMotion>()
        .add_message::<bevy::input::mouse::MouseWheel>()
        .add_message::<WorldRightClick>()
        .init_resource::<ControlBindings>()
        .init_resource::<ControlInputState>()
        .init_resource::<TypingFocus>()
        .init_resource::<UiInputCapture>()
        .init_resource::<PauseMenuState>()
        .insert_resource(NavigationSettings::new(20.0, 20.0))
        .init_resource::<spatial_viewer_ui::AxisGizmoState>()
        .init_resource::<SelectionState>()
        .init_resource::<RightDragCursorState>()
        .init_resource::<crate::live_windows::ViewPointer>()
        .init_resource::<DiscoverInWorld>()
        .init_resource::<DiscoverUiPointer>()
        .init_resource::<DiscoverGalleryBarHover>()
        .init_resource::<DiscoverCardReturnHover>()
        .init_resource::<Panel>()
        .init_resource::<RenderResolutionSettings>()
        .add_systems(
            PreUpdate,
            (
                route_discover_pointer,
                spatial_viewer_ui::discovery_panel::apply_discover_pointer,
                spatial_viewer_ui::update_ui_input_capture,
            )
                .chain(),
        )
        .add_systems(
            Update,
            (
                crate::manage_right_drag_cursor,
                crate::show_look_crosshair,
                crate::fly_camera_controls,
            )
                .chain(),
        )
        .configure_sets(
            Update,
            ContextMenuSystems::Input.after(crate::show_look_crosshair),
        );

        let mouse_button_for = |app: &App, action: Action| {
            app.world()
                .resource::<ControlBindings>()
                .chords(action)
                .find_map(|chord| match chord.input {
                    Input::Mouse(button) => Some(button),
                    _ => None,
                })
                .expect("action bound to mouse button")
        };
        let select_button = mouse_button_for(&app, Action::Select);
        let look_button = mouse_button_for(&app, Action::Look);

        let mut window = Window {
            resolution: WindowResolution::new(1280, 720),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(640.0, 360.0)));
        let window_entity = app
            .world_mut()
            .spawn((window, CursorOptions::default(), PrimaryWindow))
            .id();

        let discover_camera = app.world_mut().spawn((Camera2d, Camera::default())).id();
        let mut camera = Camera {
            viewport: Some(Viewport {
                physical_size: UVec2::new(1280, 720),
                ..default()
            }),
            ..default()
        };
        camera.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(1280, 720),
            scale_factor: 1.0,
        });
        let camera_entity = app
            .world_mut()
            .spawn((
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.01,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
                camera,
                Projection::Perspective(PerspectiveProjection {
                    aspect_ratio: 1280.0 / 720.0,
                    ..default()
                }),
                Transform::IDENTITY,
                GlobalTransform::IDENTITY,
            ))
            .id();

        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let root_pose = gallery_pose(
            Some((&Transform::IDENTITY, None)),
            &geometry,
            &[],
            BILLBOARD_WORLD_SIZE,
        );
        let surface_global = GlobalTransform::from(root_pose) * geometry.content_pose();
        app.world_mut().spawn((
            DiscoverGallerySurface,
            surface_global,
            InheritedVisibility::VISIBLE,
        ));
        {
            let mut in_world = app.world_mut().resource_mut::<DiscoverInWorld>();
            in_world.enabled = true;
            in_world.camera = Some(discover_camera);
            in_world.size = DISCOVER_UI_LOGICAL_SIZE;
        }
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();

        // 1. Hold left mouse button while hovering over the Discover gallery surface.
        app.world_mut().write_message(MouseButtonInput {
            button: select_button,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.update();
        assert!(
            app.world().resource::<UiInputCapture>().pointer_over_ui,
            "pointer over the Discover gallery sets pointer_over_ui"
        );
        assert!(
            !app.world().resource::<UiInputCapture>().menu_open,
            "3D Discover gallery keeps the scene live"
        );

        // 2. While STILL holding left click, press right click and drag the mouse.
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.update();
        app.world_mut().write_message(MouseMotion {
            delta: Vec2::new(24.0, -12.0),
        });
        app.update();

        let fly = app.world().get::<FlyCamera>(camera_entity).unwrap();
        assert!(
            fly.yaw.abs() > 0.1 && fly.pitch.abs() > 0.05,
            "right-drag must rotate camera while holding left click over Discover gallery (yaw={}, pitch={})",
            fly.yaw,
            fly.pitch
        );
        assert!(
            app.world()
                .resource::<RightDragCursorState>()
                .look_dragging(),
            "right-drag look engages normally over the Discover gallery"
        );

        // 3. Release right click after look-drag: no WorldRightClick emitted.
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Released,
            window: window_entity,
        });
        app.update();
        assert_eq!(
            app.world().resource::<Messages<WorldRightClick>>().len(),
            0,
            "a look-drag release must not emit a plain WorldRightClick"
        );

        // 4. A real open context menu does not block starting right-drag camera
        //    look, raw right press does not prematurely close it, and crossing
        //    the look-drag threshold turns the camera and dismisses the menu.
        app.world_mut()
            .resource_mut::<ContextMenu<DiscoverTileCommand>>()
            .open(
                Vec2::new(640.0, 360.0),
                spatial_viewer_ui::ContextMenuModel {
                    title: "Tile".into(),
                    sections: Vec::new(),
                },
            );
        app.update();
        assert!(
            app.world().resource::<UiInputCapture>().context_menu_open,
            "open context menu sets context_menu_open through ContextMenuPlugin"
        );
        let yaw_before = app.world().get::<FlyCamera>(camera_entity).unwrap().yaw;
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.update();
        assert!(
            app.world()
                .resource::<ContextMenu<DiscoverTileCommand>>()
                .is_open(),
            "raw right press alone must not prematurely act on an open context menu"
        );
        app.world_mut().write_message(MouseMotion {
            delta: Vec2::new(20.0, 0.0),
        });
        app.update();
        assert!(
            (app.world().get::<FlyCamera>(camera_entity).unwrap().yaw - yaw_before).abs() > 0.04,
            "right-drag camera look must still engage while a real context menu is open"
        );
        assert!(
            !app.world()
                .resource::<ContextMenu<DiscoverTileCommand>>()
                .is_open(),
            "crossing the look-drag threshold must dismiss the open context menu"
        );
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Released,
            window: window_entity,
        });
        app.update();

        // 5. Sub-threshold jitter on a plain right-click never nudges the camera
        //    and cleanly emits WorldRightClick on release.
        let yaw_before_click = app.world().get::<FlyCamera>(camera_entity).unwrap().yaw;
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.update();
        app.world_mut().write_message(MouseMotion {
            delta: Vec2::new(1.5, 0.0),
        });
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Released,
            window: window_entity,
        });
        app.update();
        assert_eq!(
            app.world().get::<FlyCamera>(camera_entity).unwrap().yaw,
            yaw_before_click,
            "sub-threshold motion on a plain right-click must not nudge the camera"
        );
        assert_eq!(
            app.world().resource::<Messages<WorldRightClick>>().len(),
            1,
            "a sub-threshold plain right-click emits WorldRightClick"
        );
        app.world_mut()
            .resource_mut::<Messages<WorldRightClick>>()
            .clear();

        // 6. Crossing the drag threshold on the same frame as release suppresses
        //    WorldRightClick, applies the flick delta to camera look, AND
        //    dismisses any open context menu.
        app.world_mut()
            .resource_mut::<ContextMenu<DiscoverTileCommand>>()
            .open(
                Vec2::new(640.0, 360.0),
                spatial_viewer_ui::ContextMenuModel {
                    title: "Tile".into(),
                    sections: Vec::new(),
                },
            );
        app.update();
        let yaw_before_flick = app.world().get::<FlyCamera>(camera_entity).unwrap().yaw;
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.update();
        app.world_mut().write_message(MouseMotion {
            delta: Vec2::new(24.0, 0.0),
        });
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Released,
            window: window_entity,
        });
        app.update();
        assert_eq!(
            app.world().resource::<Messages<WorldRightClick>>().len(),
            0,
            "release-frame motion past the drag threshold must suppress WorldRightClick"
        );
        assert!(
            (app.world().get::<FlyCamera>(camera_entity).unwrap().yaw - yaw_before_flick).abs()
                > 0.04,
            "a release-frame flick past the drag threshold must still rotate the camera"
        );
        assert!(
            !app.world()
                .resource::<ContextMenu<DiscoverTileCommand>>()
                .is_open(),
            "a release-frame look flick must also dismiss any open context menu"
        );

        // 7. Releasing an already-established look-drag with motion arriving on
        //    the release frame applies that final delta and emits no click.
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.update();
        app.world_mut().write_message(MouseMotion {
            delta: Vec2::new(18.0, 0.0),
        });
        app.update();
        assert!(
            app.world()
                .resource::<RightDragCursorState>()
                .look_dragging(),
            "look-drag is established before release"
        );
        let yaw_before_established_release =
            app.world().get::<FlyCamera>(camera_entity).unwrap().yaw;
        app.world_mut().write_message(MouseMotion {
            delta: Vec2::new(16.0, 0.0),
        });
        app.world_mut().write_message(MouseButtonInput {
            button: look_button,
            state: ButtonState::Released,
            window: window_entity,
        });
        app.update();
        assert!(
            (app.world().get::<FlyCamera>(camera_entity).unwrap().yaw
                - yaw_before_established_release)
                .abs()
                > 0.08,
            "final motion arriving on an established look-drag release must still rotate the camera"
        );
        assert_eq!(
            app.world().resource::<Messages<WorldRightClick>>().len(),
            0,
            "releasing an established look-drag never emits WorldRightClick"
        );
    }

    #[test]
    fn popped_out_card_return_icon_stays_clickable_after_switching_to_2d_mode() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::input::InputPlugin))
            .init_resource::<PauseMenuState>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<DiscoverGalleryBarHover>()
            .init_resource::<DiscoverCardReturnHover>()
            .init_resource::<Panel>()
            .init_resource::<RenderResolutionSettings>()
            .init_resource::<spatial_viewer_ui::UiInputCapture>()
            .init_resource::<crate::RightDragCursorState>()
            .add_systems(
                PreUpdate,
                (
                    route_discover_pointer,
                    spatial_viewer_ui::update_ui_input_capture,
                )
                    .chain(),
            );

        let camera_component = Camera {
            computed: bevy::camera::ComputedCameraValues {
                target_info: Some(bevy::camera::RenderTargetInfo {
                    physical_size: UVec2::new(1280, 720),
                    scale_factor: 1.0,
                }),
                clip_from_view: Mat4::perspective_rh(
                    std::f32::consts::FRAC_PI_4,
                    1280.0 / 720.0,
                    0.1,
                    1000.0,
                ),
                ..default()
            },
            ..default()
        };
        let camera_pose = GlobalTransform::from(Transform::IDENTITY);
        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            camera_component.clone(),
            Transform::IDENTITY,
            camera_pose,
        ));

        let card_pose = Transform::from_xyz(0.0, 0.0, -8.0);
        let world_size = BILLBOARD_WORLD_SIZE;
        let half_extents = content_half_extents(None, world_size);
        let icon_local = card_return_button_center(half_extents, world_size);
        let icon_world = card_pose.translation + icon_local.extend(0.0);
        let icon_screen = camera_component
            .world_to_viewport(&camera_pose, icon_world)
            .expect("icon in view");

        let mut window = Window {
            resolution: bevy::window::WindowResolution::new(1280, 720),
            ..default()
        };
        window.set_cursor_position(Some(icon_screen));
        let window_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

        app.world_mut().spawn((
            card_pose,
            GlobalTransform::from(card_pose),
            InheritedVisibility::VISIBLE,
            Placeable {
                grab: Rect::from_center_size(Vec2::ZERO, half_extents * 2.0),
                bounds: Rect::from_center_size(Vec2::ZERO, half_extents * 2.0),
            },
            DiscoverWorldCard {
                digest: "card-1".to_owned(),
                material: Handle::default(),
                tile_rect: Rect::from_corners(Vec2::ZERO, Vec2::splat(100.0)),
                half_extents,
                world_size,
                rest_scale: 1.0,
                has_original: false,
                requested_hq_fallback: false,
                displayed_side: 0,
            },
        ));

        let select_button = spatial_viewer_ui::ControlBindings::default()
            .chords(spatial_viewer_ui::Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("select mouse button");

        // Switched to 2D mode while 2D overlay is OPEN: card click must be suppressed.
        app.world_mut().resource_mut::<DiscoverInWorld>().enabled = false;
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.world_mut()
            .write_message(bevy::input::mouse::MouseButtonInput {
                button: select_button,
                state: bevy::input::ButtonState::Pressed,
                window: window_entity,
            });
        app.update();
        assert!(
            app.world().resource::<Panel>().world_commands.is_empty(),
            "popped-out card return icon must stay suppressed behind the open 2D Discover modal"
        );

        // Close 2D overlay while still in 2D mode: return icon becomes clickable again!
        app.world_mut()
            .write_message(bevy::input::mouse::MouseButtonInput {
                button: select_button,
                state: bevy::input::ButtonState::Released,
                window: window_entity,
            });
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        app.update();

        app.world_mut()
            .write_message(bevy::input::mouse::MouseButtonInput {
                button: select_button,
                state: bevy::input::ButtonState::Pressed,
                window: window_entity,
            });
        app.update();
        assert!(
            matches!(
                app.world().resource::<Panel>().world_commands.front(),
                Some(DiscoverWorldCommand::Minimize { digest, .. }) if digest == "card-1"
            ),
            "popped-out card return icon must still work in 2D mode once the modal closes"
        );
        assert!(
            app.world()
                .resource::<spatial_viewer_ui::UiInputCapture>()
                .pointer_over_ui,
            "clicking the card return icon claims pointer_over_ui so selection drag stands down"
        );
    }

    #[test]
    fn expand_requests_original_for_images_and_max_thumbnail_for_videos() {
        let mut app = lifecycle_app();
        app.world_mut().resource_mut::<Panel>().review.items = vec![
            spatial_api::ReviewItem {
                digest: "img-expand".into(),
                source_url: "https://example.invalid/photo.jpg".into(),
                plugin_id: "test".into(),
                width: 2400,
                height: 1600,
                format: "jpeg".into(),
                bytes: 500_000,
                staged_seq: 1,
                score: None,
                dhash: None,
                perceptual_duplicate: false,
                media_type: "image".into(),
            },
            spatial_api::ReviewItem {
                digest: "vid-expand".into(),
                source_url: "https://example.invalid/clip.mp4".into(),
                plugin_id: "test".into(),
                width: 1920,
                height: 1080,
                format: "mp4".into(),
                bytes: 2_000_000,
                staged_seq: 2,
                score: None,
                dhash: None,
                perceptual_duplicate: false,
                media_type: "video".into(),
            },
        ];
        app.update();
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel
                .world_commands
                .push_back(DiscoverWorldCommand::SpawnBillboard {
                    digest: "img-expand".into(),
                    tile_rect,
                    bucket: 256,
                });
            panel
                .world_commands
                .push_back(DiscoverWorldCommand::SpawnBillboard {
                    digest: "vid-expand".into(),
                    tile_rect,
                    bucket: 256,
                });
        }
        app.update();

        let actions = app.world_mut().resource_mut::<Panel>().drain_actions();
        assert!(
            actions.iter().any(|action| matches!(
                action,
                spatial_viewer_ui::DiscoveryUiAction::RequestOriginal { digest } if digest == "img-expand"
            )),
            "expanding an unloaded image tile must request its full-resolution original: {actions:?}"
        );
        assert!(
            !actions.iter().any(|action| matches!(
                action,
                spatial_viewer_ui::DiscoveryUiAction::RequestThumbnails { requests }
                    if requests.iter().any(|(d, _)| d == "img-expand")
            )),
            "expanding a static image tile must not request host-downscaled thumbnails: {actions:?}"
        );
        assert!(
            actions.iter().any(|action| matches!(
                action,
                spatial_viewer_ui::DiscoveryUiAction::RequestThumbnails { requests }
                    if requests.iter().any(|(d, side)| d == "vid-expand" && *side == spatial_api::MAX_THUMBNAIL_SIDE)
            )),
            "expanding a video tile must request the max-resolution video poster: {actions:?}"
        );
        assert!(
            !actions.iter().any(|action| matches!(
                action,
                spatial_viewer_ui::DiscoveryUiAction::RequestOriginal { digest } if digest == "vid-expand"
            )),
            "video cards should not request raw video bytes via RequestOriginal"
        );

        // Popping out a static image whose original is ALREADY loaded from the
        // Review scroll window must emit zero texture requests and immediately
        // share the exact loaded original handle.
        let preloaded_orig = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        app.world_mut()
            .resource_mut::<PreviewTextureBank>()
            .originals
            .insert("img-loaded".into(), preloaded_orig.clone());
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "img-loaded".into(),
                tile_rect,
                bucket: 2048,
            });
        app.update();
        let loaded_actions = app.world_mut().resource_mut::<Panel>().drain_actions();
        assert!(
            loaded_actions.is_empty(),
            "popping out an already-loaded tile must emit zero extra fetch actions: {loaded_actions:?}"
        );
        let card_ent = card_entity(&mut app, "img-loaded").expect("spawned preloaded card");
        let card = app.world().get::<DiscoverWorldCard>(card_ent).unwrap();
        assert!(card.has_original);
        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&card.material)
                .unwrap()
                .base_color_texture
                .as_ref(),
            Some(&preloaded_orig),
            "popped-out card must immediately share the tile's loaded original handle"
        );
    }

    #[test]
    fn sync_card_textures_upgrades_to_original_without_downgrade_and_falls_back_when_too_large() {
        let mut app = lifecycle_app();
        app.add_systems(Update, sync_card_textures.after(drain_world_commands));
        app.update();

        let thumb_handle = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        let orig_handle = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        let too_large_thumb = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());

        {
            let mut bank = app.world_mut().resource_mut::<PreviewTextureBank>();
            bank.thumbnails
                .insert(("dig-img".into(), 256), thumb_handle.clone());
            bank.record_size(&thumb_handle, UVec2::new(256, 170));
            bank.thumbnails
                .insert(("dig-huge".into(), 256), too_large_thumb.clone());
            bank.record_size(&too_large_thumb, UVec2::new(256, 256));
        }

        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel
                .world_commands
                .push_back(DiscoverWorldCommand::SpawnBillboard {
                    digest: "dig-img".into(),
                    tile_rect,
                    bucket: 256,
                });
            panel
                .world_commands
                .push_back(DiscoverWorldCommand::SpawnBillboard {
                    digest: "dig-huge".into(),
                    tile_rect,
                    bucket: 256,
                });
        }
        app.update();
        let _ = app.world_mut().resource_mut::<Panel>().drain_actions();

        let card_ent = card_entity(&mut app, "dig-img").expect("image card");
        let mat_handle = app
            .world()
            .get::<DiscoverWorldCard>(card_ent)
            .unwrap()
            .material
            .clone();
        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&mat_handle)
                .unwrap()
                .base_color_texture
                .as_ref(),
            Some(&thumb_handle)
        );

        // Original finishes decoding for `dig-img`; `dig-huge` hits the decode budget.
        {
            let mut bank = app.world_mut().resource_mut::<PreviewTextureBank>();
            bank.originals.insert("dig-img".into(), orig_handle.clone());
            bank.record_size(&orig_handle, UVec2::new(3000, 2000));
            bank.original_status.insert(
                "dig-huge".into(),
                spatial_viewer_ui::OriginalLoadStatus::TooLarge(
                    "24000x24000 exceeds budget".into(),
                ),
            );
        }
        app.update();

        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&mat_handle)
                .unwrap()
                .base_color_texture
                .as_ref(),
            Some(&orig_handle),
            "card material must upgrade to the full-resolution original"
        );
        let card = app.world().get::<DiscoverWorldCard>(card_ent).unwrap();
        assert!(card.has_original);
        assert_eq!(card.displayed_side, 3000);

        let fallback_actions = app.world_mut().resource_mut::<Panel>().drain_actions();
        assert!(
            fallback_actions.iter().any(|action| matches!(
                action,
                spatial_viewer_ui::DiscoveryUiAction::RequestThumbnails { requests }
                    if requests.iter().any(|(d, side)| d == "dig-huge" && *side == spatial_api::MAX_THUMBNAIL_SIDE)
            )),
            "cards whose original is blocked by decode budget must request MAX_THUMBNAIL_SIDE fallback"
        );

        // Clearing `bank.originals` must never downgrade an already-upgraded card back to 256 px.
        app.world_mut()
            .resource_mut::<PreviewTextureBank>()
            .originals
            .clear();
        app.update();
        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&mat_handle)
                .unwrap()
                .base_color_texture
                .as_ref(),
            Some(&orig_handle),
            "card must keep its full-resolution texture and never downgrade to a thumbnail"
        );

        // Even for a fallback card (`dig-huge`) that upgrades to a 1024 px thumbnail
        // and later loses that handle from the thumbnail LRU (along with `image_sizes`),
        // a newly arriving 512 px thumbnail must never downgrade the card.
        let huge_ent = card_entity(&mut app, "dig-huge").expect("huge card");
        let huge_mat = app
            .world()
            .get::<DiscoverWorldCard>(huge_ent)
            .unwrap()
            .material
            .clone();
        let fallback_1024 = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        let smaller_512 = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        {
            let mut bank = app.world_mut().resource_mut::<PreviewTextureBank>();
            bank.thumbnails
                .insert(("dig-huge".into(), 1024), fallback_1024.clone());
            bank.record_size(&fallback_1024, UVec2::new(1024, 1024));
        }
        app.update();
        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&huge_mat)
                .unwrap()
                .base_color_texture
                .as_ref(),
            Some(&fallback_1024)
        );
        {
            let mut bank = app.world_mut().resource_mut::<PreviewTextureBank>();
            bank.thumbnails.remove(&("dig-huge".into(), 1024));
            bank.prune_unreferenced_size(fallback_1024.id());
            bank.thumbnails
                .insert(("dig-huge".into(), 512), smaller_512.clone());
            bank.record_size(&smaller_512, UVec2::new(512, 512));
        }
        app.update();
        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&huge_mat)
                .unwrap()
                .base_color_texture
                .as_ref(),
            Some(&fallback_1024),
            "evicting a 1024 px thumbnail from bank must never let a 512 px thumbnail downgrade the card"
        );
    }

    #[test]
    fn setup_discover_ui_surface_creates_screen_sized_perspective_target() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<HudTheme>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<PreviewTextureBank>()
            .add_plugins(DiscoverWorldPlugin);
        app.world_mut().spawn((
            Window {
                resolution: bevy::window::WindowResolution::new(1920, 1080),
                ..default()
            },
            PrimaryWindow,
        ));
        app.update();

        let in_world = app.world().resource::<DiscoverInWorld>();
        assert_eq!(in_world.size, DISCOVER_UI_LOGICAL_SIZE);
        let rt_id = in_world
            .image
            .as_ref()
            .map(Handle::id)
            .expect("screen-sized RT handle");
        let assets = app.world().resource::<DiscoverWorldAssets>();
        assert_eq!(assets.rt_size, UVec2::new(1920, 1080));
        assert!(assets.surface_quad.is_some());

        let images = app.world().resource::<Assets<Image>>();
        let rt_img = images.get(rt_id).expect("rt image");
        assert_eq!(rt_img.texture_descriptor.size.width, 1920);
        assert_eq!(rt_img.texture_descriptor.size.height, 1080);
        assert_eq!(rt_img.texture_descriptor.mip_level_count, 1);

        let materials = app.world().resource::<Assets<DiscoverSurfaceMaterial>>();
        // The solid part takes part in the prepasses, the edge blends.
        for (handle, alpha_mode) in [
            (&assets.ui_material, AlphaMode::Mask(0.5)),
            (&assets.ui_edge_material, AlphaMode::Premultiplied),
        ] {
            let material = materials.get(handle.as_ref().unwrap()).unwrap();
            assert_eq!(material.surface_tex.id(), rt_id);
            assert_eq!(material.alpha_mode(), alpha_mode);
        }
    }

    #[test]
    fn held_and_release_frame_rays_project_onto_gallery_plane_past_occluder_and_bounds() {
        use bevy::input::{mouse::MouseButtonInput, ButtonState};
        use spatial_viewer_ui::{Action, ControlBindings, Input};

        let select_button = ControlBindings::default()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("select action bound to mouse button");

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .init_resource::<DiscoverGalleryBarHover>()
            .init_resource::<DiscoverCardReturnHover>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<RenderResolutionSettings>()
            .add_systems(Update, route_discover_pointer);

        let mut window = Window {
            resolution: WindowResolution::new(800, 600),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        let win = app.world_mut().spawn((window, PrimaryWindow)).id();
        let camera_pose = Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y);
        let projection = Projection::Perspective(PerspectiveProjection::default());
        let mut camera_component = Camera::default();
        camera_component.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(800, 600),
            scale_factor: 1.0,
        });
        camera_component.computed.clip_from_view = projection.get_clip_from_view();
        let camera = app
            .world_mut()
            .spawn((
                camera_component,
                projection,
                camera_pose,
                GlobalTransform::from(camera_pose),
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.0025,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
            ))
            .id();
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let root_pose = Transform::from_xyz(0.0, -geometry.bar_drop, 0.0);
        let surface_pose = root_pose * geometry.content_pose();
        app.world_mut().spawn((
            DiscoverGallerySurface,
            surface_pose,
            GlobalTransform::from(surface_pose),
            InheritedVisibility::VISIBLE,
        ));
        // Place a large occluder video strip closer to the camera (z = 5.0) right in front of the gallery.
        let occluder_pose = Transform::from_xyz(0.0, 0.0, 5.0).with_scale(Vec3::splat(20.0));
        app.world_mut().spawn((
            crate::video_strip::VideoStripPart::PlayPauseButton,
            crate::video_controls::VideoControlsOwner::Billboard(99),
            occluder_pose,
            GlobalTransform::from(occluder_pose),
            InheritedVisibility::VISIBLE,
        ));
        let slider_entity = app.world_mut().spawn_empty().id();
        {
            let mut in_world = app.world_mut().resource_mut::<DiscoverInWorld>();
            in_world.enabled = true;
            in_world.camera = Some(camera);
            in_world.size = DISCOVER_UI_LOGICAL_SIZE;
        }
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();

        // Without an active press, the occluder blocks the gallery ray.
        app.update();
        assert!(
            app.world().resource::<DiscoverUiPointer>().cursor.is_none(),
            "occluder must block ordinary hover rays"
        );

        // With an active slider press, held rays project onto the gallery plane past both
        // the occluder AND outside the gallery rectangle.
        app.world_mut().resource_mut::<DiscoverUiPointer>().pressed = Some(slider_entity);
        app.world_mut().write_message(MouseButtonInput {
            button: select_button,
            state: ButtonState::Pressed,
            window: win,
        });
        app.world_mut()
            .get_mut::<Window>(win)
            .unwrap()
            .set_cursor_position(Some(Vec2::new(650.0, 120.0)));
        app.update();
        let held_cursor = app
            .world()
            .resource::<DiscoverUiPointer>()
            .cursor
            .expect("held slider drag must project onto the gallery plane past occluders");
        assert!(held_cursor.x > DISCOVER_UI_LOGICAL_SIZE.x as f32 * 0.5);

        // Moving further right and releasing in the SAME frame still projects the release-frame
        // ray onto the gallery plane so sliders consume the final sample before clearing capture.
        app.world_mut()
            .get_mut::<Window>(win)
            .unwrap()
            .set_cursor_position(Some(Vec2::new(760.0, 100.0)));
        app.world_mut().write_message(MouseButtonInput {
            button: select_button,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        let release_cursor = app.world().resource::<DiscoverUiPointer>().cursor.expect(
            "release-frame slider motion must project onto the gallery plane past occluders",
        );
        assert!(
            release_cursor.x > held_cursor.x,
            "release-frame cursor ({release_cursor:?}) must advance beyond held sample ({held_cursor:?})"
        );
    }

    #[test]
    fn glyph_scale_uses_power_of_two_octaves_and_stays_sharp_at_grazing_oblique_angle() {
        let logical = DISCOVER_UI_LOGICAL_SIZE;
        let viewport_1080 = Vec2::new(1920.0, 1080.0);
        let viewport_4k = Vec2::new(3840.0, 2160.0);
        let persp = PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            near: 0.05,
            ..default()
        };
        let proj = Projection::Perspective(persp.clone());
        let clip_from_view = proj.get_clip_from_view();
        let geom = gallery_geometry(logical, BILLBOARD_WORLD_SIZE);
        let surface_world = GlobalTransform::from(Transform::from_scale(Vec3::new(
            geom.content.x,
            geom.content.y,
            1.0,
        )));
        let spawn_d = gallery_spawn_distance(&geom, Some(&persp));

        // At spawn distance: 1x on 1080p, 2x on 4K.
        let cam_spawn = GlobalTransform::from(
            Transform::from_xyz(0.0, 0.0, spawn_d).looking_at(Vec3::ZERO, Vec3::Y),
        );
        assert_eq!(
            compute_discover_glyph_scale(
                logical,
                1.0,
                &surface_world,
                &cam_spawn,
                clip_from_view,
                viewport_1080,
            ),
            1.0
        );
        assert_eq!(
            compute_discover_glyph_scale(
                logical,
                1.0,
                &surface_world,
                &cam_spawn,
                clip_from_view,
                viewport_4k,
            ),
            2.0
        );

        // Close at a steep grazing angle right next to the right edge (`X` button),
        // looking across the panel so the far left edge is STILL inside the frustum:
        // with true 3D perspective rendering (no flat-sheet `s_fit` cap), the near
        // edge's true pixel density must keep glyph scale at 8x rather than collapsing!
        let cam_grazing = GlobalTransform::from(
            Transform::from_xyz(geom.content.x * 0.52, geom.content.y * 0.25, 0.45).looking_at(
                Vec3::new(-geom.content.x * 0.45, geom.content.y * 0.1, 0.0),
                Vec3::Y,
            ),
        );
        let grazing_scale = compute_discover_glyph_scale(
            logical,
            1.0,
            &surface_world,
            &cam_grazing,
            clip_from_view,
            viewport_1080,
        );
        assert_eq!(
            grazing_scale, 8.0,
            "close grazing angle with far edge in view must not collapse glyph scale"
        );

        // Looking completely away from the panel falls back cleanly to 1x.
        let cam_away = GlobalTransform::from(
            Transform::from_xyz(0.0, 0.0, 3.0).looking_at(Vec3::new(0.0, 0.0, 10.0), Vec3::Y),
        );
        assert_eq!(
            compute_discover_glyph_scale(
                logical,
                8.0,
                &surface_world,
                &cam_away,
                clip_from_view,
                viewport_1080,
            ),
            1.0
        );
    }

    #[test]
    fn glyph_scale_hysteresis_prevents_oscillation_and_returns_to_spawn_octave() {
        let logical = DISCOVER_UI_LOGICAL_SIZE;
        let viewport_1080 = Vec2::new(1920.0, 1080.0);
        let viewport_4k = Vec2::new(3840.0, 2160.0);
        let persp = PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            near: 0.05,
            ..default()
        };
        let proj = Projection::Perspective(persp.clone());
        let clip_from_view = proj.get_clip_from_view();
        let geom = gallery_geometry(logical, BILLBOARD_WORLD_SIZE);
        let surface_world = GlobalTransform::from(Transform::from_scale(Vec3::new(
            geom.content.x,
            geom.content.y,
            1.0,
        )));
        let spawn_d = gallery_spawn_distance(&geom, Some(&persp));

        // Fly close enough to step up to 4x (`max_px_per_logical ~ 2.95`).
        let cam_close = GlobalTransform::from(
            Transform::from_xyz(0.0, 0.0, spawn_d / 3.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        let up = compute_discover_glyph_scale(
            logical,
            2.0,
            &surface_world,
            &cam_close,
            clip_from_view,
            viewport_1080,
        );
        assert_eq!(up, 4.0);

        // Tiny 4% pull-back jitter must hold 4x without oscillating.
        let cam_jitter = GlobalTransform::from(
            Transform::from_xyz(0.0, 0.0, (spawn_d / 3.0) * 1.04).looking_at(Vec3::ZERO, Vec3::Y),
        );
        assert_eq!(
            compute_discover_glyph_scale(
                logical,
                up,
                &surface_world,
                &cam_jitter,
                clip_from_view,
                viewport_1080,
            ),
            4.0,
            "small distance jitter must not oscillate glyph octave"
        );

        // Backing out to spawn distance cleanly returns to 1x on 1080p and 2x on 4K.
        let cam_spawn = GlobalTransform::from(
            Transform::from_xyz(0.0, 0.0, spawn_d).looking_at(Vec3::ZERO, Vec3::Y),
        );
        assert_eq!(
            compute_discover_glyph_scale(
                logical,
                8.0,
                &surface_world,
                &cam_spawn,
                clip_from_view,
                viewport_1080,
            ),
            1.0
        );
        assert_eq!(
            compute_discover_glyph_scale(
                logical,
                8.0,
                &surface_world,
                &cam_spawn,
                clip_from_view,
                viewport_4k,
            ),
            2.0
        );
    }

    #[test]
    fn sync_perspective_surface_propagates_glyph_scale_and_preserves_screen_rt_viewport() {
        use bevy::app::{HierarchyPropagatePlugin, PropagateSet};
        use bevy::ui::ComputedUiRenderTargetInfo;

        let mut app = App::new();
        app.add_plugins(HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(
            PostUpdate,
        ));
        app.init_resource::<UiScale>();
        app.init_resource::<PauseMenuState>();
        app.init_resource::<DiscoverInWorld>();
        app.init_resource::<DiscoverWorldAssets>();
        app.init_resource::<DiscoverSurfacePerspective>();
        app.add_systems(
            PostUpdate,
            (
                sync_discover_perspective_surface,
                bevy::ui::update::propagate_ui_target_cameras,
                restore_discover_camera_target_info,
                ApplyDeferred,
            )
                .chain()
                .before(PropagateSet::<ComputedUiRenderTargetInfo>::default()),
        );

        let rt_size = UVec2::new(1920, 1080);
        app.world_mut()
            .resource_mut::<DiscoverWorldAssets>()
            .rt_size = rt_size;
        let ui_cam = app
            .world_mut()
            .spawn((
                Camera {
                    viewport: Some(Viewport {
                        physical_size: rt_size,
                        ..default()
                    }),
                    ..default()
                },
                DiscoverUiCamera,
            ))
            .id();
        let ui_root = app
            .world_mut()
            .spawn((Node::default(), UiTargetCamera(ui_cam), DiscoverUiRoot))
            .id();
        let ui_child = app
            .world_mut()
            .spawn((Node::default(), ChildOf(ui_root)))
            .id();

        let geom = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let persp = PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            near: 0.05,
            ..default()
        };
        let spawn_d = gallery_spawn_distance(&geom, Some(&persp));
        let proj = Projection::Perspective(persp);
        let mut fly_cam = Camera::default();
        fly_cam.computed.target_info = Some(RenderTargetInfo {
            physical_size: rt_size,
            scale_factor: 1.0,
        });
        fly_cam.computed.clip_from_view = proj.get_clip_from_view();
        app.world_mut().spawn((
            fly_cam,
            proj,
            Transform::from_xyz(0.0, 0.0, spawn_d / 6.0).looking_at(Vec3::ZERO, Vec3::Y),
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
        ));
        let surface_tf = Transform::from_scale(Vec3::new(geom.content.x, geom.content.y, 1.0));
        app.world_mut()
            .spawn((Transform::IDENTITY, DiscoverGalleryBillboard));
        app.world_mut().spawn((surface_tf, DiscoverGallerySurface));
        {
            let mut in_world = app.world_mut().resource_mut::<DiscoverInWorld>();
            in_world.enabled = true;
            in_world.camera = Some(ui_cam);
            in_world.root = Some(ui_root);
            in_world.size = DISCOVER_UI_LOGICAL_SIZE;
            in_world.scale_factor = 1.0;
        }
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();

        app.update();

        let child_info = app
            .world()
            .get::<ComputedUiRenderTargetInfo>(ui_child)
            .expect("child UI node must inherit virtual ComputedUiRenderTargetInfo");
        assert_eq!(child_info.scale_factor(), 8.0);
        assert_eq!(
            child_info.physical_size(),
            (DISCOVER_UI_LOGICAL_SIZE.as_vec2() * 8.0)
                .round()
                .as_uvec2()
        );
        let cam_after = app.world().get::<Camera>(ui_cam).unwrap();
        assert_eq!(
            cam_after.physical_viewport_size(),
            Some(rt_size),
            "DiscoverUiCamera physical viewport must remain strictly fixed at screen rt_size"
        );
        let perspective = *app.world().resource::<DiscoverSurfacePerspective>();
        assert!(perspective.active);
        assert_eq!(perspective.surface_world, surface_tf.to_matrix());
        assert_eq!(
            perspective.virtual_size,
            (DISCOVER_UI_LOGICAL_SIZE.as_vec2() * 8.0).round()
        );
    }

    /// A scene with one square picture and one closed folder holding two,
    /// each centered where given.
    fn scene_of(picture: Option<Vec3>, folder: Option<Vec3>) -> ExplorerScene {
        let point = |image_id: usize, group: Option<&str>| -> spatial_api::ProjectionPoint {
            serde_json::from_value(serde_json::json!({
                "image_id": image_id,
                "path": format!("{image_id}.png"),
                "position": [0.0, 0.0, 0.0],
                "group": group.map(|key| serde_json::json!({
                    "key": key, "index": [0, 0, 0], "offset": [0.0, 0.0, 0.0],
                })),
                "width": 512,
                "height": 512,
                "media_type": "image",
                "duration_seconds": null,
                "coordinate_labels": [null, null, null],
            }))
            .unwrap()
        };
        let mut scene = crate::tests::test_scene();
        std::sync::Arc::make_mut(&mut scene.projection).points = picture
            .iter()
            .map(|_| point(1, None))
            .chain(
                folder
                    .iter()
                    .flat_map(|_| [point(2, Some("album")), point(3, Some("album"))]),
            )
            .collect();
        let laid_out = crate::folders::lay_out_points(
            &scene.projection,
            &crate::folders::FolderLayoutInput {
                cube_size: BILLBOARD_WORLD_SIZE,
                open: Default::default(),
                origin: Vec3::ZERO,
                anchor: None,
                revision: 0,
                arrangement: crate::folders::ManualArrangement::default().snapshot(),
            },
        );
        scene.image_points = laid_out.points;
        scene.folders = laid_out.folders;
        for shown in &mut scene.image_points {
            shown.position = if shown.image_id == 1 { picture } else { folder }.unwrap();
        }
        for shown in &mut scene.folders.folders {
            shown.center = folder.unwrap();
        }
        assert_eq!(scene.folders.folders.len(), usize::from(folder.is_some()));
        scene
    }

    fn wide_perspective(aspect_ratio: f32) -> PerspectiveProjection {
        PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio,
            ..default()
        }
    }

    fn set_camera(app: &mut App, pose: Transform, perspective: &PerspectiveProjection) {
        let world = app.world_mut();
        let mut cameras =
            world.query_filtered::<(&mut Transform, &mut Projection), With<FlyCamera>>();
        let (mut transform, mut projection) = cameras.single_mut(world).unwrap();
        *transform = pose;
        *projection = Projection::Perspective(perspective.clone());
    }

    /// The least distance, in steps of the scene's 32-bit float depth buffer,
    /// by which `front` lies before `behind` on the lines of sight through a
    /// grid over `front`. Both go through the same single-precision matrices
    /// as on the GPU. `None` where they never overlap.
    fn depth_steps_between(
        camera: &Transform,
        perspective: &PerspectiveProjection,
        front: [Vec3; 4],
        behind: [Vec3; 4],
    ) -> Option<i64> {
        use bevy::camera::CameraProjection;
        let clip_from_world = perspective.get_clip_from_view() * camera.to_matrix().inverse();
        let depth = |point: Vec3| {
            let clip = clip_from_world * point.extend(1.0);
            (clip.z / clip.w).to_bits() as i64
        };
        let eye = camera.translation;
        let [corner, right, _, up] = behind;
        let (across, along) = (right - corner, up - corner);
        let normal = across.cross(along).normalize();
        let steps = 24;
        (0..=steps)
            .flat_map(|x| (0..=steps).map(move |y| (x, y)))
            .filter_map(|(x, y)| {
                let (u, v) = (x as f32 / steps as f32, y as f32 / steps as f32);
                let seen = front[0] + (front[1] - front[0]) * u + (front[3] - front[0]) * v;
                let sight = seen - eye;
                let reach = (corner - eye).dot(normal) / sight.dot(normal);
                let hit = eye + sight * reach;
                let local = hit - corner;
                let inside = (0.0..=1.0).contains(&(local.dot(across) / across.length_squared()))
                    && (0.0..=1.0).contains(&(local.dot(along) / along.length_squared()));
                let visible = (hit - eye).dot(*camera.forward()) > perspective.near;
                (reach > 0.0 && inside && visible).then(|| depth(seen) - depth(hit))
            })
            .min()
    }

    /// Far more than the rounding of the scene's matrices moves a depth, so
    /// neither surface flickers through the other.
    const SAFE_DEPTH_STEPS: i64 = 1_000;

    fn assert_gallery_in_front(
        app: &mut App,
        camera: &Transform,
        perspective: &PerspectiveProjection,
        obstacles: &[[Vec3; 4]],
        context: &str,
    ) -> Transform {
        let entity = gallery_entity(app).expect("gallery");
        let pose = *app.world().get::<Transform>(entity).unwrap();
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let mut overlaps = 0;
        for front in gallery_quads(&pose, &geometry) {
            for &behind in obstacles {
                if let Some(steps) = depth_steps_between(camera, perspective, front, behind) {
                    overlaps += 1;
                    assert!(
                        steps > SAFE_DEPTH_STEPS,
                        "{context}: only {steps} depth steps in front"
                    );
                }
            }
        }
        assert!(overlaps > 0, "{context}: the obstacle must be in the way");
        pose
    }

    #[test]
    fn the_drag_bar_follows_a_theme_change() {
        let mut app = App::new();
        app.init_resource::<HudTheme>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<DiscoverSurfaceMaterial>>()
            .init_resource::<DiscoverWorldAssets>()
            .add_systems(Update, restyle_gallery);
        let mut materials = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
        let material = materials.add(icon_material(Handle::default(), Color::WHITE));
        let solid = materials.add(bar_solid_material(Handle::default()));
        let mut assets = app.world_mut().resource_mut::<DiscoverWorldAssets>();
        assets.bar_material = Some(material.clone());
        assets.bar_solid_material = Some(solid.clone());
        let mut drawn = |change: bool| {
            if change {
                let mut theme = app.world_mut().resource_mut::<HudTheme>();
                theme.0.ink.secondary = theme.0.ink.disabled;
            }
            app.update();
            let materials = app.world().resource::<Assets<StandardMaterial>>();
            let [texture, solid] = [&material, &solid].map(|it| {
                materials
                    .get(it)
                    .unwrap()
                    .base_color_texture
                    .clone()
                    .unwrap()
            });
            assert_eq!(texture, solid);
            let images = app.world().resource::<Assets<Image>>();
            (texture.id(), images.get(&texture).unwrap().data.clone())
        };
        let before = drawn(false);
        assert_eq!(drawn(false).0, before.0, "nothing is redrawn while idle");
        assert_ne!(drawn(true).1, before.1);
    }

    #[test]
    fn discover_opens_in_front_of_nearer_pictures_folders_windows_and_cards() {
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let half = Vec2::splat(BILLBOARD_WORLD_SIZE * 0.5);
        // The last window is so narrow that Discover opens 1,200 units away.
        for (origin, aspect) in [
            (Vec3::ZERO, 16.0 / 9.0),
            (Vec3::splat(3000.0), 32.0 / 9.0),
            (Vec3::new(20_000.0, -6_000.0, 15_000.0), 16.0 / 9.0),
            (Vec3::splat(3000.0), 0.01),
        ] {
            let camera = Transform::from_translation(origin)
                .with_rotation(crate::fly_camera_rotation(0.7, -0.3));
            let perspective = wide_perspective(aspect);
            let ahead = |depth: f32| camera.translation + camera.forward() * depth;
            let distance = gallery_spawn_distance(&geometry, Some(&perspective));
            for depth in [0.13, 0.25, 0.6, 2.0, 5.0, 7.0, 7.3, 150.0, 1_150.0] {
                if depth > distance * 1.2 {
                    continue;
                }
                let picture = billboard_view_corners(ahead(depth), camera.rotation, half);
                for kind in ["picture", "folder", "window", "card"] {
                    let mut app = lifecycle_app();
                    set_camera(&mut app, camera, &perspective);
                    let obstacles = match kind {
                        "picture" => {
                            app.insert_resource(scene_of(Some(ahead(depth)), None));
                            vec![picture]
                        }
                        "folder" => {
                            // Its nearest corner, not its center, is `depth` away.
                            let reach =
                                Vec3::splat(BILLBOARD_WORLD_SIZE * 0.5).dot(camera.forward().abs());
                            let scene = scene_of(None, Some(ahead(depth + reach)));
                            let folder = &scene.folders.folders[0];
                            let faces =
                                crate::scene_obstacles::box_faces(folder.center, folder.size * 0.5);
                            app.insert_resource(scene);
                            faces.to_vec()
                        }
                        "window" => {
                            let bounds = Rect::from_center_size(Vec2::ZERO, half * 2.0);
                            let pose = Transform::from_translation(ahead(depth))
                                .with_rotation(camera.rotation);
                            app.world_mut().spawn((
                                pose,
                                GlobalTransform::from(pose),
                                InheritedVisibility::VISIBLE,
                                Placeable {
                                    grab: bounds,
                                    bounds,
                                },
                            ));
                            vec![picture]
                        }
                        _ => {
                            app.world_mut()
                                .resource_mut::<PauseMenuState>()
                                .close_discovery();
                            app.world_mut()
                                .resource_mut::<Panel>()
                                .world_commands
                                .push_back(DiscoverWorldCommand::SpawnBillboard {
                                    digest: "dig".into(),
                                    tile_rect: Rect::new(0.0, 0.0, 100.0, 100.0),
                                    bucket: 256,
                                });
                            app.update();
                            let card = card_entity(&mut app, "dig").unwrap();
                            let mut pose = app.world_mut().get_mut::<Transform>(card).unwrap();
                            pose.translation = ahead(depth);
                            app.world_mut()
                                .resource_mut::<PauseMenuState>()
                                .open_discovery();
                            vec![picture]
                        }
                    };
                    app.update();
                    let context = format!("{kind} {depth} away, from {origin}");
                    let pose = assert_gallery_in_front(
                        &mut app,
                        &camera,
                        &perspective,
                        &obstacles,
                        &context,
                    );
                    // It fills the same share of the view however near it stands.
                    let middle =
                        pose.transform_point(geometry.placeable().bounds.center().extend(0.0));
                    let distance = (middle - camera.translation).dot(*camera.forward());
                    assert!(
                        distance > perspective.near,
                        "{context}: before the near plane"
                    );
                    let visible = 2.0 * distance * (perspective.fov * 0.5).tan();
                    let share = (geometry.footprint * pose.scale.truncate())
                        / Vec2::new(visible * aspect, visible);
                    let share = share.max_element();
                    assert!(
                        (share - GALLERY_VIEW_SHARE).abs() < 5e-3,
                        "{context}: fills {share} of the view"
                    );
                }
            }
        }
    }

    #[test]
    fn a_picture_is_in_the_way_by_the_shape_that_is_drawn() {
        use crate::image_loading::{make_test_resident, ImageLoadingState};
        use bevy::ecs::system::RunSystemOnce;

        let mut world = World::new();
        world.init_resource::<Assets<Image>>();
        world.insert_resource(ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 4, 0));
        let scene = scene_of(Some(Vec3::ZERO), None);
        let mut point = scene.image_points[0].clone();
        world.insert_resource(scene);
        let half_extent = |world: &mut World| {
            world
                .run_system_once(|obstacles: SceneObstacles| {
                    let camera = Transform::from_xyz(0.0, 0.0, 50.0);
                    let [a, b, c, _] = obstacles.collect(&camera)[0].quad;
                    Vec2::new(a.distance(b), b.distance(c)) * 0.5
                })
                .unwrap()
        };
        let listed = Vec2::splat(BILLBOARD_WORLD_SIZE * 0.5);
        assert!(half_extent(&mut world).abs_diff_eq(listed, 1e-4));
        point.source_size = Some(UVec2::new(400, 100));
        make_test_resident(&mut world, point);
        let drawn = listed * Vec2::new(1.0, 0.25);
        assert!(half_extent(&mut world).abs_diff_eq(drawn, 1e-4));
    }

    #[test]
    fn discover_stays_past_the_near_plane_when_something_crosses_it() {
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let half = Vec2::splat(BILLBOARD_WORLD_SIZE * 0.5);
        let perspective = wide_perspective(16.0 / 9.0);
        for origin in [Vec3::ZERO, Vec3::new(20_000.0, -6_000.0, 15_000.0)] {
            let camera = Transform::from_translation(origin)
                .with_rotation(crate::fly_camera_rotation(0.7, -0.3));
            for (depth, tilt) in [(0.1, 0.0), (0.1001, 0.0), (0.5, 60.0_f32), (-0.2, -80.0)] {
                let center = origin + camera.forward() * depth;
                let rotation = camera.rotation * Quat::from_rotation_y(tilt.to_radians());
                let obstacle = billboard_view_corners(center, rotation, half);
                let pose = gallery_pose(
                    Some((&camera, Some(&perspective))),
                    &geometry,
                    &[obstacle],
                    BILLBOARD_WORLD_SIZE,
                );
                let nearest = gallery_quads(&pose, &geometry)
                    .iter()
                    .flatten()
                    .map(|corner| (*corner - origin).dot(*camera.forward()))
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    nearest > perspective.near,
                    "{depth} away, tilted {tilt}, from {origin}: {nearest}"
                );
            }
        }
    }

    #[test]
    fn a_picture_behind_the_gallery_turns_with_the_view_without_cutting_through() {
        let half = Vec2::splat(BILLBOARD_WORLD_SIZE * 0.5);
        let perspective = wide_perspective(16.0 / 9.0);
        // As near as 1.8, only the near plane limits how far in front it opens.
        for depth in [1.8, 2.5, 4.0, 6.0, 8.0] {
            let mut app = lifecycle_app();
            let camera = Transform::IDENTITY;
            set_camera(&mut app, camera, &perspective);
            let center = Vec3::NEG_Z * depth;
            app.insert_resource(scene_of(Some(center), None));
            app.update();
            let entity = gallery_entity(&mut app).unwrap();
            let gallery = *app.world().get::<Transform>(entity).unwrap();
            for (yaw, pitch) in [(25.0, 0.0), (-25.0, 0.0), (0.0, 25.0), (15.0, -15.0_f32)] {
                let turned =
                    Quat::from_euler(EulerRot::YXZ, f32::to_radians(yaw), pitch.to_radians(), 0.0);
                for corner in billboard_view_corners(center, turned, half) {
                    let before = (gallery.rotation.inverse() * (corner - gallery.translation)).z;
                    assert!(
                        before < 0.0,
                        "{depth} away, turned {yaw}/{pitch}: a corner stands {before} before it"
                    );
                }
            }
        }
    }

    #[test]
    fn discover_comes_back_in_front_only_when_asked_for_again() {
        let mut app = lifecycle_app();
        app.update();
        let entity = gallery_entity(&mut app).unwrap();
        let first = *app.world().get::<Transform>(entity).unwrap();
        let moved = first.with_translation(first.translation + Vec3::new(9.0, 1.0, -30.0));
        *app.world_mut().get_mut::<Transform>(entity).unwrap() = moved;
        let camera = Transform::from_xyz(40.0, 2.0, 10.0)
            .with_rotation(crate::fly_camera_rotation(2.0, 0.1));
        let perspective = wide_perspective(16.0 / 9.0);
        set_camera(&mut app, camera, &perspective);
        for _ in 0..3 {
            app.update();
        }
        assert_eq!(
            app.world().get::<Transform>(entity),
            Some(&moved),
            "open, Discover stays where it was left"
        );

        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.update();
        assert_eq!(gallery_entity(&mut app), Some(entity), "the same gallery");
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        assert_eq!(
            app.world().get::<Transform>(entity),
            Some(&gallery_pose(
                Some((&camera, Some(&perspective))),
                &geometry,
                &[],
                BILLBOARD_WORLD_SIZE,
            ))
        );
    }

    fn pop_out(app: &mut App, digest: &str) -> (Entity, Transform) {
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: digest.into(),
                tile_rect: Rect::new(0.0, 0.0, 100.0, 100.0),
                bucket: 256,
            });
        app.update();
        let card = card_entity(app, digest).unwrap();
        (card, *app.world().get::<Transform>(card).unwrap())
    }

    #[test]
    fn a_popped_out_card_dodges_only_what_it_would_flicker_against() {
        let half = Vec2::splat(BILLBOARD_WORLD_SIZE * 0.5);
        let perspective = wide_perspective(16.0 / 9.0);
        let camera = Transform::from_xyz(300.0, -40.0, 90.0)
            .with_rotation(crate::fly_camera_rotation(0.7, -0.3));
        let ahead = |depth: f32| camera.translation + camera.forward() * depth;
        let popped_out = |picture: Option<Vec3>| {
            let mut app = lifecycle_app();
            app.world_mut()
                .resource_mut::<PauseMenuState>()
                .close_discovery();
            set_camera(&mut app, camera, &perspective);
            app.insert_resource(scene_of(picture, None));
            pop_out(&mut app, "dig").1
        };
        let alone = popped_out(None);
        let depth = (alone.translation - camera.translation).dot(*camera.forward());
        for clear in [1.0, depth - 0.5, depth + 0.5] {
            assert_eq!(popped_out(Some(ahead(clear))), alone, "{clear} away");
        }
        for offset in [-0.05, 0.0, 0.0001, 0.05] {
            let center = ahead(depth + offset);
            let card = popped_out(Some(center));
            let quad = billboard_view_corners(
                card.translation,
                card.rotation,
                half * card.scale.truncate(),
            );
            let picture = billboard_view_corners(center, camera.rotation, half);
            let steps = depth_steps_between(&camera, &perspective, quad, picture).unwrap();
            assert!(steps > SAFE_DEPTH_STEPS, "{offset}: {steps} depth steps");
            assert!(card.scale.x > 0.95, "{offset}: shrunk to {}", card.scale.x);
        }
    }

    #[test]
    fn discover_makes_way_for_a_card_without_backing_into_another() {
        let perspective = wide_perspective(16.0 / 9.0);
        let camera = Transform::IDENTITY;
        let mut app = lifecycle_app();
        set_camera(&mut app, camera, &perspective);
        app.update();
        let gallery = gallery_entity(&mut app).unwrap();
        let before = *app.world().get::<Transform>(gallery).unwrap();
        let (other, _) = pop_out(&mut app, "other");
        *app.world_mut().get_mut::<Transform>(gallery).unwrap() = before;
        // Behind Discover, where moving back would take it.
        let behind = Transform::from_translation(before.translation.with_x(0.0).with_y(0.0))
            * Transform::from_xyz(0.0, 0.0, -0.9);
        *app.world_mut().get_mut::<Transform>(other).unwrap() = behind;
        pop_out(&mut app, "dig");
        let half = Vec2::splat(BILLBOARD_WORLD_SIZE * 0.5);
        let card = billboard_view_corners(behind.translation, behind.rotation, half);
        assert_gallery_in_front(&mut app, &camera, &perspective, &[card], "another card");
    }

    #[test]
    fn a_shrunken_gallery_is_not_pushed_through_a_gap_in_the_scene() {
        let half = Vec2::splat(BILLBOARD_WORLD_SIZE * 0.5);
        let perspective = wide_perspective(16.0 / 9.0);
        let camera = Transform::IDENTITY;
        // Above and to the right, so the middle of the view is free.
        let center = Vec3::new(3.0, 3.0, -4.0);
        let picture = billboard_view_corners(center, camera.rotation, half);
        let mut app = lifecycle_app();
        set_camera(&mut app, camera, &perspective);
        app.insert_resource(scene_of(Some(center), None));
        app.update();
        let (_, card) = pop_out(&mut app, "dig");
        let gallery = assert_gallery_in_front(
            &mut app,
            &camera,
            &perspective,
            &[picture],
            "after a pop-out",
        );
        assert!(card.translation.z > gallery.translation.z, "card in front");
    }

    #[test]
    fn a_card_popped_out_between_scene_and_gallery_leaves_a_gap_to_both() {
        let half = Vec2::splat(BILLBOARD_WORLD_SIZE * 0.5);
        let perspective = wide_perspective(16.0 / 9.0);
        let camera = Transform::IDENTITY;
        // Behind the gallery there is room for it to move back, then not.
        for (depth, moves) in [(40.0, true), (9.5, false), (3.0, false)] {
            let center = Vec3::NEG_Z * depth;
            let picture = billboard_view_corners(center, camera.rotation, half);
            let mut app = lifecycle_app();
            set_camera(&mut app, camera, &perspective);
            app.insert_resource(scene_of(Some(center), None));
            app.update();
            let gallery = gallery_entity(&mut app).unwrap();
            let before = *app.world().get::<Transform>(gallery).unwrap();
            app.world_mut()
                .resource_mut::<Panel>()
                .world_commands
                .push_back(DiscoverWorldCommand::SpawnBillboard {
                    digest: "dig".into(),
                    tile_rect: Rect::new(0.0, 0.0, 100.0, 100.0),
                    bucket: 256,
                });
            app.update();
            let after = assert_gallery_in_front(
                &mut app,
                &camera,
                &perspective.clone(),
                &[picture],
                &format!("picture {depth} away, after a pop-out"),
            );
            assert_eq!(after != before, moves, "picture {depth} away");
            let card = card_entity(&mut app, "dig").unwrap();
            let card_pose = *app.world().get::<Transform>(card).unwrap();
            let card_quad = billboard_view_corners(
                card_pose.translation,
                card_pose.rotation,
                half * card_pose.scale.truncate(),
            );
            let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
            for behind in gallery_quads(&after, &geometry)
                .into_iter()
                .chain([picture])
            {
                if let Some(steps) = depth_steps_between(&camera, &perspective, card_quad, behind) {
                    assert!(steps > SAFE_DEPTH_STEPS, "{depth}: {steps} depth steps");
                }
            }
            if moves {
                continue;
            }
            for yaw in [-25.0_f32, 25.0] {
                let turned = billboard_view_corners(
                    card_pose.translation,
                    Quat::from_rotation_y(yaw.to_radians()),
                    half * card_pose.scale.truncate(),
                );
                for corner in turned {
                    let before = (after.rotation.inverse() * (corner - after.translation)).z;
                    assert!(before > 0.0, "{depth}, turned {yaw}: {before} before it");
                }
            }
        }
    }
}
