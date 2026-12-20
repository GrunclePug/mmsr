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
//! Review tiles can also become world billboards: Expand spawns a card at its
//! tile slot pose (slightly larger than the slot), Minimize animates it back to
//! the slot shrinking into place and despawns it, and double-click spawns a
//! billboard in front of the camera while keeping the tile's image and icon
//! state. World cards stay alive when the gallery billboard closes, and their
//! tile icons keep reflecting the Minimize state.

use std::collections::HashSet;
use std::sync::Arc;

use bevy::asset::RenderAssetUsages;
use bevy::camera::{ClearColorConfig, ImageRenderTarget, RenderTarget, RenderTargetInfo, Viewport};
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::ui::UiSystems;
use bevy::window::{CursorOptions, PrimaryWindow};
use spatial_viewer_ui::discovery_panel::Panel;
use spatial_viewer_ui::hover_tip::HoverTipRoot;
use spatial_viewer_ui::hud_style::{ui_color, HudIcon, HudTheme};
use spatial_viewer_ui::{
    handle_pause_menu_buttons, update_pause_panels, BillboardFacingAxis, BillboardFacingSettings,
    ComboScrim, ComboTip, ContextMenu, ContextMenuRootMarker, ContextMenuSystems,
    ControlPanelState, DiscoverInWorld, DiscoverTileCommand, DiscoverUiMode, DiscoverUiPointer,
    DiscoverWorldCommand, MenuCombobox, PauseMenuState, PreviewTextureBank,
    RenderResolutionSettings, UiPointerInput, ViewSettings, ViewerUiPanel,
};

use crate::base_atlas::{combine_billboard_hit, BaseBillboardAtlas};
use crate::image_loading::{
    billboard_rotation, content_half_extents, BillboardMesh, BillboardSurfaceAssets, MediaBillboard,
};
use crate::image_morph::ImageMorph;
use crate::live_windows::{
    view_cursor_position, FramedSurfaceGeometry, LivePassthrough, LiveWindowBar, LiveWindowContent,
};
use crate::manual_spacing::{
    cursor_world_ray_at, BillboardHit, Placeable, SelectionState, TranslateGizmo,
};
use crate::point_cloud::ViewBounds;
use crate::video_controls::ray_rect_hit;
use crate::video_strip::VideoStripHitQuery;
use crate::{ExplorerScene, FlyCamera, RightDragCursorState, BILLBOARD_WORLD_SIZE};

/// Logical size of the offscreen Discover UI texture (16:9, matching the
/// billboard's content aspect).
pub(crate) const DISCOVER_UI_LOGICAL_SIZE: UVec2 = UVec2::new(1600, 900);
/// World scale of the gallery billboard's width relative to `BILLBOARD_WORLD_SIZE`.
const GALLERY_SCALE: f32 = 1.75;
/// How far in front of the camera the gallery billboard is first placed.
const GALLERY_DISTANCE: f32 = BILLBOARD_WORLD_SIZE * 2.6;
/// How far in front of the camera a double-click card appears.
const CARD_FRONT_DISTANCE: f32 = BILLBOARD_WORLD_SIZE * 1.8;
/// Square footprint of a double-click billboard.
const CARD_WORLD: f32 = BILLBOARD_WORLD_SIZE * 0.72;
/// Expand starts a little larger than its tile slot so Minimize visibly
/// shrinks it into place.
const EXPAND_GROWTH: f32 = 1.4;
/// Tiny toward-camera standoff that keeps an expanded card from z-fighting
/// with the gallery billboard plane.
const GALLERY_STANDOFF_FRACTION: f32 = 0.004;
/// Duration of the Minimize animation.
const MINIMIZE_SECS: f32 = 0.28;
/// Fraction of a world card's square footprint occupied by its Minimize icon
/// and its inset from the top-right corner.
const CARD_ICON_FRACTION: f32 = 0.12;
const CARD_ICON_MARGIN: f32 = 0.03;
/// Synthetic billboard image ids for Discover-owned billboards start well
/// above any catalog image id.
const SYNTHETIC_IMAGE_ID_BASE: usize = 1 << 60;

pub(crate) struct DiscoverWorldPlugin;

impl Plugin for DiscoverWorldPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<DiscoverWorldAssets>()
            .init_resource::<DiscoverGalleryBarHover>()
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
                    style_gallery_bar,
                    drain_world_commands,
                    sync_card_textures,
                    animate_minimizing_cards,
                )
                    .chain()
                    .after(ContextMenuSystems::Render),
            );
    }
}

#[derive(Resource)]
struct DiscoverWorldAssets {
    quad: Option<Handle<Mesh>>,
    ui_material: Option<Handle<StandardMaterial>>,
    bar_material: Option<Handle<StandardMaterial>>,
    bar_hovered_material: Option<Handle<StandardMaterial>>,
    minimize_icon_material: Option<Handle<StandardMaterial>>,
    next_image_id: usize,
}

impl Default for DiscoverWorldAssets {
    fn default() -> Self {
        Self {
            quad: None,
            ui_material: None,
            bar_material: None,
            bar_hovered_material: None,
            minimize_icon_material: None,
            next_image_id: SYNTHETIC_IMAGE_ID_BASE,
        }
    }
}

#[derive(Resource, Default)]
struct DiscoverGalleryBarHover {
    hovered: bool,
}

impl DiscoverWorldAssets {
    fn next_image_id(&mut self) -> usize {
        let id = self.next_image_id;
        self.next_image_id = self.next_image_id.wrapping_add(1);
        id
    }
}

/// The offscreen UI camera that renders the Discover panel into its texture.
#[derive(Component)]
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

/// One Review image card living in the world.
#[derive(Component)]
struct DiscoverWorldCard {
    digest: String,
    material: Handle<StandardMaterial>,
    tile_rect: Rect,
    bucket: u32,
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
}

fn gallery_geometry(size: UVec2, world_size: f32) -> FramedSurfaceGeometry {
    let width = world_size * GALLERY_SCALE;
    let pixel_world = width / size.x.max(1) as f32;
    FramedSurfaceGeometry::from_pixel_size(size, pixel_world)
}

fn bar_material(color: Color) -> StandardMaterial {
    StandardMaterial {
        base_color: color,
        unlit: true,
        cull_mode: None,
        fog_enabled: false,
        ..default()
    }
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

fn ui_material(texture: Handle<Image>) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(texture),
        alpha_mode: AlphaMode::Opaque,
        cull_mode: None,
        unlit: true,
        fog_enabled: false,
        ..default()
    }
}

fn icon_material(texture: Handle<Image>) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(texture),
        alpha_mode: AlphaMode::Mask(0.05),
        cull_mode: None,
        unlit: true,
        fog_enabled: false,
        ..default()
    }
}

#[allow(clippy::too_many_arguments)]
fn setup_discover_ui_surface(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut in_world: ResMut<DiscoverInWorld>,
    mut assets: ResMut<DiscoverWorldAssets>,
    view_settings: Option<Res<ViewSettings>>,
    gallery: Option<Res<crate::ui_gallery::UiGalleryRun>>,
    theme: Res<HudTheme>,
) {
    let size = DISCOVER_UI_LOGICAL_SIZE;
    let mut image = Image::new_fill(
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Bgra8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT;
    let texture = images.add(image);
    let clear = ui_color(theme.void.background.bottom);
    let camera = commands
        .spawn((
            Camera2d,
            Camera {
                order: 4,
                is_active: false,
                clear_color: ClearColorConfig::Custom(clear),
                ..default()
            },
            RenderTarget::Image(ImageRenderTarget {
                handle: texture.clone(),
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
    assets.quad = Some(meshes.add(Rectangle::new(1.0, 1.0)));
    assets.ui_material = Some(materials.add(ui_material(texture.clone())));
    assets.bar_material =
        Some(materials.add(bar_material(ui_color(theme.ink.secondary.with_alpha(1.0)))));
    assets.bar_hovered_material =
        Some(materials.add(bar_material(ui_color(theme.ink.primary.with_alpha(1.0)))));
    assets.minimize_icon_material = Some(materials.add(icon_material(HudIcon::Minimize.handle())));
    let mode = view_settings
        .as_deref()
        .map_or(DiscoverUiMode::InWorld, |settings| {
            settings.discover_ui_mode
        });
    in_world.enabled = gallery.is_none() && mode.is_in_world();
    in_world.camera = Some(camera);
    in_world.image = Some(texture);
    in_world.root = Some(root);
    in_world.size = size;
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

/// Moves the Discover UI between the window-root pause overlay and the
/// offscreen UI tree, syncs the offscreen camera target, and activates it only
/// while Discover is open in the world.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn sync_discover_ui_surface(
    mut commands: Commands,
    pause: Res<PauseMenuState>,
    in_world: Res<DiscoverInWorld>,
    mut cameras: Query<&mut Camera, With<DiscoverUiCamera>>,
    roots: Query<(Entity, &UiTargetCamera, Option<&ChildOf>)>,
    panels: Query<(Entity, &ViewerUiPanel, Option<&ChildOf>)>,
    tip_roots: Query<(Entity, Option<&ChildOf>), With<HoverTipRoot>>,
    combo_scrims: Query<(Entity, Option<&ChildOf>), With<ComboScrim>>,
    combo_tips: Query<(Entity, Option<&ChildOf>), With<ComboTip>>,
    context_menus: Query<(Entity, &ContextMenuRootMarker, Option<&ChildOf>)>,
    mut children: Query<&mut Children>,
) {
    let active = in_world.enabled && pause.discovering();
    let root = in_world.root;
    let main_root = roots
        .iter()
        .find(|(entity, _, child)| child.is_none() && Some(*entity) != root)
        .map(|(entity, _, _)| entity);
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
                ensure_parent(&mut commands, entity, child, wanted, &mut children);
            }
        } else if child.map(ChildOf::parent) == root {
            // Only return Discover from the offscreen root; while closed under
            // `PauseOverlay` or its `ClosedMenu` holder, leave `sync_menu_layout`
            // in control so we never ping-pong across frames.
            if let Some(wanted) = pause_overlay {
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

    if let Ok(mut camera) = cameras.single_mut() {
        if camera.is_active != active {
            camera.is_active = active;
        }
        let size = in_world.size;
        if camera
            .computed
            .target_info
            .as_ref()
            .is_none_or(|info| info.physical_size != size || (info.scale_factor - 1.0).abs() > 1e-4)
        {
            camera.computed.target_info = Some(RenderTargetInfo {
                physical_size: size,
                scale_factor: 1.0,
            });
        }
        if camera
            .viewport
            .as_ref()
            .is_none_or(|viewport| viewport.physical_size != size)
        {
            camera.viewport = Some(Viewport {
                physical_size: size,
                ..default()
            });
        }
    }
}

/// Places the gallery square in front of the camera at `GALLERY_DISTANCE`,
/// facing the camera directly independent of catalog billboard facing settings.
fn gallery_pose(camera: Option<&Transform>, geometry: &FramedSurfaceGeometry) -> Transform {
    let middle = match camera {
        Some(camera) => Transform {
            translation: camera.translation + camera.forward() * GALLERY_DISTANCE,
            rotation: camera.rotation,
            scale: Vec3::ONE,
        },
        None => Transform {
            translation: Vec3::new(0.0, 0.0, -GALLERY_DISTANCE),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        },
    };
    geometry.pose_with_middle_at(middle)
}

#[allow(clippy::too_many_arguments)]
fn sync_gallery_billboard(
    mut commands: Commands,
    pause: Res<PauseMenuState>,
    in_world: Res<DiscoverInWorld>,
    assets: Res<DiscoverWorldAssets>,
    cameras: Query<&Transform, With<FlyCamera>>,
    gallery: Query<(Entity, &DiscoverGalleryBillboard)>,
) {
    let active = in_world.enabled && pause.discovering();
    if !active {
        for (entity, _) in &gallery {
            commands.entity(entity).despawn();
        }
        return;
    }
    if gallery.iter().next().is_some() {
        return;
    }
    let (Some(quad), Some(ui_mat), Some(bar_mat)) = (
        assets.quad.as_ref(),
        assets.ui_material.as_ref(),
        assets.bar_material.as_ref(),
    ) else {
        return;
    };
    let camera = cameras.single().ok();
    let geometry = gallery_geometry(in_world.size, BILLBOARD_WORLD_SIZE);
    let pose = gallery_pose(camera, &geometry);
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
    commands.spawn((
        Mesh3d(quad.clone()),
        MeshMaterial3d(ui_mat.clone()),
        geometry.content_pose(),
        DiscoverGallerySurface,
        ChildOf(root),
        Name::new("discover gallery UI surface"),
    ));
    commands.spawn((
        Mesh3d(quad.clone()),
        MeshMaterial3d(bar_mat.clone()),
        geometry.bar_pose(),
        DiscoverGalleryBar,
        ChildOf(root),
        Name::new("discover gallery drag bar"),
    ));
}

/// Lights the gallery's drag bar on hover and keeps bar colors synced with theme changes.
fn style_gallery_bar(
    theme: Option<Res<HudTheme>>,
    assets: Res<DiscoverWorldAssets>,
    bar_hover: Res<DiscoverGalleryBarHover>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut bars: Query<&mut MeshMaterial3d<StandardMaterial>, With<DiscoverGalleryBar>>,
) {
    if let Some(theme) = theme.filter(|theme| theme.is_changed()) {
        if let Some(bar_handle) = &assets.bar_material {
            if let Some(mat) = materials.get_mut(bar_handle) {
                mat.base_color = ui_color(theme.ink.secondary.with_alpha(1.0));
            }
        }
        if let Some(hovered_handle) = &assets.bar_hovered_material {
            if let Some(mat) = materials.get_mut(hovered_handle) {
                mat.base_color = ui_color(theme.ink.primary.with_alpha(1.0));
            }
        }
    }
    let Some(wanted) = (if bar_hover.hovered {
        assets.bar_hovered_material.as_ref()
    } else {
        assets.bar_material.as_ref()
    }) else {
        return;
    };
    for mut material in &mut bars {
        if material.0 != *wanted {
            material.0 = wanted.clone();
        }
    }
}

fn thumbnail_for(bank: &PreviewTextureBank, digest: &str, bucket: u32) -> Option<Handle<Image>> {
    bank.originals
        .get(digest)
        .cloned()
        .or_else(|| bank.thumbnails.get(&(digest.to_owned(), bucket)).cloned())
        .or_else(|| {
            bank.thumbnails
                .iter()
                .filter(|((item, _), _)| item == digest)
                .max_by_key(|((_, side), _)| *side)
                .map(|(_, handle)| handle.clone())
        })
}

/// Pose of a tile slot on the gallery surface, in world space. `growth`
/// scales the card footprint (1.0 is the tile slot itself).
fn slot_pose(
    gallery: &Transform,
    size: UVec2,
    tile_rect: Rect,
    world_size: f32,
    growth: f32,
    standoff: bool,
) -> Transform {
    let geometry = gallery_geometry(size, world_size);
    let logical = size.as_vec2();
    let u = (tile_rect.center().x / logical.x.max(1.0)).clamp(0.0, 1.0);
    let v = (tile_rect.center().y / logical.y.max(1.0)).clamp(0.0, 1.0);
    let local = Vec3::new(
        (u - 0.5) * geometry.content.x,
        geometry.bar_drop + (0.5 - v) * geometry.content.y,
        0.0,
    );
    let mut translation = gallery.transform_point(local);
    let scale_x = gallery.scale.x.max(0.01);
    if standoff {
        translation +=
            gallery.rotation * Vec3::Z * (geometry.content.x * scale_x * GALLERY_STANDOFF_FRACTION);
    }
    let width_fraction = (tile_rect.width() / logical.x.max(1.0)).clamp(0.01, 1.0);
    let slot_world = width_fraction * geometry.content.x * scale_x;
    let slot_scale = slot_world / world_size.max(0.001);
    Transform {
        translation,
        rotation: gallery.rotation,
        scale: Vec3::splat(slot_scale * growth),
    }
}

fn in_front_of_camera(
    camera: Option<&Transform>,
    facing: BillboardFacingAxis,
    world_size: f32,
) -> Transform {
    let scale = Vec3::splat(CARD_WORLD / world_size.max(0.001));
    match camera {
        Some(camera) => {
            let position = camera.translation + camera.forward() * CARD_FRONT_DISTANCE;
            let to_camera = (camera.translation - position).normalize_or_zero();
            let rotation = billboard_rotation(
                to_camera,
                camera.rotation.mul_vec3(Vec3::Z),
                camera.rotation.mul_vec3(Vec3::Y),
                facing,
            );
            Transform {
                translation: position,
                rotation,
                scale,
            }
        }
        None => Transform {
            translation: Vec3::new(0.0, 0.0, -CARD_FRONT_DISTANCE),
            rotation: billboard_rotation(Vec3::Z, Vec3::Z, Vec3::Y, facing),
            scale,
        },
    }
}

fn gallery_surface_local_to_ui_cursor(local: Vec2, logical: Vec2) -> Vec2 {
    let u = (local.x + 0.5).clamp(0.0, 1.0);
    let v = (0.5 - local.y).clamp(0.0, 1.0);
    Vec2::new(u * logical.x, v * logical.y)
}

fn card_local_to_uv(local: Vec2, world_size: f32) -> Vec2 {
    Vec2::new(
        local.x / world_size.max(0.001) + 0.5,
        0.5 - local.y / world_size.max(0.001),
    )
}

fn card_icon_uv_rect() -> Rect {
    Rect::new(
        1.0 - CARD_ICON_MARGIN - CARD_ICON_FRACTION,
        CARD_ICON_MARGIN,
        1.0 - CARD_ICON_MARGIN,
        CARD_ICON_MARGIN + CARD_ICON_FRACTION,
    )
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
        Without<DiscoverWorldCard>,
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
            &'static DiscoverWorldCard,
            &'static GlobalTransform,
            &'static InheritedVisibility,
            &'static Placeable,
            Option<&'static DiscoverCardMinimize>,
        ),
    >,
}

/// Maps the camera cursor ray onto the gallery UI surface, its drag handle bar,
/// or a world card's Minimize icon, feeding the offscreen Discover UI its
/// pointer cursor and pressing a card icon's Minimize command directly.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn route_discover_pointer(
    pause: Res<PauseMenuState>,
    in_world: Res<DiscoverInWorld>,
    mut pointer: ResMut<DiscoverUiPointer>,
    mut bar_hover: ResMut<DiscoverGalleryBarHover>,
    windows: Query<(&Window, Option<&CursorOptions>), With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    render_resolution: Option<Res<RenderResolutionSettings>>,
    main_ui: Query<(&ComputedUiTargetCamera, &Interaction)>,
    world_scene: DiscoverPointerScene,
    pointer_input: UiPointerInput,
    mut panel: ResMut<Panel>,
) {
    pointer.cursor = None;
    pointer.over_ui = false;
    pointer.over_bar = false;
    pointer.ui_click = false;
    bar_hover.hovered = false;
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
    // A window-space HUD control under the pointer keeps its own click.
    if main_ui.iter().any(|(target, interaction)| {
        target.get() != camera_entity && *interaction != Interaction::None
    }) {
        return;
    }
    // While a selection drag (including dragging the gallery bar or gizmo) is
    // already underway, keep the offscreen Discover UI quiet.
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
    let world_size = BILLBOARD_WORLD_SIZE;
    let billboard_size = world_scene
        .scene
        .as_deref()
        .map_or(BILLBOARD_WORLD_SIZE, |scene| scene.billboard_world_size);
    let unit_half = Vec2::splat(0.5);
    let hero_picture = world_scene
        .billboards
        .iter()
        .filter(|(_, _, visibility)| **visibility != Visibility::Hidden)
        .filter_map(|(billboard, transform, _)| {
            let half_extents = billboard.content_half_extents(billboard_size);
            ray_rect_hit(origin, direction, transform, half_extents).map(|(distance, _)| {
                BillboardHit {
                    image_id: billboard.image_id,
                    distance,
                }
            })
        })
        .min_by(|left, right| left.distance.total_cmp(&right.distance));
    let morphed_picture = world_scene
        .morph
        .as_deref()
        .and_then(|morph| morph.nearest_hit(origin, direction));
    let hero_or_morph = [hero_picture, morphed_picture]
        .into_iter()
        .flatten()
        .min_by(|left, right| left.distance.total_cmp(&right.distance));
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
    let nearest_video_strip = world_scene
        .video_strips
        .iter()
        .filter(|(part, _, _, visibility)| part.hit_testable() && visibility.get())
        .filter_map(|(_, _, transform, _)| {
            ray_rect_hit(origin, direction, transform, unit_half).map(|(distance, _)| distance)
        })
        .min_by(f32::total_cmp);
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
        .filter(|(_, _, visibility, _, _)| visibility.get())
        .filter_map(|(card, transform, _, placeable, minimizing)| {
            let (distance, local) =
                ray_rect_hit(origin, direction, transform, Vec2::splat(world_size * 0.5))?;
            let icon = card_icon_uv_rect().contains(card_local_to_uv(local, world_size));
            (icon || placeable.bounds.contains(local)).then_some((distance, icon, card, minimizing))
        })
        .min_by(|left, right| left.0.total_cmp(&right.0));
    if let Some((distance, icon, card, minimizing)) = card_hit {
        if nearest_gallery_distance.is_none_or(|gallery_distance| distance < gallery_distance)
            && nearest_occluder.is_none_or(|other| distance < other)
        {
            if icon {
                pointer.ui_click = true;
                pointer.over_ui = true;
                if pointer_input.primary_just_pressed() && minimizing.is_none() {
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
    assets: &mut DiscoverWorldAssets,
    mesh: Option<&BillboardMesh>,
    bank: &PreviewTextureBank,
    panel: &Panel,
    digest: &str,
    bucket: u32,
    tile_rect: Rect,
    pose: Transform,
) {
    let world_size = BILLBOARD_WORLD_SIZE;
    let item = panel.review.items.iter().find(|item| item.digest == digest);
    let source_size = item
        .filter(|item| item.width > 0 && item.height > 0)
        .map(|item| UVec2::new(item.width, item.height));
    let texture = thumbnail_for(bank, digest, bucket);
    let material = materials.add(card_material(texture.clone()));
    let half = content_half_extents(source_size, world_size);
    let content_scale = Vec2::new(
        (half.x * 2.0 / world_size).clamp(0.01, 1.0),
        (half.y * 2.0 / world_size).clamp(0.01, 1.0),
    );
    let bounds = Rect::from_center_size(Vec2::ZERO, half * 2.0);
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
                bucket,
            },
            Name::new(format!("discover card {digest}")),
        ))
        .id();
    let mut surface_entity = None;
    if let Some(mesh) = mesh {
        let child = commands
            .spawn((
                Mesh3d(mesh.0.clone()),
                MeshMaterial3d(material.clone()),
                Transform {
                    scale: content_scale.extend(1.0),
                    ..default()
                },
                ChildOf(root),
                Name::new(format!("discover card surface {digest}")),
            ))
            .id();
        surface_entity = Some(child);
        if let Some(icon) = assets.minimize_icon_material.clone() {
            let icon_local = (0.5 - CARD_ICON_MARGIN - CARD_ICON_FRACTION * 0.5) * world_size;
            commands.spawn((
                Mesh3d(mesh.0.clone()),
                MeshMaterial3d(icon),
                Transform {
                    translation: Vec3::new(icon_local, icon_local, world_size * 0.001),
                    scale: Vec3::splat(CARD_ICON_FRACTION),
                    ..default()
                },
                ChildOf(root),
                Name::new(format!("discover card minimize icon {digest}")),
            ));
        }
    }
    let image_id = assets.next_image_id();
    commands.entity(root).insert(MediaBillboard {
        image_id,
        point_key: None,
        primary_rev: 0,
        settings_key: Arc::from(format!("discover-card:{digest}")),
        path: Arc::from(format!("discover:{digest}")),
        is_video: false,
        duration_seconds: None,
        source_size,
        texture_side: 512,
        surface_assets: BillboardSurfaceAssets {
            entity: surface_entity,
            texture_handle: texture,
            material_handle: Some(material),
        },
    });
}

/// Spawns, moves, or retires world cards from the commands queued by the
/// Review UI, keeping `Panel.world_cards` in step with the entities that
/// actually exist.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn drain_world_commands(
    mut commands: Commands,
    mut panel: ResMut<Panel>,
    in_world: Option<Res<DiscoverInWorld>>,
    facing: Option<Res<BillboardFacingSettings>>,
    bank: Res<PreviewTextureBank>,
    mesh: Option<Res<BillboardMesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut assets: ResMut<DiscoverWorldAssets>,
    cameras: Query<&Transform, With<FlyCamera>>,
    cards: Query<(Entity, &DiscoverWorldCard, &Transform)>,
    gallery: Query<(&DiscoverGalleryBillboard, &Transform)>,
    tiles: Query<(
        &spatial_viewer_ui::discovery_panel::review::ReviewTileSlot,
        &ComputedNode,
        &UiGlobalTransform,
        &InheritedVisibility,
    )>,
) {
    let world_size = BILLBOARD_WORLD_SIZE;
    let size = in_world
        .as_deref()
        .map(|world| world.size)
        .unwrap_or(DISCOVER_UI_LOGICAL_SIZE);
    let axis = facing
        .as_deref()
        .map(|facing| facing.axis)
        .unwrap_or(BillboardFacingAxis::All);
    let camera = cameras.single().ok();
    let geometry = gallery_geometry(size, world_size);
    let gallery_transform = gallery
        .single()
        .ok()
        .map(|(_, transform)| *transform)
        .unwrap_or_else(|| gallery_pose(camera, &geometry));
    let pending: Vec<_> = panel.world_commands.drain(..).collect();
    let mut spawned_now: HashSet<String> = HashSet::new();
    for command in pending {
        match command {
            DiscoverWorldCommand::Expand {
                digest,
                tile_rect,
                bucket,
            } => {
                panel.world_cards.insert(digest.clone());
                panel.push_action(spatial_viewer_ui::DiscoveryUiAction::RequestThumbnails {
                    requests: vec![(digest.clone(), bucket)],
                });
                let pose = slot_pose(
                    &gallery_transform,
                    size,
                    tile_rect,
                    world_size,
                    EXPAND_GROWTH,
                    true,
                );
                if let Some((entity, card, _)) =
                    cards.iter().find(|(_, card, _)| card.digest == digest)
                {
                    commands.entity(entity).remove::<DiscoverCardMinimize>();
                    commands.entity(entity).insert(pose);
                    commands.entity(entity).insert(DiscoverWorldCard {
                        digest: digest.clone(),
                        material: card.material.clone(),
                        tile_rect,
                        bucket,
                    });
                } else {
                    spawn_card(
                        &mut commands,
                        &mut materials,
                        &mut assets,
                        mesh.as_deref(),
                        &bank,
                        &panel,
                        &digest,
                        bucket,
                        tile_rect,
                        pose,
                    );
                    spawned_now.insert(digest.clone());
                }
            }
            DiscoverWorldCommand::Minimize { digest, tile_rect } => {
                if let Some((entity, _, transform)) =
                    cards.iter().find(|(_, card, _)| card.digest == digest)
                {
                    // The grid can scroll or reflow while the card is in the world.
                    let tile_rect = tiles
                        .iter()
                        .find_map(|(tile, node, pose, visible)| {
                            let scale = node.inverse_scale_factor();
                            (tile.digest == digest
                                && visible.get()
                                && node.size().min_element() > 0.)
                                .then(|| {
                                    Rect::from_center_size(
                                        pose.translation * scale,
                                        node.size() * scale,
                                    )
                                })
                        })
                        .unwrap_or(tile_rect);
                    let local_end = slot_pose(
                        &Transform::IDENTITY,
                        size,
                        tile_rect,
                        world_size,
                        1.0,
                        false,
                    );
                    let fallback_end = gallery_transform.mul_transform(local_end);
                    commands.entity(entity).insert(DiscoverCardMinimize {
                        elapsed: 0.0,
                        start: *transform,
                        local_end,
                        fallback_end,
                    });
                } else {
                    panel.world_cards.remove(&digest);
                }
            }
            DiscoverWorldCommand::SpawnBillboard {
                digest,
                tile_rect,
                bucket,
            } => {
                panel.world_cards.insert(digest.clone());
                panel.push_action(spatial_viewer_ui::DiscoveryUiAction::RequestThumbnails {
                    requests: vec![(digest.clone(), bucket)],
                });
                if !panel
                    .review
                    .items
                    .iter()
                    .any(|item| item.digest == digest && spatial_api::review_item_is_video(item))
                {
                    panel.push_action(spatial_viewer_ui::DiscoveryUiAction::RequestOriginal {
                        digest: digest.clone(),
                    });
                }
                let pose = in_front_of_camera(camera, axis, world_size);
                if let Some((entity, card, _)) =
                    cards.iter().find(|(_, card, _)| card.digest == digest)
                {
                    commands.entity(entity).remove::<DiscoverCardMinimize>();
                    commands.entity(entity).insert(pose);
                    commands.entity(entity).insert(DiscoverWorldCard {
                        digest: digest.clone(),
                        material: card.material.clone(),
                        tile_rect,
                        bucket,
                    });
                } else {
                    spawn_card(
                        &mut commands,
                        &mut materials,
                        &mut assets,
                        mesh.as_deref(),
                        &bank,
                        &panel,
                        &digest,
                        bucket,
                        tile_rect,
                        pose,
                    );
                    spawned_now.insert(digest.clone());
                }
            }
        }
    }
    let mut present: HashSet<String> = cards
        .iter()
        .map(|(_, card, _)| card.digest.clone())
        .collect();
    present.extend(spawned_now);
    panel.world_cards.retain(|digest| present.contains(digest));
    for digest in present {
        panel.world_cards.insert(digest);
    }
}

fn sync_card_textures(
    bank: Res<PreviewTextureBank>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    cards: Query<&DiscoverWorldCard>,
) {
    for card in &cards {
        let Some(handle) = thumbnail_for(&bank, &card.digest, card.bucket) else {
            continue;
        };
        if materials
            .get(&card.material)
            .is_some_and(|mat| mat.base_color_texture.as_ref() != Some(&handle))
        {
            if let Some(material) = materials.get_mut(&card.material) {
                material.base_color_texture = Some(handle);
            }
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
        let end = match gallery_transform {
            Some(gallery) => {
                let target = gallery.mul_transform(minimize.local_end);
                minimize.fallback_end = target;
                target
            }
            None => minimize.fallback_end,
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
    use crate::image_loading::BillboardWorldSize;
    use bevy::input::mouse::MouseButtonInput;
    use bevy::input::{ButtonState, InputPlugin};
    use bevy::prelude::MouseButton as Pointer;
    use bevy::time::TimeUpdateStrategy;
    use bevy::window::WindowResolution;

    fn lifecycle_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<Image>>()
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(150),
            ))
            .insert_resource(BillboardMesh(Handle::default()))
            .insert_resource(BillboardWorldSize(BILLBOARD_WORLD_SIZE))
            .init_resource::<BillboardFacingSettings>()
            .init_resource::<RenderResolutionSettings>()
            .init_resource::<DiscoverWorldAssets>()
            .init_resource::<DiscoverGalleryBarHover>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<PreviewTextureBank>()
            .add_systems(
                Update,
                (
                    sync_gallery_billboard,
                    style_gallery_bar,
                    drain_world_commands,
                    animate_minimizing_cards,
                )
                    .chain(),
            );
        let quad = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Rectangle::new(1.0, 1.0));
        let texture = Handle::<Image>::default();
        let material = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(ui_material(texture.clone()));
        let theme = HudTheme::default();
        let bar_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(bar_material(ui_color(theme.ink.secondary.with_alpha(1.0))));
        let bar_hovered_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(bar_material(ui_color(theme.ink.primary.with_alpha(1.0))));
        let icon = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(HudIcon::Minimize.handle()));
        {
            let mut assets = app.world_mut().resource_mut::<DiscoverWorldAssets>();
            assets.quad = Some(quad);
            assets.ui_material = Some(material);
            assets.bar_material = Some(bar_mat);
            assets.bar_hovered_material = Some(bar_hovered_mat);
            assets.minimize_icon_material = Some(icon);
        }
        let camera = app
            .world_mut()
            .spawn((
                Transform::from_xyz(0.0, 0.0, 10.0),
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

    fn gallery_transform(app: &mut App) -> Transform {
        let world = app.world_mut();
        let mut query = world.query_filtered::<&Transform, With<DiscoverGalleryBillboard>>();
        *query.single(world).expect("gallery billboard transform")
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
                .get::<MeshMaterial3d<StandardMaterial>>(surface)
                .is_some());
            assert_eq!(*surface_transform, geometry.content_pose());

            let mut bars =
                world.query_filtered::<(Entity, &Transform, &ChildOf), With<DiscoverGalleryBar>>();
            let (bar, bar_transform, bar_parent) = bars.single(world).expect("drag bar child");
            assert_eq!(bar_parent.parent(), first);
            assert!(world.get::<Mesh3d>(bar).is_some());
            assert!(world.get::<MeshMaterial3d<StandardMaterial>>(bar).is_some());
            assert_eq!(*bar_transform, geometry.bar_pose());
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
    fn expand_minimize_and_double_click_manage_world_card_lifecycle() {
        let mut app = lifecycle_app();
        app.update();
        let gallery = gallery_transform(&mut app);
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));

        // Expand: spawns a card at its tile slot pose, slightly grown.
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Expand {
                digest: "dig-expand".into(),
                tile_rect,
                bucket: 256,
            });
        app.update();
        let expanded = card_entity(&mut app, "dig-expand").expect("expanded card entity");
        let expected = slot_pose(
            &gallery,
            DISCOVER_UI_LOGICAL_SIZE,
            tile_rect,
            BILLBOARD_WORLD_SIZE,
            EXPAND_GROWTH,
            true,
        );
        {
            let world = app.world_mut();
            assert!(world.resource::<Panel>().world_cards.contains("dig-expand"));
            let transform = world.get::<Transform>(expanded).unwrap();
            assert!(transform
                .translation
                .abs_diff_eq(expected.translation, 1e-4));
            assert!(transform.rotation.abs_diff_eq(expected.rotation, 1e-4));
            assert!(transform.scale.abs_diff_eq(expected.scale, 1e-4));
            assert!(world.get::<MediaBillboard>(expanded).is_some());
            assert!(world.get::<DiscoverWorldCard>(expanded).is_some());
            let children = world.get::<Children>(expanded).unwrap();
            assert!(
                children.iter().count() >= 2,
                "card carries its image surface and minimize icon"
            );
        }

        // Minimize animates shrinking into the slot and despawns.
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Minimize {
                digest: "dig-expand".into(),
                tile_rect,
            });
        app.update();
        {
            let world = app.world_mut();
            assert!(world.get::<DiscoverCardMinimize>(expanded).is_some());
            let start_scale = expected.scale.x;
            let scale = world.get::<Transform>(expanded).unwrap().scale.x;
            assert!(scale < start_scale && scale > expected.scale.x / EXPAND_GROWTH * 0.5);
        }
        app.update();
        assert!(card_entity(&mut app, "dig-expand").is_none());
        assert!(!app
            .world()
            .resource::<Panel>()
            .world_cards
            .contains("dig-expand"));

        // Double-click spawns in front of the camera, cancels an in-progress
        // minimize when the same digest is spawned again, then minimizes away.
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "dig-front".into(),
                tile_rect,
                bucket: 256,
            });
        app.update();
        let front = card_entity(&mut app, "dig-front").expect("front card");
        let camera_transform = Transform::from_xyz(0.0, 0.0, 10.0);
        let front_pose = in_front_of_camera(
            Some(&camera_transform),
            BillboardFacingAxis::All,
            BILLBOARD_WORLD_SIZE,
        );
        {
            let world = app.world_mut();
            let transform = world.get::<Transform>(front).unwrap();
            assert!(transform
                .translation
                .abs_diff_eq(front_pose.translation, 1e-4));
            assert!(transform.scale.abs_diff_eq(front_pose.scale, 1e-4));
            assert!(world.resource::<Panel>().world_cards.contains("dig-front"));
        }
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Minimize {
                digest: "dig-front".into(),
                tile_rect,
            });
        app.update();
        assert!(app.world().get::<DiscoverCardMinimize>(front).is_some());
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::SpawnBillboard {
                digest: "dig-front".into(),
                tile_rect,
                bucket: 256,
            });
        app.update();
        assert_eq!(card_entity(&mut app, "dig-front"), Some(front));
        {
            let world = app.world_mut();
            assert!(
                world.get::<DiscoverCardMinimize>(front).is_none(),
                "double-click cancels an in-progress minimize"
            );
            let transform = world.get::<Transform>(front).unwrap();
            assert!(transform
                .translation
                .abs_diff_eq(front_pose.translation, 1e-4));
            assert!(world.resource::<Panel>().world_cards.contains("dig-front"));
        }
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Minimize {
                digest: "dig-front".into(),
                tile_rect,
            });
        app.update();
        app.update();
        assert!(card_entity(&mut app, "dig-front").is_none());
        assert!(!app
            .world()
            .resource::<Panel>()
            .world_cards
            .contains("dig-front"));
    }

    #[test]
    fn camera_missing_and_gallery_close_keep_world_cards_consistent() {
        let mut app = lifecycle_app();
        app.update();
        let tile_rect = Rect::from_center_size(Vec2::new(800.0, 450.0), Vec2::splat(176.0));
        app.world_mut()
            .resource_mut::<Panel>()
            .world_commands
            .push_back(DiscoverWorldCommand::Expand {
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
        let fallback_pose =
            in_front_of_camera(None, BillboardFacingAxis::All, BILLBOARD_WORLD_SIZE);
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
    fn uv_mapping_roundtrips_billboard_corners_and_icon_rect() {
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

        let icon_local = (0.5 - CARD_ICON_MARGIN - CARD_ICON_FRACTION * 0.5) * world_size;
        let icon_uv = card_local_to_uv(Vec2::splat(icon_local), world_size);
        assert!(
            card_icon_uv_rect().contains(icon_uv),
            "icon center {icon_uv:?} lies in {:?}",
            card_icon_uv_rect()
        );
        assert!(!card_icon_uv_rect().contains(Vec2::new(0.5, 0.5)));
        assert!(!card_icon_uv_rect().contains(Vec2::new(0.1, 0.5)));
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
        let pose = slot_pose(&gallery, size, tile_rect, BILLBOARD_WORLD_SIZE, 1.0, false);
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
        let grown = slot_pose(
            &gallery,
            size,
            tile_rect,
            BILLBOARD_WORLD_SIZE,
            EXPAND_GROWTH,
            true,
        );
        assert!((grown.scale.x / pose.scale.x - EXPAND_GROWTH).abs() < 1e-4);
        let standoff = grown.translation - expected_center;
        assert!(
            standoff.length() > 0.0 && standoff.length() < BILLBOARD_WORLD_SIZE * 0.02,
            "tiny toward-camera standoff {standoff:?}"
        );
    }

    #[test]
    fn pointer_ray_maps_to_ui_cursor_highlights_bar_and_card_icon_queues_minimize() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<DiscoverWorldAssets>()
            .init_resource::<DiscoverGalleryBarHover>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<RenderResolutionSettings>()
            .add_systems(Update, (route_discover_pointer, style_gallery_bar).chain());
        let theme = HudTheme::default();
        let bar_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(bar_material(ui_color(theme.ink.secondary.with_alpha(1.0))));
        let bar_hovered_mat = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(bar_material(ui_color(theme.ink.primary.with_alpha(1.0))));
        {
            let mut assets = app.world_mut().resource_mut::<DiscoverWorldAssets>();
            assets.bar_material = Some(bar_mat.clone());
            assets.bar_hovered_material = Some(bar_hovered_mat.clone());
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

        // A world card in front of the gallery wins the ray; clicking its
        // Minimize icon queues Minimize directly instead of clicking the tile.
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        let card_transform = Transform::from_xyz(0.0, 0.0, 5.0)
            .with_scale(Vec3::splat(CARD_WORLD / BILLBOARD_WORLD_SIZE));
        let card_global = GlobalTransform::from(card_transform);
        app.world_mut().spawn((
            DiscoverWorldCard {
                digest: "dig-icon".into(),
                material: Handle::default(),
                tile_rect,
                bucket: 256,
            },
            Placeable {
                bounds: Rect::from_center_size(
                    Vec2::ZERO,
                    Vec2::new(0.2, 1.0) * BILLBOARD_WORLD_SIZE,
                ),
                grab: Rect::default(),
            },
            card_transform,
            card_global,
            InheritedVisibility::VISIBLE,
        ));
        let icon_local = (0.5 - CARD_ICON_MARGIN - CARD_ICON_FRACTION * 0.5) * BILLBOARD_WORLD_SIZE;
        let empty_margin =
            card_global.transform_point(Vec3::new(BILLBOARD_WORLD_SIZE * 0.2, 0.0, 0.0));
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
        let icon_world = card_global.transform_point(Vec3::new(icon_local, icon_local, 0.0));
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
            let panel = world.resource::<Panel>();
            assert!(
                matches!(
                    panel.world_commands.back(),
                    Some(DiscoverWorldCommand::Minimize { digest, tile_rect: rect })
                        if digest == "dig-icon" && *rect == tile_rect
                ),
                "icon click queues minimize: {:?}",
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
            1.0,
            false,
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
                    bucket: 512,
                },
                DiscoverCardMinimize {
                    elapsed: 0.0,
                    start,
                    local_end,
                    fallback_end,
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
        let geometry = gallery_geometry(DISCOVER_UI_LOGICAL_SIZE, BILLBOARD_WORLD_SIZE);
        let pose = gallery_pose(Some(&camera), &geometry);
        assert_eq!(
            pose.rotation, camera_rot,
            "Discover gallery spawns square to the camera, matching live windows"
        );
    }

    #[test]
    fn switching_discover_ui_mode_toggles_3d_gallery_and_2d_overlay_cleanly() {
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
        let root_pose = gallery_pose(Some(&Transform::IDENTITY), &geometry);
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
    }

    #[test]
    fn popped_out_card_return_icon_stays_clickable_after_switching_to_2d_mode() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::input::InputPlugin))
            .init_resource::<PauseMenuState>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<DiscoverGalleryBarHover>()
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
        let icon_uv = card_icon_uv_rect().center();
        let icon_local = Vec2::new(
            (icon_uv.x - 0.5) * world_size,
            (0.5 - icon_uv.y) * world_size,
        );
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
                grab: Rect::from_center_size(Vec2::ZERO, Vec2::splat(world_size)),
                bounds: Rect::from_center_size(Vec2::ZERO, Vec2::splat(world_size)),
            },
            DiscoverWorldCard {
                digest: "card-1".to_owned(),
                material: Handle::default(),
                tile_rect: Rect::from_corners(Vec2::ZERO, Vec2::splat(100.0)),
                bucket: 0,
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
}
