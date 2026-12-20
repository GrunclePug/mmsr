//! Discover as an interactive billboard in the world.
//!
//! Opening Discover no longer pauses flight or draws a fullscreen overlay: the
//! whole Discover panel is rendered through a dedicated offscreen UI camera
//! into a texture shown on one ordinary world billboard (`Mesh3d` +
//! `MediaBillboard` + `Placeable`, faced by the existing billboard system).
//! Pointer rays hitting that billboard are mapped from its UVs to UI logical
//! pixels so tabs, buttons, sliders, scrollbars, hover tips, and text fields
//! stay interactive in the world.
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
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::ui::UiSystems;
use bevy::window::PrimaryWindow;
use spatial_viewer_ui::discovery_panel::Panel;
use spatial_viewer_ui::hover_tip::HoverTipRoot;
use spatial_viewer_ui::hud_style::{ui_color, HudIcon, HudTheme};
use spatial_viewer_ui::{
    BillboardFacingAxis, BillboardFacingSettings, ComboScrim, ComboTip, ContextMenuRootMarker,
    ContextMenuSystems, DiscoverInWorld, DiscoverUiPointer, DiscoverWorldCommand, PauseMenuState,
    PreviewTextureBank, RenderResolutionSettings, UiPointerInput, ViewerUiPanel,
};

use crate::image_loading::{
    billboard_rotation, content_half_extents, BillboardMesh, BillboardSurfaceAssets, MediaBillboard,
};
use crate::manual_spacing::{cursor_world_ray, Placeable};
use crate::video_controls::ray_rect_hit;
use crate::{FlyCamera, BILLBOARD_WORLD_SIZE};

/// Logical size of the offscreen Discover UI texture (16:9, matching the
/// billboard's content aspect).
pub(crate) const DISCOVER_UI_LOGICAL_SIZE: UVec2 = UVec2::new(1600, 900);
/// World scale of the gallery billboard's square footprint.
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
            .add_systems(Startup, setup_discover_ui_surface)
            .add_systems(
                PreUpdate,
                route_discover_pointer
                    .after(UiSystems::Focus)
                    .before(spatial_viewer_ui::discovery_panel::apply_discover_pointer),
            )
            .add_systems(
                Update,
                (
                    sync_discover_ui_surface,
                    sync_gallery_billboard,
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
    ui_material: Option<Handle<StandardMaterial>>,
    minimize_icon_material: Option<Handle<StandardMaterial>>,
    next_image_id: usize,
}

impl Default for DiscoverWorldAssets {
    fn default() -> Self {
        Self {
            ui_material: None,
            minimize_icon_material: None,
            next_image_id: SYNTHETIC_IMAGE_ID_BASE,
        }
    }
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

/// The single world billboard displaying the interactive Discover gallery UI.
#[derive(Component)]
pub(crate) struct DiscoverGalleryBillboard;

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
    end: Transform,
}

fn gallery_content_aspect(size: UVec2) -> f32 {
    size.y as f32 / size.x.max(1) as f32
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

fn setup_discover_ui_surface(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut in_world: ResMut<DiscoverInWorld>,
    mut assets: ResMut<DiscoverWorldAssets>,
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
    assets.ui_material = Some(materials.add(ui_material(texture.clone())));
    assets.minimize_icon_material = Some(materials.add(icon_material(HudIcon::Minimize.handle())));
    in_world.enabled = gallery.is_none();
    in_world.camera = Some(camera);
    in_world.image = Some(texture);
    in_world.root = Some(root);
    in_world.size = size;
}

fn ensure_parent(
    commands: &mut Commands,
    entity: Entity,
    current: Option<&ChildOf>,
    wanted: Entity,
) {
    if current.map(ChildOf::parent) != Some(wanted) {
        commands.entity(entity).insert(ChildOf(wanted));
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
    context_menus: Query<(Entity, Option<&ChildOf>), With<ContextMenuRootMarker>>,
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
        let wanted = if active { root } else { pause_overlay };
        if let Some(wanted) = wanted {
            ensure_parent(&mut commands, entity, child, wanted);
        }
    }

    let floating_target = if active { root } else { main_root };
    if let Some(target) = floating_target {
        for (entity, child) in &tip_roots {
            ensure_parent(&mut commands, entity, child, target);
        }
        for (entity, child) in &combo_scrims {
            ensure_parent(&mut commands, entity, child, target);
        }
        for (entity, child) in &combo_tips {
            ensure_parent(&mut commands, entity, child, target);
        }
        for (entity, child) in &context_menus {
            ensure_parent(&mut commands, entity, child, target);
        }
        if let Some((entity, _, child)) = panels
            .iter()
            .find(|(_, panel, _)| matches!(panel, ViewerUiPanel::MenuCombobox))
        {
            ensure_parent(&mut commands, entity, child, target);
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

fn gallery_pose(camera: Option<&Transform>, facing: BillboardFacingAxis) -> Transform {
    let scale = Vec3::splat(GALLERY_SCALE);
    match camera {
        Some(camera) => {
            let position = camera.translation + camera.forward() * GALLERY_DISTANCE;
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
            translation: Vec3::new(0.0, 0.0, -GALLERY_DISTANCE),
            rotation: billboard_rotation(Vec3::Z, Vec3::Z, Vec3::Y, facing),
            scale,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_gallery_billboard(
    mut commands: Commands,
    pause: Res<PauseMenuState>,
    in_world: Res<DiscoverInWorld>,
    facing: Option<Res<BillboardFacingSettings>>,
    mesh: Option<Res<BillboardMesh>>,
    mut assets: ResMut<DiscoverWorldAssets>,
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
    let (Some(mesh), Some(texture), Some(material)) = (
        mesh.as_deref(),
        in_world.image.as_ref(),
        assets.ui_material.as_ref(),
    ) else {
        return;
    };
    let mesh = mesh.0.clone();
    let texture = texture.clone();
    let material = material.clone();
    let image_id = assets.next_image_id();
    let axis = facing
        .as_deref()
        .map(|facing| facing.axis)
        .unwrap_or(BillboardFacingAxis::All);
    let camera = cameras.single().ok();
    let pose = gallery_pose(camera, axis);
    let aspect = gallery_content_aspect(in_world.size);
    let half = Vec2::new(
        BILLBOARD_WORLD_SIZE * 0.5,
        BILLBOARD_WORLD_SIZE * 0.5 * aspect,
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
            DiscoverGalleryBillboard,
            Name::new("discover gallery billboard"),
        ))
        .id();
    let child = commands
        .spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            Transform {
                scale: Vec3::new(1.0, aspect, 1.0),
                ..default()
            },
            ChildOf(root),
            Name::new("discover gallery UI surface"),
        ))
        .id();
    commands.entity(root).insert(MediaBillboard {
        image_id,
        point_key: None,
        primary_rev: 0,
        settings_key: Arc::from("discover-gallery"),
        path: Arc::from("discover-gallery"),
        is_video: false,
        duration_seconds: None,
        source_size: Some(in_world.size),
        texture_side: in_world.size.max_element(),
        surface_assets: BillboardSurfaceAssets {
            entity: Some(child),
            texture_handle: Some(texture.clone()),
            material_handle: Some(material.clone()),
        },
    });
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

/// Pose of a tile slot on the gallery billboard, in world space. `growth`
/// scales the card footprint (1.0 is the tile slot itself).
fn slot_pose(
    gallery: &Transform,
    size: UVec2,
    tile_rect: Rect,
    world_size: f32,
    growth: f32,
    standoff: bool,
) -> Transform {
    let aspect = gallery_content_aspect(size);
    let logical = size.as_vec2();
    let u = (tile_rect.center().x / logical.x.max(1.0)).clamp(0.0, 1.0);
    let v = (tile_rect.center().y / logical.y.max(1.0)).clamp(0.0, 1.0);
    let local = Vec3::new((u - 0.5) * world_size, (0.5 - v) * world_size * aspect, 0.0);
    let mut translation = gallery.transform_point(local);
    if standoff {
        translation +=
            gallery.rotation * Vec3::Z * (world_size * gallery.scale.x * GALLERY_STANDOFF_FRACTION);
    }
    let width_fraction = (tile_rect.width() / logical.x.max(1.0)).clamp(0.01, 1.0);
    let slot_world = width_fraction * world_size * gallery.scale.x.max(0.01);
    let slot_scale = slot_world / world_size;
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

fn gallery_local_to_ui_cursor(
    local: Vec2,
    world_size: f32,
    content_aspect: f32,
    logical: Vec2,
) -> Vec2 {
    let u = (local.x / world_size.max(0.001) + 0.5).clamp(0.0, 1.0);
    let v = (0.5 - local.y / (world_size.max(0.001) * content_aspect.max(0.001))).clamp(0.0, 1.0);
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

/// Maps the camera cursor ray onto the gallery billboard or a world card's
/// Minimize icon, feeding the offscreen Discover UI its pointer cursor and
/// pressing a card icon's Minimize command directly.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn route_discover_pointer(
    pause: Res<PauseMenuState>,
    in_world: Res<DiscoverInWorld>,
    mut pointer: ResMut<DiscoverUiPointer>,
    windows: Query<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    render_resolution: Option<Res<RenderResolutionSettings>>,
    main_ui: Query<(&ComputedUiTargetCamera, &Interaction)>,
    gallery: Query<(
        &DiscoverGalleryBillboard,
        &GlobalTransform,
        &InheritedVisibility,
    )>,
    cards: Query<(
        &DiscoverWorldCard,
        &GlobalTransform,
        &InheritedVisibility,
        &Placeable,
        Option<&DiscoverCardMinimize>,
    )>,
    pointer_input: UiPointerInput,
    mut panel: ResMut<Panel>,
) {
    pointer.cursor = None;
    pointer.over_ui = false;
    pointer.ui_click = false;
    let Some(camera_entity) = in_world.camera else {
        return;
    };
    if !in_world.enabled || pause.paused || (!pause.discovering() && cards.is_empty()) {
        return;
    }
    // A window-space HUD control under the pointer keeps its own click.
    if main_ui.iter().any(|(target, interaction)| {
        target.get() != Some(camera_entity) && *interaction != Interaction::None
    }) {
        return;
    }
    let (Ok(window), Ok((camera, camera_pose))) = (windows.single(), camera.single()) else {
        return;
    };
    let default_resolution = RenderResolutionSettings::default();
    let resolution = render_resolution.as_deref().unwrap_or(&default_resolution);
    let Some((origin, direction)) = cursor_world_ray(window, camera, camera_pose, resolution)
    else {
        return;
    };
    let world_size = BILLBOARD_WORLD_SIZE;
    let content_aspect = gallery_content_aspect(in_world.size);
    let gallery_half = Vec2::new(world_size * 0.5, world_size * 0.5 * content_aspect);
    let gallery_hit = gallery
        .single()
        .ok()
        .filter(|_| pause.discovering())
        .and_then(|(_, transform, visibility)| {
            visibility
                .get()
                .then(|| ray_rect_hit(origin, direction, transform, gallery_half))
                .flatten()
        });
    let card_hit = cards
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
        if gallery_hit.is_none_or(|(gallery_distance, _)| distance < gallery_distance) {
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
    if let Some((_, local)) = gallery_hit {
        pointer.cursor = Some(gallery_local_to_ui_cursor(
            local,
            world_size,
            content_aspect,
            in_world.size.as_vec2(),
        ));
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
    let gallery_transform = gallery
        .single()
        .ok()
        .map(|(_, transform)| *transform)
        .unwrap_or_else(|| gallery_pose(camera, axis));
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
                    let end =
                        slot_pose(&gallery_transform, size, tile_rect, world_size, 1.0, false);
                    commands.entity(entity).insert(DiscoverCardMinimize {
                        elapsed: 0.0,
                        start: *transform,
                        end,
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
    mut cards: Query<(
        Entity,
        &mut Transform,
        &mut DiscoverCardMinimize,
        &DiscoverWorldCard,
    )>,
) {
    let delta = time.as_deref().map_or(0.0, |time| time.delta_secs());
    for (entity, mut transform, mut minimize, card) in &mut cards {
        minimize.elapsed += delta;
        let raw = (minimize.elapsed / MINIMIZE_SECS).clamp(0.0, 1.0);
        if raw >= 1.0 {
            commands.entity(entity).despawn();
            materials.remove(card.material.id());
            panel.world_cards.remove(&card.digest);
            continue;
        }
        let t = raw * raw * (3.0 - 2.0 * raw);
        transform.translation = minimize.start.translation.lerp(minimize.end.translation, t);
        transform.rotation = minimize.start.rotation.slerp(minimize.end.rotation, t);
        transform.scale = minimize.start.scale.lerp(minimize.end.scale, t);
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
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<PreviewTextureBank>()
            .add_systems(
                Update,
                (
                    sync_gallery_billboard,
                    drain_world_commands,
                    animate_minimizing_cards,
                )
                    .chain(),
            );
        let texture = Handle::<Image>::default();
        let material = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(ui_material(texture.clone()));
        let icon = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(icon_material(HudIcon::Minimize.handle()));
        {
            let mut assets = app.world_mut().resource_mut::<DiscoverWorldAssets>();
            assets.ui_material = Some(material);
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
        let first_id = {
            let world = app.world_mut();
            let transform = world.get::<Transform>(first).unwrap();
            assert_eq!(transform.scale, Vec3::splat(GALLERY_SCALE));
            let billboard = world.get::<MediaBillboard>(first).unwrap();
            assert!(billboard.image_id >= SYNTHETIC_IMAGE_ID_BASE);
            assert_eq!(billboard.source_size, Some(DISCOVER_UI_LOGICAL_SIZE));
            assert!(world.get::<Placeable>(first).is_some());
            let surface = billboard.surface_assets.entity.expect("UI surface child");
            assert!(world.get::<Mesh3d>(surface).is_some());
            assert!(world
                .get::<MeshMaterial3d<StandardMaterial>>(surface)
                .is_some());
            assert_eq!(
                world.get::<Transform>(surface).unwrap().scale,
                Vec3::new(1.0, gallery_content_aspect(DISCOVER_UI_LOGICAL_SIZE), 1.0)
            );
            billboard.image_id
        };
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
        let second_billboard = app.world().get::<MediaBillboard>(second).unwrap();
        assert_ne!(second_billboard.image_id, first_id, "fresh billboard id");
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
        let aspect = gallery_content_aspect(DISCOVER_UI_LOGICAL_SIZE);
        let half = Vec2::new(world_size * 0.5, world_size * 0.5 * aspect);
        let cases = [
            (Vec2::new(-half.x, half.y), Vec2::new(0.0, 0.0)),
            (Vec2::new(half.x, half.y), Vec2::new(logical.x, 0.0)),
            (Vec2::new(-half.x, -half.y), Vec2::new(0.0, logical.y)),
            (Vec2::new(half.x, -half.y), logical),
            (Vec2::ZERO, logical * 0.5),
        ];
        for (local, expected) in cases {
            let cursor = gallery_local_to_ui_cursor(local, world_size, aspect, logical);
            assert!(
                cursor.abs_diff_eq(expected, 1e-3),
                "{local:?} -> {cursor:?}, expected {expected:?}"
            );
        }
        assert_eq!(
            gallery_local_to_ui_cursor(
                Vec2::new(-half.x * 3.0, half.y * 3.0),
                world_size,
                aspect,
                logical,
            ),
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
            .with_scale(Vec3::splat(GALLERY_SCALE));
        let size = DISCOVER_UI_LOGICAL_SIZE;
        let logical = size.as_vec2();
        let tile_rect = Rect::from_center_size(Vec2::new(400.0, 225.0), Vec2::splat(176.0));
        let pose = slot_pose(&gallery, size, tile_rect, BILLBOARD_WORLD_SIZE, 1.0, false);
        let aspect = gallery_content_aspect(size);
        let local = Vec3::new(
            (tile_rect.center().x / logical.x - 0.5) * BILLBOARD_WORLD_SIZE,
            (0.5 - tile_rect.center().y / logical.y) * BILLBOARD_WORLD_SIZE * aspect,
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
    fn pointer_ray_maps_to_ui_cursor_and_card_icon_click_queues_minimize() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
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
        app.world_mut().spawn((
            DiscoverGalleryBillboard,
            Transform::from_scale(Vec3::splat(GALLERY_SCALE)),
            GlobalTransform::from(Transform::from_scale(Vec3::splat(GALLERY_SCALE))),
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
    fn plugin_registers_and_updates_without_query_conflicts() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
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
}
