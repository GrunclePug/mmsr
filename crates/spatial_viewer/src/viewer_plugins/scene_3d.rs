//! Surface A 3D scene primitive renderer and ray-picker for sandboxed viewer modules.
//!
//! Renders validated `spatial_viewer_sandbox` 3D primitives (`Quad`, `Polyline`,
//! `BoxFrame`, `Label`, `Marker`) cleanly inside the main Bevy 3D world:
//! - `Polyline`, `BoxFrame` wireframes, and `Marker` primitives are merged into
//!   a small fixed number of batched vertex-colored [`Mesh`]es per module
//!   (zero per-primitive entity spam).
//! - `Quad` primitives reuse one shared unit [`Rectangle`] mesh and support
//!   Surface B RGBA8 pixel-buffer texture binding (rotating automatically when
//!   a Surface B texture resizes).
//! - `Label` primitives are rasterized on demand via `ab_glyph` through a
//!   bounded LRU cache with WCAG contrast guarding and camera-facing billboarding.
//! - Cube-space primitives resync automatically whenever `(folders.origin,
//!   billboard_world_size)` changes.
//! - Interactive 3D picking runs in `PreUpdate` against billboards so plugin
//!   overlays participate cleanly in [`UiInputCapture::pointer_over_plugin_surface`].
//! - Unload, quarantine, or HUD suspension tears down or hides all primitives
//!   and releases GPU mesh/material/image assets immediately.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use ab_glyph::{point, Font, PxScale, ScaleFont};
use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::window::PrimaryWindow;
use spatial_viewer_sandbox::{
    BillboardMode, ColorRgba, CoordSpace, MarkerShape, ModuleKey, PluginEvent, PointerButton,
    PrimTransform, Scene3dSnapshot, ScenePrimitive, UiTone,
};
use spatial_viewer_ui::hud_style::HudTheme;
use spatial_viewer_ui::{
    plugin_hud_suspended, resolve_tone_color, sanitize_plugin_text, Action, ControlInput,
    HudVisibility, PauseMenuState, PluginUiSurfaceStyle, PluginUiTone, RenderResolutionSettings,
    UiInputCapture,
};

use crate::billboard_menu::WorldRightClick;
use crate::image_loading::{BillboardLabelFont, MediaBillboard};
use crate::label_font::LabelFont;
use crate::manual_spacing::{cursor_world_ray, nearest_billboard_hit};
use crate::session_stream::cube_to_world;
use crate::video_controls::ray_rect_hit;
use crate::viewer_plugins::surface_texture::{PluginSurfaceKey, PluginSurfaceTextures};
use crate::{ExplorerScene, FlyCamera};

/// Maximum cached 3D label textures kept across all loaded viewer modules.
const MAX_LABEL_CACHE_ENTRIES: usize = 128;
/// Maximum rasterized label texture width in pixels.
const MAX_LABEL_TEXTURE_WIDTH: u32 = 512;
/// Maximum rasterized label texture height in pixels.
const MAX_LABEL_TEXTURE_HEIGHT: u32 = 128;
/// Hard ceiling on primitive scale components in world/cube space.
const MAX_PRIM_SCALE: f32 = 64.0;
/// Hard ceiling on primitive translation coordinate magnitude in cube units.
const MAX_COORD_MAGNITUDE: f32 = 10_000.0;
/// Hard ceiling on line/strut thickness in cube units.
const MAX_THICKNESS: f32 = 1.0;
/// Minimum line/strut thickness in world units so struts stay visible.
const MIN_WORLD_THICKNESS: f32 = 0.004;
/// Label raster font pixel size.
const LABEL_FONT_PX: f32 = 36.0;
/// Maximum label characters rendered onto a 3D billboard tag.
const MAX_LABEL_TEXT_CHARS: usize = 96;
const MAX_LABEL_BADGE_CHARS: usize = 24;
/// Standoff toward camera applied to 3D labels (in cubes) to prevent z-fighting.
const LABEL_CAMERA_STANDOFF_CUBES: f32 = 0.02;

/// Marks a Bevy 3D entity owned by a sandboxed viewer module.
#[derive(Component, Clone, Debug)]
pub(crate) struct PluginScene3dEntity {
    pub(crate) module_key: String,
    pub(crate) prim_id: Option<u32>,
}

/// Marks a billboard-oriented 3D plugin quad or label entity.
#[derive(Component, Clone, Copy, Debug)]
pub(crate) struct PluginBillboard3d {
    pub(crate) mode: BillboardMode,
    pub(crate) base_rotation: Quat,
    pub(crate) base_translation: Vec3,
    pub(crate) standoff_world: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LabelCacheKey {
    text: String,
    badge: Option<String>,
    text_rgba: [u8; 4],
    bg_rgba: [u8; 4],
    border_rgba: [u8; 4],
    badge_bg_rgba: [u8; 4],
    badge_fg_rgba: [u8; 4],
}

struct CachedLabelTexture {
    image: Handle<Image>,
    aspect_ratio: f32,
    owners: HashSet<String>,
}

/// Bounded LRU cache of rasterized 3D plugin label textures.
#[derive(Default)]
struct LabelTextureCache {
    entries: HashMap<LabelCacheKey, CachedLabelTexture>,
    lru: VecDeque<LabelCacheKey>,
}

impl LabelTextureCache {
    fn get_or_insert(
        &mut self,
        module_key: &str,
        key: LabelCacheKey,
        font: &LabelFont,
        images: &mut Assets<Image>,
    ) -> (Handle<Image>, f32) {
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.owners.insert(module_key.to_owned());
            let handle = existing.image.clone();
            let aspect = existing.aspect_ratio;
            self.touch(&key);
            return (handle, aspect);
        }

        let (image, aspect_ratio) = rasterize_plugin_label(font, &key);
        let handle = images.add(image);
        let mut owners = HashSet::new();
        owners.insert(module_key.to_owned());
        self.entries.insert(
            key.clone(),
            CachedLabelTexture {
                image: handle.clone(),
                aspect_ratio,
                owners,
            },
        );
        self.lru.push_back(key);
        self.evict_excess();
        (handle, aspect_ratio)
    }

    fn touch(&mut self, key: &LabelCacheKey) {
        if let Some(pos) = self.lru.iter().position(|k| k == key) {
            if let Some(item) = self.lru.remove(pos) {
                self.lru.push_back(item);
            }
        }
    }

    /// Drops the oldest cache entries beyond `MAX_LABEL_CACHE_ENTRIES` without
    /// forcibly removing the asset from `Assets<Image>`, so any live
    /// `SpawnedLabel` still holding a strong `Handle<Image>` stays valid until
    /// despawned.
    fn evict_excess(&mut self) {
        while self.entries.len() > MAX_LABEL_CACHE_ENTRIES {
            let Some(oldest) = self.lru.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }

    /// Retains only keys actively referenced by `module_key` after a rebuild,
    /// pruning cache entries with no remaining owners while letting Bevy's
    /// handle refcount free replaced textures cleanly.
    fn retain_module_keys(&mut self, module_key: &str, keep: &HashSet<LabelCacheKey>) {
        let mut drop_keys = Vec::new();
        for (key, entry) in &mut self.entries {
            if !keep.contains(key) {
                entry.owners.remove(module_key);
                if entry.owners.is_empty() {
                    drop_keys.push(key.clone());
                }
            }
        }
        for key in drop_keys {
            self.entries.remove(&key);
            self.lru.retain(|k| k != &key);
        }
    }

    fn purge_module(&mut self, module_key: &str, images: &mut Assets<Image>) {
        let mut drop_keys = Vec::new();
        for (key, entry) in &mut self.entries {
            entry.owners.remove(module_key);
            if entry.owners.is_empty() {
                drop_keys.push(key.clone());
            }
        }
        for key in drop_keys {
            if let Some(removed) = self.entries.remove(&key) {
                images.remove(removed.image.id());
            }
            self.lru.retain(|k| k != &key);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

struct SpawnedQuad {
    entity: Entity,
    material: Handle<StandardMaterial>,
    surface_id: Option<u32>,
}

struct SpawnedLabel {
    entity: Entity,
    material: Handle<StandardMaterial>,
}

struct ModuleScene3dRecord {
    snapshot: Scene3dSnapshot,
    dirty: bool,
    applied_origin: Vec3,
    applied_world_size: f32,
    applied_label_bg: [u8; 4],
    opaque_batch_entity: Option<Entity>,
    opaque_batch_mesh: Option<Handle<Mesh>>,
    translucent_batch_entity: Option<Entity>,
    translucent_batch_mesh: Option<Handle<Mesh>>,
    quads: BTreeMap<u32, SpawnedQuad>,
    labels: BTreeMap<u32, SpawnedLabel>,
    interactive: Vec<InteractivePrimTarget>,
}

impl ModuleScene3dRecord {
    fn new(snapshot: Scene3dSnapshot) -> Self {
        Self {
            snapshot,
            dirty: true,
            applied_origin: Vec3::ZERO,
            applied_world_size: 0.0,
            applied_label_bg: [0; 4],
            opaque_batch_entity: None,
            opaque_batch_mesh: None,
            translucent_batch_entity: None,
            translucent_batch_mesh: None,
            quads: BTreeMap::new(),
            labels: BTreeMap::new(),
            interactive: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
enum HitShape {
    Rect {
        transform: GlobalTransform,
        half_size: Vec2,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Obb {
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
    },
}

#[derive(Clone, Debug)]
struct InteractivePrimTarget {
    prim_id: u32,
    space: CoordSpace,
    draggable: bool,
    shape: HitShape,
}

#[derive(Clone, Debug)]
struct PrimHit {
    module_key: String,
    prim_id: u32,
    space: CoordSpace,
    draggable: bool,
    distance: f32,
    world_hit: Vec3,
}

#[derive(Clone, Debug)]
struct ActivePrimDrag {
    module_key: String,
    prim_id: u32,
    space: CoordSpace,
    plane_normal: Vec3,
    plane_point: Vec3,
    last_world_pos: Vec3,
}

/// Manages batched 3D scene primitives, label textures, and interactive ray picking
/// across all loaded viewer modules.
#[derive(Resource, Default)]
pub(crate) struct PluginScene3dState {
    modules: BTreeMap<String, ModuleScene3dRecord>,
    unit_quad: Option<Handle<Mesh>>,
    batch_opaque_material: Option<Handle<StandardMaterial>>,
    batch_translucent_material: Option<Handle<StandardMaterial>>,
    label_cache: LabelTextureCache,
    hovered: Option<PrimHit>,
    last_hovered_key: Option<(String, u32)>,
    active_drag: Option<ActivePrimDrag>,
    pending_events: Vec<(ModuleKey, PluginEvent)>,
    hidden_by_suspension: bool,
}

impl PluginScene3dState {
    /// Stores a new validated `Scene3dSnapshot` for `module_key` and marks it for
    /// batched ECS sync on the current frame.
    pub(crate) fn apply_snapshot(&mut self, module_key: &str, snapshot: Scene3dSnapshot) {
        if let Some(existing) = self.modules.get_mut(module_key) {
            if existing.snapshot.revision != snapshot.revision || existing.snapshot != snapshot {
                existing.snapshot = snapshot;
                existing.dirty = true;
            }
        } else {
            self.modules
                .insert(module_key.to_owned(), ModuleScene3dRecord::new(snapshot));
        }
    }

    /// Rotates or clears the Surface B texture handle bound to any 3D `Quad`
    /// belonging to `(module_key, surface_id)` after a Surface B create, resize,
    /// or destroy.
    pub(crate) fn notify_surface_handle_changed(
        &mut self,
        module_key: &str,
        surface_id: u32,
        handle: Option<Handle<Image>>,
        materials: &mut Assets<StandardMaterial>,
    ) {
        let Some(record) = self.modules.get_mut(module_key) else {
            return;
        };
        for quad in record.quads.values() {
            if quad.surface_id == Some(surface_id) {
                if let Some(material) = materials.get_mut(&quad.material) {
                    material.base_color_texture = handle.clone();
                }
            }
        }
    }

    /// Immediately despawns all 3D entities, removes owned meshes/materials, and
    /// purges unshared label textures for `module_key`.
    pub(crate) fn clear_module(
        &mut self,
        module_key: &str,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
        images: &mut Assets<Image>,
    ) {
        if let Some(record) = self.modules.remove(module_key) {
            despawn_module_record(record, commands, meshes, materials);
        }
        self.label_cache.purge_module(module_key, images);
        if self
            .hovered
            .as_ref()
            .is_some_and(|hit| hit.module_key == module_key)
        {
            self.hovered = None;
        }
        if self
            .last_hovered_key
            .as_ref()
            .is_some_and(|(key, _)| key == module_key)
        {
            self.last_hovered_key = None;
        }
        if self
            .active_drag
            .as_ref()
            .is_some_and(|drag| drag.module_key == module_key)
        {
            self.active_drag = None;
        }
        self.pending_events
            .retain(|(key, _)| key.as_str() != module_key);
    }

    /// Drains interactive 3D picking events (`ScenePrimHover`, `ScenePrimClick`,
    /// `ScenePrimDrag`) queued since the previous frame.
    pub(crate) fn drain_events(&mut self) -> Vec<(ModuleKey, PluginEvent)> {
        std::mem::take(&mut self.pending_events)
    }

    #[cfg(test)]
    pub(crate) fn module_count(&self) -> usize {
        self.modules.len()
    }

    #[cfg(test)]
    pub(crate) fn module_entity_count(&self, module_key: &str) -> usize {
        let Some(rec) = self.modules.get(module_key) else {
            return 0;
        };
        usize::from(rec.opaque_batch_entity.is_some())
            + usize::from(rec.translucent_batch_entity.is_some())
            + rec.quads.len()
            + rec.labels.len()
    }

    #[cfg(test)]
    pub(crate) fn label_cache_len(&self) -> usize {
        self.label_cache.len()
    }
}

fn despawn_module_record(
    record: ModuleScene3dRecord,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    if let Some(entity) = record.opaque_batch_entity {
        commands.entity(entity).despawn();
    }
    if let Some(mesh) = record.opaque_batch_mesh {
        meshes.remove(mesh.id());
    }
    if let Some(entity) = record.translucent_batch_entity {
        commands.entity(entity).despawn();
    }
    if let Some(mesh) = record.translucent_batch_mesh {
        meshes.remove(mesh.id());
    }
    for quad in record.quads.into_values() {
        commands.entity(quad.entity).despawn();
        materials.remove(quad.material.id());
    }
    for label in record.labels.into_values() {
        commands.entity(label.entity).despawn();
        materials.remove(label.material.id());
    }
}

/// Reconciles batched 3D scene primitive meshes, quads, and labels with Bevy ECS.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_plugin_scene_3d(
    mut commands: Commands,
    mut state: ResMut<PluginScene3dState>,
    scene: Res<ExplorerScene>,
    surfaces: Res<PluginSurfaceTextures>,
    label_font: Option<Res<BillboardLabelFont>>,
    hud_theme: Option<Res<HudTheme>>,
    pause_menu: Option<Res<PauseMenuState>>,
    capture: Option<Res<UiInputCapture>>,
    hud: Option<Res<HudVisibility>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut visibilities: Query<&mut Visibility, With<PluginScene3dEntity>>,
) {
    let suspended = plugin_hud_suspended(pause_menu.as_deref(), capture.as_deref(), hud.as_deref());
    if suspended != state.hidden_by_suspension {
        state.hidden_by_suspension = suspended;
        let vis = if suspended {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
        for mut entity_vis in &mut visibilities {
            *entity_vis = vis;
        }
        if suspended {
            state.hovered = None;
            state.active_drag = None;
        }
    }

    if state.modules.is_empty() {
        return;
    }

    let unit_quad = state
        .unit_quad
        .get_or_insert_with(|| meshes.add(Rectangle::new(1.0, 1.0)))
        .clone();
    let batch_opaque_mat = state
        .batch_opaque_material
        .get_or_insert_with(|| {
            materials.add(StandardMaterial {
                base_color: Color::WHITE,
                unlit: true,
                alpha_mode: AlphaMode::Opaque,
                cull_mode: None,
                ..default()
            })
        })
        .clone();
    let batch_translucent_mat = state
        .batch_translucent_material
        .get_or_insert_with(|| {
            materials.add(StandardMaterial {
                base_color: Color::WHITE,
                unlit: true,
                alpha_mode: AlphaMode::Blend,
                cull_mode: None,
                ..default()
            })
        })
        .clone();

    let origin = scene.folders.origin;
    let cube_size = scene.billboard_world_size.max(0.01);
    let default_hud_theme = HudTheme::default();
    let active_hud_theme = hud_theme.as_deref().unwrap_or(&default_hud_theme);
    let theme = &active_hud_theme.0;
    let (label_bg_rgba, label_border_rgba) = label_pill_colors(active_hud_theme);
    let font_opt = label_font.as_deref().and_then(|f| f.0.as_ref());
    let mut fallback_font: Option<LabelFont> = None;
    let initial_vis = if suspended {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    };

    let state = state.into_inner();
    let keys: Vec<String> = state.modules.keys().cloned().collect();
    for module_key in keys {
        let needs_rebuild = state.modules.get(&module_key).is_some_and(|rec| {
            rec.dirty
                || rec.applied_origin != origin
                || (rec.applied_world_size - cube_size).abs() > 1e-5
                || rec.applied_label_bg != label_bg_rgba
        });
        if !needs_rebuild {
            continue;
        }

        let Some(record) = state.modules.get_mut(&module_key) else {
            continue;
        };
        record.dirty = false;
        record.applied_origin = origin;
        record.applied_world_size = cube_size;
        record.applied_label_bg = label_bg_rgba;
        record.interactive.clear();

        // Despawn previous quads/labels cleanly (meshes are shared unit quad; only materials & entities belong to prims).
        for quad in std::mem::take(&mut record.quads).into_values() {
            commands.entity(quad.entity).despawn();
            materials.remove(quad.material.id());
        }
        for label in std::mem::take(&mut record.labels).into_values() {
            commands.entity(label.entity).despawn();
            materials.remove(label.material.id());
        }

        let mut opaque_builder = BatchedMeshBuilder::default();
        let mut translucent_builder = BatchedMeshBuilder::default();
        let mut used_label_keys: HashSet<LabelCacheKey> = HashSet::new();

        for entry in record.snapshot.primitives.values() {
            if !entry.visible {
                continue;
            }
            let xform = resolve_world_transform(&entry.transform, &scene);
            let unit_scale = space_unit_scale(entry.transform.space, cube_size);
            match &entry.prim {
                ScenePrimitive::Polyline {
                    points,
                    thickness,
                    color,
                    closed,
                } => {
                    if points.len() < 2 {
                        continue;
                    }
                    let world_thickness =
                        (sanitize_thickness(*thickness) * unit_scale).max(MIN_WORLD_THICKNESS);
                    let rgba = sanitize_color(*color);
                    let target = if rgba[3] < 0.995 {
                        &mut translucent_builder
                    } else {
                        &mut opaque_builder
                    };
                    let world_pts: Vec<Vec3> = points
                        .iter()
                        .map(|&p| local_offset_to_world(p, &xform, unit_scale))
                        .collect();
                    for pair in world_pts.windows(2) {
                        target.push_strut(pair[0], pair[1], world_thickness, rgba);
                    }
                    if *closed && world_pts.len() >= 3 {
                        target.push_strut(
                            world_pts[world_pts.len() - 1],
                            world_pts[0],
                            world_thickness,
                            rgba,
                        );
                    }
                }
                ScenePrimitive::BoxFrame {
                    half_extents,
                    color,
                    fill_alpha,
                    line_thickness,
                    interactive,
                } => {
                    let half = sanitize_vec3(*half_extents)
                        .abs()
                        .clamp(Vec3::splat(1e-3), Vec3::splat(MAX_PRIM_SCALE))
                        * xform.scale
                        * unit_scale;
                    let thickness =
                        (sanitize_thickness(*line_thickness) * unit_scale).max(MIN_WORLD_THICKNESS);
                    let edge_rgba = sanitize_color(*color);
                    let edge_target = if edge_rgba[3] < 0.995 {
                        &mut translucent_builder
                    } else {
                        &mut opaque_builder
                    };
                    let corners = box_corners(xform.translation, xform.rotation, half);
                    const EDGES: [(usize, usize); 12] = [
                        (0, 1),
                        (2, 3),
                        (4, 5),
                        (6, 7),
                        (0, 2),
                        (1, 3),
                        (4, 6),
                        (5, 7),
                        (0, 4),
                        (1, 5),
                        (2, 6),
                        (3, 7),
                    ];
                    for (a, b) in EDGES {
                        edge_target.push_strut(corners[a], corners[b], thickness, edge_rgba);
                    }
                    let fill_a = if fill_alpha.is_finite() {
                        fill_alpha.clamp(0.0, 0.85)
                    } else {
                        0.0
                    };
                    if fill_a > 1e-3 {
                        let fill_rgba = [edge_rgba[0], edge_rgba[1], edge_rgba[2], fill_a];
                        translucent_builder.push_box(
                            xform.translation,
                            xform.rotation,
                            half * 2.0,
                            fill_rgba,
                        );
                    }
                    if *interactive {
                        record.interactive.push(InteractivePrimTarget {
                            prim_id: entry.id,
                            space: entry.transform.space,
                            draggable: false,
                            shape: HitShape::Obb {
                                center: xform.translation,
                                half_extents: half,
                                rotation: xform.rotation,
                            },
                        });
                    }
                }
                ScenePrimitive::Marker {
                    shape,
                    radius,
                    color,
                    interactive,
                } => {
                    let r = (sanitize_positive(*radius, 0.15).min(MAX_PRIM_SCALE)
                        * unit_scale
                        * xform.scale.max_element())
                    .max(MIN_WORLD_THICKNESS);
                    let rgba = sanitize_color(*color);
                    let target = if rgba[3] < 0.995 {
                        &mut translucent_builder
                    } else {
                        &mut opaque_builder
                    };
                    match shape {
                        MarkerShape::Sphere => {
                            target.push_uv_sphere(xform.translation, r, rgba);
                        }
                        MarkerShape::Diamond => {
                            target.push_diamond(xform.translation, xform.rotation, r, rgba);
                        }
                        MarkerShape::Ring => {
                            target.push_ring(xform.translation, xform.rotation, r, rgba);
                        }
                    }
                    if *interactive {
                        record.interactive.push(InteractivePrimTarget {
                            prim_id: entry.id,
                            space: entry.transform.space,
                            draggable: false,
                            shape: HitShape::Sphere {
                                center: xform.translation,
                                radius: r.max(0.08 * cube_size),
                            },
                        });
                    }
                }
                ScenePrimitive::Quad {
                    size,
                    color,
                    surface,
                    double_sided,
                    unlit,
                    interactive,
                    draggable,
                } => {
                    let w = (sanitize_positive(size[0], 1.0).min(MAX_PRIM_SCALE)
                        * unit_scale
                        * xform.scale.x)
                        .max(MIN_WORLD_THICKNESS);
                    let h = (sanitize_positive(size[1], 1.0).min(MAX_PRIM_SCALE)
                        * unit_scale
                        * xform.scale.y)
                        .max(MIN_WORLD_THICKNESS);
                    let rgba = sanitize_color(*color);
                    let tex = surface.and_then(|sid| {
                        surfaces.handle(&PluginSurfaceKey::new(module_key.clone(), sid))
                    });
                    #[allow(clippy::disallowed_methods)] // Plugin-supplied RGBA
                    let base_color = Color::srgba(rgba[0], rgba[1], rgba[2], rgba[3]);
                    let material = materials.add(StandardMaterial {
                        base_color,
                        base_color_texture: tex,
                        unlit: *unlit,
                        alpha_mode: if rgba[3] < 0.995 || surface.is_some() {
                            AlphaMode::Blend
                        } else {
                            AlphaMode::Opaque
                        },
                        cull_mode: if *double_sided {
                            None
                        } else {
                            Some(bevy::render::render_resource::Face::Back)
                        },
                        ..default()
                    });
                    let quad_xform = Transform {
                        translation: xform.translation,
                        rotation: xform.rotation,
                        scale: Vec3::new(w, h, 1.0),
                    };
                    let entity = commands
                        .spawn((
                            Mesh3d(unit_quad.clone()),
                            MeshMaterial3d(material.clone()),
                            quad_xform,
                            initial_vis,
                            PluginScene3dEntity {
                                module_key: module_key.clone(),
                                prim_id: Some(entry.id),
                            },
                            PluginBillboard3d {
                                mode: entry.transform.billboard,
                                base_rotation: xform.rotation,
                                base_translation: xform.translation,
                                standoff_world: 0.0,
                            },
                        ))
                        .id();
                    record.quads.insert(
                        entry.id,
                        SpawnedQuad {
                            entity,
                            material,
                            surface_id: *surface,
                        },
                    );
                    if *interactive || *draggable {
                        record.interactive.push(InteractivePrimTarget {
                            prim_id: entry.id,
                            space: entry.transform.space,
                            draggable: *draggable,
                            shape: HitShape::Rect {
                                transform: GlobalTransform::from(Transform {
                                    translation: xform.translation,
                                    rotation: xform.rotation,
                                    scale: Vec3::ONE,
                                }),
                                half_size: Vec2::new(w * 0.5, h * 0.5),
                            },
                        });
                    }
                }
                ScenePrimitive::Label {
                    text,
                    badge,
                    tone,
                    height_cubes,
                    interactive,
                } => {
                    let clean_text = sanitize_plugin_text(text, MAX_LABEL_TEXT_CHARS);
                    let clean_badge = badge
                        .as_deref()
                        .map(|b| sanitize_plugin_text(b, MAX_LABEL_BADGE_CHARS))
                        .filter(|b| !b.is_empty());
                    if clean_text.is_empty() && clean_badge.is_none() {
                        continue;
                    }
                    let world_h = (sanitize_positive(*height_cubes, 0.18).clamp(0.04, 4.0)
                        * cube_size
                        * xform.scale.y)
                        .max(0.05);
                    let ui_tone = map_sandbox_tone(*tone);
                    let text_color =
                        resolve_tone_color(ui_tone, PluginUiSurfaceStyle::Chassis, theme);
                    let badge_bg = resolve_tone_color(
                        PluginUiTone::Badge,
                        PluginUiSurfaceStyle::Chassis,
                        theme,
                    );
                    let badge_bg_rgba = theme_rgba_to_u8(badge_bg.0);
                    let cache_key = LabelCacheKey {
                        text: clean_text,
                        badge: clean_badge,
                        text_rgba: theme_rgba_to_u8(text_color.0),
                        bg_rgba: label_bg_rgba,
                        border_rgba: label_border_rgba,
                        badge_bg_rgba,
                        badge_fg_rgba: contrasting_foreground_rgba(badge_bg_rgba),
                    };
                    used_label_keys.insert(cache_key.clone());
                    let active_font = match font_opt {
                        Some(font) => font,
                        None => {
                            fallback_font.get_or_insert_with(crate::label_font::load_label_font)
                        }
                    };
                    let (tex_handle, aspect_ratio) = state.label_cache.get_or_insert(
                        &module_key,
                        cache_key,
                        active_font,
                        &mut images,
                    );
                    let world_w = (world_h * aspect_ratio).clamp(world_h * 0.5, world_h * 16.0);
                    let material = materials.add(StandardMaterial {
                        base_color_texture: Some(tex_handle),
                        alpha_mode: AlphaMode::Premultiplied,
                        cull_mode: None,
                        unlit: true,
                        ..default()
                    });
                    let billboard_mode = entry.transform.billboard;
                    let label_xform = Transform {
                        translation: xform.translation,
                        rotation: xform.rotation,
                        scale: Vec3::new(world_w, world_h, 1.0),
                    };
                    let entity = commands
                        .spawn((
                            Mesh3d(unit_quad.clone()),
                            MeshMaterial3d(material.clone()),
                            label_xform,
                            initial_vis,
                            PluginScene3dEntity {
                                module_key: module_key.clone(),
                                prim_id: Some(entry.id),
                            },
                            PluginBillboard3d {
                                mode: billboard_mode,
                                base_rotation: xform.rotation,
                                base_translation: xform.translation,
                                standoff_world: LABEL_CAMERA_STANDOFF_CUBES * cube_size,
                            },
                        ))
                        .id();
                    record
                        .labels
                        .insert(entry.id, SpawnedLabel { entity, material });
                    if *interactive {
                        record.interactive.push(InteractivePrimTarget {
                            prim_id: entry.id,
                            space: entry.transform.space,
                            draggable: false,
                            shape: HitShape::Rect {
                                transform: GlobalTransform::from(Transform {
                                    translation: xform.translation,
                                    rotation: xform.rotation,
                                    scale: Vec3::ONE,
                                }),
                                half_size: Vec2::new(world_w * 0.5, world_h * 0.5),
                            },
                        });
                    }
                }
            }
        }

        state
            .label_cache
            .retain_module_keys(&module_key, &used_label_keys);

        // Update or despawn the module's batched opaque mesh (single entity per module).
        update_batched_mesh_entity(
            &mut commands,
            &mut meshes,
            &module_key,
            opaque_builder,
            &batch_opaque_mat,
            initial_vis,
            &mut record.opaque_batch_entity,
            &mut record.opaque_batch_mesh,
        );
        // Update or despawn the module's batched translucent mesh (single entity per module).
        update_batched_mesh_entity(
            &mut commands,
            &mut meshes,
            &module_key,
            translucent_builder,
            &batch_translucent_mat,
            initial_vis,
            &mut record.translucent_batch_entity,
            &mut record.translucent_batch_mesh,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn update_batched_mesh_entity(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    module_key: &str,
    builder: BatchedMeshBuilder,
    material: &Handle<StandardMaterial>,
    visibility: Visibility,
    entity_slot: &mut Option<Entity>,
    mesh_slot: &mut Option<Handle<Mesh>>,
) {
    if builder.is_empty() {
        if let Some(entity) = entity_slot.take() {
            commands.entity(entity).despawn();
        }
        if let Some(old_mesh) = mesh_slot.take() {
            meshes.remove(old_mesh.id());
        }
        return;
    }

    let built = builder.build();
    if let (Some(_entity), Some(existing_handle)) = (*entity_slot, mesh_slot.as_ref()) {
        if let Some(slot) = meshes.get_mut(existing_handle) {
            *slot = built;
            return;
        }
    }
    if let Some(old_mesh) = mesh_slot.take() {
        meshes.remove(old_mesh.id());
    }
    let handle = meshes.add(built);
    if let Some(entity) = *entity_slot {
        commands.entity(entity).insert(Mesh3d(handle.clone()));
    } else {
        let entity = commands
            .spawn((
                Mesh3d(handle.clone()),
                MeshMaterial3d(material.clone()),
                Transform::IDENTITY,
                visibility,
                PluginScene3dEntity {
                    module_key: module_key.to_owned(),
                    prim_id: None,
                },
            ))
            .id();
        *entity_slot = Some(entity);
    }
    *mesh_slot = Some(handle);
}

/// Orients camera-facing 3D plugin quads and labels using `&Transform` on `FlyCamera`.
pub(crate) fn orient_plugin_3d_billboards(
    camera: Query<&Transform, (With<FlyCamera>, Without<PluginBillboard3d>)>,
    mut billboards: Query<(&PluginBillboard3d, &PluginScene3dEntity, &mut Transform)>,
    mut state: ResMut<PluginScene3dState>,
) {
    let Ok(cam) = camera.single() else {
        return;
    };
    let cam_forward = (cam.rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
    for (bb, meta, mut transform) in &mut billboards {
        let next_rot = match bb.mode {
            BillboardMode::Fixed => bb.base_rotation,
            BillboardMode::FaceCamera => cam.rotation,
            BillboardMode::FaceCameraY => {
                let to_cam = cam.translation - bb.base_translation;
                let flat = Vec3::new(to_cam.x, 0.0, to_cam.z);
                if flat.length_squared() > 1e-6 {
                    let yaw = flat.x.atan2(flat.z);
                    Quat::from_rotation_y(yaw)
                } else {
                    bb.base_rotation
                }
            }
        };
        transform.rotation = next_rot;
        transform.translation = if bb.standoff_world > 0.0 {
            bb.base_translation - cam_forward * bb.standoff_world
        } else {
            bb.base_translation
        };

        // Keep interactive rect picking transforms synced with billboard facing.
        if let Some(prim_id) = meta.prim_id {
            if let Some(record) = state.modules.get_mut(&meta.module_key) {
                for target in &mut record.interactive {
                    if target.prim_id == prim_id {
                        if let HitShape::Rect {
                            transform: rect_xform,
                            ..
                        } = &mut target.shape
                        {
                            *rect_xform = GlobalTransform::from(Transform {
                                translation: transform.translation,
                                rotation: transform.rotation,
                                scale: Vec3::ONE,
                            });
                        }
                    }
                }
            }
        }
    }
}

/// PreUpdate 3D hit-test: claims [`UiInputCapture::pointer_over_plugin_surface`]
/// when an interactive plugin 3D primitive sits closer than any catalog billboard.
#[allow(clippy::too_many_arguments)]
pub(crate) fn track_plugin_3d_pointer(
    pause_menu: Option<Res<PauseMenuState>>,
    hud: Option<Res<HudVisibility>>,
    mut capture: Option<ResMut<UiInputCapture>>,
    render_resolution: Option<Res<RenderResolutionSettings>>,
    scene: Option<Res<ExplorerScene>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    camera_query: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    billboards: Query<(&MediaBillboard, &GlobalTransform, &Visibility)>,
    mut state: ResMut<PluginScene3dState>,
) {
    state.hovered = None;
    let Some(capture) = capture.as_deref_mut() else {
        return;
    };
    if plugin_hud_suspended(pause_menu.as_deref(), Some(capture), hud.as_deref()) {
        return;
    }
    // Keep plugin pointer capture asserted for the full duration of an active 3D drag,
    // even when the cursor slides off the original primitive or over another surface.
    if state.active_drag.is_some() {
        capture.pointer_over_plugin_surface = true;
        return;
    }
    if capture.pointer_over_ui
        || capture.pointer_over_live_window
        || capture.pointer_over_plugin_surface
    {
        return;
    }
    if state.modules.is_empty() {
        return;
    }
    let (Ok(window), Ok((camera, camera_global)), Some(res), Some(scene)) = (
        windows.single(),
        camera_query.single(),
        render_resolution.as_deref(),
        scene.as_deref(),
    ) else {
        return;
    };
    let Some((ray_origin, ray_dir)) = cursor_world_ray(window, camera, camera_global, res) else {
        return;
    };
    let billboard_dist =
        nearest_billboard_hit(ray_origin, ray_dir, scene.billboard_world_size, &billboards)
            .map(|hit| hit.distance);

    let mut best: Option<PrimHit> = None;
    for (module_key, record) in &state.modules {
        for target in &record.interactive {
            let Some((distance, world_hit)) = ray_hit_target(ray_origin, ray_dir, &target.shape)
            else {
                continue;
            };
            if billboard_dist.is_some_and(|bd| distance >= bd) {
                continue;
            }
            if best.as_ref().is_none_or(|b| distance < b.distance) {
                best = Some(PrimHit {
                    module_key: module_key.clone(),
                    prim_id: target.prim_id,
                    space: target.space,
                    draggable: target.draggable,
                    distance,
                    world_hit,
                });
            }
        }
    }

    if best.is_some() {
        capture.pointer_over_plugin_surface = true;
        state.hovered = best;
    }
}

/// Converts routed [`ControlInput`] (`Action::Select`) and [`WorldRightClick`]
/// interactions on 3D plugin primitives into [`PluginEvent`]s without reading raw
/// device inputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_plugin_3d_interactions(
    input: ControlInput,
    mut right_clicks: MessageReader<WorldRightClick>,
    pause_menu: Option<Res<PauseMenuState>>,
    capture: Option<Res<UiInputCapture>>,
    hud: Option<Res<HudVisibility>>,
    render_resolution: Option<Res<RenderResolutionSettings>>,
    scene: Res<ExplorerScene>,
    windows: Query<&Window, With<PrimaryWindow>>,
    camera_query: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    mut state: ResMut<PluginScene3dState>,
) {
    let has_right_click = right_clicks.read().count() > 0;
    if plugin_hud_suspended(pause_menu.as_deref(), capture.as_deref(), hud.as_deref()) {
        if let Some((prev_mod, prev_prim)) = state.last_hovered_key.take() {
            state.pending_events.push((
                ModuleKey::from_qualified(prev_mod),
                PluginEvent::ScenePrimHover {
                    prim_id: prev_prim,
                    hovered: false,
                },
            ));
        }
        if let Some(drag) = state.active_drag.take() {
            let pos = world_to_space(drag.last_world_pos, drag.space, &scene);
            state.pending_events.push((
                ModuleKey::from_qualified(drag.module_key),
                PluginEvent::ScenePrimDrag {
                    prim_id: drag.prim_id,
                    pos,
                    is_final: true,
                },
            ));
        }
        return;
    }

    let current_key = state
        .hovered
        .as_ref()
        .map(|hit| (hit.module_key.clone(), hit.prim_id));
    if current_key != state.last_hovered_key {
        if let Some((prev_mod, prev_prim)) = state.last_hovered_key.take() {
            state.pending_events.push((
                ModuleKey::from_qualified(prev_mod),
                PluginEvent::ScenePrimHover {
                    prim_id: prev_prim,
                    hovered: false,
                },
            ));
        }
        if let Some((next_mod, next_prim)) = &current_key {
            state.pending_events.push((
                ModuleKey::from_qualified(next_mod.clone()),
                PluginEvent::ScenePrimHover {
                    prim_id: *next_prim,
                    hovered: true,
                },
            ));
            state.last_hovered_key = current_key;
        }
    }

    // Handle active drag updates / completion.
    if let Some(mut drag) = state.active_drag.take() {
        let mut world_pos = drag.last_world_pos;
        if let (Ok(window), Ok((camera, camera_global)), Some(res)) = (
            windows.single(),
            camera_query.single(),
            render_resolution.as_deref(),
        ) {
            if let Some((ray_origin, ray_dir)) =
                cursor_world_ray(window, camera, camera_global, res)
            {
                if let Some(hit) =
                    ray_plane_hit(ray_origin, ray_dir, drag.plane_point, drag.plane_normal)
                {
                    world_pos = hit;
                    drag.last_world_pos = hit;
                }
            }
        }
        let pos = world_to_space(world_pos, drag.space, &scene);
        if input.just_released(Action::Select) || !input.pressed(Action::Select) {
            state.pending_events.push((
                ModuleKey::from_qualified(drag.module_key),
                PluginEvent::ScenePrimDrag {
                    prim_id: drag.prim_id,
                    pos,
                    is_final: true,
                },
            ));
        } else {
            state.pending_events.push((
                ModuleKey::from_qualified(drag.module_key.clone()),
                PluginEvent::ScenePrimDrag {
                    prim_id: drag.prim_id,
                    pos,
                    is_final: false,
                },
            ));
            state.active_drag = Some(drag);
        }
        return;
    }

    if let Some(hit) = state.hovered.clone() {
        let pos = world_to_space(hit.world_hit, hit.space, &scene);
        if input.just_pressed(Action::Select) {
            state.pending_events.push((
                ModuleKey::from_qualified(hit.module_key.clone()),
                PluginEvent::ScenePrimClick {
                    prim_id: hit.prim_id,
                    button: PointerButton::Primary,
                    pos,
                },
            ));
            if hit.draggable {
                let plane_normal = camera_query
                    .single()
                    .map(|(_, cam)| (cam.rotation() * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z))
                    .unwrap_or(Vec3::NEG_Z);
                state.active_drag = Some(ActivePrimDrag {
                    module_key: hit.module_key,
                    prim_id: hit.prim_id,
                    space: hit.space,
                    plane_normal,
                    plane_point: hit.world_hit,
                    last_world_pos: hit.world_hit,
                });
            }
        } else if has_right_click {
            state.pending_events.push((
                ModuleKey::from_qualified(hit.module_key),
                PluginEvent::ScenePrimClick {
                    prim_id: hit.prim_id,
                    button: PointerButton::Secondary,
                    pos,
                },
            ));
        }
    }
}

// ---------------------------------------------------------------------------
// Coordinate & Geometry Helpers
// ---------------------------------------------------------------------------

fn space_unit_scale(space: CoordSpace, billboard_world_size: f32) -> f32 {
    match space {
        CoordSpace::Cube => billboard_world_size,
        CoordSpace::World => 1.0,
    }
}

fn resolve_world_transform(prim: &PrimTransform, scene: &ExplorerScene) -> Transform {
    let raw_t = sanitize_vec3(prim.translation).clamp(
        Vec3::splat(-MAX_COORD_MAGNITUDE),
        Vec3::splat(MAX_COORD_MAGNITUDE),
    );
    let translation = match prim.space {
        CoordSpace::Cube => cube_to_world(raw_t.to_array(), scene),
        CoordSpace::World => raw_t,
    };
    let rotation = if prim.rotation.iter().all(|v| v.is_finite()) {
        let q = Quat::from_xyzw(
            prim.rotation[0],
            prim.rotation[1],
            prim.rotation[2],
            prim.rotation[3],
        );
        if q.is_finite() && q.length_squared() > 1e-8 {
            q.normalize()
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };
    let scale = sanitize_vec3(prim.scale)
        .abs()
        .clamp(Vec3::splat(1e-3), Vec3::splat(MAX_PRIM_SCALE));
    Transform {
        translation,
        rotation,
        scale,
    }
}

fn local_offset_to_world(local: [f32; 3], xform: &Transform, unit_scale: f32) -> Vec3 {
    let p = sanitize_vec3(local).clamp(
        Vec3::splat(-MAX_COORD_MAGNITUDE),
        Vec3::splat(MAX_COORD_MAGNITUDE),
    );
    xform.translation + xform.rotation * (p * xform.scale * unit_scale)
}

fn world_to_space(world: Vec3, space: CoordSpace, scene: &ExplorerScene) -> [f32; 3] {
    match space {
        CoordSpace::World => world.to_array(),
        CoordSpace::Cube => {
            ((world - scene.folders.origin) / scene.billboard_world_size.max(0.01)).to_array()
        }
    }
}

fn sanitize_vec3(v: [f32; 3]) -> Vec3 {
    Vec3::new(
        if v[0].is_finite() { v[0] } else { 0.0 },
        if v[1].is_finite() { v[1] } else { 0.0 },
        if v[2].is_finite() { v[2] } else { 0.0 },
    )
}

fn sanitize_positive(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

fn sanitize_thickness(v: f32) -> f32 {
    sanitize_positive(v, 0.02).clamp(0.002, MAX_THICKNESS)
}

fn sanitize_color(c: ColorRgba) -> [f32; 4] {
    let clamp = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            1.0
        }
    };
    [clamp(c.r), clamp(c.g), clamp(c.b), clamp(c.a)]
}

#[allow(clippy::disallowed_methods)] // Plugin-supplied sRGB to linear conversion
fn srgb_to_linear_rgba(srgb: [f32; 4]) -> [f32; 4] {
    let lin = Color::srgba(srgb[0], srgb[1], srgb[2], srgb[3]).to_linear();
    [lin.red, lin.green, lin.blue, lin.alpha]
}

fn box_corners(center: Vec3, rotation: Quat, half: Vec3) -> [Vec3; 8] {
    [
        center + rotation * Vec3::new(-half.x, -half.y, -half.z),
        center + rotation * Vec3::new(half.x, -half.y, -half.z),
        center + rotation * Vec3::new(-half.x, half.y, -half.z),
        center + rotation * Vec3::new(half.x, half.y, -half.z),
        center + rotation * Vec3::new(-half.x, -half.y, half.z),
        center + rotation * Vec3::new(half.x, -half.y, half.z),
        center + rotation * Vec3::new(-half.x, half.y, half.z),
        center + rotation * Vec3::new(half.x, half.y, half.z),
    ]
}

fn ray_hit_target(ray_origin: Vec3, ray_dir: Vec3, shape: &HitShape) -> Option<(f32, Vec3)> {
    match shape {
        HitShape::Rect {
            transform,
            half_size,
        } => {
            let (dist, _) = ray_rect_hit(ray_origin, ray_dir, transform, *half_size)?;
            Some((dist, ray_origin + ray_dir * dist))
        }
        HitShape::Sphere { center, radius } => {
            let oc = ray_origin - *center;
            let b = oc.dot(ray_dir);
            let c = oc.length_squared() - radius * radius;
            let disc = b * b - c;
            if disc < 0.0 {
                return None;
            }
            let sqrt_d = disc.sqrt();
            let t = if -b - sqrt_d > 0.0 {
                -b - sqrt_d
            } else if -b + sqrt_d > 0.0 {
                -b + sqrt_d
            } else {
                return None;
            };
            Some((t, ray_origin + ray_dir * t))
        }
        HitShape::Obb {
            center,
            half_extents,
            rotation,
        } => {
            let inv_rot = rotation.inverse();
            let local_origin = inv_rot * (ray_origin - *center);
            let local_dir = inv_rot * ray_dir;
            let min = -*half_extents;
            let max = *half_extents;
            let mut tmin = 0.0f32;
            let mut tmax = f32::INFINITY;
            for axis in 0..3 {
                let d = local_dir[axis];
                if d.abs() < 1e-8 {
                    if local_origin[axis] < min[axis] || local_origin[axis] > max[axis] {
                        return None;
                    }
                } else {
                    let inv = 1.0 / d;
                    let mut t1 = (min[axis] - local_origin[axis]) * inv;
                    let mut t2 = (max[axis] - local_origin[axis]) * inv;
                    if t1 > t2 {
                        std::mem::swap(&mut t1, &mut t2);
                    }
                    tmin = tmin.max(t1);
                    tmax = tmax.min(t2);
                    if tmin > tmax {
                        return None;
                    }
                }
            }
            (tmin > 0.0).then(|| (tmin, ray_origin + ray_dir * tmin))
        }
    }
}

fn ray_plane_hit(
    ray_origin: Vec3,
    ray_dir: Vec3,
    plane_point: Vec3,
    plane_normal: Vec3,
) -> Option<Vec3> {
    let denom = ray_dir.dot(plane_normal);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (plane_point - ray_origin).dot(plane_normal) / denom;
    (t > 0.0 && t.is_finite()).then(|| ray_origin + ray_dir * t)
}

// ---------------------------------------------------------------------------
// Batched Vertex-Colored Mesh Builder (Single Draw Call per Module)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct BatchedMeshBuilder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl BatchedMeshBuilder {
    fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn push_strut(&mut self, start: Vec3, end: Vec3, thickness: f32, srgb_color: [f32; 4]) {
        let delta = end - start;
        let len = delta.length();
        if !len.is_finite() || len <= 1e-6 {
            return;
        }
        let dir = delta / len;
        let rot = Quat::from_rotation_arc(Vec3::Z, dir);
        let center = (start + end) * 0.5;
        self.push_box(
            center,
            rot,
            Vec3::new(thickness, thickness, len),
            srgb_color,
        );
    }

    fn push_box(&mut self, center: Vec3, rotation: Quat, size: Vec3, srgb_color: [f32; 4]) {
        let half = size * 0.5;
        let lin = srgb_to_linear_rgba(srgb_color);
        let corners = box_corners(center, rotation, half);
        const FACES: [([usize; 4], Vec3); 6] = [
            ([4, 5, 7, 6], Vec3::Z),
            ([1, 0, 2, 3], Vec3::NEG_Z),
            ([5, 1, 3, 7], Vec3::X),
            ([0, 4, 6, 2], Vec3::NEG_X),
            ([6, 7, 3, 2], Vec3::Y),
            ([0, 1, 5, 4], Vec3::NEG_Y),
        ];
        for (face, normal_local) in FACES {
            let base = self.positions.len() as u32;
            let n = (rotation * normal_local).normalize_or(Vec3::Y).to_array();
            for idx in face {
                self.positions.push(corners[idx].to_array());
                self.normals.push(n);
                self.colors.push(lin);
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    fn push_diamond(&mut self, center: Vec3, rotation: Quat, radius: f32, srgb_color: [f32; 4]) {
        let lin = srgb_to_linear_rgba(srgb_color);
        let pts = [
            center + rotation * Vec3::new(0.0, radius, 0.0),
            center + rotation * Vec3::new(0.0, -radius, 0.0),
            center + rotation * Vec3::new(radius, 0.0, 0.0),
            center + rotation * Vec3::new(0.0, 0.0, radius),
            center + rotation * Vec3::new(-radius, 0.0, 0.0),
            center + rotation * Vec3::new(0.0, 0.0, -radius),
        ];
        const TRIS: [[usize; 3]; 8] = [
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 5],
            [0, 5, 2],
            [1, 3, 2],
            [1, 4, 3],
            [1, 5, 4],
            [1, 2, 5],
        ];
        for tri in TRIS {
            let base = self.positions.len() as u32;
            let a = pts[tri[0]];
            let b = pts[tri[1]];
            let c = pts[tri[2]];
            let n = (b - a).cross(c - a).normalize_or(Vec3::Y).to_array();
            for p in [a, b, c] {
                self.positions.push(p.to_array());
                self.normals.push(n);
                self.colors.push(lin);
            }
            self.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }

    fn push_uv_sphere(&mut self, center: Vec3, radius: f32, srgb_color: [f32; 4]) {
        const SECTORS: usize = 10;
        const STACKS: usize = 6;
        let lin = srgb_to_linear_rgba(srgb_color);
        let base = self.positions.len() as u32;
        for stack in 0..=STACKS {
            let phi =
                std::f32::consts::PI * (stack as f32 / STACKS as f32) - std::f32::consts::FRAC_PI_2;
            let (sin_p, cos_p) = phi.sin_cos();
            for sector in 0..=SECTORS {
                let theta = std::f32::consts::TAU * (sector as f32 / SECTORS as f32);
                let (sin_t, cos_t) = theta.sin_cos();
                let dir = Vec3::new(cos_p * cos_t, sin_p, cos_p * sin_t);
                self.positions.push((center + dir * radius).to_array());
                self.normals.push(dir.to_array());
                self.colors.push(lin);
            }
        }
        let stride = (SECTORS + 1) as u32;
        for stack in 0..STACKS as u32 {
            for sector in 0..SECTORS as u32 {
                let a = base + stack * stride + sector;
                let b = a + stride;
                self.indices
                    .extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }

    fn push_ring(&mut self, center: Vec3, rotation: Quat, radius: f32, srgb_color: [f32; 4]) {
        const SEGMENTS: usize = 16;
        let thickness = (radius * 0.22).max(MIN_WORLD_THICKNESS);
        let pts: Vec<Vec3> = (0..SEGMENTS)
            .map(|i| {
                let angle = std::f32::consts::TAU * (i as f32 / SEGMENTS as f32);
                let (s, c) = angle.sin_cos();
                center + rotation * Vec3::new(c * radius, 0.0, s * radius)
            })
            .collect();
        for i in 0..SEGMENTS {
            self.push_strut(pts[i], pts[(i + 1) % SEGMENTS], thickness, srgb_color);
        }
    }

    fn build(self) -> Mesh {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors);
        mesh.insert_indices(Indices::U32(self.indices));
        mesh
    }
}

// ---------------------------------------------------------------------------
// Bounded `ab_glyph` 3D Label Rasterizer (Premultiplied RGBA8)
// ---------------------------------------------------------------------------

fn rasterize_plugin_label(font: &LabelFont, key: &LabelCacheKey) -> (Image, f32) {
    let scale = PxScale::from(LABEL_FONT_PX);
    let scaled = font.primary().as_scaled(scale);
    let line_h = scaled.height().max(12.0);
    let pad_y = (line_h * 0.24).ceil();
    let pad_x = (line_h * 0.35).ceil();
    let height = (line_h + pad_y * 2.0)
        .ceil()
        .clamp(16.0, MAX_LABEL_TEXTURE_HEIGHT as f32) as u32;

    let badge_w = key.badge.as_deref().map_or(0.0, |badge| {
        measure_text_width(font, scale, badge) + pad_x * 1.4
    });
    let gap = if badge_w > 0.0 && !key.text.is_empty() {
        (line_h * 0.25).ceil()
    } else {
        0.0
    };
    let text_w = measure_text_width(font, scale, &key.text);
    let width = (pad_x * 2.0 + badge_w + gap + text_w)
        .ceil()
        .clamp(height as f32, MAX_LABEL_TEXTURE_WIDTH as f32) as u32;

    let mut pixels = vec![0u8; (width as usize) * (height as usize) * 4];
    let radius = (height as f32) * 0.28;
    let backdrop = key.bg_rgba;
    let border = key.border_rgba;

    // Draw antialiased rounded-rect pill backdrop + subtle 1 px rim.
    for y in 0..height {
        for x in 0..width {
            let d = rounded_rect_sdf(
                Vec2::new(x as f32 + 0.5, y as f32 + 0.5),
                Vec2::new(width as f32, height as f32),
                radius,
            );
            let fill_cov = (0.5 - d).clamp(0.0, 1.0);
            if fill_cov > 0.0 {
                blend_premul(&mut pixels, width, x, y, backdrop, fill_cov);
            }
            let rim_cov = (1.0 - (d + 0.75).abs()).clamp(0.0, 1.0);
            if rim_cov > 0.0 {
                blend_premul(&mut pixels, width, x, y, border, rim_cov * 0.65);
            }
        }
    }

    let baseline = ((height as f32) - line_h) * 0.5 + scaled.ascent();
    let mut cursor_x = pad_x;

    if let Some(badge) = key.badge.as_deref() {
        let bx0 = cursor_x;
        let by0 = pad_y * 0.5;
        let bh = (height as f32 - pad_y).max(8.0);
        let br = bh * 0.32;
        for y in (by0.floor() as u32).min(height)..((by0 + bh).ceil() as u32).min(height) {
            for x in (bx0.floor() as u32).min(width)..((bx0 + badge_w).ceil() as u32).min(width) {
                let d = rounded_rect_sdf(
                    Vec2::new(x as f32 + 0.5 - bx0, y as f32 + 0.5 - by0),
                    Vec2::new(badge_w, bh),
                    br,
                );
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    blend_premul(&mut pixels, width, x, y, key.badge_bg_rgba, cov);
                }
            }
        }
        draw_glyph_run(
            &mut pixels,
            width,
            height,
            font,
            scale,
            badge,
            cursor_x + pad_x * 0.7,
            baseline,
            key.badge_fg_rgba,
        );
        cursor_x += badge_w + gap;
    }

    if !key.text.is_empty() {
        draw_glyph_run(
            &mut pixels,
            width,
            height,
            font,
            scale,
            &key.text,
            cursor_x,
            baseline,
            key.text_rgba,
        );
    }

    let aspect_ratio = (width as f32 / height.max(1) as f32).max(0.5);
    let image = Image::new(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    (image, aspect_ratio)
}

fn measure_text_width(font: &LabelFont, scale: PxScale, text: &str) -> f32 {
    let mut width = 0.0f32;
    for ch in text.chars() {
        let (f, gid) = font.resolve(ch);
        width += f.as_scaled(scale).h_advance(gid);
    }
    width
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph_run(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    font: &LabelFont,
    scale: PxScale,
    text: &str,
    start_x: f32,
    baseline: f32,
    color: [u8; 4],
) {
    let mut caret = start_x;
    for ch in text.chars() {
        let (f, gid) = font.resolve(ch);
        let scaled = f.as_scaled(scale);
        let glyph = gid.with_scale_and_position(scale, point(caret, baseline));
        if let Some(outlined) = f.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                let px = bounds.min.x.floor() as i32 + gx as i32;
                let py = bounds.min.y.floor() as i32 + gy as i32;
                if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                    blend_premul(pixels, width, px as u32, py as u32, color, cov);
                }
            });
        }
        caret += scaled.h_advance(gid);
        if caret >= width as f32 {
            break;
        }
    }
}

fn rounded_rect_sdf(p: Vec2, size: Vec2, radius: f32) -> f32 {
    let half = size * 0.5;
    let r = radius.min(half.x).min(half.y);
    let q = (p - half).abs() - (half - Vec2::splat(r));
    q.max(Vec2::ZERO).length() + q.max_element().min(0.0) - r
}

fn blend_premul(pixels: &mut [u8], width: u32, x: u32, y: u32, rgba: [u8; 4], coverage: f32) {
    let cov = coverage.clamp(0.0, 1.0);
    let src_a = (rgba[3] as f32 / 255.0) * cov;
    if src_a <= 0.0 {
        return;
    }
    let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
    let dst_r = pixels[idx] as f32 / 255.0;
    let dst_g = pixels[idx + 1] as f32 / 255.0;
    let dst_b = pixels[idx + 2] as f32 / 255.0;
    let dst_a = pixels[idx + 3] as f32 / 255.0;

    let src_r = (rgba[0] as f32 / 255.0) * src_a;
    let src_g = (rgba[1] as f32 / 255.0) * src_a;
    let src_b = (rgba[2] as f32 / 255.0) * src_a;

    let inv = 1.0 - src_a;
    pixels[idx] = ((src_r + dst_r * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
    pixels[idx + 1] = ((src_g + dst_g * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
    pixels[idx + 2] = ((src_b + dst_b * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
    pixels[idx + 3] = ((src_a + dst_a * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
}

fn label_pill_colors(hud_theme: &HudTheme) -> ([u8; 4], [u8; 4]) {
    let theme = &hud_theme.0;
    let top = theme.surface.chassis.top.0;
    let bottom = theme.surface.chassis.bottom.0;
    let bg_alpha = theme.surface.chassis_alpha.clamp(0.86, 0.96);
    let bg = theme_rgba_to_u8([
        (top[0] + bottom[0]) * 0.5,
        (top[1] + bottom[1]) * 0.5,
        (top[2] + bottom[2]) * 0.5,
        bg_alpha,
    ]);
    let b = theme.border.subtle.0;
    let border = theme_rgba_to_u8([b[0], b[1], b[2], b[3].clamp(0.72, 0.95)]);
    (bg, border)
}

fn relative_luminance_u8(rgba: [u8; 4]) -> f32 {
    let lin = |channel: u8| {
        let s = f32::from(channel) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(rgba[0]) + 0.7152 * lin(rgba[1]) + 0.0722 * lin(rgba[2])
}

fn contrast_ratio_u8(a: [u8; 4], b: [u8; 4]) -> f32 {
    let la = relative_luminance_u8(a);
    let lb = relative_luminance_u8(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Picks whichever of dark or light ink maximizes WCAG contrast against `bg`.
fn contrasting_foreground_rgba(bg: [u8; 4]) -> [u8; 4] {
    const DARK_INK: [u8; 4] = [18, 22, 30, 255];
    const LIGHT_INK: [u8; 4] = [245, 247, 250, 255];
    if contrast_ratio_u8(DARK_INK, bg) >= contrast_ratio_u8(LIGHT_INK, bg) {
        DARK_INK
    } else {
        LIGHT_INK
    }
}

fn theme_rgba_to_u8(rgba: [f32; 4]) -> [u8; 4] {
    [
        (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn map_sandbox_tone(tone: UiTone) -> PluginUiTone {
    match tone {
        UiTone::Primary => PluginUiTone::Primary,
        UiTone::Secondary => PluginUiTone::Secondary,
        UiTone::Muted => PluginUiTone::Muted,
        UiTone::Readout => PluginUiTone::Readout,
        UiTone::Header => PluginUiTone::Header,
        UiTone::Badge => PluginUiTone::Badge,
        UiTone::AccentHardware => PluginUiTone::AccentHardware,
        UiTone::AccentSearch => PluginUiTone::AccentSearch,
        UiTone::AccentMeter => PluginUiTone::AccentMeter,
        UiTone::StatusLive => PluginUiTone::StatusLive,
        UiTone::StatusInfo => PluginUiTone::StatusInfo,
        UiTone::StatusOk => PluginUiTone::StatusOk,
        UiTone::StatusWarning => PluginUiTone::StatusWarning,
        UiTone::StatusError => PluginUiTone::StatusError,
        UiTone::AxisX => PluginUiTone::AxisX,
        UiTone::AxisY => PluginUiTone::AxisY,
        UiTone::AxisZ => PluginUiTone::AxisZ,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{ProjectionPage, SpatialApiClient};
    use spatial_geometry::Bounds3;
    use spatial_viewer_ui::{update_plugin_surface_pointer_capture, PluginSurfacesPlugin};

    use crate::folders::FolderScene;

    fn test_scene() -> ExplorerScene {
        ExplorerScene {
            projection: ProjectionPage {
                axis_labels: [None, None, None],
                axis_pole_labels: None,
                score_label: None,
                cap_table: Vec::new(),
                offset: 0,
                limit: 100,
                total: 0,
                points: Vec::new(),
            }
            .into(),
            bounds: Bounds3 {
                minimum: Vec3::ZERO,
                maximum: Vec3::ZERO,
                center: Vec3::ZERO,
                max_extent: 1.0,
            },
            image_points: Vec::new(),
            client: SpatialApiClient::new("http://127.0.0.1:1"),
            projection_limit: 100,
            folders: FolderScene::default(),
            folder_generation: 0,
            catalog_generation: 0,
            texture_budget_mib: 64,
            image_concurrency: 1,
            max_texture_side: 0,
            billboard_world_size: 1.0,
            camera_speed: 1.0,
            navigation_reference_distance: 1.0,
            initial_view_distance: 5.0,
            axis_labels: ["X".to_owned(), "Y".to_owned(), "Z".to_owned()],
            debug_probe_billboard: false,
        }
    }

    #[test]
    fn obb_ray_hit_respects_box_rotation() {
        // 45-degree rotation around Y turns a 1x1x0.1 thin slab into a diagonal plane.
        let rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        let shape = HitShape::Obb {
            center: Vec3::ZERO,
            half_extents: Vec3::new(1.0, 1.0, 0.1),
            rotation,
        };

        // Point on the rotated slab's long diagonal (x = 0.65, z = -0.65) hits.
        let hit_ray_origin = Vec3::new(0.65, 0.0, 3.0);
        let dir = Vec3::NEG_Z;
        let hit = ray_hit_target(hit_ray_origin, dir, &shape);
        assert!(hit.is_some(), "ray through rotated slab diagonal must hit");

        // Point off the rotated diagonal (inside the unrotated AABB) misses.
        let miss_origin = Vec3::new(0.65, 3.0, 0.65);
        let miss = ray_hit_target(miss_origin, Vec3::NEG_Y, &shape);
        assert!(
            miss.is_none(),
            "ray outside the rotated slab must miss instead of matching an unrotated AABB"
        );
    }

    #[test]
    fn label_cache_reuses_unchanged_keys_and_eviction_preserves_live_handles() {
        let mut cache = LabelTextureCache::default();
        let mut images = Assets::<Image>::default();
        let font = crate::label_font::load_label_font();

        let make_key = |idx: usize| LabelCacheKey {
            text: format!("label-{idx}"),
            badge: None,
            text_rgba: [240, 240, 240, 255],
            bg_rgba: [20, 24, 32, 232],
            border_rgba: [80, 90, 110, 200],
            badge_bg_rgba: [200, 160, 40, 255],
            badge_fg_rgba: [18, 22, 30, 255],
        };

        let first_key = make_key(0);
        let (first_handle, _) = cache.get_or_insert("mod-a", first_key.clone(), &font, &mut images);

        // Retaining `first_key` keeps it cached and returns the exact same Handle<Image>.
        let mut keep = HashSet::new();
        keep.insert(first_key.clone());
        cache.retain_module_keys("mod-a", &keep);
        let (reused_handle, _) =
            cache.get_or_insert("mod-a", first_key.clone(), &font, &mut images);
        assert_eq!(first_handle.id(), reused_handle.id());

        // Fill past MAX_LABEL_CACHE_ENTRIES to trigger LRU eviction of `first_key`.
        for idx in 1..=(MAX_LABEL_CACHE_ENTRIES + 4) {
            let _ = cache.get_or_insert("mod-a", make_key(idx), &font, &mut images);
        }
        assert!(cache.len() <= MAX_LABEL_CACHE_ENTRIES);
        assert!(
            images.get(&first_handle).is_some(),
            "evicting a cache entry must not forcibly remove a live Handle<Image> from Assets<Image>"
        );
    }

    #[test]
    fn label_badge_foreground_adapts_contrast_for_light_and_dark_backgrounds() {
        let on_light = contrasting_foreground_rgba([245, 245, 245, 255]);
        assert!(contrast_ratio_u8(on_light, [245, 245, 245, 255]) > 10.0);

        let on_dark = contrasting_foreground_rgba([16, 20, 28, 255]);
        assert!(contrast_ratio_u8(on_dark, [16, 20, 28, 255]) > 10.0);
    }

    #[test]
    fn pointer_over_3d_primitive_and_active_drag_survive_pre_update_and_update() {
        use bevy::camera::RenderTarget;

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(bevy::input::InputPlugin)
            .add_plugins(PluginSurfacesPlugin)
            .init_resource::<UiInputCapture>()
            .init_resource::<RenderResolutionSettings>()
            .init_resource::<PluginScene3dState>()
            .insert_resource(test_scene())
            .add_systems(
                PreUpdate,
                track_plugin_3d_pointer.after(update_plugin_surface_pointer_capture),
            );

        // Spawn primary window with cursor centered at (400, 300) and a FlyCamera looking -Z.
        let mut window = Window {
            resolution: (800u32, 600u32).into(),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        let win_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

        let mut camera = Camera::default();
        let proj = Projection::Perspective(PerspectiveProjection::default());
        camera.computed.target_info = Some(bevy::camera::RenderTargetInfo {
            physical_size: UVec2::new(800, 600),
            scale_factor: 1.0,
        });
        camera.computed.clip_from_view = proj.get_clip_from_view();
        app.world_mut().spawn((
            camera,
            RenderTarget::Window(bevy::window::WindowRef::Entity(win_entity)),
            proj,
            Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            GlobalTransform::from(
                Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            ),
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
        ));

        // Register an interactive 3D sphere centered at origin (directly under the cursor ray).
        {
            let mut state = app.world_mut().resource_mut::<PluginScene3dState>();
            let mut rec = ModuleScene3dRecord::new(Scene3dSnapshot::empty(1));
            rec.dirty = false;
            rec.interactive.push(InteractivePrimTarget {
                prim_id: 7,
                space: CoordSpace::World,
                draggable: true,
                shape: HitShape::Sphere {
                    center: Vec3::ZERO,
                    radius: 1.0,
                },
            });
            state.modules.insert("p/m".to_owned(), rec);
        }

        // Full Bevy frame: PreUpdate (update_plugin_surface_pointer_capture -> track_plugin_3d_pointer)
        // followed by Update (handle_plugin_ui_interactions).
        app.update();
        assert!(
            app.world()
                .resource::<UiInputCapture>()
                .pointer_over_plugin_surface,
            "3D hover pointer capture set in PreUpdate must survive Update's handle_plugin_ui_interactions"
        );

        // Move cursor off the sphere, but activate an active 3D drag: capture must remain true!
        {
            let mut win = app.world_mut().entity_mut(win_entity);
            win.get_mut::<Window>()
                .unwrap()
                .set_cursor_position(Some(Vec2::new(5.0, 5.0)));
        }
        {
            let mut state = app.world_mut().resource_mut::<PluginScene3dState>();
            state.active_drag = Some(ActivePrimDrag {
                module_key: "p/m".to_owned(),
                prim_id: 7,
                space: CoordSpace::World,
                plane_normal: Vec3::Z,
                plane_point: Vec3::ZERO,
                last_world_pos: Vec3::ZERO,
            });
        }
        app.update();
        assert!(
            app.world()
                .resource::<UiInputCapture>()
                .pointer_over_plugin_surface,
            "active 3D primitive drag must keep pointer_over_plugin_surface true across PreUpdate and Update"
        );
    }
}
