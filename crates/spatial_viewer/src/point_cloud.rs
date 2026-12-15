//! Data-oriented GPU-resident point-cloud rendering for the projection markers.
//!
//! All point data lives in flat arrays inside the [`PointCloud`] resource and
//! each spatial chunk is baked **once** on catalog layout into a static cube
//! mesh whose vertices reference a persistent per-point GPU storage buffer
//! ([`GpuPointState`], 48 bytes/point). Visibility toggles (tier handoffs,
//! cutaway slice, animation withhold), color changes, and point moves patch
//! only dirty slots via `RenderQueue::write_buffer` on the exact same frame as
//! [`crate::base_atlas::BaseAtlasRenderBridge`], with zero CPU chunk mesh
//! rebuilds and zero `MeshAllocator` churn.
//!
//! On top of the chunks sits a fixed view boundary around the camera: chunks
//! beyond the budgeted radius are hidden entirely and opaque boundary walls
//! labelled "More points beyond this point" close the box, so the renderer
//! never pays for far geometry and the user still knows the data continues.

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI};

use crate::label_font::LabelFont;
use bevy::{
    asset::{embedded_asset, RenderAssetUsages},
    camera::{primitives::Aabb, visibility::NoAutoAabb},
    math::primitives::Rectangle,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::{
        erased_render_asset::prepare_erased_assets,
        mesh::RenderMesh,
        render_asset::{prepare_assets, RenderAssetBytesPerFrameLimiter, RenderAssets},
        render_resource::{AsBindGroup, BufferDescriptor, BufferUsages},
        renderer::{RenderDevice, RenderQueue},
        storage::{GpuShaderStorageBuffer, ShaderStorageBuffer},
        texture::GpuImage,
        ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems,
    },
    shader::{load_shader_library, ShaderRef},
};

use crate::axis_gizmo::{render_label_text, LabelTextLine};
use crate::FlyCamera;

/// Rough number of points baked into one chunk mesh. Large enough that a
/// 100k-point catalog stays under ~100 draw calls, small enough that initial
/// chunk bakes spread cleanly over the first few frames.
const POINT_CHUNK_TARGET_POINTS: usize = 1024;
/// Upper bound on initial layout chunk mesh bakes applied per frame.
const POINT_CHUNK_REBUILDS_PER_FRAME: usize = 3;
/// Points baked into initial chunk meshes per frame.
const POINT_BAKES_PER_FRAME: usize = 2 * POINT_CHUNK_TARGET_POINTS;
/// Maximum shader cube expansion factor (`MAX_EXPANSION_SCALE` in
/// `point_cloud_common.wgsl`), used to pad chunk `Aabb`s conservatively so
/// frustum culling never clips expanded distant cubes.
const MAX_POINT_EXPANSION_SCALE: f32 = 256.0;
/// Maximum number of points allowed inside the view boundary. The boundary
/// radius adapts so the visible chunk set stays under this budget.
const VISIBLE_POINT_BUDGET: usize = 60_000;
/// Camera movement (as a fraction of the chunk cell size) that triggers a
/// visibility recompute.
const VIEW_BOUNDS_RECOMPUTE_MOVE_FACTOR: f32 = 0.25;
/// The boundary never shrinks below this many chunk cells so the immediate
/// neighborhood of the camera is always rendered.
const VIEW_BOUNDS_MIN_CELL_RADIUS: f32 = 1.5;
/// Fraction of a boundary face's width the label text spans.
const WALL_TEXT_WIDTH_FRACTION: f32 = 0.55;
const WALL_TEXT_FONT_SIZE: f32 = 96.0;
const WALL_TEXT: &str = "More points beyond this point";
const WALL_FACE_COUNT: usize = 6;

/// 48-byte per-point GPU record mirroring `GpuPointState` in
/// `point_cloud_common.wgsl`. Every field is a 16-byte `vec4<f32>` so Rust
/// `#[repr(C)]` and WGSL storage alignment match identically.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPointState {
    /// `xyz` = center in local chunk space, `w` = edge length (`> 0.0` visible,
    /// `0.0` when hidden, sliced, or withheld).
    pub center_and_size: [f32; 4],
    /// Previous extracted frame's `(center.xyz, size)` for exact
    /// `MOTION_VECTOR_PREPASS`.
    pub prev_center_and_size: [f32; 4],
    /// Linear RGBA marker color.
    pub color: [f32; 4],
}

/// Contiguous slice of dirty [`GpuPointState`] entries written via
/// `RenderQueue::write_buffer`, fenced by layout `generation`.
#[derive(Clone)]
struct GpuPointPatch {
    generation: u64,
    start_slot: u32,
    states: Vec<GpuPointState>,
}

/// Main-world bridge holding the single reserved `ShaderStorageBuffer` handle,
/// material handle, and queued GPU buffer operations drained each frame during
/// `ExtractSchedule`.
#[derive(Resource, Default)]
pub struct PointCloudRenderBridge {
    points_handle: Option<Handle<ShaderStorageBuffer>>,
    material: Option<Handle<PointCloudMaterial>>,
    generation: u64,
    last_queued_capacity: u32,
    pending_capacity: Option<u32>,
    pending_full_upload: Option<(u64, Vec<GpuPointState>)>,
    pending_patches: Vec<GpuPointPatch>,
}

impl PointCloudRenderBridge {
    /// Reserves the single persistent `Handle<ShaderStorageBuffer>` once (never
    /// inserted into main-world `Assets<ShaderStorageBuffer>`) and creates the
    /// shared [`PointCloudMaterial`].
    pub fn ensure_material(
        &mut self,
        buffers: &Assets<ShaderStorageBuffer>,
        materials: &mut Assets<PointCloudMaterial>,
    ) -> Handle<PointCloudMaterial> {
        let points_handle = self
            .points_handle
            .get_or_insert_with(|| buffers.reserve_handle())
            .clone();
        self.material
            .get_or_insert_with(|| {
                materials.add(PointCloudMaterial {
                    points: points_handle,
                })
            })
            .clone()
    }

    fn touch_material(&self, materials: &mut Assets<PointCloudMaterial>) {
        if let Some(handle) = &self.material {
            let _ = materials.get_mut(handle);
        }
    }

    fn queue_rebuild(
        &mut self,
        generation: u64,
        states: Vec<GpuPointState>,
        materials: &mut Assets<PointCloudMaterial>,
    ) {
        let req_cap = (states.len() as u32).max(1);
        self.generation = generation;
        self.pending_patches.clear();
        self.pending_capacity = Some(req_cap);
        self.pending_full_upload = Some((generation, states));
        if req_cap != self.last_queued_capacity {
            self.last_queued_capacity = req_cap;
            self.touch_material(materials);
        }
    }

    fn queue_patch(&mut self, generation: u64, start_slot: u32, states: Vec<GpuPointState>) {
        if states.is_empty() || generation != self.generation {
            return;
        }
        self.pending_patches.push(GpuPointPatch {
            generation,
            start_slot,
            states,
        });
    }

    #[cfg(test)]
    pub(crate) fn points_handle(&self) -> Option<&Handle<ShaderStorageBuffer>> {
        self.points_handle.as_ref()
    }

    #[cfg(test)]
    fn pending_patch_count(&self) -> usize {
        self.pending_patches.len()
    }

    #[cfg(test)]
    fn pending_patched_slots(&self) -> usize {
        self.pending_patches.iter().map(|p| p.states.len()).sum()
    }
}

#[derive(Resource, Default)]
struct ExtractedPointCloudCommands {
    points_handle: Option<Handle<ShaderStorageBuffer>>,
    generation: u64,
    capacity: Option<u32>,
    full_upload: Option<(u64, Vec<GpuPointState>)>,
    patches: Vec<GpuPointPatch>,
}

#[derive(Resource, Default)]
struct PointCloudGpuState {
    allocated_points: u32,
    generation: u64,
}

fn extract_point_cloud_commands(
    mut main_world: ResMut<MainWorld>,
    mut extracted: ResMut<ExtractedPointCloudCommands>,
) {
    let Some(mut bridge) = main_world.get_resource_mut::<PointCloudRenderBridge>() else {
        return;
    };
    extracted.points_handle = bridge.points_handle.clone();
    extracted.generation = bridge.generation;
    extracted.capacity = bridge.pending_capacity.take();
    extracted.full_upload = bridge.pending_full_upload.take();
    extracted.patches.clear();
    extracted.patches.append(&mut bridge.pending_patches);
}

fn prepare_point_cloud_gpu(
    mut extracted: ResMut<ExtractedPointCloudCommands>,
    mut gpu_state: ResMut<PointCloudGpuState>,
    mut gpu_buffers: ResMut<RenderAssets<GpuShaderStorageBuffer>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let Some(points_handle) = extracted.points_handle.as_ref() else {
        return;
    };
    let points_id = points_handle.id();
    let stride = std::mem::size_of::<GpuPointState>() as u64;

    if let Some(requested_cap) = extracted.capacity.take() {
        let cap = requested_cap.max(1);
        if cap != gpu_state.allocated_points || gpu_buffers.get(points_id).is_none() {
            let new_buf = render_device.create_buffer(&BufferDescriptor {
                label: Some("point_cloud_states"),
                size: u64::from(cap) * stride,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu_buffers.insert(
                points_id,
                GpuShaderStorageBuffer {
                    buffer: new_buf,
                    had_data: true,
                },
            );
            gpu_state.allocated_points = cap;
        }
    } else if gpu_buffers.get(points_id).is_none() {
        // Always bind a valid 1-element sentinel buffer (size == 0.0 -> clip
        // collapsed) so `PointCloudMaterial` prepare never returns RetryNextUpdate.
        let sentinel_buf = render_device.create_buffer(&BufferDescriptor {
            label: Some("point_cloud_states_sentinel"),
            size: stride,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let zero_state = GpuPointState::default();
        render_queue.write_buffer(&sentinel_buf, 0, bytemuck::bytes_of(&zero_state));
        gpu_buffers.insert(
            points_id,
            GpuShaderStorageBuffer {
                buffer: sentinel_buf,
                had_data: true,
            },
        );
        gpu_state.allocated_points = 1;
    }

    if let Some((gen, states)) = extracted.full_upload.take() {
        gpu_state.generation = gen;
        if let Some(gpu_buf) = gpu_buffers.get(points_id) {
            if states.is_empty() {
                let zero_state = GpuPointState::default();
                render_queue.write_buffer(&gpu_buf.buffer, 0, bytemuck::bytes_of(&zero_state));
            } else {
                let count = states.len().min(gpu_state.allocated_points as usize);
                render_queue.write_buffer(
                    &gpu_buf.buffer,
                    0,
                    bytemuck::cast_slice(&states[..count]),
                );
            }
        }
    }

    if !extracted.patches.is_empty() {
        if let Some(gpu_buf) = gpu_buffers.get(points_id) {
            let cap = gpu_state.allocated_points;
            let active_gen = gpu_state.generation;
            for patch in extracted.patches.drain(..) {
                if patch.generation != active_gen || patch.start_slot >= cap {
                    continue;
                }
                let max_len = (cap - patch.start_slot) as usize;
                let count = patch.states.len().min(max_len);
                if count == 0 {
                    continue;
                }
                let offset = u64::from(patch.start_slot) * stride;
                let bytes = bytemuck::cast_slice(&patch.states[..count]);
                render_queue.write_buffer(&gpu_buf.buffer, offset, bytes);
            }
        } else {
            extracted.patches.clear();
        }
    }
}

/// Registers the GPU-resident unlit distance-stabilized [`PointCloudMaterial`],
/// its render-world storage-buffer bridge (ordered identically to
/// [`crate::base_atlas::BaseAtlasPlugin`]), and prevents
/// `RenderAssetBytesPerFrameLimiter` exhausted by billboard texture uploads from
/// deferring initial chunk [`RenderMesh`]es.
pub struct PointCloudPlugin;

impl Plugin for PointCloudPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "point_cloud_common.wgsl");
        embedded_asset!(app, "point_cloud.wgsl");
        embedded_asset!(app, "point_cloud_prepass.wgsl");
        app.add_plugins(MaterialPlugin::<PointCloudMaterial>::default())
            .init_resource::<PointCloudRenderBridge>();

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<SavedMeshPrepareLimit>()
                .init_resource::<ExtractedPointCloudCommands>()
                .init_resource::<PointCloudGpuState>()
                .add_systems(ExtractSchedule, extract_point_cloud_commands)
                .add_systems(
                    Render,
                    (
                        prepare_point_cloud_gpu
                            .in_set(RenderSystems::PrepareAssets)
                            .after(prepare_assets::<GpuShaderStorageBuffer>)
                            .before(prepare_erased_assets::<MeshMaterial3d<PointCloudMaterial>>),
                        (
                            suspend_upload_budget_for_meshes
                                .after(prepare_assets::<GpuImage>)
                                .before(prepare_assets::<RenderMesh>),
                            restore_upload_budget_after_meshes.after(prepare_assets::<RenderMesh>),
                        )
                            .in_set(RenderSystems::PrepareAssets),
                    ),
                );
        }
    }
}

/// Unlit, view-independent material for GPU-resident point-cloud marker cubes.
///
/// Replaces lit PBR `StandardMaterial` so cubes read cleanly from every angle
/// without dark shadow faces or view-dependent specular highlights, and reads
/// per-point position, visibility, and color from a persistent GPU storage
/// buffer updated incrementally via `RenderQueue::write_buffer`.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct PointCloudMaterial {
    #[storage(0, read_only)]
    pub points: Handle<ShaderStorageBuffer>,
}

impl Material for PointCloudMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://spatial_viewer/point_cloud.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer/point_cloud.wgsl".into()
    }

    fn prepass_vertex_shader() -> ShaderRef {
        "embedded://spatial_viewer/point_cloud_prepass.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Opaque
    }
}

/// Temporarily holds [`RenderAssetBytesPerFrameLimiter::max_bytes`] across
/// `prepare_assets::<RenderMesh>`.
///
/// `MeshAllocator` allocates and uploads vertex/index buffers before
/// `prepare_assets::<RenderMesh>` without consulting the per-frame byte limiter,
/// whereas `prepare_assets::<RenderMesh>` runs after `prepare_assets::<GpuImage>`
/// and deletes any modified `RenderMesh` before checking `bpf.exhausted()`. When
/// a billboard texture upload exhausts the per-frame budget on the same frame a
/// point-cloud chunk rebuilds (hiding/showing a point as a billboard loads or
/// evicts), deferring `RenderMesh` drops the entire chunk of ~1,024 near cubes
/// for one or more frames. Suspending the limiter only around
/// `prepare_assets::<RenderMesh>` keeps the `GpuImage` upload throttle intact
/// while preventing modified chunk meshes from vanishing.
#[derive(Resource, Default)]
struct SavedMeshPrepareLimit(Option<usize>);

fn suspend_upload_budget_for_meshes(
    mut limiter: ResMut<RenderAssetBytesPerFrameLimiter>,
    mut saved: ResMut<SavedMeshPrepareLimit>,
) {
    saved.0 = limiter.max_bytes.take();
}

fn restore_upload_budget_after_meshes(
    mut limiter: ResMut<RenderAssetBytesPerFrameLimiter>,
    mut saved: ResMut<SavedMeshPrepareLimit>,
) {
    if let Some(max_bytes) = saved.0.take() {
        limiter.max_bytes = Some(max_bytes);
    }
}

/// One projected point in the cloud.
pub struct PointCloudPoint {
    pub image_id: usize,
    pub position: Vec3,
    pub color: [f32; 4],
}

/// Chunk partition of a point set, computed off the main thread so a scene
/// reload only has to spawn chunk entities and queue their meshes.
pub struct PointCloudLayout {
    positions: Vec<Vec3>,
    colors: Vec<[f32; 4]>,
    id_to_index: HashMap<usize, u32>,
    chunk_of_point: Vec<u32>,
    chunks: Vec<LayoutChunk>,
    cell_size: f32,
    point_size: f32,
}

struct LayoutChunk {
    point_indices: Vec<u32>,
    min: Vec3,
    max: Vec3,
}

impl PointCloudLayout {
    /// Partitions `points` into spatial chunks. Pure CPU work with no asset
    /// or ECS access, so it can run on the catalog load thread.
    pub fn new(points: Vec<PointCloudPoint>, point_size: f32) -> Self {
        let mut positions = Vec::with_capacity(points.len());
        let mut colors = Vec::with_capacity(points.len());
        let mut id_to_index = HashMap::with_capacity(points.len());
        for point in points {
            let index = positions.len() as u32;
            positions.push(point.position);
            colors.push(point.color);
            id_to_index.entry(point.image_id).or_insert(index);
        }
        let mut chunk_of_point = vec![0; positions.len()];

        let cell_size = chunk_cell_size(&positions, POINT_CHUNK_TARGET_POINTS);
        let mut cells: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (index, position) in positions.iter().enumerate() {
            let cell = (*position / cell_size).floor().as_ivec3();
            cells.entry(cell).or_default().push(index as u32);
        }

        let half_point = Vec3::splat(point_size * 0.5);
        let mut chunks = Vec::with_capacity(cells.len());
        for point_indices in cells.into_values() {
            let chunk_index = chunks.len() as u32;
            let mut min = Vec3::INFINITY;
            let mut max = Vec3::NEG_INFINITY;
            for &point in &point_indices {
                let position = positions[point as usize];
                min = min.min(position);
                max = max.max(position);
                chunk_of_point[point as usize] = chunk_index;
            }
            chunks.push(LayoutChunk {
                point_indices,
                min: min - half_point,
                max: max + half_point,
            });
        }
        Self {
            positions,
            colors,
            id_to_index,
            chunk_of_point,
            chunks,
            cell_size,
            point_size,
        }
    }
}

/// Marker for the per-chunk mesh entities owned by [`PointCloud`].
#[derive(Component)]
pub struct PointCloudChunkEntity;

struct PointChunk {
    entity: Entity,
    mesh: Handle<Mesh>,
    point_indices: Vec<u32>,
    min: Vec3,
    max: Vec3,
    visible_points: usize,
}

/// Flat, data-oriented storage for every projected point plus the static
/// chunked meshes and per-point GPU state backing them.
#[derive(Resource, Default)]
pub struct PointCloud {
    positions: Vec<Vec3>,
    colors: Vec<[f32; 4]>,
    hidden: Vec<bool>,
    /// Points inside the dims-menu cutaway slice around the camera. Kept
    /// separate from `hidden` (owned by billboard load/evict) so the two
    /// hiding mechanisms restore independently; a point renders only when
    /// none of `hidden`, `sliced`, or `withheld` is set.
    sliced: Vec<bool>,
    /// Active sliced point indices so `apply_slice` visits only previously
    /// sliced points and chunks overlapping the slice sphere instead of all
    /// `N` points.
    sliced_indices: Vec<u32>,
    /// Points held back for a moment while an animation makes room for
    /// them; restored independently of the other two flags too.
    withheld: Vec<bool>,
    id_to_index: HashMap<usize, u32>,
    chunk_of_point: Vec<u32>,
    chunks: Vec<PointChunk>,
    /// Initial layout chunk mesh bake queue (each chunk bakes once on layout
    /// and never rebakes on visibility, color, slice, or position edits).
    chunk_dirty: Vec<bool>,
    dirty_queue: Vec<u32>,
    /// Chunks whose `Aabb` expanded via [`Self::set_point_position`] and must
    /// sync to ECS in [`apply_point_cloud_edits`].
    chunk_aabb_dirty: Vec<bool>,
    aabb_dirty_chunks: Vec<u32>,
    /// CPU mirror of the persistent GPU storage buffer (`array<GpuPointState>`).
    gpu_states: Vec<GpuPointState>,
    dirty_bits: Vec<u64>,
    dirty_slots: Vec<u32>,
    /// Slots moved during the current frame (so `prev_center_and_size` keeps
    /// the last extracted frame's pose during this frame, then advances after
    /// patch snapshotting).
    moved_bits: Vec<u64>,
    moved_this_frame: Vec<u32>,
    /// Slots moved on the prior frame that need one settle patch (`prev ==
    /// current`) if they stop moving this frame.
    settle_prev_slots: Vec<u32>,
    /// Incremental count of points where `hidden[i] || sliced[i]` (matches
    /// `ViewBounds::culled_points` without an O(N) scan).
    hidden_or_sliced_count: usize,
    /// Incremental sum of `chunk.visible_points` across all chunks.
    total_visible_points: usize,
    point_size: f32,
    cell_size: f32,
    /// Monotonic generation bumped on every layout rebuild so GPU patches from
    /// an older layout are fenced cleanly.
    generation: u64,
    /// Bumped whenever point visibility or the chunk set changes so the view
    /// bounds pass knows to recompute.
    epoch: u64,
}

impl PointCloud {
    pub fn point_count(&self) -> usize {
        self.positions.len()
    }

    /// Cell size of the chunk grid; the view boundary uses it as its unit.
    fn chunk_cell_size(&self) -> f32 {
        self.cell_size.max(1.0)
    }

    fn mark_gpu_dirty(&mut self, index: usize) {
        let word = index / 64;
        let bit = 1u64 << (index % 64);
        if word >= self.dirty_bits.len() {
            self.dirty_bits.resize(word + 1, 0);
        }
        if (self.dirty_bits[word] & bit) == 0 {
            self.dirty_bits[word] |= bit;
            self.dirty_slots.push(index as u32);
        }
    }

    fn mark_moved_this_frame(&mut self, index: usize) {
        let word = index / 64;
        let bit = 1u64 << (index % 64);
        if word >= self.moved_bits.len() {
            self.moved_bits.resize(word + 1, 0);
        }
        if (self.moved_bits[word] & bit) == 0 {
            self.moved_bits[word] |= bit;
            self.moved_this_frame.push(index as u32);
        }
    }

    #[inline]
    fn is_moved_this_frame(&self, index: usize) -> bool {
        let word = index / 64;
        word < self.moved_bits.len() && (self.moved_bits[word] & (1u64 << (index % 64))) != 0
    }

    /// Hides or shows a single point (identified by its image id) by patching
    /// its GPU storage-buffer record in O(1) so BOTH promotions (hide) and
    /// demotions/evictions (reveal) commit atomically on the exact same frame
    /// across all spatial chunks with zero mesh rebuilds.
    pub fn set_point_visible(&mut self, image_id: usize, visible: bool) {
        let Some(&index) = self.id_to_index.get(&image_id) else {
            return;
        };
        let index = index as usize;
        let hide = !visible;
        if self.hidden[index] == hide {
            return;
        }
        let was_hs = self.hidden[index] || self.sliced[index];
        let was_rendered = self.renders(index);
        self.hidden[index] = hide;
        let now_hs = self.hidden[index] || self.sliced[index];
        if now_hs != was_hs {
            if now_hs {
                self.hidden_or_sliced_count += 1;
            } else {
                self.hidden_or_sliced_count = self.hidden_or_sliced_count.saturating_sub(1);
            }
        }
        if self.renders(index) != was_rendered {
            self.point_rendering_changed(index);
        } else if now_hs != was_hs {
            // Even when the point is withheld (so `renders` stayed false),
            // `culled_points` changed — bump epoch so `update_view_bounds`
            // refreshes its cached count.
            self.epoch += 1;
        }
    }

    #[cfg(any(test, debug_assertions))]
    pub fn is_point_visible(&self, image_id: usize) -> bool {
        self.id_to_index
            .get(&image_id)
            .is_some_and(|&index| !self.hidden[index as usize])
    }

    #[cfg(any(test, debug_assertions))]
    pub fn is_point_withheld(&self, image_id: usize) -> bool {
        self.id_to_index
            .get(&image_id)
            .is_some_and(|&index| self.withheld[index as usize])
    }

    #[cfg(any(test, debug_assertions))]
    pub fn contains_point(&self, image_id: usize) -> bool {
        self.id_to_index.contains_key(&image_id)
    }

    /// Holds a single point back, or lets it show again, without touching
    /// whether its billboard hides it.
    pub fn set_point_withheld(&mut self, image_id: usize, withheld: bool) {
        let Some(&index) = self.id_to_index.get(&image_id) else {
            return;
        };
        let index = index as usize;
        if self.withheld[index] == withheld {
            return;
        }
        let rendered = self.renders(index);
        self.withheld[index] = withheld;
        if self.renders(index) != rendered {
            self.point_rendering_changed(index);
        }
    }

    /// A point renders only while none of its hiding flags is set.
    #[inline]
    fn renders(&self, index: usize) -> bool {
        !self.hidden[index] && !self.sliced[index] && !self.withheld[index]
    }

    /// Counts a point that just started or stopped rendering and queues an O(1)
    /// GPU storage-buffer patch (zero chunk mesh rebuild).
    fn point_rendering_changed(&mut self, index: usize) {
        let chunk_index = self.chunk_of_point[index] as usize;
        let renders = self.renders(index);
        let chunk = &mut self.chunks[chunk_index];
        if renders {
            chunk.visible_points += 1;
            self.total_visible_points += 1;
            let pos = self.positions[index];
            let current = [pos.x, pos.y, pos.z, self.point_size];
            // On reveal, sync `prev = current` so reappearing points never emit
            // bogus jump motion vectors into temporal upscaling.
            self.gpu_states[index] = GpuPointState {
                center_and_size: current,
                prev_center_and_size: current,
                color: self.colors[index],
            };
        } else {
            chunk.visible_points = chunk.visible_points.saturating_sub(1);
            self.total_visible_points = self.total_visible_points.saturating_sub(1);
            self.gpu_states[index].center_and_size[3] = 0.0;
        }
        self.mark_gpu_dirty(index);
        self.epoch += 1;
    }

    /// Updates marker colors by image id via O(1) GPU state patches, leaving
    /// static chunk meshes and visibility intact.
    pub fn update_colors(&mut self, colors: &[(usize, [f32; 4])]) {
        for &(image_id, color) in colors {
            let Some(&index) = self.id_to_index.get(&image_id) else {
                continue;
            };
            let index = index as usize;
            if self.colors[index] == color {
                continue;
            }
            self.colors[index] = color;
            self.gpu_states[index].color = color;
            if self.renders(index) {
                self.mark_gpu_dirty(index);
            }
        }
    }

    /// Moves a single point (identified by its image id) to a new position.
    /// The point keeps its chunk membership; the chunk's AABB grows
    /// synchronously to keep covering it. A GPU state patch is queued (and the
    /// epoch bumped) only when the point currently renders — a hidden or sliced
    /// point stays clip-collapsed until shown again.
    pub fn set_point_position(&mut self, image_id: usize, position: Vec3) {
        let Some(&index) = self.id_to_index.get(&image_id) else {
            return;
        };
        let index = index as usize;
        if self.positions[index] == position {
            return;
        }
        self.positions[index] = position;
        let chunk_index = self.chunk_of_point[index] as usize;
        let half_point = Vec3::splat(self.point_size * 0.5);
        let chunk = &mut self.chunks[chunk_index];
        let new_min = chunk.min.min(position - half_point);
        let new_max = chunk.max.max(position + half_point);
        if new_min != chunk.min || new_max != chunk.max {
            chunk.min = new_min;
            chunk.max = new_max;
            if !self.chunk_aabb_dirty[chunk_index] {
                self.chunk_aabb_dirty[chunk_index] = true;
                self.aabb_dirty_chunks.push(chunk_index as u32);
            }
        }
        // Bump `epoch` whenever the moved point renders, is currently sliced
        // (so a stationary camera re-evaluates slice membership if it leaves
        // the cutaway sphere), or is withheld without being hidden (so moving
        // into the cutaway sphere updates `hidden_or_sliced_count`).
        if self.renders(index)
            || self.sliced[index]
            || (self.withheld[index] && !self.hidden[index])
        {
            self.epoch += 1;
        }
        if !self.renders(index) {
            return;
        }
        self.gpu_states[index].center_and_size =
            [position.x, position.y, position.z, self.point_size];
        self.mark_moved_this_frame(index);
        self.mark_gpu_dirty(index);
    }

    /// Reapplies the cutaway slice for the current camera position: inspects
    /// only the previously sliced set plus chunks whose AABBs overlap the
    /// slice sphere, queueing O(1) GPU patches for points that flipped.
    pub fn apply_slice(&mut self, camera: Vec3, radius: f32) {
        if radius <= 0.0 {
            if self.sliced_indices.is_empty() {
                return;
            }
            let prev = std::mem::take(&mut self.sliced_indices);
            for slot in prev {
                let index = slot as usize;
                if !self.sliced[index] {
                    continue;
                }
                let was_rendered = self.renders(index);
                self.sliced[index] = false;
                let hs_changed = !self.hidden[index];
                if hs_changed {
                    self.hidden_or_sliced_count = self.hidden_or_sliced_count.saturating_sub(1);
                }
                if self.renders(index) != was_rendered {
                    self.point_rendering_changed(index);
                } else if hs_changed {
                    self.epoch += 1;
                }
            }
            return;
        }

        let radius_squared = radius * radius;
        // 1. Re-check currently sliced points and un-slice any now outside.
        let mut kept = Vec::with_capacity(self.sliced_indices.len());
        let prev = std::mem::take(&mut self.sliced_indices);
        for slot in prev {
            let index = slot as usize;
            if self.positions[index].distance_squared(camera) < radius_squared {
                kept.push(slot);
            } else if self.sliced[index] {
                let was_rendered = self.renders(index);
                self.sliced[index] = false;
                let hs_changed = !self.hidden[index];
                if hs_changed {
                    self.hidden_or_sliced_count = self.hidden_or_sliced_count.saturating_sub(1);
                }
                if self.renders(index) != was_rendered {
                    self.point_rendering_changed(index);
                } else if hs_changed {
                    self.epoch += 1;
                }
            }
        }
        self.sliced_indices = kept;

        // 2. Visit only chunks whose AABB intersects the slice sphere.
        for chunk_index in 0..self.chunks.len() {
            let min = self.chunks[chunk_index].min;
            let max = self.chunks[chunk_index].max;
            if aabb_distance_squared(camera, min, max) >= radius_squared {
                continue;
            }
            let count = self.chunks[chunk_index].point_indices.len();
            for i in 0..count {
                let slot = self.chunks[chunk_index].point_indices[i];
                let index = slot as usize;
                if self.sliced[index] {
                    continue;
                }
                if self.positions[index].distance_squared(camera) < radius_squared {
                    let hs_changed = !self.hidden[index];
                    let was_rendered = self.renders(index);
                    self.sliced[index] = true;
                    self.sliced_indices.push(slot);
                    if hs_changed {
                        self.hidden_or_sliced_count += 1;
                    }
                    if self.renders(index) != was_rendered {
                        self.point_rendering_changed(index);
                    } else if hs_changed {
                        self.epoch += 1;
                    }
                }
            }
        }
    }

    /// Monotonic counter bumped on any visibility or chunk-set change; lets
    /// callers detect rebuilds/edits that require reapplying derived state.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Despawns all chunk entities and releases their meshes, then prepares a
    /// fresh static chunk set and GPU point buffer for `points`.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        buffers: &Assets<ShaderStorageBuffer>,
        materials: &mut Assets<PointCloudMaterial>,
        bridge: &mut PointCloudRenderBridge,
        points: Vec<PointCloudPoint>,
        point_size: f32,
    ) {
        self.rebuild_from_layout(
            commands,
            meshes,
            buffers,
            materials,
            bridge,
            PointCloudLayout::new(points, point_size),
        );
    }

    /// Like [`Self::rebuild`] but from a layout partitioned ahead of time.
    /// Chunk entities are spawned with empty meshes and conservative `Aabb`s
    /// and queued for one-time initial baking, while all per-point state is
    /// uploaded to the persistent GPU storage buffer via `bridge`.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_from_layout(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        buffers: &Assets<ShaderStorageBuffer>,
        materials: &mut Assets<PointCloudMaterial>,
        bridge: &mut PointCloudRenderBridge,
        layout: PointCloudLayout,
    ) {
        for chunk in &self.chunks {
            commands.entity(chunk.entity).despawn();
            meshes.remove(&chunk.mesh);
        }
        self.chunks.clear();
        self.chunk_dirty.clear();
        self.dirty_queue.clear();
        self.chunk_aabb_dirty.clear();
        self.aabb_dirty_chunks.clear();
        self.sliced_indices.clear();
        self.dirty_bits.clear();
        self.dirty_slots.clear();
        self.moved_bits.clear();
        self.moved_this_frame.clear();
        self.settle_prev_slots.clear();
        self.hidden_or_sliced_count = 0;
        self.generation = self.generation.wrapping_add(1).max(1);
        self.epoch += 1;

        let material = bridge.ensure_material(buffers, materials);

        let point_count = layout.positions.len();
        self.total_visible_points = point_count;
        self.positions = layout.positions;
        self.colors = layout.colors;
        self.hidden = vec![false; point_count];
        self.sliced = vec![false; point_count];
        self.withheld = vec![false; point_count];
        self.id_to_index = layout.id_to_index;
        self.chunk_of_point = layout.chunk_of_point;
        self.cell_size = layout.cell_size;
        self.point_size = layout.point_size;

        self.gpu_states.clear();
        self.gpu_states.reserve(point_count);
        for i in 0..point_count {
            let p = self.positions[i];
            let cs = [p.x, p.y, p.z, self.point_size];
            self.gpu_states.push(GpuPointState {
                center_and_size: cs,
                prev_center_and_size: cs,
                color: self.colors[i],
            });
        }
        bridge.queue_rebuild(self.generation, self.gpu_states.clone(), materials);

        self.chunks.reserve(layout.chunks.len());
        for (chunk_index, chunk) in layout.chunks.into_iter().enumerate() {
            let mesh = meshes.add(empty_chunk_mesh());
            let render_aabb = chunk_render_aabb(chunk.min, chunk.max, self.point_size);
            let entity = commands
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    Transform::IDENTITY,
                    render_aabb,
                    NoAutoAabb,
                    PointCloudChunkEntity,
                    Name::new(format!("point cloud chunk {chunk_index}")),
                ))
                .id();
            self.chunks.push(PointChunk {
                entity,
                mesh,
                visible_points: chunk.point_indices.len(),
                point_indices: chunk.point_indices,
                min: chunk.min,
                max: chunk.max,
            });
            self.chunk_dirty.push(true);
            self.dirty_queue.push(chunk_index as u32);
            self.chunk_aabb_dirty.push(false);
        }
    }

    /// Reorders the pending initial bake queue so chunks nearest `camera` bake
    /// first (the queue pops from the back).
    fn prioritize_bakes_around(&mut self, camera: Vec3) {
        if self.dirty_queue.len() < 2 {
            return;
        }
        let chunks = &self.chunks;
        self.dirty_queue.sort_by(|left, right| {
            let left_distance = chunk_chebyshev_distance(camera, &chunks[*left as usize]);
            let right_distance = chunk_chebyshev_distance(camera, &chunks[*right as usize]);
            right_distance.total_cmp(&left_distance)
        });
    }

    /// Flushes dirty `GpuPointState` slots into contiguous ranges on `bridge`
    /// and updates `prev_center_and_size` for motion-vector tracking.
    fn flush_gpu_state_patches(&mut self, bridge: Option<&mut PointCloudRenderBridge>) {
        // 1. Any slot moved on the previous frame that did not move again this
        //    frame needs one settle patch so the GPU sees `prev == current`.
        if !self.settle_prev_slots.is_empty() {
            let settle = std::mem::take(&mut self.settle_prev_slots);
            for slot in settle {
                let idx = slot as usize;
                if idx < self.gpu_states.len()
                    && self.renders(idx)
                    && !self.is_moved_this_frame(idx)
                {
                    self.mark_gpu_dirty(idx);
                }
            }
        }

        // 2. Snapshot coalesced contiguous dirty spans into `bridge`.
        if !self.dirty_slots.is_empty() {
            let mut slots = std::mem::take(&mut self.dirty_slots);
            for &slot in &slots {
                let idx = slot as usize;
                let word = idx / 64;
                if word < self.dirty_bits.len() {
                    self.dirty_bits[word] &= !(1u64 << (idx % 64));
                }
            }
            if let Some(bridge) = bridge {
                slots.sort_unstable();
                let mut i = 0;
                while i < slots.len() {
                    let start = slots[i];
                    let mut end = start;
                    while i + 1 < slots.len() && slots[i + 1] == end + 1 {
                        i += 1;
                        end = slots[i];
                    }
                    let slice = &self.gpu_states[start as usize..=end as usize];
                    bridge.queue_patch(self.generation, start, slice.to_vec());
                    i += 1;
                }
            }
        }

        // 3. Advance `prev_center_and_size` for points moved this frame AFTER
        //    snapshotting their `(current, prev)` patch, and schedule them for
        //    a single settle write on the next frame if they become static.
        if !self.moved_this_frame.is_empty() {
            let moved = std::mem::take(&mut self.moved_this_frame);
            for slot in moved {
                let idx = slot as usize;
                let word = idx / 64;
                if word < self.moved_bits.len() {
                    self.moved_bits[word] &= !(1u64 << (idx % 64));
                }
                if idx < self.gpu_states.len() {
                    self.gpu_states[idx].prev_center_and_size =
                        self.gpu_states[idx].center_and_size;
                    self.settle_prev_slots.push(slot);
                }
            }
        }
    }
}

/// Conservative render `Aabb` for a point-cloud chunk covering shader-side
/// distance expansion (`MAX_POINT_EXPANSION_SCALE`).
#[inline]
fn chunk_render_aabb(min: Vec3, max: Vec3, point_size: f32) -> Aabb {
    // `min`/`max` already include `0.5 * point_size`; pad the remaining
    // `(MAX_POINT_EXPANSION_SCALE - 1.0) * 0.5 * point_size` so expanded
    // distant cubes are never frustum-culled prematurely.
    let pad = Vec3::splat(point_size.max(0.0) * 0.5 * (MAX_POINT_EXPANSION_SCALE - 1.0));
    Aabb::from_min_max(min - pad, max + pad)
}

#[inline]
fn aabb_distance_squared(point: Vec3, min: Vec3, max: Vec3) -> f32 {
    let clamped = point.clamp(min, max);
    point.distance_squared(clamped)
}

/// Placeholder mesh for a chunk whose static geometry has not been baked yet;
/// the entity exists so view-bounds visibility can already be assigned to it.
fn empty_chunk_mesh() -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<[f32; 3]>::new())
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, Vec::<[f32; 3]>::new())
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, Vec::<[f32; 2]>::new())
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, Vec::<[f32; 2]>::new())
    .with_inserted_indices(Indices::U32(Vec::new()))
}

/// Flushes dirty GPU point-state patches (visibility, slice, withhold, color,
/// position), syncs grown chunk `Aabb`s, and finishes one-time initial layout
/// chunk bakes nearest the camera first.
pub fn apply_point_cloud_edits(
    mut cloud: ResMut<PointCloud>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut bridge: Option<ResMut<PointCloudRenderBridge>>,
    camera_query: Query<&Transform, With<FlyCamera>>,
    mut chunk_aabbs: Query<&mut Aabb, With<PointCloudChunkEntity>>,
) {
    if cloud.dirty_queue.is_empty()
        && cloud.dirty_slots.is_empty()
        && cloud.settle_prev_slots.is_empty()
        && cloud.moved_this_frame.is_empty()
        && cloud.aabb_dirty_chunks.is_empty()
    {
        return;
    }

    // 1. Synchronously update any chunk `Aabb` grown by `set_point_position`.
    if !cloud.aabb_dirty_chunks.is_empty() {
        let dirty_chunks = std::mem::take(&mut cloud.aabb_dirty_chunks);
        let mut retry = Vec::new();
        for chunk_index in dirty_chunks {
            let idx = chunk_index as usize;
            if idx >= cloud.chunks.len() {
                continue;
            }
            let (entity, min, max) = (
                cloud.chunks[idx].entity,
                cloud.chunks[idx].min,
                cloud.chunks[idx].max,
            );
            if let Ok(mut aabb) = chunk_aabbs.get_mut(entity) {
                cloud.chunk_aabb_dirty[idx] = false;
                let next = chunk_render_aabb(min, max, cloud.point_size);
                if *aabb != next {
                    *aabb = next;
                }
            } else {
                // Chunk entity spawned this frame is not queryable until Commands apply.
                retry.push(chunk_index);
            }
        }
        cloud.aabb_dirty_chunks = retry;
    }

    // 2. Flush O(dirty) GPU state patches (zero mesh rebuilds).
    cloud.flush_gpu_state_patches(bridge.as_deref_mut());

    // 3. Initial one-time chunk geometry bakes after layout rebuild.
    if cloud.dirty_queue.is_empty() {
        return;
    }
    if let Ok(camera) = camera_query.single() {
        cloud.prioritize_bakes_around(camera.translation);
    }
    let mut baked_points = 0;
    let mut baked_chunks = 0;
    while baked_chunks < POINT_CHUNK_REBUILDS_PER_FRAME && baked_points < POINT_BAKES_PER_FRAME {
        let Some(chunk_index) = cloud.dirty_queue.pop() else {
            break;
        };
        let chunk_index = chunk_index as usize;
        if !cloud.chunk_dirty[chunk_index] {
            continue;
        }
        cloud.chunk_dirty[chunk_index] = false;
        baked_chunks += 1;
        let chunk = &cloud.chunks[chunk_index];
        baked_points += chunk.point_indices.len();
        let mesh = build_chunk_mesh(&cloud.positions, &chunk.point_indices, cloud.point_size);
        if let Err(error) = meshes.insert(&chunk.mesh, mesh) {
            warn!("failed to replace point-cloud chunk mesh: {error}");
        }
    }
}

/// Palette color a point gets from its image id; matches the old per-entity
/// marker materials (converted to linear space for GPU point state).
#[allow(clippy::disallowed_methods)]
pub fn point_color(image_id: usize) -> [f32; 4] {
    const PALETTE: [Color; 5] = [
        Color::srgb(0.22, 0.68, 1.0),
        Color::srgb(0.18, 0.88, 0.54),
        Color::srgb(1.0, 0.33, 0.42),
        Color::srgb(0.78, 0.48, 1.0),
        Color::srgb(1.0, 0.62, 0.18),
    ];
    const SELECTED: Color = Color::srgb(1.0, 0.86, 0.24);
    let color = if image_id == 0 {
        SELECTED
    } else {
        PALETTE[image_id % PALETTE.len()]
    };
    color.to_linear().to_f32_array()
}

/// Cell edge length that spreads `len` points over cells of roughly
/// `target_points` each.
fn chunk_cell_size(positions: &[Vec3], target_points: usize) -> f32 {
    if positions.len() <= target_points {
        return f32::MAX.sqrt();
    }
    let mut min = positions[0];
    let mut max = positions[0];
    for position in positions.iter().skip(1) {
        min = min.min(*position);
        max = max.max(*position);
    }
    let extent = max - min;
    let max_extent = extent.x.max(extent.y).max(extent.z).max(1.0);
    let cells_per_axis = (positions.len() as f32 / target_points as f32)
        .cbrt()
        .ceil()
        .max(1.0);
    (max_extent / cells_per_axis).max(1.0)
}

/// Bakes ALL points of one spatial chunk once into a static cube mesh whose
/// `UV_0`/`UV_1` carry the unit cube corner offset `(-0.5..+0.5)` and point
/// slot index into `array<GpuPointState>`.
fn build_chunk_mesh(positions: &[Vec3], point_indices: &[u32], point_size: f32) -> Mesh {
    // Bevy's cuboid layout: 4 corners per face, CCW from outside.
    const FACES: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
                [0.5, -0.5, 0.5],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, -0.5, -0.5],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
            ],
        ),
    ];

    let count = point_indices.len();
    let mut mesh_positions = Vec::with_capacity(count * 24);
    let mut mesh_normals = Vec::with_capacity(count * 24);
    let mut mesh_uv0 = Vec::with_capacity(count * 24);
    let mut mesh_uv1 = Vec::with_capacity(count * 24);
    let mut mesh_indices = Vec::with_capacity(count * 36);

    for &point in point_indices {
        let point_idx = point as usize;
        let center = positions[point_idx];
        debug_assert!(
            point < (1 << 24),
            "point slot {point} exceeds exact f32 integer range"
        );
        let slot_encoded = point as f32;
        for (normal, corners) in &FACES {
            let base = mesh_positions.len() as u32;
            for corner in corners {
                mesh_positions.push([
                    center.x + corner[0] * point_size,
                    center.y + corner[1] * point_size,
                    center.z + corner[2] * point_size,
                ]);
                mesh_normals.push(*normal);
                // Pack unit corner offset and point slot index into UV_0/UV_1
                // so forward and prepass shaders read dynamic position, size,
                // visibility, and color from `array<GpuPointState>`.
                mesh_uv0.push([corner[0], corner[1]]);
                mesh_uv1.push([corner[2], slot_encoded]);
            }
            mesh_indices.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 3, base]);
        }
    }

    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, mesh_positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, mesh_normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, mesh_uv0)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, mesh_uv1)
    .with_inserted_indices(Indices::U32(mesh_indices))
}

/// Adaptive fixed boundary around the camera. `radius` is the half-extent of
/// the axis-aligned cube of world the renderer currently shows;
/// `f32::INFINITY` while everything fits inside the point budget or is drawn
/// elsewhere.
#[derive(Resource)]
pub struct ViewBounds {
    pub radius: f32,
    faces_active: [bool; WALL_FACE_COUNT],
    last_camera_position: Option<Vec3>,
    seen_epoch: Option<u64>,
    pub visible_points: usize,
    pub culled_points: usize,
    /// Set while something else draws every item (see `image_morph`), to the
    /// distance up to which loading a full-size one still shows more. The
    /// cloud and the walls are hidden meanwhile.
    pub drawn_elsewhere: Option<f32>,
}

impl Default for ViewBounds {
    fn default() -> Self {
        Self {
            radius: f32::INFINITY,
            faces_active: [false; WALL_FACE_COUNT],
            last_camera_position: None,
            seen_epoch: None,
            visible_points: 0,
            culled_points: 0,
            drawn_elsewhere: None,
        }
    }
}

impl ViewBounds {
    /// Whether an item of `scale` at `position` is not worth loading: it lies
    /// outside the boundary cube around `camera`, or too far away to show more
    /// than it does already.
    pub fn is_beyond(&self, camera: Vec3, position: Vec3, scale: f32) -> bool {
        if let Some(reach) = self.drawn_elsewhere {
            return position.distance_squared(camera) > (reach * scale).powi(2);
        }
        if !self.radius.is_finite() {
            return false;
        }
        let delta = (position - camera).abs();
        delta.x.max(delta.y).max(delta.z) > self.radius
    }
}

/// Boundary wall root: one per cube face. `axis`/`sign` name the face
/// (e.g. axis 0, sign +1 is the +X wall).
#[derive(Component)]
pub struct BoundaryWall {
    axis: usize,
    sign: f32,
}

#[derive(Component)]
pub enum BoundaryWallPart {
    Backdrop,
    /// Text plane; carries its unscaled world size so it can be resized to
    /// the current boundary radius while keeping the texture aspect ratio.
    Text {
        base_size: Vec2,
    },
}

/// Spawns the six hidden boundary walls (opaque backdrop plus a large
/// "More points beyond this point" text plane each).
pub fn spawn_boundary_walls(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
    font: Option<&LabelFont>,
) {
    let quad = meshes.add(Rectangle::new(1.0, 1.0));
    #[allow(clippy::disallowed_methods)]
    let backdrop_color = Color::srgb(0.032, 0.036, 0.045);
    let backdrop_material = materials.add(StandardMaterial {
        base_color: backdrop_color,
        unlit: true,
        ..default()
    });
    let text = font.map(|font| {
        let rendered = render_label_text(
            font,
            &[LabelTextLine {
                text: WALL_TEXT,
                font_size: WALL_TEXT_FONT_SIZE,
                color: [214, 222, 234, 235],
            }],
            1.0,
            f32::MAX,
        );
        let texture = images.add(rendered.image);
        let material = materials.add(StandardMaterial {
            base_color_texture: Some(texture),
            // Texture is premultiplied (see `render_label_text`/`blend_label_pixel`).
            alpha_mode: AlphaMode::Premultiplied,
            unlit: true,
            ..default()
        });
        (material, rendered.world_size)
    });

    // Rotations that point each face's quad normal back at the camera.
    let faces: [(usize, f32, Quat); WALL_FACE_COUNT] = [
        (0, 1.0, Quat::from_rotation_y(-FRAC_PI_2)),
        (0, -1.0, Quat::from_rotation_y(FRAC_PI_2)),
        (1, 1.0, Quat::from_rotation_x(FRAC_PI_2)),
        (1, -1.0, Quat::from_rotation_x(-FRAC_PI_2)),
        (2, 1.0, Quat::from_rotation_y(PI)),
        (2, -1.0, Quat::IDENTITY),
    ];
    for (axis, sign, rotation) in faces {
        commands
            .spawn((
                Transform::from_rotation(rotation),
                Visibility::Hidden,
                BoundaryWall { axis, sign },
                Name::new(format!(
                    "view boundary wall {}{}",
                    if sign > 0.0 { '+' } else { '-' },
                    ['x', 'y', 'z'][axis]
                )),
            ))
            .with_children(|wall| {
                wall.spawn((
                    Mesh3d(quad.clone()),
                    MeshMaterial3d(backdrop_material.clone()),
                    Transform::IDENTITY,
                    BoundaryWallPart::Backdrop,
                ));
                if let Some((material, base_size)) = &text {
                    wall.spawn((
                        Mesh3d(quad.clone()),
                        MeshMaterial3d(material.clone()),
                        Transform::IDENTITY,
                        BoundaryWallPart::Text {
                            base_size: *base_size,
                        },
                    ));
                }
            });
    }
}

type WallQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static BoundaryWall,
        &'static mut Transform,
        &'static mut Visibility,
    ),
    (Without<PointCloudChunkEntity>, Without<FlyCamera>),
>;
type WallPartQuery<'w, 's> = Query<
    'w,
    's,
    (&'static BoundaryWallPart, &'static mut Transform),
    (
        Without<BoundaryWall>,
        Without<PointCloudChunkEntity>,
        Without<FlyCamera>,
    ),
>;

/// Keeps the view boundary centered on the camera: budgets which chunks are
/// visible, hides everything beyond the resulting radius and dresses the six
/// boundary walls.
pub fn update_view_bounds(
    mut bounds: ResMut<ViewBounds>,
    cloud: Res<PointCloud>,
    camera_query: Query<&Transform, With<FlyCamera>>,
    mut chunk_visibility: Query<
        &mut Visibility,
        (With<PointCloudChunkEntity>, Without<BoundaryWall>),
    >,
    mut walls: WallQuery,
    mut wall_parts: WallPartQuery,
) {
    let Ok(camera_transform) = camera_query.single() else {
        return;
    };
    let camera = camera_transform.translation;

    if bounds.drawn_elsewhere.is_some() {
        bounds.radius = f32::INFINITY;
        bounds.faces_active = [false; WALL_FACE_COUNT];
        bounds.visible_points = 0;
        bounds.culled_points = 0;
        // Everything here is stale by the time the cloud is back.
        bounds.last_camera_position = None;
        bounds.seen_epoch = None;
        for mut visibility in &mut chunk_visibility {
            visibility.set_if_neq(Visibility::Hidden);
        }
        for (_, _, mut visibility) in &mut walls {
            visibility.set_if_neq(Visibility::Hidden);
        }
        return;
    }

    let moved_enough = bounds.last_camera_position.is_none_or(|previous| {
        camera.distance_squared(previous)
            > (cloud.chunk_cell_size() * VIEW_BOUNDS_RECOMPUTE_MOVE_FACTOR).powi(2)
    });
    let recompute = moved_enough || bounds.seen_epoch != Some(cloud.epoch);

    if recompute {
        bounds.last_camera_position = Some(camera);

        let mut all_chunks_present = true;
        let mut faces_active = [false; WALL_FACE_COUNT];
        let (radius, visible_points) = if cloud.total_visible_points <= VISIBLE_POINT_BUDGET {
            // Fast no-sort path: every chunk fits inside `VISIBLE_POINT_BUDGET`.
            for chunk in &cloud.chunks {
                if let Ok(mut visibility) = chunk_visibility.get_mut(chunk.entity) {
                    visibility.set_if_neq(Visibility::Inherited);
                } else {
                    all_chunks_present = false;
                }
            }
            (f32::INFINITY, cloud.total_visible_points)
        } else {
            let mut ordered: Vec<(f32, usize)> = cloud
                .chunks
                .iter()
                .enumerate()
                .map(|(index, chunk)| (chunk_chebyshev_distance(camera, chunk), index))
                .collect();
            ordered.sort_by(|left, right| left.0.total_cmp(&right.0));

            let min_radius = cloud.chunk_cell_size() * VIEW_BOUNDS_MIN_CELL_RADIUS;
            let mut visible_points = 0;
            let mut radius = f32::INFINITY;
            for &(distance, index) in &ordered {
                let chunk = &cloud.chunks[index];
                if distance > min_radius
                    && visible_points + chunk.visible_points > VISIBLE_POINT_BUDGET
                {
                    radius = distance.max(min_radius);
                    break;
                }
                visible_points += chunk.visible_points;
            }

            for &(distance, index) in &ordered {
                let chunk = &cloud.chunks[index];
                let included = distance <= radius;
                if let Ok(mut visibility) = chunk_visibility.get_mut(chunk.entity) {
                    visibility.set_if_neq(if included {
                        Visibility::Inherited
                    } else {
                        Visibility::Hidden
                    });
                } else {
                    all_chunks_present = false;
                }
                if !radius.is_finite() || chunk.visible_points == 0 {
                    continue;
                }
                // A wall face lights up when any populated chunk has geometry
                // beyond that face's plane (excluded chunks and included chunks
                // that spill past the wall alike — the opaque wall occludes the
                // spill either way).
                for axis in 0..3 {
                    if chunk.max[axis] > camera[axis] + radius {
                        faces_active[axis * 2] = true;
                    }
                    if chunk.min[axis] < camera[axis] - radius {
                        faces_active[axis * 2 + 1] = true;
                    }
                }
            }
            (radius, visible_points)
        };

        bounds.radius = radius;
        bounds.visible_points = visible_points;
        debug_assert_eq!(
            cloud.hidden_or_sliced_count,
            cloud
                .hidden
                .iter()
                .zip(cloud.sliced.iter())
                .filter(|(hidden, sliced)| **hidden || **sliced)
                .count(),
            "incremental hidden_or_sliced_count diverged from full scan"
        );
        bounds.culled_points = cloud
            .point_count()
            .saturating_sub(cloud.hidden_or_sliced_count)
            .saturating_sub(visible_points);
        bounds.faces_active = faces_active;
        if all_chunks_present {
            bounds.seen_epoch = Some(cloud.epoch);
        }

        // Resize wall backdrop/text quads to the new radius.
        if radius.is_finite() {
            let face_extent = radius * 2.0;
            for (part, mut transform) in &mut wall_parts {
                match part {
                    BoundaryWallPart::Backdrop => {
                        let scale = Vec3::new(face_extent, face_extent, 1.0);
                        if transform.scale != scale {
                            transform.scale = scale;
                        }
                        if transform.translation != Vec3::ZERO {
                            transform.translation = Vec3::ZERO;
                        }
                    }
                    BoundaryWallPart::Text { base_size } => {
                        let width = face_extent * WALL_TEXT_WIDTH_FRACTION;
                        let scale = width / base_size.x.max(f32::EPSILON);
                        let target_scale = Vec3::new(base_size.x * scale, base_size.y * scale, 1.0);
                        if transform.scale != target_scale {
                            transform.scale = target_scale;
                        }
                        // Nudged off the backdrop toward the camera so the
                        // text never z-fights its own wall.
                        let target_translation = Vec3::new(0.0, 0.0, radius * 0.01);
                        if transform.translation != target_translation {
                            transform.translation = target_translation;
                        }
                    }
                }
            }
        }
    }

    // Walls track the camera every frame so the boundary feels fixed to the
    // player rather than to the world.
    let radius = bounds.radius;
    for (wall, mut transform, mut visibility) in &mut walls {
        let face_index = wall.axis * 2 + usize::from(wall.sign < 0.0);
        let active = radius.is_finite() && bounds.faces_active[face_index];
        visibility.set_if_neq(if active {
            Visibility::Visible
        } else {
            Visibility::Hidden
        });
        if active {
            let mut translation = camera;
            translation[wall.axis] += wall.sign * radius;
            if transform.translation != translation {
                transform.translation = translation;
            }
        }
    }
}

/// Chebyshev (max-axis) distance from `camera` to the chunk's AABB; the
/// natural metric for testing against the axis-aligned boundary cube.
fn chunk_chebyshev_distance(camera: Vec3, chunk: &PointChunk) -> f32 {
    let mut distance = 0.0_f32;
    for axis in 0..3 {
        let below = chunk.min[axis] - camera[axis];
        let above = camera[axis] - chunk.max[axis];
        distance = distance.max(below).max(above);
    }
    distance.max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_points(count: usize, spacing: f32) -> Vec<PointCloudPoint> {
        (0..count)
            .map(|index| PointCloudPoint {
                image_id: index,
                position: Vec3::new(index as f32 * spacing, 0.0, 0.0),
                color: point_color(index),
            })
            .collect()
    }

    fn build_cloud(points: Vec<PointCloudPoint>) -> (World, PointCloud) {
        let mut world = World::new();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<ShaderStorageBuffer>>();
        world.init_resource::<Assets<PointCloudMaterial>>();
        world.init_resource::<PointCloudRenderBridge>();
        let mut cloud = PointCloud::default();
        world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
            world.resource_scope(|world, buffers: Mut<Assets<ShaderStorageBuffer>>| {
                world.resource_scope(|world, mut materials: Mut<Assets<PointCloudMaterial>>| {
                    world.resource_scope(|world, mut bridge: Mut<PointCloudRenderBridge>| {
                        let mut queue = bevy::ecs::world::CommandQueue::default();
                        let mut commands = Commands::new(&mut queue, world);
                        cloud.rebuild(
                            &mut commands,
                            &mut meshes,
                            &buffers,
                            &mut materials,
                            &mut bridge,
                            points,
                            0.2,
                        );
                        queue.apply(world);
                        // Drain the initial bake queue so tests observe only the
                        // edits they make themselves.
                        bake_all_pending(&mut cloud, &mut meshes);
                    });
                });
            });
        });
        (world, cloud)
    }

    fn bake_all_pending(cloud: &mut PointCloud, meshes: &mut Assets<Mesh>) {
        while let Some(chunk_index) = cloud.dirty_queue.pop() {
            let chunk_index = chunk_index as usize;
            cloud.chunk_dirty[chunk_index] = false;
            let chunk = &cloud.chunks[chunk_index];
            let mesh = build_chunk_mesh(&cloud.positions, &chunk.point_indices, cloud.point_size);
            if let Err(error) = meshes.insert(&chunk.mesh, mesh) {
                warn!("failed to replace point-cloud chunk mesh: {error}");
            }
        }
    }

    #[test]
    fn rebuild_defers_chunk_baking_to_the_edit_queue() {
        let mut world = World::new();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<ShaderStorageBuffer>>();
        world.init_resource::<Assets<PointCloudMaterial>>();
        world.init_resource::<PointCloudRenderBridge>();
        let mut cloud = PointCloud::default();
        world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
            world.resource_scope(|world, buffers: Mut<Assets<ShaderStorageBuffer>>| {
                world.resource_scope(|world, mut materials: Mut<Assets<PointCloudMaterial>>| {
                    world.resource_scope(|world, mut bridge: Mut<PointCloudRenderBridge>| {
                        let mut queue = bevy::ecs::world::CommandQueue::default();
                        let mut commands = Commands::new(&mut queue, world);
                        cloud.rebuild(
                            &mut commands,
                            &mut meshes,
                            &buffers,
                            &mut materials,
                            &mut bridge,
                            test_points(4000, 1.0),
                            0.2,
                        );
                        queue.apply(world);
                        // Every chunk starts empty and queued; nothing was baked on
                        // the rebuild path itself.
                        assert_eq!(cloud.dirty_queue.len(), cloud.chunks.len());
                        assert!(cloud.chunk_dirty.iter().all(|dirty| *dirty));
                        for chunk in &cloud.chunks {
                            assert_eq!(meshes.get(&chunk.mesh).unwrap().count_vertices(), 0);
                        }
                        bake_all_pending(&mut cloud, &mut meshes);
                        let baked_vertices: usize = cloud
                            .chunks
                            .iter()
                            .map(|chunk| meshes.get(&chunk.mesh).unwrap().count_vertices())
                            .sum();
                        assert_eq!(baked_vertices, 4000 * 24);
                    });
                });
            });
        });
    }

    #[test]
    fn pending_bakes_are_ordered_nearest_camera_first() {
        let (_, mut cloud) = build_cloud(test_points(4000, 1.0));
        assert!(cloud.chunks.len() >= 2, "expected multiple chunks");
        for chunk_index in 0..cloud.chunks.len() {
            cloud.chunk_dirty[chunk_index] = true;
            cloud.dirty_queue.push(chunk_index as u32);
        }
        let nearest = cloud.chunks.len() - 1;
        let camera = cloud.chunks[nearest].min;
        cloud.prioritize_bakes_around(camera);
        let distances = cloud
            .dirty_queue
            .iter()
            .map(|index| chunk_chebyshev_distance(camera, &cloud.chunks[*index as usize]))
            .collect::<Vec<_>>();
        // The queue pops from the back, so distances must decrease toward it.
        assert!(distances.windows(2).all(|pair| pair[0] >= pair[1]));
        assert_eq!(*distances.last().unwrap(), 0.0);
    }

    #[test]
    fn rebuild_partitions_all_points_into_chunks() {
        let (_, cloud) = build_cloud(test_points(4000, 1.0));
        assert!(cloud.chunks.len() > 1, "expected multiple chunks");
        let chunk_points: usize = cloud
            .chunks
            .iter()
            .map(|chunk| chunk.point_indices.len())
            .sum();
        assert_eq!(chunk_points, 4000);
        assert_eq!(cloud.point_count(), 4000);
    }

    #[test]
    fn recoloring_patches_only_rendered_points_without_rebaking_meshes() {
        let (mut world, mut cloud) = build_cloud(test_points(4000, 1.0));
        let color = [0.1, 0.2, 0.3, 1.0];
        let index = cloud.id_to_index[&17] as usize;
        let chunk = cloud.chunk_of_point[index] as usize;
        let epoch = cloud.epoch();
        cloud.update_colors(&[(17, color), (17, color)]);
        // Zero chunk mesh rebakes; only the GPU slot is dirtied.
        assert!(cloud.dirty_queue.is_empty());
        assert_eq!(cloud.dirty_slots, vec![index as u32]);
        assert_eq!(cloud.epoch(), epoch);
        assert_eq!(cloud.gpu_states[index].color, color);
        let visible = cloud.chunks[chunk].visible_points;
        {
            let mut bridge = world.resource_mut::<PointCloudRenderBridge>();
            cloud.flush_gpu_state_patches(Some(&mut bridge));
            assert_eq!(bridge.pending_patched_slots(), 1);
        }
        assert_eq!(cloud.chunks[chunk].visible_points, visible);

        cloud.set_point_visible(17, false);
        cloud.flush_gpu_state_patches(None);
        cloud.update_colors(&[(17, point_color(17))]);
        assert!(cloud.dirty_slots.is_empty());
        assert!(cloud.dirty_queue.is_empty());
        assert_eq!(cloud.colors[index], point_color(17));
        // Revealing later copies the updated color into the GPU state.
        cloud.set_point_visible(17, true);
        assert_eq!(cloud.gpu_states[index].color, point_color(17));
        assert_eq!(cloud.dirty_slots, vec![index as u32]);
    }

    #[test]
    fn hiding_a_point_patches_only_its_gpu_slot_without_chunk_rebake() {
        let (_, mut cloud) = build_cloud(test_points(4000, 1.0));
        let before_epoch = cloud.epoch;
        let index = cloud.id_to_index[&17] as usize;
        let chunk = cloud.chunk_of_point[index] as usize;

        cloud.set_point_visible(17, false);

        assert!(cloud.dirty_queue.is_empty());
        assert_eq!(cloud.dirty_slots, vec![index as u32]);
        assert_eq!(cloud.gpu_states[index].center_and_size[3], 0.0);
        assert_eq!(
            cloud.chunks[chunk].visible_points,
            cloud.chunks[chunk].point_indices.len() - 1
        );
        assert!(cloud.epoch > before_epoch);

        // Hiding the same point again is a no-op.
        cloud.set_point_visible(17, false);
        assert_eq!(cloud.dirty_slots.len(), 1);

        cloud.set_point_visible(17, true);
        assert_eq!(cloud.gpu_states[index].center_and_size[3], cloud.point_size);
        assert_eq!(
            cloud.chunks[chunk].visible_points,
            cloud.chunks[chunk].point_indices.len()
        );
    }

    #[test]
    fn moving_a_visible_point_patches_gpu_state_and_grows_chunk_aabb() {
        let (mut world, mut cloud) = build_cloud(test_points(100, 1.0));
        let epoch = cloud.epoch;
        let index = cloud.id_to_index[&4] as usize;
        let chunk_idx = cloud.chunk_of_point[index] as usize;
        let chunk_entity = cloud.chunks[chunk_idx].entity;

        cloud.set_point_position(4, Vec3::new(0.0, 250.0, 0.0));

        assert!(cloud.dirty_queue.is_empty());
        assert_eq!(cloud.dirty_slots, vec![index as u32]);
        assert!(cloud.epoch > epoch);
        assert_eq!(cloud.positions[index], Vec3::new(0.0, 250.0, 0.0));
        assert!(cloud.chunks[chunk_idx].max.y >= 250.0);
        assert!(cloud.chunk_aabb_dirty[chunk_idx]);

        // Applying edits updates the chunk entity's ECS `Aabb` synchronously.
        world.insert_resource(cloud);
        let mut schedule = Schedule::default();
        schedule.add_systems(apply_point_cloud_edits);
        schedule.run(&mut world);
        let aabb = world
            .entity(chunk_entity)
            .get::<Aabb>()
            .expect("chunk Aabb");
        assert!(aabb.max().y >= 250.0);
    }

    #[test]
    fn moving_a_hidden_point_skips_gpu_patch_until_revealed() {
        let (_, mut cloud) = build_cloud(test_points(100, 1.0));
        cloud.set_point_visible(7, false);
        cloud.flush_gpu_state_patches(None);
        let epoch = cloud.epoch;

        cloud.set_point_position(7, Vec3::new(0.0, 0.0, 99.0));

        assert!(cloud.dirty_slots.is_empty());
        assert!(cloud.dirty_queue.is_empty());
        assert_eq!(cloud.epoch, epoch);
        let index = cloud.id_to_index[&7] as usize;
        assert_eq!(cloud.positions[index], Vec3::new(0.0, 0.0, 99.0));

        // Revealing later snaps BOTH `center` and `prev` to the new position so
        // no bogus jump motion vector is emitted.
        cloud.set_point_visible(7, true);
        assert_eq!(
            cloud.gpu_states[index].center_and_size,
            [0.0, 0.0, 99.0, cloud.point_size]
        );
        assert_eq!(
            cloud.gpu_states[index].prev_center_and_size,
            [0.0, 0.0, 99.0, cloud.point_size]
        );
    }

    #[test]
    fn unknown_image_id_is_ignored() {
        let (_, mut cloud) = build_cloud(test_points(10, 1.0));
        cloud.set_point_visible(usize::MAX, false);
        assert!(cloud.dirty_queue.is_empty());
        assert!(cloud.dirty_slots.is_empty());
    }

    #[test]
    fn static_chunk_mesh_bakes_all_points_and_gpu_state_controls_visibility() {
        let (world, mut cloud) = build_cloud(test_points(3, 1.0));
        let chunk_mesh_handle = cloud.chunks[0].mesh.clone();
        let verts_before = world
            .resource::<Assets<Mesh>>()
            .get(&chunk_mesh_handle)
            .unwrap()
            .count_vertices();
        assert_eq!(verts_before, 3 * 24);

        cloud.set_point_visible(1, false);
        cloud.set_point_withheld(0, true);
        let idx0 = cloud.id_to_index[&0] as usize;
        let idx1 = cloud.id_to_index[&1] as usize;
        let idx2 = cloud.id_to_index[&2] as usize;
        assert_eq!(cloud.gpu_states[idx0].center_and_size[3], 0.0);
        assert_eq!(cloud.gpu_states[idx1].center_and_size[3], 0.0);
        assert_eq!(cloud.gpu_states[idx2].center_and_size[3], cloud.point_size);
        assert!(cloud.dirty_queue.is_empty());
    }

    #[test]
    fn a_withheld_point_stops_rendering_until_released_whatever_else_hides_it() {
        let (_, mut cloud) = build_cloud(test_points(10, 1.0));
        let visible = |cloud: &PointCloud| -> usize {
            cloud.chunks.iter().map(|chunk| chunk.visible_points).sum()
        };
        cloud.set_point_withheld(3, true);
        assert_eq!(visible(&cloud), 9);
        // Its billboard loading and unloading meanwhile must not show it.
        cloud.set_point_visible(3, false);
        cloud.set_point_visible(3, true);
        assert_eq!(visible(&cloud), 9);
        cloud.set_point_withheld(3, false);
        assert_eq!(visible(&cloud), 10);
        // Released while its billboard hides it, it stays hidden.
        cloud.set_point_visible(4, false);
        cloud.set_point_withheld(4, true);
        cloud.set_point_withheld(4, false);
        assert_eq!(visible(&cloud), 9);
    }

    #[test]
    fn apply_slice_flips_points_and_restores_on_zero_radius() {
        let (_, mut cloud) = build_cloud(test_points(100, 1.0));
        let total_visible: usize = cloud.chunks.iter().map(|chunk| chunk.visible_points).sum();
        assert_eq!(total_visible, 100);

        // Points 0..=5 sit within 5.5 units of the origin along +X.
        cloud.apply_slice(Vec3::ZERO, 5.5);
        assert_eq!(cloud.sliced.iter().filter(|sliced| **sliced).count(), 6);
        assert_eq!(cloud.hidden_or_sliced_count, 6);
        let total_visible: usize = cloud.chunks.iter().map(|chunk| chunk.visible_points).sum();
        assert_eq!(total_visible, 94);
        assert_eq!(cloud.total_visible_points, 94);
        assert_eq!(cloud.dirty_slots.len(), 6);

        // A billboard loading for an already-sliced point must not distort
        // the visible-point or hidden_or_sliced accounting.
        cloud.set_point_visible(2, false);
        let total_visible: usize = cloud.chunks.iter().map(|chunk| chunk.visible_points).sum();
        assert_eq!(total_visible, 94);
        assert_eq!(cloud.hidden_or_sliced_count, 6);

        cloud.apply_slice(Vec3::ZERO, 0.0);
        assert!(cloud.sliced.iter().all(|sliced| !sliced));
        assert!(cloud.sliced_indices.is_empty());
        assert_eq!(cloud.hidden_or_sliced_count, 1);
        let total_visible: usize = cloud.chunks.iter().map(|chunk| chunk.visible_points).sum();
        assert_eq!(total_visible, 99);
        assert_eq!(cloud.total_visible_points, 99);
    }

    #[test]
    fn apply_slice_chunk_culling_matches_brute_force_across_many_chunks() {
        let mut points = Vec::new();
        for i in 0..5_000usize {
            let x = (i % 25) as f32 * 4.0;
            let y = ((i / 25) % 20) as f32 * 4.0;
            let z = (i / 500) as f32 * 4.0;
            points.push(PointCloudPoint {
                image_id: i,
                position: Vec3::new(x, y, z),
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }
        let (_, mut cloud) = build_cloud(points);
        assert!(cloud.chunks.len() >= 4, "expected multiple spatial chunks");

        // Move camera through multiple positions & radii and check exact parity.
        for (camera, radius) in [
            (Vec3::new(20.0, 20.0, 10.0), 15.0),
            (Vec3::new(60.0, 40.0, 20.0), 18.5),
            (Vec3::new(60.0, 40.0, 20.0), 7.25),
            (Vec3::new(-50.0, -50.0, -50.0), 10.0),
            (Vec3::new(20.0, 20.0, 10.0), 0.0),
        ] {
            cloud.apply_slice(camera, radius);
            let r2 = radius * radius;
            for (idx, pos) in cloud.positions.iter().enumerate() {
                let expected = radius > 0.0 && pos.distance_squared(camera) < r2;
                assert_eq!(
                    cloud.sliced[idx], expected,
                    "slice mismatch at point {idx} for camera={camera:?} radius={radius}"
                );
            }
            let brute_hs = cloud
                .hidden
                .iter()
                .zip(cloud.sliced.iter())
                .filter(|(h, s)| **h || **s)
                .count();
            assert_eq!(cloud.hidden_or_sliced_count, brute_hs);
        }
    }

    #[test]
    fn chebyshev_distance_is_zero_inside_and_axis_gap_outside() {
        let chunk = PointChunk {
            entity: Entity::PLACEHOLDER,
            mesh: Handle::default(),
            point_indices: Vec::new(),
            min: Vec3::splat(-1.0),
            max: Vec3::splat(1.0),
            visible_points: 0,
        };
        assert_eq!(chunk_chebyshev_distance(Vec3::ZERO, &chunk), 0.0);
        assert_eq!(
            chunk_chebyshev_distance(Vec3::new(3.0, 0.0, 0.0), &chunk),
            2.0
        );
        assert_eq!(
            chunk_chebyshev_distance(Vec3::new(3.0, -4.0, 0.0), &chunk),
            3.0
        );
    }

    #[test]
    fn view_bounds_beyond_uses_cube_metric() {
        let bounds = ViewBounds {
            radius: 10.0,
            ..default()
        };
        assert!(!bounds.is_beyond(Vec3::ZERO, Vec3::new(9.0, 9.0, 9.0), 1.0));
        assert!(bounds.is_beyond(Vec3::ZERO, Vec3::new(0.0, 11.0, 0.0), 1.0));

        let unbounded = ViewBounds::default();
        assert!(!unbounded.is_beyond(Vec3::ZERO, Vec3::splat(1.0e9), 1.0));
    }

    #[test]
    fn what_is_drawn_elsewhere_loads_by_how_large_it_looks() {
        let bounds = ViewBounds {
            radius: 1.0,
            drawn_elsewhere: Some(10.0),
            ..default()
        };
        assert!(!bounds.is_beyond(Vec3::ZERO, Vec3::X * 9.9, 1.0));
        assert!(bounds.is_beyond(Vec3::ZERO, Vec3::X * 9.9, 0.5));
        // Inside the cube, but further away than a corner of it should reach.
        assert!(bounds.is_beyond(Vec3::ZERO, Vec3::splat(9.0), 1.0));
    }

    #[test]
    fn chunk_mesh_packs_unit_corner_offset_and_point_slot_in_uv_attributes() {
        let center = Vec3::new(12.5, -3.25, 48.0);
        let point_size = 0.25;
        let mesh = build_chunk_mesh(&[Vec3::ZERO, Vec3::ZERO, center], &[2], point_size);
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("expected positions");
        };
        let Some(bevy::mesh::VertexAttributeValues::Float32x2(uv0)) =
            mesh.attribute(Mesh::ATTRIBUTE_UV_0)
        else {
            panic!("expected UV_0 unit offsets");
        };
        let Some(bevy::mesh::VertexAttributeValues::Float32x2(uv1)) =
            mesh.attribute(Mesh::ATTRIBUTE_UV_1)
        else {
            panic!("expected UV_1 z-offset and point slot");
        };
        assert_eq!(positions.len(), 24);
        for i in 0..24 {
            let unit_offset = Vec3::new(uv0[i][0], uv0[i][1], uv1[i][0]);
            let reconstructed = Vec3::from_array(positions[i]) - unit_offset * point_size;
            assert!((reconstructed - center).length() < 1e-5);
            assert_eq!(uv1[i][1], 2.0);
        }
    }

    #[test]
    fn exhausted_texture_upload_budget_does_not_drop_modified_point_cloud_chunk_mesh() {
        use bevy::{
            mesh::MeshVertexBufferLayouts,
            render::render_asset::{ExtractedAssets, PrepareNextFrameAssets, RenderAssets},
        };
        use std::sync::atomic::Ordering;

        let chunk_mesh = build_chunk_mesh(&[Vec3::ZERO, Vec3::X], &[0, 1], 0.2);
        let updated_chunk_mesh = build_chunk_mesh(&[Vec3::ZERO, Vec3::X], &[0], 0.2);
        let chunk_id = AssetId::<Mesh>::invalid();

        let make_world = |with_bracket: bool| {
            let mut world = World::new();
            world.init_resource::<ExtractedAssets<RenderMesh>>();
            world.init_resource::<RenderAssets<RenderMesh>>();
            world.init_resource::<PrepareNextFrameAssets<RenderMesh>>();
            world.init_resource::<RenderAssets<GpuImage>>();
            world.init_resource::<MeshVertexBufferLayouts>();
            world.init_resource::<SavedMeshPrepareLimit>();
            world.insert_resource(RenderAssetBytesPerFrameLimiter {
                max_bytes: Some(4 * 1024 * 1024),
                bytes_written: std::sync::atomic::AtomicUsize::new(0),
            });

            // Prepare the initial chunk mesh while budget is available.
            world
                .resource_mut::<ExtractedAssets<RenderMesh>>()
                .extracted
                .push((chunk_id, chunk_mesh.clone()));
            let mut init_schedule = Schedule::default();
            init_schedule.add_systems(prepare_assets::<RenderMesh>);
            init_schedule.run(&mut world);
            assert!(
                world
                    .resource::<RenderAssets<RenderMesh>>()
                    .get(chunk_id)
                    .is_some(),
                "initial chunk mesh must be prepared"
            );

            // Simulate `prepare_assets::<GpuImage>` uploading an 8.9 MiB billboard
            // texture on the same frame the near point-cloud chunk uploads.
            world
                .resource::<RenderAssetBytesPerFrameLimiter>()
                .bytes_written
                .store(9 * 1024 * 1024, Ordering::Relaxed);
            world
                .resource_mut::<ExtractedAssets<RenderMesh>>()
                .extracted
                .push((chunk_id, updated_chunk_mesh.clone()));

            let mut schedule = Schedule::default();
            if with_bracket {
                schedule.add_systems(
                    (
                        suspend_upload_budget_for_meshes,
                        prepare_assets::<RenderMesh>,
                        restore_upload_budget_after_meshes,
                    )
                        .chain(),
                );
            } else {
                schedule.add_systems(prepare_assets::<RenderMesh>);
            }
            schedule.run(&mut world);
            world
        };

        let unbracketed = make_world(false);
        assert!(
            unbracketed
                .resource::<RenderAssets<RenderMesh>>()
                .get(chunk_id)
                .is_none(),
            "baseline reproduction: exhausted budget removes modified RenderMesh"
        );

        let bracketed = make_world(true);
        let prepared = bracketed
            .resource::<RenderAssets<RenderMesh>>()
            .get(chunk_id)
            .expect("chunk RenderMesh must not disappear when a billboard texture exhausts the upload budget");
        assert_eq!(prepared.vertex_count, 24);
        assert_eq!(
            bracketed
                .resource::<RenderAssetBytesPerFrameLimiter>()
                .max_bytes,
            Some(4 * 1024 * 1024),
            "upload budget must be restored after preparing meshes"
        );
    }

    #[test]
    fn set_point_visible_hide_and_reveal_patch_all_affected_chunks_same_frame_without_mesh_rebake()
    {
        let mut points = Vec::new();
        for i in 0..8_000usize {
            let cx = (i % 20) as f32 * 50.0;
            let cy = ((i / 20) % 20) as f32 * 50.0;
            let cz = (i / 400) as f32 * 50.0;
            points.push(PointCloudPoint {
                image_id: i,
                position: Vec3::new(cx, cy, cz),
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }
        let layout = PointCloudLayout::new(points, 1.0);
        assert!(layout.chunks.len() >= 8);

        let mut world = World::new();
        let mut queue = bevy::ecs::world::CommandQueue::default();
        let mut cloud = PointCloud::default();
        let mut meshes = Assets::<Mesh>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<PointCloudMaterial>::default();
        let mut bridge = PointCloudRenderBridge::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            cloud.rebuild_from_layout(
                &mut commands,
                &mut meshes,
                &buffers,
                &mut materials,
                &mut bridge,
                layout,
            );
        }
        queue.apply(&mut world);
        world.insert_resource(cloud);
        world.insert_resource(meshes);
        world.insert_resource(buffers);
        world.insert_resource(materials);
        world.insert_resource(bridge);

        let mut schedule = Schedule::default();
        schedule.add_systems(apply_point_cloud_edits);
        // Bake all initial static chunks first.
        for _ in 0..100 {
            schedule.run(&mut world);
        }
        assert!(world.resource::<PointCloud>().dirty_queue.is_empty());

        let six_ids: Vec<(usize, usize)> = {
            let cloud = world.resource::<PointCloud>();
            (0..6)
                .map(|c| {
                    let pt_idx = cloud.chunks[c].point_indices[0] as usize;
                    let id = *cloud
                        .id_to_index
                        .iter()
                        .find(|(_, &idx)| idx as usize == pt_idx)
                        .unwrap()
                        .0;
                    (c, id)
                })
                .collect()
        };

        // Hide 6 points across 6 chunks -> ONE `apply_point_cloud_edits` call
        // queues all 6 GPU state patches with ZERO chunk mesh mutations.
        {
            let mut cloud = world.resource_mut::<PointCloud>();
            for &(_, id) in &six_ids {
                cloud.set_point_visible(id, false);
            }
        }
        schedule.run(&mut world);
        {
            let cloud = world.resource::<PointCloud>();
            let bridge = world.resource::<PointCloudRenderBridge>();
            assert!(cloud.dirty_queue.is_empty());
            assert_eq!(bridge.pending_patched_slots(), 6);
            for &(_, id) in &six_ids {
                let idx = cloud.id_to_index[&id] as usize;
                assert_eq!(cloud.gpu_states[idx].center_and_size[3], 0.0);
            }
        }
        world
            .resource_mut::<PointCloudRenderBridge>()
            .pending_patches
            .clear();

        // Reveal all 6 points -> ONE `apply_point_cloud_edits` call restores all 6
        // GPU slots immediately with ZERO mesh rebuilds.
        {
            let mut cloud = world.resource_mut::<PointCloud>();
            for &(_, id) in &six_ids {
                cloud.set_point_visible(id, true);
            }
        }
        schedule.run(&mut world);
        let cloud = world.resource::<PointCloud>();
        let bridge = world.resource::<PointCloudRenderBridge>();
        assert!(cloud.dirty_queue.is_empty());
        assert_eq!(bridge.pending_patched_slots(), 6);
        for &(_, id) in &six_ids {
            let idx = cloud.id_to_index[&id] as usize;
            assert_eq!(cloud.gpu_states[idx].center_and_size[3], 1.0);
            assert_eq!(
                cloud.gpu_states[idx].prev_center_and_size,
                cloud.gpu_states[idx].center_and_size
            );
        }
    }

    #[test]
    fn motion_vectors_track_repeated_moves_settle_frame_and_reveal() {
        let (mut world, mut cloud) = build_cloud(test_points(10, 1.0));
        let idx = cloud.id_to_index[&2] as usize;
        let p0 = cloud.positions[idx];
        let p1 = Vec3::new(10.0, 2.0, 0.0);
        let p2 = Vec3::new(14.0, 5.0, 0.0);
        let p3 = Vec3::new(20.0, 8.0, 0.0);
        let sz = cloud.point_size;

        // Repeated moves in one frame keep `prev` at the last extracted pose `p0`.
        cloud.set_point_position(2, p1);
        cloud.set_point_position(2, p2);
        {
            let mut bridge = world.resource_mut::<PointCloudRenderBridge>();
            bridge.pending_patches.clear();
            cloud.flush_gpu_state_patches(Some(&mut bridge));
            assert_eq!(bridge.pending_patch_count(), 1);
            let patched = bridge.pending_patches[0].states[0];
            assert_eq!(patched.center_and_size, [p2.x, p2.y, p2.z, sz]);
            assert_eq!(patched.prev_center_and_size, [p0.x, p0.y, p0.z, sz]);
        }

        // Next frame moves again to `p3`: `prev` must be `p2` (last extracted pose).
        cloud.set_point_position(2, p3);
        {
            let mut bridge = world.resource_mut::<PointCloudRenderBridge>();
            bridge.pending_patches.clear();
            cloud.flush_gpu_state_patches(Some(&mut bridge));
            assert_eq!(bridge.pending_patch_count(), 1);
            let patched = bridge.pending_patches[0].states[0];
            assert_eq!(patched.center_and_size, [p3.x, p3.y, p3.z, sz]);
            assert_eq!(patched.prev_center_and_size, [p2.x, p2.y, p2.z, sz]);
        }

        // Next frame is static: emits ONE settle patch with `prev == current == p3`.
        {
            let mut bridge = world.resource_mut::<PointCloudRenderBridge>();
            bridge.pending_patches.clear();
            cloud.flush_gpu_state_patches(Some(&mut bridge));
            assert_eq!(bridge.pending_patch_count(), 1);
            let patched = bridge.pending_patches[0].states[0];
            assert_eq!(patched.center_and_size, [p3.x, p3.y, p3.z, sz]);
            assert_eq!(patched.prev_center_and_size, [p3.x, p3.y, p3.z, sz]);
        }

        // Subsequent static frame emits ZERO patches.
        {
            let mut bridge = world.resource_mut::<PointCloudRenderBridge>();
            bridge.pending_patches.clear();
            cloud.flush_gpu_state_patches(Some(&mut bridge));
            assert_eq!(bridge.pending_patch_count(), 0);
        }
    }

    #[test]
    fn bridge_reuses_single_reserved_handle_and_fences_stale_generations() {
        let mut world = World::new();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<ShaderStorageBuffer>>();
        world.init_resource::<Assets<PointCloudMaterial>>();
        world.init_resource::<PointCloudRenderBridge>();
        let mut cloud = PointCloud::default();

        let first_handle_id = world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
            world.resource_scope(|world, buffers: Mut<Assets<ShaderStorageBuffer>>| {
                world.resource_scope(|world, mut materials: Mut<Assets<PointCloudMaterial>>| {
                    world.resource_scope(|world, mut bridge: Mut<PointCloudRenderBridge>| {
                        let mut queue = bevy::ecs::world::CommandQueue::default();
                        let mut commands = Commands::new(&mut queue, world);
                        cloud.rebuild(
                            &mut commands,
                            &mut meshes,
                            &buffers,
                            &mut materials,
                            &mut bridge,
                            test_points(16, 1.0),
                            0.2,
                        );
                        queue.apply(world);
                        let id = bridge.points_handle().expect("reserved handle").id();
                        // Reserved handle MUST NEVER be inserted into main-world Assets<ShaderStorageBuffer>.
                        assert!(buffers.get(id).is_none());

                        // Queue a patch on gen 1, then rebuild to empty catalog (gen 2).
                        cloud.set_point_visible(0, false);
                        cloud.flush_gpu_state_patches(Some(&mut bridge));
                        assert_eq!(bridge.pending_patch_count(), 1);

                        let mut queue2 = bevy::ecs::world::CommandQueue::default();
                        let mut commands2 = Commands::new(&mut queue2, world);
                        cloud.rebuild(
                            &mut commands2,
                            &mut meshes,
                            &buffers,
                            &mut materials,
                            &mut bridge,
                            Vec::new(),
                            0.2,
                        );
                        queue2.apply(world);

                        // Same persistent handle reused, stale gen-1 patches cleared, sentinel capacity == 1.
                        assert_eq!(bridge.points_handle().unwrap().id(), id);
                        assert_eq!(bridge.pending_patch_count(), 0);
                        assert_eq!(bridge.pending_capacity, Some(1));
                        assert!(buffers.get(id).is_none());
                        id
                    })
                })
            })
        });
        assert_ne!(first_handle_id, AssetId::invalid());
    }

    #[test]
    fn view_bounds_steady_state_dirties_zero_visibilities_and_matches_culled_count() {
        let (mut world, mut cloud) = build_cloud(test_points(128, 1.0));
        cloud.set_point_visible(1, false);
        cloud.set_point_withheld(2, true);
        cloud.apply_slice(Vec3::ZERO, 3.5);
        world.insert_resource(cloud);
        world.init_resource::<ViewBounds>();
        world.spawn((
            Transform::from_translation(Vec3::new(0.0, 0.0, 10.0)),
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: Vec3::ZERO,
                velocity_response: 10.0,
            },
        ));
        // Spawn 6 dummy boundary walls.
        for axis in 0..3 {
            for sign in [1.0, -1.0] {
                world.spawn((
                    BoundaryWall { axis, sign },
                    Transform::IDENTITY,
                    Visibility::Hidden,
                ));
            }
        }

        let mut schedule = Schedule::default();
        schedule.add_systems(update_view_bounds);
        schedule.run(&mut world);

        // Verify `culled_points` matches exact `(hidden || sliced)` semantics
        // (withheld point #2 is NOT subtracted as hidden/sliced, so it remains counted).
        {
            let cloud = world.resource::<PointCloud>();
            let bounds = world.resource::<ViewBounds>();
            let expected_hs = cloud
                .hidden
                .iter()
                .zip(cloud.sliced.iter())
                .filter(|(h, s)| **h || **s)
                .count();
            assert_eq!(cloud.hidden_or_sliced_count, expected_hs);
            assert_eq!(
                bounds.culled_points,
                cloud
                    .point_count()
                    .saturating_sub(expected_hs)
                    .saturating_sub(bounds.visible_points)
            );
        }

        // Run a second steady-state frame and assert ZERO chunk/wall Visibility mutations.
        world.clear_trackers();
        schedule.run(&mut world);
        let mut changed_chunk_vis =
            world.query_filtered::<Entity, (With<PointCloudChunkEntity>, Changed<Visibility>)>();
        assert_eq!(changed_chunk_vis.iter(&world).count(), 0);
        let mut changed_wall_vis =
            world.query_filtered::<Entity, (With<BoundaryWall>, Changed<Visibility>)>();
        assert_eq!(changed_wall_vis.iter(&world).count(), 0);
    }

    #[test]
    fn gpu_point_state_stride_and_wgsl_shaders_validate_in_naga() {
        use bevy::render::render_resource::DownlevelFlags;
        use bevy::render::settings::WgpuFeatures;
        use bevy::shader::{Shader, ShaderCache, ShaderCacheSource, ShaderDefVal, ValidateShader};

        assert_eq!(std::mem::size_of::<GpuPointState>(), 48);
        assert_eq!(std::mem::offset_of!(GpuPointState, center_and_size), 0);
        assert_eq!(
            std::mem::offset_of!(GpuPointState, prev_center_and_size),
            16
        );
        assert_eq!(std::mem::offset_of!(GpuPointState, color), 32);
        let common_wgsl = include_str!("point_cloud_common.wgsl");
        let expected_scale_decl =
            format!("const MAX_EXPANSION_SCALE: f32 = {MAX_POINT_EXPANSION_SCALE:.1};");
        assert!(
            common_wgsl.contains(&expected_scale_decl),
            "point_cloud_common.wgsl must match MAX_POINT_EXPANSION_SCALE ({expected_scale_decl})"
        );

        #[allow(clippy::result_large_err)]
        fn capture_module(
            _: &(),
            source: ShaderCacheSource<'_>,
            _validate: &ValidateShader,
        ) -> Result<String, bevy::shader::PipelineCacheError> {
            match source {
                ShaderCacheSource::Naga(module) => Ok(format!("{module:#?}")),
                ShaderCacheSource::Wgsl(src) => Ok(src),
                ShaderCacheSource::SpirV(_) => Ok(String::new()),
            }
        }

        let mut cache: ShaderCache<String, ()> =
            ShaderCache::new(WgpuFeatures::all(), DownlevelFlags::all(), capture_module);

        let stubs: &[(&str, &str)] = &[
            (
                "stub_mesh_functions.wgsl",
                r#"
                #define_import_path bevy_pbr::mesh_functions
                fn get_world_from_local(instance_index: u32) -> mat4x4<f32> {
                    return mat4x4<f32>(
                        vec4<f32>(1.0, 0.0, 0.0, 0.0),
                        vec4<f32>(0.0, 1.0, 0.0, 0.0),
                        vec4<f32>(0.0, 0.0, 1.0, 0.0),
                        vec4<f32>(0.0, 0.0, 0.0, 1.0),
                    );
                }
                fn get_previous_world_from_local(instance_index: u32) -> mat4x4<f32> {
                    return get_world_from_local(instance_index);
                }
                fn mesh_position_local_to_world(model: mat4x4<f32>, pos: vec4<f32>) -> vec4<f32> {
                    return model * pos;
                }
                fn mesh_normal_local_to_world(normal: vec3<f32>, instance_index: u32) -> vec3<f32> {
                    return normal;
                }
                fn get_visibility_range_dither_level(instance_index: u32, center: vec4<f32>) -> i32 {
                    return 0;
                }
                "#,
            ),
            (
                "stub_forward_io.wgsl",
                r#"
                #define_import_path bevy_pbr::forward_io
                struct Vertex {
                    @location(0) position: vec3<f32>,
                    @location(1) normal: vec3<f32>,
                    @location(2) uv: vec2<f32>,
                    @location(3) uv_b: vec2<f32>,
                    @builtin(instance_index) instance_index: u32,
                };
                "#,
            ),
            (
                "stub_mesh_view_bindings.wgsl",
                r#"
                #define_import_path bevy_pbr::mesh_view_bindings
                struct View {
                    clip_from_world: mat4x4<f32>,
                    unjittered_clip_from_world: mat4x4<f32>,
                    clip_from_view: mat4x4<f32>,
                    main_pass_viewport: vec4<f32>,
                };
                @group(0) @binding(0) var<uniform> view: View;
                "#,
            ),
            (
                "stub_view_transformations.wgsl",
                r#"
                #define_import_path bevy_pbr::view_transformations
                #import bevy_pbr::mesh_view_bindings::view
                fn position_world_to_clip(world_pos: vec3<f32>) -> vec4<f32> {
                    return view.clip_from_world * vec4<f32>(world_pos, 1.0);
                }
                "#,
            ),
            (
                "stub_prepass_io.wgsl",
                r#"
                #define_import_path bevy_pbr::prepass_io
                struct Vertex {
                    @location(0) position: vec3<f32>,
                    @location(1) normal: vec3<f32>,
                    @location(2) uv: vec2<f32>,
                    @location(3) uv_b: vec2<f32>,
                    @builtin(instance_index) instance_index: u32,
                };
                struct VertexOutput {
                    @builtin(position) position: vec4<f32>,
                    @location(0) world_position: vec4<f32>,
                    @location(1) previous_world_position: vec4<f32>,
                    @location(2) world_normal: vec3<f32>,
                    @location(3) uv: vec2<f32>,
                    @location(4) uv_b: vec2<f32>,
                    @location(5) @interpolate(flat) instance_index: u32,
                    @location(6) unclipped_depth: f32,
                    @location(7) @interpolate(flat) visibility_range_dither: i32,
                };
                "#,
            ),
            (
                "stub_prepass_bindings.wgsl",
                r#"
                #define_import_path bevy_pbr::prepass_bindings
                struct PreviousViewUniforms {
                    clip_from_world: mat4x4<f32>,
                    clip_from_view: mat4x4<f32>,
                };
                @group(0) @binding(1) var<uniform> previous_view_uniforms: PreviousViewUniforms;
                "#,
            ),
        ];

        let mut shader_assets = Assets::<Shader>::default();
        let mut insert_shader = |path: &str, src: &str| -> AssetId<Shader> {
            let shader = Shader::from_wgsl(src.to_owned(), path.to_owned());
            let id = shader_assets.add(shader.clone()).id();
            cache.set_shader(id, shader);
            id
        };
        for &(path, src) in stubs {
            insert_shader(path, src);
        }
        insert_shader(
            "point_cloud_common.wgsl",
            include_str!("point_cloud_common.wgsl"),
        );
        let fwd_id = insert_shader("point_cloud.wgsl", include_str!("point_cloud.wgsl"));
        let pre_id = insert_shader(
            "point_cloud_prepass.wgsl",
            include_str!("point_cloud_prepass.wgsl"),
        );

        let base_defs = vec![
            ShaderDefVal::UInt("MATERIAL_BIND_GROUP".to_owned(), 2),
            ShaderDefVal::Bool("VERTEX_UVS_A".to_owned(), true),
            ShaderDefVal::Bool("VERTEX_UVS_B".to_owned(), true),
            ShaderDefVal::Bool("VERTEX_NORMALS".to_owned(), true),
        ];
        let mut prepass_depth_defs = base_defs.clone();
        prepass_depth_defs.push(ShaderDefVal::Bool(
            "VERTEX_OUTPUT_INSTANCE_INDEX".to_owned(),
            true,
        ));
        let mut prepass_motion_defs = prepass_depth_defs.clone();
        prepass_motion_defs.push(ShaderDefVal::Bool("MOTION_VECTOR_PREPASS".to_owned(), true));
        prepass_motion_defs.push(ShaderDefVal::Bool(
            "NORMAL_PREPASS_OR_DEFERRED_PREPASS".to_owned(),
            true,
        ));
        prepass_motion_defs.push(ShaderDefVal::Bool(
            "UNCLIPPED_DEPTH_ORTHO_EMULATION".to_owned(),
            true,
        ));

        for (i, (label, id, defs)) in [
            ("point_cloud forward", fwd_id, &base_defs),
            ("point_cloud prepass depth", pre_id, &prepass_depth_defs),
            (
                "point_cloud prepass depth+motion+normal",
                pre_id,
                &prepass_motion_defs,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if let Err(err) = cache.get(&(), i + 1, id, defs) {
                panic!("WGSL shader `{label}` failed Naga composition/validation:\n{err}");
            }
        }
    }

    #[test]
    fn moving_sliced_point_outside_cutaway_and_editing_withheld_flags_bump_epoch_and_refresh_culled_points(
    ) {
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default())
            .insert_resource(Assets::<ShaderStorageBuffer>::default())
            .insert_resource(Assets::<PointCloudMaterial>::default())
            .insert_resource(PointCloud::default())
            .insert_resource(PointCloudRenderBridge::default())
            .insert_resource(ViewBounds::default())
            .add_systems(
                Update,
                (apply_point_cloud_edits, update_view_bounds).chain(),
            );

        app.world_mut().spawn((
            Transform::from_translation(Vec3::ZERO),
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: Vec3::ZERO,
                velocity_response: 10.0,
            },
        ));

        let points = vec![
            PointCloudPoint {
                image_id: 1,
                position: Vec3::new(1.0, 0.0, 0.0),
                color: [1.0, 0.0, 0.0, 1.0],
            },
            PointCloudPoint {
                image_id: 2,
                position: Vec3::new(2.0, 0.0, 0.0),
                color: [0.0, 1.0, 0.0, 1.0],
            },
        ];
        app.world_mut()
            .resource_scope(|world, mut cloud: Mut<PointCloud>| {
                world.resource_scope(|world, mut bridge: Mut<PointCloudRenderBridge>| {
                    world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
                        world.resource_scope(
                            |world, mut materials: Mut<Assets<PointCloudMaterial>>| {
                                let buffers = world
                                    .remove_resource::<Assets<ShaderStorageBuffer>>()
                                    .unwrap();
                                cloud.rebuild(
                                    &mut world.commands(),
                                    &mut meshes,
                                    &buffers,
                                    &mut materials,
                                    &mut bridge,
                                    points,
                                    0.5,
                                );
                                world.insert_resource(buffers);
                            },
                        );
                    });
                });
            });
        app.world_mut().flush();

        // (a) Moving an already-sliced point outside the slice sphere with a
        // stationary camera must bump `epoch()` so `apply_point_cloud_slice`
        // re-evaluates its slice membership and restores rendering.
        let camera = Vec3::ZERO;
        let radius = 5.0;
        {
            let mut cloud = app.world_mut().resource_mut::<PointCloud>();
            cloud.apply_slice(camera, radius);
            assert!(!cloud.renders(0));
            let epoch_before_move = cloud.epoch();
            cloud.set_point_position(1, Vec3::new(50.0, 0.0, 0.0));
            assert_ne!(
                cloud.epoch(),
                epoch_before_move,
                "moving an already-sliced point must bump epoch for stationary-camera slice re-evaluation"
            );
            cloud.apply_slice(camera, radius);
            assert!(
                cloud.renders(0),
                "sliced point moved outside slice sphere must render again after apply_slice"
            );
        }

        // (b) Flipping `hidden` and `sliced` on an already-withheld point must
        // bump `epoch()` and refresh `ViewBounds::culled_points` accurately
        // (`culled_points = point_count - hidden_or_sliced_count - visible_points`).
        {
            let mut cloud = app.world_mut().resource_mut::<PointCloud>();
            cloud.apply_slice(camera, 0.0);
            cloud.set_point_withheld(2, true);
        }
        app.update();
        // point_count=2, visible=1 (id=1), hidden_or_sliced=0 -> culled_points=1.
        assert_eq!(app.world().resource::<ViewBounds>().culled_points, 1);

        // Hide the already-withheld point -> hidden_or_sliced becomes 1 -> culled_points=0.
        app.world_mut()
            .resource_mut::<PointCloud>()
            .set_point_visible(2, false);
        app.update();
        assert_eq!(
            app.world().resource::<ViewBounds>().culled_points,
            0,
            "hiding an already-withheld point must update ViewBounds::culled_points"
        );

        // Un-hide the already-withheld point -> hidden_or_sliced becomes 0 -> culled_points=1.
        app.world_mut()
            .resource_mut::<PointCloud>()
            .set_point_visible(2, true);
        app.update();
        assert_eq!(
            app.world().resource::<ViewBounds>().culled_points,
            1,
            "un-hiding an already-withheld point must update ViewBounds::culled_points"
        );

        // Slice the already-withheld point -> hidden_or_sliced becomes 1 -> culled_points=0,
        // and un-slicing must return culled_points=1.
        app.world_mut()
            .resource_mut::<PointCloud>()
            .apply_slice(camera, radius);
        app.update();
        assert_eq!(
            app.world().resource::<ViewBounds>().culled_points,
            0,
            "slicing an already-withheld point must update ViewBounds::culled_points"
        );
        app.world_mut()
            .resource_mut::<PointCloud>()
            .apply_slice(camera, 0.0);
        app.update();
        assert_eq!(
            app.world().resource::<ViewBounds>().culled_points,
            1,
            "un-slicing an already-withheld point must update ViewBounds::culled_points"
        );
    }
}
