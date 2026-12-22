//! Data-oriented GPU-instanced Tier-0 base billboard renderer.
//!
//! Renders up to tens of thousands of simultaneous billboards (50k+) using:
//! - One flat SoA/POD GPU instance buffer (`GpuBaseInstance`, 64 bytes/image),
//!   patched incrementally over dirty ranges via `RenderQueue::write_buffer`.
//! - One paged `Texture2DArray` (`4096x4096` BC1 + 6 zero-bleed mip levels
//!   `128 -> 4 px`, 1,024 tiles/layer, ~10.67 MiB/layer), uploaded by subrect
//!   through a single reusable staging buffer and batched
//!   `copy_buffer_to_texture` encoder without touching `Assets<Image>` or
//!   per-frame asset limits.
//! - Static spatial chunk meshes (~1,024 quads/chunk, ~50 draw calls for 50k
//!   images) that are never rebuilt when tiles load, hide, slice, or move.
//! - GPU-side camera-facing billboarding, view-bounds culling, cutaway slicing,
//!   and split opaque (Early-Z) vs alpha-masked passes.

use std::{
    collections::{HashMap, HashSet},
    hash::{Hash, Hasher},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use bevy::{
    asset::{embedded_asset, RenderAssetUsages},
    camera::{
        primitives::Aabb,
        visibility::{NoAutoAabb, NoFrustumCulling},
    },
    ecs::system::SystemParam,
    light::NotShadowCaster,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::{
        erased_render_asset::prepare_erased_assets,
        mesh::allocator::allocate_and_free_meshes,
        render_asset::{prepare_assets, RenderAssets},
        render_resource::{
            AddressMode, AsBindGroup, Buffer, BufferDescriptor, BufferUsages, Extent3d, FilterMode,
            Origin3d, RenderPipelineDescriptor, SamplerDescriptor, SpecializedMeshPipelineError,
            TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
            TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
            TextureViewDescriptor, TextureViewDimension,
        },
        renderer::{RenderDevice, RenderQueue},
        storage::{GpuShaderStorageBuffer, ShaderStorageBuffer},
        texture::GpuImage,
        MainWorld, Render, RenderApp, RenderSystems,
    },
    shader::{load_shader_library, ShaderRef},
};
use spatial_viewer_ui::{BillboardFacingAxis, BillboardFacingSettings};

use crate::{
    image_loading::{BillboardPoint, MediaBillboard},
    image_morph::ImageMorph,
    manual_spacing::{nearest_picture_hit, BillboardHit},
    media_decode::{
        base_tile_mip_byte_range, mid_tile_mip_byte_range, BillboardTextureEncoding,
        BillboardTextureFormat, EncodedBaseTile, EncodedMidTile, BASE_TILE_BC1_BYTES,
        BASE_TILE_MIP_LEVELS, BASE_TILE_RGBA8_BYTES, BASE_TILE_SIDE, MID_TILE_BC7_BYTES,
        MID_TILE_MIP_LEVELS, MID_TILE_RGBA8_BYTES, MID_TILE_SIDE,
    },
    point_cloud::ViewBounds,
    splat::SplatActive,
    tier_classifier::{BillboardTierStore, ClassifierView},
    FlyCamera,
};

/// Target billboards per static spatial chunk mesh (~50 chunks for 50k points).
const BASE_CHUNK_TARGET_POINTS: usize = 1024;
/// Preferred Tier-0 Base Texture2DArray layer edge length (`4096 / 128 = 32`
/// tiles per axis, `1,024` tiles per layer). Clamped to device max 2D size.
const PREFERRED_ATLAS_LAYER_SIDE: u32 = 4096;
/// Preferred Tier-1 Mid layer edge length for BC7 (`4096 / 512 = 8` tiles per
/// axis, `64` tiles per layer = `21.33 MiB/layer`).
const PREFERRED_MID_LAYER_SIDE_BC7: u32 = 4096;
/// Preferred Tier-1 Mid layer edge length for RGBA8 fallback (`2048 / 512 = 4`
/// tiles per axis, `16` tiles per layer = `21.33 MiB/layer`).
const PREFERRED_MID_LAYER_SIDE_RGBA8: u32 = 2048;
/// Maximum fraction of the user's VRAM budget (`Texture VRAM` slider) that the
/// Tier-0 base atlas may reserve: 20% = up to 1.2 GiB on the 6 GiB default
/// (holding >110k images), while staying ~100 MiB on a tight 512 MiB slider.
const BASE_ATLAS_MAX_BUDGET_NUMERATOR: usize = 1;
const BASE_ATLAS_MAX_BUDGET_DENOMINATOR: usize = 5;
/// Working-set cap for Tier-1 Mid BC7 (`32 layers * 64 tiles = 2,048` tiles =
/// `682.6 MiB`), leaving ~80%+ of 6 GiB and ~95% of 24 GiB for full-res Hero
/// while staying well inside every GPU driver's single-resource ceiling.
pub const MAX_MID_TILES_BC7: usize = 2048;
/// Working-set cap for Tier-1 Mid RGBA8 fallback (`48 layers * 16 tiles = 768`
/// tiles = `1,024 MiB` ceiling).
pub const MAX_MID_TILES_RGBA8: usize = 768;
/// Minimum Mid working-set capacity required to activate Tier-1 Mid (auto-off
/// on tiny budgets / tight RGBA8 fallback so Hero is never starved).
pub const MIN_MID_TILES_TO_ENABLE: usize = 256;
/// Live `Texture VRAM` slider settle delay before resizing GPU `Texture2DArray`
/// layers (bypassed immediately for GPU yield `budget == 0` or Mid disable).
pub const BUDGET_SLIDER_DEBOUNCE_SECS: f64 = 0.45;
/// Bounded demand-driven Mid layer growth steps (`85–170 MiB` increments).
const MID_GROWTH_LAYER_STEPS: &[u32] = &[4, 8, 16, 24, 32, 40, 48];
/// Maximum Tier-0 tile uploads flushed to the GPU in one frame (~2.7 MiB/frame
/// at 10.7 KiB/tile — hydrates 9k cached tiles in ~0.6s at 60Hz / ~0.15s at
/// 240Hz without spiking frame staging bandwidth).
pub const BASE_ATLAS_MAX_UPLOADS_PER_FRAME: usize = 256;
/// Idle duration before freeing the reusable GPU tile staging ring (replaces a
/// 60-frame counter that freed staging after 250 ms at 240Hz).
const STAGING_RING_IDLE_RETENTION: Duration = Duration::from_secs(10);
/// Hard byte ceiling on retained GPU staging-ring buffers between upload bursts
/// so transient spikes never hold >32 MiB indefinitely.
const STAGING_RING_MAX_RETAINED_BYTES: u64 = 32 * 1024 * 1024;

pub const BASE_FLAG_HAS_TILE: u32 = 1 << 0;
pub const BASE_FLAG_HIDDEN_BY_HERO: u32 = 1 << 1;
pub const BASE_FLAG_WITHHELD: u32 = 1 << 2;
pub const BASE_FLAG_HAS_ALPHA: u32 = 1 << 3;
pub const BASE_FLAG_SCORE_DIMMED: u32 = 1 << 4;
pub const BASE_FLAG_HAS_MID: u32 = 1 << 5;
const ALPHA_SRC_BASE: u8 = 1 << 0;
const ALPHA_SRC_MID: u8 = 1 << 1;
const INVALID_TILE_SLOT: u32 = u32::MAX;

/// Pixel format carried by one paged billboard `Texture2DArray`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtlasTileFormat {
    Bc1,
    Bc7,
    Rgba8,
}

impl AtlasTileFormat {
    #[inline]
    pub const fn wgpu_format(self) -> TextureFormat {
        match self {
            Self::Bc1 => TextureFormat::Bc1RgbaUnormSrgb,
            Self::Bc7 => TextureFormat::Bc7RgbaUnormSrgb,
            Self::Rgba8 => TextureFormat::Rgba8UnormSrgb,
        }
    }

    #[inline]
    pub const fn row_bytes(self, mip_side: u32) -> usize {
        match self {
            Self::Bc1 => ((mip_side / 4) * 8) as usize,
            Self::Bc7 => ((mip_side / 4) * 16) as usize,
            Self::Rgba8 => (mip_side * 4) as usize,
        }
    }

    #[inline]
    pub const fn row_count(self, mip_side: u32) -> usize {
        match self {
            Self::Bc1 | Self::Bc7 => (mip_side / 4) as usize,
            Self::Rgba8 => mip_side as usize,
        }
    }
}

/// Deterministic VRAM partition across Base (Tier-0), Mid (Tier-1), and Hero
/// (Tier-2) derived from the single `Texture VRAM` budget slider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TierVramPartition {
    pub base_max_layers: u32,
    pub base_target_layers: u32,
    pub base_planned_bytes: usize,
    pub mid_max_layers: u32,
    pub mid_max_tiles: usize,
    pub mid_enabled: bool,
    pub hero_budget_bytes: usize,
}

/// Single authoritative VRAM budget partition shared across `base_atlas.rs`,
/// `image_loading.rs`, and tests.
///
/// - Base claims at most 20% of `total_budget_bytes` (capped by catalog size).
/// - Mid claims at most `min(25% of post-Base remainder, remainder - 60% Hero floor)`,
///   further bounded by the working-set tile cap (`MAX_MID_TILES_BC7 = 2048` /
///   `MAX_MID_TILES_RGBA8 = 768`) and auto-disabled when `total == 0`,
///   `point_count == 0`, `effective_hero_side_cap in 1..=512`, or
///   `mid_budget_tiles < MIN_MID_TILES_TO_ENABLE (256)`.
/// - Because Mid grows on demand from `0` layers, unused Mid VRAM remains
///   available to Hero (`hero_budget = total - base_reserved - mid_allocated`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn partition_tier_vram_budgets(
    total_budget_bytes: usize,
    point_count: usize,
    effective_hero_side_cap: u32,
    base_active: bool,
    base_tiles_per_layer: u32,
    base_bytes_per_layer: usize,
    base_max_device_layers: u32,
    base_allocated_vram_bytes: usize,
    mid_use_bc7: bool,
    mid_tiles_per_layer: u32,
    mid_bytes_per_layer: usize,
    mid_max_device_layers: u32,
    mid_allocated_vram_bytes: usize,
    instance_buffer_bytes: usize,
) -> TierVramPartition {
    if total_budget_bytes == 0 || point_count == 0 {
        return TierVramPartition {
            hero_budget_bytes: total_budget_bytes,
            ..Default::default()
        };
    }
    if !base_active {
        return TierVramPartition {
            hero_budget_bytes: total_budget_bytes,
            ..Default::default()
        };
    }

    let base_max_bytes =
        (total_budget_bytes * BASE_ATLAS_MAX_BUDGET_NUMERATOR) / BASE_ATLAS_MAX_BUDGET_DENOMINATOR;
    let b_per_layer = base_bytes_per_layer.max(1);
    let b_raw_layers = base_max_bytes / b_per_layer;
    let b_max_layers = if b_raw_layers > 0 {
        b_raw_layers
    } else if b_per_layer.saturating_mul(2) <= total_budget_bytes {
        1
    } else {
        0
    };
    let base_max_layers = (b_max_layers as u32).min(base_max_device_layers);
    let b_tpl = base_tiles_per_layer.max(1) as usize;
    let base_target_layers = if base_max_layers == 0 {
        0
    } else {
        (point_count.div_ceil(b_tpl) as u32).min(base_max_layers)
    };
    let base_planned_bytes = if base_target_layers > 0 {
        (base_target_layers as usize)
            .saturating_mul(base_bytes_per_layer)
            .saturating_add(instance_buffer_bytes)
    } else {
        0
    };
    let base_reserved = base_allocated_vram_bytes
        .max(base_planned_bytes)
        .min(total_budget_bytes);

    let rem = total_budget_bytes.saturating_sub(base_reserved);
    let hero_side_disables_mid =
        effective_hero_side_cap > 0 && effective_hero_side_cap <= MID_TILE_SIDE;
    let m_tpl = mid_tiles_per_layer.max(1) as usize;
    let (mid_max_layers, mid_max_tiles, mid_enabled) = if hero_side_disables_mid {
        (0, 0, false)
    } else {
        let hero_floor = (total_budget_bytes.saturating_mul(3)) / 5;
        let mid_cap_bytes = (rem / 4).min(rem.saturating_sub(hero_floor));
        let max_ws_tiles = if mid_use_bc7 {
            MAX_MID_TILES_BC7
        } else {
            MAX_MID_TILES_RGBA8
        };
        let max_ws_layers = (max_ws_tiles / m_tpl) as u32;
        let budget_layers = ((mid_cap_bytes / mid_bytes_per_layer.max(1)) as u32)
            .min(mid_max_device_layers)
            .min(max_ws_layers);
        let budget_tiles = budget_layers as usize * m_tpl;
        if budget_tiles < MIN_MID_TILES_TO_ENABLE {
            (0, 0, false)
        } else {
            let needed_layers = (point_count.div_ceil(m_tpl) as u32).min(budget_layers);
            let max_tiles = needed_layers as usize * m_tpl;
            (needed_layers, max_tiles, needed_layers > 0)
        }
    };

    let mid_reserved = mid_allocated_vram_bytes.min(rem);
    let hero_budget_bytes = total_budget_bytes
        .saturating_sub(base_reserved)
        .saturating_sub(mid_reserved);

    TierVramPartition {
        base_max_layers,
        base_target_layers,
        base_planned_bytes,
        mid_max_layers,
        mid_max_tiles,
        mid_enabled,
        hero_budget_bytes,
    }
}

/// Uniform block shared with `base_billboard_common.wgsl`, backed by persistent
/// GPU storage buffers updated in-place via `RenderQueue::write_buffer` so
/// camera movement never mutates `Assets<BaseBillboardMaterial>` or rebuilds
/// bind groups.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BaseBillboardUniforms {
    pub camera_pos_and_world_size: [f32; 4],
    pub camera_forward_and_slice_sq: [f32; 4],
    pub camera_right_and_bounds: [f32; 4],
    pub camera_up_and_facing: [f32; 4],
    pub atlas_params: [f32; 4],
    pub mid_atlas_params: [f32; 4],
    pub pass_params: [f32; 4],
    pub prev_camera_pos_and_world_size: [f32; 4],
    pub prev_camera_right: [f32; 4],
    pub prev_camera_up_and_facing: [f32; 4],
}

impl Default for BaseBillboardUniforms {
    fn default() -> Self {
        Self {
            camera_pos_and_world_size: [0.0, 0.0, 0.0, 1.0],
            camera_forward_and_slice_sq: [0.0, 0.0, -1.0, 0.0],
            camera_right_and_bounds: [1.0, 0.0, 0.0, 0.0],
            camera_up_and_facing: [0.0, 1.0, 0.0, 0.0],
            atlas_params: [
                1.0,
                1.0,
                BASE_TILE_SIDE as f32,
                (BASE_TILE_MIP_LEVELS - 1) as f32,
            ],
            mid_atlas_params: [
                1.0,
                1.0,
                MID_TILE_SIDE as f32,
                (MID_TILE_MIP_LEVELS - 1) as f32,
            ],
            pass_params: [0.0, 1.0, 0.0, 1.0],
            prev_camera_pos_and_world_size: [0.0, 0.0, 0.0, 1.0],
            prev_camera_right: [1.0, 0.0, 0.0, 0.0],
            prev_camera_up_and_facing: [0.0, 1.0, 0.0, 0.0],
        }
    }
}

/// 64-byte per-billboard GPU record mirroring `GpuBaseInstance` in WGSL,
/// carrying the previous-frame pose for exact motion vectors plus BOTH Tier-0
/// Base and Tier-1 Mid atlas slots on the same single instanced quad. Rust
/// `#[repr(C)]` aligns this struct to 4 bytes while WGSL storage layout aligns
/// it to 16 bytes (via `vec4<f32>`), so the explicit `_pad0.._pad2` fields
/// keep the stride an exact multiple of 16 bytes (`64` bytes) with identical
/// field offsets on both sides.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBaseInstance {
    pub center_and_scale: [f32; 4],
    pub prev_center_and_scale: [f32; 4],
    pub half_extents: [f32; 2],
    pub tile_slot: u32,
    pub flags_and_color: u32,
    pub mid_tile_slot: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl Default for GpuBaseInstance {
    fn default() -> Self {
        Self {
            center_and_scale: [0.0; 4],
            prev_center_and_scale: [0.0; 4],
            half_extents: [0.5, 0.5],
            tile_slot: INVALID_TILE_SLOT,
            flags_and_color: 0,
            mid_tile_slot: INVALID_TILE_SLOT,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

impl GpuBaseInstance {
    #[inline]
    pub fn flags(self) -> u32 {
        self.flags_and_color & 0xFF
    }

    #[inline]
    pub fn set_flags(&mut self, flags: u32) {
        self.flags_and_color = (self.flags_and_color & !0xFF) | (flags & 0xFF);
    }

    #[inline]
    pub fn set_avg_rgb(&mut self, rgb: [u8; 3]) {
        let packed =
            (u32::from(rgb[0]) << 8) | (u32::from(rgb[1]) << 16) | (u32::from(rgb[2]) << 24);
        self.flags_and_color = (self.flags_and_color & 0xFF) | packed;
    }

    #[inline]
    pub fn is_base_visible(self) -> bool {
        let f = self.flags();
        (f & (BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_MID)) != 0
            && (f & (BASE_FLAG_HIDDEN_BY_HERO | BASE_FLAG_WITHHELD)) == 0
            && self.center_and_scale[3] > 0.0
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
#[bind_group_data(BaseBillboardKey)]
pub struct BaseBillboardMaterial {
    #[storage(0, read_only)]
    pub uniforms: Handle<ShaderStorageBuffer>,
    #[texture(1, dimension = "2d_array")]
    #[sampler(2)]
    pub atlas: Handle<Image>,
    #[storage(3, read_only)]
    pub instances: Handle<ShaderStorageBuffer>,
    #[texture(4, dimension = "2d_array")]
    pub mid_atlas: Handle<Image>,
    pub alpha_masked: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BaseBillboardKey {
    alpha_masked: bool,
}

impl From<&BaseBillboardMaterial> for BaseBillboardKey {
    fn from(material: &BaseBillboardMaterial) -> Self {
        Self {
            alpha_masked: material.alpha_masked,
        }
    }
}

impl Material for BaseBillboardMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://spatial_viewer/base_billboard.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer/base_billboard.wgsl".into()
    }

    fn prepass_vertex_shader() -> ShaderRef {
        "embedded://spatial_viewer/base_billboard_prepass.wgsl".into()
    }

    fn prepass_fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer/base_billboard_prepass.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        if self.alpha_masked {
            AlphaMode::Mask(0.05)
        } else {
            AlphaMode::Opaque
        }
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        if key.bind_group_data.alpha_masked {
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("BASE_ALPHA_MASKED".into());
            }
        }
        Ok(())
    }
}

/// Marker for static chunk entities drawn by [`BaseBillboardAtlas`].
#[derive(Component)]
pub struct BaseAtlasChunkEntity;

/// One on-GPU tile relocation executed when the atlas shrinks layers and moves
/// surviving high-layer tiles into free lower-layer slots without re-decoding.
#[derive(Clone, Copy, Debug)]
struct GpuTileRelocation {
    src_layer: u32,
    src_tx: u32,
    src_ty: u32,
    dst_layer: u32,
    dst_tx: u32,
    dst_ty: u32,
}

/// Render-world specification for allocating, growing, or compacting one
/// `Texture2DArray` (Base or Mid).
#[derive(Clone, Debug)]
struct AtlasAllocCommand {
    layer_side: u32,
    layer_count: u32,
    format: AtlasTileFormat,
    tile_side: u32,
    mip_levels: u32,
    preserve_layers: u32,
    relocations: Vec<GpuTileRelocation>,
}

/// Coalesces `next` on top of an unextracted `prev` allocation command so
/// back-to-back main-world resizes never discard pending tile relocations.
fn coalesce_atlas_alloc(
    prev: Option<AtlasAllocCommand>,
    next: AtlasAllocCommand,
) -> AtlasAllocCommand {
    let Some(old) = prev else {
        return next;
    };
    if old.layer_side != next.layer_side
        || old.format != next.format
        || old.tile_side != next.tile_side
        || old.mip_levels != next.mip_levels
    {
        return next;
    }
    let preserve_layers = old
        .preserve_layers
        .min(next.preserve_layers)
        .min(next.layer_count);
    let mut moved_from_old: HashMap<(u32, u32, u32), (u32, u32, u32)> =
        HashMap::with_capacity(old.relocations.len());
    for r in &old.relocations {
        moved_from_old.insert(
            (r.dst_layer, r.dst_tx, r.dst_ty),
            (r.src_layer, r.src_tx, r.src_ty),
        );
    }
    let mut final_relocs = Vec::with_capacity(old.relocations.len() + next.relocations.len());
    let mut overwritten_dsts: HashMap<(u32, u32, u32), ()> = HashMap::new();
    for r in next.relocations {
        let was_relocated = moved_from_old.remove(&(r.src_layer, r.src_tx, r.src_ty));
        let orig_src = was_relocated.unwrap_or((r.src_layer, r.src_tx, r.src_ty));
        if was_relocated.is_some() || orig_src.0 < old.preserve_layers {
            final_relocs.push(GpuTileRelocation {
                src_layer: orig_src.0,
                src_tx: orig_src.1,
                src_ty: orig_src.2,
                dst_layer: r.dst_layer,
                dst_tx: r.dst_tx,
                dst_ty: r.dst_ty,
            });
            overwritten_dsts.insert((r.dst_layer, r.dst_tx, r.dst_ty), ());
        }
    }
    for (dst, src) in moved_from_old {
        if dst.0 < next.layer_count && !overwritten_dsts.contains_key(&dst) {
            final_relocs.push(GpuTileRelocation {
                src_layer: src.0,
                src_tx: src.1,
                src_ty: src.2,
                dst_layer: dst.0,
                dst_tx: dst.1,
                dst_ty: dst.2,
            });
        }
    }
    AtlasAllocCommand {
        preserve_layers,
        relocations: final_relocs,
        ..next
    }
}

/// One subrect tile upload (6 Base mips or 8 Mid mips) batched into the
/// reusable staging buffer and copied via `copy_buffer_to_texture`.
/// Tagged with `(image_id, tile_slot)` so shrink/eviction/invalidation can
/// fence stale uploads BEFORE GPU relocations reuse the slot.
#[derive(Clone)]
struct GpuTileUpload {
    image_id: usize,
    tile_slot: u32,
    layer: u32,
    tx: u32,
    ty: u32,
    format: AtlasTileFormat,
    tile_side: u32,
    mip_levels: u32,
    mips: Vec<u8>,
}

/// Contiguous slice of dirty [`GpuBaseInstance`] entries written via `RenderQueue::write_buffer`.
#[derive(Clone)]
struct GpuInstancePatch {
    start_slot: u32,
    instances: Vec<GpuBaseInstance>,
}

/// Shared render-world acknowledgement state tracking pending GPU atlas
/// releases / shrinks so `session_stream` never reports `yielded: true` before
/// RenderApp drops the old `Texture2DArray`.
///
/// Tracks retiring VRAM bytes per issued GPU generation so concurrent Base +
/// Mid releases sum accurately and an older RenderApp frame never clears a
/// newer generation's still-retiring bytes.
#[derive(Clone, Default)]
struct AtlasGpuAck {
    has_render_app: Arc<AtomicBool>,
    applied_gen: Arc<AtomicU64>,
    retiring_allocs: Arc<Mutex<Vec<(u64, usize)>>>,
    staging_ring_bytes: Arc<AtomicUsize>,
}

/// Main-world bridge holding reserved render handles and queued GPU operations
/// for BOTH Tier-0 Base and Tier-1 Mid drained each frame during `ExtractSchedule`.
#[derive(Resource, Default)]
pub struct BaseAtlasRenderBridge {
    atlas_handle: Option<Handle<Image>>,
    mid_atlas_handle: Option<Handle<Image>>,
    instances_handle: Option<Handle<ShaderStorageBuffer>>,
    opaque_uniforms_handle: Option<Handle<ShaderStorageBuffer>>,
    masked_uniforms_handle: Option<Handle<ShaderStorageBuffer>>,
    opaque_material: Option<Handle<BaseBillboardMaterial>>,
    masked_material: Option<Handle<BaseBillboardMaterial>>,
    pending_uniforms: Option<BaseBillboardUniforms>,
    last_sent_uniforms: Option<BaseBillboardUniforms>,
    pending_atlas_alloc: Option<AtlasAllocCommand>,
    pending_atlas_release: bool,
    pending_tile_uploads: Vec<GpuTileUpload>,
    pending_mid_atlas_alloc: Option<AtlasAllocCommand>,
    pending_mid_atlas_release: bool,
    pending_mid_tile_uploads: Vec<GpuTileUpload>,
    pending_staging_release: bool,
    pending_instance_capacity: Option<u32>,
    pending_instance_patches: Vec<GpuInstancePatch>,
    issued_gpu_gen: u64,
    issued_release_gen: u64,
    gpu_ack: AtlasGpuAck,
}

impl BaseAtlasRenderBridge {
    fn queue_base_alloc(&mut self, cmd: AtlasAllocCommand, retiring_bytes: usize) {
        self.pending_atlas_release = false;
        self.pending_atlas_alloc = Some(coalesce_atlas_alloc(self.pending_atlas_alloc.take(), cmd));
        self.note_gpu_transition(retiring_bytes, retiring_bytes > 0);
    }

    fn queue_base_release(&mut self, retiring_bytes: usize) {
        self.pending_atlas_alloc = None;
        self.pending_tile_uploads.clear();
        self.pending_atlas_release = true;
        self.pending_staging_release = true;
        self.note_gpu_transition(retiring_bytes, true);
    }

    fn queue_mid_alloc(&mut self, cmd: AtlasAllocCommand, retiring_bytes: usize) {
        self.pending_mid_atlas_release = false;
        self.pending_mid_atlas_alloc = Some(coalesce_atlas_alloc(
            self.pending_mid_atlas_alloc.take(),
            cmd,
        ));
        self.note_gpu_transition(retiring_bytes, retiring_bytes > 0);
    }

    fn queue_mid_release(&mut self, retiring_bytes: usize) {
        self.pending_mid_atlas_alloc = None;
        self.pending_mid_tile_uploads.clear();
        self.pending_mid_atlas_release = true;
        self.pending_staging_release = true;
        self.note_gpu_transition(retiring_bytes, true);
    }

    pub fn queue_staging_release(&mut self) {
        self.pending_staging_release = true;
        self.note_gpu_transition(0, true);
    }

    pub fn has_pending_staging_release(&self) -> bool {
        self.pending_staging_release
    }

    fn note_gpu_transition(&mut self, retiring_bytes: usize, is_release: bool) {
        self.issued_gpu_gen = self.issued_gpu_gen.wrapping_add(1).max(1);
        if is_release {
            self.issued_release_gen = self.issued_gpu_gen;
        }
        if retiring_bytes > 0 && self.gpu_ack.has_render_app.load(AtomicOrdering::Acquire) {
            if let Ok(mut list) = self.gpu_ack.retiring_allocs.lock() {
                list.push((self.issued_gpu_gen, retiring_bytes));
            }
        }
    }

    /// True while a GPU atlas release/shrink is still awaiting execution in
    /// `RenderApp` (`false` in headless tests without `RenderApp`).
    pub fn has_pending_gpu_release(&self) -> bool {
        if !self.gpu_ack.has_render_app.load(AtomicOrdering::Acquire) {
            return false;
        }
        self.gpu_ack.applied_gen.load(AtomicOrdering::Acquire) < self.issued_release_gen
    }

    /// Retained GPU staging-ring buffer bytes currently live in `RenderApp`
    /// (`0` in headless tests without `RenderApp` or after yield/idle free).
    pub fn staging_ring_bytes(&self) -> usize {
        if !self.gpu_ack.has_render_app.load(AtomicOrdering::Acquire) {
            return 0;
        }
        self.gpu_ack
            .staging_ring_bytes
            .load(AtomicOrdering::Acquire)
    }

    /// Bytes of previously allocated atlas `Texture2DArray` memory still
    /// retiring in `RenderApp` (`0` once all release/shrink generations have run).
    pub fn retiring_vram_bytes(&self) -> usize {
        if !self.gpu_ack.has_render_app.load(AtomicOrdering::Acquire) {
            return 0;
        }
        let applied = self.gpu_ack.applied_gen.load(AtomicOrdering::Acquire);
        self.gpu_ack
            .retiring_allocs
            .lock()
            .map(|list| {
                list.iter()
                    .filter(|&&(gen, _)| gen > applied)
                    .map(|&(_, bytes)| bytes)
                    .fold(0usize, usize::saturating_add)
            })
            .unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn simulate_pending_gpu_release_for_test(&mut self, retiring_bytes: usize) {
        self.gpu_ack
            .has_render_app
            .store(true, AtomicOrdering::Release);
        self.note_gpu_transition(retiring_bytes, true);
    }

    #[cfg(test)]
    pub(crate) fn simulate_staging_ring_bytes_for_test(&self, bytes: usize) {
        self.gpu_ack
            .has_render_app
            .store(true, AtomicOrdering::Release);
        self.gpu_ack
            .staging_ring_bytes
            .store(bytes, AtomicOrdering::Release);
    }

    #[cfg(test)]
    pub(crate) fn simulate_render_app_ack_for_test(&self) {
        self.gpu_ack
            .staging_ring_bytes
            .store(0, AtomicOrdering::Release);
        self.gpu_ack
            .applied_gen
            .store(self.issued_gpu_gen, AtomicOrdering::Release);
        if let Ok(mut list) = self.gpu_ack.retiring_allocs.lock() {
            list.retain(|&(gen, _)| gen > self.issued_gpu_gen);
        }
    }

    /// Simulates one `RenderApp` extract+prepare pass: drops retained staging
    /// bytes ONLY if `pending_staging_release` was actually queued by main-world
    /// systems, then advances `applied_gen`.
    #[cfg(test)]
    pub(crate) fn simulate_render_app_step_for_test(&mut self) {
        if std::mem::take(&mut self.pending_staging_release) {
            self.gpu_ack
                .staging_ring_bytes
                .store(0, AtomicOrdering::Release);
        }
        self.gpu_ack
            .applied_gen
            .store(self.issued_gpu_gen, AtomicOrdering::Release);
        if let Ok(mut list) = self.gpu_ack.retiring_allocs.lock() {
            list.retain(|&(gen, _)| gen > self.issued_gpu_gen);
        }
    }
}

#[derive(Resource, Default)]
struct ExtractedBaseAtlasCommands {
    atlas_handle: Option<Handle<Image>>,
    mid_atlas_handle: Option<Handle<Image>>,
    instances_handle: Option<Handle<ShaderStorageBuffer>>,
    opaque_uniforms_handle: Option<Handle<ShaderStorageBuffer>>,
    masked_uniforms_handle: Option<Handle<ShaderStorageBuffer>>,
    uniforms: Option<BaseBillboardUniforms>,
    atlas_alloc: Option<AtlasAllocCommand>,
    atlas_release: bool,
    tile_uploads: Vec<GpuTileUpload>,
    mid_atlas_alloc: Option<AtlasAllocCommand>,
    mid_atlas_release: bool,
    mid_tile_uploads: Vec<GpuTileUpload>,
    staging_release: bool,
    instance_capacity: Option<u32>,
    instance_patches: Vec<GpuInstancePatch>,
    gpu_gen: u64,
    gpu_ack: Option<AtlasGpuAck>,
}

#[derive(Default)]
struct TierGpuTextureState {
    allocated_layer_side: u32,
    allocated_layers: u32,
    allocated_format: Option<AtlasTileFormat>,
    allocated_tile_side: u32,
    allocated_mip_levels: u32,
}

#[derive(Resource, Default)]
struct BaseAtlasGpuState {
    base: TierGpuTextureState,
    mid: TierGpuTextureState,
    allocated_instances: u32,
    staging_ring: [Option<(Buffer, u64)>; 2],
    staging_ring_cursor: usize,
    staging_bytes: Vec<u8>,
    idle_since: Option<Instant>,
}

impl BaseAtlasGpuState {
    fn staging_ring_total_bytes(&self) -> u64 {
        self.staging_ring
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(_, cap)| *cap))
            .sum()
    }

    fn clear_staging(&mut self) {
        self.staging_ring = [None, None];
        self.staging_bytes = Vec::new();
        self.idle_since = None;
    }

    fn enforce_staging_cap(&mut self, recently_used_slot: usize) {
        if self.staging_ring_total_bytes() <= STAGING_RING_MAX_RETAINED_BYTES {
            return;
        }
        // Drop the other slot first to keep the most recently used buffer if it fits.
        let other = (recently_used_slot + 1) % self.staging_ring.len();
        self.staging_ring[other] = None;
        if self.staging_ring_total_bytes() > STAGING_RING_MAX_RETAINED_BYTES {
            self.staging_ring[recently_used_slot] = None;
            self.staging_bytes = Vec::new();
        }
    }
}

/// Registers the instanced dual-tier (Base + Mid) billboard shaders, material,
/// and render-world upload pipeline.
pub struct BaseAtlasPlugin;

impl Plugin for BaseAtlasPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "base_billboard_common.wgsl");
        embedded_asset!(app, "base_billboard.wgsl");
        embedded_asset!(app, "base_billboard_prepass.wgsl");
        let has_render_app = app.get_sub_app_mut(RenderApp).is_some();
        let bridge = BaseAtlasRenderBridge::default();
        bridge
            .gpu_ack
            .has_render_app
            .store(has_render_app, AtomicOrdering::Release);
        app.add_plugins(MaterialPlugin::<BaseBillboardMaterial>::default())
            .init_resource::<BaseBillboardAtlas>()
            .insert_resource(bridge);

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<ExtractedBaseAtlasCommands>()
                .init_resource::<BaseAtlasGpuState>()
                .add_systems(ExtractSchedule, extract_base_atlas_commands)
                .edit_schedule(Render, schedule_base_atlas_uploads);
        }
    }
}

fn schedule_base_atlas_uploads(schedule: &mut Schedule) {
    schedule.add_systems(
        prepare_base_atlas_gpu
            .in_set(RenderSystems::PrepareAssets)
            .after(prepare_assets::<GpuImage>)
            .after(prepare_assets::<GpuShaderStorageBuffer>)
            // Solari compacts BLAS after mesh allocation. Keep atlas submission
            // ahead of compaction because wgpu 27 takes the pending writes and
            // command index locks in opposite orders in those operations.
            .before(allocate_and_free_meshes)
            .before(prepare_erased_assets::<MeshMaterial3d<BaseBillboardMaterial>>),
    );
}

fn extract_base_atlas_commands(
    mut main_world: ResMut<MainWorld>,
    mut extracted: ResMut<ExtractedBaseAtlasCommands>,
) {
    let Some(mut bridge) = main_world.get_resource_mut::<BaseAtlasRenderBridge>() else {
        return;
    };
    bridge
        .gpu_ack
        .has_render_app
        .store(true, AtomicOrdering::Release);
    extracted.atlas_handle = bridge.atlas_handle.clone();
    extracted.mid_atlas_handle = bridge.mid_atlas_handle.clone();
    extracted.instances_handle = bridge.instances_handle.clone();
    extracted.opaque_uniforms_handle = bridge.opaque_uniforms_handle.clone();
    extracted.masked_uniforms_handle = bridge.masked_uniforms_handle.clone();
    extracted.uniforms = bridge.pending_uniforms.take();
    extracted.atlas_alloc = bridge.pending_atlas_alloc.take();
    extracted.atlas_release = std::mem::take(&mut bridge.pending_atlas_release);
    extracted.tile_uploads.clear();
    extracted
        .tile_uploads
        .append(&mut bridge.pending_tile_uploads);
    extracted.mid_atlas_alloc = bridge.pending_mid_atlas_alloc.take();
    extracted.mid_atlas_release = std::mem::take(&mut bridge.pending_mid_atlas_release);
    extracted.mid_tile_uploads.clear();
    extracted
        .mid_tile_uploads
        .append(&mut bridge.pending_mid_tile_uploads);
    extracted.staging_release = std::mem::take(&mut bridge.pending_staging_release);
    extracted.instance_capacity = bridge.pending_instance_capacity.take();
    extracted.instance_patches.clear();
    extracted
        .instance_patches
        .append(&mut bridge.pending_instance_patches);
    extracted.gpu_gen = bridge.issued_gpu_gen;
    extracted.gpu_ack = Some(bridge.gpu_ack.clone());
}

fn create_atlas_texture(
    device: &RenderDevice,
    label: &'static str,
    layer_side: u32,
    layer_count: u32,
    mip_levels: u32,
    tile_format: AtlasTileFormat,
) -> (GpuImage, TextureFormat) {
    let format = tile_format.wgpu_format();
    let extent = Extent3d {
        width: layer_side,
        height: layer_side,
        depth_or_array_layers: layer_count.max(1),
    };
    let texture = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let texture_view = texture.create_view(&TextureViewDescriptor {
        label: Some(label),
        format: Some(format),
        dimension: Some(TextureViewDimension::D2Array),
        aspect: TextureAspect::All,
        base_mip_level: 0,
        mip_level_count: Some(mip_levels),
        base_array_layer: 0,
        array_layer_count: Some(layer_count.max(1)),
        usage: None,
    });
    let sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("billboard_atlas_aniso_sampler"),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: FilterMode::Linear,
        anisotropy_clamp: 4,
        ..default()
    });
    (
        GpuImage {
            texture,
            texture_view,
            texture_format: format,
            texture_view_format: None,
            sampler,
            size: extent,
            mip_level_count: mip_levels,
            had_data: true,
        },
        format,
    )
}

fn create_uniform_storage_buffer(
    device: &RenderDevice,
    queue: &RenderQueue,
    label: &'static str,
    initial: &BaseBillboardUniforms,
) -> GpuShaderStorageBuffer {
    let bytes = bytemuck::bytes_of(initial);
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes);
    GpuShaderStorageBuffer {
        buffer,
        had_data: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_tier_texture_gpu(
    atlas_id: AssetId<Image>,
    label: &'static str,
    dummy_side: u32,
    dummy_mips: u32,
    release: bool,
    alloc: Option<AtlasAllocCommand>,
    tier_state: &mut TierGpuTextureState,
    gpu_images: &mut RenderAssets<GpuImage>,
    render_device: &RenderDevice,
    shared_encoder: &mut Option<bevy::render::render_resource::CommandEncoder>,
) {
    if release {
        let (dummy, _) = create_atlas_texture(
            render_device,
            label,
            dummy_side,
            1,
            dummy_mips,
            AtlasTileFormat::Rgba8,
        );
        gpu_images.insert(atlas_id, dummy);
        tier_state.allocated_layer_side = dummy_side;
        tier_state.allocated_layers = 1;
        tier_state.allocated_format = Some(AtlasTileFormat::Rgba8);
        tier_state.allocated_tile_side = dummy_side;
        tier_state.allocated_mip_levels = dummy_mips;
    } else if let Some(spec) = alloc {
        let (new_gpu_image, _) = create_atlas_texture(
            render_device,
            label,
            spec.layer_side,
            spec.layer_count,
            spec.mip_levels,
            spec.format,
        );
        let copy_layers = spec
            .preserve_layers
            .min(tier_state.allocated_layers)
            .min(spec.layer_count);
        let has_relocations = !spec.relocations.is_empty();
        if (copy_layers > 0 || has_relocations)
            && tier_state.allocated_layer_side == spec.layer_side
            && tier_state.allocated_format == Some(spec.format)
            && tier_state.allocated_mip_levels == spec.mip_levels
        {
            if let Some(old_gpu_image) = gpu_images.get(atlas_id) {
                let encoder = shared_encoder
                    .get_or_insert_with(|| render_device.create_command_encoder(&default()));
                if copy_layers > 0 {
                    for mip in 0..spec.mip_levels {
                        let mip_side = spec.layer_side >> mip;
                        encoder.copy_texture_to_texture(
                            TexelCopyTextureInfo {
                                texture: &old_gpu_image.texture,
                                mip_level: mip,
                                origin: Origin3d::ZERO,
                                aspect: TextureAspect::All,
                            },
                            TexelCopyTextureInfo {
                                texture: &new_gpu_image.texture,
                                mip_level: mip,
                                origin: Origin3d::ZERO,
                                aspect: TextureAspect::All,
                            },
                            Extent3d {
                                width: mip_side,
                                height: mip_side,
                                depth_or_array_layers: copy_layers,
                            },
                        );
                    }
                }
                for reloc in &spec.relocations {
                    if reloc.src_layer >= tier_state.allocated_layers
                        || reloc.dst_layer >= spec.layer_count
                    {
                        continue;
                    }
                    for mip in 0..spec.mip_levels {
                        let mip_side = spec.tile_side >> mip;
                        encoder.copy_texture_to_texture(
                            TexelCopyTextureInfo {
                                texture: &old_gpu_image.texture,
                                mip_level: mip,
                                origin: Origin3d {
                                    x: reloc.src_tx * mip_side,
                                    y: reloc.src_ty * mip_side,
                                    z: reloc.src_layer,
                                },
                                aspect: TextureAspect::All,
                            },
                            TexelCopyTextureInfo {
                                texture: &new_gpu_image.texture,
                                mip_level: mip,
                                origin: Origin3d {
                                    x: reloc.dst_tx * mip_side,
                                    y: reloc.dst_ty * mip_side,
                                    z: reloc.dst_layer,
                                },
                                aspect: TextureAspect::All,
                            },
                            Extent3d {
                                width: mip_side,
                                height: mip_side,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
            }
        }
        gpu_images.insert(atlas_id, new_gpu_image);
        tier_state.allocated_layer_side = spec.layer_side;
        tier_state.allocated_layers = spec.layer_count;
        tier_state.allocated_format = Some(spec.format);
        tier_state.allocated_tile_side = spec.tile_side;
        tier_state.allocated_mip_levels = spec.mip_levels;
    } else if gpu_images.get(atlas_id).is_none() {
        let (dummy, _) = create_atlas_texture(
            render_device,
            label,
            dummy_side,
            1,
            dummy_mips,
            AtlasTileFormat::Rgba8,
        );
        gpu_images.insert(atlas_id, dummy);
        tier_state.allocated_layer_side = dummy_side;
        tier_state.allocated_layers = 1;
        tier_state.allocated_format = Some(AtlasTileFormat::Rgba8);
        tier_state.allocated_tile_side = dummy_side;
        tier_state.allocated_mip_levels = dummy_mips;
    }
}

#[derive(Clone, Copy)]
struct StagedMipCopy {
    target_is_mid: bool,
    buf_offset: u64,
    padded_bpr: u32,
    rows: u32,
    mip: u32,
    tx: u32,
    ty: u32,
    layer: u32,
    mip_side: u32,
}

fn pack_tier_uploads(
    uploads: &mut Vec<GpuTileUpload>,
    target_is_mid: bool,
    tier_state: &TierGpuTextureState,
    gpu_image: &GpuImage,
    staging_bytes: &mut Vec<u8>,
    copies: &mut Vec<StagedMipCopy>,
) {
    const ROW_ALIGN: usize = 256;
    const OFFSET_ALIGN: usize = 512;
    let max_layers = gpu_image.size.depth_or_array_layers;
    let layer_side = gpu_image.size.width;

    for upload in uploads.drain(..) {
        debug_assert_eq!(
            Some(upload.format),
            tier_state.allocated_format,
            "atlas tile upload format mismatch (mid={target_is_mid})"
        );
        debug_assert!(
            upload.layer < max_layers,
            "atlas tile upload layer {} out of range ({max_layers})",
            upload.layer
        );
        if upload.layer >= max_layers
            || Some(upload.format) != tier_state.allocated_format
            || upload.tile_side != tier_state.allocated_tile_side
            || upload.mip_levels != tier_state.allocated_mip_levels
        {
            continue;
        }
        if (upload.tx + 1) * upload.tile_side > layer_side
            || (upload.ty + 1) * upload.tile_side > layer_side
        {
            debug_assert!(false, "atlas tile upload subrect out of layer bounds");
            continue;
        }
        for mip in 0..upload.mip_levels {
            let mip_side = upload.tile_side >> mip;
            let (offset, len) = if target_is_mid {
                mid_tile_mip_byte_range(mip, upload.format == AtlasTileFormat::Bc7)
            } else {
                base_tile_mip_byte_range(mip, upload.format == AtlasTileFormat::Bc1)
            };
            debug_assert!(
                offset + len <= upload.mips.len(),
                "atlas tile upload buffer truncated at mip {mip}"
            );
            if offset + len > upload.mips.len() {
                break;
            }
            let raw_bpr = upload.format.row_bytes(mip_side);
            let rows = upload.format.row_count(mip_side);
            let padded_bpr = raw_bpr.next_multiple_of(ROW_ALIGN);
            let aligned_offset = staging_bytes.len().next_multiple_of(OFFSET_ALIGN);
            staging_bytes.resize(aligned_offset, 0);
            let src = &upload.mips[offset..offset + len];
            if padded_bpr == raw_bpr {
                staging_bytes.extend_from_slice(src);
            } else {
                let pad = padded_bpr - raw_bpr;
                for row in 0..rows {
                    let start = row * raw_bpr;
                    staging_bytes.extend_from_slice(&src[start..start + raw_bpr]);
                    let new_len = staging_bytes.len() + pad;
                    staging_bytes.resize(new_len, 0);
                }
            }
            copies.push(StagedMipCopy {
                target_is_mid,
                buf_offset: aligned_offset as u64,
                padded_bpr: padded_bpr as u32,
                rows: rows as u32,
                mip,
                tx: upload.tx,
                ty: upload.ty,
                layer: upload.layer,
                mip_side,
            });
        }
    }
}

fn prepare_base_atlas_gpu(
    mut extracted: ResMut<ExtractedBaseAtlasCommands>,
    mut gpu_state: ResMut<BaseAtlasGpuState>,
    mut gpu_images: ResMut<RenderAssets<GpuImage>>,
    mut gpu_buffers: ResMut<RenderAssets<GpuShaderStorageBuffer>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let Some(atlas_handle) = extracted.atlas_handle.as_ref() else {
        return;
    };
    let Some(mid_atlas_handle) = extracted.mid_atlas_handle.as_ref() else {
        return;
    };
    let Some(instances_handle) = extracted.instances_handle.as_ref() else {
        return;
    };
    let atlas_id = atlas_handle.id();
    let mid_atlas_id = mid_atlas_handle.id();
    let instances_id = instances_handle.id();

    if let Some(opaque_uniforms_handle) = extracted.opaque_uniforms_handle.as_ref() {
        let id = opaque_uniforms_handle.id();
        if gpu_buffers.get(id).is_none() {
            let initial = extracted.uniforms.unwrap_or_default();
            gpu_buffers.insert(
                id,
                create_uniform_storage_buffer(
                    &render_device,
                    &render_queue,
                    "base_billboard_opaque_uniforms",
                    &initial,
                ),
            );
        } else if let (Some(uniforms), Some(buf)) = (extracted.uniforms, gpu_buffers.get(id)) {
            render_queue.write_buffer(&buf.buffer, 0, bytemuck::bytes_of(&uniforms));
        }
    }
    if let Some(masked_uniforms_handle) = extracted.masked_uniforms_handle.as_ref() {
        let id = masked_uniforms_handle.id();
        let make_masked = |mut u: BaseBillboardUniforms| {
            u.pass_params[0] = 1.0;
            u
        };
        if gpu_buffers.get(id).is_none() {
            let initial = make_masked(extracted.uniforms.unwrap_or_default());
            gpu_buffers.insert(
                id,
                create_uniform_storage_buffer(
                    &render_device,
                    &render_queue,
                    "base_billboard_masked_uniforms",
                    &initial,
                ),
            );
        } else if let (Some(uniforms), Some(buf)) = (extracted.uniforms, gpu_buffers.get(id)) {
            let masked = make_masked(uniforms);
            render_queue.write_buffer(&buf.buffer, 0, bytemuck::bytes_of(&masked));
        }
    }

    let mut shared_encoder = None;
    let released_any = extracted.atlas_release || extracted.mid_atlas_release;

    prepare_tier_texture_gpu(
        atlas_id,
        "base_billboard_atlas",
        4,
        1,
        extracted.atlas_release,
        extracted.atlas_alloc.take(),
        &mut gpu_state.base,
        &mut gpu_images,
        &render_device,
        &mut shared_encoder,
    );
    prepare_tier_texture_gpu(
        mid_atlas_id,
        "mid_billboard_atlas",
        4,
        1,
        extracted.mid_atlas_release,
        extracted.mid_atlas_alloc.take(),
        &mut gpu_state.mid,
        &mut gpu_images,
        &render_device,
        &mut shared_encoder,
    );

    let free_staging_after_submit = released_any || extracted.staging_release;
    let mut used_staging_slot: Option<usize> = None;

    if free_staging_after_submit
        && extracted.tile_uploads.is_empty()
        && extracted.mid_tile_uploads.is_empty()
    {
        gpu_state.clear_staging();
    }

    if !extracted.tile_uploads.is_empty() || !extracted.mid_tile_uploads.is_empty() {
        gpu_state.idle_since = None;
        let base_est = extracted.tile_uploads.len()
            * if gpu_state.base.allocated_format == Some(AtlasTileFormat::Bc1) {
                16 * 1024
            } else {
                100 * 1024
            };
        let mid_est = extracted.mid_tile_uploads.len()
            * if gpu_state.mid.allocated_format == Some(AtlasTileFormat::Bc7) {
                384 * 1024
            } else {
                1500 * 1024
            };
        let est_bytes = base_est.saturating_add(mid_est);
        let state = &mut *gpu_state;
        state.staging_bytes.clear();
        if state.staging_bytes.capacity() < est_bytes {
            state.staging_bytes.reserve(est_bytes);
        }
        let mut copies: Vec<StagedMipCopy> = Vec::with_capacity(
            extracted.tile_uploads.len() * BASE_TILE_MIP_LEVELS as usize
                + extracted.mid_tile_uploads.len() * MID_TILE_MIP_LEVELS as usize,
        );
        if !extracted.tile_uploads.is_empty() {
            if let Some(gpu_image) = gpu_images.get(atlas_id) {
                pack_tier_uploads(
                    &mut extracted.tile_uploads,
                    false,
                    &state.base,
                    gpu_image,
                    &mut state.staging_bytes,
                    &mut copies,
                );
            } else {
                extracted.tile_uploads.clear();
            }
        }
        if !extracted.mid_tile_uploads.is_empty() {
            if let Some(gpu_image) = gpu_images.get(mid_atlas_id) {
                pack_tier_uploads(
                    &mut extracted.mid_tile_uploads,
                    true,
                    &state.mid,
                    gpu_image,
                    &mut state.staging_bytes,
                    &mut copies,
                );
            } else {
                extracted.mid_tile_uploads.clear();
            }
        }

        if !copies.is_empty() && !gpu_state.staging_bytes.is_empty() {
            let needed = gpu_state.staging_bytes.len() as u64;
            let slot = gpu_state.staging_ring_cursor % gpu_state.staging_ring.len();
            gpu_state.staging_ring_cursor = gpu_state.staging_ring_cursor.wrapping_add(1);
            used_staging_slot = Some(slot);
            let need_realloc = gpu_state.staging_ring[slot]
                .as_ref()
                .is_none_or(|(_, cap)| *cap < needed);
            if need_realloc {
                let cap = needed.next_power_of_two().max(64 * 1024);
                let buf = render_device.create_buffer(&BufferDescriptor {
                    label: Some("billboard_atlas_tile_staging"),
                    size: cap,
                    usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                gpu_state.staging_ring[slot] = Some((buf, cap));
            }
            if let Some((staging_buf, _)) = gpu_state.staging_ring[slot].as_ref() {
                render_queue.write_buffer(staging_buf, 0, &gpu_state.staging_bytes);
                let encoder = shared_encoder
                    .get_or_insert_with(|| render_device.create_command_encoder(&default()));
                for copy in copies {
                    let target_id = if copy.target_is_mid {
                        mid_atlas_id
                    } else {
                        atlas_id
                    };
                    let Some(gpu_image) = gpu_images.get(target_id) else {
                        continue;
                    };
                    encoder.copy_buffer_to_texture(
                        TexelCopyBufferInfo {
                            buffer: staging_buf,
                            layout: TexelCopyBufferLayout {
                                offset: copy.buf_offset,
                                bytes_per_row: Some(copy.padded_bpr),
                                rows_per_image: Some(copy.rows),
                            },
                        },
                        TexelCopyTextureInfo {
                            texture: &gpu_image.texture,
                            mip_level: copy.mip,
                            origin: Origin3d {
                                x: copy.tx * copy.mip_side,
                                y: copy.ty * copy.mip_side,
                                z: copy.layer,
                            },
                            aspect: TextureAspect::All,
                        },
                        Extent3d {
                            width: copy.mip_side,
                            height: copy.mip_side,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }
    } else if gpu_state.staging_ring.iter().any(Option::is_some)
        || !gpu_state.staging_bytes.is_empty()
    {
        let idle_since = *gpu_state.idle_since.get_or_insert_with(Instant::now);
        if idle_since.elapsed() >= STAGING_RING_IDLE_RETENTION {
            gpu_state.clear_staging();
        }
    }

    let stride = std::mem::size_of::<GpuBaseInstance>() as u64;
    if let Some(requested_cap) = extracted.instance_capacity {
        let cap = requested_cap.max(1);
        if cap != gpu_state.allocated_instances || gpu_buffers.get(instances_id).is_none() {
            let new_buf = render_device.create_buffer(&BufferDescriptor {
                label: Some("base_billboard_instances"),
                size: u64::from(cap) * stride,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let copy_count = gpu_state.allocated_instances.min(cap);
            if copy_count > 0 {
                if let Some(old_buf) = gpu_buffers.get(instances_id) {
                    let encoder = shared_encoder
                        .get_or_insert_with(|| render_device.create_command_encoder(&default()));
                    encoder.copy_buffer_to_buffer(
                        &old_buf.buffer,
                        0,
                        &new_buf,
                        0,
                        u64::from(copy_count) * stride,
                    );
                }
            }
            gpu_buffers.insert(
                instances_id,
                GpuShaderStorageBuffer {
                    buffer: new_buf,
                    had_data: true,
                },
            );
            gpu_state.allocated_instances = cap;
        }
    } else if gpu_buffers.get(instances_id).is_none() {
        let dummy_buf = render_device.create_buffer(&BufferDescriptor {
            label: Some("base_billboard_instances_dummy"),
            size: stride,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let zero_inst = GpuBaseInstance::default();
        render_queue.write_buffer(&dummy_buf, 0, bytemuck::bytes_of(&zero_inst));
        gpu_buffers.insert(
            instances_id,
            GpuShaderStorageBuffer {
                buffer: dummy_buf,
                had_data: true,
            },
        );
        gpu_state.allocated_instances = 1;
    }

    if let Some(encoder) = shared_encoder {
        render_queue.submit([encoder.finish()]);
    }

    if free_staging_after_submit {
        gpu_state.clear_staging();
    } else if let Some(slot) = used_staging_slot {
        gpu_state.enforce_staging_cap(slot);
    }

    if !extracted.instance_patches.is_empty() {
        if let Some(gpu_buf) = gpu_buffers.get(instances_id) {
            let cap = gpu_state.allocated_instances;
            for patch in extracted.instance_patches.drain(..) {
                if patch.start_slot >= cap {
                    continue;
                }
                let max_len = (cap - patch.start_slot) as usize;
                let count = patch.instances.len().min(max_len);
                if count == 0 {
                    continue;
                }
                let offset = u64::from(patch.start_slot) * stride;
                let bytes = bytemuck::cast_slice(&patch.instances[..count]);
                render_queue.write_buffer(&gpu_buf.buffer, offset, bytes);
            }
        }
    }

    if let Some(ack) = extracted.gpu_ack.as_ref() {
        ack.staging_ring_bytes.store(
            gpu_state.staging_ring_total_bytes().min(usize::MAX as u64) as usize,
            AtomicOrdering::Release,
        );
        ack.applied_gen
            .store(extracted.gpu_gen, AtomicOrdering::Release);
        if let Ok(mut list) = ack.retiring_allocs.lock() {
            list.retain(|&(gen, _)| gen > extracted.gpu_gen);
        }
    }
}

/// Spawns two invisible 1-quad `NoFrustumCulling` warm-up entities (opaque +
/// alpha-masked [`BaseBillboardMaterial`]) using the exact atlas chunk vertex
/// layout (including `ATTRIBUTE_UV_1`), ensuring both forward and prepass atlas
/// pipelines compile before `PointCloud` markers are ever hidden.
///
/// Uses the `INVALID_TILE_SLOT` sentinel (`uv_b.x = -1.0`) so both shaders
/// clip-collapse the warm-up quad before indexing `instances[]` — never drawing
/// live billboard `#0` a second time.
pub fn spawn_atlas_pipeline_warmup(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    images: &Assets<Image>,
    buffers: &Assets<ShaderStorageBuffer>,
    materials: &mut Assets<BaseBillboardMaterial>,
    bridge: &mut BaseAtlasRenderBridge,
) -> (Entity, Entity) {
    let (opaque_mat, masked_mat) =
        BaseBillboardAtlas::ensure_assets(bridge, images, buffers, materials);
    let mesh = meshes.add(build_static_chunk_mesh(&[], &[INVALID_TILE_SLOT]));
    let opaque = commands
        .spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(opaque_mat),
            Transform::IDENTITY,
            Visibility::Visible,
            NoFrustumCulling,
            NotShadowCaster,
            Name::new("atlas opaque pipeline warmup"),
        ))
        .id();
    let masked = commands
        .spawn((
            Mesh3d(mesh),
            MeshMaterial3d(masked_mat),
            Transform::IDENTITY,
            Visibility::Visible,
            NoFrustumCulling,
            NotShadowCaster,
            Name::new("atlas masked pipeline warmup"),
        ))
        .id();
    (opaque, masked)
}

/// Static spatial chunk owning an opaque and a lazily shown alpha-masked mesh
/// entity.
struct BaseChunk {
    opaque_entity: Entity,
    masked_entity: Entity,
    mesh: Handle<Mesh>,
    slot_indices: Vec<u32>,
    min: Vec3,
    max: Vec3,
    alpha_tiled_count: u32,
}

/// Outcome of [`BaseBillboardAtlas::prepare_mid_slot_headroom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MidHeadroomResult {
    /// Free slot exists, image is already Mid-resident, growth succeeded, or
    /// atlas is already at `mid_max_layers_cap`.
    Ready,
    /// Growth needs Hero to trim transient `old + next` headroom; caller
    /// should retain the staged tile at the front of its queue and retry next
    /// frame.
    WaitForHeroTrim,
    /// Hero could not free growth headroom after the wait budget; caller
    /// should fall back to `allow_grow = false` eviction against an evaluated
    /// Mid victim instead of re-attempting growth.
    WaitExhaustedUseEviction,
}

/// Result of attempting to install one Tier-1 Mid tile into the GPU atlas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MidInstallOutcome {
    /// Tile installed (optionally evicting an existing Mid tile id).
    Installed { evicted: Option<usize> },
    /// Normal demand-driven Mid growth needs Hero to trim transient
    /// `old_mid_vram + next_mid_vram` headroom so peak VRAM never overshoots
    /// `total_budget_bytes`. Returns the decoded tile so callers retain it at
    /// the front of their staged queue and retry next frame without re-decoding.
    WaitingForGrowthHeadroom(Box<EncodedMidTile>),
    /// Tile was rejected (invalid payload, Mid disabled, or full without
    /// eligible eviction / growth permission).
    Rejected,
}

/// Result of enforcing Base + Mid VRAM budgets across one frame.
#[derive(Debug, Default)]
pub struct AtlasBudgetEnforcement {
    /// Image IDs whose Base tile was evicted (may still have Mid or Hero).
    pub evicted_base: Vec<usize>,
    /// Image IDs whose Mid tile was evicted (may still have Base or Hero).
    pub evicted_mid: Vec<usize>,
    /// True when Base layers grew (callers should requeue missing Base tiles).
    pub base_grew: bool,
    /// True when Mid max capacity grew or Mid transitioned disabled -> enabled.
    pub mid_grew: bool,
}

/// Pure data-oriented SoA state for the unified GPU-instanced dual-tier
/// (Tier-0 Base 128px + Tier-1 Mid 512px) billboard field.
#[derive(Resource)]
pub struct BaseBillboardAtlas {
    /// Device limits & format synced once from [`BillboardTextureEncoding`].
    use_bc1: bool,
    layer_side: u32,
    tiles_per_axis: u32,
    max_device_layers: u32,

    /// Tier-1 Mid format & layer geometry (`4096^2` BC7 = 64 tiles/layer,
    /// `2048^2` RGBA8 = 16 tiles/layer — uniform 21.33 MiB/layer granularity).
    mid_use_bc7: bool,
    mid_layer_side: u32,
    mid_tiles_per_axis: u32,

    /// Currently allocated Tier-0 Base layers on GPU (`0` when released).
    allocated_layers: u32,
    /// Currently allocated Tier-1 Mid layers on GPU (grows on demand from `0`).
    mid_allocated_layers: u32,
    /// Current budget-allowed Tier-1 Mid layer ceiling (updated by
    /// `enforce_budget_tiered` / `rebuild_for_points`).
    mid_max_layers_cap: u32,
    /// Instance buffer capacity on the GPU.
    allocated_instance_capacity: u32,
    /// Last applied world size (used for chunk AABBs & picking).
    world_size: f32,
    /// Active visibility flag (false while Gaussian splats are active).
    active: bool,
    /// Linear-light brightness multiplier applied to instances tagged with
    /// [`BASE_FLAG_SCORE_DIMMED`] (`1.0` when score highlighting is inactive).
    score_dim_factor: f32,

    // --- Live slider resize debounce state ---
    last_applied_budget_bytes: Option<usize>,
    last_applied_hero_side_cap: u32,
    last_applied_was_override: bool,
    pending_budget_change: Option<(usize, f64)>,
    /// Temporary reservation (`next_step_layers * mid_bytes_per_layer`) while
    /// Mid waits 1 frame for Hero to trim headroom before growing without
    /// transiently exceeding `total_budget_bytes`.
    mid_growth_pending_bytes: usize,
    mid_growth_wait_frames: u8,

    // --- Flat SoA point arrays (indexed by dense slot `0..len`) ---
    image_ids: Vec<usize>,
    id_to_slot: HashMap<usize, u32>,
    chunk_of_slot: Vec<u32>,
    visual_hashes: Vec<u64>,
    layout_scales: Vec<f32>,
    hover_growths: Vec<f32>,
    /// Bit 0 = Base tile has alpha, Bit 1 = Mid tile has alpha. Unified
    /// `BASE_FLAG_HAS_ALPHA` stays set whenever either bit is non-zero so a
    /// billboard never jumps pipelines across `Base <-> Mid`.
    slot_alpha_mask: Vec<u8>,
    /// Assigned Tier-0 Base atlas tile slot (`INVALID_TILE_SLOT` if absent).
    tile_slots: Vec<u32>,
    /// Assigned Tier-1 Mid atlas tile slot (`INVALID_TILE_SLOT` if absent).
    mid_tile_slots: Vec<u32>,
    /// Exact mirror of the GPU `array<GpuBaseInstance>` buffer.
    gpu_instances: Vec<GpuBaseInstance>,

    // --- O(1) Tier-0 Base atlas tile free-list allocator ---
    /// Reverse lookup `tile_slot -> instance_slot` (`INVALID_TILE_SLOT` when free).
    tile_owner: Vec<u32>,
    free_tile_slots: Vec<u32>,
    resident_tile_count: usize,

    // --- O(1) Tier-1 Mid atlas tile free-list allocator ---
    mid_tile_owner: Vec<u32>,
    mid_free_tile_slots: Vec<u32>,
    mid_resident_tile_count: usize,

    // --- Deduplicated dirty instance tracking ---
    dirty_slots: Vec<u32>,
    dirty_bits: Vec<u64>,
    /// Slots whose `center_and_scale` changed this frame (need `prev_center_and_scale`
    /// advanced after uploading this frame's motion patch).
    moved_this_frame: Vec<u32>,
    moved_bits: Vec<u64>,
    /// Slots that moved on the previous frame (must upload one settle patch with
    /// `prev == curr` so motion vectors drop to zero on the frame they stop).
    moved_last_frame: Vec<u32>,

    // --- Static spatial chunks ---
    chunks: Vec<BaseChunk>,
    /// Mirrors `HeroSurfaceReadinessBridge::atlas_pipeline_ready()`. While
    /// `false`, live `BaseAtlasChunkEntity` entities stay `Visibility::Hidden`
    /// so live atlas tiles never draw over still-visible `PointCloud` cubes
    /// during initial warm-up or after a pipeline-generation reset.
    pipeline_ready: bool,
    /// Previous frame camera state for motion-vector prepass consistency.
    prev_camera: Option<(Vec3, Vec3, Vec3, f32, f32)>,
}

impl Default for BaseBillboardAtlas {
    fn default() -> Self {
        Self {
            use_bc1: true,
            layer_side: PREFERRED_ATLAS_LAYER_SIDE,
            tiles_per_axis: PREFERRED_ATLAS_LAYER_SIDE / BASE_TILE_SIDE,
            max_device_layers: 256,
            mid_use_bc7: true,
            mid_layer_side: PREFERRED_MID_LAYER_SIDE_BC7,
            mid_tiles_per_axis: PREFERRED_MID_LAYER_SIDE_BC7 / MID_TILE_SIDE,
            allocated_layers: 0,
            mid_allocated_layers: 0,
            mid_max_layers_cap: 0,
            allocated_instance_capacity: 0,
            world_size: 1.0,
            active: true,
            score_dim_factor: 1.0,
            last_applied_budget_bytes: None,
            last_applied_hero_side_cap: 0,
            last_applied_was_override: false,
            pending_budget_change: None,
            mid_growth_pending_bytes: 0,
            mid_growth_wait_frames: 0,
            image_ids: Vec::new(),
            id_to_slot: HashMap::new(),
            chunk_of_slot: Vec::new(),
            visual_hashes: Vec::new(),
            layout_scales: Vec::new(),
            hover_growths: Vec::new(),
            slot_alpha_mask: Vec::new(),
            tile_slots: Vec::new(),
            mid_tile_slots: Vec::new(),
            gpu_instances: Vec::new(),
            tile_owner: Vec::new(),
            free_tile_slots: Vec::new(),
            resident_tile_count: 0,
            mid_tile_owner: Vec::new(),
            mid_free_tile_slots: Vec::new(),
            mid_resident_tile_count: 0,
            dirty_slots: Vec::new(),
            dirty_bits: Vec::new(),
            moved_this_frame: Vec::new(),
            moved_bits: Vec::new(),
            moved_last_frame: Vec::new(),
            chunks: Vec::new(),
            pipeline_ready: true,
            prev_camera: None,
        }
    }
}

impl BaseBillboardAtlas {
    pub fn set_pipeline_ready_flag(&mut self, ready: bool) {
        self.pipeline_ready = ready;
    }

    /// Keeps live `BaseAtlasChunkEntity` visibility atomically aligned with
    /// `atlas_pipeline_ready`: hidden while pipelines warm up or recompile
    /// (warm-up sentinel entities lack `BaseAtlasChunkEntity` and remain
    /// `Visibility::Visible`), and revealed on the exact frame `PointCloud`
    /// hides atlas-covered markers.
    pub fn sync_chunk_visibility_for_pipeline(
        &mut self,
        ready: bool,
        chunk_vis: &mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>,
    ) {
        self.pipeline_ready = ready;
        for chunk in &self.chunks {
            let opaque_vis = if ready {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
            if let Ok(mut vis) = chunk_vis.get_mut(chunk.opaque_entity) {
                vis.set_if_neq(opaque_vis);
            }
            let masked_vis = if ready && chunk.alpha_tiled_count > 0 {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
            if let Ok(mut vis) = chunk_vis.get_mut(chunk.masked_entity) {
                vis.set_if_neq(masked_vis);
            }
        }
    }
    pub fn configure_device(&mut self, encoding: BillboardTextureEncoding, max_array_layers: u32) {
        self.use_bc1 = encoding.format == BillboardTextureFormat::Bc7;
        self.mid_use_bc7 = encoding.format == BillboardTextureFormat::Bc7;
        let max_dim = encoding.max_texture_side.max(BASE_TILE_SIDE);
        let layer_side =
            (PREFERRED_ATLAS_LAYER_SIDE.min(max_dim) / BASE_TILE_SIDE).max(1) * BASE_TILE_SIDE;
        self.layer_side = layer_side;
        self.tiles_per_axis = layer_side / BASE_TILE_SIDE;

        let mid_pref = if self.mid_use_bc7 {
            PREFERRED_MID_LAYER_SIDE_BC7
        } else {
            PREFERRED_MID_LAYER_SIDE_RGBA8
        };
        let mid_max_dim = encoding.max_texture_side.max(MID_TILE_SIDE);
        let mid_layer_side = (mid_pref.min(mid_max_dim) / MID_TILE_SIDE).max(1) * MID_TILE_SIDE;
        self.mid_layer_side = mid_layer_side;
        self.mid_tiles_per_axis = mid_layer_side / MID_TILE_SIDE;
        self.max_device_layers = max_array_layers.clamp(1, 2048);
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn is_base_usable(&self) -> bool {
        self.active && self.tile_capacity() > 0
    }

    pub fn use_bc1(&self) -> bool {
        self.use_bc1
    }

    pub fn mid_use_bc7(&self) -> bool {
        self.mid_use_bc7
    }

    pub fn tiles_per_layer(&self) -> u32 {
        self.tiles_per_axis * self.tiles_per_axis
    }

    pub fn mid_tiles_per_layer(&self) -> u32 {
        self.mid_tiles_per_axis * self.mid_tiles_per_axis
    }

    pub fn bytes_per_tile(&self) -> usize {
        if self.use_bc1 {
            BASE_TILE_BC1_BYTES
        } else {
            BASE_TILE_RGBA8_BYTES
        }
    }

    pub fn mid_bytes_per_tile(&self) -> usize {
        if self.mid_use_bc7 {
            MID_TILE_BC7_BYTES
        } else {
            MID_TILE_RGBA8_BYTES
        }
    }

    pub fn bytes_per_layer(&self) -> usize {
        self.tiles_per_layer() as usize * self.bytes_per_tile()
    }

    pub fn mid_bytes_per_layer(&self) -> usize {
        self.mid_tiles_per_layer() as usize * self.mid_bytes_per_tile()
    }

    #[inline]
    fn base_tile_format(&self) -> AtlasTileFormat {
        if self.use_bc1 {
            AtlasTileFormat::Bc1
        } else {
            AtlasTileFormat::Rgba8
        }
    }

    #[inline]
    fn mid_tile_format(&self) -> AtlasTileFormat {
        if self.mid_use_bc7 {
            AtlasTileFormat::Bc7
        } else {
            AtlasTileFormat::Rgba8
        }
    }

    /// Maximum VRAM budget the Tier-0 base atlas may claim out of `total_budget_bytes`.
    pub fn max_layers_for_budget(&self, total_budget_bytes: usize) -> u32 {
        partition_tier_vram_budgets(
            total_budget_bytes,
            usize::MAX / 2,
            0,
            true,
            self.tiles_per_layer(),
            self.bytes_per_layer(),
            self.max_device_layers,
            0,
            self.mid_use_bc7,
            self.mid_tiles_per_layer(),
            self.mid_bytes_per_layer(),
            self.max_device_layers,
            0,
            0,
        )
        .base_max_layers
    }

    /// Single authoritative 3-tier VRAM budget partition for the current atlas
    /// configuration and live GPU allocations.
    pub(crate) fn partition_budgets(
        &self,
        total_budget_bytes: usize,
        point_count: usize,
        effective_hero_side_cap: u32,
    ) -> TierVramPartition {
        let inst_bytes =
            self.allocated_instance_capacity as usize * std::mem::size_of::<GpuBaseInstance>();
        let mid_reserved_bytes = self
            .mid_allocated_vram_bytes()
            .max(self.mid_growth_pending_bytes);
        partition_tier_vram_budgets(
            total_budget_bytes,
            point_count,
            effective_hero_side_cap,
            self.active,
            self.tiles_per_layer(),
            self.bytes_per_layer(),
            self.max_device_layers,
            self.base_allocated_vram_bytes(),
            self.mid_use_bc7,
            self.mid_tiles_per_layer(),
            self.mid_bytes_per_layer(),
            self.max_device_layers,
            mid_reserved_bytes,
            inst_bytes,
        )
    }

    /// Returns the total texture VRAM budget that Hero should partition against
    /// on the current frame. Mirrors the live 450 ms slider debounce applied to
    /// Base and Mid so dragging the slider shrinks all three tiers together
    /// instead of evicting Hero down to 0 and reloading 450 ms later, while
    /// immediately honoring GPU yield (`0`), session policy overrides, and
    /// `max_texture_side` changes.
    pub fn effective_total_budget_bytes(
        &self,
        raw_total_budget_bytes: usize,
        effective_hero_side_cap: u32,
        immediate_override: bool,
    ) -> usize {
        if !self.active
            || self.gpu_instances.is_empty()
            || immediate_override
            || self.last_applied_was_override
            || raw_total_budget_bytes == 0
            || effective_hero_side_cap != self.last_applied_hero_side_cap
        {
            return raw_total_budget_bytes;
        }
        if self.pending_budget_change.is_some() {
            return self
                .last_applied_budget_bytes
                .unwrap_or(raw_total_budget_bytes);
        }
        raw_total_budget_bytes
    }

    pub fn clear_mid_growth_wait(&mut self) {
        self.mid_growth_pending_bytes = 0;
        self.mid_growth_wait_frames = 0;
    }

    #[cfg(test)]
    pub fn mid_growth_pending_bytes(&self) -> usize {
        self.mid_growth_pending_bytes
    }

    /// Exact VRAM currently allocated on the GPU for Tier-0 Base texture +
    /// shared instance buffer.
    pub fn base_allocated_vram_bytes(&self) -> usize {
        if !self.active || self.allocated_layers == 0 {
            return 0;
        }
        let atlas_bytes = self.allocated_layers as usize * self.bytes_per_layer();
        let instance_bytes =
            self.allocated_instance_capacity as usize * std::mem::size_of::<GpuBaseInstance>();
        atlas_bytes + instance_bytes
    }

    /// Exact VRAM currently allocated on the GPU for the Tier-1 Mid
    /// `Texture2DArray` (`0` while Mid has 0 layers).
    pub fn mid_allocated_vram_bytes(&self) -> usize {
        if !self.active || self.mid_allocated_layers == 0 {
            return 0;
        }
        self.mid_allocated_layers as usize * self.mid_bytes_per_layer()
    }

    /// Combined VRAM currently allocated on the GPU for Base + Mid
    /// `Texture2DArray`s plus the shared instance buffer.
    pub fn allocated_vram_bytes(&self) -> usize {
        self.base_allocated_vram_bytes()
            .saturating_add(self.mid_allocated_vram_bytes())
    }

    /// Target VRAM the base atlas will need for `point_count` points under
    /// `total_budget_bytes`.
    pub fn planned_vram_bytes(&self, point_count: usize, total_budget_bytes: usize) -> usize {
        if !self.active || point_count == 0 || total_budget_bytes == 0 {
            return 0;
        }
        let per_layer = self.tiles_per_layer().max(1) as usize;
        let needed_layers = point_count.div_ceil(per_layer) as u32;
        let layers = needed_layers.min(self.max_layers_for_budget(total_budget_bytes));
        layers as usize * self.bytes_per_layer()
    }

    pub fn resident_tile_count(&self) -> usize {
        self.resident_tile_count
    }

    pub fn tile_capacity(&self) -> usize {
        self.tile_owner.len()
    }

    pub fn mid_resident_tile_count(&self) -> usize {
        self.mid_resident_tile_count
    }

    #[cfg(test)]
    pub fn mid_allocated_tile_capacity(&self) -> usize {
        self.mid_tile_owner.len()
    }

    /// Budget-allowed maximum Tier-1 Mid tile capacity (including demand-growth
    /// headroom not yet allocated on the GPU).
    pub fn mid_max_tile_capacity(&self) -> usize {
        self.mid_max_layers_cap as usize * self.mid_tiles_per_layer() as usize
    }

    pub fn mid_has_free_room(&self) -> bool {
        !self.mid_free_tile_slots.is_empty() || self.mid_allocated_layers < self.mid_max_layers_cap
    }

    /// True ONLY when Tier-1 Mid has an already-allocated free slot on the GPU
    /// (does NOT require growing the Mid `Texture2DArray`). Used to gate
    /// opportunistic `Hero -> Mid` piggybacks so they never trigger Mid growth.
    pub fn mid_has_allocated_free_slot(&self) -> bool {
        !self.mid_free_tile_slots.is_empty()
    }

    pub fn has_tile(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&slot| self.tile_slots[slot as usize] != INVALID_TILE_SLOT)
    }

    pub fn has_mid_tile(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&slot| self.mid_tile_slots[slot as usize] != INVALID_TILE_SLOT)
    }

    pub fn has_any_tile(&self, image_id: usize) -> bool {
        self.id_to_slot.get(&image_id).is_some_and(|&slot| {
            let idx = slot as usize;
            self.tile_slots[idx] != INVALID_TILE_SLOT
                || self.mid_tile_slots[idx] != INVALID_TILE_SLOT
        })
    }

    pub(crate) fn resident_tile_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.image_ids
            .iter()
            .enumerate()
            .filter_map(|(slot, &id)| (self.tile_slots[slot] != INVALID_TILE_SLOT).then_some(id))
    }

    pub(crate) fn resident_mid_tile_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.image_ids.iter().enumerate().filter_map(|(slot, &id)| {
            (self.mid_tile_slots[slot] != INVALID_TILE_SLOT).then_some(id)
        })
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn verify_alpha_invariants(&self) {
        let mut chunk_alphas = vec![0u32; self.chunks.len()];
        for (slot, inst) in self.gpu_instances.iter().enumerate() {
            let has_base = self.tile_slots[slot] != INVALID_TILE_SLOT;
            let has_mid = self.mid_tile_slots[slot] != INVALID_TILE_SLOT;
            let mask = self.slot_alpha_mask[slot];
            assert!(
                has_base || (mask & ALPHA_SRC_BASE) == 0,
                "ALPHA_SRC_BASE set without resident Base tile for image {}",
                self.image_ids[slot]
            );
            assert!(
                has_mid || (mask & ALPHA_SRC_MID) == 0,
                "ALPHA_SRC_MID set without resident Mid tile for image {}",
                self.image_ids[slot]
            );
            let flag_alpha = (inst.flags() & BASE_FLAG_HAS_ALPHA) != 0;
            let expect_alpha = mask != 0;
            assert_eq!(
                flag_alpha, expect_alpha,
                "BASE_FLAG_HAS_ALPHA mismatch for image {}: flag={flag_alpha} mask={mask}",
                self.image_ids[slot]
            );
            assert_eq!(
                (inst.flags() & BASE_FLAG_HAS_TILE) != 0,
                has_base,
                "BASE_FLAG_HAS_TILE mismatch for image {}",
                self.image_ids[slot]
            );
            assert_eq!(
                (inst.flags() & BASE_FLAG_HAS_MID) != 0,
                has_mid,
                "BASE_FLAG_HAS_MID mismatch for image {}",
                self.image_ids[slot]
            );
            if expect_alpha {
                let c_idx = self.chunk_of_slot[slot] as usize;
                chunk_alphas[c_idx] += 1;
            }
        }
        for (c_idx, chunk) in self.chunks.iter().enumerate() {
            assert_eq!(
                chunk.alpha_tiled_count, chunk_alphas[c_idx],
                "chunk {c_idx} alpha_tiled_count drift"
            );
        }
    }

    pub fn visual_hash_of(&self, image_id: usize) -> Option<u64> {
        self.id_to_slot
            .get(&image_id)
            .map(|&slot| self.visual_hashes[slot as usize])
    }

    pub fn is_tile_visible_on_base(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&slot| self.gpu_instances[slot as usize].is_base_visible())
    }

    /// Iterates `(image_id, position)` for every visible full-size (`scale >= 1.0`)
    /// Tier-0 Base or Tier-1 Mid billboard, used by marquee box-selection.
    pub fn iter_visible_full_size_points(&self) -> impl Iterator<Item = (usize, Vec3)> + '_ {
        self.gpu_instances
            .iter()
            .enumerate()
            .filter_map(|(slot, inst)| {
                if inst.is_base_visible() && self.layout_scales[slot] >= 1.0 {
                    Some((
                        self.image_ids[slot],
                        Vec3::new(
                            inst.center_and_scale[0],
                            inst.center_and_scale[1],
                            inst.center_and_scale[2],
                        ),
                    ))
                } else {
                    None
                }
            })
    }

    /// Ensures the reserved render handles (Base + Mid textures, instances,
    /// uniforms) and both opaque/masked materials exist before spawning chunks
    /// or warm-up quads.
    pub fn ensure_assets(
        bridge: &mut BaseAtlasRenderBridge,
        images: &Assets<Image>,
        buffers: &Assets<ShaderStorageBuffer>,
        materials: &mut Assets<BaseBillboardMaterial>,
    ) -> (Handle<BaseBillboardMaterial>, Handle<BaseBillboardMaterial>) {
        let atlas_handle = bridge
            .atlas_handle
            .get_or_insert_with(|| images.reserve_handle())
            .clone();
        let mid_atlas_handle = bridge
            .mid_atlas_handle
            .get_or_insert_with(|| images.reserve_handle())
            .clone();
        let instances_handle = bridge
            .instances_handle
            .get_or_insert_with(|| buffers.reserve_handle())
            .clone();
        let opaque_uniforms = bridge
            .opaque_uniforms_handle
            .get_or_insert_with(|| buffers.reserve_handle())
            .clone();
        let masked_uniforms = bridge
            .masked_uniforms_handle
            .get_or_insert_with(|| buffers.reserve_handle())
            .clone();
        let opaque = bridge
            .opaque_material
            .get_or_insert_with(|| {
                materials.add(BaseBillboardMaterial {
                    uniforms: opaque_uniforms,
                    atlas: atlas_handle.clone(),
                    instances: instances_handle.clone(),
                    mid_atlas: mid_atlas_handle.clone(),
                    alpha_masked: false,
                })
            })
            .clone();
        let masked = bridge
            .masked_material
            .get_or_insert_with(|| {
                materials.add(BaseBillboardMaterial {
                    uniforms: masked_uniforms,
                    atlas: atlas_handle,
                    instances: instances_handle,
                    mid_atlas: mid_atlas_handle,
                    alpha_masked: true,
                })
            })
            .clone();
        (opaque, masked)
    }

    fn touch_materials(
        bridge: &BaseAtlasRenderBridge,
        materials: &mut Assets<BaseBillboardMaterial>,
    ) {
        if let Some(handle) = &bridge.opaque_material {
            let _ = materials.get_mut(handle);
        }
        if let Some(handle) = &bridge.masked_material {
            let _ = materials.get_mut(handle);
        }
    }

    fn mark_dirty(&mut self, slot: u32) {
        let idx = slot as usize;
        let word = idx / 64;
        let bit = 1u64 << (idx % 64);
        if word >= self.dirty_bits.len() {
            self.dirty_bits.resize(word + 1, 0);
        }
        if (self.dirty_bits[word] & bit) == 0 {
            self.dirty_bits[word] |= bit;
            self.dirty_slots.push(slot);
        }
    }

    fn mark_moved(&mut self, slot: u32) {
        let idx = slot as usize;
        let word = idx / 64;
        let bit = 1u64 << (idx % 64);
        if word >= self.moved_bits.len() {
            self.moved_bits.resize(word + 1, 0);
        }
        if (self.moved_bits[word] & bit) == 0 {
            self.moved_bits[word] |= bit;
            self.moved_this_frame.push(slot);
        }
    }

    fn sync_slot_alpha(
        &mut self,
        slot_idx: usize,
        chunk_vis: &mut Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
    ) {
        let old_flags = self.gpu_instances[slot_idx].flags();
        let was_alpha = (old_flags & BASE_FLAG_HAS_ALPHA) != 0;
        let now_alpha = self.slot_alpha_mask[slot_idx] != 0;
        if was_alpha == now_alpha {
            return;
        }
        let next_flags = if now_alpha {
            old_flags | BASE_FLAG_HAS_ALPHA
        } else {
            old_flags & !BASE_FLAG_HAS_ALPHA
        };
        self.gpu_instances[slot_idx].set_flags(next_flags);
        let chunk_idx = self.chunk_of_slot[slot_idx] as usize;
        if now_alpha {
            self.chunks[chunk_idx].alpha_tiled_count += 1;
            if self.chunks[chunk_idx].alpha_tiled_count == 1 && self.pipeline_ready {
                if let Some(vis_q) = chunk_vis.as_deref_mut() {
                    if let Ok(mut vis) = vis_q.get_mut(self.chunks[chunk_idx].masked_entity) {
                        vis.set_if_neq(Visibility::Visible);
                    }
                }
            }
        } else {
            self.chunks[chunk_idx].alpha_tiled_count =
                self.chunks[chunk_idx].alpha_tiled_count.saturating_sub(1);
            if self.chunks[chunk_idx].alpha_tiled_count == 0 {
                if let Some(vis_q) = chunk_vis.as_deref_mut() {
                    if let Ok(mut vis) = vis_q.get_mut(self.chunks[chunk_idx].masked_entity) {
                        vis.set_if_neq(Visibility::Hidden);
                    }
                }
            }
        }
    }

    /// Convenience wrapper preserving the 2-tier signature (`effective_hero_side_cap = 0`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_for_points(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        images: &Assets<Image>,
        buffers: &Assets<ShaderStorageBuffer>,
        materials: &mut Assets<BaseBillboardMaterial>,
        bridge: &mut BaseAtlasRenderBridge,
        points: &[BillboardPoint],
        world_size: f32,
        total_budget_bytes: usize,
        preserve_tiles: bool,
        tiers: &mut BillboardTierStore,
    ) {
        self.rebuild_for_points_with_cap(
            commands,
            meshes,
            images,
            buffers,
            materials,
            bridge,
            points,
            world_size,
            total_budget_bytes,
            0,
            preserve_tiles,
            tiers,
        );
    }

    /// Rebuilds the flat SoA tables and static spatial chunks for a new point
    /// set. Preserves BOTH Tier-0 Base and Tier-1 Mid resident tiles across
    /// non-reset updates (e.g. folder open/close) when `preserve_tiles` is true
    /// and a point's visual hash is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_for_points_with_cap(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        images: &Assets<Image>,
        buffers: &Assets<ShaderStorageBuffer>,
        materials: &mut Assets<BaseBillboardMaterial>,
        bridge: &mut BaseAtlasRenderBridge,
        points: &[BillboardPoint],
        world_size: f32,
        total_budget_bytes: usize,
        effective_hero_side_cap: u32,
        preserve_tiles: bool,
        tiers: &mut BillboardTierStore,
    ) {
        // Derivation contract: clear all Base and Mid residency bits up front
        // and re-set ONLY the tiles that survive into the rebuilt atlas below.
        tiers.clear_all_resident_base();
        tiers.clear_all_resident_mid();

        // Capture existing Base + Mid tiles so folder open/close keeps every
        // resident GPU tile in place with zero re-uploads.
        struct PreservedSlot {
            vhash: u64,
            base_tile: u32,
            mid_tile: u32,
            alpha_mask: u8,
            half_extents: [f32; 2],
            flags_and_color: u32,
        }
        let mut preserved: HashMap<usize, PreservedSlot> = if preserve_tiles {
            let mut map =
                HashMap::with_capacity(self.resident_tile_count.max(self.mid_resident_tile_count));
            for (slot, &image_id) in self.image_ids.iter().enumerate() {
                let base_tile = self.tile_slots[slot];
                let mid_tile = self.mid_tile_slots[slot];
                if base_tile != INVALID_TILE_SLOT || mid_tile != INVALID_TILE_SLOT {
                    let inst = self.gpu_instances[slot];
                    map.insert(
                        image_id,
                        PreservedSlot {
                            vhash: self.visual_hashes[slot],
                            base_tile,
                            mid_tile,
                            alpha_mask: self.slot_alpha_mask[slot],
                            half_extents: inst.half_extents,
                            flags_and_color: inst.flags_and_color,
                        },
                    );
                }
            }
            map
        } else {
            HashMap::new()
        };

        for chunk in self.chunks.drain(..) {
            commands.entity(chunk.opaque_entity).despawn();
            commands.entity(chunk.masked_entity).despawn();
            meshes.remove(&chunk.mesh);
        }

        self.world_size = world_size.max(0.01);
        self.image_ids.clear();
        self.id_to_slot.clear();
        self.chunk_of_slot.clear();
        self.visual_hashes.clear();
        self.layout_scales.clear();
        self.hover_growths.clear();
        self.slot_alpha_mask.clear();
        self.tile_slots.clear();
        self.mid_tile_slots.clear();
        self.gpu_instances.clear();
        self.dirty_slots.clear();
        self.dirty_bits.clear();
        self.moved_this_frame.clear();
        self.moved_bits.clear();
        self.moved_last_frame.clear();
        self.prev_camera = None;
        self.pending_budget_change = None;
        self.last_applied_budget_bytes = Some(total_budget_bytes);
        self.last_applied_hero_side_cap = effective_hero_side_cap;
        self.last_applied_was_override = false;
        self.mid_growth_pending_bytes = 0;
        self.mid_growth_wait_frames = 0;

        let decodable: Vec<&BillboardPoint> = points.iter().filter(|p| p.is_decodable()).collect();
        let count = decodable.len();
        if !self.active || count == 0 {
            self.resident_tile_count = 0;
            self.free_tile_slots.clear();
            self.tile_owner.clear();
            self.mid_resident_tile_count = 0;
            self.mid_free_tile_slots.clear();
            self.mid_tile_owner.clear();
            self.mid_max_layers_cap = 0;
            bridge.pending_tile_uploads.clear();
            bridge.pending_mid_tile_uploads.clear();
            let mut touched = false;
            if self.allocated_layers > 0 {
                let retiring = self.base_allocated_vram_bytes();
                self.allocated_layers = 0;
                bridge.queue_base_release(retiring);
                touched = true;
            }
            if self.mid_allocated_layers > 0 {
                let retiring = self.mid_allocated_vram_bytes();
                self.mid_allocated_layers = 0;
                bridge.queue_mid_release(retiring);
                touched = true;
            }
            if touched {
                Self::touch_materials(bridge, materials);
            }
            return;
        }

        let (opaque_mat, masked_mat) = Self::ensure_assets(bridge, images, buffers, materials);

        // Size instance buffer before computing VRAM partitions so Base/Mid
        // caps account for the actual rebuilt instance buffer footprint.
        let required_cap = (count as u32).next_power_of_two().max(256);
        if required_cap > self.allocated_instance_capacity {
            self.allocated_instance_capacity = required_cap;
            bridge.pending_instance_capacity = Some(required_cap);
            Self::touch_materials(bridge, materials);
        }

        let base_partition =
            self.partition_budgets(total_budget_bytes, count, effective_hero_side_cap);
        let per_layer = self.tiles_per_layer().max(1);
        let max_layers = base_partition.base_max_layers;
        let target_layers = if max_layers == 0 {
            0
        } else {
            let needed_layers = (count as u32).div_ceil(per_layer).clamp(1, max_layers);
            if preserve_tiles && self.allocated_layers >= needed_layers {
                self.allocated_layers.min(max_layers)
            } else {
                needed_layers
            }
        };

        let reset_base = !preserve_tiles || target_layers < self.allocated_layers;
        if reset_base {
            bridge.pending_tile_uploads.clear();
        }
        if target_layers == 0 {
            if self.allocated_layers > 0 {
                let retiring = self.base_allocated_vram_bytes();
                self.allocated_layers = 0;
                bridge.queue_base_release(retiring);
                Self::touch_materials(bridge, materials);
            }
        } else if target_layers != self.allocated_layers || reset_base {
            let preserve_layers = if reset_base {
                0
            } else {
                self.allocated_layers.min(target_layers)
            };
            let retiring = if target_layers < self.allocated_layers {
                self.base_allocated_vram_bytes()
            } else {
                0
            };
            bridge.queue_base_alloc(
                AtlasAllocCommand {
                    layer_side: self.layer_side,
                    layer_count: target_layers,
                    format: self.base_tile_format(),
                    tile_side: BASE_TILE_SIDE,
                    mip_levels: BASE_TILE_MIP_LEVELS,
                    preserve_layers,
                    relocations: Vec::new(),
                },
                retiring,
            );
            self.allocated_layers = target_layers;
            Self::touch_materials(bridge, materials);
        }

        // Recompute the VRAM partition AFTER Base resizes so a Base shrink
        // immediately frees headroom for Mid instead of sticking at `0`!
        let post_base_partition =
            self.partition_budgets(total_budget_bytes, count, effective_hero_side_cap);

        // Tier-1 Mid is demand-driven: start at 0 layers on fresh builds and
        // preserve (and compact on shrink!) surviving Mid tiles across
        // `preserve_tiles` rebuilds.
        let mid_per_layer = self.mid_tiles_per_layer().max(1);
        self.mid_max_layers_cap = if post_base_partition.mid_enabled {
            post_base_partition.mid_max_layers
        } else {
            0
        };
        let old_mid_allocated_layers = self.mid_allocated_layers;
        let target_mid_layers = if !preserve_tiles || self.mid_max_layers_cap == 0 {
            0
        } else {
            old_mid_allocated_layers.min(self.mid_max_layers_cap)
        };

        let total_tile_slots = (self.allocated_layers * per_layer) as usize;
        self.tile_owner.clear();
        self.tile_owner.resize(total_tile_slots, INVALID_TILE_SLOT);
        self.resident_tile_count = 0;

        let total_mid_slots = (target_mid_layers * mid_per_layer) as usize;
        self.mid_tile_owner.clear();
        self.mid_tile_owner
            .resize(total_mid_slots, INVALID_TILE_SLOT);
        self.mid_resident_tile_count = 0;

        self.image_ids.reserve(count);
        self.id_to_slot.reserve(count);
        self.chunk_of_slot.resize(count, 0);
        self.visual_hashes.reserve(count);
        self.layout_scales.reserve(count);
        self.hover_growths.reserve(count);
        self.slot_alpha_mask.reserve(count);
        self.tile_slots.reserve(count);
        self.mid_tile_slots.reserve(count);
        self.gpu_instances.reserve(count);

        struct HighMidSurvivor {
            inst_slot: u32,
            image_id: usize,
            old_mid_tile: u32,
            old_alpha_mask: u8,
            half_extents: [f32; 2],
            flags_and_color: u32,
        }
        let mut high_mid_survivors: Vec<HighMidSurvivor> = Vec::new();

        for point in &decodable {
            let slot = self.image_ids.len() as u32;
            let vhash = point_visual_hash(point);
            let mut half_extents = half_extents_from_size(point.source_size);
            let mut tile_slot = INVALID_TILE_SLOT;
            let mut mid_tile_slot = INVALID_TILE_SLOT;
            let mut alpha_mask = 0u8;
            let mut flags_and_color = 0u32;

            if let Some(old) = preserved.remove(&point.image_id) {
                if old.vhash == vhash {
                    let keep_base = !reset_base
                        && old.base_tile != INVALID_TILE_SLOT
                        && (old.base_tile as usize) < total_tile_slots;
                    let has_old_mid = preserve_tiles
                        && target_mid_layers > 0
                        && old.mid_tile != INVALID_TILE_SLOT;
                    let keep_mid_in_place =
                        has_old_mid && (old.mid_tile as usize) < total_mid_slots;
                    if keep_base || keep_mid_in_place {
                        half_extents = old.half_extents;
                        flags_and_color = old.flags_and_color & !0xFF; // keep avg RGB
                    }
                    if keep_base {
                        tile_slot = old.base_tile;
                        self.tile_owner[old.base_tile as usize] = slot;
                        self.resident_tile_count += 1;
                        flags_and_color |= BASE_FLAG_HAS_TILE;
                        if (old.alpha_mask & ALPHA_SRC_BASE) != 0 {
                            alpha_mask |= ALPHA_SRC_BASE;
                        }
                        tiers.set_resident_base(point.image_id, true);
                    }
                    if keep_mid_in_place {
                        mid_tile_slot = old.mid_tile;
                        self.mid_tile_owner[old.mid_tile as usize] = slot;
                        self.mid_resident_tile_count += 1;
                        flags_and_color |= BASE_FLAG_HAS_MID;
                        if (old.alpha_mask & ALPHA_SRC_MID) != 0 {
                            alpha_mask |= ALPHA_SRC_MID;
                        }
                        tiers.set_resident_mid(point.image_id, true);
                    } else if has_old_mid {
                        high_mid_survivors.push(HighMidSurvivor {
                            inst_slot: slot,
                            image_id: point.image_id,
                            old_mid_tile: old.mid_tile,
                            old_alpha_mask: old.alpha_mask,
                            half_extents: old.half_extents,
                            flags_and_color: old.flags_and_color,
                        });
                    }
                    if alpha_mask != 0 {
                        flags_and_color |= BASE_FLAG_HAS_ALPHA;
                    }
                }
            }
            if point.score.is_none() {
                flags_and_color |= BASE_FLAG_SCORE_DIMMED;
            }

            self.id_to_slot.insert(point.image_id, slot);
            self.image_ids.push(point.image_id);
            self.visual_hashes.push(vhash);
            self.layout_scales.push(point.scale);
            self.hover_growths.push(1.0);
            self.slot_alpha_mask.push(alpha_mask);
            self.tile_slots.push(tile_slot);
            self.mid_tile_slots.push(mid_tile_slot);
            let center_and_scale = [
                point.position.x,
                point.position.y,
                point.position.z,
                point.scale,
            ];
            self.gpu_instances.push(GpuBaseInstance {
                center_and_scale,
                prev_center_and_scale: center_and_scale,
                half_extents,
                tile_slot,
                flags_and_color,
                mid_tile_slot,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
        }

        // Rebuild Base free-list stack from unoccupied tile slots (pop lowest first).
        self.free_tile_slots.clear();
        self.free_tile_slots
            .reserve(total_tile_slots.saturating_sub(self.resident_tile_count));
        for tile_slot in (0..total_tile_slots as u32).rev() {
            if self.tile_owner[tile_slot as usize] == INVALID_TILE_SLOT {
                self.free_tile_slots.push(tile_slot);
            }
        }

        // Rebuild Mid free-list stack, compacting high-layer Mid survivors into
        // free low-layer slots whenever a `preserve_tiles` rebuild shrinks Mid.
        let mut mid_low_free: Vec<u32> = (0..total_mid_slots as u32)
            .rev()
            .filter(|&s| self.mid_tile_owner[s as usize] == INVALID_TILE_SLOT)
            .collect();

        if target_mid_layers == 0 {
            if old_mid_allocated_layers > 0 {
                let retiring = old_mid_allocated_layers as usize * self.mid_bytes_per_layer();
                self.mid_allocated_layers = 0;
                bridge.queue_mid_release(retiring);
                Self::touch_materials(bridge, materials);
            } else {
                bridge.pending_mid_tile_uploads.clear();
            }
        } else if target_mid_layers < old_mid_allocated_layers {
            // Fence stale pending Mid uploads for removed/evicted owners BEFORE
            // relocating high-layer survivors into vacated low slots.
            let high_keys: HashSet<(usize, u32)> = high_mid_survivors
                .iter()
                .map(|s| (s.image_id, s.old_mid_tile))
                .collect();
            bridge.pending_mid_tile_uploads.retain(|u| {
                high_keys.contains(&(u.image_id, u.tile_slot))
                    || self
                        .id_to_slot
                        .get(&u.image_id)
                        .is_some_and(|&slot| self.mid_tile_slots[slot as usize] == u.tile_slot)
            });

            let mid_gpu_preserved_layers = bridge
                .pending_mid_atlas_alloc
                .as_ref()
                .map_or(old_mid_allocated_layers, |cmd| cmd.preserve_layers);
            let mid_pending_reloc_dsts: HashSet<(u32, u32, u32)> = bridge
                .pending_mid_atlas_alloc
                .as_ref()
                .map(|cmd| {
                    cmd.relocations
                        .iter()
                        .map(|r| (r.dst_layer, r.dst_tx, r.dst_ty))
                        .collect()
                })
                .unwrap_or_default();

            let mut mid_relocations = Vec::new();
            for surv in high_mid_survivors {
                let Some(dst_slot) = mid_low_free.pop() else {
                    break;
                };
                let src_slot = surv.old_mid_tile;
                let src_layer = src_slot / mid_per_layer;
                let src_rem = src_slot % mid_per_layer;
                let src_tx = src_rem % self.mid_tiles_per_axis;
                let src_ty = src_rem / self.mid_tiles_per_axis;

                let dst_layer = dst_slot / mid_per_layer;
                let dst_rem = dst_slot % mid_per_layer;
                let dst_tx = dst_rem % self.mid_tiles_per_axis;
                let dst_ty = dst_rem / self.mid_tiles_per_axis;

                let mut relocated_in_pending = false;
                for upload in &mut bridge.pending_mid_tile_uploads {
                    if upload.image_id == surv.image_id && upload.tile_slot == src_slot {
                        upload.tile_slot = dst_slot;
                        upload.layer = dst_layer;
                        upload.tx = dst_tx;
                        upload.ty = dst_ty;
                        relocated_in_pending = true;
                    }
                }
                if !relocated_in_pending
                    && (src_layer < mid_gpu_preserved_layers
                        || mid_pending_reloc_dsts.contains(&(src_layer, src_tx, src_ty)))
                {
                    mid_relocations.push(GpuTileRelocation {
                        src_layer,
                        src_tx,
                        src_ty,
                        dst_layer,
                        dst_tx,
                        dst_ty,
                    });
                }

                let idx = surv.inst_slot as usize;
                self.mid_tile_slots[idx] = dst_slot;
                self.mid_tile_owner[dst_slot as usize] = surv.inst_slot;
                self.mid_resident_tile_count += 1;
                if self.tile_slots[idx] == INVALID_TILE_SLOT {
                    self.gpu_instances[idx].half_extents = surv.half_extents;
                    let low_flags = self.gpu_instances[idx].flags();
                    self.gpu_instances[idx].flags_and_color =
                        (surv.flags_and_color & !0xFF) | low_flags;
                }
                if (surv.old_alpha_mask & ALPHA_SRC_MID) != 0 {
                    self.slot_alpha_mask[idx] |= ALPHA_SRC_MID;
                }
                let mut flags = self.gpu_instances[idx].flags() | BASE_FLAG_HAS_MID;
                if self.slot_alpha_mask[idx] != 0 {
                    flags |= BASE_FLAG_HAS_ALPHA;
                }
                self.gpu_instances[idx].mid_tile_slot = dst_slot;
                self.gpu_instances[idx].set_flags(flags);
                tiers.set_resident_mid(surv.image_id, true);
            }

            let retiring = old_mid_allocated_layers as usize * self.mid_bytes_per_layer();
            bridge.queue_mid_alloc(
                AtlasAllocCommand {
                    layer_side: self.mid_layer_side,
                    layer_count: target_mid_layers,
                    format: self.mid_tile_format(),
                    tile_side: MID_TILE_SIDE,
                    mip_levels: MID_TILE_MIP_LEVELS,
                    preserve_layers: target_mid_layers.min(mid_gpu_preserved_layers),
                    relocations: mid_relocations,
                },
                retiring,
            );
            self.mid_allocated_layers = target_mid_layers;
            Self::touch_materials(bridge, materials);
        } else {
            self.mid_allocated_layers = target_mid_layers;
        }
        self.mid_free_tile_slots = mid_low_free;
        self.retain_valid_pending_uploads(bridge);

        bridge.pending_instance_patches.clear();
        bridge.pending_instance_patches.push(GpuInstancePatch {
            start_slot: 0,
            instances: self.gpu_instances.clone(),
        });

        // Partition slots into spatial chunks for frustum culling and fast picking.
        let positions: Vec<Vec3> = self
            .gpu_instances
            .iter()
            .map(|inst| {
                Vec3::new(
                    inst.center_and_scale[0],
                    inst.center_and_scale[1],
                    inst.center_and_scale[2],
                )
            })
            .collect();
        let cell_size = base_chunk_cell_size(&positions, BASE_CHUNK_TARGET_POINTS);
        let mut cells: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (slot, pos) in positions.iter().enumerate() {
            let cell = (*pos / cell_size).floor().as_ivec3();
            cells.entry(cell).or_default().push(slot as u32);
        }

        self.chunks.reserve(cells.len());
        for (chunk_idx, slot_indices) in cells.into_values().enumerate() {
            let mut min = Vec3::INFINITY;
            let mut max = Vec3::NEG_INFINITY;
            let mut max_scale = 1.0f32;
            let mut alpha_tiled_count = 0u32;
            for &slot in &slot_indices {
                self.chunk_of_slot[slot as usize] = chunk_idx as u32;
                let p = positions[slot as usize];
                min = min.min(p);
                max = max.max(p);
                max_scale = max_scale.max(self.layout_scales[slot as usize]);
                if self.slot_alpha_mask[slot as usize] != 0 {
                    alpha_tiled_count += 1;
                }
            }
            let half_pad = Vec3::splat(self.world_size * 0.90 * max_scale);
            min -= half_pad;
            max += half_pad;
            let mesh = meshes.add(build_static_chunk_mesh(&positions, &slot_indices));
            let aabb = Aabb::from_min_max(min, max);
            let opaque_entity = commands
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(opaque_mat.clone()),
                    Transform::IDENTITY,
                    if self.pipeline_ready {
                        Visibility::Visible
                    } else {
                        Visibility::Hidden
                    },
                    aabb,
                    NoAutoAabb,
                    NotShadowCaster,
                    BaseAtlasChunkEntity,
                    Name::new(format!("base atlas opaque chunk {chunk_idx}")),
                ))
                .id();
            let masked_entity = commands
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(masked_mat.clone()),
                    Transform::IDENTITY,
                    if self.pipeline_ready && alpha_tiled_count > 0 {
                        Visibility::Visible
                    } else {
                        Visibility::Hidden
                    },
                    aabb,
                    NoAutoAabb,
                    NotShadowCaster,
                    BaseAtlasChunkEntity,
                    Name::new(format!("base atlas masked chunk {chunk_idx}")),
                ))
                .id();
            self.chunks.push(BaseChunk {
                opaque_entity,
                masked_entity,
                mesh,
                slot_indices,
                min,
                max,
                alpha_tiled_count,
            });
        }
    }

    /// Installs an encoded Tier-0 tile into the GPU atlas for `image_id`.
    /// Evicts the preferred victim (or the farthest resident tile) if the atlas
    /// capacity is full. Returns `Some(evicted_image_id)` when an existing tile
    /// was displaced.
    #[allow(clippy::too_many_arguments)]
    pub fn install_tile(
        &mut self,
        image_id: usize,
        tile: EncodedBaseTile,
        bridge: &mut BaseAtlasRenderBridge,
        chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        camera_pos: Vec3,
        tiers: &mut BillboardTierStore,
    ) -> Option<usize> {
        self.install_tile_with_victim(image_id, tile, bridge, chunk_vis, camera_pos, None, tiers)
    }

    /// Like [`Self::install_tile`], honoring a classifier-selected
    /// `preferred_victim` image id in O(1) when the atlas is full. Strictly
    /// validates format and payload byte length BEFORE mutating any state.
    #[allow(clippy::too_many_arguments)]
    pub fn install_tile_with_victim(
        &mut self,
        image_id: usize,
        tile: EncodedBaseTile,
        bridge: &mut BaseAtlasRenderBridge,
        mut chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        camera_pos: Vec3,
        preferred_victim: Option<usize>,
        tiers: &mut BillboardTierStore,
    ) -> Option<usize> {
        let &slot = self.id_to_slot.get(&image_id)?;
        let slot_idx = slot as usize;
        if !self.active
            || self.allocated_layers == 0
            || tile.bc1 != self.use_bc1
            || tile.mips.len() != EncodedBaseTile::expected_byte_len(self.use_bc1)
        {
            return None;
        }

        let mut evicted_id = None;
        let tile_slot = if self.tile_slots[slot_idx] != INVALID_TILE_SLOT {
            self.tile_slots[slot_idx]
        } else if let Some(free) = self.free_tile_slots.pop() {
            self.tile_slots[slot_idx] = free;
            self.tile_owner[free as usize] = slot;
            self.resident_tile_count += 1;
            free
        } else {
            let preferred_slot = preferred_victim
                .filter(|&vid| vid != image_id)
                .and_then(|vid| self.id_to_slot.get(&vid).copied())
                .map(|v_inst| self.tile_slots[v_inst as usize])
                .filter(|&t| t != INVALID_TILE_SLOT);
            let victim_tile =
                preferred_slot.or_else(|| self.find_farthest_tile_slot(camera_pos, slot))?;
            let victim_inst_slot = self.tile_owner[victim_tile as usize];
            if victim_inst_slot != INVALID_TILE_SLOT {
                let v_idx = victim_inst_slot as usize;
                self.tile_slots[v_idx] = INVALID_TILE_SLOT;
                self.slot_alpha_mask[v_idx] &= !ALPHA_SRC_BASE;
                let old_flags = self.gpu_instances[v_idx].flags();
                self.gpu_instances[v_idx].tile_slot = INVALID_TILE_SLOT;
                self.gpu_instances[v_idx].set_flags(old_flags & !BASE_FLAG_HAS_TILE);
                self.sync_slot_alpha(v_idx, &mut chunk_vis);
                self.mark_dirty(victim_inst_slot);
                evicted_id = Some(self.image_ids[v_idx]);
            }
            self.tile_slots[slot_idx] = victim_tile;
            self.tile_owner[victim_tile as usize] = slot;
            victim_tile
        };

        let per_layer = self.tiles_per_layer();
        let layer = tile_slot / per_layer;
        debug_assert!(layer < self.allocated_layers);
        let rem = tile_slot % per_layer;
        let tx = rem % self.tiles_per_axis;
        let ty = rem / self.tiles_per_axis;

        if tile.has_alpha {
            self.slot_alpha_mask[slot_idx] |= ALPHA_SRC_BASE;
        } else {
            self.slot_alpha_mask[slot_idx] &= !ALPHA_SRC_BASE;
        }
        let half_extents = half_extents_from_size(Some(tile.source_size));
        let old_flags = self.gpu_instances[slot_idx].flags();
        self.gpu_instances[slot_idx].half_extents = half_extents;
        self.gpu_instances[slot_idx].tile_slot = tile_slot;
        self.gpu_instances[slot_idx].set_flags(old_flags | BASE_FLAG_HAS_TILE);
        self.gpu_instances[slot_idx].set_avg_rgb([
            tile.avg_rgba[0],
            tile.avg_rgba[1],
            tile.avg_rgba[2],
        ]);
        self.sync_slot_alpha(slot_idx, &mut chunk_vis);
        self.mark_dirty(slot);

        bridge
            .pending_tile_uploads
            .retain(|u| u.tile_slot != tile_slot && u.image_id != image_id);
        bridge.pending_tile_uploads.push(GpuTileUpload {
            image_id,
            tile_slot,
            layer,
            tx,
            ty,
            format: self.base_tile_format(),
            tile_side: BASE_TILE_SIDE,
            mip_levels: BASE_TILE_MIP_LEVELS,
            mips: tile.mips,
        });

        if let Some(vid) = evicted_id {
            tiers.set_resident_base(vid, false);
        }
        tiers.set_resident_base(image_id, true);

        evicted_id
    }

    /// Demand-driven bounded growth for Tier-1 Mid (`4 -> 8 -> 16 -> 24 -> 32`
    /// layers, clamped to `mid_max_layers_cap`) when Mid needs a free slot.
    ///
    /// Returns:
    /// - `Ok(true)`: Mid grew on GPU and pushed new free slots.
    /// - `Ok(false)`: Mid is already at `mid_max_layers_cap` (or inactive).
    /// - `Err(next_vram)`: Growing one step would exceed `max_mid_total_vram_bytes`
    ///   (Hero currently holds those bytes); caller should reserve `next_vram`
    ///   for 1 frame so Hero trims before Mid grows with zero VRAM overshoot.
    fn grow_mid_one_step(
        &mut self,
        bridge: &mut BaseAtlasRenderBridge,
        materials: Option<&mut Assets<BaseBillboardMaterial>>,
        max_mid_total_vram_bytes: Option<usize>,
    ) -> Result<bool, usize> {
        if !self.active || self.mid_allocated_layers >= self.mid_max_layers_cap {
            return Ok(false);
        }
        let next_step = MID_GROWTH_LAYER_STEPS
            .iter()
            .copied()
            .find(|&s| s > self.mid_allocated_layers)
            .unwrap_or(self.mid_max_layers_cap);
        let target_layers = next_step.min(self.mid_max_layers_cap);
        if target_layers <= self.mid_allocated_layers {
            return Ok(false);
        }
        let old_vram = self.mid_allocated_layers as usize * self.mid_bytes_per_layer();
        let next_vram = target_layers as usize * self.mid_bytes_per_layer();
        // RenderApp allocates `target_layers` while `old_layers` still exists
        // for the GPU-to-GPU layer copy, so transient peak VRAM during growth
        // is `old_vram + next_vram` (when `old_layers == 0`, `old_vram == 0`).
        let transient_peak_vram = old_vram.saturating_add(next_vram);
        if let Some(limit) = max_mid_total_vram_bytes {
            if transient_peak_vram > limit {
                return Err(transient_peak_vram);
            }
        }
        let old_layers = self.mid_allocated_layers;
        let per_layer = self.mid_tiles_per_layer().max(1);
        let old_slots = self.mid_tile_owner.len();
        let target_slots = (target_layers * per_layer) as usize;
        self.mid_tile_owner.resize(target_slots, INVALID_TILE_SLOT);
        for mid_slot in (old_slots as u32..target_slots as u32).rev() {
            self.mid_free_tile_slots.push(mid_slot);
        }
        bridge.queue_mid_alloc(
            AtlasAllocCommand {
                layer_side: self.mid_layer_side,
                layer_count: target_layers,
                format: self.mid_tile_format(),
                tile_side: MID_TILE_SIDE,
                mip_levels: MID_TILE_MIP_LEVELS,
                preserve_layers: old_layers,
                relocations: Vec::new(),
            },
            0,
        );
        self.mid_allocated_layers = target_layers;
        self.mid_growth_pending_bytes = 0;
        self.mid_growth_wait_frames = 0;
        if let Some(mats) = materials {
            Self::touch_materials(bridge, mats);
        }
        Ok(true)
    }

    /// Prepares one demand-driven Mid growth step BEFORE popping a staged Mid
    /// tile from `MidTileLoader`:
    /// - Returns [`MidHeadroomResult::WaitForHeroTrim`] when growth is blocked
    ///   by `max_mid_total_vram_bytes` and `mid_growth_wait_frames < 2`
    ///   (recording transient `old + next` bytes in `mid_growth_pending_bytes`
    ///   so Hero trims headroom without overshooting peak VRAM).
    /// - Returns [`MidHeadroomResult::WaitExhaustedUseEviction`] once Hero
    ///   could not free headroom after 2 frames, signaling the caller to
    ///   evict a lower-value Mid victim with `allow_grow = false` instead of
    ///   retrying growth and dropping the decoded tile.
    pub fn prepare_mid_slot_headroom(
        &mut self,
        image_id: usize,
        allow_grow: bool,
        max_mid_total_vram_bytes: Option<usize>,
        bridge: &mut BaseAtlasRenderBridge,
        materials: Option<&mut Assets<BaseBillboardMaterial>>,
    ) -> MidHeadroomResult {
        if !allow_grow || !self.active || self.mid_max_layers_cap == 0 {
            return MidHeadroomResult::Ready;
        }
        if self.has_mid_tile(image_id)
            || !self.mid_free_tile_slots.is_empty()
            || self.mid_allocated_layers >= self.mid_max_layers_cap
        {
            return MidHeadroomResult::Ready;
        }
        if let Err(peak_vram) = self.grow_mid_one_step(bridge, materials, max_mid_total_vram_bytes)
        {
            if self.mid_growth_wait_frames < 2 {
                self.mid_growth_pending_bytes = peak_vram;
                self.mid_growth_wait_frames = self.mid_growth_wait_frames.saturating_add(1);
                return MidHeadroomResult::WaitForHeroTrim;
            }
            self.mid_growth_pending_bytes = 0;
            self.mid_growth_wait_frames = 0;
            return MidHeadroomResult::WaitExhaustedUseEviction;
        }
        MidHeadroomResult::Ready
    }

    /// Installs an encoded Tier-1 Mid tile (`512x512` BC7/RGBA8, 8 mips) onto
    /// the SAME unified instanced quad as Tier-0 Base (`ZERO` Z-fighting).
    ///
    /// - Strictly validates format and mip byte length BEFORE mutating state.
    /// - When `allow_grow` is true (normal Mid dispatch — NEVER `Hero -> Mid`
    ///   piggyback!), grows Mid layers in bounded demand-driven steps up to
    ///   `mid_max_layers_cap` ONLY while `next_mid_vram <= max_mid_total_vram_bytes`
    ///   (zero transient VRAM overshoot!).
    /// - When full and `allow_eviction` is true, evicts ONLY the explicitly
    ///   validated `preferred_victim` (never silently bypassing `stay_margin`
    ///   with a raw distance fallback!).
    #[allow(clippy::too_many_arguments)]
    pub fn install_mid_tile_with_victim(
        &mut self,
        image_id: usize,
        tile: EncodedMidTile,
        bridge: &mut BaseAtlasRenderBridge,
        materials: Option<&mut Assets<BaseBillboardMaterial>>,
        mut chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        preferred_victim: Option<usize>,
        allow_grow: bool,
        allow_eviction: bool,
        max_mid_total_vram_bytes: Option<usize>,
        tiers: &mut BillboardTierStore,
    ) -> MidInstallOutcome {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return MidInstallOutcome::Rejected;
        };
        let slot_idx = slot as usize;
        if !self.active
            || self.mid_max_layers_cap == 0
            || tile.bc7 != self.mid_use_bc7
            || tile.mips.len() != EncodedMidTile::expected_byte_len(self.mid_use_bc7)
        {
            return MidInstallOutcome::Rejected;
        }

        let mut evicted_id = None;
        let mid_slot = if self.mid_tile_slots[slot_idx] != INVALID_TILE_SLOT {
            self.mid_tile_slots[slot_idx]
        } else {
            if self.mid_free_tile_slots.is_empty()
                && allow_grow
                && self.mid_allocated_layers < self.mid_max_layers_cap
            {
                if let Err(peak_vram) =
                    self.grow_mid_one_step(bridge, materials, max_mid_total_vram_bytes)
                {
                    if self.mid_growth_wait_frames < 2 {
                        self.mid_growth_pending_bytes = peak_vram;
                        self.mid_growth_wait_frames = self.mid_growth_wait_frames.saturating_add(1);
                        return MidInstallOutcome::WaitingForGrowthHeadroom(Box::new(tile));
                    }
                    // Hero could not trim after 2 frames (e.g. pinned): clear
                    // reservation and fall through to eviction if permitted.
                    self.mid_growth_pending_bytes = 0;
                    self.mid_growth_wait_frames = 0;
                }
            }
            if let Some(free) = self.mid_free_tile_slots.pop() {
                self.mid_tile_slots[slot_idx] = free;
                self.mid_tile_owner[free as usize] = slot;
                self.mid_resident_tile_count += 1;
                free
            } else if allow_eviction {
                let Some(victim_tile) = preferred_victim
                    .filter(|&vid| vid != image_id)
                    .and_then(|vid| self.id_to_slot.get(&vid).copied())
                    .map(|v_inst| self.mid_tile_slots[v_inst as usize])
                    .filter(|&t| t != INVALID_TILE_SLOT)
                else {
                    return MidInstallOutcome::Rejected;
                };
                let victim_inst_slot = self.mid_tile_owner[victim_tile as usize];
                if victim_inst_slot != INVALID_TILE_SLOT {
                    let v_idx = victim_inst_slot as usize;
                    self.mid_tile_slots[v_idx] = INVALID_TILE_SLOT;
                    self.slot_alpha_mask[v_idx] &= !ALPHA_SRC_MID;
                    let old_flags = self.gpu_instances[v_idx].flags();
                    self.gpu_instances[v_idx].mid_tile_slot = INVALID_TILE_SLOT;
                    self.gpu_instances[v_idx].set_flags(old_flags & !BASE_FLAG_HAS_MID);
                    self.sync_slot_alpha(v_idx, &mut chunk_vis);
                    self.mark_dirty(victim_inst_slot);
                    evicted_id = Some(self.image_ids[v_idx]);
                }
                self.mid_tile_slots[slot_idx] = victim_tile;
                self.mid_tile_owner[victim_tile as usize] = slot;
                victim_tile
            } else {
                return MidInstallOutcome::Rejected;
            }
        };

        let per_layer = self.mid_tiles_per_layer();
        let layer = mid_slot / per_layer;
        debug_assert!(layer < self.mid_allocated_layers);
        let rem = mid_slot % per_layer;
        let tx = rem % self.mid_tiles_per_axis;
        let ty = rem / self.mid_tiles_per_axis;

        if tile.has_alpha {
            self.slot_alpha_mask[slot_idx] |= ALPHA_SRC_MID;
        } else {
            self.slot_alpha_mask[slot_idx] &= !ALPHA_SRC_MID;
        }
        let half_extents = half_extents_from_size(Some(tile.source_size));
        let old_flags = self.gpu_instances[slot_idx].flags();
        self.gpu_instances[slot_idx].half_extents = half_extents;
        self.gpu_instances[slot_idx].mid_tile_slot = mid_slot;
        self.gpu_instances[slot_idx].set_flags(old_flags | BASE_FLAG_HAS_MID);
        if self.tile_slots[slot_idx] == INVALID_TILE_SLOT {
            self.gpu_instances[slot_idx].set_avg_rgb([
                tile.avg_rgba[0],
                tile.avg_rgba[1],
                tile.avg_rgba[2],
            ]);
        }
        self.sync_slot_alpha(slot_idx, &mut chunk_vis);
        self.mark_dirty(slot);

        bridge
            .pending_mid_tile_uploads
            .retain(|u| u.tile_slot != mid_slot && u.image_id != image_id);
        bridge.pending_mid_tile_uploads.push(GpuTileUpload {
            image_id,
            tile_slot: mid_slot,
            layer,
            tx,
            ty,
            format: self.mid_tile_format(),
            tile_side: MID_TILE_SIDE,
            mip_levels: MID_TILE_MIP_LEVELS,
            mips: tile.mips,
        });

        if let Some(vid) = evicted_id {
            tiers.set_resident_mid(vid, false);
        }
        tiers.set_resident_mid(image_id, true);

        MidInstallOutcome::Installed {
            evicted: evicted_id,
        }
    }

    fn find_farthest_tile_slot(&self, camera_pos: Vec3, exclude_inst: u32) -> Option<u32> {
        let mut best_tile = None;
        let mut best_dist_sq = -1.0f32;
        for (tile_slot, &inst_slot) in self.tile_owner.iter().enumerate() {
            if inst_slot == INVALID_TILE_SLOT || inst_slot == exclude_inst {
                continue;
            }
            let c = self.gpu_instances[inst_slot as usize].center_and_scale;
            let d = Vec3::new(c[0], c[1], c[2]).distance_squared(camera_pos);
            if d > best_dist_sq {
                best_dist_sq = d;
                best_tile = Some(tile_slot as u32);
            }
        }
        best_tile
    }

    /// Marks whether a full-res Hero billboard currently draws `image_id`
    /// (preventing z-fighting while keeping the Tier-0 tile resident for
    /// instant demotion on Hero eviction).
    pub fn set_hidden_by_hero(&mut self, image_id: usize, hidden: bool) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let inst = &mut self.gpu_instances[slot as usize];
        let old = inst.flags();
        let next = if hidden {
            old | BASE_FLAG_HIDDEN_BY_HERO
        } else {
            old & !BASE_FLAG_HIDDEN_BY_HERO
        };
        if next != old {
            inst.set_flags(next);
            self.mark_dirty(slot);
        }
    }

    /// Marks whether `image_id` is unmatched by the active score overlay and
    /// therefore subject to the uniform `score_dim_factor` multiplier.
    pub fn set_score_dimmed(&mut self, image_id: usize, dimmed: bool) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let inst = &mut self.gpu_instances[slot as usize];
        let old = inst.flags();
        let next = if dimmed {
            old | BASE_FLAG_SCORE_DIMMED
        } else {
            old & !BASE_FLAG_SCORE_DIMMED
        };
        if next != old {
            inst.set_flags(next);
            self.mark_dirty(slot);
        }
    }

    /// Updates the uniform linear-light score-dimming multiplier applied in
    /// `base_billboard.wgsl` without touching any per-instance buffer slots.
    pub fn set_score_dim_factor(&mut self, factor: f32) {
        self.score_dim_factor = factor.clamp(0.0, 1.0);
    }

    #[cfg(test)]
    pub fn score_dim_factor(&self) -> f32 {
        self.score_dim_factor
    }

    #[cfg(test)]
    pub fn is_score_dimmed(&self, image_id: usize) -> bool {
        self.id_to_slot.get(&image_id).is_some_and(|&slot| {
            (self.gpu_instances[slot as usize].flags() & BASE_FLAG_SCORE_DIMMED) != 0
        })
    }

    #[cfg(test)]
    pub fn dirty_slot_count(&self) -> usize {
        self.dirty_slots.len()
    }

    /// Withholds a base billboard while an opening folder animation flies it
    /// out, mirroring [`crate::point_cloud::PointCloud::set_point_withheld`].
    pub fn set_withheld(&mut self, image_id: usize, withheld: bool) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let inst = &mut self.gpu_instances[slot as usize];
        let old = inst.flags();
        let next = if withheld {
            old | BASE_FLAG_WITHHELD
        } else {
            old & !BASE_FLAG_WITHHELD
        };
        if next != old {
            inst.set_flags(next);
            self.mark_dirty(slot);
        }
    }

    /// Moves a single base billboard (manual drag / placement edit) in O(1)
    /// without rebuilding any mesh, expanding its chunk's AABB if needed.
    pub fn set_position(
        &mut self,
        image_id: usize,
        position: Vec3,
        aabbs: Option<&mut Query<&mut Aabb, With<BaseAtlasChunkEntity>>>,
    ) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let slot_idx = slot as usize;
        let inst = &mut self.gpu_instances[slot_idx];
        if inst.center_and_scale[0] == position.x
            && inst.center_and_scale[1] == position.y
            && inst.center_and_scale[2] == position.z
        {
            return;
        }
        inst.center_and_scale[0] = position.x;
        inst.center_and_scale[1] = position.y;
        inst.center_and_scale[2] = position.z;
        self.mark_moved(slot);
        self.mark_dirty(slot);

        let chunk_idx = self.chunk_of_slot[slot_idx] as usize;
        let pad = Vec3::splat(self.world_size * 0.90 * self.layout_scales[slot_idx].max(1.0));
        let chunk = &mut self.chunks[chunk_idx];
        let next_min = chunk.min.min(position - pad);
        let next_max = chunk.max.max(position + pad);
        if next_min != chunk.min || next_max != chunk.max {
            chunk.min = next_min;
            chunk.max = next_max;
            if let Some(aabb_q) = aabbs {
                let aabb = Aabb::from_min_max(chunk.min, chunk.max);
                if let Ok(mut e) = aabb_q.get_mut(chunk.opaque_entity) {
                    *e = aabb;
                }
                if let Ok(mut e) = aabb_q.get_mut(chunk.masked_entity) {
                    *e = aabb;
                }
            }
        }
    }

    /// Updates hover growth for a single base billboard in O(1).
    pub fn set_hover_growth(&mut self, image_id: usize, growth: f32) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let slot_idx = slot as usize;
        let clamped = growth.max(0.01);
        if (self.hover_growths[slot_idx] - clamped).abs() < 1e-4 {
            return;
        }
        self.hover_growths[slot_idx] = clamped;
        self.gpu_instances[slot_idx].center_and_scale[3] = self.layout_scales[slot_idx] * clamped;
        self.mark_moved(slot);
        self.mark_dirty(slot);
    }

    /// Invalidates BOTH Tier-0 Base and Tier-1 Mid tiles for `image_id` when
    /// its media revision/face path changed so it will re-encode cleanly.
    pub fn invalidate_tile(
        &mut self,
        image_id: usize,
        new_point: &BillboardPoint,
        mut chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        tiers: &mut BillboardTierStore,
    ) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            tiers.set_resident_base(image_id, false);
            tiers.set_resident_mid(image_id, false);
            return;
        };
        let slot_idx = slot as usize;
        self.visual_hashes[slot_idx] = point_visual_hash(new_point);

        let mut dirty = false;
        let tile_slot = self.tile_slots[slot_idx];
        if tile_slot != INVALID_TILE_SLOT {
            self.tile_slots[slot_idx] = INVALID_TILE_SLOT;
            self.tile_owner[tile_slot as usize] = INVALID_TILE_SLOT;
            self.free_tile_slots.push(tile_slot);
            self.resident_tile_count = self.resident_tile_count.saturating_sub(1);
            self.slot_alpha_mask[slot_idx] &= !ALPHA_SRC_BASE;
            let old_flags = self.gpu_instances[slot_idx].flags();
            self.gpu_instances[slot_idx].tile_slot = INVALID_TILE_SLOT;
            self.gpu_instances[slot_idx].set_flags(old_flags & !BASE_FLAG_HAS_TILE);
            dirty = true;
        }
        tiers.set_resident_base(image_id, false);

        let mid_slot = self.mid_tile_slots[slot_idx];
        if mid_slot != INVALID_TILE_SLOT {
            self.mid_tile_slots[slot_idx] = INVALID_TILE_SLOT;
            self.mid_tile_owner[mid_slot as usize] = INVALID_TILE_SLOT;
            self.mid_free_tile_slots.push(mid_slot);
            self.mid_resident_tile_count = self.mid_resident_tile_count.saturating_sub(1);
            self.slot_alpha_mask[slot_idx] &= !ALPHA_SRC_MID;
            let old_flags = self.gpu_instances[slot_idx].flags();
            self.gpu_instances[slot_idx].mid_tile_slot = INVALID_TILE_SLOT;
            self.gpu_instances[slot_idx].set_flags(old_flags & !BASE_FLAG_HAS_MID);
            dirty = true;
        }
        tiers.set_resident_mid(image_id, false);

        if dirty {
            self.sync_slot_alpha(slot_idx, &mut chunk_vis);
            self.mark_dirty(slot);
        }
    }

    /// Immediate 2-tier convenience wrapper delegating to
    /// [`Self::enforce_budget_tiered`] with `effective_hero_side_cap = 0` and no
    /// slider debounce.
    #[cfg(test)]
    pub fn enforce_budget(
        &mut self,
        total_budget_bytes: usize,
        bridge: &mut BaseAtlasRenderBridge,
        materials: &mut Assets<BaseBillboardMaterial>,
        chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        tiers: &mut BillboardTierStore,
    ) -> (Vec<usize>, bool) {
        let res = self.enforce_budget_tiered(
            total_budget_bytes,
            0,
            false,
            None,
            None,
            Vec3::ZERO,
            bridge,
            materials,
            chunk_vis,
            tiers,
        );
        (res.evicted_base, res.base_grew)
    }

    /// Dynamically enforces Base and Mid VRAM budgets:
    /// - Live slider budget changes are debounced by [`BUDGET_SLIDER_DEBOUNCE_SECS`]
    ///   when `now_secs` is `Some(_)`, EXCEPT immediate execution for GPU yield
    ///   (`total_budget_bytes == 0`), session-driven policy overrides
    ///   (`immediate_override == true`), or Mid disable (`effective_hero_side_cap <= 512`).
    /// - Recomputes the VRAM partition AFTER Base resizes so shrinking Base
    ///   immediately unlocks Mid capacity instead of sticking at `0`.
    /// - Shrinking layers scores ALL resident tiles globally across ALL layers
    ///   via `tiers` (hidden-behind-Hero Mid tiles first, then lowest `v_mid` / `w`,
    ///   falling back to farthest distance) before relocating surviving high-layer
    ///   tiles into vacated low-layer slots.
    #[allow(clippy::too_many_arguments)]
    pub fn enforce_budget_tiered(
        &mut self,
        total_budget_bytes: usize,
        effective_hero_side_cap: u32,
        immediate_override: bool,
        now_secs: Option<f64>,
        view: Option<&ClassifierView<'_>>,
        camera_pos: Vec3,
        bridge: &mut BaseAtlasRenderBridge,
        materials: &mut Assets<BaseBillboardMaterial>,
        mut chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        tiers: &mut BillboardTierStore,
    ) -> AtlasBudgetEnforcement {
        let count = self.gpu_instances.len();
        if !self.active || count == 0 {
            return AtlasBudgetEnforcement::default();
        }

        let mid_disabled_now = total_budget_bytes == 0
            || (effective_hero_side_cap > 0 && effective_hero_side_cap <= MID_TILE_SIDE);
        let immediate = now_secs.is_none()
            || immediate_override
            || self.last_applied_was_override
            || total_budget_bytes == 0
            || (mid_disabled_now && (self.mid_allocated_layers > 0 || self.mid_max_layers_cap > 0))
            || effective_hero_side_cap != self.last_applied_hero_side_cap
            || self.last_applied_budget_bytes.is_none();

        if !immediate {
            let now = now_secs.unwrap();
            if self.last_applied_budget_bytes == Some(total_budget_bytes) {
                self.pending_budget_change = None;
                return AtlasBudgetEnforcement::default();
            }
            match self.pending_budget_change {
                Some((pending_bytes, started_at)) if pending_bytes == total_budget_bytes => {
                    if now - started_at < BUDGET_SLIDER_DEBOUNCE_SECS {
                        return AtlasBudgetEnforcement::default();
                    }
                }
                _ => {
                    self.pending_budget_change = Some((total_budget_bytes, now));
                    return AtlasBudgetEnforcement::default();
                }
            }
        }
        let budget_shrunk = total_budget_bytes == 0
            || self
                .last_applied_budget_bytes
                .is_some_and(|prev| total_budget_bytes < prev);
        let budget_or_cap_changed = self.last_applied_budget_bytes != Some(total_budget_bytes)
            || self.last_applied_hero_side_cap != effective_hero_side_cap;
        self.pending_budget_change = None;
        self.last_applied_budget_bytes = Some(total_budget_bytes);
        self.last_applied_hero_side_cap = effective_hero_side_cap;
        self.last_applied_was_override = immediate_override;
        if budget_shrunk && bridge.staging_ring_bytes() > 0 {
            bridge.queue_staging_release();
        }
        // Preserve `mid_growth_pending_bytes` across no-op frames with an
        // unchanged budget/cap (e.g. steady session ceiling) so Hero honors the
        // growth reservation before Mid retries.
        if budget_or_cap_changed {
            self.mid_growth_pending_bytes = 0;
            self.mid_growth_wait_frames = 0;
        }

        let base_partition =
            self.partition_budgets(total_budget_bytes, count, effective_hero_side_cap);
        let mut result = AtlasBudgetEnforcement::default();

        // --- 1. Tier-0 Base layer enforcement ---
        let per_layer = self.tiles_per_layer().max(1);
        let max_layers = base_partition.base_max_layers;
        let target_layers = if max_layers == 0 {
            0
        } else if self.allocated_layers > max_layers {
            max_layers
        } else {
            let needed_layers = (count as u32).div_ceil(per_layer).clamp(1, max_layers);
            self.allocated_layers.max(needed_layers)
        };
        if target_layers < self.allocated_layers {
            result.evicted_base = self.shrink_base_layers(
                target_layers,
                view,
                camera_pos,
                bridge,
                materials,
                &mut chunk_vis,
                tiers,
            );
        } else if target_layers > self.allocated_layers {
            let old_layers = self.allocated_layers;
            let target_slots = (target_layers * per_layer) as usize;
            let old_slots = self.tile_owner.len();
            self.tile_owner.resize(target_slots, INVALID_TILE_SLOT);
            for tile_slot in (old_slots as u32..target_slots as u32).rev() {
                self.free_tile_slots.push(tile_slot);
            }
            bridge.queue_base_alloc(
                AtlasAllocCommand {
                    layer_side: self.layer_side,
                    layer_count: target_layers,
                    format: self.base_tile_format(),
                    tile_side: BASE_TILE_SIDE,
                    mip_levels: BASE_TILE_MIP_LEVELS,
                    preserve_layers: old_layers,
                    relocations: Vec::new(),
                },
                0,
            );
            self.allocated_layers = target_layers;
            Self::touch_materials(bridge, materials);
            result.base_grew = true;
        }

        // --- 2. Tier-1 Mid cap & shrink enforcement (recomputed POST Base resize!) ---
        let post_base_partition =
            self.partition_budgets(total_budget_bytes, count, effective_hero_side_cap);
        let prev_mid_cap = self.mid_max_layers_cap;
        let next_mid_cap = if post_base_partition.mid_enabled {
            post_base_partition.mid_max_layers
        } else {
            0
        };
        self.mid_max_layers_cap = next_mid_cap;
        if next_mid_cap > prev_mid_cap {
            result.mid_grew = true;
        }
        if self.mid_allocated_layers > next_mid_cap {
            let base_usable = self.is_base_usable();
            result.evicted_mid = self.shrink_mid_layers(
                next_mid_cap,
                base_usable,
                view,
                camera_pos,
                bridge,
                materials,
                &mut chunk_vis,
                tiers,
            );
        }

        result
    }

    fn retain_valid_pending_uploads(&self, bridge: &mut BaseAtlasRenderBridge) {
        bridge.pending_tile_uploads.retain(|u| {
            self.id_to_slot
                .get(&u.image_id)
                .is_some_and(|&slot| self.tile_slots[slot as usize] == u.tile_slot)
        });
        bridge.pending_mid_tile_uploads.retain(|u| {
            self.id_to_slot
                .get(&u.image_id)
                .is_some_and(|&slot| self.mid_tile_slots[slot as usize] == u.tile_slot)
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn shrink_base_layers(
        &mut self,
        target_layers: u32,
        view: Option<&ClassifierView<'_>>,
        camera_pos: Vec3,
        bridge: &mut BaseAtlasRenderBridge,
        materials: &mut Assets<BaseBillboardMaterial>,
        chunk_vis: &mut Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        tiers: &mut BillboardTierStore,
    ) -> Vec<usize> {
        // Fence any already-stale uploads (e.g. from same-frame `invalidate_tile`)
        // before Step A/B inspect or reuse low tile slots.
        self.retain_valid_pending_uploads(bridge);

        let per_layer = self.tiles_per_layer().max(1);
        let target_slots = (target_layers * per_layer) as usize;
        let retiring_bytes = self.base_allocated_vram_bytes();
        let mut evicted = Vec::new();

        // Step A: Global lowest-value eviction across ALL layers when resident
        // tiles exceed `target_slots` so high-layer foreground tiles survive
        // while low-layer behind-camera tiles are evicted first.
        if self.resident_tile_count > target_slots {
            let need_evict = self.resident_tile_count - target_slots;
            let mut candidates: Vec<(f32, usize, u32)> =
                Vec::with_capacity(self.resident_tile_count);
            for (tile_slot, &inst_slot) in self.tile_owner.iter().enumerate() {
                if inst_slot == INVALID_TILE_SLOT {
                    continue;
                }
                let idx = inst_slot as usize;
                let id = self.image_ids[idx];
                let rank = tiers.base_shrink_rank(id, view).unwrap_or_else(|| {
                    let c = self.gpu_instances[idx].center_and_scale;
                    -Vec3::new(c[0], c[1], c[2]).distance_squared(camera_pos)
                });
                candidates.push((rank, id, tile_slot as u32));
            }
            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, evicted_id, tile_slot) in candidates.iter().take(need_evict) {
                let inst_slot = self.tile_owner[tile_slot as usize];
                if inst_slot == INVALID_TILE_SLOT {
                    continue;
                }
                let idx = inst_slot as usize;
                self.tile_owner[tile_slot as usize] = INVALID_TILE_SLOT;
                self.tile_slots[idx] = INVALID_TILE_SLOT;
                self.slot_alpha_mask[idx] &= !ALPHA_SRC_BASE;
                let old_flags = self.gpu_instances[idx].flags();
                self.gpu_instances[idx].tile_slot = INVALID_TILE_SLOT;
                self.gpu_instances[idx].set_flags(old_flags & !BASE_FLAG_HAS_TILE);
                self.sync_slot_alpha(idx, chunk_vis);
                self.mark_dirty(inst_slot);
                self.resident_tile_count = self.resident_tile_count.saturating_sub(1);
                tiers.set_resident_base(evicted_id, false);
                evicted.push(evicted_id);
            }
        }
        // Drop pending uploads belonging to evicted owners BEFORE Step B moves
        // high-layer survivors into their vacated low slots!
        self.retain_valid_pending_uploads(bridge);

        // Step B: Collect free slots in `0..target_slots` and relocate surviving
        // tiles out of `target_slots..old_slots` on GPU.
        let mut low_free: Vec<u32> = (0..target_slots as u32)
            .rev()
            .filter(|&s| self.tile_owner[s as usize] == INVALID_TILE_SLOT)
            .collect();
        let gpu_preserved_layers = bridge
            .pending_atlas_alloc
            .as_ref()
            .map_or(self.allocated_layers, |cmd| cmd.preserve_layers);
        let pending_reloc_dsts: HashSet<(u32, u32, u32)> = bridge
            .pending_atlas_alloc
            .as_ref()
            .map(|cmd| {
                cmd.relocations
                    .iter()
                    .map(|r| (r.dst_layer, r.dst_tx, r.dst_ty))
                    .collect()
            })
            .unwrap_or_default();
        let mut relocations = Vec::new();
        for tile_slot in target_slots..self.tile_owner.len() {
            let inst_slot = self.tile_owner[tile_slot];
            if inst_slot == INVALID_TILE_SLOT {
                continue;
            }
            let idx = inst_slot as usize;
            let owner_id = self.image_ids[idx];
            let src_slot = tile_slot as u32;
            let src_layer = src_slot / per_layer;
            let src_rem = src_slot % per_layer;
            let src_tx = src_rem % self.tiles_per_axis;
            let src_ty = src_rem / self.tiles_per_axis;

            if target_layers > 0 {
                if let Some(dst_slot) = low_free.pop() {
                    let dst_layer = dst_slot / per_layer;
                    let dst_rem = dst_slot % per_layer;
                    let dst_tx = dst_rem % self.tiles_per_axis;
                    let dst_ty = dst_rem / self.tiles_per_axis;

                    bridge
                        .pending_tile_uploads
                        .retain(|u| u.tile_slot != dst_slot);
                    let mut relocated_in_pending = false;
                    for upload in &mut bridge.pending_tile_uploads {
                        if upload.image_id == owner_id && upload.tile_slot == src_slot {
                            upload.tile_slot = dst_slot;
                            upload.layer = dst_layer;
                            upload.tx = dst_tx;
                            upload.ty = dst_ty;
                            relocated_in_pending = true;
                        }
                    }
                    if !relocated_in_pending
                        && (src_layer < gpu_preserved_layers
                            || pending_reloc_dsts.contains(&(src_layer, src_tx, src_ty)))
                    {
                        relocations.push(GpuTileRelocation {
                            src_layer,
                            src_tx,
                            src_ty,
                            dst_layer,
                            dst_tx,
                            dst_ty,
                        });
                    }
                    self.tile_owner[dst_slot as usize] = inst_slot;
                    self.tile_slots[idx] = dst_slot;
                    self.gpu_instances[idx].tile_slot = dst_slot;
                    self.mark_dirty(inst_slot);
                    continue;
                }
            }

            // Fallback (unreachable when Step A evicted to <= target_slots).
            self.tile_slots[idx] = INVALID_TILE_SLOT;
            self.slot_alpha_mask[idx] &= !ALPHA_SRC_BASE;
            let old_flags = self.gpu_instances[idx].flags();
            self.gpu_instances[idx].tile_slot = INVALID_TILE_SLOT;
            self.gpu_instances[idx].set_flags(old_flags & !BASE_FLAG_HAS_TILE);
            self.sync_slot_alpha(idx, chunk_vis);
            self.mark_dirty(inst_slot);
            self.resident_tile_count = self.resident_tile_count.saturating_sub(1);
            tiers.set_resident_base(owner_id, false);
            evicted.push(owner_id);
        }

        self.tile_owner.truncate(target_slots);
        self.free_tile_slots = low_free;
        self.retain_valid_pending_uploads(bridge);
        bridge
            .pending_tile_uploads
            .retain(|u| u.layer < target_layers);
        if target_layers == 0 {
            bridge.queue_base_release(retiring_bytes);
        } else {
            bridge.queue_base_alloc(
                AtlasAllocCommand {
                    layer_side: self.layer_side,
                    layer_count: target_layers,
                    format: self.base_tile_format(),
                    tile_side: BASE_TILE_SIDE,
                    mip_levels: BASE_TILE_MIP_LEVELS,
                    preserve_layers: target_layers.min(gpu_preserved_layers),
                    relocations,
                },
                retiring_bytes,
            );
        }
        self.allocated_layers = target_layers;
        Self::touch_materials(bridge, materials);
        evicted
    }

    #[allow(clippy::too_many_arguments)]
    fn shrink_mid_layers(
        &mut self,
        target_layers: u32,
        base_usable: bool,
        view: Option<&ClassifierView<'_>>,
        camera_pos: Vec3,
        bridge: &mut BaseAtlasRenderBridge,
        materials: &mut Assets<BaseBillboardMaterial>,
        chunk_vis: &mut Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        tiers: &mut BillboardTierStore,
    ) -> Vec<usize> {
        self.retain_valid_pending_uploads(bridge);

        let per_layer = self.mid_tiles_per_layer().max(1);
        let target_slots = (target_layers * per_layer) as usize;
        let retiring_bytes = self.mid_allocated_vram_bytes();
        let mut evicted = Vec::new();

        // Step A: Global lowest-value Mid eviction across ALL layers
        // (hidden-behind-Hero Mid tiles first, then lowest `v_mid`).
        if self.mid_resident_tile_count > target_slots {
            let need_evict = self.mid_resident_tile_count - target_slots;
            let mut candidates: Vec<(bool, f32, usize, u32)> =
                Vec::with_capacity(self.mid_resident_tile_count);
            for (mid_slot, &inst_slot) in self.mid_tile_owner.iter().enumerate() {
                if inst_slot == INVALID_TILE_SLOT {
                    continue;
                }
                let idx = inst_slot as usize;
                let id = self.image_ids[idx];
                let (is_visible, rank) = tiers
                    .mid_shrink_rank(id, view, base_usable)
                    .unwrap_or_else(|| {
                        let c = self.gpu_instances[idx].center_and_scale;
                        let is_vis =
                            (self.gpu_instances[idx].flags() & BASE_FLAG_HIDDEN_BY_HERO) == 0;
                        (
                            is_vis,
                            -Vec3::new(c[0], c[1], c[2]).distance_squared(camera_pos),
                        )
                    });
                candidates.push((is_visible, rank, id, mid_slot as u32));
            }
            candidates.sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.total_cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for &(_, _, evicted_id, mid_slot) in candidates.iter().take(need_evict) {
                let inst_slot = self.mid_tile_owner[mid_slot as usize];
                if inst_slot == INVALID_TILE_SLOT {
                    continue;
                }
                let idx = inst_slot as usize;
                self.mid_tile_owner[mid_slot as usize] = INVALID_TILE_SLOT;
                self.mid_tile_slots[idx] = INVALID_TILE_SLOT;
                self.slot_alpha_mask[idx] &= !ALPHA_SRC_MID;
                let old_flags = self.gpu_instances[idx].flags();
                self.gpu_instances[idx].mid_tile_slot = INVALID_TILE_SLOT;
                self.gpu_instances[idx].set_flags(old_flags & !BASE_FLAG_HAS_MID);
                self.sync_slot_alpha(idx, chunk_vis);
                self.mark_dirty(inst_slot);
                self.mid_resident_tile_count = self.mid_resident_tile_count.saturating_sub(1);
                tiers.set_resident_mid(evicted_id, false);
                evicted.push(evicted_id);
            }
        }
        // Drop pending Mid uploads belonging to evicted owners BEFORE Step B
        // moves high-layer survivors into their vacated low slots!
        self.retain_valid_pending_uploads(bridge);

        // Step B: Relocate surviving Mid tiles out of truncated high layers.
        let mut low_free: Vec<u32> = (0..target_slots as u32)
            .rev()
            .filter(|&s| self.mid_tile_owner[s as usize] == INVALID_TILE_SLOT)
            .collect();
        let gpu_preserved_layers = bridge
            .pending_mid_atlas_alloc
            .as_ref()
            .map_or(self.mid_allocated_layers, |cmd| cmd.preserve_layers);
        let pending_reloc_dsts: HashSet<(u32, u32, u32)> = bridge
            .pending_mid_atlas_alloc
            .as_ref()
            .map(|cmd| {
                cmd.relocations
                    .iter()
                    .map(|r| (r.dst_layer, r.dst_tx, r.dst_ty))
                    .collect()
            })
            .unwrap_or_default();
        let mut relocations = Vec::new();
        for mid_slot in target_slots..self.mid_tile_owner.len() {
            let inst_slot = self.mid_tile_owner[mid_slot];
            if inst_slot == INVALID_TILE_SLOT {
                continue;
            }
            let idx = inst_slot as usize;
            let owner_id = self.image_ids[idx];
            let src_slot = mid_slot as u32;
            let src_layer = src_slot / per_layer;
            let src_rem = src_slot % per_layer;
            let src_tx = src_rem % self.mid_tiles_per_axis;
            let src_ty = src_rem / self.mid_tiles_per_axis;

            if target_layers > 0 {
                if let Some(dst_slot) = low_free.pop() {
                    let dst_layer = dst_slot / per_layer;
                    let dst_rem = dst_slot % per_layer;
                    let dst_tx = dst_rem % self.mid_tiles_per_axis;
                    let dst_ty = dst_rem / self.mid_tiles_per_axis;

                    bridge
                        .pending_mid_tile_uploads
                        .retain(|u| u.tile_slot != dst_slot);
                    let mut relocated_in_pending = false;
                    for upload in &mut bridge.pending_mid_tile_uploads {
                        if upload.image_id == owner_id && upload.tile_slot == src_slot {
                            upload.tile_slot = dst_slot;
                            upload.layer = dst_layer;
                            upload.tx = dst_tx;
                            upload.ty = dst_ty;
                            relocated_in_pending = true;
                        }
                    }
                    if !relocated_in_pending
                        && (src_layer < gpu_preserved_layers
                            || pending_reloc_dsts.contains(&(src_layer, src_tx, src_ty)))
                    {
                        relocations.push(GpuTileRelocation {
                            src_layer,
                            src_tx,
                            src_ty,
                            dst_layer,
                            dst_tx,
                            dst_ty,
                        });
                    }
                    self.mid_tile_owner[dst_slot as usize] = inst_slot;
                    self.mid_tile_slots[idx] = dst_slot;
                    self.gpu_instances[idx].mid_tile_slot = dst_slot;
                    self.mark_dirty(inst_slot);
                    continue;
                }
            }

            self.mid_tile_slots[idx] = INVALID_TILE_SLOT;
            self.slot_alpha_mask[idx] &= !ALPHA_SRC_MID;
            let old_flags = self.gpu_instances[idx].flags();
            self.gpu_instances[idx].mid_tile_slot = INVALID_TILE_SLOT;
            self.gpu_instances[idx].set_flags(old_flags & !BASE_FLAG_HAS_MID);
            self.sync_slot_alpha(idx, chunk_vis);
            self.mark_dirty(inst_slot);
            self.mid_resident_tile_count = self.mid_resident_tile_count.saturating_sub(1);
            tiers.set_resident_mid(owner_id, false);
            evicted.push(owner_id);
        }

        self.mid_tile_owner.truncate(target_slots);
        self.mid_free_tile_slots = low_free;
        self.retain_valid_pending_uploads(bridge);
        bridge
            .pending_mid_tile_uploads
            .retain(|u| u.layer < target_layers);
        if target_layers == 0 {
            bridge.queue_mid_release(retiring_bytes);
        } else {
            bridge.queue_mid_alloc(
                AtlasAllocCommand {
                    layer_side: self.mid_layer_side,
                    layer_count: target_layers,
                    format: self.mid_tile_format(),
                    tile_side: MID_TILE_SIDE,
                    mip_levels: MID_TILE_MIP_LEVELS,
                    preserve_layers: target_layers.min(gpu_preserved_layers),
                    relocations,
                },
                retiring_bytes,
            );
        }
        self.mid_allocated_layers = target_layers;
        Self::touch_materials(bridge, materials);
        evicted
    }

    /// Enables or disables dual-tier atlas rendering (releases BOTH Base and
    /// Mid GPU atlas VRAM when Gaussian splats take over).
    pub fn set_active(
        &mut self,
        active: bool,
        bridge: &mut BaseAtlasRenderBridge,
        materials: &mut Assets<BaseBillboardMaterial>,
        tiers: &mut BillboardTierStore,
    ) {
        if self.active == active {
            return;
        }
        self.active = active;
        if !active {
            tiers.clear_all_resident_base();
            tiers.clear_all_resident_mid();
            self.mid_growth_pending_bytes = 0;
            self.mid_growth_wait_frames = 0;
            let mut touched = false;
            if self.allocated_layers > 0 {
                let retiring = self.base_allocated_vram_bytes();
                self.allocated_layers = 0;
                self.resident_tile_count = 0;
                self.free_tile_slots.clear();
                self.tile_owner.clear();
                bridge.queue_base_release(retiring);
                touched = true;
            }
            if self.mid_allocated_layers > 0 {
                let retiring = self.mid_allocated_vram_bytes();
                self.mid_allocated_layers = 0;
                self.mid_resident_tile_count = 0;
                self.mid_free_tile_slots.clear();
                self.mid_tile_owner.clear();
                bridge.queue_mid_release(retiring);
                touched = true;
            }
            for slot in 0..self.gpu_instances.len() {
                if self.tile_slots[slot] != INVALID_TILE_SLOT
                    || self.mid_tile_slots[slot] != INVALID_TILE_SLOT
                {
                    self.tile_slots[slot] = INVALID_TILE_SLOT;
                    self.mid_tile_slots[slot] = INVALID_TILE_SLOT;
                    self.slot_alpha_mask[slot] = 0;
                    let flags = self.gpu_instances[slot].flags();
                    self.gpu_instances[slot].tile_slot = INVALID_TILE_SLOT;
                    self.gpu_instances[slot].mid_tile_slot = INVALID_TILE_SLOT;
                    self.gpu_instances[slot].set_flags(
                        flags & !(BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_MID | BASE_FLAG_HAS_ALPHA),
                    );
                }
            }
            for chunk in &mut self.chunks {
                chunk.alpha_tiled_count = 0;
            }
            if touched {
                Self::touch_materials(bridge, materials);
            }
        }
    }

    /// Coalesces dirty instance slots into minimal contiguous `write_buffer`
    /// patches and appends them to `bridge`. Also fences any stale pending
    /// uploads whose owning tile was invalidated or evicted before extract.
    pub fn flush_dirty_instances(&mut self, bridge: &mut BaseAtlasRenderBridge) {
        // Any slot that moved last frame already had its CPU `prev_center_and_scale`
        // advanced to match `center_and_scale` at the end of that flush; upload one
        // settle patch if it did not move again this frame so its motion vector
        // returns to zero immediately.
        if !self.moved_last_frame.is_empty() {
            let prev_moved = std::mem::take(&mut self.moved_last_frame);
            for slot in prev_moved {
                if (slot as usize) < self.gpu_instances.len() {
                    self.mark_dirty(slot);
                }
            }
        }
        self.retain_valid_pending_uploads(bridge);
        if self.dirty_slots.is_empty() {
            return;
        }
        self.dirty_slots.sort_unstable();
        let mut run_start = self.dirty_slots[0];
        let mut run_end = run_start + 1;
        for &slot in &self.dirty_slots[1..] {
            if slot == run_end {
                run_end += 1;
            } else {
                bridge.pending_instance_patches.push(GpuInstancePatch {
                    start_slot: run_start,
                    instances: self.gpu_instances[run_start as usize..run_end as usize].to_vec(),
                });
                run_start = slot;
                run_end = slot + 1;
            }
        }
        bridge.pending_instance_patches.push(GpuInstancePatch {
            start_slot: run_start,
            instances: self.gpu_instances[run_start as usize..run_end as usize].to_vec(),
        });
        for &slot in &self.dirty_slots {
            let idx = slot as usize;
            self.dirty_bits[idx / 64] &= !(1u64 << (idx % 64));
        }
        self.dirty_slots.clear();

        // Advance CPU `prev_center_and_scale` after snapshotting this frame's
        // upload patches so next frame sees this frame's final pose as `prev`.
        if !self.moved_this_frame.is_empty() {
            for &slot in &self.moved_this_frame {
                let idx = slot as usize;
                self.moved_bits[idx / 64] &= !(1u64 << (idx % 64));
                if let Some(inst) = self.gpu_instances.get_mut(idx) {
                    inst.prev_center_and_scale = inst.center_and_scale;
                }
            }
            std::mem::swap(&mut self.moved_last_frame, &mut self.moved_this_frame);
        }
    }

    /// Fast chunk-culled ray pick over visible Tier-0 base billboards so hover,
    /// selection, drag, and right-click work on all 50k displayed images.
    #[allow(clippy::too_many_arguments)]
    pub fn nearest_hit(
        &self,
        ray_origin: Vec3,
        ray_direction: Vec3,
        camera_transform: &GlobalTransform,
        facing_axis: BillboardFacingAxis,
        slice_radius: f32,
        view_bounds: &ViewBounds,
    ) -> Option<BillboardHit> {
        if !self.active || (self.resident_tile_count == 0 && self.mid_resident_tile_count == 0) {
            return None;
        }
        let cam_pos = camera_transform.translation();
        let (_, cam_rot, _) = camera_transform.to_scale_rotation_translation();
        let cam_forward = cam_rot.mul_vec3(Vec3::NEG_Z);
        let cam_right = cam_rot.mul_vec3(Vec3::X);
        let cam_up = cam_rot.mul_vec3(Vec3::Y);
        let slice_sq = if slice_radius > 0.0 {
            slice_radius * slice_radius
        } else {
            0.0
        };
        let mut best: Option<BillboardHit> = None;
        for chunk in &self.chunks {
            let max_t = best.map_or(f32::INFINITY, |hit| hit.distance);
            if !ray_intersects_aabb(ray_origin, ray_direction, chunk.min, chunk.max, max_t) {
                continue;
            }
            for &slot in &chunk.slot_indices {
                let inst = self.gpu_instances[slot as usize];
                if !inst.is_base_visible() {
                    continue;
                }
                let center = Vec3::new(
                    inst.center_and_scale[0],
                    inst.center_and_scale[1],
                    inst.center_and_scale[2],
                );
                let to_bb = center - cam_pos;
                let dist_sq = to_bb.length_squared();
                if dist_sq > 1e-6 && to_bb.dot(cam_forward) <= 0.0 {
                    continue;
                }
                if slice_sq > 0.0 && dist_sq < slice_sq {
                    continue;
                }
                if view_bounds.is_beyond(cam_pos, center, inst.center_and_scale[3]) {
                    continue;
                }
                let (right, up, normal) = cpu_billboard_basis(
                    center,
                    cam_pos,
                    cam_right,
                    cam_up,
                    cam_forward,
                    facing_axis,
                );
                let denom = ray_direction.dot(normal);
                if denom.abs() <= 1e-6 {
                    continue;
                }
                let t = (center - ray_origin).dot(normal) / denom;
                if t <= 0.0 || best.is_some_and(|hit| t >= hit.distance) {
                    continue;
                }
                let hit_offset = (ray_origin + ray_direction * t) - center;
                let scale = inst.center_and_scale[3] * self.world_size;
                let hx = inst.half_extents[0] * scale;
                let hy = inst.half_extents[1] * scale;
                if hit_offset.dot(right).abs() <= hx && hit_offset.dot(up).abs() <= hy {
                    best = Some(BillboardHit {
                        image_id: self.image_ids[slot as usize],
                        distance: t,
                    });
                }
            }
        }
        best
    }
}

/// Read-only picking helper bundling the Tier-0 base atlas with the facing,
/// slice, and view-bounds parameters it needs for ray picking.
#[derive(SystemParam)]
pub(crate) struct BasePickContext<'w> {
    pub(crate) atlas: Option<Res<'w, BaseBillboardAtlas>>,
    facing: Option<Res<'w, BillboardFacingSettings>>,
    controls: Option<Res<'w, spatial_viewer_ui::ControlPanelState>>,
    view_bounds: Option<Res<'w, ViewBounds>>,
}

impl BasePickContext<'_> {
    /// The nearest picture under a ray, whatever shows it: its loaded
    /// billboard, an atlas tile or a morph.
    pub(crate) fn nearest_shown_picture(
        &self,
        ray_origin: Vec3,
        ray_direction: Vec3,
        camera_transform: &GlobalTransform,
        billboard_size: f32,
        billboards: &Query<(&MediaBillboard, &GlobalTransform, &Visibility)>,
        morph: &ImageMorph,
    ) -> Option<BillboardHit> {
        let hero_hit =
            nearest_picture_hit(ray_origin, ray_direction, billboard_size, billboards, morph);
        if morph.is_displacing() {
            return hero_hit;
        }
        self.combine_hit(hero_hit, ray_origin, ray_direction, camera_transform)
    }

    pub(crate) fn combine_hit(
        &self,
        hero_hit: Option<BillboardHit>,
        ray_origin: Vec3,
        ray_direction: Vec3,
        camera_transform: &GlobalTransform,
    ) -> Option<BillboardHit> {
        combine_billboard_hit(
            self.atlas.as_deref(),
            self.facing.as_deref(),
            self.controls.as_deref(),
            self.view_bounds.as_deref(),
            hero_hit,
            ray_origin,
            ray_direction,
            camera_transform,
        )
    }
}

/// Mutable picking helper for hover (picks against Tier-0 and updates hover
/// growth scale in O(1)).
#[derive(SystemParam)]
pub(crate) struct BaseHoverContext<'w> {
    pub(crate) atlas: Option<ResMut<'w, BaseBillboardAtlas>>,
    facing: Option<Res<'w, BillboardFacingSettings>>,
    controls: Option<Res<'w, spatial_viewer_ui::ControlPanelState>>,
    view_bounds: Option<Res<'w, ViewBounds>>,
}

impl BaseHoverContext<'_> {
    pub(crate) fn combine_hit(
        &self,
        hero_hit: Option<BillboardHit>,
        ray_origin: Vec3,
        ray_direction: Vec3,
        camera_transform: &GlobalTransform,
    ) -> Option<BillboardHit> {
        combine_billboard_hit(
            self.atlas.as_deref(),
            self.facing.as_deref(),
            self.controls.as_deref(),
            self.view_bounds.as_deref(),
            hero_hit,
            ray_origin,
            ray_direction,
            camera_transform,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_billboard_hit(
    atlas: Option<&BaseBillboardAtlas>,
    facing: Option<&BillboardFacingSettings>,
    controls: Option<&spatial_viewer_ui::ControlPanelState>,
    view_bounds: Option<&ViewBounds>,
    hero_hit: Option<BillboardHit>,
    ray_origin: Vec3,
    ray_direction: Vec3,
    camera_transform: &GlobalTransform,
) -> Option<BillboardHit> {
    if view_bounds.is_some_and(|bounds| bounds.drawn_elsewhere.is_some()) {
        return hero_hit;
    }
    let base_hit = atlas.and_then(|atlas| {
        let axis = facing.map_or(BillboardFacingAxis::All, |f| f.axis);
        let slice_radius =
            controls.map_or(0.0, |c| (c.slice_depth_cells() * atlas.world_size).max(0.0));
        let default_bounds = ViewBounds::default();
        let bounds = view_bounds.unwrap_or(&default_bounds);
        atlas.nearest_hit(
            ray_origin,
            ray_direction,
            camera_transform,
            axis,
            slice_radius,
            bounds,
        )
    });
    match (hero_hit, base_hit) {
        (Some(a), Some(b)) => Some(if b.distance < a.distance { b } else { a }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Updates the shared dual-tier (Base + Mid) billboard uniform block once per
/// frame from the active camera, facing mode, cutaway slice, view bounds, and
/// splat toggle, and flushes coalesced dirty instance patches to the render
/// bridge.
///
/// Note: Dynamic VRAM budget enforcement runs BEFORE Hero budget calculation
/// and BEFORE `apply_point_cloud_edits` (in `enforce_billboard_atlas_budget`) so
/// atlas shrinks and `PointCloud` fallback reveals land in the exact same frame.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_base_atlas_frame(
    mut atlas: ResMut<BaseBillboardAtlas>,
    mut bridge: ResMut<BaseAtlasRenderBridge>,
    mut materials: ResMut<Assets<BaseBillboardMaterial>>,
    facing: Res<BillboardFacingSettings>,
    view_bounds: Res<ViewBounds>,
    controls: Res<spatial_viewer_ui::ControlPanelState>,
    splat_active: Res<SplatActive>,
    mut tiers: ResMut<BillboardTierStore>,
    camera_query: Query<&Transform, With<FlyCamera>>,
) {
    let active = !splat_active.0;
    atlas.set_active(active, &mut bridge, &mut materials, &mut tiers);
    atlas.flush_dirty_instances(&mut bridge);

    let Ok(cam) = camera_query.single() else {
        return;
    };
    let cam_pos = cam.translation;
    let cam_forward = cam.rotation.mul_vec3(Vec3::NEG_Z);
    let cam_right = cam.rotation.mul_vec3(Vec3::X);
    let cam_up = cam.rotation.mul_vec3(Vec3::Y);
    let world_size = atlas.world_size;
    let slice_radius = (controls.slice_depth_cells() * world_size).max(0.0);
    let slice_sq = slice_radius * slice_radius;
    let bounds_r = if view_bounds.radius.is_finite() {
        view_bounds.radius
    } else {
        0.0
    };
    let facing_mode = match facing.axis {
        BillboardFacingAxis::All => 0.0,
        BillboardFacingAxis::X => 1.0,
        BillboardFacingAxis::Y => 2.0,
        BillboardFacingAxis::Z => 3.0,
    };
    let (prev_pos, prev_right, prev_up, prev_ws, prev_facing, prev_valid) = match atlas.prev_camera
    {
        Some((p, r, u, ws, fm)) => (p, r, u, ws, fm, 1.0),
        None => (cam_pos, cam_right, cam_up, world_size, facing_mode, 0.0),
    };
    atlas.prev_camera = Some((cam_pos, cam_right, cam_up, world_size, facing_mode));

    let base_visible = active && view_bounds.drawn_elsewhere.is_none();
    let tiles_per_axis = atlas.tiles_per_axis.max(1) as f32;
    let mid_tiles_per_axis = atlas.mid_tiles_per_axis.max(1) as f32;
    let base_uniforms = BaseBillboardUniforms {
        camera_pos_and_world_size: [cam_pos.x, cam_pos.y, cam_pos.z, world_size],
        camera_forward_and_slice_sq: [cam_forward.x, cam_forward.y, cam_forward.z, slice_sq],
        camera_right_and_bounds: [cam_right.x, cam_right.y, cam_right.z, bounds_r],
        camera_up_and_facing: [cam_up.x, cam_up.y, cam_up.z, facing_mode],
        atlas_params: [
            tiles_per_axis,
            1.0 / tiles_per_axis,
            BASE_TILE_SIDE as f32,
            (BASE_TILE_MIP_LEVELS - 1) as f32,
        ],
        mid_atlas_params: [
            mid_tiles_per_axis,
            1.0 / mid_tiles_per_axis,
            MID_TILE_SIDE as f32,
            (MID_TILE_MIP_LEVELS - 1) as f32,
        ],
        pass_params: [
            0.0,
            if base_visible { 1.0 } else { 0.0 },
            prev_valid,
            atlas.score_dim_factor,
        ],
        prev_camera_pos_and_world_size: [prev_pos.x, prev_pos.y, prev_pos.z, prev_ws],
        prev_camera_right: [prev_right.x, prev_right.y, prev_right.z, 0.0],
        prev_camera_up_and_facing: [prev_up.x, prev_up.y, prev_up.z, prev_facing],
    };

    // Write uniforms in-place through the render bridge's persistent GPU
    // storage buffers only when changed — never mutating `Assets<BaseBillboardMaterial>`
    // or triggering bind-group recreation per frame.
    if bridge.opaque_uniforms_handle.is_some() && bridge.last_sent_uniforms != Some(base_uniforms) {
        bridge.last_sent_uniforms = Some(base_uniforms);
        bridge.pending_uniforms = Some(base_uniforms);
    }
}

fn half_extents_from_size(source_size: Option<UVec2>) -> [f32; 2] {
    match source_size {
        Some(size) if size.x > 0 && size.y > 0 => {
            let longest = size.x.max(size.y) as f32;
            [size.x as f32 / longest * 0.5, size.y as f32 / longest * 0.5]
        }
        _ => [0.5, 0.5],
    }
}

pub(crate) fn point_visual_hash(point: &BillboardPoint) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    point.point_key.hash(&mut hasher);
    point.display_face_path.hash(&mut hasher);
    point.media_rev.hash(&mut hasher);
    point.is_video.hash(&mut hasher);
    std::mem::discriminant(&point.status).hash(&mut hasher);
    match &point.tile {
        None => 0u8.hash(&mut hasher),
        Some(crate::kind_tile::TileFace::Kind { kind, label }) => {
            1u8.hash(&mut hasher);
            kind.badge.hash(&mut hasher);
            label.hash(&mut hasher);
        }
        Some(crate::kind_tile::TileFace::StatusCard(card)) => {
            2u8.hash(&mut hasher);
            card.cache_key().hash(&mut hasher);
        }
    }
    hasher.finish()
}

fn base_chunk_cell_size(positions: &[Vec3], target_points: usize) -> f32 {
    if positions.len() <= target_points {
        return f32::MAX.sqrt();
    }
    let mut min = positions[0];
    let mut max = positions[0];
    for &p in positions.iter().skip(1) {
        min = min.min(p);
        max = max.max(p);
    }
    let extent = max - min;
    let max_extent = extent.x.max(extent.y).max(extent.z).max(1.0);
    let cells_per_axis = (positions.len() as f32 / target_points as f32)
        .cbrt()
        .ceil()
        .max(1.0);
    (max_extent / cells_per_axis).max(1.0)
}

fn build_static_chunk_mesh(positions: &[Vec3], slot_indices: &[u32]) -> Mesh {
    let count = slot_indices.len();
    let mut mesh_positions = Vec::with_capacity(count * 4);
    let mut mesh_uv0 = Vec::with_capacity(count * 4);
    let mut mesh_uv1 = Vec::with_capacity(count * 4);
    let mut mesh_indices = Vec::with_capacity(count * 6);

    for &slot in slot_indices {
        let base = mesh_positions.len() as u32;
        let (center, slot_f) = if slot == INVALID_TILE_SLOT {
            ([0.0, 0.0, 0.0], -1.0)
        } else {
            (positions[slot as usize].to_array(), slot as f32)
        };
        mesh_positions.extend_from_slice(&[center; 4]);
        mesh_uv0.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        mesh_uv1.extend_from_slice(&[[slot_f, 0.0]; 4]);
        mesh_indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }

    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, mesh_positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, mesh_uv0)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, mesh_uv1)
    .with_inserted_indices(Indices::U32(mesh_indices))
}

fn ray_intersects_aabb(origin: Vec3, ray_dir: Vec3, min: Vec3, max: Vec3, max_t: f32) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for axis in 0..3 {
        let d = ray_dir[axis];
        if d.abs() <= 1e-8 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return false;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (min[axis] - origin[axis]) * inv;
            let mut t2 = (max[axis] - origin[axis]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmax < tmin {
                return false;
            }
        }
    }
    tmax >= tmin
}

fn cpu_billboard_basis(
    center: Vec3,
    cam_pos: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    cam_forward: Vec3,
    axis: BillboardFacingAxis,
) -> (Vec3, Vec3, Vec3) {
    let fixed_up = match axis {
        BillboardFacingAxis::All => return (cam_right, cam_up, -cam_forward),
        BillboardFacingAxis::X => Vec3::X,
        BillboardFacingAxis::Y => Vec3::Y,
        BillboardFacingAxis::Z => Vec3::Z,
    };
    let to_camera = cam_pos - center;
    let projected = to_camera - fixed_up * to_camera.dot(fixed_up);
    let normal = if projected.length_squared() > 1e-8 {
        projected.normalize()
    } else {
        let candidate = if fixed_up.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let fallback = candidate - fixed_up * candidate.dot(fixed_up);
        fallback.normalize_or(Vec3::X)
    };
    let right = fixed_up.cross(normal).normalize_or(Vec3::X);
    (right, fixed_up, normal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_decode::encode_base_tile_from_rgba;
    use image::{Rgba, RgbaImage};
    use spatial_api::PointStatus;

    #[test]
    fn atlas_submission_cannot_overlap_blas_compaction() {
        use bevy::ecs::schedule::{LogLevel, ScheduleBuildSettings};

        // Solari compacts BLAS after mesh allocation. Model its exclusive use of
        // the queue so Bevy flags any missing ordering without running a GPU.
        fn compact_blas(_: ResMut<RenderQueue>) {}

        let mut schedule = Render::base_schedule();
        schedule.set_build_settings(ScheduleBuildSettings {
            ambiguity_detection: LogLevel::Error,
            ..default()
        });
        schedule_base_atlas_uploads(&mut schedule);
        schedule.add_systems((
            allocate_and_free_meshes.in_set(RenderSystems::PrepareAssets),
            compact_blas
                .in_set(RenderSystems::PrepareAssets)
                .after(allocate_and_free_meshes),
        ));
        schedule.initialize(&mut World::new()).unwrap();
    }

    fn test_point(id: usize, pos: Vec3, size: UVec2) -> BillboardPoint {
        BillboardPoint {
            image_id: id,
            point_key: None,
            status: PointStatus::Ready,
            path: format!("mem://{id}.png").into(),
            display_face_path: Some(format!("mem://{id}.png").into()),
            position: pos,
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            semantic_target_eligible: false,
            is_video: false,
            duration_seconds: None,
            source_size: Some(size),
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        }
    }

    impl BaseBillboardAtlas {
        /// Shows one square picture at `position`, from a mid tile or a base
        /// one.
        pub(crate) fn showing_picture_at(position: Vec3, world_size: f32, mid: bool) -> Self {
            let point = test_point(1, position, UVec2::splat(1024));
            let world = World::new();
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut bridge = BaseAtlasRenderBridge::default();
            let mut tiers = BillboardTierStore::default();
            let mut atlas = Self::default();
            atlas.configure_device(
                BillboardTextureEncoding {
                    format: BillboardTextureFormat::Bc7,
                    max_texture_side: 4096,
                },
                16,
            );
            tiers.rebuild_for_points(std::slice::from_ref(&point), false, |_| 4 * 1024 * 1024);
            atlas.rebuild_for_points(
                &mut Commands::new(&mut queue, &world),
                &mut Assets::default(),
                &Assets::default(),
                &Assets::default(),
                &mut Assets::default(),
                &mut bridge,
                &[point],
                world_size,
                6 * 1024 * 1024 * 1024,
                false,
                &mut tiers,
            );
            if mid {
                let tile = EncodedMidTile {
                    source_size: UVec2::splat(1024),
                    avg_rgba: [128, 128, 128, 255],
                    has_alpha: false,
                    bc7: true,
                    mips: vec![0; MID_TILE_BC7_BYTES],
                };
                atlas.install_mid_tile_with_victim(
                    1,
                    tile,
                    &mut bridge,
                    None,
                    None,
                    None,
                    true,
                    false,
                    None,
                    &mut tiers,
                );
            } else {
                let tile = test_tile(1024, 1024, false);
                atlas.install_tile(1, tile, &mut bridge, None, Vec3::ZERO, &mut tiers);
            }
            assert!(atlas.is_tile_visible_on_base(1));
            atlas
        }
    }

    fn test_tile(width: u32, height: u32, with_alpha: bool) -> EncodedBaseTile {
        let mut img = RgbaImage::new(16, 16);
        for (x, _y, p) in img.enumerate_pixels_mut() {
            *p = Rgba([180, 100, 40, if with_alpha && x >= 8 { 0 } else { 255 }]);
        }
        encode_base_tile_from_rgba(img.as_raw(), 16, 16, UVec2::new(width, height), true)
    }

    #[test]
    fn gpu_base_instance_is_64_bytes_and_packs_flags_and_rgb_cleanly() {
        assert_eq!(std::mem::size_of::<GpuBaseInstance>(), 64);
        let mut inst = GpuBaseInstance::default();
        inst.set_flags(BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_ALPHA | BASE_FLAG_HAS_MID);
        inst.set_avg_rgb([12, 34, 56]);
        assert_eq!(
            inst.flags(),
            BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_ALPHA | BASE_FLAG_HAS_MID
        );
        assert_eq!((inst.flags_and_color >> 8) & 0xFF, 12);
        assert_eq!((inst.flags_and_color >> 16) & 0xFF, 34);
        assert_eq!((inst.flags_and_color >> 24) & 0xFF, 56);
    }

    #[test]
    fn base_atlas_50k_vram_planning_fits_comfortably_in_6_gib_budget() {
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 16_384,
            },
            2048,
        );
        let budget_6gib = 6144 * 1024 * 1024;
        let planned_9k = atlas.planned_vram_bytes(9_000, budget_6gib);
        let planned_50k = atlas.planned_vram_bytes(50_000, budget_6gib);
        // 9k -> 9 layers * 10.66 MiB = ~96 MiB
        assert!(planned_9k < 110 * 1024 * 1024);
        // 50k -> 49 layers * 10.66 MiB = ~523 MiB (< 10% of 6 GiB)
        assert!(planned_50k < 550 * 1024 * 1024);
        assert!(planned_50k > 500 * 1024 * 1024);
    }

    #[test]
    fn base_atlas_installs_evicts_and_coalesces_dirty_patches_without_leaking_slots() {
        let mut world = World::new();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<Image>>();
        world.init_resource::<Assets<ShaderStorageBuffer>>();
        world.init_resource::<Assets<BaseBillboardMaterial>>();

        let mut atlas = BaseBillboardAtlas::default();
        // Tiny 256x256 layer = 2x2 = 4 tiles per layer, 1 layer max -> 4 tile capacity.
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 256,
            },
            1,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();

        let points: Vec<BillboardPoint> = (0..6)
            .map(|i| {
                test_point(
                    i,
                    Vec3::new(0.0, 0.0, -(i as f32 + 1.0) * 10.0),
                    UVec2::new(200, 300),
                )
            })
            .collect();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);

        {
            let mut commands = world.commands();
            let mut meshes = Assets::<Mesh>::default();
            let images = Assets::<Image>::default();
            let buffers = Assets::<ShaderStorageBuffer>::default();
            let mut materials = Assets::<BaseBillboardMaterial>::default();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                64 * 1024 * 1024,
                false,
                &mut tiers,
            );
        }
        assert_eq!(atlas.tile_capacity(), 4);

        // Install 4 tiles -> fills capacity with zero evictions.
        for i in 0..4 {
            let evicted = atlas.install_tile(
                i,
                test_tile(200, 300, i == 1),
                &mut bridge,
                None,
                Vec3::ZERO,
                &mut tiers,
            );
            assert!(evicted.is_none());
            assert!(tiers.is_resident_base(i));
        }
        assert_eq!(atlas.resident_tile_count(), 4);

        // 5th tile must evict the farthest resident (image_id 3 at z = -40).
        let evicted = atlas.install_tile(
            4,
            test_tile(200, 300, false),
            &mut bridge,
            None,
            Vec3::ZERO,
            &mut tiers,
        );
        assert_eq!(evicted, Some(3));
        assert!(!atlas.has_tile(3));
        assert!(!tiers.is_resident_base(3));
        assert!(atlas.has_tile(4));
        assert!(tiers.is_resident_base(4));
        assert_eq!(atlas.resident_tile_count(), 4);

        // Toggle Hero hide/show and verify coalesced dirty patch upload.
        bridge.pending_instance_patches.clear();
        atlas.set_hidden_by_hero(0, true);
        atlas.set_hidden_by_hero(1, true);
        atlas.flush_dirty_instances(&mut bridge);
        assert!(!atlas.is_tile_visible_on_base(0));
        assert!(!atlas.is_tile_visible_on_base(1));
        assert!(atlas.is_tile_visible_on_base(2));
        // Slots 0 and 1 are adjacent -> must coalesce cleanly into one range!
        assert!(bridge
            .pending_instance_patches
            .iter()
            .any(|p| p.start_slot == 0 && p.instances.len() >= 2));
    }

    #[test]
    fn base_atlas_ray_pick_hits_nearest_visible_billboard_and_skips_hero_hidden() {
        let mut world = World::new();
        world.init_resource::<Assets<Mesh>>();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 512,
            },
            2,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let points = vec![
            test_point(10, Vec3::new(0.0, 0.0, -10.0), UVec2::new(1000, 1000)),
            test_point(20, Vec3::new(0.0, 0.0, -20.0), UVec2::new(1000, 1000)),
        ];
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        {
            let mut commands = world.commands();
            let mut meshes = Assets::<Mesh>::default();
            let images = Assets::<Image>::default();
            let buffers = Assets::<ShaderStorageBuffer>::default();
            let mut materials = Assets::<BaseBillboardMaterial>::default();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                64 * 1024 * 1024,
                false,
                &mut tiers,
            );
        }
        atlas.install_tile(
            10,
            test_tile(1000, 1000, false),
            &mut bridge,
            None,
            Vec3::ZERO,
            &mut tiers,
        );
        atlas.install_tile(
            20,
            test_tile(1000, 1000, false),
            &mut bridge,
            None,
            Vec3::ZERO,
            &mut tiers,
        );

        let cam = GlobalTransform::from_translation(Vec3::ZERO);
        let bounds = ViewBounds::default();
        let hit = atlas
            .nearest_hit(
                Vec3::ZERO,
                Vec3::NEG_Z,
                &cam,
                BillboardFacingAxis::All,
                0.0,
                &bounds,
            )
            .expect("should hit near base billboard");
        assert_eq!(hit.image_id, 10);

        // Once Hero hides 10, base ray pick passes straight through to 20.
        atlas.set_hidden_by_hero(10, true);
        let hit2 = atlas
            .nearest_hit(
                Vec3::ZERO,
                Vec3::NEG_Z,
                &cam,
                BillboardFacingAxis::All,
                0.0,
                &bounds,
            )
            .expect("should hit behind billboard");
        assert_eq!(hit2.image_id, 20);
    }

    #[test]
    fn shrinking_point_set_preserves_high_layer_tiles_and_budget_shrink_relocates_into_free_low_slots(
    ) {
        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        // 256x256 = 4 tiles/layer, max 4 layers.
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 256,
            },
            4,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();

        let all_points: Vec<BillboardPoint> = (0..8)
            .map(|i| test_point(i, Vec3::new(i as f32, 0.0, -10.0), UVec2::splat(256)))
            .collect();
        tiers.rebuild_for_points(&all_points, false, |_| 4 * 1024 * 1024);
        // Budget big enough for 4 layers (per_layer ~43 KiB -> 2 MiB gives 4 layers).
        let big_budget = 2 * 1024 * 1024;
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &all_points,
                4.0,
                big_budget,
                false,
                &mut tiers,
            );
        }
        assert_eq!(atlas.tile_capacity(), 8);
        for i in 0..8 {
            atlas.install_tile(
                i,
                test_tile(256, 256, false),
                &mut bridge,
                None,
                Vec3::ZERO,
                &mut tiers,
            );
        }
        // Clear pending extract state to simulate tiles already resident on GPU.
        bridge.pending_atlas_alloc = None;
        bridge.pending_tile_uploads.clear();

        // Keep only the 4 points whose tiles landed on layer 1 (slots 4..8).
        let high_points: Vec<BillboardPoint> = all_points
            .iter()
            .filter(|p| {
                let slot = atlas.id_to_slot[&p.image_id] as usize;
                atlas.tile_slots[slot] >= 4
            })
            .cloned()
            .collect();
        assert_eq!(high_points.len(), 4);

        tiers.rebuild_for_points(&high_points, false, |_| 4 * 1024 * 1024);
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &high_points,
                4.0,
                big_budget,
                true,
                &mut tiers,
            );
        }
        // Same-frame enforce_budget with unchanged budget must NOT shrink or evict.
        let (evicted, grew) =
            atlas.enforce_budget(big_budget, &mut bridge, &mut materials, None, &mut tiers);
        assert!(
            evicted.is_empty(),
            "shrinking point count must not evict surviving tiles"
        );
        assert!(!grew);
        for p in &high_points {
            assert!(atlas.has_tile(p.image_id));
            assert!(tiers.is_resident_base(p.image_id));
        }

        // Now shrink budget so max_layers == 1: all 4 surviving layer-1 tiles
        // must relocate into the 4 free layer-0 slots with zero evictions!
        let one_layer_budget = atlas.bytes_per_layer() * 5; // 20% = 1 layer
        assert_eq!(atlas.max_layers_for_budget(one_layer_budget), 1);
        let (evicted_shrink, grew_shrink) = atlas.enforce_budget(
            one_layer_budget,
            &mut bridge,
            &mut materials,
            None,
            &mut tiers,
        );
        assert!(
            evicted_shrink.is_empty(),
            "high-layer tiles should relocate into free low slots instead of evicting"
        );
        assert!(!grew_shrink);
        assert_eq!(atlas.tile_capacity(), 4);
        assert_eq!(atlas.resident_tile_count(), 4);
        for p in &high_points {
            assert!(atlas.has_tile(p.image_id));
            let inst_slot = atlas.id_to_slot[&p.image_id] as usize;
            assert!(atlas.tile_slots[inst_slot] < 4);
        }
        let alloc = bridge
            .pending_atlas_alloc
            .as_ref()
            .expect("shrink should queue an atlas alloc command");
        assert_eq!(alloc.layer_count, 1);
        assert_eq!(alloc.relocations.len(), 4);
    }

    #[test]
    fn chunk_entities_carry_no_auto_aabb_and_padded_bounds_cover_hovered_corners() {
        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();

        let points = vec![test_point(1, Vec3::new(3.0, 4.0, -5.0), UVec2::splat(512))];
        let world_size = 4.0;
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                world_size,
                64 * 1024 * 1024,
                false,
                &mut tiers,
            );
        }
        world.flush();
        assert_eq!(atlas.chunks.len(), 1);
        let chunk = &atlas.chunks[0];
        for entity in [chunk.opaque_entity, chunk.masked_entity] {
            let e_ref = world.entity(entity);
            assert!(
                e_ref.contains::<NoAutoAabb>(),
                "chunk entities must carry NoAutoAabb so Bevy does not strip billboard padding"
            );
            let aabb = e_ref.get::<Aabb>().expect("chunk Aabb");
            let expected_min = world_size * 0.89;
            assert!(
                aabb.half_extents.x >= expected_min
                    && aabb.half_extents.y >= expected_min
                    && aabb.half_extents.z >= expected_min,
                "padded half_extents {:?} must exceed hovered diagonal corner (>= {expected_min})",
                aabb.half_extents
            );
        }
    }

    #[test]
    fn rebuild_while_inactive_allocates_zero_layers_and_vram() {
        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();

        atlas.set_active(false, &mut bridge, &mut materials, &mut tiers);
        let points: Vec<BillboardPoint> = (0..16)
            .map(|i| test_point(i, Vec3::new(i as f32, 0.0, -10.0), UVec2::splat(256)))
            .collect();
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                256 * 1024 * 1024,
                false,
                &mut tiers,
            );
        }
        assert!(!atlas.is_active());
        assert_eq!(atlas.allocated_vram_bytes(), 0);
        assert_eq!(atlas.tile_capacity(), 0);
        assert!(bridge.pending_atlas_alloc.is_none());
    }

    #[test]
    fn rgba8_fallback_small_budget_does_not_starve_hero() {
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Rgba8,
                max_texture_side: 16_384,
            },
            256,
        );
        // One 4096x4096 RGBA8 mipmapped layer is ~85 MiB: must yield 0 layers on a 64 MiB cap
        // so Hero keeps the full 64 MiB instead of getting 0 bytes.
        assert_eq!(atlas.max_layers_for_budget(64 * 1024 * 1024), 0);
        assert_eq!(atlas.max_layers_for_budget(256 * 1024 * 1024), 1);
    }

    #[test]
    fn ray_intersects_aabb_handles_axis_parallel_ray_on_slab_plane_without_nan() {
        let min = Vec3::new(0.0, 0.0, -20.0);
        let max = Vec3::new(10.0, 10.0, -5.0);
        // Ray starts exactly on min.x with dir.x == 0 (previously 0.0 * inf = NaN).
        assert!(ray_intersects_aabb(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::NEG_Z,
            min,
            max,
            f32::INFINITY,
        ));
        assert!(!ray_intersects_aabb(
            Vec3::new(-0.1, 5.0, 0.0),
            Vec3::NEG_Z,
            min,
            max,
            f32::INFINITY,
        ));
    }

    #[test]
    fn point_visual_hash_distinguishes_status_and_tile_face_content() {
        let mut a = test_point(1, Vec3::ZERO, UVec2::splat(256));
        a.tile = Some(crate::kind_tile::TileFace::StatusCard(
            crate::kind_tile::StatusCardFace::new(
                crate::kind_tile::StatusCardKind::Queued,
                "job A",
                None,
            ),
        ));
        let mut b = a.clone();
        b.tile = Some(crate::kind_tile::TileFace::StatusCard(
            crate::kind_tile::StatusCardFace::new(
                crate::kind_tile::StatusCardKind::Failed,
                "job A",
                None,
            ),
        ));
        assert_ne!(point_visual_hash(&a), point_visual_hash(&b));
    }

    #[test]
    fn sync_base_atlas_frame_updates_uniforms_via_bridge_without_mutating_materials() {
        let mut app = App::new();
        app.add_plugins(bevy::asset::AssetPlugin::default())
            .init_asset::<Mesh>()
            .init_asset::<Image>()
            .init_asset::<ShaderStorageBuffer>()
            .init_asset::<BaseBillboardMaterial>()
            .init_resource::<BaseBillboardAtlas>()
            .init_resource::<BaseAtlasRenderBridge>()
            .init_resource::<BillboardTierStore>()
            .init_resource::<BillboardFacingSettings>()
            .init_resource::<ViewBounds>()
            .init_resource::<spatial_viewer_ui::ControlPanelState>()
            .init_resource::<SplatActive>()
            .add_systems(Update, sync_base_atlas_frame);

        let points = vec![test_point(1, Vec3::new(0.0, 0.0, -10.0), UVec2::splat(256))];
        {
            let world = app.world_mut();
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut atlas = world.remove_resource::<BaseBillboardAtlas>().unwrap();
            let mut bridge = world.remove_resource::<BaseAtlasRenderBridge>().unwrap();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            let mut meshes = world.remove_resource::<Assets<Mesh>>().unwrap();
            let images = world.remove_resource::<Assets<Image>>().unwrap();
            let buffers = world
                .remove_resource::<Assets<ShaderStorageBuffer>>()
                .unwrap();
            let mut materials = world
                .remove_resource::<Assets<BaseBillboardMaterial>>()
                .unwrap();
            tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
            {
                let mut commands = Commands::new(&mut queue, world);
                atlas.rebuild_for_points(
                    &mut commands,
                    &mut meshes,
                    &images,
                    &buffers,
                    &mut materials,
                    &mut bridge,
                    &points,
                    4.0,
                    256 * 1024 * 1024,
                    false,
                    &mut tiers,
                );
            }
            queue.apply(world);
            world.insert_resource(atlas);
            world.insert_resource(bridge);
            world.insert_resource(tiers);
            world.insert_resource(meshes);
            world.insert_resource(images);
            world.insert_resource(buffers);
            world.insert_resource(materials);
        }
        let cam = app
            .world_mut()
            .spawn((
                Transform::from_translation(Vec3::new(0.0, 0.0, 5.0)),
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.002,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
            ))
            .id();

        // Drain initial creation events.
        app.update();
        app.world_mut()
            .resource_mut::<Messages<AssetEvent<BaseBillboardMaterial>>>()
            .clear();

        // Move the camera on subsequent frames and verify uniforms flow through
        // the bridge without mutating Assets<BaseBillboardMaterial>.
        app.world_mut()
            .entity_mut(cam)
            .get_mut::<Transform>()
            .unwrap()
            .translation = Vec3::new(3.0, 1.0, 5.0);
        app.update();

        let bridge = app.world().resource::<BaseAtlasRenderBridge>();
        let uniforms = bridge
            .pending_uniforms
            .expect("moving camera must queue bridge uniform update");
        assert_eq!(uniforms.camera_pos_and_world_size[0], 3.0);

        let events = app
            .world()
            .resource::<Messages<AssetEvent<BaseBillboardMaterial>>>();
        let mut cursor = events.get_cursor();
        let modified_count = cursor
            .read(events)
            .filter(|e| matches!(e, AssetEvent::Modified { .. }))
            .count();
        assert_eq!(
            modified_count, 0,
            "camera movement must never emit AssetEvent::Modified on BaseBillboardMaterial"
        );
    }

    #[test]
    fn moving_base_billboard_emits_previous_pose_then_settles_to_zero_motion() {
        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();

        let mut tiers = BillboardTierStore::default();
        let points = vec![test_point(7, Vec3::new(1.0, 2.0, -10.0), UVec2::splat(256))];
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                256 * 1024 * 1024,
                false,
                &mut tiers,
            );
        }
        bridge.pending_instance_patches.clear();

        // Frame 1: move from (1,2,-10) to (4,5,-10); GPU patch must carry prev=(1,2,-10).
        atlas.set_position(7, Vec3::new(4.0, 5.0, -10.0), None);
        atlas.flush_dirty_instances(&mut bridge);
        assert_eq!(bridge.pending_instance_patches.len(), 1);
        let moved = bridge.pending_instance_patches[0].instances[0];
        assert_eq!(moved.center_and_scale, [4.0, 5.0, -10.0, 1.0]);
        assert_eq!(moved.prev_center_and_scale, [1.0, 2.0, -10.0, 1.0]);
        bridge.pending_instance_patches.clear();

        // Frame 2: stationary at (4,5,-10); must emit one settle patch with prev == curr.
        atlas.flush_dirty_instances(&mut bridge);
        assert_eq!(bridge.pending_instance_patches.len(), 1);
        let settled = bridge.pending_instance_patches[0].instances[0];
        assert_eq!(settled.center_and_scale, [4.0, 5.0, -10.0, 1.0]);
        assert_eq!(settled.prev_center_and_scale, [4.0, 5.0, -10.0, 1.0]);
        bridge.pending_instance_patches.clear();

        // Frame 3: still stationary -> zero redundant patches uploaded.
        atlas.flush_dirty_instances(&mut bridge);
        assert!(bridge.pending_instance_patches.is_empty());
    }

    #[test]
    fn budget_partition_working_set_caps_and_hero_side_cap_disable() {
        let mib = 1024 * 1024usize;
        let gib = 1024 * mib;
        let bc7_enc = BillboardTextureEncoding {
            format: BillboardTextureFormat::Bc7,
            max_texture_side: 16_384,
        };
        let rgba_enc = BillboardTextureEncoding {
            format: BillboardTextureFormat::Rgba8,
            max_texture_side: 16_384,
        };

        // Test across full slider range on 50k BC7 catalog.
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(bc7_enc, 256);

        let p0 = atlas.partition_budgets(0, 50_000, 0);
        assert!(!p0.mid_enabled);
        assert_eq!(p0.mid_max_tiles, 0);
        assert_eq!(p0.hero_budget_bytes, 0);

        let p256 = atlas.partition_budgets(256 * mib, 50_000, 0);
        assert!(
            !p256.mid_enabled,
            "256 MiB cannot fit >= 256 Mid tiles without starving Hero"
        );

        let p6g = atlas.partition_budgets(6 * gib, 50_000, 0);
        assert!(p6g.mid_enabled);
        assert_eq!(p6g.mid_max_tiles, MAX_MID_TILES_BC7);
        assert!(
            p6g.hero_budget_bytes as f64 / (6 * gib) as f64 > 0.75,
            "6 GiB must keep >75% for Hero, got {:.1}%",
            100.0 * p6g.hero_budget_bytes as f64 / (6 * gib) as f64
        );

        let p24g = atlas.partition_budgets(24 * gib, 50_000, 0);
        assert!(p24g.mid_enabled);
        assert_eq!(
            p24g.mid_max_tiles, MAX_MID_TILES_BC7,
            "BC7 Mid working set must stay capped at 2048 tiles even at 24 GiB"
        );
        assert!(
            p24g.hero_budget_bytes as f64 / (24 * gib) as f64 > 0.90,
            "24 GiB must keep >90% for Hero"
        );

        // `max_texture_side <= 512` disables Mid and restores 100% of remaining VRAM to Hero!
        let p6g_cap512 = atlas.partition_budgets(6 * gib, 50_000, 512);
        assert!(!p6g_cap512.mid_enabled);
        assert_eq!(p6g_cap512.mid_max_tiles, 0);
        assert!(p6g_cap512.hero_budget_bytes >= p6g.hero_budget_bytes);

        // RGBA8 fallback: capped at MAX_MID_TILES_RGBA8 (768) and disabled at 512 MiB.
        let mut rgba_atlas = BaseBillboardAtlas::default();
        rgba_atlas.configure_device(rgba_enc, 256);
        let p_rgba_512 = rgba_atlas.partition_budgets(512 * mib, 50_000, 0);
        assert!(!p_rgba_512.mid_enabled);
        let p_rgba_24g = rgba_atlas.partition_budgets(24 * gib, 50_000, 0);
        assert!(p_rgba_24g.mid_enabled);
        assert_eq!(p_rgba_24g.mid_max_tiles, MAX_MID_TILES_RGBA8);
        assert!(p_rgba_24g.mid_max_layers as usize * rgba_atlas.mid_bytes_per_layer() <= gib);
    }

    #[test]
    fn demand_driven_mid_growth_slider_debounce_global_shrink_and_coalesced_relocations() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut atlas = BaseBillboardAtlas::default();
        // Small 1024x1024 BC7 Mid layers (2x2 = 4 tiles/layer) so growth/shrink
        // exercises multiple layers quickly in a unit test!
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 1024,
            },
            16,
        );
        // With 1024px device max side, Mid tiles_per_layer = 4, so use a budget big
        // enough for 16 layers; actually test with 4096px (64 tiles/layer) for real
        // MIN_MID_TILES_TO_ENABLE = 256 -> 4..8 layers!
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 4096,
            },
            16,
        );

        let points: Vec<BillboardPoint> = (0..520)
            .map(|id| {
                test_point(
                    id,
                    Vec3::new(0.0, 0.0, -(5.0 + id as f32 * 2.0)),
                    UVec2::splat(1024),
                )
            })
            .collect();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let gib = 1024 * 1024 * 1024usize;
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.68,
                6 * gib,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        // Demand-driven growth: starts at 0 allocated Mid layers (~0 B Mid VRAM).
        assert_eq!(atlas.mid_allocated_vram_bytes(), 0);
        assert_eq!(atlas.mid_allocated_tile_capacity(), 0);
        assert!(atlas.mid_max_tile_capacity() >= 320);

        // Installing first Mid tile grows Mid 0 -> 4 layers (256 tiles) on demand.
        let mk_mid = |has_alpha: bool| EncodedMidTile {
            source_size: UVec2::splat(1024),
            avg_rgba: [120, 120, 120, 255],
            has_alpha,
            bc7: true,
            mips: vec![0u8; MID_TILE_BC7_BYTES],
        };
        let res = atlas.install_mid_tile_with_victim(
            0,
            mk_mid(false),
            &mut bridge,
            Some(&mut materials),
            None,
            None,
            true,
            false,
            None,
            &mut tiers,
        );
        assert_eq!(res, MidInstallOutcome::Installed { evicted: None });
        assert_eq!(atlas.mid_allocated_tile_capacity(), 256);

        // Install 280 tiles total so Mid grows 4 -> 8 layers (512 tiles).
        for id in 1..280 {
            let res = atlas.install_mid_tile_with_victim(
                id,
                mk_mid(false),
                &mut bridge,
                Some(&mut materials),
                None,
                None,
                true,
                false,
                None,
                &mut tiers,
            );
            assert_eq!(
                res,
                MidInstallOutcome::Installed { evicted: None },
                "id={id}"
            );
        }
        assert_eq!(atlas.mid_resident_tile_count(), 280);
        assert_eq!(atlas.mid_allocated_tile_capacity(), 512);

        // Mark id=0 (in layer 0!) as Hero-covered so global shrink MUST evict id=0
        // BEFORE high-value visible tiles sitting in truncated layers 4..7!
        tiers.set_resident_hero(0, true, Some(4 * 1024 * 1024));
        // Move id=279 very close to the camera so it MUST survive shrink from layer 4 -> layer 0..3!
        atlas.set_position(279, Vec3::new(0.0, 0.0, -5.0), None);
        tiers.set_position(279, Vec3::new(0.0, 0.0, -5.0));

        let bounds = crate::point_cloud::ViewBounds::default();
        let view = ClassifierView {
            scheduling: crate::image_loading::SchedulingView {
                position: Vec3::ZERO,
                forward: Vec3::NEG_Z,
                lookahead_position: Vec3::ZERO,
            },
            bounds: &bounds,
            reference_distance: 4.68,
            focal_length_px: 1200.0,
            billboard_world_size: 4.68,
            hovered_image_id: None,
            motion_rate: 0.0,
        };

        // First establish baseline applied budget at t = 10.0.
        let _ = atlas.enforce_budget_tiered(
            6 * gib,
            0,
            false,
            Some(10.0),
            Some(&view),
            Vec3::ZERO,
            &mut bridge,
            &mut materials,
            None,
            &mut tiers,
        );

        // Live slider shrink to 400 MiB (~4 Mid layers = 256 tiles < 280 resident)
        // at t = 10.1 (within 450 ms debounce -> deferred!).
        let target_shrink_budget = 400 * 1024 * 1024usize;
        let enf_debounced = atlas.enforce_budget_tiered(
            target_shrink_budget,
            0,
            false,
            Some(10.1),
            Some(&view),
            Vec3::ZERO,
            &mut bridge,
            &mut materials,
            None,
            &mut tiers,
        );
        assert!(
            enf_debounced.evicted_mid.is_empty(),
            "slider resize must debounce for 450 ms"
        );
        assert_eq!(atlas.mid_resident_tile_count(), 280);
        // Symmetric debounce: Hero budget stays on 6 GiB until debounce settles,
        // while session override or GPU yield bypasses immediately!
        assert_eq!(
            atlas.effective_total_budget_bytes(target_shrink_budget, 0, false),
            6 * gib
        );
        assert_eq!(
            atlas.effective_total_budget_bytes(target_shrink_budget, 0, true),
            target_shrink_budget
        );
        assert_eq!(atlas.effective_total_budget_bytes(0, 0, false), 0);

        // After >= 450 ms settle (t = 10.6), shrink applies globally across all layers!
        let enf_applied = atlas.enforce_budget_tiered(
            target_shrink_budget,
            0,
            false,
            Some(10.6),
            Some(&view),
            Vec3::ZERO,
            &mut bridge,
            &mut materials,
            None,
            &mut tiers,
        );
        assert!(!enf_applied.evicted_mid.is_empty());
        assert!(
            !atlas.has_mid_tile(0),
            "hidden-behind-Hero Mid tile in layer 0 must be evicted globally first"
        );
        assert!(
            atlas.has_mid_tile(279),
            "high-value close Mid tile in truncated layer 4 must relocate and survive shrink"
        );

        // Immediate disable on `effective_hero_side_cap = 512` (bypasses 450 ms debounce!).
        let enf_cap = atlas.enforce_budget_tiered(
            target_shrink_budget,
            512,
            false,
            Some(10.65),
            Some(&view),
            Vec3::ZERO,
            &mut bridge,
            &mut materials,
            None,
            &mut tiers,
        );
        assert!(!enf_cap.evicted_mid.is_empty());
        assert_eq!(atlas.mid_resident_tile_count(), 0);
        assert_eq!(atlas.mid_allocated_vram_bytes(), 0);

        // Test `coalesce_atlas_alloc` chained multi-step relocation preservation.
        let prev_alloc = Some(AtlasAllocCommand {
            format: AtlasTileFormat::Bc7,
            layer_side: 4096,
            layer_count: 4,
            tile_side: MID_TILE_SIDE,
            mip_levels: MID_TILE_MIP_LEVELS,
            preserve_layers: 4,
            relocations: vec![GpuTileRelocation {
                src_layer: 5,
                src_tx: 0,
                src_ty: 0,
                dst_layer: 3,
                dst_tx: 1,
                dst_ty: 0,
            }],
        });
        let coalesced = coalesce_atlas_alloc(
            prev_alloc,
            AtlasAllocCommand {
                format: AtlasTileFormat::Bc7,
                layer_side: 4096,
                layer_count: 2,
                tile_side: MID_TILE_SIDE,
                mip_levels: MID_TILE_MIP_LEVELS,
                preserve_layers: 2,
                relocations: vec![GpuTileRelocation {
                    src_layer: 3,
                    src_tx: 1,
                    src_ty: 0,
                    dst_layer: 1,
                    dst_tx: 2,
                    dst_ty: 0,
                }],
            },
        );
        assert_eq!(coalesced.layer_count, 2);
        assert_eq!(coalesced.relocations.len(), 1);
        assert_eq!(
            (
                coalesced.relocations[0].src_layer,
                coalesced.relocations[0].src_tx,
                coalesced.relocations[0].dst_layer,
                coalesced.relocations[0].dst_tx,
            ),
            (5, 0, 1, 2),
            "chained relocation (5,0)->(3,1)->(1,2) must compose to (5,0)->(1,2)"
        );
    }

    #[test]
    fn unified_dual_tier_alpha_rebuild_survival_and_mid_only_interactions() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 4096,
            },
            16,
        );

        let points = vec![
            test_point(10, Vec3::new(0.0, 0.0, -10.0), UVec2::splat(1024)),
            test_point(11, Vec3::new(10.0, 0.0, -10.0), UVec2::splat(1024)),
        ];
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let gib = 1024 * 1024 * 1024usize;
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                6 * gib,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        let mk_mid = |alpha: bool| EncodedMidTile {
            source_size: UVec2::splat(1024),
            avg_rgba: [128, 128, 128, if alpha { 180 } else { 255 }],
            has_alpha: alpha,
            bc7: true,
            mips: vec![0u8; MID_TILE_BC7_BYTES],
        };
        let mk_base = |alpha: bool| EncodedBaseTile {
            source_size: UVec2::splat(1024),
            avg_rgba: [128, 128, 128, if alpha { 180 } else { 255 }],
            has_alpha: alpha,
            bc1: true,
            mips: vec![0u8; BASE_TILE_BC1_BYTES],
        };

        // Install Mid-only (with alpha) on id=10 — NO Base tile, NO Hero!
        let res = atlas.install_mid_tile_with_victim(
            10,
            mk_mid(true),
            &mut bridge,
            Some(&mut materials),
            None,
            None,
            true,
            false,
            None,
            &mut tiers,
        );
        assert_eq!(res, MidInstallOutcome::Installed { evicted: None });
        assert!(!atlas.has_tile(10));
        assert!(atlas.has_mid_tile(10));
        assert!(atlas.has_any_tile(10));
        assert!(atlas.is_tile_visible_on_base(10));
        atlas.verify_alpha_invariants();

        // Mid-only interactions: picking, marquee, score dimming, hover growth, drag, withhold!
        let cam0 = GlobalTransform::from_translation(Vec3::ZERO);
        let hit = atlas.nearest_hit(
            Vec3::ZERO,
            Vec3::NEG_Z,
            &cam0,
            BillboardFacingAxis::All,
            0.0,
            &crate::point_cloud::ViewBounds::default(),
        );
        assert_eq!(
            hit.map(|h| h.image_id),
            Some(10),
            "picking must hit Mid-only tile"
        );

        let marquee_ids: Vec<usize> = atlas
            .iter_visible_full_size_points()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(marquee_ids, vec![10], "marquee must include Mid-only tile");

        atlas.set_score_dimmed(10, true);
        assert!(atlas.is_score_dimmed(10));
        atlas.set_hover_growth(10, 1.35);
        atlas.set_position(10, Vec3::new(0.0, 2.0, -10.0), None);
        let cam1 = GlobalTransform::from_translation(Vec3::new(0.0, 2.0, 0.0));
        let moved_hit = atlas.nearest_hit(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::NEG_Z,
            &cam1,
            BillboardFacingAxis::All,
            0.0,
            &crate::point_cloud::ViewBounds::default(),
        );
        assert_eq!(
            moved_hit.map(|h| h.image_id),
            Some(10),
            "dragged Mid-only tile updates picking AABB"
        );

        atlas.set_withheld(10, true);
        assert!(!atlas.is_tile_visible_on_base(10));
        atlas.set_withheld(10, false);
        assert!(atlas.is_tile_visible_on_base(10));

        // Add opaque Base tile to id=10 -> slot must remain alpha-masked (`base_alpha || mid_alpha`)!
        atlas.install_tile(
            10,
            mk_base(false),
            &mut bridge,
            None,
            Vec3::ZERO,
            &mut tiers,
        );
        atlas.verify_alpha_invariants();
        let slot10 = atlas.id_to_slot[&10] as usize;
        assert_ne!(atlas.gpu_instances[slot10].flags() & BASE_FLAG_HAS_ALPHA, 0);

        // Mid tile + Base tile BOTH survive `rebuild_for_points_with_cap(..., preserve_tiles = true)`.
        let mut points2 = points.clone();
        points2[0].position = Vec3::new(1.0, 0.0, -12.0);
        tiers.rebuild_for_points(&points2, false, |_| 4 * 1024 * 1024);
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points2,
                4.0,
                6 * gib,
                0,
                true,
                &mut tiers,
            );
        }
        queue.apply(&mut world);
        assert!(atlas.has_tile(10));
        assert!(atlas.has_mid_tile(10));
        assert!(tiers.is_resident_base(10));
        assert!(tiers.is_resident_mid(10));
        atlas.verify_alpha_invariants();
    }

    #[test]
    fn warmup_quad_uses_invalid_slot_sentinel_with_exact_chunk_vertex_layout() {
        let mesh = build_static_chunk_mesh(&[], &[INVALID_TILE_SLOT]);
        assert!(mesh.attribute(Mesh::ATTRIBUTE_POSITION).is_some());
        assert!(mesh.attribute(Mesh::ATTRIBUTE_UV_0).is_some());
        let uv1 = mesh
            .attribute(Mesh::ATTRIBUTE_UV_1)
            .expect("warmup quad must carry UV1 attribute matching live chunks");
        let bevy::mesh::VertexAttributeValues::Float32x2(uv1_vals) = uv1 else {
            panic!("expected Float32x2 UV1");
        };
        assert_eq!(uv1_vals.len(), 4);
        assert!(
            uv1_vals.iter().all(|v| v[0] < 0.0),
            "warmup quad must encode negative UV1 sentinel so billboard #0 is never drawn twice"
        );
    }

    #[test]
    fn shrink_50k_catalog_from_6gib_to_1gib_keeps_mid_enabled_at_9_layers() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 4096,
            },
            256,
        );

        let points: Vec<BillboardPoint> = (0..50_000)
            .map(|id| {
                test_point(
                    id,
                    Vec3::new((id % 200) as f32, (id / 200) as f32, -50.0),
                    UVec2::splat(1024),
                )
            })
            .collect();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let gib = 1024 * 1024 * 1024usize;
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.68,
                6 * gib,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);
        assert_eq!(atlas.mid_max_tile_capacity(), MAX_MID_TILES_BC7);

        // Shrink 6 GiB -> 1 GiB via `enforce_budget_tiered`: Base shrinks from 49 -> 19 layers,
        // and Mid MUST recompute against the post-shrink Base size -> 9 layers / 576 tiles!
        let _ = atlas.enforce_budget_tiered(
            gib,
            0,
            true,
            Some(1.0),
            None,
            Vec3::ZERO,
            &mut bridge,
            &mut materials,
            None,
            &mut tiers,
        );
        assert_eq!(
            atlas.mid_max_tile_capacity(),
            9 * 64,
            "50k shrink 6 GiB -> 1 GiB must keep Mid enabled at 9 layers (576 tiles)"
        );

        // Rebuild back at 6 GiB, then shrink via `rebuild_for_points_with_cap(..., preserve_tiles = true)`
        // to 1 GiB — must ALSO keep Mid enabled at 9 layers / 576 tiles!
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.68,
                6 * gib,
                0,
                true,
                &mut tiers,
            );
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.68,
                gib,
                0,
                true,
                &mut tiers,
            );
        }
        queue.apply(&mut world);
        assert_eq!(atlas.mid_max_tile_capacity(), 9 * 64);
    }

    #[test]
    fn shrink_fences_evicted_pending_uploads_and_preserves_multi_resize_reloc_dst() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 4096,
            },
            32,
        );

        let points: Vec<BillboardPoint> = (0..520)
            .map(|id| {
                test_point(
                    id,
                    Vec3::new(0.0, 0.0, -(5.0 + id as f32 * 2.0)),
                    UVec2::splat(1024),
                )
            })
            .collect();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let gib = 1024 * 1024 * 1024usize;
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.68,
                6 * gib,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        let mk_mid = |fill: u8| EncodedMidTile {
            source_size: UVec2::splat(1024),
            avg_rgba: [fill, fill, fill, 255],
            has_alpha: false,
            bc7: true,
            mips: vec![fill; MID_TILE_BC7_BYTES],
        };

        // Fill 257 Mid tiles so Mid grows 0 -> 4 -> 8 layers. Simulate RenderApp
        // draining earlier uploads so high-layer survivor id=256 is GPU-backed!
        for id in 0..257 {
            let res = atlas.install_mid_tile_with_victim(
                id,
                mk_mid((id % 250) as u8),
                &mut bridge,
                Some(&mut materials),
                None,
                None,
                true,
                false,
                None,
                &mut tiers,
            );
            assert_eq!(res, MidInstallOutcome::Installed { evicted: None });
        }
        bridge.pending_mid_tile_uploads.clear();
        bridge.pending_mid_atlas_alloc = None;

        // Re-upload id=0 (sitting in low slot 0, layer 0) so id=0 has a PENDING
        // upload on this frame, then mark id=0 Hero-covered so global shrink
        // evicts id=0 and relocates GPU-backed id=256 (layer 4) into slot 0!
        let _ = atlas.install_mid_tile_with_victim(
            0,
            mk_mid(0xAA),
            &mut bridge,
            Some(&mut materials),
            None,
            None,
            true,
            false,
            None,
            &mut tiers,
        );
        assert_eq!(bridge.pending_mid_tile_uploads.len(), 1);
        tiers.set_resident_hero(0, true, Some(4 * 1024 * 1024));
        atlas.set_position(256, Vec3::new(0.0, 0.0, -3.0), None);
        tiers.set_position(256, Vec3::new(0.0, 0.0, -3.0));

        let bounds = crate::point_cloud::ViewBounds::default();
        let view = ClassifierView {
            scheduling: crate::image_loading::SchedulingView {
                position: Vec3::ZERO,
                forward: Vec3::NEG_Z,
                lookahead_position: Vec3::ZERO,
            },
            bounds: &bounds,
            reference_distance: 4.68,
            focal_length_px: 1200.0,
            billboard_world_size: 4.68,
            hovered_image_id: None,
            motion_rate: 0.0,
        };

        // Shrink 8 -> 4 Mid layers (400 MiB).
        let enf = atlas.enforce_budget_tiered(
            400 * 1024 * 1024,
            0,
            true,
            Some(1.0),
            Some(&view),
            Vec3::ZERO,
            &mut bridge,
            &mut materials,
            None,
            &mut tiers,
        );
        assert!(enf.evicted_mid.contains(&0));
        assert!(atlas.has_mid_tile(256));
        // Evicted id=0's pending upload MUST have been purged so it CANNOT overwrite
        // relocated survivor id=256 in slot 0!
        assert!(
            bridge.pending_mid_tile_uploads.is_empty(),
            "evicted tile A's pending upload must be fenced before relocating survivor B into A's slot"
        );
        let alloc = bridge
            .pending_mid_atlas_alloc
            .as_ref()
            .expect("shrink alloc queued");
        assert!(
            alloc
                .relocations
                .iter()
                .any(|r| r.src_layer == 4 && r.dst_layer == 0),
            "survivor id=256 must relocate from layer 4 -> layer 0"
        );

        // Multi-resize check: suppose a pending alloc has `preserve_layers = 1`
        // AND a pending relocation into `(layer=3, tx=0, ty=0)` (layer >= preserve_layers).
        // A second shrink on the same frame must still recognize `(3, 0, 0)` as GPU-backed!
        bridge.pending_mid_atlas_alloc = Some(AtlasAllocCommand {
            layer_side: atlas.mid_layer_side,
            layer_count: 4,
            format: AtlasTileFormat::Bc7,
            tile_side: MID_TILE_SIDE,
            mip_levels: MID_TILE_MIP_LEVELS,
            preserve_layers: 1,
            relocations: vec![GpuTileRelocation {
                src_layer: 6,
                src_tx: 0,
                src_ty: 0,
                dst_layer: 3,
                dst_tx: 0,
                dst_ty: 0,
            }],
        });
        let slot_at_l3 = 3 * atlas.mid_tiles_per_layer();
        let owner_at_l3 = atlas.mid_tile_owner[slot_at_l3 as usize];
        let id_at_l3 = atlas.image_ids[owner_at_l3 as usize];
        // Make id_at_l3 highest value so it survives shrink to 1 layer (64 tiles).
        atlas.set_position(id_at_l3, Vec3::new(0.0, 0.0, -2.0), None);
        tiers.set_position(id_at_l3, Vec3::new(0.0, 0.0, -2.0));
        let _ = atlas.shrink_mid_layers(
            1,
            true,
            Some(&view),
            Vec3::ZERO,
            &mut bridge,
            &mut materials,
            &mut None,
            &mut tiers,
        );
        assert!(atlas.has_mid_tile(id_at_l3));
        let alloc2 = bridge
            .pending_mid_atlas_alloc
            .as_ref()
            .expect("coalesced alloc");
        assert!(
            alloc2.relocations.iter().any(|r| r.src_layer == 6 && r.dst_layer == 0),
            "multi-resize shrink must treat pending relocation destination at layer 3 as GPU-backed and compose 6->3->0"
        );
    }

    #[test]
    fn mid_piggyback_never_grows_growth_respects_vram_ceiling_and_retiring_bytes_sum_per_gen() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 4096,
            },
            16,
        );
        let points: Vec<BillboardPoint> = (0..600)
            .map(|id| test_point(id, Vec3::new(0.0, 0.0, -10.0), UVec2::splat(1024)))
            .collect();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let gib = 1024 * 1024 * 1024usize;
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.68,
                6 * gib,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        let mk_mid = || EncodedMidTile {
            source_size: UVec2::splat(1024),
            avg_rgba: [100, 100, 100, 255],
            has_alpha: false,
            bc7: true,
            mips: vec![0u8; MID_TILE_BC7_BYTES],
        };

        // Hero -> Mid piggyback (`allow_grow = false`) MUST NOT grow Mid from 0 layers!
        assert!(!atlas.mid_has_allocated_free_slot());
        let piggy = atlas.install_mid_tile_with_victim(
            0,
            mk_mid(),
            &mut bridge,
            Some(&mut materials),
            None,
            None,
            false,
            false,
            None,
            &mut tiers,
        );
        assert_eq!(piggy, MidInstallOutcome::Rejected);
        assert_eq!(atlas.mid_allocated_vram_bytes(), 0);

        // Normal Mid growth blocked by VRAM ceiling returns `WaitingForGrowthHeadroom`
        // without allocating or overshooting, and sets `mid_growth_pending_bytes`!
        let step_bytes = 4 * atlas.mid_bytes_per_layer();
        let blocked = atlas.install_mid_tile_with_victim(
            0,
            mk_mid(),
            &mut bridge,
            Some(&mut materials),
            None,
            None,
            true,
            false,
            Some(step_bytes - 1),
            &mut tiers,
        );
        assert!(matches!(
            blocked,
            MidInstallOutcome::WaitingForGrowthHeadroom(_)
        ));
        assert_eq!(atlas.mid_allocated_vram_bytes(), 0);
        assert_eq!(atlas.mid_growth_pending_bytes(), step_bytes);

        // No-op `enforce_budget_tiered` with unchanged budget & `immediate_override = true`
        // MUST preserve `mid_growth_pending_bytes` so Hero honors the reservation!
        let _ = atlas.enforce_budget_tiered(
            6 * gib,
            0,
            true,
            None,
            None,
            Vec3::ZERO,
            &mut bridge,
            &mut materials,
            None,
            &mut tiers,
        );
        assert_eq!(
            atlas.mid_growth_pending_bytes(),
            step_bytes,
            "unchanged-budget enforce_budget_tiered must not wipe mid_growth_pending_bytes"
        );

        // Once Hero trims headroom, growth succeeds and clears the reservation!
        let ok = atlas.install_mid_tile_with_victim(
            0,
            mk_mid(),
            &mut bridge,
            Some(&mut materials),
            None,
            None,
            true,
            false,
            Some(step_bytes),
            &mut tiers,
        );
        assert_eq!(ok, MidInstallOutcome::Installed { evicted: None });
        assert_eq!(atlas.mid_allocated_vram_bytes(), step_bytes);
        assert_eq!(atlas.mid_growth_pending_bytes(), 0);
        assert!(atlas.mid_has_allocated_free_slot());

        // Second growth step (`4 -> 8` layers) MUST charge transient copy peak
        // `old_vram (4L) + next_vram (8L) = 12L`, not just `8L`!
        for id in 1..256 {
            assert_eq!(
                atlas.install_mid_tile_with_victim(
                    id,
                    mk_mid(),
                    &mut bridge,
                    Some(&mut materials),
                    None,
                    None,
                    false,
                    false,
                    None,
                    &mut tiers,
                ),
                MidInstallOutcome::Installed { evicted: None }
            );
        }
        assert!(!atlas.mid_has_allocated_free_slot());
        let next_8l = 8 * atlas.mid_bytes_per_layer();
        let peak_4_plus_8 = step_bytes + next_8l;
        // Headroom of `8L` alone is NOT enough because old `4L` coexists during copy!
        assert_eq!(
            atlas.prepare_mid_slot_headroom(
                256,
                true,
                Some(next_8l),
                &mut bridge,
                Some(&mut materials),
            ),
            MidHeadroomResult::WaitForHeroTrim
        );
        assert_eq!(atlas.mid_growth_pending_bytes(), peak_4_plus_8);
        assert_eq!(
            atlas.prepare_mid_slot_headroom(
                256,
                true,
                Some(next_8l),
                &mut bridge,
                Some(&mut materials),
            ),
            MidHeadroomResult::WaitForHeroTrim
        );
        assert_eq!(
            atlas.prepare_mid_slot_headroom(
                256,
                true,
                Some(next_8l),
                &mut bridge,
                Some(&mut materials),
            ),
            MidHeadroomResult::WaitExhaustedUseEviction
        );
        // With full `4L + 8L` transient peak headroom, growth succeeds!
        assert_eq!(
            atlas.prepare_mid_slot_headroom(
                256,
                true,
                Some(peak_4_plus_8),
                &mut bridge,
                Some(&mut materials),
            ),
            MidHeadroomResult::Ready
        );
        assert_eq!(atlas.mid_allocated_vram_bytes(), next_8l);

        // Per-generation retiring VRAM bytes: concurrent Base + Mid releases SUM,
        // and applying gen 1 never clobbers gen 2!
        bridge
            .gpu_ack
            .has_render_app
            .store(true, AtomicOrdering::Release);
        bridge.note_gpu_transition(100, true);
        let gen1 = bridge.issued_gpu_gen;
        bridge.note_gpu_transition(250, true);
        let gen2 = bridge.issued_gpu_gen;
        assert_eq!(bridge.retiring_vram_bytes(), 350);
        // RenderApp completes gen1 only -> gen2 (250 B) MUST remain accounted for!
        bridge
            .gpu_ack
            .applied_gen
            .store(gen1, AtomicOrdering::Release);
        bridge
            .gpu_ack
            .retiring_allocs
            .lock()
            .unwrap()
            .retain(|&(g, _)| g > gen1);
        assert_eq!(bridge.retiring_vram_bytes(), 250);
        assert!(bridge.has_pending_gpu_release());
        // RenderApp completes gen2 -> 0 retiring bytes and no pending release!
        bridge
            .gpu_ack
            .applied_gen
            .store(gen2, AtomicOrdering::Release);
        bridge
            .gpu_ack
            .retiring_allocs
            .lock()
            .unwrap()
            .retain(|&(g, _)| g > gen2);
        assert_eq!(bridge.retiring_vram_bytes(), 0);
        assert!(!bridge.has_pending_gpu_release());
    }

    #[test]
    fn shrinking_rebuild_with_preserve_tiles_compacts_mid_tiles_instead_of_dropping() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<ShaderStorageBuffer>::default();
        let mut materials = Assets::<BaseBillboardMaterial>::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 4096,
            },
            16,
        );
        let points: Vec<BillboardPoint> = (0..520)
            .map(|id| test_point(id, Vec3::new(0.0, 0.0, -10.0), UVec2::splat(1024)))
            .collect();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let gib = 1024 * 1024 * 1024usize;
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.68,
                6 * gib,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        let mk_mid = || EncodedMidTile {
            source_size: UVec2::splat(1024),
            avg_rgba: [90, 90, 90, 255],
            has_alpha: false,
            bc7: true,
            mips: vec![0u8; MID_TILE_BC7_BYTES],
        };
        // Fill 260 Mid tiles so Mid grows 0 -> 4 -> 8 layers (tile 256..259 in layer 4).
        for id in 0..260 {
            assert_eq!(
                atlas.install_mid_tile_with_victim(
                    id,
                    mk_mid(),
                    &mut bridge,
                    Some(&mut materials),
                    None,
                    None,
                    true,
                    false,
                    None,
                    &mut tiers,
                ),
                MidInstallOutcome::Installed { evicted: None }
            );
        }
        bridge.pending_mid_tile_uploads.clear();
        bridge.pending_mid_atlas_alloc = None;

        // Folder closes leaving only 100 points including high-layer ids 256..259,
        // shrinking Mid from 8 layers -> 2 layers (128 slots) with preserve_tiles = true!
        let subset: Vec<BillboardPoint> = points[200..300].to_vec();
        tiers.rebuild_for_points(&subset, false, |_| 4 * 1024 * 1024);
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &subset,
                4.68,
                6 * gib,
                0,
                true,
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        assert_eq!(atlas.mid_allocated_tile_capacity(), 128);
        assert_eq!(
            atlas.mid_resident_tile_count(),
            60,
            "all 60 surviving Mid tiles (200..260) must be compacted into 0..128 instead of dropped!"
        );
        for id in 200..260 {
            assert!(
                atlas.has_mid_tile(id),
                "id={id} must survive shrinking rebuild"
            );
            assert!(tiers.is_resident_mid(id), "tiers id={id} must match");
        }
        atlas.verify_alpha_invariants();
    }

    #[test]
    fn wgsl_shaders_compose_and_validate_cleanly_in_naga() {
        use bevy::render::render_resource::DownlevelFlags;
        use bevy::render::settings::WgpuFeatures;
        use bevy::shader::{Shader, ShaderCache, ShaderCacheSource, ShaderDefVal, ValidateShader};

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
                "stub_forward_io.wgsl",
                r#"
                #define_import_path bevy_pbr::forward_io
                struct Vertex {
                    @location(0) position: vec3<f32>,
                    @location(1) uv: vec2<f32>,
                    @location(2) uv_b: vec2<f32>,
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
                    color_grading: u32,
                    mip_bias: f32,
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
                "stub_tonemapping.wgsl",
                r#"
                #define_import_path bevy_core_pipeline::tonemapping
                fn tone_mapping(in_color: vec4<f32>, color_grading: u32) -> vec4<f32> {
                    return in_color;
                }
                "#,
            ),
            (
                "stub_prepass_io.wgsl",
                r#"
                #define_import_path bevy_pbr::prepass_io
                struct Vertex {
                    @location(0) position: vec3<f32>,
                    @location(1) uv: vec2<f32>,
                    @location(2) uv_b: vec2<f32>,
                    @builtin(instance_index) instance_index: u32,
                };
                struct VertexOutput {
                    @builtin(position) position: vec4<f32>,
                    @location(0) world_position: vec4<f32>,
                    @location(1) previous_world_position: vec4<f32>,
                    @location(2) uv: vec2<f32>,
                    @location(3) uv_b: vec2<f32>,
                    @location(4) @interpolate(flat) instance_index: u32,
                    @location(5) unclipped_depth: f32,
                };
                struct FragmentOutput {
                    @location(0) normal: vec4<f32>,
                    @location(1) motion_vector: vec2<f32>,
                    @builtin(frag_depth) frag_depth: f32,
                };
                "#,
            ),
            (
                "stub_prepass_bindings.wgsl",
                r#"
                #define_import_path bevy_pbr::prepass_bindings
                struct PreviousViewUniforms {
                    clip_from_world: mat4x4<f32>,
                };
                @group(0) @binding(1) var<uniform> previous_view_uniforms: PreviousViewUniforms;
                "#,
            ),
        ];
        let mut shader_assets = Assets::<Shader>::default();
        let mut next_id = 1u32;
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
            "base_billboard_common.wgsl",
            include_str!("base_billboard_common.wgsl"),
        );
        let fwd_id = insert_shader("base_billboard.wgsl", include_str!("base_billboard.wgsl"));
        let pre_id = insert_shader(
            "base_billboard_prepass.wgsl",
            include_str!("base_billboard_prepass.wgsl"),
        );

        let common_defs = vec![
            ShaderDefVal::UInt("MATERIAL_BIND_GROUP".to_owned(), 2),
            ShaderDefVal::Bool("VERTEX_UVS_A".to_owned(), true),
            ShaderDefVal::Bool("VERTEX_UVS_B".to_owned(), true),
        ];
        let mut masked_defs = common_defs.clone();
        masked_defs.push(ShaderDefVal::Bool("BASE_ALPHA_MASKED".to_owned(), true));
        let mut masked_tonemap_defs = masked_defs.clone();
        masked_tonemap_defs.push(ShaderDefVal::Bool("TONEMAP_IN_SHADER".to_owned(), true));
        let mut prepass_defs = common_defs.clone();
        prepass_defs.push(ShaderDefVal::Bool("MOTION_VECTOR_PREPASS".to_owned(), true));
        prepass_defs.push(ShaderDefVal::Bool("MAY_DISCARD".to_owned(), true));
        prepass_defs.push(ShaderDefVal::Bool("PREPASS_FRAGMENT".to_owned(), true));

        for (label, id, defs) in [
            ("forward opaque", fwd_id, &common_defs),
            ("forward masked", fwd_id, &masked_defs),
            ("forward masked+tonemap", fwd_id, &masked_tonemap_defs),
            ("prepass opaque", pre_id, &common_defs),
            ("prepass masked+motion", pre_id, &prepass_defs),
        ] {
            if let Err(err) = cache.get(&(), next_id as usize, id, defs) {
                panic!("WGSL shader `{label}` failed Naga composition/validation:\n{err}");
            }
            next_id += 1;
        }
    }
}
