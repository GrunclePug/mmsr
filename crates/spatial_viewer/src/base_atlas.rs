//! Data-oriented GPU-instanced Tier-0 base billboard renderer.
//!
//! Renders up to tens of thousands of simultaneous billboards (50k+) using:
//! - One flat SoA/POD GPU instance buffer (`GpuBaseInstance`, 32 bytes/image),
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
    collections::HashMap,
    hash::{Hash, Hasher},
};

use bevy::{
    asset::{embedded_asset, RenderAssetUsages},
    camera::{primitives::Aabb, visibility::NoAutoAabb},
    ecs::system::SystemParam,
    light::NotShadowCaster,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::{
        erased_render_asset::prepare_erased_assets,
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
    image_loading::BillboardPoint,
    manual_spacing::BillboardHit,
    media_decode::{
        base_tile_mip_byte_range, base_tile_mip_side, BillboardTextureEncoding,
        BillboardTextureFormat, EncodedBaseTile, BASE_TILE_BC1_BYTES, BASE_TILE_MIP_LEVELS,
        BASE_TILE_RGBA8_BYTES, BASE_TILE_SIDE,
    },
    point_cloud::ViewBounds,
    splat::SplatActive,
    tier_classifier::BillboardTierStore,
    FlyCamera,
};

/// Target billboards per static spatial chunk mesh (~50 chunks for 50k points).
const BASE_CHUNK_TARGET_POINTS: usize = 1024;
/// Preferred Texture2DArray layer edge length (`4096 / 128 = 32` tiles per axis,
/// `1,024` tiles per layer). Clamped to the device's `max_texture_dimension_2d`.
const PREFERRED_ATLAS_LAYER_SIDE: u32 = 4096;
/// Maximum fraction of the user's VRAM budget (`Texture VRAM` slider) that the
/// Tier-0 base atlas may reserve: 20% = up to 1.2 GiB on the 6 GiB default
/// (holding >110k images), while staying ~100 MiB on a tight 512 MiB slider.
const BASE_ATLAS_MAX_BUDGET_NUMERATOR: usize = 1;
const BASE_ATLAS_MAX_BUDGET_DENOMINATOR: usize = 5;
/// Maximum Tier-0 tile uploads flushed to the GPU in one frame (~2.7 MiB/frame
/// at 10.7 KiB/tile — hydrates 9k cached tiles in ~0.6s at 60Hz / ~0.15s at
/// 240Hz without spiking frame staging bandwidth).
pub const BASE_ATLAS_MAX_UPLOADS_PER_FRAME: usize = 256;

pub const BASE_FLAG_HAS_TILE: u32 = 1 << 0;
pub const BASE_FLAG_HIDDEN_BY_HERO: u32 = 1 << 1;
pub const BASE_FLAG_WITHHELD: u32 = 1 << 2;
pub const BASE_FLAG_HAS_ALPHA: u32 = 1 << 3;
pub const BASE_FLAG_SCORE_DIMMED: u32 = 1 << 4;
const INVALID_TILE_SLOT: u32 = u32::MAX;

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
            pass_params: [0.0, 1.0, 0.0, 1.0],
            prev_camera_pos_and_world_size: [0.0, 0.0, 0.0, 1.0],
            prev_camera_right: [1.0, 0.0, 0.0, 0.0],
            prev_camera_up_and_facing: [0.0, 1.0, 0.0, 0.0],
        }
    }
}

/// 32-byte per-billboard GPU record mirroring `GpuBaseInstance` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBaseInstance {
    pub center_and_scale: [f32; 4],
    pub half_extents: [f32; 2],
    pub tile_slot: u32,
    pub flags_and_color: u32,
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
        (f & BASE_FLAG_HAS_TILE) != 0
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

/// Render-world specification for allocating, growing, or compacting the
/// `Texture2DArray`.
#[derive(Clone, Debug)]
struct AtlasAllocCommand {
    layer_side: u32,
    layer_count: u32,
    use_bc1: bool,
    preserve_layers: u32,
    relocations: Vec<GpuTileRelocation>,
}

/// One subrect tile upload (all 6 mip levels) batched into the reusable staging
/// buffer and copied via `copy_buffer_to_texture`.
#[derive(Clone)]
struct GpuTileUpload {
    layer: u32,
    tx: u32,
    ty: u32,
    use_bc1: bool,
    mips: Vec<u8>,
}

/// Contiguous slice of dirty [`GpuBaseInstance`] entries written via `RenderQueue::write_buffer`.
#[derive(Clone)]
struct GpuInstancePatch {
    start_slot: u32,
    instances: Vec<GpuBaseInstance>,
}

/// Main-world bridge holding reserved render handles and queued GPU operations
/// drained each frame during `ExtractSchedule`.
#[derive(Resource, Default)]
pub struct BaseAtlasRenderBridge {
    atlas_handle: Option<Handle<Image>>,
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
    pending_instance_capacity: Option<u32>,
    pending_instance_patches: Vec<GpuInstancePatch>,
}

#[derive(Resource, Default)]
struct ExtractedBaseAtlasCommands {
    atlas_handle: Option<Handle<Image>>,
    instances_handle: Option<Handle<ShaderStorageBuffer>>,
    opaque_uniforms_handle: Option<Handle<ShaderStorageBuffer>>,
    masked_uniforms_handle: Option<Handle<ShaderStorageBuffer>>,
    uniforms: Option<BaseBillboardUniforms>,
    atlas_alloc: Option<AtlasAllocCommand>,
    atlas_release: bool,
    tile_uploads: Vec<GpuTileUpload>,
    instance_capacity: Option<u32>,
    instance_patches: Vec<GpuInstancePatch>,
}

#[derive(Resource, Default)]
struct BaseAtlasGpuState {
    allocated_layer_side: u32,
    allocated_layers: u32,
    allocated_bc1: bool,
    allocated_instances: u32,
    staging_ring: [Option<(Buffer, u64)>; 2],
    staging_ring_cursor: usize,
    staging_bytes: Vec<u8>,
    idle_upload_frames: u32,
}

/// Registers the instanced base billboard shaders, material, and render-world
/// upload pipeline.
pub struct BaseAtlasPlugin;

impl Plugin for BaseAtlasPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "base_billboard_common.wgsl");
        embedded_asset!(app, "base_billboard.wgsl");
        embedded_asset!(app, "base_billboard_prepass.wgsl");
        app.add_plugins(MaterialPlugin::<BaseBillboardMaterial>::default())
            .init_resource::<BaseBillboardAtlas>()
            .init_resource::<BaseAtlasRenderBridge>();

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<ExtractedBaseAtlasCommands>()
                .init_resource::<BaseAtlasGpuState>()
                .add_systems(ExtractSchedule, extract_base_atlas_commands)
                .add_systems(
                    Render,
                    prepare_base_atlas_gpu
                        .in_set(RenderSystems::PrepareAssets)
                        .after(prepare_assets::<GpuImage>)
                        .after(prepare_assets::<GpuShaderStorageBuffer>)
                        .before(prepare_erased_assets::<MeshMaterial3d<BaseBillboardMaterial>>),
                );
        }
    }
}

fn extract_base_atlas_commands(
    mut main_world: ResMut<MainWorld>,
    mut extracted: ResMut<ExtractedBaseAtlasCommands>,
) {
    let Some(mut bridge) = main_world.get_resource_mut::<BaseAtlasRenderBridge>() else {
        return;
    };
    extracted.atlas_handle = bridge.atlas_handle.clone();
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
    extracted.instance_capacity = bridge.pending_instance_capacity.take();
    extracted.instance_patches.clear();
    extracted
        .instance_patches
        .append(&mut bridge.pending_instance_patches);
}

fn create_atlas_texture(
    device: &RenderDevice,
    layer_side: u32,
    layer_count: u32,
    use_bc1: bool,
) -> (GpuImage, TextureFormat) {
    let format = if use_bc1 {
        TextureFormat::Bc1RgbaUnormSrgb
    } else {
        TextureFormat::Rgba8UnormSrgb
    };
    let extent = Extent3d {
        width: layer_side,
        height: layer_side,
        depth_or_array_layers: layer_count.max(1),
    };
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("base_billboard_atlas"),
        size: extent,
        mip_level_count: BASE_TILE_MIP_LEVELS,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let texture_view = texture.create_view(&TextureViewDescriptor {
        label: Some("base_billboard_atlas_view"),
        format: Some(format),
        dimension: Some(TextureViewDimension::D2Array),
        aspect: TextureAspect::All,
        base_mip_level: 0,
        mip_level_count: Some(BASE_TILE_MIP_LEVELS),
        base_array_layer: 0,
        array_layer_count: Some(layer_count.max(1)),
        usage: None,
    });
    let sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("base_billboard_atlas_sampler"),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: FilterMode::Linear,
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
            mip_level_count: BASE_TILE_MIP_LEVELS,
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
    let Some(instances_handle) = extracted.instances_handle.as_ref() else {
        return;
    };
    let atlas_id = atlas_handle.id();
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

    if extracted.atlas_release {
        let (dummy, _) = create_atlas_texture(&render_device, BASE_TILE_SIDE, 1, false);
        gpu_images.insert(atlas_id, dummy);
        gpu_state.allocated_layer_side = BASE_TILE_SIDE;
        gpu_state.allocated_layers = 1;
        gpu_state.allocated_bc1 = false;
        gpu_state.staging_ring = [None, None];
        gpu_state.staging_bytes = Vec::new();
        gpu_state.idle_upload_frames = 0;
    } else if let Some(spec) = extracted.atlas_alloc.take() {
        let (new_gpu_image, _) = create_atlas_texture(
            &render_device,
            spec.layer_side,
            spec.layer_count,
            spec.use_bc1,
        );
        let copy_layers = spec
            .preserve_layers
            .min(gpu_state.allocated_layers)
            .min(spec.layer_count);
        let has_relocations = !spec.relocations.is_empty();
        if (copy_layers > 0 || has_relocations)
            && gpu_state.allocated_layer_side == spec.layer_side
            && gpu_state.allocated_bc1 == spec.use_bc1
        {
            if let Some(old_gpu_image) = gpu_images.get(atlas_id) {
                let encoder = shared_encoder
                    .get_or_insert_with(|| render_device.create_command_encoder(&default()));
                if copy_layers > 0 {
                    for mip in 0..BASE_TILE_MIP_LEVELS {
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
                    if reloc.src_layer >= gpu_state.allocated_layers
                        || reloc.dst_layer >= spec.layer_count
                    {
                        continue;
                    }
                    for mip in 0..BASE_TILE_MIP_LEVELS {
                        let mip_side = base_tile_mip_side(mip);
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
        gpu_state.allocated_layer_side = spec.layer_side;
        gpu_state.allocated_layers = spec.layer_count;
        gpu_state.allocated_bc1 = spec.use_bc1;
    } else if gpu_images.get(atlas_id).is_none() {
        let (dummy, _) = create_atlas_texture(&render_device, BASE_TILE_SIDE, 1, false);
        gpu_images.insert(atlas_id, dummy);
        gpu_state.allocated_layer_side = BASE_TILE_SIDE;
        gpu_state.allocated_layers = 1;
        gpu_state.allocated_bc1 = false;
    }

    if !extracted.tile_uploads.is_empty() {
        gpu_state.idle_upload_frames = 0;
        if let Some(gpu_image) = gpu_images.get(atlas_id) {
            const ROW_ALIGN: usize = 256;
            const OFFSET_ALIGN: usize = 512;
            let max_layers = gpu_image.size.depth_or_array_layers;
            let layer_side = gpu_image.size.width;
            let est_bytes = extracted.tile_uploads.len()
                * if gpu_state.allocated_bc1 {
                    16 * 1024
                } else {
                    100 * 1024
                };
            gpu_state.staging_bytes.clear();
            if gpu_state.staging_bytes.capacity() < est_bytes {
                gpu_state.staging_bytes.reserve(est_bytes);
            }
            #[derive(Clone, Copy)]
            struct StagedMipCopy {
                buf_offset: u64,
                padded_bpr: u32,
                rows: u32,
                mip: u32,
                tx: u32,
                ty: u32,
                layer: u32,
                mip_side: u32,
            }
            let mut copies: Vec<StagedMipCopy> =
                Vec::with_capacity(extracted.tile_uploads.len() * BASE_TILE_MIP_LEVELS as usize);

            for upload in extracted.tile_uploads.drain(..) {
                if upload.layer >= max_layers || upload.use_bc1 != gpu_state.allocated_bc1 {
                    continue;
                }
                if (upload.tx + 1) * BASE_TILE_SIDE > layer_side
                    || (upload.ty + 1) * BASE_TILE_SIDE > layer_side
                {
                    continue;
                }
                for mip in 0..BASE_TILE_MIP_LEVELS {
                    let mip_side = base_tile_mip_side(mip);
                    let (offset, len) = base_tile_mip_byte_range(mip, upload.use_bc1);
                    if offset + len > upload.mips.len() {
                        break;
                    }
                    let raw_bpr = if upload.use_bc1 {
                        ((mip_side / 4) * 8) as usize
                    } else {
                        (mip_side * 4) as usize
                    };
                    let rows = if upload.use_bc1 {
                        (mip_side / 4) as usize
                    } else {
                        mip_side as usize
                    };
                    let padded_bpr = raw_bpr.next_multiple_of(ROW_ALIGN);
                    let aligned_offset =
                        gpu_state.staging_bytes.len().next_multiple_of(OFFSET_ALIGN);
                    gpu_state.staging_bytes.resize(aligned_offset, 0);
                    let src = &upload.mips[offset..offset + len];
                    if padded_bpr == raw_bpr {
                        gpu_state.staging_bytes.extend_from_slice(src);
                    } else {
                        let pad = padded_bpr - raw_bpr;
                        for row in 0..rows {
                            let start = row * raw_bpr;
                            gpu_state
                                .staging_bytes
                                .extend_from_slice(&src[start..start + raw_bpr]);
                            let new_len = gpu_state.staging_bytes.len() + pad;
                            gpu_state.staging_bytes.resize(new_len, 0);
                        }
                    }
                    copies.push(StagedMipCopy {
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

            if !copies.is_empty() && !gpu_state.staging_bytes.is_empty() {
                let needed = gpu_state.staging_bytes.len() as u64;
                let slot = gpu_state.staging_ring_cursor % gpu_state.staging_ring.len();
                gpu_state.staging_ring_cursor = gpu_state.staging_ring_cursor.wrapping_add(1);
                let need_realloc = gpu_state.staging_ring[slot]
                    .as_ref()
                    .is_none_or(|(_, cap)| *cap < needed);
                if need_realloc {
                    let cap = needed.next_power_of_two().max(64 * 1024);
                    let buf = render_device.create_buffer(&BufferDescriptor {
                        label: Some("base_billboard_tile_staging"),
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
        }
    } else if gpu_state.staging_ring.iter().any(Option::is_some)
        || !gpu_state.staging_bytes.is_empty()
    {
        gpu_state.idle_upload_frames = gpu_state.idle_upload_frames.saturating_add(1);
        if gpu_state.idle_upload_frames >= 60 {
            gpu_state.staging_ring = [None, None];
            gpu_state.staging_bytes = Vec::new();
            gpu_state.idle_upload_frames = 0;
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

/// Pure data-oriented SoA state for the GPU-instanced Tier-0 base field.
#[derive(Resource)]
pub struct BaseBillboardAtlas {
    /// Device limits & format synced once from [`BillboardTextureEncoding`].
    use_bc1: bool,
    layer_side: u32,
    tiles_per_axis: u32,
    max_device_layers: u32,

    /// Currently allocated atlas layers on the GPU (`0` when unallocated/released).
    allocated_layers: u32,
    /// Instance buffer capacity on the GPU.
    allocated_instance_capacity: u32,
    /// Last applied world size (used for chunk AABBs & picking).
    world_size: f32,
    /// Active visibility flag (false while Gaussian splats are active).
    active: bool,
    /// Linear-light brightness multiplier applied to instances tagged with
    /// [`BASE_FLAG_SCORE_DIMMED`] (`1.0` when score highlighting is inactive).
    score_dim_factor: f32,

    // --- Flat SoA point arrays (indexed by dense slot `0..len`) ---
    image_ids: Vec<usize>,
    id_to_slot: HashMap<usize, u32>,
    chunk_of_slot: Vec<u32>,
    visual_hashes: Vec<u64>,
    layout_scales: Vec<f32>,
    hover_growths: Vec<f32>,
    /// Assigned atlas tile slot (`INVALID_TILE_SLOT` if not yet tiled).
    tile_slots: Vec<u32>,
    /// Exact mirror of the GPU `array<GpuBaseInstance>` buffer.
    gpu_instances: Vec<GpuBaseInstance>,

    // --- O(1) atlas tile free-list allocator ---
    /// Reverse lookup `tile_slot -> instance_slot` (`INVALID_TILE_SLOT` when free).
    tile_owner: Vec<u32>,
    free_tile_slots: Vec<u32>,
    resident_tile_count: usize,

    // --- Deduplicated dirty instance tracking ---
    dirty_slots: Vec<u32>,
    dirty_bits: Vec<u64>,

    // --- Static spatial chunks ---
    chunks: Vec<BaseChunk>,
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
            allocated_layers: 0,
            allocated_instance_capacity: 0,
            world_size: 1.0,
            active: true,
            score_dim_factor: 1.0,
            image_ids: Vec::new(),
            id_to_slot: HashMap::new(),
            chunk_of_slot: Vec::new(),
            visual_hashes: Vec::new(),
            layout_scales: Vec::new(),
            hover_growths: Vec::new(),
            tile_slots: Vec::new(),
            gpu_instances: Vec::new(),
            tile_owner: Vec::new(),
            free_tile_slots: Vec::new(),
            resident_tile_count: 0,
            dirty_slots: Vec::new(),
            dirty_bits: Vec::new(),
            chunks: Vec::new(),
            prev_camera: None,
        }
    }
}

impl BaseBillboardAtlas {
    pub fn configure_device(&mut self, encoding: BillboardTextureEncoding, max_array_layers: u32) {
        self.use_bc1 = encoding.format == BillboardTextureFormat::Bc7;
        let max_dim = encoding.max_texture_side.max(BASE_TILE_SIDE);
        let layer_side =
            (PREFERRED_ATLAS_LAYER_SIDE.min(max_dim) / BASE_TILE_SIDE).max(1) * BASE_TILE_SIDE;
        self.layer_side = layer_side;
        self.tiles_per_axis = layer_side / BASE_TILE_SIDE;
        self.max_device_layers = max_array_layers.clamp(1, 2048);
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn use_bc1(&self) -> bool {
        self.use_bc1
    }

    pub fn tiles_per_layer(&self) -> u32 {
        self.tiles_per_axis * self.tiles_per_axis
    }

    pub fn bytes_per_tile(&self) -> usize {
        if self.use_bc1 {
            BASE_TILE_BC1_BYTES
        } else {
            BASE_TILE_RGBA8_BYTES
        }
    }

    pub fn bytes_per_layer(&self) -> usize {
        self.tiles_per_layer() as usize * self.bytes_per_tile()
    }

    /// Maximum VRAM budget the base atlas may claim out of `total_budget_bytes`.
    pub fn max_layers_for_budget(&self, total_budget_bytes: usize) -> u32 {
        if total_budget_bytes == 0 {
            return 0;
        }
        let max_bytes = (total_budget_bytes * BASE_ATLAS_MAX_BUDGET_NUMERATOR)
            / BASE_ATLAS_MAX_BUDGET_DENOMINATOR;
        let per_layer = self.bytes_per_layer().max(1);
        let layers = max_bytes / per_layer;
        let layers = if layers > 0 {
            layers
        } else if per_layer.saturating_mul(2) <= total_budget_bytes {
            // Allow 1 layer on small budgets only when at least half of the
            // total budget remains for Hero (prevents RGBA8 fallback from
            // starving Hero on small session caps).
            1
        } else {
            0
        };
        (layers as u32).min(self.max_device_layers)
    }

    /// Exact VRAM currently allocated on the GPU for the Texture2DArray +
    /// instance buffer.
    pub fn allocated_vram_bytes(&self) -> usize {
        if !self.active || self.allocated_layers == 0 {
            return 0;
        }
        let atlas_bytes = self.allocated_layers as usize * self.bytes_per_layer();
        let instance_bytes =
            self.allocated_instance_capacity as usize * std::mem::size_of::<GpuBaseInstance>();
        atlas_bytes + instance_bytes
    }

    /// Target VRAM the base atlas will need for `point_count` points under
    /// `total_budget_bytes` (used to reserve Hero's remaining budget ahead of
    /// scheduling).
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

    pub fn has_tile(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&slot| self.tile_slots[slot as usize] != INVALID_TILE_SLOT)
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn resident_tile_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.image_ids
            .iter()
            .enumerate()
            .filter_map(|(slot, &id)| (self.tile_slots[slot] != INVALID_TILE_SLOT).then_some(id))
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
    /// Tier-0 base billboard, used by marquee box-selection.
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

    /// Ensures the reserved render handles and both opaque/masked materials
    /// exist before spawning chunk entities.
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

    /// Rebuilds the flat SoA tables and static spatial chunks for a new point
    /// set. Preserves resident atlas tiles across non-reset updates when
    /// `preserve_tiles` is true and a point's visual hash is unchanged.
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
        // Derivation contract: clear all Base residency bits up front and re-set
        // ONLY the tiles that survive into the rebuilt atlas below.
        tiers.clear_all_resident_base();

        // Capture existing tiles so folder open/close or rearrangements keep
        // every resident GPU tile in place with zero re-uploads.
        let mut preserved: HashMap<usize, (u64, u32, [f32; 2], u32)> = if preserve_tiles {
            let mut map = HashMap::with_capacity(self.resident_tile_count);
            for (slot, &image_id) in self.image_ids.iter().enumerate() {
                let tile_slot = self.tile_slots[slot];
                if tile_slot != INVALID_TILE_SLOT {
                    let inst = self.gpu_instances[slot];
                    map.insert(
                        image_id,
                        (
                            self.visual_hashes[slot],
                            tile_slot,
                            inst.half_extents,
                            inst.flags_and_color,
                        ),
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
        self.tile_slots.clear();
        self.gpu_instances.clear();
        self.dirty_slots.clear();
        self.dirty_bits.clear();
        self.prev_camera = None;

        let decodable: Vec<&BillboardPoint> = points.iter().filter(|p| p.is_decodable()).collect();
        let count = decodable.len();
        if !self.active || count == 0 {
            self.resident_tile_count = 0;
            self.free_tile_slots.clear();
            self.tile_owner.clear();
            if self.allocated_layers > 0 {
                self.allocated_layers = 0;
                bridge.pending_atlas_alloc = None;
                bridge.pending_tile_uploads.clear();
                bridge.pending_atlas_release = true;
                Self::touch_materials(bridge, materials);
            }
            return;
        }

        let (opaque_mat, masked_mat) = Self::ensure_assets(bridge, images, buffers, materials);

        // Size atlas layers for the catalog within the base VRAM slice.
        let per_layer = self.tiles_per_layer().max(1);
        let max_layers = self.max_layers_for_budget(total_budget_bytes);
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

        let reset_atlas = !preserve_tiles || target_layers < self.allocated_layers;
        if reset_atlas {
            preserved.clear();
        }
        if target_layers == 0 {
            if self.allocated_layers > 0 {
                self.allocated_layers = 0;
                bridge.pending_atlas_alloc = None;
                bridge.pending_tile_uploads.clear();
                bridge.pending_atlas_release = true;
                Self::touch_materials(bridge, materials);
            }
        } else if target_layers != self.allocated_layers || reset_atlas {
            let preserve_layers = if reset_atlas {
                0
            } else {
                self.allocated_layers.min(target_layers)
            };
            bridge.pending_atlas_release = false;
            bridge.pending_atlas_alloc = Some(AtlasAllocCommand {
                layer_side: self.layer_side,
                layer_count: target_layers,
                use_bc1: self.use_bc1,
                preserve_layers,
                relocations: Vec::new(),
            });
            self.allocated_layers = target_layers;
            Self::touch_materials(bridge, materials);
        }

        let total_tile_slots = (self.allocated_layers * per_layer) as usize;
        self.tile_owner.clear();
        self.tile_owner.resize(total_tile_slots, INVALID_TILE_SLOT);
        self.resident_tile_count = 0;

        self.image_ids.reserve(count);
        self.id_to_slot.reserve(count);
        self.chunk_of_slot.resize(count, 0);
        self.visual_hashes.reserve(count);
        self.layout_scales.reserve(count);
        self.hover_growths.reserve(count);
        self.tile_slots.reserve(count);
        self.gpu_instances.reserve(count);

        for point in &decodable {
            let slot = self.image_ids.len() as u32;
            let vhash = point_visual_hash(point);
            let mut half_extents = half_extents_from_size(point.source_size);
            let mut tile_slot = INVALID_TILE_SLOT;
            let mut flags_and_color = 0u32;

            if let Some(&(old_hash, old_tile, old_extents, old_fc)) = preserved.get(&point.image_id)
            {
                if old_hash == vhash && (old_tile as usize) < total_tile_slots {
                    tile_slot = old_tile;
                    half_extents = old_extents;
                    // Clear transient Hero/Withheld/Score bits; Hero residency is
                    // re-applied by callers and score dimming is derived from
                    // `point.score` below.
                    flags_and_color = old_fc
                        & !(BASE_FLAG_HIDDEN_BY_HERO | BASE_FLAG_WITHHELD | BASE_FLAG_SCORE_DIMMED);
                    self.tile_owner[old_tile as usize] = slot;
                    self.resident_tile_count += 1;
                    tiers.set_resident_base(point.image_id, true);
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
            self.tile_slots.push(tile_slot);
            self.gpu_instances.push(GpuBaseInstance {
                center_and_scale: [
                    point.position.x,
                    point.position.y,
                    point.position.z,
                    point.scale,
                ],
                half_extents,
                tile_slot,
                flags_and_color,
            });
        }

        // Rebuild free-list stack from unoccupied tile slots (pop lowest first).
        self.free_tile_slots.clear();
        self.free_tile_slots
            .reserve(total_tile_slots.saturating_sub(self.resident_tile_count));
        for tile_slot in (0..total_tile_slots as u32).rev() {
            if self.tile_owner[tile_slot as usize] == INVALID_TILE_SLOT {
                self.free_tile_slots.push(tile_slot);
            }
        }

        // Ensure GPU storage buffer fits `count` instances and upload initial array.
        let required_cap = (count as u32).next_power_of_two().max(256);
        if required_cap > self.allocated_instance_capacity {
            self.allocated_instance_capacity = required_cap;
            bridge.pending_instance_capacity = Some(required_cap);
            Self::touch_materials(bridge, materials);
        }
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
                let flags = self.gpu_instances[slot as usize].flags();
                if (flags & BASE_FLAG_HAS_TILE) != 0 && (flags & BASE_FLAG_HAS_ALPHA) != 0 {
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
                    Visibility::Inherited,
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
                    if alpha_tiled_count > 0 {
                        Visibility::Inherited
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
    /// was displaced so the caller can restore its point-cloud marker if not
    /// covered by Hero.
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
    /// `preferred_victim` image id in O(1) when the atlas is full.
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
        if self.allocated_layers == 0 || tile.bc1 != self.use_bc1 {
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
            // Atlas full: prefer the classifier's lowest-importance victim in
            // O(1), falling back to the resident tile farthest from camera.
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
                let was_alpha = (self.gpu_instances[v_idx].flags() & BASE_FLAG_HAS_ALPHA) != 0;
                self.tile_slots[v_idx] = INVALID_TILE_SLOT;
                let old_flags = self.gpu_instances[v_idx].flags();
                self.gpu_instances[v_idx].tile_slot = INVALID_TILE_SLOT;
                self.gpu_instances[v_idx]
                    .set_flags(old_flags & !(BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_ALPHA));
                self.mark_dirty(victim_inst_slot);
                if was_alpha {
                    let chunk_idx = self.chunk_of_slot[v_idx] as usize;
                    self.chunks[chunk_idx].alpha_tiled_count =
                        self.chunks[chunk_idx].alpha_tiled_count.saturating_sub(1);
                    if self.chunks[chunk_idx].alpha_tiled_count == 0 {
                        if let Some(vis_q) = chunk_vis.as_deref_mut() {
                            if let Ok(mut vis) = vis_q.get_mut(self.chunks[chunk_idx].masked_entity)
                            {
                                *vis = Visibility::Hidden;
                            }
                        }
                    }
                }
                evicted_id = Some(self.image_ids[v_idx]);
            }
            self.tile_slots[slot_idx] = victim_tile;
            self.tile_owner[victim_tile as usize] = slot;
            victim_tile
        };

        let was_alpha = (self.gpu_instances[slot_idx].flags() & BASE_FLAG_HAS_TILE) != 0
            && (self.gpu_instances[slot_idx].flags() & BASE_FLAG_HAS_ALPHA) != 0;
        let now_alpha = tile.has_alpha;

        let half_extents = half_extents_from_size(Some(tile.source_size));
        let old_flags = self.gpu_instances[slot_idx].flags();
        let mut new_flags = (old_flags | BASE_FLAG_HAS_TILE) & !BASE_FLAG_HAS_ALPHA;
        if now_alpha {
            new_flags |= BASE_FLAG_HAS_ALPHA;
        }
        self.gpu_instances[slot_idx].half_extents = half_extents;
        self.gpu_instances[slot_idx].tile_slot = tile_slot;
        self.gpu_instances[slot_idx].set_flags(new_flags);
        self.gpu_instances[slot_idx].set_avg_rgb([
            tile.avg_rgba[0],
            tile.avg_rgba[1],
            tile.avg_rgba[2],
        ]);
        self.mark_dirty(slot);

        let chunk_idx = self.chunk_of_slot[slot_idx] as usize;
        if !was_alpha && now_alpha {
            self.chunks[chunk_idx].alpha_tiled_count += 1;
            if self.chunks[chunk_idx].alpha_tiled_count == 1 {
                if let Some(vis_q) = chunk_vis {
                    if let Ok(mut vis) = vis_q.get_mut(self.chunks[chunk_idx].masked_entity) {
                        *vis = Visibility::Inherited;
                    }
                }
            }
        } else if was_alpha && !now_alpha {
            self.chunks[chunk_idx].alpha_tiled_count =
                self.chunks[chunk_idx].alpha_tiled_count.saturating_sub(1);
            if self.chunks[chunk_idx].alpha_tiled_count == 0 {
                if let Some(vis_q) = chunk_vis {
                    if let Ok(mut vis) = vis_q.get_mut(self.chunks[chunk_idx].masked_entity) {
                        *vis = Visibility::Hidden;
                    }
                }
            }
        }

        let per_layer = self.tiles_per_layer();
        let layer = tile_slot / per_layer;
        let rem = tile_slot % per_layer;
        let tx = rem % self.tiles_per_axis;
        let ty = rem / self.tiles_per_axis;
        bridge.pending_tile_uploads.push(GpuTileUpload {
            layer,
            tx,
            ty,
            use_bc1: tile.bc1,
            mips: tile.mips,
        });

        if let Some(vid) = evicted_id {
            tiers.set_resident_base(vid, false);
        }
        tiers.set_resident_base(image_id, true);

        evicted_id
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
        self.mark_dirty(slot);
    }

    /// Invalidates the tile for `image_id` when its media revision/face path
    /// changed so it will re-encode cleanly.
    pub fn invalidate_tile(
        &mut self,
        image_id: usize,
        new_point: &BillboardPoint,
        chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        tiers: &mut BillboardTierStore,
    ) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            tiers.set_resident_base(image_id, false);
            return;
        };
        let slot_idx = slot as usize;
        self.visual_hashes[slot_idx] = point_visual_hash(new_point);
        let tile_slot = self.tile_slots[slot_idx];
        if tile_slot == INVALID_TILE_SLOT {
            tiers.set_resident_base(image_id, false);
            return;
        }
        let was_alpha = (self.gpu_instances[slot_idx].flags() & BASE_FLAG_HAS_ALPHA) != 0;
        self.tile_slots[slot_idx] = INVALID_TILE_SLOT;
        self.tile_owner[tile_slot as usize] = INVALID_TILE_SLOT;
        self.free_tile_slots.push(tile_slot);
        self.resident_tile_count = self.resident_tile_count.saturating_sub(1);
        tiers.set_resident_base(image_id, false);

        let old_flags = self.gpu_instances[slot_idx].flags();
        self.gpu_instances[slot_idx].tile_slot = INVALID_TILE_SLOT;
        self.gpu_instances[slot_idx]
            .set_flags(old_flags & !(BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_ALPHA));
        self.mark_dirty(slot);

        if was_alpha {
            let chunk_idx = self.chunk_of_slot[slot_idx] as usize;
            self.chunks[chunk_idx].alpha_tiled_count =
                self.chunks[chunk_idx].alpha_tiled_count.saturating_sub(1);
            if self.chunks[chunk_idx].alpha_tiled_count == 0 {
                if let Some(vis_q) = chunk_vis {
                    if let Ok(mut vis) = vis_q.get_mut(self.chunks[chunk_idx].masked_entity) {
                        *vis = Visibility::Hidden;
                    }
                }
            }
        }
    }

    /// Adjusts the allocated `Texture2DArray` layer count dynamically when the
    /// user changes the `Texture VRAM` slider or when a GPU yield sets budget
    /// to zero.
    ///
    /// Only shrinks when `allocated_layers` actually exceeds the VRAM budget's
    /// `max_layers` (never because a folder close reduced point count), and
    /// relocates surviving high-layer tiles into free lower-layer slots on the
    /// GPU before evicting any overflow. Returns `(evicted_ids, grew_layers)`.
    pub fn enforce_budget(
        &mut self,
        total_budget_bytes: usize,
        bridge: &mut BaseAtlasRenderBridge,
        materials: &mut Assets<BaseBillboardMaterial>,
        mut chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
        tiers: &mut BillboardTierStore,
    ) -> (Vec<usize>, bool) {
        let count = self.gpu_instances.len();
        if !self.active || count == 0 {
            return (Vec::new(), false);
        }
        let per_layer = self.tiles_per_layer().max(1);
        let max_layers = self.max_layers_for_budget(total_budget_bytes);
        let target_layers = if max_layers == 0 {
            0
        } else if self.allocated_layers > max_layers {
            // Budget shrink: clamp down to what fits under the new VRAM cap.
            max_layers
        } else {
            // Budget growth or steady state: grow toward needed_layers, never
            // shrink just because point count fell after a folder collapse.
            let needed_layers = (count as u32).div_ceil(per_layer).clamp(1, max_layers);
            self.allocated_layers.max(needed_layers)
        };
        if target_layers == self.allocated_layers {
            return (Vec::new(), false);
        }

        let mut evicted = Vec::new();
        let target_slots = (target_layers * per_layer) as usize;
        if target_layers < self.allocated_layers {
            let gpu_preserved_layers = bridge
                .pending_atlas_alloc
                .as_ref()
                .map_or(self.allocated_layers, |cmd| cmd.preserve_layers);
            let mut low_free: Vec<u32> = self
                .free_tile_slots
                .iter()
                .copied()
                .filter(|&s| (s as usize) < target_slots)
                .collect();
            let mut relocations = Vec::new();

            for tile_slot in target_slots..self.tile_owner.len() {
                let inst_slot = self.tile_owner[tile_slot];
                if inst_slot == INVALID_TILE_SLOT {
                    continue;
                }
                let idx = inst_slot as usize;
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

                        // Rewrite any queued upload targeting `src` to land at `dst`.
                        let mut relocated_in_pending = false;
                        for upload in &mut bridge.pending_tile_uploads {
                            if upload.layer == src_layer
                                && upload.tx == src_tx
                                && upload.ty == src_ty
                            {
                                upload.layer = dst_layer;
                                upload.tx = dst_tx;
                                upload.ty = dst_ty;
                                relocated_in_pending = true;
                            }
                        }
                        if !relocated_in_pending && src_layer < gpu_preserved_layers {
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

                let was_alpha = (self.gpu_instances[idx].flags() & BASE_FLAG_HAS_ALPHA) != 0;
                self.tile_slots[idx] = INVALID_TILE_SLOT;
                let old_flags = self.gpu_instances[idx].flags();
                self.gpu_instances[idx].tile_slot = INVALID_TILE_SLOT;
                self.gpu_instances[idx]
                    .set_flags(old_flags & !(BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_ALPHA));
                self.mark_dirty(inst_slot);
                self.resident_tile_count = self.resident_tile_count.saturating_sub(1);
                if was_alpha {
                    let chunk_idx = self.chunk_of_slot[idx] as usize;
                    self.chunks[chunk_idx].alpha_tiled_count =
                        self.chunks[chunk_idx].alpha_tiled_count.saturating_sub(1);
                    if self.chunks[chunk_idx].alpha_tiled_count == 0 {
                        if let Some(vis_q) = chunk_vis.as_deref_mut() {
                            if let Ok(mut vis) = vis_q.get_mut(self.chunks[chunk_idx].masked_entity)
                            {
                                *vis = Visibility::Hidden;
                            }
                        }
                    }
                }
                let evicted_id = self.image_ids[idx];
                tiers.set_resident_base(evicted_id, false);
                evicted.push(evicted_id);
            }
            self.tile_owner.truncate(target_slots);
            self.free_tile_slots = low_free;
            bridge
                .pending_tile_uploads
                .retain(|u| u.layer < target_layers);
            if target_layers == 0 {
                bridge.pending_atlas_alloc = None;
                bridge.pending_atlas_release = true;
            } else {
                bridge.pending_atlas_release = false;
                bridge.pending_atlas_alloc = Some(AtlasAllocCommand {
                    layer_side: self.layer_side,
                    layer_count: target_layers,
                    use_bc1: self.use_bc1,
                    preserve_layers: target_layers.min(gpu_preserved_layers),
                    relocations,
                });
            }
            self.allocated_layers = target_layers;
            Self::touch_materials(bridge, materials);
            (evicted, false)
        } else {
            let old_layers = self.allocated_layers;
            let old_slots = self.tile_owner.len();
            self.tile_owner.resize(target_slots, INVALID_TILE_SLOT);
            for tile_slot in (old_slots as u32..target_slots as u32).rev() {
                self.free_tile_slots.push(tile_slot);
            }
            bridge.pending_atlas_release = false;
            bridge.pending_atlas_alloc = Some(AtlasAllocCommand {
                layer_side: self.layer_side,
                layer_count: target_layers,
                use_bc1: self.use_bc1,
                preserve_layers: old_layers,
                relocations: Vec::new(),
            });
            self.allocated_layers = target_layers;
            Self::touch_materials(bridge, materials);
            (evicted, true)
        }
    }

    /// Enables or disables base atlas rendering (releases GPU atlas VRAM when
    /// Gaussian splats take over).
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
        }
        if !active && self.allocated_layers > 0 {
            self.allocated_layers = 0;
            self.resident_tile_count = 0;
            self.free_tile_slots.clear();
            self.tile_owner.clear();
            for (slot, tile) in self.tile_slots.iter_mut().enumerate() {
                if *tile != INVALID_TILE_SLOT {
                    *tile = INVALID_TILE_SLOT;
                    let flags = self.gpu_instances[slot].flags();
                    self.gpu_instances[slot].tile_slot = INVALID_TILE_SLOT;
                    self.gpu_instances[slot]
                        .set_flags(flags & !(BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_ALPHA));
                }
            }
            bridge.pending_atlas_alloc = None;
            bridge.pending_tile_uploads.clear();
            bridge.pending_atlas_release = true;
            Self::touch_materials(bridge, materials);
        }
    }

    /// Coalesces dirty instance slots into minimal contiguous `write_buffer`
    /// patches and appends them to `bridge`.
    pub fn flush_dirty_instances(&mut self, bridge: &mut BaseAtlasRenderBridge) {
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
        if !self.active || self.resident_tile_count == 0 {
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

#[derive(SystemParam)]
pub(crate) struct BaseFrameSyncContext<'w> {
    loading: Option<Res<'w, crate::image_loading::ImageLoadingState>>,
    cloud: Option<ResMut<'w, crate::point_cloud::PointCloud>>,
    loader: Option<ResMut<'w, crate::base_tile_loader::BaseTileLoader>>,
    tiers: ResMut<'w, BillboardTierStore>,
    scene: Option<Res<'w, crate::ExplorerScene>>,
    video_times: crate::video_controls::OptionalVideoStillTimes<'w>,
}

/// Updates the shared base billboard uniform block once per frame from the
/// active camera, facing mode, cutaway slice, view bounds, and splat toggle,
/// enforces dynamic VRAM budget changes (including GPU yield), and flushes
/// coalesced dirty instance patches to the render bridge.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_base_atlas_frame(
    mut atlas: ResMut<BaseBillboardAtlas>,
    mut bridge: ResMut<BaseAtlasRenderBridge>,
    mut materials: ResMut<Assets<BaseBillboardMaterial>>,
    facing: Res<BillboardFacingSettings>,
    view_bounds: Res<ViewBounds>,
    controls: Res<spatial_viewer_ui::ControlPanelState>,
    splat_active: Res<SplatActive>,
    mut sync_ctx: BaseFrameSyncContext,
    mut chunk_vis: Query<&mut Visibility, With<BaseAtlasChunkEntity>>,
    camera_query: Query<&Transform, With<FlyCamera>>,
) {
    let active = !splat_active.0;
    atlas.set_active(active, &mut bridge, &mut materials, &mut sync_ctx.tiers);
    if active {
        if let Some(loading) = sync_ctx.loading.as_deref() {
            let (evicted, grew) = atlas.enforce_budget(
                loading.total_texture_budget_bytes(),
                &mut bridge,
                &mut materials,
                Some(&mut chunk_vis),
                &mut sync_ctx.tiers,
            );
            if !evicted.is_empty() {
                if let Some(cloud) = sync_ctx.cloud.as_deref_mut() {
                    for &id in &evicted {
                        if !loading.is_drawable(id) {
                            cloud.set_point_visible(id, true);
                        }
                    }
                }
            }
            if (!evicted.is_empty() || grew) && !loading.uploads_paused() {
                if let (Some(loader), Some(scene)) =
                    (sync_ctx.loader.as_deref_mut(), sync_ctx.scene.as_deref())
                {
                    loader.requeue_missing(
                        &scene.image_points,
                        Some(&sync_ctx.video_times),
                        &atlas,
                        &mut sync_ctx.tiers,
                    );
                }
            }
        }
    }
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
        let center = positions[slot as usize].to_array();
        let slot_f = slot as f32;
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

    fn test_tile(width: u32, height: u32, with_alpha: bool) -> EncodedBaseTile {
        let mut img = RgbaImage::new(16, 16);
        for (x, _y, p) in img.enumerate_pixels_mut() {
            *p = Rgba([180, 100, 40, if with_alpha && x >= 8 { 0 } else { 255 }]);
        }
        encode_base_tile_from_rgba(img.as_raw(), 16, 16, UVec2::new(width, height), true)
    }

    #[test]
    fn gpu_base_instance_is_32_bytes_and_packs_flags_and_rgb_cleanly() {
        assert_eq!(std::mem::size_of::<GpuBaseInstance>(), 32);
        let mut inst = GpuBaseInstance::default();
        inst.set_flags(BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_ALPHA);
        inst.set_avg_rgb([12, 34, 56]);
        assert_eq!(inst.flags(), BASE_FLAG_HAS_TILE | BASE_FLAG_HAS_ALPHA);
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
}
