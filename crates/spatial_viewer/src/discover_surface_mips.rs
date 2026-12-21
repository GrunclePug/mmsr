//! Hardware linear-light mipmap generation for the offscreen Discover UI
//! billboard surface.
//!
//! Bevy's `RenderTarget::Image` binds the target image's default `TextureView`,
//! which requires `mip_level_count == 1`. To sample the 3D Discover gallery
//! billboard with trilinear + anisotropic filtering (eliminating aliasing at
//! default viewing distance and shimmer at oblique angles), `DiscoverUiCamera`
//! renders into a single-mip `source` target and this render-graph node runs
//! immediately after `Node2d::Upscaling` to copy mip 0 into the mipmapped
//! `display` texture and generate levels `1..mip_level_count` in linear light
//! (`Bgra8UnormSrgb` handles sRGB <-> linear conversion in hardware).

use std::sync::Mutex;

use bevy::core_pipeline::core_2d::graph::{Core2d, Node2d};
use bevy::ecs::query::QueryItem;
use bevy::prelude::*;
use bevy::render::extract_component::ExtractComponentPlugin;
use bevy::render::extract_resource::{extract_resource, ExtractResource};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_graph::{
    NodeRunError, RenderGraph, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode,
    ViewNodeRunner,
};
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayout, BindGroupLayoutEntry, BindingType,
    ColorTargetState, ColorWrites, Extent3d, LoadOp, MultisampleState, Operations, Origin3d,
    PipelineLayoutDescriptor, PrimitiveState, RawFragmentState, RawRenderPipelineDescriptor,
    RawVertexState, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StoreOp, TexelCopyTextureInfo,
    TextureAspect, TextureFormat, TextureId, TextureSampleType, TextureView, TextureViewDescriptor,
    TextureViewDimension,
};
use bevy::render::renderer::{RenderContext, RenderDevice};
use bevy::render::texture::GpuImage;
use bevy::render::view::{prepare_view_uniforms, ExtractedView};
use bevy::render::{ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};
use bevy::ui_render::UiCameraView;

use crate::discover_world::DiscoverUiCamera;

pub(crate) const DISCOVER_SURFACE_FORMAT: TextureFormat = TextureFormat::Bgra8UnormSrgb;
/// Matches Bevy's internal `UI_CAMERA_FAR` in `bevy_ui_render::extract_ui_camera_view`.
const BEVY_UI_CAMERA_FAR: f32 = 1000.0;

const MIP_BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOut {
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32(idx & 2u) * 2 - 1);
    var out: VertexOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

const PI: f32 = 3.14159265359;

fn sinc(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1e-5) {
        return 1.0;
    }
    let px = PI * x;
    return sin(px) / px;
}

fn lanczos2(x: f32) -> f32 {
    let ax = abs(x);
    if (ax >= 2.0) {
        return 0.0;
    }
    return sinc(x) * sinc(x * 0.5);
}

// Linear-light symmetric scaled Lanczos2 downsample with main-lobe min/max
// anti-ringing (`textureLoad` on `Bgra8UnormSrgb` decodes sRGB -> linear and
// output encodes linear -> sRGB in hardware). Computes exact symmetric tap
// bounds `[x0..=x1] x [y0..=y1]` from `center ± 2 * scale` so both even and
// odd mip dimensions (e.g. 7->3, 225->112) stay phase-centered and symmetric.
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let src_u = textureDimensions(src_tex, 0);
    let dst_u = max(src_u >> vec2<u32>(1u), vec2<u32>(1u));
    let src_i = vec2<i32>(src_u);
    let scale = vec2<f32>(src_u) / vec2<f32>(dst_u);
    let filter_scale = max(scale, vec2<f32>(1.0));
    let inv_scale = vec2<f32>(1.0) / filter_scale;
    let support = vec2<f32>(2.0) * filter_scale;
    let center = in.pos.xy * scale - vec2<f32>(0.5);

    let x0 = max(i32(floor(center.x - support.x)), 0);
    let x1 = min(i32(ceil(center.x + support.x)), src_i.x - 1);
    let y0 = max(i32(floor(center.y - support.y)), 0);
    let y1 = min(i32(ceil(center.y + support.y)), src_i.y - 1);

    var sum = vec4<f32>(0.0);
    var w_sum = 0.0;
    var lo = vec4<f32>(1e9);
    var hi = vec4<f32>(-1e9);
    var has_main = false;

    for (var sy: i32 = y0; sy <= y1; sy = sy + 1) {
        let dy = (f32(sy) - center.y) * inv_scale.y;
        let wy = lanczos2(dy);
        if (wy == 0.0) {
            continue;
        }
        let in_main_y = abs(dy) <= 1.0 && wy > 0.0;
        for (var sx: i32 = x0; sx <= x1; sx = sx + 1) {
            let dx = (f32(sx) - center.x) * inv_scale.x;
            let wx = lanczos2(dx);
            if (wx == 0.0) {
                continue;
            }
            let w = wx * wy;
            let sample_lin = textureLoad(src_tex, vec2<i32>(sx, sy), 0);
            sum = sum + sample_lin * w;
            w_sum = w_sum + w;
            if (in_main_y && abs(dx) <= 1.0 && wx > 0.0) {
                lo = min(lo, sample_lin);
                hi = max(hi, sample_lin);
                has_main = true;
            }
        }
    }

    var color = sum / max(w_sum, 1e-6);
    if (has_main) {
        color = clamp(color, lo, hi);
    }
    return clamp(color, vec4<f32>(0.0), vec4<f32>(1.0));
}
"#;

/// Pairs the single-mip offscreen camera render target (`source`) with the
/// mipmapped billboard texture (`display`) populated after each Discover UI
/// camera pass.
#[derive(Resource, Clone, Default, ExtractResource)]
pub(crate) struct DiscoverSurfaceMipTargets {
    pub source: Option<AssetId<Image>>,
    pub display: Option<AssetId<Image>>,
}

/// Active sub-rectangle of the virtual high-DPI Discover UI space rendered into
/// the fixed-size offscreen render target (`rt_texture`).
///
/// When the 3D camera approaches the Discover billboard, the UI layout scales
/// up across discrete virtual DPI tiers (`2x..12x`) while `DiscoverUiCamera`'s
/// orthographic projection pans over `[origin_px .. origin_px + size_px]` and
/// `DiscoverGallerySurface`'s `StandardMaterial::uv_transform` maps the quad's
/// visible area onto that exact crisp crop.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, ExtractResource)]
pub(crate) struct DiscoverSurfaceCrop {
    pub origin_px: Vec2,
    pub size_px: Vec2,
    pub active: bool,
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct DiscoverSurfaceMipLabel;

#[derive(Resource)]
struct DiscoverSurfaceMipPipeline {
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
}

struct CachedMipChain {
    texture_id: TextureId,
    size: Extent3d,
    mip_level_count: u32,
    passes: Vec<(BindGroup, TextureView)>,
}

#[derive(Default)]
struct DiscoverSurfaceMipNode {
    cached: Mutex<Option<CachedMipChain>>,
}

pub(crate) struct DiscoverSurfaceMipsPlugin;

impl Plugin for DiscoverSurfaceMipsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<DiscoverSurfaceMipTargets>()
            .init_resource::<DiscoverSurfaceCrop>()
            .add_plugins(ExtractComponentPlugin::<DiscoverUiCamera>::default());
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(
                ExtractSchedule,
                (
                    extract_resource::<DiscoverSurfaceMipTargets>,
                    extract_resource::<DiscoverSurfaceCrop>,
                ),
            )
            .add_systems(RenderStartup, init_discover_surface_mip_pipeline)
            .add_systems(
                Render,
                apply_discover_surface_crop_projection
                    .in_set(RenderSystems::PrepareResources)
                    .before(prepare_view_uniforms),
            );
        let has_core_2d = render_app
            .world()
            .get_resource::<RenderGraph>()
            .is_some_and(|graph| graph.get_sub_graph(Core2d).is_some());
        if has_core_2d {
            render_app
                .add_render_graph_node::<ViewNodeRunner<DiscoverSurfaceMipNode>>(
                    Core2d,
                    DiscoverSurfaceMipLabel,
                )
                .add_render_graph_edges(Core2d, (Node2d::Upscaling, DiscoverSurfaceMipLabel));
        }
    }
}

fn apply_discover_surface_crop_projection(
    crop: Res<DiscoverSurfaceCrop>,
    cameras: Query<&UiCameraView, With<DiscoverUiCamera>>,
    mut views: Query<&mut ExtractedView>,
) {
    if !crop.active || crop.size_px.x < 1.0 || crop.size_px.y < 1.0 {
        return;
    }
    let projection = Mat4::orthographic_rh(
        crop.origin_px.x,
        crop.origin_px.x + crop.size_px.x,
        crop.origin_px.y + crop.size_px.y,
        crop.origin_px.y,
        0.0,
        BEVY_UI_CAMERA_FAR,
    );
    for ui_view in &cameras {
        if let Ok(mut view) = views.get_mut(ui_view.0) {
            view.clip_from_view = projection;
        }
    }
}

fn init_discover_surface_mip_pipeline(mut commands: Commands, device: Res<RenderDevice>) {
    let layout = device.create_bind_group_layout(
        Some("discover_surface_mip_layout"),
        &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    );
    let module = device
        .wgpu_device()
        .create_shader_module(ShaderModuleDescriptor {
            label: Some("discover_surface_mip_shader"),
            source: ShaderSource::Wgsl(MIP_BLIT_WGSL.into()),
        });
    let pipeline_layout = device
        .wgpu_device()
        .create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("discover_surface_mip_pipeline_layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
    let pipeline = RenderPipeline::from(device.wgpu_device().create_render_pipeline(
        &RawRenderPipelineDescriptor {
            label: Some("discover_surface_mip_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: RawVertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(RawFragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: DISCOVER_SURFACE_FORMAT,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                cull_mode: None,
                ..default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        },
    ));
    commands.insert_resource(DiscoverSurfaceMipPipeline { layout, pipeline });
}

impl ViewNode for DiscoverSurfaceMipNode {
    type ViewQuery = &'static DiscoverUiCamera;

    fn run<'w>(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        _view_query: QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let (Some(targets), Some(pipeline), Some(gpu_images)) = (
            world.get_resource::<DiscoverSurfaceMipTargets>(),
            world.get_resource::<DiscoverSurfaceMipPipeline>(),
            world.get_resource::<RenderAssets<GpuImage>>(),
        ) else {
            return Ok(());
        };
        let (Some(source_id), Some(display_id)) = (targets.source, targets.display) else {
            return Ok(());
        };
        let (Some(source), Some(display)) = (gpu_images.get(source_id), gpu_images.get(display_id))
        else {
            return Ok(());
        };
        if source.size != display.size
            || source.texture_format != DISCOVER_SURFACE_FORMAT
            || display.texture_format != DISCOVER_SURFACE_FORMAT
            || display.mip_level_count == 0
        {
            return Ok(());
        }

        render_context.command_encoder().copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &source.texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &display.texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            display.size,
        );

        if display.mip_level_count <= 1 {
            return Ok(());
        }

        let mut cached = self
            .cached
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let needs_rebuild = cached.as_ref().is_none_or(|chain| {
            chain.texture_id != display.texture.id()
                || chain.size != display.size
                || chain.mip_level_count != display.mip_level_count
        });
        if needs_rebuild {
            let device = render_context.render_device();
            let mut passes = Vec::with_capacity((display.mip_level_count - 1) as usize);
            for mip in 1..display.mip_level_count {
                let src_view = display.texture.create_view(&TextureViewDescriptor {
                    label: Some("discover_surface_mip_src"),
                    base_mip_level: mip - 1,
                    mip_level_count: Some(1),
                    ..default()
                });
                let dst_view = display.texture.create_view(&TextureViewDescriptor {
                    label: Some("discover_surface_mip_dst"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..default()
                });
                let bind_group = device.create_bind_group(
                    Some("discover_surface_mip_bg"),
                    &pipeline.layout,
                    &BindGroupEntries::single(&src_view),
                );
                passes.push((bind_group, dst_view));
            }
            *cached = Some(CachedMipChain {
                texture_id: display.texture.id(),
                size: display.size,
                mip_level_count: display.mip_level_count,
                passes,
            });
        }

        let Some(chain) = cached.as_ref() else {
            return Ok(());
        };
        for (bind_group, dst_view) in &chain.passes {
            let mut pass =
                render_context
                    .command_encoder()
                    .begin_render_pass(&RenderPassDescriptor {
                        label: Some("discover_surface_mip_downsample"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: dst_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Clear(wgpu_types::Color::TRANSPARENT),
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{DISCOVER_SURFACE_FORMAT, MIP_BLIT_WGSL};

    #[test]
    fn mip_blit_wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(MIP_BLIT_WGSL)
            .expect("Discover surface mip-blit WGSL should parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("Discover surface mip-blit WGSL should validate");
    }

    fn run_gpu_mip_blit(src_w: u32, src_h: u32, src_bgra: &[u8]) -> Option<Vec<u8>> {
        use wgpu::util::DeviceExt;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter =
            futures_lite::future::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) =
            futures_lite::future::block_on(adapter.request_device(&Default::default())).ok()?;
        let dst_w = (src_w >> 1).max(1);
        let dst_h = (src_h >> 1).max(1);

        let src_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("test_mip_src"),
                size: wgpu::Extent3d {
                    width: src_w,
                    height: src_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DISCOVER_SURFACE_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            src_bgra,
        );
        let dst_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_mip_dst"),
            size: wgpu::Extent3d {
                width: dst_w,
                height: dst_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DISCOVER_SURFACE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(MIP_BLIT_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: DISCOVER_SURFACE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let src_view = src_tex.create_view(&Default::default());
        let dst_view = dst_tex.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&src_view),
            }],
        });

        let padded_row = (dst_w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(padded_row * dst_h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &dst_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(dst_h),
                },
            },
            wgpu::Extent3d {
                width: dst_w,
                height: dst_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity((dst_w * dst_h * 4) as usize);
        for y in 0..dst_h as usize {
            let start = y * padded_row as usize;
            out.extend_from_slice(&mapped[start..start + (dst_w as usize) * 4]);
        }
        drop(mapped);
        readback.unmap();
        Some(out)
    }

    #[test]
    fn mip_blit_wgsl_is_symmetric_and_antiringed_at_odd_sizes() {
        // 7x7 -> 3x3 linear-light ramp: center pixel (1,1) MUST evaluate to
        // exact 0.50 linear (~188 sRGB), and left/right mirrored edges MUST match.
        let mut ramp_bgra = vec![0u8; 7 * 7 * 4];
        for y in 0..7u32 {
            for x in 0..7u32 {
                let lin = x as f32 / 6.0;
                let s = spatial_api::resample::linear_f32_to_srgb_u8(lin);
                let i = ((y * 7 + x) * 4) as usize;
                ramp_bgra[i..i + 4].copy_from_slice(&[s, s, s, 255]);
            }
        }
        let Some(ramp_out) = run_gpu_mip_blit(7, 7, &ramp_bgra) else {
            // Gracefully skip GPU readback on headless CI without any wgpu adapter.
            return;
        };
        let idx = |x: usize, y: usize| (y * 3 + x) * 4;
        let center_s = ramp_out[idx(1, 1)];
        let center_lin = spatial_api::resample::srgb_f32_to_linear(f32::from(center_s) / 255.0);
        assert!(
            (center_lin - 0.5).abs() < 0.008,
            "7->3 linear ramp center must be symmetric 0.50 linear (~188 sRGB), got sRGB={center_s} linear={center_lin:.5}"
        );
        let left_lin =
            spatial_api::resample::srgb_f32_to_linear(f32::from(ramp_out[idx(0, 1)]) / 255.0);
        let right_lin =
            spatial_api::resample::srgb_f32_to_linear(f32::from(ramp_out[idx(2, 1)]) / 255.0);
        assert!(
            ((left_lin + right_lin) - 1.0).abs() < 0.015,
            "7->3 linear ramp must be mirror-symmetric: left={left_lin:.5}, right={right_lin:.5}"
        );

        // Mirrored edge pattern at 7x7 -> 3x3 (bright border, dark center):
        // left & right outputs must match exactly and anti-ringing must prevent
        // overshoot outside [40, 220].
        let mut mirror_bgra = vec![0u8; 7 * 7 * 4];
        for y in 0..7u32 {
            for x in 0..7u32 {
                let v = if !(2..=4).contains(&x) { 220u8 } else { 40u8 };
                let i = ((y * 7 + x) * 4) as usize;
                mirror_bgra[i..i + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let mirror_out = run_gpu_mip_blit(7, 7, &mirror_bgra).expect("gpu readback");
        let left = mirror_out[idx(0, 1)];
        let right = mirror_out[idx(2, 1)];
        assert!(
            left.abs_diff(right) <= 1,
            "7->3 mirrored edges must match identically: left={left}, right={right}"
        );
        for px in mirror_out.chunks_exact(4) {
            assert!(
                (40..=220).contains(&px[0]),
                "anti-ringed GPU mip shader must never overshoot [40, 220], got {}",
                px[0]
            );
        }
    }
}
