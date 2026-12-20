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
    AddressMode, BindGroup, BindGroupEntries, BindGroupLayout, BindGroupLayoutEntry, BindingType,
    ColorTargetState, ColorWrites, Extent3d, FilterMode, LoadOp, MultisampleState, Operations,
    Origin3d, PipelineLayoutDescriptor, PrimitiveState, RawFragmentState,
    RawRenderPipelineDescriptor, RawVertexState, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipeline, Sampler, SamplerBindingType, SamplerDescriptor, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, StoreOp, TexelCopyTextureInfo, TextureAspect, TextureFormat,
    TextureId, TextureSampleType, TextureView, TextureViewDescriptor, TextureViewDimension,
};
use bevy::render::renderer::{RenderContext, RenderDevice};
use bevy::render::texture::GpuImage;
use bevy::render::{ExtractSchedule, RenderApp, RenderStartup};

use crate::discover_world::DiscoverUiCamera;

pub(crate) const DISCOVER_SURFACE_FORMAT: TextureFormat = TextureFormat::Bgra8UnormSrgb;

const MIP_BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOut {
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32(idx & 2u) * 2 - 1);
    var out: VertexOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return textureSample(src_tex, src_sampler, in.uv);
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

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct DiscoverSurfaceMipLabel;

#[derive(Resource)]
struct DiscoverSurfaceMipPipeline {
    layout: BindGroupLayout,
    sampler: Sampler,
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
            .add_plugins(ExtractComponentPlugin::<DiscoverUiCamera>::default());
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(
                ExtractSchedule,
                extract_resource::<DiscoverSurfaceMipTargets>,
            )
            .add_systems(RenderStartup, init_discover_surface_mip_pipeline);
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

fn init_discover_surface_mip_pipeline(mut commands: Commands, device: Res<RenderDevice>) {
    let layout = device.create_bind_group_layout(
        Some("discover_surface_mip_layout"),
        &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
        ],
    );
    let sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("discover_surface_mip_sampler"),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: FilterMode::Nearest,
        ..default()
    });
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
    commands.insert_resource(DiscoverSurfaceMipPipeline {
        layout,
        sampler,
        pipeline,
    });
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
                    &BindGroupEntries::sequential((&src_view, &pipeline.sampler)),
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
    use super::MIP_BLIT_WGSL;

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
}
