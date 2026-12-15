//! The guide buffers DLSS Ray Reconstruction reads alongside colour, depth
//! and motion.
//!
//! The same pass handles a mixed scene. Solari surfaces supply material and
//! normal data from Bevy's deferred buffer. Forward pictures, splats and
//! other unlit surfaces use the merged depth and their original radiance.

use bevy::prelude::*;

/// Normals in xyz, roughness in w: the packed layout, which is the one
/// `bevy_anti_alias` uses. RR wants normals as FP16 or FP32 floats, not the
/// `[0, 1]`-encoded unorm of Bevy's normal prepass.
const NORMAL_ROUGHNESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// RR reads the first three channels; sRGB formats are not supported.
const ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Matches `@workgroup_size(8, 8)` in the shader.
const WORKGROUP_SIDE: u32 = 8;

/// `GuideUniforms` in the shader. Field order is the ABI.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GuideUniforms {
    world_from_clip: [f32; 16],
    camera_position: [f32; 4],
    render_size: [u32; 2],
    has_deferred: u32,
    padding: u32,
}

/// The camera the depth was rendered from.
pub struct GuideCamera {
    /// Inverse of the jittered clip-from-world.
    pub world_from_clip: Mat4,
    pub position: Vec3,
}

pub struct GuideSurfaces<'a> {
    pub depth: &'a wgpu::TextureView,
    pub deferred: Option<&'a wgpu::TextureView>,
}

/// The guides, as RR's render parameters take them.
pub struct GuideViews<'a> {
    pub normal_roughness: &'a wgpu::TextureView,
    pub diffuse_albedo: &'a wgpu::TextureView,
    pub specular_albedo: &'a wgpu::TextureView,
}

/// The compute pass that writes the guides, and the textures it writes.
pub struct GuidePass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    empty_deferred: wgpu::TextureView,
    /// Rebuilt only when the render resolution changes.
    textures: Option<GuideTextures>,
}

struct GuideTextures {
    size: UVec2,
    normal_roughness: wgpu::TextureView,
    diffuse_albedo: wgpu::TextureView,
    specular_albedo: wgpu::TextureView,
}

impl GuidePass {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dlss rr guides"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/dlss_guides.wgsl").into()),
        });
        let storage = |binding, format| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dlss rr guides layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<GuideUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage(2, NORMAL_ROUGHNESS_FORMAT),
                storage(3, ALBEDO_FORMAT),
                storage(4, ALBEDO_FORMAT),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dlss rr guides pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dlss rr guides"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("build_guides"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dlss rr guides uniforms"),
            size: std::mem::size_of::<GuideUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let empty_deferred = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("dlss rr unused deferred binding"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&default());
        Self {
            pipeline,
            layout,
            uniforms,
            empty_deferred,
            textures: None,
        }
    }

    /// Writes the guides for the rendered subrect of `depth`.
    ///
    /// `depth` may be larger than `render_size` -- the staged depth is copied
    /// at full size -- and only its top-left `render_size` is read, which is
    /// the same subrect NGX is told to read of every other input.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        surfaces: GuideSurfaces<'_>,
        render_size: UVec2,
        camera: &GuideCamera,
    ) -> GuideViews<'_> {
        if self
            .textures
            .as_ref()
            .is_none_or(|textures| textures.size != render_size)
        {
            self.textures = Some(GuideTextures::new(device, render_size));
        }
        let textures = self
            .textures
            .as_ref()
            .expect("the guide textures were just created if they were missing");

        let uniforms = GuideUniforms {
            world_from_clip: camera.world_from_clip.to_cols_array(),
            camera_position: camera.position.extend(1.0).to_array(),
            render_size: render_size.to_array(),
            has_deferred: u32::from(surfaces.deferred.is_some()),
            padding: 0,
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dlss rr guides bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(surfaces.depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&textures.normal_roughness),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&textures.diffuse_albedo),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&textures.specular_albedo),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        surfaces.deferred.unwrap_or(&self.empty_deferred),
                    ),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("dlss rr guides"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(
            render_size.x.div_ceil(WORKGROUP_SIDE),
            render_size.y.div_ceil(WORKGROUP_SIDE),
            1,
        );
        drop(pass);

        GuideViews {
            normal_roughness: &textures.normal_roughness,
            diffuse_albedo: &textures.diffuse_albedo,
            specular_albedo: &textures.specular_albedo,
        }
    }
}

impl GuideTextures {
    fn new(device: &wgpu::Device, size: UVec2) -> Self {
        let create = |label, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size.x,
                        height: size.y,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    // Written here as storage, read by NGX as a resource.
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | if cfg!(test) {
                            wgpu::TextureUsages::COPY_SRC
                        } else {
                            wgpu::TextureUsages::empty()
                        },
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        Self {
            size,
            normal_roughness: create("dlss rr normal roughness", NORMAL_ROUGHNESS_FORMAT),
            diffuse_albedo: create("dlss rr diffuse albedo", ALBEDO_FORMAT),
            specular_albedo: create("dlss rr specular albedo", ALBEDO_FORMAT),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{util::DeviceExt, TextureUsages as Usage};

    #[test]
    #[ignore = "requires a Vulkan adapter and a DLSS build"]
    fn scenery_guides_separate_forward_pictures_from_deferred_materials_on_gpu() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter =
            futures_lite::future::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            futures_lite::future::block_on(adapter.request_device(&Default::default())).unwrap();
        let size = wgpu::Extent3d {
            width: 2,
            height: 1,
            depth_or_array_layers: 1,
        };
        let texture = |format, usage| wgpu::TextureDescriptor {
            label: None,
            size,
            format,
            usage,
            sample_count: 1,
            mip_level_count: 1,
            view_formats: &[],
            dimension: wgpu::TextureDimension::D2,
        };
        let depth = device
            .create_texture(&texture(
                wgpu::TextureFormat::Depth32Float,
                Usage::RENDER_ATTACHMENT | Usage::TEXTURE_BINDING,
            ))
            .create_view(&Default::default());
        // A forward pixel with Bevy's black clear (alpha one), followed
        // by a dielectric with packed sRGB color and 0.87 roughness.
        let pixels = [[0u32, 0, 0, 1], [0xde40_80ff, 0, 0x00ff_0080, 0x0080_0800]];
        let deferred = device
            .create_texture_with_data(
                &queue,
                &texture(wgpu::TextureFormat::Rgba32Uint, Usage::TEXTURE_BINDING),
                wgpu::util::TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(&pixels),
            )
            .create_view(&Default::default());
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        let mut pass = GuidePass::new(&device);
        for source in [None, Some(&deferred)] {
            let mut encoder = device.create_command_encoder(&Default::default());
            drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.5),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            }));
            let guides = pass.encode(
                &device,
                &queue,
                &mut encoder,
                GuideSurfaces {
                    depth: &depth,
                    deferred: source,
                },
                UVec2::new(2, 1),
                &GuideCamera {
                    world_from_clip: Mat4::IDENTITY,
                    position: Vec3::Z,
                },
            );
            encoder.copy_texture_to_buffer(
                guides.diffuse_albedo.texture().as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: Default::default(),
                },
                size,
            );
            queue.submit([encoder.finish()]);
            let slice = readback.slice(..);
            slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            {
                let bytes = slice.get_mapped_range();
                assert_eq!(&bytes[..4], &[255; 4]);
                if source.is_some() {
                    assert_eq!(&bytes[4..], &[255, 56, 12, 255]);
                } else {
                    assert_eq!(&bytes[4..], &[255; 4]);
                }
            }
            readback.unmap();
        }
    }
}
