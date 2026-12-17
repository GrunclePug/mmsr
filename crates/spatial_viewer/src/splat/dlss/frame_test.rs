//! Check the Vulkan handoff and the current frame's pixels on each output.

use super::*;
use crate::splat::dlss_guides::{GuideCamera, GuidePass, GuideSurfaces};
use bevy::log::{tracing_subscriber::fmt, LogPlugin};
use bevy::render::renderer::RenderContext;
use std::sync::Mutex;
use wgpu::{TextureFormat, TextureUsages as Usage};

static VALIDATION_LOG: Mutex<Vec<u8>> = Mutex::new(Vec::new());

#[test]
#[ignore = "requires a debug build, DLSS_SDK, NVIDIA RTX, and Khronos Vulkan validation"]
fn dlss_reads_the_current_frame() {
    assert!(std::env::var_os("DLSS_SDK").is_some());
    assert!(wgpu::InstanceFlags::default().contains(wgpu::InstanceFlags::VALIDATION));
    App::new().add_plugins(LogPlugin {
        filter: "wgpu_hal::vulkan::instance=info".into(),
        custom_layer: |_| {
            use fmt::MakeWriter;
            Some(Box::new(
                fmt::layer()
                    .with_ansi(false)
                    .with_writer(|| VALIDATION_LOG.make_writer()),
            ))
        },
        ..default()
    });
    bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::new);
    let (RenderCreation::Manual(resources), capability) = try_create_dlss_device().unwrap() else {
        unreachable!()
    };
    // wgpu enables synchronization validation when this layer exposes the
    // validation-features extension. Fail if the requested check cannot run.
    let instance = unsafe { resources.4.as_hal::<wgpu::hal::api::Vulkan>() }.unwrap();
    let extensions = unsafe {
        instance
            .shared_instance()
            .entry()
            .enumerate_instance_extension_properties(Some(c"VK_LAYER_KHRONOS_validation"))
    }
    .expect("Khronos validation layer must be installed");
    assert!(extensions.iter().any(|extension| {
        extension
            .extension_name_as_c_str()
            .is_ok_and(|name| name == c"VK_EXT_validation_features")
    }));
    let (device, queue, adapter) = (&resources.0, &resources.1, &resources.3);
    let gpu = device.wgpu_device();
    let output_size = UVec2::new(960, 540);
    let texture = |size: UVec2, format, usage| {
        gpu.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: usage | Usage::TEXTURE_BINDING | Usage::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&default())
    };
    let hdr = TextureFormat::Rgba16Float;
    let readback = gpu.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 8,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    let mut guides = GuidePass::new(gpu);
    for feature in [DlssFeature::SuperResolution, DlssFeature::RayReconstruction] {
        if feature == DlssFeature::RayReconstruction && !capability.ray_reconstruction {
            continue;
        }
        let config = FeatureConfig {
            output_size,
            quality: DlssQuality::Quality,
            feature,
            view_upscaling: true,
            flags: feature_flags(true, feature),
        };
        let mut dlss = DlssContext::new(device, queue, config).unwrap();
        for output_size in [output_size, UVec2::new(1280, 720)] {
            assert!(dlss.ensure(
                device,
                queue,
                FeatureConfig {
                    output_size,
                    ..config
                }
            ));
            let output = texture(
                output_size,
                hdr,
                Usage::STORAGE_BINDING | Usage::COPY_SRC | Usage::COPY_DST,
            );
            let render_size = dlss.resolutions().render;
            let color = texture(render_size, hdr, Usage::STORAGE_BINDING);
            let motion = texture(render_size, TextureFormat::Rg16Float, Usage::empty());
            let depth = texture(render_size, TextureFormat::Depth32Float, Usage::empty());
            for (clear, channel) in [(wgpu::Color::RED, 0), (wgpu::Color::BLUE, 2)] {
                let mut context = RenderContext::new(device.clone(), None);
                let encoder = context.command_encoder();
                let attachment = |view, value| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(value),
                            store: wgpu::StoreOp::Store,
                        },
                    })
                };
                drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[
                        attachment(&color, clear),
                        attachment(&motion, wgpu::Color::TRANSPARENT),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.5),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..default()
                }));
                let guide_views = (feature == DlssFeature::RayReconstruction).then(|| {
                    guides.encode(
                        gpu,
                        queue,
                        encoder,
                        GuideSurfaces {
                            depth: &depth,
                            deferred: None,
                        },
                        render_size,
                        &GuideCamera {
                            world_from_clip: Mat4::IDENTITY,
                            position: Vec3::Z,
                        },
                    )
                });
                // Treat each color change as a camera cut. No history is valid.
                dlss.reset.store(true, std::sync::atomic::Ordering::Relaxed);
                dlss.encode(
                    &mut context,
                    adapter,
                    DlssInputs {
                        color: &color,
                        depth: &depth,
                        motion: &motion,
                        output: &output,
                        jitter: Vec2::new(-0.25, 0.125),
                        render_size,
                        motion_vector_scale: Some(-render_size.as_vec2()),
                        guides: guide_views,
                    },
                )
                .unwrap();
                let mut source = output.texture().as_image_copy();
                source.origin.x = output_size.x / 2;
                source.origin.y = output_size.y / 2;
                context.command_encoder().copy_texture_to_buffer(
                    source,
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: default(),
                    },
                    wgpu::Extent3d::default(),
                );
                queue.submit(context.finish().0);
                let slice = readback.slice(..);
                slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
                gpu.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let pixel: [u16; 4] = bytemuck::pod_read_unaligned(&slice.get_mapped_range());
                readback.unmap();
                // Positive half-float bits preserve order. Expect at least 0.5 in
                // the active channel and magnitude below 0.5 in the other.
                assert!(
                    (0x3800..0x7c00).contains(&pixel[channel])
                        && (pixel[2 - channel] & 0x7fff) < 0x3800,
                    "{feature:?} expected {clear:?}, got {pixel:x?}"
                );
                println!("{feature:?} {render_size} -> {output_size}: {clear:?} pixel {pixel:x?}");
            }
        }
    }

    let log = VALIDATION_LOG.lock().unwrap();
    let log = String::from_utf8_lossy(&log);
    assert!(
        log.contains("Enabling debug utils"),
        "Vulkan validation messages must be captured"
    );
    let hazards: Vec<_> = log
        .lines()
        .filter(|line| line.contains("[SYNC-HAZARD-"))
        .collect();
    assert!(
        hazards.is_empty(),
        "{} Vulkan synchronization hazards:\n{}",
        hazards.len(),
        hazards.join("\n")
    );
}
