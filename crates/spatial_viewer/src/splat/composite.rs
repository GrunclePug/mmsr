//! Drawing the resolved splat image into the 3D scene.
//!
//! The compute passes write colour and depth into their own storage textures.
//! Getting those onto the screen with correct occlusion against the rest of the
//! scene — the point cloud, the axis gizmo, selection highlights — is done by
//! drawing a fullscreen triangle that writes `frag_depth` from the splat depth,
//! so the ordinary depth test resolves the interaction. That keeps every other
//! renderer in the app working unchanged, which writing the render target
//! directly from a compute pass would not.

use bevy::camera::{Camera3d, CameraMainTextureUsages, MainPassResolutionOverride};
use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::core_pipeline::prepass::{
    MotionVectorPrepass, ViewPrepassTextures, MOTION_VECTOR_PREPASS_FORMAT,
};
use bevy::prelude::*;
use bevy::render::view::ExtractedView;
use bevy::render::{
    extract_component::ExtractComponent,
    render_graph::{
        NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
    },
    render_resource::*,
    renderer::{RenderContext, RenderDevice},
    view::{ViewDepthTexture, ViewTarget},
};

use super::SplatTextures;

/// Marks the one camera the splat image belongs to.
///
/// A `ViewNode` on `Core3d` runs for EVERY 3D view, and this app has three:
/// the scene camera, the axis gizmo's camera, and the translate gizmo's
/// overlay camera. Without a marker in the view query, the fullscreen splat
/// triangle was drawn into all of them, so the whole scene appeared a second
/// time inside the little axis-gizmo widget.
///
/// The billboard renderer never had this problem because it draws real meshes,
/// which `RenderLayers` already excludes from the gizmo views. A fullscreen
/// pass has no layer of its own, so the restriction has to be stated here.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub struct SplatCompositeCamera;

/// Marks the camera whose WHOLE view is upscaled, not just its splat layer.
///
/// Extracted to the render world because that is where
/// `MainPassResolutionOverride` has to be inserted -- the component is
/// render-world only, and putting it on the main-world camera fails silently
/// by rendering full-size.
///
/// Separate from [`SplatCompositeCamera`] because the two answer different
/// questions: that one says "the splat image belongs to this view", this one
/// says "this view renders small and is upscaled as a unit". Without DLSS the
/// first is true and the second is not.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub struct ViewUpscalingCamera;

/// The format an HDR `ViewTarget` uses, and therefore the format anything
/// standing in for one must match.
///
/// Named here so the fallback blit's input
/// cannot drift from the target it is copied out of.
#[cfg(any(feature = "dlss", test))]
pub const VIEW_UPSCALING_FORMAT: TextureFormat = ViewTarget::TEXTURE_FORMAT_HDR;

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
pub struct SplatCompositeLabel;

#[derive(Resource)]
pub struct SplatCompositePipeline {
    pub layout: BindGroupLayout,
    /// The same entries `layout` was built from, so the pipeline descriptor
    /// describes exactly the layout the bind group is created against.
    entries: [BindGroupLayoutEntry; 4],
    pub shader: Handle<Shader>,
    /// One pipeline per (colour-target format, writes motion) pair.
    ///
    /// The format a view renders into depends on whether HDR is enabled and on
    /// the surface itself, so it cannot be known when this resource is built.
    /// Hardcoding one made `set_pipeline` fail against any view that disagreed.
    ///
    /// The motion flag is part of the key because a pipeline's render targets
    /// are fixed at creation: the view-upscaling path writes a second target
    /// and the layer-only path writes one, and a pipeline built for either
    /// cannot serve the other.
    pipelines: std::collections::HashMap<(TextureFormat, bool), CachedRenderPipelineId>,
}

impl SplatCompositePipeline {
    /// Returns the pipeline for `format`, queueing it on first use.
    pub fn pipeline_for(
        &mut self,
        cache: &PipelineCache,
        format: TextureFormat,
        writes_motion: bool,
    ) -> CachedRenderPipelineId {
        if let Some(id) = self.pipelines.get(&(format, writes_motion)) {
            return *id;
        }
        let id = cache.queue_render_pipeline(self.descriptor(format, writes_motion));
        self.pipelines.insert((format, writes_motion), id);
        id
    }

    fn descriptor(&self, format: TextureFormat, writes_motion: bool) -> RenderPipelineDescriptor {
        let mut shader_defs = Vec::new();
        let mut targets = vec![Some(ColorTargetState {
            format,
            // Premultiplied alpha: the resolve pass already scaled colour by
            // coverage, so a partly covered pixel blends with the scene
            // instead of punching a hole in it.
            blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: ColorWrites::ALL,
        })];
        if writes_motion {
            shader_defs.push("WRITE_MOTION_VECTORS".into());
            targets.push(Some(ColorTargetState {
                format: MOTION_VECTOR_PREPASS_FORMAT,
                // REPLACE, not blend. A motion vector is the property of
                // whichever surface owns the pixel; averaging a splat's motion
                // with the mesh motion already there would produce a vector
                // describing neither, and the depth test is what decides
                // ownership. The fragment discards where no splat covers, so
                // the prepass value survives untouched there.
                blend: None,
                write_mask: ColorWrites::ALL,
            }));
        }
        RenderPipelineDescriptor {
            label: Some("splat composite".into()),
            layout: vec![BindGroupLayoutDescriptor::new(
                "splat composite layout",
                &self.entries,
            )],
            push_constant_ranges: Vec::new(),
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: shader_defs.clone(),
                entry_point: Some("vertex".into()),
                buffers: Vec::new(),
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs,
                entry_point: Some("fragment".into()),
                targets,
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                // Reverse-Z: Bevy's 3D pipeline puts the near plane at 1.0,
                // so a *greater* depth is nearer.
                depth_compare: CompareFunction::GreaterEqual,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            zero_initialize_workgroup_memory: false,
        }
    }
}

impl FromWorld for SplatCompositePipeline {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        // Named once, used twice: to create the layout that `create_bind_group`
        // binds against, and to describe it inside the pipeline descriptor,
        // which Bevy 0.18 wants as a descriptor rather than a created layout.
        let entries = [
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // The resolve pass's motion. Always in the layout, even on the
            // layer-only path where the shader does not read it: a bind group
            // must match its layout entry for entry, so making this
            // conditional would mean two layouts and two bind groups to keep
            // in step for no saving -- the texture exists either way.
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ];
        let layout = device.create_bind_group_layout(Some("splat composite layout"), &entries);
        let shader = world.resource::<super::SplatCompositeShader>().0.clone();

        Self {
            layout,
            entries,
            shader,
            pipelines: std::collections::HashMap::new(),
        }
    }
}

/// Draws the splat image over the scene, depth-tested.
#[derive(Default)]
pub struct SplatCompositeNode;

impl ViewNode for SplatCompositeNode {
    // The marker is part of the query, so a view without it is skipped rather
    // than composited into.
    type ViewQuery = (
        &'static ViewTarget,
        &'static ViewDepthTexture,
        &'static SplatCompositeCamera,
        // Present only on the view-upscaling path, and the two travel
        // together: the override is what makes the main pass render small, and
        // the prepass textures are where the splat motion has to be merged so
        // DLSS sees one motion field for the whole view.
        Option<&'static MainPassResolutionOverride>,
        Option<&'static ViewPrepassTextures>,
    );

    fn run(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        (view_target, view_depth, _, resolution_override, prepass_textures): bevy::ecs::query::QueryItem<
            Self::ViewQuery,
        >,
        world: &World,
    ) -> Result<(), NodeRunError> {
        if !world
            .get_resource::<super::SplatActive>()
            .is_some_and(|active| active.0)
        {
            return Ok(());
        }
        let Some(textures) = world.get_resource::<SplatTextures>() else {
            return Ok(());
        };
        let Some(bind_group) = world.get_resource::<SplatCompositeBindGroup>() else {
            return Ok(());
        };
        let cache = world.resource::<PipelineCache>();
        // The id is resolved in `prepare`, where the resource is mutable; here
        // the world is shared, so the node only looks the pipeline up.
        let Some(ids) = world.get_resource::<SplatCompositePipelineId>() else {
            return Ok(());
        };
        let Some(pipeline) = cache.get_render_pipeline(ids.0) else {
            return Ok(());
        };
        let _ = textures;

        // The motion attachment exists only when the whole view is upscaled.
        // Loading rather than clearing is the entire point of the merge: the
        // prepass already wrote the MESHES' motion here, and the splat
        // fragment overwrites only the pixels a splat actually owns, so a
        // cube-only pixel keeps the vector the prepass gave it.
        let motion_attachment = resolution_override.and(
            prepass_textures
                .and_then(|prepass| prepass.motion_vectors.as_ref())
                .map(|motion| RenderPassColorAttachment {
                    view: &motion.texture.default_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                }),
        );
        let mut color_attachments = vec![Some(view_target.get_color_attachment())];
        if let Some(motion) = motion_attachment {
            color_attachments.push(Some(motion));
        }

        let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("splat composite"),
            color_attachments: &color_attachments,
            depth_stencil_attachment: Some(view_depth.get_attachment(StoreOp::Store)),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        // The main pass rendered into a SUBRECT of a full-size target, so this
        // must cover the same subrect. Left at the default, the fullscreen
        // triangle would paint the whole target and the splats would appear at
        // a different scale from the meshes they are supposed to sit among.
        if let Some(resolution) = resolution_override {
            pass.set_viewport(
                0.0,
                0.0,
                resolution.0.x as f32,
                resolution.0.y as f32,
                0.0,
                1.0,
            );
        }
        pass.set_render_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group.0, &[]);
        // Three vertices, no buffer: the fullscreen triangle is built from the
        // vertex index in the shader.
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

/// The composite bind group, rebuilt when the splat textures change.
#[derive(Resource)]
pub struct SplatCompositeBindGroup(pub BindGroup);

/// The pipeline id matching this frame's view format, resolved in `prepare`.
#[derive(Resource)]
pub struct SplatCompositePipelineId(pub CachedRenderPipelineId);

/// Jitters the MESH projection by the same sub-pixel offset as the splats.
///
/// This is what stops the cubes appearing twice. DLSS is told one
/// `jitter_offset` for the frame and reconstructs every pixel on the
/// assumption that the whole frame was rendered with it. The splat passes
/// shear their own projection (`jittered_clip_from_view`), but the meshes go
/// through Bevy's view uniform, which only applies a jitter if a
/// `TemporalJitter` is present -- and nothing added one. So the cubes were
/// rendered unjittered while DLSS was told they had moved, and it resolved
/// them at two sub-pixel positions at once: a sharp copy and a faint,
/// offset ghost.
///
/// The sign is the conversion between the two conventions, which are the same
/// shear in opposite directions. Bevy computes
/// `jitter = offset * (2, -2) / size` and ADDS it to `z_axis`, while
/// `jittered_clip_from_view` subtracts on x and adds on y for a jitter in the
/// same pixel units -- so `TemporalJitter(-jitter)` produces exactly the
/// matrix the splats use. Bevy's own DLSS node then negates again when
/// reporting to NGX (`jitter_offset: -temporal_jitter.offset`), which lands
/// back on our jitter, so the offset DLSS is told still matches the one the
/// frame was rendered with.
/// Shared inputs deciding whether whole-view DLSS is ready to drive this
/// frame's viewport override and temporal jitter.
#[derive(bevy::ecs::system::SystemParam)]
pub struct ViewUpscalingFrameContext<'w> {
    config: Option<Res<'w, super::dlss::DlssConfig>>,
    state: Option<Res<'w, super::dlss::DlssState>>,
    splat_active: Option<Res<'w, super::SplatActive>>,
    splat_textures: Option<Res<'w, SplatTextures>>,
    gpu_images: Res<'w, bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>>,
}

impl ViewUpscalingFrameContext<'_> {
    fn ready_resolutions(&self) -> Option<super::dlss::DlssResolutions> {
        let gpu_ready = self.splat_textures.as_deref().is_some_and(|textures| {
            super::dlss::splat_textures_ready_on_gpu(textures, &self.gpu_images, false)
        });
        super::dlss::view_upscale_ready_for_frame(
            self.config.as_deref(),
            self.state.as_deref(),
            self.splat_active.as_deref(),
            self.splat_textures.as_deref(),
            gpu_ready,
        )
    }
}

pub fn prepare_view_jitter(
    mut commands: Commands,
    context: ViewUpscalingFrameContext,
    views: Query<(Entity, &ExtractedView), With<ViewUpscalingCamera>>,
    jittered_views: Query<Entity, With<bevy::render::camera::TemporalJitter>>,
) {
    let active_resolutions = context.ready_resolutions();
    let (Some(config), Some(resolutions)) = (context.config.as_deref(), active_resolutions) else {
        for entity in &jittered_views {
            commands
                .entity(entity)
                .remove::<bevy::render::camera::TemporalJitter>();
        }
        return;
    };
    let effective_state = super::dlss::DlssState::active_only(resolutions);
    // Derived from the same inputs as the splat uniform's, rather than passed
    // between them, so the two cannot drift apart by a frame.
    let jitter = super::frame_jitter_for(config.jitter, &effective_state, config.frame);
    for (entity, view) in &views {
        if resolutions.upscaled == view.viewport.zw() {
            commands
                .entity(entity)
                .insert(bevy::render::camera::TemporalJitter { offset: -jitter });
        } else {
            commands
                .entity(entity)
                .remove::<bevy::render::camera::TemporalJitter>();
        }
    }
}

/// Tells the main 3D pass to render at DLSS's render resolution.
///
/// `MainPassResolutionOverride` sets the viewport's physical SIZE, leaving the
/// origin at (0, 0), so the meshes land in a subrect of a full-size
/// `ViewTarget` -- exactly the subrect DLSS is told to read via
/// `partial_texture_size`. No second render target and no resize plumbing.
///
/// Honoured by the prepass and by the opaque, transmissive and transparent
/// passes, which is why the mesh depth and motion the upscale needs come out
/// at the same resolution as the colour.
///
/// Removed rather than left stale when DLSS turns off, or the main pass would
/// keep rendering into a corner of a target nothing upscales.
/// Grants the view target and depth texture the usages DLSS needs.
///
/// Three flags Bevy would not otherwise set, all hard requirements rather than
/// optimisations:
///
/// * `STORAGE_BINDING` on the view target, because DLSS writes its output as a
///   storage image. This is also why the whole-view path needs HDR:
///   `Rgba8UnormSrgb` cannot be storage-bound, `Rgba16Float` can.
/// * `COPY_DST` on the view target, because NGX CLEARS the output image with
///   `vkCmdClearColorImage` before writing it, and Vulkan requires
///   `TRANSFER_DST` on any image passed to that call. Without it the clear is
///   rejected, NGX produces nothing, and `render()` still returns `Ok` -- the
///   whole 3D view came out black while the meshes appeared to "survive" only
///   because they were redrawn every frame. `dlss_wgpu`'s `validate()` is a
///   `// TODO` stub, so nothing catches this but the Vulkan validation layer
///   (`VUID-vkCmdClearColorImage-image-00002`).
/// * `TEXTURE_BINDING` on the depth texture, because DLSS samples it. The
///   depth read is `ViewDepthTexture` rather than the prepass copy, since the
///   prepass copies depth BEFORE the main pass and so before the splat
///   composite writes its `frag_depth`.
///
/// The layer-only path never hit the clear problem because it writes into a
/// texture this crate creates, and `make_texture` already asks for `COPY_DST`.
pub fn prepare_view_upscaling_textures(
    mut views: Query<(&mut Camera3d, &mut CameraMainTextureUsages), With<ViewUpscalingCamera>>,
) {
    for (mut camera_3d, mut texture_usages) in &mut views {
        texture_usages.0 |= VIEW_TARGET_UPSCALING_USAGES;
        let mut depth_usages = TextureUsages::from(camera_3d.depth_texture_usages);
        depth_usages |= DEPTH_UPSCALING_USAGES;
        camera_3d.depth_texture_usages = depth_usages.into();
    }
}

/// What the view target must allow for DLSS to upscale it.
///
/// A named constant because every one of these is a silent failure when
/// missing -- none of them makes `render()` return an error -- and because the
/// regression test asserts against this rather than against a copy of the list.
pub const VIEW_TARGET_UPSCALING_USAGES: TextureUsages = TextureUsages::STORAGE_BINDING
    .union(TextureUsages::COPY_DST)
    .union(TextureUsages::COPY_SRC);

/// DLSS samples the depth texture after the main pass.
pub const DEPTH_UPSCALING_USAGES: TextureUsages = TextureUsages::TEXTURE_BINDING;

/// Stale `MainPassResolutionOverride` entries left behind when a camera stops
/// using whole-view upscaling.
type StaleResolutionOverrideViews<'w, 's> = Query<
    'w,
    's,
    Entity,
    (
        With<MainPassResolutionOverride>,
        Without<ViewUpscalingCamera>,
    ),
>;

pub fn prepare_view_resolution_override(
    mut commands: Commands,
    context: ViewUpscalingFrameContext,
    views: Query<(Entity, &ExtractedView), With<ViewUpscalingCamera>>,
    stale_overrides: StaleResolutionOverrideViews,
) {
    for entity in &stale_overrides {
        commands
            .entity(entity)
            .remove::<MainPassResolutionOverride>();
    }
    let active_resolutions = context.ready_resolutions();
    for (entity, view) in &views {
        let viewport_size = view.viewport.zw();
        match active_resolutions {
            // Only apply the override when DLSS was built for this exact view
            // output size (and when splat targets match it and are uploaded to
            // the GPU, if splats are active) so viewport, view uniforms,
            // splats, and upscale agree on the same frame.
            Some(resolutions)
                if resolutions.upscaled == viewport_size
                    && resolutions.render.cmple(viewport_size).all() =>
            {
                commands
                    .entity(entity)
                    .insert(MainPassResolutionOverride(resolutions.render));
            }
            _ => {
                commands
                    .entity(entity)
                    .remove::<MainPassResolutionOverride>();
            }
        }
    }
}

/// Draws the merged motion field as colour, for inspection.
///
/// Motion vectors cannot be judged from a still of the SCENE -- the frame looks
/// correct whether they are right, wrong, or zero, and the effect only appears
/// as lag under camera movement. This node makes the vectors themselves
/// visible: run with `SPLAT_SHOW_MOTION=1` and a `--benchmark` sweep, and the
/// screenshot shows the field the upscaler is reading.
///
/// Red is +x motion, green is +y, and mid-grey is zero, scaled by
/// `SPLAT_MOTION_GAIN` (default 20) because a single frame's motion is a
/// fraction of a UV unit. A stationary camera should be uniformly grey; a
/// moving one should show a smooth gradient over BOTH the splats and the cubes.
/// Cubes reading grey while splats show motion is the cube-lag bug, visible in
/// a still for the first time.
#[cfg(feature = "dlss")]
#[derive(Default)]
pub struct MotionDebugNode;

#[cfg(feature = "dlss")]
impl ViewNode for MotionDebugNode {
    type ViewQuery = (
        &'static ViewTarget,
        &'static MainPassResolutionOverride,
        &'static ViewPrepassTextures,
    );

    fn run(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        (view_target, resolution_override, prepass_textures): bevy::ecs::query::QueryItem<
            Self::ViewQuery,
        >,
        world: &World,
    ) -> Result<(), NodeRunError> {
        if std::env::var("SPLAT_SHOW_MOTION").is_err() {
            return Ok(());
        }
        let Some(motion) = prepass_textures.motion_vectors.as_ref() else {
            return Ok(());
        };
        let Some(pipeline) = world.get_resource::<MotionDebugPipeline>() else {
            return Ok(());
        };
        let cache = world.resource::<PipelineCache>();
        let Some(render_pipeline) = cache.get_render_pipeline(pipeline.id) else {
            return Ok(());
        };
        let gain: f32 = std::env::var("SPLAT_MOTION_GAIN")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(20.0);
        let device = render_context.render_device().clone();
        let uniform = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("motion debug uniform"),
            contents: bytemuck::cast_slice(&[gain, 0.0, 0.0, 0.0]),
            usage: BufferUsages::UNIFORM,
        });
        let bind_group = device.create_bind_group(
            "motion debug bind group",
            &pipeline.layout,
            &BindGroupEntries::sequential((
                &motion.texture.default_view,
                uniform.as_entire_binding(),
            )),
        );
        let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("motion debug"),
            color_attachments: &[Some(view_target.get_color_attachment())],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_viewport(
            0.0,
            0.0,
            resolution_override.0.x as f32,
            resolution_override.0.y as f32,
            0.0,
            1.0,
        );
        pass.set_render_pipeline(render_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

#[cfg(feature = "dlss")]
#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
pub struct MotionDebugLabel;

#[cfg(feature = "dlss")]
#[derive(Resource)]
pub struct MotionDebugPipeline {
    layout: BindGroupLayout,
    id: CachedRenderPipelineId,
}

#[cfg(feature = "dlss")]
impl FromWorld for MotionDebugPipeline {
    fn from_world(world: &mut World) -> Self {
        let entries = [
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let layout = world
            .resource::<RenderDevice>()
            .create_bind_group_layout(Some("motion debug layout"), &entries);
        let shader = world.resource::<super::SplatMotionDebugShader>().0.clone();
        let id =
            world
                .resource::<PipelineCache>()
                .queue_render_pipeline(RenderPipelineDescriptor {
                    label: Some("motion debug".into()),
                    layout: vec![BindGroupLayoutDescriptor::new(
                        "motion debug layout",
                        &entries,
                    )],
                    push_constant_ranges: Vec::new(),
                    vertex: VertexState {
                        shader: shader.clone(),
                        shader_defs: Vec::new(),
                        entry_point: Some("vertex".into()),
                        buffers: Vec::new(),
                    },
                    fragment: Some(FragmentState {
                        shader,
                        shader_defs: Vec::new(),
                        entry_point: Some("fragment".into()),
                        targets: vec![Some(ColorTargetState {
                            format: VIEW_UPSCALING_FORMAT,
                            blend: None,
                            write_mask: ColorWrites::ALL,
                        })],
                    }),
                    primitive: PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: MultisampleState::default(),
                    zero_initialize_workgroup_memory: false,
                });
        Self { layout, id }
    }
}

/// The composited view, when it carries a motion-vector prepass.
///
/// Named because the pair of filters is what distinguishes the view-upscaling
/// camera from the layer-only one, and inlining it makes the signature
/// unreadable.
type CompositedPrepassViews<'w, 's> = Query<
    'w,
    's,
    (
        &'static ViewTarget,
        Option<&'static MainPassResolutionOverride>,
    ),
    (With<SplatCompositeCamera>, With<MotionVectorPrepass>),
>;

/// Queues the composite pipeline for whatever format the views actually use.
pub fn prepare_composite_pipeline(
    mut commands: Commands,
    mut pipeline: ResMut<SplatCompositePipeline>,
    cache: Res<PipelineCache>,
    // Filtered to the composited view: the gizmo views can render to a
    // different format, and queueing against one of those would build a
    // pipeline the scene view then fails to use.
    views: CompositedPrepassViews,
    // The same query without the prepass requirement, for the layer-only path
    // where the camera carries no prepass at all.
    fallback: Query<&ViewTarget, With<SplatCompositeCamera>>,
) {
    // Motion is written exactly when the main pass was shrunk, because that is
    // the case where DLSS consumes the whole view and needs one motion field
    // covering meshes and splats alike.
    let (format, writes_motion) = match views.iter().next() {
        Some((view, resolution_override)) => {
            (view.main_texture_format(), resolution_override.is_some())
        }
        None => match fallback.iter().next() {
            Some(view) => (view.main_texture_format(), false),
            None => return,
        },
    };
    let id = pipeline.pipeline_for(&cache, format, writes_motion);
    commands.insert_resource(SplatCompositePipelineId(id));
}

pub fn add_composite_node(render_app: &mut SubApp) {
    render_app
        .add_render_graph_node::<ViewNodeRunner<SplatCompositeNode>>(Core3d, SplatCompositeLabel)
        // After the main opaque pass so the scene's depth buffer is populated
        // and the splats can be occluded by it, and before tonemapping so the
        // splat colour goes through the same grade as everything else.
        .add_render_graph_edges(
            Core3d,
            (
                Node3d::MainTransparentPass,
                SplatCompositeLabel,
                Node3d::EndMainPass,
            ),
        );
}
