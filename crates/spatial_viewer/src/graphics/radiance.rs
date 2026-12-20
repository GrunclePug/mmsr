//! Spatial denoising for native Solari. Only deferred surfaces participate.
//! Ray Reconstruction uses the noisy input directly and skips both passes.

use crate::splat::dlss::{DlssFeature, DlssState};
use bevy::{
    asset::embedded_asset,
    core_pipeline::{
        core_3d::graph::{Core3d, Node3d},
        prepass::{node::EarlyPrepassNode, ViewPrepassTextures},
        FullscreenShader,
    },
    ecs::query::QueryItem,
    prelude::*,
    render::{
        render_graph::{
            NodeRunError, RenderGraph, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode,
            ViewNodeRunner,
        },
        render_resource::{
            binding_types::{texture_2d, texture_depth_2d},
            *,
        },
        renderer::RenderContext,
        view::ViewTarget,
        RenderApp, RenderStartup,
    },
    solari::prelude::SolariLighting,
};

pub(super) struct FilterPlugin;

#[derive(Debug, Clone, Hash, PartialEq, Eq, RenderLabel)]
struct Filter;

#[derive(Debug, Clone, Hash, PartialEq, Eq, RenderLabel)]
struct ForwardDepth;

/// Bevy 0.18 queues both sets of opaque bins in a mixed view, but its
/// normal early pass skips a camera with DeferredPrepass. Submit the
/// forward bins first so water and pictures occlude the G-buffer and
/// leave their own motion vectors. The deferred pass copies depth once
/// both sets of bins have drawn.
#[derive(Default)]
struct ForwardDepthNode;

impl ViewNode for ForwardDepthNode {
    type ViewQuery = (
        <EarlyPrepassNode as ViewNode>::ViewQuery,
        &'static SolariLighting,
    );

    fn run<'w>(
        &self,
        graph: &mut RenderGraphContext,
        context: &mut RenderContext<'w>,
        ((view, options, (occlusion, direct, _)), _): QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        EarlyPrepassNode.run(
            graph,
            context,
            (view, options, (occlusion, direct, false)),
            world,
        )
    }
}

impl Plugin for FilterPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "radiance.wgsl");
    }

    fn finish(&self, app: &mut App) {
        let render = app.sub_app_mut(RenderApp);
        render
            .add_systems(RenderStartup, init)
            .add_render_graph_node::<ViewNodeRunner<ForwardDepthNode>>(Core3d, ForwardDepth)
            .add_render_graph_edges(
                Core3d,
                (
                    Node3d::EarlyPrepass,
                    ForwardDepth,
                    Node3d::EarlyDeferredPrepass,
                ),
            )
            .add_render_graph_node::<ViewNodeRunner<FilterNode>>(Core3d, Filter);
        order_filter(
            render
                .world_mut()
                .resource_mut::<RenderGraph>()
                .sub_graph_mut(Core3d),
        );
    }
}

fn order_filter(graph: &mut RenderGraph) {
    // Bevy 0.18 keeps Solari's label private. Its lighting branch runs
    // directly between EndPrepasses and EndMainPass, parallel to the
    // forward passes. Join it before drawing forward content, even if
    // the graph executor chooses a different order for sibling nodes.
    let lighting: Vec<_> = graph
        .iter_node_inputs(Node3d::EndMainPass)
        .unwrap()
        .filter(|(_, node)| {
            node.edges
                .input_edges()
                .iter()
                .any(|edge| edge.get_output_node() == Node3d::EndPrepasses.intern())
        })
        .map(|(_, node)| node.label)
        .collect();
    for pass in lighting {
        graph.add_node_edge(pass, Node3d::StartMainPass);
    }
    // A flame can lie over a deferred pixel. Denoise the terrain before
    // blending anything over it, while the G-buffer still describes it.
    graph.add_node_edges((Node3d::MainOpaquePass, Filter, Node3d::MainTransmissivePass));
}

#[test]
fn lighting_is_filtered_before_transparent_fire() {
    use bevy::render::render_graph::EmptyNode;
    use Node3d::*;
    #[derive(Debug, Clone, Hash, PartialEq, Eq, RenderLabel)]
    struct Lighting;
    let mut graph = RenderGraph::default();
    for node in [
        EndPrepasses,
        StartMainPass,
        MainOpaquePass,
        MainTransmissivePass,
        MainTransparentPass,
        EndMainPass,
        StartMainPassPostProcessing,
    ] {
        graph.add_node(node, EmptyNode);
    }
    graph.add_node(Lighting, EmptyNode);
    graph.add_node(Filter, EmptyNode);
    graph.add_node_edges((
        EndPrepasses,
        StartMainPass,
        MainOpaquePass,
        MainTransmissivePass,
        MainTransparentPass,
        EndMainPass,
        StartMainPassPostProcessing,
    ));
    graph.add_node_edges((EndPrepasses, Lighting, EndMainPass));
    order_filter(&mut graph);
    assert!(graph
        .iter_node_outputs(Filter)
        .unwrap()
        .any(|(_, n)| n.label == MainTransmissivePass.intern()));
    assert!(graph
        .iter_node_inputs(Filter)
        .unwrap()
        .any(|(_, n)| n.label == MainOpaquePass.intern()));
    assert!(graph
        .iter_node_inputs(StartMainPass)
        .unwrap()
        .any(|(_, n)| n.label == Lighting.intern()));
}

#[derive(Resource)]
struct Pipeline {
    layout: BindGroupLayoutDescriptor,
    passes: [CachedRenderPipelineId; 2],
}

#[expect(
    clippy::disallowed_types,
    reason = "loads only the shader compiled in with `embedded_asset!`"
)]
fn init(
    mut commands: Commands,
    assets: Res<AssetServer>,
    fullscreen: Res<FullscreenShader>,
    cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "scenery_filter",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_2d(TextureSampleType::Uint),
                texture_depth_2d(),
            ),
        ),
    );
    let passes = ["fine", "coarse"].map(|entry| {
        cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("scenery_filter".into()),
            layout: vec![layout.clone()],
            vertex: fullscreen.to_vertex_state(),
            fragment: Some(FragmentState {
                entry_point: Some(entry.into()),
                shader: assets.load("embedded://spatial_viewer/graphics/radiance.wgsl"),
                targets: vec![Some(ViewTarget::TEXTURE_FORMAT_HDR.into())],
                ..default()
            }),
            ..default()
        })
    });
    commands.insert_resource(Pipeline { layout, passes });
}

#[derive(Default)]
struct FilterNode;

impl ViewNode for FilterNode {
    type ViewQuery = (
        &'static ViewTarget,
        &'static ViewPrepassTextures,
        &'static SolariLighting,
    );

    fn run(
        &self,
        _: &mut RenderGraphContext,
        context: &mut RenderContext,
        (target, textures, _): QueryItem<Self::ViewQuery>,
        world: &World,
    ) -> Result<(), NodeRunError> {
        if world
            .get_resource::<DlssState>()
            .and_then(|state| state.active)
            .is_some_and(|active| active.feature == DlssFeature::RayReconstruction)
        {
            return Ok(());
        }
        let cache = world.resource::<PipelineCache>();
        let filter = world.resource::<Pipeline>();
        let (Some(deferred), Some(depth), [Some(fine), Some(coarse)]) = (
            textures.deferred_view(),
            textures.depth_view(),
            filter.passes.map(|id| cache.get_render_pipeline(id)),
        ) else {
            return Ok(());
        };
        // Two à trous scales. The second pass uses the first pass's
        // estimate to preserve contrast at cast-shadow boundaries.
        for pipeline in [fine, coarse] {
            let input = target.post_process_write();
            let group = context.render_device().create_bind_group(
                "scenery_filter",
                &cache.get_bind_group_layout(&filter.layout),
                &BindGroupEntries::sequential((input.source, deferred, depth)),
            );
            let mut pass = context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("scenery_filter"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: input.destination,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations::default(),
                })],
                ..default()
            });
            pass.set_render_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }
}
