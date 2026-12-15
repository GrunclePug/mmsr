// GPU-instanced Tier-0 base billboard shader.
//
// Reads per-billboard placement and atlas slot from a flat storage buffer,
// computes camera-facing orientation directly in the vertex shader, and samples
// a mipmapped Texture2DArray with half-texel mip clamping so neighboring tiles
// inside a 4096x4096 layer never bleed across edges.

#import bevy_pbr::{
    forward_io::Vertex,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#ifdef TONEMAP_IN_SHADER
#import bevy_core_pipeline::tonemapping::tone_mapping
#endif
#import spatial_viewer::base_billboard_common::{
    BaseBillboardUniforms,
    GpuBaseInstance,
    compute_base_atlas_sample,
    evaluate_base_quad,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<storage, read> uniforms: BaseBillboardUniforms;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var base_atlas: texture_2d_array<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var base_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(3) var<storage, read> instances: array<GpuBaseInstance>;

struct BaseVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tile_slot: u32,
    @location(2) @interpolate(flat) score_dimmed: u32,
};

@vertex
fn vertex(vertex: Vertex) -> BaseVertexOutput {
    var out: BaseVertexOutput;
    let slot = u32(vertex.uv_b.x + 0.5);
    let inst = instances[slot];
    let quad = evaluate_base_quad(inst, vertex.uv, uniforms);
    if !quad.visible {
        // Collapse outside clip space so hardware discards immediately with zero
        // fragments and no NaN propagation.
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.tile_slot = 0u;
        out.score_dimmed = 0u;
        return out;
    }
    out.position = position_world_to_clip(quad.world_pos);
    out.uv = vertex.uv;
    out.tile_slot = quad.tile_slot;
    out.score_dimmed = quad.score_dimmed;
    return out;
}

@fragment
fn fragment(in: BaseVertexOutput) -> @location(0) vec4<f32> {
    let coord = compute_base_atlas_sample(in.uv, in.tile_slot, uniforms);
    let color = textureSampleLevel(base_atlas, base_sampler, coord.atlas_uv, coord.layer, coord.lod);

#ifdef BASE_ALPHA_MASKED
    if color.a < 0.05 {
        discard;
    }
    var out_color = color;
#else
    var out_color = vec4<f32>(color.rgb, 1.0);
#endif
    // Match Hero `StandardMaterial.base_color` score-dimming in linear light
    // before tone mapping so unmatched Base and Hero billboards share identical
    // brightness under active scores.
    let score_scale = select(1.0, uniforms.pass_params.w, in.score_dimmed != 0u);
    out_color = vec4<f32>(out_color.rgb * score_scale, out_color.a);
#ifdef TONEMAP_IN_SHADER
    out_color = tone_mapping(out_color, view.color_grading);
#endif
    return out_color;
}
