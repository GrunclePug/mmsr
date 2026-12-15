// Depth & motion-vector prepass shader matching `base_billboard.wgsl` so
// whole-view temporal upscaling (DLSS) and depth prepass stay bit-identical to
// the forward base billboard pass, including alpha-cutout discard for masked
// tiles (when Bevy defines `MAY_DISCARD`).

#import bevy_pbr::{
    mesh_view_bindings::view,
    prepass_io,
    view_transformations::position_world_to_clip,
}
#ifdef MOTION_VECTOR_PREPASS
#import bevy_pbr::prepass_bindings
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
@group(#{MATERIAL_BIND_GROUP}) @binding(4) var mid_atlas: texture_2d_array<f32>;

@vertex
fn vertex(vertex: prepass_io::Vertex) -> prepass_io::VertexOutput {
    var out: prepass_io::VertexOutput;
    if vertex.uv_b.x < 0.0 {
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.world_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
#ifdef MOTION_VECTOR_PREPASS
        out.previous_world_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
#endif
#ifdef VERTEX_UVS_A
        out.uv = vec2<f32>(0.0);
#endif
#ifdef VERTEX_UVS_B
        out.uv_b = vec2<f32>(0.0);
#endif
        return out;
    }
    let slot = u32(vertex.uv_b.x + 0.5);
    if slot >= arrayLength(&instances) {
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.world_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
#ifdef MOTION_VECTOR_PREPASS
        out.previous_world_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
#endif
#ifdef VERTEX_UVS_A
        out.uv = vec2<f32>(0.0);
#endif
#ifdef VERTEX_UVS_B
        out.uv_b = vec2<f32>(0.0);
#endif
        return out;
    }
    let inst = instances[slot];
    let quad = evaluate_base_quad(inst, vertex.uv, uniforms);
    if !quad.visible {
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.world_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
#ifdef MOTION_VECTOR_PREPASS
        out.previous_world_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
#endif
#ifdef VERTEX_UVS_A
        out.uv = vec2<f32>(0.0);
#endif
#ifdef VERTEX_UVS_B
        out.uv_b = vec2<f32>(0.0);
#endif
        return out;
    }

    out.world_position = vec4<f32>(quad.world_pos, 1.0);
    out.position = position_world_to_clip(quad.world_pos);
#ifdef UNCLIPPED_DEPTH_ORTHO_EMULATION
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
#endif
#ifdef MOTION_VECTOR_PREPASS
    out.previous_world_position = vec4<f32>(quad.prev_world_pos, 1.0);
#endif
#ifdef VERTEX_UVS_A
    out.uv = vertex.uv;
#endif
#ifdef VERTEX_UVS_B
    // Constant per quad; rounded in fragment to recover exact integer slot and tier.
    out.uv_b = vec2<f32>(f32(quad.tile_slot), f32(quad.use_mid));
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = vertex.instance_index;
#endif
    return out;
}

#ifdef MAY_DISCARD
fn discard_masked_alpha(in: prepass_io::VertexOutput) {
#ifdef VERTEX_UVS_A
#ifdef VERTEX_UVS_B
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);
    let tile_slot = u32(max(in.uv_b.x, 0.0) + 0.5);
    let use_mid = in.uv_b.y >= 0.5;
    var color: vec4<f32>;
    if use_mid {
        let coord = compute_base_atlas_sample(
            in.uv,
            duv_dx,
            duv_dy,
            tile_slot,
            uniforms.mid_atlas_params,
        );
        color = textureSampleGrad(
            mid_atlas,
            base_sampler,
            coord.atlas_uv,
            coord.layer,
            coord.grad_x,
            coord.grad_y,
        );
    } else {
        let coord = compute_base_atlas_sample(
            in.uv,
            duv_dx,
            duv_dy,
            tile_slot,
            uniforms.atlas_params,
        );
        color = textureSampleGrad(
            base_atlas,
            base_sampler,
            coord.atlas_uv,
            coord.layer,
            coord.grad_x,
            coord.grad_y,
        );
    }
    if color.a < 0.05 {
        discard;
    }
#endif
#endif
}
#endif

#ifdef PREPASS_FRAGMENT
@fragment
fn fragment(in: prepass_io::VertexOutput) -> prepass_io::FragmentOutput {
#ifdef MAY_DISCARD
    discard_masked_alpha(in);
#endif

    var out: prepass_io::FragmentOutput;

#ifdef UNCLIPPED_DEPTH_ORTHO_EMULATION
    out.frag_depth = in.unclipped_depth;
#endif

#ifdef NORMAL_PREPASS
    let to_cam = uniforms.camera_pos_and_world_size.xyz - in.world_position.xyz;
    let len_sq = dot(to_cam, to_cam);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), to_cam * inverseSqrt(len_sq), len_sq > 1e-8);
    out.normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
#endif

#ifdef MOTION_VECTOR_PREPASS
    let clip_position_t = view.unjittered_clip_from_world * in.world_position;
    let clip_position = clip_position_t.xy / clip_position_t.w;
    let previous_clip_position_t =
        prepass_bindings::previous_view_uniforms.clip_from_world * in.previous_world_position;
    let previous_clip_position = previous_clip_position_t.xy / previous_clip_position_t.w;
    out.motion_vector = (clip_position - previous_clip_position) * vec2<f32>(0.5, -0.5);
#endif

    return out;
}
#else
@fragment
fn fragment(in: prepass_io::VertexOutput) {
#ifdef MAY_DISCARD
    discard_masked_alpha(in);
#endif
}
#endif
