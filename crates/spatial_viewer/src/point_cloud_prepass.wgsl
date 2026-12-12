// Prepass vertex shader matching `point_cloud.wgsl` so depth and motion vector
// prepasses (used by whole-view upscaling) track the exact expanded footprint
// of distant point-cloud cubes.

#import bevy_pbr::{
    prepass_bindings,
    mesh_functions,
    prepass_io::{Vertex, VertexOutput},
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#import spatial_viewer::point_cloud_common::compute_expansion

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);

#ifdef VERTEX_UVS_A
    out.uv = vertex.uv;
#endif
#ifdef VERTEX_UVS_B
    out.uv_b = vertex.uv_b;
#endif

    var world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
#ifdef VERTEX_UVS_A
#ifdef VERTEX_UVS_B
    let local_offset = vec3<f32>(vertex.uv.x, vertex.uv.y, vertex.uv_b.x);
    let point_size = vertex.uv_b.y;
    let center_local = vertex.position - local_offset;
    let center_world = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(center_local, 1.0),
    ).xyz;
    let world_offset = world_pos.xyz - center_world;
    let scale = compute_expansion(
        center_world,
        point_size,
        view.unjittered_clip_from_world,
        view.clip_from_view,
        view.main_pass_viewport.w,
    ).x;
    world_pos = vec4<f32>(center_world + world_offset * scale, 1.0);
#endif
#endif

    out.world_position = world_pos;
    out.position = position_world_to_clip(out.world_position.xyz);
#ifdef UNCLIPPED_DEPTH_ORTHO_EMULATION
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
#endif

#ifdef NORMAL_PREPASS_OR_DEFERRED_PREPASS
#ifdef VERTEX_NORMALS
    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex.normal,
        vertex.instance_index,
    );
#endif
#endif

#ifdef VERTEX_COLORS
    out.color = vertex.color;
#endif

#ifdef MOTION_VECTOR_PREPASS
    let prev_model = mesh_functions::get_previous_world_from_local(vertex.instance_index);
    var prev_world_pos = mesh_functions::mesh_position_local_to_world(
        prev_model,
        vec4<f32>(vertex.position, 1.0),
    );
#ifdef VERTEX_UVS_A
#ifdef VERTEX_UVS_B
    let prev_center_world = mesh_functions::mesh_position_local_to_world(
        prev_model,
        vec4<f32>(center_local, 1.0),
    ).xyz;
    let prev_offset = prev_world_pos.xyz - prev_center_world;
    let prev_scale = compute_expansion(
        prev_center_world,
        point_size,
        prepass_bindings::previous_view_uniforms.clip_from_world,
        prepass_bindings::previous_view_uniforms.clip_from_view,
        view.main_pass_viewport.w,
    ).x;
    prev_world_pos = vec4<f32>(prev_center_world + prev_offset * prev_scale, 1.0);
#endif
#endif
    out.previous_world_position = prev_world_pos;
#endif

#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = vertex.instance_index;
#endif
#ifdef VISIBILITY_RANGE_DITHER
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(
        vertex.instance_index,
        world_from_local[3],
    );
#endif
    return out;
}
