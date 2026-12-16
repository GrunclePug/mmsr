// Prepass vertex shader matching `point_cloud.wgsl` so depth and motion vector
// prepasses (used by whole-view upscaling) track the exact expanded footprint
// and visibility state of GPU-resident point-cloud cubes.

#import bevy_pbr::{
    prepass_bindings,
    mesh_functions,
    prepass_io::{Vertex, VertexOutput},
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#import spatial_viewer::point_cloud_common::{
    POINT_CLIP_COLLAPSE,
    GpuPointState,
    decode_point_slot,
    expand_point_vertex,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<storage, read> points: array<GpuPointState>;

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    out.position = POINT_CLIP_COLLAPSE;
    out.world_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
#ifdef UNCLIPPED_DEPTH_ORTHO_EMULATION
    out.unclipped_depth = 2.0;
#endif
#ifdef MOTION_VECTOR_PREPASS
    out.previous_world_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
#endif
#ifdef VERTEX_UVS_A
    out.uv = vertex.uv;
#endif
#ifdef VERTEX_UVS_B
    out.uv_b = vertex.uv_b;
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = vertex.instance_index;
#endif

#ifdef VERTEX_UVS_A
#ifdef VERTEX_UVS_B
    let lookup = decode_point_slot(vertex.uv_b.y, arrayLength(&points));
    if !lookup.valid {
        return out;
    }
    let state = points[lookup.slot];
    let point_size = state.center_and_size.w;
    if point_size <= 0.0 {
        return out;
    }

    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let unit_offset = vec3<f32>(vertex.uv.x, vertex.uv.y, vertex.uv_b.x);
    let center_world = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(state.center_and_size.xyz, 1.0),
    ).xyz;
    let corner_world = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(state.center_and_size.xyz + unit_offset * point_size, 1.0),
    ).xyz;
    let world_offset = corner_world - center_world;
    let expanded = expand_point_vertex(
        center_world,
        world_offset,
        point_size,
        view.unjittered_clip_from_world,
        view.clip_from_view,
        view.main_pass_viewport.w,
    );

    out.world_position = vec4<f32>(expanded.world_pos, 1.0);
    out.position = position_world_to_clip(expanded.world_pos);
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

#ifdef MOTION_VECTOR_PREPASS
    let prev_valid = state.prev_center_and_size.w > 0.0;
    let prev_size = select(point_size, state.prev_center_and_size.w, prev_valid);
    let prev_center_local = select(
        state.center_and_size.xyz,
        state.prev_center_and_size.xyz,
        prev_valid,
    );
    let prev_model = mesh_functions::get_previous_world_from_local(vertex.instance_index);
    let prev_center_world = mesh_functions::mesh_position_local_to_world(
        prev_model,
        vec4<f32>(prev_center_local, 1.0),
    ).xyz;
    let prev_corner_world = mesh_functions::mesh_position_local_to_world(
        prev_model,
        vec4<f32>(prev_center_local + unit_offset * prev_size, 1.0),
    ).xyz;
    let prev_offset = prev_corner_world - prev_center_world;
    let prev_expanded = expand_point_vertex(
        prev_center_world,
        prev_offset,
        prev_size,
        prepass_bindings::previous_view_uniforms.clip_from_world,
        prepass_bindings::previous_view_uniforms.clip_from_view,
        view.main_pass_viewport.w,
    );
    out.previous_world_position = vec4<f32>(prev_expanded.world_pos, 1.0);
#endif

#ifdef VISIBILITY_RANGE_DITHER
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(
        vertex.instance_index,
        world_from_local[3],
    );
#endif
#endif
#endif

    return out;
}
