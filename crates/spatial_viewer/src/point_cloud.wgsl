// Unlit, view-independent shading for point-cloud marker cubes with a minimum
// screen-space footprint so distant cubes keep consistent luminance whether the
// camera is stationary or moving under Msaa::Off and temporal upscaling.

#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
}
#import spatial_viewer::point_cloud_common::{
    FACE_FADE_HIGH_PX,
    FACE_FADE_LOW_PX,
    compute_expansion,
}

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);

#ifdef VERTEX_NORMALS
    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex.normal,
        vertex.instance_index,
    );
#endif

    var world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    var projected_px = FACE_FADE_HIGH_PX;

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
    let expansion = compute_expansion(
        center_world,
        point_size,
        view.unjittered_clip_from_world,
        view.clip_from_view,
        view.main_pass_viewport.w,
    );
    world_pos = vec4<f32>(center_world + world_offset * expansion.x, 1.0);
    projected_px = expansion.y;
#endif
#endif

    out.world_position = world_pos;
    out.position = position_world_to_clip(world_pos.xyz);

#ifdef VERTEX_UVS_A
    out.uv = vec2<f32>(projected_px, 0.0);
#endif
#ifdef VERTEX_UVS_B
    out.uv_b = vertex.uv_b;
#endif
#ifdef VERTEX_COLORS
    out.color = vertex.color;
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

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    // Gentle, view-independent 3-axis shading so cubes read as 3D blocks up
    // close from every octant without dark shadowed faces or specular flashes.
    let face_shade =
        select(0.83, 0.93, n.x >= 0.0) * abs(n.x)
        + select(0.78, 1.00, n.y >= 0.0) * abs(n.y)
        + select(0.80, 0.89, n.z >= 0.0) * abs(n.z);
    // Blend face contrast to a uniform shade as projected cube size approaches
    // a couple of pixels so face transitions never alter distant luminance.
#ifdef VERTEX_UVS_A
    let detail = smoothstep(FACE_FADE_LOW_PX, FACE_FADE_HIGH_PX, in.uv.x);
#else
    let detail = 0.0;
#endif
    let shade = mix(0.90, face_shade, detail);
#ifdef VERTEX_COLORS
    return vec4<f32>(in.color.rgb * shade, in.color.a);
#else
    return vec4<f32>(vec3<f32>(shade), 1.0);
#endif
}
