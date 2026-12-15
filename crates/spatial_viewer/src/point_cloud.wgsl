// Unlit, view-independent shading for GPU-resident point-cloud marker cubes
// with a minimum screen-space footprint so distant cubes keep consistent
// luminance whether the camera is stationary or moving under Msaa::Off and
// temporal upscaling.

#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    forward_io::Vertex,
    view_transformations::position_world_to_clip,
}
#import spatial_viewer::point_cloud_common::{
    FACE_FADE_HIGH_PX,
    FACE_FADE_LOW_PX,
    POINT_CLIP_COLLAPSE,
    GpuPointState,
    decode_point_slot,
    expand_point_vertex,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<storage, read> points: array<GpuPointState>;

struct PointVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) projected_px: f32,
};

@vertex
fn vertex(vertex: Vertex) -> PointVertexOutput {
    var out: PointVertexOutput;
    out.position = POINT_CLIP_COLLAPSE;
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.color = vec4<f32>(0.0);
    out.projected_px = FACE_FADE_HIGH_PX;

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
#ifdef VERTEX_NORMALS
    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex.normal,
        vertex.instance_index,
    );
#endif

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

    out.position = position_world_to_clip(expanded.world_pos);
    out.color = state.color;
    out.projected_px = expanded.projected_px;
#endif
#endif

    return out;
}

@fragment
fn fragment(in: PointVertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    // Gentle, view-independent 3-axis shading so cubes read as 3D blocks up
    // close from every octant without dark shadowed faces or specular flashes.
    let face_shade =
        select(0.83, 0.93, n.x >= 0.0) * abs(n.x)
        + select(0.78, 1.00, n.y >= 0.0) * abs(n.y)
        + select(0.80, 0.89, n.z >= 0.0) * abs(n.z);
    // Blend face contrast to a uniform shade as projected cube size approaches
    // a couple of pixels so face transitions never alter distant luminance.
    let detail = smoothstep(FACE_FADE_LOW_PX, FACE_FADE_HIGH_PX, in.projected_px);
    let shade = mix(0.90, face_shade, detail);
    return vec4<f32>(in.color.rgb * shade, in.color.a);
}
