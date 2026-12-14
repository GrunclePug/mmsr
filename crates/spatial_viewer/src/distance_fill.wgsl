#import bevy_pbr::{
    forward_io::VertexOutput,
    mesh_view_bindings::view,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> depth_params: vec4<f32>;

struct FillOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fragment(in: VertexOutput) -> FillOutput {
    var out: FillOutput;
#ifdef VERTEX_COLORS
    out.color = in.color;
#endif
    // Reverse Z: push to the far plane (0.0) when no boundary wall is active.
    // When a boundary wall cube of Chebyshev radius R is active, match the cube
    // surface per fragment along the camera ray at 0.998 * R so fills stay in
    // front of the wall at every yaw/pitch angle and behind every inside image.
    var target_depth = 0.0;
    let wall_radius = depth_params.x;
    if wall_radius > 0.0 {
        let delta = abs(in.world_position.xyz - view.world_position);
        let chebyshev = max(delta.x, max(delta.y, delta.z));
        target_depth = min(in.position.z, in.position.z * chebyshev / (0.998 * wall_radius));
    }
    out.depth = target_depth;
    return out;
}
