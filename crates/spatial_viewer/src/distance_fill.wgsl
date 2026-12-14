#import bevy_pbr::{
    forward_io::VertexOutput,
    mesh_view_bindings::view,
}

// x: active boundary-wall Chebyshev radius (0 when no wall is active)
// y: forward depth pull along the view ray in world units so fills render
//    overtop their own layer's billboards while deeper layers stay occluded
@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> depth_params: vec4<f32>;

struct FillOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fragment(in: VertexOutput) -> FillOutput {
    let delta = in.world_position.xyz - view.world_position;
    let wall_radius = depth_params.x;
    if wall_radius > 0.0 {
        let abs_delta = abs(delta);
        let chebyshev = max(abs_delta.x, max(abs_delta.y, abs_delta.z));
        if chebyshev > wall_radius {
            discard;
        }
    }
    var out: FillOutput;
#ifdef VERTEX_COLORS
    out.color = in.color;
#endif
    let pull = depth_params.y;
    let dist = length(delta);
    let denom = dist - pull;
    // Reverse Z (infinite far): pulling the depth test `pull` world units
    // closer along the camera ray scales view depth by `(dist - pull) / dist`.
    var target_depth = 1.0;
    if denom > dist * 1e-4 {
        target_depth = min(1.0, in.position.z * (dist / denom));
    }
    out.depth = target_depth;
    return out;
}
