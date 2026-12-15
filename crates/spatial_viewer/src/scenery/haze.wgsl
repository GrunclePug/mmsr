// Aerial perspective on the landscape alone. Draw over the visible terrain
// triangles so foreground photos, the sky and the water retain their colors.
#import bevy_pbr::{forward_io::VertexOutput, mesh_view_bindings::view}

struct Haze {
    origin: vec4f,
    shadow: vec4f,
    zenith: vec4f,
    sun: vec4f,
    direction: vec4f,
}
@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> air: Haze;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4f {
    let p = (in.world_position.xyz - air.origin.xyz) / air.origin.w;
    let ray = (in.world_position.xyz - view.world_position) / air.origin.w;
    let power = air.direction.w;
    let facing = max(0.,dot(normalize(ray),air.direction.xyz));
    // Thin out above the tree line. Low sun picks out successive folds
    // with forward scattering in the much denser air near the valley floor.
    let low = 1. - smoothstep(0.08,0.54,air.direction.y);
    let density = 0.37 + exp(-3.1 * max(p.y, 0.));
    let depth = max(length(ray) - 0.95, 0.) * smoothstep(1.4,3.05,length(p.xz));
    let extinction = 1. - exp(-density * depth * 0.23);
    let forward = pow(facing, 7.) * (0.09 + low * 0.24) + low * pow(facing, 54.) * 0.85;
    let sky = mix(air.zenith.rgb,air.shadow.rgb,0.45);
    let scattering = sky * (0.58 + 0.25 * power) + air.sun.rgb * power * (0.06 + forward);
    return vec4f(scattering,extinction);
}
