// Filter irradiance, then remodulate by the center pixel's albedo. Photos,
// water and the sky have no deferred material and pass through unchanged.
#import bevy_pbr::pbr_deferred_types::unpack_24bit_normal
#import bevy_pbr::utils::octahedral_decode

@group(0) @binding(0) var color: texture_2d<f32>;
@group(0) @binding(1) var material: texture_2d<u32>;
@group(0) @binding(2) var depth: texture_depth_2d;

fn albedo(data: vec4u) -> vec3f {
    return max(pow(unpack4x8unorm(data.r).rgb, vec3f(2.2)), vec3f(0.015));
}

fn filter_light(p: vec2i, spacing: i32) -> vec4f {
    let original = textureLoad(color,p,0);
    let size = vec2i(textureDimensions(material));
    if any(p >= size) { return original; }
    let center = textureLoad(material,p,0);
    // Bevy clears the integer G-buffer to black with alpha 1. Only
    // landscape materials write a packed base color + nonzero roughness.
    if center.r == 0u { return original; }

    let n = octahedral_decode(unpack_24bit_normal(center.a));
    let z = textureLoad(depth,p,0);
    let base = albedo(center);
    let center_light = original.rgb / base;
    let kernel = array<f32,3>(1.,0.72,0.28);
    var sum = center_light;
    var weight = 1.;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            if i == 0 && j == 0 { continue; }
            let q = p + spacing * vec2i(i,j);
            if any(q < vec2i(0)) || any(q >= size) { continue; }
            let other = textureLoad(material,q,0);
            if other.r == 0u { continue; }
            let normal = octahedral_decode(unpack_24bit_normal(other.a));
            let dz = abs(z - textureLoad(depth,q,0)) / max(z,0.000001);
            let geometry = smoothstep(0.78,1.,dot(n,normal)) *
                (1. - smoothstep(0.012,0.07,dz/f32(spacing)));
            let light = textureLoad(color,q,0).rgb / albedo(other);
            var w = kernel[abs(i)] * kernel[abs(j)] * geometry;
            if spacing > 1 {
                let contrast = length(light-center_light) / (0.35+length(light+center_light));
                w *= exp(-10.*contrast*contrast);
            }
            sum += w * light;
            weight += w;
        }
    }
    return vec4f(base * sum / weight,original.a);
}

@fragment
fn fine(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return filter_light(vec2i(pos.xy), 1);
}

@fragment
fn coarse(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return filter_light(vec2i(pos.xy), 2);
}
