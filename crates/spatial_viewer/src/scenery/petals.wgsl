// Drifting Japanese cherry blossom petals animated entirely on the GPU.
// Vertex POSITION carries the normalized 3D seed; UV_0 carries quad corners;
// UV_1 carries (scale_seed, phase_seed).
#import bevy_pbr::{
    forward_io::Vertex,
    mesh_view_bindings::{globals, view},
    view_transformations::position_world_to_clip,
}

struct PetalUniforms {
    // xyz = volume center, w = petal base size
    center: vec4f,
    // xyz = half-extents of wrap box, w = wind speed
    bounds: vec4f,
    // rgb = moonlight/sunlight tint, w = blood_moon flag
    light: vec4f,
    // rgb = ambient sky/shadow tint, w = opacity scale
    ambient: vec4f,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> petals: PetalUniforms;

struct PetalVertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) fade_and_shade: vec2f,
}

@vertex
fn vertex(v: Vertex) -> PetalVertex {
    let seed = v.position;
    let t = globals.time;
    let phase = v.uv_b.y * 6.2831853;
    let scale_var = 0.65 + 0.70 * v.uv_b.x;

    // Gentle diagonal night breeze + downward drift wrapping seamlessly in [0, 1]^3.
    let wind = petals.bounds.w;
    let drift = vec3f(
        t * wind * (0.042 + 0.025 * seed.z),
        -t * (0.036 + 0.028 * seed.x),
        t * wind * (0.018 - 0.014 * seed.y),
    );
    let wrapped = fract(seed + drift);
    // Edge fade so petals enter and leave the volume imperceptibly.
    let edge = min(wrapped, 1.0 - wrapped);
    let box_fade = smoothstep(0.0, 0.12, min(edge.x, min(edge.y, edge.z)));

    let sway = vec3f(
        sin(t * 1.45 + phase + wrapped.y * 9.0) * 0.035,
        cos(t * 1.15 + phase * 1.3) * 0.012,
        cos(t * 1.30 + phase * 0.8 + wrapped.x * 7.0) * 0.035,
    );
    let world_center = petals.center.xyz + (wrapped * 2.0 - 1.0 + sway) * petals.bounds.xyz;

    // 3D tumbling flutter orientation per petal.
    let a = t * (1.6 + 1.4 * seed.x) + phase;
    let b = t * (1.1 + 1.1 * seed.y) + phase * 1.7;
    let ca = cos(a);
    let sa = sin(a);
    let cb = cos(b);
    let sb = sin(b);
    let right = vec3f(ca, sa * sb, sa * cb);
    let up = vec3f(-sa * cb, ca * cb, -sa * sb);
    let normal = normalize(cross(right, up));

    let size = petals.center.w * scale_var;
    let local = (v.uv - vec2f(0.5)) * vec2f(size * 0.82, size * 1.25);
    let world_pos = world_center + right * local.x + up * local.y;

    // Subtle sunlit/moonlit flutter glints as the petal turns.
    let view_dir = normalize(view.world_position - world_center);
    let catch_light = 0.55 + 0.45 * abs(dot(normal, view_dir));

    return PetalVertex(
        position_world_to_clip(world_pos),
        v.uv,
        vec2f(box_fade, catch_light),
    );
}

@fragment
fn fragment(in: PetalVertex) -> @location(0) vec4f {
    // Authentic notched Japanese sakura petal SDF in [-1, 1]^2.
    let p = (in.uv - vec2f(0.5)) * 2.0;
    let y = p.y;
    // Tapered base at y = -1, fuller rounded shoulders near y = +0.35.
    let width = max(0.05, 0.72 * (1.0 - 0.35 * y * y) * smoothstep(-1.05, 0.15, y + 0.35));
    let dx = abs(p.x) / width;
    let radial = length(vec2f(dx, (y - 0.05) * 1.05));
    // Signature sakura V-notch at the top tip (y > 0.45, |x| small).
    let notch = smoothstep(0.32, 0.0, abs(p.x)) * smoothstep(0.42, 0.92, y);
    let shape = 1.0 - smoothstep(0.78, 1.0, radial + notch * 0.48);
    let alpha = shape * in.fade_and_shade.x * petals.ambient.w;
    if alpha < 0.04 {
        discard;
    }

    // Soft pale blush edge with deeper rose base; catches crimson glow under Blood Moon.
    let blush = vec3f(1.0, 0.84, 0.90);
    let rose = vec3f(0.92, 0.42, 0.58);
    let petal_albedo = mix(rose, blush, smoothstep(-0.6, 0.65, y));
    let blood = petals.light.w > 0.5;
    let lit = select(
        petal_albedo * (petals.ambient.rgb * 0.75 + petals.light.rgb * 0.65 + vec3f(0.35)),
        petal_albedo * (vec3f(0.42, 0.18, 0.28) + petals.light.rgb * 1.15)
            + vec3f(0.28, 0.05, 0.10),
        blood,
    ) * in.fade_and_shade.y;
    return vec4f(lit, alpha * 0.92);
}
