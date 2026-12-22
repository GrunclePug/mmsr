// Screen-space 1:1 composite shader for the 3D Discover gallery quad.
//
// `DiscoverUiCamera` projects every Discover UI node directly into the main
// 3D camera's perspective clip space (`fly_clip_from_world * surface_world *
// panel_to_local_quad`) into the exact `main_pass_viewport` region of
// `surface_tex` (including under DLSS `MainPassResolutionOverride`). The 3D
// quad participates normally in the 3D scene pass (full depth testing and
// occlusion against popped-out cards, live windows, gizmos, and scenery) and
// loads the exact corresponding texel 1:1 with zero flat-sheet resampling or
// 1-tap bilinear downscaling.
//
// Two quads in the same place share the panel between them by pixel: the solid
// one draws what the panel's outline covers whole, and the edge one blends the
// pixels it covers in part, such as the outline's cut corners and their glow,
// over the scene. No pixel is drawn by both, so they cannot fight for depth.

#import bevy_pbr::mesh_view_bindings::view

#ifdef PREPASS_PIPELINE
#import bevy_pbr::prepass_io::{FragmentOutput, VertexOutput}
#ifdef MOTION_VECTOR_PREPASS
#import bevy_pbr::pbr_prepass_functions::calculate_motion_vector
#endif
#else
#import bevy_pbr::forward_io::VertexOutput
#endif

struct Surface {
    // Linear color behind a translucent panel, and the panel's own alpha.
    backing: vec4<f32>,
    // 1 for the edge quad, 0 for the solid one.
    edge: f32,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var surface_tex: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var surface_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var<uniform> surface: Surface;

// Share of a pixel from which the outline covers it whole. Below one by more
// than an 8-bit alpha is rounded.
const WHOLE: f32 = 0.99;

// Premultiplied color of the panel at a pixel of the main pass.
fn panel_texel(position: vec2<f32>) -> vec4<f32> {
    let vp_size = max(view.main_pass_viewport.zw, vec2<f32>(1.0));
    let tex_dims = vec2<i32>(textureDimensions(surface_tex, 0));
    let local_px = position - view.main_pass_viewport.xy;
    if (i32(vp_size.x + 0.5) <= tex_dims.x && i32(vp_size.y + 0.5) <= tex_dims.y) {
        let max_coord = max(tex_dims - vec2<i32>(1), vec2<i32>(0));
        let coord = clamp(vec2<i32>(local_px), vec2<i32>(0), max_coord);
        return textureLoad(surface_tex, coord, 0);
    }
    // Transient 1-frame window-resize guard only when `surface_tex` is briefly
    // smaller than the viewport (upscale only; steady-state frames hit the
    // exact 1:1 `textureLoad` branch above, including under DLSS).
    let uv = clamp(local_px / vp_size, vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(surface_tex, surface_sampler, uv, 0.0);
}

fn panel_color(position: vec2<f32>) -> vec4<f32> {
    let texel = panel_texel(position);
    let cover = min(texel.a / surface.backing.a, 1.0);
    let whole = cover >= WHOLE;
    if (whole == (surface.edge > 0.5) || cover <= 0.0) {
        discard;
    }
    let shown = select(cover, 1.0, whole);
    return vec4<f32>(texel.rgb + surface.backing.rgb * max(shown - texel.a, 0.0), shown);
}

#ifdef PREPASS_PIPELINE
#ifdef PREPASS_FRAGMENT
@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    panel_color(in.position.xy);
    var out: FragmentOutput;
#ifdef NORMAL_PREPASS
    out.normal = vec4<f32>(in.world_normal * 0.5 + vec3<f32>(0.5), 1.0);
#endif
#ifdef UNCLIPPED_DEPTH_ORTHO_EMULATION
    out.frag_depth = in.unclipped_depth;
#endif
#ifdef MOTION_VECTOR_PREPASS
    out.motion_vector = calculate_motion_vector(in.world_position, in.previous_world_position);
#endif
    return out;
}
#else
@fragment
fn fragment(in: VertexOutput) {
    panel_color(in.position.xy);
}
#endif
#else
@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    return panel_color(in.position.xy);
}
#endif
