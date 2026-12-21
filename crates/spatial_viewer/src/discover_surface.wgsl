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

#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var surface_tex: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var surface_sampler: sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let vp_size = max(view.main_pass_viewport.zw, vec2<f32>(1.0));
    let tex_dims = vec2<i32>(textureDimensions(surface_tex, 0));
    let local_px = in.position.xy - view.main_pass_viewport.xy;
    if (i32(vp_size.x + 0.5) <= tex_dims.x && i32(vp_size.y + 0.5) <= tex_dims.y) {
        let max_coord = max(tex_dims - vec2<i32>(1), vec2<i32>(0));
        let coord = clamp(vec2<i32>(local_px), vec2<i32>(0), max_coord);
        let color = textureLoad(surface_tex, coord, 0);
        return vec4<f32>(color.rgb, 1.0);
    }
    // Transient 1-frame window-resize guard only when `surface_tex` is briefly
    // smaller than the viewport (upscale only; steady-state frames hit the
    // exact 1:1 `textureLoad` branch above, including under DLSS).
    let uv = clamp(local_px / vp_size, vec2<f32>(0.0), vec2<f32>(1.0));
    let color = textureSampleLevel(surface_tex, surface_sampler, uv, 0.0);
    return vec4<f32>(color.rgb, 1.0);
}
