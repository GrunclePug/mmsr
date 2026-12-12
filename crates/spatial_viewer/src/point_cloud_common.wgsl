// Shared minimum screen-space footprint calculation for point-cloud marker
// cubes, imported by both `point_cloud.wgsl` and `point_cloud_prepass.wgsl` so
// the forward pass and depth/motion-vector prepasses stay mathematically
// identical.

#define_import_path spatial_viewer::point_cloud_common

// A 2 px minimum footprint guarantees every distant cube covers at least one
// pixel center at every sub-pixel position under Msaa::Off (a 2x2 px box covers
// 4 pixel centers regardless of sub-pixel offset), preventing sub-pixel dropout
// while stationary and pixel-crossing strobing while moving.
const MIN_SCREEN_PX: f32 = 2.0;
const MAX_EXPANSION_SCALE: f32 = 256.0;
const FACE_FADE_LOW_PX: f32 = 1.75;
const FACE_FADE_HIGH_PX: f32 = 4.0;

// Returns `(expansion_scale, unexpanded_projected_px)` in main-pass render
// pixels for a cube centered at `center_world` with edge length `point_size`.
fn compute_expansion(
    center_world: vec3<f32>,
    point_size: f32,
    clip_from_world: mat4x4<f32>,
    clip_from_view: mat4x4<f32>,
    main_pass_viewport_height: f32,
) -> vec2<f32> {
    let is_ortho = clip_from_view[3][3] == 1.0;
    let center_clip = clip_from_world * vec4<f32>(center_world, 1.0);
    let in_front = center_clip.w > 0.0 || is_ortho;
    let denom = select(max(center_clip.w, 1e-4), 1.0, is_ortho);
    let px_per_unit = abs(clip_from_view[1][1]) * main_pass_viewport_height * 0.5 / denom;
    let projected_px = point_size * px_per_unit;
    let raw_scale = max(1.0, MIN_SCREEN_PX / max(projected_px, 1e-4));
    let depth_capped = select(
        raw_scale,
        min(raw_scale, (center_clip.w * 0.25) / max(point_size, 1e-4)),
        !is_ortho,
    );
    let scale = select(1.0, clamp(depth_capped, 1.0, MAX_EXPANSION_SCALE), in_front);
    return vec2<f32>(scale, projected_px);
}
