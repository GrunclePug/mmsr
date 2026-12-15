// Shared minimum screen-space footprint calculation and GPU point-state layout
// for point-cloud marker cubes, imported by both `point_cloud.wgsl` and
// `point_cloud_prepass.wgsl` so the forward pass and depth/motion-vector
// prepasses stay mathematically identical.

#define_import_path spatial_viewer::point_cloud_common

// A 2 px minimum footprint guarantees every distant cube covers at least one
// pixel center at every sub-pixel position under Msaa::Off (a 2x2 px box covers
// 4 pixel centers regardless of sub-pixel offset), preventing sub-pixel dropout
// while stationary and pixel-crossing strobing while moving.
const MIN_SCREEN_PX: f32 = 2.0;
const MAX_EXPANSION_SCALE: f32 = 256.0;
const FACE_FADE_LOW_PX: f32 = 1.75;
const FACE_FADE_HIGH_PX: f32 = 4.0;

// Clip-space coordinate outside the view frustum used to discard hidden,
// sliced, or withheld point-cloud cubes with zero fragments and no NaNs.
const POINT_CLIP_COLLAPSE: vec4<f32> = vec4<f32>(0.0, 0.0, 2.0, 1.0);

struct GpuPointState {
    // xyz = center in local chunk space, w = edge length (> 0 visible, <= 0 hidden).
    center_and_size: vec4<f32>,
    // Previous frame center/size for exact motion-vector prepass.
    prev_center_and_size: vec4<f32>,
    // Linear RGBA marker color.
    color: vec4<f32>,
};

struct PointSlotLookup {
    valid: bool,
    slot: u32,
};

struct ExpandedPointVertex {
    world_pos: vec3<f32>,
    projected_px: f32,
};

fn decode_point_slot(slot_encoded: f32, point_count: u32) -> PointSlotLookup {
    if slot_encoded < 0.0 {
        return PointSlotLookup(false, 0u);
    }
    let slot = u32(slot_encoded + 0.5);
    if slot >= point_count {
        return PointSlotLookup(false, 0u);
    }
    return PointSlotLookup(true, slot);
}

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

fn expand_point_vertex(
    center_world: vec3<f32>,
    world_offset: vec3<f32>,
    point_size: f32,
    clip_from_world: mat4x4<f32>,
    clip_from_view: mat4x4<f32>,
    main_pass_viewport_height: f32,
) -> ExpandedPointVertex {
    let expansion = compute_expansion(
        center_world,
        point_size,
        clip_from_world,
        clip_from_view,
        main_pass_viewport_height,
    );
    return ExpandedPointVertex(
        center_world + world_offset * expansion.x,
        expansion.y,
    );
}
