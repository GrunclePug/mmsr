// Shared types, GPU billboarding, and culling math for Tier-0 instanced base
// billboards, imported by both `base_billboard.wgsl` and
// `base_billboard_prepass.wgsl` so forward and depth/motion prepasses stay
// bit-identical.

#define_import_path spatial_viewer::base_billboard_common

#import bevy_pbr::mesh_view_bindings::view

const BASE_FLAG_HAS_TILE: u32 = 1u;
const BASE_FLAG_HIDDEN_BY_HERO: u32 = 2u;
const BASE_FLAG_WITHHELD: u32 = 4u;
const BASE_FLAG_HAS_ALPHA: u32 = 8u;
const BASE_FLAG_SCORE_DIMMED: u32 = 16u;
const BASE_FLAG_HAS_MID: u32 = 32u;

struct BaseBillboardUniforms {
    // xyz = camera world position, w = billboard_world_size
    camera_pos_and_world_size: vec4<f32>,
    // xyz = camera forward (-Z), w = slice_radius_squared (0 when disabled)
    camera_forward_and_slice_sq: vec4<f32>,
    // xyz = camera right (+X), w = view_bounds_radius (<= 0 when infinite)
    camera_right_and_bounds: vec4<f32>,
    // xyz = camera up (+Y), w = facing_axis_mode (0=All, 1=X, 2=Y, 3=Z)
    camera_up_and_facing: vec4<f32>,
    // Tier-0 Base atlas: x = tiles_per_axis, y = inv_tiles_per_axis, z = tile_side (128.0), w = max_mip (5.0)
    atlas_params: vec4<f32>,
    // Tier-1 Mid atlas: x = tiles_per_axis, y = inv_tiles_per_axis, z = tile_side (512.0), w = max_mip (7.0)
    mid_atlas_params: vec4<f32>,
    // x = alpha_pass (0=opaque, 1=masked), y = active (1=on, 0=off), z = prev_valid, w = score_dim_factor (1.0 when inactive)
    pass_params: vec4<f32>,
    // Previous frame camera basis for accurate motion vectors under temporal upscaling.
    prev_camera_pos_and_world_size: vec4<f32>,
    prev_camera_right: vec4<f32>,
    prev_camera_up_and_facing: vec4<f32>,
};

struct GpuBaseInstance {
    // xyz = current world center, w = current scale (layout_scale * hover_growth)
    center_and_scale: vec4<f32>,
    // xyz = previous-frame world center, w = previous-frame scale for exact motion vectors
    prev_center_and_scale: vec4<f32>,
    // half extents as fraction of billboard_world_size (<= 0.5)
    half_extents: vec2<f32>,
    // Tier-0 Base linear tile index in Texture2DArray (0xFFFFFFFF when absent)
    tile_slot: u32,
    // low 8 bits = BASE_FLAG_*, upper 24 bits = avg RGB8
    flags_and_color: u32,
    // Tier-1 Mid linear tile index in Texture2DArray (0xFFFFFFFF when absent)
    mid_tile_slot: u32,
    reserved_a: u32,
    reserved_b: u32,
    reserved_c: u32,
};

fn fallback_normal_for_axis(fixed_up: vec3<f32>) -> vec3<f32> {
    let candidate = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(fixed_up.y) < 0.9);
    let projected = candidate - fixed_up * dot(candidate, fixed_up);
    let len_sq = dot(projected, projected);
    return select(vec3<f32>(1.0, 0.0, 0.0), projected * inverseSqrt(len_sq), len_sq > 1e-8);
}

fn billboard_basis(
    center: vec3<f32>,
    cam_pos: vec3<f32>,
    cam_right: vec3<f32>,
    cam_up: vec3<f32>,
    facing_mode: u32,
) -> mat2x3<f32> {
    if facing_mode == 0u {
        return mat2x3<f32>(cam_right, cam_up);
    }
    var fixed_up = vec3<f32>(0.0, 1.0, 0.0);
    if facing_mode == 1u {
        fixed_up = vec3<f32>(1.0, 0.0, 0.0);
    } else if facing_mode == 3u {
        fixed_up = vec3<f32>(0.0, 0.0, 1.0);
    }
    let to_camera = cam_pos - center;
    let projected = to_camera - fixed_up * dot(to_camera, fixed_up);
    let proj_len_sq = dot(projected, projected);
    let normal = select(
        fallback_normal_for_axis(fixed_up),
        projected * inverseSqrt(proj_len_sq),
        proj_len_sq > 1e-8,
    );
    let right = normalize(cross(fixed_up, normal));
    return mat2x3<f32>(right, fixed_up);
}

struct EvaluatedQuad {
    visible: bool,
    world_pos: vec3<f32>,
    prev_world_pos: vec3<f32>,
    tile_slot: u32,
    use_mid: u32,
    score_dimmed: u32,
};

fn evaluate_base_quad(
    inst: GpuBaseInstance,
    uv: vec2<f32>,
    u: BaseBillboardUniforms,
) -> EvaluatedQuad {
    var result: EvaluatedQuad;
    result.visible = false;
    result.world_pos = vec3<f32>(0.0);
    result.prev_world_pos = vec3<f32>(0.0);
    result.tile_slot = inst.tile_slot;
    result.use_mid = 0u;
    result.score_dimmed = 0u;

    if u.pass_params.y < 0.5 {
        return result;
    }
    let flags = inst.flags_and_color & 0xFFu;
    let has_mid = (flags & BASE_FLAG_HAS_MID) != 0u;
    let has_base = (flags & BASE_FLAG_HAS_TILE) != 0u;
    if (!has_base && !has_mid)
        || (flags & (BASE_FLAG_HIDDEN_BY_HERO | BASE_FLAG_WITHHELD)) != 0u
    {
        return result;
    }
    let is_alpha = (flags & BASE_FLAG_HAS_ALPHA) != 0u;
    let want_alpha = u.pass_params.x >= 0.5;
    if is_alpha != want_alpha {
        return result;
    }
    result.use_mid = select(0u, 1u, has_mid);
    result.tile_slot = select(inst.tile_slot, inst.mid_tile_slot, has_mid);

    let center = inst.center_and_scale.xyz;
    let scale = inst.center_and_scale.w;
    if scale <= 0.0 {
        return result;
    }

    let cam_pos = u.camera_pos_and_world_size.xyz;
    let world_size = u.camera_pos_and_world_size.w;
    let cam_forward = u.camera_forward_and_slice_sq.xyz;
    let slice_sq = u.camera_forward_and_slice_sq.w;
    let bounds_r = u.camera_right_and_bounds.w;

    let to_bb = center - cam_pos;
    let dist_sq = dot(to_bb, to_bb);
    // Match `billboard_is_behind_camera` so Hero and Base never disagree across
    // the camera plane.
    if dist_sq > 1e-6 && dot(to_bb, cam_forward) <= 0.0 {
        return result;
    }
    if slice_sq > 0.0 && dist_sq < slice_sq {
        return result;
    }
    if bounds_r > 0.0 {
        let abs_d = abs(to_bb);
        if max(abs_d.x, max(abs_d.y, abs_d.z)) > bounds_r {
            return result;
        }
    }

    let facing = u32(u.camera_up_and_facing.w + 0.5);
    let basis = billboard_basis(
        center,
        cam_pos,
        u.camera_right_and_bounds.xyz,
        u.camera_up_and_facing.xyz,
        facing,
    );
    let local_x = (uv.x - 0.5) * 2.0 * inst.half_extents.x * world_size * scale;
    let local_y = (0.5 - uv.y) * 2.0 * inst.half_extents.y * world_size * scale;
    result.world_pos = center + basis[0] * local_x + basis[1] * local_y;

    if u.pass_params.z >= 0.5 {
        let prev_center = inst.prev_center_and_scale.xyz;
        let prev_scale = select(scale, inst.prev_center_and_scale.w, inst.prev_center_and_scale.w > 0.0);
        let prev_facing = u32(u.prev_camera_up_and_facing.w + 0.5);
        let prev_basis = billboard_basis(
            prev_center,
            u.prev_camera_pos_and_world_size.xyz,
            u.prev_camera_right.xyz,
            u.prev_camera_up_and_facing.xyz,
            prev_facing,
        );
        let prev_world_size = u.prev_camera_pos_and_world_size.w;
        let prev_x = (uv.x - 0.5) * 2.0 * inst.half_extents.x * prev_world_size * prev_scale;
        let prev_y = (0.5 - uv.y) * 2.0 * inst.half_extents.y * prev_world_size * prev_scale;
        result.prev_world_pos = prev_center + prev_basis[0] * prev_x + prev_basis[1] * prev_y;
    } else {
        result.prev_world_pos = result.world_pos;
    }

    result.score_dimmed = select(0u, 1u, (flags & BASE_FLAG_SCORE_DIMMED) != 0u);
    result.visible = true;
    return result;
}

struct BaseAtlasSampleCoord {
    atlas_uv: vec2<f32>,
    layer: i32,
    grad_x: vec2<f32>,
    grad_y: vec2<f32>,
};

fn compute_base_atlas_sample(
    uv: vec2<f32>,
    duv_dx: vec2<f32>,
    duv_dy: vec2<f32>,
    tile_slot: u32,
    atlas_params: vec4<f32>,
) -> BaseAtlasSampleCoord {
    let tiles_per_axis = u32(atlas_params.x + 0.5);
    let inv_tiles_per_axis = atlas_params.y;
    let tile_side = atlas_params.z;
    let max_mip = atlas_params.w;

    // textureSampleGrad needs the view bias folded into both derivatives.
    // Use the same footprint for the mip and edge inset calculations below
    // so anisotropic samples stay inside the tile in both render passes.
    let max_axis_grad = max(max(abs(duv_dx.x), abs(duv_dy.x)), max(abs(duv_dx.y), abs(duv_dy.y)));
    let grad_scale = min(exp2(view.mip_bias), 0.98 / max(max_axis_grad, 1e-6));
    let eff_dx = duv_dx * grad_scale;
    let eff_dy = duv_dy * grad_scale;

    // Anisotropic mip footprint clamped to anisotropy_clamp = 4 (log2(4) = 2.0).
    let len_x = length(eff_dx);
    let len_y = length(eff_dy);
    let max_grad = max(len_x, len_y);
    let min_grad = min(len_x, len_y);
    let aniso_mip = clamp(
        max(
            log2(max(max_grad * tile_side, 1e-6)) - 2.0,
            log2(max(min_grad * tile_side, 1e-6)),
        ),
        0.0,
        max_mip,
    );
    let coarse_px = max(4.0, tile_side * exp2(-ceil(aniso_mip)));
    let half_texel = 0.5 / coarse_px;
    let min_inset = 0.5 / tile_side;
    // Sum half the anisotropic gradient footprint AND half a coarse texel so
    // outer bilinear taps of off-center 4x anisotropic samples stay strictly
    // inside the tile border with zero neighbor bleed.
    let inset_x = clamp(0.5 * max(abs(eff_dx.x), abs(eff_dy.x)) + half_texel, min_inset, 0.49);
    let inset_y = clamp(0.5 * max(abs(eff_dx.y), abs(eff_dy.y)) + half_texel, min_inset, 0.49);
    let clamped_uv = clamp(uv, vec2<f32>(inset_x, inset_y), vec2<f32>(1.0 - inset_x, 1.0 - inset_y));

    let tiles_per_layer = tiles_per_axis * tiles_per_axis;
    let layer = tile_slot / tiles_per_layer;
    let rem = tile_slot - layer * tiles_per_layer;
    let ty = rem / tiles_per_axis;
    let tx = rem - ty * tiles_per_axis;

    var out: BaseAtlasSampleCoord;
    out.atlas_uv = (vec2<f32>(f32(tx), f32(ty)) + clamped_uv) * inv_tiles_per_axis;
    out.layer = i32(layer);
    out.grad_x = eff_dx * inv_tiles_per_axis;
    out.grad_y = eff_dy * inv_tiles_per_axis;
    return out;
}
