// Shared types, GPU billboarding, and culling math for Tier-0 instanced base
// billboards, imported by both `base_billboard.wgsl` and
// `base_billboard_prepass.wgsl` so forward and depth/motion prepasses stay
// bit-identical.

#define_import_path spatial_viewer::base_billboard_common

const BASE_FLAG_HAS_TILE: u32 = 1u;
const BASE_FLAG_HIDDEN_BY_HERO: u32 = 2u;
const BASE_FLAG_WITHHELD: u32 = 4u;
const BASE_FLAG_HAS_ALPHA: u32 = 8u;

struct BaseBillboardUniforms {
    // xyz = camera world position, w = billboard_world_size
    camera_pos_and_world_size: vec4<f32>,
    // xyz = camera forward (-Z), w = slice_radius_squared (0 when disabled)
    camera_forward_and_slice_sq: vec4<f32>,
    // xyz = camera right (+X), w = view_bounds_radius (<= 0 when infinite)
    camera_right_and_bounds: vec4<f32>,
    // xyz = camera up (+Y), w = facing_axis_mode (0=All, 1=X, 2=Y, 3=Z)
    camera_up_and_facing: vec4<f32>,
    // x = tiles_per_axis, y = inv_tiles_per_axis, z = tile_side (128.0), w = max_mip (5.0)
    atlas_params: vec4<f32>,
    // x = alpha_pass (0=opaque, 1=masked), y = active (1=on, 0=off), z = prev_valid, w = 0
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
    // linear tile index in Texture2DArray (0xFFFFFFFF when absent)
    tile_slot: u32,
    // low 8 bits = BASE_FLAG_*, upper 24 bits = avg RGB8
    flags_and_color: u32,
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

    if u.pass_params.y < 0.5 {
        return result;
    }
    let flags = inst.flags_and_color & 0xFFu;
    if (flags & BASE_FLAG_HAS_TILE) == 0u
        || (flags & (BASE_FLAG_HIDDEN_BY_HERO | BASE_FLAG_WITHHELD)) != 0u
    {
        return result;
    }
    let is_alpha = (flags & BASE_FLAG_HAS_ALPHA) != 0u;
    let want_alpha = u.pass_params.x >= 0.5;
    if is_alpha != want_alpha {
        return result;
    }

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

    result.visible = true;
    return result;
}

struct BaseAtlasSampleCoord {
    atlas_uv: vec2<f32>,
    layer: i32,
    lod: f32,
};

fn compute_base_atlas_sample(
    uv: vec2<f32>,
    tile_slot: u32,
    u: BaseBillboardUniforms,
) -> BaseAtlasSampleCoord {
    let tiles_per_axis = u32(u.atlas_params.x + 0.5);
    let inv_tiles_per_axis = u.atlas_params.y;
    let tile_side = u.atlas_params.z;
    let max_mip = u.atlas_params.w;

    // Exact analytic mip level in tile-texel space before any discard.
    let dx = dpdx(uv) * tile_side;
    let dy = dpdy(uv) * tile_side;
    let rho_sq = max(dot(dx, dx), dot(dy, dy));
    let lod = clamp(0.5 * log2(max(rho_sq, 1e-8)), 0.0, max_mip);

    // Clamp UV by half a texel of the coarser trilinear mip so bilinear taps
    // never step into adjacent tiles in the packed atlas layer.
    let coarse_px = max(4.0, tile_side * exp2(-ceil(lod)));
    let inset = 0.5 / coarse_px;
    let clamped_uv = clamp(uv, vec2<f32>(inset), vec2<f32>(1.0 - inset));

    let tiles_per_layer = tiles_per_axis * tiles_per_axis;
    let layer = tile_slot / tiles_per_layer;
    let rem = tile_slot - layer * tiles_per_layer;
    let ty = rem / tiles_per_axis;
    let tx = rem - ty * tiles_per_axis;

    var out: BaseAtlasSampleCoord;
    out.atlas_uv = (vec2<f32>(f32(tx), f32(ty)) + clamped_uv) * inv_tiles_per_axis;
    out.layer = i32(layer);
    out.lod = lod;
    return out;
}
