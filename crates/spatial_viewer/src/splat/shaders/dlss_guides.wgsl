// Guide buffers for DLSS Ray Reconstruction.
//
// RR models a pixel as albedo * lighting: it divides the noisy colour by the
// albedo, denoises what is left, and multiplies the albedo back in. It needs
// the material channels of a physically based G-buffer for Solari's terrain
// and trees. For forward media there is no such buffer. The fallback is:
//
//   normals          reconstructed from the merged depth. Exact for the cube
//                    faces, and for billboards in the default all-axes facing
//                    mode, which keeps them parallel to the viewport so every
//                    gaussian shares one depth. An axis-locked billboard is
//                    tilted, and the splat depth is each gaussian's CENTRE
//                    depth, so there the depth steps per gaussian and the
//                    normal is only approximate.
//   roughness        1, in the normals' alpha (the packed layout).
//   diffuse albedo   white. There is no lighting to separate from a texture:
//                    the colour IS the surface, so the whole image is handed
//                    over as radiance on a white diffuse surface, and RR
//                    denoises all of it.
//   specular albedo  black. Forward reflections are already composited.
//
// Background pixels get NVIDIA's recommended sky albedo instead (see
// `SKY_ALBEDO`), and a normal facing back along the view ray.

struct GuideUniforms {
    /// Inverse of the JITTERED clip-from-world the depth was rendered with, so
    /// a pixel's centre reprojects to the exact point that wrote its depth.
    world_from_clip: mat4x4<f32>,
    camera_position: vec4<f32>,
    render_size: vec2<u32>,
    has_deferred: u32,
    _padding: u32,
}

@group(0) @binding(0) var<uniform> uniforms: GuideUniforms;
/// The merged scene depth: meshes from the prepass, splats from the composite.
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var normal_roughness: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var diffuse_albedo: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var specular_albedo: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var deferred: texture_2d<u32>;

/// Device depth of the background under Bevy's infinite reverse-Z.
const BACKGROUND_DEPTH: f32 = 0.0;
/// Device depth of the near plane, used to find a background pixel's ray.
const NEAR_DEPTH: f32 = 1.0;
const ROUGHNESS: f32 = 1.0;
const SURFACE_DIFFUSE_ALBEDO: vec3<f32> = vec3<f32>(1.0);
const SURFACE_SPECULAR_ALBEDO: vec3<f32> = vec3<f32>(0.0);
/// "A common integration error is to leave sky pixels uncleared. A good
/// default albedo for sky is (0.5, 0.5, 0.5)." -- DLSS-RR Integration Guide,
/// section 3.4.2.
const SKY_ALBEDO: vec3<f32> = vec3<f32>(0.5);

fn in_bounds(pixel: vec2<i32>) -> bool {
    let size = vec2<i32>(uniforms.render_size);
    return all(pixel >= vec2<i32>(0)) && all(pixel < size);
}

fn depth_at(pixel: vec2<i32>) -> f32 {
    return textureLoad(scene_depth, pixel, 0);
}

fn is_surface(pixel: vec2<i32>) -> bool {
    return in_bounds(pixel) && depth_at(pixel) != BACKGROUND_DEPTH;
}

/// World position of the point a pixel's centre saw at `device_depth`.
fn world_position(pixel: vec2<i32>, device_depth: f32) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(uniforms.render_size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let world = uniforms.world_from_clip * vec4<f32>(ndc, device_depth, 1.0);
    return world.xyz / world.w;
}

/// Maximum relative reverse-Z depth jump between adjacent pixels considered to
/// lie on the same surface. Rejecting larger jumps prevents thin/squished
/// mid-distance billboards from borrowing distant terrain or water depth into
/// their reconstructed normal under subpixel Halton jitter.
const MAX_RELATIVE_DEPTH_JUMP: f32 = 0.05;

fn is_same_surface(pixel: vec2<i32>, center_depth: f32) -> bool {
    if !is_surface(pixel) {
        return false;
    }
    let neighbor = depth_at(pixel);
    let tolerance = max(center_depth * MAX_RELATIVE_DEPTH_JUMP, 1e-5);
    return abs(neighbor - center_depth) <= tolerance;
}

/// The step, `axis` or `-axis`, whose neighbour lies on the centre's surface.
///
/// Returns zero when neither neighbour belongs to the same surface (for
/// example, a 1-pixel-thin or squished mid-distance billboard over terrain or
/// water), letting `surface_normal` fall back to `toward_camera` cleanly
/// without oscillating across Halton jitter samples.
fn planar_step(center: vec2<i32>, axis: vec2<i32>, center_depth: f32) -> vec2<i32> {
    let forward_ok = is_same_surface(center + axis, center_depth);
    let backward_ok = is_same_surface(center - axis, center_depth);
    if !forward_ok && !backward_ok {
        return vec2<i32>(0);
    }
    if forward_ok != backward_ok {
        return select(-axis, axis, forward_ok);
    }
    let forward = depth_at(center + axis);
    let backward = depth_at(center - axis);
    var forward_error = abs(forward - center_depth);
    var backward_error = abs(backward - center_depth);
    if is_same_surface(center + 2 * axis, forward) && is_same_surface(center - 2 * axis, backward) {
        forward_error = abs(2.0 * forward - depth_at(center + 2 * axis) - center_depth);
        backward_error = abs(2.0 * backward - depth_at(center - 2 * axis) - center_depth);
    }
    return select(-axis, axis, forward_error <= backward_error);
}

/// World-space normal of the surface at `center`, facing the camera.
fn surface_normal(center: vec2<i32>, center_depth: f32) -> vec3<f32> {
    let position = world_position(center, center_depth);
    let toward_camera = normalize(uniforms.camera_position.xyz - position);
    let step_x = planar_step(center, vec2<i32>(1, 0), center_depth);
    let step_y = planar_step(center, vec2<i32>(0, 1), center_depth);
    // An isolated pixel has no neighbourhood to fit a plane to; facing the
    // camera is the one orientation that cannot be wrong by more than the
    // surface's own tilt.
    if all(step_x == vec2<i32>(0)) || all(step_y == vec2<i32>(0)) {
        return toward_camera;
    }
    // Multiplied by the step's sign so both tangents point along +x and +y
    // whichever neighbour was chosen; the orientation fix below makes the
    // handedness irrelevant anyway.
    let tangent_x = (world_position(center + step_x, depth_at(center + step_x)) - position)
        * f32(step_x.x);
    let tangent_y = (world_position(center + step_y, depth_at(center + step_y)) - position)
        * f32(step_y.y);
    let crossed = cross(tangent_x, tangent_y);
    let length_squared = dot(crossed, crossed);
    if length_squared == 0.0 {
        return toward_camera;
    }
    let normal = crossed * inverseSqrt(length_squared);
    return select(-normal, normal, dot(normal, toward_camera) >= 0.0);
}

// Bevy 0.18's deferred format packs two 12-bit octahedral coordinates in
// the low 24 bits of alpha. This standalone wgpu shader cannot #import
// bevy_pbr::pbr_deferred_types or bevy_solari::gbuffer_utils.
fn unpack_normal(bits: u32) -> vec3f {
    let oct = vec2f(vec2u(bits & 4095u,(bits >> 12u) & 4095u))*(2./4095.)-1.;
    let z = 1.-abs(oct.x)-abs(oct.y);
    let fold = max(-z,0.);
    return normalize(vec3f(oct-sign(oct)*fold,z));
}

fn material_guides(pixel: vec2i, data: vec4u, depth: f32) {
    let normal = unpack_normal(data.a);
    let base_rough = unpack4x8unorm(data.r);
    let base = pow(base_rough.rgb,vec3f(2.2));
    let roughness = max(base_rough.a,0.03162278);
    let props = unpack4x8unorm(data.b);
    let metal = props.g;
    let diffuse = base*(1.-metal);
    let f0 = mix(vec3f(0.16*props.r*props.r),base,metal);
    let eye = normalize(uniforms.camera_position.xyz-world_position(pixel,depth));
    let grazing = pow(1.-clamp(abs(dot(normal,eye)),0.,1.),5.);
    let specular = mix(f0,max(f0,vec3f(1.-roughness)),grazing);
    textureStore(normal_roughness,pixel,vec4f(normal,roughness));
    textureStore(diffuse_albedo,pixel,vec4f(diffuse,1.));
    textureStore(specular_albedo,pixel,vec4f(specular,1.));
}

@compute @workgroup_size(8, 8)
fn build_guides(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= uniforms.render_size) {
        return;
    }
    let pixel = vec2<i32>(gid.xy);
    let device_depth = depth_at(pixel);

    if device_depth == BACKGROUND_DEPTH {
        let ray_origin = world_position(pixel, NEAR_DEPTH);
        let facing_back_along_ray = normalize(uniforms.camera_position.xyz - ray_origin);
        textureStore(normal_roughness, pixel, vec4<f32>(facing_back_along_ray, ROUGHNESS));
        textureStore(diffuse_albedo, pixel, vec4<f32>(SKY_ALBEDO, 1.0));
        textureStore(specular_albedo, pixel, vec4<f32>(SKY_ALBEDO, 1.0));
        return;
    }

    if uniforms.has_deferred != 0u {
        let data = textureLoad(deferred,pixel,0);
        // The deferred clear can have a nonzero alpha. Only terrain and
        // trees write packed color and roughness to the first channel.
        if data.r != 0u {
            material_guides(pixel,data,device_depth);
            return;
        }
    }
    let normal = surface_normal(pixel, device_depth);
    textureStore(normal_roughness, pixel, vec4<f32>(normal, ROUGHNESS));
    textureStore(diffuse_albedo, pixel, vec4<f32>(SURFACE_DIFFUSE_ALBEDO, 1.0));
    textureStore(specular_albedo, pixel, vec4<f32>(SURFACE_SPECULAR_ALBEDO, 1.0));
}
