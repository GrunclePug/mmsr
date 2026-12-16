// Camera-centered sky. Direction comes only from the camera basis, so a
// translation cannot introduce parallax, even far from the origin.
#import bevy_pbr::{forward_io::Vertex, mesh_view_bindings::{view, globals}}

struct Atmosphere {
    zenith: vec4f,
    sunlight: vec4f,
    shadow: vec4f,
    direction: vec4f,
    params: vec4f,
    style: vec4f,
}
@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> sky: Atmosphere;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var picture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var picture_sampler: sampler;

struct SkyVertex {
    @builtin(position) position: vec4f,
    @location(0) clip: vec2f,
}

@vertex
fn vertex(v: Vertex) -> SkyVertex {
    let clip = v.position.xy * 2.;
    return SkyVertex(vec4f(clip, 0., 1.), clip);
}

fn hash(p: vec2f) -> f32 {
    var a = fract(vec3f(p.xyx) * vec3f(0.1031, 0.103, 0.0973));
    a += dot(a, a.yzx + 33.33);
    return fract((a.x + a.y) * a.z);
}

fn noise(p: vec2f) -> f32 {
    let grid = floor(p);
    let f = fract(p);
    let t = f * f * (3. - 2. * f);
    return mix(
        mix(hash(grid), hash(grid + vec2f(1.,0.)), t.x),
        mix(hash(grid + vec2f(0.,1.)), hash(grid + vec2f(1.)), t.x), t.y);
}

fn vapor(pos: vec2f) -> f32 {
    let m = mat2x2f(vec2f(1.69,1.21), vec2f(-1.21,1.69));
    var p = pos;
    var total = 0.;
    var gain = 0.54;
    for (var i = 0; i < 6; i++) {
        total += gain * noise(p);
        gain *= 0.48;
        p = m * p;
    }
    return total;
}

fn blood_moon_surface(d: vec3f, toward: vec3f, radius: f32) -> vec3f {
    let ref_up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(toward.y) > 0.92);
    let right = normalize(cross(ref_up, toward));
    let up = cross(toward, right);
    let offset = d - toward * dot(d, toward);
    let uv = vec2f(dot(offset, right), dot(offset, up)) / radius;
    let r2 = clamp(dot(uv, uv), 0., 1.);
    let z = sqrt(max(0., 1. - r2));
    // Project onto spherical cap so maria wrap convincingly around the limb.
    let sphere_uv = uv / (0.65 + 0.35 * z);
    let maria = vapor(sphere_uv * 2.3 + vec2f(1.8, -0.9));
    let craters = vapor(sphere_uv * 6.8 + vec2f(-2.4, 3.1));
    let detail = noise(sphere_uv * 16.0);
    let dark_seas = smoothstep(0.40, 0.72, maria + 0.18 * craters);
    let crater_rim = smoothstep(0.56, 0.78, craters) * (0.45 + 0.55 * detail);
    let limb = pow(1. - z, 1.85);
    let highlands = sky.sunlight.rgb * vec3f(1.65, 0.52, 0.42) + vec3f(0.28, 0.02, 0.02);
    let basalt = sky.sunlight.rgb * vec3f(0.26, 0.05, 0.08) + vec3f(0.03, 0.004, 0.008);
    var surface = mix(highlands, basalt, dark_seas * 0.82);
    surface += sky.sunlight.rgb * crater_rim * 0.32 * z;
    // Fiery crimson-gold eclipse corona around the spherical rim.
    let eclipse_rim = (sky.sunlight.rgb * 2.2 + vec3f(0.65, 0.14, 0.04)) * limb;
    return surface * (0.58 + 0.65 * z) + eclipse_rim * 0.85;
}

fn atmosphere(d: vec3f) -> vec3f {
    let toward = sky.direction.xyz;
    let power = sky.direction.w;
    let blood = sky.style.x > 0.5;
    let height = max(0., d.y);
    let sun_dot = max(0., dot(toward, d));
    let sun_angle = length(d - toward);
    let sun_aa = max(fwidth(sun_angle) * 1.35, 0.0025);
    let warm = 1. - smoothstep(0.06,0.38,toward.y);
    let day = select(smoothstep(0.1,0.65,power), smoothstep(0.55,1.35,power), blood);
    let light = sky.sunlight.rgb * power;
    let horizon = mix(sky.zenith.rgb, light, select(0.53 + 0.25 * warm, 0.34 + 0.28 * warm, blood))
        + vec3f(0.16) * day;
    var color = mix(horizon, sky.zenith.rgb, 1. - exp(-height * select(3.2, 4.1, blood)));
    if blood {
        let moon_r = 0.068;
        // Dramatic gothic crimson aura & eclipse halo bleeding across the night sky.
        let aura = light * (0.38 * pow(sun_dot, 3.5) + 0.85 * pow(sun_dot, 16.) + 1.45 * exp(-sun_angle * 8.5));
        let corona = (sky.sunlight.rgb * 1.3 + vec3f(0.35, 0.03, 0.05))
            * exp(-max(0., sun_angle - moon_r) * 28.) * (0.35 + 0.65 * power);
        color += aura + corona;
        let disc = 1. - smoothstep(moon_r - sun_aa * 0.6, moon_r + sun_aa * 1.6, sun_angle);
        if disc > 0.001 {
            let moon_col = blood_moon_surface(d, toward, moon_r) * (0.75 + 1.15 * max(power, 0.18));
            color = mix(color, moon_col, disc);
        }
    } else {
        color += light * (0.085 * pow(sun_dot, 4.) + 0.40 * pow(sun_dot, 25.) + 0.70 * exp(-sun_angle*13.));
        let disc = 1. - smoothstep(0.016 - sun_aa * 0.5, 0.016 + sun_aa * 1.5, sun_angle);
        color += (light + 0.5 * power) * disc * 5.;
    }
    if day < 1.0 && d.y > 0. {
        let grid = d.xz / (d.y + 1.) * 500.;
        let s = hash(floor(grid));
        let star = exp(-dot(fract(grid)-0.5,fract(grid)-0.5)*21.);
        let star_tint = select(vec3f(0.65,0.82,1.), mix(vec3f(0.88,0.82,1.), vec3f(1.,0.42,0.52), hash(floor(grid) + 17.3)), blood);
        let moon_mask = select(1.0, smoothstep(0.066, 0.095, sun_angle), blood);
        color += star_tint * star * smoothstep(select(0.992, 0.988, blood), 1., s) *
            (1. - day) * smoothstep(0.01,0.3,d.y) * moon_mask;
    }
    if d.y > 0. && sky.params.w > 0. {
        let p = d.xz * vec2f(1.25,2.1) / (d.y + 0.055) + vec2f(0.012,0.006)*globals.time;
        let density = vapor(p);
        let threshold = 0.88 - sky.params.w * 0.73;
        let cover = smoothstep(threshold-0.13,threshold+0.08,density) *
            smoothstep(0.,0.18,d.y) * min(sky.params.w*4.,1.);
        let shade = smoothstep(threshold-0.04,threshold+0.33,vapor(p + toward.xz*0.17));
        let backlit = pow(sun_dot, select(9., 5.5, blood));
        let silver = select(
            light * (1. + backlit * 1.6),
            (light + sky.sunlight.rgb * 0.35) * (0.9 + backlit * 2.8),
            blood,
        );
        let belly = select(
            sky.shadow.rgb * 0.8 + 0.23 * light,
            sky.zenith.rgb * 0.55 + sky.shadow.rgb * 0.45 + 0.14 * light * backlit,
            blood,
        );
        let cloud = mix(silver, belly, 0.12 + 0.85 * shade);
        // Let the colossal Blood Moon partially glow through thin wisps like an anime/Castlevania night.
        let cloud_alpha = select(cover * 0.94, cover * (0.86 - 0.38 * smoothstep(0.11, 0.05, sun_angle)), blood);
        color = mix(color, cloud, cloud_alpha);
    }
    return mix(color,sky.shadow.rgb * 0.35,smoothstep(0.,0.6,-d.y));
}

@fragment
fn fragment(in: SkyVertex) -> @location(0) vec4f {
    let camera_ray = view.view_from_clip * vec4f(in.clip, 1., 1.);
    let d = normalize((view.world_from_view * vec4f(camera_ray.xyz, 0.)).xyz);
    if sky.params.x > 1.5 {
        // The photo is fixed to the output viewport. Reproject this
        // subpixel ray through the original lens so its sample moves with
        // the rest of the DLSS input, without following the camera.
        let projected = view.unjittered_clip_from_world * vec4f(d, 0.);
        let ratio = view.viewport.z / view.viewport.w / sky.params.z;
        let crop = min(vec2f(1.),vec2f(ratio,1./ratio));
        let uv = 0.5 + (projected.xy / projected.w) * vec2f(0.5,-0.5) * crop;
        let edge = 0.5 / vec2f(textureDimensions(picture));
        return vec4f(textureSampleLevel(picture,picture_sampler,clamp(uv,edge,1.-edge),0.).rgb,1.);
    }
    if sky.params.x > 0.5 {
        let angle = atan2(d.x,-d.z) + sky.params.y;
        let uv = vec2f(0.5 + angle * 0.15915494, acos(clamp(d.y,-1.,1.)) * 0.31830989);
        return vec4f(textureSampleLevel(picture,picture_sampler,uv,0.).rgb,1.);
    }
    return vec4f(atmosphere(d),1.);
}
