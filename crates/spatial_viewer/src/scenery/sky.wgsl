// Camera-centered sky. Direction comes only from the camera basis, so a
// translation cannot introduce parallax, even far from the origin.
#import bevy_pbr::{forward_io::Vertex, mesh_view_bindings::{view, globals}}

struct Atmosphere {
    zenith: vec4f,
    sunlight: vec4f,
    shadow: vec4f,
    direction: vec4f,
    params: vec4f,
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

fn atmosphere(d: vec3f) -> vec3f {
    let toward = sky.direction.xyz;
    let power = sky.direction.w;
    let height = max(0., d.y);
    let sun_dot = max(0., dot(toward, d));
    let sun_angle = length(d - toward);
    let warm = 1. - smoothstep(0.06,0.38,toward.y);
    let day = smoothstep(0.1,0.65,power);
    let light = sky.sunlight.rgb * power;
    let horizon = mix(sky.zenith.rgb,light,0.53 + 0.25 * warm) + vec3f(0.16) * day;
    var color = mix(horizon, sky.zenith.rgb, 1. - exp(-height * 3.2));
    color += light * (0.085 * pow(sun_dot, 4.) + 0.40 * pow(sun_dot, 25.) + 0.70 * exp(-sun_angle*13.));
    let disc = 1. - smoothstep(0.016,0.0185,sun_angle);
    color += (light + 0.5 * power) * disc * 5.;
    if day < 1.0 && d.y > 0. {
        let grid = d.xz / (d.y + 1.) * 500.;
        let s = hash(floor(grid));
        let star = exp(-dot(fract(grid)-0.5,fract(grid)-0.5)*21.);
        color += vec3f(0.65,0.82,1.) * star * smoothstep(0.992,1.,s) *
            (1. - day) * smoothstep(0.01,0.3,d.y);
    }
    if d.y > 0. && sky.params.w > 0. {
        let p = d.xz * vec2f(1.25,2.1) / (d.y + 0.055) + vec2f(0.012,0.006)*globals.time;
        let density = vapor(p);
        let threshold = 0.88 - sky.params.w * 0.73;
        let cover = smoothstep(threshold-0.13,threshold+0.08,density) *
            smoothstep(0.,0.18,d.y) * min(sky.params.w*4.,1.);
        let shade = smoothstep(threshold-0.04,threshold+0.33,vapor(p + toward.xz*0.17));
        let backlit = pow(sun_dot,9.);
        let silver = light * (1. + backlit * 1.6);
        let cloud = mix(silver, sky.shadow.rgb * 0.8 + 0.23 * light, 0.12 + 0.85*shade);
        color = mix(color, cloud, cover*0.94);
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
