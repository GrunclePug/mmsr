// Displaced surface shared by color and temporal depth/motion passes.
#import bevy_pbr::{mesh_view_bindings::view, view_transformations::position_world_to_clip}

struct Water {
    sun: vec4f,
    direction: vec4f,
    deep: vec4f,
    shadow: vec4f,
    origin: vec4f,
    clock: vec4f,
    swell: array<vec4f,3>,
    rings: array<vec4f,8>,
    fire: array<vec4f,4>,
}
@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> water: Water;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var reflection: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var reflection_sampler: sampler;

// x = height, yz = derivative along each axis, all in billboard units.
fn waves(p: vec2f, delta: f32) -> vec3f {
    var h = vec3f(0.);
    for (var i = 0; i < 3; i++) {
        let wave = water.swell[i];
        let phase = dot(p,wave.xy) - (water.clock.x - delta) * wave.w;
        h += wave.z * vec3f(sin(phase),cos(phase)*wave.xy);
    }
    for (var i = 0; i < 8; i++) {
        let ring = water.rings[i];
        if ring.w == 0. { continue; }
        let age = max(0.,ring.z-delta);
        let d = p-ring.xy;
        let r = length(d);
        let front = r - 2.4*age;
        let envelope = ring.w * exp(-3.*front*front - 1.3*age);
        h.x += envelope * cos(8.*front);
        let slope = envelope * (-8.*sin(8.*front) - 6.*front*cos(8.*front));
        h += vec3f(0.,slope * d / max(0.01,r));
    }
    return h;
}

fn point(p: vec3f,delta: f32) -> vec4f {
    // A denser grid at the pictures, larger facets towards the horizon.
    let xz = p.xz * (0.38 + 0.62 * abs(p.xz)) * water.clock.y;
    let unit = water.origin.w;
    let level = waves(xz/unit,delta).x * unit;
    return vec4f(water.origin.xyz + vec3f(xz.x,level,xz.y),1.);
}

#ifdef PREPASS_PIPELINE
#import bevy_pbr::prepass_io
#import bevy_render::globals::Globals
// Prepass views use a smaller layout than the forward mesh view.
@group(0) @binding(1) var<uniform> frame: Globals;
@vertex
fn vertex(v: prepass_io::Vertex) -> prepass_io::VertexOutput {
    var out: prepass_io::VertexOutput;
    out.world_position = point(v.position,0.);
    out.position = position_world_to_clip(out.world_position.xyz);
#ifdef MOTION_VECTOR_PREPASS
    out.previous_world_position = point(v.position,min(0.1,frame.delta_time));
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = v.instance_index;
#endif
#ifdef NORMAL_PREPASS_OR_DEFERRED_PREPASS
    out.world_normal = vec3f(0.,1.,0.);
#endif
    return out;
}
#else
#import bevy_pbr::{forward_io::Vertex, shadows::fetch_directional_shadow}
struct OceanVertex {
    @builtin(position) position: vec4f,
    @location(0) world: vec3f,
}
@vertex
fn vertex(v: Vertex) -> OceanVertex {
    let w = point(v.position,0.);
    return OceanVertex(position_world_to_clip(w.xyz), w.xyz);
}

@fragment
fn fragment(in: OceanVertex) -> @location(0) vec4f {
    let p = (in.world.xz-water.origin.xz)/water.origin.w;
    let h = waves(p,0.);
    let t = water.clock.x;
    let small = vec2f(
        sin(dot(p,vec2f(13.2,5.9))+1.24*t+sin(9.2*p.y-t)) + sin(p.x*37.-p.y*15.-t*4.),
        sin(dot(p,vec2f(-8.2,19.3))-t*2.) + cos(31.*p.y+2.*t+sin(5.*p.x+t))
    );
    let offset = view.world_position - in.world;
    let to_eye = normalize(offset);
    let distance_fade = 1. / (1. + 0.015*length(offset)/water.origin.w);
    let slope = (h.yz + 0.052*water.clock.z*small) * distance_fade;
    let normal = normalize(vec3f(-slope.x,1.,-slope.y));
    let sun = water.direction.xyz;
    let light = water.sun.rgb * water.direction.w;
    let fresnel = pow(1.-clamp(dot(to_eye,normal),0.,1.), 4.);
    // The reflection camera uses the original lens. Project the sampled
    // surface point into its unjittered, vertically mirrored viewport.
    let projected = view.unjittered_clip_from_world * vec4f(in.world,1.);
    let uv = 0.5 + 0.5 * projected.xy / projected.w;
    let shift = (view.view_from_world * vec4f(normal-vec3f(0.,1.,0.),0.)).xy;
    let sample_uv = clamp(uv+shift*vec2f(0.13,0.22),vec2f(0.001),vec2f(0.999));
    let reflected = textureSampleLevel(reflection,reflection_sampler,sample_uv,0.).rgb;
    var shade = 1.;
    if water.clock.w > 0.5 {
        let pos = vec4f(in.world,1.);
        shade = fetch_directional_shadow(0u,pos,normal,(view.view_from_world*pos).z);
    }
    let glint = max(0.,dot(reflect(-to_eye,normal),sun));
    let glimmer = pow(glint,132.)*0.35 + pow(glint,1350.)*2.5;
    let diffuse = water.deep.rgb * (0.55 + 0.70*max(dot(normal,sun),0.));
    let tinted = diffuse * mix(water.shadow.rgb+0.12,light+0.27,shade);
    var color = mix(tinted,reflected,0.16+0.74*fresnel) + light*glimmer*shade;
    for (var i = 0; i < 4; i++) {
        let fire = water.fire[i];
        if fire.w > 0. {
            let d = (fire.xyz-in.world)/water.origin.w;
            let gloss = max(0.,dot(reflect(-to_eye,normal),normalize(d)));
            let sparkle = 0.13 + pow(gloss,28.)*1.1;
            color += fire.w*vec3f(1.,0.21,0.025)*sparkle/(1.+dot(d,d)*5.);
        }
    }
    let foam = smoothstep(0.22,0.65,length(h.yz)) * (0.65+0.15*small.x);
    return vec4f(mix(color,light+0.24,foam),1.);
}
#endif
