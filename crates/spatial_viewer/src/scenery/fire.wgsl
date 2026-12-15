// Fire, embers and a faint trailing plume. The sheet extends from -0.1
// through 1.9 in units of picture height. All motion is local to the item.
#import bevy_pbr::{forward_io::VertexOutput, mesh_view_bindings::globals}
@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> phase: vec4f;

fn hash(p: vec2f) -> f32 {
    var h = fract(vec3f(p.xyx) * vec3f(0.1031,0.103,0.0973));
    h += dot(h,h.yzx+33.33);
    return fract((h.x+h.y)*h.z);
}

fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2f(1.,0.)),w.x),
               mix(hash(i+vec2f(0.,1.)),hash(i+1.),w.x),w.y);
}

fn plume(p: vec2f) -> f32 {
    let m = mat2x2f(vec2f(1.94,0.93),vec2f(-0.93,1.94));
    let q = m*p;
    return 0.52*noise(p) + 0.27*noise(q) + 0.14*noise(m*q) + 0.07*noise(m*m*q);
}

fn sparks(p: vec2f,t: f32) -> f32 {
    let q = vec2f(p.x+0.03*sin(p.y*9.+t*2.2), p.y-0.48*t)*vec2f(26.,15.);
    let seed = hash(floor(q));
    let d = (fract(q)-0.5)*vec2f(0.9,0.72);
    return smoothstep(0.935,0.995,seed) * exp(-95.*dot(d,d)) *
        (0.7+0.3*cos(seed*32.+t*8.));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4f {
    let p = vec2f((in.uv.x-0.5)*1.6,(1.-in.uv.y)*2.-0.1);
    let t = globals.time + phase.x*85.;
    let n = vec2f(p.x*7.,p.y*3.-t*1.52);
    let curl = plume(n*0.72 + vec2f(t*0.2,0.))-0.5;
    let turbulence = plume(n+vec2f(curl*1.95,0.));
    let flame = plume(n*2.7 + vec2f(curl*2.8,-t*0.65));
    let x = abs(p.x + curl*0.14*(0.35+p.y));
    let height = 0.8*turbulence+0.28*flame;
    // Fire licks up both edges, rolls across the foot and leaps from the top.
    let foot = height - 0.12 - p.y*1.24 - 3.*max(0.,x-0.42);
    let side = height - 0.20 - abs(x-0.47)*3.3 - 0.19*p.y;
    let crown = height - 0.21 - (p.y-1.)*1.17 - 5.*max(0.,x-0.39);
    let fire = max(max(foot,side-smoothstep(1.,1.38,p.y)),
                   crown-2.*(1.-smoothstep(0.94,1.03,p.y)));
    let bottom = smoothstep(-0.085,0.02,p.y);
    let intensity = smoothstep(0.05,0.46,fire) * bottom;
    let core = smoothstep(0.16,0.58,fire);
    let fringe = vec3f(1.75,0.045,0.003);
    let hot = mix(fringe,vec3f(3.4,0.70,0.018),smoothstep(0.04,0.22,fire));
    let flame_rgb = mix(hot,vec3f(4.5,2.5,0.54),core);
    let glow = smoothstep(-0.18,0.10,fire)*0.16*bottom;
    let width = 1.-smoothstep(0.51,0.79,x);
    let smoke = smoothstep(0.25,0.78,turbulence) * smoothstep(0.94,1.25,p.y)
        * (1.-smoothstep(1.2,1.87,p.y)) * 0.4;
    let ash = sparks(p,t) * smoothstep(0.1,0.58,p.y);
    let fade = width * (1.-smoothstep(1.54,1.86,p.y));
    let alpha = min(1.,intensity+glow+ash+smoke)*fade;
    if alpha<0.002 {discard;}
    let rgb = mix(vec3f(0.052,0.042,0.036),flame_rgb,
        (intensity+glow)/max(intensity+glow+smoke,0.001));
    return vec4f(mix(rgb,vec3f(5.,1.55,0.23),smoothstep(0.,0.5,ash)),alpha);
}
