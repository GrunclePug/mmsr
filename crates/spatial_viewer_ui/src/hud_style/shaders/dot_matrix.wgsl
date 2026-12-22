// Dot-matrix LED display: glass bay, a grid of rounded LEDs with halos and
// hot cores, and an optional slider needle.
#import bevy_ui::ui_vertex_output::UiVertexOutput
#import spatial_hud::common::{coverage, over, soft_edge, encode}

struct DotMatrix {
    glass: vec4<f32>,
    unlit: vec4<f32>,
    lit: vec4<f32>,
    core: vec4<f32>,
    glow: vec4<f32>,
    head_top: vec4<f32>,
    head_bottom: vec4<f32>,
    ramp: array<vec4<f32>, 3>,
    needle: array<vec4<f32>, 3>,
    needle_cap: vec4<f32>,
    needle_foot: vec4<f32>,
    cells: vec4<f32>,
    grid: vec4<f32>,
    frame: vec4<f32>,
    state: vec4<f32>,
    marker: vec4<f32>,
    levels: array<vec4<f32>, 16>,
}

@group(1) @binding(0) var<uniform> m: DotMatrix;

const UNLIT: i32 = -1;
const BODY: i32 = 0;
const HEAD: i32 = 1;
const RAMP: i32 = 2;

struct Led {
    fill: vec4<f32>,
    core: vec4<f32>,
    halo: vec4<f32>,
}

fn with_alpha(color: vec4<f32>, alpha: f32) -> vec4<f32> {
    return vec4(color.rgb, color.a * alpha);
}

fn rounded_rect(p: vec2<f32>, center: vec2<f32>, half: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius, min(half.x, half.y));
    let q = abs(p - center) - half + vec2(r);
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn snap(v: f32, scale: f32) -> f32 {
    return round(v * scale) / scale;
}

fn level_value(index: i32) -> f32 {
    return m.levels[index / 4][index % 4];
}

// One-row themes use the full bar height, since rounding to LED rows
// would turn a level display into a row of on/off indicators.
fn level_bars(p: vec2<f32>, scale: f32, base: vec4<f32>) -> vec4<f32> {
    let count = i32(m.state.z);
    let cell_width = m.cells.x * m.grid.x / max(f32(count), 1.0);
    let index = i32(floor((p.x - m.frame.y) / cell_width));
    if index < 0 || index >= count {
        return base;
    }
    let value = level_value(index);
    let tone = floor(value * 0.5);
    let level = value - tone * 2.0;
    if level <= 0.0 {
        return base;
    }
    let half = vec2(cell_width * 0.36, m.cells.w * level * 0.5);
    let center = vec2(
        m.frame.y + (f32(index) + 0.5) * cell_width,
        m.frame.x + m.frame.z + (m.cells.y + m.cells.w) * 0.5 - half.y,
    );
    let d = rounded_rect(p, center, half, min(m.grid.z, min(half.x, half.y)));
    return over(base, with_alpha(m.ramp[i32(tone)], coverage(d, scale)));
}

// What column `c`, row `r` shows: UNLIT, BODY, HEAD or RAMP + tone.
fn cell_state(c: i32, r: i32) -> i32 {
    let columns = i32(m.grid.x);
    let rows = i32(m.grid.y);
    if c < 0 || r < 0 || c >= columns || r >= rows {
        return -2;
    }
    if m.state.x < 0.5 {
        let lit = i32(m.state.y);
        if c + 1 < lit {
            return BODY;
        }
        return select(UNLIT, HEAD, c + 1 == lit);
    }
    let count = i32(m.state.z);
    if count <= 0 {
        return UNLIT;
    }
    let index = min(i32(floor((f32(c) + 0.5) * f32(count) / f32(columns))), count - 1);
    let value = level_value(index);
    let tone = floor(value * 0.5);
    let lit_rows = i32(round((value - tone * 2.0) * f32(rows)));
    return select(UNLIT, RAMP + i32(tone), r >= rows - lit_rows);
}

fn led_colors(state: i32, r: i32) -> Led {
    var led: Led;
    if state == BODY {
        led.fill = m.lit;
        led.core = m.core;
        led.halo = m.glow;
    } else if state == HEAD {
        led.fill = select(m.head_bottom, m.head_top, f32(r) < m.grid.y * 0.5);
        led.core = mix(led.fill, vec4(1.0), 0.65);
        led.halo = with_alpha(led.fill, 0.7 * sign(m.glow.a));
    } else {
        let tone = m.ramp[clamp(state - RAMP, 0, 2)];
        led.fill = tone;
        led.core = mix(tone, m.core, 0.55);
        led.halo = with_alpha(tone, m.glow.a * (0.65 - 0.2 * f32(state - RAMP)));
    }
    return led;
}

// Glass bay with its inner shadow, dark rim and lower lip.
fn glass(p: vec2<f32>, size: vec2<f32>, scale: f32) -> vec4<f32> {
    let top = m.frame.x;
    let half = vec2(size.x, size.y - 2.0 * top) * 0.5;
    let center = vec2(half.x, top + half.y);
    let d = rounded_rect(p, center, half, m.grid.w);
    var color = vec4(0.0);
    // Outer lip below the glass.
    let lip = rounded_rect(p - vec2(0.0, 1.0), center, half, m.grid.w);
    color = over(color, vec4(0.95, 0.94, 0.91, 0.06 * coverage(lip, scale) * (1.0 - coverage(d, scale))));
    let inside = coverage(d, scale);
    if inside <= 0.0 {
        return color;
    }
    var bay = vec4(m.glass.rgb * m.glass.a, m.glass.a);
    let shifted = rounded_rect(p - vec2(0.0, 2.0), center, half, m.grid.w);
    bay = over(bay, vec4(0.0, 0.0, 0.0, 0.95 * (1.0 - soft_edge(shifted, 5.0))));
    bay = over(bay, vec4(0.0, 0.0, 0.0, 0.7 * (1.0 - coverage(d + 1.0, scale))));
    let raised = rounded_rect(p + vec2(0.0, 1.0), center, half, m.grid.w);
    bay = over(bay, with_alpha(m.lit, 0.06 * (1.0 - coverage(raised, scale))));
    return bay * inside + color * (1.0 - inside);
}

// The LED grid over the glass, drawn like the design's canvas: unlit LEDs,
// then halos of lit ones, then lit bodies and their cores.
fn leds(p: vec2<f32>, scale: f32, base: vec4<f32>) -> vec4<f32> {
    if m.state.x >= 0.5 && m.grid.y == 1.0 {
        return level_bars(p, scale, base);
    }
    let origin = vec2(m.frame.y, m.frame.x + m.frame.z);
    let cell = m.cells.xy;
    let dot = max(vec2(snap(m.cells.z, scale), snap(m.cells.w, scale)), vec2(1.0 / scale));
    let blur = min(dot.x, dot.y) * 1.5;
    let local = p - origin;
    let here = vec2<i32>(floor(local / cell));
    var color = base;
    var lit_layer = vec4(0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let c = here.x + dx;
            let r = here.y + dy;
            let state = cell_state(c, r);
            if state == -2 {
                continue;
            }
            let corner = vec2(
                snap(origin.x + cell.x * f32(c) + (cell.x - dot.x) * 0.5, scale),
                snap(origin.y + cell.y * f32(r) + (cell.y - dot.y) * 0.5, scale),
            );
            let d = rounded_rect(p, corner + dot * 0.5, dot * 0.5, m.grid.z);
            if state == UNLIT {
                color = over(color, with_alpha(m.unlit, coverage(d, scale)));
                continue;
            }
            let led = led_colors(state, r);
            color = over(color, with_alpha(led.halo, soft_edge(d, blur)));
            let core_size = max(snap(min(dot.x, dot.y) * 0.42, scale), 1.0 / scale);
            let core_d = rounded_rect(p, corner + dot * 0.5, vec2(core_size * 0.5), core_size * 0.3);
            lit_layer = over(lit_layer, with_alpha(led.fill, coverage(d, scale)));
            lit_layer = over(lit_layer, with_alpha(led.core, coverage(core_d, scale)));
        }
    }
    return lit_layer + color * (1.0 - lit_layer.a);
}

// Glass reflection over the upper 40% of the bay.
fn reflection(p: vec2<f32>, size: vec2<f32>, scale: f32) -> vec4<f32> {
    let top = m.frame.x;
    let height = size.y - 2.0 * top;
    let t = (p.y - top) / max(height * 0.4, 0.001);
    if t < 0.0 || t > 1.0 {
        return vec4(0.0);
    }
    let half = vec2(size.x, height) * 0.5;
    let inside = coverage(rounded_rect(p, vec2(half.x, top + half.y), half - vec2(1.0), m.grid.w), scale);
    let alpha = select(mix(0.015, 0.0, (t - 0.7) / 0.3), mix(0.07, 0.015, t / 0.7), t < 0.7);
    return with_alpha(m.core, alpha * inside);
}

fn needle_ramp(t: f32) -> vec4<f32> {
    if t < 0.28 {
        return mix(m.needle[0], m.needle[1], t / 0.28);
    }
    if t < 0.72 {
        return mix(m.needle[1], m.needle[2], (t - 0.28) / 0.44);
    }
    return mix(m.needle[2], vec4(m.needle[2].rgb * 0.78, 1.0), (t - 0.72) / 0.28);
}

// Slider needle with its glow, amber upper cap and steel foot.
fn needle(p: vec2<f32>, size: vec2<f32>, scale: f32, base: vec4<f32>) -> vec4<f32> {
    if m.marker.x < 0.0 {
        return base;
    }
    let pad = m.frame.y;
    let x = snap(pad + m.marker.x * (size.x - 2.0 * pad), scale);
    let boost = m.marker.y;
    let glow = m.marker.z;
    let body_half = vec2(1.0, size.y * 0.5 - 3.0);
    let body = rounded_rect(p, vec2(x, size.y * 0.5), body_half, 1.0);
    var color = base;
    color = over(color, with_alpha(m.needle[2], glow * (0.35 + 0.25 * boost) * soft_edge(body, 10.0 + 6.0 * boost)));
    color = over(color, with_alpha(m.needle[1], glow * (0.85 + 0.15 * boost) * soft_edge(body, 4.0 + 2.0 * boost)));
    let cap = rounded_rect(p, vec2(x, 2.5), vec2(4.5, 2.5), 2.0);
    color = over(color, with_alpha(m.needle[1], glow * (0.45 + 0.25 * boost) * soft_edge(cap, 6.0)));
    let t = clamp((p.y - 3.0) / max(size.y - 6.0, 1.0), 0.0, 1.0);
    color = over(color, with_alpha(needle_ramp(t), coverage(body, scale)));
    let cap_t = clamp(p.y / 5.0, 0.0, 1.0);
    let cap_color = select(
        mix(m.needle[1], m.needle_cap, (cap_t - 0.6) / 0.4),
        mix(m.needle[0], m.needle[1], cap_t / 0.6),
        cap_t < 0.6,
    );
    color = over(color, with_alpha(cap_color, coverage(cap, scale)));
    let foot = rounded_rect(p, vec2(x, size.y - 2.5), vec2(4.5, 2.5), 2.0);
    let foot_t = clamp((p.y - (size.y - 5.0)) / 5.0, 0.0, 1.0);
    let foot_color = vec4(m.needle_foot.rgb * mix(1.0, 0.35, foot_t), 1.0);
    color = over(color, vec4(0.0, 0.0, 0.0, 0.7 * soft_edge(foot - 1.0, 2.0)));
    return over(color, with_alpha(foot_color, coverage(foot, scale)));
}

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let scale = max(m.state.w, 0.001);
    let size = in.size / scale;
    let p = in.uv * size;
    var color = glass(p, size, scale);
    let top = m.frame.x;
    if p.y >= top && p.y <= size.y - top {
        let half = vec2(size.x, size.y - 2.0 * top) * 0.5;
        let inside = coverage(rounded_rect(p, vec2(half.x, top + half.y), half, m.grid.w), scale);
        let lit = leds(p, scale, color);
        color = lit * inside + color * (1.0 - inside);
        let shine = reflection(p, size, scale);
        color = over(color, shine);
    }
    color = needle(p, size, scale, color);
    return encode(color);
}
