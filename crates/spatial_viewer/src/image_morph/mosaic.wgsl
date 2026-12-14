// Draws every item of a morph as a small picture facing the camera.

#import bevy_pbr::{
    forward_io::Vertex,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#ifdef TONEMAP_IN_SHADER
#import bevy_core_pipeline::tonemapping::tone_mapping
#endif

struct Settings {
    // The axis pictures turn around, or zero when they face the view plane.
    axis: vec3<f32>,
    // How far the rim of a selected item reaches around it.
    rim: f32,
    rim_color: vec4<f32>,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> settings: Settings;
// World position, then how large the item is drawn: 0 when something else draws
// it, negative when it has a rim.
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var<storage, read> places: array<vec4<f32>>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var<storage, read> half_extents: array<vec2<f32>>;
// Two RGB565 cells per word, SIDE * SIDE cells per item.
@group(#{MATERIAL_BIND_GROUP}) @binding(3) var<storage, read> cells: array<u32>;

const SIDE: u32 = #{THUMBNAIL_SIDE}u;

struct TileVertex {
    @builtin(position) position: vec4<f32>,
    // In cells from the top left.
    @location(0) cell: vec2<f32>,
    @location(1) @interpolate(flat) item: u32,
}

@vertex
fn vertex(vertex: Vertex) -> TileVertex {
    let item = u32(vertex.position.z + 0.5);
    let place = places[item];
    let to_camera = view.world_position - place.xyz;
    let half_extent = half_extents[item] * abs(place.w);
    var corner = vertex.position.xy;
    if place.w < 0.0 {
        corner *= 1.0 + settings.rim / half_extent;
    }

    var out: TileVertex;
    out.item = item;
    out.cell = vec2<f32>(corner.x + 1.0, 1.0 - corner.y) * 0.5 * f32(SIDE);
    if place.w == 0.0 {
        // Every corner in one spot covers nothing.
        out.position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return out;
    }

    var right = view.world_from_view[0].xyz;
    var up = view.world_from_view[1].xyz;
    if any(settings.axis != vec3<f32>(0.0)) {
        up = settings.axis;
        let across = cross(up, to_camera);
        if length(across) > 1e-6 {
            right = normalize(across);
        }
    }
    let world = place.xyz + right * corner.x * half_extent.x + up * corner.y * half_extent.y;
    out.position = position_world_to_clip(world);
    return out;
}

fn cell_color(item: u32, cell: vec2<i32>) -> vec3<f32> {
    let clamped = vec2<u32>(clamp(cell, vec2<i32>(0), vec2<i32>(i32(SIDE) - 1)));
    let index = item * SIDE * SIDE + clamped.y * SIDE + clamped.x;
    let packed = (cells[index / 2u] >> (16u * (index % 2u))) & 0xffffu;
    let srgb = vec3<f32>(
        f32(packed >> 11u) / 31.0,
        f32((packed >> 5u) & 0x3fu) / 63.0,
        f32(packed & 0x1fu) / 31.0,
    );
    return select(
        pow((srgb + 0.055) / 1.055, vec3<f32>(2.4)),
        srgb / 12.92,
        srgb <= vec3<f32>(0.04045),
    );
}

@fragment
fn fragment(in: TileVertex) -> @location(0) vec4<f32> {
    let position = in.cell - 0.5;
    let corner = vec2<i32>(floor(position));
    let across = fract(position);
    var color = mix(
        mix(
            cell_color(in.item, corner),
            cell_color(in.item, corner + vec2<i32>(1, 0)),
            across.x,
        ),
        mix(
            cell_color(in.item, corner + vec2<i32>(0, 1)),
            cell_color(in.item, corner + vec2<i32>(1, 1)),
            across.x,
        ),
        across.y,
    );
    if any(in.cell < vec2<f32>(0.0)) || any(in.cell > vec2<f32>(f32(SIDE))) {
        color = settings.rim_color.rgb;
    }
#ifdef TONEMAP_IN_SHADER
    return tone_mapping(vec4<f32>(color, 1.0), view.color_grading);
#else
    return vec4<f32>(color, 1.0);
#endif
}
