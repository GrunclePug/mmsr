//! One textured height field and one batched stand of conifers. Both use the
//! same opaque PBR materials and indexed geometry for raster and ray tracing.

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use super::{
    relief::{self, noise, smooth, GRID},
    surface::Ground,
};

#[derive(Default)]
struct Geometry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    tangents: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Geometry {
    fn vertex(&mut self, position: Vec3, normal: Vec3, uv: Vec2) {
        self.positions.push(position.to_array());
        self.normals.push(normal.to_array());
        self.uvs.push(uv.to_array());
        let tangent = Vec3::X.reject_from_normalized(normal).normalize_or(Vec3::Z);
        self.tangents.push(tangent.extend(-1.0).to_array());
    }

    fn finish(self, trace: bool) -> Mesh {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs);
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, self.tangents);
        mesh.insert_indices(Indices::U32(self.indices));
        mesh.enable_raytracing = trace;
        mesh
    }
}

fn albedo(side: usize, rgba: Vec<u8>) -> Image {
    Image::new(
        Extent3d {
            width: side as u32,
            height: side as u32,
            ..default()
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

#[cfg(feature = "solari")]
pub(super) fn picture(size: f32) -> Mesh {
    let mut mesh = Geometry::default();
    for uv in [Vec2::ZERO, Vec2::Y, Vec2::ONE, Vec2::X] {
        let p = (uv - 0.5) * Vec2::new(size, -size);
        mesh.vertex(p.extend(0.), Vec3::Z, uv);
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3]);
    mesh.finish(true)
}

/// Exposed faces shed snow. Sheltered slopes hold it in long tongues below
/// the high snowfields, with bands of broken slate emerging between them.
fn ground_color(local: Vec3, normal: Vec3, wet: bool) -> Vec4 {
    let p = local.xz();
    let grain = noise(p * 26.);
    let patch = noise(p * 5.7);
    let grass = Vec3::new(66., 104., 74.).lerp(
        Vec3::new(161., 166., 92.),
        (0.43 + 0.33 * noise(p * 2.2) + patch * 0.28 + grain * 0.10).clamp(0., 1.),
    );
    let lowland = if wet {
        Vec3::new(221., 191., 146.).lerp(grass, smooth(0.014, 0.056, local.y))
    } else {
        grass
    };
    let strata = (local.y * 96. + p.x * 26. + patch * 3.).sin();
    let rock = Vec3::new(83., 92., 113.).lerp(
        Vec3::new(171., 161., 151.),
        (0.45 + 0.4 * patch + 0.14 * strata).clamp(0., 1.),
    );
    let bare = smooth(0.13, 0.36, local.y + (1. - normal.y) * 0.47 + patch * 0.055);
    let snowline =
        local.y + 0.41 * (normal.y - 0.75) + normal.z * 0.04 + 0.058 * patch + 0.055 * grain;
    let snow = (snowline - 0.44).min(normal.y - 0.58 + grain * 0.12);
    let base = lowland.lerp(rock, bare) * (1. + grain * 0.24 + bare * 0.14 * strata);
    base.extend(snow.clamp(-0.28, 0.28))
}

const DETAIL: usize = 4;

/// Sample the snow threshold inside each triangle. This preserves fine
/// streaks of scree and ice without multiplying the ray-traced geometry.
fn paint_row(samples: &[Vec4], row: usize, bytes: &mut [u8]) {
    let z = row / DETAIL;
    let t = ((row % DETAIL) as f32 + 0.5) / DETAIL as f32;
    for (x, cell) in bytes.chunks_exact_mut(4 * DETAIL).enumerate() {
        let i = z * (GRID + 1) + x;
        let [a, b, c, d] = [i, i + 1, i + GRID + 1, i + GRID + 2].map(|i| samples[i]);
        for (u, pixel) in cell.chunks_exact_mut(4).enumerate() {
            let s = (u as f32 + 0.5) / DETAIL as f32;
            let sample = if s + t < 1. {
                a + (b - a) * s + (c - a) * t
            } else {
                d + (c - d) * (1. - s) + (b - d) * (1. - t)
            };
            let p = Vec2::new((x * DETAIL + u) as f32, row as f32);
            let grit = noise(p * 0.83);
            let vein = noise(p * Vec2::new(0.44, 0.22) + Vec2::splat(0.42 * grit));
            let cover = smooth(-0.015, 0.015, sample.w + grit * 0.074 + vein * 0.089);
            let base = sample.truncate() * (1.0 + grit * 0.21 + vein * 0.125);
            let color = base.lerp(Vec3::new(239., 247., 253.), cover);
            pixel[..3].copy_from_slice(&color.to_array().map(|c| c as u8));
        }
    }
}

fn normal(x: usize, z: usize, vertex: impl Fn(usize, usize) -> Vec3) -> Vec3 {
    let dx = vertex((x + 1).min(GRID), z) - vertex(x.saturating_sub(1), z);
    let dz = vertex(x, (z + 1).min(GRID)) - vertex(x, z.saturating_sub(1));
    dz.cross(dx).normalize_or(Vec3::Y)
}

/// The shore is sand in wet scenes and meadow in dry ones. Paint in basin
/// coordinates so changes to catalog bounds never invalidate this texture.
pub(super) fn ground_texture(wet: bool) -> Image {
    let map = relief::samples();
    let vertex = |x, z| {
        let p = relief::position(x, z);
        Vec3::new(p.x, map[z * (GRID + 1) + x].elevation, p.y)
    };
    let mut samples = Vec::with_capacity((GRID + 1).pow(2));
    for z in 0..=GRID {
        for x in 0..=GRID {
            samples.push(ground_color(vertex(x, z), normal(x, z, vertex), wet));
        }
    }
    let side = GRID * DETAIL;
    let mut rgba = vec![255; 4 * side * side];
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let rows = side.div_ceil(workers);
    let samples = &samples;
    std::thread::scope(|scope| {
        for (strip, bytes) in rgba.chunks_mut(rows * 4 * side).enumerate() {
            scope.spawn(move || {
                for (row, pixels) in bytes.chunks_exact_mut(4 * side).enumerate() {
                    paint_row(samples, strip * rows + row, pixels);
                }
            });
        }
    });
    albedo(side, rgba)
}

pub(super) fn landscape(ground: &Ground, trace: bool) -> Mesh {
    let mut mesh = Geometry::default();
    let stride = (GRID + 1) as u32;
    for z in 0..=GRID {
        for x in 0..=GRID {
            let p = ground.vertex(x, z);
            let normal = normal(x, z, |x, z| ground.vertex(x, z));
            mesh.vertex(p, normal, Vec2::new(x as f32, z as f32) / GRID as f32);
            if x < GRID && z < GRID {
                let a = z as u32 * stride + x as u32;
                mesh.indices
                    .extend([a, a + stride, a + 1, a + 1, a + stride, a + stride + 1]);
            }
        }
    }
    mesh.finish(trace)
}

pub(super) fn forest(ground: &Ground, trace: bool) -> (Mesh, Image) {
    let basin = ground.basin;
    let mut mesh = Geometry::default();
    // Fixed seed keeps the tree line still when the catalog moves or the
    // renderer switches. Random samples are uniform in area on the annulus.
    let mut seed = 48128u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.0
    };
    for _ in 0..13600 {
        let distance = (1.16_f32.powi(2) + random() * 3.65).sqrt();
        let local = Vec2::from_angle(random() * std::f32::consts::TAU) * distance;
        let xz = local * basin.radius + basin.center.xz();
        let y = ground.height(xz);
        let stand = noise(local * 4.9) + 0.55 * noise(local * 12.);
        let altitude = (y - basin.center.y) / basin.radius;
        let height = (0.017 + 0.038 * random()) * basin.radius;
        let tone = random();
        if altitude < 0.012 || altitude > 0.17 + 0.073 * stand || stand + 0.64 * random() < 0.21 {
            continue;
        }
        let root = height * 0.19;
        if [Vec2::X, Vec2::Y].into_iter().any(|axis| {
            let rise = ground.height(xz + root * axis) - ground.height(xz - root * axis);
            rise.abs() > root * 1.4
        }) {
            continue;
        }
        let base = Vec3::new(xz.x, y, xz.y) - Vec3::Y * height * 0.15;
        for (offset, width) in [(0.0, 0.21), (0.31, 0.16), (0.55, 0.115)] {
            let tip = base + Vec3::Y * height * (offset + 0.6);
            let ring = |i: u32| {
                let d = Vec2::from_angle(std::f32::consts::TAU * (i % 6) as f32 / 6.0);
                base + height * Vec3::new(d.x * width, offset, d.y * width)
            };
            for side in 0..6 {
                let a = ring(side);
                let b = ring(side + 1);
                let n = (tip - a).cross(b - a).normalize_or(Vec3::Y);
                let start = mesh.positions.len() as u32;
                mesh.vertex(a, n, Vec2::new(tone, 1.0));
                mesh.vertex(tip, n, Vec2::new(tone, 0.0));
                mesh.vertex(b, n, Vec2::new(tone, 1.0));
                mesh.indices.extend([start, start + 1, start + 2]);
            }
        }
    }
    let palette = [
        77, 114, 83, 255, 128, 150, 91, 255, 23, 57, 53, 255, 41, 82, 61, 255,
    ];
    (mesh.finish(trace), albedo(2, palette.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenery::surface::Basin;
    use spatial_geometry::bounds_of;

    #[test]
    fn terrain_and_trees_are_indexed_and_raytraceable() {
        let ground = Ground::new(Basin::new(bounds_of([Vec3::ZERO]), 4.68), true);
        for (mesh, image) in [
            (landscape(&ground, true), ground_texture(ground.wet)),
            forest(&ground, true),
        ] {
            assert!(mesh.enable_raytracing);
            assert_eq!(mesh.attributes().count(), 4);
            let Some(Indices::U32(indices)) = mesh.indices() else {
                panic!("missing triangles")
            };
            assert!(!indices.is_empty() && indices.len() % 3 == 0);
            assert!(indices
                .iter()
                .all(|&ix| (ix as usize) < mesh.count_vertices()));
            assert_eq!(
                image.data.as_ref().unwrap().len(),
                (image.width() * image.height() * 4) as usize
            );
        }
    }
}
