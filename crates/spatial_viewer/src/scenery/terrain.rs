//! One textured height field and one batched stand of conifers. Both use the
//! same opaque PBR materials and indexed geometry for raster and ray tracing.

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use super::surface::{Ground, GRID};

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

pub(super) fn landscape(ground: &Ground, trace: bool) -> (Mesh, Image) {
    let mut mesh = Geometry::default();
    let mut colors = Vec::with_capacity(4 * (GRID + 1).pow(2));
    let stride = (GRID + 1) as u32;
    for z in 0..=GRID {
        for x in 0..=GRID {
            let p = ground.vertex(x, z);
            let dx = ground.vertex((x + 1).min(GRID), z) - ground.vertex(x.saturating_sub(1), z);
            let dz = ground.vertex(x, (z + 1).min(GRID)) - ground.vertex(x, z.saturating_sub(1));
            let normal = dz.cross(dx).normalize_or(Vec3::Y);
            let uv = (Vec2::new(x as f32, z as f32) + Vec2::splat(0.5)) / stride as f32;
            mesh.vertex(p, normal, uv);

            let height = (p.y - ground.basin.center.y) / ground.basin.radius;
            let detail = super::surface::noise(Vec2::new(x as f32, z as f32) * 0.76);
            let slope = 1.0 - normal.y;
            let grass = Vec3::new(94., 131., 85.)
                .lerp(Vec3::new(44., 86., 68.), (height * 4.0).clamp(0., 1.));
            let shore = if ground.wet {
                Vec3::new(220., 187., 137.)
            } else {
                grass
            };
            let cliff = Vec3::new(106., 116., 128.);
            let snow = Vec3::new(235., 244., 251.);
            let color = shore
                .lerp(grass, (height * 24.0).clamp(0., 1.))
                .lerp(cliff, (slope * 2.3 + height * 1.2 - 0.18).clamp(0., 1.))
                .lerp(
                    snow,
                    ((height - slope * 0.23 + detail * 0.05 - 0.29) * 8.0).clamp(0., 1.),
                );
            let color = color * (1.0 + detail * 0.13);
            colors.extend(color.to_array().map(|c| c as u8));
            colors.push(255);
            if x < GRID && z < GRID {
                let a = z as u32 * stride + x as u32;
                mesh.indices
                    .extend([a, a + stride, a + 1, a + 1, a + stride, a + stride + 1]);
            }
        }
    }
    (mesh.finish(trace), albedo(GRID + 1, colors))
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
    for _ in 0..2800 {
        let distance = (1.16_f32.powi(2) + random() * 3.1).sqrt();
        let local = Vec2::from_angle(random() * std::f32::consts::TAU) * distance;
        let xz = local * basin.radius + basin.center.xz();
        let y = ground.height(xz);
        let height = (0.015 + 0.054 * random()) * basin.radius;
        let tone = random();
        if y < basin.center.y + 0.012 * basin.radius || y > basin.center.y + 0.32 * basin.radius {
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
        for (mesh, image) in [landscape(&ground, true), forest(&ground, true)] {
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
