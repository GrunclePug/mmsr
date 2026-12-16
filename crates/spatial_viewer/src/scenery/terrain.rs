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

    fn add_quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, uv: Vec2) {
        let n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        let start = self.positions.len() as u32;
        for p in [a, b, c, d] {
            self.vertex(p, n, uv);
        }
        self.indices
            .extend([start, start + 1, start + 2, start, start + 2, start + 3]);
    }

    fn add_box(&mut self, center: Vec3, half: Vec3, rot: Quat, uv: Vec2) {
        let corner = |sx: f32, sy: f32, sz: f32| {
            center + rot * Vec3::new(sx * half.x, sy * half.y, sz * half.z)
        };
        let p000 = corner(-1., -1., -1.);
        let p100 = corner(1., -1., -1.);
        let p110 = corner(1., 1., -1.);
        let p010 = corner(-1., 1., -1.);
        let p001 = corner(-1., -1., 1.);
        let p101 = corner(1., -1., 1.);
        let p111 = corner(1., 1., 1.);
        let p011 = corner(-1., 1., 1.);
        // Six outward-facing CCW faces
        self.add_quad(p001, p101, p111, p011, uv); // +Z
        self.add_quad(p100, p000, p010, p110, uv); // -Z
        self.add_quad(p101, p100, p110, p111, uv); // +X
        self.add_quad(p000, p001, p011, p010, uv); // -X
        self.add_quad(p011, p111, p110, p010, uv); // +Y
        self.add_quad(p000, p100, p101, p001, uv); // -Y
    }

    fn add_cylinder(
        &mut self,
        base: Vec3,
        top: Vec3,
        r_base: f32,
        r_top: f32,
        sides: u32,
        uv: Vec2,
    ) {
        let axis = (top - base).normalize_or(Vec3::Y);
        let ref_v = if axis.y.abs() > 0.92 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let u_dir = axis.cross(ref_v).normalize_or(Vec3::X);
        let v_dir = axis.cross(u_dir).normalize_or(Vec3::Z);
        let ring = |center: Vec3, r: f32, i: u32| {
            let (s, c) = (std::f32::consts::TAU * (i % sides) as f32 / sides as f32).sin_cos();
            center + (u_dir * c + v_dir * s) * r
        };
        for i in 0..sides {
            let b0 = ring(base, r_base, i);
            let b1 = ring(base, r_base, i + 1);
            let t1 = ring(top, r_top, i + 1);
            let t0 = ring(top, r_top, i);
            // Outward normal: check winding against radial direction
            let mid = (b0 + b1 + t0 + t1) * 0.25;
            let radial = mid - (base + top) * 0.5;
            if (b1 - b0).cross(t1 - b0).dot(radial) >= 0.0 {
                self.add_quad(b0, b1, t1, t0, uv);
            } else {
                self.add_quad(b1, b0, t0, t1, uv);
            }
        }
    }

    /// Broad, billowy Japanese cherry-blossom umbrella canopy dome.
    fn add_blossom_dome(&mut self, center: Vec3, rx: f32, ry: f32, rz: f32, u: f32) {
        const SIDES: u32 = 7;
        let tip = center + Vec3::Y * ry;
        let ring = |r_scale: f32, y_off: f32, i: u32| {
            let (s, c) = (std::f32::consts::TAU * (i % SIDES) as f32 / SIDES as f32).sin_cos();
            center + Vec3::new(c * rx * r_scale, y_off * ry, s * rz * r_scale)
        };
        let uv_top = Vec2::new(u, 0.12);
        let uv_mid = Vec2::new(u, 0.38);
        let uv_bot = Vec2::new(u, 0.62);
        for i in 0..SIDES {
            // Upper crown cap
            let u0 = ring(0.68, 0.56, i);
            let u1 = ring(0.68, 0.56, i + 1);
            let n_top = (u1 - u0).cross(tip - u0);
            let radial_top = (u0 + u1 + tip) / 3.0 - center;
            let start = self.positions.len() as u32;
            if n_top.dot(radial_top) >= 0.0 {
                let n = n_top.normalize_or(Vec3::Y);
                self.vertex(u0, n, uv_mid);
                self.vertex(u1, n, uv_mid);
                self.vertex(tip, n, uv_top);
            } else {
                let n = (-n_top).normalize_or(Vec3::Y);
                self.vertex(u1, n, uv_mid);
                self.vertex(u0, n, uv_mid);
                self.vertex(tip, n, uv_top);
            }
            self.indices.extend([start, start + 1, start + 2]);

            // Skirt down to underside overhang
            let m0 = ring(1.0, 0.0, i);
            let m1 = ring(1.0, 0.0, i + 1);
            let radial = (u0 + u1 + m0 + m1) * 0.25 - center;
            if (m1 - m0).cross(u1 - m0).dot(radial) >= 0.0 {
                self.add_quad(m0, m1, u1, u0, uv_mid);
            } else {
                self.add_quad(m1, m0, u0, u1, uv_mid);
            }

            // Soft darkened underside tuck
            let b0 = ring(0.55, -0.35, i);
            let b1 = ring(0.55, -0.35, i + 1);
            let radial_b = (m0 + m1 + b0 + b1) * 0.25 - center;
            if (b1 - b0).cross(m1 - b0).dot(radial_b) >= 0.0 {
                self.add_quad(b0, b1, m1, m0, uv_bot);
            } else {
                self.add_quad(b1, b0, m0, m1, uv_bot);
            }
        }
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

/// Sculptural Japanese cherry-blossom (sakura) groves lining the foothills and
/// moonlit shore: dark charcoal-ebony leaning trunks with multi-tiered pale
/// blush-to-crimson blossom canopies.
pub(super) fn sakura_forest(ground: &Ground, trace: bool) -> (Mesh, Image) {
    let basin = ground.basin;
    let mut mesh = Geometry::default();
    let mut seed = 88417u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.0
    };
    let bark_uv = Vec2::new(0.5, 0.90);
    for _ in 0..8400 {
        let distance = (1.13_f32.powi(2) + random() * 3.15).sqrt();
        let local = Vec2::from_angle(random() * std::f32::consts::TAU) * distance;
        let xz = local * basin.radius + basin.center.xz();
        let y = ground.height(xz);
        let stand = noise(local * 4.5) + 0.55 * noise(local * 11.5);
        let altitude = (y - basin.center.y) / basin.radius;
        let height = (0.022 + 0.036 * random()) * basin.radius;
        let tone = 0.12 + 0.76 * random();
        if altitude < 0.008 || altitude > 0.16 + 0.068 * stand || stand + 0.68 * random() < 0.22 {
            continue;
        }
        let root = height * 0.22;
        if [Vec2::X, Vec2::Y].into_iter().any(|axis| {
            let rise = ground.height(xz + root * axis) - ground.height(xz - root * axis);
            rise.abs() > root * 1.35
        }) {
            continue;
        }
        let base = Vec3::new(xz.x, y, xz.y) - Vec3::Y * height * 0.12;
        let lean_angle = random() * std::f32::consts::TAU;
        let lean_dir = Vec3::new(lean_angle.cos(), 0.0, lean_angle.sin());
        let crown_base = base + Vec3::Y * height * 0.52 + lean_dir * height * 0.12;
        // Gnarled charcoal trunk
        mesh.add_cylinder(base, crown_base, height * 0.068, height * 0.036, 5, bark_uv);
        // Three broad, billowy overlapping sakura blossom crowns
        let primary = crown_base + Vec3::Y * height * 0.16;
        mesh.add_blossom_dome(primary, height * 0.44, height * 0.24, height * 0.40, tone);
        let side_a = crown_base + lean_dir * height * 0.24 + Vec3::Y * height * 0.06;
        mesh.add_blossom_dome(
            side_a,
            height * 0.34,
            height * 0.19,
            height * 0.32,
            (tone + 0.18).min(0.92),
        );
        let perp = Vec3::new(-lean_dir.z, 0.0, lean_dir.x);
        let side_b =
            crown_base - lean_dir * height * 0.16 + perp * height * 0.22 + Vec3::Y * height * 0.10;
        mesh.add_blossom_dome(
            side_b,
            height * 0.31,
            height * 0.18,
            height * 0.30,
            (tone - 0.14).max(0.08),
        );
    }
    // 4x4 sakura palette: rows 0..2 = pale luminous sakura white-blush -> vivid cherry pink -> twilight rose,
    // row 3 = dark charcoal-ebony cherry bark.
    let palette: [u8; 4 * 4 * 4] = [
        // Row 0 (crown highlights - crisp pale cherry blossoms that catch moonlight)
        255, 238, 245, 255, 255, 214, 230, 255, 252, 182, 208, 255, 242, 142, 178, 255,
        // Row 1 (mid blossoms)
        255, 206, 224, 255, 248, 164, 196, 255, 232, 118, 160, 255, 204, 82, 130, 255,
        // Row 2 (shadowed underside petals)
        206, 118, 156, 255, 178, 86, 128, 255, 142, 60, 102, 255, 110, 42, 78, 255,
        // Row 3 (dark ebony sakura bark)
        44, 28, 36, 255, 56, 36, 44, 255, 38, 24, 32, 255, 50, 32, 40, 255,
    ];
    (mesh.finish(trace), albedo(4, palette.to_vec()))
}

/// Iconic Japanese lake Torii gate (Myōjin style) and flanking stone lanterns
/// (`tōrō`). Returns `(opaque_structure, palette_texture, emissive_lantern_cores)`.
pub(super) fn shrine(ground: &Ground, waterline: f32, trace: bool) -> (Mesh, Image, Mesh) {
    let basin = ground.basin;
    let mut structure = Geometry::default();
    let mut glow = Geometry::default();

    // 4x1 palette cells: 0 = shrine vermilion, 1 = obsidian lacquer, 2 = mossy granite, 3 = antique gold
    let uv_vermilion = Vec2::new(0.125, 0.5);
    let uv_lacquer = Vec2::new(0.375, 0.5);
    let uv_stone = Vec2::new(0.625, 0.5);
    let uv_gold = Vec2::new(0.875, 0.5);

    // Place the grand vermilion Torii gate in the moonlit lake bay on the right
    // side of the Horizon sightline (~175°), balancing the Blood Moon (~204°) on the left.
    let gate_angle = 175.0_f32.to_radians();
    let gate_dir = Vec2::new(gate_angle.sin(), gate_angle.cos());
    let gate_xz = basin.center.xz() + gate_dir * (basin.radius * 0.96);
    let gate_base_y = waterline.max(ground.height(gate_xz));
    let gate_floor = ground.height(gate_xz).min(waterline - basin.unit * 1.5);
    let h = (basin.radius * 0.25).max(basin.unit * 2.8);
    let w = h * 0.78;
    let pillar_r = h * 0.044;
    // Face the Torii gate cleanly toward the catalog center.
    let rot = Quat::from_rotation_y(gate_dir.x.atan2(gate_dir.y) + std::f32::consts::PI);
    let gate_origin = Vec3::new(gate_xz.x, gate_base_y, gate_xz.y);
    let to_world = |local: Vec3| gate_origin + rot * local;

    // Twin inward-canted vermilion pillars (hashira) + dark granite plinths (nemaki)
    for sign in [-1.0_f32, 1.0] {
        let base_x = sign * w * 0.5;
        let top_x = sign * w * 0.455;
        let plinth_top = Vec3::new(base_x, h * 0.14, 0.0);
        let plinth_bot = Vec3::new(base_x, gate_floor - gate_base_y, 0.0);
        structure.add_cylinder(
            to_world(plinth_bot),
            to_world(plinth_top),
            pillar_r * 1.48,
            pillar_r * 1.32,
            10,
            uv_stone,
        );
        let pillar_top = Vec3::new(top_x, h * 0.96, 0.0);
        structure.add_cylinder(
            to_world(plinth_top - Vec3::Y * h * 0.02),
            to_world(pillar_top),
            pillar_r * 1.05,
            pillar_r * 0.88,
            12,
            uv_vermilion,
        );
        // Black lacquer collar rings (daiwa) at pillar tops
        structure.add_cylinder(
            to_world(pillar_top - Vec3::Y * h * 0.045),
            to_world(pillar_top + Vec3::Y * h * 0.015),
            pillar_r * 1.12,
            pillar_r * 1.12,
            12,
            uv_lacquer,
        );
    }

    // Lower tie beam (nuki) with black wedges (kusabi)
    let nuki_y = h * 0.73;
    structure.add_box(
        to_world(Vec3::new(0.0, nuki_y, 0.0)),
        Vec3::new(w * 0.72, h * 0.036, pillar_r * 0.72),
        rot,
        uv_vermilion,
    );
    for sign in [-1.0_f32, 1.0] {
        structure.add_box(
            to_world(Vec3::new(sign * w * 0.47, nuki_y + h * 0.008, 0.0)),
            Vec3::new(pillar_r * 1.45, h * 0.048, pillar_r * 0.92),
            rot,
            uv_lacquer,
        );
    }

    // Center vertical strut (gakuzuka) + gold-framed shrine tablet (hengaku)
    let plaque_y = h * 0.84;
    structure.add_box(
        to_world(Vec3::new(0.0, plaque_y, 0.0)),
        Vec3::new(pillar_r * 0.85, h * 0.095, pillar_r * 0.70),
        rot,
        uv_vermilion,
    );
    structure.add_box(
        to_world(Vec3::new(0.0, plaque_y, pillar_r * 0.35)),
        Vec3::new(h * 0.068, h * 0.088, pillar_r * 0.45),
        rot,
        uv_gold,
    );
    structure.add_box(
        to_world(Vec3::new(0.0, plaque_y, pillar_r * 0.56)),
        Vec3::new(h * 0.052, h * 0.072, pillar_r * 0.30),
        rot,
        uv_lacquer,
    );

    // Sweeping curved upper lintel (shimaki vermilion + kasagi black-lacquer eaves with upturned sorimashi tips)
    let segs = 7i32;
    let half_span = w * 0.82;
    let seg_w = (2.0 * half_span) / segs as f32;
    for s in 0..segs {
        let t = (s as f32 + 0.5) / segs as f32 * 2.0 - 1.0; // [-1, 1]
        let x = t * half_span;
        // Graceful parabolic upward curve toward both wing tips
        let lift = h * 0.082 * t * t;
        let slope = (2.0 * h * 0.082 * t) / half_span;
        let tilt = Quat::from_rotation_z(slope.atan());
        let seg_rot = rot * tilt;
        // Vermilion lower lintel (shimaki)
        structure.add_box(
            to_world(Vec3::new(x, h * 0.945 + lift * 0.82, 0.0)),
            Vec3::new(seg_w * 0.56, h * 0.036, pillar_r * 1.12),
            seg_rot,
            uv_vermilion,
        );
        // Sweeping obsidian-lacquered roof cap (kasagi)
        structure.add_box(
            to_world(Vec3::new(x, h * 0.992 + lift, 0.0)),
            Vec3::new(seg_w * 0.58, h * 0.032, pillar_r * 1.52),
            seg_rot,
            uv_lacquer,
        );
    }

    // Glowing Japanese stone lanterns (tōrō) flanking the Torii gate and curving
    // along the moonlit shoreline.
    let lantern_h = (h * 0.24).max(basin.unit * 0.95);
    let mut lantern_spots = Vec::with_capacity(8);
    // Two water-standing lanterns framing the Torii gate
    for sign in [-1.0_f32, 1.0] {
        let pos = to_world(Vec3::new(sign * w * 1.02, 0.0, h * 0.36));
        lantern_spots.push((pos.xz(), waterline));
    }
    // Six shoreline lanterns curving gently across the moonlit bay
    for deg in [156.0_f32, 165.0, 185.0, 195.0, 213.0, 224.0] {
        let rad = deg.to_radians();
        let dir = Vec2::new(rad.sin(), rad.cos());
        let xz = basin.center.xz() + dir * (basin.radius * 1.12);
        let y = ground.height(xz).max(waterline + basin.unit * 0.04);
        lantern_spots.push((xz, y));
    }
    for (xz, base_y) in lantern_spots {
        let foot = ground.height(xz).min(base_y - lantern_h * 0.65);
        let r = lantern_h * 0.13;
        let p_bot = Vec3::new(xz.x, foot, xz.y);
        let p_mid = Vec3::new(xz.x, base_y + lantern_h * 0.52, xz.y);
        // Stone pedestal + pillar
        structure.add_cylinder(p_bot, p_mid, r * 1.45, r * 0.85, 6, uv_stone);
        // Firebox stone platform
        structure.add_box(
            Vec3::new(xz.x, base_y + lantern_h * 0.56, xz.y),
            Vec3::new(r * 1.55, lantern_h * 0.06, r * 1.55),
            Quat::IDENTITY,
            uv_stone,
        );
        // Warm glowing paper lantern core (shōji firebox)
        glow.add_box(
            Vec3::new(xz.x, base_y + lantern_h * 0.72, xz.y),
            Vec3::new(r * 1.08, lantern_h * 0.13, r * 1.08),
            Quat::IDENTITY,
            Vec2::splat(0.5),
        );
        // Corner frame posts around firebox
        for sx in [-1.0_f32, 1.0] {
            for sz in [-1.0_f32, 1.0] {
                structure.add_box(
                    Vec3::new(
                        xz.x + sx * r * 1.15,
                        base_y + lantern_h * 0.72,
                        xz.y + sz * r * 1.15,
                    ),
                    Vec3::new(r * 0.16, lantern_h * 0.14, r * 0.16),
                    Quat::IDENTITY,
                    uv_lacquer,
                );
            }
        }
        // Pagoda lantern roof (kasa) + jewel finial (hōju)
        structure.add_box(
            Vec3::new(xz.x, base_y + lantern_h * 0.89, xz.y),
            Vec3::new(r * 2.15, lantern_h * 0.065, r * 2.15),
            Quat::IDENTITY,
            uv_stone,
        );
        structure.add_box(
            Vec3::new(xz.x, base_y + lantern_h * 0.96, xz.y),
            Vec3::new(r * 1.35, lantern_h * 0.045, r * 1.35),
            Quat::IDENTITY,
            uv_stone,
        );
        structure.add_cylinder(
            Vec3::new(xz.x, base_y + lantern_h * 0.99, xz.y),
            Vec3::new(xz.x, base_y + lantern_h * 1.12, xz.y),
            r * 0.45,
            r * 0.06,
            6,
            uv_gold,
        );
    }

    // 4x4 palette (columns select vermilion / lacquer / stone / gold cleanly with linear filtering)
    let row: [u8; 16] = [
        214, 34, 28, 255, // vermilion
        26, 20, 30, 255, // obsidian lacquer
        74, 70, 82, 255, // mossy granite
        232, 182, 74, 255, // antique gold
    ];
    let mut palette = Vec::with_capacity(64);
    for _ in 0..4 {
        palette.extend_from_slice(&row);
    }
    (
        structure.finish(trace),
        albedo(4, palette),
        glow.finish(trace),
    )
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
            sakura_forest(&ground, true),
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
        let (shrine_mesh, shrine_img, glow_mesh) = shrine(&ground, -2.6, true);
        for mesh in [&shrine_mesh, &glow_mesh] {
            assert!(mesh.enable_raytracing);
            let Some(Indices::U32(indices)) = mesh.indices() else {
                panic!("missing shrine triangles");
            };
            assert!(!indices.is_empty() && indices.len() % 3 == 0);
            assert!(indices
                .iter()
                .all(|&ix| (ix as usize) < mesh.count_vertices()));
        }
        assert_eq!(
            shrine_img.data.as_ref().unwrap().len(),
            (shrine_img.width() * shrine_img.height() * 4) as usize
        );
    }
}
