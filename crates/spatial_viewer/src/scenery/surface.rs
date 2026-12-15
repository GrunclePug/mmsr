//! The world under the catalog. Physics samples the same triangles we draw,
//! and the same wave coefficients we send to the water shader.

use bevy::prelude::*;
use spatial_geometry::Bounds3;
use spatial_viewer_ui::scenery::ScenerySettings;

pub(super) const GRID: usize = 160;
pub(super) const MAX_RIPPLES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Basin {
    pub center: Vec3,
    pub radius: f32,
    pub unit: f32,
    pub layout_radius: f32,
    row_axis: Vec3,
    middle_row: f32,
}

impl Basin {
    pub fn new(bounds: Bounds3, unit: f32) -> Self {
        let span = bounds.maximum - bounds.minimum;
        // On a vertical wall every row would share the same waterline.
        // Give those rows moorings along the unused horizontal axis.
        let row_axis = if span.y < 0.5 * unit {
            Vec3::ZERO
        } else if span.z < 0.5 * unit {
            Vec3::Z
        } else if span.x < 0.5 * unit {
            Vec3::X
        } else {
            Vec3::ZERO
        };
        let layout_radius = (span + row_axis * span.y).xz().length() * 0.5;
        Self {
            center: Vec3::new(
                bounds.center.x,
                bounds.minimum.y - 0.65 * unit,
                bounds.center.z,
            ),
            radius: (layout_radius + unit * 4.0).max(8.0 * unit),
            unit,
            layout_radius,
            row_axis,
            middle_row: bounds.center.y,
        }
    }

    pub fn mooring(self, anchor: Vec3) -> Vec3 {
        anchor + self.row_axis * (anchor.y - self.middle_row)
    }

    pub fn spreads_rows(self, settings: &ScenerySettings) -> bool {
        self.row_axis != Vec3::ZERO
            && settings.physics
            && settings.water
            && settings.collisions
            && settings.gravity > 0.
    }

    pub fn waterline(self, settings: &ScenerySettings) -> f32 {
        self.center.y + settings.tide * self.unit
    }

    pub fn extent(self) -> f32 {
        3.6 * self.radius
    }
}

/// A low shore inside a ring of ridges. The center stays flat enough for
/// every item to be visible when it lands on dry ground.
pub(super) struct Ground {
    pub basin: Basin,
    pub wet: bool,
    heights: Vec<f32>,
}

impl Ground {
    pub fn new(basin: Basin, wet: bool) -> Self {
        let mut heights = Vec::with_capacity((GRID + 1).pow(2));
        for row in 0..=GRID {
            for column in 0..=GRID {
                let uv = Vec2::new(column as f32, row as f32) / GRID as f32;
                let p = (2.0 * uv - Vec2::ONE) * (basin.extent() / basin.radius);
                let coast = p.length() + 0.18 * noise(p * 2.1) + 0.08 * noise(p * 6.1);
                let ridge = |f: f32| 1.0 - noise(p * f).abs();
                let rock = (0.58 * ridge(1.9)
                    + 0.24 * ridge(4.2)
                    + 0.12 * ridge(8.5)
                    + 0.06 * ridge(17.0))
                .powi(3);
                let foothills = smooth(1.12, 1.85, coast);
                let peaks = smooth(1.6, 2.9, coast);
                // Keep an opening to the horizon along the initial sightline.
                let valley = smooth(0.05, 0.95, (p.x - p.y).abs()) * 0.75 + 0.25;
                let height =
                    (0.018 + 0.13 * rock) * foothills + (0.055 + 0.53 * rock) * peaks * valley;
                let bed = if wet {
                    -1.9 * (1.0 - smooth(0.8, 1.55, coast))
                } else {
                    0.0
                };
                heights.push(basin.center.y + basin.radius * height + basin.unit * bed);
            }
        }
        Self {
            basin,
            wet,
            heights,
        }
    }

    pub fn vertex(&self, column: usize, row: usize) -> Vec3 {
        let local = (Vec2::new(column as f32, row as f32) * (2.0 / GRID as f32) - Vec2::ONE)
            * self.basin.extent();
        let xz = self.basin.center.xz() + local;
        Vec3::new(xz.x, self.heights[row * (GRID + 1) + column], xz.y)
    }

    pub fn height(&self, xz: Vec2) -> f32 {
        let uv = (xz - self.basin.center.xz()) / (2.0 * self.basin.extent()) + Vec2::splat(0.5);
        let pos = uv.clamp(Vec2::ZERO, Vec2::ONE) * GRID as f32;
        let cell = pos.as_uvec2().min(UVec2::splat(GRID as u32 - 1));
        let f = pos - cell.as_vec2();
        let stride = GRID + 1;
        let i = cell.y as usize * stride + cell.x as usize;
        let h = &self.heights[i..];
        // Each quad is split on the upper-right / lower-left diagonal.
        if f.x + f.y <= 1.0 {
            h[0] + (h[1] - h[0]) * f.x + (h[stride] - h[0]) * f.y
        } else {
            let b = h[stride + 1];
            b + (h[stride] - b) * (1.0 - f.x) + (h[1] - b) * (1.0 - f.y)
        }
    }
}

fn smooth(start: f32, end: f32, x: f32) -> f32 {
    let t = ((x - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn noise(point: Vec2) -> f32 {
    let hash = |cell: Vec2| {
        let mut n = (cell.x as i32 as u32).wrapping_mul(0x9e3779b9)
            ^ (cell.y as i32 as u32).wrapping_mul(0x85ebca6b);
        n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
        n = (n ^ (n >> 15)).wrapping_mul(0x846ca68b);
        ((n ^ (n >> 16)) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let i = point.floor();
    let f = point - i;
    let w = f * f * (Vec2::splat(3.0) - f * 2.0);
    let lo = hash(i).lerp(hash(i + Vec2::X), w.x);
    let hi = hash(i + Vec2::Y).lerp(hash(i + Vec2::ONE), w.x);
    lo.lerp(hi, w.y)
}

#[derive(Default)]
pub(super) struct Waves {
    /// Wave vector, amplitude and angular frequency in billboard units.
    pub swell: [Vec4; 3],
    /// Center, age in seconds, and initial amplitude in billboard units.
    pub rings: [Vec4; MAX_RIPPLES],
    next: usize,
    pub time: f32,
}

impl Waves {
    pub fn set_amplitude(&mut self, amount: f32) {
        self.swell = [
            Vec4::new(1.85, 0.73, 0.068 * amount, 1.67),
            Vec4::new(-0.96, 2.6, 0.032 * amount, 2.15),
            Vec4::new(3.5, -2.1, 0.014 * amount, 2.9),
        ];
    }

    pub fn advance(&mut self, dt: f32) {
        self.time += dt;
        for ring in self.rings.iter_mut().filter(|ring| ring.w != 0.0) {
            ring.z += dt;
            if ring.z >= 4.0 {
                *ring = Vec4::ZERO;
            }
        }
    }

    pub fn ripple(&mut self, at: Vec2, amplitude: f32) {
        self.rings[self.next] = Vec4::new(at.x, at.y, 0.0, amplitude);
        self.next = (self.next + 1) % MAX_RIPPLES;
    }

    /// Displacement at a point in billboard widths relative to the basin.
    pub fn height(&self, p: Vec2) -> f32 {
        let mut h = 0.0;
        for wave in self.swell {
            h += wave.z * (p.dot(wave.xy()) - self.time * wave.w).sin();
        }
        for ring in self.rings.iter().filter(|r| r.w != 0.0) {
            let front = p.distance(ring.xy()) - 2.4 * ring.z;
            h += ring.w * (8.0 * front).cos() * (-3.0 * front * front - 1.3 * ring.z).exp();
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_geometry::bounds_of;

    #[test]
    fn floor_is_the_rendered_triangle_even_at_the_last_cell() {
        let basin = Basin::new(bounds_of([Vec3::new(-4.0, 3.0, 7.0)]), 4.0);
        let ground = Ground::new(basin, true);
        for (x, z) in [(0, 0), (GRID - 1, GRID - 1), (112, 52)] {
            let a = ground.vertex(x, z);
            let b = ground.vertex(x + 1, z);
            let c = ground.vertex(x, z + 1);
            let d = ground.vertex(x + 1, z + 1);
            for point in [a, d, (a + b + c) / 3.0, (c + b + d) / 3.0] {
                assert!((ground.height(point.xz()) - point.y).abs() < 0.001);
            }
        }
        assert!(ground.height(basin.center.xz()) < basin.center.y);
        assert_eq!(
            Ground::new(basin, false).height(basin.center.xz()),
            basin.center.y
        );
    }

    #[test]
    fn ripple_moves_outward_and_dies_even_with_the_wind_off() {
        let mut waves = Waves::default();
        waves.ripple(Vec2::ZERO, 0.3);
        assert_eq!(waves.height(Vec2::ZERO), 0.3);
        waves.advance(1.0);
        assert!(waves.height(Vec2::X * 2.4) > 0.06);
        assert!(waves.height(Vec2::ZERO).abs() < 1e-6);
        waves.advance(3.0);
        assert_eq!(waves.height(Vec2::X * 9.6), 0.0);
    }
}
