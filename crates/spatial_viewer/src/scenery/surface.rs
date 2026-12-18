//! The world under the catalog. Physics samples the same triangles we draw,
//! and the same wave coefficients we send to the water shader.

use bevy::prelude::*;
use spatial_geometry::Bounds3;
use spatial_viewer_ui::scenery::ScenerySettings;

use super::relief::{self, EXTENT, GRID};

pub(super) const MAX_RIPPLES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Basin {
    pub center: Vec3,
    pub radius: f32,
    pub unit: f32,
    pub layout_radius: f32,
    row_axis: Vec3,
    middle_row: f32,
    min_y: f32,
    tower_scale: f32,
}

impl Basin {
    pub fn new(bounds: Bounds3, unit: f32) -> Self {
        let span = bounds.maximum - bounds.minimum;
        let narrow_x = span.x < 0.5 * unit;
        let narrow_z = span.z < 0.5 * unit;
        let footprint_max = span.x.max(span.z);
        // On a 2D vertical wall every row would share the same waterline; give
        // those rows moorings along the unused horizontal axis. On a genuinely
        // narrow, tall 1D needle or 3D tower (`height > footprint`), fan layers
        // radially outward in a Vogel spiral so every element gets an
        // unobstructed landing spot without scattering ordinary wide 3D clouds.
        let (row_axis, spreads_tower) = if span.y < 0.5 * unit {
            (Vec3::ZERO, false)
        } else if narrow_x && narrow_z {
            (Vec3::ZERO, true)
        } else if narrow_z {
            (Vec3::Z, false)
        } else if narrow_x {
            (Vec3::X, false)
        } else if span.y >= 2.0 * unit && footprint_max <= span.y * 0.65 {
            (Vec3::ZERO, true)
        } else {
            (Vec3::ZERO, false)
        };
        let footprint_cols = (((span.x / unit).max(0.0) + 1.0) * ((span.z / unit).max(0.0) + 1.0))
            .min(64.0)
            .sqrt();
        let tower_scale = if spreads_tower {
            unit * 1.15 * footprint_cols.max(1.0)
        } else {
            0.0
        };
        let tower_spread = if spreads_tower {
            let max_layers = (span.y / unit.max(1e-3)).max(0.0);
            (span.xz().length() * 0.5 + 1.1 * unit) + max_layers.sqrt() * tower_scale
        } else {
            0.0
        };
        let layout_radius = ((span + row_axis * span.y).xz().length() * 0.5).max(tower_spread);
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
            min_y: bounds.minimum.y,
            tower_scale,
        }
    }

    pub fn mooring(self, anchor: Vec3, id: usize) -> Vec3 {
        if self.row_axis != Vec3::ZERO {
            return anchor + self.row_axis * (anchor.y - self.middle_row);
        }
        if self.tower_scale > 0.0 {
            let height = (anchor.y - self.min_y).max(0.0);
            if height > 0.25 * self.unit {
                let layers = height / self.unit.max(1e-3);
                // Vogel phyllotaxis spiral around the tower base guarantees
                // every stacked level gets a unique, non-overlapping mooring.
                let base_r = (anchor.xz() - self.center.xz()).length() + 0.9 * self.unit;
                let r = base_r + layers.sqrt() * self.tower_scale;
                let angle = (id as f32) * 2.399_963;
                let dir = Vec2::from_angle(angle);
                return Vec3::new(
                    self.center.x + dir.x * r,
                    anchor.y,
                    self.center.z + dir.y * r,
                );
            }
        }
        anchor
    }

    pub fn spreads_rows(self, settings: &ScenerySettings) -> bool {
        let wall_on_water = self.row_axis != Vec3::ZERO && settings.water;
        let narrow_tower = self.tower_scale > 0.0;
        (wall_on_water || narrow_tower)
            && settings.physics
            && settings.collisions
            && settings.gravity > 0.
    }

    pub fn waterline(self, settings: &ScenerySettings) -> f32 {
        self.center.y + settings.tide * self.unit
    }

    pub fn extent(self) -> f32 {
        EXTENT * self.radius
    }
}

/// The center stays flat enough for every picture to land on dry ground.
pub(super) struct Ground {
    pub basin: Basin,
    pub wet: bool,
    heights: Vec<f32>,
}

impl Ground {
    pub fn new(basin: Basin, wet: bool) -> Self {
        let depth = if wet { basin.unit } else { 0. };
        let heights = relief::samples()
            .iter()
            .map(|sample| basin.center.y + basin.radius * sample.elevation + depth * sample.bed)
            .collect();
        Self {
            basin,
            wet,
            heights,
        }
    }

    pub fn vertex(&self, column: usize, row: usize) -> Vec3 {
        let xz = self.basin.center.xz() + relief::position(column, row) * self.basin.radius;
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

#[derive(Default)]
pub(super) struct Waves {
    /// Wave vector, amplitude and angular frequency in billboard units.
    pub swell: [Vec4; 3],
    /// Center, age in seconds, and initial amplitude in billboard units.
    pub rings: [Vec4; MAX_RIPPLES],
    next: usize,
    pub time: f32,
    /// The moment the swell stands still at, from `--scenery-time`. Kept
    /// here because the solver advances the waves without access to it.
    held: Option<f32>,
}

impl Waves {
    pub fn set_amplitude(&mut self, amount: f32) {
        self.swell = [
            Vec4::new(1.85, 0.73, 0.068 * amount, 1.67),
            Vec4::new(-0.96, 2.6, 0.032 * amount, 2.15),
            Vec4::new(3.5, -2.1, 0.014 * amount, 2.9),
        ];
    }

    /// Holds the swell at `at` seconds, or lets it run again with `None`.
    /// Ripples still spread and fade.
    pub fn hold(&mut self, at: Option<f32>) {
        self.held = at;
        if let Some(at) = at {
            self.time = at;
        }
    }

    pub fn advance(&mut self, dt: f32) {
        self.time = self.held.unwrap_or(self.time + dt);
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
    fn a_held_swell_stands_still_while_ripples_still_spread() {
        let mut waves = Waves::default();
        waves.set_amplitude(1.0);
        waves.advance(2.0);
        waves.hold(Some(7.5));
        let still = waves.height(Vec2::new(0.4, -1.3));
        // Far enough that it adds nothing where the swell is measured.
        waves.ripple(Vec2::splat(50.0), 0.3);
        waves.advance(1.0);
        waves.advance(0.5);
        assert_eq!(waves.time, 7.5);
        assert_eq!(waves.rings[0].z, 1.5);
        assert_eq!(waves.height(Vec2::new(0.4, -1.3)), still);
        waves.hold(None);
        waves.advance(0.5);
        assert_eq!(waves.time, 8.0);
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

    #[test]
    fn ordinary_3d_cloud_keeps_compact_basin_and_anchor_mooring() {
        let unit = 4.68;
        // 100x100x100 wide 3D cloud (e.g. UMAP/t-SNE embedding) must NOT trigger
        // narrow-tower radial spiral scattering or balloon the basin radius.
        let cloud = Basin::new(bounds_of([Vec3::splat(-50.0), Vec3::splat(50.0)]), unit);
        assert!(
            cloud.radius < 110.0,
            "3D cloud basin ballooned to {}",
            cloud.radius
        );
        let sample = Vec3::new(12.0, 28.0, -18.0);
        assert_eq!(cloud.mooring(sample, 42), sample);

        // By contrast, a genuinely narrow tall 3D tower still gets spiral spread.
        let tower = Basin::new(
            bounds_of([Vec3::ZERO, Vec3::new(unit, unit * 80.0, unit)]),
            unit,
        );
        assert_ne!(
            tower.mooring(Vec3::new(0.0, unit * 20.0, 0.0), 42),
            Vec3::new(0.0, unit * 20.0, 0.0)
        );
    }
}
