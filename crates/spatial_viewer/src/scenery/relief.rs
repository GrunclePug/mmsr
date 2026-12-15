//! A height field shared by the ray-traced and raster landscapes, the shore
//! texture and the physics floor. Distances here are in basin radii.

use bevy::prelude::*;

pub(super) const GRID: usize = 448;
pub(super) const EXTENT: f32 = 3.6;

pub(super) fn position(x: usize, z: usize) -> Vec2 {
    (Vec2::new(x as f32, z as f32) * (2.0 / GRID as f32) - Vec2::ONE) * EXTENT
}

/// The mountains scale with the lake, while its depth stays in picture
/// widths. Generate the two fields once, even as streaming changes the bounds.
pub(super) struct Relief {
    pub elevation: f32,
    pub bed: f32,
}

pub(super) fn samples() -> &'static [Relief] {
    static MAP: std::sync::OnceLock<Vec<Relief>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        // Summit bearing, distance, height and spread along the range.
        // Leave low passes to the west and northeast to catch the setting sun.
        let summits = [
            (2., 2.7, 0.69, 0.68),
            (21., 2.9, 0.88, 0.55),
            (34., 2.6, 0.54, 0.75),
            (78., 2.8, 0.75, 0.88),
            (92., 3.1, 0.66, 0.55),
            (117., 2.6, 0.92, 0.76),
            (129., 2.9, 0.57, 0.61),
            (151., 2.75, 0.67, 0.56),
            (172., 2.95, 0.90, 0.74),
            (184., 2.78, 0.58, 0.52),
            (195., 2.62, 0.48, 0.77),
            (218., 2.92, 0.86, 0.72),
            (227., 2.63, 0.56, 0.74),
            (236., 2.84, 0.42, 0.94),
            (263., 2.78, 0.87, 0.79),
            (282., 2.64, 0.68, 0.55),
            (306., 3.05, 0.74, 0.52),
            (318., 2.65, 0.78, 0.91),
            (344., 2.83, 0.55, 0.63),
        ]
        .map(|(angle, radius, height, slope): (f32, _, _, _)| {
            let (x, z) = angle.to_radians().sin_cos();
            (Vec2::new(x, z), radius, height, slope)
        });
        // Two glacial valleys open the low-angle sightlines all the way
        // down to the water. Their depth tapers off along the valley walls.
        let valleys = [(246.5_f32, 0.57), (207., 0.27)].map(|(angle, depth)| {
            let (x, z) = angle.to_radians().sin_cos();
            (Vec2::new(x, z), depth)
        });
        let mut map = Vec::with_capacity((GRID + 1).pow(2));
        for z in 0..=GRID {
            for x in 0..=GRID {
                let p = position(x, z);
                let coast = p.length() + 0.18 * noise(p * 2.1) + 0.08 * noise(p * 6.1);
                let bed = -1.9 * (1.0 - smooth(0.8, 1.55, coast));
                // Reserve the catalog footprint plus a full cell diagonal.
                // Even the last dry row then samples a horizontal triangle.
                let hills = smooth(1.03, 1.22, p.length())
                    * smooth(1.12, 1.84, coast)
                    * (0.094
                        + 0.074 * noise(p * 1.7)
                        + 0.032 * noise(p * 4.2)
                        + 0.01 * noise(p * 9.0));
                // Bend the underlying ridgelines at successively smaller scales.
                // Stretch the exposed ribs downhill, toward the basin.
                let warp = |v| Vec2::new(noise(v), noise(v + Vec2::new(34.7, 72.3)));
                let q = p + 0.19 * warp(p * 1.4) + 0.076 * warp(p * 3.8) + 0.024 * warp(p * 9.1);
                let mut ridge = 0.0_f32;
                for (axis, radius, height, slope) in summits {
                    let across = (q.dot(axis) - radius) * 0.96;
                    let along = q.perp_dot(axis) * slope;
                    ridge = ridge.max(height - (across * across + along * along).sqrt());
                }
                let ribs = q * 0.36 + q.normalize_or_zero() * 1.65;
                let fold = |scale| 0.38 - noise(ribs * scale).abs();
                let rock =
                    0.16 * fold(4.1) + 0.081 * fold(8.3) + 0.052 * fold(16.9) + 0.031 * fold(32.2);
                let mut elevation =
                    hills.max(0.0) + smooth(1.58, 2.24, coast) * (ridge + rock).max(0.);
                let valley_point = p.lerp(q, 0.11);
                for (axis, depth) in valleys {
                    let nearest = axis * valley_point.dot(axis).max(0.);
                    let offset = valley_point.distance(nearest);
                    elevation *= 1. - depth * (1. - smooth(0.10, 0.59, offset));
                }
                map.push(Relief { elevation, bed });
            }
        }
        erode(&mut map);
        map
    })
}

/// Distribute runoff from high to low ground before cutting the gullies.
/// Steep paths collect water from their neighbours. Widen those channels
/// over the adjacent slopes to keep single-vertex trenches off the skyline.
fn erode(map: &mut [Relief]) {
    let stride = GRID + 1;
    let mut slopes = (stride..map.len() - stride)
        .filter(|i| i % stride != 0 && i % stride != GRID && map[*i].elevation > 0.1)
        .collect::<Vec<_>>();
    slopes.sort_unstable_by(|a, b| map[*b].elevation.total_cmp(&map[*a].elevation));
    let mut water = vec![1.0_f32; map.len()];
    let mut cuts = vec![0.0; map.len()];
    for &i in &slopes {
        let height = map[i].elevation;
        let adjacent = [
            i - stride - 1,
            i - stride,
            i - stride + 1,
            i - 1,
            i + 1,
            i + stride - 1,
            i + stride,
            i + stride + 1,
        ];
        let weights = adjacent.map(|j| {
            let fall = (height - map[j].elevation).max(0.);
            let length = if i.abs_diff(j) == 1 || i.abs_diff(j) == stride {
                1.
            } else {
                std::f32::consts::SQRT_2
            };
            (fall / length).powi(4)
        });
        let sum: f32 = weights.iter().sum();
        if sum > 0. {
            for (j, weight) in adjacent.into_iter().zip(weights) {
                water[j] += water[i] * (weight / sum);
            }
        }
        let cut = (water[i] - 1.) / (water[i] + 9.) * 0.061 * smooth(0.11, 0.32, height);
        cuts[i] += 0.46 * cut;
        for j in adjacent {
            cuts[j] += 0.0675 * cut;
        }
    }
    for (sample, cut) in map.iter_mut().zip(cuts) {
        sample.elevation = (sample.elevation - cut).max(0.);
    }
}

pub(super) fn smooth(start: f32, end: f32, x: f32) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valley_stays_level_under_the_catalog_and_the_high_range_has_broad_shoulders() {
        let field = samples();
        let mut shoulders = 0;
        let mut summits = 0;
        for (i, point) in field.iter().enumerate() {
            let p = position(i % (GRID + 1), i / (GRID + 1));
            assert!((0.0..1.5).contains(&point.elevation));
            assert!((-1.9..=0.).contains(&point.bed));
            if p.length() <= 1.0 {
                assert_eq!(point.elevation, 0., "hill in the catalog at {p:?}");
                assert!(point.bed < 0.);
            }
            shoulders += usize::from(point.elevation > 0.44);
            summits += usize::from(point.elevation > 0.75);
        }
        assert!(shoulders > field.len() / 20);
        assert!(summits > field.len() / 200);
    }
}
