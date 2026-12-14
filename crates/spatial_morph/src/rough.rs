//! The rough pass: which item goes in which slot.
//!
//! Swaps pairs of items and keeps the swaps that help. Gradient descent cannot
//! do this part: an item's color is fixed, so carrying it across the mosaic
//! makes every position in between worse. A swap jumps straight there.

use bevy_math::{Vec2, Vec3};

use crate::{
    color::{add, Lab, SOLVER_SIDE},
    fit::Fit,
    random::Random,
    raster::Cells,
    target::Target,
};

/// Sub-cells along each side of a slot that are matched separately, so an item
/// with an edge in it lands on an edge of the picture.
const PATCH_SIDE: usize = 4;
const PATCH_VALUES: usize = PATCH_SIDE * PATCH_SIDE * 3;
type Patch = [f32; PATCH_VALUES];

/// Weight of the average color over a neighbourhood, next to each slot's own
/// match. Viewed from where the mosaic resolves, neighbours blend, so a pair
/// whose errors cancel is better than its parts.
const BLEND_WEIGHT: f32 = 1.0;
/// How much crossing the whole mosaic costs, in squared color distance.
/// Small: it picks the nearer of two equally good slots.
const TRAVEL_WEIGHT: f32 = 0.004;
/// How far a target's lightness is bent towards the catalog's range.
const TONE_MATCH: f32 = 0.7;

pub struct Rough {
    patches: Vec<Patch>,
    means: Vec<Lab>,
    known: Vec<bool>,
    /// The picture under each slot, and the same with the catalog's tones.
    picture: Vec<Patch>,
    targets: Vec<Patch>,
    target_means: Vec<Lab>,
    /// Slots near each slot with their blending weight.
    neighbours: Vec<Vec<(u32, f32)>>,
    /// Color error blended over each slot's neighbourhood.
    blended: Vec<Lab>,
    /// Item in each slot.
    pub items: Vec<u32>,
    /// [`Self::own_cost`] of each slot with the item it has.
    own: Vec<f32>,
    places: Vec<Vec2>,
    starts: Vec<Vec2>,
    span: f32,
    tone: ToneCurve,
    random: Random,
}

fn patch_mean(patch: &Patch) -> Lab {
    let mut mean = [0.0; 3];
    for cell in patch.chunks_exact(3) {
        for channel in 0..3 {
            mean[channel] += cell[channel];
        }
    }
    mean.map(|value| value / (PATCH_SIDE * PATCH_SIDE) as f32)
}

fn patch_of(cells: &Cells) -> Patch {
    const STEP: usize = SOLVER_SIDE / PATCH_SIDE;
    let mut patch = [0.0; PATCH_VALUES];
    for (index, cell) in cells.iter().enumerate() {
        let (x, y) = (index % SOLVER_SIDE / STEP, index / SOLVER_SIDE / STEP);
        for channel in 0..3 {
            patch[(y * PATCH_SIDE + x) * 3 + channel] += cell[channel] / (STEP * STEP) as f32;
        }
    }
    patch
}

fn patch_distance(a: &Patch, b: &Patch) -> f32 {
    let mut lanes = [0.0f32; 8];
    for (a, b) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for lane in 0..8 {
            let difference = a[lane] - b[lane];
            lanes[lane] += difference * difference;
        }
    }
    lanes.iter().sum::<f32>() / (PATCH_SIDE * PATCH_SIDE) as f32
}

fn dot(a: Lab, b: Lab) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: Lab, b: Lab) -> Lab {
    std::array::from_fn(|channel| a[channel] - b[channel])
}

impl Rough {
    /// Starts from the fitted slots, knowing no item's colors.
    pub fn new(fit: &Fit, target: &Target, positions: &[Vec3]) -> Self {
        let count = fit.slots.len();
        let (crop_min, crop_max) = fit.crop;
        let picture: Vec<Patch> = fit
            .slots
            .iter()
            .map(|slot| {
                let mut patch = [0.0; PATCH_VALUES];
                let to_picture = |corner: Vec2| {
                    let fraction =
                        (corner * Vec2::new(1.0, -1.0) / fit.half_extent + Vec2::ONE) / 2.0;
                    crop_min + (crop_max - crop_min) * fraction
                };
                let top_left = slot.center + slot.half_extent * Vec2::new(-1.0, 1.0);
                let step = slot.half_extent * Vec2::new(2.0, -2.0) / PATCH_SIDE as f32;
                for y in 0..PATCH_SIDE {
                    for x in 0..PATCH_SIDE {
                        let corner = top_left + step * Vec2::new(x as f32, y as f32);
                        let lab = target.average(to_picture(corner), to_picture(corner + step));
                        patch[(y * PATCH_SIDE + x) * 3..][..3].copy_from_slice(&lab);
                    }
                }
                patch
            })
            .collect();
        Self {
            patches: vec![[0.0; PATCH_VALUES]; count],
            means: vec![[0.0; 3]; count],
            known: vec![false; count],
            targets: picture.clone(),
            target_means: picture.iter().map(patch_mean).collect(),
            picture,
            neighbours: neighbours(fit),
            blended: vec![[0.0; 3]; count],
            items: fit.items.clone(),
            own: vec![0.0; count],
            places: fit.slots.iter().map(|slot| slot.center).collect(),
            starts: positions
                .iter()
                .map(|position| {
                    // Where the item appeared, held to near the mosaic for
                    // items beside and behind the viewpoint.
                    let depth = position
                        .z
                        .max(0.1 * position.truncate().length())
                        .max(f32::EPSILON);
                    (position.truncate() / depth)
                        .clamp(-2.0 * fit.half_extent, 2.0 * fit.half_extent)
                })
                .collect(),
            span: 4.0 * fit.half_extent.length_squared(),
            tone: ToneCurve::default(),
            random: Random::seeded(1),
        }
    }

    /// Takes in the colors of items not known before. What the picture can
    /// look like depends on every item's colors, so its tones move too.
    pub fn learn<'a>(&mut self, colors: impl IntoIterator<Item = (usize, &'a Cells)>) {
        for (item, cells) in colors {
            self.patches[item] = patch_of(cells);
            self.means[item] = patch_mean(&self.patches[item]);
            self.known[item] = true;
        }
        self.tone = ToneCurve::between(
            self.picture
                .iter()
                .map(|patch| patch_mean(patch)[0])
                .collect(),
            self.means
                .iter()
                .zip(&self.known)
                .filter(|(_, &known)| known)
                .map(|(mean, _)| mean[0])
                .collect(),
        );
        for (patch, picture) in self.targets.iter_mut().zip(&self.picture) {
            for (cell, color) in patch.chunks_exact_mut(3).zip(picture.chunks_exact(3)) {
                cell.copy_from_slice(&self.tone.apply([color[0], color[1], color[2]]));
            }
        }
        self.target_means = self.targets.iter().map(patch_mean).collect();
        self.measure();
    }

    /// How the picture's lightness is bent towards the catalog's.
    pub fn tone(&self) -> &ToneCurve {
        &self.tone
    }

    fn error(&self, slot: usize, item: usize) -> Lab {
        if self.known[item] {
            sub(self.means[item], self.target_means[slot])
        } else {
            [0.0; 3]
        }
    }

    fn own_cost(&self, slot: usize, item: usize) -> f32 {
        let color = if self.known[item] {
            patch_distance(&self.patches[item], &self.targets[slot])
        } else {
            0.0
        };
        color + self.travel_cost(slot, item)
    }

    fn travel_cost(&self, slot: usize, item: usize) -> f32 {
        TRAVEL_WEIGHT * self.places[slot].distance_squared(self.starts[item]) / self.span
    }

    /// Recomputes what every slot costs on its own, and its blended error.
    fn measure(&mut self) {
        self.own = (0..self.items.len())
            .map(|slot| self.own_cost(slot, self.items[slot] as usize))
            .collect();
        let errors: Vec<Lab> = (0..self.items.len())
            .map(|slot| self.error(slot, self.items[slot] as usize))
            .collect();
        for (slot, blended) in self.blended.iter_mut().enumerate() {
            *blended = [0.0; 3];
            for &(other, weight) in &self.neighbours[slot] {
                add(blended, errors[other as usize], weight);
            }
        }
    }

    /// Mean cost per item: what the swaps reduce.
    pub fn cost(&self) -> f32 {
        let total: f64 = (0..self.items.len())
            .map(|slot| {
                let item = self.items[slot] as usize;
                let blend = dot(self.error(slot, item), self.blended[slot]);
                f64::from(self.own[slot] + BLEND_WEIGHT * blend)
            })
            .sum();
        (total / self.items.len().max(1) as f64) as f32
    }

    /// Tries `attempts` swaps. Returns how much they lowered [`Self::cost`].
    pub fn step(&mut self, attempts: usize) -> f32 {
        let count = self.items.len();
        let mut saved = 0.0f64;
        for _ in 0..attempts {
            let (a, b) = (self.random.below(count), self.random.below(count));
            if a != b {
                saved += f64::from(self.swap_if_better(a, b));
            }
        }
        (saved / count.max(1) as f64) as f32
    }

    /// Swaps the items of two slots if that lowers the cost, and returns by how
    /// much it did.
    fn swap_if_better(&mut self, a: usize, b: usize) -> f32 {
        let (item_a, item_b) = (self.items[a] as usize, self.items[b] as usize);
        let error_a = self.error(a, item_b);
        let error_b = self.error(b, item_a);
        let change_a = sub(error_a, self.error(a, item_a));
        let change_b = sub(error_b, self.error(b, item_b));
        let weight_between = |slot: usize, other: usize| {
            self.neighbours[slot]
                .iter()
                .find(|&&(near, _)| near as usize == other)
                .map_or(0.0, |&(_, weight)| weight)
        };
        let blend = 2.0 * dot(change_a, self.blended[a]) + 2.0 * dot(change_b, self.blended[b]);
        let before = self.own[a] + self.own[b];
        // The average of a patch is never farther from the target's average
        // than the patch is from the target, so most swaps are ruled out here
        // without reading either patch. The blending terms left out can only
        // add to the cost.
        let at_least = dot(error_a, error_a) + dot(error_b, error_b);
        if at_least + BLEND_WEIGHT * blend >= before {
            return 0.0;
        }
        let own_a = self.own_cost(a, item_b);
        let own_b = self.own_cost(b, item_a);
        let blend = blend
            + dot(change_a, change_a) * weight_between(a, a)
            + dot(change_b, change_b) * weight_between(b, b)
            + 2.0 * dot(change_a, change_b) * weight_between(a, b);
        let saved = before - own_a - own_b - BLEND_WEIGHT * blend;
        // Below rounding error, two slots could trade back and forth forever.
        if saved <= 1e-7 {
            return 0.0;
        }
        self.items.swap(a, b);
        self.own[a] = own_a;
        self.own[b] = own_b;
        for (slot, change) in [(a, change_a), (b, change_b)] {
            for &(other, weight) in &self.neighbours[slot] {
                add(&mut self.blended[other as usize], change, weight);
            }
        }
        saved
    }
}

/// Slots within two rows and columns of each slot, itself included, weighted by
/// a Gaussian of their distance in slots. Weights are symmetric.
fn neighbours(fit: &Fit) -> Vec<Vec<(u32, f32)>> {
    const REACH: f32 = 2.5;
    const FALLOFF: f32 = 1.2;
    let mut row_starts = vec![0];
    for &columns in &fit.rows {
        row_starts.push(row_starts.last().unwrap() + columns);
    }
    let cell = fit
        .slots
        .first()
        .map_or(Vec2::ONE, |slot| slot.half_extent * 2.0);
    let weight = |offset: Vec2| (-offset.length_squared() / (2.0 * FALLOFF * FALLOFF)).exp();
    let total: f32 = (-2..=2)
        .flat_map(|y| (-2..=2).map(move |x| Vec2::new(x as f32, y as f32)))
        .map(weight)
        .sum();
    let mut neighbours = Vec::with_capacity(fit.slots.len());
    for row in 0..fit.rows.len() {
        for slot in row_starts[row]..row_starts[row + 1] {
            let center = fit.slots[slot].center;
            let mut near = Vec::new();
            let near_rows = row.saturating_sub(2)..(row + 3).min(fit.rows.len());
            for (&start, &columns) in row_starts[near_rows.clone()]
                .iter()
                .zip(&fit.rows[near_rows])
            {
                let column = (center.x / fit.half_extent.x + 1.0) / 2.0 * columns as f32 - 0.5;
                let first = (column - REACH - 1.0).floor().max(0.0) as usize;
                let last = ((column + REACH + 1.0).ceil() as usize).min(columns - 1);
                for other in start + first..=start + last {
                    let offset = (fit.slots[other].center - center) / cell;
                    if offset.x.abs() < REACH {
                        near.push((other as u32, weight(offset) / total));
                    }
                }
            }
            neighbours.push(near);
        }
    }
    neighbours
}

/// Bends a target's lightness towards the catalog's. The mosaic always contains
/// every item, so its range of lightness is the catalog's whatever the order,
/// and a target outside that range would only flatten.
#[derive(Clone, Debug, Default)]
pub struct ToneCurve {
    want: Vec<f32>,
    have: Vec<f32>,
}

impl ToneCurve {
    fn between(mut want: Vec<f32>, mut have: Vec<f32>) -> Self {
        want.sort_by(f32::total_cmp);
        have.sort_by(f32::total_cmp);
        Self { want, have }
    }

    pub fn apply(&self, lab: Lab) -> Lab {
        if self.have.len() < 2 || self.want.is_empty() {
            return lab;
        }
        let rank = self.want.partition_point(|&value| value < lab[0]) as f32
            / self.want.len() as f32
            * (self.have.len() - 1) as f32;
        let low = rank as usize;
        let high = (low + 1).min(self.have.len() - 1);
        let matched = self.have[low] + (self.have[high] - self.have[low]) * rank.fract();
        [lab[0] + (matched - lab[0]) * TONE_MATCH, lab[1], lab[2]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        fit::{fit, Framing, View},
        testing::{scattered, stripes, thumbnail},
    };

    fn rough(count: usize, seed: u64) -> (Rough, Vec<Cells>, Random) {
        let mut noise = Random::seeded(seed);
        let (positions, half_extents) = scattered(count, &mut noise);
        let view = View {
            half_extent: Vec2::new(0.8, 0.5),
            near: 1.0,
        };
        let target = stripes(80, 50);
        let fit = fit(
            view,
            Framing::Fill,
            target.aspect(),
            &positions,
            &half_extents,
        );
        let cells = (0..count)
            .map(|_| thumbnail(&mut noise).solver_cells())
            .collect();
        (Rough::new(&fit, &target, &positions), cells, noise)
    }

    #[test]
    fn what_swaps_claim_to_save_is_what_the_cost_drops_by() {
        for seed in 0..12 {
            let (mut rough, cells, _) = rough(7 + seed as usize * 23, seed);
            // Not everything is known yet.
            let known = cells.iter().enumerate().filter(|(item, _)| item % 5 != 0);
            rough.learn(known);
            for _ in 0..4 {
                let before = rough.cost();
                let saved = rough.step(400);
                let kept = rough.cost();
                assert!(saved >= 0.0);
                assert!(
                    (before - saved - kept).abs() < 2e-4,
                    "{before} {saved} {kept}"
                );
                // And the running sums are those a fresh start would find.
                rough.measure();
                assert!((rough.cost() - kept).abs() < 2e-4);
            }
            let mut items = rough.items.clone();
            items.sort_unstable();
            assert!(items.iter().copied().eq(0..cells.len() as u32));
        }
    }

    #[test]
    fn the_quick_rejection_only_rejects_swaps_that_do_not_help() {
        let (mut rough, cells, mut noise) = rough(90, 3);
        rough.learn(cells.iter().enumerate());
        for _ in 0..3000 {
            let a = (noise.fraction() * 90.0) as usize;
            let b = (noise.fraction() * 90.0) as usize;
            if a == b {
                continue;
            }
            let before = rough.cost();
            let items = rough.items.clone();
            if rough.swap_if_better(a, b) == 0.0 {
                assert_eq!(rough.items, items);
                rough.items.swap(a, b);
                rough.measure();
                assert!(rough.cost() > before - 1e-5);
                rough.items.swap(a, b);
                rough.measure();
            }
        }
    }
}
