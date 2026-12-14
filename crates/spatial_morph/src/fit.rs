//! Fitting the whole catalog on screen without looking at any picture.
//!
//! This is the deterministic half of a morph: every item gets a place on
//! screen and a depth, in closed form. Depths keep the order the items already
//! had from the viewpoint, so nothing passes through anything else on the way.

use bevy_math::{Vec2, Vec3};

/// Combined area of the items over the area they fill. Items have different
/// shapes, so a cover without overlap would leave gaps.
const COVERAGE: f32 = 1.5;
/// Nearest and farthest item, as a fraction of the middle depth either side.
const DEPTH_SPREAD: f32 = 0.12;

/// What the viewpoint sees: a pinhole camera looking along `+z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Half the view's width and height at a distance of one.
    pub half_extent: Vec2,
    /// Closest distance an item may be placed at.
    pub near: f32,
}

/// How a picture of another shape than the screen is framed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Framing {
    /// The whole picture, as large as the screen allows.
    #[default]
    Whole,
    /// The whole screen, cropping what does not fit.
    Fill,
}

/// A place on screen for one item. Positions are offsets from the middle of
/// the view at a distance of one, `y` up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slot {
    pub center: Vec2,
    pub half_extent: Vec2,
}

#[derive(Clone, Debug)]
pub struct Fit {
    /// Half the size of the mosaic on screen.
    pub half_extent: Vec2,
    /// Part of the target picture shown, as fractions from its top left.
    pub crop: (Vec2, Vec2),
    pub slots: Vec<Slot>,
    /// Slots per row, top to bottom.
    pub rows: Vec<usize>,
    /// The item each slot starts with.
    pub items: Vec<u32>,
    /// Depth of each item, in item order.
    pub depths: Vec<f32>,
    /// Items from the nearest to the farthest.
    pub by_depth: Vec<u32>,
}

impl Fit {
    /// Size of a typical slot.
    pub fn slot(&self) -> Vec2 {
        self.slots
            .first()
            .map_or(Vec2::ONE, |slot| slot.half_extent * 2.0)
    }
}

/// Fits items at `positions` (view space: `x` right, `y` up, `z` forward) of
/// half size `half_extents` over a picture `aspect` wide for its height.
pub fn fit(
    view: View,
    framing: Framing,
    aspect: f32,
    positions: &[Vec3],
    half_extents: &[Vec2],
) -> Fit {
    assert_eq!(positions.len(), half_extents.len());
    let count = positions.len();
    let (half_extent, crop) = frame(view.half_extent, framing, aspect);

    let item_aspect = mean_aspect(half_extents);
    let (slots, rows) = slots(half_extent, item_aspect, count);

    let item_area: f32 = half_extents.iter().map(|half| 4.0 * half.x * half.y).sum();
    let screen_area = 4.0 * half_extent.x * half_extent.y;
    let depth = (item_area / (COVERAGE * screen_area)).sqrt();
    // Slots for a few items can be of quite another shape than the items.
    let typical_item =
        (item_area / count as f32 / item_aspect).sqrt() * 0.5 * Vec2::new(item_aspect, 1.0);
    let widest_slot = slots
        .iter()
        .fold(Vec2::ZERO, |widest, slot| widest.max(slot.half_extent));
    let covering = (typical_item / widest_slot).min_element() / (1.0 + DEPTH_SPREAD);
    let depth = depth.min(covering).max(view.near / (1.0 - DEPTH_SPREAD));

    let mut by_depth: Vec<u32> = (0..count as u32).collect();
    by_depth.sort_by(|&a, &b| {
        positions[a as usize]
            .z
            .total_cmp(&positions[b as usize].z)
            .then(a.cmp(&b))
    });
    let mut depths = vec![depth; count];
    for (rank, &item) in by_depth.iter().enumerate() {
        let across = (rank as f32 + 0.5) / count as f32 * 2.0 - 1.0;
        depths[item as usize] = depth * (1.0 + DEPTH_SPREAD * across);
    }

    Fit {
        half_extent,
        crop,
        items: nearest_places(positions, &rows),
        slots,
        rows,
        depths,
        by_depth,
    }
}

/// Size of the mosaic on screen, and the part of the picture it shows.
fn frame(screen: Vec2, framing: Framing, aspect: f32) -> (Vec2, (Vec2, Vec2)) {
    let screen_aspect = screen.x / screen.y;
    match framing {
        Framing::Whole => (
            if aspect > screen_aspect {
                Vec2::new(screen.x, screen.x / aspect)
            } else {
                Vec2::new(screen.y * aspect, screen.y)
            },
            (Vec2::ZERO, Vec2::ONE),
        ),
        Framing::Fill => {
            let kept = if aspect > screen_aspect {
                Vec2::new(screen_aspect / aspect, 1.0)
            } else {
                Vec2::new(1.0, aspect / screen_aspect)
            };
            (screen, ((Vec2::ONE - kept) / 2.0, (Vec2::ONE + kept) / 2.0))
        }
    }
}

/// Typical width of an item for its height: the geometric mean, which does not
/// favour wide items over tall ones.
fn mean_aspect(half_extents: &[Vec2]) -> f32 {
    if half_extents.is_empty() {
        return 1.0;
    }
    let sum: f32 = half_extents.iter().map(|half| (half.x / half.y).ln()).sum();
    (sum / half_extents.len() as f32).exp()
}

/// Fills a rectangle with exactly `count` slots in full rows.
fn slots(half_extent: Vec2, item_aspect: f32, count: usize) -> (Vec<Slot>, Vec<usize>) {
    if count == 0 {
        return (Vec::new(), Vec::new());
    }
    let row_count = (count as f32 * item_aspect * half_extent.y / half_extent.x)
        .sqrt()
        .round()
        .clamp(1.0, count as f32) as usize;
    let mut slots = Vec::with_capacity(count);
    let mut rows = Vec::with_capacity(row_count);
    let half_height = half_extent.y / row_count as f32;
    for row in 0..row_count {
        let columns = (row + 1) * count / row_count - row * count / row_count;
        let half_width = half_extent.x / columns as f32;
        rows.push(columns);
        slots.extend((0..columns).map(|column| Slot {
            center: Vec2::new(
                (2 * column + 1) as f32 * half_width - half_extent.x,
                half_extent.y - (2 * row + 1) as f32 * half_height,
            ),
            half_extent: Vec2::new(half_width, half_height),
        }));
    }
    (slots, rows)
}

/// Deals items into rows by how high they appear, then along each row by how
/// far right they appear, so neighbours stay neighbours.
fn nearest_places(positions: &[Vec3], rows: &[usize]) -> Vec<u32> {
    let bearing = |position: &Vec3| {
        // An angle rather than a screen position: it stays ordered for items
        // beside and behind the viewpoint.
        Vec2::new(
            position.x.atan2(position.z),
            position.y.atan2(position.x.hypot(position.z)),
        )
    };
    let bearings: Vec<Vec2> = positions.iter().map(bearing).collect();
    let mut items: Vec<u32> = (0..positions.len() as u32).collect();
    items.sort_by(|&a, &b| {
        bearings[b as usize]
            .y
            .total_cmp(&bearings[a as usize].y)
            .then(a.cmp(&b))
    });
    let mut start = 0;
    for &columns in rows {
        items[start..start + columns].sort_by(|&a, &b| {
            bearings[a as usize]
                .x
                .total_cmp(&bearings[b as usize].x)
                .then(a.cmp(&b))
        });
        start += columns;
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{random::Random, testing::scattered};

    #[test]
    fn every_item_gets_one_place_on_screen_in_its_order_of_depth() {
        for seed in 0..40 {
            let mut noise = Random::seeded(seed);
            let count = [0, 1, 2, 3, 17, 240, 999][seed as usize % 7];
            let (positions, half_extents) = scattered(count, &mut noise);
            let view = View {
                half_extent: Vec2::new(0.2 + noise.fraction(), 0.2 + noise.fraction()),
                near: 1.0 + noise.fraction() * 30.0,
            };
            let aspect = 0.2 + noise.fraction() * 4.0;
            for framing in [Framing::Whole, Framing::Fill] {
                let fit = fit(view, framing, aspect, &positions, &half_extents);
                let mut items = fit.items.clone();
                items.sort_unstable();
                assert!(items.iter().copied().eq(0..count as u32));
                assert_eq!(fit.rows.iter().sum::<usize>(), count);
                assert!(fit.depths.iter().all(|&depth| depth >= view.near * 0.999));
                for pair in fit.by_depth.windows(2) {
                    let [near, far] = [pair[0] as usize, pair[1] as usize];
                    assert!(positions[near].z <= positions[far].z);
                    assert!(fit.depths[near] < fit.depths[far]);
                }

                // The slots cover the mosaic exactly, and it is as large as
                // the screen allows.
                let area: f32 = fit
                    .slots
                    .iter()
                    .map(|slot| 4.0 * slot.half_extent.x * slot.half_extent.y)
                    .sum();
                let whole = 4.0 * fit.half_extent.x * fit.half_extent.y;
                assert!(count == 0 || (area / whole - 1.0).abs() < 1e-3);
                for slot in &fit.slots {
                    let reach = slot.center.abs() + slot.half_extent;
                    assert!(reach.cmple(fit.half_extent * 1.001).all());
                }
                let room = view.half_extent / fit.half_extent;
                assert!((room.min_element() - 1.0).abs() < 1e-3);
                let (from, to) = fit.crop;
                let shown = (to - from) * Vec2::new(aspect, 1.0);
                let shape = fit.half_extent.x / fit.half_extent.y;
                assert!((shown.x / shown.y / shape - 1.0).abs() < 1e-3);
                if framing == Framing::Fill {
                    assert!((room - 1.0).abs().max_element() < 1e-3);
                } else {
                    assert_eq!(fit.crop, (Vec2::ZERO, Vec2::ONE));
                }
            }
        }
    }

    #[test]
    fn any_number_of_items_leaves_no_gaps() {
        for count in (1..40).chain([500]) {
            for item in [
                Vec2::new(0.2, 1.0),
                Vec2::new(0.75, 1.0),
                Vec2::new(1.0, 0.4),
            ] {
                let view = View {
                    half_extent: Vec2::new(0.74, 0.42),
                    near: 0.01,
                };
                let positions = vec![Vec3::Z * 10.0; count];
                let fit = fit(view, Framing::Fill, 1.0, &positions, &vec![item; count]);
                for (slot, &placed) in fit.slots.iter().zip(&fit.items) {
                    let on_screen = item / fit.depths[placed as usize];
                    assert!(on_screen.cmpge(slot.half_extent * 0.999).all());
                }
            }
        }
    }

    #[test]
    fn neighbours_stay_neighbours() {
        // A grid seen head on keeps its arrangement.
        let positions: Vec<Vec3> = (0..6 * 9)
            .map(|index| Vec3::new((index % 9) as f32 - 4.0, 2.5 - (index / 9) as f32, 40.0))
            .collect();
        let half_extents = vec![Vec2::splat(0.5); positions.len()];
        let view = View {
            half_extent: Vec2::new(0.9, 0.6),
            near: 1.0,
        };
        let fit = fit(view, Framing::Fill, 1.5, &positions, &half_extents);
        assert_eq!(fit.rows, vec![9; 6]);
        assert!(fit.items.iter().copied().eq(0..54));
    }
}
