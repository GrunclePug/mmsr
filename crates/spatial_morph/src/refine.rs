//! The rigorous pass: gradient descent on where every item sits.
//!
//! Swapping slots settles which item goes where. This pass moves items off
//! their slots, across and in depth, along the gradient of the drawn mosaic's
//! distance from the picture: edges line up with the picture's, items that
//! match grow over ones that do not, and dark areas open up.

use bevy_math::Vec2;

use crate::{
    fit::Fit,
    raster::{Cells, Gradient, Place, Raster, Scene},
};

const BETA1: f32 = 0.9;
const BETA2: f32 = 0.99;
/// Pull back to the slot, decoupled from the gradient as AdamW does.
const WEIGHT_DECAY: f32 = 0.002;
/// A step in log depth next to one in slots.
const DEPTH_RATE: f32 = 0.2;
/// Farthest an item may move in depth, in log units. An item cannot grow
/// past about one and a half times its fitted size.
const DEPTH_REACH: f32 = 0.45;
/// Gradients well below a typical one move an item slower than full speed,
/// which plain Adam would not: items that already fit stay put.
const FLOOR: f32 = 0.3;
/// Push that keeps overlapping items in the order of depth they started in,
/// next to a typical gradient. Without it close to half of the overlapping
/// pairs trade places; this leaves about 3% of them, for a hundredth of the
/// likeness.
const CROSSING_PUSH: f32 = 16.0;

#[derive(Clone, Copy, Default)]
struct Moments {
    mean: Gradient,
    square: Gradient,
}

pub struct Refine {
    anchors: Vec<Place>,
    /// Offsets from the anchors: across and up in slots, and in log depth.
    offsets: Vec<[f32; 3]>,
    places: Vec<Place>,
    moments: Vec<Moments>,
    half_extents: Vec<Vec2>,
    cells: Vec<Cells>,
    slot: Vec2,
    mosaic_half: Vec2,
    /// No item comes closer than this.
    near: f32,
    /// Each item's place in the order of depths the scene started with.
    ranks: Vec<u32>,
    order: Vec<u32>,
    gradients: Vec<Gradient>,
    steps: i32,
}

impl Refine {
    pub fn new(
        fit: &Fit,
        near: f32,
        places: Vec<Place>,
        half_extents: Vec<Vec2>,
        cells: Vec<Cells>,
    ) -> Self {
        let mut ranks = vec![0; places.len()];
        for (rank, &item) in fit.by_depth.iter().enumerate() {
            ranks[item as usize] = rank as u32;
        }
        Self {
            offsets: vec![[0.0; 3]; places.len()],
            moments: vec![Moments::default(); places.len()],
            anchors: places.clone(),
            places,
            half_extents,
            cells,
            slot: fit.slot(),
            mosaic_half: fit.half_extent,
            near,
            ranks,
            order: fit.by_depth.clone(),
            gradients: Vec::new(),
            steps: 0,
        }
    }

    pub fn places(&self) -> &[Place] {
        &self.places
    }

    /// One step of AdamW. Returns the loss before it.
    pub fn step(&mut self, raster: &mut Raster, rate: f32) -> f32 {
        self.order.sort_by(|&a, &b| {
            let depth = |item: u32| self.places[item as usize].depth;
            depth(a).total_cmp(&depth(b)).then(a.cmp(&b))
        });
        let loss = raster.gradient(
            &Scene {
                places: &self.places,
                half_extents: &self.half_extents,
                cells: &self.cells,
                order: &self.order,
            },
            &mut self.gradients,
        );
        for gradient in &mut self.gradients {
            gradient[0] *= self.slot.x;
            gradient[1] *= self.slot.y;
        }
        let count = self.places.len().max(1) as f32;
        let typical = (self
            .gradients
            .iter()
            .map(|[x, y, _]| x * x + y * y)
            .sum::<f32>()
            / (2.0 * count))
            .sqrt()
            .max(f32::MIN_POSITIVE);
        for (nearer, farther) in self.crossings() {
            self.gradients[nearer][2] += CROSSING_PUSH * typical;
            self.gradients[farther][2] -= CROSSING_PUSH * typical;
        }
        self.descend(rate, typical);
        loss
    }

    fn descend(&mut self, rate: f32, typical: f32) {
        self.steps += 1;
        let correct_mean = 1.0 - BETA1.powi(self.steps);
        let correct_square = 1.0 - BETA2.powi(self.steps);
        let rates = [rate, rate, rate * DEPTH_RATE];
        for item in 0..self.places.len() {
            let moments = &mut self.moments[item];
            let offset = &mut self.offsets[item];
            for axis in 0..3 {
                let gradient = self.gradients[item][axis];
                let (mean, square) = (&mut moments.mean[axis], &mut moments.square[axis]);
                *mean += (gradient - *mean) * (1.0 - BETA1);
                *square += (gradient * gradient - *square) * (1.0 - BETA2);
                let step =
                    *mean / correct_mean / ((*square / correct_square).sqrt() + FLOOR * typical);
                offset[axis] -= rates[axis] * (step + WEIGHT_DECAY * offset[axis]);
            }
            offset[2] = offset[2].clamp(-DEPTH_REACH, DEPTH_REACH);
            let anchor = self.anchors[item];
            let center = (anchor.center + Vec2::new(offset[0], offset[1]) * self.slot)
                .clamp(-self.mosaic_half, self.mosaic_half);
            [offset[0], offset[1]] = ((center - anchor.center) / self.slot).to_array();
            self.places[item] = Place {
                center,
                depth: (anchor.depth * offset[2].exp()).max(self.near),
            };
        }
    }

    /// Pairs that overlap on screen in the opposite order of depth to the one
    /// they started in: the one that should be nearer, then the other. Depths
    /// may change freely until then.
    pub fn crossings(&self) -> Vec<(usize, usize)> {
        // Buckets as wide as the largest item: two items can only overlap from
        // neighbouring ones.
        let bucket = self
            .places
            .iter()
            .zip(&self.half_extents)
            .map(|(place, half)| *half * 2.0 / place.depth)
            .fold(self.slot, Vec2::max);
        let columns = (2.0 * self.mosaic_half.x / bucket.x).ceil() as i32 + 2;
        let rows = (2.0 * self.mosaic_half.y / bucket.y).ceil() as i32 + 2;
        let bucket_of = |place: Place| {
            let cell = ((place.center + self.mosaic_half) / bucket).floor();
            (
                (cell.x as i32 + 1).clamp(0, columns - 1),
                (cell.y as i32 + 1).clamp(0, rows - 1),
            )
        };
        let mut buckets = vec![Vec::new(); (columns * rows) as usize];
        for (item, &place) in self.places.iter().enumerate() {
            let (x, y) = bucket_of(place);
            buckets[(y * columns + x) as usize].push(item);
        }
        let mut crossings = Vec::new();
        for (item, &place) in self.places.iter().enumerate() {
            let (x, y) = bucket_of(place);
            for near_y in (y - 1).max(0)..=(y + 1).min(rows - 1) {
                for near_x in (x - 1).max(0)..=(x + 1).min(columns - 1) {
                    for &other in &buckets[(near_y * columns + near_x) as usize] {
                        let behind = self.places[other];
                        if self.ranks[item] >= self.ranks[other] || place.depth <= behind.depth {
                            continue;
                        }
                        let reach = self.half_extents[item] / place.depth
                            + self.half_extents[other] / behind.depth;
                        if (place.center - behind.center).abs().cmplt(reach).all() {
                            crossings.push((item, other));
                        }
                    }
                }
            }
        }
        crossings
    }
}
