//! A video keeps the same slots and item depths between frames. Match the
//! average color under each slot, starting with the previous assignment, so
//! a small change in the picture need only move a few items.

use bevy_math::{Vec2, Vec3};

use crate::{
    color::{add, Lab, SOLVER_CELLS},
    fit::{fit, Fit},
    random::Random,
    Framing, Target, Thumbnail, View,
};

/// Unlike a still, a frame has a fixed amount of matching work per item.
const TRIALS_PER_ITEM: usize = 16;

pub struct VideoFit {
    geometry: Fit,
    colors: Vec<Vec3>,
    last: Vec<Vec3>,
    random: Random,
}

impl VideoFit {
    /// Takes one thumbnail per item, in the order of the view-space positions.
    /// Returns `None` if the iterator was cut short (for example on cancellation).
    pub fn new<'a>(
        view: View,
        framing: Framing,
        aspect: f32,
        positions: &[Vec3],
        half_extents: &[Vec2],
        thumbnails: impl Iterator<Item = Option<&'a Thumbnail>>,
    ) -> Option<Self> {
        let colors: Vec<_> = thumbnails
            .map(|picture| {
                let mut mean: Lab = [0.0; 3];
                if let Some(picture) = picture {
                    for cell in picture.solver_cells() {
                        add(&mut mean, cell, 1.0 / SOLVER_CELLS as f32);
                    }
                }
                Vec3::from(mean)
            })
            .collect();
        if colors.len() != positions.len() {
            return None;
        }
        Some(Self {
            geometry: fit(view, framing, aspect, positions, half_extents),
            colors,
            last: Vec::new(),
            random: Random::seeded(1),
        })
    }

    /// Returns a position per item, in view space. The caller can move the
    /// camera without having to discard any of these positions.
    pub fn frame(&mut self, target: &Target) -> Vec<Vec3> {
        let fit = &mut self.geometry;
        let (min, max) = fit.crop;
        let scale = (max - min) * Vec2::new(0.5, -0.5) / fit.half_extent;
        let middle = (min + max) * 0.5;
        let wanted: Vec<Vec3> = fit
            .slots
            .iter()
            .map(|slot| {
                let center = middle + slot.center * scale;
                let half = slot.half_extent * scale.abs();
                target.average(center - half, center + half).into()
            })
            .collect();
        let count = fit.items.len();
        if self.last != wanted {
            for _ in 0..count * TRIALS_PER_ITEM {
                let a = self.random.below(count);
                let b = self.random.below(count);
                let difference =
                    self.colors[fit.items[b] as usize] - self.colors[fit.items[a] as usize];
                // Half the reduction in squared color error on exchanging
                // these items. Leave near-ties alone to avoid flicker.
                if difference.dot(wanted[a] - wanted[b]) > 1e-5 {
                    fit.items.swap(a, b);
                }
            }
            self.last = wanted;
        }
        let mut positions = vec![Vec3::ZERO; count];
        for (slot, &item) in fit.slots.iter().zip(&fit.items) {
            let depth = fit.depths[item as usize];
            positions[item as usize] = (slot.center * depth).extend(depth);
        }
        positions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn successive_frames_swap_the_catalog_and_repeated_frames_hold_still() {
        let count = 256;
        let pictures: Vec<_> = (0..count)
            .map(|i| Thumbnail::flat([if i % 2 == 0 { 0 } else { 255 }; 3]))
            .collect();
        let mut video = VideoFit::new(
            View {
                half_extent: Vec2::ONE,
                near: 0.1,
            },
            Framing::Whole,
            1.0,
            &vec![Vec3::Z; count],
            &vec![Vec2::ONE; count],
            pictures.iter().map(Some),
        )
        .unwrap();
        let black = [0, 0, 0, 255];
        let white = [255; 4];
        let frame = |row: [[u8; 4]; 2]| Target::from_rgba(&row.concat().repeat(2), 2, 2).unwrap();
        let first = frame([black, white]);
        let positions = video.frame(&first);
        assert_eq!(video.frame(&first), positions);
        let reversed = video.frame(&frame([white, black]));
        for (frame, sign) in [(positions, 1.0), (reversed, -1.0)] {
            let correct = frame
                .iter()
                .enumerate()
                .filter(|(i, p)| (p.x * sign > 0.0) == (i % 2 == 1))
                .count();
            assert!(correct > count * 9 / 10, "{correct} matched");
            assert!(frame.windows(2).all(|pair| pair[0].z < pair[1].z));
        }
    }
}
