//! The picture the catalog is arranged into.

use bevy_math::Vec2;

use crate::color::Lab;

/// Longest side a target is kept at. A mosaic of 50,000 tiles resolves about
/// 2,000 cells along a side at most, and usually far fewer.
pub const MAX_TARGET_SIDE: usize = 1024;

/// A target picture, stored so the average color of any rectangle of it can
/// be read in constant time.
#[derive(Clone, Debug)]
pub struct Target {
    width: usize,
    height: usize,
    pixel_aspect: f32,
    /// Summed-area table of linear RGB, `(width + 1) * (height + 1)` entries.
    sums: Vec<[f64; 3]>,
}

impl Target {
    /// Reads a tightly packed RGBA picture. Transparent pixels count as black,
    /// the color of an empty view. `None` for an empty picture or a buffer
    /// whose length does not match its size.
    pub fn from_rgba(rgba: &[u8], width: usize, height: usize) -> Option<Self> {
        if width == 0 || height == 0 || rgba.len() != width.checked_mul(height)?.checked_mul(4)? {
            return None;
        }
        let scale = (width.max(height) as f32 / MAX_TARGET_SIDE as f32).max(1.0);
        let kept_width = ((width as f32 / scale) as usize).max(1);
        let kept_height = ((height as f32 / scale) as usize).max(1);
        let stride = kept_width + 1;
        let mut sums = vec![[0.0f64; 3]; stride * (kept_height + 1)];
        for y in 0..kept_height {
            let rows = source_range(y, kept_height, height);
            let mut row_sum = [0.0f64; 3];
            for x in 0..kept_width {
                let columns = source_range(x, kept_width, width);
                let mut pixel_sum = [0.0f64; 3];
                for source_y in rows.clone() {
                    for source_x in columns.clone() {
                        let pixel = &rgba[(source_y * width + source_x) * 4..][..4];
                        let alpha = f64::from(pixel[3]) / 255.0;
                        for channel in 0..3 {
                            pixel_sum[channel] +=
                                f64::from(crate::color::srgb_to_linear(pixel[channel])) * alpha;
                        }
                    }
                }
                let samples = (rows.len() * columns.len()) as f64;
                for channel in 0..3 {
                    row_sum[channel] += pixel_sum[channel] / samples;
                    sums[(y + 1) * stride + x + 1][channel] =
                        sums[y * stride + x + 1][channel] + row_sum[channel];
                }
            }
        }
        Some(Self {
            width: kept_width,
            height: kept_height,
            pixel_aspect: 1.0,
            sums,
        })
    }

    /// Non-square video samples change the displayed shape, not the
    /// normalized coordinates used to look up colors.
    pub fn with_pixel_aspect(mut self, aspect: f32) -> Self {
        self.pixel_aspect = aspect;
        self
    }

    pub fn aspect(&self) -> f32 {
        self.width as f32 * self.pixel_aspect / self.height as f32
    }

    /// Average color of the rectangle from `min` to `max`, in fractions of
    /// the picture measured from its top left corner.
    pub fn average(&self, min: Vec2, max: Vec2) -> Lab {
        let edge = |value: f32, size: usize| f64::from(value.clamp(0.0, 1.0)) * size as f64;
        let (x0, x1) = (edge(min.x, self.width), edge(max.x, self.width));
        let (y0, y1) = (edge(min.y, self.height), edge(max.y, self.height));
        // A rectangle thinner than a pixel reads the pixel it falls in.
        let widen = |low: f64, high: f64, size: usize| {
            if high - low >= 1.0 {
                (low, high)
            } else {
                let start = ((low + high) / 2.0 - 0.5).clamp(0.0, size as f64 - 1.0);
                (start, start + 1.0)
            }
        };
        let (x0, x1) = widen(x0, x1, self.width);
        let (y0, y1) = widen(y0, y1, self.height);
        let corners = [
            self.sum_to(x1, y1),
            self.sum_to(x0, y1),
            self.sum_to(x1, y0),
            self.sum_to(x0, y0),
        ];
        let area = (x1 - x0) * (y1 - y0);
        crate::color::linear_to_lab(std::array::from_fn(|channel| {
            ((corners[0][channel] - corners[1][channel] - corners[2][channel]
                + corners[3][channel])
                / area) as f32
        }))
    }

    /// Integral of the picture over `[0, x] x [0, y]`, in pixels.
    fn sum_to(&self, x: f64, y: f64) -> [f64; 3] {
        let stride = self.width + 1;
        let column = (x as usize).min(self.width - 1);
        let row = (y as usize).min(self.height - 1);
        let (across, down) = (x - column as f64, y - row as f64);
        let at = |row: usize, column: usize| self.sums[row * stride + column];
        std::array::from_fn(|channel| {
            let top =
                at(row, column)[channel] * (1.0 - across) + at(row, column + 1)[channel] * across;
            let bottom = at(row + 1, column)[channel] * (1.0 - across)
                + at(row + 1, column + 1)[channel] * across;
            top * (1.0 - down) + bottom * down
        })
    }
}

fn source_range(index: usize, kept: usize, size: usize) -> std::ops::Range<usize> {
    let start = index * size / kept;
    start..((index + 1) * size / kept).max(start + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::{srgb_to_lab, srgb_to_linear};

    fn close(a: Lab, b: Lab) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2e-3)
    }

    #[test]
    fn averages_are_those_of_the_pixels_they_cover() {
        let colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [40, 80, 120]];
        let rgba: Vec<u8> = colors
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect();
        let target = Target::from_rgba(&rgba, 2, 2).unwrap();
        for (index, &color) in colors.iter().enumerate() {
            let corner = Vec2::new((index % 2) as f32, (index / 2) as f32) / 2.0;
            let pixel = target.average(corner, corner + 0.5);
            assert!(close(pixel, srgb_to_lab(color)), "{pixel:?}");
            // Thinner than a pixel still reads one.
            let sliver = target.average(corner + 0.25, corner + 0.25001);
            assert!(close(sliver, srgb_to_lab(color)), "{sliver:?}");
        }
        let mean = std::array::from_fn(|channel| {
            colors
                .iter()
                .map(|color| srgb_to_linear(color[channel]))
                .sum::<f32>()
                / 4.0
        });
        let whole = target.average(Vec2::ZERO, Vec2::ONE);
        assert!(close(whole, crate::color::linear_to_lab(mean)));
    }

    #[test]
    fn large_pictures_keep_their_shape_and_bad_ones_are_refused() {
        let target = Target::from_rgba(&vec![255; 3000 * 100 * 4], 3000, 100).unwrap();
        assert!((target.aspect() - 30.0).abs() < 0.2);
        assert!(close(
            target.average(Vec2::ZERO, Vec2::ONE),
            srgb_to_lab([255; 3])
        ));
        assert!(Target::from_rgba(&[], 0, 0).is_none());
        assert!(Target::from_rgba(&[0; 4], 2, 1).is_none());
    }
}
