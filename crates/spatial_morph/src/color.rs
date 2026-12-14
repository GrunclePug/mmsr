//! Oklab color and the small per-item picture everything works from.

/// Cells along each side of a [`Thumbnail`].
pub const THUMBNAIL_SIDE: usize = 16;
/// Cells in a [`Thumbnail`].
pub const THUMBNAIL_CELLS: usize = THUMBNAIL_SIDE * THUMBNAIL_SIDE;
/// Cells along each side of an item while solving.
pub const SOLVER_SIDE: usize = 8;
pub const SOLVER_CELLS: usize = SOLVER_SIDE * SOLVER_SIDE;

/// Lightness, green-red and blue-yellow: distances in this space follow how
/// different two colors look.
pub type Lab = [f32; 3];

/// An item's picture averaged down to a 16 by 16 grid of sRGB cells, stretched
/// to fill the square, row by row from the top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thumbnail(pub [[u8; 3]; THUMBNAIL_CELLS]);

impl Thumbnail {
    /// Averages a tightly packed RGBA picture down to a thumbnail. Averages are
    /// taken in linear light, weighted by alpha. `None` for an empty picture or
    /// a buffer whose length does not match its size.
    pub fn from_rgba(rgba: &[u8], width: usize, height: usize) -> Option<Self> {
        if width == 0 || height == 0 || rgba.len() != width.checked_mul(height)?.checked_mul(4)? {
            return None;
        }
        // A cell needs a few dozen samples, not every pixel of a large photo.
        let cell_range = |cell: usize, size: usize| {
            let start = cell * size / THUMBNAIL_SIDE;
            let end = ((cell + 1) * size / THUMBNAIL_SIDE)
                .max(start + 1)
                .min(size);
            (start.min(size - 1), end, ((end - start) / 12).max(1))
        };
        let mut cells = [[0u8; 3]; THUMBNAIL_CELLS];
        for (index, cell) in cells.iter_mut().enumerate() {
            let (x0, x1, x_step) = cell_range(index % THUMBNAIL_SIDE, width);
            let (y0, y1, y_step) = cell_range(index / THUMBNAIL_SIDE, height);
            let mut sum = [0.0f32; 3];
            let mut weight = 0.0f32;
            for y in (y0..y1).step_by(y_step) {
                for x in (x0..x1).step_by(x_step) {
                    let pixel = &rgba[(y * width + x) * 4..][..4];
                    let alpha = f32::from(pixel[3]) / 255.0;
                    for channel in 0..3 {
                        sum[channel] += srgb_to_linear(pixel[channel]) * alpha;
                    }
                    weight += alpha;
                }
            }
            if weight > 0.0 {
                *cell = sum.map(|value| linear_to_srgb(value / weight));
            }
        }
        Some(Self(cells))
    }

    /// The colors the solver matches: the thumbnail at half the resolution.
    pub fn solver_cells(&self) -> [Lab; SOLVER_CELLS] {
        const STEP: usize = THUMBNAIL_SIDE / SOLVER_SIDE;
        let mut sums = [[0.0f32; 3]; SOLVER_CELLS];
        for (index, cell) in self.0.iter().enumerate() {
            let (x, y) = (index % THUMBNAIL_SIDE / STEP, index / THUMBNAIL_SIDE / STEP);
            add(
                &mut sums[y * SOLVER_SIDE + x],
                cell.map(srgb_to_linear),
                1.0 / (STEP * STEP) as f32,
            );
        }
        sums.map(linear_to_lab)
    }

    /// The same color in every cell.
    pub fn flat(rgb: [u8; 3]) -> Self {
        Self([rgb; THUMBNAIL_CELLS])
    }
}

/// Adds `weight` times `color` to `sum`.
pub(crate) fn add(sum: &mut [f32; 3], color: [f32; 3], weight: f32) {
    for (sum, value) in sum.iter_mut().zip(color) {
        *sum += weight * value;
    }
}

pub(crate) fn srgb_to_linear(value: u8) -> f32 {
    let value = f32::from(value) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(value: f32) -> u8 {
    let value = value.clamp(0.0, 1.0);
    let encoded = if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0).round() as u8
}

pub fn srgb_to_lab(rgb: [u8; 3]) -> Lab {
    linear_to_lab(rgb.map(srgb_to_linear))
}

pub(crate) fn linear_to_lab([r, g, b]: [f32; 3]) -> Lab {
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thumbnails_average_what_is_opaque_at_any_size() {
        for (width, height) in [(1, 1), (5, 3), (16, 16), (333, 47), (1200, 900)] {
            let rgba: Vec<u8> = (0..width * height)
                .flat_map(|pixel| {
                    let left = pixel % width * 2 < width;
                    if left {
                        [200, 40, 10, 255]
                    } else {
                        [90, 90, 90, 0]
                    }
                })
                .collect();
            let thumbnail = Thumbnail::from_rgba(&rgba, width, height).unwrap();
            for row in thumbnail.0.chunks(THUMBNAIL_SIDE) {
                assert_eq!(row[0], [200, 40, 10]);
                let transparent = if width > 1 { [0; 3] } else { [200, 40, 10] };
                assert_eq!(row[THUMBNAIL_SIDE - 1], transparent);
            }
        }
        assert!(Thumbnail::from_rgba(&[], 0, 4).is_none());
        assert!(Thumbnail::from_rgba(&[0; 8], 1, 1).is_none());
    }

    #[test]
    fn grey_has_no_hue() {
        let mut lightness = -1.0;
        for value in 0..=255 {
            let [l, a, b] = srgb_to_lab([value; 3]);
            assert!(a.abs() < 1e-3 && b.abs() < 1e-3);
            assert!(l > lightness);
            lightness = l;
        }
        assert!((lightness - 1.0).abs() < 1e-3);
    }
}
