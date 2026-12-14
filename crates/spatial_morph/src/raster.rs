//! Drawing the mosaic the way the view does, and comparing it with the
//! picture.
//!
//! The raster is split into bands of whole comparison blocks, so each band can
//! draw, compare and follow the gradient on its own thread.

use std::{num::NonZeroUsize, thread};

use bevy_math::Vec2;

use crate::{
    color::{add, Lab, SOLVER_CELLS, SOLVER_SIDE},
    fit::Fit,
};

/// Raster pixels along the side of a square slot. Slots of any other shape
/// cover as many, so the raster grows with the items and nothing else.
const PIXELS_PER_SLOT: f32 = 5.5;
/// Rows a small mosaic is drawn with at least, up to one pixel per cell.
const MIN_ROWS: f32 = 96.0;
/// Width, in pixels, of the ramp at an item's edge. An edge only has a
/// gradient inside it.
const EDGE: f32 = 1.5;
/// Weight of the error averaged over blocks of `1 << level` pixels. Blocks of
/// a slot and larger count most: from where the mosaic reads as a picture,
/// detail inside an item is texture.
const LEVELS: [f32; 5] = [0.3, 0.3, 1.0, 1.5, 1.5];
const BAND_ALIGNMENT: usize = 1 << (LEVELS.len() - 1);
/// Threads a step may use. The view keeps rendering meanwhile.
const MAX_THREADS: usize = 6;

/// An item's colors at the resolution the raster samples them.
pub type Cells = [Lab; SOLVER_CELLS];

/// Where an item is drawn: its middle, on screen at a distance of one, and how
/// far away it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub center: Vec2,
    pub depth: f32,
}

/// Derivative of the loss by an item's place: across, up, and in log depth.
pub type Gradient = [f32; 3];

pub struct Raster {
    width: usize,
    height: usize,
    /// Pixels per unit of screen position.
    scale: f32,
    half_extent: Vec2,
    target: Vec<Lab>,
    background: Lab,
    bands: Vec<Band>,
}

#[derive(Default)]
struct Band {
    rows: (usize, usize),
    color: Vec<Lab>,
    through: Vec<f32>,
    behind: Vec<Lab>,
    /// How much of each drawn pixel of each item is not covered by nearer
    /// items, in drawing order.
    shown: Vec<f32>,
    starts: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Footprint {
    center: Vec2,
    half: Vec2,
    x: (usize, usize),
    y: (usize, usize),
}

impl Raster {
    /// A raster for `fit`, comparing with `picture`, which averages a
    /// rectangle given as fractions from the picture's top left.
    pub fn new(fit: &Fit, picture: impl Fn(Vec2, Vec2) -> Lab, background: Lab) -> Self {
        let slot = fit.slot();
        let rows = fit.rows.len().max(1) as f32;
        let detail = (MIN_ROWS / rows).clamp(PIXELS_PER_SLOT, SOLVER_SIDE as f32);
        let scale = detail / (slot.x * slot.y).sqrt();
        let width = (fit.half_extent.x * 2.0 * scale).ceil().max(1.0) as usize;
        let height = (fit.half_extent.y * 2.0 * scale).ceil().max(1.0) as usize;
        let (crop_min, crop_max) = fit.crop;
        let size = Vec2::new(width as f32, height as f32);
        let target = (0..width * height)
            .map(|index| {
                let pixel = Vec2::new((index % width) as f32, (index / width) as f32);
                picture(
                    crop_min + (crop_max - crop_min) * pixel / size,
                    crop_min + (crop_max - crop_min) * (pixel + Vec2::ONE) / size,
                )
            })
            .collect();

        let threads = thread::available_parallelism()
            .map_or(1, NonZeroUsize::get)
            .div_ceil(2)
            .min(MAX_THREADS);
        let blocks = height.div_ceil(BAND_ALIGNMENT);
        let band_rows = blocks.div_ceil(threads) * BAND_ALIGNMENT;
        let bands = (0..height)
            .step_by(band_rows)
            .map(|start| {
                let rows = (start, (start + band_rows).min(height));
                let pixels = (rows.1 - rows.0) * width;
                Band {
                    rows,
                    color: vec![[0.0; 3]; pixels],
                    through: vec![1.0; pixels],
                    behind: vec![background; pixels],
                    ..Default::default()
                }
            })
            .collect();
        Self {
            width,
            height,
            scale,
            half_extent: fit.half_extent,
            target,
            background,
            bands,
        }
    }

    #[cfg(test)]
    pub fn pixels(&self) -> usize {
        self.width * self.height
    }

    /// How far the mosaic is from the picture.
    pub fn loss(&mut self, scene: &Scene) -> f32 {
        self.draw(scene, None)
    }

    /// [`Self::loss`], and its gradient by every item's place.
    pub fn gradient(&mut self, scene: &Scene, gradients: &mut Vec<Gradient>) -> f32 {
        self.draw(scene, Some(gradients))
    }

    fn draw(&mut self, scene: &Scene, gradients: Option<&mut Vec<Gradient>>) -> f32 {
        let wants_gradient = gradients.is_some();
        let prints: Vec<Footprint> = (0..scene.places.len())
            .map(|item| self.footprint(scene.places[item], scene.half_extents[item]))
            .collect();
        let canvas = Canvas {
            width: self.width,
            pixels: (self.width * self.height) as f32,
            target: &self.target,
            background: self.background,
            prints: &prints,
            scene,
        };
        let mut totals = vec![[0.0f32; 4]; if wants_gradient { prints.len() } else { 0 }];
        let loss = thread::scope(|scope| {
            let workers: Vec<_> = self
                .bands
                .iter_mut()
                .map(|band| scope.spawn(|| canvas.draw_band(band, wants_gradient)))
                .collect();
            // Joined in order, so sums round the same way every run.
            workers
                .into_iter()
                .map(|worker| {
                    let (loss, gradients) = worker.join().expect("a band never panics");
                    for (total, gradient) in totals.iter_mut().zip(gradients) {
                        for axis in 0..4 {
                            total[axis] += gradient[axis];
                        }
                    }
                    loss
                })
                .sum()
        });
        if let Some(gradients) = gradients {
            gradients.clear();
            gradients.extend(totals.iter().zip(&prints).map(|(total, print)| {
                [
                    total[0] * self.scale,
                    -total[1] * self.scale,
                    // Receding shrinks an item by the same fraction.
                    -(total[2] * print.half.x + total[3] * print.half.y),
                ]
            }));
        }
        loss
    }

    fn footprint(&self, place: Place, half_extent: Vec2) -> Footprint {
        let center = Vec2::new(
            (place.center.x + self.half_extent.x) * self.scale,
            (self.half_extent.y - place.center.y) * self.scale,
        );
        let half = half_extent / place.depth * self.scale;
        let span = |center: f32, half: f32, size: usize| {
            let reach = half + (EDGE + 1.0) / 2.0;
            let first = (center - reach).ceil().clamp(0.0, size as f32) as usize;
            let last = (center + reach).floor().clamp(0.0, size as f32) as usize;
            (first, last.max(first))
        };
        Footprint {
            center,
            half,
            x: span(center.x, half.x, self.width),
            y: span(center.y, half.y, self.height),
        }
    }
}

/// What the raster draws.
pub struct Scene<'a> {
    pub places: &'a [Place],
    pub half_extents: &'a [Vec2],
    pub cells: &'a [Cells],
    /// Items from the nearest to the farthest.
    pub order: &'a [u32],
}

struct Canvas<'a> {
    width: usize,
    pixels: f32,
    target: &'a [Lab],
    background: Lab,
    prints: &'a [Footprint],
    scene: &'a Scene<'a>,
}

impl Canvas<'_> {
    /// Loss of one band, and the gradient by each item's middle and half size
    /// in pixels.
    fn draw_band(&self, band: &mut Band, wants_gradient: bool) -> (f32, Vec<[f32; 4]>) {
        self.draw_front_to_back(band, wants_gradient);
        let (loss, pull) = self.compare(band, wants_gradient);
        let gradients = if wants_gradient {
            self.follow_back_to_front(band, &pull)
        } else {
            Vec::new()
        };
        (loss, gradients)
    }

    fn visible_rows(&self, band: &Band, print: &Footprint) -> std::ops::Range<usize> {
        print.y.0.max(band.rows.0)..print.y.1.min(band.rows.1)
    }

    fn draw_front_to_back(&self, band: &mut Band, remember: bool) {
        band.color.fill([0.0; 3]);
        band.through.fill(1.0);
        band.shown.clear();
        band.starts.clear();
        for &item in self.scene.order {
            let item = item as usize;
            let print = &self.prints[item];
            if remember {
                band.starts.push(band.shown.len());
            }
            for y in self.visible_rows(band, print) {
                let (cover_y, _) = ramp(y, print.center.y, print.half.y);
                let row = Texel::along(y, print.center.y, print.half.y);
                for x in print.x.0..print.x.1 {
                    let pixel = (y - band.rows.0) * self.width + x;
                    let shown = band.through[pixel];
                    if remember {
                        band.shown.push(shown);
                    }
                    let alpha = ramp(x, print.center.x, print.half.x).0 * cover_y;
                    if shown * alpha <= 0.0 {
                        continue;
                    }
                    let column = Texel::along(x, print.center.x, print.half.x);
                    let (texel, _, _) = sample(&self.scene.cells[item], column, row);
                    add(&mut band.color[pixel], texel, shown * alpha);
                    band.through[pixel] = shown * (1.0 - alpha);
                }
            }
        }
        for (color, &through) in band.color.iter_mut().zip(&band.through) {
            add(color, self.background, through);
        }
    }

    /// Error against the picture at every scale, and if wanted its derivative
    /// by the color of every pixel.
    fn compare(&self, band: &Band, wants_gradient: bool) -> (f32, Vec<Lab>) {
        let target = &self.target[band.rows.0 * self.width..band.rows.1 * self.width];
        let height = band.rows.1 - band.rows.0;
        let mut pull = vec![[0.0f32; 3]; if wants_gradient { band.color.len() } else { 0 }];
        let mut loss = 0.0;
        for (level, &weight) in LEVELS.iter().enumerate() {
            let columns = self.width.div_ceil(1 << level);
            let rows = height.div_ceil(1 << level);
            let block_of = |pixel: usize| {
                ((pixel / self.width) >> level) * columns + ((pixel % self.width) >> level)
            };
            let mut blocks = vec![[0.0f32; 3]; columns * rows];
            for (pixel, (color, target)) in band.color.iter().zip(target).enumerate() {
                let block = &mut blocks[block_of(pixel)];
                for channel in 0..3 {
                    block[channel] += color[channel] - target[channel];
                }
            }
            let area = (1usize << (2 * level)) as f32;
            for block in &mut blocks {
                for value in block.iter_mut() {
                    *value /= area;
                    loss += weight * *value * *value * area / self.pixels;
                }
            }
            for (pixel, pull) in pull.iter_mut().enumerate() {
                add(pull, blocks[block_of(pixel)], 2.0 * weight / self.pixels);
            }
        }
        (loss, pull)
    }

    fn follow_back_to_front(&self, band: &mut Band, pull: &[Lab]) -> Vec<[f32; 4]> {
        band.behind.fill(self.background);
        let mut gradients = vec![[0.0f32; 4]; self.prints.len()];
        for (index, &item) in self.scene.order.iter().enumerate().rev() {
            let item = item as usize;
            let print = &self.prints[item];
            let cells = &self.scene.cells[item];
            let per_pixel = SOLVER_SIDE as f32 / (2.0 * print.half);
            let mut fragment = band.starts[index];
            let gradient = &mut gradients[item];
            for y in self.visible_rows(band, print) {
                let (cover_y, slope_y) = ramp(y, print.center.y, print.half.y);
                let row = Texel::along(y, print.center.y, print.half.y);
                let offset_y = y as f32 + 0.5 - print.center.y;
                for x in print.x.0..print.x.1 {
                    let pixel = (y - band.rows.0) * self.width + x;
                    let shown = band.shown[fragment];
                    fragment += 1;
                    let (cover_x, slope_x) = ramp(x, print.center.x, print.half.x);
                    let alpha = cover_x * cover_y;
                    if alpha <= 0.0 {
                        continue;
                    }
                    let column = Texel::along(x, print.center.x, print.half.x);
                    let (texel, across, down) = sample(cells, column, row);
                    let behind = &mut band.behind[pixel];
                    if shown > 0.0 {
                        // How the loss follows coverage, and the color drawn
                        // as it slides across and down.
                        let (mut covering, mut sliding_x, mut sliding_y) = (0.0, 0.0, 0.0);
                        for channel in 0..3 {
                            let pull = pull[pixel][channel] * shown;
                            covering += pull * (texel[channel] - behind[channel]);
                            sliding_x += pull * across[channel];
                            sliding_y += pull * down[channel];
                        }
                        let offset_x = x as f32 + 0.5 - print.center.x;
                        let edge_x = covering * slope_x * cover_y;
                        let edge_y = covering * slope_y * cover_x;
                        let slide_x = sliding_x * alpha * per_pixel.x;
                        let slide_y = sliding_y * alpha * per_pixel.y;
                        gradient[0] += edge_x * offset_x.signum() - slide_x;
                        gradient[1] += edge_y * offset_y.signum() - slide_y;
                        gradient[2] += edge_x - slide_x * offset_x / print.half.x;
                        gradient[3] += edge_y - slide_y * offset_y / print.half.y;
                    }
                    for channel in 0..3 {
                        behind[channel] += (texel[channel] - behind[channel]) * alpha;
                    }
                }
            }
        }
        gradients
    }
}

/// How much of the pixel at `index` a soft-edged span covers, and the slope of
/// that as the edge moves outwards.
fn ramp(index: usize, center: f32, half: f32) -> (f32, f32) {
    let inside = (half - (index as f32 + 0.5 - center).abs()) / EDGE + 0.5;
    if inside <= 0.0 {
        (0.0, 0.0)
    } else if inside >= 1.0 {
        (1.0, 0.0)
    } else {
        (inside, 1.0 / EDGE)
    }
}

/// Two neighbouring cells along one axis, and how far between them.
#[derive(Clone, Copy)]
struct Texel {
    low: usize,
    high: usize,
    between: f32,
}

impl Texel {
    fn along(index: usize, center: f32, half: f32) -> Self {
        const LAST: usize = SOLVER_SIDE - 1;
        let across = ((index as f32 + 0.5 - center) / half + 1.0) / 2.0;
        let cell = across * SOLVER_SIDE as f32 - 0.5;
        // Past the outermost cells the color is flat.
        if cell <= 0.0 {
            return Self {
                low: 0,
                high: 0,
                between: 0.0,
            };
        }
        if cell >= LAST as f32 {
            return Self {
                low: LAST,
                high: LAST,
                between: 0.0,
            };
        }
        let low = cell as usize;
        Self {
            low,
            high: low + 1,
            between: cell - low as f32,
        }
    }
}

/// Bilinear color, and its slope per cell across and down.
fn sample(cells: &Cells, x: Texel, y: Texel) -> (Lab, Lab, Lab) {
    let top_left = &cells[y.low * SOLVER_SIDE + x.low];
    let top_right = &cells[y.low * SOLVER_SIDE + x.high];
    let bottom_left = &cells[y.high * SOLVER_SIDE + x.low];
    let bottom_right = &cells[y.high * SOLVER_SIDE + x.high];
    let mut color = [0.0; 3];
    let mut across = [0.0; 3];
    let mut down = [0.0; 3];
    for channel in 0..3 {
        let top = top_left[channel] + (top_right[channel] - top_left[channel]) * x.between;
        let bottom =
            bottom_left[channel] + (bottom_right[channel] - bottom_left[channel]) * x.between;
        color[channel] = top + (bottom - top) * y.between;
        across[channel] = (top_right[channel] - top_left[channel]) * (1.0 - y.between)
            + (bottom_right[channel] - bottom_left[channel]) * y.between;
        down[channel] = bottom - top;
    }
    (color, across, down)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        fit::{fit, Framing, View},
        random::Random,
        testing::scattered,
    };

    /// A picture with structure at every scale.
    fn picture(min: Vec2, max: Vec2) -> Lab {
        let middle = (min + max) / 2.0;
        [
            0.5 + 0.3 * (middle.x * 9.0).sin() * (middle.y * 7.0).cos(),
            0.1 * (middle.x * 4.0).cos(),
            0.1 * (middle.y * 5.0).sin(),
        ]
    }

    #[test]
    fn the_gradient_is_the_slope_of_the_loss() {
        let mut noise = Random::seeded(5);
        let (positions, half_extents) = scattered(60, &mut noise);
        let view = View {
            half_extent: Vec2::new(0.8, 0.45),
            near: 2.0,
        };
        let fit = fit(view, Framing::Whole, 1.5, &positions, &half_extents);
        // Smooth pictures: across a seam between cells the color bends, and a
        // slope measured over it is not the one at either side.
        let cells: Vec<Cells> = (0..60)
            .map(|_| {
                let (a, b, c) = (
                    noise.fraction(),
                    noise.fraction() - 0.5,
                    noise.fraction() - 0.5,
                );
                std::array::from_fn(|cell| {
                    let x = (cell % SOLVER_SIDE) as f32 / SOLVER_SIDE as f32;
                    let y = (cell / SOLVER_SIDE) as f32 / SOLVER_SIDE as f32;
                    [a + b * x + c * y, 0.1 * b, 0.1 * c]
                })
            })
            .collect();
        let mut places: Vec<Place> = vec![
            Place {
                center: Vec2::ZERO,
                depth: 1.0
            };
            60
        ];
        for (slot, &item) in fit.slots.iter().zip(&fit.items) {
            places[item as usize] = Place {
                center: slot.center
                    + slot.half_extent * Vec2::new(noise.fraction() - 0.5, noise.fraction() - 0.5),
                depth: fit.depths[item as usize],
            };
        }
        let mut raster = Raster::new(&fit, picture, [0.1, 0.0, 0.0]);
        let mut gradients = Vec::new();
        let scene = |places: &[Place]| Scene {
            places: &places.to_vec().leak()[..],
            half_extents: half_extents.clone().leak(),
            cells: cells.clone().leak(),
            order: fit.by_depth.clone().leak(),
        };
        raster.gradient(&scene(&places), &mut gradients);

        // The loss is piecewise smooth, so single items may sit on a kink;
        // over all of them, measured and computed slopes agree.
        let step = 2e-3;
        for axis in 0..3 {
            let (mut agreement, mut measured_size, mut computed_size) = (0.0, 0.0, 0.0);
            for item in 0..places.len() {
                let mut sides = [0.0; 2];
                for (side, direction) in sides.iter_mut().zip([-1.0, 1.0]) {
                    let mut moved = places.clone();
                    let offset = direction * step;
                    match axis {
                        0 => moved[item].center.x += offset * fit.slot().x,
                        1 => moved[item].center.y += offset * fit.slot().y,
                        _ => moved[item].depth *= offset.exp(),
                    }
                    *side = raster.loss(&scene(&moved));
                }
                let unit = [fit.slot().x, fit.slot().y, 1.0][axis];
                let measured = f64::from(sides[1] - sides[0]) / f64::from(2.0 * step);
                let computed = f64::from(gradients[item][axis] * unit);
                agreement += measured * computed;
                measured_size += measured * measured;
                computed_size += computed * computed;
            }
            let cosine = agreement / (measured_size * computed_size).sqrt();
            let ratio = (computed_size / measured_size).sqrt();
            assert!(cosine > 0.98, "axis {axis}: slopes point {cosine} alike");
            assert!((0.9..1.1).contains(&ratio), "axis {axis}: {ratio}");
        }
    }
}
