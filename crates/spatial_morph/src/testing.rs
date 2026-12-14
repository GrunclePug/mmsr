//! Scenes to test with: random-looking, and the same every run.

use bevy_math::{Vec2, Vec3};

use crate::{
    color::{Thumbnail, THUMBNAIL_SIDE},
    random::Random,
    target::Target,
};

/// Positions all around the viewpoint, and half sizes of every shape.
pub fn scattered(count: usize, noise: &mut Random) -> (Vec<Vec3>, Vec<Vec2>) {
    (0..count)
        .map(|_| {
            let position = Vec3::new(noise.fraction(), noise.fraction(), noise.fraction()) - 0.5;
            let half_extent = Vec2::new(0.4 + noise.fraction(), 0.4 + noise.fraction());
            (position * 80.0, half_extent)
        })
        .unzip()
}

/// An item of one color, shaded from one corner to the other.
pub fn thumbnail(noise: &mut Random) -> Thumbnail {
    let color = [noise.fraction(), noise.fraction(), noise.fraction()];
    let shade = noise.fraction() - 0.5;
    Thumbnail(std::array::from_fn(|cell| {
        let across = (cell % THUMBNAIL_SIDE + cell / THUMBNAIL_SIDE) as f32
            / (2 * THUMBNAIL_SIDE) as f32
            - 0.5;
        color.map(|value| ((value + shade * across) * 255.0) as u8)
    }))
}

/// Wide vertical stripes, half as bright at the bottom.
pub fn stripes(width: usize, height: usize) -> Target {
    let rgba: Vec<u8> = (0..width * height)
        .flat_map(|pixel| {
            let (x, y) = (pixel % width, pixel / width);
            let lit = 1.0 - 0.5 * y as f32 / height as f32;
            let color = match x * 4 / width {
                0 => [230.0, 60.0, 40.0],
                1 => [30.0, 30.0, 35.0],
                2 => [240.0, 235.0, 225.0],
                _ => [40.0, 90.0, 220.0],
            }
            .map(|value: f32| (value * lit) as u8);
            [color[0], color[1], color[2], 255]
        })
        .collect();
    Target::from_rgba(&rgba, width, height).unwrap()
}
