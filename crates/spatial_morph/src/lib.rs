//! Arranging a catalog of images so that, from one viewpoint, it looks like
//! another picture.
//!
//! Every item keeps its own colors and is used exactly once; only where it
//! sits changes. The work goes from cheap to rigorous:
//!
//! 1. Fitting places every item on screen in closed form, keeping the
//!    order of depth the items already had, so nothing has to pass through
//!    anything else.
//! 2. Matching swaps items between places until swaps stop
//!    helping, matching a few colors per item.
//! 3. Fine-tuning draws the mosaic as the view shows it and
//!    follows the gradient of its distance from the picture, until that stops
//!    improving.
//!
//! [`solve`] runs all three. It only needs a small thumbnail of each item, and
//! works with whichever it has been given so far.

mod color;
mod fit;
mod random;
mod raster;
mod refine;
mod rough;
mod solve;
mod target;
#[cfg(test)]
mod testing;
mod video;

pub use color::{Thumbnail, THUMBNAIL_CELLS, THUMBNAIL_SIDE};
pub use fit::{Framing, View};
pub use solve::{solve, Colors, Problem, Progress, Stage};
pub use target::Target;
pub use video::VideoFit;
