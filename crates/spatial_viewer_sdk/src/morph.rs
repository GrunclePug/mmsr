//! The `spatial:viewer/morph` interface: arranging the catalog so that it
//! looks like another picture.
//!
//! Enabled by the `morph` Cargo feature. Importing the interface needs a viewer
//! that provides it, and using it needs `viewer_morph` in the manifest. It is
//! bound on its own rather than as part of [`crate::wit`], so modules without
//! the feature do not import it.

#[allow(clippy::all)]
mod wit {
    wit_bindgen::generate!({
        path: "../spatial_viewer_sandbox/wit/spatial-viewer.wit",
        world: "morph-access",
        additional_derives: [PartialEq],
    });
}

pub use wit::spatial::viewer::morph::*;
