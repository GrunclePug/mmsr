//! Click-driven scenery controls. Enable the `scenery` Cargo feature and
//! declare `viewer_scenery` in the plugin manifest.

#[allow(clippy::all)]
mod wit {
    wit_bindgen::generate!({
        path: "../spatial_viewer_sandbox/wit/spatial-viewer.wit",
        world: "scenery-access",
        additional_derives: [PartialEq],
    });
}

pub use wit::spatial::viewer::scenery::*;
