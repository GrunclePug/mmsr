//! Guest authoring SDK for sandboxed viewer-side plugin modules.

/// Generated WIT bindings for `spatial:viewer/plugin@1.0.0`.
#[allow(clippy::all)]
pub mod wit {
    wit_bindgen::generate!({
        path: "../spatial_viewer_sandbox/wit/spatial-viewer.wit",
        world: "plugin",
        pub_export_macro: true,
    });
}
