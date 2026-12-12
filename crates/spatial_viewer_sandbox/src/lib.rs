//! Sandboxed WebAssembly Component Model runtime for viewer-side plugin modules.

/// Authoritative WIT world identifier implemented by this runtime.
pub const SUPPORTED_WIT_WORLD: &str = "spatial:viewer/plugin@1.0.0";

/// Generated host-side Component Model bindings for `wit/spatial-viewer.wit`.
#[allow(clippy::all)]
pub mod wit {
    wasmtime::component::bindgen!({
        path: "wit/spatial-viewer.wit",
        world: "plugin",
        imports: { default: trappable },
    });
}
