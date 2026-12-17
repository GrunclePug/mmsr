//! Top-level component import names permitted by the viewer plugin ABI.

/// WIT interface instances allowed by `spatial:viewer/plugin@1.0.0`.
pub const VIEWER_INSTANCE_IMPORTS: &[&str] = &[
    "spatial:viewer/types@1.0.0",
    "spatial:viewer/ui@1.0.0",
    "spatial:viewer/scene@1.0.0",
    "spatial:viewer/surface@1.0.0",
    "spatial:viewer/host@1.0.0",
    "spatial:viewer/morph@1.0.0",
    "spatial:viewer/scenery@1.0.0",
];

/// Type-equality imports emitted by `wit-component` for
/// `use types.{init-info, viewer-event}` in the plugin world.
pub const VIEWER_TYPE_EQ_IMPORTS: &[&str] = &["init-info", "viewer-event"];
