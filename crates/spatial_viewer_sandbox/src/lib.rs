//! Sandboxed WebAssembly Component Model runtime for viewer-side plugin modules.
//!
//! Provides:
//! - Shared `WasmFeatures` bitmask and streaming `wasmparser` compile-time DoS
//!   pre-gate ([`validate`]).
//! - Hardened Wasmtime 36 LTS engine, zero-WASI host bindings with proportional
//!   fuel deduction, and bounded in-memory compiled component cache ([`engine`]).
//! - Cumulative per-module and global Wasm/Surface B resource limiters ([`limits`]).
//! - Wall-clock `Condvar`-parked `EpochWatchdog` ([`watchdog`]).
//! - Threaded + synchronous [`SandboxWorker`] with bounded coalescing mailboxes,
//!   quarantine teardown, and explicit manual reload ([`worker`]).

#![forbid(unsafe_code)]

pub mod engine;
mod host_state;
pub mod limits;
mod slice;
pub mod types;
pub mod validate;
pub mod watchdog;
pub mod worker;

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

/// Generated host-side bindings for the `morph` interface.
#[allow(clippy::all)]
pub mod wit_morph_access {
    wasmtime::component::bindgen!({
        path: "wit/spatial-viewer.wit",
        world: "morph-access",
        imports: { default: trappable },
    });
}

/// Optional click-driven scenery API, independent of the base plugin world.
#[allow(clippy::all)]
pub mod wit_scenery_access {
    wasmtime::component::bindgen!({
        path: "wit/spatial-viewer.wit",
        world: "scenery-access",
        imports: { default: trappable },
    });
}

pub use types::SceneryAvailability;
pub use wit_scenery_access::spatial::viewer::scenery::{
    Command as SceneryCommand, Preset as SceneryPreset,
};

pub use engine::{
    CompiledComponent, CompiledComponentCache, ModuleInstance, SandboxEngine, SandboxError,
    FRAME_EPOCH_MS, HOSTCALL_FUEL_PIXEL_BYTES, HOSTCALL_FUEL_STANDARD_BYTES, INIT_EPOCH_MS,
    MAX_COMPILED_CACHE_BYTES, MAX_COMPILED_CACHE_ENTRIES, MAX_WASM_STACK_BYTES,
};
pub use host_state::{MAX_LIFTED_PIXEL_ABI_BYTES_PER_FRAME, MAX_LOG_LINE_CHARS};
pub use limits::{
    AggregateResourceLimiter, GlobalResourceTracker, SurfaceMemoryLease, GLOBAL_MEMORY_CAP_BYTES,
    GLOBAL_SURFACE_B_CAP_BYTES, MAX_MODULE_MEMORY_BYTES, MAX_STORE_INSTANCES, MAX_STORE_MEMORIES,
    MAX_STORE_TABLES, MAX_SURFACE_UPLOAD_BYTES_PER_FRAME, MAX_TABLE_ELEMENTS,
};
pub use types::{
    BackendCall, BillboardMode, CameraFocusRequest, CameraPose, ColorRgba, CoordSpace, FaultKind,
    FrameInput, HttpMethod, HttpRouteDecl, KeyNavAction, LayoutBox, LogLevel, LogLine, MarkerShape,
    ModuleFault, ModuleFrameOutput, ModuleKey, ModulePermissions, ModuleSpec, ModuleStatus,
    MorphActivity, MorphCommand, MorphFraming, MorphStatus, MorphTarget, OpaquePointTokens,
    PanelAnchor, PanelSpec, PixelRect, PluginEvent, PointSummary, PointerButton, PrimTransform,
    SampledPoint, Scene3dSnapshot, ScenePrimEntry, ScenePrimitive, SceneSnapshot, SurfaceFilter,
    SurfaceUpdate, ToastMessage, UiNode, UiPanelSnapshot, UiSurfaceStyle, UiTextRole, UiTone,
    UiWidget, MAX_SAMPLED_POINTS, MAX_SELECTED_POINTS,
};
pub use validate::{
    is_valid_opaque_point_token, is_valid_route_prefix, sandbox_wasm_features, sanitize_text,
    validate_component_bytes, validate_plugin_http_request, validate_ui_tree,
    ValidatedComponentMeta, ValidationError, ALLOWED_WIT_IMPORTS, ALLOWED_WIT_TYPE_IMPORTS,
    MAX_CANONICALS, MAX_COMPONENT_BYTES, MAX_COMPONENT_FUNCTIONS, MAX_COMPONENT_INSTANCES,
    MAX_CORE_INSTANCES, MAX_DATA_SEGMENTS, MAX_ELEMENT_SEGMENTS, MAX_GLOBALS,
    MAX_LOCALS_PER_FUNCTION, MAX_NESTED_COMPONENTS, MAX_NESTED_UNITS, MAX_NESTING_DEPTH,
    MAX_TOTAL_ELEMENT_ITEMS, MAX_TOTAL_TYPES, MAX_UI_TREE_DEPTH, REQUIRED_LIFECYCLE_EXPORTS,
};
pub use watchdog::{EpochWatchdog, WatchdogActiveGuard};
pub use worker::{
    SandboxWorker, GLOBAL_FRAME_SLICE_BUDGET, MAX_ACTIVE_MODULES, MAX_INBOUND_EVENTS_PER_MODULE,
    MAX_OUTBOUND_SURFACE_BYTES_PER_MODULE, MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE,
};
