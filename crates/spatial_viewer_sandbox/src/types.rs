//! Public Rust data model for sandboxed viewer-side plugin modules.
//!
//! All types in this module are decoupled from Wasmtime internals so host
//! integration layers (`spatial_viewer` and `spatial_viewer_ui`) can consume
//! validated frame outputs, manage module lifecycles, and run headless tests
//! cleanly.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spatial_api::{ViewerHttpRoute, ViewerModuleDescriptor, ViewerModuleLimits, ViewerSurfaceKind};
use spatial_theme::{Gradient as ThemeGradient, Rgba as ThemeRgba, Theme};

use crate::wit::spatial::viewer::{
    host as wit_host, scene as wit_scene, surface as wit_surface, types as wit_types, ui as wit_ui,
};
use crate::wit_morph_access::spatial::viewer::morph as wit_morph;

/// Maximum number of `selected_points` entries forwarded to a guest per `SceneChanged` event.
pub const MAX_SELECTED_POINTS: usize = 64;

/// Maximum number of points returned by `host.sample-point-positions`.
pub const MAX_SAMPLED_POINTS: usize = 4_096;

/// Stable key identifying one viewer module instance (`"<plugin_alias>::<module_id>"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ModuleKey(pub String);

impl ModuleKey {
    /// Builds a qualified module key from a plugin alias and module slug.
    pub fn new(plugin_alias: &str, module_id: &str) -> Self {
        Self(format!("{plugin_alias}::{module_id}"))
    }

    /// Creates a key directly from a pre-qualified identifier string.
    pub fn from_qualified(qualified_id: impl Into<String>) -> Self {
        Self(qualified_id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModuleKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for ModuleKey {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ModuleKey {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

/// HTTP method permitted for scoped plugin-to-backend requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum HttpMethod {
    Get,
    Post,
}

impl HttpMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        if raw.eq_ignore_ascii_case("GET") {
            Some(Self::Get)
        } else if raw.eq_ignore_ascii_case("POST") {
            Some(Self::Post)
        } else {
            None
        }
    }
}

impl From<wit_types::HttpMethod> for HttpMethod {
    fn from(value: wit_types::HttpMethod) -> Self {
        match value {
            wit_types::HttpMethod::Get => Self::Get,
            wit_types::HttpMethod::Post => Self::Post,
        }
    }
}

/// Explicit HTTP route allowlist entry granted to a hybrid plugin's viewer module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpRouteDecl {
    pub prefix: String,
    pub methods: Vec<HttpMethod>,
}

impl HttpRouteDecl {
    pub fn new(prefix: impl Into<String>, methods: Vec<HttpMethod>) -> Self {
        Self {
            prefix: prefix.into(),
            methods,
        }
    }
}

impl From<&ViewerHttpRoute> for HttpRouteDecl {
    fn from(route: &ViewerHttpRoute) -> Self {
        let methods = route
            .methods
            .iter()
            .filter_map(|m| HttpMethod::parse(m))
            .collect();
        Self {
            prefix: route.prefix.clone(),
            methods,
        }
    }
}

/// Capability grant set enforced on every host import for one viewer module.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModulePermissions {
    pub viewer_ui: bool,
    pub viewer_scene_3d: bool,
    pub viewer_pixel_buffer: bool,
    pub viewer_scene_read: bool,
    pub viewer_input: bool,
    pub viewer_morph: bool,
    #[serde(default)]
    pub viewer_scenery: bool,
    /// Explicit action IDs (never `"*"`) permitted for click-gated `dispatch-action`.
    pub viewer_dispatch_actions: Vec<String>,
    /// Explicit allowlist subset of the owning plugin's HTTP routes.
    pub viewer_plugin_http: Vec<HttpRouteDecl>,
}

impl ModulePermissions {
    /// Parses canonical permission tokens and explicit allowlists from a host descriptor.
    pub fn from_descriptor(desc: &ViewerModuleDescriptor) -> Self {
        let has = |token: &str| desc.permissions.iter().any(|p| p == token);
        let mut actions = Vec::new();
        for action in &desc.backend_actions {
            let local = action
                .strip_prefix(&format!("{}::", desc.plugin_alias))
                .unwrap_or(action.as_str());
            if !local.is_empty()
                && local != "*"
                && !local.contains("::")
                && !actions.iter().any(|a| a == local)
            {
                actions.push(local.to_owned());
            }
        }
        let routes = desc
            .backend_http_routes
            .iter()
            .map(HttpRouteDecl::from)
            .collect();
        Self {
            viewer_ui: has("viewer:ui"),
            viewer_scene_3d: has("viewer:scene_3d"),
            viewer_pixel_buffer: has("viewer:pixel_buffer"),
            viewer_scene_read: has("viewer:scene_read"),
            viewer_input: has("viewer:input"),
            viewer_morph: has("viewer:morph"),
            viewer_scenery: has("viewer:scenery"),
            viewer_dispatch_actions: actions,
            viewer_plugin_http: routes,
        }
    }

    /// Returns whether this module has permission for the given declared surface kind.
    pub fn allows_surface(&self, surface: ViewerSurfaceKind) -> bool {
        match surface {
            ViewerSurfaceKind::Ui => self.viewer_ui,
            ViewerSurfaceKind::Scene3d => self.viewer_scene_3d,
            ViewerSurfaceKind::PixelBuffer => self.viewer_pixel_buffer,
            ViewerSurfaceKind::Unknown => false,
        }
    }
}

/// Complete specification needed to load, validate, compile, and run one viewer module.
#[derive(Debug, Clone)]
pub struct ModuleSpec {
    pub key: ModuleKey,
    pub plugin_id: String,
    pub plugin_alias: String,
    pub module_id: String,
    pub plugin_version: String,
    pub sha256: String,
    pub settings_json: String,
    pub surfaces: Vec<ViewerSurfaceKind>,
    pub permissions: ModulePermissions,
    pub limits: ViewerModuleLimits,
    pub wasm_bytes: Arc<[u8]>,
}

impl ModuleSpec {
    /// Builds a `ModuleSpec` from a host-served descriptor and verified `.wasm` bytes.
    pub fn from_descriptor(
        desc: &ViewerModuleDescriptor,
        wasm_bytes: impl Into<Arc<[u8]>>,
    ) -> Self {
        let settings_json =
            serde_json::to_string(&desc.settings).unwrap_or_else(|_| "{}".to_owned());
        Self {
            key: ModuleKey::from_qualified(desc.qualified_id.clone()),
            plugin_id: desc.plugin_id.clone(),
            plugin_alias: desc.plugin_alias.clone(),
            module_id: desc.module_id.clone(),
            plugin_version: desc.plugin_version.clone(),
            sha256: desc.sha256.clone(),
            settings_json,
            surfaces: desc.surfaces.clone(),
            permissions: ModulePermissions::from_descriptor(desc),
            limits: desc.limits.clamped(),
            wasm_bytes: wasm_bytes.into(),
        }
    }

    /// Builds the WIT `init-info` payload passed to the module's `init` export.
    pub(crate) fn to_wit_init_info(&self) -> wit_types::InitInfo {
        let limits = self.limits.clamped();
        wit_types::InitInfo {
            qualified_id: self.key.0.clone(),
            plugin_id: self.plugin_id.clone(),
            plugin_alias: self.plugin_alias.clone(),
            plugin_version: self.plugin_version.clone(),
            settings_json: self.settings_json.clone(),
            max_ui_nodes: limits.max_ui_nodes,
            max_scene_primitives: limits.max_scene_primitives,
            max_pixel_buffers: limits.max_pixel_buffers,
            max_pixel_width: limits.max_pixel_width,
            max_pixel_height: limits.max_pixel_height,
            max_pixel_bytes_total: limits.max_pixel_bytes_total,
        }
    }
}

/// Fault classification recorded when a module fails validation, traps, or is quarantined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultKind {
    ValidationFailed,
    CompileFailed,
    InstantiateFailed,
    InitFailed,
    OutOfFuel,
    EpochTimeout,
    MemoryLimitExceeded,
    StackOverflow,
    WasmTrap,
    AbiViolation,
    HostCallLimitExceeded,
}

/// Detailed quarantine record preserved after a module's store is dropped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleFault {
    pub kind: FaultKind,
    pub message: String,
    pub logs: Vec<LogLine>,
}

/// Runtime lifecycle status of a registered viewer module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModuleStatus {
    Loading,
    Running,
    Quarantined(ModuleFault),
    Stopped,
}

impl ModuleStatus {
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running)
    }

    pub fn fault(&self) -> Option<&ModuleFault> {
        match self {
            Self::Quarantined(fault) => Some(fault),
            _ => None,
        }
    }
}

/// Log severity emitted via `host.log`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

impl From<wit_types::LogLevel> for LogLevel {
    fn from(level: wit_types::LogLevel) -> Self {
        match level {
            wit_types::LogLevel::Debug => Self::Debug,
            wit_types::LogLevel::Info => Self::Info,
            wit_types::LogLevel::Warn => Self::Warn,
            wit_types::LogLevel::Error => Self::Error,
        }
    }
}

/// Single sanitized log line stored in a module's bounded ring buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogLine {
    pub level: LogLevel,
    pub message: String,
}

/// Sanitized toast notification emitted via `host.toast`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToastMessage {
    pub text: String,
    pub is_error: bool,
}

/// Per-session bidirectional opaque point-token table (`"pt:<u64>" <-> real point_key`).
///
/// Ensures raw OS filesystem paths never cross into untrusted WebAssembly modules.
#[derive(Debug)]
pub struct OpaquePointTokens {
    next_id: u64,
    real_to_token: HashMap<String, String>,
    token_to_real: HashMap<String, String>,
}

impl Default for OpaquePointTokens {
    fn default() -> Self {
        Self::new()
    }
}

impl OpaquePointTokens {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            real_to_token: HashMap::new(),
            token_to_real: HashMap::new(),
        }
    }

    /// Returns the stable opaque `"pt:<u64>"` token for a real catalog point key.
    pub fn token_for(&mut self, real_key: &str) -> String {
        if let Some(existing) = self.real_to_token.get(real_key) {
            return existing.clone();
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let token = format!("pt:{id}");
        self.real_to_token
            .insert(real_key.to_owned(), token.clone());
        self.token_to_real
            .insert(token.clone(), real_key.to_owned());
        token
    }

    /// Resolves an opaque `"pt:<u64>"` token back to its real catalog point key.
    pub fn resolve(&self, token: &str) -> Option<&str> {
        self.token_to_real.get(token).map(String::as_str)
    }

    pub fn clear(&mut self) {
        self.real_to_token.clear();
        self.token_to_real.clear();
        self.next_id = 1;
    }
}

/// Camera pose snapshot delivered inside [`SceneSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraPose {
    pub position_world: [f32; 3],
    pub position_cube: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub fov_y_radians: f32,
    pub viewport_px: [f32; 2],
}

impl Default for CameraPose {
    fn default() -> Self {
        Self {
            position_world: [0.0, 0.0, 5.0],
            position_cube: [0.0, 0.0, 5.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: std::f32::consts::FRAC_PI_3,
            viewport_px: [1280.0, 720.0],
        }
    }
}

/// Privacy-scoped summary of a hovered or selected catalog point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointSummary {
    /// Opaque viewer token (`"pt:<u64>"`). Non-opaque keys are redacted at the boundary.
    pub point_key: String,
    pub label: String,
    pub media_type: String,
    pub position_cube: [f32; 3],
    pub position_world: [f32; 3],
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub score: Option<f32>,
    pub group_key: Option<String>,
    pub coordinate_labels: Vec<Option<String>>,
}

/// Cached visible catalog point entry served by `host.sample-point-positions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampledPoint {
    /// Opaque viewer token (`"pt:<u64>"`).
    pub point_key: String,
    pub position_cube: [f32; 3],
    pub score: Option<f32>,
}

/// Immutable scene snapshot provided to modules with `viewer_scene_read`.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneSnapshot {
    pub camera: CameraPose,
    pub billboard_world_size: f32,
    pub coord_revision: u64,
    pub scene_revision: u64,
    pub bounds_cube: Option<([f32; 3], [f32; 3])>,
    pub total_points: u32,
    pub visible_points: u32,
    pub axis_labels: Vec<Option<String>>,
    pub score_label: Option<String>,
    pub hovered_point: Option<PointSummary>,
    pub selected_points: Vec<PointSummary>,
    pub selected_count: u32,
    pub hud_hidden: bool,
    pub sampled_points: Arc<[SampledPoint]>,
}

impl Default for SceneSnapshot {
    fn default() -> Self {
        Self {
            camera: CameraPose::default(),
            billboard_world_size: 1.0,
            coord_revision: 0,
            scene_revision: 0,
            bounds_cube: None,
            total_points: 0,
            visible_points: 0,
            axis_labels: Vec::new(),
            score_label: None,
            hovered_point: None,
            selected_points: Vec::new(),
            selected_count: 0,
            hud_hidden: false,
            sampled_points: Arc::from([]),
        }
    }
}

/// Pointer button identifier for surface and 3D primitive events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointerButton {
    Primary,
    Secondary,
}

impl From<PointerButton> for wit_types::PointerButton {
    fn from(button: PointerButton) -> Self {
        match button {
            PointerButton::Primary => Self::Primary,
            PointerButton::Secondary => Self::Secondary,
        }
    }
}

/// Keyboard navigation action forwarded when a plugin surface holds keyboard focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyNavAction {
    Confirm,
    Cancel,
    StepUp,
    StepDown,
    StepLeft,
    StepRight,
    Backspace,
}

impl From<KeyNavAction> for wit_types::KeyNavAction {
    fn from(action: KeyNavAction) -> Self {
        match action {
            KeyNavAction::Confirm => Self::Confirm,
            KeyNavAction::Cancel => Self::Cancel,
            KeyNavAction::StepUp => Self::StepUp,
            KeyNavAction::StepDown => Self::StepDown,
            KeyNavAction::StepLeft => Self::StepLeft,
            KeyNavAction::StepRight => Self::StepRight,
            KeyNavAction::Backspace => Self::Backspace,
        }
    }
}

/// Host-to-guest event delivered via the `on-event` export.
#[derive(Debug, Clone, PartialEq)]
pub enum PluginEvent {
    FrameTick(f32),
    SceneChanged(Box<SceneSnapshot>),
    ConfigChanged(String),
    UiClick(u32),
    UiToggle {
        node_id: u32,
        checked: bool,
    },
    UiSlider {
        node_id: u32,
        value: f32,
    },
    UiSelect {
        node_id: u32,
        selected: u32,
    },
    UiTextChange {
        node_id: u32,
        text: String,
    },
    UiTextSubmit {
        node_id: u32,
        text: String,
    },
    UiHover {
        node_id: u32,
        hovered: bool,
    },
    SurfacePointerMove {
        surface_id: u32,
        pos: [f32; 2],
    },
    SurfacePointerDown {
        surface_id: u32,
        pos: [f32; 2],
        button: PointerButton,
    },
    SurfacePointerUp {
        surface_id: u32,
        pos: [f32; 2],
        button: PointerButton,
    },
    SurfacePointerLeave {
        surface_id: u32,
    },
    SurfaceScroll {
        surface_id: u32,
        pos: [f32; 2],
        delta_y: f32,
    },
    SurfaceResized {
        surface_id: u32,
        width: u32,
        height: u32,
    },
    ScenePrimHover {
        prim_id: u32,
        hovered: bool,
    },
    ScenePrimClick {
        prim_id: u32,
        button: PointerButton,
        pos: [f32; 3],
    },
    ScenePrimDrag {
        prim_id: u32,
        pos: [f32; 3],
        is_final: bool,
    },
    FocusChanged(Option<u32>),
    KeyNav(KeyNavAction),
    BackendActionResult {
        request_id: u64,
        result: Result<String, String>,
    },
    BackendHttpResult {
        request_id: u64,
        result: Result<(u16, String), String>,
    },
}

impl PluginEvent {
    /// True for continuous high-rate pointer events that may be coalesced in place
    /// inside a module's inbound FIFO without losing discrete user actions.
    pub(crate) fn coalesce_key(&self) -> Option<(u8, u32)> {
        match self {
            Self::SurfacePointerMove { surface_id, .. } => Some((1, *surface_id)),
            Self::SurfaceScroll { surface_id, .. } => Some((2, *surface_id)),
            _ => None,
        }
    }
}

/// The only state a scenery module can read. No item or file information.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SceneryAvailability {
    pub enabled: bool,
    pub tools: bool,
    pub water: bool,
    pub physics: bool,
    pub can_return: bool,
    pub active_preset: Option<crate::SceneryPreset>,
}

/// Frame input dispatched from Bevy (or headless tests) into [`crate::SandboxWorker`].
#[derive(Debug, Clone, Default)]
pub struct FrameInput {
    pub dt_seconds: f32,
    /// Latest scene snapshot (broadcast to `viewer_scene_read` modules when changed).
    pub scene: Option<SceneSnapshot>,
    /// What the viewer's morph is doing, for modules that ask.
    pub morph: Arc<MorphStatus>,
    pub scenery: SceneryAvailability,
    /// Per-module discrete and interaction events targeted at specific loaded modules.
    pub module_events: BTreeMap<ModuleKey, Vec<PluginEvent>>,
}

impl FrameInput {
    pub fn new(dt_seconds: f32) -> Self {
        Self {
            dt_seconds,
            scene: None,
            morph: Arc::default(),
            scenery: SceneryAvailability::default(),
            module_events: BTreeMap::new(),
        }
    }

    pub fn with_scene(mut self, scene: SceneSnapshot) -> Self {
        self.scene = Some(scene);
        self
    }

    pub fn push_event(&mut self, key: ModuleKey, event: PluginEvent) {
        self.module_events.entry(key).or_default().push(event);
    }
}

// ---------------------------------------------------------------------------
// Surface A: Validated Retained HUD UI IR
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiTone {
    Primary,
    Secondary,
    Muted,
    Readout,
    Header,
    Badge,
    AccentHardware,
    AccentSearch,
    AccentMeter,
    StatusLive,
    StatusInfo,
    StatusOk,
    StatusWarning,
    StatusError,
    AxisX,
    AxisY,
    AxisZ,
}

impl UiTone {
    /// Resolves this semantic UI tone against the viewer's active [`spatial_theme::Theme`].
    pub fn resolve_rgba(self, theme: &Theme) -> ThemeRgba {
        match self {
            Self::Primary => theme.ink.primary,
            Self::Secondary => theme.ink.secondary,
            Self::Muted => theme.ink.muted,
            Self::Readout => theme.meter.matrix.readout,
            Self::Header => theme.section.header,
            Self::Badge => theme.section.badge,
            Self::AccentHardware => theme.hardware.domain.accent,
            Self::AccentSearch => theme.search.domain.accent,
            Self::AccentMeter => theme.meter.matrix.lit,
            Self::StatusLive => theme.status.live,
            Self::StatusInfo => theme.status.info,
            Self::StatusOk => theme.status.ok,
            Self::StatusWarning => theme.status.warning,
            Self::StatusError => theme.status.error,
            Self::AxisX => theme.axes.labels[0],
            Self::AxisY => theme.axes.labels[1],
            Self::AxisZ => theme.axes.labels[2],
        }
    }
}

impl From<wit_types::UiTone> for UiTone {
    fn from(value: wit_types::UiTone) -> Self {
        match value {
            wit_types::UiTone::Primary => Self::Primary,
            wit_types::UiTone::Secondary => Self::Secondary,
            wit_types::UiTone::Muted => Self::Muted,
            wit_types::UiTone::Readout => Self::Readout,
            wit_types::UiTone::Header => Self::Header,
            wit_types::UiTone::Badge => Self::Badge,
            wit_types::UiTone::AccentHardware => Self::AccentHardware,
            wit_types::UiTone::AccentSearch => Self::AccentSearch,
            wit_types::UiTone::AccentMeter => Self::AccentMeter,
            wit_types::UiTone::StatusLive => Self::StatusLive,
            wit_types::UiTone::StatusInfo => Self::StatusInfo,
            wit_types::UiTone::StatusOk => Self::StatusOk,
            wit_types::UiTone::StatusWarning => Self::StatusWarning,
            wit_types::UiTone::StatusError => Self::StatusError,
            wit_types::UiTone::AxisX => Self::AxisX,
            wit_types::UiTone::AxisY => Self::AxisY,
            wit_types::UiTone::AxisZ => Self::AxisZ,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiTextRole {
    Body,
    Control,
    Label,
    Title,
    Display,
    Mono,
}

impl From<wit_types::UiTextRole> for UiTextRole {
    fn from(value: wit_types::UiTextRole) -> Self {
        match value {
            wit_types::UiTextRole::Body => Self::Body,
            wit_types::UiTextRole::Control => Self::Control,
            wit_types::UiTextRole::Label => Self::Label,
            wit_types::UiTextRole::Title => Self::Title,
            wit_types::UiTextRole::Display => Self::Display,
            wit_types::UiTextRole::Mono => Self::Mono,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiSurfaceStyle {
    Transparent,
    Chassis,
    Tray,
    Sunken,
    Raised,
}

impl UiSurfaceStyle {
    /// Resolves this surface style to its [`spatial_theme::Theme`] gradient, or `None` for transparent.
    pub fn resolve_gradient(self, theme: &Theme) -> Option<ThemeGradient> {
        match self {
            Self::Transparent => None,
            Self::Chassis => Some(theme.surface.chassis),
            Self::Tray => Some(theme.surface.tray),
            Self::Sunken => Some(theme.surface.sunken),
            Self::Raised => Some(theme.surface.raised),
        }
    }
}

impl From<wit_types::UiSurfaceStyle> for UiSurfaceStyle {
    fn from(value: wit_types::UiSurfaceStyle) -> Self {
        match value {
            wit_types::UiSurfaceStyle::Transparent => Self::Transparent,
            wit_types::UiSurfaceStyle::Chassis => Self::Chassis,
            wit_types::UiSurfaceStyle::Tray => Self::Tray,
            wit_types::UiSurfaceStyle::Sunken => Self::Sunken,
            wit_types::UiSurfaceStyle::Raised => Self::Raised,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanelAnchor {
    RightColumn,
    LeftStack,
    Floating,
}

impl From<wit_types::PanelAnchor> for PanelAnchor {
    fn from(value: wit_types::PanelAnchor) -> Self {
        match value {
            wit_types::PanelAnchor::RightColumn => Self::RightColumn,
            wit_types::PanelAnchor::LeftStack => Self::LeftStack,
            wit_types::PanelAnchor::Floating => Self::Floating,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelSpec {
    pub title: String,
    pub anchor: PanelAnchor,
    pub width_px: f32,
    pub max_height_px: f32,
    pub collapsible: bool,
    pub expanded: bool,
    pub visible: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayoutBox {
    pub gap_px: f32,
    pub padding_px: f32,
    pub wrap: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum UiWidget {
    Column(LayoutBox),
    Row(LayoutBox),
    Card {
        style: UiSurfaceStyle,
        layout: LayoutBox,
    },
    Text {
        text: String,
        role: UiTextRole,
        tone: UiTone,
    },
    Badge {
        text: String,
        tone: UiTone,
    },
    Stat {
        label: String,
        value: String,
        tone: UiTone,
    },
    Button {
        label: String,
        tone: UiTone,
        enabled: bool,
        active: bool,
    },
    Toggle {
        label: String,
        checked: bool,
        enabled: bool,
    },
    Slider {
        label: String,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        unit: Option<String>,
        enabled: bool,
    },
    Select {
        label: String,
        options: Vec<String>,
        selected: u32,
        enabled: bool,
    },
    TextInput {
        placeholder: String,
        value: String,
        max_len: u32,
        enabled: bool,
    },
    Meter {
        fraction: f32,
        label: Option<String>,
        tone: UiTone,
    },
    Divider,
    PixelCanvas {
        surface: u32,
        display_width_px: f32,
        display_height_px: f32,
        interactive: bool,
    },
}

impl UiWidget {
    /// True if this widget can hold child [`UiNode`] entries.
    pub fn is_container(&self) -> bool {
        matches!(self, Self::Column(_) | Self::Row(_) | Self::Card { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiNode {
    pub id: u32,
    pub parent: Option<u32>,
    pub order: u32,
    pub visible: bool,
    pub widget: UiWidget,
}

/// Complete validated Surface A HUD snapshot for one module.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UiPanelSnapshot {
    pub panel: Option<PanelSpec>,
    pub nodes: BTreeMap<u32, UiNode>,
    pub revision: u64,
}

impl UiPanelSnapshot {
    pub fn empty(revision: u64) -> Self {
        Self {
            panel: None,
            nodes: BTreeMap::new(),
            revision,
        }
    }
}

// ---------------------------------------------------------------------------
// Surface A: Validated 3D Scene Primitives IR
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordSpace {
    Cube,
    World,
}

impl From<wit_types::CoordSpace> for CoordSpace {
    fn from(value: wit_types::CoordSpace) -> Self {
        match value {
            wit_types::CoordSpace::Cube => Self::Cube,
            wit_types::CoordSpace::World => Self::World,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BillboardMode {
    Fixed,
    FaceCamera,
    FaceCameraY,
}

impl From<wit_types::BillboardMode> for BillboardMode {
    fn from(value: wit_types::BillboardMode) -> Self {
        match value {
            wit_types::BillboardMode::Fixed => Self::Fixed,
            wit_types::BillboardMode::FaceCamera => Self::FaceCamera,
            wit_types::BillboardMode::FaceCameraY => Self::FaceCameraY,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarkerShape {
    Sphere,
    Diamond,
    Ring,
}

impl From<wit_types::MarkerShape> for MarkerShape {
    fn from(value: wit_types::MarkerShape) -> Self {
        match value {
            wit_types::MarkerShape::Sphere => Self::Sphere,
            wit_types::MarkerShape::Diamond => Self::Diamond,
            wit_types::MarkerShape::Ring => Self::Ring,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorRgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrimTransform {
    pub space: CoordSpace,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub billboard: BillboardMode,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ScenePrimitive {
    Quad {
        size: [f32; 2],
        color: ColorRgba,
        surface: Option<u32>,
        double_sided: bool,
        unlit: bool,
        interactive: bool,
        draggable: bool,
    },
    Polyline {
        points: Vec<[f32; 3]>,
        thickness: f32,
        color: ColorRgba,
        closed: bool,
    },
    BoxFrame {
        half_extents: [f32; 3],
        color: ColorRgba,
        fill_alpha: f32,
        line_thickness: f32,
        interactive: bool,
    },
    Label {
        text: String,
        badge: Option<String>,
        tone: UiTone,
        height_cubes: f32,
        interactive: bool,
    },
    Marker {
        shape: MarkerShape,
        radius: f32,
        color: ColorRgba,
        interactive: bool,
    },
}

impl ScenePrimitive {
    pub(crate) fn polyline_vertex_count(&self) -> usize {
        match self {
            Self::Polyline { points, .. } => points.len(),
            _ => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenePrimEntry {
    pub id: u32,
    pub transform: PrimTransform,
    pub prim: ScenePrimitive,
    pub visible: bool,
}

/// Complete validated Surface A 3D scene primitive snapshot for one module.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Scene3dSnapshot {
    pub primitives: BTreeMap<u32, ScenePrimEntry>,
    pub revision: u64,
}

impl Scene3dSnapshot {
    pub fn empty(revision: u64) -> Self {
        Self {
            primitives: BTreeMap::new(),
            revision,
        }
    }
}

// ---------------------------------------------------------------------------
// Surface B: Offscreen 2D Pixel Buffer Updates
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceFilter {
    Linear,
    Nearest,
}

impl From<wit_types::SurfaceFilter> for SurfaceFilter {
    fn from(value: wit_types::SurfaceFilter) -> Self {
        match value {
            wit_types::SurfaceFilter::Linear => Self::Linear,
            wit_types::SurfaceFilter::Nearest => Self::Nearest,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl From<wit_surface::PixelRect> for PixelRect {
    fn from(rect: wit_surface::PixelRect) -> Self {
        Self {
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
        }
    }
}

/// Validated Surface B lifecycle or dirty-rect upload command for Bevy's GPU bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurfaceUpdate {
    Create {
        surface_id: u32,
        width: u32,
        height: u32,
        filter: SurfaceFilter,
    },
    Resize {
        surface_id: u32,
        width: u32,
        height: u32,
    },
    DirtyRect {
        surface_id: u32,
        rect: PixelRect,
        rgba: Vec<u8>,
    },
    Destroy {
        surface_id: u32,
    },
}

impl SurfaceUpdate {
    pub fn surface_id(&self) -> u32 {
        match self {
            Self::Create { surface_id, .. }
            | Self::Resize { surface_id, .. }
            | Self::DirtyRect { surface_id, .. }
            | Self::Destroy { surface_id } => *surface_id,
        }
    }

    pub fn payload_bytes(&self) -> usize {
        match self {
            Self::DirtyRect { rgba, .. } => rgba.len(),
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Backend Calls, Camera Focus, & Module Frame Output
// ---------------------------------------------------------------------------

/// Scoped backend call emitted by a hybrid viewer module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendCall {
    DispatchAction {
        request_id: u64,
        plugin_id: String,
        plugin_alias: String,
        action_id: String,
        qualified_action_id: String,
        /// Opaque `"pt:<u64>"` point tokens validated at the sandbox boundary.
        point_keys: Vec<String>,
        value_json: Option<String>,
    },
    PluginHttp {
        request_id: u64,
        plugin_id: String,
        plugin_alias: String,
        method: HttpMethod,
        path: String,
        body_json: Option<String>,
    },
}

/// Click-gesture-gated camera focus request emitted via `host.request-camera-focus`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraFocusRequest {
    pub target_cube: [f32; 3],
    pub radius_cubes: f32,
}

/// What the viewer's morph is doing; mirrors `morph.activity`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MorphActivity {
    #[default]
    Idle,
    Matching,
    Refining,
    Holding,
    Returning,
}

impl From<MorphActivity> for wit_morph::Activity {
    fn from(activity: MorphActivity) -> Self {
        match activity {
            MorphActivity::Idle => Self::Idle,
            MorphActivity::Matching => Self::Matching,
            MorphActivity::Refining => Self::Refining,
            MorphActivity::Holding => Self::Holding,
            MorphActivity::Returning => Self::Returning,
        }
    }
}

/// The picture the viewer arranges the catalog into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphTarget {
    pub revision: u32,
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub preview_width: u32,
    pub preview_height: u32,
    pub preview_rgba: Arc<[u8]>,
}

/// State of the viewer's morph, shared with modules that hold `viewer_morph`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MorphStatus {
    pub activity: MorphActivity,
    pub target: Option<MorphTarget>,
    pub likeness: Option<f32>,
    pub sampled_items: u32,
    pub total_items: u32,
    pub can_use_selection: bool,
    pub notice: Option<String>,
}

/// How a target of another shape than the screen is framed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MorphFraming {
    #[default]
    Whole,
    Fill,
}

impl From<wit_morph::Framing> for MorphFraming {
    fn from(framing: wit_morph::Framing) -> Self {
        match framing {
            wit_morph::Framing::Whole => Self::Whole,
            wit_morph::Framing::Fill => Self::Fill,
        }
    }
}

/// Click-gesture-gated morph command emitted via the `morph` interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MorphCommand {
    ChooseTarget,
    UseSelection,
    Start(MorphFraming),
    Stop,
    Restore,
}

/// Validated, coalesced output emitted by one module to the Bevy renderer.
#[derive(Debug, Clone, PartialEq)]
pub struct ModuleFrameOutput {
    pub key: ModuleKey,
    /// Monotonic worker load/reload generation that produced this output.
    /// Consumers drop outputs whose `generation` no longer matches the active
    /// module generation.
    pub generation: u64,
    pub status: ModuleStatus,
    pub ui: Option<UiPanelSnapshot>,
    pub scene_3d: Option<Scene3dSnapshot>,
    pub surfaces: Vec<SurfaceUpdate>,
    pub backend_calls: Vec<BackendCall>,
    pub camera_focus: Option<CameraFocusRequest>,
    pub morph_commands: Vec<MorphCommand>,
    pub scenery_commands: Vec<crate::SceneryCommand>,
    pub toasts: Vec<ToastMessage>,
    pub logs: Vec<LogLine>,
}

impl ModuleFrameOutput {
    /// Emits a teardown output for a quarantined or unloaded module so Bevy immediately
    /// despawns all HUD entities, 3D primitives, and GPU pixel buffers.
    pub fn teardown(
        key: ModuleKey,
        status: ModuleStatus,
        live_surface_ids: impl IntoIterator<Item = u32>,
        ui_revision: u64,
        scene_revision: u64,
        logs: Vec<LogLine>,
    ) -> Self {
        let surfaces = live_surface_ids
            .into_iter()
            .map(|surface_id| SurfaceUpdate::Destroy { surface_id })
            .collect();
        Self {
            key,
            generation: 0,
            status,
            ui: Some(UiPanelSnapshot::empty(ui_revision)),
            scene_3d: Some(Scene3dSnapshot::empty(scene_revision)),
            surfaces,
            backend_calls: Vec::new(),
            camera_focus: None,
            morph_commands: Vec::new(),
            scenery_commands: Vec::new(),
            toasts: Vec::new(),
            logs,
        }
    }

    /// Stamps the worker load/reload generation on this frame output.
    pub fn with_generation(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }

    pub fn is_noop(&self) -> bool {
        self.status.is_running()
            && self.ui.is_none()
            && self.scene_3d.is_none()
            && self.surfaces.is_empty()
            && self.backend_calls.is_empty()
            && self.camera_focus.is_none()
            && self.morph_commands.is_empty()
            && self.scenery_commands.is_empty()
            && self.toasts.is_empty()
            && self.logs.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Internal WIT conversion helpers
// ---------------------------------------------------------------------------

pub(crate) fn vec2_to_wit(v: [f32; 2]) -> wit_types::Vec2 {
    wit_types::Vec2 { x: v[0], y: v[1] }
}

pub(crate) fn vec3_to_wit(v: [f32; 3]) -> wit_types::Vec3 {
    wit_types::Vec3 {
        x: v[0],
        y: v[1],
        z: v[2],
    }
}

pub(crate) fn estimate_ui_node_bytes(node: &wit_ui::UiNode) -> (usize, usize) {
    match &node.widget {
        wit_ui::UiWidget::Column(_) | wit_ui::UiWidget::Row(_) | wit_ui::UiWidget::Card(_) => {
            (32, 1)
        }
        wit_ui::UiWidget::Text(w) => (w.text.len(), 1),
        wit_ui::UiWidget::Badge(w) => (w.text.len(), 1),
        wit_ui::UiWidget::Stat(w) => (w.label.len() + w.value.len(), 1),
        wit_ui::UiWidget::Button(w) => (w.label.len(), 1),
        wit_ui::UiWidget::Toggle(w) => (w.label.len(), 1),
        wit_ui::UiWidget::Slider(w) => (
            w.label.len() + w.unit.as_ref().map_or(0, String::len) + 24,
            1,
        ),
        wit_ui::UiWidget::Select(w) => {
            let opt_bytes: usize = w.options.iter().map(String::len).sum();
            (w.label.len() + opt_bytes, 1 + w.options.len())
        }
        wit_ui::UiWidget::TextInput(w) => (w.placeholder.len() + w.value.len(), 1),
        wit_ui::UiWidget::Meter(w) => (w.label.as_ref().map_or(0, String::len) + 8, 1),
        wit_ui::UiWidget::Divider => (4, 1),
        wit_ui::UiWidget::PixelCanvas(_) => (24, 1),
    }
}

pub(crate) fn estimate_scene_prim_bytes(prim: &wit_scene::ScenePrimitive) -> (usize, usize) {
    match prim {
        wit_scene::ScenePrimitive::Quad(_) => (48, 1),
        wit_scene::ScenePrimitive::Polyline(p) => {
            (p.points.len().saturating_mul(12), 1 + p.points.len())
        }
        wit_scene::ScenePrimitive::BoxFrame(_) => (48, 1),
        wit_scene::ScenePrimitive::Label(l) => {
            (l.text.len() + l.badge.as_ref().map_or(0, String::len), 1)
        }
        wit_scene::ScenePrimitive::Marker(_) => (32, 1),
    }
}

// Keep unused wit_host import check clean when referenced in engine.rs.
#[allow(dead_code)]
pub(crate) type _WitHostMarker = wit_host::HttpMethod;

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{PluginRuntimeKind, ViewerModuleDescriptor, ViewerModuleLimits};

    #[test]
    fn opaque_point_tokens_default_starts_at_pt_1() {
        let mut tokens = OpaquePointTokens::default();
        assert_eq!(tokens.token_for("file:/a.png"), "pt:1");
        assert_eq!(tokens.token_for("file:/b.png"), "pt:2");
    }

    #[test]
    fn permissions_from_descriptor_rejects_namespaced_action_ids() {
        let desc = ViewerModuleDescriptor {
            plugin_id: "builtin:p".to_owned(),
            plugin_alias: "p".to_owned(),
            plugin_name: "P".to_owned(),
            plugin_version: "0.1.0".to_owned(),
            plugin_runtime: PluginRuntimeKind::Rust,
            module_id: "m".to_owned(),
            qualified_id: "p/m".to_owned(),
            label: "M".to_owned(),
            description: String::new(),
            wit_world: crate::SUPPORTED_WIT_WORLD.to_owned(),
            sha256: String::new(),
            byte_len: 0,
            surfaces: vec![],
            permissions: vec![],
            limits: ViewerModuleLimits::default(),
            default_visible: true,
            config_rev: 0,
            settings: Default::default(),
            artifact_url: String::new(),
            backend_actions: vec![
                "good".to_owned(),
                "p::local_ok".to_owned(),
                "other::evil".to_owned(),
                "p::nested::evil".to_owned(),
                "*".to_owned(),
                "".to_owned(),
            ],
            backend_http_routes: vec![],
        };
        let perms = ModulePermissions::from_descriptor(&desc);
        assert_eq!(
            perms.viewer_dispatch_actions,
            vec!["good".to_owned(), "local_ok".to_owned()]
        );
    }
}
