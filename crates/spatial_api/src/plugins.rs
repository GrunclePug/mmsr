//! Wire types for the base host's plugin management, dynamic sources,
//! item actions, typed effects, and arrangement view keys.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{ControlPanel, ControlValue, ControlValues, ControlWidget};

/// One configured catalog source entry (e.g. a local folder or a plugin source).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceEntry {
    /// Canonical plugin id (`core.local_fs`, `builtin:url-catalog`, …).
    pub plugin_id: String,
    /// Stable entry id within the user's ordered source list.
    #[serde(default)]
    pub entry_id: String,
    #[serde(default)]
    pub config: ControlValues,
}

impl crate::UrlCatalog {
    pub const SOURCE_PLUGIN_ID: &str = "builtin:url-catalog";
    /// Explicit opt-in to the image search demo. Missing `catalog` means a web page.
    pub const ANIMAL_DEMO: &str = "animals";

    pub fn is_animal_demo(config: &ControlValues) -> bool {
        matches!(config.get("catalog"), Some(ControlValue::Text(kind)) if kind == Self::ANIMAL_DEMO)
    }

    pub fn to_source_entry(&self) -> SourceEntry {
        let number = |n| ControlValue::Number(f64::from(n));
        let mut config = BTreeMap::from([
            ("url".into(), ControlValue::Text(self.url.clone())),
            ("search_depth".into(), number(self.search_depth)),
            (
                "save_videos_to_disk".into(),
                ControlValue::Bool(self.save_videos_to_disk),
            ),
            (
                "max_video_height".into(),
                ControlValue::Text(
                    self.max_video_height
                        .map_or_else(|| "best".into(), |height| height.to_string()),
                ),
            ),
            (
                "scroll_for_more".into(),
                ControlValue::Bool(self.scroll_for_more),
            ),
            ("as_folder".into(), ControlValue::Bool(self.as_folder)),
        ]);
        if self.is_paged() {
            let last = self.first_page.saturating_add(
                self.page_limit
                    .saturating_sub(1)
                    .saturating_mul(self.page_step.unwrap_or(1)),
            );
            config.insert("page_start".into(), number(self.first_page));
            config.insert("page_end".into(), number(self.page_end.unwrap_or(last)));
        } else {
            config.insert("first_page".into(), number(self.first_page));
            config.insert("page_limit".into(), number(self.page_limit));
        }
        if let Some(step) = self.page_step {
            config.insert("page_step".into(), number(step));
        }
        if let Some(limit) = self.max_items {
            config.insert("max_items".into(), number(limit));
        }
        if let Some(cookies) = &self.cookies_from_browser {
            config.insert(
                "cookies_from_browser".into(),
                ControlValue::Text(cookies.clone()),
            );
        }
        SourceEntry {
            plugin_id: Self::SOURCE_PLUGIN_ID.into(),
            entry_id: String::new(),
            config,
        }
    }

    pub fn from_source_entry(entry: &SourceEntry) -> Option<Self> {
        if entry.plugin_id != Self::SOURCE_PLUGIN_ID || Self::is_animal_demo(&entry.config) {
            return None;
        }
        let text = |key: &str| entry.config.get(key).map(ControlValue::as_text);
        let number = |key: &str| {
            entry
                .config
                .get(key)
                .and_then(ControlValue::as_number)
                .and_then(|value| {
                    (value >= 0.0 && value <= f64::from(u32::MAX) && value.fract() == 0.0)
                        .then_some(value as u32)
                })
        };
        let flag = |key: &str| entry.config.get(key).is_some_and(ControlValue::as_bool);
        let defaults = Self::default();
        let first_page = number("page_start")
            .or_else(|| number("first_page"))
            .unwrap_or(defaults.first_page);
        let page_end = number("page_end");
        let page_step = number("page_step");
        let step = page_step.unwrap_or(1).max(1);
        let page_limit = page_end
            .map(|end| (end.saturating_sub(first_page) / step).saturating_add(1))
            .or_else(|| number("page_limit"))
            .unwrap_or(defaults.page_limit);
        let canonical_end =
            first_page.saturating_add(page_limit.saturating_sub(1).saturating_mul(step));
        Some(Self {
            url: text("url")?,
            search_depth: number("search_depth").unwrap_or(defaults.search_depth),
            first_page,
            page_limit,
            save_videos_to_disk: flag("save_videos_to_disk"),
            max_video_height: match text("max_video_height").as_deref().map(str::trim) {
                Some(height)
                    if height.is_empty()
                        || height.eq_ignore_ascii_case("best")
                        || height == "0" =>
                {
                    None
                }
                Some(height) => height.parse().ok().or(defaults.max_video_height),
                None => defaults.max_video_height,
            },
            scroll_for_more: flag("scroll_for_more"),
            as_folder: flag("as_folder"),
            page_end: page_end.filter(|end| *end != canonical_end),
            page_step,
            max_items: number("max_items"),
            cookies_from_browser: text("cookies_from_browser"),
        })
    }
}

/// Server-provided inputs to the viewer's saved-arrangement key.
///
/// The viewer builds canonical JSON from this on every accepted snapshot and
/// switches arrangements whenever it changes within a session.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewKeyInput {
    pub sources: Vec<SourceEntry>,
    pub layout_id: String,
    /// Namespaced `persist=view` control values accepted by the host.
    pub view_values: ControlValues,
}

impl ViewKeyInput {
    /// Canonical, order-independent key string for `ArrangementStore`.
    pub fn canonical_json(&self) -> String {
        let mut sources = self.sources.clone();
        sources.sort_by(|left, right| {
            let left_cfg = serde_json::to_string(&left.config).unwrap_or_default();
            let right_cfg = serde_json::to_string(&right.config).unwrap_or_default();
            (&left.plugin_id, left_cfg).cmp(&(&right.plugin_id, right_cfg))
        });
        let normalized_sources: Vec<(&str, &ControlValues)> = sources
            .iter()
            .map(|entry| (entry.plugin_id.as_str(), &entry.config))
            .collect();
        serde_json::to_string(&(normalized_sources, &self.layout_id, &self.view_values))
            .expect("view key input encodes")
    }
}

/// Local sibling-draft visibility predicate for dynamic source forms.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum VisibleWhen {
    Contains {
        field: String,
        value: String,
    },
    Equals {
        field: String,
        value: String,
    },
    NotEquals {
        field: String,
        value: String,
    },
    Truthy {
        field: String,
    },
    All {
        predicates: Vec<VisibleWhen>,
    },
    Any {
        predicates: Vec<VisibleWhen>,
    },
    #[serde(other)]
    Unknown,
}

impl VisibleWhen {
    /// Evaluates this predicate against a source form's current draft values.
    pub fn evaluate(&self, values: &ControlValues) -> bool {
        match self {
            Self::Contains { field, value } => values
                .get(field)
                .is_some_and(|current| current.as_text().contains(value.as_str())),
            Self::Equals { field, value } => values
                .get(field)
                .is_some_and(|current| current.as_text() == *value),
            Self::NotEquals { field, value } => values
                .get(field)
                .is_none_or(|current| current.as_text() != *value),
            Self::Truthy { field } => values.get(field).is_some_and(|current| match current {
                ControlValue::Bool(flag) => *flag,
                ControlValue::Number(num) => *num != 0.0,
                ControlValue::Text(text) => !text.trim().is_empty(),
            }),
            Self::All { predicates } => predicates.iter().all(|pred| pred.evaluate(values)),
            Self::Any { predicates } => predicates.iter().any(|pred| pred.evaluate(values)),
            Self::Unknown => true,
        }
    }
}

/// Source-entry form schema served by `GET /sources/schemas`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceSchema {
    pub plugin_id: String,
    pub alias: String,
    pub label: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub widgets: Vec<ControlWidget>,
    /// Optional local visibility predicates keyed by widget id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub visible_when: BTreeMap<String, VisibleWhen>,
    /// Optional ascending values for a source form's numeric step buttons.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub numeric_presets: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub uses_browser_cookies: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SourcesSchemasResponse {
    #[serde(default)]
    pub schemas: Vec<SourceSchema>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceValidateRequest {
    pub plugin_id: String,
    #[serde(default)]
    pub config: ControlValues,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceValidateResponse {
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized: Option<ControlValues>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Menu item presentation kind for `item_actions_v1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionEntryKind {
    #[default]
    Action,
    Toggle,
    Choice,
    Stepper,
    Info,
    #[serde(other)]
    Unknown,
}

/// Where an action entry appears in the context menu.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionTargetScope {
    #[default]
    SingleBillboard,
    MultiBillboard,
    Folder,
    Space,
    #[serde(other)]
    Unknown,
}

/// Declarative predicate evaluated locally against a point's interned capability bits.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum CapPredicate {
    Has {
        cap: String,
    },
    All {
        predicates: Vec<CapPredicate>,
    },
    Any {
        predicates: Vec<CapPredicate>,
    },
    Not {
        predicate: Box<CapPredicate>,
    },
    Always,
    #[serde(other)]
    Unknown,
}

impl CapPredicate {
    /// Evaluates against a point's `caps` indices and the snapshot's `cap_table`.
    pub fn evaluate(&self, caps: &[u16], cap_table: &[String]) -> bool {
        match self {
            Self::Always => true,
            Self::Has { cap } => caps.iter().any(|&idx| {
                cap_table
                    .get(usize::from(idx))
                    .is_some_and(|entry| entry == cap)
            }),
            Self::All { predicates } => {
                predicates.iter().all(|pred| pred.evaluate(caps, cap_table))
            }
            Self::Any { predicates } => {
                predicates.iter().any(|pred| pred.evaluate(caps, cap_table))
            }
            Self::Not { predicate } => !predicate.evaluate(caps, cap_table),
            Self::Unknown => false,
        }
    }
}

/// Declared typed-effect kinds a viewer must support before showing an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectKind {
    CopyText,
    OpenUrl,
    RevealPath,
    OpenPath,
    OpenSources,
    PatchLayoutControls,
    Toast,
    SetActionState,
    #[serde(other)]
    Unknown,
}

/// Static action entry advertised by `GET /actions/catalog` or live `GET /items/{key}/actions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionDescriptor {
    pub id: String,
    pub plugin_id: String,
    pub label: String,
    #[serde(default)]
    pub section: String,
    #[serde(default)]
    pub kind: ActionEntryKind,
    #[serde(default)]
    pub scope: ActionTargetScope,
    #[serde(default = "default_cap_predicate")]
    pub when: CapPredicate,
    #[serde(default)]
    pub effects: Vec<EffectKind>,
    /// When `true`, the viewer fetches per-item state on menu open and subscribes
    /// to live `action_state` updates for this action.
    #[serde(default)]
    pub dynamic_state: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default)]
    pub disabled: bool,
    /// When `true`, the viewer hides this action from context menus until a live
    /// `action.state` reply explicitly sets `hidden: false`.
    #[serde(default)]
    pub hidden: bool,
    /// `true` only when populated by an authoritative live `action.state` reply
    /// rather than a static catalog or error fallback.
    #[serde(default)]
    pub state_authoritative: bool,
    /// Explicit per-item job state when reported by a live `action.state` reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_state: Option<ActionJobState>,
}

fn default_cap_predicate() -> CapPredicate {
    CapPredicate::Always
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionCatalogResponse {
    #[serde(default)]
    pub actions: Vec<ActionDescriptor>,
    /// Canonical local directory approved by the host for saved catalog downloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog_downloads_directory: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenSourcesMode {
    #[default]
    Replace,
    Add,
    #[serde(other)]
    Unknown,
}

/// Typed effect returned by `POST /items/action`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TypedEffect {
    CopyText {
        text: String,
    },
    OpenUrl {
        url: String,
    },
    RevealPath {
        path: String,
    },
    OpenPath {
        path: String,
    },
    OpenSources {
        entries: Vec<SourceEntry>,
        #[serde(default)]
        mode: OpenSourcesMode,
        #[serde(default)]
        push_history: bool,
    },
    PatchLayoutControls {
        layout_id: String,
        #[serde(default)]
        values: ControlValues,
    },
    Toast {
        message: String,
        #[serde(default)]
        is_error: bool,
    },
    SetActionState {
        job_id: String,
        state: ActionJobState,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionJobStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionJobState {
    pub status: ActionJobStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionExecuteRequest {
    pub action_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default)]
    pub point_keys: Vec<String>,
    #[serde(default)]
    pub current_entries: Vec<SourceEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_directory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<ControlValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_position: Option<[f32; 3]>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionExecuteResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(default)]
    pub effects: Vec<TypedEffect>,
}

// ---------------------------------------------------------------------------
// Plugin management wire types (`/plugins/*`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginRuntimeKind {
    Rust,
    Python,
    Go,
    Luau,
    Wasm,
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginRole {
    Source,
    Enricher,
    Layout,
    Action,
    Viewer,
    Reactive,
    #[serde(other)]
    Unknown,
}

/// Surface kinds a sandboxed viewer-side Wasm module may request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewerSurfaceKind {
    Ui,
    #[serde(rename = "scene_3d", alias = "scene3d")]
    Scene3d,
    PixelBuffer,
    #[serde(other)]
    Unknown,
}

/// Resource limits for a sandboxed viewer-side Wasm module, clamped by both
/// host and viewer against hard safety ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewerModuleLimits {
    pub max_memory_mib: u32,
    pub max_fuel_per_frame: u64,
    pub max_init_fuel: u64,
    pub max_ui_nodes: u32,
    pub max_scene_primitives: u32,
    pub max_pixel_buffers: u32,
    pub max_pixel_width: u32,
    pub max_pixel_height: u32,
    pub max_pixel_bytes_total: u32,
    pub max_tick_hz: u32,
}

impl ViewerModuleLimits {
    pub const HARD_MAX_MEMORY_MIB: u32 = 64;
    pub const HARD_MAX_FUEL_PER_FRAME: u64 = 8_000_000;
    pub const HARD_MAX_INIT_FUEL: u64 = 100_000_000;
    pub const HARD_MAX_UI_NODES: u32 = 512;
    pub const HARD_MAX_SCENE_PRIMITIVES: u32 = 2_048;
    pub const HARD_MAX_PIXEL_BUFFERS: u32 = 4;
    pub const HARD_MAX_PIXEL_WIDTH: u32 = 1_024;
    pub const HARD_MAX_PIXEL_HEIGHT: u32 = 1_024;
    pub const HARD_MAX_PIXEL_BYTES_TOTAL: u32 = 16 * 1024 * 1024;
    pub const HARD_MAX_TICK_HZ: u32 = 60;

    /// Returns a copy clamped within the non-negotiable sandbox ceilings.
    pub fn clamped(self) -> Self {
        Self {
            max_memory_mib: self.max_memory_mib.clamp(1, Self::HARD_MAX_MEMORY_MIB),
            max_fuel_per_frame: self
                .max_fuel_per_frame
                .clamp(10_000, Self::HARD_MAX_FUEL_PER_FRAME),
            max_init_fuel: self.max_init_fuel.clamp(100_000, Self::HARD_MAX_INIT_FUEL),
            max_ui_nodes: self.max_ui_nodes.min(Self::HARD_MAX_UI_NODES),
            max_scene_primitives: self
                .max_scene_primitives
                .min(Self::HARD_MAX_SCENE_PRIMITIVES),
            max_pixel_buffers: self.max_pixel_buffers.min(Self::HARD_MAX_PIXEL_BUFFERS),
            max_pixel_width: self.max_pixel_width.min(Self::HARD_MAX_PIXEL_WIDTH),
            max_pixel_height: self.max_pixel_height.min(Self::HARD_MAX_PIXEL_HEIGHT),
            max_pixel_bytes_total: self
                .max_pixel_bytes_total
                .min(Self::HARD_MAX_PIXEL_BYTES_TOTAL),
            max_tick_hz: self.max_tick_hz.clamp(1, Self::HARD_MAX_TICK_HZ),
        }
    }
}

impl Default for ViewerModuleLimits {
    fn default() -> Self {
        Self {
            max_memory_mib: 16,
            max_fuel_per_frame: 2_000_000,
            max_init_fuel: 50_000_000,
            max_ui_nodes: 256,
            max_scene_primitives: 512,
            max_pixel_buffers: 2,
            max_pixel_width: 512,
            max_pixel_height: 512,
            max_pixel_bytes_total: 4 * 1024 * 1024,
            max_tick_hz: 30,
        }
    }
}

/// Allowlisted backend HTTP route exposed to a hybrid plugin's viewer module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewerHttpRoute {
    pub prefix: String,
    #[serde(default)]
    pub methods: Vec<String>,
}

/// Compact viewer-module status included inside [`PluginSummary`] and install plans.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewerModuleSummary {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub surfaces: Vec<ViewerSurfaceKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Validated viewer-side module descriptor served by `GET /viewer-plugins`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewerModuleDescriptor {
    pub plugin_id: String,
    pub plugin_alias: String,
    pub plugin_name: String,
    pub plugin_version: String,
    pub plugin_runtime: PluginRuntimeKind,
    pub module_id: String,
    pub qualified_id: String,
    pub label: String,
    #[serde(default)]
    pub description: String,
    pub wit_world: String,
    pub sha256: String,
    pub byte_len: u64,
    #[serde(default)]
    pub surfaces: Vec<ViewerSurfaceKind>,
    #[serde(default)]
    pub permissions: Vec<String>,
    #[serde(default)]
    pub limits: ViewerModuleLimits,
    #[serde(default = "default_true")]
    pub default_visible: bool,
    #[serde(default)]
    pub config_rev: u64,
    #[serde(default)]
    pub settings: ControlValues,
    pub artifact_url: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backend_actions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backend_http_routes: Vec<ViewerHttpRoute>,
}

/// Host validation failure for an enabled plugin's viewer module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewerModuleLoadError {
    pub plugin_id: String,
    pub plugin_alias: String,
    pub module_id: String,
    pub message: String,
}

/// Response returned by `GET /viewer-plugins`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ViewerModulesListResponse {
    pub rev: u64,
    #[serde(default)]
    pub modules: Vec<ViewerModuleDescriptor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<ViewerModuleLoadError>,
}

/// User decision for a dynamic local source approval prompt (`POST /sources/approval`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceApprovalDecision {
    AllowOnce,
    AllowAlways,
    Deny,
}

/// Request payload for `POST /sources/approval`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceApprovalSubmit {
    pub session_id: String,
    pub request_id: String,
    pub decision: SourceApprovalDecision,
}

fn default_true() -> bool {
    true
}

fn is_zero_usize(value: &usize) -> bool {
    *value == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginStatus {
    Running,
    Disabled,
    Starting,
    Building,
    Crashed,
    Error,
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginSummary {
    /// Canonical plugin id (`builtin:shapes`, `github.com/owner/repo`, `path:/dir`).
    pub id: String,
    /// Host-assigned unique local alias used for control/facet prefixes.
    pub alias: String,
    pub name: String,
    pub version: String,
    #[serde(default)]
    pub description: String,
    pub runtime: PluginRuntimeKind,
    #[serde(default)]
    pub roles: Vec<PluginRole>,
    pub enabled: bool,
    pub builtin: bool,
    pub status: PluginStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_message: Option<String>,
    /// The plugin's worker is running but has missed several health checks in
    /// a row. Calls are still routed to it; `status_message` says when it
    /// last missed one.
    #[serde(default, skip_serializing_if = "crate::is_false")]
    pub not_responding: bool,
    #[serde(default)]
    pub dependencies: Vec<String>,
    #[serde(default)]
    pub dependents: Vec<String>,
    #[serde(default)]
    pub permissions: Vec<String>,
    /// True for Rust, Python, and Go plugins (OS-trusted); false for sandboxed Luau.
    #[serde(default)]
    pub os_trusted: bool,
    /// Optional Schema v2 configuration panel for this plugin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_panel: Option<ControlPanel>,
    #[serde(default)]
    pub can_rollback: bool,
    /// The package manager can install newer releases: a GitHub plugin, or a
    /// built-in that declares an update source.
    #[serde(default)]
    pub updatable: bool,
    /// A built-in running an installed update instead of its bundled copy;
    /// uninstalling it returns to the bundled copy.
    #[serde(default)]
    pub bundled_override: bool,
    /// Sandboxed viewer-side modules declared by this plugin, if any.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub viewer_modules: Vec<ViewerModuleSummary>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginsListResponse {
    #[serde(default)]
    pub plugins: Vec<PluginSummary>,
    #[serde(default)]
    pub rollback_available: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginPreviewOp {
    Enable,
    Disable,
    Update,
    Uninstall,
    Rollback,
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginPreviewRequest {
    pub op: PluginPreviewOp,
    #[serde(default)]
    pub plugin_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<String>,
}

/// Describes how a proposed plugin change affects layouts, view-key controls,
/// and dependent plugins so the viewer can dry-run arrangement migration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginPreviewResponse {
    #[serde(default)]
    pub proposed_layout_ids: Vec<String>,
    /// Layout IDs belonging to plugins whose version or commit changes in this
    /// preview (so an absent `proposed_view_controls` entry marks unknown
    /// incoming controls only for changing layouts, not untouched ones).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed_layout_ids: Vec<String>,
    #[serde(default)]
    pub proposed_view_controls: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub item_key_scheme_changes: Vec<String>,
    #[serde(default)]
    pub affected_dependents: Vec<String>,
    #[serde(default)]
    pub blocked_by_dependents: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginResolveRequest {
    /// GitHub specifier (`owner/repo[@ref]`, `owner/repo//subdir[@ref]`) or `path:/abs/dir`.
    pub spec: String,
    #[serde(default)]
    pub update_all: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginInstallPlanNode {
    pub id: String,
    pub alias: String,
    pub name: String,
    pub version: String,
    pub commit_sha: String,
    pub runtime: PluginRuntimeKind,
    pub manifest_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_sha256: Option<String>,
    pub build_recipe: String,
    #[serde(default)]
    pub permissions: Vec<String>,
    #[serde(default)]
    pub added_permissions: Vec<String>,
    pub os_trusted: bool,
    pub digest_verified: bool,
    #[serde(default)]
    pub is_update: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_version: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub viewer_module_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub viewer_modules: Vec<ViewerModuleSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginResolveResponse {
    pub plan_id: String,
    pub lockfile_generation: u64,
    #[serde(default)]
    pub nodes: Vec<PluginInstallPlanNode>,
    #[serde(default)]
    pub disclosure: String,
    #[serde(default)]
    pub preflight_errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginInstallRequest {
    pub plan_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PluginInstallEvent {
    Progress {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        plugin_id: Option<String>,
        message: String,
    },
    Log {
        plugin_id: String,
        line: String,
    },
    Done {
        plugins: Vec<PluginSummary>,
    },
    Error {
        message: String,
    },
    Heartbeat,
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginMutateRequest {
    #[serde(default)]
    pub cascade: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginConfigRequest {
    #[serde(default)]
    pub values: ControlValues,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginLogsResponse {
    pub plugin_id: String,
    #[serde(default)]
    pub lines: Vec<String>,
}

/// Request body for `POST /plugins/{id}/legacy-axes` (`plugin.legacy_axes` RPC).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LegacyAxesRequest {
    #[serde(default)]
    pub axes: ControlValues,
    #[serde(default)]
    pub source_entries: Vec<SourceEntry>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub has_url_sources: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url_alias: Option<String>,
}

/// One axis position (`0` = X, `1` = Y, `2` = Z) whose legacy index could not be
/// resolved unambiguously to a single facet key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyAxisAmbiguity {
    /// Axis position in X/Y/Z order (`0`, `1`, or `2`).
    pub index: usize,
    #[serde(default)]
    pub candidates: Vec<String>,
    #[serde(default)]
    pub reason: String,
}

/// Typed reply from `POST /plugins/{id}/legacy-axes` (`plugin.legacy_axes` RPC).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyAxesResponse {
    /// Resolved facet keys in X/Y/Z order; `None` when unresolved or ambiguous.
    #[serde(default)]
    pub axes: Vec<Option<String>>,
    #[serde(default)]
    pub ambiguous: Vec<LegacyAxisAmbiguity>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_key_canonical_json_is_order_independent_for_sources() {
        let a = SourceEntry {
            plugin_id: "core.local_fs".to_owned(),
            entry_id: "1".to_owned(),
            config: BTreeMap::from([("path".to_owned(), ControlValue::Text("/a".to_owned()))]),
        };
        let b = SourceEntry {
            plugin_id: "builtin:url-catalog".to_owned(),
            entry_id: "2".to_owned(),
            config: BTreeMap::from([(
                "url".to_owned(),
                ControlValue::Text("https://example.com".to_owned()),
            )]),
        };
        let first = ViewKeyInput {
            sources: vec![a.clone(), b.clone()],
            layout_id: "builtin:shapes".to_owned(),
            view_values: BTreeMap::from([(
                "shapes::shape".to_owned(),
                ControlValue::Text("sphere".to_owned()),
            )]),
        };
        let second = ViewKeyInput {
            sources: vec![b, a],
            layout_id: "builtin:shapes".to_owned(),
            view_values: first.view_values.clone(),
        };
        assert_eq!(first.canonical_json(), second.canonical_json());
    }

    #[test]
    fn visible_when_evaluates_paging_and_boolean_predicates() {
        let pred = VisibleWhen::Contains {
            field: "url".to_owned(),
            value: "*".to_owned(),
        };
        let mut values = ControlValues::new();
        values.insert(
            "url".to_owned(),
            ControlValue::Text("https://example.com/gallery".to_owned()),
        );
        assert!(!pred.evaluate(&values));
        values.insert(
            "url".to_owned(),
            ControlValue::Text("https://example.com/gallery/*".to_owned()),
        );
        assert!(pred.evaluate(&values));

        let compound = VisibleWhen::All {
            predicates: vec![
                pred,
                VisibleWhen::Truthy {
                    field: "enabled".to_owned(),
                },
            ],
        };
        assert!(!compound.evaluate(&values));
        values.insert("enabled".to_owned(), ControlValue::Bool(true));
        assert!(compound.evaluate(&values));
    }

    #[test]
    fn cap_predicate_evaluates_against_interned_cap_table() {
        let table = vec!["origin:url-catalog".to_owned(), "web:streamed".to_owned()];
        let pred = CapPredicate::All {
            predicates: vec![
                CapPredicate::Has {
                    cap: "origin:url-catalog".to_owned(),
                },
                CapPredicate::Not {
                    predicate: Box::new(CapPredicate::Has {
                        cap: "web:downloaded".to_owned(),
                    }),
                },
            ],
        };
        assert!(pred.evaluate(&[0, 1], &table));
        assert!(!pred.evaluate(&[1], &table));
    }
}
