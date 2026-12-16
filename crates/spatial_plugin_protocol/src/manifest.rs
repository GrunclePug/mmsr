//! Plugin manifest (`spatial-plugin.toml`), lockfile (`plugins.lock.toml`),
//! and user configuration (`plugins.toml`) schemas.

use std::collections::{BTreeMap, BTreeSet};

use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spatial_api::{
    ActionEntryKind, ActionTargetScope, CapPredicate, ControlValues, EffectKind, PluginRole,
    PluginRuntimeKind,
};
pub use spatial_api::{ViewerModuleLimits as ViewerModuleLimitsDecl, ViewerSurfaceKind};
use thiserror::Error;

use crate::content::{RepresentationAccessKind, RepresentationRole, ScoreAxisPolicy};
use crate::identity::{validate_slug, CanonicalPluginId, PluginAlias};
use crate::reactive::{
    ViewportEventKind, DEFAULT_DEDUP_RADIUS_MILLICUBES, DEFAULT_DWELL_MS,
    DEFAULT_LOOK_AHEAD_MILLICUBES, DEFAULT_UNPROJECT_K, MAX_DEDUP_RADIUS_MILLICUBES, MAX_DWELL_MS,
    MAX_LOOK_AHEAD_MILLICUBES, MAX_UNPROJECT_K, MIN_DEDUP_RADIUS_MILLICUBES, MIN_DWELL_MS,
};
use crate::resources::{ResolvedResourceProfile, ResourceProfile, MAX_GPU_INDEX};

pub const MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const LOCKFILE_SCHEMA_VERSION: u32 = 1;
pub const MAX_VIEWER_MODULES_PER_PLUGIN: usize = 4;
pub const MAX_SUBSCRIBE_CHANNELS: usize = 32;
pub const SUPPORTED_VIEWER_WIT_WORLD: &str = "spatial:viewer/plugin@1.0.0";

#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("failed to parse TOML: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("unsupported schema_version {0} (expected {MANIFEST_SCHEMA_VERSION})")]
    UnsupportedSchemaVersion(u32),
    #[error("invalid manifest field `{0}`: {1}")]
    InvalidField(&'static str, String),
}

/// Ordered content representation selector declared by an enricher.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptSelector {
    pub role: RepresentationRole,
    #[serde(default)]
    pub mime: Vec<String>,
    #[serde(default)]
    pub access: Vec<RepresentationAccessKind>,
    /// Opt-in flag allowing the host to ask the owning source for a bounded
    /// local file copy (`media.fetch`) when only a `PluginStream` exists.
    #[serde(default)]
    pub fetch: bool,
    /// Optional file extensions admitted by `core.local_fs` when this plugin
    /// is enabled (lowercase without leading dot, e.g. `"pdf"`, `"mp3"`).
    #[serde(default)]
    pub extensions: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDecl {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub uses_browser_cookies: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<ResourceProfile>,
}

/// Primary compute resource class consumed by a plugin enricher.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnricherResource {
    #[default]
    Cpu,
    Gpu,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnricherDecl {
    pub id: String,
    #[serde(default)]
    pub accepts: Vec<AcceptSelector>,
    #[serde(default)]
    pub requires_facets: Vec<String>,
    #[serde(default)]
    pub provides: Vec<String>,
    /// Deterministic tie-breaker when settling `std.*` facet conflicts (higher wins).
    #[serde(default)]
    pub priority: i32,
    /// Optional cache schema version declared by the plugin; plugins own their
    /// cache fingerprinting and cleanup of superseded cache versions.
    #[serde(default)]
    pub cache_version: Option<String>,
    /// Primary resource lane used by the host scheduler (`cpu` by default).
    #[serde(default)]
    pub resources: EnricherResource,
    /// Can restore a layout's inputs from cache without starting inference.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub supports_cache_only: bool,
    /// Optional explicit resource profile overriding plugin-level `[resources]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<ResourceProfile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutDecl {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub score_axis: ScoreAxisPolicy,
    /// Facet dependencies used to decide when to run the layout again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facet_inputs: Option<LayoutFacetInputs>,
    /// Optional legacy control id mapping for one-time arrangement migration.
    #[serde(default)]
    pub legacy_control_map: BTreeMap<String, String>,
    /// Whether this layout implements `layout.unproject`.
    #[serde(default)]
    pub supports_unproject: bool,
    /// Optional explicit resource profile overriding plugin-level `[resources]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<ResourceProfile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LayoutFacetInputs {
    /// The layout receives only these columns.
    Fixed(Vec<String>),
    /// The layout can list every column, but uses values only for its axes.
    Axes {
        controls: Vec<String>,
        #[serde(default)]
        dependencies: BTreeMap<String, Vec<String>>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionDecl {
    pub id: String,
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
    #[serde(default)]
    pub dynamic_state: bool,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<ResourceProfile>,
}

/// Sandboxed viewer-side WebAssembly component module declared in `[[viewer_modules]]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewerModuleDecl {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub description: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default = "default_viewer_wit_world")]
    pub wit_world: String,
    #[serde(default)]
    pub surfaces: Vec<ViewerSurfaceKind>,
    #[serde(default = "default_true")]
    pub default_visible: bool,
    #[serde(default)]
    pub limits: ViewerModuleLimitsDecl,
}

fn default_viewer_wit_world() -> String {
    SUPPORTED_VIEWER_WIT_WORLD.to_owned()
}

/// Reactive session subscription declared in `[reactive]` (`Eq`-safe via integer millicubes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReactiveDecl {
    pub id: String,
    pub label: String,
    pub description: String,
    pub viewport_events: Vec<ViewportEventKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_dwell_ms: Option<u32>,
    /// Minimum spacing in millicubes (`1000` = `1.0` cube; default `1500`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dedup_radius_millicubes: Option<u32>,
    /// Forward gaze look-ahead distance in millicubes (`3000` = `3.0` cubes).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub look_ahead_millicubes: Option<u32>,
    pub attach_unproject: bool,
    pub unproject_k: u32,
    pub include_embedding: bool,
    pub include_facets: bool,
    pub has_panel: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<ResourceProfile>,
}

impl Default for ReactiveDecl {
    fn default() -> Self {
        Self {
            id: String::new(),
            label: String::new(),
            description: String::new(),
            viewport_events: Vec::new(),
            default_dwell_ms: None,
            dedup_radius_millicubes: None,
            look_ahead_millicubes: None,
            attach_unproject: true,
            unproject_k: DEFAULT_UNPROJECT_K,
            include_embedding: false,
            include_facets: false,
            has_panel: false,
            resource_profile: None,
        }
    }
}

impl ReactiveDecl {
    pub fn effective_dwell_ms(&self) -> u32 {
        self.default_dwell_ms
            .unwrap_or(DEFAULT_DWELL_MS)
            .clamp(MIN_DWELL_MS, MAX_DWELL_MS)
    }

    pub fn effective_dedup_radius_cube(&self) -> f32 {
        self.dedup_radius_millicubes
            .unwrap_or(DEFAULT_DEDUP_RADIUS_MILLICUBES)
            .clamp(MIN_DEDUP_RADIUS_MILLICUBES, MAX_DEDUP_RADIUS_MILLICUBES) as f32
            / 1000.0
    }

    pub fn effective_look_ahead_cubes(&self) -> f32 {
        self.look_ahead_millicubes
            .unwrap_or(DEFAULT_LOOK_AHEAD_MILLICUBES)
            .min(MAX_LOOK_AHEAD_MILLICUBES) as f32
            / 1000.0
    }

    pub fn effective_unproject_k(&self) -> u32 {
        self.unproject_k.min(MAX_UNPROJECT_K)
    }
}

fn default_cap_predicate() -> CapPredicate {
    CapPredicate::Always
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PluginPermissions {
    pub filesystem: Vec<String>,
    pub network: Vec<String>,
    pub browser_cookies: bool,
    pub gpu: bool,
    pub catalog_read: bool,
    pub subprocesses: Vec<String>,
    pub viewer_ui: bool,
    pub viewer_scene_3d: bool,
    pub viewer_pixel_buffer: bool,
    pub viewer_scene_read: bool,
    pub viewer_input: bool,
    pub viewer_morph: bool,
    pub viewer_scenery: bool,
    pub viewer_dispatch_actions: Vec<String>,
    pub viewer_plugin_http: Vec<HttpRouteDecl>,
    pub viewport_events: bool,
    pub session_points: bool,
    pub manage_local_sources: bool,
}

impl PluginPermissions {
    /// Human-readable permission summary lines for the approval UI.
    pub fn display_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        for scope in &self.filesystem {
            out.push(format!("filesystem:{scope}"));
        }
        for net in &self.network {
            out.push(format!("network:{net}"));
        }
        if self.browser_cookies {
            out.push("browser_cookies".to_owned());
        }
        if self.catalog_read {
            out.push("catalog_read".to_owned());
        }
        if self.gpu {
            out.push("gpu".to_owned());
        }
        for proc_name in &self.subprocesses {
            out.push(format!("subprocess:{proc_name}"));
        }
        if self.viewer_ui {
            out.push("viewer:ui".to_owned());
        }
        if self.viewer_scene_3d {
            out.push("viewer:scene_3d".to_owned());
        }
        if self.viewer_pixel_buffer {
            out.push("viewer:pixel_buffer".to_owned());
        }
        if self.viewer_scene_read {
            out.push("viewer:scene_read".to_owned());
        }
        if self.viewer_input {
            out.push("viewer:input".to_owned());
        }
        if self.viewer_morph {
            out.push("viewer:morph".to_owned());
        }
        if self.viewer_scenery {
            out.push("viewer:scenery".to_owned());
        }
        for action_id in &self.viewer_dispatch_actions {
            out.push(format!("viewer:dispatch_action:{action_id}"));
        }
        for route in &self.viewer_plugin_http {
            for method in &route.methods {
                out.push(format!("viewer:http:{}:{}", method.as_str(), route.prefix));
            }
        }
        if self.viewport_events {
            out.push("viewport_events".to_owned());
        }
        if self.session_points {
            out.push("session_points".to_owned());
        }
        if self.manage_local_sources {
            out.push("manage_local_sources".to_owned());
        }
        out.sort();
        out.dedup();
        out
    }

    /// True if any host-side OS or session permission is requested.
    pub fn has_host_permissions(&self) -> bool {
        !self.filesystem.is_empty()
            || !self.network.is_empty()
            || self.browser_cookies
            || self.gpu
            || self.catalog_read
            || !self.subprocesses.is_empty()
            || self.viewport_events
            || self.session_points
            || self.manage_local_sources
            || !self.viewer_dispatch_actions.is_empty()
            || !self.viewer_plugin_http.is_empty()
    }

    /// Stable SHA-256 digest of the canonical permission set.
    pub fn digest(&self) -> String {
        let lines = self.display_lines();
        let mut hasher = Sha256::new();
        for line in lines {
            hasher.update(line.as_bytes());
            hasher.update(b"\n");
        }
        hex::encode(hasher.finalize())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencySpec {
    pub version: VersionReq,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAssetDecl {
    /// Target triple (e.g. `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`).
    pub target: String,
    pub url: String,
    pub sha256: String,
    /// Relative executable path inside an extracted archive, or empty for raw binaries.
    #[serde(default)]
    pub binary_path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum HttpMethod {
    Get,
    Post,
}

impl HttpMethod {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
        }
    }
}

/// Segment-boundary prefix for requests handled by a plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpRouteDecl {
    pub prefix: String,
    pub methods: Vec<HttpMethod>,
}

impl HttpRouteDecl {
    pub fn matches(&self, method: HttpMethod, path: &str) -> bool {
        self.methods.contains(&method) && http_prefix_matches(&self.prefix, path)
    }
}

pub fn http_prefix_matches(prefix: &str, path: &str) -> bool {
    path == prefix
        || path
            .strip_prefix(prefix)
            .is_some_and(|tail| tail.starts_with('/'))
}

/// Literal, normalized prefixes used in manifests and upstream configuration.
pub fn valid_http_prefix(prefix: &str) -> bool {
    prefix.strip_prefix('/').is_some_and(|tail| {
        tail.split('/').all(|segment| {
            !segment.is_empty()
                && !matches!(segment, "." | "..")
                && segment.bytes().all(|byte| {
                    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~')
                })
        })
    })
}

const CORE_HTTP_PREFIXES: &[&str] = &[
    "/health",
    "/projection",
    "/catalog/stream",
    "/catalog/cancel",
    "/tasks",
    "/viewport",
    "/media",
    "/plugins",
    "/viewer-plugins",
    "/resources",
    "/sources",
    "/actions",
    "/items",
];

/// Parsed and validated `spatial-plugin.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub version: Version,
    #[serde(default)]
    pub description: String,
    pub host_api: VersionReq,
    #[serde(default)]
    pub license: Option<String>,
    pub runtime: PluginRuntimeKind,
    #[serde(default)]
    pub entry: String,
    #[serde(default = "default_true")]
    pub default_enabled: bool,
    #[serde(default)]
    pub http_routes: Vec<HttpRouteDecl>,
    #[serde(default)]
    pub yanked: bool,
    /// Supported target platforms (`linux`, `macos`, `windows`); empty means all.
    #[serde(default)]
    pub platforms: Vec<String>,
    #[serde(default, skip_serializing_if = "ResourceProfile::is_default")]
    pub resources: ResourceProfile,
    #[serde(default)]
    pub sources: Vec<SourceDecl>,
    #[serde(default)]
    pub enrichers: Vec<EnricherDecl>,
    #[serde(default)]
    pub layouts: Vec<LayoutDecl>,
    #[serde(default)]
    pub actions: Vec<ActionDecl>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub viewer_modules: Vec<ViewerModuleDecl>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reactive: Option<ReactiveDecl>,
    /// Plugin-namespaced metadata channels this plugin subscribes to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subscribe_channels: Vec<String>,
    #[serde(default)]
    pub permissions: PluginPermissions,
    #[serde(default)]
    pub dependencies: BTreeMap<String, DependencySpec>,
    /// Required host toolchains checked at preflight (`cargo`, `go`, `python`, `uv`, `ffmpeg`).
    #[serde(default)]
    pub requires: BTreeMap<String, String>,
    #[serde(default)]
    pub assets: Vec<ReleaseAssetDecl>,
    /// Optional plugin-defined cache schema version string.
    #[serde(default)]
    pub cache_version: Option<String>,
    /// GitHub repository (`github.com/<owner>/<repo>[//<subdir>]`) whose
    /// release tags a bundled `builtin:` plugin may be updated from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update_source: Option<String>,
}

/// Accepts only an explicit `github.com/<owner>/<repo>[//<subdir>]` spec.
fn parse_update_source(raw: &str) -> Result<CanonicalPluginId, String> {
    if !raw.starts_with("github.com/") {
        return Err(format!(
            "`{raw}` must be a `github.com/<owner>/<repo>[//<subdir>]` repository"
        ));
    }
    match CanonicalPluginId::parse(raw) {
        Ok(id @ CanonicalPluginId::GitHub { .. }) => Ok(id),
        Ok(_) => Err(format!("`{raw}` is not a GitHub repository")),
        Err(error) => Err(error.to_string()),
    }
}

fn default_schema_version() -> u32 {
    MANIFEST_SCHEMA_VERSION
}

impl PluginManifest {
    pub fn parse_toml(raw: &str) -> Result<Self, ManifestError> {
        let mut manifest: Self = toml::from_str(raw)?;
        if manifest.name.is_empty() {
            manifest.name = manifest.id.clone();
        }
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(ManifestError::UnsupportedSchemaVersion(self.schema_version));
        }
        validate_slug(&self.id)
            .map_err(|reason| ManifestError::InvalidField("id", reason.to_owned()))?;
        if self.runtime == PluginRuntimeKind::Unknown {
            return Err(ManifestError::InvalidField(
                "runtime",
                "expected rust, python, go, luau, or wasm".to_owned(),
            ));
        }
        if self.has_host_worker() {
            if self.entry.trim().is_empty() {
                return Err(ManifestError::InvalidField(
                    "entry",
                    "entry path must not be empty".to_owned(),
                ));
            }
            if self.entry.contains("..") {
                return Err(ManifestError::InvalidField(
                    "entry",
                    "entry path must not traverse parent directories".to_owned(),
                ));
            }
        } else {
            if !self.entry.trim().is_empty() {
                return Err(ManifestError::InvalidField(
                    "entry",
                    "wasm viewer-only plugins must omit `entry`".to_owned(),
                ));
            }
            if self.viewer_modules.is_empty() {
                return Err(ManifestError::InvalidField(
                    "viewer_modules",
                    "wasm plugins must declare at least one [[viewer_modules]] entry".to_owned(),
                ));
            }
            if !self.sources.is_empty()
                || !self.enrichers.is_empty()
                || !self.layouts.is_empty()
                || !self.actions.is_empty()
                || !self.http_routes.is_empty()
                || self.reactive.is_some()
                || !self.subscribe_channels.is_empty()
            {
                return Err(ManifestError::InvalidField(
                    "runtime",
                    "wasm viewer-only plugins must not declare host roles, http_routes, or subscribe_channels"
                        .to_owned(),
                ));
            }
            if self.permissions.has_host_permissions() {
                return Err(ManifestError::InvalidField(
                    "permissions",
                    "wasm viewer-only plugins must not request host permissions".to_owned(),
                ));
            }
            if !self.resources.is_default() {
                return Err(ManifestError::InvalidField(
                    "resources",
                    "wasm viewer-only plugins must not declare host [resources]".to_owned(),
                ));
            }
        }
        for route in &self.http_routes {
            if route.methods.is_empty() || !valid_http_prefix(&route.prefix) {
                return Err(ManifestError::InvalidField(
                    "http_routes",
                    format!(
                        "expected a normalized prefix and at least one method: {:?}",
                        route.prefix
                    ),
                ));
            }
            if CORE_HTTP_PREFIXES.iter().any(|core| {
                http_prefix_matches(core, &route.prefix) || http_prefix_matches(&route.prefix, core)
            }) {
                return Err(ManifestError::InvalidField(
                    "http_routes",
                    format!("prefix {:?} overlaps a core route", route.prefix),
                ));
            }
        }
        self.validate_resources()?;
        self.validate_viewer_modules()?;
        self.validate_reactive()?;
        self.validate_subscribe_channels()?;
        if let Some(raw) = &self.update_source {
            parse_update_source(raw)
                .map_err(|reason| ManifestError::InvalidField("update_source", reason))?;
        }
        for dep_key in self.dependencies.keys() {
            let parsed = CanonicalPluginId::parse(dep_key)
                .map_err(|err| ManifestError::InvalidField("dependencies", err.to_string()))?;
            if matches!(parsed, CanonicalPluginId::LocalPath(_)) {
                return Err(ManifestError::InvalidField(
                    "dependencies",
                    format!("transitive path dependency `{dep_key}` is forbidden"),
                ));
            }
        }
        Ok(())
    }

    fn validate_resources(&self) -> Result<(), ManifestError> {
        let check_profile =
            |field: &'static str, profile: &ResourceProfile| -> Result<(), ManifestError> {
                if profile.gpu_index.is_some_and(|idx| idx > MAX_GPU_INDEX) {
                    return Err(ManifestError::InvalidField(
                        field,
                        format!("gpu_index must be <= {MAX_GPU_INDEX}"),
                    ));
                }
                if profile.uses_gpu() && !self.permissions.gpu {
                    return Err(ManifestError::InvalidField(
                        field,
                        "GPU resource profile requires permissions.gpu = true".to_owned(),
                    ));
                }
                Ok(())
            };

        check_profile("resources", &self.resources)?;
        for src in &self.sources {
            if let Some(profile) = &src.resource_profile {
                check_profile("sources.resource_profile", profile)?;
            }
        }
        for enricher in &self.enrichers {
            if enricher.resources == EnricherResource::Gpu && !self.permissions.gpu {
                return Err(ManifestError::InvalidField(
                    "enrichers.resources",
                    "GPU enricher requires permissions.gpu = true".to_owned(),
                ));
            }
            if let Some(profile) = &enricher.resource_profile {
                check_profile("enrichers.resource_profile", profile)?;
            }
        }
        for layout in &self.layouts {
            if let Some(profile) = &layout.resource_profile {
                check_profile("layouts.resource_profile", profile)?;
            }
        }
        for action in &self.actions {
            if let Some(profile) = &action.resource_profile {
                check_profile("actions.resource_profile", profile)?;
            }
        }
        if let Some(reactive) = &self.reactive {
            if let Some(profile) = &reactive.resource_profile {
                check_profile("reactive.resource_profile", profile)?;
            }
        }
        Ok(())
    }

    fn validate_viewer_modules(&self) -> Result<(), ManifestError> {
        if self.viewer_modules.len() > MAX_VIEWER_MODULES_PER_PLUGIN {
            return Err(ManifestError::InvalidField(
                "viewer_modules",
                format!("at most {MAX_VIEWER_MODULES_PER_PLUGIN} viewer modules per plugin"),
            ));
        }
        let mut seen_ids = BTreeSet::new();
        for module in &self.viewer_modules {
            validate_slug(&module.id).map_err(|reason| {
                ManifestError::InvalidField("viewer_modules.id", reason.to_owned())
            })?;
            if !seen_ids.insert(module.id.as_str()) {
                return Err(ManifestError::InvalidField(
                    "viewer_modules.id",
                    format!("duplicate viewer module id `{}`", module.id),
                ));
            }
            if !is_valid_wasm_rel_path(&module.path) {
                return Err(ManifestError::InvalidField(
                    "viewer_modules.path",
                    format!(
                        "expected relative ASCII `.wasm` path without traversal: {:?}",
                        module.path
                    ),
                ));
            }
            if let Some(sha) = &module.sha256 {
                if !is_sha256_hex(sha) {
                    return Err(ManifestError::InvalidField(
                        "viewer_modules.sha256",
                        "sha256 must be 64 lowercase hexadecimal characters".to_owned(),
                    ));
                }
            }
            if let Some(url) = &module.url {
                if module.sha256.is_none() {
                    return Err(ManifestError::InvalidField(
                        "viewer_modules.url",
                        "viewer module `url` requires pinned `sha256`".to_owned(),
                    ));
                }
                if !is_allowed_viewer_module_url(url) {
                    return Err(ManifestError::InvalidField(
                        "viewer_modules.url",
                        "viewer module `url` must use https:// (or loopback http://)".to_owned(),
                    ));
                }
            }
            if module.wit_world != SUPPORTED_VIEWER_WIT_WORLD {
                return Err(ManifestError::InvalidField(
                    "viewer_modules.wit_world",
                    format!(
                        "unsupported wit_world `{}` (expected `{SUPPORTED_VIEWER_WIT_WORLD}`)",
                        module.wit_world
                    ),
                ));
            }
            if module.surfaces.is_empty() {
                return Err(ManifestError::InvalidField(
                    "viewer_modules.surfaces",
                    "viewer module must declare at least one surface".to_owned(),
                ));
            }
            let mut seen_surfaces = BTreeSet::new();
            for &surface in &module.surfaces {
                if !seen_surfaces.insert(surface) {
                    return Err(ManifestError::InvalidField(
                        "viewer_modules.surfaces",
                        "viewer module surfaces must not contain duplicates".to_owned(),
                    ));
                }
                let permitted = match surface {
                    ViewerSurfaceKind::Ui => self.permissions.viewer_ui,
                    ViewerSurfaceKind::Scene3d => self.permissions.viewer_scene_3d,
                    ViewerSurfaceKind::PixelBuffer => self.permissions.viewer_pixel_buffer,
                    ViewerSurfaceKind::Unknown => {
                        return Err(ManifestError::InvalidField(
                            "viewer_modules.surfaces",
                            "unknown viewer surface kind".to_owned(),
                        ));
                    }
                };
                if !permitted {
                    return Err(ManifestError::InvalidField(
                        "permissions",
                        format!("viewer surface {surface:?} requires matching viewer_* permission"),
                    ));
                }
            }
        }

        if !self.permissions.viewer_dispatch_actions.is_empty() {
            if self.viewer_modules.is_empty() {
                return Err(ManifestError::InvalidField(
                    "permissions.viewer_dispatch_actions",
                    "requires at least one [[viewer_modules]] entry".to_owned(),
                ));
            }
            for action_id in &self.permissions.viewer_dispatch_actions {
                if action_id == "*" {
                    return Err(ManifestError::InvalidField(
                        "permissions.viewer_dispatch_actions",
                        "wildcard `*` is forbidden; list explicit action IDs".to_owned(),
                    ));
                }
                if !self.actions.iter().any(|decl| decl.id == *action_id) {
                    return Err(ManifestError::InvalidField(
                        "permissions.viewer_dispatch_actions",
                        format!(
                            "action `{action_id}` must match an explicit [[actions]] id in this manifest"
                        ),
                    ));
                }
            }
        }

        if !self.permissions.viewer_plugin_http.is_empty() {
            if self.viewer_modules.is_empty() {
                return Err(ManifestError::InvalidField(
                    "permissions.viewer_plugin_http",
                    "requires at least one [[viewer_modules]] entry".to_owned(),
                ));
            }
            for allowed in &self.permissions.viewer_plugin_http {
                if allowed.methods.is_empty() || !valid_http_prefix(&allowed.prefix) {
                    return Err(ManifestError::InvalidField(
                        "permissions.viewer_plugin_http",
                        format!(
                            "expected normalized prefix and at least one method: {:?}",
                            allowed.prefix
                        ),
                    ));
                }
                for &method in &allowed.methods {
                    let covered = self.http_routes.iter().any(|host_route| {
                        host_route.methods.contains(&method)
                            && http_prefix_matches(&host_route.prefix, &allowed.prefix)
                    });
                    if !covered {
                        return Err(ManifestError::InvalidField(
                            "permissions.viewer_plugin_http",
                            format!(
                                "route `{} {}` must be a subset of this plugin's own http_routes",
                                method.as_str(),
                                allowed.prefix
                            ),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_reactive(&self) -> Result<(), ManifestError> {
        let Some(reactive) = &self.reactive else {
            return Ok(());
        };
        validate_slug(&reactive.id)
            .map_err(|reason| ManifestError::InvalidField("reactive.id", reason.to_owned()))?;
        if reactive.unproject_k > MAX_UNPROJECT_K {
            return Err(ManifestError::InvalidField(
                "reactive.unproject_k",
                format!("unproject_k must be <= {MAX_UNPROJECT_K}"),
            ));
        }
        if !reactive.viewport_events.is_empty() && !self.permissions.viewport_events {
            return Err(ManifestError::InvalidField(
                "permissions.viewport_events",
                "[reactive] viewport_events requires permissions.viewport_events = true".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_subscribe_channels(&self) -> Result<(), ManifestError> {
        if self.subscribe_channels.len() > MAX_SUBSCRIBE_CHANNELS {
            return Err(ManifestError::InvalidField(
                "subscribe_channels",
                format!("at most {MAX_SUBSCRIBE_CHANNELS} subscribed channels per plugin"),
            ));
        }
        let mut seen = BTreeSet::new();
        for channel in &self.subscribe_channels {
            if !valid_channel_name(channel) {
                return Err(ManifestError::InvalidField(
                    "subscribe_channels",
                    format!(
                        "invalid channel name `{channel}` (expected `[a-z0-9][a-z0-9._-]{{0,63}}`)"
                    ),
                ));
            }
            if !seen.insert(channel.as_str()) {
                return Err(ManifestError::InvalidField(
                    "subscribe_channels",
                    format!("duplicate channel `{channel}`"),
                ));
            }
        }
        Ok(())
    }

    /// Resolves effective static resource demand for a plugin entry by overlaying
    /// `entry_profile` on top of `[resources]` and lane defaults.
    pub fn effective_resource_profile(
        &self,
        entry_profile: Option<&ResourceProfile>,
        default_lane_gpu: bool,
    ) -> ResolvedResourceProfile {
        match entry_profile {
            Some(override_profile) => self.resources.merge(override_profile),
            None => self.resources.clone(),
        }
        .resolve(default_lane_gpu)
    }

    /// Resolves the effective static resource profile for an enricher declaration.
    pub fn enricher_resource_profile(&self, decl: &EnricherDecl) -> ResolvedResourceProfile {
        self.effective_resource_profile(
            decl.resource_profile.as_ref(),
            decl.resources == EnricherResource::Gpu,
        )
    }

    /// Infers the roles this plugin implements from its manifest declarations.
    pub fn roles(&self) -> Vec<PluginRole> {
        let mut roles = Vec::new();
        if !self.sources.is_empty() {
            roles.push(PluginRole::Source);
        }
        if !self.enrichers.is_empty() {
            roles.push(PluginRole::Enricher);
        }
        if !self.layouts.is_empty() {
            roles.push(PluginRole::Layout);
        }
        if !self.actions.is_empty() {
            roles.push(PluginRole::Action);
        }
        if !self.viewer_modules.is_empty() {
            roles.push(PluginRole::Viewer);
        }
        if self.reactive.is_some() {
            roles.push(PluginRole::Reactive);
        }
        roles
    }

    /// The validated repository a bundled copy of this plugin updates from.
    pub fn update_source_id(&self) -> Option<CanonicalPluginId> {
        self.update_source
            .as_deref()
            .and_then(|raw| parse_update_source(raw).ok())
    }

    /// Explicit allowlist of runtimes that execute native/OS-trusted host processes.
    /// Fails closed for `Luau`, `Wasm`, and `Unknown`.
    pub fn os_trusted(&self) -> bool {
        matches!(
            self.runtime,
            PluginRuntimeKind::Rust | PluginRuntimeKind::Python | PluginRuntimeKind::Go
        )
    }

    /// True when this plugin runs a host-side worker process (false for viewer-only `Wasm`).
    pub fn has_host_worker(&self) -> bool {
        !matches!(self.runtime, PluginRuntimeKind::Wasm)
    }

    pub fn supports_current_platform(&self) -> bool {
        if self.platforms.is_empty() {
            return true;
        }
        let current = std::env::consts::OS;
        self.platforms
            .iter()
            .any(|p| p.eq_ignore_ascii_case(current))
    }

    pub fn sha256_of_raw(raw: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(raw.as_bytes());
        hex::encode(hasher.finalize())
    }
}

/// One pinned plugin entry inside `plugins.lock.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedPlugin {
    pub id: CanonicalPluginId,
    pub alias: PluginAlias,
    pub version: Version,
    pub commit_sha: String,
    pub manifest_sha256: String,
    pub permissions_digest: String,
    #[serde(default)]
    pub asset_url: Option<String>,
    #[serde(default)]
    pub asset_sha256: Option<String>,
    pub build_recipe: String,
    /// Relative directory name under `plugins/` (e.g. `<id-hash>/<version>+<commit12>`).
    pub install_dir: String,
    /// Relative per-version data dir under `data/` (e.g. `<id-hash>/<version>+<commit12>`).
    pub data_dir: String,
    #[serde(default)]
    pub dependencies: Vec<CanonicalPluginId>,
    /// True when the user explicitly requested this plugin (a lockfile root).
    #[serde(default)]
    pub root: bool,
    /// Repository the release was fetched from when it differs from `id`
    /// (an update of a bundled `builtin:` plugin).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<CanonicalPluginId>,
    /// Pinned SHA-256 digests of every `[[viewer_modules]]` `.wasm` artifact keyed by module id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub viewer_module_digests: BTreeMap<String, String>,
}

/// Validates a plugin-namespaced metadata channel identifier (`[a-z0-9][a-z0-9._-]{0,63}`).
pub fn valid_channel_name(channel: &str) -> bool {
    let bytes = channel.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    if !matches!(bytes[0], b'a'..=b'z' | b'0'..=b'9') {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
}

fn is_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_allowed_viewer_module_url(url: &str) -> bool {
    if url
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return false;
    }
    let (is_https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return false;
    };
    let Some((authority, path)) = rest.split_once('/') else {
        return false;
    };
    if authority.is_empty()
        || path.is_empty()
        || authority.contains('@')
        || authority.contains('\\')
        || authority.contains('?')
        || authority.contains('#')
    {
        return false;
    }
    if is_https {
        return true;
    }
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix("[::1]") {
        if after_bracket.is_empty() {
            ("[::1]", None)
        } else if let Some(port_str) = after_bracket.strip_prefix(':') {
            ("[::1]", Some(port_str))
        } else {
            return false;
        }
    } else if let Some((h, p)) = authority.split_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };
    let is_loopback_host = matches!(host, "127.0.0.1" | "[::1]" | "localhost");
    if !is_loopback_host {
        return false;
    }
    match port {
        None => true,
        Some(p) => {
            !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok()
        }
    }
}

fn is_valid_wasm_rel_path(path: &str) -> bool {
    if path.is_empty()
        || !path.is_ascii()
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains('\\')
        || path.contains(':')
        || !path.ends_with(".wasm")
    {
        return false;
    }
    let segments_ok = path.split('/').all(|segment| {
        !segment.is_empty()
            && !matches!(segment, "." | "..")
            && segment.bytes().all(|b| !b.is_ascii_control())
    });
    segments_ok
        && std::path::Path::new(path)
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
}

impl LockedPlugin {
    /// The repository this entry's code was checked out from.
    pub fn fetched_from(&self) -> &CanonicalPluginId {
        self.source.as_ref().unwrap_or(&self.id)
    }
}

/// Atomic lockfile (`plugins.lock.toml` and `plugins.lock.prev.toml` for rollback).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginsLockfile {
    #[serde(default = "default_lockfile_version")]
    pub schema_version: u32,
    pub generation: u64,
    #[serde(default)]
    pub plugins: Vec<LockedPlugin>,
}

fn default_lockfile_version() -> u32 {
    LOCKFILE_SCHEMA_VERSION
}

impl Default for PluginsLockfile {
    fn default() -> Self {
        Self {
            schema_version: LOCKFILE_SCHEMA_VERSION,
            generation: 0,
            plugins: Vec::new(),
        }
    }
}

impl PluginsLockfile {
    pub fn find(&self, id: &CanonicalPluginId) -> Option<&LockedPlugin> {
        self.plugins.iter().find(|entry| &entry.id == id)
    }

    pub fn to_toml_string(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }

    pub fn from_toml_str(raw: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(raw)
    }
}

/// User-level plugin preferences & tombstones stored in `plugins.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginUserConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub settings: ControlValues,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginsConfig {
    /// Keyed by canonical plugin id string (`builtin:shapes`, `github.com/...`, `path:...`).
    #[serde(default)]
    pub plugins: BTreeMap<String, PluginUserConfig>,
    /// Stable host-assigned alias mapping keyed by canonical plugin id string.
    #[serde(default)]
    pub aliases: BTreeMap<String, PluginAlias>,
}

impl PluginsConfig {
    pub fn is_enabled(&self, id: &CanonicalPluginId, manifest: &PluginManifest) -> bool {
        self.plugins
            .get(&id.to_string())
            .and_then(|cfg| cfg.enabled)
            .unwrap_or(manifest.default_enabled)
    }

    pub fn set_enabled(&mut self, id: &CanonicalPluginId, enabled: bool) {
        self.plugins.entry(id.to_string()).or_default().enabled = Some(enabled);
    }

    pub fn settings_for(&self, id: &CanonicalPluginId) -> ControlValues {
        self.plugins
            .get(&id.to_string())
            .map(|cfg| cfg.settings.clone())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_luau_scorer_manifest() {
        let raw = r#"
id = "warm-score"
version = "0.1.0"
runtime = "luau"
entry = "main.lua"
host_api = "^1"

[[enrichers]]
id = "warm"
accepts = [{ role = "thumbnail", mime = ["image/*"] }, { role = "primary", mime = ["image/*"] }]
requires_facets = ["std.width", "std.height"]
provides = ["score:warm"]
"#;
        let manifest = PluginManifest::parse_toml(raw).unwrap();
        assert_eq!(manifest.id, "warm-score");
        assert_eq!(manifest.roles(), vec![PluginRole::Enricher]);
        assert!(!manifest.os_trusted());
        assert_eq!(manifest.enrichers[0].accepts.len(), 2);
    }

    #[test]
    fn rejects_transitive_path_dependencies_and_parent_traversal_entry() {
        let bad_dep = r#"
id = "demo"
version = "0.1.0"
runtime = "rust"
entry = "bin/demo"
host_api = "^1"
[dependencies]
"path:/tmp/other" = { version = "^1" }
"#;
        assert!(PluginManifest::parse_toml(bad_dep).is_err());

        let bad_entry = r#"
id = "demo"
version = "0.1.0"
runtime = "luau"
entry = "../escape.lua"
host_api = "^1"
"#;
        assert!(PluginManifest::parse_toml(bad_entry).is_err());
    }

    #[test]
    fn update_source_must_name_a_github_repository() {
        let manifest = |source: &str| {
            PluginManifest::parse_toml(&format!(
                "id = \"demo\"\nversion = \"0.1.0\"\nruntime = \"rust\"\nentry = \"demo\"\n\
                 host_api = \"^1\"\nupdate_source = \"{source}\"\n"
            ))
        };
        let parsed = manifest("github.com/Owner/Repo//plugins/demo").unwrap();
        assert_eq!(
            parsed.update_source_id().unwrap().to_string(),
            "github.com/owner/repo//plugins/demo"
        );
        for bad in [
            "path:/tmp/demo",
            "builtin:demo",
            "github:owner/repo",
            "https://github.com/owner/repo",
            "github.com/owner",
            "github.com/owner/repo//../escape",
        ] {
            let error = manifest(bad).unwrap_err().to_string();
            assert!(error.contains("update_source"), "{bad}: {error}");
        }
        let plain = PluginManifest::parse_toml(
            "id = \"demo\"\nversion = \"0.1.0\"\nruntime = \"rust\"\nentry = \"demo\"\nhost_api = \"^1\"\n",
        )
        .unwrap();
        assert!(plain.update_source_id().is_none());
        assert!(!toml::to_string(&plain).unwrap().contains("update_source"));
    }

    #[test]
    fn parses_valid_wasm_viewer_plugin_and_rejects_host_capabilities() {
        let sha = "a".repeat(64);
        let valid = format!(
            r#"
id = "spatial-minimap"
version = "0.1.0"
runtime = "wasm"
host_api = "^1"

[[viewer_modules]]
id = "minimap"
label = "Spatial Minimap"
path = "viewer/spatial-minimap.wasm"
sha256 = "{sha}"
surfaces = ["ui", "scene_3d", "pixel_buffer"]

[permissions]
viewer_ui = true
viewer_scene_3d = true
viewer_pixel_buffer = true
viewer_scene_read = true
viewer_input = true
viewer_morph = true
viewer_scenery = true
"#
        );
        let manifest = PluginManifest::parse_toml(&valid).unwrap();
        assert!(!manifest.os_trusted());
        assert!(!manifest.has_host_worker());
        assert_eq!(manifest.roles(), vec![PluginRole::Viewer]);
        assert_eq!(
            manifest.permissions.display_lines(),
            vec![
                "viewer:input",
                "viewer:morph",
                "viewer:pixel_buffer",
                "viewer:scene_3d",
                "viewer:scene_read",
                "viewer:scenery",
                "viewer:ui",
            ]
        );

        // Wasm plugin with entry -> rejected.
        let with_entry = format!("entry = \"bin\"\n{valid}");
        assert!(PluginManifest::parse_toml(&with_entry).is_err());

        // Wasm plugin with host permission -> rejected.
        let with_gpu = format!("{valid}\ngpu = true\n");
        assert!(PluginManifest::parse_toml(&with_gpu).is_err());

        // Wasm plugin without viewer_modules -> rejected.
        let no_modules = r#"
id = "empty-wasm"
version = "0.1.0"
runtime = "wasm"
host_api = "^1"
"#;
        assert!(PluginManifest::parse_toml(no_modules).is_err());
    }

    #[test]
    fn validates_hybrid_viewer_actions_http_subset_and_core_prefixes() {
        let sha = "0".repeat(64);
        let hybrid = format!(
            r#"
id = "inspector"
version = "0.1.0"
runtime = "rust"
entry = "inspector"
host_api = "^1"

[[http_routes]]
prefix = "/catalog/summary"
methods = ["GET"]

[[actions]]
id = "inspect"
label = "Inspect"

[[viewer_modules]]
id = "lens"
path = "viewer/lens.wasm"
sha256 = "{sha}"
surfaces = ["ui"]

[permissions]
viewer_ui = true
viewer_dispatch_actions = ["inspect"]
viewer_plugin_http = [{{ prefix = "/catalog/summary", methods = ["GET"] }}]
"#
        );
        let manifest = PluginManifest::parse_toml(&hybrid).unwrap();
        assert!(manifest.os_trusted());
        assert!(manifest.has_host_worker());
        assert_eq!(
            manifest.roles(),
            vec![PluginRole::Action, PluginRole::Viewer]
        );
        assert_eq!(
            manifest.permissions.display_lines(),
            vec![
                "viewer:dispatch_action:inspect",
                "viewer:http:GET:/catalog/summary",
                "viewer:ui",
            ]
        );

        // Wildcard dispatch action is forbidden.
        let wildcard = hybrid.replace(r#"["inspect"]"#, r#"["*"]"#);
        assert!(PluginManifest::parse_toml(&wildcard).is_err());

        // Method not covered by own http_routes is forbidden.
        let wrong_method = hybrid.replace(
            r#"viewer_plugin_http = [{ prefix = "/catalog/summary", methods = ["GET"] }]"#,
            r#"viewer_plugin_http = [{ prefix = "/catalog/summary", methods = ["POST"] }]"#,
        );
        assert!(PluginManifest::parse_toml(&wrong_method).is_err());

        // Reserved core prefixes /viewer-plugins and /resources cannot be claimed.
        for reserved in ["/viewer-plugins", "/viewer-plugins/foo", "/resources"] {
            let bad_core = format!(
                "id = \"demo\"\nversion = \"0.1.0\"\nruntime = \"rust\"\nentry = \"demo\"\n\
                 host_api = \"^1\"\n[[http_routes]]\nprefix = \"{reserved}\"\nmethods = [\"GET\"]\n"
            );
            assert!(
                PluginManifest::parse_toml(&bad_core).is_err(),
                "expected {reserved} to be rejected"
            );
        }
    }

    #[test]
    fn enforces_gpu_permission_on_profiles_and_legacy_gpu_enrichers() {
        // Legacy resources = "gpu" without permissions.gpu -> rejected.
        let legacy_no_perm = r#"
id = "emb"
version = "0.1.0"
runtime = "rust"
entry = "emb"
host_api = "^1"
[[enrichers]]
id = "emb"
resources = "gpu"
"#;
        assert!(PluginManifest::parse_toml(legacy_no_perm).is_err());

        // Top-level [resources] vram_mib > 0 without permissions.gpu -> rejected.
        let profile_no_perm = r#"
id = "emb"
version = "0.1.0"
runtime = "rust"
entry = "emb"
host_api = "^1"
[resources]
vram_mib = 2048
"#;
        assert!(PluginManifest::parse_toml(profile_no_perm).is_err());

        // gpu_index >= 64 -> rejected.
        let bad_index = r#"
id = "emb"
version = "0.1.0"
runtime = "rust"
entry = "emb"
host_api = "^1"
[resources]
vram_mib = 2048
gpu_index = 64
[permissions]
gpu = true
"#;
        assert!(PluginManifest::parse_toml(bad_index).is_err());

        // Valid with permissions.gpu = true.
        let valid = format!("{legacy_no_perm}\n[permissions]\ngpu = true\n");
        let parsed = PluginManifest::parse_toml(&valid).unwrap();
        let resolved = parsed.enricher_resource_profile(&parsed.enrichers[0]);
        assert!(resolved.gpu_exclusive);
    }

    #[test]
    fn validates_reactive_decl_and_millicube_defaults() {
        let raw = r#"
id = "live"
version = "0.1.0"
runtime = "python"
entry = "plugin.py"
host_api = "^1"

[reactive]
id = "live-slot"
label = "Live Slot"
viewport_events = ["dwell", "manual"]
default_dwell_ms = 1200
dedup_radius_millicubes = 1500
look_ahead_millicubes = 3000
has_panel = true

[permissions]
viewport_events = true
session_points = true
manage_local_sources = true
"#;
        let manifest = PluginManifest::parse_toml(raw).unwrap();
        assert_eq!(manifest.roles(), vec![PluginRole::Reactive]);
        let reactive = manifest.reactive.as_ref().unwrap();
        assert_eq!(reactive.effective_dwell_ms(), 1200);
        assert!((reactive.effective_dedup_radius_cube() - 1.5).abs() < 1e-6);
        assert!((reactive.effective_look_ahead_cubes() - 3.0).abs() < 1e-6);
        assert!(reactive.attach_unproject);
        assert_eq!(reactive.effective_unproject_k(), 8);
        assert_eq!(
            manifest.permissions.display_lines(),
            vec!["manage_local_sources", "session_points", "viewport_events"]
        );

        // Missing permissions.viewport_events when viewport_events non-empty -> rejected.
        let missing_perm = raw.replace("viewport_events = true", "viewport_events = false");
        assert!(PluginManifest::parse_toml(&missing_perm).is_err());
    }

    #[test]
    fn validates_subscribe_channels_format_and_limit() {
        let base = |channels: &str| {
            format!(
                "id = \"sub\"\nversion = \"0.1.0\"\nruntime = \"rust\"\nentry = \"sub\"\n\
                 host_api = \"^1\"\nsubscribe_channels = {channels}\n"
            )
        };
        let valid = PluginManifest::parse_toml(&base(r#"["ns.events", "a_b-1.0", "0"]"#)).unwrap();
        assert_eq!(valid.subscribe_channels, vec!["ns.events", "a_b-1.0", "0"]);

        let exact_64 = "a".repeat(64);
        assert!(PluginManifest::parse_toml(&base(&format!(r#"["{exact_64}"]"#))).is_ok());

        let too_long = "a".repeat(65);
        for bad in [
            r#"[""]"#.to_owned(),
            r#"["Upper.Case"]"#.to_owned(),
            r#"[".leading-dot"]"#.to_owned(),
            r#"["_leading"]"#.to_owned(),
            r#"["-leading"]"#.to_owned(),
            r#"["bad/slash"]"#.to_owned(),
            r#"["has space"]"#.to_owned(),
            format!(r#"["{too_long}"]"#),
            r#"["dup.chan", "dup.chan"]"#.to_owned(),
        ] {
            assert!(
                PluginManifest::parse_toml(&base(&bad)).is_err(),
                "expected channel list {bad} to be rejected"
            );
        }

        // Exactly 32 channels succeeds; 33 fails.
        let ok_32: Vec<String> = (0..32).map(|i| format!(r#""ch.{i}""#)).collect();
        assert!(PluginManifest::parse_toml(&base(&format!("[{}]", ok_32.join(",")))).is_ok());
        let bad_33: Vec<String> = (0..33).map(|i| format!(r#""ch.{i}""#)).collect();
        assert!(PluginManifest::parse_toml(&base(&format!("[{}]", bad_33.join(",")))).is_err());
    }

    #[test]
    fn rejects_drive_relative_wasm_path_and_non_loopback_http_url() {
        assert!(!is_valid_wasm_rel_path("C:evil.wasm"));
        assert!(!is_valid_wasm_rel_path("sub/a:b.wasm"));
        assert!(is_valid_wasm_rel_path("viewer/mod.wasm"));

        assert!(is_allowed_viewer_module_url("https://example.com/mod.wasm"));
        assert!(is_allowed_viewer_module_url(
            "http://127.0.0.1:8080/mod.wasm"
        ));
        assert!(is_allowed_viewer_module_url("http://[::1]:8080/mod.wasm"));
        assert!(is_allowed_viewer_module_url("http://[::1]/mod.wasm"));
        assert!(is_allowed_viewer_module_url("http://localhost/mod.wasm"));
        assert!(!is_allowed_viewer_module_url("http://example.com/mod.wasm"));
        assert!(!is_allowed_viewer_module_url(
            "http://localhost.evil/mod.wasm"
        ));
        assert!(!is_allowed_viewer_module_url(
            "http://localhost:80@evil.com/mod.wasm"
        ));
        assert!(!is_allowed_viewer_module_url(
            "http://127.0.0.1:80@evil.com/mod.wasm"
        ));
        assert!(!is_allowed_viewer_module_url(
            "http://localhost:@evil.com/mod.wasm"
        ));
        assert!(!is_allowed_viewer_module_url(
            "http://localhost:99999/mod.wasm"
        ));
        assert!(!is_allowed_viewer_module_url(
            "https://user@example.com/mod.wasm"
        ));
        assert!(!is_allowed_viewer_module_url("http://localhost"));
    }
}
