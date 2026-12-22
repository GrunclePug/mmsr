//! Content representations, stamps, facet columns, enricher states, and
//! typed JSON-RPC payloads exchanged between `spatial_host` and plugins.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use spatial_api::{
    ActionDescriptor, ActionJobState, ControlValues, MediaDownload, MediaStream, PointGroup,
    PointStatus, SourceEntry, TypedEffect,
};

use crate::identity::ItemKey;
use crate::manifest::{AcceptSelector, HttpMethod};
use crate::resources::ResourceDemand;
use serde_json::Value;

/// HTTP RPC bodies carry their format separately so JSON strings and plain text
/// remain distinct. No HTTP headers cross the plugin boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "format", content = "value", rename_all = "snake_case")]
pub enum HttpBody {
    Json(Value),
    Text(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HttpRequest {
    pub method: HttpMethod,
    /// Origin-relative URL path, with escape sequences preserved.
    pub path: String,
    pub query: Vec<(String, String)>,
    pub body: Option<HttpBody>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HttpResponse {
    pub status: u16,
    pub body: HttpBody,
}

impl From<(u16, Value)> for HttpResponse {
    fn from((status, value): (u16, Value)) -> Self {
        Self {
            status,
            body: HttpBody::Json(value),
        }
    }
}

pub const MAX_CATALOG_SNAPSHOT_ITEMS: usize = 1_000;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogSnapshotParams {
    #[serde(default)]
    pub session_id: Option<String>,
    /// Exclusive cursor in catalog item-key order.
    #[serde(default)]
    pub after: Option<String>,
    /// Page size, clamped by the host to 1..=MAX_CATALOG_SNAPSHOT_ITEMS.
    #[serde(default)]
    pub limit: Option<usize>,
    /// Return only this record, overriding the cursor and limit.
    #[serde(default)]
    pub item_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogSnapshot {
    pub session_id: String,
    /// Number of live records in this session at the time of the read.
    pub total: usize,
    /// Last returned key when additional records remain.
    #[serde(default)]
    pub next_cursor: Option<String>,
    pub items: Vec<CatalogRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogRecord {
    pub item_id: u64,
    pub item_key: ItemKey,
    pub path: String,
    pub media_type: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_seconds: Option<f32>,
    pub origins: Vec<CatalogOrigin>,
    pub attributes: BTreeMap<String, FacetValue>,
    pub enricher_states: BTreeMap<String, EnricherItemState>,
    pub scores: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogOrigin {
    pub plugin_id: String,
    pub local_key: ItemKey,
}

/// Current host↔plugin protocol version.
pub const PROTOCOL_VERSION: u32 = 1;

/// Standard plugin capability names reported in [`PluginHelloResult::capabilities`].
pub const PLUGIN_CAPABILITY_IMAGE_CRAWLER: &str = "image_crawler";
pub const PLUGIN_CAPABILITY_SEMANTIC_TARGET: &str = "semantic_target";
pub use spatial_api::{
    CrawlBudget, CrawlCandidate, CrawlUsage, CrawlerEnumerateParams, CrawlerEnumerateResult,
    CrawlerFetchParams, CrawlerFetchResult, CrawlerValidateParams, CrawlerValidateResult,
    FetchVariant, TemporaryArtifact,
};
pub const PLUGIN_CAPABILITY_SOURCE: &str = "source";
pub const PLUGIN_CAPABILITY_ENRICHER: &str = "enricher";
pub const PLUGIN_CAPABILITY_LAYOUT: &str = "layout";
pub const PLUGIN_CAPABILITY_ACTION: &str = "action";
pub const PLUGIN_CAPABILITY_HTTP: &str = "http";
pub const PLUGIN_CAPABILITY_RESOURCE_PAUSE: &str = "resource_pause";
pub const PLUGIN_CAPABILITY_RESOURCE_RECLAIM: &str = "resource_reclaim";
pub const PLUGIN_CAPABILITY_LAYOUT_UNPROJECT: &str = "layout_unproject";
pub const PLUGIN_CAPABILITY_REACTIVE: &str = "reactive";
pub const PLUGIN_CAPABILITY_CONFIG_PANEL: &str = "config_panel";
pub const PLUGIN_CAPABILITY_CHANNELS: &str = "channels";

/// Standard JSON-RPC method names.
pub mod methods {
    pub const TARGET_OPEN: &str = "target.open";
    pub const TARGET_UPDATE_AXES: &str = "target.update_axes";
    pub const TARGET_FIT: &str = "target.fit";
    pub const TARGET_SET: &str = "target.set";
    pub const TARGET_SCORE: &str = "target.score";
    pub const TARGET_CLOSE: &str = "target.close";
    pub const CRAWLER_SCHEMA: &str = "crawler.schema";
    pub const CRAWLER_VALIDATE: &str = "crawler.validate";
    pub const CRAWLER_ENUMERATE: &str = "crawler.enumerate";
    pub const CRAWLER_FETCH: &str = "crawler.fetch";

    pub const HTTP_HANDLE: &str = "http.handle";
    pub const HOST_CATALOG_SNAPSHOT: &str = "host.catalog_snapshot";
    pub const HOST_RESOURCE_ACQUIRE: &str = "host.resource_acquire";
    pub const HOST_RESOURCE_UPDATE: &str = "host.resource_update";
    pub const HOST_RESOURCE_RENEW: &str = "host.resource_renew";
    pub const HOST_RESOURCE_RELEASE: &str = "host.resource_release";
    pub const HOST_RESOURCE_QUERY: &str = "host.resource_query";
    pub const HOST_UNPROJECT: &str = "host.unproject";
    pub const HOST_REACTIVE_PANEL_UPDATE: &str = "host.reactive_panel_update";
    pub const HOST_SESSION_POINTS_UPSERT: &str = "host.session_points_upsert";
    pub const HOST_SESSION_POINTS_REMOVE: &str = "host.session_points_remove";
    pub const HOST_ENSURE_LOCAL_SOURCE: &str = "host.ensure_local_source";
    pub const HOST_CHANNEL_PUBLISH: &str = "host.channel_publish";

    pub const PLUGIN_HELLO: &str = "plugin.hello";
    pub const PLUGIN_CONFIGURE: &str = "plugin.configure";
    pub const PLUGIN_CONFIG_PANEL: &str = "plugin.config_panel";
    pub const PLUGIN_HEALTH: &str = "plugin.health";
    pub const PLUGIN_SHUTDOWN: &str = "plugin.shutdown";
    pub const PLUGIN_HEARTBEAT: &str = "plugin.heartbeat";
    pub const PLUGIN_ACTIVITY: &str = "plugin.activity";
    pub const PLUGIN_LEGACY_AXES: &str = "plugin.legacy_axes";
    pub const PLUGIN_RESOURCE_PAUSE: &str = "plugin.resource_pause";
    pub const PLUGIN_RESOURCE_RESUME: &str = "plugin.resource_resume";
    pub const PLUGIN_RESOURCE_RECLAIM: &str = "plugin.resource_reclaim";
    pub const PLUGIN_CHANNEL_EVENT: &str = "plugin.channel_event";

    pub const SOURCE_SCHEMA: &str = "source.schema";
    pub const SOURCE_VALIDATE: &str = "source.validate";
    pub const SOURCE_INGEST: &str = "source.ingest";
    pub const SOURCE_ITEMS: &str = "source.items";

    pub const MEDIA_RESOLVE_STREAM: &str = "media.resolve_stream";
    pub const MEDIA_DOWNLOAD: &str = "media.download";
    pub const MEDIA_FETCH: &str = "media.fetch";

    pub const ENRICH_BATCH: &str = "enrich.batch";
    pub const LAYOUT_PROJECT: &str = "layout.project";
    pub const LAYOUT_UNPROJECT: &str = "layout.unproject";

    pub const REACTIVE_SESSION_OPEN: &str = "reactive.session_open";
    pub const REACTIVE_CONTROLS: &str = "reactive.controls";
    pub const REACTIVE_VIEWPORT_EVENT: &str = "reactive.viewport_event";
    pub const REACTIVE_TASK_CONTROL: &str = "reactive.task_control";
    pub const REACTIVE_SESSION_CLOSE: &str = "reactive.session_close";

    pub const ACTION_LIST: &str = "action.list";
    pub const ACTION_UPDATE: &str = "action.update";
    pub const ACTION_STATE: &str = "action.state";
    pub const ACTION_EXECUTE: &str = "action.execute";
    pub const ACTION_CANCEL: &str = "action.cancel";

    pub const CANCEL_REQUEST: &str = "$/cancelRequest";
}

/// Content fingerprint used for fencing and cache invalidation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContentStamp {
    /// A local file. The host compares every field with its own stamp of
    /// the file, from `spatial_sdk::file_stamp`.
    File {
        /// The device on Unix; on Windows the 32-bit volume serial number
        /// from `GetFileInformationByHandle`.
        dev: u64,
        /// The inode on Unix; on Windows the 64-bit file index from
        /// `GetFileInformationByHandle`.
        ino: u64,
        size: u64,
        /// Modification time in nanoseconds since the Unix epoch.
        mtime_ns: i64,
    },
    Stream {
        version: String,
    },
    Digest {
        sha256: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepresentationRole {
    Primary,
    Poster,
    Thumbnail,
    PreviewClip,
    TextExtract,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepresentationAccessKind {
    FilePath,
    PluginStream,
    InlineText,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RepresentationAccess {
    FilePath { path: String },
    PluginStream { handle: String },
    InlineText { text: String },
}

impl RepresentationAccess {
    pub fn kind(&self) -> RepresentationAccessKind {
        match self {
            Self::FilePath { .. } => RepresentationAccessKind::FilePath,
            Self::PluginStream { .. } => RepresentationAccessKind::PluginStream,
            Self::InlineText { .. } => RepresentationAccessKind::InlineText,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Representation {
    pub role: RepresentationRole,
    pub mime: String,
    pub access: RepresentationAccess,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stamp: Option<ContentStamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f32>,
}

/// Checks whether a MIME type matches a pattern like `"image/*"`, `"*/*"`, or `"image/png"`.
pub fn mime_matches(pattern: &str, mime: &str) -> bool {
    let pattern = pattern.trim().to_ascii_lowercase();
    let mime = mime.trim().to_ascii_lowercase();
    if pattern == "*" || pattern == "*/*" {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix("/*") {
        return mime
            .split_once('/')
            .is_some_and(|(major, _)| major == prefix);
    }
    pattern == mime
}

/// Outcome of matching an item's representations against an enricher's ordered `accepts` list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectorMatch {
    /// Matched representation index directly.
    Direct(usize),
    /// Matched a `PluginStream` representation whose selector opted into `fetch = true`.
    NeedsFetch(usize),
    /// No representation matched.
    None,
}

/// Evaluates an enricher's ordered `accepts` selectors against `representations`.
pub fn match_representations(
    selectors: &[AcceptSelector],
    representations: &[Representation],
) -> SelectorMatch {
    for selector in selectors {
        for (idx, repr) in representations.iter().enumerate() {
            if repr.role != selector.role {
                continue;
            }
            if !selector.mime.is_empty()
                && !selector
                    .mime
                    .iter()
                    .any(|pat| mime_matches(pat, &repr.mime))
            {
                continue;
            }
            let access_kind = repr.access.kind();
            let direct_access_ok =
                selector.access.is_empty() || selector.access.contains(&access_kind);
            if direct_access_ok {
                return SelectorMatch::Direct(idx);
            }
            if selector.fetch
                && access_kind == RepresentationAccessKind::PluginStream
                && selector
                    .access
                    .contains(&RepresentationAccessKind::FilePath)
            {
                return SelectorMatch::NeedsFetch(idx);
            }
        }
    }
    SelectorMatch::None
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FacetValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    List(Vec<String>),
}

impl FacetValue {
    pub fn as_display_string(&self) -> String {
        match self {
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => format!("{f}"),
            Self::Text(s) => s.clone(),
            Self::List(items) => items.join(" / "),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FacetValueKind {
    #[default]
    Categorical,
    Numeric,
    Bucketed,
    Text,
    Timestamp,
    Url,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacetSchema {
    pub key: String,
    pub display_name: String,
    #[serde(default)]
    pub kind: FacetValueKind,
}

/// Columnar facet payload sent from `spatial_host` to `layout.project`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum FacetColumn {
    /// Little-endian `f32` array in binary attachment `attachment_id`; NaN denotes null.
    NumericF32 {
        key: String,
        display_name: String,
        attachment_id: u32,
        len: usize,
    },
    /// Little-endian `f64` array in binary attachment `attachment_id`; NaN denotes null.
    NumericF64 {
        key: String,
        display_name: String,
        attachment_id: u32,
        len: usize,
    },
    /// Dictionary-encoded categorical column: `u32` little-endian codes in `codes_attachment_id`,
    /// where `null_code` represents a missing value.
    Categorical {
        key: String,
        display_name: String,
        dict: Vec<String>,
        codes_attachment_id: u32,
        null_code: u32,
        len: usize,
        /// True when dictionary entries were formatted from `FacetValue::List`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        is_list: bool,
    },
    /// Small inline categorical column (when byte size is tiny).
    CategoricalInline {
        key: String,
        display_name: String,
        dict: Vec<String>,
        codes: Vec<u32>,
        null_code: u32,
        /// True when dictionary entries were formatted from `FacetValue::List`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        is_list: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacetColumnHeader {
    pub key: String,
    pub display_name: String,
    pub kind: FacetValueKind,
}

/// How a layout supports Place mode for a score channel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreAxisPolicy {
    /// Layout keeps X/Y and allows overriding Z with the score (`mutable_position = true`).
    #[default]
    ZOverride,
    /// Layout exposes the score channel as a selectable axis and regroups into buckets.
    Axis,
    /// Layout does not support Place mode (e.g. Folders); Highlight and Filter still work.
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum EnricherItemState {
    Pending,
    Done,
    #[serde(rename = "n/a")]
    NotApplicable {
        reason: String,
    },
    Failed {
        reason: String,
    },
}

// ---------------------------------------------------------------------------
// Lifecycle RPC payloads
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginHelloParams {
    pub protocol_version: u32,
    pub host_version: String,
    pub plugin_id: String,
    pub alias: String,
    pub data_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    /// Optional host capabilities advertised to the worker (e.g. `"resource_scheduler_v1"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub host_capabilities: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginHelloResult {
    pub protocol_version: u32,
    pub plugin_version: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Optional plugin-defined cache schema version for invalidation & cleanup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_version: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginConfigureParams {
    #[serde(default)]
    pub settings: ControlValues,
    #[serde(default)]
    pub config_rev: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginHealthResult {
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Per-category progress breakdown reported by a long-running plugin task.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TaskProgressDetail {
    pub label: String,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub done_bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_sec: Option<u64>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub done_count: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_count: u64,
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginActivityNotice {
    pub busy_local_gpu: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yield_request: Option<u64>,
    #[serde(default)]
    pub local_gpu_shared: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evict_to_mib: Option<u32>,
    #[serde(default)]
    pub active_jobs: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Optional `(done, total)` progress override for the host task queue HUD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<(u64, u64)>,
    /// Optional estimated seconds remaining for the active task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_seconds: Option<u64>,
    /// Optional per-category progress rows (size, throughput, count) for the HUD.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<TaskProgressDetail>,
    /// Optional advisory live resource demand (GPU fields gated on `permissions.gpu`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_demand: Option<ResourceDemand>,
}

// ---------------------------------------------------------------------------
// Source & media RPC payloads
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceItem {
    pub item_key: ItemKey,
    pub primary_kind: String,
    #[serde(default)]
    pub status: PointStatus,
    /// Optional canonical local file path; the host merges this with the
    /// `file:` item only if the path lies under a user-added local root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_label: Option<String>,
    #[serde(default)]
    pub representations: Vec<Representation>,
    #[serde(default)]
    pub facets: BTreeMap<String, FacetValue>,
    #[serde(default)]
    pub caps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceIngestParams {
    pub ingest_id: u64,
    pub entries: Vec<SourceEntry>,
    pub credit_window: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceItemsBatchParams {
    pub ingest_id: u64,
    pub seq: u64,
    #[serde(default)]
    pub items: Vec<SourceItem>,
    #[serde(default)]
    pub removals: Vec<ItemKey>,
    #[serde(default)]
    pub progress_message: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub complete: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceValidateParams {
    pub config: ControlValues,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceValidateResult {
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized: Option<ControlValues>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaResolveStreamParams {
    pub item_key: ItemKey,
    pub handle: String,
}

pub type MediaResolveStreamResult = MediaStream;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaDownloadParams {
    pub item_key: ItemKey,
    pub handle: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directory: Option<String>,
}

pub type MediaDownloadResult = MediaDownload;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaFetchParams {
    pub item_key: ItemKey,
    pub handle: String,
    pub role: RepresentationRole,
    pub mime: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaFetchResult {
    pub path: String,
    pub mime: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stamp: Option<ContentStamp>,
}

// ---------------------------------------------------------------------------
// Enricher RPC payloads
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnrichBatchItem {
    pub item_id: u64,
    pub item_key: ItemKey,
    pub item_rev: u64,
    /// Opaque fencing hash computed by the host over `(worker_gen, config_rev,
    /// declared controls/query, upstream facet revs, item_rev)`.
    pub gen: String,
    pub repr: Representation,
    #[serde(default)]
    pub facets: BTreeMap<String, FacetValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnrichBatchParams {
    pub enricher_id: String,
    pub request_id: u64,
    #[serde(default, skip_serializing_if = "session_is_unset")]
    pub session: u64,
    pub items: Vec<EnrichBatchItem>,
    #[serde(default)]
    pub control_values: ControlValues,
    /// Restore existing outputs only. Return Pending on a miss so a normal
    /// batch can do the work later. Requires `supports_cache_only`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cache_only: bool,
    /// True while a connected viewer explicitly opted in to lending its GPU.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lend_gpu: bool,
    /// Monotonic host-assigned ID incremented each time GPU lending transitions
    /// from off to on, so plugins can detect a fresh opt-in even if no batch
    /// ran while lending was off.
    #[serde(default, skip_serializing_if = "session_is_unset")]
    pub lend_gpu_epoch: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnrichItemOutput {
    pub item_id: u64,
    pub request_id: u64,
    pub gen: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, FacetValue>,
    /// Local score channel names (expanded by the host to `score:<alias>:<name>`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub scores: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub representations: Vec<Representation>,
    /// Omitted means `EnricherItemState::Done`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<EnricherItemState>,
    /// A pending item can retry in the background without delaying initial layout.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub background_pending: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EnrichBatchResult {
    #[serde(default)]
    pub results: Vec<EnrichItemOutput>,
    /// Optional raw JSON `ControlSection`(s) describing this enricher's UI controls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sections: Vec<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub facet_schemas: Vec<FacetSchema>,
    /// Optional measured per-batch resource footprint hint (GPU fields gated on `permissions.gpu`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_hint: Option<ResourceDemand>,
    /// Why pending items stay pending until the user does something, such as
    /// `media-index is not installed`. Shown as the task's status until a
    /// batch comes back without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked: Option<String>,
}

fn session_is_unset(session: &u64) -> bool {
    *session == 0
}

// ---------------------------------------------------------------------------
// Layout RPC payloads
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutProjectParams {
    pub layout_id: String,
    pub item_ids: Vec<u64>,
    /// Stable identity of the source selection, independent of the current page.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub catalog_id: String,
    #[serde(default, skip_serializing_if = "session_is_unset")]
    pub session: u64,
    /// Monotonic sequence minted by the host for one logical full projection
    /// (shared across slices of that projection and echoed to `layout.unproject`).
    #[serde(default, skip_serializing_if = "session_is_unset")]
    pub projection_seq: u64,
    /// Whether the host's initial collection and fetches have finished.
    /// Enrichers can still be working: see `enrichment_settled`.
    #[serde(default)]
    pub catalog_complete: bool,
    /// Whether the layout plugin's own enrichers have settled every listed
    /// item in the current worker: answered it, or found it not to apply,
    /// as with a file that no `accepts` selector matches, which the host never
    /// sends. Implies `catalog_complete`. An item counts by its last answer
    /// until the host plans it again. Hosts that predate the field omit it,
    /// which reads as false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub enrichment_settled: bool,
    /// Requested source plugin IDs and their warning counts, including sources still loading.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub source_warnings: BTreeMap<String, usize>,
    #[serde(default)]
    pub facet_columns: Vec<FacetColumn>,
    #[serde(default)]
    pub control_values: ControlValues,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activated: Option<String>,
    pub offset: usize,
    pub limit: usize,
    /// Optional active score channel name when Place mode targets `ScoreAxisPolicy::Axis`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place_score_channel: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutPointOutput {
    pub item_id: u64,
    pub position: [f32; 3],
    /// Optional underlying continuous coordinates in cube units before
    /// display re-projection (such as even-grid snapping).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_position: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<PointGroup>,
    #[serde(default)]
    pub coordinate_labels: [Option<String>; 3],
    #[serde(default)]
    pub mutable_position: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub semantic_target_eligible: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutScore {
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutScores {
    pub label: String,
    #[serde(default)]
    pub values: BTreeMap<u64, LayoutScore>,
    /// The layout has positioned points by these scores.
    #[serde(default)]
    pub places: bool,
    /// The score map defines which items may appear on the page.
    #[serde(default)]
    pub filters: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LayoutProjectResult {
    /// Coordinate-frame identity; the host bumps `coord_revision` only when
    /// the composed frame changes.
    pub frame_id: String,
    #[serde(default, skip_serializing_if = "session_is_unset")]
    pub projection_seq: u64,
    #[serde(default)]
    pub axis_labels: [Option<String>; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_pole_labels: Option<[Option<[String; 2]>; 3]>,
    #[serde(default)]
    pub points: Vec<LayoutPointOutput>,
    /// Optional synthetic points (e.g. a search query marker).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub synthetic_points: Vec<spatial_api::ProjectionPoint>,
    /// Items omitted by the layout mapped to human-readable dock reason.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unmapped_reasons: BTreeMap<u64, String>,
    /// Items excluded from the page and its unmapped dock.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub excluded_ids: BTreeSet<u64>,
    /// When present, supplies the scene's score channel, including unscored items.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scores: Option<LayoutScores>,
    #[serde(default)]
    pub score_axis: ScoreAxisPolicy,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub stats: Vec<spatial_api::StatLine>,
    #[serde(default)]
    pub layout_hint: spatial_api::PanelLayoutHint,
    /// Raw JSON `ControlSection`(s) for lossless JSON-AST composition.
    #[serde(default)]
    pub sections: Vec<serde_json::Value>,
    /// Set only when the submitted controls targeting this layout were rejected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub clear_drafts: bool,
    /// The layout waits on work that outlasts a request, such as a model that
    /// is still loading: the host asks again for the same view after this many
    /// milliseconds, at most 240 times. With `error` set as well, the host
    /// keeps the current layout until then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
}

// ---------------------------------------------------------------------------
// Action RPC payloads
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionListResult {
    #[serde(default)]
    pub actions: Vec<ActionDescriptor>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionUpdate {
    pub job_id: String,
    pub state: ActionJobState,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionStateParams {
    pub item_key: ItemKey,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ingest_id: Option<u64>,
    /// Numeric session identifier matching `LayoutProjectParams::session`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<u64>,
    /// Numeric catalog item identifier matching `LayoutProjectParams::item_ids`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<u64>,
    /// Active qualified layout identifier in this session, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_layout_id: Option<String>,
    /// Current unqualified control values for this plugin in the session,
    /// including pending layout submits.
    #[serde(default, skip_serializing_if = "ControlValues::is_empty")]
    pub control_values: ControlValues,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionExecuteParams {
    pub action_id: String,
    pub job_id: String,
    #[serde(default)]
    pub item_keys: Vec<ItemKey>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ingest_ids: Vec<Option<u64>>,
    #[serde(default)]
    pub current_entries: Vec<SourceEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_directory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<spatial_api::ControlValue>,
    /// Active session identifier when executed from a live session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Numeric session identifier matching `LayoutProjectParams::session`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<u64>,
    /// Numeric catalog item identifiers corresponding to `item_keys`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub item_ids: Vec<u64>,
    /// Active qualified layout identifier in this session, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_layout_id: Option<String>,
    /// Current unqualified control values for this plugin in the session,
    /// including pending layout submits.
    #[serde(default, skip_serializing_if = "ControlValues::is_empty")]
    pub control_values: ControlValues,
    /// Optional 3D cube-space position when invoked from a space-scoped action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_position: Option<[f32; 3]>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionExecuteResult {
    #[serde(default)]
    pub effects: Vec<TypedEffect>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<ActionJobState>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionCancelParams {
    pub job_id: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_selector_falls_back_from_primary_to_poster_and_handles_fetch() {
        let selectors = vec![
            AcceptSelector {
                role: RepresentationRole::Primary,
                mime: vec!["image/*".to_owned(), "video/*".to_owned()],
                access: vec![RepresentationAccessKind::FilePath],
                fetch: true,
                extensions: vec![],
            },
            AcceptSelector {
                role: RepresentationRole::Poster,
                mime: vec!["image/*".to_owned()],
                access: vec![RepresentationAccessKind::FilePath],
                fetch: false,
                extensions: vec![],
            },
        ];

        // Streamed video with poster thumbnail matches primary fetch first when fetch=true.
        let streamed_with_poster = vec![
            Representation {
                role: RepresentationRole::Primary,
                mime: "video/mp4".to_owned(),
                access: RepresentationAccess::PluginStream {
                    handle: "h1".to_owned(),
                },
                stamp: None,
                width: None,
                height: None,
                duration_seconds: Some(12.0),
            },
            Representation {
                role: RepresentationRole::Poster,
                mime: "image/jpeg".to_owned(),
                access: RepresentationAccess::FilePath {
                    path: "/cache/thumb.jpg".to_owned(),
                },
                stamp: None,
                width: Some(320),
                height: Some(180),
                duration_seconds: None,
            },
        ];
        assert_eq!(
            match_representations(&selectors, &streamed_with_poster),
            SelectorMatch::NeedsFetch(0)
        );

        // Without opt-in fetch on primary, falls back directly to poster file.
        let mut no_fetch = selectors.clone();
        no_fetch[0].fetch = false;
        assert_eq!(
            match_representations(&no_fetch, &streamed_with_poster),
            SelectorMatch::Direct(1)
        );

        // Unmatched audio returns None.
        let audio = vec![Representation {
            role: RepresentationRole::Primary,
            mime: "audio/mpeg".to_owned(),
            access: RepresentationAccess::FilePath {
                path: "/music/a.mp3".to_owned(),
            },
            stamp: None,
            width: None,
            height: None,
            duration_seconds: Some(180.0),
        }];
        assert_eq!(
            match_representations(&no_fetch, &audio),
            SelectorMatch::None
        );
    }
}
