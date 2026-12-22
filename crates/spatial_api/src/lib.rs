//! Blocking HTTP client for a server that implements the viewer's API.
//!
//! The contract is three endpoints — `GET /health`, `POST /catalog/stream`
//! (NDJSON snapshots) and `POST /projection` (one snapshot) — and the
//! control-panel schema in [`controls`]. Session servers add `POST /viewport`
//! for camera and GPU yield reports. A server with URL catalogs adds two
//! more for the media it fetched from the web: `POST /media/stream` (where to
//! play a streamed video from) and `POST /media/download` (save a copy). Nothing here is specific to any
//! particular server: the viewer sends folder roots plus a map of control
//! values, and receives points plus the panel that produced them.
//!
//! Positions are in cube units: every billboard fills a 1x1x1 cube, and a
//! server lays cubes out touching. A point may also name the group it
//! belongs to (see [`PointGroup`]); the viewer shows a group of several
//! points as one folder the user opens and closes, and lays the groups out
//! itself.

mod controls;
pub mod discovery;
pub use discovery::*;
mod plugins;
pub mod programs;
pub mod resample;
mod theme;
mod video_dimensions;

pub use video_dimensions::{
    display_matrix_rotation, displayed_video_dimensions, ffprobe_stream_displayed_dimensions,
    FFPROBE_DISPLAY_MATRIX_ENTRIES,
};

pub use controls::{
    first_section_error, structural_revision, ButtonVariant, ControlOption, ControlPanel,
    ControlPersist, ControlSection, ControlValue, ControlValues, ControlWidget, GridColumns,
    GroupStyle, LocalActionKind, MeterSegment, MeterTone, PanelLayoutHint, StatLine,
    TextCommitMode, WalkedWidget, WidgetAccent,
};
pub use plugins::{
    ActionCatalogResponse, ActionDescriptor, ActionEntryKind, ActionExecuteRequest,
    ActionExecuteResponse, ActionJobState, ActionJobStatus, ActionTargetScope, CapPredicate,
    EffectKind, LegacyAxesRequest, LegacyAxesResponse, LegacyAxisAmbiguity, OpenSourcesMode,
    PluginConfigRequest, PluginInstallEvent, PluginInstallPlanNode, PluginInstallRequest,
    PluginLogsResponse, PluginMutateRequest, PluginPreviewOp, PluginPreviewRequest,
    PluginPreviewResponse, PluginResolveRequest, PluginResolveResponse, PluginRole,
    PluginRuntimeKind, PluginStatus, PluginSummary, PluginsListResponse, SourceApprovalDecision,
    SourceApprovalSubmit, SourceEntry, SourceSchema, SourceValidateRequest, SourceValidateResponse,
    SourcesSchemasResponse, TypedEffect, ViewKeyInput, ViewerHttpRoute, ViewerModuleDescriptor,
    ViewerModuleLimits, ViewerModuleLoadError, ViewerModuleSummary, ViewerModulesListResponse,
    ViewerSurfaceKind, VisibleWhen,
};
/// What a session server said about submitted control values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionSubmitReply {
    Accepted,
    Busy,
    /// A panel-level or section-level error; `clear_drafts` asks the viewer
    /// to drop the rejected values instead of keeping them for correction.
    Rejected {
        error: String,
        clear_drafts: bool,
    },
}

pub use theme::{
    MeterDisplayStyle, ThemeAxesSpec, ThemeColor, ThemeColorError, ThemeDomainSpec, ThemeInkSpec,
    ThemeMeterSpec, ThemeSpec, ThemeStatusSpec, ThemeSurfaceSpec, ThemeVoidSpec,
};

use reqwest::blocking::{Client, Response};
use reqwest::{redirect, StatusCode, Url};
use serde::{Deserialize, Deserializer, Serialize};
use std::io::{BufRead, BufReader, Read};
use std::time::Duration;

/// The blocking client applies this to each wait — response headers and every
/// body read — not to the whole request, so a catalog stream may run for any
/// length of time as long as the server keeps sending heartbeats inside it.
const READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Resolving an upstream media stream can wait on the host's 120 s plugin deadline.
const STREAM_RESOLVE_TIMEOUT: Duration = Duration::from_secs(130);
/// A download saves a whole video before it answers, which can take a
/// while for a long one.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(6 * 60 * 60);

pub const CAPABILITY_SESSION_VIEWPORT: &str = "session_viewport";
pub const CAPABILITY_SESSION_LOAD_CONTROL: &str = "session_load_control";
pub const CAPABILITY_ROOTLESS: &str = "rootless";
pub const CAPABILITY_POINT_KEYS: &str = "point_keys";
pub const CAPABILITY_DELTA_STREAM: &str = "delta_stream";
pub const CAPABILITY_ACTIVITY_EVENTS: &str = "activity_events";
pub const CAPABILITY_GPU_YIELD_ACK: &str = "gpu_yield_ack";
/// Host reports background task queue progress in `Activity.tasks` and accepts
/// `POST /tasks/control`.
pub const CAPABILITY_TASK_QUEUE: &str = "task_queue";
pub const CAPABILITY_TRAJECTORIES: &str = "trajectories";
pub const CAPABILITY_PANEL_V2: &str = "panel_layout_v2";
pub const CAPABILITY_THEME_SPEC: &str = "theme_spec";
pub const CAPABILITY_AXIS_POLE_LABELS: &str = "axis_pole_labels";
/// Session control submissions carry `submit_seq`, and session snapshots and
/// deltas report the highest one their state reflects in
/// `applied_submit_seq`.
pub const CAPABILITY_SUBMIT_SEQ: &str = "submit_seq";
/// Session clients acknowledge deferred outcomes, and handle HTTP 410 from the stream.
pub const CAPABILITY_SESSION_SETTLEMENT: &str = "session_settlement_v1";
pub const CAPABILITY_PLUGINS_V1: &str = "plugins_v1";
pub const CAPABILITY_DYNAMIC_SOURCES_V1: &str = "dynamic_sources_v1";
pub const CAPABILITY_ITEM_ACTIONS_V1: &str = "item_actions_v1";
pub const CAPABILITY_MEDIA_REV: &str = "media_rev";
pub const CAPABILITY_VIEW_KEY: &str = "view_key";
pub const CAPABILITY_VIEWER_PLUGINS_V1: &str = "viewer_plugins_v1";
pub const CAPABILITY_RESOURCE_SCHEDULER_V1: &str = "resource_scheduler_v1";
pub const CAPABILITY_REACTIVE_SESSIONS_V1: &str = "reactive_sessions_v1";

/// Header carrying the expected SHA-256 digest on viewer artifact responses.
pub const ARTIFACT_SHA256_HEADER: &str = "X-Spatial-Sha256";
/// Default byte cap when decoding viewer module list JSON responses (4 MiB).
const MAX_VIEWER_LIST_BYTES: usize = 4 * 1024 * 1024;
/// Hard ceiling for downloaded viewer-side Wasm component artifacts (16 MiB).
pub const MAX_VIEWER_ARTIFACT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum bytes read from non-2xx HTTP error responses.
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;
/// Maximum query length permitted on viewer plugin HTTP proxy paths.
const MAX_PROXY_QUERY_BYTES: usize = 4_096;

/// Header carrying the per-launch host authentication token on every route
/// except `GET /health`.
pub const AUTH_TOKEN_HEADER: &str = "X-Spatial-Token";

#[derive(Debug, Clone)]
pub struct SpatialApiClient {
    base_url: String,
    token: Option<String>,
    client: Client,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointStatus {
    #[default]
    Ready,
    Unexplored,
    Queued,
    Generating,
    Failed,
    #[serde(other)]
    Unknown,
}

impl PointStatus {
    fn is_ready(&self) -> bool {
        *self == Self::Ready
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ProjectionPoint {
    pub image_id: usize,
    /// Identifies this image within a session. Required on delta upserts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_key: Option<String>,
    /// Primary local media path, empty when the item has no backing file.
    pub path: String,
    /// Local display face when it differs from the primary file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_path: Option<String>,
    /// Cube center in cube units, with neighbouring cubes touching and
    /// every group laid out open. A viewer that lays groups out itself uses
    /// `group` instead.
    pub position: [f32; 3],
    /// Optional underlying continuous coordinates in cube units before
    /// display re-projection (such as even-grid snapping), used by visual
    /// distance overlays.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_position: Option<[f32; 3]>,
    /// The group this point belongs to; `None` from a server without groups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<PointGroup>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub media_type: String,
    pub duration_seconds: Option<f32>,
    /// Human-readable value backing each axis (e.g. an acquisition date or
    /// seed), aligned to `ProjectionPage::axis_labels`; `None` where an axis
    /// carries no value for this point.
    pub coordinate_labels: [Option<String>; 3],
    /// Set for media a server fetched from the web for a URL catalog, which
    /// the viewer offers to download.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web: Option<WebMedia>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
    /// The matching source within the item, when supplied by a search layout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_detail: Option<String>,
    #[serde(default, skip_serializing_if = "PointStatus::is_ready")]
    pub status: PointStatus,
    /// The server can update this point's position within a coordinate revision.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mutable_position: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub semantic_target_eligible: bool,
    /// Monotonically bumped whenever the item's display file changes,
    /// so viewer caches re-key on `(point_key, media_rev)`.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub media_rev: u64,
    /// Revision of the primary local file used for playback and metadata.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub primary_rev: u64,
    /// Interned indices into `ProjectionPage::cap_table` for zero-latency
    /// client-side context-menu action matching.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub caps: Vec<u16>,
    /// Label rendered on a generic kind tile when the item has no visual face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_label: Option<String>,
    /// Optional normalized generation progress in `0.0..=1.0` while `status == Generating`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<f32>,
    /// True when this point's position is provisional (e.g. a reactive placeholder
    /// awaiting its first true layout placement).
    #[serde(default, skip_serializing_if = "is_false")]
    pub position_provisional: bool,
}

impl ProjectionPoint {
    /// Revision for primary-file consumers, including servers that only
    /// report a display revision for local media.
    pub fn playback_revision(&self) -> u64 {
        if self.primary_rev == 0 && !self.path.is_empty() {
            self.media_rev
        } else {
            self.primary_rev
        }
    }

    pub fn display_face_path(&self) -> Option<&str> {
        self.face_path
            .as_deref()
            .or_else(|| {
                matches!(self.media_type.as_str(), "image" | "video").then_some(self.path.as_str())
            })
            .filter(|path| !path.trim().is_empty())
    }
}

/// Media a server fetched from the web.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebMedia {
    /// Where it came from: an image's address, or the page or file a
    /// video was found at.
    pub source_url: String,
    /// The video plays from the address returned by `POST /media/stream`.
    #[serde(default)]
    pub streamed: bool,
    /// For a link's preview (a thumbnail or hover clip of the page a link
    /// opens), that page, which the viewer offers to open as the next
    /// catalog.
    #[serde(default)]
    pub links_to: Option<String>,
}

/// Names a point's media by `point_key` (preferred) or `path`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaStreamRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default)]
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_key: Option<String>,
}

/// Where a streamed video plays from, good for a few hours: stream
/// addresses expire, so the viewer asks again for a later session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaStream {
    /// The picture, with the sound too unless `audio` is set.
    pub video: MediaInput,
    /// The sound, when the site serves it apart from the picture.
    #[serde(default)]
    pub audio: Option<MediaInput>,
}

/// One address a player reads, with the HTTP headers its server expects
/// (a referrer, cookies, a user agent). A saved copy is a local path with no
/// headers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MediaInput {
    pub url: String,
    #[serde(default)]
    pub http_headers: Vec<(String, String)>,
}

impl MediaInput {
    /// ffmpeg's (and ffprobe's) options for reading this input, to go
    /// before its `-i`: the user agent apart, the other headers as one
    /// block.
    pub fn ffmpeg_options(&self) -> Vec<String> {
        let mut options = Vec::new();
        let mut headers = String::new();
        for (name, value) in &self.http_headers {
            if name.eq_ignore_ascii_case("User-Agent") {
                options.extend(["-user_agent".to_owned(), value.clone()]);
            } else {
                headers.push_str(&format!("{name}: {value}\r\n"));
            }
        }
        if !headers.is_empty() {
            options.extend(["-headers".to_owned(), headers]);
        }
        options
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaDownloadRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default)]
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_key: Option<String>,
    /// The folder to save into, which the server makes a subfolder per site
    /// in; `None` keeps the copy in the server's catalog cache.
    #[serde(default)]
    pub directory: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaDownload {
    /// The saved file.
    pub saved_path: String,
}

/// Where a point sits among the points it is grouped with, for example every
/// image sharing one coordinate value.
///
/// Groups form a grid: along each axis a group occupies one slot, `index`,
/// and its points pack into a block of cubes centered on the slot. The
/// viewer sizes every slot to what it currently shows there, so a closed
/// folder takes one cube and an open one its whole block.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct PointGroup {
    /// Names the group across snapshots, which the slot rank cannot do: a
    /// value discovered later shifts the ranks of everything after it.
    pub key: String,
    /// The group's slot along each axis, counting from 0 at the low end.
    pub index: [u32; 3],
    /// The point's cube center relative to the center of its group's block,
    /// in cube units.
    pub offset: [f32; 3],
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct ProjectionPage {
    /// What each world axis represents, as the server names it. The gizmo and
    /// billboard coordinate labels render these directly, so the viewer needs
    /// no notion of what produced the layout.
    #[serde(default)]
    pub axis_labels: [Option<String>; 3],
    /// Optional per-end `[negative, positive]` pole labels for each world axis.
    /// Where an axis entry is absent, both poles fall back to `axis_labels`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_pole_labels: Option<[Option<[String; 2]>; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_label: Option<String>,
    /// Interned capability strings referenced by `ProjectionPoint::caps`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cap_table: Vec<String>,
    pub offset: usize,
    pub limit: usize,
    pub total: usize,
    pub points: Vec<ProjectionPoint>,
}

/// One request body, shared by `/catalog/stream` and `/projection`.
///
/// Every control value travels on every request. Servers without session
/// support keep no per-client state. The `activated` id names the control
/// the user interacted with, even when its value did not change.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ProjectionRequest {
    pub roots: Vec<String>,
    /// Web pages to fetch media from, alongside the folder roots. A server
    /// without URL support ignores the field.
    pub url_catalogs: Vec<UrlCatalog>,
    /// Ordered dynamic plugin source entries (`dynamic_sources_v1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceEntry>,
    pub control_values: ControlValues,
    /// Targeted plugin control updates (e.g. from `TypedEffect::PatchLayoutControls`).
    /// When non-empty, the host merges only these keys into the active layout as a
    /// deferred submit instead of overwriting unrelated controls from `control_values`.
    #[serde(default, skip_serializing_if = "ControlValues::is_empty")]
    pub control_patch: ControlValues,
    pub activated: Option<String>,
    pub offset: usize,
    pub limit: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub client_capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Re-ingest the requested sources, replacing the named session if supplied.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub force_reload: bool,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub stream_epoch: u64,
    /// With `submit_seq`: this submission's number, increasing per client for
    /// the life of the session. Zero (omitted) on requests that submit nothing.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub submit_seq: u64,
}

impl ProjectionRequest {
    /// A request with no controls set, which is what the viewer sends before
    /// a server has described its panel.
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            ..Self::default()
        }
    }

    pub fn with_roots(mut self, roots: Vec<String>) -> Self {
        self.roots = roots;
        self
    }

    pub fn with_url_catalogs(mut self, url_catalogs: Vec<UrlCatalog>) -> Self {
        self.url_catalogs = url_catalogs;
        self
    }

    pub fn with_sources(mut self, sources: Vec<SourceEntry>) -> Self {
        self.sources = sources;
        self
    }

    pub fn with_controls(mut self, values: ControlValues, activated: Option<String>) -> Self {
        self.control_values = values;
        self.activated = activated;
        self
    }

    pub fn with_control_patch(mut self, patch: ControlValues) -> Self {
        self.control_patch = patch;
        self
    }

    pub fn with_client_capabilities(mut self, capabilities: Vec<String>) -> Self {
        self.client_capabilities = capabilities;
        self
    }

    pub fn with_session(mut self, session_id: impl Into<String>, stream_epoch: u64) -> Self {
        self.session_id = Some(session_id.into());
        self.stream_epoch = stream_epoch;
        self
    }

    pub fn with_submit_seq(mut self, submit_seq: u64) -> Self {
        self.submit_seq = submit_seq;
        self
    }

    pub fn has_capability(&self, capability: &str) -> bool {
        self.client_capabilities
            .iter()
            .any(|candidate| candidate == capability)
    }
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// A web page, or a numbered run of them, whose media a server downloads and
/// shows as a catalog.
///
/// The server fetches each page, follows links on the same site up to
/// `search_depth` levels, downloads the images it finds, and hands the page
/// and every media link to yt-dlp, which also covers stream formats such as
/// HLS and DASH. Every field but `url` has a default, so a catalog saved by
/// an older viewer still parses.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct UrlCatalog {
    /// The page to start from. A `*` stands for a page number: the server
    /// tries `first_page`, then each following integer, and stops at the
    /// first page that fails or shows nothing new, or after `page_limit`.
    pub url: String,
    /// How many levels of same-site links to follow from each page; 0
    /// fetches only the page itself.
    pub search_depth: u32,
    /// The number tried first in place of the `*`.
    pub first_page: u32,
    /// The most numbered pages tried.
    pub page_limit: u32,
    /// Saves every video whole while fetching. Otherwise videos stream:
    /// the fetch keeps only their thumbnails, and each plays from the web.
    pub save_videos_to_disk: bool,
    /// The tallest video yt-dlp picks, in pixels: the best format at or
    /// below it, else the smallest there is. `None` (JSON `null`) takes the
    /// best available.
    pub max_video_height: Option<u32>,
    /// The pages load more content as they are scrolled, so each is opened in
    /// a headless browser and scrolled until it stops growing.
    pub scroll_for_more: bool,
    /// Shows the whole catalog as one folder, as a page browsed away from
    /// does once a link on it was opened as the next catalog.
    pub as_folder: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_end: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_step: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_items: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cookies_from_browser: Option<String>,
}

impl UrlCatalog {
    /// Previous URL catalogs were stored under this cache-home subdirectory.
    pub const LEGACY_CACHE_SUBDIRECTORY: &str = "shape_api/url_catalogs";
    pub const DEFAULT_SEARCH_DEPTH: u32 = 0;
    pub const DEFAULT_FIRST_PAGE: u32 = 1;
    pub const DEFAULT_PAGE_LIMIT: u32 = 20;
    pub const MAX_SEARCH_DEPTH: u32 = 5;
    pub const MAX_PAGE_LIMIT: u32 = 1000;
    pub const DEFAULT_MAX_VIDEO_HEIGHT: Option<u32> = Some(720);

    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            ..Self::default()
        }
    }

    /// Whether the URL carries a `*` for the page number.
    pub fn is_paged(&self) -> bool {
        self.url.contains('*')
    }
}

impl Default for UrlCatalog {
    fn default() -> Self {
        Self {
            url: String::new(),
            search_depth: Self::DEFAULT_SEARCH_DEPTH,
            first_page: Self::DEFAULT_FIRST_PAGE,
            page_limit: Self::DEFAULT_PAGE_LIMIT,
            save_videos_to_disk: false,
            max_video_height: Self::DEFAULT_MAX_VIDEO_HEIGHT,
            scroll_for_more: false,
            as_folder: false,
            page_end: None,
            page_step: None,
            max_items: None,
            cookies_from_browser: None,
        }
    }
}

/// A polyline in server cube space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryPath {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default)]
    pub points: Vec<[f32; 3]>,
    #[serde(default)]
    pub active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[f32; 4]>,
}

/// An NDJSON record from `POST /catalog/stream`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct SubmitRejection {
    pub serial: u64,
    pub submit_seq: u64,
    pub message: String,
    #[serde(default)]
    pub clear_drafts: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CatalogStreamEvent {
    DiscoveryOffer {
        session_id: String,
        stream_epoch: u64,
        revision: u64,
        offer: DiscoveryOffer,
        pending_count: usize,
    },
    /// A full view of the records discovered so far and their control panel.
    /// A finite stream ends with a snapshot whose `complete` flag is true.
    Snapshot {
        #[serde(default)]
        panel: ControlPanel,
        /// Boxed because a snapshot dwarfs the error variant, and the enum is
        /// moved once per streamed line.
        projection: Box<ProjectionPage>,
        complete: bool,
        #[serde(default)]
        roots: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        stream_epoch: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        coord_revision: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        trajectories: Vec<TrajectoryPath>,
        /// With `submit_seq`: the highest accepted `submit_seq` this state
        /// reflects. Zero (omitted) when none.
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        applied_submit_seq: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        submit_rejections: Vec<SubmitRejection>,
        /// With `view_key`: inputs for the viewer's saved-arrangement key.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        view_key: Option<ViewKeyInput>,
    },
    Delta {
        session_id: String,
        stream_epoch: u64,
        coord_revision: u64,
        #[serde(default)]
        upserts: Vec<ProjectionPoint>,
        /// Point keys to remove.
        #[serde(default)]
        removals: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<usize>,
        /// Initial load has settled. Omitted for ordinary live updates.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        complete: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        panel: Option<ControlPanel>,
        /// Leave unchanged when omitted, clear on null, and replace on a string.
        #[serde(
            default,
            deserialize_with = "deserialize_score_label_update",
            skip_serializing_if = "Option::is_none"
        )]
        score_label: Option<Option<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        trajectories: Option<Vec<TrajectoryPath>>,
        /// With `submit_seq`: as on `Snapshot`. Zero (omitted) leaves the
        /// last reported value in place.
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        applied_submit_seq: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        submit_rejections: Vec<SubmitRejection>,
    },
    Activity {
        session_id: String,
        stream_epoch: u64,
        /// Monotonically increasing within `stream_epoch`, starting at 1.
        seq: u64,
        #[serde(default)]
        busy_local_gpu: bool,
        #[serde(default)]
        local_gpu_shared: bool,
        #[serde(default)]
        evict_to_mib: Option<u32>,
        #[serde(default)]
        active_jobs: u32,
        #[serde(default)]
        message: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tasks: Option<TaskSummary>,
    },
    SessionExpired {
        session_id: String,
        #[serde(default)]
        reason: String,
    },
    Error {
        message: String,
        /// Present when an individual source failed permanently. Other sources can continue.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
    },
    Warning {
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
    },
    /// Initial source work can report progress alongside partial scenes.
    Progress {
        #[serde(alias = "progress_message")]
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
    },
    /// Live update for a long-running billboard or world action job.
    ActionState {
        job_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point_key: Option<String>,
        action_id: String,
        state: ActionJobState,
    },
    /// Session sources changed in place (for example after approving a dynamic local source).
    SourcesUpdated {
        session_id: String,
        #[serde(default)]
        sources: Vec<SourceEntry>,
        #[serde(default)]
        roots: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        added_entry_id: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        persist: bool,
    },
    /// Host requests explicit user approval before activating a plugin-requested local root.
    SourceApprovalRequest {
        session_id: String,
        request_id: String,
        plugin_id: String,
        plugin_label: String,
        canonical_path: String,
        #[serde(default)]
        recursive: bool,
        #[serde(default)]
        os_trusted: bool,
    },
    /// Sent while the server is busy with nothing new to report, so a slow
    /// load never trips the read timeout. Receiving one also gives the
    /// callback a chance to cancel an idle stream.
    Heartbeat,
    #[serde(other)]
    Unknown,
}

fn deserialize_score_label_update<'de, D>(
    deserializer: D,
) -> Result<Option<Option<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<String>::deserialize(deserializer).map(Some)
}

/// Deterministic GPU/RAM accounting snapshot embedded in [`TaskSummary`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceSummary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_vram_total_mib: Option<u32>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub gpu_vram_source: String,
    pub gpu_headroom_mib: u32,
    pub viewer_vram_mib: u32,
    pub plugins_vram_mib: u32,
    pub available_vram_mib: u32,
    pub parallel_gpu_tasks: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_total_mib: Option<u32>,
    pub plugins_ram_mib: u32,
}

/// Aggregate state of host background tasks (scans, probes, enrichers, layouts).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TaskSummary {
    /// Monotonic revision incremented only when visible queue state changes.
    pub rev: u64,
    pub running: u32,
    pub queued: u32,
    pub paused: u32,
    pub done: u64,
    pub total: u64,
    pub tasks: Vec<TaskEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resources: Option<ResourceSummary>,
}

/// One per-category progress line inside [`TaskEntry::details`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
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

/// One row in [`TaskSummary::tasks`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TaskEntry {
    pub id: String,
    pub label: String,
    pub state: TaskState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub done: u64,
    pub total: u64,
    pub lane: String,
    pub can_pause: bool,
    pub can_cancel: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_seconds: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<TaskProgressDetail>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub gpu_exclusive: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused_for: Option<String>,
}

/// Lifecycle state of a scheduled host task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    Running,
    Paused,
    Waiting,
    Failed,
    #[default]
    #[serde(other)]
    Queued,
}

/// Control operation accepted by `POST /tasks/control`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskControlAction {
    Pause,
    Resume,
    Cancel,
    RunNow,
}

/// Request payload for `POST /tasks/control`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskControlRequest {
    pub session_id: String,
    pub task_id: String,
    pub action: TaskControlAction,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Reason a viewport report should be evaluated for reactive dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewportTrigger {
    Dwell,
    Manual,
}

/// A camera and GPU yield report in the session's current coordinate frame.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ViewportRequest {
    pub session_id: String,
    pub stream_epoch: u64,
    pub coord_revision: u64,
    pub position_cube: [f32; 3],
    pub forward: [f32; 3],
    pub speed: f32,
    pub active: bool,
    pub request_around_camera: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_point_key: Option<String>,
    pub yield_ack_seq: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub rejection_ack: u64,
    pub yielded: bool,
    pub effective_budget_bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub decode_backlog: u32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub lend_gpu: bool,
    /// Actual GPU texture memory currently committed by the viewer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub committed_vram_bytes: Option<u64>,
    /// Elapsed stationary camera dwell duration in milliseconds.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub dwell_ms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<ViewportTrigger>,
    /// Whether this viewer allows automatic dwell-triggered reactive dispatch.
    #[serde(default, skip_serializing_if = "is_false")]
    pub auto_reactive: bool,
    /// Viewer-resolved local `SlotGrid` slot `[x, y, z]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_hint: Option<[i64; 3]>,
    /// Fractional position within `slot_hint` in `[-0.5, 0.5]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_fraction: Option<[f32; 3]>,
    /// Distance in cube units to the nearest visible point, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_distance_cube: Option<f32>,
}

/// A POST failure that preserves whether a viewport report can be retried.
#[derive(Debug)]
pub struct PostError {
    message: String,
    retryable: bool,
}

impl PostError {
    pub fn is_retryable(&self) -> bool {
        self.retryable
    }
}

impl std::fmt::Display for PostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PostError {}

impl SpatialApiClient {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            token: None,
            // Requests carry the launch token in plain HTTP: never hand them to
            // a proxy from the environment or the system, and never follow a
            // redirect elsewhere with the token.
            client: Client::builder()
                .timeout(READ_TIMEOUT)
                .redirect(redirect::Policy::none())
                .no_proxy()
                .build()
                .expect("HTTP client configuration is valid"),
        }
    }

    /// The HTTP client every request to the host goes through. Callers that
    /// build their own host requests use it to keep its proxy and redirect
    /// rules.
    pub fn http(&self) -> &Client {
        &self.client
    }

    /// Attaches the per-launch `X-Spatial-Token` sent on every route except `GET /health`.
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        let token = token.into();
        self.token = (!token.is_empty()).then_some(token);
        self
    }

    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    /// Whether the server's address is this computer's own.
    pub fn on_this_computer(&self) -> bool {
        let Ok(url) = reqwest::Url::parse(&self.base_url) else {
            return false;
        };
        url.host_str().is_some_and(|host| {
            host == "localhost"
                || host
                    .trim_matches(['[', ']'])
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(|address| address.is_loopback())
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn apply_auth(
        &self,
        builder: reqwest::blocking::RequestBuilder,
    ) -> reqwest::blocking::RequestBuilder {
        match &self.token {
            Some(token) => builder.header(AUTH_TOKEN_HEADER, token),
            None => builder,
        }
    }

    pub fn health(&self) -> reqwest::Result<HealthResponse> {
        self.get_json("/health")
    }

    /// Consume NDJSON as it arrives instead of buffering the HTTP body. Returning
    /// false from the callback cancels the request when the viewer drops a load.
    pub fn stream_catalog(
        &self,
        request: &ProjectionRequest,
        mut receive: impl FnMut(CatalogStreamEvent) -> bool,
    ) -> Result<(), String> {
        let response = self
            .apply_auth(
                self.client
                    .post(format!("{}/catalog/stream", self.base_url))
                    .json(request),
            )
            .send()
            .map_err(|error| format!("Catalog stream failed: {error}"))?;
        if response.status() == reqwest::StatusCode::GONE {
            let event = response
                .json()
                .map_err(|error| format!("Invalid session expiration: {error}"))?;
            receive(event);
            return Ok(());
        }
        let response = response
            .error_for_status()
            .map_err(|error| format!("Catalog stream failed: {error}"))?;
        for line in BufReader::new(response).lines() {
            let line = line.map_err(|error| format!("Catalog stream interrupted: {error}"))?;
            if line.trim().is_empty() {
                continue;
            }
            let event: CatalogStreamEvent = serde_json::from_str(&line)
                .map_err(|error| format!("Invalid catalog stream event: {error}"))?;
            let terminal = matches!(
                &event,
                CatalogStreamEvent::Snapshot {
                    complete: true,
                    session_id: None,
                    ..
                } | CatalogStreamEvent::Error { source: None, .. }
                    | CatalogStreamEvent::SessionExpired { .. }
            );
            if !receive(event) || terminal {
                return Ok(());
            }
        }
        Err("Catalog stream ended before completion.".to_owned())
    }

    /// Reproject without rescanning the roots, for a control change against a
    /// catalog the server already holds.
    pub fn projection(&self, request: &ProjectionRequest) -> reqwest::Result<CatalogSnapshot> {
        self.apply_auth(
            self.client
                .post(format!("{}/projection", self.base_url))
                .json(request),
        )
        .send()?
        .error_for_status()?
        .json()
    }

    /// Submits session controls, reading only whether the server rejected
    /// them: the stream carries the authoritative panel.
    pub fn session_projection_reply(
        &self,
        request: &ProjectionRequest,
    ) -> Result<SessionSubmitReply, String> {
        #[derive(Deserialize, Default)]
        #[serde(default)]
        struct Reply {
            panel: Option<PanelStatus>,
        }

        /// The fields of a full panel that say whether it rejects, decoded
        /// with the same `null` tolerance.
        #[derive(Deserialize, Default)]
        struct PanelStatus {
            #[serde(default)]
            error: Option<String>,
            #[serde(default, deserialize_with = "controls::deserialize_null_default")]
            clear_drafts: bool,
            #[serde(default, deserialize_with = "controls::deserialize_null_default")]
            widgets: Vec<ControlWidget>,
        }

        let response = match self.post("/projection", request, READ_TIMEOUT) {
            Err(error) if error == "session_busy" => return Ok(SessionSubmitReply::Busy),
            result => result?,
        };
        let body = response.bytes().map_err(|error| error.to_string())?;
        if body.iter().all(u8::is_ascii_whitespace) {
            return Ok(SessionSubmitReply::Accepted);
        }
        let reply: Reply = serde_json::from_slice(&body).map_err(|error| error.to_string())?;
        let Some(panel) = reply.panel else {
            return Ok(SessionSubmitReply::Accepted);
        };
        let rejection = panel
            .error
            .or_else(|| first_section_error(&panel.widgets).map(str::to_owned));
        Ok(match rejection {
            Some(error) => SessionSubmitReply::Rejected {
                error,
                clear_drafts: panel.clear_drafts,
            },
            None => SessionSubmitReply::Accepted,
        })
    }

    /// Cancels work and closes an active catalog session.
    pub fn cancel_catalog(&self, session_id: &str) -> Result<(), String> {
        self.post(
            "/catalog/cancel",
            &serde_json::json!({"session_id": session_id}),
            Duration::from_secs(6),
        )?;
        Ok(())
    }

    /// Reports the viewer's camera and GPU yield state to a session server.
    pub fn viewport(&self, request: &ViewportRequest) -> Result<(), String> {
        self.viewport_with_error(request)
            .map_err(|error| error.message)
    }

    /// Reports a viewport update and preserves whether the request can be retried.
    pub fn viewport_with_error(&self, request: &ViewportRequest) -> Result<(), PostError> {
        let response = self.post_with_error("/viewport", request, READ_TIMEOUT)?;
        // Drain any optional 2xx response body so keep-alive connections stay reusable.
        let _ = response.bytes();
        Ok(())
    }

    /// Sends a pause, resume, cancel, or run-now control command for a host background task.
    pub fn control_task(&self, request: &TaskControlRequest) -> Result<(), String> {
        let response = self
            .post_with_error("/tasks/control", request, READ_TIMEOUT)
            .map_err(|error| error.message)?;
        let _ = response.bytes();
        Ok(())
    }

    /// Where the streamed video at `path` (or `point_key`) plays from.
    pub fn media_stream(&self, path: &str) -> Result<MediaStream, String> {
        self.media_stream_for(path, None)
    }

    pub fn media_stream_for(
        &self,
        path: &str,
        point_key: Option<&str>,
    ) -> Result<MediaStream, String> {
        self.session_media_stream(path, point_key, None)
    }

    pub fn session_media_stream(
        &self,
        path: &str,
        point_key: Option<&str>,
        session_id: Option<&str>,
    ) -> Result<MediaStream, String> {
        let request = MediaStreamRequest {
            session_id: session_id.map(str::to_owned),
            path: path.to_owned(),
            point_key: point_key.map(str::to_owned),
        };
        self.post_for_answer("/media/stream", &request, STREAM_RESOLVE_TIMEOUT)
    }

    /// Saves the web media at `path` into `directory`, or into the server's
    /// cache for `None`, and answers once it is saved.
    pub fn media_download(
        &self,
        path: &str,
        directory: Option<&str>,
    ) -> Result<MediaDownload, String> {
        self.media_download_for(path, None, directory)
    }

    pub fn media_download_for(
        &self,
        path: &str,
        point_key: Option<&str>,
        directory: Option<&str>,
    ) -> Result<MediaDownload, String> {
        let request = MediaDownloadRequest {
            session_id: None,
            path: path.to_owned(),
            point_key: point_key.map(str::to_owned),
            directory: directory.map(str::to_owned),
        };
        self.post_for_answer("/media/download", &request, DOWNLOAD_TIMEOUT)
    }

    pub fn list_plugins(&self) -> Result<PluginsListResponse, String> {
        self.get_authed_answer("/plugins", READ_TIMEOUT)
    }

    pub fn preview_plugins(
        &self,
        request: &PluginPreviewRequest,
    ) -> Result<PluginPreviewResponse, String> {
        self.post_for_answer("/plugins/preview", request, READ_TIMEOUT)
    }

    pub fn resolve_plugin(
        &self,
        request: &PluginResolveRequest,
    ) -> Result<PluginResolveResponse, String> {
        self.post_for_answer("/plugins/resolve", request, Duration::from_secs(120))
    }

    pub fn install_plugin_stream(
        &self,
        request: &PluginInstallRequest,
        mut receive: impl FnMut(PluginInstallEvent) -> bool,
    ) -> Result<(), String> {
        let response = self
            .apply_auth(
                self.client
                    .post(format!("{}/plugins/install", self.base_url))
                    .timeout(DOWNLOAD_TIMEOUT)
                    .json(request),
            )
            .send()
            .map_err(|error| error.to_string())?;
        let status = response.status();
        if !status.is_success() {
            let message = response.text().unwrap_or_default();
            return Err(server_message(&message).unwrap_or_else(|| format!("{status}")));
        }
        for line in BufReader::new(response).lines() {
            let line =
                line.map_err(|error| format!("Plugin install stream interrupted: {error}"))?;
            if line.trim().is_empty() {
                continue;
            }
            let event: PluginInstallEvent = serde_json::from_str(&line)
                .map_err(|error| format!("Invalid plugin install event: {error}"))?;
            let terminal = matches!(
                &event,
                PluginInstallEvent::Done { .. } | PluginInstallEvent::Error { .. }
            );
            if !receive(event) || terminal {
                return Ok(());
            }
        }
        Err("Plugin install stream ended before completion.".to_owned())
    }

    pub fn enable_plugin(&self, plugin_id: &str) -> Result<PluginsListResponse, String> {
        let encoded = encode_path_segment(plugin_id);
        self.post_for_answer(
            &format!("/plugins/{encoded}/enable"),
            &PluginMutateRequest::default(),
            READ_TIMEOUT,
        )
    }

    pub fn disable_plugin(
        &self,
        plugin_id: &str,
        cascade: bool,
    ) -> Result<PluginsListResponse, String> {
        let encoded = encode_path_segment(plugin_id);
        self.post_for_answer(
            &format!("/plugins/{encoded}/disable"),
            &PluginMutateRequest { cascade },
            READ_TIMEOUT,
        )
    }

    pub fn restart_plugin(&self, plugin_id: &str) -> Result<PluginsListResponse, String> {
        let encoded = encode_path_segment(plugin_id);
        self.post_for_answer(
            &format!("/plugins/{encoded}/restart"),
            &PluginMutateRequest::default(),
            READ_TIMEOUT,
        )
    }

    pub fn uninstall_plugin(
        &self,
        plugin_id: &str,
        cascade: bool,
    ) -> Result<PluginsListResponse, String> {
        let encoded = encode_path_segment(plugin_id);
        self.post_for_answer(
            &format!("/plugins/{encoded}/uninstall"),
            &PluginMutateRequest { cascade },
            READ_TIMEOUT,
        )
    }

    pub fn rollback_plugins(&self) -> Result<PluginsListResponse, String> {
        self.post_for_answer(
            "/plugins/rollback",
            &PluginMutateRequest::default(),
            Duration::from_secs(120),
        )
    }

    pub fn configure_plugin(
        &self,
        plugin_id: &str,
        values: ControlValues,
    ) -> Result<PluginsListResponse, String> {
        let encoded = encode_path_segment(plugin_id);
        let response = self
            .apply_auth(
                self.client
                    .put(format!("{}/plugins/{encoded}/config", self.base_url))
                    .timeout(READ_TIMEOUT)
                    .json(&PluginConfigRequest { values }),
            )
            .send()
            .map_err(|error| error.to_string())?;
        let status = response.status();
        if !status.is_success() {
            let message = response.text().unwrap_or_default();
            return Err(server_message(&message).unwrap_or_else(|| format!("{status}")));
        }
        response.json().map_err(|error| error.to_string())
    }

    pub fn plugin_logs(&self, plugin_id: &str) -> Result<PluginLogsResponse, String> {
        let encoded = encode_path_segment(plugin_id);
        self.get_authed_answer(&format!("/plugins/{encoded}/logs"), READ_TIMEOUT)
    }

    pub fn source_schemas(&self) -> Result<SourcesSchemasResponse, String> {
        self.get_authed_answer("/sources/schemas", READ_TIMEOUT)
    }

    pub fn validate_source(
        &self,
        request: &SourceValidateRequest,
    ) -> Result<SourceValidateResponse, String> {
        self.post_for_answer("/sources/validate", request, READ_TIMEOUT)
    }

    pub fn action_catalog(&self) -> Result<ActionCatalogResponse, String> {
        self.get_authed_answer("/actions/catalog", READ_TIMEOUT)
    }

    pub fn item_actions(&self, point_key: &str) -> Result<ActionCatalogResponse, String> {
        self.item_actions_for(point_key, None)
    }

    pub fn item_actions_for(
        &self,
        point_key: &str,
        session_id: Option<&str>,
    ) -> Result<ActionCatalogResponse, String> {
        let suffix = session_id.map_or_else(String::new, |id| {
            format!("?session_id={}", encode_path_segment(id))
        });
        let encoded = encode_path_segment(point_key);
        self.get_authed_answer(&format!("/items/{encoded}/actions{suffix}"), READ_TIMEOUT)
    }

    pub fn execute_action(
        &self,
        request: &ActionExecuteRequest,
    ) -> Result<ActionExecuteResponse, String> {
        self.post_for_answer("/items/action", request, READ_TIMEOUT)
    }

    /// Executes an action on behalf of a sandboxed viewer-side Wasm module,
    /// tagging the request with `X-Spatial-Viewer-Module: <alias>::<module_id>`
    /// so the host enforces `viewer_dispatch_actions` allowlisting.
    pub fn execute_action_for_viewer_module(
        &self,
        viewer_module_id: &str,
        request: &ActionExecuteRequest,
    ) -> Result<ActionExecuteResponse, String> {
        let qualified = viewer_module_id.trim();
        let Some((alias, module_id)) = qualified.split_once("::") else {
            return Err("viewer_module_id must be qualified as `<alias>::<module_id>`".to_owned());
        };
        if alias.is_empty()
            || module_id.is_empty()
            || qualified
                .bytes()
                .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
        {
            return Err("viewer_module_id contains invalid characters".to_owned());
        }
        let response = self
            .apply_auth(
                self.client
                    .post(format!("{}/items/action", self.base_url))
                    .header("X-Spatial-Viewer-Module", qualified)
                    .timeout(READ_TIMEOUT)
                    .json(request),
            )
            .send()
            .map_err(|error| error.to_string())?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(server_message(&body).unwrap_or_else(|| status.to_string()));
        }
        response.json().map_err(|error| error.to_string())
    }

    pub fn cancel_action(&self, job_id: &str) -> Result<(), String> {
        let encoded = encode_path_segment(job_id);
        let response = self.post(
            &format!("/items/action/{encoded}/cancel"),
            &serde_json::json!({}),
            READ_TIMEOUT,
        )?;
        let _ = response.bytes();
        Ok(())
    }

    /// Lists currently enabled and validated viewer-side Wasm modules.
    /// Returns `Ok(None)` on `304 Not Modified` when `if_none_match` matches.
    pub fn list_viewer_modules(
        &self,
        if_none_match: Option<u64>,
    ) -> Result<Option<ViewerModulesListResponse>, String> {
        let mut req = self
            .client
            .get(format!("{}/viewer-plugins", self.base_url))
            .timeout(READ_TIMEOUT);
        if let Some(rev) = if_none_match {
            req = req.header(reqwest::header::IF_NONE_MATCH, format!("\"{rev}\""));
        }
        let response = self
            .apply_auth(req)
            .send()
            .map_err(|error| error.to_string())?;
        let status = response.status();
        if status == StatusCode::NOT_MODIFIED {
            return Ok(None);
        }
        if !status.is_success() {
            let body = read_bounded_body(response, MAX_ERROR_BODY_BYTES).unwrap_or_default();
            let message = String::from_utf8_lossy(&body);
            return Err(server_message(&message).unwrap_or_else(|| format!("{status}")));
        }
        let bytes = read_bounded_body(response, MAX_VIEWER_LIST_BYTES)?;
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|error| error.to_string())
    }

    /// Downloads a validated viewer-side Wasm component artifact by its 64-hex SHA-256 digest,
    /// enforcing a streaming byte ceiling (clamped to [`MAX_VIEWER_ARTIFACT_BYTES`]) and
    /// verifying any returned `X-Spatial-Sha256` header.
    pub fn fetch_viewer_artifact(&self, sha256: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        if !is_sha256_hex(sha256) {
            return Err("invalid viewer artifact sha256 digest".to_owned());
        }
        let capped_max_bytes = max_bytes.min(MAX_VIEWER_ARTIFACT_BYTES);
        let response = self
            .apply_auth(
                self.client
                    .get(format!(
                        "{}/viewer-plugins/artifacts/{sha256}",
                        self.base_url
                    ))
                    .timeout(READ_TIMEOUT),
            )
            .send()
            .map_err(|error| error.to_string())?;
        let status = response.status();
        if !status.is_success() {
            let body = read_bounded_body(response, MAX_ERROR_BODY_BYTES).unwrap_or_default();
            let message = String::from_utf8_lossy(&body);
            return Err(server_message(&message).unwrap_or_else(|| format!("{status}")));
        }
        if let Some(header_digest) = response.headers().get(ARTIFACT_SHA256_HEADER) {
            let header_str = header_digest
                .to_str()
                .map_err(|_| "invalid X-Spatial-Sha256 response header".to_owned())?;
            if header_str != sha256 {
                return Err(format!(
                    "viewer artifact digest header mismatch: expected {sha256}, got {header_str}"
                ));
            }
        }
        read_bounded_body(response, capped_max_bytes)
    }

    /// Issues a plugin-scoped HTTP proxy call (`GET` or `POST`) to
    /// `/viewer-plugins/proxy/<plugin_alias><path>`, rejecting traversal,
    /// control characters, WHATWG URL normalization deltas, redirects, and
    /// responses exceeding `max_response_bytes`.
    pub fn viewer_plugin_http_proxy(
        &self,
        plugin_alias: &str,
        method: &str,
        path: &str,
        body: Option<&serde_json::Value>,
        max_response_bytes: usize,
    ) -> Result<(u16, String), String> {
        validate_proxy_alias(plugin_alias)?;
        let route_path = validate_proxy_path_and_query(path)?;
        let full_url = format!(
            "{}/viewer-plugins/proxy/{plugin_alias}{path}",
            self.base_url
        );
        let base_parsed = Url::parse(&self.base_url)
            .map_err(|error| format!("invalid client base_url: {error}"))?;
        let parsed =
            Url::parse(&full_url).map_err(|error| format!("invalid viewer proxy URL: {error}"))?;
        let expected_path = format!(
            "{}/viewer-plugins/proxy/{plugin_alias}{route_path}",
            base_parsed.path().trim_end_matches('/')
        );
        if parsed.scheme() != base_parsed.scheme()
            || parsed.host_str() != base_parsed.host_str()
            || parsed.port_or_known_default() != base_parsed.port_or_known_default()
            || parsed.path() != expected_path
        {
            return Err("viewer plugin HTTP proxy URL failed normalization check".to_owned());
        }

        let builder = match method {
            "GET" | "get" => self.client.get(parsed).timeout(READ_TIMEOUT),
            "POST" | "post" => {
                let req = self.client.post(parsed).timeout(READ_TIMEOUT);
                match body {
                    Some(json_body) => req.json(json_body),
                    None => req,
                }
            }
            other => {
                return Err(format!(
                    "unsupported viewer plugin HTTP proxy method: {other}"
                ));
            }
        };
        let response = self
            .apply_auth(builder)
            .send()
            .map_err(|error| error.to_string())?;
        let status = response.status();
        if status.is_redirection() {
            return Err(format!(
                "viewer plugin HTTP proxy refused redirect ({status})"
            ));
        }
        let bytes = read_bounded_body(response, max_response_bytes)?;
        let text = String::from_utf8(bytes)
            .map_err(|_| "viewer plugin HTTP proxy response was not valid UTF-8".to_owned())?;
        Ok((status.as_u16(), text))
    }

    /// Submits the user's decision for a dynamic local source approval request.
    pub fn submit_source_approval(&self, request: &SourceApprovalSubmit) -> Result<(), String> {
        let response = self.post("/sources/approval", request, READ_TIMEOUT)?;
        let _ = response.bytes();
        Ok(())
    }

    /// Queries the host's live GPU/RAM/CPU resource budget and active leases (`GET /resources`).
    pub fn fetch_resources(&self) -> Result<serde_json::Value, String> {
        self.fetch_resources_as()
    }

    /// Typed variant of [`Self::fetch_resources`] for callers sharing protocol resource structs.
    pub fn fetch_resources_as<T>(&self) -> Result<T, String>
    where
        T: for<'de> Deserialize<'de>,
    {
        self.get_authed_answer("/resources", READ_TIMEOUT)
    }

    fn get_authed_answer<T>(&self, path: &str, timeout: Duration) -> Result<T, String>
    where
        T: for<'de> Deserialize<'de>,
    {
        let response = self
            .apply_auth(
                self.client
                    .get(format!("{}{}", self.base_url, path))
                    .timeout(timeout),
            )
            .send()
            .map_err(|error| error.to_string())?;
        let status = response.status();
        if !status.is_success() {
            let message = response.text().unwrap_or_default();
            return Err(server_message(&message).unwrap_or_else(|| format!("{status}")));
        }
        response.json().map_err(|error| error.to_string())
    }

    /// Posts `body` and reads the answer, or the server's own message when it
    /// refuses.
    fn post_for_answer<T>(
        &self,
        path: &str,
        body: &impl Serialize,
        timeout: Duration,
    ) -> Result<T, String>
    where
        T: for<'de> Deserialize<'de>,
    {
        self.post(path, body, timeout)?
            .json()
            .map_err(|error| error.to_string())
    }

    fn post(
        &self,
        path: &str,
        body: &impl Serialize,
        timeout: Duration,
    ) -> Result<Response, String> {
        self.post_with_error(path, body, timeout)
            .map_err(|error| error.message)
    }

    fn post_with_error(
        &self,
        path: &str,
        body: &impl Serialize,
        timeout: Duration,
    ) -> Result<Response, PostError> {
        let response = self
            .apply_auth(
                self.client
                    .post(format!("{}{}", self.base_url, path))
                    .timeout(timeout)
                    .json(body),
            )
            .send()
            .map_err(|error| PostError {
                retryable: error.is_timeout() || error.is_request(),
                message: error.to_string(),
            })?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            let message = server_message(&body).unwrap_or_else(|| status.to_string());
            return Err(PostError {
                retryable: status == StatusCode::SERVICE_UNAVAILABLE && message == "session_busy",
                message,
            });
        }
        Ok(response)
    }

    fn get_json<T>(&self, path: &str) -> reqwest::Result<T>
    where
        T: for<'de> Deserialize<'de>,
    {
        self.client
            .get(format!("{}{}", self.base_url, path))
            .send()?
            .error_for_status()?
            .json()
    }
}

fn encode_path_segment(segment: &str) -> String {
    let mut encoded = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

fn read_bounded_body(mut response: Response, max_bytes: usize) -> Result<Vec<u8>, String> {
    if let Some(len) = response.content_length() {
        if len > max_bytes as u64 {
            return Err(format!(
                "response body size {len} exceeds maximum {max_bytes} bytes"
            ));
        }
    }
    let mut out = Vec::new();
    let mut limited = (&mut response).take((max_bytes as u64).saturating_add(1));
    limited
        .read_to_end(&mut out)
        .map_err(|error| error.to_string())?;
    if out.len() > max_bytes {
        return Err(format!("response body exceeded maximum {max_bytes} bytes"));
    }
    Ok(out)
}

fn is_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_proxy_alias(alias: &str) -> Result<(), String> {
    if alias.is_empty()
        || alias.len() > 64
        || !alias
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
    {
        return Err(format!("invalid viewer plugin alias: {alias:?}"));
    }
    Ok(())
}

/// Validates a viewer plugin proxy path + optional query string and returns the route path
/// (without query) if safe.
fn validate_proxy_path_and_query(path: &str) -> Result<&str, String> {
    if !path.is_ascii()
        || path.contains('#')
        || path.contains('\\')
        || path.bytes().any(|b| b.is_ascii_control() || b == b' ')
    {
        return Err("viewer plugin proxy path contains forbidden characters".to_owned());
    }
    let (route_path, query) = match path.split_once('?') {
        Some((left, right)) => (left, Some(right)),
        None => (path, None),
    };
    if let Some(q) = query {
        if q.len() > MAX_PROXY_QUERY_BYTES {
            return Err("viewer plugin proxy query string exceeds size limit".to_owned());
        }
    }
    let Some(tail) = route_path.strip_prefix('/') else {
        return Err("viewer plugin proxy path must start with '/'".to_owned());
    };
    if tail.is_empty() {
        return Err("viewer plugin proxy path must include at least one segment".to_owned());
    }
    for segment in tail.split('/') {
        if segment.is_empty() || matches!(segment, "." | "..") {
            return Err("viewer plugin proxy path contains empty or dot segment".to_owned());
        }
        let decoded = percent_decode_segment(segment)?;
        if decoded.is_empty()
            || matches!(decoded.as_str(), "." | "..")
            || decoded
                .bytes()
                .any(|b| b == b'/' || b == b'\\' || b == b'%' || b.is_ascii_control())
        {
            return Err("viewer plugin proxy path contains forbidden encoded segment".to_owned());
        }
    }
    Ok(route_path)
}

fn percent_decode_segment(segment: &str) -> Result<String, String> {
    let bytes = segment.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("malformed percent-encoding in proxy path".to_owned());
            }
            let hi = hex_nibble(bytes[i + 1])
                .ok_or_else(|| "malformed percent-encoding in proxy path".to_owned())?;
            let lo = hex_nibble(bytes[i + 2])
                .ok_or_else(|| "malformed percent-encoding in proxy path".to_owned())?;
            decoded.push((hi << 4) | lo);
            i += 3;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(decoded).map_err(|_| "non-UTF-8 percent-encoded proxy segment".to_owned())
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// The non-streaming form of a snapshot, returned by `/projection`.
#[derive(Debug, Default, Deserialize, Serialize)]
pub struct CatalogSnapshot {
    #[serde(default)]
    pub panel: ControlPanel,
    pub projection: ProjectionPage,
}

/// The message in an error answer: FastAPI's `{"detail": ...}`, a plain
/// `{"error": ...}`, or the body itself.
fn server_message(body: &str) -> Option<String> {
    let body = body.trim();
    if body.is_empty() {
        return None;
    }
    let from_json = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|value| {
            ["detail", "error"]
                .into_iter()
                .find_map(|key| value.get(key)?.as_str().map(str::to_owned))
        });
    Some(from_json.unwrap_or_else(|| body.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::mpsc,
        time::Duration,
    };

    fn snapshot(complete: bool) -> String {
        serde_json::json!({
            "kind": "snapshot", "roots": ["fixture"], "complete": complete,
            "panel": {"revision": 1, "title": "Axes", "summary": "0 pts", "widgets": []},
            "projection": {"axis_labels": [null,null,null],
                "offset": 0, "limit": 1, "total": 0, "points": []}
        })
        .to_string()
            + "\n"
    }

    fn request() -> ProjectionRequest {
        ProjectionRequest::new(100).with_roots(vec!["fixture".to_owned()])
    }

    #[test]
    fn projection_scores_are_optional_per_point_and_page() {
        let point = |image_id| {
            serde_json::json!({
                "image_id": image_id, "path": "a.png", "position": [0, 0, 0],
                "media_type": "image", "coordinate_labels": [null, null, null]
            })
        };
        let mut scored_point = point(0);
        scored_point["score"] = serde_json::json!(0.75);
        let mut other_scored_point = point(1);
        other_scored_point["score"] = serde_json::json!(0.0);

        for (points, label, expected) in [
            (
                [scored_point.clone(), other_scored_point],
                Some("Matches"),
                [Some(0.75), Some(0.0)],
            ),
            ([point(0), point(1)], None, [None, None]),
            (
                [scored_point, point(1)],
                Some("Debug scores"),
                [Some(0.75), None],
            ),
        ] {
            let mut projection = serde_json::json!({
                "offset": 0, "limit": 2, "total": 2, "points": points
            });
            if let Some(label) = label {
                projection["score_label"] = serde_json::json!(label);
            }
            let snapshot: CatalogSnapshot =
                serde_json::from_value(serde_json::json!({"projection": projection})).unwrap();
            assert_eq!(snapshot.projection.score_label.as_deref(), label);
            assert_eq!(
                snapshot
                    .projection
                    .points
                    .iter()
                    .map(|point| point.score)
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn catalog_stream_delivers_first_event_before_response_finishes() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
        let (first_received, wait_for_first) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut buffer = [0; 8192];
            let _request_bytes = socket.read(&mut buffer).unwrap();
            let first = snapshot(false);
            let final_event = snapshot(true);
            write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{first}", first.len() + final_event.len()).unwrap();
            socket.flush().unwrap();
            wait_for_first
                .recv_timeout(Duration::from_secs(5))
                .expect("client buffered the stream");
            socket.write_all(final_event.as_bytes()).unwrap();
        });
        let mut events = 0;
        client
            .stream_catalog(&request(), |_| {
                events += 1;
                if events == 1 {
                    first_received.send(()).unwrap();
                }
                true
            })
            .unwrap();
        server.join().unwrap();
        assert_eq!(events, 2);
    }

    #[test]
    fn ffmpeg_reads_the_user_agent_apart_from_the_other_headers() {
        let input = MediaInput {
            url: "https://cdn.example.com/v.mp4".to_owned(),
            http_headers: vec![
                ("User-Agent".to_owned(), "Agent/1".to_owned()),
                ("Referer".to_owned(), "https://example.com/".to_owned()),
                ("Cookie".to_owned(), "a=1".to_owned()),
            ],
        };
        assert_eq!(
            input.ffmpeg_options(),
            [
                "-user_agent",
                "Agent/1",
                "-headers",
                "Referer: https://example.com/\r\nCookie: a=1\r\n"
            ]
        );
    }

    #[test]
    fn catalog_stream_passes_heartbeats_through_until_completion() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut buffer = [0; 8192];
            let _request_bytes = socket.read(&mut buffer).unwrap();
            let body = format!(
                "{}{{\"kind\":\"heartbeat\"}}\n{}",
                snapshot(false),
                snapshot(true)
            );
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let mut kinds = Vec::new();
        client
            .stream_catalog(&request(), |event| {
                kinds.push(match event {
                    CatalogStreamEvent::Snapshot { complete, .. } => {
                        if complete {
                            "complete"
                        } else {
                            "partial"
                        }
                    }
                    CatalogStreamEvent::Error { .. } => "error",
                    CatalogStreamEvent::Progress { .. } => "progress",
                    CatalogStreamEvent::Heartbeat => "heartbeat",
                    _ => panic!("unexpected event: {event:?}"),
                });
                true
            })
            .unwrap();
        server.join().unwrap();
        assert_eq!(kinds, ["partial", "heartbeat", "complete"]);
    }

    #[test]
    fn catalog_stream_forwards_session_events_and_stops_at_expiration_or_error() {
        for terminal in [
            r#"{"kind":"session_expired","session_id":"s1","reason":"idle"}"#,
            r#"{"kind":"error","message":"unavailable"}"#,
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let client =
                SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
            let server = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                let mut buffer = [0; 8192];
                let _request_bytes = socket.read(&mut buffer).unwrap();
                let body = format!(
                    "{}{}\n{}\n{}\n{terminal}\ninvalid JSON\n",
                    snapshot(false),
                    r#"{"kind":"delta","session_id":"s1","stream_epoch":2,"coord_revision":1}"#,
                    r#"{"kind":"activity","session_id":"s1","stream_epoch":2,"seq":10}"#,
                    r#"{"kind":"future_event","payload":{"example":true}}"#,
                );
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            });
            let mut events = Vec::new();
            client
                .stream_catalog(&request(), |event| {
                    events.push(event);
                    true
                })
                .unwrap();
            server.join().unwrap();

            let [CatalogStreamEvent::Snapshot {
                complete: false, ..
            }, CatalogStreamEvent::Delta {
                coord_revision: 1, ..
            }, CatalogStreamEvent::Activity { seq: 10, .. }, CatalogStreamEvent::Unknown, last] =
                events.as_slice()
            else {
                panic!("unexpected events: {events:?}");
            };
            assert_eq!(
                serde_json::to_value(last).unwrap(),
                serde_json::from_str::<serde_json::Value>(terminal).unwrap()
            );
        }
    }

    #[test]
    fn viewport_posts_the_report_and_accepts_an_empty_success_response() {
        let request: ViewportRequest = serde_json::from_str(include_str!(
            "../../../docs/fixtures/v1/wire/viewport_request.json"
        ))
        .unwrap();
        for (status, body, expected) in [
            ("204 No Content", "", Ok(())),
            (
                "409 Conflict",
                r#"{"error":"stale coordinate revision"}"#,
                Err("stale coordinate revision".to_owned()),
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let client =
                SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
            let server = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(&mut socket);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert_eq!(line.trim_end(), "POST /viewport HTTP/1.1");
                let mut content_length = None;
                loop {
                    line.clear();
                    assert!(reader.read_line(&mut line).unwrap() > 0);
                    if line == "\r\n" {
                        break;
                    }
                    let (name, value) = line.split_once(':').unwrap();
                    if name.eq_ignore_ascii_case("content-length") {
                        content_length = Some(value.trim().parse::<usize>().unwrap());
                    }
                }
                let mut payload = vec![0; content_length.expect("request content length")];
                reader.read_exact(&mut payload).unwrap();
                let received: ViewportRequest = serde_json::from_slice(&payload).unwrap();
                write!(
                    socket,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                received
            });

            assert_eq!(client.viewport(&request), expected);
            assert_eq!(server.join().unwrap(), request);
        }
    }

    /// A session reply is a rejection when the panel or any section carries
    /// an error, and passes `clear_drafts` through.
    #[test]
    fn session_reply_reports_panel_and_section_rejections() {
        let reply_to = |body: String| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let client =
                SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
            let server = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut buffer = [0; 8192];
                let _ = socket.read(&mut buffer).unwrap();
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            });
            let reply = client.session_projection_reply(&request());
            server.join().unwrap();
            reply.unwrap()
        };
        let section_error = serde_json::json!({"panel": {"widgets": [
            {"kind": "sections", "id": "s", "sections": [
                {"id": "axes", "label": "Axes", "error": "bad axis", "children": []}
            ]}
        ]}});

        assert_eq!(reply_to(String::new()), SessionSubmitReply::Accepted);
        assert_eq!(
            reply_to(serde_json::json!({"panel": {"widgets": []}}).to_string()),
            SessionSubmitReply::Accepted
        );
        assert_eq!(
            reply_to(section_error.to_string()),
            SessionSubmitReply::Rejected {
                error: "bad axis".into(),
                clear_drafts: false
            }
        );
        assert_eq!(
            reply_to(
                serde_json::json!({"panel": {"error": "bad", "clear_drafts": null, "widgets": null}})
                    .to_string()
            ),
            SessionSubmitReply::Rejected {
                error: "bad".into(),
                clear_drafts: false
            }
        );
        assert_eq!(
            reply_to(
                serde_json::json!({"panel": {"error": "reset", "clear_drafts": true}}).to_string()
            ),
            SessionSubmitReply::Rejected {
                error: "reset".into(),
                clear_drafts: true
            }
        );
    }

    #[test]
    fn catalog_stream_rejects_missing_completion() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut buffer = [0; 8192];
            let _request_bytes = socket.read(&mut buffer).unwrap();
            let body = snapshot(false);
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let error = client.stream_catalog(&request(), |_| true).unwrap_err();
        server.join().unwrap();
        assert!(error.contains("before completion"), "{error}");
    }

    /// The whole control contract is carried in the request body, so a server
    /// receives values and the activated id without any query-string encoding.
    #[test]
    fn requests_carry_every_control_value_and_the_activated_control() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
        let (body_sender, body_receiver) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut buffer = [0; 8192];
            let read = socket.read(&mut buffer).unwrap();
            body_sender
                .send(String::from_utf8_lossy(&buffer[..read]).into_owned())
                .unwrap();
            let body = serde_json::json!({
                "panel": {"revision": 1, "widgets": []},
                "projection": {"axis_labels": ["Seed", null, null],
                    "offset": 0, "limit": 1, "total": 0, "points": []}
            })
            .to_string();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let values = ControlValues::from([
            ("shape".to_owned(), ControlValue::Text("cube".to_owned())),
            ("radius".to_owned(), ControlValue::Number(12.5)),
        ]);
        let snapshot = client
            .projection(&request().with_controls(values, Some("randomize".to_owned())))
            .unwrap();
        let request_text = body_receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        server.join().unwrap();

        assert!(
            request_text.starts_with("POST /projection"),
            "{request_text}"
        );
        assert!(request_text.contains(r#""shape":"cube""#), "{request_text}");
        assert!(request_text.contains(r#""radius":12.5"#), "{request_text}");
        assert!(
            request_text.contains(r#""activated":"randomize""#),
            "{request_text}"
        );
        assert_eq!(snapshot.projection.axis_labels[0].as_deref(), Some("Seed"));
    }

    #[test]
    fn client_with_token_authenticates_api_routes_but_not_health() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()))
            .with_token("secret-launch-token");
        let (tx, rx) = mpsc::channel();
        let server = std::thread::spawn(move || {
            for response_body in [
                r#"{"status":"ok","capabilities":["plugins_v1"]}"#,
                r#"{"plugins":[]}"#,
            ] {
                let (mut socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut buffer = [0; 4096];
                let read = socket.read(&mut buffer).unwrap();
                tx.send(String::from_utf8_lossy(&buffer[..read]).into_owned())
                    .unwrap();
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                    response_body.len()
                )
                .unwrap();
            }
        });

        let health = client.health().unwrap();
        assert_eq!(health.capabilities, vec![CAPABILITY_PLUGINS_V1]);
        let plugins = client.list_plugins().unwrap();
        assert!(plugins.plugins.is_empty());

        let health_req = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let plugins_req = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        server.join().unwrap();

        assert!(
            !health_req
                .to_ascii_lowercase()
                .contains(&AUTH_TOKEN_HEADER.to_ascii_lowercase()),
            "health probe must not carry auth token: {health_req}"
        );
        assert!(
            plugins_req
                .to_ascii_lowercase()
                .contains("x-spatial-token: secret-launch-token"),
            "authenticated routes must carry X-Spatial-Token: {plugins_req}"
        );
    }

    #[test]
    fn only_a_loopback_address_is_this_computer() {
        let local = |url: &str| SpatialApiClient::new(url).on_this_computer();
        for url in [
            "http://127.0.0.1:8766",
            "http://localhost:1/",
            "http://[::1]:9",
        ] {
            assert!(local(url), "{url}");
        }
        for url in [
            "http://192.168.1.4:8766",
            "http://localhost.example.com",
            "http://127.0.0.1.example.com",
            "",
        ] {
            assert!(!local(url), "{url}");
        }
    }

    #[test]
    fn viewer_modules_list_artifact_cap_and_proxy_validation() {
        let valid_sha = "a".repeat(64);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()))
            .with_token("tok");
        let sha_for_server = valid_sha.clone();
        let server = std::thread::spawn(move || {
            // 1. GET /viewer-plugins with If-None-Match -> 304
            {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.contains("GET /viewer-plugins HTTP/1.1"));
                assert!(req.to_ascii_lowercase().contains("if-none-match: \"3\""));
                write!(
                    sock,
                    "HTTP/1.1 304 Not Modified\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .unwrap();
            }
            // 2. GET /viewer-plugins -> 200 JSON
            {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).unwrap();
                let body = r#"{"rev":4,"modules":[],"errors":[]}"#;
                write!(
                    sock,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
            // 3. GET /viewer-plugins/artifacts/<sha> within cap
            {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).unwrap();
                let body = b"\0asm\x0d\0\x01\0";
                write!(
                    sock,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/wasm\r\nX-Spatial-Sha256: {sha_for_server}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                sock.write_all(body).unwrap();
            }
            // 4. GET /viewer-plugins/artifacts/<sha> exceeding cap (no Content-Length)
            {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).unwrap();
                write!(
                    sock,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/wasm\r\nConnection: close\r\n\r\n"
                )
                .unwrap();
                let _ = sock.write_all(&[0u8; 64]);
            }
            // 5. Proxy GET 200 OK
            {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.contains(
                    "GET /viewer-plugins/proxy/inspector/catalog/summary?limit=5 HTTP/1.1"
                ));
                let body = r#"{"count":5}"#;
                write!(
                    sock,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
            // 6. Proxy redirect refused (Policy::none)
            {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).unwrap();
                write!(
                    sock,
                    "HTTP/1.1 302 Found\r\nLocation: http://evil.example/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .unwrap();
            }
            // 7. POST /sources/approval
            {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.contains("POST /sources/approval HTTP/1.1"));
                assert!(req.contains("allow_once"));
                write!(
                    sock,
                    "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .unwrap();
            }
            // 8. GET /resources
            {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.contains("GET /resources HTTP/1.1"));
                let body = r#"{"snapshot":{"gpu_vram_total_mib":24576}}"#;
                write!(
                    sock,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });

        assert!(client.list_viewer_modules(Some(3)).unwrap().is_none());
        let list = client.list_viewer_modules(None).unwrap().unwrap();
        assert_eq!(list.rev, 4);

        assert!(client.fetch_viewer_artifact("not-a-sha", 1024).is_err());
        let wasm = client.fetch_viewer_artifact(&valid_sha, 1024).unwrap();
        assert_eq!(wasm, b"\0asm\x0d\0\x01\0");
        assert!(client.fetch_viewer_artifact(&valid_sha, 16).is_err());

        // Traversal and normalization attacks fail before hitting the socket.
        for bad in [
            "/catalog/../plugins/install",
            "/catalog/%2e%2e/plugins/enable",
            "/catalog/..%2fplugins",
            "/catalog\\..\\plugins",
            "/catalog/summary#frag",
            "/catalog//summary",
            "relative/path",
        ] {
            assert!(
                client
                    .viewer_plugin_http_proxy("inspector", "GET", bad, None, 1024)
                    .is_err(),
                "expected proxy path rejection for {bad}"
            );
        }
        assert!(client
            .viewer_plugin_http_proxy("../bad", "GET", "/ok", None, 1024)
            .is_err());

        let (status, text) = client
            .viewer_plugin_http_proxy("inspector", "GET", "/catalog/summary?limit=5", None, 1024)
            .unwrap();
        assert_eq!(status, 200);
        assert_eq!(text, r#"{"count":5}"#);

        assert!(client
            .viewer_plugin_http_proxy("inspector", "GET", "/catalog/summary", None, 1024)
            .is_err());

        client
            .submit_source_approval(&SourceApprovalSubmit {
                session_id: "s1".into(),
                request_id: "req-1".into(),
                decision: SourceApprovalDecision::AllowOnce,
            })
            .unwrap();

        let resources = client.fetch_resources().unwrap();
        assert_eq!(resources["snapshot"]["gpu_vram_total_mib"], 24576);

        server.join().unwrap();
    }

    #[test]
    fn new_stream_events_resources_and_limits_round_trip() {
        let updated = CatalogStreamEvent::SourcesUpdated {
            session_id: "s1".into(),
            sources: vec![],
            roots: vec!["/out".into()],
            added_entry_id: Some("entry-1".into()),
            persist: false,
        };
        let encoded = serde_json::to_string(&updated).unwrap();
        assert!(encoded.contains(r#""kind":"sources_updated""#));
        let decoded: CatalogStreamEvent = serde_json::from_str(&encoded).unwrap();
        assert!(matches!(
            decoded,
            CatalogStreamEvent::SourcesUpdated { persist: false, .. }
        ));

        let approval = CatalogStreamEvent::SourceApprovalRequest {
            session_id: "s1".into(),
            request_id: "tok".into(),
            plugin_id: "path:/demo".into(),
            plugin_label: "Demo".into(),
            canonical_path: "/out".into(),
            recursive: true,
            os_trusted: true,
        };
        let encoded_approval = serde_json::to_string(&approval).unwrap();
        assert!(encoded_approval.contains(r#""kind":"source_approval_request""#));
        let decoded_approval: CatalogStreamEvent = serde_json::from_str(&encoded_approval).unwrap();
        assert!(matches!(
            decoded_approval,
            CatalogStreamEvent::SourceApprovalRequest {
                recursive: true,
                ..
            }
        ));

        let clamped = ViewerModuleLimits {
            max_memory_mib: 999,
            max_fuel_per_frame: 1,
            max_init_fuel: u64::MAX,
            max_ui_nodes: 99_999,
            max_scene_primitives: 99_999,
            max_pixel_buffers: 99,
            max_pixel_width: 8192,
            max_pixel_height: 8192,
            max_pixel_bytes_total: u32::MAX,
            max_tick_hz: 240,
        }
        .clamped();
        assert_eq!(
            clamped.max_memory_mib,
            ViewerModuleLimits::HARD_MAX_MEMORY_MIB
        );
        assert_eq!(clamped.max_fuel_per_frame, 10_000);
        assert_eq!(
            clamped.max_init_fuel,
            ViewerModuleLimits::HARD_MAX_INIT_FUEL
        );
        assert_eq!(clamped.max_ui_nodes, ViewerModuleLimits::HARD_MAX_UI_NODES);
        assert_eq!(clamped.max_tick_hz, ViewerModuleLimits::HARD_MAX_TICK_HZ);
    }

    #[test]
    fn execute_action_for_viewer_module_sends_header_and_rejects_malformed_ids() {
        let request = ActionExecuteRequest {
            action_id: "inspector::inspect".into(),
            session_id: Some("s1".into()),
            point_keys: vec!["file:/a.png".into()],
            current_entries: Vec::new(),
            download_directory: None,
            value: None,
            space_position: None,
        };
        let offline = SpatialApiClient::new("http://127.0.0.1:1");
        for bad in [
            "",
            "unqualified",
            "::lens",
            "inspector::",
            "ins::len\r\nX: 1",
        ] {
            assert!(
                offline
                    .execute_action_for_viewer_module(bad, &request)
                    .is_err(),
                "malformed viewer_module_id {bad:?} must fail closed"
            );
        }

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let raw = String::from_utf8_lossy(&buf[..n]).into_owned();
            let resp_body = r#"{"job_id":"j1","effects":[]}"#;
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = stream.write_all(reply.as_bytes());
            raw
        });

        let client = SpatialApiClient::new(format!("http://{addr}"));
        let resp = client
            .execute_action_for_viewer_module("inspector::lens", &request)
            .expect("action executes cleanly");
        assert_eq!(resp.job_id.as_deref(), Some("j1"));

        let raw_req = server.join().unwrap();
        let head = raw_req.split_once("\r\n\r\n").map(|(h, _)| h).unwrap_or("");
        assert!(head.starts_with("POST /items/action "));
        assert!(
            head.lines().any(|line| {
                line.split_once(':').is_some_and(|(k, v)| {
                    k.eq_ignore_ascii_case("x-spatial-viewer-module")
                        && v.trim() == "inspector::lens"
                })
            }),
            "expected X-Spatial-Viewer-Module header, got:\n{head}"
        );
    }
}
