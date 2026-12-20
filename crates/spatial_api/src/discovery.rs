//! Capability-negotiated discovery and host-owned review.
use crate::{
    encode_path_segment, ControlValues, SourceEntry, SourceSchema, SpatialApiClient, READ_TIMEOUT,
};
use serde::{Deserialize, Serialize};

pub const CAPABILITY_SEMANTIC_DISCOVERY: &str = "semantic_discovery";
pub const MAX_PAGE_BYTES: u64 = 4 << 20;
pub const MAX_PREVIEW_BYTES: u64 = 2 << 20;
pub const MAX_ORIGINAL_BYTES: u64 = 32 << 20;
pub const DISCOVERY_TRANSFER: &str = "discovery-transfer";

fn default_true() -> bool {
    true
}

fn default_commit_grace_ms() -> u64 {
    60_000
}

pub const DEFAULT_COMMIT_GRACE_MS: u64 = 60_000;
pub const THUMBNAIL_BUCKETS: [u32; 4] = [256, 512, 768, 1024];
pub const MAX_THUMBNAIL_SIDE: u32 = THUMBNAIL_BUCKETS[THUMBNAIL_BUCKETS.len() - 1];

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryOffer {
    pub crawlers: Vec<CrawlerOffer>,
    pub semantic_target: bool,
    #[serde(default)]
    pub batch_commit: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrawlerOffer {
    #[serde(default)]
    pub generation: (u64, u64),
    pub plugin_id: String,
    pub label: String,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrawlBudget {
    pub pages: u32,
    pub candidates: u32,
    pub bytes: u64,
    pub millis: u64,
}
impl Default for CrawlBudget {
    fn default() -> Self {
        Self {
            pages: 30,
            candidates: 500,
            bytes: 512 << 20,
            millis: 120_000,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrawlUsage {
    pub pages: u32,
    pub candidates: u32,
    pub bytes: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlerValidateParams {
    pub config: ControlValues,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlerValidateResult {
    pub valid: bool,
    pub normalized: ControlValues,
    pub summary: String,
    #[serde(default)]
    pub display_identity: String,
    pub uses_query: bool,
    pub error: Option<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlerEnumerateParams {
    pub pool: SourceEntry,
    pub query: String,
    pub cursor: Option<String>,
    pub limit: u32,
    pub budget: CrawlBudget,
    pub preview_only: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlerEnumerateResult {
    pub resolved_urls: Vec<String>,
    pub candidates: Vec<CrawlCandidate>,
    pub next_cursor: Option<String>,
    /// True when `next_cursor` continues returning already-parsed candidates
    /// from the same page at zero page and byte cost.
    #[serde(default)]
    pub next_is_continuation: bool,
    /// Total pages known in advance (e.g. from `*` template bounds), or `None`
    /// when following site-discovered "next page" links.
    #[serde(default)]
    pub pages_total: Option<u32>,
    pub usage: CrawlUsage,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlCandidate {
    pub url: String,
    #[serde(default)]
    pub preview_url: Option<String>,
    #[serde(default)]
    pub provider_data: serde_json::Value,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FetchVariant {
    Preview,
    Original,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporaryArtifact {
    pub relative_path: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlerFetchParams {
    /// Existing host-owned leaf under DISCOVERY_TRANSFER, valid for this call only.
    pub transfer_id: String,
    pub pool: SourceEntry,
    pub candidate: CrawlCandidate,
    pub variant: FetchVariant,
    pub budget: CrawlBudget,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CrawlerFetchResult {
    Fetched {
        artifact: TemporaryArtifact,
        usage: CrawlUsage,
    },
    Skipped {
        reason: String,
        usage: CrawlUsage,
    },
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetRunRef {
    pub target_id: String,
    pub revision: u64,
}
pub type TargetRef = TargetRunRef;
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetOpen {
    pub session_id: String,
    pub point_key: String,
    #[serde(default)]
    pub space: Option<String>,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetOpenParams {
    pub request: TargetOpen,
    pub target_id: String,
    pub session: u64,
    pub frame_id: String,
    pub projection_seq: u64,
    pub item_id: u64,
    pub replay: Option<TargetRecipe>,
    /// Older accepted recipes still owned by running jobs during replay.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leased: Vec<TargetRecipe>,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetAxes {
    pub sampler: String,
    pub x_neg: String,
    pub x_pos: String,
    pub y_neg: String,
    pub y_pos: String,
    pub z_neg: String,
    pub z_pos: String,
    pub titles: [String; 3],
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetUpdateAxes {
    pub session_id: String,
    pub target_id: String,
    pub frame_revision: u64,
    pub axes: TargetAxes,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetDirectionSpec {
    pub id: u64,
    pub frame_revision: u64,
    pub direction_xyz: [f64; 3],
    pub weight: f64,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetSet {
    pub session_id: String,
    pub target_id: String,
    pub revision: u64,
    /// Supplied by the host when forwarding an edit to the worker.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leased_revisions: Vec<u64>,
    pub directions: Vec<TargetDirectionSpec>,
    pub force: f64,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetRecipe {
    pub frames: Vec<TargetAxes>,
    pub directions: Vec<TargetDirectionSpec>,
    pub force: f64,
    pub revision: u64,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SamplerState {
    Ready,
    NeedsFit,
    Fitting { fit_id: String, elapsed_ms: u64 },
    Unavailable { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamplerOption {
    pub value: String,
    pub label: String,
    #[serde(flatten)]
    pub state: SamplerState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitProgress {
    pub fit_id: String,
    pub sampler: String,
    pub expected_frame_revision: u64,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetFit {
    pub session_id: String,
    pub target_id: String,
    pub fit_id: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "xyz", rename_all = "snake_case")]
pub enum DisplayCoord {
    Available([f64; 3]),
    #[default]
    Unavailable,
    Degenerate,
    Zero,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetDisplay {
    pub frame_revision: u64,
    pub target_revision: u64,
    #[serde(default)]
    pub resultant: DisplayCoord,
    #[serde(default)]
    pub directions: Vec<(u64, DisplayCoord)>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetNeighbor {
    pub key: String,
    pub position: [f64; 3],
    /// ND geodesic angle in radians from the seed in the scoring space.
    #[serde(default)]
    pub distance: f64,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetSessionInfo {
    pub target_id: String,
    pub frame_revision: u64,
    pub target_revision: u64,
    pub axes: TargetAxes,
    pub mean_neighbor_angle: f64,
    pub space_label: String,
    pub switch_to_image_space: Option<String>,
    pub neighbors: Vec<TargetNeighbor>,
    pub recipe: TargetRecipe,
    #[serde(default)]
    pub samplers: Vec<SamplerOption>,
    #[serde(default)]
    pub fit: Option<FitProgress>,
    #[serde(default)]
    pub display: Option<TargetDisplay>,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DirectionStatus {
    pub id: u64,
    pub warning: Option<String>,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetStateSummary {
    pub target_revision: u64,
    pub effective_angle_rad: f64,
    pub effective_force: f64,
    pub match_floor: Option<f64>,
    pub statuses: Vec<DirectionStatus>,
    pub recipe: TargetRecipe,
    #[serde(default)]
    pub display: Option<TargetDisplay>,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetClose {
    pub session_id: String,
    pub target_id: String,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScoreCandidateInput {
    pub digest: String,
    pub staged_path: String,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetScore {
    pub target_id: String,
    pub target_revision: u64,
    pub candidates: Vec<ScoreCandidateInput>,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CandidateScore {
    pub target: TargetRunRef,
    pub digest: String,
    pub match_score: f64,
    pub seed_match: f64,
    pub delta: f64,
    pub movement: f64,
    pub target_drift: f64,
    pub match_floor: Option<f64>,
    pub near_duplicate_cosine: Option<f64>,
    pub duplicate_key: Option<String>,
}

impl TargetAxes {
    pub fn poles(&self) -> [&str; 6] {
        [
            &self.x_neg,
            &self.x_pos,
            &self.y_neg,
            &self.y_pos,
            &self.z_neg,
            &self.z_pos,
        ]
    }
    pub fn pole_mut(&mut self, index: usize) -> &mut String {
        match index {
            0 => &mut self.x_neg,
            1 => &mut self.x_pos,
            2 => &mut self.y_neg,
            3 => &mut self.y_pos,
            4 => &mut self.z_neg,
            _ => &mut self.z_pos,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrawlPool {
    #[serde(flatten)]
    pub entry: SourceEntry,
    pub enabled: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoolRow {
    #[serde(flatten)]
    pub pool: CrawlPool,
    pub from_catalog: bool,
    pub label: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub display_identity: String,
    #[serde(default)]
    pub uses_query: bool,
    #[serde(default = "default_true")]
    pub provider_available: bool,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldDiscard {
    pub undo_token: String,
    pub saved: u32,
    pub destination_id: String,
    pub discarded: u32,
    pub remaining_ms: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryState {
    pub revision: u64,
    pub pools: Vec<PoolRow>,
    pub destinations: Vec<String>,
    pub jobs: Vec<DiscoveryJob>,
    #[serde(default)]
    pub held: Option<HeldDiscard>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavePools {
    /// Explicit removal also applies to a currently unavailable provider.
    #[serde(default)]
    pub remove_id: Option<String>,
    pub session_id: String,
    pub revision: u64,
    pub pools: Vec<CrawlPool>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidatePool {
    pub session_id: String,
    pub plugin_id: String,
    pub config: ControlValues,
}
/// Default image crawl floor when a pool has no stored minimum short side.
pub const DEFAULT_MIN_SHORT_SIDE: u32 = 1024;
/// Default video crawl floor when a pool has no stored minimum video short side.
pub const DEFAULT_MIN_VIDEO_SHORT_SIDE: u32 = 480;
/// Step used by the shared and Review minimum-short-side controls.
pub const MIN_SHORT_SIDE_STEP: u32 = 128;
/// Upper bound matching the crawler schema.
pub const MIN_SHORT_SIDE_MAX: u32 = 16_384;

/// The one shared short-side pair for every saved pool and Review: images and
/// videos have their own floors, both written into every saved pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortSideFloors {
    pub image: u32,
    pub video: u32,
}

impl Default for ShortSideFloors {
    fn default() -> Self {
        Self {
            image: DEFAULT_MIN_SHORT_SIDE,
            video: DEFAULT_MIN_VIDEO_SHORT_SIDE,
        }
    }
}

impl ShortSideFloors {
    /// The floor that applies to media of this type.
    pub fn floor_for(&self, video: bool) -> u32 {
        if video {
            self.video
        } else {
            self.image
        }
    }

    /// One stepper press on the image or video floor.
    pub fn with_step(&self, video: bool, delta: i32) -> Self {
        let mut next = *self;
        let stepped = |current: u32| {
            if delta < 0 {
                current.saturating_sub(MIN_SHORT_SIDE_STEP)
            } else {
                current
                    .saturating_add(MIN_SHORT_SIDE_STEP)
                    .min(MIN_SHORT_SIDE_MAX)
            }
        };
        if video {
            next.video = stepped(self.video);
        } else {
            next.image = stepped(self.image);
        }
        next
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryRun {
    /// Override the pool defaults for this run, including read-only catalog sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_sides: Option<ShortSideFloors>,
    pub session_id: String,
    pub pool_ids: Vec<String>,
    pub query: String,
    #[serde(default)]
    pub target: Option<TargetRunRef>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoolPreview {
    pub pool_id: String,
    pub resolved_urls: Vec<String>,
    pub disabled_reason: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryPreview {
    pub preview_id: String,
    pub pools: Vec<PoolPreview>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartDiscovery {
    pub session_id: String,
    pub preview_id: String,
    pub request_id: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "message", rename_all = "snake_case")]
pub enum PoolEnd {
    Done,
    Cancelled,
    Budget,
    QueueFull,
    Error(String),
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolProgress {
    pub entry_id: String,
    pub page: u32,
    #[serde(default)]
    pub pages_total: Option<u32>,
    pub enumerated: u32,
    pub fetched: u32,
    pub staged: u32,
    pub skipped: u32,
    #[serde(default)]
    pub terminal: Option<PoolEnd>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryJob {
    pub task_id: String,
    pub usage: CrawlUsage,
    #[serde(default)]
    pub budget: CrawlBudget,
    #[serde(default)]
    pub elapsed_ms: u64,
    pub staged: u32,
    pub skipped: u32,
    pub message: String,
    pub finished: bool,
    #[serde(default)]
    pub cancelled: bool,
    pub error: Option<String>,
    #[serde(default)]
    pub pools: Vec<PoolProgress>,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewOrder {
    #[default]
    BestMatch,
    Newest,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewItem {
    pub digest: String,
    pub source_url: String,
    pub plugin_id: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub bytes: u64,
    #[serde(default)]
    pub staged_seq: u64,
    #[serde(default)]
    pub score: Option<CandidateScore>,
    #[serde(default)]
    pub dhash: Option<u64>,
    #[serde(default)]
    pub perceptual_duplicate: bool,
    /// `image` or `video`. Missing values are images from older review files.
    #[serde(default = "default_media_type")]
    pub media_type: String,
}

fn default_media_type() -> String {
    "image".into()
}

/// True when a review item is a video rather than a still image.
pub fn review_item_is_video(item: &ReviewItem) -> bool {
    item.media_type == "video"
        || matches!(
            item.format.as_str(),
            "mp4" | "webm" | "mkv" | "mov" | "m4v" | "avi"
        )
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewPage {
    pub items: Vec<ReviewItem>,
    pub next_cursor: Option<String>,
    #[serde(default)]
    pub total: u32,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitSelection {
    pub session_id: String,
    pub request_id: String,
    pub destination_id: String,
    #[serde(default)]
    pub approve: Vec<String>,
    #[serde(default)]
    pub reject: Vec<String>,
    #[serde(default = "default_commit_grace_ms")]
    pub grace_ms: u64,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitFailure {
    pub digest: String,
    pub error: String,
    #[serde(default)]
    pub retryable: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CommitSkipReason {
    AlreadySaved {
        #[serde(default)]
        path: Option<String>,
    },
    Missing,
    Conflict {
        reason: String,
    },
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitSkipped {
    pub digest: String,
    #[serde(flatten)]
    pub reason: CommitSkipReason,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitResult {
    #[serde(default)]
    pub saved: Vec<ReviewDecision>,
    #[serde(default)]
    pub failed: Vec<CommitFailure>,
    #[serde(default)]
    pub skipped: Vec<CommitSkipped>,
    #[serde(default)]
    pub discarded: Vec<String>,
    #[serde(default)]
    pub undo_token: Option<String>,
    #[serde(default)]
    pub remaining_ms: Option<u64>,
    #[serde(default)]
    pub server_deadline_ms: Option<u64>,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoDiscardRequest {
    pub session_id: String,
    pub undo_token: String,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoResult {
    #[serde(default)]
    pub restored: Vec<String>,
    #[serde(default)]
    pub expired: bool,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OriginalBytes {
    pub bytes: Vec<u8>,
    pub content_type: Option<String>,
    pub extension: String,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OriginalReadError {
    Unavailable(String),
    TooLarge(String),
    Other(String),
}
impl std::fmt::Display for OriginalReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(msg) | Self::TooLarge(msg) | Self::Other(msg) => f.write_str(msg),
        }
    }
}
impl std::error::Error for OriginalReadError {}

/// Recognize containers supported by Discover. The host still verifies a
/// playable video stream and decodes a poster before staging an original.
pub fn discovery_video_format(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        let header = &bytes[..bytes.len().min(4096)];
        return if header.windows(7).any(|s| s == b"\x42\x82\x84webm") {
            Some("webm")
        } else if header.windows(11).any(|s| s == b"\x42\x82\x88matroska") {
            Some("mkv")
        } else {
            None
        };
    }
    if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"AVI ") {
        return Some("avi");
    }
    if bytes.get(4..8) != Some(b"ftyp") {
        return None;
    }
    match bytes.get(8..12)? {
        b"qt  " => Some("mov"),
        b"M4V " => Some("m4v"),
        b"isom" | b"mp41" | b"mp42" | b"avc1" | b"dash" | b"MSNV" => Some("mp4"),
        brand if brand.starts_with(b"iso") && brand[3].is_ascii_digit() => Some("mp4"),
        _ => None,
    }
}

#[test]
fn discovery_distinguishes_stills_and_video_containers() {
    assert_eq!(discovery_video_format(b"0000ftypavif"), None);
    assert_eq!(discovery_video_format(b"0000ftypheic"), None);
    assert_eq!(discovery_video_format(b"0000ftypisom"), Some("mp4"));
    assert_eq!(
        discovery_video_format(b"\x1a\x45\xdf\xa3\x42\x82\x88matroska"),
        Some("mkv")
    );
    assert_eq!(
        discovery_video_format(b"\x1a\x45\xdf\xa3\x42\x82\x84webm"),
        Some("webm")
    );
}

pub fn sniff_image_extension(bytes: &[u8], content_type: Option<&str>) -> &'static str {
    if let Some(format) = discovery_video_format(bytes) {
        return format;
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "png";
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return "jpg";
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "webp";
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return "gif";
    }
    if bytes.starts_with(b"BM") {
        return "bmp";
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        let brand = &bytes[8..12];
        if brand == b"avif" || brand == b"avis" {
            return "avif";
        }
    }
    match content_type
        .map(|ct| {
            ct.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
        })
        .as_deref()
    {
        Some("image/png") => "png",
        Some("image/jpeg") | Some("image/jpg") => "jpg",
        Some("image/webp") => "webp",
        Some("image/gif") => "gif",
        Some("image/bmp") => "bmp",
        Some("image/avif") => "avif",
        _ => "bin",
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApproveRequest {
    pub session_id: String,
    pub digest: String,
    pub destination_id: String,
    pub request_id: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RejectRequest {
    pub session_id: String,
    pub digest: String,
    pub request_id: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewDecision {
    pub digest: String,
    pub path: Option<String>,
}

impl SpatialApiClient {
    pub fn target_open(&self, body: &TargetOpen) -> Result<TargetSessionInfo, String> {
        self.post_for_answer("/discovery/target/open", body, READ_TIMEOUT)
    }
    pub fn target_update_axes(&self, body: &TargetUpdateAxes) -> Result<TargetSessionInfo, String> {
        self.post_for_answer("/discovery/target/update_axes", body, READ_TIMEOUT)
    }
    pub fn target_fit(&self, body: &TargetFit) -> Result<TargetSessionInfo, String> {
        self.post_for_answer("/discovery/target/fit", body, READ_TIMEOUT)
    }
    pub fn target_set(&self, body: &TargetSet) -> Result<TargetStateSummary, String> {
        self.post_for_answer("/discovery/target/set", body, READ_TIMEOUT)
    }
    pub fn target_close(&self, body: &TargetClose) -> Result<(), String> {
        self.post_for_answer("/discovery/target/close", body, READ_TIMEOUT)
    }

    pub fn discovery_state(&self, id: &str) -> Result<DiscoveryState, String> {
        self.get_authed_answer(
            &format!("/discovery/state?session_id={}", encode_path_segment(id)),
            READ_TIMEOUT,
        )
    }
    pub fn discovery_schemas(&self, id: &str) -> Result<Vec<SourceSchema>, String> {
        self.get_authed_answer(
            &format!("/discovery/schemas?session_id={}", encode_path_segment(id)),
            READ_TIMEOUT,
        )
    }
    pub fn discovery_review(
        &self,
        id: &str,
        cursor: Option<&str>,
        limit: u32,
    ) -> Result<ReviewPage, String> {
        self.discovery_review_for(id, cursor, limit, None)
    }
    pub fn discovery_review_for(
        &self,
        id: &str,
        cursor: Option<&str>,
        limit: u32,
        target: Option<&TargetRunRef>,
    ) -> Result<ReviewPage, String> {
        self.discovery_review_ordered(id, cursor, limit, target, ReviewOrder::BestMatch)
    }
    pub fn discovery_review_ordered(
        &self,
        id: &str,
        cursor: Option<&str>,
        limit: u32,
        target: Option<&TargetRunRef>,
        order: ReviewOrder,
    ) -> Result<ReviewPage, String> {
        let scope = target
            .map(|t| {
                format!(
                    "&target_id={}&target_revision={}",
                    encode_path_segment(&t.target_id),
                    t.revision
                )
            })
            .unwrap_or_default();
        let order_param = match order {
            ReviewOrder::BestMatch => "best_match",
            ReviewOrder::Newest => "newest",
        };
        self.get_authed_answer(
            &format!(
                "/discovery/review?session_id={}&cursor={}&limit={limit}&order={order_param}{scope}",
                encode_path_segment(id),
                encode_path_segment(cursor.unwrap_or_default())
            ),
            READ_TIMEOUT,
        )
    }
    pub fn discovery_thumbnail(&self, id: &str, digest: &str) -> Result<Vec<u8>, String> {
        self.discovery_thumbnail_sized(id, digest, None)
    }
    pub fn discovery_thumbnail_sized(
        &self,
        id: &str,
        digest: &str,
        max_side: Option<u32>,
    ) -> Result<Vec<u8>, String> {
        use std::io::Read;
        let size_param = max_side
            .map(|s| format!("&max_side={s}"))
            .unwrap_or_default();
        let response = self
            .apply_auth(
                self.client
                    .get(format!(
                        "{}/discovery/preview/{}?session_id={}{size_param}",
                        self.base_url,
                        encode_path_segment(digest),
                        encode_path_segment(id)
                    ))
                    .timeout(READ_TIMEOUT),
            )
            .send()
            .and_then(|r| r.error_for_status())
            .map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        response
            .take(MAX_PREVIEW_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_PREVIEW_BYTES {
            return Err("Thumbnail exceeds preview limit".into());
        }
        Ok(bytes)
    }
    pub fn discovery_original(
        &self,
        id: &str,
        digest: &str,
    ) -> Result<OriginalBytes, OriginalReadError> {
        use std::io::Read;
        let response = self
            .apply_auth(
                self.client
                    .get(format!(
                        "{}/discovery/original/{}?session_id={}",
                        self.base_url,
                        encode_path_segment(digest),
                        encode_path_segment(id)
                    ))
                    .timeout(READ_TIMEOUT),
            )
            .send()
            .map_err(|e| OriginalReadError::Other(e.to_string()))?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().unwrap_or_default();
            let message = crate::server_message(&text).unwrap_or_else(|| format!("{status}"));
            return Err(match status.as_u16() {
                404 | 410 => OriginalReadError::Unavailable(message),
                413 => OriginalReadError::TooLarge(message),
                _ => OriginalReadError::Other(message),
            });
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(ToOwned::to_owned);
        let mut bytes = Vec::new();
        response
            .take(MAX_ORIGINAL_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| OriginalReadError::Other(e.to_string()))?;
        if bytes.len() as u64 > MAX_ORIGINAL_BYTES {
            return Err(OriginalReadError::TooLarge(
                "Original image exceeds 32 MiB limit".into(),
            ));
        }
        let extension = sniff_image_extension(&bytes, content_type.as_deref()).to_owned();
        Ok(OriginalBytes {
            bytes,
            content_type,
            extension,
        })
    }
    pub fn discovery_commit(&self, body: &CommitSelection) -> Result<CommitResult, String> {
        self.post_for_answer("/discovery/commit", body, READ_TIMEOUT)
    }
    pub fn discovery_commit_undo(&self, body: &UndoDiscardRequest) -> Result<UndoResult, String> {
        self.post_for_answer("/discovery/commit/undo", body, READ_TIMEOUT)
    }
    pub fn discovery_validate(&self, body: &ValidatePool) -> Result<CrawlerValidateResult, String> {
        self.post_for_answer("/discovery/validate", body, READ_TIMEOUT)
    }
    pub fn discovery_pools(&self, body: &SavePools) -> Result<DiscoveryState, String> {
        self.post_for_answer("/discovery/pools", body, READ_TIMEOUT)
    }
    pub fn discovery_preview(&self, body: &DiscoveryRun) -> Result<DiscoveryPreview, String> {
        self.post_for_answer("/discovery/preview", body, READ_TIMEOUT)
    }
    pub fn discovery_jobs(&self, body: &StartDiscovery) -> Result<DiscoveryJob, String> {
        self.post_for_answer("/discovery/jobs", body, READ_TIMEOUT)
    }
    pub fn discovery_approve(&self, body: &ApproveRequest) -> Result<ReviewDecision, String> {
        self.post_for_answer("/discovery/approve", body, READ_TIMEOUT)
    }
    pub fn discovery_reject(&self, body: &RejectRequest) -> Result<ReviewDecision, String> {
        self.post_for_answer("/discovery/reject", body, READ_TIMEOUT)
    }
}
