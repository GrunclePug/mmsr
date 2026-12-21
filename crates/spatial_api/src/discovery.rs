//! Capability-negotiated discovery and host-owned review.
use crate::{
    encode_path_segment, ControlValue, ControlValues, SourceEntry, SourceSchema, SpatialApiClient,
    READ_TIMEOUT,
};
use serde::{Deserialize, Serialize};

pub const CAPABILITY_SEMANTIC_DISCOVERY: &str = "semantic_discovery";
pub const MAX_PAGE_BYTES: u64 = 4 << 20;
pub const MAX_PREVIEW_BYTES: u64 = 16 << 20;
pub const MAX_ORIGINAL_BYTES: u64 = 32 << 20;
pub const DISCOVERY_TRANSFER: &str = "discovery-transfer";

fn default_true() -> bool {
    true
}

fn default_commit_grace_ms() -> u64 {
    60_000
}

pub const DEFAULT_COMMIT_GRACE_MS: u64 = 60_000;
pub const THUMBNAIL_BUCKETS: [u32; 4] = [512, 1024, 1536, 2048];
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
    #[serde(default)]
    pub filters: DiscoveryFilters,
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
    /// Authoritative shared Discover quality filters. When omitted by legacy callers,
    /// the host preserves its stored filters (or migrates once from legacy pool configs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filters: Option<DiscoveryFilters>,
    pub session_id: String,
    pub revision: u64,
    /// Updated saved pool list. When omitted (`None`), pool membership is left
    /// untouched so shared-filter updates never overwrite concurrent pool edits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pools: Option<Vec<CrawlPool>>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidatePool {
    pub session_id: String,
    pub plugin_id: String,
    pub config: ControlValues,
}
/// Default image crawl floor when no stored minimum short side exists.
pub const DEFAULT_MIN_SHORT_SIDE: u32 = 1024;
/// Default video crawl floor when no stored minimum video short side exists.
pub const DEFAULT_MIN_VIDEO_SHORT_SIDE: u32 = 480;
/// Default minimum image megapixels when no stored value exists.
pub const DEFAULT_MIN_MEGAPIXELS: f64 = 1.5;
/// Upper bound matching the crawler schema (covers video up to 16K and legacy configs).
pub const MIN_SHORT_SIDE_MAX: u32 = 16_384;
/// Upper bound for minimum image megapixels (matches host 50 MP image decode limit).
pub const MIN_MEGAPIXELS_MAX: f64 = 50.0;

/// Draggable slider stops for minimum image short side (px), starting with 0 (Off).
/// Capped at 6144 px so every stop is reachable under the host's 50 MP image staging limit.
pub const IMAGE_SHORT_SIDE_STOPS: &[u32] = &[
    0, 128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 4096, 5120,
    6144,
];

/// Draggable slider stops for minimum video resolution (common p / K increments up to 16K).
pub const VIDEO_RESOLUTION_STOPS: &[u32] =
    &[0, 144, 240, 360, 480, 720, 1080, 1440, 2160, 4320, 8640];

/// Draggable slider stops for minimum image megapixels, starting with 0 (Off).
pub const MIN_MEGAPIXELS_STOPS: &[f64] = &[
    0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0,
    20.0, 25.0, 32.0, 40.0, 50.0,
];

/// Maps a `0.0..=1.0` slider fraction onto the nearest stop index in a table of length `len`.
fn stop_index_from_fraction(len: usize, fraction: f32) -> usize {
    if len <= 1 || !fraction.is_finite() {
        return 0;
    }
    let last = (len - 1) as f32;
    (fraction.clamp(0.0, 1.0) * last).round() as usize
}

/// Piecewise-linear `0.0..=1.0` slider position for `value` within monotonically ascending `stops`.
fn fraction_in_slice<T: Copy>(stops: &[T], value: f64, as_f64: impl Fn(T) -> f64) -> f32 {
    if stops.len() <= 1 || !value.is_finite() || value <= as_f64(stops[0]) {
        return 0.0;
    }
    let last = stops.len() - 1;
    if value >= as_f64(stops[last]) {
        return 1.0;
    }
    for (idx, pair) in stops.windows(2).enumerate() {
        let (lo, hi) = (as_f64(pair[0]), as_f64(pair[1]));
        if value <= hi {
            let t = if hi > lo {
                (value - lo) / (hi - lo)
            } else {
                0.0
            };
            return ((idx as f64 + t) / last as f64) as f32;
        }
    }
    1.0
}

/// Selects a `u32` stop from `stops` for a `0.0..=1.0` slider fraction.
pub fn stop_u32_from_fraction(stops: &[u32], fraction: f32) -> u32 {
    stops
        .get(stop_index_from_fraction(stops.len(), fraction))
        .copied()
        .unwrap_or(0)
}

/// Maps a `u32` value onto its `0.0..=1.0` position along `stops`.
pub fn fraction_for_u32_stops(stops: &[u32], value: u32) -> f32 {
    fraction_in_slice(stops, f64::from(value), f64::from)
}

/// Selects an `f64` stop from `stops` for a `0.0..=1.0` slider fraction.
pub fn stop_f64_from_fraction(stops: &[f64], fraction: f32) -> f64 {
    stops
        .get(stop_index_from_fraction(stops.len(), fraction))
        .copied()
        .unwrap_or(0.0)
}

/// Maps an `f64` value onto its `0.0..=1.0` position along `stops`.
pub fn fraction_for_f64_stops(stops: &[f64], value: f64) -> f32 {
    fraction_in_slice(stops, value, |stop| stop)
}

/// Inline readout for minimum image short side (`Off` or `1024 px`).
pub fn format_image_short_side(px: u32) -> String {
    if px == 0 {
        "Off".into()
    } else {
        format!("{px} px")
    }
}

/// Inline readout for minimum video resolution (`Off`, `144p`..`1440p`, `4K`, `8K`, `16K`).
pub fn format_video_resolution(short_side: u32) -> String {
    match short_side {
        0 => "Off".into(),
        2160 => "4K".into(),
        4320 => "8K".into(),
        8640 => "16K".into(),
        n => format!("{n}p"),
    }
}

/// Inline readout for minimum image megapixels (`Off`, `0.25 MP`, `1.5 MP`, `2 MP`).
pub fn format_megapixels(mp: f64) -> String {
    if !mp.is_finite() || mp <= 0.0 {
        return "Off".into();
    }
    if mp < 0.01 {
        return "<0.01 MP".into();
    }
    let rounded = (mp * 100.0).round() / 100.0;
    let mut text = format!("{rounded:.2}");
    while text.contains('.') && text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.pop();
    }
    format!("{text} MP")
}

fn default_min_short_side() -> u32 {
    DEFAULT_MIN_SHORT_SIDE
}

fn default_min_video_short_side() -> u32 {
    DEFAULT_MIN_VIDEO_SHORT_SIDE
}

fn default_min_megapixels() -> f64 {
    DEFAULT_MIN_MEGAPIXELS
}

/// Authoritative shared minimum-quality filters for Discover searches,
/// crawler runs, host staging, and Review visibility.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryFilters {
    #[serde(default = "default_min_short_side")]
    pub image_short_side: u32,
    #[serde(default = "default_min_video_short_side")]
    pub video_short_side: u32,
    #[serde(default = "default_min_megapixels")]
    pub min_megapixels: f64,
}

impl Default for DiscoveryFilters {
    fn default() -> Self {
        Self {
            image_short_side: DEFAULT_MIN_SHORT_SIDE,
            video_short_side: DEFAULT_MIN_VIDEO_SHORT_SIDE,
            min_megapixels: DEFAULT_MIN_MEGAPIXELS,
        }
    }
}

impl DiscoveryFilters {
    pub fn short_sides(self) -> ShortSideFloors {
        ShortSideFloors {
            image: self.image_short_side,
            video: self.video_short_side,
        }
    }

    pub fn from_parts(short_sides: ShortSideFloors, min_megapixels: f64) -> Self {
        Self {
            image_short_side: short_sides.image,
            video_short_side: short_sides.video,
            min_megapixels,
        }
        .sanitized()
    }

    /// Clamps finite fields to supported ranges and turns negative/non-finite
    /// megapixels into `0.0` (Off) without rounding away sub-0.01 MP precision.
    pub fn sanitized(self) -> Self {
        Self {
            image_short_side: self.image_short_side.min(MIN_SHORT_SIDE_MAX),
            video_short_side: self.video_short_side.min(MIN_SHORT_SIDE_MAX),
            min_megapixels: if self.min_megapixels.is_finite() && self.min_megapixels > 0.0 {
                self.min_megapixels.min(MIN_MEGAPIXELS_MAX)
            } else {
                0.0
            },
        }
    }

    /// Validates explicit filter values coming from an API caller.
    pub fn validate(self) -> Result<Self, &'static str> {
        if self.image_short_side > MIN_SHORT_SIDE_MAX || self.video_short_side > MIN_SHORT_SIDE_MAX
        {
            return Err("Invalid minimum short side");
        }
        if !self.min_megapixels.is_finite()
            || !(0.0..=MIN_MEGAPIXELS_MAX).contains(&self.min_megapixels)
        {
            return Err("Invalid minimum image megapixels");
        }
        Ok(self)
    }

    /// Validates and normalizes the filter keys inside a crawler config map
    /// (`min_short_side`, `min_video_short_side`, `min_megapixels`) using the
    /// single canonical defaults and bounds.
    pub fn validate_and_normalize_config(config: &mut ControlValues) -> Result<Self, &'static str> {
        let mut read = |key: &str, default: f64, max: f64| -> Result<f64, &'static str> {
            let value = match config.get(key) {
                None => default,
                Some(raw) => raw
                    .as_number()
                    .filter(|n| n.is_finite() && *n >= 0.0 && *n <= max)
                    .ok_or("Invalid numeric field")?,
            };
            config.insert(key.into(), ControlValue::Number(value));
            Ok(value)
        };
        let image_short_side = read(
            "min_short_side",
            f64::from(DEFAULT_MIN_SHORT_SIDE),
            f64::from(MIN_SHORT_SIDE_MAX),
        )?
        .round() as u32;
        let video_short_side = read(
            "min_video_short_side",
            f64::from(DEFAULT_MIN_VIDEO_SHORT_SIDE),
            f64::from(MIN_SHORT_SIDE_MAX),
        )?
        .round() as u32;
        let min_megapixels = read("min_megapixels", DEFAULT_MIN_MEGAPIXELS, MIN_MEGAPIXELS_MAX)?;
        Self {
            image_short_side,
            video_short_side,
            min_megapixels,
        }
        .validate()
    }

    /// Decodes filter fields from a pool's config map using the single canonical
    /// defaults and bounds, preserving exact floating-point megapixel precision.
    pub fn from_config(config: &ControlValues) -> Self {
        let read_side = |key: &str, default: u32| -> u32 {
            config
                .get(key)
                .and_then(ControlValue::as_number)
                .filter(|value| value.is_finite() && *value >= 0.0)
                .map(|value| value.round() as u32)
                .unwrap_or(default)
                .min(MIN_SHORT_SIDE_MAX)
        };
        let min_megapixels = config
            .get("min_megapixels")
            .and_then(ControlValue::as_number)
            .filter(|value| value.is_finite() && *value >= 0.0)
            .map(|value| value.min(MIN_MEGAPIXELS_MAX))
            .unwrap_or(DEFAULT_MIN_MEGAPIXELS);
        Self {
            image_short_side: read_side("min_short_side", DEFAULT_MIN_SHORT_SIDE),
            video_short_side: read_side("min_video_short_side", DEFAULT_MIN_VIDEO_SHORT_SIDE),
            min_megapixels,
        }
    }

    /// One-time migration from legacy `pools.json` files that stored per-pool filter
    /// values without a top-level `filters` record.
    pub fn from_legacy_pools(pools: &[CrawlPool]) -> Self {
        pools
            .iter()
            .find(|pool| pool.enabled)
            .or_else(|| pools.first())
            .map(|pool| Self::from_config(&pool.entry.config))
            .unwrap_or_default()
    }

    /// Projects these shared filters into a crawler config map for provider validation
    /// and early rejection during enumeration.
    pub fn apply_to_config(self, config: &mut ControlValues) {
        let clean = self.sanitized();
        config.insert(
            "min_short_side".into(),
            ControlValue::Number(f64::from(clean.image_short_side)),
        );
        config.insert(
            "min_video_short_side".into(),
            ControlValue::Number(f64::from(clean.video_short_side)),
        );
        config.insert(
            "min_megapixels".into(),
            ControlValue::Number(clean.min_megapixels),
        );
    }

    /// Returns `true` when an image or video with `width × height` falls below
    /// these filters. Used identically by crawler early rejection, host staging,
    /// and Review grid/empty-state filtering.
    pub fn below_minimum(self, is_video: bool, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 {
            return false;
        }
        let short_side_floor = if is_video {
            self.video_short_side
        } else {
            self.image_short_side
        };
        if short_side_floor > 0 && width.min(height) < short_side_floor {
            return true;
        }
        if !is_video && self.min_megapixels.is_finite() && self.min_megapixels > 0.0 {
            let pixels = f64::from(width) * f64::from(height);
            if pixels < self.min_megapixels * 1e6 {
                return true;
            }
        }
        false
    }
}

/// The one shared short-side pair for images and videos.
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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryRun {
    /// Override the pool defaults for this run, including read-only catalog sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_sides: Option<ShortSideFloors>,
    /// Override the minimum image megapixels for this run, including read-only catalog sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_megapixels: Option<f64>,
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

#[test]
fn discovery_filter_formatters_render_inline_units() {
    assert_eq!(format_image_short_side(0), "Off");
    assert_eq!(format_image_short_side(1024), "1024 px");
    assert_eq!(format_image_short_side(4096), "4096 px");

    assert_eq!(format_video_resolution(0), "Off");
    assert_eq!(format_video_resolution(144), "144p");
    assert_eq!(format_video_resolution(240), "240p");
    assert_eq!(format_video_resolution(360), "360p");
    assert_eq!(format_video_resolution(480), "480p");
    assert_eq!(format_video_resolution(720), "720p");
    assert_eq!(format_video_resolution(1080), "1080p");
    assert_eq!(format_video_resolution(1440), "1440p");
    assert_eq!(format_video_resolution(2160), "4K");
    assert_eq!(format_video_resolution(4320), "8K");
    assert_eq!(format_video_resolution(8640), "16K");

    assert_eq!(format_megapixels(0.0), "Off");
    assert_eq!(format_megapixels(-1.0), "Off");
    assert_eq!(format_megapixels(f64::NAN), "Off");
    assert_eq!(format_megapixels(0.004), "<0.01 MP");
    assert_eq!(format_megapixels(0.25), "0.25 MP");
    assert_eq!(format_megapixels(1.5), "1.5 MP");
    assert_eq!(format_megapixels(2.0), "2 MP");
    assert_eq!(format_megapixels(50.0), "50 MP");
}

#[test]
fn discovery_filters_preserve_precision_and_evaluate_shared_predicate() {
    let mut cfg = ControlValues::new();
    cfg.insert("min_short_side".into(), ControlValue::Number(0.0));
    cfg.insert("min_video_short_side".into(), ControlValue::Number(2160.0));
    cfg.insert("min_megapixels".into(), ControlValue::Number(1.004));
    let filters = DiscoveryFilters::from_config(&cfg);
    assert_eq!(filters.image_short_side, 0);
    assert_eq!(filters.video_short_side, 2160);
    assert!((filters.min_megapixels - 1.004).abs() < 1e-12);
    // Exact 1.004 MP predicate matches across viewer, host, and plugin.
    assert!(filters.below_minimum(false, 1000, 1002));
    assert!(!filters.below_minimum(false, 1000, 1005));
    // Video uses video_short_side only (not image megapixels).
    assert!(filters.below_minimum(true, 1920, 1080));
    assert!(!filters.below_minimum(true, 3840, 2160));
    // Every image short-side stop fits within the 50 MP image staging ceiling.
    let max_image_stop = u64::from(*IMAGE_SHORT_SIDE_STOPS.last().unwrap());
    assert!(max_image_stop * max_image_stop <= 50_000_000);
}

#[test]
fn discovery_filter_slider_stops_round_trip_and_interpolate() {
    for &stop in IMAGE_SHORT_SIDE_STOPS {
        let fraction = fraction_for_u32_stops(IMAGE_SHORT_SIDE_STOPS, stop);
        assert_eq!(
            stop_u32_from_fraction(IMAGE_SHORT_SIDE_STOPS, fraction),
            stop
        );
    }
    for &stop in VIDEO_RESOLUTION_STOPS {
        let fraction = fraction_for_u32_stops(VIDEO_RESOLUTION_STOPS, stop);
        assert_eq!(
            stop_u32_from_fraction(VIDEO_RESOLUTION_STOPS, fraction),
            stop
        );
    }
    for &stop in MIN_MEGAPIXELS_STOPS {
        let fraction = fraction_for_f64_stops(MIN_MEGAPIXELS_STOPS, stop);
        assert_eq!(stop_f64_from_fraction(MIN_MEGAPIXELS_STOPS, fraction), stop);
    }

    assert_eq!(VIDEO_RESOLUTION_STOPS.first(), Some(&0));
    assert_eq!(VIDEO_RESOLUTION_STOPS.last(), Some(&8640));
    assert_eq!(
        format_video_resolution(*VIDEO_RESOLUTION_STOPS.last().unwrap()),
        "16K"
    );

    // Non-stop values interpolate monotonically between neighboring stops.
    let f_720 = fraction_for_u32_stops(VIDEO_RESOLUTION_STOPS, 720);
    let f_900 = fraction_for_u32_stops(VIDEO_RESOLUTION_STOPS, 900);
    let f_1080 = fraction_for_u32_stops(VIDEO_RESOLUTION_STOPS, 1080);
    assert!(f_720 < f_900 && f_900 < f_1080);

    // Out-of-range and non-finite inputs clamp cleanly.
    assert_eq!(stop_u32_from_fraction(VIDEO_RESOLUTION_STOPS, -0.5), 0);
    assert_eq!(stop_u32_from_fraction(VIDEO_RESOLUTION_STOPS, 2.0), 8640);
    assert_eq!(stop_f64_from_fraction(MIN_MEGAPIXELS_STOPS, f32::NAN), 0.0);
    assert_eq!(fraction_for_f64_stops(MIN_MEGAPIXELS_STOPS, f64::NAN), 0.0);
    assert_eq!(fraction_for_f64_stops(MIN_MEGAPIXELS_STOPS, 100.0), 1.0);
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
