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

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryOffer {
    pub crawlers: Vec<CrawlerOffer>,
    pub semantic_target: bool,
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
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetNeighbor {
    pub key: String,
    pub position: [f64; 3],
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
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryState {
    pub revision: u64,
    pub pools: Vec<PoolRow>,
    pub destinations: Vec<String>,
    pub jobs: Vec<DiscoveryJob>,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryRun {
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryJob {
    pub task_id: String,
    pub usage: CrawlUsage,
    pub staged: u32,
    pub skipped: u32,
    pub message: String,
    pub finished: bool,
    pub error: Option<String>,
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
    pub score: Option<CandidateScore>,
    #[serde(default)]
    pub dhash: Option<u64>,
    #[serde(default)]
    pub perceptual_duplicate: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewPage {
    pub items: Vec<ReviewItem>,
    pub next_cursor: Option<String>,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        let scope = target
            .map(|t| {
                format!(
                    "&target_id={}&target_revision={}",
                    encode_path_segment(&t.target_id),
                    t.revision
                )
            })
            .unwrap_or_default();
        self.get_authed_answer(
            &format!(
                "/discovery/review?session_id={}&cursor={}&limit={limit}{scope}",
                encode_path_segment(id),
                encode_path_segment(cursor.unwrap_or_default())
            ),
            READ_TIMEOUT,
        )
    }
    pub fn discovery_thumbnail(&self, id: &str, digest: &str) -> Result<Vec<u8>, String> {
        use std::io::Read;
        let response = self
            .apply_auth(
                self.client
                    .get(format!(
                        "{}/discovery/preview/{}?session_id={}",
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
