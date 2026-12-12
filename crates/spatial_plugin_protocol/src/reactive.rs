//! Unprojection, reactive viewport dispatch, live placeholder, dynamic local
//! source, and plugin configuration panel RPC schemas.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use spatial_api::{
    ControlValues, PointGroup, PointStatus, SourceEntry, StatLine, TaskControlAction,
    ViewportTrigger,
};

use crate::content::FacetValue;

pub const DEFAULT_UNPROJECT_K: u32 = 8;
pub const MAX_UNPROJECT_K: u32 = 64;
pub const DEFAULT_DWELL_MS: u32 = 1_500;
pub const MIN_DWELL_MS: u32 = 300;
pub const MAX_DWELL_MS: u32 = 10_000;
pub const DEFAULT_DEDUP_RADIUS_MILLICUBES: u32 = 1_500;
pub const MIN_DEDUP_RADIUS_MILLICUBES: u32 = 250;
pub const MAX_DEDUP_RADIUS_MILLICUBES: u32 = 16_000;
pub const DEFAULT_LOOK_AHEAD_MILLICUBES: u32 = 3_000;
pub const MAX_LOOK_AHEAD_MILLICUBES: u32 = 12_000;

/// Viewport event trigger subscribed to in `[reactive] viewport_events`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewportEventKind {
    Dwell,
    Manual,
}

impl From<ViewportTrigger> for ViewportEventKind {
    fn from(trigger: ViewportTrigger) -> Self {
        match trigger {
            ViewportTrigger::Dwell => Self::Dwell,
            ViewportTrigger::Manual => Self::Manual,
        }
    }
}

/// Neighbor ranking metric used by `layout.unproject` and `host.unproject`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NeighborMetric {
    #[default]
    #[serde(alias = "cube_3d")]
    Cube3d,
    EmbeddingCosine,
    Hybrid,
}

/// Nullspace prior used when inverting low-dimensional projections back to full embeddings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NullspacePrior {
    /// Inverse-distance weighted local 3D kNN centroid when within the occupied hull.
    #[default]
    LocalKnn,
    /// Global cohort mean prior (exact affine pseudoinverse around the PCA mean).
    CohortMean,
}

/// Optional viewer-resolved spatial hints accompanying an unproject query.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UnprojectHint {
    /// Viewer-resolved local `SlotGrid` slot `[x, y, z]` (authoritative when viewer folders are closed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<[i64; 3]>,
    /// Fractional offset within `slot` in `[-0.5, 0.5]` along each axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_fraction: Option<[f32; 3]>,
    /// Nearest visible item key reported by the viewer, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_point_key: Option<String>,
    /// Optional group key observed at `slot` for rank-consistency verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_group_key: Option<String>,
}

/// Host -> Layout plugin `layout.unproject` request parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutUnprojectParams {
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub session: u64,
    pub layout_id: String,
    pub frame_id: String,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub projection_seq: u64,
    pub coord_revision: u64,
    pub position_cube: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<UnprojectHint>,
    #[serde(default = "default_unproject_k")]
    pub k: u32,
    #[serde(default)]
    pub neighbor_metric: NeighborMetric,
    #[serde(default)]
    pub nullspace_prior: NullspacePrior,
    #[serde(default)]
    pub include_embedding: bool,
    #[serde(default)]
    pub include_neighbor_embeddings: bool,
}

/// Plugin -> Host `host.unproject` request parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostUnprojectParams {
    pub session_id: String,
    pub coord_revision: u64,
    pub position_cube: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<UnprojectHint>,
    #[serde(default = "default_unproject_k")]
    pub k: u32,
    #[serde(default)]
    pub neighbor_metric: NeighborMetric,
    #[serde(default)]
    pub nullspace_prior: NullspacePrior,
    #[serde(default)]
    pub include_embedding: bool,
    #[serde(default)]
    pub include_neighbor_embeddings: bool,
    /// When true (and caller holds `permissions.catalog_read`), host hydrates neighbor facets.
    #[serde(default)]
    pub include_facets: bool,
    /// Optional facet key allowlist when `include_facets == true`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub facet_keys: Vec<String>,
}

/// Semantic kind of one unprojected axis in a discrete/continuous dimensions layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnprojectAxisKind {
    None,
    Categorical,
    Numeric,
    TimestampDay,
    MediaLength,
}

/// Unprojected semantics for a single `[X, Y, Z]` axis of a dimensions layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnprojectDimensionAxis {
    pub facet_key: String,
    pub axis_label: String,
    pub kind: UnprojectAxisKind,
    pub rank: i64,
    pub rank_count: usize,
    pub in_bounds: bool,
    pub extrapolated: bool,
    pub is_missing_slot: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tokens: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numeric_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numeric_clamped: Option<f64>,
    /// Active bin boundaries `[low, high]` (either end may be `None` for open-ended buckets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bin_bounds: Option<[Option<f64>; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date_value: Option<String>,
    pub slot_fraction: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prev_value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_value: Option<String>,
}

/// Discrete/continuous axis unprojection result for grid-based layouts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnprojectDimensionsResult {
    pub axes: [UnprojectDimensionAxis; 3],
    pub cell_center_cube: [f32; 3],
    pub cell_ranks: [i64; 3],
}

/// Structured axis pole summary for text-pole embedding projections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnprojectAxisPole {
    /// 0 = X, 1 = Y, 2 = Z.
    pub axis: u8,
    pub negative: String,
    pub positive: String,
    /// Signed normalized position along the axis in roughly `[-1.0, 1.0]`.
    pub coord_norm: f32,
}

/// Embedding-space inverse projection result for vector-projection layouts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnprojectEmbeddingResult {
    pub model_id: String,
    pub dim: usize,
    pub projection_mode: String,
    pub nullspace_prior_used: NullspacePrior,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_vector: Option<Vec<f32>>,
    pub raw_norm: f32,
    pub reprojection_error_cube: f32,
    pub confidence: f32,
    pub out_of_hull: bool,
    #[serde(default)]
    pub fallback_used: bool,
    #[serde(default)]
    pub approximate_axes: bool,
    pub axis_descriptions: [String; 3],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub axis_poles: Vec<UnprojectAxisPole>,
}

/// One weighted neighbor item returned by `layout.unproject` / `host.unproject`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnprojectNeighbor {
    pub item_id: u64,
    #[serde(default)]
    pub item_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_file: Option<String>,
    pub position_cube: [f32; 3],
    pub distance_cube: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cosine_similarity: Option<f32>,
    pub weight: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_axes: Option<[bool; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub facets: BTreeMap<String, FacetValue>,
}

/// Result returned by `layout.unproject` and `host.unproject`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutUnprojectResult {
    pub frame_id: String,
    pub coord_revision: u64,
    pub layout_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<UnprojectDimensionsResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<UnprojectEmbeddingResult>,
    #[serde(default)]
    pub neighbors: Vec<UnprojectNeighbor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_group: Option<PointGroup>,
    #[serde(default)]
    pub coordinate_labels: [Option<String>; 3],
    #[serde(default)]
    pub in_bounds: bool,
    #[serde(default)]
    pub cell_occupied: bool,
    #[serde(default)]
    pub cell_item_count: usize,
}

// ---------------------------------------------------------------------------
// Reactive session lifecycle, panel state, and viewport dispatch
// ---------------------------------------------------------------------------

/// Schema v2 panel sections and host dwell-gate overrides returned by a reactive plugin.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReactivePanelState {
    #[serde(default)]
    pub sections: Vec<serde_json::Value>,
    #[serde(default)]
    pub stats: Vec<StatLine>,
    /// Whether this plugin wants automatic dwell dispatch right now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dwell_armed: Option<bool>,
    /// Runtime override for dwell duration (clamped by host to `300..=10_000` ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dwell_ms: Option<u32>,
    /// Runtime override for spatial dedup / clearance radius (`0.25..=16.0` cubes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedup_radius_cube: Option<f32>,
    /// Forward look-ahead distance along camera gaze (`0.0..=12.0` cubes; default `3.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look_ahead_cubes: Option<f32>,
    /// Rejection error (only set on `reactive.controls` submissions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub clear_drafts: bool,
}

/// Host -> Reactive plugin `reactive.session_open` request parameters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReactiveSessionOpenParams {
    pub session_id: String,
    #[serde(default)]
    pub reactive_id: String,
    #[serde(default)]
    pub layout_id: String,
    #[serde(default)]
    pub coord_revision: u64,
    #[serde(default)]
    pub control_values: ControlValues,
    #[serde(default)]
    pub roots: Vec<String>,
    #[serde(default)]
    pub sources: Vec<SourceEntry>,
}

/// Host -> Reactive plugin `reactive.controls` request parameters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReactiveControlsParams {
    pub session_id: String,
    #[serde(default)]
    pub reactive_id: String,
    #[serde(default)]
    pub layout_id: String,
    #[serde(default)]
    pub coord_revision: u64,
    #[serde(default)]
    pub control_values: ControlValues,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activated: Option<String>,
    #[serde(default)]
    pub sources: Vec<SourceEntry>,
}

/// Host -> Reactive plugin `reactive.session_close` notification parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReactiveSessionCloseParams {
    pub session_id: String,
    #[serde(default)]
    pub reactive_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Host -> Reactive plugin `reactive.task_control` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReactiveTaskControlParams {
    pub session_id: String,
    pub task_id: String,
    pub action: TaskControlAction,
}

/// Result returned by `reactive.task_control`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReactiveTaskControlResult {
    #[serde(default = "default_true")]
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

impl Default for ReactiveTaskControlResult {
    fn default() -> Self {
        Self {
            ok: true,
            message: None,
        }
    }
}

/// Plugin -> Host `host.reactive_panel_update` notification parameters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReactivePanelUpdateParams {
    pub session_id: String,
    #[serde(default)]
    pub reactive_id: String,
    #[serde(flatten)]
    pub state: ReactivePanelState,
}

/// Host -> Reactive plugin `reactive.viewport_event` request parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewportEventParams {
    pub session_id: String,
    pub stream_epoch: u64,
    pub coord_revision: u64,
    pub layout_id: String,
    pub trigger: ViewportTrigger,
    pub position_cube: [f32; 3],
    pub forward: [f32; 3],
    pub target_cube: [f32; 3],
    #[serde(default)]
    pub speed: f32,
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub dwell_ms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_point_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_distance_cube: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unproject: Option<LayoutUnprojectResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unproject_unavailable_reason: Option<String>,
}

/// Acknowledgement returned by `reactive.viewport_event`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewportEventAck {
    #[serde(default)]
    pub accepted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

// ---------------------------------------------------------------------------
// Reactive session points and dynamic local sources
// ---------------------------------------------------------------------------

/// Plugin -> Host `host.session_points_upsert` request parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionPointsUpsertParams {
    pub session_id: String,
    /// Required and strictly fenced on new provisional placement; optional on
    /// in-flight progress updates and `Ready` promotion across layout switches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coord_revision: Option<u64>,
    pub points: Vec<ReactivePointUpsert>,
}

/// One reactive session placeholder upsert or promotion record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactivePointUpsert {
    /// Plugin-local stable identifier (`[A-Za-z0-9._-]`, 1..=128 chars).
    pub local_id: String,
    pub status: PointStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_cube: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<PointGroup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate_labels: Option<[Option<String>; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_file: Option<String>,
    /// Optional multi-output local file list for batch promotions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub local_files: Vec<String>,
    /// Optional filename prefix expected under `output_dir` for pre-promotion watcher matching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_prefix: Option<String>,
    /// Optional approved output directory associated with `expected_prefix`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub facets: BTreeMap<String, FacetValue>,
    #[serde(default)]
    pub pin_position: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_detail: Option<String>,
}

/// Receipt for one accepted reactive point upsert.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertedPointReceipt {
    pub local_id: String,
    pub point_key: String,
    pub image_id: u64,
    pub status: PointStatus,
    pub media_rev: u64,
}

/// Result returned by `host.session_points_upsert`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionPointsUpsertResult {
    #[serde(default)]
    pub accepted: Vec<UpsertedPointReceipt>,
}

/// Plugin -> Host `host.session_points_remove` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionPointsRemoveParams {
    pub session_id: String,
    pub local_ids: Vec<String>,
}

/// Result returned by `host.session_points_remove`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionPointsRemoveResult {
    #[serde(default)]
    pub removed: Vec<String>,
}

/// Plugin -> Host `host.ensure_local_source` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnsureLocalSourceParams {
    pub session_id: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default = "default_true")]
    pub recursive: bool,
    #[serde(default = "default_true")]
    pub watch: bool,
    #[serde(default)]
    pub persist: bool,
}

/// Result returned by `host.ensure_local_source`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EnsureLocalSourceResult {
    pub entry_id: String,
    pub canonical_path: String,
    pub added: bool,
    pub watching: bool,
    #[serde(default)]
    pub sources: Vec<SourceEntry>,
}

/// Host -> Plugin `plugin.config_panel` request parameters (cap `"config_panel"`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginConfigPanelParams {
    #[serde(default)]
    pub settings: ControlValues,
}

// ---------------------------------------------------------------------------
// Plugin-namespaced metadata channels
// ---------------------------------------------------------------------------

/// Plugin -> Host `host.channel_publish` request parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelPublishParams {
    pub session_id: String,
    pub channel: String,
    pub payload: serde_json::Map<String, serde_json::Value>,
}

/// Result returned by `host.channel_publish`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelPublishResult {
    #[serde(default)]
    pub delivered: usize,
}

/// Host -> Plugin `plugin.channel_event` notification parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelEventParams {
    pub session_id: String,
    pub channel: String,
    pub publisher_plugin_id: String,
    pub payload: serde_json::Map<String, serde_json::Value>,
}

fn default_unproject_k() -> u32 {
    DEFAULT_UNPROJECT_K
}

fn default_true() -> bool {
    true
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_ended_bin_bounds_and_axis_poles_round_trip() {
        let axis = UnprojectDimensionAxis {
            facet_key: "std.media_length_bucket".into(),
            axis_label: "Length".into(),
            kind: UnprojectAxisKind::MediaLength,
            rank: 11,
            rank_count: 12,
            in_bounds: true,
            extrapolated: false,
            is_missing_slot: false,
            value: Some("2 h or more".into()),
            tokens: Vec::new(),
            numeric_value: None,
            numeric_clamped: None,
            bin_bounds: Some([Some(7200.0), None]),
            date_value: None,
            slot_fraction: 0.0,
            prev_value: Some("1–2 h".into()),
            next_value: None,
        };
        let encoded = serde_json::to_string(&axis).unwrap();
        let decoded: UnprojectDimensionAxis = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, axis);

        let emb = UnprojectEmbeddingResult {
            model_id: "siglip".into(),
            dim: 4,
            projection_mode: "text".into(),
            nullspace_prior_used: NullspacePrior::LocalKnn,
            target_vector: Some(vec![0.5, 0.5, 0.5, 0.5]),
            raw_norm: 0.8,
            reprojection_error_cube: 0.001,
            confidence: 0.95,
            out_of_hull: false,
            fallback_used: false,
            approximate_axes: false,
            axis_descriptions: ["dark <-> bright".into(), "PC2".into(), "PC3".into()],
            axis_poles: vec![UnprojectAxisPole {
                axis: 0,
                negative: "dark".into(),
                positive: "bright".into(),
                coord_norm: 0.42,
            }],
        };
        let encoded_emb = serde_json::to_string(&emb).unwrap();
        let decoded_emb: UnprojectEmbeddingResult = serde_json::from_str(&encoded_emb).unwrap();
        assert_eq!(decoded_emb, emb);
    }

    #[test]
    fn reactive_panel_update_flattens_panel_state() {
        let update = ReactivePanelUpdateParams {
            session_id: "s1".into(),
            reactive_id: "live".into(),
            state: ReactivePanelState {
                dwell_armed: Some(true),
                dwell_ms: Some(1200),
                dedup_radius_cube: Some(1.5),
                look_ahead_cubes: Some(3.0),
                ..Default::default()
            },
        };
        let value = serde_json::to_value(&update).unwrap();
        assert_eq!(value["session_id"], "s1");
        assert_eq!(value["dwell_armed"], true);
        assert_eq!(value["dwell_ms"], 1200);
        let decoded: ReactivePanelUpdateParams = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, update);
    }

    #[test]
    fn channel_payloads_round_trip() {
        let mut pub_payload = serde_json::Map::new();
        pub_payload.insert("count".into(), serde_json::json!(3));
        let publish = ChannelPublishParams {
            session_id: "s1".into(),
            channel: "demo.events".into(),
            payload: pub_payload,
        };
        let encoded = serde_json::to_string(&publish).unwrap();
        assert_eq!(
            serde_json::from_str::<ChannelPublishParams>(&encoded).unwrap(),
            publish
        );
        // Non-object channel payloads are rejected at deserialization so all SDKs agree.
        assert!(serde_json::from_str::<ChannelPublishParams>(
            r#"{"session_id":"s1","channel":"demo.events","payload":[1,2,3]}"#
        )
        .is_err());

        let result = ChannelPublishResult { delivered: 2 };
        assert_eq!(
            serde_json::from_str::<ChannelPublishResult>(&serde_json::to_string(&result).unwrap())
                .unwrap(),
            result
        );

        let mut evt_payload = serde_json::Map::new();
        evt_payload.insert("ok".into(), serde_json::json!(true));
        let event = ChannelEventParams {
            session_id: "s1".into(),
            channel: "demo.events".into(),
            publisher_plugin_id: "builtin:publisher".into(),
            payload: evt_payload,
        };
        assert_eq!(
            serde_json::from_str::<ChannelEventParams>(&serde_json::to_string(&event).unwrap())
                .unwrap(),
            event
        );
        assert!(serde_json::from_str::<ChannelEventParams>(
            r#"{"session_id":"s1","channel":"demo.events","publisher_plugin_id":"p","payload":"bad"}"#
        )
        .is_err());

        // Empty JSON object `{}` deserializes as ok=true for Python/Go void handler parity.
        let empty_tc: ReactiveTaskControlResult = serde_json::from_str("{}").unwrap();
        assert_eq!(
            empty_tc,
            ReactiveTaskControlResult {
                ok: true,
                message: None
            }
        );
    }
}
