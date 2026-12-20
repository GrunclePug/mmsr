//! State resources, domain models, and UI-to-viewer command queue for Discover.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use bevy::prelude::*;
use spatial_api::{
    CommitResult, ControlValue, CrawlPool, DiscoveryJob, DiscoveryOffer, DiscoveryPreview,
    DiscoveryState, DisplayCoord, FitProgress, HeldDiscard, PoolRow, ReviewItem, ReviewOrder,
    ReviewPage, SamplerOption, SamplerState, TargetAxes, TargetDirectionSpec, TargetDisplay,
    TargetRunRef, TargetSessionInfo, TargetStateSummary, DEFAULT_COMMIT_GRACE_MS,
};

use super::math::{
    axis_title, commit_payload, merge_restored_by_key, note_transverse_pairs,
    set_direction_component, summarize_direction, v_angle, v_norm, AimDrag, CameraPose, Point2,
    DEFAULT_FORCE, MAX_DIRECTIONS, MAX_FORCE,
};
use crate::text_entry::{PoleDraftState, TARGET_POLE_COUNT};

pub use spatial_api::{
    ShortSideFloors, DEFAULT_MIN_SHORT_SIDE, DEFAULT_MIN_VIDEO_SHORT_SIDE, MIN_SHORT_SIDE_MAX,
    MIN_SHORT_SIDE_STEP,
};

fn config_short_side(pool: &CrawlPool, key: &str, default: u32) -> u32 {
    pool.entry
        .config
        .get(key)
        .and_then(ControlValue::as_number)
        .filter(|value| value.is_finite() && *value >= 0.0)
        .map(|value| value.round() as u32)
        .unwrap_or(default)
        .min(MIN_SHORT_SIDE_MAX)
}

/// Reads a pool's stored image minimum short side.
pub fn pool_min_short_side(pool: &CrawlPool) -> u32 {
    config_short_side(pool, "min_short_side", DEFAULT_MIN_SHORT_SIDE)
}

/// Reads a pool's stored video minimum short side.
pub fn pool_min_video_short_side(pool: &CrawlPool) -> u32 {
    config_short_side(pool, "min_video_short_side", DEFAULT_MIN_VIDEO_SHORT_SIDE)
}

fn shared_saved_short_side(pools: &[PoolRow], read: fn(&CrawlPool) -> u32, default: u32) -> u32 {
    let saved = || pools.iter().filter(|row| !row.from_catalog);
    saved()
        .filter(|row| row.pool.enabled)
        .map(|row| read(&row.pool))
        .next()
        .or_else(|| saved().map(|row| read(&row.pool)).next())
        .unwrap_or(default)
}

/// Shared image floor read from the saved pools, else the default.
pub fn shared_pool_min_short_side(pools: &[PoolRow]) -> u32 {
    shared_saved_short_side(pools, pool_min_short_side, DEFAULT_MIN_SHORT_SIDE)
}

/// Shared video floor read from the saved pools, else the default.
pub fn shared_pool_min_video_short_side(pools: &[PoolRow]) -> u32 {
    shared_saved_short_side(
        pools,
        pool_min_video_short_side,
        DEFAULT_MIN_VIDEO_SHORT_SIDE,
    )
}

/// Writes one pool's image minimum short side.
pub fn set_pool_min_short_side(pool: &mut CrawlPool, value: u32) {
    pool.entry.config.insert(
        "min_short_side".into(),
        ControlValue::Number(f64::from(value.min(MIN_SHORT_SIDE_MAX))),
    );
}

/// Writes one pool's video minimum short side.
pub fn set_pool_min_video_short_side(pool: &mut CrawlPool, value: u32) {
    pool.entry.config.insert(
        "min_video_short_side".into(),
        ControlValue::Number(f64::from(value.min(MIN_SHORT_SIDE_MAX))),
    );
}

/// Copies the shared floors onto every saved pool.
pub fn apply_shared_short_sides(pools: &mut [PoolRow], floors: ShortSideFloors) {
    for row in pools.iter_mut().filter(|row| !row.from_catalog) {
        set_pool_min_short_side(&mut row.pool, floors.image);
        set_pool_min_video_short_side(&mut row.pool, floors.video);
    }
}

/// A new saved pool carries the shared floors when added.
pub fn pool_with_shared_short_sides(
    entry: spatial_api::SourceEntry,
    floors: ShortSideFloors,
) -> CrawlPool {
    let mut pool = CrawlPool {
        entry,
        enabled: true,
    };
    set_pool_min_short_side(&mut pool, floors.image);
    set_pool_min_video_short_side(&mut pool, floors.video);
    pool
}

/// Generates `DiscoveryWorkspace` and its exhaustive `ALL` list from one
/// declaration so UI gallery registration cannot fall out of sync.
macro_rules! define_discovery_workspaces {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $first:ident,
            #[default]
            $default_variant:ident,
            $($rest:ident),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub enum $name {
            $first,
            #[default]
            $default_variant,
            $($rest),*
        }

        impl $name {
            /// Every workspace tab of [`Self`] in declaration order.
            pub const ALL: &'static [Self] = &[Self::$first, Self::$default_variant, $(Self::$rest),*];
        }
    };
}

define_discovery_workspaces! {
    /// Top-level Discover modal workspaces.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum DiscoveryWorkspace {
        Target,
        #[default]
        Pools,
        Review,
    }
}

/// Continuous Review grid tile size. `0.0` is the smallest cell and `1.0`
/// the largest; the old Small/Medium/Large landmarks stay as fractions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReviewTileSize(pub f32);

impl Default for ReviewTileSize {
    fn default() -> Self {
        Self::MEDIUM
    }
}

impl ReviewTileSize {
    pub const MIN_WIDTH: f32 = 132.0;
    pub const MAX_WIDTH: f32 = 280.0;
    /// Previous Small / Medium / Large presets, kept as slider landmarks.
    pub const SMALL: Self = Self(0.0);
    pub const MEDIUM: Self = Self((176.0 - Self::MIN_WIDTH) / (Self::MAX_WIDTH - Self::MIN_WIDTH));
    pub const LARGE: Self = Self((236.0 - Self::MIN_WIDTH) / (Self::MAX_WIDTH - Self::MIN_WIDTH));

    pub fn new(value: f32) -> Self {
        Self(value.clamp(0.0, 1.0))
    }

    pub fn min_width(self) -> f32 {
        Self::MIN_WIDTH + (Self::MAX_WIDTH - Self::MIN_WIDTH) * self.0.clamp(0.0, 1.0)
    }

    pub fn fraction(self) -> f32 {
        self.0.clamp(0.0, 1.0)
    }
}

/// Snapshot of the scene's current billboard selection for `Use selected image as seed`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneSeedSelection {
    /// Total number of images currently selected in the 3D scene.
    pub selected_count: usize,
    /// Present only when `selected_count == 1` and the image has a `point_key`.
    pub point_key: Option<String>,
    pub display_name: String,
    pub eligible: bool,
}

impl SceneSeedSelection {
    pub fn can_use_as_seed(&self, can_target_fn: impl Fn(bool) -> bool) -> bool {
        self.selected_count == 1 && self.point_key.is_some() && can_target_fn(self.eligible)
    }
}

/// High-level lifecycle phase of the Target workspace (§5.8).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TargetPhase {
    #[default]
    NoSeed,
    Opening,
    MixedSpace {
        space_id: String,
        layout_label: String,
    },
    Ready,
    ProviderLost,
    Error {
        message: String,
        frame_limit: bool,
    },
}

/// One direction row in the ordered Mix list (§5.4, §5.6).
#[derive(Clone, Debug, PartialEq)]
pub struct TargetDirectionRow {
    pub id: u64,
    /// Accepted `frame_revision` where this direction was aimed. Preserved
    /// untouched across axis edits and row selection until the user edits aim!
    pub frame_revision: u64,
    /// Scoring vector in `frame_revision`.
    pub direction_xyz: [f64; 3],
    /// Current display vector in the active frame (normalized when `Available`).
    pub display_xyz: [f64; 3],
    /// Display availability in the current frame (E3).
    pub display_coord: DisplayCoord,
    /// True once the user has aimed this direction.
    pub aimed: bool,
    /// Mix weight in `0.0..=1.0`.
    pub weight: f64,
    /// Axis titles active when this row was locked (for Mix summary).
    pub locked_titles: [String; 3],
    /// Human label of the sampler active when this row was locked (`UMAP axes` pill).
    pub sampler_label: String,
}

impl TargetDirectionRow {
    pub fn new_unaimed(id: u64, frame_revision: u64, sampler_label: String) -> Self {
        Self {
            id,
            frame_revision,
            direction_xyz: [0.0; 3],
            display_xyz: [0.0; 3],
            display_coord: DisplayCoord::Zero,
            aimed: false,
            weight: 1.0,
            locked_titles: [String::new(), String::new(), String::new()],
            sampler_label,
        }
    }

    pub fn summary_text(&self, is_live: bool, current_axis_titles: &[String; 3]) -> String {
        if !self.aimed {
            return "Not aimed yet. Drag in the view.".to_owned();
        }
        let (xyz, titles) = if is_live {
            (self.display_xyz, current_axis_titles)
        } else {
            (self.direction_xyz, &self.locked_titles)
        };
        let text = summarize_direction(xyz, titles);
        if text.is_empty() {
            "Aimed".to_owned()
        } else {
            text
        }
    }

    pub fn to_spec(&self, multi: bool) -> TargetDirectionSpec {
        TargetDirectionSpec {
            id: self.id,
            frame_revision: self.frame_revision,
            direction_xyz: if self.aimed {
                self.direction_xyz
            } else {
                [0.0; 3]
            },
            weight: if multi { self.weight } else { 1.0 },
        }
    }
}

/// Active drag state inside the 3D target viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViewportDrag {
    Aim(AimDrag),
    Orbit {
        last: Point2,
    },
    ClickLabel {
        axis: usize,
        positive: bool,
        start: Point2,
        inside_silhouette: bool,
        snap: super::math::CameraSnapshot,
    },
    ClickNeighbor {
        neighbor_index: usize,
        start: Point2,
        inside_silhouette: bool,
        snap: super::math::CameraSnapshot,
    },
}

/// Key uniquely identifying the inputs of a `discovery_preview` response (§7.2).
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewKey {
    pub short_sides: ShortSideFloors,
    pub target: Option<TargetRunRef>,
    pub query: String,
    pub pool_ids: Vec<String>,
    pub pool_revision: u64,
}

/// Active durable discard hold with local monotonic countdown (§8.5).
#[derive(Clone, Debug, PartialEq)]
pub struct HeldDiscardState {
    pub undo_token: String,
    pub saved: u32,
    pub destination_id: String,
    pub discarded: u32,
    pub remaining_ms: u64,
    /// `Time<Real>::elapsed_secs_f64()` when `remaining_ms` was received.
    pub synced_at_secs: f64,
}

impl HeldDiscardState {
    pub fn from_api(held: HeldDiscard, now_secs: f64) -> Self {
        Self {
            undo_token: held.undo_token,
            saved: held.saved,
            destination_id: held.destination_id,
            discarded: held.discarded,
            remaining_ms: held.remaining_ms,
            synced_at_secs: now_secs,
        }
    }

    pub fn seconds_left(&self, now_secs: f64) -> u64 {
        let elapsed_ms = ((now_secs - self.synced_at_secs).max(0.0) * 1000.0) as u64;
        let rem = self.remaining_ms.saturating_sub(elapsed_ms);
        rem.div_ceil(1000)
    }

    pub fn is_expired(&self, now_secs: f64) -> bool {
        let elapsed_ms = ((now_secs - self.synced_at_secs).max(0.0) * 1000.0) as u64;
        elapsed_ms >= self.remaining_ms
    }
}

/// Decode / fetch status of a staged original for the in-modal preview (E6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OriginalLoadStatus {
    Loading,
    Ready,
    TooLarge(String),
    BudgetFull(String),
    Unavailable(String),
    Failed(String),
}

/// Target workspace state.
#[derive(Clone, Debug)]
pub struct TargetUiState {
    pub phase: TargetPhase,
    pub seed_key: Option<String>,
    pub seed_name: String,
    pub session: Option<TargetSessionInfo>,
    pub summary: Option<TargetStateSummary>,
    pub accepted_axes: TargetAxes,
    pub pole_drafts: [PoleDraftState; TARGET_POLE_COUNT as usize],
    /// Sampler requested by the user while a background fit is in flight.
    pub pending_sampler: Option<String>,
    /// Last axis payload dispatched to `UpdateTargetAxes` while a commit or fit
    /// is pending, preventing duplicate resends of identical text (e.g. 0.55 s
    /// idle commit immediately followed by Enter).
    pub last_submitted_axes: Option<TargetAxes>,
    pub fit_progress: Option<FitProgress>,
    pub axis_commit_in_flight: bool,
    /// Monotonic sequence number of the latest `target_open` request for this workspace.
    pub open_request_seq: u64,
    /// Monotonic sequence number of the latest `target_update_axes` (or cancellation) request.
    pub axis_request_seq: u64,
    pub directions: Vec<TargetDirectionRow>,
    pub live_index: usize,
    pub next_dir_id: u64,
    pub transverse_pairs: [Option<[f64; 2]>; 3],
    pub force: f64,
    pub show_neighbors: bool,
    pub target_revision: u64,
    pub acknowledged_target_revision: u64,
    pub target_set_in_flight: bool,
    pub cam: CameraPose,
    pub drag: Option<ViewportDrag>,
    pub pointer_vp_px: Option<Point2>,
    pub hovered_neighbor: Option<usize>,
    pub viewport_focused: bool,
    pub note: Option<String>,
    pub mix_limit_note: Option<String>,
    pub scroll_mix_into_view: bool,
    pub seed_texture_loaded: bool,
}

impl Default for TargetUiState {
    fn default() -> Self {
        Self {
            phase: TargetPhase::NoSeed,
            seed_key: None,
            seed_name: String::new(),
            session: None,
            summary: None,
            accepted_axes: TargetAxes::default(),
            pole_drafts: std::array::from_fn(|_| PoleDraftState::default()),
            pending_sampler: None,
            last_submitted_axes: None,
            fit_progress: None,
            axis_commit_in_flight: false,
            open_request_seq: 0,
            axis_request_seq: 0,
            directions: vec![TargetDirectionRow::new_unaimed(1, 1, String::new())],
            live_index: 0,
            next_dir_id: 2,
            transverse_pairs: [None; 3],
            force: DEFAULT_FORCE,
            show_neighbors: true,
            target_revision: 0,
            acknowledged_target_revision: 0,
            target_set_in_flight: false,
            cam: CameraPose::default(),
            drag: None,
            pointer_vp_px: None,
            hovered_neighbor: None,
            viewport_focused: false,
            note: None,
            mix_limit_note: None,
            scroll_mix_into_view: false,
            seed_texture_loaded: false,
        }
    }
}

impl TargetUiState {
    pub fn is_seeded_ready_view(&self) -> bool {
        matches!(
            self.phase,
            TargetPhase::Opening
                | TargetPhase::Ready
                | TargetPhase::ProviderLost
                | TargetPhase::Error { .. }
        ) && self.seed_key.is_some()
    }

    pub fn is_interactive(&self) -> bool {
        self.phase == TargetPhase::Ready && self.session.is_some()
    }

    pub fn multi(&self) -> bool {
        self.directions.len() > 1
    }

    pub fn live_row(&self) -> Option<&TargetDirectionRow> {
        self.directions.get(self.live_index)
    }

    pub fn live_row_mut(&mut self) -> Option<&mut TargetDirectionRow> {
        self.directions.get_mut(self.live_index)
    }

    pub fn sampler_label(&self, sampler_value: &str) -> String {
        if let Some(session) = &self.session {
            if let Some(opt) = session.samplers.iter().find(|s| s.value == sampler_value) {
                return opt.label.clone();
            }
        }
        if sampler_value.is_empty() {
            "Sampler".to_owned()
        } else {
            sampler_value.to_owned()
        }
    }

    pub fn current_axis_titles(&self) -> [String; 3] {
        let a = &self.accepted_axes;
        let fallbacks = [
            if a.titles[0].is_empty() {
                "Axis 1"
            } else {
                a.titles[0].as_str()
            },
            if a.titles[1].is_empty() {
                "Axis 2"
            } else {
                a.titles[1].as_str()
            },
            if a.titles[2].is_empty() {
                "Axis 3"
            } else {
                a.titles[2].as_str()
            },
        ];
        [
            axis_title(&a.x_neg, &a.x_pos, fallbacks[0]),
            axis_title(&a.y_neg, &a.y_pos, fallbacks[1]),
            axis_title(&a.z_neg, &a.z_pos, fallbacks[2]),
        ]
    }

    pub fn current_frame_revision(&self) -> u64 {
        self.session.as_ref().map_or(1, |s| s.frame_revision)
    }

    pub fn mean_neighbor_angle(&self) -> f64 {
        self.session.as_ref().map_or(0.0, |s| s.mean_neighbor_angle)
    }

    pub fn current_display(&self) -> Option<&TargetDisplay> {
        let frame_rev = self.current_frame_revision();
        // Prefer summary.display if it matches current frame_revision and is at least as new.
        let sum_disp = self
            .summary
            .as_ref()
            .and_then(|s| s.display.as_ref())
            .filter(|d| d.frame_revision == frame_rev);
        let sess_disp = self
            .session
            .as_ref()
            .and_then(|s| s.display.as_ref())
            .filter(|d| d.frame_revision == frame_rev);
        match (sum_disp, sess_disp) {
            (Some(a), Some(b)) => {
                if a.target_revision >= b.target_revision {
                    Some(a)
                } else {
                    Some(b)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => self
                .summary
                .as_ref()
                .and_then(|s| s.display.as_ref())
                .or_else(|| self.session.as_ref().and_then(|s| s.display.as_ref())),
        }
    }

    pub fn display_resultant(&self) -> DisplayCoord {
        let local_ahead = self.summary.is_none()
            || self.target_revision > self.acknowledged_target_revision
            || self.drag.is_some();
        if !self.multi() {
            if let Some(d) = self.directions.first().filter(|d| d.aimed) {
                if local_ahead {
                    return DisplayCoord::Available(v_norm(d.display_xyz));
                }
            } else {
                return DisplayCoord::Zero;
            }
        }
        if let Some(disp) = self.current_display() {
            return disp.resultant;
        }
        // Fallback before first summary arrives: compute local 3D resultant when all aimed directions are Available.
        let mut sum = [0.0_f64; 3];
        let mut any = false;
        let multi = self.multi();
        for d in &self.directions {
            if !d.aimed {
                continue;
            }
            let w = if multi { d.weight } else { 1.0 };
            if w <= 0.0 {
                continue;
            }
            match d.display_coord {
                DisplayCoord::Available(xyz) => {
                    let n = v_norm(xyz);
                    sum[0] += n[0] * w;
                    sum[1] += n[1] * w;
                    sum[2] += n[2] * w;
                    any = true;
                }
                DisplayCoord::Unavailable => return DisplayCoord::Unavailable,
                _ => {}
            }
        }
        if !any || (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt() < 1e-6 {
            DisplayCoord::Zero
        } else {
            DisplayCoord::Available(v_norm(sum))
        }
    }

    fn local_effective_push(&self) -> super::math::EffectivePush {
        let mean = self.mean_neighbor_angle();
        if mean <= 0.0 {
            return super::math::EffectivePush::default();
        }
        let multi = self.multi();
        let mut sum = [0.0_f64; 3];
        let mut total_w = 0.0_f64;
        for d in &self.directions {
            if !d.aimed {
                continue;
            }
            let w = if multi { d.weight } else { 1.0 };
            if w <= 0.0 {
                continue;
            }
            let xyz = match d.display_coord {
                DisplayCoord::Available(v) => v_norm(v),
                _ => v_norm(d.display_xyz),
            };
            sum[0] += xyz[0] * w;
            sum[1] += xyz[1] * w;
            sum[2] += xyz[2] * w;
            total_w += w;
        }
        if total_w <= 0.0 {
            return super::math::EffectivePush::default();
        }
        let r_len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt() / total_w;
        super::math::effective_push(self.force, mean, r_len)
    }

    pub fn effective_angle_rad(&self) -> f64 {
        if let Some(s) = &self.summary {
            if self.target_revision <= self.acknowledged_target_revision && self.drag.is_none() {
                return s.effective_angle_rad;
            }
        }
        self.local_effective_push().angle_rad
    }

    pub fn effective_force(&self) -> f64 {
        if let Some(s) = &self.summary {
            if self.target_revision <= self.acknowledged_target_revision && self.drag.is_none() {
                return s.effective_force;
            }
        }
        self.local_effective_push().force
    }

    pub fn aimed_positive_count(&self) -> usize {
        let multi = self.multi();
        self.directions
            .iter()
            .filter(|d| d.aimed && (!multi || d.weight > 0.0))
            .count()
    }

    pub fn is_ready_to_search(&self) -> bool {
        self.phase == TargetPhase::Ready
            && self.session.is_some()
            && self.pending_sampler.is_none()
            && !self.axis_commit_in_flight
            && self.effective_angle_rad() > 1e-9
    }

    pub fn current_run_ref(&self) -> Option<TargetRunRef> {
        let session = self.session.as_ref()?;
        Some(TargetRunRef {
            target_id: session.target_id.clone(),
            revision: self
                .acknowledged_target_revision
                .max(session.target_revision),
        })
    }

    pub fn current_direction_specs(&self) -> Vec<TargetDirectionSpec> {
        let multi = self.multi();
        self.directions
            .iter()
            .filter(|d| d.aimed)
            .map(|d| d.to_spec(multi))
            .collect()
    }

    pub fn any_pole_draft_pending(&self) -> bool {
        self.pole_drafts.iter().any(PoleDraftState::is_pending)
    }

    /// Sets the live row's aim to `xyz` in the current accepted frame.
    /// Adopts the current `frame_revision` on this first real aim edit (§5.4, §5.6).
    pub fn set_live_direction(&mut self, xyz: [f64; 3]) -> bool {
        let norm = v_norm(xyz);
        let frame_rev = self.current_frame_revision();
        let sampler_label = self.sampler_label(&self.accepted_axes.sampler);
        let Some(live) = self.directions.get_mut(self.live_index) else {
            return false;
        };
        if live.aimed && live.frame_revision == frame_rev && v_angle(live.display_xyz, norm) < 1e-5
        {
            return false;
        }
        live.aimed = true;
        live.frame_revision = frame_rev;
        live.direction_xyz = norm;
        live.display_xyz = norm;
        live.display_coord = DisplayCoord::Available(norm);
        live.sampler_label = sampler_label;
        note_transverse_pairs(norm, &mut self.transverse_pairs);
        self.note = None;
        self.mix_limit_note = None;
        true
    }

    /// Applies a slider edit on component `axis` (`-1..=1`).
    pub fn set_live_component(&mut self, axis: usize, value: f64) -> bool {
        let current = self
            .live_row()
            .filter(|row| row.aimed)
            .map(|row| row.display_xyz);
        let next = set_direction_component(current, axis, value, &mut self.transverse_pairs);
        self.set_live_direction(next)
    }

    /// Negates the live direction ("Flip", §5.2).
    pub fn flip_live(&mut self) -> bool {
        let Some(live) = self.live_row() else {
            return false;
        };
        if !live.aimed {
            return false;
        }
        let flipped = [
            -live.display_xyz[0],
            -live.display_xyz[1],
            -live.display_xyz[2],
        ];
        self.set_live_direction(flipped)
    }

    /// Locks the current live row in the accepted frame and appends a fresh
    /// unaimed live row (§5.4).
    pub fn add_direction(&mut self) -> bool {
        if self.directions.len() >= MAX_DIRECTIONS
            || self.pending_sampler.is_some()
            || self.axis_commit_in_flight
        {
            return false;
        }
        let titles = self.current_axis_titles();
        let frame_rev = self.current_frame_revision();
        let sampler_label = self.sampler_label(&self.accepted_axes.sampler);
        let Some(live) = self.directions.get_mut(self.live_index) else {
            return false;
        };
        if !live.aimed {
            return false;
        }
        if live.locked_titles[0].is_empty() {
            live.locked_titles = titles;
        }
        let id = self.next_dir_id;
        self.next_dir_id += 1;
        self.directions.push(TargetDirectionRow::new_unaimed(
            id,
            frame_rev,
            sampler_label,
        ));
        self.live_index = self.directions.len() - 1;
        self.note = None;
        self.scroll_mix_into_view = true;
        true
    }

    /// Makes locked row `index` live while **preserving its original scoring
    /// tuple `(frame_revision, direction_xyz)`** until edited (§5.4).
    pub fn make_live(&mut self, index: usize) -> bool {
        if index >= self.directions.len() || index == self.live_index {
            return false;
        }
        let target_row = &self.directions[index];
        match target_row.display_coord {
            DisplayCoord::Available(xyz) => {
                let norm = v_norm(xyz);
                let target_id = target_row.id;
                let titles = self.current_axis_titles();
                // Lock previous live row if aimed; drop if unaimed.
                if let Some(prev) = self.directions.get_mut(self.live_index) {
                    if prev.aimed {
                        if prev.locked_titles[0].is_empty() {
                            prev.locked_titles = titles;
                        }
                    } else {
                        self.directions.remove(self.live_index);
                    }
                }
                if let Some(new_idx) = self.directions.iter().position(|d| d.id == target_id) {
                    self.live_index = new_idx;
                    self.directions[new_idx].display_xyz = norm;
                    note_transverse_pairs(norm, &mut self.transverse_pairs);
                    self.note = None;
                    return true;
                }
                false
            }
            DisplayCoord::Unavailable | DisplayCoord::Degenerate | DisplayCoord::Zero => {
                let label = target_row.sampler_label.clone();
                self.note = Some(format!(
                    "Direction {} is locked to its {label} axes. Switch the sampler back to aim it again.",
                    index + 1
                ));
                false
            }
        }
    }

    /// Removes direction `index` (works on every row including live, §5.4).
    /// Removing the live row promotes the last `Available` row, preserving its
    /// original scoring tuple until edited.
    pub fn remove_direction(&mut self, index: usize) -> bool {
        if index >= self.directions.len() {
            return false;
        }
        let was_live = index == self.live_index;
        self.directions.remove(index);
        self.note = None;
        self.mix_limit_note = None;
        if !was_live {
            if index < self.live_index {
                self.live_index -= 1;
            }
            return true;
        }
        // Promote last Available row.
        let promote = self
            .directions
            .iter()
            .enumerate()
            .rev()
            .find(|(_, row)| matches!(row.display_coord, DisplayCoord::Available(_)))
            .map(|(i, _)| i);
        if let Some(idx) = promote {
            self.live_index = idx;
            if let DisplayCoord::Available(xyz) = self.directions[idx].display_coord {
                let norm = v_norm(xyz);
                self.directions[idx].display_xyz = norm;
                note_transverse_pairs(norm, &mut self.transverse_pairs);
            }
        } else {
            let id = self.next_dir_id;
            self.next_dir_id += 1;
            let frame_rev = self.current_frame_revision();
            let sampler_label = self.sampler_label(&self.accepted_axes.sampler);
            self.directions.push(TargetDirectionRow::new_unaimed(
                id,
                frame_rev,
                sampler_label,
            ));
            self.live_index = self.directions.len() - 1;
        }
        true
    }

    /// Applies an accepted `TargetSessionInfo` from `target_open`,
    /// `target_update_axes`, or `target_fit` (§5.6).
    pub fn apply_session_info(&mut self, info: TargetSessionInfo, is_axis_edit: bool) {
        if let Some(space_id) = info.switch_to_image_space.clone() {
            self.phase = TargetPhase::MixedSpace {
                space_id,
                layout_label: info.space_label.clone(),
            };
            self.session = Some(info);
            self.pending_sampler = None;
            self.last_submitted_axes = None;
            self.fit_progress = None;
            self.axis_commit_in_flight = false;
            return;
        }

        let old_sampler_label = self.sampler_label(&self.accepted_axes.sampler);
        let old_titles = self.current_axis_titles();
        let new_frame_rev = info.frame_revision;
        let new_sampler_label = info
            .samplers
            .iter()
            .find(|s| s.value == info.axes.sampler)
            .map(|s| s.label.clone())
            .unwrap_or_else(|| info.axes.sampler.clone());

        self.phase = TargetPhase::Ready;
        self.fit_progress = info.fit.clone();
        if info.fit.is_none() {
            self.pending_sampler = None;
            self.last_submitted_axes = None;
        }
        self.axis_commit_in_flight = false;
        self.accepted_axes = info.axes.clone();
        self.acknowledged_target_revision =
            self.acknowledged_target_revision.max(info.target_revision);

        for draft in &mut self.pole_drafts {
            draft.acknowledge(new_frame_rev);
        }

        // Update display coordinates from E3.
        if let Some(display) = &info.display {
            self.apply_display_coords(display);
        }

        if is_axis_edit && info.fit.is_none() {
            // §5.6: preserve ND direction of every row; update live row display
            // or lock it if Unavailable/Degenerate.
            let live_idx = self.live_index;
            if let Some(live) = self.directions.get_mut(live_idx) {
                if !live.aimed {
                    live.frame_revision = new_frame_rev;
                    live.sampler_label = new_sampler_label.clone();
                } else {
                    match live.display_coord {
                        DisplayCoord::Available(xyz) => {
                            // Keep original (frame_revision, direction_xyz) untouched!
                            let norm = v_norm(xyz);
                            live.display_xyz = norm;
                            note_transverse_pairs(norm, &mut self.transverse_pairs);
                        }
                        DisplayCoord::Unavailable | DisplayCoord::Degenerate => {
                            if live.locked_titles[0].is_empty() {
                                live.locked_titles = old_titles;
                            }
                            if live.sampler_label.is_empty() {
                                live.sampler_label = old_sampler_label.clone();
                            }
                            let kept_from = live.sampler_label.clone();
                            let row_num = live_idx + 1;
                            if self.directions.len() < MAX_DIRECTIONS {
                                let id = self.next_dir_id;
                                self.next_dir_id += 1;
                                self.directions.push(TargetDirectionRow::new_unaimed(
                                    id,
                                    new_frame_rev,
                                    new_sampler_label.clone(),
                                ));
                                self.live_index = self.directions.len() - 1;
                                self.mix_limit_note = None;
                                self.note = Some(format!(
                                    "Direction {row_num} keeps its {kept_from} axes. Aim a new one in {new_sampler_label}."
                                ));
                            } else {
                                self.mix_limit_note = Some(
                                    "64-direction limit reached; remove a row to aim in these axes"
                                        .to_owned(),
                                );
                                self.note = Some(format!(
                                    "Direction {row_num} keeps its {kept_from} axes. Remove a row to aim in {new_sampler_label}."
                                ));
                            }
                        }
                        DisplayCoord::Zero => {
                            live.frame_revision = new_frame_rev;
                            live.sampler_label = new_sampler_label.clone();
                        }
                    }
                }
            }
        } else if !is_axis_edit {
            // Fresh open: initialize directions from recipe or one unaimed live row.
            self.directions.clear();
            self.note = None;
            self.mix_limit_note = None;
            let titles = self.current_axis_titles();
            if info.recipe.directions.is_empty() {
                self.directions.push(TargetDirectionRow::new_unaimed(
                    1,
                    new_frame_rev,
                    new_sampler_label,
                ));
                self.live_index = 0;
                self.next_dir_id = 2;
            } else {
                let mut max_id = 0u64;
                for spec in &info.recipe.directions {
                    max_id = max_id.max(spec.id);
                    let len = super::math::v_len(spec.direction_xyz);
                    let aimed = len > 1e-8;
                    let norm = if aimed {
                        v_norm(spec.direction_xyz)
                    } else {
                        [0.0; 3]
                    };
                    self.directions.push(TargetDirectionRow {
                        id: spec.id,
                        frame_revision: spec.frame_revision,
                        direction_xyz: norm,
                        display_xyz: norm,
                        display_coord: if aimed {
                            DisplayCoord::Available(norm)
                        } else {
                            DisplayCoord::Zero
                        },
                        aimed,
                        weight: spec.weight,
                        locked_titles: titles.clone(),
                        sampler_label: new_sampler_label.clone(),
                    });
                }
                self.next_dir_id = max_id + 1;
                self.live_index = self.directions.len().saturating_sub(1);
                if let Some(display) = &info.display {
                    self.apply_display_coords(display);
                }
                if let Some(live) = self.directions.get(self.live_index) {
                    if live.aimed {
                        note_transverse_pairs(live.display_xyz, &mut self.transverse_pairs);
                    }
                }
            }
            self.force = if info.recipe.force > 0.0 {
                info.recipe.force.clamp(0.0, MAX_FORCE)
            } else {
                DEFAULT_FORCE
            };
        }

        self.session = Some(info);
    }

    pub fn apply_display_coords(&mut self, display: &TargetDisplay) {
        for (dir_id, coord) in &display.directions {
            if let Some(row) = self.directions.iter_mut().find(|r| r.id == *dir_id) {
                row.display_coord = *coord;
                if let DisplayCoord::Available(xyz) = *coord {
                    row.display_xyz = v_norm(xyz);
                }
            }
        }
    }

    pub fn apply_summary(&mut self, summary: TargetStateSummary) {
        if summary.target_revision < self.acknowledged_target_revision {
            return;
        }
        self.acknowledged_target_revision = summary.target_revision;
        if let Some(display) = &summary.display {
            if display.frame_revision == self.current_frame_revision() {
                self.apply_display_coords(display);
            }
        }
        self.summary = Some(summary);
    }

    pub fn samplers(&self) -> &[SamplerOption] {
        self.session.as_ref().map_or(&[], |s| s.samplers.as_slice())
    }

    pub fn sampler_state(&self, value: &str) -> Option<&SamplerState> {
        self.samplers()
            .iter()
            .find(|s| s.value == value)
            .map(|s| &s.state)
    }

    pub fn reset_view(&mut self) {
        self.cam.yaw = super::math::DEFAULT_YAW_RAD;
        self.cam.pitch = super::math::DEFAULT_PITCH_RAD;
        self.cam.zoom = 1.0;
    }
}

/// Pools & Search workspace state.
#[derive(Clone, Debug)]
pub struct PoolsUiState {
    pub state_revision: u64,
    pub pools: Vec<PoolRow>,
    /// Viewer-side tick state for `from_catalog` pools (the host does not
    /// persist ticks for catalog-derived pools across 1 Hz state refreshes).
    pub catalog_pool_ticks: BTreeSet<String>,
    pub destinations: Vec<String>,
    pub query: String,
    pub add_drawer_open: bool,
    pub rank_by_target: bool,
    pub preview: Option<DiscoveryPreview>,
    pub preview_key: Option<PreviewKey>,
    pub preview_dirty_since: Option<f64>,
    pub pending_start_after_flush: bool,
    pub job: Option<DiscoveryJob>,
    pub cancelling_task_id: Option<String>,
    /// Unscoped newest staged items (up to 24), read-only preview strip.
    /// NEVER merges into Review's listed set (§7.3).
    pub latest_staged: Vec<ReviewItem>,
    pub latest_staged_last_fetch: f64,
    pub latest_staged_last_count: u32,
}

impl Default for PoolsUiState {
    fn default() -> Self {
        Self {
            state_revision: 0,
            pools: Vec::new(),
            catalog_pool_ticks: BTreeSet::new(),
            destinations: Vec::new(),
            query: String::new(),
            add_drawer_open: false,
            rank_by_target: true,
            preview: None,
            preview_key: None,
            preview_dirty_since: None,
            pending_start_after_flush: false,
            job: None,
            cancelling_task_id: None,
            latest_staged: Vec::new(),
            latest_staged_last_fetch: -10.0,
            latest_staged_last_count: 0,
        }
    }
}

impl PoolsUiState {
    pub fn job_running(&self) -> bool {
        self.job.as_ref().is_some_and(|j| !j.finished)
    }

    pub fn is_pool_runnable(&self, row: &PoolRow) -> bool {
        if !row.pool.enabled {
            return false;
        }
        if row.uses_query && self.query.trim().is_empty() {
            return false;
        }
        if let Some(preview) = &self.preview {
            if let Some(pp) = preview
                .pools
                .iter()
                .find(|p| p.pool_id == row.pool.entry.entry_id)
            {
                if pp.disabled_reason.is_some() {
                    return false;
                }
            }
        }
        true
    }

    pub fn pool_disabled_reason<'a>(&'a self, row: &'a PoolRow) -> Option<&'a str> {
        if let Some(preview) = &self.preview {
            if let Some(pp) = preview
                .pools
                .iter()
                .find(|p| p.pool_id == row.pool.entry.entry_id)
            {
                if let Some(reason) = pp.disabled_reason.as_deref() {
                    return Some(reason);
                }
            }
        }
        if row.pool.enabled && row.uses_query && self.query.trim().is_empty() {
            return Some("Enter search terms to use this pool");
        }
        None
    }

    pub fn ticked_pool_ids(&self) -> Vec<String> {
        self.pools
            .iter()
            .filter(|r| r.pool.enabled)
            .map(|r| r.pool.entry.entry_id.clone())
            .collect()
    }

    pub fn runnable_count(&self) -> usize {
        self.pools
            .iter()
            .filter(|r| self.is_pool_runnable(r))
            .count()
    }

    pub fn ticked_count(&self) -> usize {
        self.pools.iter().filter(|r| r.pool.enabled).count()
    }

    pub fn any_ticked_uses_query(&self) -> bool {
        self.pools.iter().any(|r| r.pool.enabled && r.uses_query)
    }

    /// Pool summary sentence in the Pools & Search action bar (§4.2).
    pub fn summary_sentence(&self) -> String {
        if self.pools.is_empty() {
            return "Add a pool to start".to_owned();
        }
        let ticked = self.ticked_count();
        if ticked == 0 {
            return "Enable a pool or add one".to_owned();
        }
        let runnable = self.runnable_count();
        if runnable == 0 {
            return "Enter search terms to use the enabled pools".to_owned();
        }
        if runnable == 1 {
            "1 pool enabled".to_owned()
        } else {
            format!("{runnable} pools enabled")
        }
    }

    /// Whether the Add-pool drawer should be displayed (§7.1: auto-open at 0 pools).
    pub fn drawer_visible(&self) -> bool {
        self.add_drawer_open || self.pools.is_empty()
    }
}

/// Post-failure Review state snapshot required to replay a stored `request_id`
/// safely (H2: replay only when retryable, batch_commit is enabled, and
/// destination + selection + listed digest set are unchanged).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetrySnapshot {
    pub destination_id: String,
    pub selected: BTreeSet<String>,
    pub listed: BTreeSet<String>,
}

/// Review & Preview workspace state.
#[derive(Clone, Debug)]
pub struct ReviewUiState {
    /// Listed set: the items the grid has actually shown (§8.6).
    pub items: Vec<ReviewItem>,
    /// Unseen arrivals waiting behind `N new · Show` chip (§8.6).
    pub new_arrivals: Vec<ReviewItem>,
    /// Total pending count from host `ReviewPage.total` (tab badge / header only).
    pub total_pending: u32,
    pub next_cursor: Option<String>,
    pub loading: bool,
    pub page_in_flight: bool,
    /// True while a multi-page refresh listing is reconciling against existing
    /// `items`: unseen digests on every page route to `new_arrivals` instead of
    /// `items`, and missing digests are dropped only when the final page lands.
    pub refresh_in_progress: bool,
    pub refresh_seen: HashSet<String>,
    pub index_error: Option<String>,
    pub listing_epoch: u64,
    pub order: ReviewOrder,
    pub scope: Option<TargetRunRef>,
    pub hide_near_duplicates: bool,
    pub tile_size: ReviewTileSize,
    pub selected: BTreeSet<String>,
    pub selection_anchor: Option<String>,
    pub focused_digest: Option<String>,
    pub destination_id: Option<String>,
    pub remembered_destinations: BTreeMap<String, String>,
    pub current_catalog_key: String,
    pub discard_armed_until: Option<f64>,
    pub fallback_confirm_until: Option<f64>,
    pub committing: bool,
    pub commit_request_id: Option<String>,
    pub commit_approve: Vec<String>,
    pub commit_reject: Vec<String>,
    pub retry_snapshot: Option<RetrySnapshot>,
    pub failed_digests: BTreeMap<String, String>,
    pub commit_error: Option<String>,
    pub held: Option<HeldDiscardState>,
    pub undo_in_flight: bool,
    pub committed_once: bool,
    pub toast: Option<(String, f64)>,
    pub preview_digest: Option<String>,
    pub last_tile_click: Option<(String, f64)>,
    pub context_menu_digest: Option<String>,
    /// Measured logical width of the Review grid viewport.
    pub grid_width: f32,
    pub grid_height: f32,
    pub grid_scroll_y: f32,
}

impl Default for ReviewUiState {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            new_arrivals: Vec::new(),
            total_pending: 0,
            next_cursor: None,
            loading: false,
            page_in_flight: false,
            refresh_in_progress: false,
            refresh_seen: HashSet::new(),
            index_error: None,
            listing_epoch: 0,
            order: ReviewOrder::BestMatch,
            scope: None,
            hide_near_duplicates: false,
            tile_size: ReviewTileSize::MEDIUM,
            selected: BTreeSet::new(),
            selection_anchor: None,
            focused_digest: None,
            destination_id: None,
            remembered_destinations: BTreeMap::new(),
            current_catalog_key: String::new(),
            discard_armed_until: None,
            fallback_confirm_until: None,
            committing: false,
            commit_request_id: None,
            commit_approve: Vec::new(),
            commit_reject: Vec::new(),
            retry_snapshot: None,
            failed_digests: BTreeMap::new(),
            commit_error: None,
            held: None,
            undo_in_flight: false,
            committed_once: false,
            toast: None,
            preview_digest: None,
            last_tile_click: None,
            context_menu_digest: None,
            grid_width: 0.0,
            grid_height: 0.0,
            grid_scroll_y: 0.0,
        }
    }
}

impl ReviewUiState {
    pub fn is_near_duplicate(item: &ReviewItem, semantic_target: bool) -> bool {
        item.perceptual_duplicate
            || (semantic_target
                && item
                    .score
                    .as_ref()
                    .and_then(|s| s.near_duplicate_cosine)
                    .is_some())
    }

    pub fn is_hidden(
        &self,
        item: &ReviewItem,
        semantic_target: bool,
        floors: ShortSideFloors,
    ) -> bool {
        let floor = floors.floor_for(spatial_api::review_item_is_video(item));
        (self.hide_near_duplicates && Self::is_near_duplicate(item, semantic_target))
            || (floor > 0 && item.width.min(item.height) < floor)
    }

    /// Returns indices into `self.items` in current display order after filtering.
    pub fn visible_indices(&self, semantic_target: bool, floors: ShortSideFloors) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| !self.is_hidden(item, semantic_target, floors))
            .map(|(i, _)| i)
            .collect();
        self.sort_indices(&mut indices, semantic_target);
        indices
    }

    fn sort_indices(&self, indices: &mut [usize], semantic_target: bool) {
        let current_scope = self.scope.as_ref();
        if semantic_target && self.order == ReviewOrder::BestMatch {
            indices.sort_by(|&a, &b| {
                let ia = &self.items[a];
                let ib = &self.items[b];
                let rank_key = |it: &ReviewItem| -> (u8, f64) {
                    match &it.score {
                        Some(score) => {
                            let is_current =
                                current_scope.is_none_or(|scope| scope == &score.target);
                            let bucket = if is_current { 0 } else { 1 };
                            (bucket, -score.match_score)
                        }
                        None => (2, 0.0),
                    }
                };
                let (ba, sa) = rank_key(ia);
                let (bb, sb) = rank_key(ib);
                ba.cmp(&bb)
                    .then_with(|| sa.total_cmp(&sb))
                    .then_with(|| ia.digest.cmp(&ib.digest))
            });
        } else {
            indices.sort_by(|&a, &b| {
                let ia = &self.items[a];
                let ib = &self.items[b];
                ib.staged_seq
                    .cmp(&ia.staged_seq)
                    .then_with(|| ia.digest.cmp(&ib.digest))
            });
        }
    }

    pub fn counts(
        &self,
        semantic_target: bool,
        floors: ShortSideFloors,
    ) -> super::math::ReviewCounts {
        let mut selected = 0usize;
        let mut selected_hidden = 0usize;
        let mut discard_hidden = 0usize;
        for item in &self.items {
            let is_sel = self.selected.contains(&item.digest);
            if is_sel {
                selected += 1;
            }
            if self.is_hidden(item, semantic_target, floors) {
                if is_sel {
                    selected_hidden += 1;
                } else {
                    discard_hidden += 1;
                }
            }
        }
        super::math::ReviewCounts {
            total: self.items.len(),
            selected,
            selected_hidden,
            discard_hidden,
        }
    }

    pub fn toggle_select(&mut self, digest: &str) {
        if !self.selected.remove(digest) {
            self.selected.insert(digest.to_owned());
        }
    }

    pub fn select_all_visible(&mut self, semantic_target: bool, floors: ShortSideFloors) {
        self.last_tile_click = None;
        for idx in self.visible_indices(semantic_target, floors) {
            self.selected.insert(self.items[idx].digest.clone());
        }
    }

    pub fn clear_selection(&mut self) {
        self.last_tile_click = None;
        self.selected.clear();
    }

    pub fn select_range_to(
        &mut self,
        target_digest: &str,
        semantic_target: bool,
        floors: ShortSideFloors,
    ) {
        let Some(anchor) = self.selection_anchor.clone() else {
            self.toggle_select(target_digest);
            self.selection_anchor = Some(target_digest.to_owned());
            return;
        };
        let vis = self.visible_indices(semantic_target, floors);
        let a = vis.iter().position(|&i| self.items[i].digest == anchor);
        let b = vis
            .iter()
            .position(|&i| self.items[i].digest == target_digest);
        if let (Some(a), Some(b)) = (a, b) {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            for &idx in &vis[lo..=hi] {
                self.selected.insert(self.items[idx].digest.clone());
            }
        } else {
            self.toggle_select(target_digest);
        }
        self.selection_anchor = Some(target_digest.to_owned());
    }

    pub fn listed_digests(&self) -> Vec<String> {
        self.items.iter().map(|i| i.digest.clone()).collect()
    }

    pub fn merge_new_arrivals(&mut self) {
        let arrivals = std::mem::take(&mut self.new_arrivals);
        if self.refresh_in_progress {
            for item in &arrivals {
                self.refresh_seen.insert(item.digest.clone());
            }
        }
        self.items = merge_restored_by_key(std::mem::take(&mut self.items), arrivals, |item| {
            item.digest.clone()
        });
    }

    /// True ONLY when replaying the stored batch `request_id` is safe:
    /// (a) at least one failure was retryable (`retry_snapshot` is set),
    /// (b) `offer.batch_commit` is true, and
    /// (c) destination, selection, and listed digest set are unchanged since the failure.
    pub fn can_replay_retry(&self, batch_commit: bool, destination: Option<&str>) -> bool {
        if !batch_commit || self.failed_digests.is_empty() || self.commit_request_id.is_none() {
            return false;
        }
        let Some(snap) = &self.retry_snapshot else {
            return false;
        };
        let Some(dest) = destination else {
            return false;
        };
        if snap.destination_id != dest || self.selected != snap.selected {
            return false;
        }
        let current_listed: BTreeSet<String> =
            self.items.iter().map(|i| i.digest.clone()).collect();
        current_listed == snap.listed
    }

    /// Clears stored idempotent retry metadata so the next Save issues a fresh commit.
    pub fn clear_retry_state(&mut self) {
        self.commit_request_id = None;
        self.commit_approve.clear();
        self.commit_reject.clear();
        self.retry_snapshot = None;
    }

    /// Applies a page reply tagged with `(epoch, scope, order)`. Drops stale replies (§8.6).
    pub fn apply_review_page(
        &mut self,
        epoch: u64,
        scope: Option<TargetRunRef>,
        order: ReviewOrder,
        reset: bool,
        page: ReviewPage,
    ) {
        if epoch != self.listing_epoch || scope != self.scope || order != self.order {
            return;
        }
        self.loading = false;
        self.page_in_flight = false;
        self.index_error = None;
        self.total_pending = page.total;
        self.next_cursor = page.next_cursor;

        if reset && self.items.is_empty() {
            // Initial load: populate listed set directly.
            self.refresh_in_progress = false;
            self.refresh_seen.clear();
            self.items = page.items;
            return;
        }

        if reset || self.refresh_in_progress {
            // §8.6: Refresh / re-sort keeps the listed set across ALL pages of
            // a multi-page refresh, updates scores and order in place, routes
            // unseen digests to `new_arrivals` instead of `items`, and drops
            // vanished items only when the final refresh page completes.
            if reset {
                self.refresh_in_progress = true;
                self.refresh_seen.clear();
            }
            let existing: HashSet<String> = self.items.iter().map(|i| i.digest.clone()).collect();
            let mut updated_by_digest: HashMap<String, ReviewItem> = HashMap::new();
            let mut arrivals: Vec<ReviewItem> = Vec::new();
            for item in page.items {
                if existing.contains(&item.digest) {
                    self.refresh_seen.insert(item.digest.clone());
                    updated_by_digest.insert(item.digest.clone(), item);
                } else {
                    arrivals.push(item);
                }
            }
            for item in &mut self.items {
                if let Some(updated) = updated_by_digest.remove(&item.digest) {
                    *item = updated;
                }
            }
            if self.next_cursor.is_none() {
                let seen = std::mem::take(&mut self.refresh_seen);
                self.refresh_in_progress = false;
                self.items.retain(|i| seen.contains(&i.digest));
                self.selected.retain(|d| seen.contains(d));
            }
            arrivals.sort_by_key(|a| std::cmp::Reverse(a.staged_seq));
            self.new_arrivals =
                merge_restored_by_key(std::mem::take(&mut self.new_arrivals), arrivals, |i| {
                    i.digest.clone()
                });
            return;
        }

        // Subsequent page append (pagination during initial load): add new items to listed set without duplicates.
        self.items = merge_restored_by_key(std::mem::take(&mut self.items), page.items, |i| {
            i.digest.clone()
        });
    }

    pub fn apply_commit_result(
        &mut self,
        result: CommitResult,
        destination_id: &str,
        now_secs: f64,
    ) {
        self.committing = false;
        self.discard_armed_until = None;
        self.fallback_confirm_until = None;
        let saved_digests: HashSet<String> = result
            .saved
            .iter()
            .map(|d| d.digest.clone())
            .chain(
                result
                    .skipped
                    .iter()
                    .filter(|s| {
                        matches!(s.reason, spatial_api::CommitSkipReason::AlreadySaved { .. })
                    })
                    .map(|s| s.digest.clone()),
            )
            .collect();

        if !result.failed.is_empty() {
            // Partial failure (§8.5): saved tiles leave; failed tiles stay selected with error pill.
            // Nothing was discarded.
            self.items.retain(|i| !saved_digests.contains(&i.digest));
            self.total_pending = self
                .total_pending
                .saturating_sub(saved_digests.len() as u32);
            for d in &saved_digests {
                self.selected.remove(d);
                self.failed_digests.remove(d);
            }
            self.failed_digests.clear();
            let any_retryable = result.failed.iter().any(|f| f.retryable);
            for fail in &result.failed {
                self.failed_digests
                    .insert(fail.digest.clone(), fail.error.clone());
                self.selected.insert(fail.digest.clone());
            }
            self.commit_error = Some(format!(
                "{} could not be saved. Nothing was discarded.",
                result.failed.len()
            ));
            // Keep `commit_request_id` ONLY when at least one failure is retryable;
            // snapshot post-failure state so any edit clears replay and starts a fresh commit.
            if any_retryable && self.commit_request_id.is_some() {
                self.retry_snapshot = Some(RetrySnapshot {
                    destination_id: destination_id.to_owned(),
                    selected: self.selected.clone(),
                    listed: self.items.iter().map(|i| i.digest.clone()).collect(),
                });
            } else {
                self.clear_retry_state();
            }
            return;
        }

        // Full success: remove saved + discarded + skipped(Missing/AlreadySaved) from listed.
        let gone: HashSet<String> = saved_digests
            .iter()
            .cloned()
            .chain(result.discarded.iter().cloned())
            .chain(result.skipped.iter().map(|s| s.digest.clone()))
            .collect();
        self.items.retain(|i| !gone.contains(&i.digest));
        self.selected.retain(|d| !gone.contains(d));
        self.total_pending = self.total_pending.saturating_sub(gone.len() as u32);
        self.failed_digests.clear();
        self.commit_error = None;
        self.clear_retry_state();
        self.committed_once = true;
        self.preview_digest = None;

        let saved_count = result.saved.len() as u32;
        let discarded_count = result.discarded.len() as u32;
        if let Some(token) = result.undo_token {
            if discarded_count > 0 {
                self.held = Some(HeldDiscardState {
                    undo_token: token,
                    saved: saved_count,
                    destination_id: destination_id.to_owned(),
                    discarded: discarded_count,
                    remaining_ms: result.remaining_ms.unwrap_or(DEFAULT_COMMIT_GRACE_MS),
                    synced_at_secs: now_secs,
                });
                return;
            }
        }
        self.held = None;
        if saved_count > 0 {
            let leaf = destination_leaf(destination_id);
            self.toast = Some((format!("Saved {saved_count} to {leaf}/"), now_secs + 3.0));
        }
    }

    pub fn apply_undo_restored(
        &mut self,
        restored_items: Vec<ReviewItem>,
        expired: bool,
        now_secs: f64,
    ) {
        self.undo_in_flight = false;
        self.held = None;
        if expired {
            self.toast = Some(("Discard is final".to_owned(), now_secs + 3.0));
            return;
        }
        // Merge restored items by digest, unselected, preserving any merged arrivals & selections (§8.5).
        if self.refresh_in_progress {
            for item in &restored_items {
                self.refresh_seen.insert(item.digest.clone());
            }
        }
        let prev_len = self.items.len();
        self.items = merge_restored_by_key(std::mem::take(&mut self.items), restored_items, |i| {
            i.digest.clone()
        });
        let restored_added = self.items.len().saturating_sub(prev_len) as u32;
        self.total_pending = self.total_pending.saturating_add(restored_added);
    }

    pub fn build_commit_payload(&self, save_selected: bool) -> super::math::CommitLists {
        commit_payload(&self.listed_digests(), &self.selected, save_selected)
    }

    pub fn selected_destination(&self, destinations: &[String]) -> Option<String> {
        if let Some(dest) = &self.destination_id {
            if destinations.contains(dest) {
                return Some(dest.clone());
            }
        }
        if let Some(remembered) = self.remembered_destinations.get(&self.current_catalog_key) {
            if destinations.contains(remembered) {
                return Some(remembered.clone());
            }
        }
        destinations.first().cloned()
    }
}

pub fn destination_leaf(path: &str) -> &str {
    path.trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
}

/// Formats a scene `point_key` (such as `local:0:harbor-dusk.png` or a path)
/// into a human-friendly filename for chips and footers.
pub fn point_key_display_name(key: &str) -> &str {
    let leaf = destination_leaf(key);
    let mut parts = leaf.splitn(3, ':');
    if let (Some(scheme), Some(idx), Some(rest)) = (parts.next(), parts.next(), parts.next()) {
        if !scheme.is_empty()
            && !idx.is_empty()
            && idx.bytes().all(|b| b.is_ascii_digit())
            && !rest.is_empty()
        {
            return destination_leaf(rest);
        }
    }
    leaf
}

/// UI → viewer command queue drained by `spatial_viewer` (§11.3).
#[derive(Clone, Debug, PartialEq)]
pub enum DiscoveryUiAction {
    OpenTarget {
        request_seq: u64,
        point_key: String,
        space: Option<String>,
    },
    CloseTarget {
        target_id: String,
    },
    UpdateTargetAxes {
        request_seq: u64,
        target_id: String,
        frame_revision: u64,
        axes: TargetAxes,
    },
    PollTargetFit {
        target_id: String,
        fit_id: String,
    },
    SetTarget {
        target_id: String,
        revision: u64,
        directions: Vec<TargetDirectionSpec>,
        force: f64,
    },
    UseSelectedAsSeed,
    SwitchToImageSpace {
        request_seq: u64,
        point_key: String,
        space_id: String,
    },
    ReopenTarget {
        request_seq: u64,
        point_key: String,
        axes: TargetAxes,
        live_direction: Option<[f64; 3]>,
        force: f64,
    },
    SavePools {
        revision: u64,
        pools: Vec<CrawlPool>,
        remove_id: Option<String>,
    },
    RequestPreview {
        pool_ids: Vec<String>,
        query: String,
        target: Option<TargetRunRef>,
    },
    StartSearch {
        preview_id: String,
        request_id: String,
    },
    CancelSearch {
        task_id: String,
    },
    FetchReviewPage {
        epoch: u64,
        cursor: Option<String>,
        order: ReviewOrder,
        scope: Option<TargetRunRef>,
        reset: bool,
    },
    FetchLatestStaged,
    CommitBatch {
        request_id: String,
        destination_id: String,
        approve: Vec<String>,
        reject: Vec<String>,
        grace_ms: u64,
    },
    CommitFallback {
        request_id: String,
        destination_id: String,
        approve: Vec<String>,
        reject: Vec<String>,
    },
    UndoDiscard {
        undo_token: String,
    },
    RequestThumbnails {
        requests: Vec<(String, u32)>,
    },
    RequestOriginal {
        digest: String,
    },
    OpenInDefaultApp {
        digest: String,
    },
    OpenSourcePage {
        url: String,
    },
    CopySourceUrl {
        url: String,
    },
    TargetViewport {
        logical_size: Vec2,
        scale_factor: f32,
    },
    RefreshState,
}

/// Right-click context menu commands for a Review tile (§8.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscoverTileCommand {
    ToggleSelect(String),
    Preview(String),
    OpenInDefaultApp(String),
    OpenSourcePage(String),
    CopySourceUrl(String),
}

/// Shared handle & metadata for the 3D Target viewport render target, written by
/// `spatial_viewer::target_viewport` and read by `discovery_panel::target`.
#[derive(Resource, Default, Clone, Debug)]
pub struct TargetViewportTexture {
    pub handle: Option<Handle<Image>>,
    pub seed_texture: Option<Handle<Image>>,
    pub seed_aspect: f32,
    pub logical_size: Vec2,
    pub scale_factor: f32,
    pub active: bool,
    /// Map of neighbor `point_key` -> display filename from the viewer's scene.
    pub neighbor_names: HashMap<String, String>,
}

/// Shared texture cache for Review thumbnails, Latest staged strip, and Preview originals.
#[derive(Resource, Default, Clone, Debug)]
pub struct PreviewTextureBank {
    pub thumbnails: HashMap<(String, u32), Handle<Image>>,
    pub originals: HashMap<String, Handle<Image>>,
    /// Unpadded source pixel dimensions keyed by GPU `Image` asset id so
    /// `RenderAssetUsages::RENDER_WORLD` textures keep their exact natural
    /// aspect ratio and resolution metadata after upload.
    pub image_sizes: HashMap<AssetId<Image>, UVec2>,
    pub failed_thumbnails: HashSet<(String, u32)>,
    pub original_status: HashMap<String, OriginalLoadStatus>,
}

impl PreviewTextureBank {
    /// Returns the exact cached thumbnail bucket that `best_thumbnail_for`
    /// currently displays for `digest`, or `None` when an original is loaded or
    /// no thumbnail is cached. Shared between rendering and LRU eviction pinning.
    pub fn displayed_thumbnail_bucket(&self, digest: &str) -> Option<u32> {
        if self.originals.contains_key(digest) {
            return None;
        }
        self.thumbnails
            .keys()
            .filter(|(item, _)| item == digest)
            .map(|(_, side)| *side)
            .max()
    }

    /// Returns `(handle, needs_upgrade)` for a UI tile wanting at least
    /// `min_bucket` pixels on the long side. Prefers an already-loaded full
    /// original, then the highest cached thumbnail `>= min_bucket` (no fetch
    /// needed because mipmaps cover smaller sizes cleanly), then the highest
    /// smaller cached thumbnail while requesting `min_bucket`.
    pub fn best_thumbnail_for(
        &self,
        digest: &str,
        min_bucket: u32,
    ) -> (Option<Handle<Image>>, bool) {
        if let Some(orig) = self.originals.get(digest) {
            return (Some(orig.clone()), false);
        }
        if let Some(best_side) = self.displayed_thumbnail_bucket(digest) {
            let handle = self
                .thumbnails
                .get(&(digest.to_owned(), best_side))
                .cloned();
            (handle, best_side < min_bucket)
        } else {
            (None, true)
        }
    }

    /// Returns `(handle, is_original)` preferring a loaded full-resolution
    /// original and otherwise the highest-resolution cached thumbnail.
    pub fn best_available_for(&self, digest: &str) -> Option<(Handle<Image>, bool)> {
        if let Some(orig) = self.originals.get(digest) {
            return Some((orig.clone(), true));
        }
        self.thumbnails
            .iter()
            .filter(|((item, _), _)| item == digest)
            .max_by_key(|((_, side), _)| *side)
            .map(|(_, handle)| (handle.clone(), false))
    }

    /// Returns true if a thumbnail at or above `min_bucket` (or the full
    /// original) is already cached for `digest`.
    pub fn has_at_least(&self, digest: &str, min_bucket: u32) -> bool {
        self.originals.contains_key(digest)
            || self
                .thumbnails
                .keys()
                .any(|(item, side)| item == digest && *side >= min_bucket)
    }

    /// Records the natural pixel dimensions for `handle`.
    pub fn record_size(&mut self, handle: &Handle<Image>, size: UVec2) {
        if size.x > 0 && size.y > 0 {
            self.image_sizes.insert(handle.id(), size);
        }
    }

    /// Removes size metadata for `handle` when no longer referenced by the bank.
    pub fn prune_unreferenced_size(&mut self, id: AssetId<Image>) {
        let still_referenced = self.thumbnails.values().any(|h| h.id() == id)
            || self.originals.values().any(|h| h.id() == id);
        if !still_referenced {
            self.image_sizes.remove(&id);
        }
    }
}

/// Live viewer flag: Discover UI renders through an offscreen UI camera and is
/// shown on the world gallery billboard instead of the pause overlay.
#[derive(Resource, Clone, Debug, Default)]
pub struct DiscoverInWorld {
    pub enabled: bool,
    pub camera: Option<Entity>,
    pub image: Option<Handle<Image>>,
    /// UI root that carries the Discover panel and floating UI while in world.
    pub root: Option<Entity>,
    /// Logical size of the offscreen UI texture, also the billboard's content.
    pub size: UVec2,
    /// Physical-to-logical pixel density of the offscreen Discover UI target
    /// (`>= 1.0`, defaults to `1.0` when unset).
    pub scale_factor: f32,
}

impl DiscoverInWorld {
    pub fn effective_scale_factor(&self) -> f32 {
        if self.scale_factor.is_finite() && self.scale_factor >= 1.0 {
            self.scale_factor
        } else {
            1.0
        }
    }
}

/// Pointer mapped onto the in-world Discover billboard, in UI logical pixels.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct DiscoverUiPointer {
    /// UI cursor mapped from the gallery billboard UV, when the ray hits it.
    pub cursor: Option<Vec2>,
    /// Whether this frame's pointer belongs to the in-world Discover UI.
    pub over_ui: bool,
    /// Whether the pointer is hovering the gallery's drag handle bar.
    pub over_bar: bool,
    /// The pointer is over a world card's icon and owns the click itself.
    pub ui_click: bool,
    /// The UI node held by the current press across frames.
    pub pressed: Option<Entity>,
}

/// Commands that spawn, place, or retire Discover images in the 3D world.
#[derive(Clone, Debug, PartialEq)]
pub enum DiscoverWorldCommand {
    Minimize {
        digest: String,
        tile_rect: Rect,
    },
    SpawnBillboard {
        digest: String,
        tile_rect: Rect,
        bucket: u32,
    },
}

/// Main Discover modal state resource.
#[derive(Resource)]
pub struct Panel {
    pub offer: DiscoveryOffer,
    pub pending: usize,
    pub seed_point_key: Option<String>,
    pub workspace: DiscoveryWorkspace,
    pub target: TargetUiState,
    pub pools: PoolsUiState,
    pub review: ReviewUiState,
    /// One shared image/video short-side pair for every saved pool and Review.
    pub short_sides: ShortSideFloors,
    pub scene_selection: SceneSeedSelection,
    pub compact: bool,
    pub was_open: bool,
    pub next_request_seq: u64,
    pub next_target_open_seq: u64,
    pub actions: VecDeque<DiscoveryUiAction>,
    /// Digests currently spawned as world cards.
    pub world_cards: BTreeSet<String>,
    /// Viewer-side world commands drained by the Discover world plugin.
    pub world_commands: VecDeque<DiscoverWorldCommand>,
    /// Preserves the Target tab disabled while provider is temporarily offline (§9).
    pub target_tab_latched_during_open: bool,
    /// Tracks whether the preview's read-only Source field currently has focus.
    pub preview_source_focused: bool,
    /// Last `(offer_revision, pending_count)` applied from the live catalog stream
    /// so local post-commit pending updates aren't briefly overwritten before the
    /// stream emits its next update.
    pub last_stream_pending: Option<(u64, usize)>,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            offer: DiscoveryOffer::default(),
            pending: 0,
            seed_point_key: None,
            workspace: DiscoveryWorkspace::Pools,
            target: TargetUiState::default(),
            pools: PoolsUiState::default(),
            review: ReviewUiState::default(),
            short_sides: ShortSideFloors::default(),
            scene_selection: SceneSeedSelection::default(),
            compact: false,
            was_open: false,
            next_request_seq: 1,
            next_target_open_seq: 1,
            actions: VecDeque::new(),
            world_cards: BTreeSet::new(),
            world_commands: VecDeque::new(),
            target_tab_latched_during_open: false,
            preview_source_focused: false,
            last_stream_pending: None,
        }
    }
}

impl Panel {
    pub fn available(&self) -> bool {
        !self.offer.crawlers.is_empty()
    }

    /// Changes the one shared short-side pair: writes both floors onto every
    /// saved pool, drops any preview made with the old floors, and saves the
    /// pools so the next crawl uses them.
    pub fn change_shared_short_sides(&mut self, floors: ShortSideFloors, now: f64) {
        self.short_sides = floors;
        apply_shared_short_sides(&mut self.pools.pools, floors);
        self.pools.preview = None;
        self.pools.preview_key = None;
        self.pools.preview_dirty_since = Some(now);
        let saved: Vec<CrawlPool> = self
            .pools
            .pools
            .iter()
            .filter(|row| !row.from_catalog)
            .map(|row| row.pool.clone())
            .collect();
        if !saved.is_empty() {
            let revision = self.pools.state_revision;
            self.push_action(DiscoveryUiAction::SavePools {
                revision,
                pools: saved,
                remove_id: None,
            });
        }
    }

    /// Existing saved pools keep their stored floors; the shared pair follows
    /// them. A pool without a stored video floor defaults to 480 px.
    pub fn sync_shared_short_sides_from_pools(&mut self) {
        if self.pools.pools.iter().any(|row| !row.from_catalog) {
            self.short_sides = ShortSideFloors {
                image: shared_pool_min_short_side(&self.pools.pools),
                video: shared_pool_min_video_short_side(&self.pools.pools),
            };
        }
    }

    pub fn can_target(&self, eligible: bool) -> bool {
        self.available() && self.offer.semantic_target && eligible
    }

    pub fn show_target_tab(&self) -> bool {
        self.offer.semantic_target || self.target_tab_latched_during_open
    }

    pub fn semantic_active(&self) -> bool {
        self.offer.semantic_target
    }

    /// Visible tab list in order (§9).
    pub fn visible_workspaces(&self) -> Vec<DiscoveryWorkspace> {
        if self.show_target_tab() {
            vec![
                DiscoveryWorkspace::Target,
                DiscoveryWorkspace::Pools,
                DiscoveryWorkspace::Review,
            ]
        } else {
            vec![DiscoveryWorkspace::Pools, DiscoveryWorkspace::Review]
        }
    }

    pub fn next_request_id(&mut self, prefix: &str) -> String {
        let seq = self.next_request_seq;
        self.next_request_seq += 1;
        format!("{prefix}-{seq}")
    }

    pub fn next_target_open_seq(&mut self) -> u64 {
        let seq = self.next_target_open_seq;
        self.next_target_open_seq += 1;
        self.target.open_request_seq = seq;
        seq
    }

    pub fn push_action(&mut self, action: DiscoveryUiAction) {
        self.actions.push_back(action);
    }

    pub fn drain_actions(&mut self) -> Vec<DiscoveryUiAction> {
        self.actions.drain(..).collect()
    }

    /// Opens the modal seeded on `point_key` (`Find similar images…`, §2).
    pub fn open_target(&mut self, point_key: String) {
        self.open_target_named(point_key, None);
    }

    /// Opens the modal seeded on `point_key`, preferring an explicit scene
    /// display filename when available.
    pub fn open_target_named(&mut self, point_key: String, explicit_name: Option<String>) {
        let replacing_seed = self.target.seed_key.as_deref() != Some(point_key.as_str());
        self.seed_point_key = Some(point_key.clone());
        self.workspace = DiscoveryWorkspace::Target;
        self.review.preview_digest = None;
        if self.offer.semantic_target {
            self.target_tab_latched_during_open = true;
        }
        if replacing_seed {
            if let Some(old_id) = self.target.session.as_ref().map(|s| s.target_id.clone()) {
                self.push_action(DiscoveryUiAction::CloseTarget { target_id: old_id });
            }
            let display_name = explicit_name
                .filter(|n| !n.is_empty())
                .or_else(|| {
                    (self.scene_selection.point_key.as_deref() == Some(&point_key)
                        && !self.scene_selection.display_name.is_empty())
                    .then(|| self.scene_selection.display_name.clone())
                })
                .unwrap_or_else(|| point_key_display_name(&point_key).to_owned());
            let req_seq = self.next_target_open_seq;
            self.next_target_open_seq += 1;
            self.target = TargetUiState {
                phase: TargetPhase::Opening,
                seed_key: Some(point_key.clone()),
                seed_name: display_name,
                open_request_seq: req_seq,
                ..TargetUiState::default()
            };
            self.push_action(DiscoveryUiAction::OpenTarget {
                request_seq: req_seq,
                point_key,
                space: None,
            });
        }
        self.push_action(DiscoveryUiAction::RefreshState);
    }

    /// Opens the modal via `Discover images…` (§2): Review if waiting and not
    /// running, otherwise Pools & Search. Preserves any surviving state.
    pub fn open_plain(&mut self) {
        self.review.preview_digest = None;
        if self.offer.semantic_target {
            self.target_tab_latched_during_open = true;
        }
        self.workspace = if self.effective_pending_count() > 0 && !self.pools.job_running() {
            DiscoveryWorkspace::Review
        } else {
            DiscoveryWorkspace::Pools
        };
        self.push_action(DiscoveryUiAction::RefreshState);
    }

    /// Total pending count shown on the Review tab badge & `Review N →` (§4.2, §8.6).
    pub fn effective_pending_count(&self) -> usize {
        let listed_plus_new = self.review.items.len() + self.review.new_arrivals.len();
        (self.review.total_pending as usize)
            .max(self.pending)
            .max(listed_plus_new)
    }

    /// Whether the Target 3D viewport is actively visible and seeded.
    pub fn is_target_viewport_live(&self) -> bool {
        self.workspace == DiscoveryWorkspace::Target
            && self.show_target_tab()
            && self.target.is_seeded_ready_view()
    }

    /// Whether the Target controls are ready to be used as ranking target in Pools.
    pub fn target_usable_for_search(&self) -> bool {
        self.offer.semantic_target && self.target.is_ready_to_search()
    }

    /// Synchronizes `DiscoveryState` received from host.
    pub fn apply_discovery_state(&mut self, state: DiscoveryState, now_secs: f64) {
        // Sync viewer-side ticks for `from_catalog` pools before replacing the list.
        for existing in &self.pools.pools {
            if existing.from_catalog {
                if existing.pool.enabled {
                    self.pools
                        .catalog_pool_ticks
                        .insert(existing.pool.entry.entry_id.clone());
                } else {
                    self.pools
                        .catalog_pool_ticks
                        .remove(&existing.pool.entry.entry_id);
                }
            }
        }
        let incoming_catalog_ids: HashSet<&str> = state
            .pools
            .iter()
            .filter(|r| r.from_catalog)
            .map(|r| r.pool.entry.entry_id.as_str())
            .collect();
        self.pools
            .catalog_pool_ticks
            .retain(|id| incoming_catalog_ids.contains(id.as_str()));

        self.pools.state_revision = state.revision;
        self.pools.pools = state.pools;
        for row in &mut self.pools.pools {
            if row.from_catalog
                && self
                    .pools
                    .catalog_pool_ticks
                    .contains(&row.pool.entry.entry_id)
            {
                row.pool.enabled = true;
            }
        }
        self.sync_shared_short_sides_from_pools();
        self.pools.destinations = state.destinations;
        if self.review.destination_id.is_none() {
            self.review.destination_id = self.review.selected_destination(&self.pools.destinations);
        }
        self.pools.job = state.jobs.into_iter().last();
        if let Some(job) = &self.pools.job {
            if job.finished
                && self.pools.cancelling_task_id.as_deref() == Some(job.task_id.as_str())
            {
                self.pools.cancelling_task_id = None;
            }
        }
        if let Some(held) = state.held {
            if held.remaining_ms > 0 {
                self.review.held = Some(HeldDiscardState::from_api(held, now_secs));
            } else {
                self.review.held = None;
            }
        } else if !self.review.undo_in_flight {
            self.review.held = None;
        }
    }

    /// Queues a `SetTarget` update with monotonically incremented revision (§5.7).
    pub fn emit_target_set(&mut self) {
        let Some(target_id) = self.target.session.as_ref().map(|s| s.target_id.clone()) else {
            return;
        };
        self.target.target_revision += 1;
        let revision = self.target.target_revision;
        let directions = self.target.current_direction_specs();
        let force = self.target.force;
        self.target.target_set_in_flight = true;
        self.push_action(DiscoveryUiAction::SetTarget {
            target_id,
            revision,
            directions,
            force,
        });
    }

    /// Triggers a review listing reload (incrementing `listing_epoch`, §8.6).
    pub fn request_review_reload(&mut self, reset: bool) {
        if reset {
            self.review.listing_epoch += 1;
            self.review.next_cursor = None;
            self.review.refresh_in_progress = false;
            self.review.refresh_seen.clear();
            self.review.scope = if self.offer.semantic_target {
                self.target.current_run_ref()
            } else {
                None
            };
            if !self.offer.semantic_target {
                self.review.order = ReviewOrder::Newest;
            }
        }
        self.review.page_in_flight = true;
        if self.review.items.is_empty() {
            self.review.loading = true;
        }
        let action = DiscoveryUiAction::FetchReviewPage {
            epoch: self.review.listing_epoch,
            cursor: if reset {
                None
            } else {
                self.review.next_cursor.clone()
            },
            order: self.review.order,
            scope: self.review.scope.clone(),
            reset,
        };
        self.push_action(action);
    }

    /// Dismisses the in-modal preview if open (used by Escape chain in `toggle_pause_menu`, §11.3).
    /// Returns `true` if the preview was open and handled the Escape.
    pub fn dismiss_preview_on_escape(&mut self) -> bool {
        if self.review.preview_digest.is_some() {
            self.preview_source_focused = false;
            self.review.preview_digest = None;
            true
        } else {
            false
        }
    }

    pub fn preview_open(&self) -> bool {
        self.review.preview_digest.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_session(
        sampler: &str,
        frame_rev: u64,
        display: Option<TargetDisplay>,
    ) -> TargetSessionInfo {
        TargetSessionInfo {
            target_id: "t1".into(),
            frame_revision: frame_rev,
            target_revision: 1,
            axes: TargetAxes {
                sampler: sampler.into(),
                titles: [
                    format!("{sampler} 1"),
                    format!("{sampler} 2"),
                    format!("{sampler} 3"),
                ],
                ..default()
            },
            mean_neighbor_angle: 0.22,
            space_label: "Image space".into(),
            switch_to_image_space: None,
            neighbors: Vec::new(),
            recipe: default(),
            samplers: vec![
                SamplerOption {
                    value: "tsne".into(),
                    label: "t-SNE".into(),
                    state: SamplerState::Ready,
                },
                SamplerOption {
                    value: "umap".into(),
                    label: "UMAP".into(),
                    state: SamplerState::Ready,
                },
                SamplerOption {
                    value: "pacmap".into(),
                    label: "PaCMAP".into(),
                    state: SamplerState::Ready,
                },
            ],
            fit: None,
            display,
        }
    }

    #[test]
    fn mix_add_remove_make_live_and_axis_edit_rules() {
        let mut target = TargetUiState {
            seed_key: Some("img1".into()),
            ..Default::default()
        };
        target.apply_session_info(sample_session("tsne", 1, None), false);
        assert!(target.set_live_direction([0.62, 0.35, 0.70]));
        assert_eq!(target.directions.len(), 1);
        assert_eq!(target.directions[0].frame_revision, 1);

        // Add direction -> appends unaimed live row; removing live promotes row 0 back!
        assert!(target.add_direction());
        assert_eq!(target.directions.len(), 2);
        assert_eq!(target.live_index, 1);
        assert!(!target.directions[1].aimed);
        assert!(target.remove_direction(1));
        assert_eq!(target.directions.len(), 1);
        assert_eq!(target.live_index, 0);
        assert!(target.directions[0].aimed);

        // Add direction, aim it, then click locked row 0 -> row 0 becomes live while
        // preserving its original (frame_revision, direction_xyz).
        assert!(target.add_direction());
        assert!(target.set_live_direction([0.0, 1.0, 0.0]));
        let row0_dir = target.directions[0].direction_xyz;
        assert!(target.make_live(0));
        assert_eq!(target.live_index, 0);
        assert_eq!(target.directions[0].direction_xyz, row0_dir);
        assert_eq!(target.directions[0].frame_revision, 1);
        assert!(target.directions[1].aimed);

        // Axis edit with Available display moves display_xyz while keeping original scoring tuple!
        let umap_disp = TargetDisplay {
            frame_revision: 2,
            target_revision: 1,
            resultant: DisplayCoord::Available([0.0, 0.0, 1.0]),
            directions: vec![
                (
                    target.directions[0].id,
                    DisplayCoord::Available([0.0, 0.0, 1.0]),
                ),
                (
                    target.directions[1].id,
                    DisplayCoord::Available([1.0, 0.0, 0.0]),
                ),
            ],
        };
        target.apply_session_info(sample_session("umap", 2, Some(umap_disp)), true);
        assert_eq!(target.live_index, 0);
        assert_eq!(target.directions[0].frame_revision, 1);
        assert_eq!(target.directions[0].direction_xyz, row0_dir);
        assert_eq!(target.directions[0].display_xyz, [0.0, 0.0, 1.0]);

        // Axis edit with Unavailable display locks live row on original axes and starts new unaimed live row.
        let pacmap_disp = TargetDisplay {
            frame_revision: 3,
            target_revision: 1,
            resultant: DisplayCoord::Unavailable,
            directions: vec![
                (target.directions[0].id, DisplayCoord::Unavailable),
                (target.directions[1].id, DisplayCoord::Unavailable),
            ],
        };
        target.apply_session_info(sample_session("pacmap", 3, Some(pacmap_disp)), true);
        assert_eq!(target.directions.len(), 3);
        assert_eq!(target.live_index, 2);
        assert!(!target.directions[2].aimed);
        assert!(target
            .note
            .as_deref()
            .is_some_and(|n| n.contains("keeps its")));

        // Clicking Unavailable locked row refuses and explains in action bar note.
        assert!(!target.make_live(0));
        assert!(target
            .note
            .as_deref()
            .is_some_and(|n| n.contains("locked to its")));
    }

    #[test]
    fn axis_edit_at_64_slots_does_not_add_65th_row() {
        let mut target = TargetUiState {
            seed_key: Some("img1".into()),
            ..Default::default()
        };
        target.apply_session_info(sample_session("tsne", 1, None), false);
        assert!(target.set_live_direction([1.0, 0.0, 0.0]));
        for _ in 1..MAX_DIRECTIONS {
            assert!(target.add_direction());
            assert!(target.set_live_direction([0.0, 1.0, 0.0]));
        }
        assert_eq!(target.directions.len(), MAX_DIRECTIONS);
        assert!(!target.add_direction());

        let unavail = TargetDisplay {
            frame_revision: 2,
            target_revision: 1,
            resultant: DisplayCoord::Unavailable,
            directions: target
                .directions
                .iter()
                .map(|d| (d.id, DisplayCoord::Unavailable))
                .collect(),
        };
        target.apply_session_info(sample_session("pacmap", 2, Some(unavail)), true);
        assert_eq!(target.directions.len(), MAX_DIRECTIONS);
        assert!(target
            .mix_limit_note
            .as_deref()
            .is_some_and(|n| n.contains("64-direction limit")));
    }

    #[test]
    fn set_live_direction_skips_redundant_identical_writes() {
        let mut target = TargetUiState {
            seed_key: Some("img1".into()),
            ..Default::default()
        };
        target.apply_session_info(sample_session("tsne", 1, None), false);
        assert!(target.set_live_direction([1.0, 0.0, 0.0]));
        assert!(
            !target.set_live_direction([1.0, 0.0, 0.0]),
            "unchanged direction must not trigger redundant target/set writes"
        );
        assert!(target.set_live_direction([0.0, 1.0, 0.0]));
    }

    fn pool_row(id: &str, enabled: bool, image: u32, video: Option<u32>) -> PoolRow {
        let mut config = spatial_api::ControlValues::new();
        config.insert(
            "min_short_side".into(),
            ControlValue::Number(f64::from(image)),
        );
        if let Some(video) = video {
            config.insert(
                "min_video_short_side".into(),
                ControlValue::Number(f64::from(video)),
            );
        }
        PoolRow {
            pool: CrawlPool {
                entry: spatial_api::SourceEntry {
                    entry_id: id.into(),
                    plugin_id: "builtin:url-catalog".into(),
                    config,
                },
                enabled,
            },
            from_catalog: false,
            label: id.into(),
            summary: String::new(),
            display_identity: id.into(),
            uses_query: false,
            provider_available: true,
        }
    }

    fn review_item(width: u32, height: u32, video: bool) -> ReviewItem {
        ReviewItem {
            digest: format!("{width}x{height}"),
            source_url: "https://example.org/a".into(),
            plugin_id: "builtin:url-catalog".into(),
            width,
            height,
            format: if video { "mp4" } else { "jpg" }.into(),
            bytes: 1,
            staged_seq: 0,
            score: None,
            dhash: None,
            perceptual_duplicate: false,
            media_type: if video { "video" } else { "image" }.into(),
        }
    }

    #[test]
    fn shared_short_sides_follow_existing_pools_and_default_video() {
        let mut panel = Panel::default();
        panel.pools.pools = vec![
            pool_row("a", true, 1536, None),
            pool_row("b", true, 1536, None),
            pool_row("c", false, 2048, Some(1024)),
        ];
        panel.sync_shared_short_sides_from_pools();
        assert_eq!(
            panel.short_sides,
            ShortSideFloors {
                image: 1536,
                video: 480,
            }
        );
        // Stored floors stay as they were; only the shared pair reads them.
        assert_eq!(pool_min_short_side(&panel.pools.pools[0].pool), 1536);
        assert_eq!(pool_min_video_short_side(&panel.pools.pools[0].pool), 480);
        assert!(!panel.pools.pools[0]
            .pool
            .entry
            .config
            .contains_key("min_video_short_side"));

        // With no saved pools, the current pair is kept, not overwritten by
        // catalog-derived rows.
        let mut empty = Panel {
            short_sides: ShortSideFloors {
                image: 2048,
                video: 768,
            },
            ..Default::default()
        };
        let mut catalog = pool_row("cat", true, 512, Some(256));
        catalog.from_catalog = true;
        empty.pools.pools = vec![catalog];
        empty.sync_shared_short_sides_from_pools();
        assert_eq!(
            empty.short_sides,
            ShortSideFloors {
                image: 2048,
                video: 768,
            }
        );
    }

    #[test]
    fn shared_short_side_changes_write_every_saved_pool_and_new_pools() {
        let mut panel = Panel::default();
        panel.pools.pools = vec![
            pool_row("a", true, 1536, None),
            pool_row("b", false, 1536, Some(512)),
        ];
        let mut catalog = pool_row("cat", true, 4096, Some(4096));
        catalog.from_catalog = true;
        panel.pools.pools.push(catalog);
        panel.pools.preview_dirty_since = None;
        panel.pools.state_revision = 7;
        let floors = ShortSideFloors {
            image: 2048,
            video: 1024,
        };
        panel.change_shared_short_sides(floors, 3.5);

        assert_eq!(panel.short_sides, floors);
        for row in &panel.pools.pools[..2] {
            assert_eq!(pool_min_short_side(&row.pool), 2048);
            assert_eq!(pool_min_video_short_side(&row.pool), 1024);
        }
        // Catalog-derived rows are not saved pools.
        assert_eq!(pool_min_short_side(&panel.pools.pools[2].pool), 4096);
        assert_eq!(panel.pools.preview_dirty_since, Some(3.5));
        match panel.actions.back() {
            Some(DiscoveryUiAction::SavePools {
                revision,
                pools,
                remove_id,
            }) => {
                assert_eq!((*revision, remove_id.as_deref()), (7, None));
                assert_eq!(pools.len(), 2);
                assert!(pools.iter().all(|pool| {
                    pool.entry.config["min_short_side"].as_number() == Some(2048.)
                        && pool.entry.config["min_video_short_side"].as_number() == Some(1024.)
                }));
            }
            other => panic!("expected SavePools, got {other:?}"),
        }

        let added = pool_with_shared_short_sides(
            spatial_api::SourceEntry {
                plugin_id: "builtin:url-catalog".into(),
                entry_id: "new".into(),
                config: spatial_api::ControlValues::new(),
            },
            panel.short_sides,
        );
        assert_eq!(pool_min_short_side(&added), 2048);
        assert_eq!(pool_min_video_short_side(&added), 1024);
    }

    #[test]
    fn review_filters_each_media_type_by_the_shared_floor() {
        let floors = ShortSideFloors {
            image: 1536,
            video: 480,
        };
        let mut panel = Panel {
            short_sides: floors,
            ..Default::default()
        };
        panel.review.items = vec![
            review_item(2000, 1600, false),
            review_item(1200, 900, false),
            review_item(1280, 720, true),
            review_item(640, 360, true),
            review_item(640, 480, true),
        ];
        let mut shown = panel.review.visible_indices(false, panel.short_sides);
        shown.sort_unstable();
        assert_eq!(shown, vec![0, 2, 4]);
        let counts = panel.review.counts(false, panel.short_sides);
        assert_eq!((counts.total, counts.discard_hidden), (5, 2));

        // Editing the one shared pair changes what Review shows without a
        // separate Review copy to keep in sync.
        panel.change_shared_short_sides(
            ShortSideFloors {
                image: 1024,
                video: 608,
            },
            1.0,
        );
        let mut shown = panel.review.visible_indices(false, panel.short_sides);
        shown.sort_unstable();
        assert_eq!(shown, vec![0, 2]);
    }

    #[test]
    fn review_tile_size_is_continuous_and_keeps_preset_landmarks() {
        let small = ReviewTileSize::SMALL;
        let medium = ReviewTileSize::MEDIUM;
        let large = ReviewTileSize::LARGE;
        assert_eq!(small.min_width(), 132.0);
        assert!((medium.min_width() - 176.0).abs() < 0.01);
        assert!((large.min_width() - 236.0).abs() < 0.01);
        assert_eq!(ReviewTileSize::default(), medium);
        assert!((ReviewTileSize::new(0.5).min_width() - 206.0).abs() < 0.01);
        assert_eq!(ReviewTileSize::new(0.5).fraction(), 0.5);
        assert_eq!(ReviewTileSize::new(-3.0).fraction(), 0.0);
        assert_eq!(ReviewTileSize::new(9.0).fraction(), 1.0);
        let samples = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
        for pair in samples.windows(2) {
            assert!(
                ReviewTileSize::new(pair[0]).min_width() < ReviewTileSize::new(pair[1]).min_width(),
                "tile width must rise continuously with the slider fraction"
            );
        }
    }
}
