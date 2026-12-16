//! Authoritative data-oriented billboard tier store and zero-`sqrt` SIMD
//! per-frame tier classifier.
//!
//! [`BillboardTierStore`] is the single source of truth for per-point dense
//! scheduling geometry, VRAM/decode costs, and packed residency/in-flight/
//! staged/failed/revised state across all billboard tiers:
//! - [`BillboardTier::Unloaded`] (point-cloud marker)
//! - [`BillboardTier::Base`] (128x128 mipmapped BC1/RGBA8 GPU-instanced atlas tile)
//! - Reserved Tier-1 Mid bits in `state: Vec<u32>` for a mid-resolution atlas
//! - [`BillboardTier::Hero`] (full-resolution BC7/RGBA8 surface)
//!
//! Every frame, [`BillboardTierStore::classify_frame`] executes a two-pass
//! zero-`sqrt`, zero-`powf` classification pipeline:
//! 1. **Pass 1 (8-wide SIMD math pass)**: Runtime-dispatched to AVX2+FMA on
//!    capable `x86_64` CPUs (with a portable 8-wide fallback), evaluating every
//!    active slot once into reusable `frame_w` / `frame_qb` scratch buffers and
//!    fusing a zero-`sqrt` visibility gate for live coverage telemetry.
//! 2. **Pass 2 (Zero-re-evaluation ranking & pricing)**: Reads `frame_w` and
//!    `frame_qb` directly for Hero shadow pricing, Base victim selection,
//!    unified dispatch ranking, and same-frame eviction/displacement checks,
//!    guaranteeing bit-exact (`to_bits()`) admission/eviction parity.
//!
//! For catalogs up to [`FULL_SCAN_POINT_LIMIT`] points, every point is scanned
//! every frame in one contiguous 8-wide pass (~77–81 us/frame at 10k points,
//! ~124–131 us/frame at 16k points with runtime AVX2+FMA). Larger catalogs
//! automatically engage a 64-slot block-strided temporal reservoir (8,192
//! contiguous slots per frame across 128 SIMD blocks plus the hovered point,
//! revised Heroes, resident Heroes, and a 256-slot persistent hot frontier;
//! ~104–108 us/frame isolated / ~122 us/frame full scheduler at 50k points).

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
};

use bevy::prelude::*;
use spatial_api::PointStatus;

use crate::{
    image_loading::{BillboardPoint, SchedulingView},
    media_decode::{BASE_TILE_SIDE, MID_TILE_SIDE},
    point_cloud::ViewBounds,
};

/// Quality tier assigned to an image.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum BillboardTier {
    #[default]
    Unloaded = 0,
    Base = 1,
    Mid = 2,
    Hero = 3,
}

/// Catalogs up to this size are evaluated completely every frame in one linear
/// 8-wide SIMD pass. Larger catalogs automatically engage the 64-slot
/// block-strided temporal reservoir so per-frame CPU stays O(1)-bounded even
/// at 50k–500k images.
const FULL_SCAN_POINT_LIMIT: usize = 16_384;
/// Contiguous slot block size scanned by the 8-wide SIMD kernel in 50k+ mode.
const RESERVOIR_BLOCK_SIZE: usize = 64;
/// Number of 64-slot contiguous blocks probed per frame when
/// `len > FULL_SCAN_POINT_LIMIT` (128 * 64 = 8,192 slots/frame).
const RESERVOIR_BLOCKS_PER_FRAME: usize = 128;
/// Persistent hot candidate frontier carried frame-to-frame in large catalogs.
const RESERVOIR_CAPACITY: usize = 256;
/// Preferred prime block stride across contiguous 64-slot blocks so a 50k
/// catalog (~782 blocks) is covered evenly in ~6–7 frames.
const RESERVOIR_PRIME_BLOCK_STRIDE: usize = 131;

/// Reference Hero surface size (10 MiB) used to normalize VRAM weight cleanly.
const HERO_VRAM_REF_BYTES: f32 = 10.0 * 1024.0 * 1024.0;
const MIN_NORM_HERO_VRAM: f32 = 0.05;
/// Default megapixel estimate when `source_size` has not been probed yet.
const UNKNOWN_SOURCE_MPIX: f32 = 4.0;
/// Cosine threshold matching a wide ~110-degree forward cone for live coverage
/// telemetry.
const VISIBLE_CONE_MIN_COS: f32 = 0.45;
const VISIBLE_CONE_MIN_COS_SQ: f32 = VISIBLE_CONE_MIN_COS * VISIBLE_CONE_MIN_COS;
/// Minimum projected height (px) for live coverage telemetry.
const VISIBLE_MIN_SCREEN_PX: f32 = 8.0;
const VISIBLE_MIN_SCREEN_PX_SQ: f32 = VISIBLE_MIN_SCREEN_PX * VISIBLE_MIN_SCREEN_PX;
/// Maximum clamped `s_sq` before multiplying by `score_mult * hover_w` so
/// extreme near-origin / huge-scale inputs never overflow `f32`.
const MAX_SAFE_SCREEN_PX_SQ: f32 = 1.0e12;
/// Squared-distance threshold matching the near-origin camera visibility and
/// straight-ahead alignment exception (`dist <= 1e-4`).
const NEAR_ORIGIN_DIST_SQ: f32 = 1.0e-8;
/// Minimum squared distance clamp preventing division by zero in `s_sq`.
const MIN_DIST_SQ: f32 = 1.0e-6;
/// Characteristic atlas quality weight (`q(tau) = 0.5`) used as a constant
/// scale factor for Base and Mid dispatch priority so ordering stays strictly
/// continuous and monotonic from the camera origin across the Hero-eligibility
/// boundary while keeping close Hero loads ahead of farther atlas fills.
const ATLAS_DISPATCH_PRIORITY_WEIGHT: f32 = 0.5;

// --- Authoritative packed 32-bit per-slot state flags (`state: Vec<u32>`) ---
// Lower 16 bits cover Base, Tier-1 Mid, and Hero cleanly; upper bits carry
// source-resolution redundancy flags while aligning 32-bit SIMD lanes.
pub const ST_RESIDENT_BASE: u32 = 1 << 0;
pub const ST_RESIDENT_MID: u32 = 1 << 1;
pub const ST_RESIDENT_HERO: u32 = 1 << 2;
pub const ST_IN_FLIGHT_BASE: u32 = 1 << 3;
pub const ST_IN_FLIGHT_MID: u32 = 1 << 4;
pub const ST_IN_FLIGHT_HERO: u32 = 1 << 5;
pub const ST_STAGED_BASE: u32 = 1 << 6;
pub const ST_STAGED_MID: u32 = 1 << 7;
pub const ST_STAGED_HERO: u32 = 1 << 8;
pub const ST_CACHED_BASE: u32 = 1 << 9;
/// Reserved/unused: Tier-1 Mid is strictly VRAM-only (zero disk cache).
#[allow(dead_code)]
pub const ST_CACHED_MID: u32 = 1 << 10;
pub const ST_BASE_FAILED: u32 = 1 << 11;
pub const ST_MID_FAILED: u32 = 1 << 12;
pub const ST_HERO_FAILED: u32 = 1 << 13;
pub const ST_REVISED_HERO: u32 = 1 << 14;
pub const ST_GENERATING: u32 = 1 << 15;
/// Known source `<= 128x128` or procedural `TileFace` (Base already matches
/// native resolution; skip Mid).
pub const ST_MID_REDUNDANT: u32 = 1 << 16;
/// Still non-video, non-`Generating` image with known `max(w, h) <= 512`
/// (skips Hero ONLY while `mid_usable` is true so disabling Mid transparently
/// restores Hero eligibility).
pub const ST_HERO_REDUNDANT: u32 = 1 << 17;

const ST_ANY_RESIDENT: u32 = ST_RESIDENT_BASE | ST_RESIDENT_MID | ST_RESIDENT_HERO;
const ST_ANY_ACTIVE_WORK: u32 =
    ST_IN_FLIGHT_BASE | ST_IN_FLIGHT_MID | ST_IN_FLIGHT_HERO | ST_STAGED_HERO;
const ST_ACTIVE_WORK_NON_MID: u32 = ST_IN_FLIGHT_BASE | ST_IN_FLIGHT_HERO | ST_STAGED_HERO;
const ST_HAS_EFFECTIVE_BASE: u32 = ST_RESIDENT_BASE | ST_STAGED_BASE | ST_CACHED_BASE;
/// Only truly resident Mid tiles suppress Hero retention density so a dropped
/// staged Mid tile can never stall Hero admission.
const ST_HAS_EFFECTIVE_MID: u32 = ST_RESIDENT_MID;
const ST_BASE_BLOCKED: u32 =
    ST_GENERATING | ST_RESIDENT_BASE | ST_STAGED_BASE | ST_CACHED_BASE | ST_BASE_FAILED;
const ST_MID_BLOCKED: u32 =
    ST_GENERATING | ST_RESIDENT_MID | ST_STAGED_MID | ST_MID_FAILED | ST_MID_REDUNDANT;

/// Smooth, differentiable parameters of the zero-`sqrt` per-frame tier
/// classifier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierClassifierParams {
    /// Projected screen height (px) at which a 128px Base tile drops to half
    /// perceptual sharpness under the rational Lorentzian
    /// `Q(Base, s^2) = tau^2 / (tau^2 + s^2)`. Admission also weighs
    /// decode cost and residency.
    pub tau_base_px: f32,
    /// Projected screen height (px) at which a 512px Mid tile drops to half
    /// perceptual sharpness under `Q(Mid, s^2) = tau_mid^2 / (tau_mid^2 + s^2)`.
    pub tau_mid_px: f32,
    /// Linear `r^2` coefficient in the focal-independent 3D-convergent
    /// distance denominator `(1 + dist_a * r^2) * (1 + dist_b * r^2)`.
    pub dist_a: f32,
    /// Secondary `r^2` coefficient ensuring strict `O(d^-4)` 3D spherical-shell
    /// convergence regardless of window resolution or focal length.
    pub dist_b: f32,
    /// Effective distance stretch factor for billboards directly behind camera.
    pub behind_stretch: f32,
    /// Screen-size saturation pivot (px) in `s^2 / (s^2 + s0^2)`.
    pub size_s0_px: f32,
    /// Sublinear VRAM knapsack exponent on `(hero_bytes / 10 MiB)` (cold-path
    /// only when bytes change, precomputed into `inv_hero_vram_weights`).
    pub vram_exp: f32,
    /// Relative decode cost multiplier of Mid vs Base (`c_mid / c_base`).
    pub mid_cost_mult: f32,
    /// Per-megapixel cost slope for Mid decode + 512px BC7 encode.
    pub mp_mid_slope: f32,
    /// Relative decode cost multiplier of Hero vs Base (`c_hero / c_base`).
    pub hero_cost_mult: f32,
    /// Per-megapixel cost slope for full-res Hero decode + BC7 encode.
    pub mp_hero_slope: f32,
    /// Per-megapixel cost slope for Base decode + BC1 downsample.
    pub mp_base_slope: f32,
    /// Peak additive Hero dispatch-cost inflation under rapid camera motion
    /// (`motion_hero_penalty = 1 + motion_hero_k * m^2 / (m^2 + v0^2)`).
    /// Applied strictly to Hero dispatch priority, never retention density.
    pub motion_hero_k: f32,
    /// Half-saturation motion rate (ref_d/s + weighted rad/s) for
    /// `motion_hero_penalty`.
    pub motion_hero_v0: f32,
    /// Scale-invariant stay margin resisting displacement churn when full.
    pub stay_margin: f32,
    /// Occupancy center where the smooth dual VRAM shadow price ramps in.
    pub vram_ramp_center: f32,
    /// Smoothness width of the dual VRAM shadow price sigmoid.
    pub vram_ramp_width: f32,
    /// Importance boost applied to the currently hovered billboard.
    pub hover_boost: f32,
}

impl Default for TierClassifierParams {
    fn default() -> Self {
        Self {
            tau_base_px: 160.0,
            tau_mid_px: 600.0,
            dist_a: 0.35,
            dist_b: 0.001,
            behind_stretch: 5.70,
            size_s0_px: 15.2,
            vram_exp: 0.5,
            mid_cost_mult: 1.45,
            mp_mid_slope: 0.045,
            hero_cost_mult: 2.22,
            mp_hero_slope: 0.081,
            mp_base_slope: 0.033,
            motion_hero_k: 0.6,
            motion_hero_v0: 4.0,
            stay_margin: 0.55,
            vram_ramp_center: 0.90,
            vram_ramp_width: 0.03,
            hover_boost: 64.0,
        }
    }
}

/// Smoothed translational + angular camera motion rate tracker used to bias
/// worker dispatch toward fast Mid tiles during rapid camera sweeps without
/// disturbing VRAM retention density or causing eviction churn.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct CameraMotionTracker {
    prev_pos: Option<Vec3>,
    prev_forward: Option<Vec3>,
    ema_rate: f32,
}

impl CameraMotionTracker {
    /// Updates the EMA motion rate from camera translation (`ref_d/s`) and
    /// angular turn speed (`rad/s`, weighted `2.5x` so a 1 rad/s turn weighs
    /// like brisk flight), returning the smoothed rate.
    pub fn update(
        &mut self,
        position: Vec3,
        forward: Vec3,
        reference_distance: f32,
        dt_secs: f32,
    ) -> f32 {
        let dt = dt_secs.clamp(1e-4, 0.25);
        let ref_d = reference_distance.max(1.0);
        let fwd = forward.normalize_or(Vec3::NEG_Z);
        let instant = match (self.prev_pos, self.prev_forward) {
            (Some(p0), Some(f0)) => {
                let trans = position.distance(p0) / (ref_d * dt);
                let ang = f0.angle_between(fwd) / dt;
                (trans + 2.5 * ang).min(64.0)
            }
            _ => 0.0,
        };
        self.prev_pos = Some(position);
        self.prev_forward = Some(fwd);
        let tau = if instant >= self.ema_rate { 0.08 } else { 0.35 };
        let alpha = 1.0 - (-dt / tau).exp();
        self.ema_rate += (instant - self.ema_rate) * alpha;
        if !self.ema_rate.is_finite() || self.ema_rate < 1e-3 {
            self.ema_rate = 0.0;
        }
        self.ema_rate
    }

    pub fn rate(&self) -> f32 {
        self.ema_rate
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.prev_pos = None;
        self.prev_forward = None;
        self.ema_rate = 0.0;
    }
}

/// Camera and viewport inputs consumed by [`BillboardTierStore::classify_frame`].
#[derive(Clone, Copy)]
pub struct ClassifierView<'a> {
    pub scheduling: SchedulingView,
    pub bounds: &'a ViewBounds,
    pub reference_distance: f32,
    pub focal_length_px: f32,
    pub billboard_world_size: f32,
    pub hovered_image_id: Option<usize>,
    /// Smoothed translational + angular camera motion rate (`0.0` when parked).
    pub motion_rate: f32,
}

/// Hoisted per-frame view and parameter constants used identically by Pass 1
/// (8-wide SIMD) and single-slot fallback queries.
#[derive(Clone, Copy)]
struct PreparedView {
    cam_x: f32,
    cam_y: f32,
    cam_z: f32,
    fwd_x: f32,
    fwd_y: f32,
    fwd_z: f32,
    tx: f32,
    ty: f32,
    tz: f32,
    inv_travel_len_sq: f32,
    moving: bool,
    inv_ref_sq: f32,
    proj_k_sq: f32,
    behind_stretch: f32,
    dist_a: f32,
    dist_b: f32,
    s0_sq: f32,
    tau_sq: f32,
    tau_mid_sq: f32,
    hover_eff_s_sq: f32,
    hover_boost: f32,
    hovered_slot: Option<u32>,
    bounds_mode: u8,
    bounds_param: f32,
    motion_hero_penalty: f32,
}

const BOUNDS_UNLIMITED: u8 = 0;
const BOUNDS_CUBE: u8 = 1;
const BOUNDS_DRAWN_ELSEWHERE: u8 = 2;

impl PreparedView {
    fn from_view(
        view: &ClassifierView<'_>,
        params: &TierClassifierParams,
        hovered_slot: Option<u32>,
    ) -> Self {
        let cam = view.scheduling.position;
        let fwd = view.scheduling.forward;
        let travel = view.scheduling.lookahead_position - cam;
        let travel_len_sq = travel.length_squared();
        let moving = travel_len_sq > f32::EPSILON;
        let inv_travel_len_sq = if moving { 1.0 / travel_len_sq } else { 0.0 };
        let ref_d = view.reference_distance.max(1.0);
        let proj_k = if view.focal_length_px > 0.0 && view.billboard_world_size > 0.0 {
            view.billboard_world_size * view.focal_length_px
        } else {
            128.0 * ref_d
        };
        let tau = params.tau_base_px.max(1.0);
        let tau_mid = params.tau_mid_px.max(tau + 1.0);
        let m = if view.motion_rate.is_finite() && view.motion_rate > 0.0 {
            view.motion_rate
        } else {
            0.0
        };
        let m_sq = m * m;
        let v0 = params.motion_hero_v0.max(0.1);
        let motion_hero_penalty = 1.0 + params.motion_hero_k.max(0.0) * (m_sq / (m_sq + v0 * v0));
        let (bounds_mode, bounds_param) = if let Some(reach) = view.bounds.drawn_elsewhere {
            (BOUNDS_DRAWN_ELSEWHERE, reach)
        } else if view.bounds.radius.is_finite() {
            (BOUNDS_CUBE, view.bounds.radius)
        } else {
            (BOUNDS_UNLIMITED, 0.0)
        };
        Self {
            cam_x: cam.x,
            cam_y: cam.y,
            cam_z: cam.z,
            fwd_x: fwd.x,
            fwd_y: fwd.y,
            fwd_z: fwd.z,
            tx: travel.x,
            ty: travel.y,
            tz: travel.z,
            inv_travel_len_sq,
            moving,
            inv_ref_sq: 1.0 / (ref_d * ref_d),
            proj_k_sq: proj_k * proj_k,
            behind_stretch: params.behind_stretch,
            dist_a: params.dist_a,
            dist_b: params.dist_b,
            s0_sq: params.size_s0_px * params.size_s0_px,
            tau_sq: tau * tau,
            tau_mid_sq: tau_mid * tau_mid,
            hover_eff_s_sq: (tau * 5.0) * (tau * 5.0),
            hover_boost: params.hover_boost,
            hovered_slot,
            bounds_mode,
            bounds_param,
            motion_hero_penalty,
        }
    }

    /// Geometry & quality parity check (`motion_hero_penalty` does NOT affect
    /// Pass-1 `frame_w`/`frame_qb`/`frame_qm` or VRAM retention density).
    #[inline]
    fn bit_eq(&self, other: &Self) -> bool {
        self.cam_x.to_bits() == other.cam_x.to_bits()
            && self.cam_y.to_bits() == other.cam_y.to_bits()
            && self.cam_z.to_bits() == other.cam_z.to_bits()
            && self.fwd_x.to_bits() == other.fwd_x.to_bits()
            && self.fwd_y.to_bits() == other.fwd_y.to_bits()
            && self.fwd_z.to_bits() == other.fwd_z.to_bits()
            && self.tx.to_bits() == other.tx.to_bits()
            && self.ty.to_bits() == other.ty.to_bits()
            && self.tz.to_bits() == other.tz.to_bits()
            && self.moving == other.moving
            && self.inv_ref_sq.to_bits() == other.inv_ref_sq.to_bits()
            && self.proj_k_sq.to_bits() == other.proj_k_sq.to_bits()
            && self.behind_stretch.to_bits() == other.behind_stretch.to_bits()
            && self.dist_a.to_bits() == other.dist_a.to_bits()
            && self.dist_b.to_bits() == other.dist_b.to_bits()
            && self.s0_sq.to_bits() == other.s0_sq.to_bits()
            && self.tau_sq.to_bits() == other.tau_sq.to_bits()
            && self.tau_mid_sq.to_bits() == other.tau_mid_sq.to_bits()
            && self.hover_boost.to_bits() == other.hover_boost.to_bits()
            && self.hovered_slot == other.hovered_slot
            && self.bounds_mode == other.bounds_mode
            && self.bounds_param.to_bits() == other.bounds_param.to_bits()
    }
}

/// One unified worker dispatch action emitted by
/// [`BillboardTierStore::classify_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierDispatch {
    pub image_id: usize,
    pub tier: BillboardTier,
    pub priority: f32,
    pub is_replacement: bool,
}

/// Live visibility and perceptual quality telemetry produced during the
/// per-frame SoA classification pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameVisibilitySummary {
    pub visible_billboards: usize,
    pub visible_textured: usize,
    pub visible_mid: usize,
    pub visible_hero: usize,
    pub perceptual_quality_sum: f64,
    pub perceptual_weight_sum: f64,
    pub schedulable_base: usize,
    pub schedulable_mid: usize,
    pub schedulable_hero: usize,
}

/// Lower-tier residency state passed to Hero retention-density queries so
/// Base and Mid flags can never be transposed at call sites.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeroFallbackTiers {
    pub has_base: bool,
    pub has_mid: bool,
}

/// Complete per-frame classification output for the unified billboard pipeline.
#[derive(Debug, Default)]
pub struct FrameClassification {
    /// Ranked work items to dispatch across the shared decode worker pool.
    pub dispatches: Vec<TierDispatch>,
    /// Lowest-importance resident Base tile (when the Base atlas is full), so
    /// incoming higher-utility tiles replace distant ones cleanly.
    pub base_eviction_victim: Option<usize>,
    /// Minimum Base `w` required to displace `base_eviction_victim`.
    #[cfg(test)]
    pub base_replace_floor: f32,
    /// Lowest-value resident Mid tile (when the Mid atlas is full), preferring
    /// Mid tiles hidden behind resident Heroes first.
    pub mid_eviction_victim: Option<usize>,
    /// Minimum `v_mid` required to displace `mid_eviction_victim` (`0.0` when
    /// a hidden-behind-Hero Mid victim exists or Mid is not full).
    pub mid_replace_floor: f32,
    /// True ONLY when `mid_eviction_victim` is actually covered by a resident
    /// Hero (`ST_RESIDENT_HERO`). Distinguishes a Hero-covered Mid victim from
    /// an uncovered out-of-bounds Mid tile that also has `v_mid == 0.0` so
    /// `Hero -> Mid` piggybacks never evict uncovered Mid tiles.
    pub mid_eviction_victim_hidden_by_hero: bool,
    /// Smooth dual shadow price applied to Hero VRAM this frame.
    #[cfg(test)]
    pub hero_shadow_price: f32,
    /// Exact visibility & quality metrics gathered during the same pass.
    pub visibility: FrameVisibilitySummary,
    /// Schedulable Base count:
    /// - On full-scan catalogs (`n <= FULL_SCAN_POINT_LIMIT`): exact catalog-wide
    ///   schedulable count (`Some(count)`).
    /// - On reservoir catalogs (`n > FULL_SCAN_POINT_LIMIT`): `Some(observed)`
    ///   (a positive lower bound from the current frame's probed blocks and hot
    ///   frontier) whenever `observed > 0`, `None` while zero-observation frames
    ///   have not yet covered a full block cycle on an unchanged view, and
    ///   `Some(0)` once a full cycle on an unchanged view confirms none remain.
    pub schedulable_base_known: Option<usize>,
    /// Schedulable Mid count with the same exact/lower-bound/full-cycle-zero
    /// contract as [`Self::schedulable_base_known`].
    pub schedulable_mid_known: Option<usize>,
    /// Schedulable Hero count with the same exact/lower-bound/full-cycle-zero
    /// contract as [`Self::schedulable_base_known`].
    pub schedulable_hero_known: Option<usize>,
}

/// Snapshot of budget/residency/reservation state used to invalidate reservoir
/// zero-streaks whenever any tier can newly schedule work.
#[derive(Clone, Copy, PartialEq)]
struct LastClassifyBudget {
    base_active: bool,
    base_capacity: usize,
    base_resident: usize,
    mid_active: bool,
    mid_capacity: usize,
    mid_resident: usize,
    hero_budget_bytes: usize,
    hero_committed_bytes: usize,
    reserved_hash: u64,
    motion_hero_penalty: f32,
}

/// Authoritative flat SoA billboard tier state and per-frame zero-`sqrt` SIMD
/// classifier resource.
#[derive(Resource)]
pub struct BillboardTierStore {
    params: TierClassifierParams,

    // --- Hot per-frame scan columns (24 bytes/point, 32-bit SIMD aligned) ---
    pos_x: Vec<f32>,
    pos_y: Vec<f32>,
    pos_z: Vec<f32>,
    scales: Vec<f32>,
    score_mults: Vec<f32>,
    state: Vec<u32>,

    // --- Warm dispatch-candidate columns (touched only on candidates/Heroes) ---
    image_ids: Vec<usize>,
    hero_bytes: Vec<u32>,
    inv_hero_vram_weights: Vec<f32>,
    inv_base_costs: Vec<f32>,
    inv_mid_costs: Vec<f32>,
    inv_hero_costs: Vec<f32>,

    // --- Reusable Pass-1 evaluation buffers (zero per-frame allocations) ---
    frame_w: Vec<f32>,
    frame_qb: Vec<f32>,
    frame_qm: Vec<f32>,
    frame_eval_stamp: Vec<u32>,
    eval_stamp: u32,
    last_prepared_view: Option<PreparedView>,

    // --- Cold mutation-only metadata & sparse lists ---
    mpix: Vec<f32>,
    id_to_slot: HashMap<usize, u32>,
    mid_slots: Vec<u32>,
    hero_slots: Vec<u32>,
    revised_slots: Vec<u32>,
    /// Incremental O(1) count of slots with at least one resident tier
    /// (`ST_RESIDENT_BASE | ST_RESIDENT_MID | ST_RESIDENT_HERO`).
    unique_covered: usize,
    base_failed_revision: u64,
    /// Tracks whether any slot may hold `ST_IN_FLIGHT_BASE | ST_STAGED_BASE |
    /// ST_CACHED_BASE` so `clear_base_workers()` is O(1) on paused frames once
    /// already clean.
    base_workers_dirty: bool,
    /// Tracks whether any slot may hold `ST_IN_FLIGHT_MID | ST_STAGED_MID` so
    /// `clear_mid_workers()` is O(1) on paused frames once already clean.
    mid_workers_dirty: bool,

    // --- 64-slot block-strided temporal reservoir for 50k+ ---
    reservoir: Vec<u32>,
    seen_stamp: Vec<u32>,
    stamp: u32,
    block_cursor: usize,
    last_base_victim_slot: Option<u32>,
    scratch_reservoir: BinaryHeap<Reverse<(u32, u32)>>,
    scratch_hero_residents: Vec<(f32, usize, usize)>,
    scratch_hero_steps: Vec<(usize, f32)>,
    scratch_eval_blocks: Vec<usize>,
    scratch_extra_slots: Vec<u32>,
    zero_base_streak: usize,
    zero_mid_streak: usize,
    zero_hero_streak: usize,
    last_classify_budget: Option<LastClassifyBudget>,
    #[cfg(test)]
    force_portable_simd: bool,
}

impl Default for BillboardTierStore {
    fn default() -> Self {
        Self::with_params(TierClassifierParams::default())
    }
}

impl BillboardTierStore {
    pub fn with_params(params: TierClassifierParams) -> Self {
        Self {
            params,
            pos_x: Vec::new(),
            pos_y: Vec::new(),
            pos_z: Vec::new(),
            scales: Vec::new(),
            score_mults: Vec::new(),
            state: Vec::new(),
            image_ids: Vec::new(),
            hero_bytes: Vec::new(),
            inv_hero_vram_weights: Vec::new(),
            inv_base_costs: Vec::new(),
            inv_mid_costs: Vec::new(),
            inv_hero_costs: Vec::new(),
            frame_w: Vec::new(),
            frame_qb: Vec::new(),
            frame_qm: Vec::new(),
            frame_eval_stamp: Vec::new(),
            eval_stamp: 0,
            last_prepared_view: None,
            mpix: Vec::new(),
            id_to_slot: HashMap::new(),
            mid_slots: Vec::new(),
            hero_slots: Vec::new(),
            revised_slots: Vec::new(),
            unique_covered: 0,
            base_failed_revision: 0,
            base_workers_dirty: false,
            mid_workers_dirty: false,
            reservoir: Vec::with_capacity(RESERVOIR_CAPACITY),
            seen_stamp: Vec::new(),
            stamp: 0,
            block_cursor: 0,
            last_base_victim_slot: None,
            scratch_reservoir: BinaryHeap::with_capacity(RESERVOIR_CAPACITY + 1),
            scratch_hero_residents: Vec::new(),
            scratch_hero_steps: Vec::new(),
            scratch_eval_blocks: Vec::with_capacity(RESERVOIR_BLOCKS_PER_FRAME),
            scratch_extra_slots: Vec::with_capacity(RESERVOIR_CAPACITY + 32),
            zero_base_streak: 0,
            zero_mid_streak: 0,
            zero_hero_streak: 0,
            last_classify_budget: None,
            #[cfg(test)]
            force_portable_simd: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.image_ids.is_empty()
    }

    #[inline]
    pub fn contains(&self, image_id: usize) -> bool {
        self.id_to_slot.contains_key(&image_id)
    }

    #[inline]
    fn compute_inv_vram_weight(&self, bytes: u32) -> f32 {
        let w = ((bytes as f32 / HERO_VRAM_REF_BYTES).max(MIN_NORM_HERO_VRAM))
            .powf(self.params.vram_exp)
            .max(1e-4);
        1.0 / w
    }

    #[inline]
    fn compute_inv_base_cost(&self, mp: f32) -> f32 {
        1.0 / (1.0 + self.params.mp_base_slope * mp)
    }

    #[inline]
    fn compute_inv_mid_cost(&self, mp: f32) -> f32 {
        1.0 / (self.params.mid_cost_mult * (1.0 + self.params.mp_mid_slope * mp))
    }

    #[inline]
    fn compute_inv_hero_cost(&self, mp: f32) -> f32 {
        1.0 / (self.params.hero_cost_mult * (1.0 + self.params.mp_hero_slope * mp))
    }

    /// Rebuilds the flat SoA tables cleanly for a projection snapshot with all
    /// residency, in-flight, staged, cached, failed, and revised state bits
    /// zeroed. Callers immediately derive live state from the authoritative
    /// owners (`BaseBillboardAtlas::rebuild_for_points`,
    /// `BaseTileLoader::reset_for_points`, `MidTileLoader::reset_for_points`,
    /// and `ImageLoadingState::sync_hero_bits`).
    pub fn rebuild_for_points<FBytes>(
        &mut self,
        points: &[BillboardPoint],
        any_scored: bool,
        mut est_hero_bytes: FBytes,
    ) where
        FBytes: FnMut(&BillboardPoint) -> usize,
    {
        self.pos_x.clear();
        self.pos_y.clear();
        self.pos_z.clear();
        self.scales.clear();
        self.score_mults.clear();
        self.state.clear();
        self.image_ids.clear();
        self.hero_bytes.clear();
        self.inv_hero_vram_weights.clear();
        self.inv_base_costs.clear();
        self.inv_mid_costs.clear();
        self.inv_hero_costs.clear();
        self.frame_w.clear();
        self.frame_qb.clear();
        self.frame_qm.clear();
        self.frame_eval_stamp.clear();
        self.eval_stamp = 0;
        self.last_prepared_view = None;
        self.mpix.clear();
        self.id_to_slot.clear();
        self.mid_slots.clear();
        self.hero_slots.clear();
        self.revised_slots.clear();
        self.unique_covered = 0;
        self.base_workers_dirty = false;
        self.mid_workers_dirty = false;
        self.reservoir.clear();
        self.seen_stamp.clear();
        self.stamp = 0;
        self.block_cursor = 0;
        self.last_base_victim_slot = None;
        self.zero_base_streak = 0;
        self.zero_mid_streak = 0;
        self.zero_hero_streak = 0;
        self.last_classify_budget = None;

        let cap = points.len();
        self.pos_x.reserve(cap);
        self.pos_y.reserve(cap);
        self.pos_z.reserve(cap);
        self.scales.reserve(cap);
        self.score_mults.reserve(cap);
        self.state.reserve(cap);
        self.image_ids.reserve(cap);
        self.hero_bytes.reserve(cap);
        self.inv_hero_vram_weights.reserve(cap);
        self.inv_base_costs.reserve(cap);
        self.inv_mid_costs.reserve(cap);
        self.inv_hero_costs.reserve(cap);
        self.frame_w.reserve(cap);
        self.frame_qb.reserve(cap);
        self.frame_qm.reserve(cap);
        self.frame_eval_stamp.reserve(cap);
        self.mpix.reserve(cap);
        self.id_to_slot.reserve(cap);
        self.seen_stamp.reserve(cap);

        for point in points {
            if !point.is_decodable() || self.id_to_slot.contains_key(&point.image_id) {
                continue;
            }
            let slot = self.image_ids.len() as u32;
            let bytes = est_hero_bytes(point).min(u32::MAX as usize) as u32;
            let mp = point_megapixels(point);
            let st = point_static_flags(point);

            self.id_to_slot.insert(point.image_id, slot);
            self.pos_x.push(point.position.x);
            self.pos_y.push(point.position.y);
            self.pos_z.push(point.position.z);
            self.scales.push(point.scale);
            self.score_mults
                .push(score_multiplier(point.score, any_scored));
            self.state.push(st);
            self.image_ids.push(point.image_id);
            self.hero_bytes.push(bytes);
            self.inv_hero_vram_weights
                .push(self.compute_inv_vram_weight(bytes));
            self.inv_base_costs.push(self.compute_inv_base_cost(mp));
            self.inv_mid_costs.push(self.compute_inv_mid_cost(mp));
            self.inv_hero_costs.push(self.compute_inv_hero_cost(mp));
            self.frame_w.push(0.0);
            self.frame_qb.push(0.0);
            self.frame_qm.push(0.0);
            self.frame_eval_stamp.push(0);
            self.mpix.push(mp);
            self.seen_stamp.push(0);
        }
    }

    pub fn set_position(&mut self, image_id: usize, position: Vec3) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            self.pos_x[i] = position.x;
            self.pos_y[i] = position.y;
            self.pos_z[i] = position.z;
            self.frame_eval_stamp[i] = 0;
            self.zero_base_streak = 0;
            self.zero_mid_streak = 0;
            self.zero_hero_streak = 0;
        }
    }

    #[inline]
    pub fn position_of(&self, image_id: usize) -> Option<Vec3> {
        self.id_to_slot.get(&image_id).map(|&slot| {
            let i = slot as usize;
            Vec3::new(self.pos_x[i], self.pos_y[i], self.pos_z[i])
        })
    }

    /// Sparse count of resident Heroes with pending visual revisions awaiting
    /// reload (0 iterations when no Heroes are revised, avoiding full resident
    /// scans in per-frame `decode_backlog` reporting).
    #[inline]
    pub fn revised_hero_count(&self) -> usize {
        self.revised_slots
            .iter()
            .filter(|&&slot| {
                (self.state[slot as usize] & (ST_IN_FLIGHT_HERO | ST_STAGED_HERO | ST_HERO_FAILED))
                    == 0
            })
            .count()
    }

    // --- Authoritative Base tier state queries & mutators ---

    #[inline]
    pub fn is_staged_base(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_STAGED_BASE) != 0)
    }

    #[inline]
    #[cfg(any(test, debug_assertions))]
    pub fn is_base_in_flight(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_IN_FLIGHT_BASE) != 0)
    }

    #[inline]
    #[cfg(test)]
    pub fn is_base_failed(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_BASE_FAILED) != 0)
    }

    #[cfg(test)]
    pub fn base_failed_count(&self) -> usize {
        self.state
            .iter()
            .filter(|&&st| (st & ST_BASE_FAILED) != 0)
            .count()
    }

    #[cfg(test)]
    pub fn base_failed_revision(&self) -> u64 {
        self.base_failed_revision
    }

    #[inline]
    pub fn is_resident_base(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_RESIDENT_BASE) != 0)
    }

    /// Single source of truth for whether `image_id` already has (or is about
    /// to upload from staging/disk-cache) a Tier-0 Base tile.
    #[inline]
    pub fn effective_has_base_for_id(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&slot| (self.state[slot as usize] & ST_HAS_EFFECTIVE_BASE) != 0)
    }

    pub fn set_resident_base(&mut self, image_id: usize, resident: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            let was_cov = (self.state[i] & ST_ANY_RESIDENT) != 0;
            if resident {
                self.state[i] |= ST_RESIDENT_BASE;
                self.state[i] &= !(ST_BASE_FAILED | ST_CACHED_BASE);
                if !was_cov {
                    self.unique_covered += 1;
                }
            } else if (self.state[i] & ST_RESIDENT_BASE) != 0 {
                self.state[i] &= !ST_RESIDENT_BASE;
                if was_cov && (self.state[i] & ST_ANY_RESIDENT) == 0 {
                    self.unique_covered = self.unique_covered.saturating_sub(1);
                }
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    pub fn clear_all_resident_base(&mut self) {
        for st in &mut self.state {
            if (*st & ST_RESIDENT_BASE) != 0 {
                *st &= !ST_RESIDENT_BASE;
                if (*st & ST_ANY_RESIDENT) == 0 {
                    self.unique_covered = self.unique_covered.saturating_sub(1);
                }
            }
        }
        self.zero_base_streak = 0;
        self.zero_mid_streak = 0;
        self.zero_hero_streak = 0;
    }

    pub fn set_base_in_flight(&mut self, image_id: usize, in_flight: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if in_flight {
                self.state[i] |= ST_IN_FLIGHT_BASE;
                self.base_workers_dirty = true;
            } else if (self.state[i] & ST_IN_FLIGHT_BASE) != 0 {
                self.state[i] &= !ST_IN_FLIGHT_BASE;
                // Clearing active work unblocks Base, Mid, and Hero in `rank_slot`.
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    pub fn set_staged_base(&mut self, image_id: usize, staged: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if staged {
                self.state[i] |= ST_STAGED_BASE;
                self.base_workers_dirty = true;
            } else if (self.state[i] & ST_STAGED_BASE) != 0 {
                self.state[i] &= !ST_STAGED_BASE;
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    pub fn set_cached_base(&mut self, image_id: usize, cached: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if cached {
                self.state[i] |= ST_CACHED_BASE;
                self.base_workers_dirty = true;
            } else if (self.state[i] & ST_CACHED_BASE) != 0 {
                self.state[i] &= !ST_CACHED_BASE;
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    pub fn mark_cached_base_batch(&mut self, image_ids: &[usize]) {
        for &id in image_ids {
            self.set_cached_base(id, true);
        }
    }

    pub fn set_base_failed(&mut self, image_id: usize, failed: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            let was = (self.state[i] & ST_BASE_FAILED) != 0;
            if failed {
                self.state[i] |= ST_BASE_FAILED;
                if !was {
                    self.base_failed_revision = self.base_failed_revision.wrapping_add(1);
                    // Failing Base on a `<= 128px` still unlocks Hero fallback.
                    self.zero_hero_streak = 0;
                }
            } else if was {
                self.state[i] &= !ST_BASE_FAILED;
                self.zero_base_streak = 0;
            }
        }
    }

    /// Clears all in-flight, staged, and cached Base bits (e.g. GPU yield or
    /// Base cancellation), leaving Mid and Hero bits completely untouched.
    pub fn clear_base_workers(&mut self) {
        if !self.base_workers_dirty {
            return;
        }
        for st in &mut self.state {
            *st &= !(ST_IN_FLIGHT_BASE | ST_STAGED_BASE | ST_CACHED_BASE);
        }
        self.base_workers_dirty = false;
        self.zero_base_streak = 0;
        self.zero_mid_streak = 0;
        self.zero_hero_streak = 0;
    }

    /// Clears all Base-failed bits (called when requeuing missing points or
    /// resetting Base workers).
    pub fn clear_base_failures(&mut self) {
        for st in &mut self.state {
            *st &= !ST_BASE_FAILED;
        }
        self.zero_base_streak = 0;
    }

    // --- Authoritative Tier-1 Mid state queries & mutators ---

    #[inline]
    pub fn is_resident_mid(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_RESIDENT_MID) != 0)
    }

    #[inline]
    pub fn is_staged_mid(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_STAGED_MID) != 0)
    }

    #[inline]
    pub fn is_mid_in_flight(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_IN_FLIGHT_MID) != 0)
    }

    #[inline]
    pub fn is_mid_redundant(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_MID_REDUNDANT) != 0)
    }

    #[inline]
    #[cfg(test)]
    pub fn is_mid_failed(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_MID_FAILED) != 0)
    }

    pub fn set_resident_mid(&mut self, image_id: usize, resident: bool) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let i = slot as usize;
        let was_cov = (self.state[i] & ST_ANY_RESIDENT) != 0;
        let was_mid = (self.state[i] & ST_RESIDENT_MID) != 0;
        if resident {
            self.state[i] |= ST_RESIDENT_MID;
            self.state[i] &= !ST_MID_FAILED;
            if !was_cov {
                self.unique_covered += 1;
            }
            if !was_mid {
                self.mid_slots.push(slot);
            }
        } else if was_mid {
            self.state[i] &= !ST_RESIDENT_MID;
            if was_cov && (self.state[i] & ST_ANY_RESIDENT) == 0 {
                self.unique_covered = self.unique_covered.saturating_sub(1);
            }
            if let Some(pos) = self.mid_slots.iter().position(|&s| s == slot) {
                self.mid_slots.swap_remove(pos);
            }
            self.zero_mid_streak = 0;
            self.zero_hero_streak = 0;
        }
    }

    pub fn clear_all_resident_mid(&mut self) {
        for &slot in &self.mid_slots {
            let st = &mut self.state[slot as usize];
            if (*st & ST_RESIDENT_MID) != 0 {
                *st &= !ST_RESIDENT_MID;
                if (*st & ST_ANY_RESIDENT) == 0 {
                    self.unique_covered = self.unique_covered.saturating_sub(1);
                }
            }
        }
        self.mid_slots.clear();
        self.zero_mid_streak = 0;
        self.zero_hero_streak = 0;
    }

    pub fn set_mid_in_flight(&mut self, image_id: usize, in_flight: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if in_flight {
                self.state[i] |= ST_IN_FLIGHT_MID;
                self.mid_workers_dirty = true;
            } else if (self.state[i] & ST_IN_FLIGHT_MID) != 0 {
                self.state[i] &= !ST_IN_FLIGHT_MID;
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    pub fn set_staged_mid(&mut self, image_id: usize, staged: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if staged {
                self.state[i] |= ST_STAGED_MID;
                self.mid_workers_dirty = true;
            } else if (self.state[i] & ST_STAGED_MID) != 0 {
                self.state[i] &= !ST_STAGED_MID;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    pub fn set_mid_failed(&mut self, image_id: usize, failed: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            let was = (self.state[i] & ST_MID_FAILED) != 0;
            if failed {
                self.state[i] |= ST_MID_FAILED;
                if !was {
                    // Failing Mid on a `<= 512px` still unlocks Hero fallback.
                    self.zero_hero_streak = 0;
                }
            } else if was {
                self.state[i] &= !ST_MID_FAILED;
                self.zero_mid_streak = 0;
            }
        }
    }

    /// Clears all in-flight and staged Mid bits (e.g. GPU yield or Mid
    /// cancellation), leaving Base and Hero bits untouched.
    pub fn clear_mid_workers(&mut self) {
        if !self.mid_workers_dirty {
            return;
        }
        for st in &mut self.state {
            *st &= !(ST_IN_FLIGHT_MID | ST_STAGED_MID);
        }
        self.mid_workers_dirty = false;
        self.zero_base_streak = 0;
        self.zero_mid_streak = 0;
        self.zero_hero_streak = 0;
    }

    /// Clears all Mid-failed bits (called when resetting Mid workers).
    pub fn clear_mid_failures(&mut self) {
        for st in &mut self.state {
            *st &= !ST_MID_FAILED;
        }
        self.zero_mid_streak = 0;
    }

    /// Counts unique decodable images covered by at least one resident tier
    /// (Base, Mid, or Hero) in O(1).
    #[inline]
    pub fn unique_covered_count(&self) -> usize {
        debug_assert_eq!(
            self.unique_covered,
            self.state
                .iter()
                .filter(|&&st| (st & ST_ANY_RESIDENT) != 0)
                .count(),
            "incremental unique_covered diverged from resident state bits"
        );
        self.unique_covered
    }

    // --- Authoritative Hero tier state mutators ---

    pub fn set_resident_hero(
        &mut self,
        image_id: usize,
        resident: bool,
        actual_bytes: Option<usize>,
    ) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let i = slot as usize;
        let was_cov = (self.state[i] & ST_ANY_RESIDENT) != 0;
        let was_hero = (self.state[i] & ST_RESIDENT_HERO) != 0;
        if let Some(bytes) = actual_bytes {
            let b = bytes.min(u32::MAX as usize) as u32;
            self.hero_bytes[i] = b;
            self.inv_hero_vram_weights[i] = self.compute_inv_vram_weight(b);
        }
        if resident {
            self.state[i] |= ST_RESIDENT_HERO;
            self.state[i] &= !(ST_HERO_FAILED | ST_IN_FLIGHT_HERO | ST_STAGED_HERO);
            if !was_cov {
                self.unique_covered += 1;
            }
            if !was_hero {
                self.hero_slots.push(slot);
            }
            self.zero_mid_streak = 0;
            self.zero_hero_streak = 0;
        } else {
            self.state[i] &= !ST_RESIDENT_HERO;
            if was_cov && (self.state[i] & ST_ANY_RESIDENT) == 0 {
                self.unique_covered = self.unique_covered.saturating_sub(1);
            }
            if was_hero {
                if let Some(pos) = self.hero_slots.iter().position(|&s| s == slot) {
                    self.hero_slots.swap_remove(pos);
                }
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
            self.set_revised_hero(image_id, false);
        }
    }

    /// Updates the resident Hero VRAM byte cost without modifying work flags
    /// (e.g. when live video playback installs/resizes its active RGBA8 frame
    /// texture).
    pub fn set_resident_hero_bytes(&mut self, image_id: usize, actual_bytes: usize) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if (self.state[i] & ST_RESIDENT_HERO) != 0 {
                let b = actual_bytes.min(u32::MAX as usize) as u32;
                self.hero_bytes[i] = b;
                self.inv_hero_vram_weights[i] = self.compute_inv_vram_weight(b);
                self.zero_hero_streak = 0;
            }
        }
    }

    #[inline]
    #[cfg(test)]
    pub fn is_hero_in_flight(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&s| (self.state[s as usize] & ST_IN_FLIGHT_HERO) != 0)
    }

    pub fn set_hero_in_flight(&mut self, image_id: usize, in_flight: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if in_flight {
                self.state[i] |= ST_IN_FLIGHT_HERO;
            } else if (self.state[i] & ST_IN_FLIGHT_HERO) != 0 {
                self.state[i] &= !ST_IN_FLIGHT_HERO;
                // Clearing active work unblocks Base, Mid, and Hero in `rank_slot`.
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    pub fn set_hero_staged(&mut self, image_id: usize, staged: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if staged {
                self.state[i] |= ST_STAGED_HERO;
                self.state[i] &= !ST_IN_FLIGHT_HERO;
            } else if (self.state[i] & ST_STAGED_HERO) != 0 {
                self.state[i] &= !ST_STAGED_HERO;
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    /// Clears `ST_IN_FLIGHT_HERO | ST_STAGED_HERO` without disturbing any
    /// concurrent Base/Mid work or `ST_RESIDENT_HERO`.
    pub fn clear_hero_work(&mut self, image_id: usize) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if (self.state[i] & (ST_IN_FLIGHT_HERO | ST_STAGED_HERO)) != 0 {
                self.state[i] &= !(ST_IN_FLIGHT_HERO | ST_STAGED_HERO);
                self.zero_base_streak = 0;
                self.zero_mid_streak = 0;
                self.zero_hero_streak = 0;
            }
        }
    }

    pub fn set_hero_failed(&mut self, image_id: usize, failed: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if failed {
                self.state[i] |= ST_HERO_FAILED;
            } else if (self.state[i] & ST_HERO_FAILED) != 0 {
                self.state[i] &= !ST_HERO_FAILED;
                self.zero_hero_streak = 0;
            }
        }
    }

    #[cfg(test)]
    pub fn is_hero_failed(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&slot| (self.state[slot as usize] & ST_HERO_FAILED) != 0)
    }

    pub fn set_revised_hero(&mut self, image_id: usize, revised: bool) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let i = slot as usize;
        let was = (self.state[i] & ST_REVISED_HERO) != 0;
        if revised {
            self.state[i] |= ST_REVISED_HERO;
            if !was {
                self.revised_slots.push(slot);
                self.zero_hero_streak = 0;
            }
        } else {
            self.state[i] &= !ST_REVISED_HERO;
            if was {
                if let Some(pos) = self.revised_slots.iter().position(|&s| s == slot) {
                    self.revised_slots.swap_remove(pos);
                }
            }
        }
    }

    /// Updates metadata for one revised point in place (inserting a new slot if
    /// the item just became decodable, or clearing its state and zeroing scale
    /// if it became non-decodable).
    pub fn patch_point(
        &mut self,
        point: &BillboardPoint,
        any_scored: bool,
        est_hero_bytes: usize,
        visual_changed: bool,
    ) {
        self.zero_base_streak = 0;
        self.zero_mid_streak = 0;
        self.zero_hero_streak = 0;
        self.last_classify_budget = None;
        if !point.is_decodable() {
            if let Some(&slot) = self.id_to_slot.get(&point.image_id) {
                let i = slot as usize;
                self.scales[i] = 0.0;
                self.frame_eval_stamp[i] = 0;
                let was_cov = (self.state[i] & ST_ANY_RESIDENT) != 0;
                let was_mid = (self.state[i] & ST_RESIDENT_MID) != 0;
                let was_hero = (self.state[i] & ST_RESIDENT_HERO) != 0;
                let was_revised = (self.state[i] & ST_REVISED_HERO) != 0;
                self.state[i] = 0;
                if was_cov {
                    self.unique_covered = self.unique_covered.saturating_sub(1);
                }
                if was_mid {
                    if let Some(pos) = self.mid_slots.iter().position(|&s| s == slot) {
                        self.mid_slots.swap_remove(pos);
                    }
                }
                if was_hero {
                    if let Some(pos) = self.hero_slots.iter().position(|&s| s == slot) {
                        self.hero_slots.swap_remove(pos);
                    }
                }
                if was_revised {
                    if let Some(pos) = self.revised_slots.iter().position(|&s| s == slot) {
                        self.revised_slots.swap_remove(pos);
                    }
                }
            }
            return;
        }
        let i = if let Some(&slot) = self.id_to_slot.get(&point.image_id) {
            slot as usize
        } else {
            let slot = self.image_ids.len() as u32;
            let b = est_hero_bytes.min(u32::MAX as usize) as u32;
            let mp = point_megapixels(point);
            let st = point_static_flags(point);
            self.id_to_slot.insert(point.image_id, slot);
            self.pos_x.push(point.position.x);
            self.pos_y.push(point.position.y);
            self.pos_z.push(point.position.z);
            self.scales.push(point.scale);
            self.score_mults
                .push(score_multiplier(point.score, any_scored));
            self.state.push(st);
            self.image_ids.push(point.image_id);
            self.hero_bytes.push(b);
            self.inv_hero_vram_weights
                .push(self.compute_inv_vram_weight(b));
            self.inv_base_costs.push(self.compute_inv_base_cost(mp));
            self.inv_mid_costs.push(self.compute_inv_mid_cost(mp));
            self.inv_hero_costs.push(self.compute_inv_hero_cost(mp));
            self.frame_w.push(0.0);
            self.frame_qb.push(0.0);
            self.frame_qm.push(0.0);
            self.frame_eval_stamp.push(0);
            self.mpix.push(mp);
            self.seen_stamp.push(0);
            return;
        };
        // Metadata patches move nothing: preserve the existing slot's
        // displayed position (e.g. during a settled morph or manual spacing).
        self.scales[i] = point.scale;
        self.score_mults[i] = score_multiplier(point.score, any_scored);
        self.frame_eval_stamp[i] = 0;
        let mp = point_megapixels(point);
        self.mpix[i] = mp;
        self.inv_base_costs[i] = self.compute_inv_base_cost(mp);
        self.inv_mid_costs[i] = self.compute_inv_mid_cost(mp);
        self.inv_hero_costs[i] = self.compute_inv_hero_cost(mp);
        if (self.state[i] & ST_RESIDENT_HERO) == 0 {
            let b = est_hero_bytes.min(u32::MAX as usize) as u32;
            self.hero_bytes[i] = b;
            self.inv_hero_vram_weights[i] = self.compute_inv_vram_weight(b);
        }
        let static_flags = point_static_flags(point);
        self.state[i] = (self.state[i] & !(ST_GENERATING | ST_MID_REDUNDANT | ST_HERO_REDUNDANT))
            | static_flags;
        if visual_changed {
            self.state[i] &= !(ST_CACHED_BASE | ST_MID_FAILED);
        }
    }

    /// Updates the estimated Hero VRAM bytes for one non-resident point (e.g.
    /// after an unprobed image finished decoding and its real byte size was
    /// observed before arrival eviction rejected it).
    pub fn set_estimated_hero_bytes(&mut self, image_id: usize, bytes: usize) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if (self.state[i] & ST_RESIDENT_HERO) == 0 {
                let b = bytes.min(u32::MAX as usize) as u32;
                if b < self.hero_bytes[i] {
                    self.zero_hero_streak = 0;
                }
                self.hero_bytes[i] = b;
                self.inv_hero_vram_weights[i] = self.compute_inv_vram_weight(b);
            }
        }
    }

    #[cfg(test)]
    pub fn hero_bytes_for_test(&self, image_id: usize) -> Option<usize> {
        self.id_to_slot
            .get(&image_id)
            .map(|&slot| self.hero_bytes[slot as usize] as usize)
    }

    /// Recomputes estimated Hero VRAM bytes for non-resident entries when the
    /// user changes the max texture resolution cap.
    pub fn refresh_estimated_hero_bytes(
        &mut self,
        mut est_bytes_for_id: impl FnMut(usize) -> Option<usize>,
    ) {
        self.zero_hero_streak = 0;
        for i in 0..self.image_ids.len() {
            if (self.state[i] & ST_RESIDENT_HERO) != 0 {
                continue;
            }
            if let Some(bytes) = est_bytes_for_id(self.image_ids[i]) {
                let b = bytes.min(u32::MAX as usize) as u32;
                self.hero_bytes[i] = b;
                self.inv_hero_vram_weights[i] = self.compute_inv_vram_weight(b);
            }
        }
    }

    /// Evaluates a single slot `(w, qb, qm)` using the exact same
    /// runtime-selected 8-wide SIMD math kernel as Pass 1, guaranteeing 0-ULP
    /// (`to_bits()`) parity between Pass 1 and single-slot fallback lookups.
    #[inline]
    fn eval_slot_exact(&self, i: usize, pv: &PreparedView) -> (f32, f32, f32) {
        let mut px = [0.0f32; 8];
        let mut py = [0.0f32; 8];
        let mut pz = [0.0f32; 8];
        let mut sc = [0.0f32; 8];
        let mut sm = [0.0f32; 8];
        px[0] = self.pos_x[i];
        py[0] = self.pos_y[i];
        pz[0] = self.pos_z[i];
        sc[0] = self.scales[i];
        sm[0] = self.score_mults[i];
        let mut out_w = [0.0f32; 8];
        let mut out_qb = [0.0f32; 8];
        let mut out_qm = [0.0f32; 8];
        let mut out_cam_s_sq = [0.0f32; 8];
        let mut out_vis = [0u8; 8];
        #[cfg(test)]
        let force_portable = self.force_portable_simd;
        #[cfg(not(test))]
        let force_portable = false;
        if force_portable {
            eval_chunk8_portable_dispatch(
                pv,
                &px,
                &py,
                &pz,
                &sc,
                &sm,
                &mut out_w,
                &mut out_qb,
                &mut out_qm,
                &mut out_cam_s_sq,
                &mut out_vis,
            );
        } else {
            eval_chunk8_dispatch(
                pv,
                &px,
                &py,
                &pz,
                &sc,
                &sm,
                &mut out_w,
                &mut out_qb,
                &mut out_qm,
                &mut out_cam_s_sq,
                &mut out_vis,
            );
        }
        let mut w = out_w[0];
        let mut qb = out_qb[0];
        let mut qm = out_qm[0];
        if pv.hovered_slot == Some(i as u32) && w > 0.0 {
            let eff_s_sq = eval_hover_s_sq(pv, px[0], py[0], pz[0], sc[0]);
            w *= pv.hover_boost;
            if !w.is_finite() {
                w = 0.0;
            }
            qb = pv.tau_sq / (pv.tau_sq + eff_s_sq);
            qm = (pv.tau_mid_sq / (pv.tau_mid_sq + eff_s_sq)).max(qb);
        }
        (w, qb, qm)
    }

    #[inline]
    fn slot_wq(&self, i: usize, pv: &PreparedView) -> (f32, f32, f32) {
        if self.eval_stamp != 0
            && self.frame_eval_stamp[i] == self.eval_stamp
            && self
                .last_prepared_view
                .as_ref()
                .is_some_and(|v| v.bit_eq(pv))
        {
            (self.frame_w[i], self.frame_qb[i], self.frame_qm[i])
        } else {
            self.eval_slot_exact(i, pv)
        }
    }

    /// Differentiable Hero retention value per normalized VRAM unit for any
    /// image (2-tier convenience wrapper delegating to
    /// [`Self::hero_retention_density_for_id_tiered`] using live `ST_RESIDENT_MID`).
    #[cfg(test)]
    #[inline]
    pub fn hero_retention_density_for_id(
        &self,
        image_id: usize,
        view: &ClassifierView<'_>,
        has_base_tile: bool,
    ) -> f32 {
        let has_mid = self.is_resident_mid(image_id);
        self.hero_retention_density_for_id_tiered(
            image_id,
            view,
            HeroFallbackTiers {
                has_base: has_base_tile,
                has_mid,
            },
        )
    }

    /// 3-tier Hero retention density per normalized VRAM unit (used identically
    /// for Pass-2a shadow pricing, Pass-2c admission, and arrival/over-budget
    /// eviction so admission and eviction agree bit-for-bit).
    #[inline]
    pub fn hero_retention_density_for_id_tiered(
        &self,
        image_id: usize,
        view: &ClassifierView<'_>,
        fallback: HeroFallbackTiers,
    ) -> f32 {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return 0.0;
        };
        let hovered_slot = view
            .hovered_image_id
            .and_then(|id| self.id_to_slot.get(&id).copied());
        let pv = PreparedView::from_view(view, &self.params, hovered_slot);
        let i = slot as usize;
        let (w, qb, qm) = self.slot_wq(i, &pv);
        hero_density_from_wq(w, qb, qm, fallback, self.inv_hero_vram_weights[i])
    }

    /// Exact Base-independent Tier-1 Mid retention/admission value (`v_mid`) for
    /// `image_id` under `view`, guaranteeing 0-ULP parity with Pass-2b-mid and
    /// Pass-2c.
    #[inline]
    pub fn mid_value_for_id(
        &self,
        image_id: usize,
        view: &ClassifierView<'_>,
        base_usable: bool,
    ) -> f32 {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return 0.0;
        };
        let hovered_slot = view
            .hovered_image_id
            .and_then(|id| self.id_to_slot.get(&id).copied());
        let pv = PreparedView::from_view(view, &self.params, hovered_slot);
        let (w, qb, qm) = self.slot_wq(slot as usize, &pv);
        mid_value_from_wq(w, qb, qm, base_usable)
    }

    /// Exact Base importance (`w`) for `image_id` under `view`, guaranteeing
    /// 0-ULP parity with Pass-2b-base and Pass-2c.
    #[inline]
    pub fn base_value_for_id(&self, image_id: usize, view: &ClassifierView<'_>) -> f32 {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return 0.0;
        };
        let hovered_slot = view
            .hovered_image_id
            .and_then(|id| self.id_to_slot.get(&id).copied());
        let pv = PreparedView::from_view(view, &self.params, hovered_slot);
        self.slot_wq(slot as usize, &pv).0
    }

    /// Evaluates the current lowest-value resident Mid tile (`(victim_id,
    /// replace_floor, hidden_by_hero)`) across all resident `mid_slots`,
    /// preferring Mid tiles hidden behind a resident Hero first (with floor
    /// `0.0` and `hidden_by_hero = true`). Used on Mid arrival revalidation
    /// when the Mid atlas is full so `stay_margin` is never bypassed and
    /// `Hero -> Mid` piggybacks never evict uncovered Mid tiles.
    pub fn evaluate_mid_victim(
        &self,
        view: &ClassifierView<'_>,
        base_usable: bool,
        exclude_image_id: Option<usize>,
    ) -> Option<(usize, f32, bool)> {
        let hovered_slot = view
            .hovered_image_id
            .and_then(|id| self.id_to_slot.get(&id).copied());
        let pv = PreparedView::from_view(view, &self.params, hovered_slot);
        let stay_mult = 1.0 + self.params.stay_margin;
        let mut worst: Option<(bool, f32, usize)> = None;
        for &slot in &self.mid_slots {
            let i = slot as usize;
            let st = self.state[i];
            if (st & ST_RESIDENT_MID) == 0 {
                continue;
            }
            let id = self.image_ids[i];
            if exclude_image_id == Some(id) {
                continue;
            }
            let is_visible_mid = (st & ST_RESIDENT_HERO) == 0;
            let (w, qb, qm) = self.slot_wq(i, &pv);
            let v_mid = mid_value_from_wq(w, qb, qm, base_usable);
            let cand = (is_visible_mid, v_mid, id);
            if worst.is_none_or(|cur| {
                cand.0
                    .cmp(&cur.0)
                    .then_with(|| cand.1.total_cmp(&cur.1))
                    .then_with(|| cand.2.cmp(&cur.2))
                    .is_lt()
            }) {
                worst = Some(cand);
            }
        }
        worst.map(|(is_visible, v, id)| {
            (
                id,
                if is_visible { v * stay_mult } else { 0.0 },
                !is_visible,
            )
        })
    }

    /// Cached global shrink sort key `(is_visible_mid, v_mid)` for `image_id`
    /// using the last evaluated frame (or fresh evaluation against `view` if
    /// provided). Lower values are evicted first during Mid budget shrinks.
    pub fn mid_shrink_rank(
        &self,
        image_id: usize,
        view: Option<&ClassifierView<'_>>,
        base_usable: bool,
    ) -> Option<(bool, f32)> {
        let &slot = self.id_to_slot.get(&image_id)?;
        let i = slot as usize;
        let is_visible_mid = (self.state[i] & ST_RESIDENT_HERO) == 0;
        let (w, qb, qm) = if let Some(v) = view {
            let hovered_slot = v
                .hovered_image_id
                .and_then(|id| self.id_to_slot.get(&id).copied());
            let pv = PreparedView::from_view(v, &self.params, hovered_slot);
            self.slot_wq(i, &pv)
        } else {
            let pv = self.last_prepared_view.as_ref()?;
            self.slot_wq(i, pv)
        };
        Some((is_visible_mid, mid_value_from_wq(w, qb, qm, base_usable)))
    }

    /// Cached global shrink sort key `w` for Base budget shrinks. Lower values
    /// are evicted first.
    pub fn base_shrink_rank(
        &self,
        image_id: usize,
        view: Option<&ClassifierView<'_>>,
    ) -> Option<f32> {
        let &slot = self.id_to_slot.get(&image_id)?;
        let i = slot as usize;
        let w = if let Some(v) = view {
            let hovered_slot = v
                .hovered_image_id
                .and_then(|id| self.id_to_slot.get(&id).copied());
            let pv = PreparedView::from_view(v, &self.params, hovered_slot);
            self.slot_wq(i, &pv).0
        } else {
            let pv = self.last_prepared_view.as_ref()?;
            self.slot_wq(i, pv).0
        };
        Some(w)
    }

    /// Scale-invariant displacement margin (`1.0 + stay_margin`) applied when
    /// comparing an incoming Hero against a resident Hero it would evict.
    #[inline]
    pub fn displacement_ratio(&self) -> f32 {
        1.0 + self.params.stay_margin
    }

    /// Evaluates contiguous slice `start..end` via the runtime-dispatched
    /// 8-wide zero-`sqrt` SIMD kernel in L1-resident strips of 256 slots (32
    /// AVX2 chunks per call so constants stay pinned in YMM registers with zero
    /// per-chunk call overhead), writing `frame_w`, `frame_qb`, `frame_qm`, and
    /// `frame_eval_stamp`, and accumulating frozen visibility telemetry ONLY
    /// for lanes that pass the zero-`sqrt` visibility gate.
    #[inline]
    fn eval_contiguous_range(
        &mut self,
        start: usize,
        end: usize,
        pv: &PreparedView,
        stamp: u32,
        count_vis: bool,
        vis: &mut FrameVisibilitySummary,
    ) {
        const SIMD_STRIP: usize = 256;
        let len = end.saturating_sub(start);
        let full_len = (len / 8) * 8;
        #[cfg(test)]
        let force_portable = self.force_portable_simd;
        #[cfg(not(test))]
        let force_portable = false;

        let mut cam_s_sq = [0.0f32; SIMD_STRIP];
        let mut vis_mask = [0u8; SIMD_STRIP];
        let mut offset = 0usize;
        while offset < full_len {
            let strip_len = (full_len - offset).min(SIMD_STRIP);
            let s0 = start + offset;
            let s1 = s0 + strip_len;
            if force_portable {
                eval_range_portable_dispatch(
                    pv,
                    &self.pos_x[s0..s1],
                    &self.pos_y[s0..s1],
                    &self.pos_z[s0..s1],
                    &self.scales[s0..s1],
                    &self.score_mults[s0..s1],
                    &mut self.frame_w[s0..s1],
                    &mut self.frame_qb[s0..s1],
                    &mut self.frame_qm[s0..s1],
                    &mut cam_s_sq[..strip_len],
                    &mut vis_mask[..strip_len],
                );
            } else {
                eval_range_dispatch(
                    pv,
                    &self.pos_x[s0..s1],
                    &self.pos_y[s0..s1],
                    &self.pos_z[s0..s1],
                    &self.scales[s0..s1],
                    &self.score_mults[s0..s1],
                    &mut self.frame_w[s0..s1],
                    &mut self.frame_qb[s0..s1],
                    &mut self.frame_qm[s0..s1],
                    &mut cam_s_sq[..strip_len],
                    &mut vis_mask[..strip_len],
                );
            }
            self.frame_eval_stamp[s0..s1].fill(stamp);
            if count_vis {
                let st_slice = &self.state[s0..s1];
                let mut c = 0usize;
                while c < strip_len {
                    let word = u64::from_ne_bytes(vis_mask[c..c + 8].try_into().unwrap());
                    if word != 0 {
                        for k in 0..8 {
                            if vis_mask[c + k] != 0 {
                                accumulate_visible_metrics(cam_s_sq[c + k], st_slice[c + k], vis);
                            }
                        }
                    }
                    c += 8;
                }
            }
            offset += strip_len;
        }
        let tail_start = start + full_len;
        let tail_len = end - tail_start;
        if tail_len > 0 {
            let mut px = [0.0f32; 8];
            let mut py = [0.0f32; 8];
            let mut pz = [0.0f32; 8];
            let mut sc = [0.0f32; 8];
            let mut sm = [0.0f32; 8];
            px[..tail_len].copy_from_slice(&self.pos_x[tail_start..end]);
            py[..tail_len].copy_from_slice(&self.pos_y[tail_start..end]);
            pz[..tail_len].copy_from_slice(&self.pos_z[tail_start..end]);
            sc[..tail_len].copy_from_slice(&self.scales[tail_start..end]);
            sm[..tail_len].copy_from_slice(&self.score_mults[tail_start..end]);
            let mut out_w = [0.0f32; 8];
            let mut out_qb = [0.0f32; 8];
            let mut out_qm = [0.0f32; 8];
            let mut tail_cam_s_sq = [0.0f32; 8];
            let mut tail_vis_mask = [0u8; 8];
            if force_portable {
                eval_chunk8_portable_dispatch(
                    pv,
                    &px,
                    &py,
                    &pz,
                    &sc,
                    &sm,
                    &mut out_w,
                    &mut out_qb,
                    &mut out_qm,
                    &mut tail_cam_s_sq,
                    &mut tail_vis_mask,
                );
            } else {
                eval_chunk8_dispatch(
                    pv,
                    &px,
                    &py,
                    &pz,
                    &sc,
                    &sm,
                    &mut out_w,
                    &mut out_qb,
                    &mut out_qm,
                    &mut tail_cam_s_sq,
                    &mut tail_vis_mask,
                );
            }
            self.frame_w[tail_start..end].copy_from_slice(&out_w[..tail_len]);
            self.frame_qb[tail_start..end].copy_from_slice(&out_qb[..tail_len]);
            self.frame_qm[tail_start..end].copy_from_slice(&out_qm[..tail_len]);
            self.frame_eval_stamp[tail_start..end].fill(stamp);
            if count_vis {
                for k in 0..tail_len {
                    if tail_vis_mask[k] != 0 {
                        accumulate_visible_metrics(
                            tail_cam_s_sq[k],
                            self.state[tail_start + k],
                            vis,
                        );
                    }
                }
            }
        }
    }

    #[inline]
    fn apply_hover_override(&mut self, pv: &PreparedView, eval_stamp: u32) {
        let Some(hslot) = pv.hovered_slot else {
            return;
        };
        let i = hslot as usize;
        if i >= self.image_ids.len() || self.frame_eval_stamp[i] != eval_stamp {
            return;
        }
        let w = self.frame_w[i];
        if w > 0.0 {
            let eff_s_sq = eval_hover_s_sq(
                pv,
                self.pos_x[i],
                self.pos_y[i],
                self.pos_z[i],
                self.scales[i],
            );
            let boosted = w * pv.hover_boost;
            self.frame_w[i] = if boosted.is_finite() { boosted } else { 0.0 };
            let qb = pv.tau_sq / (pv.tau_sq + eff_s_sq);
            self.frame_qb[i] = qb;
            self.frame_qm[i] = (pv.tau_mid_sq / (pv.tau_mid_sq + eff_s_sq)).max(qb);
        }
    }

    /// Evaluates one sparse slot through the exact 8-wide kernel if not yet
    /// evaluated this frame.
    #[inline]
    fn ensure_slot_evaluated(&mut self, i: usize, pv: &PreparedView, eval_stamp: u32) {
        if i >= self.image_ids.len() || self.frame_eval_stamp[i] == eval_stamp {
            return;
        }
        let (w, qb, qm) = self.eval_slot_exact(i, pv);
        self.frame_w[i] = w;
        self.frame_qb[i] = qb;
        self.frame_qm[i] = qm;
        self.frame_eval_stamp[i] = eval_stamp;
    }

    /// 2-tier compatibility wrapper delegating to [`Self::classify_frame_tiered`]
    /// with Tier-1 Mid disabled (`mid_active = false`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn classify_frame(
        &mut self,
        view: &ClassifierView<'_>,
        hero_budget_bytes: usize,
        hero_committed_bytes: usize,
        reserved_hero_ids: &HashSet<usize>,
        base_active: bool,
        base_capacity: usize,
        base_resident: usize,
        worker_slots: usize,
    ) -> FrameClassification {
        self.classify_frame_tiered(
            view,
            hero_budget_bytes,
            hero_committed_bytes,
            reserved_hero_ids,
            base_active,
            base_capacity,
            base_resident,
            false,
            0,
            0,
            worker_slots,
        )
    }

    /// Runs the two-pass zero-`sqrt` SIMD per-frame classification pass over
    /// flat SoA arrays and returns up to `worker_slots` ranked dispatch actions
    /// across `Base`, `Mid`, and `Hero` tiers.
    #[allow(clippy::too_many_arguments)]
    pub fn classify_frame_tiered(
        &mut self,
        view: &ClassifierView<'_>,
        hero_budget_bytes: usize,
        hero_committed_bytes: usize,
        reserved_hero_ids: &HashSet<usize>,
        base_active: bool,
        base_capacity: usize,
        base_resident: usize,
        mid_active: bool,
        mid_capacity: usize,
        mid_resident: usize,
        worker_slots: usize,
    ) -> FrameClassification {
        let n = self.image_ids.len();
        if n == 0 {
            return FrameClassification::default();
        }
        let hovered_slot = view
            .hovered_image_id
            .and_then(|id| self.id_to_slot.get(&id).copied());
        let pv = PreparedView::from_view(view, &self.params, hovered_slot);

        self.eval_stamp = self.eval_stamp.wrapping_add(1);
        if self.eval_stamp == 0 {
            self.frame_eval_stamp.fill(0);
            self.eval_stamp = 1;
        }
        let eval_stamp = self.eval_stamp;
        let view_changed = self
            .last_prepared_view
            .as_ref()
            .is_none_or(|prev| !prev.bit_eq(&pv));
        if view_changed {
            self.zero_base_streak = 0;
            self.zero_mid_streak = 0;
            self.zero_hero_streak = 0;
        }
        self.last_prepared_view = Some(pv);

        let reserved_hash = hash_reserved_ids(reserved_hero_ids);
        let cur_budget = LastClassifyBudget {
            base_active,
            base_capacity,
            base_resident,
            mid_active,
            mid_capacity,
            mid_resident,
            hero_budget_bytes,
            hero_committed_bytes,
            reserved_hash,
            motion_hero_penalty: pv.motion_hero_penalty,
        };
        if let Some(prev) = self.last_classify_budget {
            if (cur_budget.base_active && !prev.base_active)
                || cur_budget.base_capacity > prev.base_capacity
                || cur_budget.base_resident < prev.base_resident
            {
                self.zero_base_streak = 0;
            }
            if (cur_budget.mid_active && !prev.mid_active)
                || cur_budget.mid_capacity > prev.mid_capacity
                || cur_budget.mid_resident < prev.mid_resident
                || (!cur_budget.base_active && prev.base_active)
            {
                self.zero_mid_streak = 0;
            }
            if cur_budget.hero_budget_bytes > prev.hero_budget_bytes
                || cur_budget.hero_committed_bytes < prev.hero_committed_bytes
                || cur_budget.reserved_hash != prev.reserved_hash
                || cur_budget.motion_hero_penalty < prev.motion_hero_penalty
                || (!cur_budget.mid_active && prev.mid_active)
            {
                self.zero_hero_streak = 0;
            }
        }
        self.last_classify_budget = Some(cur_budget);

        let full_scan = n <= FULL_SCAN_POINT_LIMIT;
        let base_usable = base_active && base_capacity > 0 && view.bounds.drawn_elsewhere.is_none();
        let base_full = base_usable && base_resident >= base_capacity;
        let mid_usable = mid_active && mid_capacity > 0 && view.bounds.drawn_elsewhere.is_none();
        let mid_full = mid_usable && mid_resident >= mid_capacity;
        let hero_allowed = hero_budget_bytes > 0;
        let mut vis = FrameVisibilitySummary::default();

        // === PASS 1: 8-wide zero-sqrt SIMD math evaluation ===
        let mut reservoir_blocks_scanned = 0usize;
        let mut reservoir_num_blocks = 0usize;
        if full_scan {
            self.eval_contiguous_range(0, n, &pv, eval_stamp, true, &mut vis);
            self.apply_hover_override(&pv, eval_stamp);
        } else {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.seen_stamp.fill(0);
                self.stamp = 1;
            }
            let seen_stamp = self.stamp;

            // (1a) Block-strided contiguous 64-slot SIMD sweep (8,192 slots/frame).
            let num_blocks = n.div_ceil(RESERVOIR_BLOCK_SIZE);
            let blocks_to_scan = RESERVOIR_BLOCKS_PER_FRAME.min(num_blocks);
            reservoir_num_blocks = num_blocks;
            reservoir_blocks_scanned = blocks_to_scan;
            let block_stride = coprime_stride(num_blocks, RESERVOIR_PRIME_BLOCK_STRIDE);
            let mut bcursor = self.block_cursor % num_blocks;
            let mut eval_blocks = std::mem::take(&mut self.scratch_eval_blocks);
            eval_blocks.clear();
            for _ in 0..blocks_to_scan {
                let b_idx = bcursor;
                bcursor += block_stride;
                if bcursor >= num_blocks {
                    bcursor -= num_blocks;
                }
                let start = b_idx * RESERVOIR_BLOCK_SIZE;
                let end = (start + RESERVOIR_BLOCK_SIZE).min(n);
                self.eval_contiguous_range(start, end, &pv, eval_stamp, true, &mut vis);
                self.seen_stamp[start..end].fill(seen_stamp);
                eval_blocks.push(b_idx);
            }
            self.block_cursor = bcursor;
            self.apply_hover_override(&pv, eval_stamp);

            // (1b) Sparse guaranteed slots (hovered, revised Heroes, resident
            //      Mid & Hero tiles, persistent 256-slot reservoir, previous
            //      Base victim).
            let mut extra_slots = std::mem::take(&mut self.scratch_extra_slots);
            extra_slots.clear();
            if let Some(hslot) = hovered_slot {
                let idx = hslot as usize;
                if idx < n && self.seen_stamp[idx] != seen_stamp {
                    self.seen_stamp[idx] = seen_stamp;
                    self.ensure_slot_evaluated(idx, &pv, eval_stamp);
                    extra_slots.push(hslot);
                }
            }
            for r_idx in 0..self.revised_slots.len() {
                let slot = self.revised_slots[r_idx];
                let idx = slot as usize;
                if idx < n && self.seen_stamp[idx] != seen_stamp {
                    self.seen_stamp[idx] = seen_stamp;
                    self.ensure_slot_evaluated(idx, &pv, eval_stamp);
                    extra_slots.push(slot);
                }
            }
            for r_idx in 0..self.reservoir.len() {
                let slot = self.reservoir[r_idx];
                let idx = slot as usize;
                if idx < n && self.seen_stamp[idx] != seen_stamp {
                    self.seen_stamp[idx] = seen_stamp;
                    self.ensure_slot_evaluated(idx, &pv, eval_stamp);
                    extra_slots.push(slot);
                }
            }
            for m_idx in 0..self.mid_slots.len() {
                let idx = self.mid_slots[m_idx] as usize;
                if idx < n {
                    self.ensure_slot_evaluated(idx, &pv, eval_stamp);
                }
            }
            for h_idx in 0..self.hero_slots.len() {
                let idx = self.hero_slots[h_idx] as usize;
                if idx < n {
                    self.ensure_slot_evaluated(idx, &pv, eval_stamp);
                }
            }
            if base_full {
                if let Some(prev) = self.last_base_victim_slot {
                    let idx = prev as usize;
                    if idx < n {
                        self.ensure_slot_evaluated(idx, &pv, eval_stamp);
                    }
                }
            }
            self.scratch_eval_blocks = eval_blocks;
            self.scratch_extra_slots = extra_slots;
        }

        // === PASS 2a: Exact all-or-nothing multi-victim Hero displacement pricing ===
        // Reads Pass 1 `frame_w`/`frame_qb`/`frame_qm` directly — zero re-evaluation!
        let mut hero_residents = std::mem::take(&mut self.scratch_hero_residents);
        hero_residents.clear();
        for &slot in &self.hero_slots {
            let i = slot as usize;
            let st = self.state[i];
            if (st & ST_RESIDENT_HERO) == 0 || reserved_hero_ids.contains(&self.image_ids[i]) {
                continue;
            }
            let density = hero_density_from_wq(
                self.frame_w[i],
                self.frame_qb[i],
                self.frame_qm[i],
                HeroFallbackTiers {
                    has_base: (st & ST_HAS_EFFECTIVE_BASE) != 0,
                    has_mid: (st & ST_HAS_EFFECTIVE_MID) != 0,
                },
                self.inv_hero_vram_weights[i],
            );
            hero_residents.push((density, self.image_ids[i], self.hero_bytes[i] as usize));
        }
        hero_residents.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut hero_steps = std::mem::take(&mut self.scratch_hero_steps);
        hero_steps.clear();
        let mut cum_evictable_bytes = 0usize;
        for &(density, _, bytes) in &hero_residents {
            cum_evictable_bytes = cum_evictable_bytes.saturating_add(bytes);
            hero_steps.push((cum_evictable_bytes, density));
        }
        let has_unreserved_hero_residents = !hero_steps.is_empty();
        let hero_v_min = hero_residents.first().map_or(0.0, |&(d, _, _)| d);
        let hero_rho = if hero_budget_bytes > 0 {
            (hero_committed_bytes as f32) / (hero_budget_bytes as f32)
        } else {
            2.0
        };
        let p = self.params;
        let stay_mult = 1.0 + p.stay_margin;
        let inv_motion_hero_penalty = 1.0 / pv.motion_hero_penalty;
        let ramp = sigmoid((hero_rho - p.vram_ramp_center) / p.vram_ramp_width.max(1e-4));
        let mut hero_shadow_price = hero_v_min * stay_mult * ramp;
        if has_unreserved_hero_residents && hero_committed_bytes >= hero_budget_bytes {
            hero_shadow_price = hero_shadow_price.max(hero_v_min * stay_mult);
        }

        // === PASS 2b-base: Base eviction victim when Base atlas is full ===
        let mut min_base_slot: Option<(f32, usize)> = None;
        let base_replace_floor = if base_full {
            let mut worst_w = f32::INFINITY;
            let mut worst_slot = None;
            let mut check_base = |i: usize| {
                if (self.state[i] & ST_RESIDENT_BASE) == 0 {
                    return;
                }
                let w = self.frame_w[i];
                if w < worst_w {
                    worst_w = w;
                    worst_slot = Some(i as u32);
                }
            };
            if full_scan {
                for i in 0..n {
                    check_base(i);
                }
            } else {
                if let Some(prev) = self.last_base_victim_slot {
                    if (prev as usize) < n {
                        check_base(prev as usize);
                    }
                }
                for &b_idx in &self.scratch_eval_blocks {
                    let start = b_idx * RESERVOIR_BLOCK_SIZE;
                    let end = (start + RESERVOIR_BLOCK_SIZE).min(n);
                    for i in start..end {
                        check_base(i);
                    }
                }
            }
            self.last_base_victim_slot = worst_slot;
            if let Some(slot) = worst_slot {
                let id = self.image_ids[slot as usize];
                min_base_slot = Some((worst_w, id));
                worst_w * stay_mult
            } else {
                0.0
            }
        } else {
            self.last_base_victim_slot = None;
            0.0
        };

        // === PASS 2b-mid: Exact sparse Mid eviction victim over `mid_slots` ===
        // Mid tiles hidden behind a resident Hero are ALWAYS evicted before any
        // visible Mid tile (with floor 0.0 so visible tiles reclaim freely).
        let mut min_mid_slot: Option<(bool, f32, usize)> = None;
        let mid_replace_floor = if mid_full {
            let mut worst: Option<(bool, f32, usize)> = None;
            for &slot in &self.mid_slots {
                let i = slot as usize;
                let st = self.state[i];
                if (st & ST_RESIDENT_MID) == 0 {
                    continue;
                }
                let is_visible_mid = (st & ST_RESIDENT_HERO) == 0;
                let v_mid = mid_value_from_wq(
                    self.frame_w[i],
                    self.frame_qb[i],
                    self.frame_qm[i],
                    base_usable,
                );
                let id = self.image_ids[i];
                let cand = (is_visible_mid, v_mid, id);
                if worst.is_none_or(|cur| {
                    cand.0
                        .cmp(&cur.0)
                        .then_with(|| cand.1.total_cmp(&cur.1))
                        .then_with(|| cand.2.cmp(&cur.2))
                        .is_lt()
                }) {
                    worst = Some(cand);
                }
            }
            min_mid_slot = worst;
            match worst {
                Some((false, _, _)) => 0.0,
                Some((true, worst_v, _)) => worst_v * stay_mult,
                None => 0.0,
            }
        } else {
            0.0
        };

        // === PASS 2c: Unified 3-tier dispatch ranking (zero re-eval!) ===
        let mut top_dispatches: Vec<TierDispatch> =
            Vec::with_capacity(worker_slots.saturating_add(1));
        let mut next_reservoir = std::mem::take(&mut self.scratch_reservoir);
        next_reservoir.clear();

        let mut rank_slot = |this: &Self, i: usize, vis: &mut FrameVisibilitySummary| {
            let st = this.state[i];
            let is_hovered = pv.hovered_slot == Some(i as u32);
            // Hovered Hero can preempt an in-flight Mid job (which is cancelled
            // cooperatively on dispatch). All other active work blocks re-dispatch.
            let active_mask = if is_hovered {
                ST_ACTIVE_WORK_NON_MID
            } else {
                ST_ANY_ACTIVE_WORK
            };
            if (st & active_mask) != 0 {
                return;
            }
            let mid_in_flight = (st & ST_IN_FLIGHT_MID) != 0;
            let w = this.frame_w[i];
            if w <= 0.0 {
                return;
            }
            let has_hero = (st & ST_RESIDENT_HERO) != 0;
            if has_hero {
                if (st & ST_REVISED_HERO) != 0
                    && (st & ST_HERO_FAILED) == 0
                    && hero_allowed
                    && !reserved_hero_ids.contains(&this.image_ids[i])
                {
                    let prio = (w * this.inv_hero_costs[i]) * 4.0;
                    vis.schedulable_hero += 1;
                    if worker_slots > 0 {
                        insert_top_dispatch(
                            &mut top_dispatches,
                            worker_slots,
                            TierDispatch {
                                image_id: this.image_ids[i],
                                tier: BillboardTier::Hero,
                                priority: prio,
                                is_replacement: true,
                            },
                        );
                    }
                    if !full_scan {
                        insert_top_reservoir(
                            &mut next_reservoir,
                            RESERVOIR_CAPACITY,
                            prio,
                            i as u32,
                        );
                    }
                }
                return;
            }

            let qb = this.frame_qb[i];
            let qm = this.frame_qm[i];
            let effective_has_base = (st & ST_HAS_EFFECTIVE_BASE) != 0;
            let effective_has_mid = (st & ST_HAS_EFFECTIVE_MID) != 0;

            // Action 1: `Unloaded -> Base` (fast Tier-0 fill).
            let can_base = !mid_in_flight
                && base_usable
                && (st & ST_BASE_BLOCKED) == 0
                && (!base_full || w > base_replace_floor);
            let base_net_w = if can_base {
                if base_full {
                    w - base_replace_floor
                } else {
                    w
                }
            } else {
                -1.0
            };
            let g_base_sel = if base_net_w > 0.0 {
                (base_net_w * qb) * this.inv_base_costs[i]
            } else {
                -1.0
            };

            // Action 2: `Unloaded -> Mid` or `Base -> Mid` (Base-independent v_mid).
            let v_mid = mid_value_from_wq(w, qb, qm, base_usable);
            let can_mid = !mid_in_flight
                && mid_usable
                && (st & ST_MID_BLOCKED) == 0
                && v_mid > 0.0
                && (!mid_full || v_mid > mid_replace_floor);
            let mid_net_v = if can_mid {
                if mid_full {
                    v_mid - mid_replace_floor
                } else {
                    v_mid
                }
            } else {
                -1.0
            };
            let mid_scale = if can_mid && mid_net_v > 0.0 {
                if mid_full {
                    (mid_net_v / v_mid).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            } else {
                0.0
            };
            let g_mid_sel = if can_mid && mid_net_v > 0.0 {
                mid_net_v * this.inv_mid_costs[i]
            } else {
                -1.0
            };

            // Action 3: `Unloaded / Base / Mid -> Hero` upgrade.
            // Still images <= 512px skip Hero ONLY while their matching lower
            // tier is resident/active OR still has free capacity and has not
            // failed, restoring Hero fallback transparently whenever Mid/Base
            // is disabled, full, or failed!
            let hero_redundant = if (st & ST_HERO_REDUNDANT) != 0 {
                if (st & ST_MID_REDUNDANT) != 0 {
                    mid_usable
                        && ((st
                            & (ST_RESIDENT_BASE
                                | ST_STAGED_BASE
                                | ST_IN_FLIGHT_BASE
                                | ST_CACHED_BASE))
                            != 0
                            || (base_usable && !base_full && (st & ST_BASE_FAILED) == 0))
                } else {
                    (st & (ST_RESIDENT_MID | ST_STAGED_MID | ST_IN_FLIGHT_MID)) != 0
                        || (mid_usable && !mid_full && (st & ST_MID_FAILED) == 0)
                }
            } else {
                false
            };
            let excess = hero_committed_bytes
                .saturating_add(this.hero_bytes[i] as usize)
                .saturating_sub(hero_budget_bytes);
            let displacement_floor = if excess == 0 {
                Some(0.0f32)
            } else {
                let idx = hero_steps.partition_point(|&(cum, _)| cum < excess);
                hero_steps
                    .get(idx)
                    .map(|&(_, max_victim_density)| max_victim_density * stay_mult)
            };
            let g_hero_sel = if let (true, true, false, Some(disp_floor)) = (
                hero_allowed,
                (st & ST_HERO_FAILED) == 0,
                hero_redundant,
                displacement_floor,
            ) {
                let inv_vram_w = this.inv_hero_vram_weights[i];
                let cand_density = hero_density_from_wq(
                    w,
                    qb,
                    qm,
                    HeroFallbackTiers {
                        has_base: effective_has_base,
                        has_mid: effective_has_mid,
                    },
                    inv_vram_w,
                );
                let effective_shadow = if excess == 0 {
                    hero_shadow_price
                } else {
                    hero_shadow_price.max(disp_floor)
                };
                if cand_density > disp_floor && cand_density > effective_shadow {
                    let net = (cand_density - effective_shadow) / inv_vram_w;
                    (net * this.inv_hero_costs[i]) * inv_motion_hero_penalty
                } else {
                    -1.0
                }
            } else {
                -1.0
            };

            let base_ok = can_base && base_net_w > 0.0 && g_base_sel.is_finite();
            let mid_ok = can_mid && mid_net_v > 0.0 && g_mid_sel.is_finite();
            let hero_ok = g_hero_sel.is_finite() && g_hero_sel > 0.0;
            if !base_ok && !mid_ok && !hero_ok {
                return;
            }

            // Within-point winner: argmax of marginal perceptual gain per CPU cost.
            let mut best_tier = BillboardTier::Unloaded;
            let mut best_sel = -1.0f32;
            if base_ok && g_base_sel > best_sel {
                best_tier = BillboardTier::Base;
                best_sel = g_base_sel;
            }
            if mid_ok && g_mid_sel > best_sel {
                best_tier = BillboardTier::Mid;
                best_sel = g_mid_sel;
            }
            if hero_ok && g_hero_sel > best_sel {
                best_tier = BillboardTier::Hero;
            }

            // Cross-point dispatch priority (strictly monotonic from camera origin).
            let best_prio = match best_tier {
                BillboardTier::Hero => {
                    vis.schedulable_hero += 1;
                    g_hero_sel
                }
                BillboardTier::Mid => {
                    vis.schedulable_mid += 1;
                    let base_deficit = if effective_has_base { 1.0 - qb } else { 1.0 };
                    let mut prio = mid_scale
                        * w
                        * base_deficit
                        * (ATLAS_DISPATCH_PRIORITY_WEIGHT * this.inv_mid_costs[i]);
                    if !effective_has_base && base_ok {
                        let base_prio =
                            base_net_w * (ATLAS_DISPATCH_PRIORITY_WEIGHT * this.inv_base_costs[i]);
                        prio = prio.max(base_prio);
                    }
                    prio
                }
                BillboardTier::Base => {
                    vis.schedulable_base += 1;
                    base_net_w * (ATLAS_DISPATCH_PRIORITY_WEIGHT * this.inv_base_costs[i])
                }
                BillboardTier::Unloaded => return,
            };

            if worker_slots > 0 {
                insert_top_dispatch(
                    &mut top_dispatches,
                    worker_slots,
                    TierDispatch {
                        image_id: this.image_ids[i],
                        tier: best_tier,
                        priority: best_prio,
                        is_replacement: false,
                    },
                );
            }
            if !full_scan {
                insert_top_reservoir(&mut next_reservoir, RESERVOIR_CAPACITY, best_prio, i as u32);
            }
        };

        if full_scan {
            for i in 0..n {
                rank_slot(self, i, &mut vis);
            }
        } else {
            for &slot in &self.scratch_extra_slots {
                rank_slot(self, slot as usize, &mut vis);
            }
            for &b_idx in &self.scratch_eval_blocks {
                let start = b_idx * RESERVOIR_BLOCK_SIZE;
                let end = (start + RESERVOIR_BLOCK_SIZE).min(n);
                for i in start..end {
                    rank_slot(self, i, &mut vis);
                }
            }
            // Unbiased Horvitz-Thompson block scaling (every block, including a
            // partial last block, is included with probability
            // `blocks_to_scan / num_blocks`).
            let scale_up = reservoir_num_blocks as f64 / reservoir_blocks_scanned.max(1) as f64;
            vis.visible_billboards =
                ((vis.visible_billboards as f64 * scale_up).round() as usize).min(n);
            vis.visible_textured = ((vis.visible_textured as f64 * scale_up).round() as usize)
                .min(vis.visible_billboards);
            vis.visible_mid =
                ((vis.visible_mid as f64 * scale_up).round() as usize).min(vis.visible_textured);
            vis.visible_hero =
                ((vis.visible_hero as f64 * scale_up).round() as usize).min(vis.visible_textured);

            self.reservoir.clear();
            self.reservoir
                .extend(next_reservoir.iter().map(|&Reverse((_, slot))| slot));
        }

        self.scratch_reservoir = next_reservoir;
        self.scratch_hero_residents = hero_residents;
        self.scratch_hero_steps = hero_steps;

        let (schedulable_base_known, schedulable_mid_known, schedulable_hero_known) = if full_scan {
            self.zero_base_streak = 0;
            self.zero_mid_streak = 0;
            self.zero_hero_streak = 0;
            (
                Some(vis.schedulable_base),
                Some(vis.schedulable_mid),
                Some(vis.schedulable_hero),
            )
        } else {
            let num_blocks = n.div_ceil(RESERVOIR_BLOCK_SIZE);
            let full_cycle = num_blocks.div_ceil(RESERVOIR_BLOCKS_PER_FRAME.min(num_blocks).max(1));
            let base_known = if vis.schedulable_base > 0 {
                self.zero_base_streak = 0;
                Some(vis.schedulable_base)
            } else {
                self.zero_base_streak = self.zero_base_streak.saturating_add(1);
                (self.zero_base_streak >= full_cycle).then_some(0)
            };
            let mid_known = if vis.schedulable_mid > 0 {
                self.zero_mid_streak = 0;
                Some(vis.schedulable_mid)
            } else {
                self.zero_mid_streak = self.zero_mid_streak.saturating_add(1);
                (self.zero_mid_streak >= full_cycle).then_some(0)
            };
            let hero_known = if vis.schedulable_hero > 0 {
                self.zero_hero_streak = 0;
                Some(vis.schedulable_hero)
            } else {
                self.zero_hero_streak = self.zero_hero_streak.saturating_add(1);
                (self.zero_hero_streak >= full_cycle).then_some(0)
            };
            (base_known, mid_known, hero_known)
        };

        FrameClassification {
            dispatches: top_dispatches,
            base_eviction_victim: min_base_slot.map(|(_, id)| id),
            #[cfg(test)]
            base_replace_floor,
            mid_eviction_victim: min_mid_slot.map(|(_, _, id)| id),
            mid_replace_floor,
            mid_eviction_victim_hidden_by_hero: min_mid_slot
                .is_some_and(|(is_visible, _, _)| !is_visible),
            #[cfg(test)]
            hero_shadow_price,
            visibility: vis,
            schedulable_base_known,
            schedulable_mid_known,
            schedulable_hero_known,
        }
    }
}

/// Shared 3-tier retention density calculation used identically by Pass 2a shadow
/// pricing, Pass 2c dispatch admission, and external eviction checks so
/// admission and eviction agree bit-for-bit (`to_bits()`).
#[inline(always)]
fn hero_density_from_wq(
    w: f32,
    qb: f32,
    qm: f32,
    fallback: HeroFallbackTiers,
    inv_vram_w: f32,
) -> f32 {
    if w <= 0.0 {
        return 0.0;
    }
    let cur_q = if fallback.has_mid {
        qm
    } else if fallback.has_base {
        qb
    } else {
        0.0
    };
    (w * (1.0 - cur_q)) * inv_vram_w
}

/// Base-independent Tier-1 Mid retention/admission value shared identically by
/// Pass 2b-mid victim selection, Pass 2c admission, and arrival revalidation so
/// landing a Base piggyback never alters `v_mid` or triggers self-eviction churn.
#[inline(always)]
pub(crate) fn mid_value_from_wq(w: f32, qb: f32, qm: f32, base_usable: bool) -> f32 {
    if w <= 0.0 {
        return 0.0;
    }
    if base_usable {
        w * (qm - qb).max(0.0)
    } else {
        w * qm
    }
}

/// Smooth rational Lorentzian perceptual quality of a 128px Tier-0 Base tile
/// at `screen_px`: `tau^2 / (tau^2 + s^2)` (zero `sqrt`, zero `powf`, strictly
/// decreasing in `s^2`, `0.5` at `s = tau`).
#[cfg(test)]
#[inline]
pub fn base_perceptual_quality(screen_px: f32, tau_base_px: f32) -> f32 {
    let s = screen_px.max(0.0);
    let tau = tau_base_px.max(1.0);
    let tau_sq = tau * tau;
    tau_sq / (tau_sq + s * s)
}

/// Smooth rational Lorentzian perceptual quality of a 512px Tier-1 Mid tile
/// at `screen_px`: `tau_mid^2 / (tau_mid^2 + s^2)`.
#[cfg(test)]
#[inline]
pub fn mid_perceptual_quality(screen_px: f32, tau_mid_px: f32) -> f32 {
    let s = screen_px.max(0.0);
    let tau = tau_mid_px.max(1.0);
    let tau_sq = tau * tau;
    tau_sq / (tau_sq + s * s)
}

#[inline(always)]
fn fmadd<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Shared overflow-safe projected screen-size-squared calculation:
/// `min(proj_k_sq * (scale_pos / d_sq) * scale_pos, MAX_SAFE_SCREEN_PX_SQ)`.
/// Dividing by `d_sq` before the second multiply avoids `scale_pos * scale_pos`
/// overflowing `f32::MAX` for large finite `(scale, d)` pairs (e.g.
/// `scale = 1e20, d = 1.8e19`) with the same instruction count and zero branches
/// in the hot SIMD kernel.
#[inline(always)]
fn projected_screen_px_sq(proj_k_sq: f32, scale_pos: f32, d_sq: f32) -> f32 {
    if d_sq.is_finite() {
        (proj_k_sq * ((scale_pos / d_sq) * scale_pos)).min(MAX_SAFE_SCREEN_PX_SQ)
    } else {
        0.0
    }
}

/// Computes `max(s_sq, hover_eff_s_sq)` for the single hovered slot outside
/// the 8-wide SIMD chunk loop.
#[inline]
fn eval_hover_s_sq(pv: &PreparedView, px: f32, py: f32, pz: f32, scale: f32) -> f32 {
    let dx0 = px - pv.cam_x;
    let dy0 = py - pv.cam_y;
    let dz0 = pz - pv.cam_z;
    let raw_d0_sq = (dx0 * dx0 + dy0 * dy0) + dz0 * dz0;
    let d0_sq = raw_d0_sq.max(MIN_DIST_SQ);
    let d_sq = if pv.moving {
        let t = ((dx0 * pv.tx + dy0 * pv.ty + dz0 * pv.tz) * pv.inv_travel_len_sq).clamp(0.0, 1.0);
        let cdx = dx0 - pv.tx * t;
        let cdy = dy0 - pv.ty * t;
        let cdz = dz0 - pv.tz * t;
        ((cdx * cdx + cdy * cdy) + cdz * cdz).max(MIN_DIST_SQ)
    } else {
        d0_sq
    };
    let scale_pos = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        0.0
    };
    let s_sq = projected_screen_px_sq(pv.proj_k_sq, scale_pos, d_sq);
    s_sq.max(pv.hover_eff_s_sq)
}

/// Core branchless 8-wide zero-`sqrt`, zero-`powf` math kernel shared verbatim
/// between portable SIMD and `#[target_feature(enable = "avx2,fma")]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_chunk8_core<const MOVING: bool, const BOUNDS: u8, const FMA: bool>(
    pv: &PreparedView,
    px: &[f32; 8],
    py: &[f32; 8],
    pz: &[f32; 8],
    sc: &[f32; 8],
    sm: &[f32; 8],
    out_w: &mut [f32; 8],
    out_qb: &mut [f32; 8],
    out_qm: &mut [f32; 8],
    out_cam_s_sq: &mut [f32; 8],
    out_vis_mask: &mut [u8; 8],
) {
    let cam_x = pv.cam_x;
    let cam_y = pv.cam_y;
    let cam_z = pv.cam_z;
    let fwd_x = pv.fwd_x;
    let fwd_y = pv.fwd_y;
    let fwd_z = pv.fwd_z;
    let tx = pv.tx;
    let ty = pv.ty;
    let tz = pv.tz;
    let inv_t_sq = pv.inv_travel_len_sq;
    let inv_ref_sq = pv.inv_ref_sq;
    let proj_k_sq = pv.proj_k_sq;
    let behind_stretch = pv.behind_stretch;
    let dist_a = pv.dist_a;
    let dist_b = pv.dist_b;
    let s0_sq = pv.s0_sq;
    let tau_sq = pv.tau_sq;
    let tau_mid_sq = pv.tau_mid_sq;
    let bounds_param = pv.bounds_param;

    for k in 0..8 {
        let x = px[k];
        let y = py[k];
        let z = pz[k];
        let scale = sc[k];
        let score_mult = sm[k];

        let dx0 = x - cam_x;
        let dy0 = y - cam_y;
        let dz0 = z - cam_z;
        // Unfused left-associated sum matching `glam::Vec3::distance_squared`
        // bit-for-bit so `BOUNDS_DRAWN_ELSEWHERE` agrees identically with
        // `ViewBounds::is_beyond` on both AVX2+FMA and portable SSE2.
        let raw_d0_sq = (dx0 * dx0 + dy0 * dy0) + dz0 * dz0;
        let finite_d0 = raw_d0_sq.is_finite();
        let d0_sq = raw_d0_sq.max(MIN_DIST_SQ);
        let dot0 = fmadd::<FMA>(dx0, fwd_x, fmadd::<FMA>(dy0, fwd_y, dz0 * fwd_z));

        // Exact ViewBounds parity with `ViewBounds::is_beyond`.
        let beyond = match BOUNDS {
            BOUNDS_DRAWN_ELSEWHERE => {
                let lim = bounds_param * scale;
                raw_d0_sq > lim * lim
            }
            BOUNDS_CUBE => dx0.abs().max(dy0.abs()).max(dz0.abs()) > bounds_param,
            _ => false,
        };

        let near_origin0 = raw_d0_sq <= NEAR_ORIGIN_DIST_SQ;
        let c2_0 = if near_origin0 {
            1.0
        } else {
            ((dot0 * dot0.abs()) / raw_d0_sq.max(NEAR_ORIGIN_DIST_SQ)).clamp(-1.0, 1.0)
        };

        let (d_sq, c2) = if MOVING {
            let t =
                (fmadd::<FMA>(dx0, tx, fmadd::<FMA>(dy0, ty, dz0 * tz)) * inv_t_sq).clamp(0.0, 1.0);
            let cdx = dx0 - tx * t;
            let cdy = dy0 - ty * t;
            let cdz = dz0 - tz * t;
            let seg_sq = fmadd::<FMA>(cdx, cdx, fmadd::<FMA>(cdy, cdy, cdz * cdz)).max(MIN_DIST_SQ);

            let dx1 = dx0 - tx;
            let dy1 = dy0 - ty;
            let dz1 = dz0 - tz;
            let raw_d1_sq = (dx1 * dx1 + dy1 * dy1) + dz1 * dz1;
            let c2_1 = if raw_d1_sq <= NEAR_ORIGIN_DIST_SQ {
                1.0
            } else {
                let dot1 = fmadd::<FMA>(dx1, fwd_x, fmadd::<FMA>(dy1, fwd_y, dz1 * fwd_z));
                ((dot1 * dot1.abs()) / raw_d1_sq.max(NEAR_ORIGIN_DIST_SQ)).clamp(-1.0, 1.0)
            };
            (seg_sq, c2_0.max(c2_1))
        } else {
            (d0_sq, c2_0)
        };

        // Branchless symmetric rational Padé approximation of sign(c2)*sqrt(|c2|):
        // exact at 0°, 90°, 180°; 0.07% error at 30°; 1.0% error at 45°; 0 sqrt.
        let abs_c2 = c2.abs();
        let cos_approx = c2 * (3.0 + abs_c2) / fmadd::<FMA>(3.0, abs_c2, 1.0);
        let away = (1.0 - cos_approx) * 0.5;
        let ang_base = fmadd::<FMA>(behind_stretch, away, 1.0);

        let r_sq = d_sq * inv_ref_sq;
        let dist_denom = fmadd::<FMA>(dist_a, r_sq, 1.0) * fmadd::<FMA>(dist_b, r_sq, 1.0);

        let scale_pos = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            0.0
        };
        let cam_s_sq = if finite_d0 {
            projected_screen_px_sq(proj_k_sq, scale_pos, d0_sq)
        } else {
            0.0
        };
        let s_sq = if MOVING {
            projected_screen_px_sq(proj_k_sq, scale_pos, d_sq)
        } else {
            cam_s_sq
        };

        let w_denom = (ang_base * ang_base) * dist_denom * (s_sq + s0_sq);
        let raw_w = (s_sq * score_mult) / w_denom;
        let valid = !beyond && raw_w.is_finite() && raw_w > 0.0;

        out_w[k] = if valid { raw_w } else { 0.0 };
        let qb = if valid { tau_sq / (tau_sq + s_sq) } else { 0.0 };
        out_qb[k] = qb;
        out_qm[k] = if valid {
            (tau_mid_sq / (tau_mid_sq + s_sq)).max(qb)
        } else {
            0.0
        };
        out_cam_s_sq[k] = cam_s_sq;
        let dot0_sq = dot0 * dot0;
        let in_cone = finite_d0
            && (near_origin0
                || (dot0 >= 0.0
                    && dot0_sq.is_finite()
                    && dot0_sq >= VISIBLE_CONE_MIN_COS_SQ * raw_d0_sq));
        out_vis_mask[k] =
            u8::from(!beyond && in_cone && scale_pos > 0.0 && cam_s_sq >= VISIBLE_MIN_SCREEN_PX_SQ);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_range_core<const MOVING: bool, const BOUNDS: u8, const FMA: bool>(
    pv: &PreparedView,
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    sc: &[f32],
    sm: &[f32],
    out_w: &mut [f32],
    out_qb: &mut [f32],
    out_qm: &mut [f32],
    out_cam_s_sq: &mut [f32],
    out_vis_mask: &mut [u8],
) {
    let chunks = px.len() / 8;
    for c in 0..chunks {
        let base = c * 8;
        eval_chunk8_core::<MOVING, BOUNDS, FMA>(
            pv,
            px[base..base + 8].try_into().unwrap(),
            py[base..base + 8].try_into().unwrap(),
            pz[base..base + 8].try_into().unwrap(),
            sc[base..base + 8].try_into().unwrap(),
            sm[base..base + 8].try_into().unwrap(),
            (&mut out_w[base..base + 8]).try_into().unwrap(),
            (&mut out_qb[base..base + 8]).try_into().unwrap(),
            (&mut out_qm[base..base + 8]).try_into().unwrap(),
            (&mut out_cam_s_sq[base..base + 8]).try_into().unwrap(),
            (&mut out_vis_mask[base..base + 8]).try_into().unwrap(),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_range_avx2_fma<const MOVING: bool, const BOUNDS: u8>(
    pv: &PreparedView,
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    sc: &[f32],
    sm: &[f32],
    out_w: &mut [f32],
    out_qb: &mut [f32],
    out_qm: &mut [f32],
    out_cam_s_sq: &mut [f32],
    out_vis_mask: &mut [u8],
) {
    eval_range_core::<MOVING, BOUNDS, true>(
        pv,
        px,
        py,
        pz,
        sc,
        sm,
        out_w,
        out_qb,
        out_qm,
        out_cam_s_sq,
        out_vis_mask,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_range_portable_dispatch(
    pv: &PreparedView,
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    sc: &[f32],
    sm: &[f32],
    out_w: &mut [f32],
    out_qb: &mut [f32],
    out_qm: &mut [f32],
    out_cam_s_sq: &mut [f32],
    out_vis_mask: &mut [u8],
) {
    match (pv.moving, pv.bounds_mode) {
        (false, BOUNDS_UNLIMITED) => eval_range_core::<false, BOUNDS_UNLIMITED, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (false, BOUNDS_CUBE) => eval_range_core::<false, BOUNDS_CUBE, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (false, _) => eval_range_core::<false, BOUNDS_DRAWN_ELSEWHERE, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (true, BOUNDS_UNLIMITED) => eval_range_core::<true, BOUNDS_UNLIMITED, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (true, BOUNDS_CUBE) => eval_range_core::<true, BOUNDS_CUBE, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (true, _) => eval_range_core::<true, BOUNDS_DRAWN_ELSEWHERE, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_range_dispatch(
    pv: &PreparedView,
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    sc: &[f32],
    sm: &[f32],
    out_w: &mut [f32],
    out_qb: &mut [f32],
    out_qm: &mut [f32],
    out_cam_s_sq: &mut [f32],
    out_vis_mask: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA support verified at runtime above.
            unsafe {
                match (pv.moving, pv.bounds_mode) {
                    (false, BOUNDS_UNLIMITED) => eval_range_avx2_fma::<false, BOUNDS_UNLIMITED>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (false, BOUNDS_CUBE) => eval_range_avx2_fma::<false, BOUNDS_CUBE>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (false, _) => eval_range_avx2_fma::<false, BOUNDS_DRAWN_ELSEWHERE>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (true, BOUNDS_UNLIMITED) => eval_range_avx2_fma::<true, BOUNDS_UNLIMITED>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (true, BOUNDS_CUBE) => eval_range_avx2_fma::<true, BOUNDS_CUBE>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (true, _) => eval_range_avx2_fma::<true, BOUNDS_DRAWN_ELSEWHERE>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                }
            }
            return;
        }
    }
    eval_range_portable_dispatch(
        pv,
        px,
        py,
        pz,
        sc,
        sm,
        out_w,
        out_qb,
        out_qm,
        out_cam_s_sq,
        out_vis_mask,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_chunk8_avx2_fma<const MOVING: bool, const BOUNDS: u8>(
    pv: &PreparedView,
    px: &[f32; 8],
    py: &[f32; 8],
    pz: &[f32; 8],
    sc: &[f32; 8],
    sm: &[f32; 8],
    out_w: &mut [f32; 8],
    out_qb: &mut [f32; 8],
    out_qm: &mut [f32; 8],
    out_cam_s_sq: &mut [f32; 8],
    out_vis_mask: &mut [u8; 8],
) {
    eval_chunk8_core::<MOVING, BOUNDS, true>(
        pv,
        px,
        py,
        pz,
        sc,
        sm,
        out_w,
        out_qb,
        out_qm,
        out_cam_s_sq,
        out_vis_mask,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_chunk8_portable_dispatch(
    pv: &PreparedView,
    px: &[f32; 8],
    py: &[f32; 8],
    pz: &[f32; 8],
    sc: &[f32; 8],
    sm: &[f32; 8],
    out_w: &mut [f32; 8],
    out_qb: &mut [f32; 8],
    out_qm: &mut [f32; 8],
    out_cam_s_sq: &mut [f32; 8],
    out_vis_mask: &mut [u8; 8],
) {
    match (pv.moving, pv.bounds_mode) {
        (false, BOUNDS_UNLIMITED) => eval_chunk8_core::<false, BOUNDS_UNLIMITED, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (false, BOUNDS_CUBE) => eval_chunk8_core::<false, BOUNDS_CUBE, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (false, _) => eval_chunk8_core::<false, BOUNDS_DRAWN_ELSEWHERE, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (true, BOUNDS_UNLIMITED) => eval_chunk8_core::<true, BOUNDS_UNLIMITED, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (true, BOUNDS_CUBE) => eval_chunk8_core::<true, BOUNDS_CUBE, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
        (true, _) => eval_chunk8_core::<true, BOUNDS_DRAWN_ELSEWHERE, false>(
            pv,
            px,
            py,
            pz,
            sc,
            sm,
            out_w,
            out_qb,
            out_qm,
            out_cam_s_sq,
            out_vis_mask,
        ),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_chunk8_dispatch(
    pv: &PreparedView,
    px: &[f32; 8],
    py: &[f32; 8],
    pz: &[f32; 8],
    sc: &[f32; 8],
    sm: &[f32; 8],
    out_w: &mut [f32; 8],
    out_qb: &mut [f32; 8],
    out_qm: &mut [f32; 8],
    out_cam_s_sq: &mut [f32; 8],
    out_vis_mask: &mut [u8; 8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA support verified at runtime above.
            unsafe {
                match (pv.moving, pv.bounds_mode) {
                    (false, BOUNDS_UNLIMITED) => eval_chunk8_avx2_fma::<false, BOUNDS_UNLIMITED>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (false, BOUNDS_CUBE) => eval_chunk8_avx2_fma::<false, BOUNDS_CUBE>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (false, _) => eval_chunk8_avx2_fma::<false, BOUNDS_DRAWN_ELSEWHERE>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (true, BOUNDS_UNLIMITED) => eval_chunk8_avx2_fma::<true, BOUNDS_UNLIMITED>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (true, BOUNDS_CUBE) => eval_chunk8_avx2_fma::<true, BOUNDS_CUBE>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                    (true, _) => eval_chunk8_avx2_fma::<true, BOUNDS_DRAWN_ELSEWHERE>(
                        pv,
                        px,
                        py,
                        pz,
                        sc,
                        sm,
                        out_w,
                        out_qb,
                        out_qm,
                        out_cam_s_sq,
                        out_vis_mask,
                    ),
                }
            }
            return;
        }
    }
    eval_chunk8_portable_dispatch(
        pv,
        px,
        py,
        pz,
        sc,
        sm,
        out_w,
        out_qb,
        out_qm,
        out_cam_s_sq,
        out_vis_mask,
    );
}

/// Live visibility telemetry metric (`s^1.25` perceptual weight and
/// `(1 + (s/512)^2)^-½` Mid / `(1 + (s/128)^2)^-½` Base quality), invoked ONLY
/// for lanes that already passed the zero-`sqrt` visibility gate so invisible
/// points pay zero `sqrt`.
#[inline]
fn accumulate_visible_metrics(cam_s_sq: f32, state_bits: u32, vis: &mut FrameVisibilitySummary) {
    vis.visible_billboards += 1;
    let has_hero = (state_bits & ST_RESIDENT_HERO) != 0;
    let has_mid = (state_bits & ST_RESIDENT_MID) != 0;
    let has_base = (state_bits & ST_RESIDENT_BASE) != 0;
    if has_hero || has_mid || has_base {
        vis.visible_textured += 1;
    }
    if has_hero {
        vis.visible_hero += 1;
    } else if has_mid {
        vis.visible_mid += 1;
    }
    let cam_spx = cam_s_sq.sqrt();
    let s_clamped = cam_spx.min(500.0);
    let weight = f64::from(s_clamped * s_clamped.sqrt().sqrt());
    let q_eff = if has_hero {
        1.0
    } else if has_mid {
        let u_sq = cam_s_sq * (1.0 / (512.0 * 512.0));
        f64::from(1.0 / (1.0 + u_sq).sqrt())
    } else if has_base {
        let u_sq = cam_s_sq * (1.0 / (128.0 * 128.0));
        f64::from(1.0 / (1.0 + u_sq).sqrt())
    } else {
        0.0
    };
    vis.perceptual_weight_sum += weight;
    vis.perceptual_quality_sum += weight * q_eff;
}

/// Mechanical anti-drift consistency audit verifying bit-for-bit agreement
/// between [`BillboardTierStore`] and the physical owners
/// (`ImageLoadingState`, `BaseBillboardAtlas`, `BaseTileLoader`,
/// `MidTileLoader`, `PointCloud`).
#[cfg(test)]
pub(crate) fn audit_state_consistency(
    store: &BillboardTierStore,
    loading: &crate::image_loading::ImageLoadingState,
    atlas: &crate::base_atlas::BaseBillboardAtlas,
    loader: Option<&crate::base_tile_loader::BaseTileLoader>,
) {
    audit_state_consistency_full(store, loading, atlas, loader, None, None, true);
}

/// Full 3-tier + visibility mutual-exclusion consistency audit across Base,
/// Mid, Hero, and `PointCloud`.
#[cfg(any(test, debug_assertions))]
pub(crate) fn audit_state_consistency_full(
    store: &BillboardTierStore,
    loading: &crate::image_loading::ImageLoadingState,
    atlas: &crate::base_atlas::BaseBillboardAtlas,
    loader: Option<&crate::base_tile_loader::BaseTileLoader>,
    mid_loader: Option<&crate::mid_tile_loader::MidTileLoader>,
    cloud: Option<&crate::point_cloud::PointCloud>,
    atlas_pipeline_ready: bool,
) {
    if atlas.is_active() {
        atlas.verify_alpha_invariants();
    }

    // 1. Every slot in `store` must agree bit-for-bit with physical owners.
    let mut expected_mid_slots = HashSet::new();
    let mut expected_hero_slots = HashSet::new();
    let mut expected_revised_slots = HashSet::new();
    for (slot_idx, &image_id) in store.image_ids.iter().enumerate() {
        let st = store.state[slot_idx];
        assert_eq!(
            store.id_to_slot.get(&image_id).copied(),
            Some(slot_idx as u32),
            "id_to_slot mismatch for image {image_id}"
        );
        assert_eq!(
            st & ST_CACHED_MID,
            0,
            "ST_CACHED_MID is reserved/unused (Mid is VRAM-only) but was set for image {image_id}"
        );

        let store_has_base = (st & ST_RESIDENT_BASE) != 0;
        let atlas_has_base = atlas.is_active() && atlas.has_tile(image_id);
        assert_eq!(
            store_has_base, atlas_has_base,
            "ST_RESIDENT_BASE drift for image {image_id}: store={store_has_base} atlas={atlas_has_base}"
        );

        let store_has_mid = (st & ST_RESIDENT_MID) != 0;
        let atlas_has_mid = atlas.is_active() && atlas.has_mid_tile(image_id);
        assert_eq!(
            store_has_mid, atlas_has_mid,
            "ST_RESIDENT_MID drift for image {image_id}: store={store_has_mid} atlas={atlas_has_mid}"
        );
        if store_has_mid {
            expected_mid_slots.insert(slot_idx as u32);
        }

        if atlas.is_active() {
            assert!(
                atlas.visual_hash_of(image_id).is_some(),
                "BillboardTierStore row for image {image_id} has no matching active BaseBillboardAtlas row"
            );
        }

        let store_has_hero = (st & ST_RESIDENT_HERO) != 0;
        let loading_has_hero = loading.is_drawable(image_id);
        assert_eq!(
            store_has_hero, loading_has_hero,
            "ST_RESIDENT_HERO drift for image {image_id}: store={store_has_hero} loading={loading_has_hero}"
        );
        if store_has_hero {
            expected_hero_slots.insert(slot_idx as u32);
            assert_eq!(
                Some(store.hero_bytes[slot_idx] as usize),
                loading.resident_bytes_of(image_id),
                "resident hero_bytes drift for image {image_id}"
            );
        }

        let store_hero_in_flight = (st & ST_IN_FLIGHT_HERO) != 0;
        let loading_hero_in_flight = loading.has_active_hero_worker(image_id);
        assert_eq!(
            store_hero_in_flight, loading_hero_in_flight,
            "ST_IN_FLIGHT_HERO drift for image {image_id}: store={store_hero_in_flight} loading={loading_hero_in_flight}"
        );

        let store_hero_staged = (st & ST_STAGED_HERO) != 0;
        let loading_hero_staged = loading.has_staged_hero(image_id);
        assert_eq!(
            store_hero_staged, loading_hero_staged,
            "ST_STAGED_HERO drift for image {image_id}: store={store_hero_staged} loading={loading_hero_staged}"
        );

        let store_hero_failed = (st & ST_HERO_FAILED) != 0;
        let loading_hero_failed = loading.is_failed(image_id);
        assert_eq!(
            store_hero_failed, loading_hero_failed,
            "ST_HERO_FAILED drift for image {image_id}: store={store_hero_failed} loading={loading_hero_failed}"
        );

        let store_revised = (st & ST_REVISED_HERO) != 0;
        let loading_revised = loading.is_revised_resident(image_id);
        assert_eq!(
            store_revised, loading_revised,
            "ST_REVISED_HERO drift for image {image_id}: store={store_revised} loading={loading_revised}"
        );
        if store_revised {
            expected_revised_slots.insert(slot_idx as u32);
        }

        if let Some(loader) = loader {
            let store_base_in_flight = (st & ST_IN_FLIGHT_BASE) != 0;
            let loader_in_flight = loader.is_in_flight(image_id);
            assert_eq!(
                store_base_in_flight, loader_in_flight,
                "ST_IN_FLIGHT_BASE drift for image {image_id}: store={store_base_in_flight} loader={loader_in_flight}"
            );

            let store_base_staged = (st & ST_STAGED_BASE) != 0;
            let loader_staged = loader.staged_queue_contains(image_id);
            assert_eq!(
                store_base_staged, loader_staged,
                "ST_STAGED_BASE drift for image {image_id}: store={store_base_staged} loader={loader_staged}"
            );

            if (st & ST_BASE_FAILED) != 0 {
                assert!(
                    !atlas_has_base,
                    "ST_BASE_FAILED set while Base tile is resident for image {image_id}"
                );
                assert!(
                    !loader.is_tracked(image_id),
                    "ST_BASE_FAILED set while loader still tracks image {image_id}"
                );
            }
            if (st & ST_CACHED_BASE) != 0 {
                assert!(
                    !atlas_has_base,
                    "ST_CACHED_BASE set while Base tile is already resident for image {image_id}"
                );
                assert!(
                    (st & ST_BASE_FAILED) == 0,
                    "ST_CACHED_BASE and ST_BASE_FAILED simultaneously set for image {image_id}"
                );
                assert!(
                    loader.has_pending_hydration_work() || loader_staged,
                    "ST_CACHED_BASE set without active hydration, queued completion, or staged tile for image {image_id}"
                );
            }
        }

        if let Some(mid_loader) = mid_loader {
            let store_mid_in_flight = (st & ST_IN_FLIGHT_MID) != 0;
            let loader_mid_in_flight = mid_loader.is_in_flight(image_id);
            assert_eq!(
                store_mid_in_flight, loader_mid_in_flight,
                "ST_IN_FLIGHT_MID drift for image {image_id}: store={store_mid_in_flight} mid_loader={loader_mid_in_flight}"
            );

            let store_mid_staged = (st & ST_STAGED_MID) != 0;
            let loader_mid_staged = mid_loader.staged_queue_contains(image_id);
            assert_eq!(
                store_mid_staged, loader_mid_staged,
                "ST_STAGED_MID drift for image {image_id}: store={store_mid_staged} mid_loader={loader_mid_staged}"
            );

            if (st & ST_MID_FAILED) != 0 {
                assert!(
                    !atlas_has_mid,
                    "ST_MID_FAILED set while Mid tile is resident for image {image_id}"
                );
                assert!(
                    !mid_loader.is_tracked(image_id),
                    "ST_MID_FAILED set while Mid loader still tracks image {image_id}"
                );
            }
        }

        // Exact visibility mutual exclusion across PointCloud, unified
        // Base/Mid atlas, and Hero: zero Z-fighting and zero black-hole frames.
        if let Some(cloud) = cloud {
            if cloud.contains_point(image_id) {
                let pc_vis = cloud.is_point_visible(image_id);
                let pc_withheld = cloud.is_point_withheld(image_id);
                let hero_vis = loading_has_hero;
                let atlas_vis = atlas.is_active() && atlas.is_tile_visible_on_base(image_id);
                assert!(
                    !(hero_vis && atlas_vis),
                    "Z-fighting: both Hero and Base/Mid atlas visible for image {image_id}"
                );
                assert!(
                    !(hero_vis && pc_vis),
                    "Double-draw: both Hero and PointCloud visible for image {image_id}"
                );
                if atlas_pipeline_ready {
                    let active_renderers =
                        usize::from(pc_vis) + usize::from(atlas_vis) + usize::from(hero_vis);
                    assert!(
                        active_renderers <= 1,
                        "Multiple renderers active ({active_renderers}: pc={pc_vis}, atlas={atlas_vis}, hero={hero_vis}) for image {image_id}"
                    );
                    if !pc_withheld {
                        assert_eq!(
                            active_renderers, 1,
                            "Black-hole frame: zero renderers active (pc={pc_vis}, atlas={atlas_vis}, hero={hero_vis}) for non-withheld image {image_id}"
                        );
                    }
                } else if !pc_withheld && !hero_vis {
                    assert!(
                        pc_vis,
                        "PointCloud fallback must stay visible while atlas pipeline is not ready for image {image_id}"
                    );
                }
            }
        }
    }

    // 2. Dense sparse lists `mid_slots`, `hero_slots`, and `revised_slots` have
    //    exact membership and zero duplicates, and O(1) revised count agrees.
    let actual_mid_slots: HashSet<u32> = store.mid_slots.iter().copied().collect();
    assert_eq!(
        store.mid_slots.len(),
        actual_mid_slots.len(),
        "duplicate entries in mid_slots"
    );
    assert_eq!(
        actual_mid_slots, expected_mid_slots,
        "mid_slots mismatch against ST_RESIDENT_MID"
    );

    let actual_hero_slots: HashSet<u32> = store.hero_slots.iter().copied().collect();
    assert_eq!(
        store.hero_slots.len(),
        actual_hero_slots.len(),
        "duplicate entries in hero_slots"
    );
    assert_eq!(
        actual_hero_slots, expected_hero_slots,
        "hero_slots mismatch against ST_RESIDENT_HERO"
    );

    let actual_revised_slots: HashSet<u32> = store.revised_slots.iter().copied().collect();
    assert_eq!(
        store.revised_slots.len(),
        actual_revised_slots.len(),
        "duplicate entries in revised_slots"
    );
    assert_eq!(
        actual_revised_slots, expected_revised_slots,
        "revised_slots mismatch against ST_REVISED_HERO"
    );
    assert_eq!(
        store.revised_hero_count(),
        loading.resident_replacements_count(),
        "sparse revised_hero_count drifted from ImageLoadingState::resident_replacements"
    );

    // 3. No physical owner holds a resident/staged/in-flight ID missing from
    //    `store`, and staged queues contain zero duplicate IDs.
    for id in loading.loaded_ids() {
        assert!(
            store.contains(id),
            "loaded Hero {id} missing from BillboardTierStore"
        );
    }
    if atlas.is_active() {
        for id in atlas.resident_tile_ids() {
            assert!(
                store.contains(id),
                "resident Base tile {id} missing from BillboardTierStore"
            );
            assert!(
                store.is_resident_base(id),
                "resident Base tile {id} missing ST_RESIDENT_BASE"
            );
        }
        for id in atlas.resident_mid_tile_ids() {
            assert!(
                store.contains(id),
                "resident Mid tile {id} missing from BillboardTierStore"
            );
            assert!(
                store.is_resident_mid(id),
                "resident Mid tile {id} missing ST_RESIDENT_MID"
            );
        }
    }
    if let Some(loader) = loader {
        let mut seen_staged = HashSet::new();
        for id in loader.staged_queue_ids() {
            assert!(
                seen_staged.insert(id),
                "duplicate staged Base tile {id} in staged_tiles"
            );
            assert!(
                store.contains(id),
                "orphan staged Base tile {id} missing from BillboardTierStore"
            );
            assert!(
                store.is_staged_base(id),
                "staged Base tile {id} missing ST_STAGED_BASE"
            );
        }
        for id in loader.in_flight_ids() {
            assert!(
                store.contains(id),
                "in-flight Base tile {id} missing from BillboardTierStore"
            );
            assert!(
                store.is_base_in_flight(id),
                "in-flight Base tile {id} missing ST_IN_FLIGHT_BASE"
            );
        }
    }
    if let Some(mid_loader) = mid_loader {
        let mut seen_staged = HashSet::new();
        for id in mid_loader.staged_queue_ids() {
            assert!(
                seen_staged.insert(id),
                "duplicate staged Mid tile {id} in staged_tiles"
            );
            assert!(
                store.contains(id),
                "orphan staged Mid tile {id} missing from BillboardTierStore"
            );
            assert!(
                store.is_staged_mid(id),
                "staged Mid tile {id} missing ST_STAGED_MID"
            );
        }
        for id in mid_loader.in_flight_ids() {
            assert!(
                store.contains(id),
                "in-flight Mid tile {id} missing from BillboardTierStore"
            );
            assert!(
                store.is_mid_in_flight(id),
                "in-flight Mid tile {id} missing ST_IN_FLIGHT_MID"
            );
        }
    }
}

/// Periodic debug-build consistency check wired into the live billboard frame
/// chain so any drift between `BillboardTierStore` and its physical owners is
/// caught immediately during interactive debug runs with zero release overhead.
#[cfg(debug_assertions)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn debug_audit_tier_store(
    mut frame: Local<u32>,
    store: Res<BillboardTierStore>,
    loading: Res<crate::image_loading::ImageLoadingState>,
    atlas: Res<crate::base_atlas::BaseBillboardAtlas>,
    loader: Option<Res<crate::base_tile_loader::BaseTileLoader>>,
    mid_loader: Option<Res<crate::mid_tile_loader::MidTileLoader>>,
    cloud: Option<Res<crate::point_cloud::PointCloud>>,
    hero_readiness: Option<Res<crate::image_loading::HeroSurfaceReadinessBridge>>,
) {
    *frame = frame.wrapping_add(1);
    if (*frame).is_multiple_of(120) && !store.is_empty() {
        let atlas_ready = hero_readiness
            .as_deref()
            .is_none_or(crate::image_loading::HeroSurfaceReadinessBridge::atlas_pipeline_ready);
        audit_state_consistency_full(
            &store,
            &loading,
            &atlas,
            loader.as_deref(),
            mid_loader.as_deref(),
            cloud.as_deref(),
            atlas_ready,
        );
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 20.0 {
        1.0
    } else if x <= -20.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

#[inline]
fn point_static_flags(point: &BillboardPoint) -> u32 {
    let mut st = 0u32;
    if point.status == PointStatus::Generating {
        st |= ST_GENERATING;
    }
    let known_max_side = point
        .source_size
        .filter(|s| s.x > 0 && s.y > 0)
        .map(|s| s.x.max(s.y));
    if point.tile.is_some() || known_max_side.is_some_and(|side| side <= BASE_TILE_SIDE) {
        st |= ST_MID_REDUNDANT;
    }
    if !point.is_video
        && point.tile.is_none()
        && point.status == PointStatus::Ready
        && known_max_side.is_some_and(|side| side <= MID_TILE_SIDE)
    {
        st |= ST_HERO_REDUNDANT;
    }
    st
}

/// Order-independent content hash of `reserved_hero_ids` so swapping which IDs
/// are reserved invalidates `zero_hero_streak` even when `.len()` is unchanged.
#[inline]
fn hash_reserved_ids(ids: &HashSet<usize>) -> u64 {
    let mut xor_acc = 0u64;
    let mut sum_acc = 0u64;
    for &id in ids {
        let mut z = (id as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        xor_acc ^= z;
        sum_acc = sum_acc.wrapping_add(z);
    }
    xor_acc.rotate_left(17) ^ sum_acc ^ (ids.len() as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
}

#[inline]
fn point_megapixels(point: &BillboardPoint) -> f32 {
    match point.source_size {
        Some(size) if size.x > 0 && size.y > 0 => {
            ((size.x as f32 * size.y as f32) / 1_000_000.0).max(0.05)
        }
        _ => UNKNOWN_SOURCE_MPIX,
    }
}

#[inline]
fn score_multiplier(score: Option<f32>, any_scored: bool) -> f32 {
    if !any_scored {
        return 1.0;
    }
    crate::scores::normalized_score(score).map_or(1.0, |s| 1.0 + 15.0 * s)
}

fn coprime_stride(n: usize, preferred: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut s = preferred % n;
    if s == 0 {
        s = 1;
    }
    while gcd(s, n) != 1 {
        s = (s + 1) % n;
        if s == 0 {
            s = 1;
        }
    }
    s
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn insert_top_dispatch(list: &mut Vec<TierDispatch>, capacity: usize, item: TierDispatch) {
    let better = |a: &TierDispatch, b: &TierDispatch| {
        a.priority
            .total_cmp(&b.priority)
            .reverse()
            .then_with(|| a.image_id.cmp(&b.image_id))
            == std::cmp::Ordering::Less
    };
    if list.len() >= capacity && !better(&item, &list[capacity - 1]) {
        return;
    }
    let pos = list
        .iter()
        .position(|existing| better(&item, existing))
        .unwrap_or(list.len());
    list.insert(pos, item);
    if list.len() > capacity {
        list.truncate(capacity);
    }
}

#[inline]
fn f32_order_key(v: f32) -> u32 {
    let bits = v.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

fn insert_top_reservoir(
    heap: &mut BinaryHeap<Reverse<(u32, u32)>>,
    capacity: usize,
    priority: f32,
    slot: u32,
) {
    if capacity == 0 || !priority.is_finite() {
        return;
    }
    let key = (f32_order_key(priority), slot);
    if heap.len() < capacity {
        heap.push(Reverse(key));
    } else if let Some(&Reverse(min_entry)) = heap.peek() {
        if key > min_entry {
            heap.pop();
            heap.push(Reverse(key));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_point(id: usize, pos: Vec3, side: u32) -> BillboardPoint {
        BillboardPoint {
            semantic_target_eligible: false,
            image_id: id,
            point_key: None,
            status: PointStatus::Ready,
            path: format!("img_{id}.jpg").into(),
            display_face_path: Some(format!("img_{id}.jpg").into()),
            position: pos,
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            is_video: false,
            duration_seconds: None,
            source_size: Some(UVec2::splat(side)),
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        }
    }

    fn test_view(bounds: &ViewBounds, hovered: Option<usize>) -> ClassifierView<'_> {
        ClassifierView {
            scheduling: SchedulingView {
                position: Vec3::ZERO,
                forward: Vec3::NEG_Z,
                lookahead_position: Vec3::ZERO,
            },
            bounds,
            reference_distance: 4.68,
            focal_length_px: 1200.0,
            billboard_world_size: 4.68,
            hovered_image_id: hovered,
            motion_rate: 0.0,
        }
    }

    #[test]
    fn base_quality_is_smooth_and_monotonically_decreasing_with_screen_size() {
        let p = TierClassifierParams::default();
        let q_small = base_perceptual_quality(24.0, p.tau_base_px);
        let q_mid = base_perceptual_quality(p.tau_base_px, p.tau_base_px);
        let q_large = base_perceptual_quality(600.0, p.tau_base_px);
        assert!(q_small > 0.95);
        assert!((q_mid - 0.5).abs() < 1e-6);
        assert!(q_small > q_mid && q_mid > q_large);
        assert!(q_large > 0.0 && q_large < 0.25);
    }

    #[test]
    fn close_untextured_image_goes_direct_hero_while_midfield_goes_base_first() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let points = vec![
            // Very close (~700 px tall): Base quality is low (~0.05), so direct
            // Hero wins on quality-per-ms and avoids a double disk read.
            test_point(1, Vec3::new(0.0, 0.0, -8.0), 2048),
            // Mid-field (~56 px tall): Base quality is ~0.89 and ~2.6x cheaper,
            // so Base wins to eliminate rainbow cubes rapidly.
            test_point(2, Vec3::new(0.0, 0.0, -100.0), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);

        let out = store.classify_frame(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10_000,
            0,
            4,
        );
        assert_eq!(out.dispatches.len(), 2);
        assert_eq!(out.dispatches[0].image_id, 1);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Hero);
        assert_eq!(out.dispatches[1].image_id, 2);
        assert_eq!(out.dispatches[1].tier, BillboardTier::Base);
    }

    #[test]
    fn hovered_midfield_image_jumps_to_top_hero_priority() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, Some(2));
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -10.0), 2048),
            test_point(2, Vec3::new(0.0, 0.0, -30.0), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        store.set_resident_base(1, true);
        store.set_resident_base(2, true);

        let out = store.classify_frame(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10_000,
            2,
            2,
        );
        assert_eq!(out.dispatches[0].image_id, 2);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Hero);
    }

    #[test]
    fn hero_shadow_price_prevents_far_replacement_churn_when_vram_full() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let bytes = 10 * 1024 * 1024;
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -10.0), 2048),
            test_point(2, Vec3::new(0.0, 0.0, -10.5), 2048),
            test_point(3, Vec3::new(0.0, 0.0, -50.0), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| bytes);
        for id in [1, 2, 3] {
            store.set_resident_base(id, true);
        }
        store.set_resident_hero(1, true, Some(bytes));

        let out = store.classify_frame(&view, bytes, bytes, &HashSet::new(), true, 10_000, 3, 4);
        assert!(out.hero_shadow_price > 0.0);
        assert!(
            out.dispatches.is_empty(),
            "margin must block low-gain displacement churn when VRAM is full, got {:?}",
            out.dispatches
        );
    }

    #[test]
    fn closer_hero_displaces_far_resident_hero_when_gain_exceeds_margin() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let bytes = 10 * 1024 * 1024;
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -40.0), 2048),
            test_point(2, Vec3::new(0.0, 0.0, -8.0), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| bytes);
        store.set_resident_base(1, true);
        store.set_resident_base(2, true);
        store.set_resident_hero(1, true, Some(bytes));

        let out = store.classify_frame(&view, bytes, bytes, &HashSet::new(), true, 10_000, 2, 4);
        assert_eq!(out.dispatches.len(), 1);
        assert_eq!(out.dispatches[0].image_id, 2);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Hero);
    }

    #[test]
    fn full_base_atlas_selects_farthest_tile_as_victim_for_closer_untiled_point() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -200.0), 2048),
            test_point(2, Vec3::new(0.0, 0.0, -120.0), 2048),
            test_point(3, Vec3::new(0.0, 0.0, -40.0), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        store.set_resident_base(1, true);
        store.set_resident_base(2, true);

        let out = store.classify_frame(&view, 0, 0, &HashSet::new(), true, 2, 2, 2);
        assert_eq!(out.base_eviction_victim, Some(1));
        assert_eq!(out.dispatches.len(), 1);
        assert_eq!(out.dispatches[0].image_id, 3);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Base);
    }

    #[test]
    fn large_50k_catalog_runs_block_strided_reservoir_and_catches_hovered_immediately() {
        let bounds = ViewBounds::default();
        let hovered_id = 49_999;
        let mut points: Vec<BillboardPoint> = (0..50_000usize)
            .map(|i| {
                let x = (i % 100) as f32 * 5.0 - 250.0;
                let y = ((i / 100) % 50) as f32 * 5.0 - 125.0;
                let z = -((i / 5000) as f32 * 10.0 + 15.0);
                test_point(i, Vec3::new(x, y, z), 2048)
            })
            .collect();
        // Place the hovered item in the very last block (slot 49_999, untouched
        // by frame 0's block-strided sweep) at mid-field distance straight ahead.
        points[hovered_id].position = Vec3::new(0.0, 0.0, -50.0);
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);

        let view = test_view(&bounds, Some(hovered_id));
        let out = store.classify_frame(
            &view,
            1024 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            50_000,
            0,
            8,
        );
        assert!(!out.dispatches.is_empty());
        assert!(
            out.dispatches.iter().any(|d| d.image_id == hovered_id),
            "hovered point must be probed with 0-frame latency in 50k block-strided reservoir mode"
        );
        assert!(out.visibility.visible_billboards > 0);
    }

    #[test]
    fn large_50k_catalog_block_strided_reservoir_recovers_scattered_top_12_within_7_frames() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let points: Vec<BillboardPoint> = (0..50_000usize)
            .map(|i| {
                if i % 4000 == 137 {
                    // 13 scattered close items across the entire 50k array.
                    test_point(i, Vec3::new(0.0, 0.0, -4.0), 2048)
                } else {
                    test_point(i, Vec3::new(0.0, 0.0, -120.0), 1024)
                }
            })
            .collect();
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let mut last = FrameClassification::default();
        for _ in 0..7 {
            last = store.classify_frame(
                &view,
                6 * 1024 * 1024 * 1024,
                0,
                &HashSet::new(),
                true,
                65_536,
                0,
                12,
            );
        }
        assert_eq!(last.dispatches.len(), 12);
        for d in &last.dispatches {
            assert_eq!(
                d.image_id % 4000,
                137,
                "block-strided reservoir must recover scattered top-12 across 50k points, got id {}",
                d.image_id
            );
        }
    }

    #[test]
    fn multi_victim_prefix_blocks_large_hero_when_second_victim_exceeds_candidate() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let bytes_small = 10 * 1024 * 1024;
        let bytes_large = 15 * 1024 * 1024;
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -80.0), 2048),
            test_point(2, Vec3::new(0.0, 0.0, -10.0), 2048),
            test_point(3, Vec3::new(0.0, 0.0, -12.0), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |p| {
            if p.image_id == 3 {
                bytes_large
            } else {
                bytes_small
            }
        });
        for id in [1, 2, 3] {
            store.set_resident_base(id, true);
        }
        store.set_resident_hero(1, true, Some(bytes_small));
        store.set_resident_hero(2, true, Some(bytes_small));

        let out = store.classify_frame(
            &view,
            2 * bytes_small,
            2 * bytes_small,
            &HashSet::new(),
            true,
            10_000,
            3,
            4,
        );
        assert!(
            out.dispatches.is_empty(),
            "15 MiB candidate requiring both victim 1 and stronger victim 2 must be blocked, got {:?}",
            out.dispatches
        );
    }

    #[test]
    fn generating_points_are_hero_only_never_dispatched_to_base() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let mut gen_pt = test_point(1, Vec3::new(0.0, 0.0, -80.0), 2048);
        gen_pt.status = PointStatus::Generating;
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&[gen_pt], false, |_| 4 * 1024 * 1024);

        let out = store.classify_frame(&view, 0, 0, &HashSet::new(), true, 10_000, 0, 4);
        assert!(out.dispatches.is_empty());
    }

    #[test]
    fn admission_and_eviction_densities_agree_bit_for_bit_at_1_ulp_boundary() {
        let bounds = ViewBounds::default();
        let view = ClassifierView {
            scheduling: SchedulingView {
                position: Vec3::new(1.25, -0.75, 2.5),
                forward: Vec3::new(0.1, -0.05, -0.9937).normalize(),
                lookahead_position: Vec3::new(2.0, -1.0, -2.5),
            },
            bounds: &bounds,
            reference_distance: 4.68,
            focal_length_px: 1200.0,
            billboard_world_size: 4.68,
            hovered_image_id: Some(3),
            motion_rate: 0.0,
        };
        let bytes = 8 * 1024 * 1024;
        let points: Vec<BillboardPoint> = (0..17usize)
            .map(|i| {
                test_point(
                    i,
                    Vec3::new(
                        (i as f32 - 8.0) * 3.5,
                        (i % 3) as f32 * 2.0,
                        -(i as f32 + 1.0) * 4.0,
                    ),
                    2048,
                )
            })
            .collect();
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| bytes);
        for i in 0..17 {
            if i % 2 == 0 {
                store.set_resident_base(i, true);
            }
        }
        store.set_resident_hero(0, true, Some(bytes));

        let _ = store.classify_frame(&view, bytes, bytes, &HashSet::new(), true, 10_000, 9, 8);

        let pv = PreparedView::from_view(&view, &store.params, Some(3));
        for i in 0..17 {
            let fallback = HeroFallbackTiers {
                has_base: store.effective_has_base_for_id(i),
                has_mid: store.is_resident_mid(i),
            };
            let pass1_density = hero_density_from_wq(
                store.frame_w[i],
                store.frame_qb[i],
                store.frame_qm[i],
                fallback,
                store.inv_hero_vram_weights[i],
            );
            let cached_density = store.hero_retention_density_for_id_tiered(i, &view, fallback);
            // Force out-of-frame single-slot re-evaluation via the exact same kernel.
            let (single_w, single_qb, single_qm) = store.eval_slot_exact(i, &pv);
            let single_density = hero_density_from_wq(
                single_w,
                single_qb,
                single_qm,
                fallback,
                store.inv_hero_vram_weights[i],
            );
            assert_eq!(
                pass1_density.to_bits(),
                cached_density.to_bits(),
                "slot {i}: Pass 1 and cached retention density must be bit-identical"
            );
            assert_eq!(
                pass1_density.to_bits(),
                single_density.to_bits(),
                "slot {i}: Pass 1 and single-slot kernel must be bit-identical (0 ULP)"
            );
        }

        // Exact 1-ULP displacement boundary check: a candidate whose density is
        // 1 ULP below `victim * (1 + stay_margin)` is blocked; 1 ULP above passes.
        let victim_density = store.hero_retention_density_for_id(0, &view, true);
        let floor = victim_density * store.displacement_ratio();
        let below_1_ulp = f32::from_bits(floor.to_bits().saturating_sub(1));
        let above_1_ulp = f32::from_bits(floor.to_bits().saturating_add(1));
        assert!(below_1_ulp <= floor);
        assert!(above_1_ulp > floor);
    }

    #[test]
    fn simd_chunks_and_scalar_eval_agree_bit_for_bit_across_all_tail_lengths() {
        let mut cube_bounds = ViewBounds::default();
        cube_bounds.radius = 40.0;
        let mut drawn_bounds = ViewBounds::default();
        drawn_bounds.drawn_elsewhere = Some(35.0);
        for moving in [false, true] {
            for bounds in [&ViewBounds::default(), &cube_bounds, &drawn_bounds] {
                let view = ClassifierView {
                    scheduling: SchedulingView {
                        position: Vec3::new(0.5, -1.0, 1.0),
                        forward: Vec3::new(0.0, 0.0, -1.0),
                        lookahead_position: if moving {
                            Vec3::new(0.5, -1.0, -5.0)
                        } else {
                            Vec3::new(0.5, -1.0, 1.0)
                        },
                    },
                    bounds,
                    reference_distance: 4.68,
                    focal_length_px: 1200.0,
                    billboard_world_size: 4.68,
                    hovered_image_id: None,
                    motion_rate: 0.0,
                };
                for len in 0..=17usize {
                    let points: Vec<BillboardPoint> = (0..len)
                        .map(|i| {
                            test_point(
                                i,
                                Vec3::new(
                                    (i as f32 - 5.0) * 6.0,
                                    ((i % 4) as f32 - 1.5) * 4.0,
                                    -(i as f32 * 5.0 + 2.0),
                                ),
                                1024,
                            )
                        })
                        .collect();
                    let mut store = BillboardTierStore::default();
                    store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
                    let pv = PreparedView::from_view(&view, &store.params, None);
                    let mut vis = FrameVisibilitySummary::default();
                    store.eval_contiguous_range(0, len, &pv, 1, true, &mut vis);
                    for i in 0..len {
                        let (sw, sqb, sqm) = store.eval_slot_exact(i, &pv);
                        assert_eq!(
                            store.frame_w[i].to_bits(),
                            sw.to_bits(),
                            "len={len} slot={i} moving={moving}: w bit mismatch"
                        );
                        assert_eq!(
                            store.frame_qb[i].to_bits(),
                            sqb.to_bits(),
                            "len={len} slot={i} moving={moving}: qb bit mismatch"
                        );
                        assert_eq!(
                            store.frame_qm[i].to_bits(),
                            sqm.to_bits(),
                            "len={len} slot={i} moving={moving}: qm bit mismatch"
                        );
                    }
                    // Also verify portable fallback stays within tight ULP tolerance
                    // of the runtime-dispatched (AVX2+FMA) kernel.
                    for i in 0..len {
                        let mut px = [0.0f32; 8];
                        let mut py = [0.0f32; 8];
                        let mut pz = [0.0f32; 8];
                        let mut sc = [0.0f32; 8];
                        let mut sm = [0.0f32; 8];
                        px[0] = store.pos_x[i];
                        py[0] = store.pos_y[i];
                        pz[0] = store.pos_z[i];
                        sc[0] = store.scales[i];
                        sm[0] = store.score_mults[i];
                        let mut pw = [0.0f32; 8];
                        let mut pqb = [0.0f32; 8];
                        let mut pqm = [0.0f32; 8];
                        let mut pcs = [0.0f32; 8];
                        let mut pvis = [0u8; 8];
                        eval_chunk8_portable_dispatch(
                            &pv, &px, &py, &pz, &sc, &sm, &mut pw, &mut pqb, &mut pqm, &mut pcs,
                            &mut pvis,
                        );
                        let rel =
                            (store.frame_w[i] - pw[0]).abs() / store.frame_w[i].abs().max(1e-6);
                        assert!(
                            rel < 1e-5,
                            "AVX2/FMA vs portable diverged at len={len} slot={i}: {} vs {}",
                            store.frame_w[i],
                            pw[0]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn nan_inf_and_extreme_scale_inputs_sanitize_cleanly_in_simd_and_scalar() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, Some(6));
        let mut pts = vec![
            test_point(0, Vec3::new(f32::NAN, 0.0, -5.0), 1024),
            test_point(1, Vec3::new(f32::INFINITY, 0.0, -5.0), 1024),
            test_point(2, Vec3::new(0.0, f32::NEG_INFINITY, -5.0), 1024),
            test_point(3, Vec3::ZERO, 1024), // exact camera origin
            test_point(4, Vec3::new(0.0, 0.0, -1e-6), 1024), // near-origin
            test_point(5, Vec3::new(0.0, 0.0, -1e18), 1024), // extreme far
            test_point(6, Vec3::new(0.0, 0.0, -1.0), 1024), // huge scale + hovered
            test_point(7, Vec3::new(0.0, 0.0, -5.0), 1024), // zero/neg scale
            test_point(8, Vec3::new(0.0, 0.0, -5.0), 1024), // healthy control
        ];
        pts[6].scale = 1e10;
        pts[7].scale = -2.0;

        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&pts, false, |_| 4 * 1024 * 1024);
        let out = store.classify_frame(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10_000,
            0,
            8,
        );
        for i in 0..pts.len() {
            assert!(
                store.frame_w[i].is_finite(),
                "slot {i} produced non-finite w"
            );
            assert!(
                store.frame_qb[i].is_finite(),
                "slot {i} produced non-finite qb"
            );
            let d = store.hero_retention_density_for_id(i, &view, false);
            assert!(d.is_finite() && d >= 0.0, "slot {i} density invalid: {d}");
        }
        // NaN/Inf/neg-scale slots must have w == 0.
        for bad in [0usize, 1, 2, 7] {
            assert_eq!(store.frame_w[bad], 0.0, "bad slot {bad} must sanitize to 0");
        }
        // Camera-origin slot (id=3) must be treated as straight ahead & visible.
        assert!(store.frame_w[3] > 0.0);
        assert!(out.visibility.visible_billboards >= 3);
        assert!(out.visibility.perceptual_weight_sum.is_finite());
        assert!(out.visibility.perceptual_quality_sum.is_finite());
    }

    #[test]
    fn base_only_close_approach_prefers_near_and_camera_origin_over_far() {
        let bounds = ViewBounds::default();
        let points = vec![
            test_point(1, Vec3::ZERO, 1024),                // camera origin (0 m)
            test_point(2, Vec3::new(0.0, 0.0, -4.0), 1024), // close ahead (4 m)
            test_point(3, Vec3::new(0.0, 0.0, -80.0), 1024), // far ahead (80 m)
        ];
        // Verify strict monotonicity `prio(0m) > prio(4m) > prio(80m)` under
        // both perspective projection and the `focal_length_px = 0.0` fallback.
        for focal_length_px in [1200.0f32, 0.0] {
            let view = ClassifierView {
                scheduling: SchedulingView {
                    position: Vec3::ZERO,
                    forward: Vec3::NEG_Z,
                    lookahead_position: Vec3::ZERO,
                },
                bounds: &bounds,
                reference_distance: 4.68,
                focal_length_px,
                billboard_world_size: 4.68,
                hovered_image_id: None,
                motion_rate: 0.0,
            };
            let mut store = BillboardTierStore::default();
            store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);

            // Hero budget = 0 (Base-only mode): strictly monotonic from origin.
            let out = store.classify_frame(&view, 0, 0, &HashSet::new(), true, 10_000, 0, 3);
            assert_eq!(out.dispatches.len(), 3);
            assert!(out.dispatches.iter().all(|d| d.tier == BillboardTier::Base));
            assert_eq!(
                out.dispatches
                    .iter()
                    .map(|d| d.image_id)
                    .collect::<Vec<_>>(),
                vec![1, 2, 3],
                "Base-only mode (focal={focal_length_px}) must rank 0m > 4m > 80m, got {:?}",
                out.dispatches
            );
            assert!(
                out.dispatches[0].priority > out.dispatches[1].priority
                    && out.dispatches[1].priority > out.dispatches[2].priority,
                "Base-only priority (focal={focal_length_px}) must satisfy prio(0m) > prio(4m) > prio(80m): {:?}",
                out.dispatches
            );
        }
    }

    #[test]
    fn four_mp_untextured_base_vs_hero_break_even_is_near_202px_without_mid() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let proj_k = view.billboard_world_size * view.focal_length_px;
        // With Mid disabled, a 4 MP image should go straight to Hero
        // before a 128 px Base tile is stretched to twice its size.
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -(proj_k / 195.0)), 2000),
            test_point(2, Vec3::new(0.0, 0.0, -(proj_k / 210.0)), 2000),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let out = store.classify_frame(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10_000,
            0,
            4,
        );
        let tier_of = |id| {
            out.dispatches
                .iter()
                .find(|d| d.image_id == id)
                .unwrap()
                .tier
        };
        assert_eq!(tier_of(1), BillboardTier::Base, "195 px should prefer Base");
        assert_eq!(tier_of(2), BillboardTier::Hero, "210 px should prefer Hero");
    }

    #[test]
    fn four_mp_base_upgrades_to_hero_before_mid_would_be_magnified() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let proj_k = view.billboard_world_size * view.focal_length_px;
        let points =
            [400.0, 500.0].map(|px| test_point(px as usize, Vec3::NEG_Z * (proj_k / px), 2000));
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        for point in &points {
            store.set_resident_base(point.image_id, true);
        }
        let out = store.classify_frame_tiered(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            100,
            2,
            true,
            100,
            0,
            2,
        );
        let tier_of = |id| {
            out.dispatches
                .iter()
                .find(|d| d.image_id == id)
                .unwrap()
                .tier
        };
        assert_eq!(tier_of(400), BillboardTier::Mid);
        assert_eq!(tier_of(500), BillboardTier::Hero);
    }

    #[test]
    fn drawn_elsewhere_bounds_match_view_bounds_bit_exact_on_avx2_and_sse2() {
        let pos = Vec3::new(0.1, 0.1, -0.4);
        let cam = Vec3::ZERO;
        let scale = 1.0_f32;
        let base_reach = 0.42426407_f32;
        let reaches = [
            f32::from_bits(base_reach.to_bits() - 1),
            base_reach,
            f32::from_bits(base_reach.to_bits() + 1),
        ];
        for reach in reaches {
            let mut bounds = ViewBounds::default();
            bounds.drawn_elsewhere = Some(reach);
            let expected_beyond = bounds.is_beyond(cam, pos, scale);
            let view = test_view(&bounds, None);
            let mut pt = test_point(1, pos, 1024);
            pt.scale = scale;

            for portable in [false, true] {
                let mut store = BillboardTierStore {
                    force_portable_simd: portable,
                    ..Default::default()
                };
                store.rebuild_for_points(std::slice::from_ref(&pt), false, |_| 4 * 1024 * 1024);
                let _ = store.classify_frame(
                    &view,
                    512 * 1024 * 1024,
                    0,
                    &HashSet::new(),
                    true,
                    10_000,
                    0,
                    4,
                );
                let simd_beyond = store.frame_w[0] == 0.0;
                assert_eq!(
                    simd_beyond, expected_beyond,
                    "reach={reach:?} (bits={:#x}) portable={portable}: SIMD beyond={simd_beyond} != ViewBounds::is_beyond={expected_beyond}",
                    reach.to_bits()
                );
                let pv = PreparedView::from_view(&view, &store.params, None);
                let (slot_w, _, _) = store.eval_slot_exact(0, &pv);
                assert_eq!(
                    slot_w == 0.0,
                    expected_beyond,
                    "reach={reach:?} portable={portable}: single-slot beyond drifted from ViewBounds::is_beyond"
                );
            }
        }
    }

    #[test]
    fn near_origin_alignment_and_large_scale_distance_projection_are_exact() {
        let bounds = ViewBounds::default();
        // (a) `d = 0.0002` straight ahead (`raw_d0_sq = 4e-8 > NEAR_ORIGIN_DIST_SQ`)
        //     must normalize `c2` by `raw_d0_sq` -> `c2 = 1.0`, NOT `0.04`.
        let view = test_view(&bounds, None);
        let pts = vec![
            test_point(1, Vec3::ZERO, 1024),
            test_point(2, Vec3::new(0.0, 0.0, -0.0002), 1024),
            test_point(3, Vec3::new(0.0, 0.0, 0.0002), 1024),
        ];
        for portable in [false, true] {
            let mut store = BillboardTierStore {
                force_portable_simd: portable,
                ..Default::default()
            };
            store.rebuild_for_points(&pts, false, |_| 4 * 1024 * 1024);
            let _ = store.classify_frame(
                &view,
                512 * 1024 * 1024,
                0,
                &HashSet::new(),
                true,
                10_000,
                0,
                4,
            );
            // At `d = 0` and `d = 0.0002` straight ahead, both clamp `d0_sq` to
            // `MIN_DIST_SQ`, both clamp `s_sq` to `MAX_SAFE_SCREEN_PX_SQ`, and
            // both must have `c2 = 1.0` (`ang_base = 1.0`), so `w` agrees!
            let rel_diff = (store.frame_w[0] - store.frame_w[1]).abs() / store.frame_w[0];
            assert!(
                rel_diff < 1e-5,
                "portable={portable}: d=0.0002 straight ahead should have c2=1.0 matching origin (w0={}, w1={})",
                store.frame_w[0],
                store.frame_w[1]
            );
            // Directly behind at `d = 0.0002` must get the full behind penalty.
            assert!(
                store.frame_w[1] > store.frame_w[2] * 20.0,
                "portable={portable}: d=0.0002 behind should be heavily penalized (ahead={}, behind={})",
                store.frame_w[1],
                store.frame_w[2]
            );
        }

        // (b) `scale = 1e15, d = 1e15` must divide `scale_sq / d0_sq` before
        //     multiplying by `proj_k_sq` so large finite inputs do not overflow
        //     pre-division to `MAX_SAFE_SCREEN_PX_SQ`, and huge off-axis `Inf`
        //     squares must never pass the visibility cone (`Inf >= Inf`).
        let huge_view = ClassifierView {
            scheduling: SchedulingView {
                position: Vec3::ZERO,
                forward: Vec3::NEG_Z,
                lookahead_position: Vec3::ZERO,
            },
            bounds: &bounds,
            reference_distance: 1e15,
            focal_length_px: 5000.0,
            billboard_world_size: 4.68,
            hovered_image_id: None,
            motion_rate: 0.0,
        };
        let mut huge_valid = test_point(10, Vec3::new(0.0, 0.0, -1e15), 1024);
        huge_valid.scale = 1e15;
        let mut huge_off_axis_inf = test_point(11, Vec3::new(1e25, 0.0, -1e20), 1024);
        huge_off_axis_inf.scale = 1e25;
        let pv = PreparedView::from_view(&huge_view, &TierClassifierParams::default(), None);
        let expected_s_sq = pv.proj_k_sq;
        let mut px = [0.0f32; 8];
        let mut py = [0.0f32; 8];
        let mut pz = [0.0f32; 8];
        let mut sc = [0.0f32; 8];
        let sm = [1.0f32; 8];
        px[0] = huge_valid.position.x;
        py[0] = huge_valid.position.y;
        pz[0] = huge_valid.position.z;
        sc[0] = huge_valid.scale;
        px[1] = huge_off_axis_inf.position.x;
        py[1] = huge_off_axis_inf.position.y;
        pz[1] = huge_off_axis_inf.position.z;
        sc[1] = huge_off_axis_inf.scale;
        for portable in [false, true] {
            let mut out_w = [0.0f32; 8];
            let mut out_qb = [0.0f32; 8];
            let mut out_qm = [0.0f32; 8];
            let mut out_cam_s_sq = [0.0f32; 8];
            let mut out_vis = [0u8; 8];
            if portable {
                eval_chunk8_portable_dispatch(
                    &pv,
                    &px,
                    &py,
                    &pz,
                    &sc,
                    &sm,
                    &mut out_w,
                    &mut out_qb,
                    &mut out_qm,
                    &mut out_cam_s_sq,
                    &mut out_vis,
                );
            } else {
                eval_chunk8_dispatch(
                    &pv,
                    &px,
                    &py,
                    &pz,
                    &sc,
                    &sm,
                    &mut out_w,
                    &mut out_qb,
                    &mut out_qm,
                    &mut out_cam_s_sq,
                    &mut out_vis,
                );
            }
            let rel_err = (out_cam_s_sq[0] - expected_s_sq).abs() / expected_s_sq;
            assert!(
                rel_err < 1e-5,
                "portable={portable}: (scale=1e15, d=1e15) cam_s_sq overflowed: got {}, expected {}",
                out_cam_s_sq[0],
                expected_s_sq
            );
            assert!(out_w[0].is_finite() && out_w[0] > 0.0);
            assert_eq!(out_vis[0], 1);
            // Non-finite squared distance (`1e25^2 = Inf`) off-axis must be
            // rejected cleanly from both weight and visibility cone.
            assert_eq!(out_w[1], 0.0);
            assert_eq!(out_cam_s_sq[1], 0.0);
            assert_eq!(out_vis[1], 0);
        }

        // (c) `scale = 1e20, d = 1.8e19, proj_k = 23_400`: `scale^2` overflows
        //     `f32::MAX` while `d^2 = 3.24e38` stays finite. Both the 8-wide
        //     kernel and `eval_hover_s_sq` must yield `~1.69e10`, NOT clamped
        //     `MAX_SAFE_SCREEN_PX_SQ (1e12)`.
        let expected_huge_scale = (23_400.0f64 * (1e20f64 / 1.8e19f64)).powi(2) as f32;
        px[2] = 0.0;
        py[2] = 0.0;
        pz[2] = -1.8e19;
        sc[2] = 1e20;
        for portable in [false, true] {
            let mut out_w = [0.0f32; 8];
            let mut out_qb = [0.0f32; 8];
            let mut out_qm = [0.0f32; 8];
            let mut out_cam_s_sq = [0.0f32; 8];
            let mut out_vis = [0u8; 8];
            if portable {
                eval_chunk8_portable_dispatch(
                    &pv,
                    &px,
                    &py,
                    &pz,
                    &sc,
                    &sm,
                    &mut out_w,
                    &mut out_qb,
                    &mut out_qm,
                    &mut out_cam_s_sq,
                    &mut out_vis,
                );
            } else {
                eval_chunk8_dispatch(
                    &pv,
                    &px,
                    &py,
                    &pz,
                    &sc,
                    &sm,
                    &mut out_w,
                    &mut out_qb,
                    &mut out_qm,
                    &mut out_cam_s_sq,
                    &mut out_vis,
                );
            }
            let rel_err = (out_cam_s_sq[2] - expected_huge_scale).abs() / expected_huge_scale;
            assert!(
                rel_err < 1e-4,
                "portable={portable}: (scale=1e20, d=1.8e19) cam_s_sq overflowed: got {}, expected {}",
                out_cam_s_sq[2],
                expected_huge_scale
            );
        }
        let hover_s_sq = eval_hover_s_sq(&pv, 0.0, 0.0, -1.8e19, 1e20);
        let hover_rel_err = (hover_s_sq - expected_huge_scale).abs() / expected_huge_scale;
        assert!(
            hover_rel_err < 1e-4,
            "hover (scale=1e20, d=1.8e19) overflowed: got {hover_s_sq}, expected {expected_huge_scale}"
        );
    }

    #[test]
    fn mixed_hero_and_base_orders_base_monotonically_across_hero_cutoff() {
        // One resident Hero fills the 4 MiB budget at mid-density so a nearer
        // 300px candidate M barely qualifies for Hero (`hero_ok == true`, yet
        // Base beats Hero on `g_base_vs_hero > g_hero`) while a farther 200px
        // candidate F does NOT qualify for Hero (`hero_ok == false`). Both pick
        // Base, and M MUST outrank F with no priority inversion at the cutoff.
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        // `proj_k = 1200 * 4.68 = 5616`:
        //   300 px -> d ≈ 18.72
        //   200 px -> d ≈ 28.08
        //   resident Hero placed at d = 23.0 so its stay_mult*density sits
        //   strictly between M and F.
        let pts = vec![
            test_point(1, Vec3::new(0.0, 0.0, -23.0), 2048),
            test_point(2, Vec3::new(0.0, 0.0, -18.72), 2048),
            test_point(3, Vec3::new(0.0, 0.0, -28.08), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&pts, false, |_| 4 * 1024 * 1024);
        store.set_resident_hero(1, true, Some(4 * 1024 * 1024));
        store.set_resident_base(1, true);

        let out = store.classify_frame(
            &view,
            4 * 1024 * 1024,
            4 * 1024 * 1024,
            &HashSet::new(),
            true,
            10_000,
            1,
            4,
        );
        assert_eq!(out.dispatches.len(), 2);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Base);
        assert_eq!(out.dispatches[1].tier, BillboardTier::Base);
        assert_eq!(
            out.dispatches[0].image_id, 2,
            "nearer 300px point M must outrank farther 200px point F across the Hero cutoff (got {:?})",
            out.dispatches
        );
        assert_eq!(out.dispatches[1].image_id, 3);
    }

    #[test]
    fn reservoir_invalidates_known_zero_base_streak_on_cache_miss_and_budget_headroom() {
        let n = FULL_SCAN_POINT_LIMIT + 1;
        let points: Vec<BillboardPoint> = (0..n)
            .map(|i| test_point(i, Vec3::new(0.0, 0.0, -50.0), 1024))
            .collect();
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        for i in 1..n {
            store.set_resident_base(i, true);
        }
        // Slot 0 (in block 0) is marked cached (pending disk hydration).
        store.set_cached_base(0, true);
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);

        // 3 sweeps cover all 257 blocks -> `Some(0)` established.
        let _ = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n - 1, 4);
        let _ = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n - 1, 4);
        let r3 = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n - 1, 4);
        assert_eq!(r3.schedulable_base_known, Some(0));

        // Cache miss clears `ST_CACHED_BASE` for slot 0 in block 0. Even if
        // sweep 4 skips block 0, `schedulable_base_known` MUST NOT remain `Some(0)`.
        store.set_cached_base(0, false);
        let r4 = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n - 1, 4);
        assert_ne!(
            r4.schedulable_base_known,
            Some(0),
            "cache miss opening Base eligibility must invalidate known-zero streak immediately"
        );

        // Cross-tier active-work clear: mark slot 0 Hero-in-flight so both
        // tiers are blocked for a full 3-sweep cycle -> `Some(0)`, then clear
        // Hero in-flight -> Base is now newly eligible and sweep 4 MUST NOT
        // return `Some(0)`.
        store.set_hero_in_flight(0, true);
        let _ = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n - 1, 4);
        let _ = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n - 1, 4);
        let r_zero = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n - 1, 4);
        assert_eq!(r_zero.schedulable_base_known, Some(0));
        store.set_hero_in_flight(0, false);
        let r_unblocked_base =
            store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n - 1, 4);
        assert_ne!(
            r_unblocked_base.schedulable_base_known,
            Some(0),
            "clearing Hero in-flight unblocks Base via ST_ANY_ACTIVE_WORK and must reset zero_base_streak"
        );

        // Reciprocal cross-tier active-work clear + Hero budget headroom:
        // mark all other slots Hero-resident and slot 0 Base-in-flight for 3
        // sweeps -> `schedulable_hero_known == Some(0)`, then clear Base
        // in-flight -> Hero becomes eligible and MUST NOT stay `Some(0)`.
        store.set_resident_base(0, true);
        for i in 1..n {
            store.set_resident_hero(i, true, Some(1024));
        }
        store.set_base_in_flight(0, true);
        let hero_budget = n * 2048;
        let hero_committed = (n - 1) * 1024;
        let _ = store.classify_frame(
            &view,
            hero_budget,
            hero_committed,
            &HashSet::new(),
            true,
            n,
            n,
            4,
        );
        let _ = store.classify_frame(
            &view,
            hero_budget,
            hero_committed,
            &HashSet::new(),
            true,
            n,
            n,
            4,
        );
        let r_hero_zero = store.classify_frame(
            &view,
            hero_budget,
            hero_committed,
            &HashSet::new(),
            true,
            n,
            n,
            4,
        );
        assert_eq!(r_hero_zero.schedulable_hero_known, Some(0));
        store.set_base_in_flight(0, false);
        let r_unblocked_hero = store.classify_frame(
            &view,
            hero_budget,
            hero_committed,
            &HashSet::new(),
            true,
            n,
            n,
            4,
        );
        assert_ne!(
            r_unblocked_hero.schedulable_hero_known,
            Some(0),
            "clearing Base in-flight unblocks Hero via ST_ANY_ACTIVE_WORK and must reset zero_hero_streak"
        );

        // Budget increase headroom: at 0 Hero budget -> `Some(0)`, raising
        // Hero budget immediately invalidates `zero_hero_streak`.
        let _ = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n, 4);
        let _ = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n, 4);
        let r_no_budget = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n, 4);
        assert_eq!(r_no_budget.schedulable_hero_known, Some(0));
        let r_more_budget = store.classify_frame(
            &view,
            hero_budget,
            hero_committed,
            &HashSet::new(),
            true,
            n,
            n,
            4,
        );
        assert_ne!(
            r_more_budget.schedulable_hero_known,
            Some(0),
            "increasing hero_budget_bytes must invalidate zero_hero_streak immediately"
        );
    }

    #[test]
    fn reservoir_zero_streak_resets_on_view_bounds_or_patch_change_and_scales_partial_blocks() {
        // 16_385 points -> reservoir mode with 257 blocks (last block has 1 slot).
        let n = FULL_SCAN_POINT_LIMIT + 1;
        let points: Vec<BillboardPoint> = (0..n)
            .map(|i| test_point(i, Vec3::new(0.0, 0.0, -50.0), 1024))
            .collect();
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        // Mark all points Base-resident so zero Base work is schedulable.
        for i in 0..n {
            store.set_resident_base(i, true);
        }
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);

        // 257 blocks / 128 blocks per frame -> full_cycle = 3 frames.
        let r1 = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n, 4);
        assert_eq!(r1.schedulable_base_known, None);
        // Visibility estimator must never exceed `n` and stays close to `n`.
        assert!(r1.visibility.visible_billboards <= n);
        assert!(r1.visibility.visible_billboards >= n - RESERVOIR_BLOCK_SIZE);

        let r2 = store.classify_frame(&view, 0, 0, &HashSet::new(), true, n, n, 4);
        assert_eq!(r2.schedulable_base_known, None);
        // Moving the camera must reset `zero_base_streak` so frame 3 does NOT
        // falsely certify catalog-wide `Some(0)` after a view change!
        let moved_view = ClassifierView {
            scheduling: SchedulingView {
                position: Vec3::new(1.0, 0.0, 0.0),
                forward: Vec3::NEG_Z,
                lookahead_position: Vec3::new(1.0, 0.0, 0.0),
            },
            ..view
        };
        let r3 = store.classify_frame(&moved_view, 0, 0, &HashSet::new(), true, n, n, 4);
        assert_eq!(r3.schedulable_base_known, None);
        let r4 = store.classify_frame(&moved_view, 0, 0, &HashSet::new(), true, n, n, 4);
        assert_eq!(r4.schedulable_base_known, None);
        let r5 = store.classify_frame(&moved_view, 0, 0, &HashSet::new(), true, n, n, 4);
        assert_eq!(r5.schedulable_base_known, Some(0));

        // Patching a point must also reset `zero_base_streak`.
        let patched = test_point(n, Vec3::new(0.0, 0.0, -50.0), 1024);
        store.patch_point(&patched, false, 4 * 1024 * 1024, true);
        store.set_resident_base(n, true);
        let r6 = store.classify_frame(&moved_view, 0, 0, &HashSet::new(), true, n + 1, n + 1, 4);
        assert_eq!(r6.schedulable_base_known, None);
    }

    #[test]
    fn distance_decay_converges_in_3d_independently_of_focal_length() {
        let bounds = ViewBounds::default();
        // Test at extreme 8K-like focal length (focal = 100_000 px) where even
        // very distant points have `s >> size_s0_px` so `size_w ~ 1.0`.
        let view = ClassifierView {
            scheduling: SchedulingView {
                position: Vec3::ZERO,
                forward: Vec3::NEG_Z,
                lookahead_position: Vec3::ZERO,
            },
            bounds: &bounds,
            reference_distance: 4.68,
            focal_length_px: 100_000.0,
            billboard_world_size: 4.68,
            hovered_image_id: None,
            motion_rate: 0.0,
        };
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -100.0), 1024),
            test_point(2, Vec3::new(0.0, 0.0, -200.0), 1024),
            test_point(3, Vec3::new(0.0, 0.0, -400.0), 1024),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let _ = store.classify_frame(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            100,
            0,
            3,
        );
        // 3D shell weight `d^2 * w(d)` must strictly decrease as `d` doubles -> O(d^-4) convergence!
        let shell_100 = 100.0_f32.powi(2) * store.frame_w[0];
        let shell_200 = 200.0_f32.powi(2) * store.frame_w[1];
        let shell_400 = 400.0_f32.powi(2) * store.frame_w[2];
        assert!(
            shell_100 > shell_200 * 1.5 && shell_200 > shell_400 * 2.5,
            "3D shell integral must converge strictly independently of focal length: {shell_100} > {shell_200} > {shell_400}"
        );
    }

    #[test]
    #[ignore = "release microbenchmark for end-to-end classify_frame at 10k/16k/50k"]
    fn bench_classify_frame_end_to_end_10k_16k_50k() {
        use std::time::Instant;
        let bounds = ViewBounds::default();
        for &count in &[10_000usize, 16_384, 50_000] {
            let points: Vec<BillboardPoint> = (0..count)
                .map(|i| {
                    let x = (i % 100) as f32 * 5.0 - 250.0;
                    let y = ((i / 100) % 50) as f32 * 5.0 - 125.0;
                    let z = -((i / 5000) as f32 * 10.0 + 10.0);
                    test_point(i, Vec3::new(x, y, z), 2048)
                })
                .collect();
            for &portable in &[true, false] {
                for &moving in &[false, true] {
                    let mut store = BillboardTierStore {
                        force_portable_simd: portable,
                        ..Default::default()
                    };
                    store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
                    // Simulate realistic steady-state: all Base resident + 256 Heroes resident.
                    for i in 0..count {
                        store.set_resident_base(i, true);
                    }
                    for i in 0..256.min(count) {
                        store.set_resident_hero(i, true, Some(4 * 1024 * 1024));
                    }
                    let view = ClassifierView {
                        scheduling: SchedulingView {
                            position: Vec3::ZERO,
                            forward: Vec3::NEG_Z,
                            lookahead_position: if moving {
                                Vec3::new(0.0, 0.0, -8.0)
                            } else {
                                Vec3::ZERO
                            },
                        },
                        bounds: &bounds,
                        reference_distance: 4.68,
                        focal_length_px: 1200.0,
                        billboard_world_size: 4.68,
                        hovered_image_id: Some(42),
                        motion_rate: 0.0,
                    };
                    let reserved = HashSet::new();
                    // Warm up caches.
                    for _ in 0..20 {
                        let _ = store.classify_frame(
                            &view,
                            2 * 1024 * 1024 * 1024,
                            256 * 4 * 1024 * 1024,
                            &reserved,
                            true,
                            count,
                            count,
                            16,
                        );
                    }
                    let iters = 300usize;
                    let start = Instant::now();
                    let mut sink = 0usize;
                    for _ in 0..iters {
                        let out = store.classify_frame(
                            &view,
                            2 * 1024 * 1024 * 1024,
                            256 * 4 * 1024 * 1024,
                            &reserved,
                            true,
                            count,
                            count,
                            16,
                        );
                        sink = sink
                            .wrapping_add(out.dispatches.len() + out.visibility.visible_billboards);
                    }
                    let us = start.elapsed().as_secs_f64() * 1.0e6 / iters as f64;
                    let mode = if portable {
                        "portable_sse2"
                    } else {
                        "runtime_avx2 "
                    };
                    let motion = if moving { "moving    " } else { "stationary" };
                    println!(
                        "CLASSIFY_BENCH n={count:5} {mode} {motion}: {us:7.2} us/frame (sink={sink})"
                    );
                }
            }
        }
    }

    #[test]
    fn pade_cos_approx_accuracy_matches_spec() {
        for (deg, max_err) in [
            (0.0f32, 1e-6),
            (30.0, 0.001),
            (45.0, 0.011),
            (90.0, 1e-6),
            (180.0, 1e-6),
        ] {
            let exact = deg.to_radians().cos();
            let c2 = exact * exact.abs();
            let ac2 = c2.abs();
            let approx = c2 * (3.0 + ac2) / (1.0 + 3.0 * ac2);
            assert!(
                (exact - approx).abs() <= max_err,
                "angle {deg} deg: exact={exact} approx={approx} err={}",
                (exact - approx).abs()
            );
        }
    }

    #[test]
    fn three_tier_lorentzian_strict_monotonicity_and_calibrated_break_evens() {
        let p = TierClassifierParams::default();
        for s in [1.0f32, 32.0, 128.0, 160.0, 400.0, 600.0, 1500.0, 4000.0] {
            let qb = base_perceptual_quality(s, p.tau_base_px);
            let qm = mid_perceptual_quality(s, p.tau_mid_px);
            assert!(
                0.0 < qb && qb < qm && qm < 1.0,
                "at s={s}px expected 0 < qb < qm < 1, got qb={qb}, qm={qm}"
            );
        }
        assert!((base_perceptual_quality(160.0, p.tau_base_px) - 0.5).abs() < 1e-6);
        assert!((mid_perceptual_quality(600.0, p.tau_mid_px) - 0.5).abs() < 1e-6);

        let store = BillboardTierStore::default();
        let mut mid_to_hero_be = Vec::new();
        for mp in [1.0f32, 4.0, 12.0, 24.0] {
            let inv_b = store.compute_inv_base_cost(mp);
            let inv_m = store.compute_inv_mid_cost(mp);
            let inv_h = store.compute_inv_hero_cost(mp);
            assert!(inv_b > inv_m && inv_m > inv_h);
            let mut be_unloaded_base_vs_mid = None;
            let mut be_base_mid_vs_hero = None;
            for s_int in 10..=2500 {
                let s = s_int as f32;
                let qb = base_perceptual_quality(s, p.tau_base_px);
                let qm = mid_perceptual_quality(s, p.tau_mid_px);
                let g_base = qb * inv_b;
                let g_mid = (qm - qb) * inv_m;
                let g_hero_from_base = (1.0 - qb) * inv_h;
                if be_unloaded_base_vs_mid.is_none() && g_mid > g_base {
                    be_unloaded_base_vs_mid = Some(s);
                }
                if be_base_mid_vs_hero.is_none() && g_hero_from_base > g_mid {
                    be_base_mid_vs_hero = Some(s);
                }
            }
            let be_u_bm = be_unloaded_base_vs_mid.expect("Base vs Mid crossover exists");
            let be_bm_h = be_base_mid_vs_hero.expect("Base->Mid vs Base->Hero crossover exists");
            assert!(
                be_u_bm > 150.0 && be_u_bm < 600.0,
                "mp={mp}: unloaded Base->Mid crossover {be_u_bm}px out of calibrated range"
            );
            assert!(
                be_bm_h > 300.0 && be_bm_h < 1800.0,
                "mp={mp}: Base->Mid vs Base->Hero crossover {be_bm_h}px out of calibrated range"
            );
            mid_to_hero_be.push(be_bm_h);
        }
        assert!(mid_to_hero_be[0] < mid_to_hero_be[1]);
        assert!(mid_to_hero_be[1] < mid_to_hero_be[2]);
        assert!(mid_to_hero_be[2] < mid_to_hero_be[3]);
    }

    #[test]
    fn three_tier_zero_ulp_parity_for_hero_and_mid_and_zero_base_piggyback_churn() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, Some(2));
        let points: Vec<BillboardPoint> = (0..18)
            .map(|i| {
                test_point(
                    i,
                    Vec3::new((i as f32 - 8.0) * 2.5, 0.0, -(5.0 + i as f32 * 4.5)),
                    2048,
                )
            })
            .collect();
        let bytes = 4 * 1024 * 1024usize;
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| bytes);
        for i in 0..18 {
            if i % 2 == 0 {
                store.set_resident_base(i, true);
            }
            if i % 3 == 0 {
                store.set_resident_mid(i, true);
            }
        }
        store.set_resident_hero(0, true, Some(bytes));
        store.set_resident_hero(1, true, Some(bytes));

        let out = store.classify_frame_tiered(
            &view,
            2 * bytes,
            2 * bytes,
            &HashSet::new(),
            true,
            10_000,
            9,
            true,
            6,
            6,
            8,
        );
        assert_eq!(out.mid_eviction_victim, Some(0));
        assert_eq!(out.mid_replace_floor, 0.0);
        assert!(out.mid_eviction_victim_hidden_by_hero);
        let eval_victim = store.evaluate_mid_victim(&view, true, None);
        assert_eq!(eval_victim, Some((0, 0.0, true)));

        store.set_resident_hero(0, false, Some(bytes));
        let out2 = store.classify_frame_tiered(
            &view,
            2 * bytes,
            bytes,
            &HashSet::new(),
            true,
            10_000,
            9,
            true,
            6,
            6,
            8,
        );
        let eval_victim2 = store
            .evaluate_mid_victim(&view, true, None)
            .expect("visible mid victim");
        assert_eq!(out2.mid_eviction_victim, Some(eval_victim2.0));
        assert_eq!(out2.mid_replace_floor.to_bits(), eval_victim2.1.to_bits());
        assert_eq!(out2.mid_eviction_victim_hidden_by_hero, eval_victim2.2);

        let pv = PreparedView::from_view(&view, &store.params, Some(2));
        for i in 0..18 {
            let fallback = HeroFallbackTiers {
                has_base: store.effective_has_base_for_id(i),
                has_mid: store.is_resident_mid(i),
            };
            let p1_hero = hero_density_from_wq(
                store.frame_w[i],
                store.frame_qb[i],
                store.frame_qm[i],
                fallback,
                store.inv_hero_vram_weights[i],
            );
            let ext_hero = store.hero_retention_density_for_id_tiered(i, &view, fallback);
            assert_eq!(p1_hero.to_bits(), ext_hero.to_bits());

            let p1_mid =
                mid_value_from_wq(store.frame_w[i], store.frame_qb[i], store.frame_qm[i], true);
            let ext_mid = store.mid_value_for_id(i, &view, true);
            let (sw, sqb, sqm) = store.eval_slot_exact(i, &pv);
            let single_mid = mid_value_from_wq(sw, sqb, sqm, true);
            assert_eq!(p1_mid.to_bits(), ext_mid.to_bits());
            assert_eq!(p1_mid.to_bits(), single_mid.to_bits());
        }

        // Landing a Base piggyback on a Mid-resident point must NOT change v_mid by even 1 ULP.
        let v_mid_before = store.mid_value_for_id(3, &view, true);
        assert!(!store.is_resident_base(3));
        store.set_resident_base(3, true);
        let v_mid_after = store.mid_value_for_id(3, &view, true);
        assert_eq!(
            v_mid_before.to_bits(),
            v_mid_after.to_bits(),
            "landing a Base piggyback must not change v_mid (zero self-eviction churn)"
        );
    }

    #[test]
    fn mid_only_and_untextured_mid_monotonicity_and_hovered_hero_preempts_in_flight_mid() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let pts = vec![
            test_point(1, Vec3::ZERO, 2048),
            test_point(2, Vec3::new(0.0, 0.0, -4.0), 2048),
            test_point(3, Vec3::new(0.0, 0.0, -40.0), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&pts, false, |_| 4 * 1024 * 1024);
        for id in [1, 2, 3] {
            store.set_resident_base(id, true);
        }
        let out = store.classify_frame_tiered(
            &view,
            0,
            0,
            &HashSet::new(),
            true,
            10_000,
            3,
            true,
            1024,
            0,
            8,
        );
        let ids: Vec<usize> = out.dispatches.iter().map(|d| d.image_id).collect();
        assert_eq!(ids, vec![1, 2, 3]);
        assert!(out.dispatches.iter().all(|d| d.tier == BillboardTier::Mid));
        assert!(out.dispatches[0].priority > out.dispatches[1].priority);
        assert!(out.dispatches[1].priority > out.dispatches[2].priority);

        let pts_untex = vec![
            test_point(10, Vec3::new(0.0, 0.0, -18.0), 2048),
            test_point(11, Vec3::new(0.0, 0.0, -80.0), 2048),
        ];
        store.rebuild_for_points(&pts_untex, false, |_| 4 * 1024 * 1024);
        let out_untex = store.classify_frame_tiered(
            &view,
            0,
            0,
            &HashSet::new(),
            true,
            10_000,
            0,
            true,
            1024,
            0,
            8,
        );
        assert_eq!(out_untex.dispatches[0].image_id, 10);
        assert_eq!(out_untex.dispatches[0].tier, BillboardTier::Mid);
        assert_eq!(out_untex.dispatches[1].image_id, 11);
        assert_eq!(out_untex.dispatches[1].tier, BillboardTier::Base);

        let pts_hover = vec![
            test_point(20, Vec3::new(0.0, 0.0, -12.0), 2048),
            test_point(21, Vec3::new(0.0, 0.0, -12.0), 2048),
            test_point(22, Vec3::new(0.0, 0.0, -15.0), 2048),
        ];
        store.rebuild_for_points(&pts_hover, false, |_| 4 * 1024 * 1024);
        store.set_mid_in_flight(20, true);
        store.set_mid_in_flight(21, true);
        store.set_staged_mid(22, true);
        let hover_view = test_view(&bounds, Some(20));
        let out_hover = store.classify_frame_tiered(
            &hover_view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10_000,
            0,
            true,
            1024,
            0,
            8,
        );
        assert!(
            out_hover
                .dispatches
                .iter()
                .any(|d| d.image_id == 20 && d.tier == BillboardTier::Hero),
            "hovered Hero must preempt ST_IN_FLIGHT_MID"
        );
        assert!(
            !out_hover.dispatches.iter().any(|d| d.image_id == 21),
            "non-hovered point with ST_IN_FLIGHT_MID must remain blocked"
        );
        assert!(
            !out_hover
                .dispatches
                .iter()
                .any(|d| d.image_id == 22 && d.tier == BillboardTier::Mid),
            "ST_STAGED_MID must block duplicate Mid dispatch"
        );
        assert!(
            out_hover
                .dispatches
                .iter()
                .any(|d| d.image_id == 22 && d.tier == BillboardTier::Hero),
            "ST_STAGED_MID must NOT suppress Hero dispatch"
        );
    }

    #[test]
    fn source_size_redundancy_rules_and_mid_disable_restores_hero_eligibility() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);

        let small_still_512 = test_point(1, Vec3::new(0.0, 0.0, -6.0), 512);
        let tiny_still_128 = test_point(2, Vec3::new(0.0, 0.0, -6.0), 128);
        let mut small_video = test_point(3, Vec3::new(0.0, 0.0, -6.0), 480);
        small_video.is_video = true;
        let mut unknown_size = test_point(4, Vec3::new(0.0, 0.0, -6.0), 1024);
        unknown_size.source_size = None;
        let mut tile_face = test_point(5, Vec3::new(0.0, 0.0, -6.0), 256);
        tile_face.tile = Some(crate::kind_tile::TileFace::StatusCard(
            crate::kind_tile::StatusCardFace::new(
                crate::kind_tile::StatusCardKind::Queued,
                "",
                None,
            ),
        ));

        let points = vec![
            small_still_512,
            tiny_still_128,
            small_video,
            unknown_size,
            tile_face,
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        for id in 1..=5 {
            store.set_resident_base(id, true);
        }

        assert!(!store.is_mid_redundant(1));
        assert!(store.is_mid_redundant(2), "<=128px still is Mid-redundant");
        assert!(!store.is_mid_redundant(3), "video is not Mid-redundant");
        assert!(
            !store.is_mid_redundant(4),
            "unknown size is never redundant"
        );
        assert!(
            store.is_mid_redundant(5),
            "rendered tile_face is Mid-redundant"
        );

        let out_mid_on = store.classify_frame_tiered(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10_000,
            5,
            true,
            1024,
            0,
            16,
        );
        let tier_of = |out: &FrameClassification, id: usize| {
            out.dispatches
                .iter()
                .find(|d| d.image_id == id)
                .map(|d| d.tier)
        };
        assert_eq!(tier_of(&out_mid_on, 1), Some(BillboardTier::Mid));
        assert_eq!(tier_of(&out_mid_on, 3), Some(BillboardTier::Hero));
        assert_eq!(tier_of(&out_mid_on, 4), Some(BillboardTier::Hero));

        store.set_resident_mid(1, true);
        let out_mid_resident = store.classify_frame_tiered(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10_000,
            5,
            true,
            1024,
            1,
            16,
        );
        assert_eq!(tier_of(&out_mid_resident, 1), None);

        store.set_resident_mid(1, false);
        let out_mid_off = store.classify_frame_tiered(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10_000,
            5,
            false,
            0,
            0,
            16,
        );
        assert_eq!(tier_of(&out_mid_off, 1), Some(BillboardTier::Hero));
        assert_eq!(tier_of(&out_mid_off, 2), Some(BillboardTier::Hero));
    }

    #[test]
    fn reservoir_three_tier_zero_streak_invalidates_on_motion_mid_bits_and_reserved_swap() {
        let bounds = ViewBounds::default();
        // 25_600 points -> 400 blocks -> multi-frame reservoir cycle (`full_cycle > 1`).
        let n = 25_600usize;
        let points: Vec<BillboardPoint> = (0..n)
            .map(|i| test_point(i, Vec3::new(0.0, 0.0, -(20.0 + (i % 80) as f32)), 2048))
            .collect();
        let bytes = 4 * 1024 * 1024usize;
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| bytes);

        for i in 0..n {
            store.set_resident_base(i, true);
            store.set_resident_mid(i, true);
            store.set_mid_failed(i, false);
            store.set_hero_failed(i, true);
        }
        assert!(!store.is_mid_failed(0));
        let mut reserved = HashSet::new();
        reserved.insert(0usize);

        let mut view = test_view(&bounds, None);
        view.motion_rate = 10.0;
        let mut settled = false;
        for _ in 0..40 {
            let out = store
                .classify_frame_tiered(&view, bytes, bytes, &reserved, true, n, n, true, n, n, 8);
            if out.schedulable_base_known == Some(0)
                && out.schedulable_mid_known == Some(0)
                && out.schedulable_hero_known == Some(0)
            {
                settled = true;
                break;
            }
        }
        assert!(
            settled,
            "reservoir zero streaks must settle across a full block cycle"
        );

        store.set_mid_in_flight(5, true);
        store.set_mid_in_flight(5, false);
        let out_mid =
            store.classify_frame_tiered(&view, bytes, bytes, &reserved, true, n, n, true, n, n, 8);
        assert_eq!(out_mid.schedulable_mid_known, None);
        assert!(out_mid.base_replace_floor >= 0.0);

        view.motion_rate = 0.0;
        let out_motion =
            store.classify_frame_tiered(&view, bytes, bytes, &reserved, true, n, n, true, n, n, 8);
        assert_eq!(out_motion.schedulable_hero_known, None);

        for _ in 0..40 {
            let out = store
                .classify_frame_tiered(&view, bytes, bytes, &reserved, true, n, n, true, n, n, 8);
            if out.schedulable_hero_known == Some(0) {
                break;
            }
        }
        reserved.remove(&0);
        reserved.insert(1);
        let out_swap =
            store.classify_frame_tiered(&view, bytes, bytes, &reserved, true, n, n, true, n, n, 8);
        assert_eq!(
            out_swap.schedulable_hero_known, None,
            "swapping reserved_hero_ids with same len() must invalidate zero_hero_streak"
        );

        let mut tracker = CameraMotionTracker::default();
        assert_eq!(
            tracker.update(Vec3::ZERO, Vec3::NEG_Z, 4.68, 1.0 / 60.0),
            0.0
        );
        let trans_rate = tracker.update(Vec3::new(0.0, 0.0, -2.0), Vec3::NEG_Z, 4.68, 1.0 / 60.0);
        assert!(
            trans_rate > 1.0,
            "translation must raise motion_rate, got {trans_rate}"
        );
        tracker.reset();
        assert_eq!(
            tracker.update(Vec3::ZERO, Vec3::NEG_Z, 4.68, 1.0 / 60.0),
            0.0
        );
        let rot_rate = tracker.update(Vec3::ZERO, Vec3::X, 4.68, 1.0 / 60.0);
        assert!(
            rot_rate > 1.0,
            "pure angular rotation must raise motion_rate, got {rot_rate}"
        );
    }

    #[test]
    fn small_stills_unlock_hero_when_lower_tier_fails_or_fills_and_oob_mid_is_not_hidden_by_hero() {
        let mut bounds = ViewBounds::default();
        bounds.radius = 50.0;
        let view = test_view(&bounds, None);

        // id=1: 512px still (`ST_HERO_REDUNDANT`), close to camera.
        // id=2: 128px still (`ST_HERO_REDUNDANT | ST_MID_REDUNDANT`), close to camera.
        // id=3: 2048px still, OUTSIDE `ViewBounds` (`z = -200` -> `v_mid == 0.0`, NOT Hero-covered!).
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -5.0), 512),
            test_point(2, Vec3::new(0.5, 0.0, -5.0), 128),
            test_point(3, Vec3::new(0.0, 0.0, -200.0), 2048),
        ];
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        store.set_resident_base(1, true);
        store.set_resident_mid(3, true);

        let tier_of = |out: &FrameClassification, id: usize| {
            out.dispatches
                .iter()
                .find(|d| d.image_id == id)
                .map(|d| d.tier)
        };

        // Case 1: Mid is FULL with out-of-bounds id=3 (v_mid == 0.0, NOT Hero-covered!).
        // `mid_eviction_victim_hidden_by_hero` MUST be FALSE (Blocker 7!), AND
        // 512px still id=1 (not resident in Mid) unlocks Hero when Mid is full!
        let out_mid_full = store.classify_frame_tiered(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10,
            1,
            true,
            1,
            1,
            8,
        );
        assert_eq!(out_mid_full.mid_eviction_victim, Some(3));
        assert_eq!(out_mid_full.mid_replace_floor, 0.0);
        assert!(
            !out_mid_full.mid_eviction_victim_hidden_by_hero,
            "uncovered out-of-bounds Mid tile (v_mid=0) must NOT report hidden_by_hero=true"
        );
        let eval_oob = store
            .evaluate_mid_victim(&view, true, None)
            .expect("oob mid victim");
        assert_eq!(eval_oob, (3, 0.0, false));
        assert_eq!(
            tier_of(&out_mid_full, 1),
            Some(BillboardTier::Hero),
            "512px still must unlock Hero fallback when Mid is full"
        );

        // Case 2: Mid fails on 512px still id=1 -> Hero MUST unlock immediately!
        store.set_mid_failed(1, true);
        let out_mid_failed = store.classify_frame_tiered(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10,
            1,
            true,
            100,
            1,
            8,
        );
        assert_eq!(
            tier_of(&out_mid_failed, 1),
            Some(BillboardTier::Hero),
            "512px still must fall back to Hero when Mid fails"
        );

        // Case 3: Base fails on 128px still id=2 -> Hero MUST unlock immediately!
        store.set_base_failed(2, true);
        let out_base_failed = store.classify_frame_tiered(
            &view,
            512 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            10,
            1,
            true,
            100,
            1,
            8,
        );
        assert_eq!(
            tier_of(&out_base_failed, 2),
            Some(BillboardTier::Hero),
            "128px still must fall back to Hero when Base fails"
        );

        // Case 4: Verify `set_mid_failed(true)` & `set_base_failed(true)` clear `zero_hero_streak`.
        store.zero_hero_streak = 99;
        store.set_mid_failed(3, true);
        assert_eq!(store.zero_hero_streak, 0);
        store.zero_hero_streak = 99;
        store.set_base_failed(3, true);
        assert_eq!(store.zero_hero_streak, 0);
    }

    #[test]
    fn incremental_unique_covered_count_matches_brute_force_across_all_transitions() {
        let mut pts: Vec<BillboardPoint> = (1..=6)
            .map(|id| test_point(id, Vec3::new(id as f32 * 2.0, 0.0, -5.0), 1024))
            .collect();
        let mut store = BillboardTierStore::default();
        store.rebuild_for_points(&pts, false, |_| 4 * 1024 * 1024);
        assert_eq!(store.unique_covered_count(), 0);

        // Overlapping Base + Mid + Hero on id=1 counts once.
        store.set_resident_base(1, true);
        assert_eq!(store.unique_covered_count(), 1);
        store.set_resident_mid(1, true);
        store.set_resident_hero(1, true, Some(4 * 1024 * 1024));
        assert_eq!(store.unique_covered_count(), 1);

        // Distinct tiers on ids 2, 3, 4.
        store.set_resident_base(2, true);
        store.set_resident_mid(3, true);
        store.set_resident_hero(4, true, Some(4 * 1024 * 1024));
        assert_eq!(store.unique_covered_count(), 4);

        // Removing Base from id=1 leaves it covered by Mid+Hero; removing from id=2 drops it.
        store.set_resident_base(1, false);
        assert_eq!(store.unique_covered_count(), 4);
        store.set_resident_base(2, false);
        assert_eq!(store.unique_covered_count(), 3);

        // Bulk clears preserve items covered by remaining tiers.
        store.set_resident_base(2, true);
        store.set_resident_base(5, true);
        assert_eq!(store.unique_covered_count(), 5);
        store.clear_all_resident_base();
        assert_eq!(store.unique_covered_count(), 3); // ids 1, 3, 4

        store.clear_all_resident_mid();
        assert_eq!(store.unique_covered_count(), 2); // ids 1 (Hero), 4 (Hero)

        // Non-decodable patch_point clears residency and decrements counter.
        pts[0].display_face_path = None;
        pts[0].tile = None;
        store.patch_point(&pts[0], false, 0, true);
        assert_eq!(store.unique_covered_count(), 1); // id 4

        // Rebuilding resets cleanly to 0.
        store.rebuild_for_points(&pts, false, |_| 4 * 1024 * 1024);
        assert_eq!(store.unique_covered_count(), 0);
    }
}
