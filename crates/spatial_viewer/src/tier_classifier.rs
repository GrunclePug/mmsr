//! Differentiable, data-oriented per-frame billboard tier classifier.
//!
//! Replaces separate timer-driven Hero and Tier-0 schedulers, binary screen-size
//! cliffs, frame-time concurrency throttles, and stale candidate caches with a
//! single pure per-frame classification pass over flat SoA arrays.
//!
//! Every frame, each evaluated image is classified across three quality tiers:
//! - [`BillboardTier::Unloaded`] (point-cloud marker)
//! - [`BillboardTier::Base`] (128x128 mipmapped BC1/RGBA8 GPU-instanced atlas tile)
//! - [`BillboardTier::Hero`] (full-resolution BC7/RGBA8 surface)
//!
//! using smooth, differentiable importance, perceptual quality, and scale-invariant
//! Lagrangian VRAM shadow prices tuned jointly for:
//! - time from entering view to Base quality,
//! - time from entering close view to Hero quality,
//! - importance-weighted perceptual quality,
//! - full productive VRAM utilization without eviction churn.
//!
//! For catalogs up to [`FULL_SCAN_POINT_LIMIT`] points, every point is evaluated
//! every frame in a linear SoA pass. Beyond that (e.g. 50k+ images), a
//! ReSTIR-style probabilistic strided temporal reservoir evaluates a fixed
//! O(1)-bounded strided slice plus the persistent hot frontier, hovered point,
//! and resident Heroes each frame.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
};

use bevy::prelude::*;
use spatial_api::PointStatus;

use crate::{
    image_loading::{BillboardPoint, SchedulingView},
    point_cloud::ViewBounds,
};

/// Quality tier assigned to an image.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum BillboardTier {
    #[default]
    Unloaded = 0,
    Base = 1,
    Hero = 2,
}

/// Catalogs up to this size are evaluated completely every frame in one linear
/// SoA pass (~30 us at 10k points). Larger catalogs automatically engage the
/// fixed-cost strided temporal reservoir so per-frame CPU stays O(1)-bounded
/// even at 50k-500k images.
const FULL_SCAN_POINT_LIMIT: usize = 12_288;
/// Number of fresh points probed per frame when `len > FULL_SCAN_POINT_LIMIT`.
const RESERVOIR_STRIDE_SLICE: usize = 8_192;
/// Persistent hot candidate frontier carried frame-to-frame in large catalogs.
const RESERVOIR_CAPACITY: usize = 256;
/// Prime stride across dense slots so every point in a 50k catalog is probed
/// evenly across the entire catalog in ~6 frames with zero spatial hash tables.
const RESERVOIR_PRIME_STRIDE: usize = 7_919;

/// Reference Hero surface size (10 MiB) used to normalize VRAM weight cleanly.
const HERO_VRAM_REF_BYTES: f32 = 10.0 * 1024.0 * 1024.0;
const MIN_NORM_HERO_VRAM: f32 = 0.05;
/// Default megapixel estimate when `source_size` has not been probed yet.
const UNKNOWN_SOURCE_MPIX: f32 = 4.0;
/// Cosine threshold matching a wide ~110-degree forward cone for live coverage
/// telemetry.
const VISIBLE_CONE_MIN_COS: f32 = 0.45;
/// Minimum projected height (px) for live coverage telemetry.
const VISIBLE_MIN_SCREEN_PX: f32 = 8.0;

const FLAG_GENERATING: u8 = 1 << 0;
const FLAG_CACHED_ON_DISK: u8 = 1 << 1;
const FLAG_BASE_FAILED: u8 = 1 << 2;
const FLAG_HERO_FAILED: u8 = 1 << 3;
const FLAG_REVISED_HERO: u8 = 1 << 4;

/// Smooth, differentiable parameters of the per-frame tier classifier, tuned by
/// gradient-based multi-objective optimization over real catalog trajectories.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierClassifierParams {
    /// Projected screen height (px) at which a 128px Base tile drops to
    /// `2^(-1/q_power)` of full perceptual sharpness.
    pub tau_base_px: f32,
    /// Sharpness exponent of the Base perceptual quality rolloff.
    pub q_power: f32,
    /// Distance decay exponent (`> 2.0` keeps 3D spherical shells convergent).
    pub dist_exp: f32,
    /// Effective distance stretch factor for billboards directly behind camera.
    pub behind_stretch: f32,
    /// Angular concentration exponent around the camera forward axis.
    pub ang_exp: f32,
    /// Screen-size saturation pivot (px) in the visual importance weight.
    pub size_s0_px: f32,
    /// Screen-size importance exponent.
    pub size_exp: f32,
    /// Sublinear VRAM knapsack exponent on `(hero_bytes / 10 MiB)`.
    pub vram_exp: f32,
    /// Relative decode cost multiplier of Hero vs Base (`c_hero / c_base`).
    pub hero_cost_mult: f32,
    /// Per-megapixel cost slope for full-res Hero decode + BC7 encode.
    pub mp_hero_slope: f32,
    /// Per-megapixel cost slope for Base decode + BC1 downsample.
    pub mp_base_slope: f32,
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
        // Jointly Pareto-tuned parameters across cold/warm 3D grids, 3D cluster
        // clouds, and tight VRAM budgets, snapped to exact algebraic exponents
        // (2.0 / 2.5 / 0.5) so the per-frame SoA pass executes with zero
        // transcendental `powf` calls.
        Self {
            tau_base_px: 120.0,
            q_power: 2.0,
            dist_exp: 2.5,
            behind_stretch: 5.70,
            ang_exp: 2.0,
            size_s0_px: 15.2,
            size_exp: 0.5,
            vram_exp: 0.5,
            hero_cost_mult: 2.22,
            mp_hero_slope: 0.081,
            mp_base_slope: 0.033,
            stay_margin: 0.55,
            vram_ramp_center: 0.90,
            vram_ramp_width: 0.03,
            hover_boost: 64.0,
        }
    }
}

/// Camera and viewport inputs consumed by [`TierClassifier::classify_frame`].
#[derive(Clone, Copy)]
pub struct ClassifierView<'a> {
    pub scheduling: SchedulingView,
    pub bounds: &'a ViewBounds,
    pub reference_distance: f32,
    pub focal_length_px: f32,
    pub billboard_world_size: f32,
    pub hovered_image_id: Option<usize>,
}

impl ClassifierView<'_> {
    #[inline]
    pub fn projected_screen_px(&self, distance: f32, scale: f32) -> f32 {
        let d = distance.max(1e-3);
        let s = scale.max(0.0);
        if self.focal_length_px > 0.0 && self.billboard_world_size > 0.0 {
            (self.billboard_world_size * s * self.focal_length_px) / d
        } else {
            // Headless unit tests without a camera projection fall back to a
            // reference-distance-calibrated pixel scale so the math stays smooth.
            128.0 * (self.reference_distance.max(1.0) * s) / d
        }
    }
}

/// One unified worker dispatch action emitted by [`TierClassifier::classify_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierDispatch {
    pub image_id: usize,
    pub tier: BillboardTier,
    pub priority: f32,
    pub is_replacement: bool,
}

/// Live visibility and perceptual quality telemetry produced for free during
/// the per-frame SoA classification pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameVisibilitySummary {
    pub visible_billboards: usize,
    pub visible_textured: usize,
    pub visible_hero: usize,
    pub perceptual_quality_sum: f64,
    pub perceptual_weight_sum: f64,
    pub schedulable_base: usize,
    pub schedulable_hero: usize,
}

/// Complete per-frame classification output for the unified billboard pipeline.
#[derive(Debug, Default)]
pub struct FrameClassification {
    /// Ranked work items to dispatch across the shared decode worker pool.
    pub dispatches: Vec<TierDispatch>,
    /// Lowest-importance resident Base tile (when the Base atlas is full), so
    /// incoming higher-utility tiles replace distant ones cleanly.
    pub base_eviction_victim: Option<usize>,
    /// Smooth dual shadow price applied to Hero VRAM this frame.
    #[cfg(test)]
    pub hero_shadow_price: f32,
    /// Exact visibility & quality metrics gathered during the same pass.
    pub visibility: FrameVisibilitySummary,
    /// Schedulable Base count once known with catalog-wide certainty (`Some(0)`
    /// on full-scan catalogs or after a full strided reservoir cycle finds none).
    pub schedulable_base_known: Option<usize>,
    /// Schedulable Hero count once known with catalog-wide certainty.
    pub schedulable_hero_known: Option<usize>,
}

/// Flat SoA per-frame tier classifier resource.
#[derive(Resource)]
pub struct TierClassifier {
    params: TierClassifierParams,

    // --- Flat contiguous SoA columns (indexed by dense slot `0..len`) ---
    image_ids: Vec<usize>,
    pos_x: Vec<f32>,
    pos_y: Vec<f32>,
    pos_z: Vec<f32>,
    scales: Vec<f32>,
    score_mults: Vec<f32>,
    mpix: Vec<f32>,
    hero_bytes: Vec<u32>,
    hero_vram_weights: Vec<f32>,
    base_costs: Vec<f32>,
    hero_costs: Vec<f32>,
    flags: Vec<u8>,
    resident_base: Vec<u8>,
    resident_hero: Vec<u8>,
    in_flight_tier: Vec<u8>,
    staged_base: Vec<u8>,

    /// Reverse lookup used only on discrete state mutations, never in the hot
    /// per-frame classification scan.
    id_to_slot: HashMap<usize, u32>,
    /// Dense slot list of current resident Heroes so Hero shadow-price and
    /// eviction checks are always O(|Hero|) rather than O(N).
    hero_slots: Vec<u32>,
    /// Dense slot list of revised resident Heroes awaiting in-place reload.
    revised_slots: Vec<u32>,

    // --- ReSTIR-style probabilistic strided temporal reservoir for 50k+ ---
    reservoir: Vec<u32>,
    seen_stamp: Vec<u32>,
    stamp: u32,
    scan_cursor: usize,
    /// Tracked worst resident Base tile slot across frames so 50k+ full-atlas
    /// victim selection stays O(1)-bounded alongside the strided slice.
    last_base_victim_slot: Option<u32>,
    /// Reusable O(log K) min-heap for reservoir top-K selection (zero per-frame allocs).
    scratch_reservoir: BinaryHeap<Reverse<(u32, u32)>>,
    /// Reusable scratch buffers for O(|Hero| log |Hero|) all-or-nothing
    /// multi-victim Hero displacement pricing (zero per-frame allocs).
    scratch_hero_residents: Vec<(f32, usize, usize)>,
    scratch_hero_steps: Vec<(usize, f32)>,
    /// Consecutive strided-slice frames finding 0 schedulable Base/Hero items
    /// in large (> `FULL_SCAN_POINT_LIMIT`) catalogs.
    zero_base_streak: usize,
    zero_hero_streak: usize,
}

impl Default for TierClassifier {
    fn default() -> Self {
        Self::with_params(TierClassifierParams::default())
    }
}

impl TierClassifier {
    pub fn with_params(params: TierClassifierParams) -> Self {
        Self {
            params,
            image_ids: Vec::new(),
            pos_x: Vec::new(),
            pos_y: Vec::new(),
            pos_z: Vec::new(),
            scales: Vec::new(),
            score_mults: Vec::new(),
            mpix: Vec::new(),
            hero_bytes: Vec::new(),
            hero_vram_weights: Vec::new(),
            base_costs: Vec::new(),
            hero_costs: Vec::new(),
            flags: Vec::new(),
            resident_base: Vec::new(),
            resident_hero: Vec::new(),
            in_flight_tier: Vec::new(),
            staged_base: Vec::new(),
            id_to_slot: HashMap::new(),
            hero_slots: Vec::new(),
            revised_slots: Vec::new(),
            reservoir: Vec::with_capacity(RESERVOIR_CAPACITY),
            seen_stamp: Vec::new(),
            stamp: 0,
            scan_cursor: 0,
            last_base_victim_slot: None,
            scratch_reservoir: BinaryHeap::with_capacity(RESERVOIR_CAPACITY + 1),
            scratch_hero_residents: Vec::new(),
            scratch_hero_steps: Vec::new(),
            zero_base_streak: 0,
            zero_hero_streak: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.image_ids.is_empty()
    }

    #[inline]
    fn compute_vram_weight(&self, bytes: u32) -> f32 {
        ((bytes as f32 / HERO_VRAM_REF_BYTES).max(MIN_NORM_HERO_VRAM)).powf(self.params.vram_exp)
    }

    #[inline]
    fn compute_base_cost(&self, mp: f32) -> f32 {
        1.0 + self.params.mp_base_slope * mp
    }

    #[inline]
    fn compute_hero_cost(&self, mp: f32) -> f32 {
        self.params.hero_cost_mult * (1.0 + self.params.mp_hero_slope * mp)
    }

    /// Rebuilds the flat SoA tables for a projection snapshot, preserving
    /// residency flags supplied by `state_lookup`.
    pub fn rebuild_for_points<FBytes, FState>(
        &mut self,
        points: &[BillboardPoint],
        any_scored: bool,
        mut est_hero_bytes: FBytes,
        mut state_lookup: FState,
    ) where
        FBytes: FnMut(&BillboardPoint) -> usize,
        FState: FnMut(usize) -> PointResidencySnapshot,
    {
        self.image_ids.clear();
        self.pos_x.clear();
        self.pos_y.clear();
        self.pos_z.clear();
        self.scales.clear();
        self.score_mults.clear();
        self.mpix.clear();
        self.hero_bytes.clear();
        self.hero_vram_weights.clear();
        self.base_costs.clear();
        self.hero_costs.clear();
        self.flags.clear();
        self.resident_base.clear();
        self.resident_hero.clear();
        self.in_flight_tier.clear();
        self.staged_base.clear();
        self.id_to_slot.clear();
        self.hero_slots.clear();
        self.revised_slots.clear();
        self.reservoir.clear();
        self.seen_stamp.clear();
        self.stamp = 0;
        self.scan_cursor = 0;
        self.last_base_victim_slot = None;
        self.zero_base_streak = 0;
        self.zero_hero_streak = 0;

        let cap = points.len();
        self.image_ids.reserve(cap);
        self.pos_x.reserve(cap);
        self.pos_y.reserve(cap);
        self.pos_z.reserve(cap);
        self.scales.reserve(cap);
        self.score_mults.reserve(cap);
        self.mpix.reserve(cap);
        self.hero_bytes.reserve(cap);
        self.hero_vram_weights.reserve(cap);
        self.base_costs.reserve(cap);
        self.hero_costs.reserve(cap);
        self.flags.reserve(cap);
        self.resident_base.reserve(cap);
        self.resident_hero.reserve(cap);
        self.in_flight_tier.reserve(cap);
        self.staged_base.reserve(cap);
        self.id_to_slot.reserve(cap);
        self.seen_stamp.reserve(cap);

        for point in points {
            if !point.is_decodable() || self.id_to_slot.contains_key(&point.image_id) {
                continue;
            }
            let slot = self.image_ids.len() as u32;
            let bytes = est_hero_bytes(point).min(u32::MAX as usize) as u32;
            let mp = point_megapixels(point);
            let snap = state_lookup(point.image_id);
            let mut flags = 0u8;
            if point.status == PointStatus::Generating {
                flags |= FLAG_GENERATING;
            }
            if snap.cached_on_disk {
                flags |= FLAG_CACHED_ON_DISK;
            }
            if snap.base_failed {
                flags |= FLAG_BASE_FAILED;
            }
            if snap.hero_failed {
                flags |= FLAG_HERO_FAILED;
            }
            if snap.revised_hero {
                flags |= FLAG_REVISED_HERO;
            }

            self.id_to_slot.insert(point.image_id, slot);
            self.image_ids.push(point.image_id);
            self.pos_x.push(point.position.x);
            self.pos_y.push(point.position.y);
            self.pos_z.push(point.position.z);
            self.scales.push(point.scale);
            self.score_mults
                .push(score_multiplier(point.score, any_scored));
            self.mpix.push(mp);
            self.hero_bytes.push(bytes);
            self.hero_vram_weights.push(self.compute_vram_weight(bytes));
            self.base_costs.push(self.compute_base_cost(mp));
            self.hero_costs.push(self.compute_hero_cost(mp));
            self.flags.push(flags);
            self.resident_base.push(u8::from(snap.resident_base));
            self.resident_hero.push(u8::from(snap.resident_hero));
            self.in_flight_tier.push(snap.in_flight as u8);
            self.staged_base.push(u8::from(snap.staged_base));
            self.seen_stamp.push(0);

            if snap.resident_hero {
                self.hero_slots.push(slot);
            }
            if snap.revised_hero {
                self.revised_slots.push(slot);
            }
        }
    }

    pub fn set_position(&mut self, image_id: usize, position: Vec3) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            self.pos_x[i] = position.x;
            self.pos_y[i] = position.y;
            self.pos_z[i] = position.z;
        }
    }

    pub fn set_resident_base(&mut self, image_id: usize, resident: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            self.resident_base[i] = u8::from(resident);
            if resident {
                self.flags[i] &= !(FLAG_BASE_FAILED | FLAG_CACHED_ON_DISK);
                self.staged_base[i] = 0;
                if self.in_flight_tier[i] == BillboardTier::Base as u8 {
                    self.in_flight_tier[i] = BillboardTier::Unloaded as u8;
                }
            }
        }
    }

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
        let was_hero = self.resident_hero[i] != 0;
        self.resident_hero[i] = u8::from(resident);
        if let Some(bytes) = actual_bytes {
            let b = bytes.min(u32::MAX as usize) as u32;
            self.hero_bytes[i] = b;
            self.hero_vram_weights[i] = self.compute_vram_weight(b);
        }
        if resident {
            self.flags[i] &= !FLAG_HERO_FAILED;
            if self.in_flight_tier[i] == BillboardTier::Hero as u8 {
                self.in_flight_tier[i] = BillboardTier::Unloaded as u8;
            }
            if !was_hero {
                self.hero_slots.push(slot);
            }
        } else if was_hero {
            if let Some(pos) = self.hero_slots.iter().position(|&s| s == slot) {
                self.hero_slots.swap_remove(pos);
            }
            self.set_revised_hero(image_id, false);
        }
    }

    pub fn set_in_flight(&mut self, image_id: usize, tier: BillboardTier) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            self.in_flight_tier[slot as usize] = tier as u8;
        }
    }

    /// Clears `in_flight_tier` for `image_id` only when it is currently
    /// marked `Hero`, preserving any concurrent `Base` decode.
    pub fn clear_hero_in_flight_for_id(&mut self, image_id: usize) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if self.in_flight_tier[i] == BillboardTier::Hero as u8 {
                self.in_flight_tier[i] = BillboardTier::Unloaded as u8;
            }
        }
    }

    #[inline]
    fn effective_has_base_slot(&self, i: usize) -> bool {
        self.resident_base[i] != 0
            || self.staged_base[i] != 0
            || (self.flags[i] & FLAG_CACHED_ON_DISK) != 0
    }

    /// Single source of truth for whether `image_id` already has (or is about
    /// to upload from staging/disk-cache) a Tier-0 Base tile.
    #[inline]
    pub fn effective_has_base_for_id(&self, image_id: usize) -> bool {
        self.id_to_slot
            .get(&image_id)
            .is_some_and(|&slot| self.effective_has_base_slot(slot as usize))
    }

    pub fn set_staged_base(&mut self, image_id: usize, staged: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            self.staged_base[slot as usize] = u8::from(staged);
        }
    }

    pub fn set_cached_on_disk(&mut self, image_id: usize, cached: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if cached {
                self.flags[i] |= FLAG_CACHED_ON_DISK;
            } else {
                self.flags[i] &= !FLAG_CACHED_ON_DISK;
            }
        }
    }

    pub fn mark_cached_on_disk_batch(&mut self, image_ids: &[usize]) {
        for &id in image_ids {
            self.set_cached_on_disk(id, true);
        }
    }

    pub fn set_base_failed(&mut self, image_id: usize, failed: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if failed {
                self.flags[i] |= FLAG_BASE_FAILED;
            } else {
                self.flags[i] &= !FLAG_BASE_FAILED;
            }
        }
    }

    pub fn set_hero_failed(&mut self, image_id: usize, failed: bool) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if failed {
                self.flags[i] |= FLAG_HERO_FAILED;
            } else {
                self.flags[i] &= !FLAG_HERO_FAILED;
            }
        }
    }

    pub fn set_revised_hero(&mut self, image_id: usize, revised: bool) {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return;
        };
        let i = slot as usize;
        let was = (self.flags[i] & FLAG_REVISED_HERO) != 0;
        if revised {
            self.flags[i] |= FLAG_REVISED_HERO;
            if !was {
                self.revised_slots.push(slot);
            }
        } else {
            self.flags[i] &= !FLAG_REVISED_HERO;
            if was {
                if let Some(pos) = self.revised_slots.iter().position(|&s| s == slot) {
                    self.revised_slots.swap_remove(pos);
                }
            }
        }
    }

    /// Clears all in-flight and staged Base flags (e.g. when entering GPU yield).
    pub fn clear_base_workers(&mut self) {
        for i in 0..self.image_ids.len() {
            if self.in_flight_tier[i] == BillboardTier::Base as u8 {
                self.in_flight_tier[i] = BillboardTier::Unloaded as u8;
            }
            self.staged_base[i] = 0;
            self.flags[i] &= !FLAG_CACHED_ON_DISK;
        }
    }

    /// Clears all Base-failed flags (called when requeuing missing points).
    pub fn clear_base_failures(&mut self) {
        for flag in &mut self.flags {
            *flag &= !FLAG_BASE_FAILED;
        }
    }

    /// Updates metadata for one revised point in place (inserting a new slot if
    /// the item just became decodable, or zeroing scale if it became
    /// non-decodable).
    pub fn patch_point(
        &mut self,
        point: &BillboardPoint,
        any_scored: bool,
        est_hero_bytes: usize,
        visual_changed: bool,
    ) {
        if !point.is_decodable() {
            if let Some(&slot) = self.id_to_slot.get(&point.image_id) {
                let i = slot as usize;
                self.scales[i] = 0.0;
                self.resident_base[i] = 0;
                self.staged_base[i] = 0;
                self.in_flight_tier[i] = BillboardTier::Unloaded as u8;
                self.flags[i] &= !FLAG_CACHED_ON_DISK;
                self.set_revised_hero(point.image_id, false);
            }
            return;
        }
        let i = if let Some(&slot) = self.id_to_slot.get(&point.image_id) {
            slot as usize
        } else {
            let slot = self.image_ids.len() as u32;
            let b = est_hero_bytes.min(u32::MAX as usize) as u32;
            let mp = point_megapixels(point);
            let mut flags = 0u8;
            if point.status == PointStatus::Generating {
                flags |= FLAG_GENERATING;
            }
            self.id_to_slot.insert(point.image_id, slot);
            self.image_ids.push(point.image_id);
            self.pos_x.push(point.position.x);
            self.pos_y.push(point.position.y);
            self.pos_z.push(point.position.z);
            self.scales.push(point.scale);
            self.score_mults
                .push(score_multiplier(point.score, any_scored));
            self.mpix.push(mp);
            self.hero_bytes.push(b);
            self.hero_vram_weights.push(self.compute_vram_weight(b));
            self.base_costs.push(self.compute_base_cost(mp));
            self.hero_costs.push(self.compute_hero_cost(mp));
            self.flags.push(flags);
            self.resident_base.push(0);
            self.resident_hero.push(0);
            self.in_flight_tier.push(BillboardTier::Unloaded as u8);
            self.staged_base.push(0);
            self.seen_stamp.push(0);
            return;
        };
        self.pos_x[i] = point.position.x;
        self.pos_y[i] = point.position.y;
        self.pos_z[i] = point.position.z;
        self.scales[i] = point.scale;
        self.score_mults[i] = score_multiplier(point.score, any_scored);
        let mp = point_megapixels(point);
        self.mpix[i] = mp;
        self.base_costs[i] = self.compute_base_cost(mp);
        self.hero_costs[i] = self.compute_hero_cost(mp);
        if self.resident_hero[i] == 0 {
            let b = est_hero_bytes.min(u32::MAX as usize) as u32;
            self.hero_bytes[i] = b;
            self.hero_vram_weights[i] = self.compute_vram_weight(b);
        }
        if point.status == PointStatus::Generating {
            self.flags[i] |= FLAG_GENERATING;
        } else {
            self.flags[i] &= !FLAG_GENERATING;
        }
        if visual_changed {
            self.flags[i] &= !(FLAG_BASE_FAILED | FLAG_HERO_FAILED | FLAG_CACHED_ON_DISK);
            self.resident_base[i] = 0;
            self.staged_base[i] = 0;
        }
    }

    /// Updates the estimated Hero VRAM bytes for one non-resident point (e.g.
    /// after an unprobed image finished decoding and its real byte size was
    /// observed before arrival eviction rejected it).
    pub fn set_estimated_hero_bytes(&mut self, image_id: usize, bytes: usize) {
        if let Some(&slot) = self.id_to_slot.get(&image_id) {
            let i = slot as usize;
            if self.resident_hero[i] == 0 {
                let b = bytes.min(u32::MAX as usize) as u32;
                self.hero_bytes[i] = b;
                self.hero_vram_weights[i] = self.compute_vram_weight(b);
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
        for i in 0..self.image_ids.len() {
            if self.resident_hero[i] != 0 {
                continue;
            }
            if let Some(bytes) = est_bytes_for_id(self.image_ids[i]) {
                let b = bytes.min(u32::MAX as usize) as u32;
                self.hero_bytes[i] = b;
                self.hero_vram_weights[i] = self.compute_vram_weight(b);
            }
        }
    }

    #[inline]
    fn accumulate_visibility(
        &self,
        i: usize,
        view: &ClassifierView<'_>,
        vis: &mut FrameVisibilitySummary,
    ) {
        let pos = Vec3::new(self.pos_x[i], self.pos_y[i], self.pos_z[i]);
        let to_pt = pos - view.scheduling.position;
        let dist = to_pt.length();
        let cam_cos = if dist <= 1e-4 {
            1.0
        } else {
            to_pt.dot(view.scheduling.forward) / dist
        };
        if cam_cos >= VISIBLE_CONE_MIN_COS
            && !view
                .bounds
                .is_beyond(view.scheduling.position, pos, self.scales[i])
        {
            let cam_spx = view.projected_screen_px(dist, self.scales[i]);
            if cam_spx >= VISIBLE_MIN_SCREEN_PX {
                vis.visible_billboards += 1;
                let has_hero = self.resident_hero[i] != 0;
                let has_base = self.resident_base[i] != 0;
                if has_hero || has_base {
                    vis.visible_textured += 1;
                }
                if has_hero {
                    vis.visible_hero += 1;
                }
                let s_clamped = cam_spx.min(500.0);
                // Smooth perceptual weight ~ s^1.25 via two hardware sqrts (zero powf).
                let weight = f64::from(s_clamped * s_clamped.sqrt().sqrt());
                let q_eff = if has_hero {
                    1.0
                } else if has_base {
                    let u = cam_spx * (1.0 / 128.0);
                    f64::from(1.0 / (1.0 + u * u).sqrt())
                } else {
                    0.0
                };
                vis.perceptual_weight_sum += weight;
                vis.perceptual_quality_sum += weight * q_eff;
            }
        }
    }

    /// Evaluates smooth visual importance `w_i` and Base perceptual quality
    /// `Q(Base, s_i)` for dense slot `i`.
    #[inline]
    fn evaluate_slot(
        &self,
        i: usize,
        view: &ClassifierView<'_>,
        hovered_slot: Option<u32>,
    ) -> (f32, f32, f32, f32) {
        let pos = Vec3::new(self.pos_x[i], self.pos_y[i], self.pos_z[i]);
        let scale = self.scales[i];
        if view.bounds.is_beyond(view.scheduling.position, pos, scale) {
            return (0.0, 0.0, 0.0, -1.0);
        }
        let (dist, align) = view.scheduling.approach_distance_and_alignment(pos);
        let screen_px = view.projected_screen_px(dist, scale);
        let p = &self.params;
        let away = (1.0 - align.clamp(-1.0, 1.0)) * 0.5;
        let ang_base = 1.0 + p.behind_stretch * away;
        let ang_w = pow_neg_fast(ang_base, p.ang_exp);
        let dist_base = 1.0 + dist / view.reference_distance.max(1.0);
        let dist_w = pow_neg_fast(dist_base, p.dist_exp);
        let size_ratio = screen_px / (screen_px + p.size_s0_px);
        let size_w = pow_pos_fast(size_ratio, p.size_exp);
        let is_hovered = hovered_slot == Some(i as u32);
        let hover_w = if is_hovered { p.hover_boost } else { 1.0 };
        let w = ang_w * dist_w * size_w * self.score_mults[i] * hover_w;
        // A hovered billboard is inspected directly (and grows in view), so its
        // effective target sharpness is full Hero rather than a 128px Base tile.
        let effective_qb_px = if is_hovered {
            screen_px.max(p.tau_base_px * 5.0)
        } else {
            screen_px
        };
        let qb = base_perceptual_quality(effective_qb_px, p.tau_base_px, p.q_power);
        (w, qb, screen_px, align)
    }

    /// Differentiable Hero retention value per normalized VRAM unit for any
    /// image (used identically for admission shadow pricing and eviction order
    /// so admission and eviction never disagree).
    #[inline]
    pub fn hero_retention_density_for_id(
        &self,
        image_id: usize,
        view: &ClassifierView<'_>,
        has_base_tile: bool,
    ) -> f32 {
        let Some(&slot) = self.id_to_slot.get(&image_id) else {
            return 0.0;
        };
        let hovered_slot = view
            .hovered_image_id
            .and_then(|id| self.id_to_slot.get(&id).copied());
        let i = slot as usize;
        let (w, qb, _, _) = self.evaluate_slot(i, view, hovered_slot);
        if w <= 0.0 {
            return 0.0;
        }
        let marginal = if has_base_tile { w * (1.0 - qb) } else { w };
        marginal / self.hero_vram_weights[i].max(1e-4)
    }

    /// Scale-invariant displacement margin (`1.0 + stay_margin`) applied when
    /// comparing an incoming Hero against a resident Hero it would evict.
    #[inline]
    pub fn displacement_ratio(&self) -> f32 {
        1.0 + self.params.stay_margin
    }

    /// Runs the unified differentiable per-frame classification pass over flat
    /// SoA arrays and returns up to `worker_slots` ranked dispatch actions
    /// across both `Base` and `Hero` tiers.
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
        let n = self.image_ids.len();
        if n == 0 {
            return FrameClassification::default();
        }
        let hovered_slot = view
            .hovered_image_id
            .and_then(|id| self.id_to_slot.get(&id).copied());

        // 1. Compute scale-invariant smooth dual VRAM shadow price AND the
        //    exact all-or-nothing multi-victim displacement prefix table from
        //    unreserved resident Heroes in O(|Hero| log |Hero|), using the
        //    same `effective_has_base` and sort order as eviction.
        let mut hero_residents = std::mem::take(&mut self.scratch_hero_residents);
        hero_residents.clear();
        for &slot in &self.hero_slots {
            let i = slot as usize;
            if self.resident_hero[i] == 0 || reserved_hero_ids.contains(&self.image_ids[i]) {
                continue;
            }
            let (w, qb, _, _) = self.evaluate_slot(i, view, hovered_slot);
            let marginal = if self.effective_has_base_slot(i) {
                w * (1.0 - qb)
            } else {
                w
            };
            let density = marginal / self.hero_vram_weights[i].max(1e-4);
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
        let ramp = sigmoid((hero_rho - p.vram_ramp_center) / p.vram_ramp_width.max(1e-4));
        let mut hero_shadow_price = hero_v_min * (1.0 + p.stay_margin) * ramp;
        if has_unreserved_hero_residents && hero_committed_bytes >= hero_budget_bytes {
            hero_shadow_price = hero_shadow_price.max(hero_v_min * (1.0 + p.stay_margin));
        }

        let base_usable = base_active && base_capacity > 0 && view.bounds.drawn_elsewhere.is_none();
        let base_full = base_usable && base_resident >= base_capacity;
        let hero_allowed = hero_budget_bytes > 0;

        // 2. Choose evaluation set:
        //    - Full linear SoA scan for catalogs <= 12,288 points (~30 us)
        //    - ReSTIR-style strided temporal reservoir for 50k+ catalogs!
        let full_scan = n <= FULL_SCAN_POINT_LIMIT;
        let slice = RESERVOIR_STRIDE_SLICE.min(n);
        let start_cursor = self.scan_cursor % n;
        let stride = coprime_stride(n, RESERVOIR_PRIME_STRIDE);
        let mut top_dispatches: Vec<TierDispatch> =
            Vec::with_capacity(worker_slots.saturating_add(1));
        let mut min_base_slot: Option<(f32, usize)> = None;
        let mut vis = FrameVisibilitySummary::default();

        // When the Base atlas is full, find the lowest-utility resident Base
        // tile first so incoming higher-utility points can replace it cleanly.
        // For 50k+ catalogs, scan the tracked previous victim plus the same
        // O(1)-bounded strided slice so per-frame CPU never grows linearly.
        let base_replace_floor = if base_full {
            let mut worst_w = f32::INFINITY;
            let mut worst_slot = None;
            let mut check_base_victim = |i: usize| {
                if self.resident_base[i] == 0 {
                    return;
                }
                let (w, _, _, _) = self.evaluate_slot(i, view, hovered_slot);
                if w < worst_w {
                    worst_w = w;
                    worst_slot = Some(i as u32);
                }
            };
            if full_scan {
                for i in 0..n {
                    check_base_victim(i);
                }
            } else {
                if let Some(prev) = self.last_base_victim_slot {
                    if (prev as usize) < n {
                        check_base_victim(prev as usize);
                    }
                }
                let mut c = start_cursor;
                for _ in 0..slice {
                    check_base_victim(c);
                    c += stride;
                    if c >= n {
                        c -= n;
                    }
                }
            }
            self.last_base_victim_slot = worst_slot;
            if let Some(slot) = worst_slot {
                let id = self.image_ids[slot as usize];
                min_base_slot = Some((worst_w, id));
                worst_w * (1.0 + p.stay_margin)
            } else {
                0.0
            }
        } else {
            self.last_base_victim_slot = None;
            0.0
        };

        let mut next_reservoir = std::mem::take(&mut self.scratch_reservoir);
        next_reservoir.clear();

        // Closure evaluating one dense slot `i` for both live visibility stats
        // and unified Base/Hero dispatch priority.
        let mut visit_slot = |this: &Self,
                              i: usize,
                              count_vis: bool,
                              vis: &mut FrameVisibilitySummary| {
            let (w, qb, screen_px, align) = this.evaluate_slot(i, view, hovered_slot);

            if count_vis {
                // Ground-truth camera-cone visibility for live HUD/benchmark
                // coverage (replaces the old 100ms COVERAGE_SCAN_INTERVAL).
                this.accumulate_visibility(i, view, vis);
            }

            if w <= 0.0 || this.in_flight_tier[i] != BillboardTier::Unloaded as u8 {
                return;
            }
            let flags = this.flags[i];
            let has_base = this.resident_base[i] != 0;
            let has_hero = this.resident_hero[i] != 0;
            let staged_base = this.staged_base[i] != 0;
            let is_generating = (flags & FLAG_GENERATING) != 0;
            let cached_on_disk = (flags & FLAG_CACHED_ON_DISK) != 0;
            let base_failed = (flags & FLAG_BASE_FAILED) != 0;
            let hero_failed = (flags & FLAG_HERO_FAILED) != 0;
            let revised_hero = (flags & FLAG_REVISED_HERO) != 0;

            // Revised resident Hero: refresh in place with high priority unless
            // another in-flight Hero has already reserved it for eviction.
            if has_hero
                && revised_hero
                && !hero_failed
                && hero_allowed
                && !reserved_hero_ids.contains(&this.image_ids[i])
            {
                let prio = (w / this.hero_costs[i]) * 4.0;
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
                    insert_top_reservoir(&mut next_reservoir, RESERVOIR_CAPACITY, prio, i as u32);
                }
                return;
            }
            if has_hero {
                return;
            }

            // Action 1: `None -> Base` (fast Tier-0 fill for untextured points).
            // Points marked `cached_on_disk` are being hydrated sequentially
            // from NVMe without touching decode workers.
            let can_base = base_usable
                && !is_generating
                && !has_base
                && !staged_base
                && !cached_on_disk
                && !base_failed
                && (!base_full || w > base_replace_floor);
            let g_base = if can_base {
                let net = if base_full {
                    (w - base_replace_floor) * qb
                } else {
                    w * qb
                };
                if net > 0.0 {
                    net / this.base_costs[i]
                } else {
                    -1.0
                }
            } else {
                -1.0
            };

            // Action 2 / 3: `None -> Hero` (single read + piggyback Base) or
            // `Base -> Hero` upgrade, priced against the scale-invariant dual
            // VRAM shadow price AND the exact all-or-nothing multi-victim
            // displacement prefix table so admitted candidates match the
            // dispatcher bit-for-bit.
            let excess = hero_committed_bytes
                .saturating_add(this.hero_bytes[i] as usize)
                .saturating_sub(hero_budget_bytes);
            let displacement_floor = if excess == 0 {
                Some(0.0f32)
            } else {
                let idx = hero_steps.partition_point(|&(cum, _)| cum < excess);
                hero_steps
                    .get(idx)
                    .map(|&(_, max_victim_density)| max_victim_density * (1.0 + p.stay_margin))
            };
            let g_hero = if let (true, false, Some(disp_floor)) =
                (hero_allowed, hero_failed, displacement_floor)
            {
                let effective_has_base = has_base || staged_base || cached_on_disk;
                let marginal_q = if effective_has_base { 1.0 - qb } else { 1.0 };
                let vram_w = this.hero_vram_weights[i].max(1e-4);
                let cand_density = (w * marginal_q) / vram_w;
                let effective_shadow = if excess == 0 {
                    hero_shadow_price
                } else {
                    hero_shadow_price.max(disp_floor)
                };
                if cand_density > disp_floor && cand_density > effective_shadow {
                    let net = (cand_density - effective_shadow) * vram_w;
                    net / this.hero_costs[i]
                } else {
                    -1.0
                }
            } else {
                -1.0
            };

            let _ = (screen_px, align);
            let base_ok = g_base.is_finite() && g_base > 0.0;
            let hero_ok = g_hero.is_finite() && g_hero > 0.0;
            if !base_ok && !hero_ok {
                return;
            }
            let (best_tier, best_prio) = if hero_ok && (!base_ok || g_hero > g_base) {
                vis.schedulable_hero += 1;
                (BillboardTier::Hero, g_hero)
            } else {
                vis.schedulable_base += 1;
                (BillboardTier::Base, g_base)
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
                visit_slot(self, i, true, &mut vis);
            }
        } else {
            // ReSTIR-style probabilistic strided temporal reservoir for 50k+!
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.seen_stamp.fill(0);
                self.stamp = 1;
            }
            let stamp = self.stamp;

            // (a) Always probe hovered point first (0-frame latency).
            if let Some(hslot) = hovered_slot {
                let idx = hslot as usize;
                if idx < n && self.seen_stamp[idx] != stamp {
                    self.seen_stamp[idx] = stamp;
                    visit_slot(self, idx, false, &mut vis);
                }
            }
            // (b) Always probe revised resident Heroes.
            for r_idx in 0..self.revised_slots.len() {
                let idx = self.revised_slots[r_idx] as usize;
                if idx < n && self.seen_stamp[idx] != stamp {
                    self.seen_stamp[idx] = stamp;
                    visit_slot(self, idx, false, &mut vis);
                }
            }
            // (c) Re-evaluate persistent hot reservoir from previous frames.
            for r_idx in 0..self.reservoir.len() {
                let idx = self.reservoir[r_idx] as usize;
                if idx < n && self.seen_stamp[idx] != stamp {
                    self.seen_stamp[idx] = stamp;
                    visit_slot(self, idx, false, &mut vis);
                }
            }
            // (d) Probe a fresh prime-strided slice across the entire catalog,
            //     estimating live visibility from the unbiased random-strided
            //     sample scaled by `n / slice`.
            let mut cursor = start_cursor;
            for _ in 0..slice {
                let idx = cursor;
                cursor += stride;
                if cursor >= n {
                    cursor -= n;
                }
                if self.seen_stamp[idx] != stamp {
                    self.seen_stamp[idx] = stamp;
                    visit_slot(self, idx, true, &mut vis);
                } else {
                    // Still include in unbiased visibility estimate if visited via reservoir.
                    self.accumulate_visibility(idx, view, &mut vis);
                }
            }
            self.scan_cursor = cursor;
            let scale_up = n as f64 / slice.max(1) as f64;
            vis.visible_billboards = (vis.visible_billboards as f64 * scale_up).round() as usize;
            vis.visible_textured = (vis.visible_textured as f64 * scale_up).round() as usize;
            vis.visible_hero = (vis.visible_hero as f64 * scale_up).round() as usize;

            self.reservoir.clear();
            self.reservoir
                .extend(next_reservoir.iter().map(|&Reverse((_, slot))| slot));
        }

        self.scratch_reservoir = next_reservoir;
        self.scratch_hero_residents = hero_residents;
        self.scratch_hero_steps = hero_steps;

        let (schedulable_base_known, schedulable_hero_known) = if full_scan {
            self.zero_base_streak = 0;
            self.zero_hero_streak = 0;
            (Some(vis.schedulable_base), Some(vis.schedulable_hero))
        } else {
            let full_cycle = n.div_ceil(slice.max(1));
            let base_known = if vis.schedulable_base > 0 {
                self.zero_base_streak = 0;
                Some(vis.schedulable_base)
            } else {
                self.zero_base_streak = self.zero_base_streak.saturating_add(1);
                (self.zero_base_streak >= full_cycle).then_some(0)
            };
            let hero_known = if vis.schedulable_hero > 0 {
                self.zero_hero_streak = 0;
                Some(vis.schedulable_hero)
            } else {
                self.zero_hero_streak = self.zero_hero_streak.saturating_add(1);
                (self.zero_hero_streak >= full_cycle).then_some(0)
            };
            (base_known, hero_known)
        };

        FrameClassification {
            dispatches: top_dispatches,
            base_eviction_victim: min_base_slot.map(|(_, id)| id),
            #[cfg(test)]
            hero_shadow_price,
            visibility: vis,
            schedulable_base_known,
            schedulable_hero_known,
        }
    }
}

/// Snapshot of one point's residency state when rebuilding [`TierClassifier`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PointResidencySnapshot {
    pub resident_base: bool,
    pub resident_hero: bool,
    pub in_flight: BillboardTier,
    pub staged_base: bool,
    pub cached_on_disk: bool,
    pub base_failed: bool,
    pub hero_failed: bool,
    pub revised_hero: bool,
}

/// Smooth perceptual quality of a 128px Tier-0 Base tile at `screen_px`.
#[inline]
pub fn base_perceptual_quality(screen_px: f32, tau_base_px: f32, q_power: f32) -> f32 {
    let u = screen_px.max(0.0) / tau_base_px.max(1.0);
    if (q_power - 2.0).abs() < 1e-4 {
        return 1.0 / (1.0 + u * u).sqrt();
    }
    let ratio = u.powf(q_power);
    (1.0 + ratio).powf(-1.0 / q_power)
}

#[inline]
fn pow_neg_fast(base: f32, exp: f32) -> f32 {
    if (exp - 2.0).abs() < 1e-4 {
        1.0 / (base * base)
    } else if (exp - 2.5).abs() < 1e-4 {
        1.0 / (base * base * base.sqrt())
    } else {
        base.powf(-exp)
    }
}

#[inline]
fn pow_pos_fast(base: f32, exp: f32) -> f32 {
    if (exp - 0.5).abs() < 1e-4 {
        base.sqrt()
    } else if (exp - 1.0).abs() < 1e-4 {
        base
    } else {
        base.powf(exp)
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
        }
    }

    #[test]
    fn base_quality_is_smooth_and_monotonically_decreasing_with_screen_size() {
        let p = TierClassifierParams::default();
        let q_small = base_perceptual_quality(24.0, p.tau_base_px, p.q_power);
        let q_mid = base_perceptual_quality(120.0, p.tau_base_px, p.q_power);
        let q_large = base_perceptual_quality(480.0, p.tau_base_px, p.q_power);
        assert!(q_small > 0.95);
        assert!(q_small > q_mid && q_mid > q_large);
        assert!(q_large > 0.0 && q_large < 0.35);
    }

    #[test]
    fn close_untextured_image_goes_direct_hero_while_midfield_goes_base_first() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let points = vec![
            // Very close (~700 px tall): Base quality is low (~0.17), so direct
            // Hero wins on quality-per-ms and avoids a double disk read!
            test_point(1, Vec3::new(0.0, 0.0, -8.0), 2048),
            // Mid-field (~56 px tall): Base quality is ~0.95 and ~2.5x cheaper,
            // so Base wins to eliminate rainbow cubes rapidly!
            test_point(2, Vec3::new(0.0, 0.0, -100.0), 2048),
        ];
        let mut clf = TierClassifier::default();
        clf.rebuild_for_points(
            &points,
            false,
            |_| 4 * 1024 * 1024,
            |_| PointResidencySnapshot::default(),
        );
        let out = clf.classify_frame(
            &view,
            6 * 1024 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            1024,
            0,
            12,
        );
        assert_eq!(out.dispatches.len(), 2);
        assert_eq!(out.dispatches[0].image_id, 1);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Hero);
        assert_eq!(out.dispatches[1].image_id, 2);
        assert_eq!(out.dispatches[1].tier, BillboardTier::Base);
    }

    #[test]
    fn free_vram_proactively_upgrades_midfield_base_tiles_to_hero_with_no_144px_wall() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        // 80 px on screen (well below old 144 px binary cliff) with Base already resident.
        let points = vec![test_point(10, Vec3::new(0.0, 0.0, -70.0), 2048)];
        let mut clf = TierClassifier::default();
        clf.rebuild_for_points(
            &points,
            false,
            |_| 4 * 1024 * 1024,
            |_| PointResidencySnapshot {
                resident_base: true,
                ..Default::default()
            },
        );
        let out = clf.classify_frame(
            &view,
            6 * 1024 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            1024,
            1,
            4,
        );
        assert_eq!(out.dispatches.len(), 1);
        assert_eq!(out.dispatches[0].image_id, 10);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Hero);
    }

    #[test]
    fn full_vram_shadow_price_blocks_low_value_churn_and_allows_high_value_displacement() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let points = vec![
            // Resident Hero right in front (high density)
            test_point(1, Vec3::new(0.0, 0.0, -10.0), 2048),
            // Far candidate behind camera (must be blocked when VRAM is full)
            test_point(2, Vec3::new(0.0, 0.0, 80.0), 2048),
            // Closer candidate right next to camera (must beat stay margin!)
            test_point(3, Vec3::new(0.0, 0.0, -4.0), 2048),
        ];
        let budget = 4 * 1024 * 1024;
        let mut clf = TierClassifier::default();
        clf.rebuild_for_points(
            &points,
            false,
            |_| budget,
            |id| PointResidencySnapshot {
                resident_base: true,
                resident_hero: id == 1,
                ..Default::default()
            },
        );
        // Only point 2 (far behind) vs full VRAM occupied by point 1:
        clf.set_in_flight(3, BillboardTier::Hero);
        let blocked = clf.classify_frame(&view, budget, budget, &HashSet::new(), true, 1024, 3, 4);
        assert!(blocked.hero_shadow_price > 0.0);
        assert!(
            blocked.dispatches.is_empty(),
            "far behind-camera candidate must not churn a near resident Hero when VRAM is full"
        );
        // Unblock point 3 (very close in front): must displace point 1!
        clf.set_in_flight(3, BillboardTier::Unloaded);
        let allowed = clf.classify_frame(&view, budget, budget, &HashSet::new(), true, 1024, 3, 4);
        assert_eq!(allowed.dispatches.len(), 1);
        assert_eq!(allowed.dispatches[0].image_id, 3);
        assert_eq!(allowed.dispatches[0].tier, BillboardTier::Hero);
    }

    #[test]
    fn disk_cached_points_skip_base_workers_and_jump_straight_to_hero() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let points = vec![test_point(7, Vec3::new(0.0, 0.0, -60.0), 2048)];
        let mut clf = TierClassifier::default();
        clf.rebuild_for_points(
            &points,
            false,
            |_| 4 * 1024 * 1024,
            |_| PointResidencySnapshot {
                cached_on_disk: true,
                ..Default::default()
            },
        );
        let out = clf.classify_frame(
            &view,
            6 * 1024 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            1024,
            0,
            4,
        );
        assert_eq!(out.dispatches.len(), 1);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Hero);
    }

    #[test]
    fn base_failed_and_generating_points_fall_through_to_hero() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let mut gen_pt = test_point(2, Vec3::new(0.0, 0.0, -90.0), 2048);
        gen_pt.status = PointStatus::Generating;
        let points = vec![test_point(1, Vec3::new(0.0, 0.0, -90.0), 2048), gen_pt];
        let mut clf = TierClassifier::default();
        clf.rebuild_for_points(
            &points,
            false,
            |_| 4 * 1024 * 1024,
            |id| PointResidencySnapshot {
                base_failed: id == 1,
                ..Default::default()
            },
        );
        let out = clf.classify_frame(
            &view,
            6 * 1024 * 1024 * 1024,
            0,
            &HashSet::new(),
            true,
            1024,
            0,
            4,
        );
        assert_eq!(out.dispatches.len(), 2);
        assert!(out.dispatches.iter().all(|d| d.tier == BillboardTier::Hero));
    }

    #[test]
    fn full_base_atlas_replaces_distant_tile_when_closer_point_appears() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, 200.0), 2048), // far behind, tiled
            test_point(2, Vec3::new(0.0, 0.0, -50.0), 2048), // ahead, untiled
        ];
        let mut clf = TierClassifier::default();
        clf.rebuild_for_points(
            &points,
            false,
            |_| 4 * 1024 * 1024,
            |id| PointResidencySnapshot {
                resident_base: id == 1,
                ..Default::default()
            },
        );
        // Zero Hero budget so we isolate full-atlas Base replacement.
        let out = clf.classify_frame(&view, 0, 0, &HashSet::new(), true, 1, 1, 4);
        assert_eq!(out.base_eviction_victim, Some(1));
        assert_eq!(out.dispatches.len(), 1);
        assert_eq!(out.dispatches[0].image_id, 2);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Base);
    }

    #[test]
    fn fifty_thousand_point_strided_reservoir_finds_top_candidates_quickly() {
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let n = 50_000usize;
        let points: Vec<BillboardPoint> = (0..n)
            .map(|id| {
                // Place 12 very close straight-ahead points at scattered indices
                // across 0..50_000, surrounded by 49,988 farther background points.
                if id % 4000 == 137 && id < 48_000 {
                    test_point(id, Vec3::new(0.0, 0.0, -6.0 - (id as f32 * 0.00001)), 2048)
                } else {
                    test_point(
                        id,
                        Vec3::new(
                            ((id % 17) as f32 - 8.0) * 3.0,
                            0.0,
                            -40.0 - ((id % 200) as f32) * 2.0,
                        ),
                        2048,
                    )
                }
            })
            .collect();
        let mut clf = TierClassifier::default();
        clf.rebuild_for_points(
            &points,
            false,
            |_| 4 * 1024 * 1024,
            |_| PointResidencySnapshot::default(),
        );
        // After 7 frames (1 full strided sweep of 50k @ 8192/frame), every close
        // point across the entire 50k catalog must be in the top-12 dispatches!
        let mut last = FrameClassification::default();
        for _ in 0..7 {
            last = clf.classify_frame(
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
                "reservoir must recover scattered top-12 across 50k points, got id {}",
                d.image_id
            );
        }
    }

    #[test]
    fn multi_victim_hero_admission_matches_all_or_nothing_eviction() {
        // Budget = 10 MiB. Resident A = 2 MiB (far, low density).
        // Resident C = 8 MiB (very close, high density).
        // Candidate X = 6 MiB (mid-distance: beats A*1.55, loses to C*1.55).
        // Candidate Y = 2 MiB (mid-distance: fits by displacing only A!).
        // Classifier must reject X (cannot free 6 MiB without evicting C) and
        // dispatch Y instead (never looping on dead dispatches).
        let bounds = ViewBounds::default();
        let view = test_view(&bounds, None);
        let mb = 1024 * 1024usize;
        let points = vec![
            test_point(1, Vec3::new(0.0, 0.0, -80.0), 1024), // Resident A (2 MiB, far)
            test_point(2, Vec3::new(0.0, 0.0, -4.0), 2048),  // Resident C (8 MiB, very close)
            test_point(3, Vec3::new(0.0, 0.0, -14.0), 2048), // Candidate X (6 MiB, mid)
            test_point(4, Vec3::new(0.0, 0.0, -16.0), 1024), // Candidate Y (2 MiB, mid)
        ];
        let mut clf = TierClassifier::default();
        clf.rebuild_for_points(
            &points,
            false,
            |p| match p.image_id {
                1 | 4 => 2 * mb,
                2 => 8 * mb,
                3 => 6 * mb,
                _ => 2 * mb,
            },
            |id| PointResidencySnapshot {
                resident_hero: id == 1 || id == 2,
                resident_base: true,
                ..Default::default()
            },
        );
        let out = clf.classify_frame(&view, 10 * mb, 10 * mb, &HashSet::new(), true, 16, 4, 4);
        assert!(
            out.dispatches.iter().all(|d| d.image_id != 3),
            "impossible multi-victim candidate X must not be dispatched: {:?}",
            out.dispatches
        );
        assert_eq!(out.dispatches.len(), 1);
        assert_eq!(out.dispatches[0].image_id, 4);
        assert_eq!(out.dispatches[0].tier, BillboardTier::Hero);

        // Also verify an oversized candidate on an empty Hero cache is rejected
        // rather than emitted as a dead dispatch every frame.
        let giant = vec![test_point(10, Vec3::new(0.0, 0.0, -5.0), 4096)];
        let mut clf_empty = TierClassifier::default();
        clf_empty.rebuild_for_points(
            &giant,
            false,
            |_| 16 * mb,
            |_| PointResidencySnapshot::default(),
        );
        let out_empty =
            clf_empty.classify_frame(&view, 10 * mb, 0, &HashSet::new(), false, 0, 0, 4);
        assert!(
            out_empty.dispatches.is_empty(),
            "oversized Hero larger than empty budget must not be dispatched"
        );
    }
}
