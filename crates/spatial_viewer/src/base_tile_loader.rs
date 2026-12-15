//! Data-oriented Tier-0 base tile scheduler, sequential disk-cache hydrator,
//! and background tile decode lane.
//!
//! Works cooperatively behind the Hero full-res BC7 loader:
//! - On catalog load with disk caching enabled (default), one sequential background
//!   hydration pass streams all matching BC1+zstd tiles straight out of
//!   `base_tiles_v1.pack` sorted by file offset — zero image opens or encodes.
//! - After hydration completes, remaining uncached points use idle decode
//!   worker capacity from [`DecodeBudget`] (always yielding priority to Hero
//!   near-field loads) to populate Tier-0 in utility order (SoA linear scan
//!   over contiguous `Vec<Vec3>` positions with zero heap allocation).
//! - Hero decodes piggyback their 128x128 BC1 tile straight into both
//!   [`BaseBillboardAtlas`] and [`TileDiskCache`] so near images are never
//!   decoded twice and stay visible on Hero eviction.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use bevy::{ecs::system::SystemParam, prelude::*, window::Monitor};
use spatial_api::PointStatus;
use spatial_viewer_ui::{
    BillboardControls, NavigationSettings, PauseMenuState, PauseScreen, StartMenuState,
};

use crate::{
    background_work::{spawn_background, CancelToken, CompletedWork},
    base_atlas::{
        point_visual_hash, BaseAtlasChunkEntity, BaseAtlasRenderBridge, BaseBillboardAtlas,
        BASE_ATLAS_MAX_UPLOADS_PER_FRAME,
    },
    decode_budget::DecodeBudget,
    image_loading::{BillboardPoint, ImageLoadingState},
    load_sampling::load_utility_at,
    manual_spacing::ImagePointIndex,
    media_decode::{
        decode_video_still, encode_base_tile_from_decoded, encode_base_tile_from_rgba,
        open_image_file, EncodedBaseTile, BASE_TILE_SIDE,
    },
    performance::FrameStageProbe,
    point_cloud::{PointCloud, ViewBounds},
    tile_cache::{
        default_tile_cache_path, tile_cache_key_with_rev, CacheLookupItem, TileCacheConfig,
        TileCacheStats, TileDiskCache, TileStamp,
    },
    video_controls::OptionalVideoStillTimes,
    ExplorerScene, FlyCamera,
};

const BASE_RECEIVE_FRAME_BUDGET: Duration = Duration::from_millis(4);
const BASE_CACHE_FLUSH_INTERVAL_SECS: f32 = 2.0;
/// Backpressure ceiling on the completed queue during sequential disk
/// hydration so pausing the viewer cannot buffer tens of thousands of tiles in
/// RAM.
const HYDRATION_QUEUE_HIGH_WATER: usize = 1024;
/// Number of top-utility pending base tile IDs cached per SoA scan so
/// `schedule_base_tile_loads` stays O(1) on steady-state frames instead of
/// rescanning the full catalog every frame.
const BASE_CANDIDATE_BATCH_SIZE: usize = 64;
/// Minimum interval between small non-hydration GPU upload batches so cold
/// trickle decodes coalesce into ~35-40 submits/s rather than submitting a
/// separate Vulkan command buffer on every 240Hz frame.
const BASE_TRICKLE_COALESCE_INTERVAL: Duration = Duration::from_millis(25);
const BASE_TRICKLE_IMMEDIATE_THRESHOLD: usize = 16;

struct ActiveFlagGuard(Arc<AtomicBool>);

impl Drop for ActiveFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct WorkerCountGuard(Arc<AtomicUsize>);

impl Drop for WorkerCountGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

#[derive(Clone)]
struct BasePendingMeta {
    image_id: usize,
    scale: f32,
    visual_hash: u64,
    face_path: Option<Arc<str>>,
    media_rev: u64,
    video_still_seconds: Option<f32>,
    source_size: Option<UVec2>,
    tile_face: Option<crate::kind_tile::TileFace>,
}

struct BaseTileWorkResult {
    generation: u64,
    image_id: usize,
    visual_hash: u64,
    from_disk_cache: bool,
    tile: Option<EncodedBaseTile>,
    cancel: CancelToken,
}

struct StagedBaseTile {
    image_id: usize,
    visual_hash: u64,
    fallback_pending: Option<(Vec3, BasePendingMeta)>,
    tile: EncodedBaseTile,
}

/// Main-world DOP resource driving Tier-0 base tile hydration and background
/// fills into [`BaseBillboardAtlas`].
#[derive(Resource)]
pub struct BaseTileLoader {
    cache: TileDiskCache,
    last_synced_config: Option<TileCacheConfig>,
    /// Flat SoA position column parallel to `pending_meta` for L2-cache-friendly
    /// utility scans with zero pointer chasing.
    pending_positions: Vec<Vec3>,
    pending_meta: Vec<BasePendingMeta>,
    pending_slots: HashMap<usize, usize>,
    /// Pre-scored batch of highest-utility pending IDs refreshed only when
    /// emptied or after noticeable camera / bounds motion.
    candidate_queue: VecDeque<usize>,
    candidate_cam_pos: Vec3,
    candidate_cam_forward: Vec3,
    candidate_bounds_radius: f32,
    candidate_hero_coverage_rev: u64,
    candidate_hero_in_flight: usize,
    candidate_dirty: bool,
    /// True after a candidate scan found zero schedulable pending items for the
    /// current view / Hero snapshot, avoiding repeated full scans until the
    /// view, bounds, Hero set, or pending set changes.
    candidate_exhausted: bool,
    in_flight: HashMap<usize, (CancelToken, Vec3, BasePendingMeta)>,
    completed: CompletedWork<BaseTileWorkResult>,
    /// Validated tiles ready for GPU upload, briefly coalesced during cold
    /// decode trickles while freeing worker `in_flight` slots immediately.
    staged_tiles: VecDeque<StagedBaseTile>,
    staged_ids: HashSet<usize>,
    /// True once `reset_for_points` / `requeue_missing` seeded every eligible
    /// untiled point for the current atlas. Individual failed decodes are
    /// tracked in `failed_ids` so Hero can probe them in O(|failed_ids|)
    /// without turning off coarse/fine spatial pruning for the rest of the
    /// catalog.
    seeded_for_atlas: bool,
    failed_ids: HashSet<usize>,
    failed_revision: u64,
    hydration_cancel: Option<CancelToken>,
    hydration_active: Arc<AtomicBool>,
    workers_active: Arc<AtomicUsize>,
    max_in_flight: usize,
    smoothed_frame_ms: f32,
    smoothed_cpu_ms: f32,
    target_refresh_ms: Option<f32>,
    last_upload_flush: Option<Instant>,
    generation: u64,
    last_upload_count: usize,
    last_upload_bytes: usize,
}

impl BaseTileLoader {
    pub fn open_with_config(config: TileCacheConfig, max_in_flight: usize) -> Self {
        let path = default_tile_cache_path();
        let mut loader = Self::with_cache(TileDiskCache::open(path, config), max_in_flight);
        loader.last_synced_config = Some(config);
        loader
    }

    pub fn in_memory(max_in_flight: usize) -> Self {
        let mut loader = Self::with_cache(TileDiskCache::in_memory_disabled(), max_in_flight);
        loader.last_synced_config = Some(TileCacheConfig::new(false, 0));
        loader
    }

    fn with_cache(cache: TileDiskCache, max_in_flight: usize) -> Self {
        Self {
            cache,
            last_synced_config: None,
            pending_positions: Vec::new(),
            pending_meta: Vec::new(),
            pending_slots: HashMap::new(),
            candidate_queue: VecDeque::with_capacity(BASE_CANDIDATE_BATCH_SIZE),
            candidate_cam_pos: Vec3::ZERO,
            candidate_cam_forward: Vec3::NEG_Z,
            candidate_bounds_radius: f32::INFINITY,
            candidate_hero_coverage_rev: u64::MAX,
            candidate_hero_in_flight: usize::MAX,
            candidate_dirty: true,
            candidate_exhausted: false,
            in_flight: HashMap::new(),
            completed: CompletedWork::default(),
            staged_tiles: VecDeque::new(),
            staged_ids: HashSet::new(),
            seeded_for_atlas: false,
            failed_ids: HashSet::new(),
            failed_revision: 0,
            hydration_cancel: None,
            hydration_active: Arc::new(AtomicBool::new(false)),
            workers_active: Arc::new(AtomicUsize::new(0)),
            max_in_flight: max_in_flight.max(1),
            smoothed_frame_ms: 8.0,
            smoothed_cpu_ms: 2.0,
            target_refresh_ms: None,
            last_upload_flush: None,
            generation: 0,
            last_upload_count: 0,
            last_upload_bytes: 0,
        }
    }

    pub fn cache(&self) -> TileDiskCache {
        self.cache.clone()
    }

    pub fn cache_stats(&self) -> TileCacheStats {
        self.cache.stats()
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    #[cfg(test)]
    pub fn pending_count(&self) -> usize {
        self.pending_meta.len()
    }

    pub fn last_upload_count(&self) -> usize {
        self.last_upload_count
    }

    pub fn last_upload_bytes(&self) -> usize {
        self.last_upload_bytes
    }

    pub fn workers_idle(&self) -> bool {
        self.in_flight.is_empty()
            && self.workers_active.load(Ordering::Acquire) == 0
            && !self.hydration_active.load(Ordering::Acquire)
            && self.completed.is_empty()
            && self.staged_tiles.is_empty()
    }

    /// True while `image_id` is actively tracked by the Tier-0 pipeline
    /// (queued pending, decoding in flight, or staged awaiting upload).
    pub(crate) fn is_tracked(&self, image_id: usize) -> bool {
        self.pending_slots.contains_key(&image_id)
            || self.in_flight.contains_key(&image_id)
            || self.staged_ids.contains(&image_id)
    }

    pub(crate) fn seeded_for_atlas(&self) -> bool {
        self.seeded_for_atlas
    }

    pub(crate) fn failed_ids(&self) -> &HashSet<usize> {
        &self.failed_ids
    }

    pub(crate) fn failed_revision(&self) -> u64 {
        self.failed_revision
    }

    #[cfg(test)]
    pub(crate) fn push_completed_failure_for_test(&self, image_id: usize, visual_hash: u64) {
        self.completed.push(BaseTileWorkResult {
            generation: self.generation,
            image_id,
            visual_hash,
            from_disk_cache: false,
            tile: None,
            cancel: CancelToken::new(),
        });
    }

    /// Outstanding Tier-0 work for session viewport backlog reporting: counts
    /// active workers, queued/staged uploads, active disk hydration, and only
    /// pending items that can actually be scheduled into free atlas slots.
    pub(crate) fn decode_backlog(
        &self,
        atlas: &BaseBillboardAtlas,
        uploads_paused: bool,
        total_budget_bytes: usize,
    ) -> u32 {
        let active = self
            .in_flight
            .len()
            .saturating_add(self.completed.len())
            .saturating_add(self.staged_tiles.len())
            .saturating_add(usize::from(self.hydration_active.load(Ordering::Acquire)));
        let free_slots = atlas
            .tile_capacity()
            .saturating_sub(atlas.resident_tile_count());
        let pending = if !uploads_paused
            && total_budget_bytes > 0
            && atlas.is_active()
            && free_slots > 0
            && !self.candidate_exhausted
        {
            self.pending_meta.len().min(free_slots)
        } else {
            0
        };
        u32::try_from(active.saturating_add(pending)).unwrap_or(u32::MAX)
    }

    fn push_staged(&mut self, item: StagedBaseTile) {
        if self.staged_ids.insert(item.image_id) {
            self.staged_tiles.push_back(item);
        }
    }

    fn pop_staged(&mut self) -> Option<StagedBaseTile> {
        let item = self.staged_tiles.pop_front()?;
        self.staged_ids.remove(&item.image_id);
        Some(item)
    }

    fn clear_staged(&mut self) {
        self.staged_tiles.clear();
        self.staged_ids.clear();
    }

    fn remove_staged(&mut self, image_id: usize) {
        if self.staged_ids.remove(&image_id) {
            self.staged_tiles.retain(|item| item.image_id != image_id);
        }
    }

    fn drain_staged_to_pending(&mut self) {
        let staged: Vec<StagedBaseTile> = self.staged_tiles.drain(..).collect();
        self.staged_ids.clear();
        for item in staged {
            if let Some((pos, meta)) = item.fallback_pending {
                self.push_pending_meta(pos, meta);
            }
        }
    }

    pub fn sync_config(&mut self, controls: &BillboardControls) {
        let config =
            TileCacheConfig::new(controls.tile_cache_enabled, controls.tile_cache_budget_mib);
        if self.last_synced_config == Some(config) {
            return;
        }
        self.last_synced_config = Some(config);
        // Cap shrink/eviction is debounced and executed off the main thread in
        // `should_flush` -> `flush_async`, so slider drags stay O(1).
        let _ = self.cache.set_config(config);
    }

    /// Frame-friendly adaptive concurrency ceiling for background Tier-0 cold
    /// decoding. Uses VSync-independent main-thread CPU update time plus
    /// display-refresh-relative frame overrun checks so steady 30/60 Hz vsync
    /// runs at full background speed while genuinely busy machines throttle
    /// down cleanly.
    pub(crate) fn effective_max_in_flight(&self) -> usize {
        let normal = (self.max_in_flight / 3)
            .clamp(2, 4)
            .min(self.max_in_flight.max(1));
        let cpu_heavy = self.smoothed_cpu_ms > 14.0;
        let cpu_moderate = self.smoothed_cpu_ms > 8.0;
        let (frame_heavy, frame_moderate) = match self.target_refresh_ms {
            Some(refresh_ms) => {
                // Floor the refresh budget at 60 Hz (~16 ms) so running on a
                // high-refresh display (e.g. 240 Hz) at 80–120 FPS under light
                // load does not choke cold Tier-0 fills down to 1 worker.
                let budget_ms = refresh_ms.max(16.0);
                (
                    self.smoothed_frame_ms > budget_ms * 1.85,
                    self.smoothed_frame_ms > budget_ms * 1.35,
                )
            }
            None => (false, false),
        };
        if cpu_heavy || frame_heavy {
            1
        } else if cpu_moderate || frame_moderate {
            2.min(normal)
        } else {
            normal
        }
    }

    fn record_frame_timing(
        &mut self,
        dt_secs: f32,
        cpu_work_ms: Option<f32>,
        refresh_rate_millihertz: Option<u32>,
    ) {
        if dt_secs.is_finite() && dt_secs > 0.0 {
            let dt_ms = (dt_secs * 1_000.0).clamp(1.0, 100.0);
            self.smoothed_frame_ms = self.smoothed_frame_ms * 0.85 + dt_ms * 0.15;
        }
        if let Some(cpu_ms) = cpu_work_ms.filter(|ms| ms.is_finite() && *ms >= 0.0) {
            let clamped = cpu_ms.clamp(0.0, 100.0);
            self.smoothed_cpu_ms = self.smoothed_cpu_ms * 0.85 + clamped * 0.15;
        }
        if let Some(mhz) = refresh_rate_millihertz.filter(|&v| v > 0) {
            self.target_refresh_ms = Some(1_000_000.0 / mhz as f32);
        }
    }

    pub fn cancel_all(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if let Some(cancel) = self.hydration_cancel.take() {
            cancel.cancel();
        }
        for (cancel, _, _) in self.in_flight.values() {
            cancel.cancel();
        }
        self.in_flight.clear();
        // Swap to a fresh queue so cancelled workers finishing later (e.g.,
        // after switching to splats where `receive_base_tiles` does not run)
        // cannot pollute the active queue and keep `workers_idle()` false.
        self.completed = CompletedWork::default();
        self.clear_staged();
        self.pending_positions.clear();
        self.pending_meta.clear();
        self.pending_slots.clear();
        self.candidate_queue.clear();
        self.candidate_dirty = true;
        self.candidate_exhausted = false;
        self.seeded_for_atlas = false;
        self.failed_ids.clear();
    }

    /// Cancels active hydration and in-flight workers (e.g. when entering GPU
    /// yield) while preserving pending items and returning cancelled in-flight
    /// items back to the pending set so resume refills without losing work.
    pub fn cancel_workers_keep_pending(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if let Some(cancel) = self.hydration_cancel.take() {
            cancel.cancel();
        }
        let cancelled: Vec<(Vec3, BasePendingMeta)> = self
            .in_flight
            .drain()
            .map(|(_, (cancel, pos, meta))| {
                cancel.cancel();
                (pos, meta)
            })
            .collect();
        for (pos, meta) in cancelled {
            self.push_pending_meta(pos, meta);
        }
        self.completed = CompletedWork::default();
        self.drain_staged_to_pending();
        self.candidate_queue.clear();
        self.candidate_dirty = true;
        self.candidate_exhausted = false;
    }

    /// Resets pending Tier-0 work for a catalog snapshot and kicks off a single
    /// sequential disk-cache hydration pass for all uncached points when
    /// uploads are not paused and the atlas has active capacity.
    pub(crate) fn reset_for_points(
        &mut self,
        points: &[BillboardPoint],
        video_still_times: Option<&OptionalVideoStillTimes>,
        atlas: &BaseBillboardAtlas,
        max_in_flight: usize,
        begin_new_session: bool,
        uploads_paused: bool,
    ) {
        self.cancel_all();
        self.max_in_flight = max_in_flight.max(1);
        if begin_new_session {
            self.cache.begin_session();
        }
        if !atlas.is_active() {
            return;
        }
        self.seeded_for_atlas = true;
        self.failed_ids.clear();

        let mut lookup_items = Vec::new();
        for point in points {
            if !eligible_for_base_tile(point) || atlas.has_tile(point.image_id) {
                continue;
            }
            let still_secs = video_still_seconds(point, video_still_times);
            let visual_hash = point_visual_hash(point);
            if !uploads_paused && atlas.tile_capacity() > 0 {
                if let Some(face_path) = point.display_face_path.as_ref() {
                    if point.tile.is_none() {
                        lookup_items.push(CacheLookupItem {
                            image_id: point.image_id,
                            visual_hash,
                            key: tile_cache_key_with_rev(face_path, point.media_rev, still_secs),
                            path: Arc::clone(face_path),
                            media_rev: point.media_rev,
                        });
                    }
                }
            }
            self.push_pending(point, still_secs, visual_hash);
        }

        if !uploads_paused
            && atlas.tile_capacity() > 0
            && !lookup_items.is_empty()
            && atlas.use_bc1()
            && self.cache.is_disk_active()
        {
            self.spawn_hydration(lookup_items);
        }
    }

    /// Ensures every eligible point currently missing a Tier-0 tile is queued
    /// (called on yield exit, VRAM budget growth, or budget shrink evictions)
    /// and kicks off sequential disk hydration when disk cache is active.
    pub(crate) fn requeue_missing(
        &mut self,
        points: &[BillboardPoint],
        video_still_times: Option<&OptionalVideoStillTimes>,
        atlas: &BaseBillboardAtlas,
    ) {
        if !atlas.is_active() || atlas.tile_capacity() == 0 {
            return;
        }
        let mut lookup_items = Vec::new();
        for point in points {
            if !eligible_for_base_tile(point) || atlas.has_tile(point.image_id) {
                continue;
            }
            let still_secs = video_still_seconds(point, video_still_times);
            let visual_hash = point_visual_hash(point);
            if !self.in_flight.contains_key(&point.image_id)
                && !self.staged_ids.contains(&point.image_id)
            {
                self.push_pending(point, still_secs, visual_hash);
                if let Some(face_path) = point.display_face_path.as_ref() {
                    if point.tile.is_none() {
                        lookup_items.push(CacheLookupItem {
                            image_id: point.image_id,
                            visual_hash,
                            key: tile_cache_key_with_rev(face_path, point.media_rev, still_secs),
                            path: Arc::clone(face_path),
                            media_rev: point.media_rev,
                        });
                    }
                }
            }
        }
        self.seeded_for_atlas = true;
        self.failed_ids.clear();
        self.candidate_exhausted = false;
        if !lookup_items.is_empty()
            && atlas.use_bc1()
            && self.cache.is_disk_active()
            && !self.hydration_active.load(Ordering::Acquire)
        {
            self.spawn_hydration(lookup_items);
        }
    }

    /// Re-queues a single evicted or missing point without cancelling active
    /// work.
    pub(crate) fn enqueue_point(
        &mut self,
        point: &BillboardPoint,
        video_still_times: Option<&OptionalVideoStillTimes>,
    ) {
        if !eligible_for_base_tile(point)
            || self.pending_slots.contains_key(&point.image_id)
            || self.in_flight.contains_key(&point.image_id)
            || self.staged_ids.contains(&point.image_id)
        {
            return;
        }
        self.failed_ids.remove(&point.image_id);
        let still_secs = video_still_seconds(point, video_still_times);
        let visual_hash = point_visual_hash(point);
        self.push_pending(point, still_secs, visual_hash);
    }

    /// Re-queues one revised point after its display face or media revision
    /// changed.
    pub(crate) fn enqueue_revised(
        &mut self,
        point: &BillboardPoint,
        video_still_times: Option<&OptionalVideoStillTimes>,
    ) {
        self.remove_pending(point.image_id);
        self.failed_ids.remove(&point.image_id);
        if let Some((cancel, _, _)) = self.in_flight.remove(&point.image_id) {
            cancel.cancel();
        }
        self.remove_staged(point.image_id);
        if eligible_for_base_tile(point) {
            let still_secs = video_still_seconds(point, video_still_times);
            let visual_hash = point_visual_hash(point);
            self.push_pending(point, still_secs, visual_hash);
        }
    }

    /// Updates a manually dragged point's position inside the SoA pending column
    /// (or in-flight / staged metadata so cancellation preserves the new
    /// location).
    pub fn update_pending_position(&mut self, image_id: usize, position: Vec3) {
        if let Some(&slot) = self.pending_slots.get(&image_id) {
            self.pending_positions[slot] = position;
            self.candidate_dirty = true;
            self.candidate_exhausted = false;
        } else if let Some((_, pos, _)) = self.in_flight.get_mut(&image_id) {
            *pos = position;
        } else if self.staged_ids.contains(&image_id) {
            // Most moving pictures already have a tile. Avoid walking the
            // staged queue for every floating picture on every frame.
            if let Some((pos, _)) = self
                .staged_tiles
                .iter_mut()
                .find(|item| item.image_id == image_id)
                .and_then(|staged| staged.fallback_pending.as_mut())
            {
                *pos = position;
            }
        }
    }

    /// Marks `image_id` as already tiled (e.g., piggybacked from a Hero decode),
    /// removing it from pending and cancelling any redundant in-flight base
    /// decode.
    pub fn mark_tiled(&mut self, image_id: usize) {
        self.remove_pending(image_id);
        self.failed_ids.remove(&image_id);
        if let Some((cancel, _, _)) = self.in_flight.remove(&image_id) {
            cancel.cancel();
        }
        self.remove_staged(image_id);
    }

    /// Demand signal for the shared [`DecodeBudget`]. Returns 0 while sequential
    /// disk hydration is streaming so decode workers stay dedicated to Hero, and
    /// caps background cold-decode demand to [`Self::effective_max_in_flight`].
    pub fn pending_demand(&self) -> usize {
        if self.hydration_active.load(Ordering::Acquire) {
            return 0;
        }
        self.pending_meta.len().min(self.effective_max_in_flight())
    }

    fn push_pending(&mut self, point: &BillboardPoint, still_secs: Option<f32>, visual_hash: u64) {
        self.push_pending_meta(
            point.position,
            BasePendingMeta {
                image_id: point.image_id,
                scale: point.scale,
                visual_hash,
                face_path: point.display_face_path.clone(),
                media_rev: point.media_rev,
                video_still_seconds: still_secs,
                source_size: point.source_size,
                tile_face: point.tile.clone(),
            },
        );
    }

    fn push_pending_meta(&mut self, pos: Vec3, meta: BasePendingMeta) {
        if self.pending_slots.contains_key(&meta.image_id) {
            return;
        }
        let slot = self.pending_meta.len();
        self.pending_slots.insert(meta.image_id, slot);
        self.pending_positions.push(pos);
        self.pending_meta.push(meta);
        self.candidate_dirty = true;
        self.candidate_exhausted = false;
    }

    fn remove_pending(&mut self, image_id: usize) -> Option<(Vec3, BasePendingMeta)> {
        let slot = self.pending_slots.remove(&image_id)?;
        let pos = self.pending_positions.swap_remove(slot);
        let removed = self.pending_meta.swap_remove(slot);
        if let Some(moved) = self.pending_meta.get(slot) {
            self.pending_slots.insert(moved.image_id, slot);
        }
        Some((pos, removed))
    }

    fn spawn_hydration(&mut self, items: Vec<CacheLookupItem>) {
        if let Some(prev) = self.hydration_cancel.take() {
            prev.cancel();
        }
        let cancel = CancelToken::new();
        self.hydration_cancel = Some(cancel.clone());
        // Fresh atomic per hydration pass so a cancelled earlier pass clearing
        // its own flag on exit cannot mask an active replacement pass.
        let active_flag = Arc::new(AtomicBool::new(true));
        self.hydration_active = Arc::clone(&active_flag);
        let cache = self.cache.clone();
        let completed = self.completed.clone();
        let generation = self.generation;
        spawn_background(move || {
            let _guard = ActiveFlagGuard(active_flag);
            cache.hydrate_batch(
                &items,
                || cancel.is_cancelled(),
                |hit| {
                    while completed.len() >= HYDRATION_QUEUE_HIGH_WATER && !cancel.is_cancelled() {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    if cancel.is_cancelled() {
                        return;
                    }
                    completed.push(BaseTileWorkResult {
                        generation,
                        image_id: hit.image_id,
                        visual_hash: hit.visual_hash,
                        from_disk_cache: true,
                        tile: Some(hit.tile),
                        cancel: cancel.clone(),
                    });
                },
            );
        });
    }

    fn refill_candidate_queue(
        &mut self,
        cam_pos: Vec3,
        cam_forward: Vec3,
        ref_dist: f32,
        view_bounds: &ViewBounds,
        hero_state: &ImageLoadingState,
    ) {
        self.candidate_queue.clear();
        self.candidate_cam_pos = cam_pos;
        self.candidate_cam_forward = cam_forward;
        self.candidate_bounds_radius = view_bounds.radius;
        self.candidate_hero_coverage_rev = hero_state.coverage_revision();
        self.candidate_hero_in_flight = hero_state.in_flight_count();
        self.candidate_dirty = false;

        let batch_cap = BASE_CANDIDATE_BATCH_SIZE.min(self.pending_meta.len());
        if batch_cap == 0 {
            self.candidate_exhausted = false;
            return;
        }
        let mut best: Vec<(f32, usize)> = Vec::with_capacity(batch_cap + 1);
        for (slot, &pos) in self.pending_positions.iter().enumerate() {
            if view_bounds.is_beyond(cam_pos, pos, self.pending_meta[slot].scale) {
                continue;
            }
            let image_id = self.pending_meta[slot].image_id;
            if hero_state.is_in_flight(image_id) || hero_state.is_loaded(image_id) {
                continue;
            }
            let offset = pos - cam_pos;
            let dist = offset.length();
            let align = if dist <= f32::EPSILON {
                1.0
            } else {
                (offset / dist).dot(cam_forward)
            };
            let value = load_utility_at(dist, align, ref_dist);
            if best.len() >= batch_cap && value <= best[batch_cap - 1].0 {
                continue;
            }
            let insert_at = best
                .iter()
                .position(|&(v, _)| value > v)
                .unwrap_or(best.len());
            best.insert(insert_at, (value, slot));
            if best.len() > batch_cap {
                best.truncate(batch_cap);
            }
        }
        self.candidate_queue.extend(
            best.into_iter()
                .map(|(_, slot)| self.pending_meta[slot].image_id),
        );
        self.candidate_exhausted = self.candidate_queue.is_empty();
    }

    /// Selects up to `count` highest-utility pending base items from a cached
    /// top-utility batch, refreshing the batch via a flat L2-friendly SoA scan
    /// only when emptied or after noticeable camera/bounds movement.
    fn take_top_candidates(
        &mut self,
        count: usize,
        cam_pos: Vec3,
        cam_forward: Vec3,
        ref_dist: f32,
        view_bounds: &ViewBounds,
        hero_state: &ImageLoadingState,
    ) -> Vec<(Vec3, BasePendingMeta)> {
        if count == 0 || self.pending_meta.is_empty() {
            return Vec::new();
        }
        let move_thresh_sq = (ref_dist.max(1.0) * 0.5).powi(2);
        let view_changed = self.candidate_dirty
            || self.candidate_bounds_radius != view_bounds.radius
            || cam_pos.distance_squared(self.candidate_cam_pos) > move_thresh_sq
            || cam_forward.dot(self.candidate_cam_forward) < 0.96;
        let hero_changed = self.candidate_hero_coverage_rev != hero_state.coverage_revision()
            || self.candidate_hero_in_flight != hero_state.in_flight_count();
        let exhausted_micro_move = self.candidate_exhausted
            && view_bounds.radius.is_finite()
            && cam_pos != self.candidate_cam_pos;
        if self.candidate_exhausted && !view_changed && !hero_changed && !exhausted_micro_move {
            return Vec::new();
        }
        let mut refilled_this_call = false;
        if view_changed || self.candidate_queue.is_empty() {
            self.refill_candidate_queue(cam_pos, cam_forward, ref_dist, view_bounds, hero_state);
            refilled_this_call = true;
            if self.candidate_queue.is_empty() {
                return Vec::new();
            }
        }

        let mut chosen = Vec::with_capacity(count);
        loop {
            while chosen.len() < count {
                let Some(id) = self.candidate_queue.pop_front() else {
                    break;
                };
                if hero_state.is_in_flight(id) || hero_state.is_loaded(id) {
                    continue;
                }
                if let Some(&slot) = self.pending_slots.get(&id) {
                    if view_bounds.is_beyond(
                        cam_pos,
                        self.pending_positions[slot],
                        self.pending_meta[slot].scale,
                    ) {
                        continue;
                    }
                    if let Some(item) = self.remove_pending(id) {
                        chosen.push(item);
                    }
                }
            }
            if chosen.len() >= count || refilled_this_call || self.pending_meta.is_empty() {
                break;
            }
            self.refill_candidate_queue(cam_pos, cam_forward, ref_dist, view_bounds, hero_state);
            refilled_this_call = true;
            if self.candidate_queue.is_empty() {
                break;
            }
        }
        chosen
    }
}

fn eligible_for_base_tile(point: &BillboardPoint) -> bool {
    point.is_decodable() && point.status != PointStatus::Generating
}

fn video_still_seconds(
    point: &BillboardPoint,
    video_still_times: Option<&OptionalVideoStillTimes>,
) -> Option<f32> {
    if !(point.status == PointStatus::Ready
        && point.is_video
        && point.tile.is_none()
        && point.display_face_path.as_deref() == Some(point.path.as_ref()))
    {
        return None;
    }
    Some(
        video_still_times
            .map(|times| times.still_seconds(point.image_id, &point.settings_key()))
            .unwrap_or(0.0),
    )
}

fn work_paused(menu: &PauseMenuState, catalog: Option<&StartMenuState>) -> bool {
    menu.paused
        && !(menu.screen == PauseScreen::CatalogOptions
            && catalog.is_some_and(|catalog| catalog.loading))
}

/// Schedules background Tier-0 tile decodes using an adaptive, frame-friendly
/// slice of [`DecodeBudget`] after Hero scheduling runs.
#[allow(clippy::too_many_arguments)]
pub fn schedule_base_tile_loads(
    mut loader: ResMut<BaseTileLoader>,
    atlas: Res<BaseBillboardAtlas>,
    hero_state: Res<ImageLoadingState>,
    controls: Res<BillboardControls>,
    pause_menu: Res<PauseMenuState>,
    catalog: Option<Res<StartMenuState>>,
    navigation: Res<NavigationSettings>,
    view_bounds: Res<ViewBounds>,
    mut budget: ResMut<DecodeBudget>,
    real_time: Option<Res<Time<Real>>>,
    stage_probe: Option<Res<FrameStageProbe>>,
    monitors: Query<&Monitor>,
    camera_query: Query<&Transform, With<FlyCamera>>,
) {
    let dt_secs = real_time.as_deref().map_or(0.0, Time::delta_secs);
    let cpu_work_ms = stage_probe
        .as_deref()
        .and_then(FrameStageProbe::last_frame_cpu_ms);
    // Use the lowest positive refresh rate across connected monitors so moving
    // the window onto a slower secondary display never false-throttles, and
    // ordering never depends on ECS query iteration order.
    let refresh_mhz = monitors
        .iter()
        .filter_map(|monitor| monitor.refresh_rate_millihertz.filter(|&v| v > 0))
        .min();
    loader.record_frame_timing(dt_secs, cpu_work_ms, refresh_mhz);
    loader.sync_config(&controls);
    if work_paused(&pause_menu, catalog.as_deref())
        || hero_state.uploads_paused()
        || hero_state.total_texture_budget_bytes() == 0
        || !atlas.is_active()
        || atlas.tile_capacity() == 0
    {
        return;
    }
    // Wait for the brief sequential disk hydration pass to finish before
    // spending CPU decoding files that might already be in the pack cache.
    if loader.hydration_active.load(Ordering::Acquire) {
        return;
    }
    // When atlas slots are full on a tiny VRAM slider, only backfill if we
    // haven't saturated capacity yet (Hero demotion handles replacements).
    if atlas.resident_tile_count() >= atlas.tile_capacity() {
        return;
    }
    let capacity = loader
        .effective_max_in_flight()
        .saturating_sub(loader.in_flight.len())
        .min(budget.remaining());
    if capacity == 0 || loader.pending_meta.is_empty() {
        return;
    }
    let (cam_pos, cam_forward) = camera_query
        .single()
        .map(|t| (t.translation, t.rotation.mul_vec3(Vec3::NEG_Z)))
        .unwrap_or((Vec3::ZERO, Vec3::NEG_Z));
    let candidates = loader.take_top_candidates(
        capacity,
        cam_pos,
        cam_forward,
        navigation.reference_distance,
        &view_bounds,
        &hero_state,
    );
    let use_bc1 = atlas.use_bc1();
    let generation = loader.generation;
    for (pos, meta) in candidates {
        if budget.take_allowance(1) == 0 {
            loader.push_pending_meta(pos, meta);
            continue;
        }
        let cancel = CancelToken::new();
        let worker_meta = meta.clone();
        loader
            .in_flight
            .insert(meta.image_id, (cancel.clone(), pos, meta));
        let cache = loader.cache.clone();
        let completed = loader.completed.clone();
        let workers = Arc::clone(&loader.workers_active);
        workers.fetch_add(1, Ordering::Relaxed);
        spawn_background(move || {
            let _worker_guard = WorkerCountGuard(workers);
            let tile = decode_single_base_tile(&worker_meta, use_bc1, &cache, &cancel);
            completed.push(BaseTileWorkResult {
                generation,
                image_id: worker_meta.image_id,
                visual_hash: worker_meta.visual_hash,
                from_disk_cache: false,
                tile,
                cancel,
            });
        });
    }
}

fn decode_single_base_tile(
    meta: &BasePendingMeta,
    use_bc1: bool,
    cache: &TileDiskCache,
    cancel: &CancelToken,
) -> Option<EncodedBaseTile> {
    if cancel.is_cancelled() {
        return None;
    }
    if let Some(face) = &meta.tile_face {
        let decoded = crate::kind_tile::render_tile(face);
        return encode_base_tile_from_decoded(&decoded, meta.source_size, use_bc1);
    }
    let face_path = meta.face_path.as_deref()?;
    let path = Path::new(face_path);
    let key = tile_cache_key_with_rev(face_path, meta.media_rev, meta.video_still_seconds);
    let stamp = TileStamp::from_path(path, meta.media_rev);

    if use_bc1 {
        if let Some(hit) = cache.get(key, stamp) {
            return Some(hit);
        }
    }
    if cancel.is_cancelled() {
        return None;
    }

    let tile = if let Some(still_seconds) = meta.video_still_seconds {
        let frame = decode_video_still(path, still_seconds, BASE_TILE_SIDE).ok()?;
        encode_base_tile_from_decoded(&frame, meta.source_size, use_bc1)?
    } else {
        let source = open_image_file(path).ok()?;
        if cancel.is_cancelled() {
            return None;
        }
        let (w, h) = source.dimensions();
        if w == 0 || h == 0 {
            return None;
        }
        encode_base_tile_from_rgba(source.as_raw(), w, h, UVec2::new(w, h), use_bc1)
    };

    if use_bc1 && !cancel.is_cancelled() {
        cache.put(key, stamp, &tile);
    }
    Some(tile)
}

#[derive(SystemParam)]
pub(crate) struct BaseReceiveSceneContext<'w> {
    scene: Option<Res<'w, ExplorerScene>>,
    point_index: Option<Res<'w, ImagePointIndex>>,
    video_times: OptionalVideoStillTimes<'w>,
}

/// Drains completed Tier-0 tiles (both sequential disk hydration hits and
/// background decodes) into [`BaseBillboardAtlas`] up to
/// [`BASE_ATLAS_MAX_UPLOADS_PER_FRAME`] per frame, hiding covered point-cloud
/// cubes and restoring/re-queuing evicted cubes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn receive_base_tiles(
    mut loader: ResMut<BaseTileLoader>,
    mut atlas: ResMut<BaseBillboardAtlas>,
    mut bridge: ResMut<BaseAtlasRenderBridge>,
    hero_state: Res<ImageLoadingState>,
    pause_menu: Res<PauseMenuState>,
    catalog: Option<Res<StartMenuState>>,
    mut cloud: ResMut<PointCloud>,
    scene_ctx: BaseReceiveSceneContext,
    camera_query: Query<&Transform, With<FlyCamera>>,
    mut chunk_vis: Query<&mut Visibility, With<BaseAtlasChunkEntity>>,
) {
    loader.last_upload_count = 0;
    loader.last_upload_bytes = 0;

    if hero_state.uploads_paused() || hero_state.total_texture_budget_bytes() == 0 {
        let current_gen = loader.generation;
        while let Some(item) = loader.completed.pop_front() {
            if !item.from_disk_cache {
                if let Some((cancel, pos, meta)) = loader.in_flight.remove(&item.image_id) {
                    if !cancel.same_work(&item.cancel) {
                        loader.in_flight.insert(item.image_id, (cancel, pos, meta));
                    } else if item.generation == current_gen && !item.cancel.is_cancelled() {
                        loader.push_pending_meta(pos, meta);
                    }
                }
            }
        }
        loader.drain_staged_to_pending();
        return;
    }
    if work_paused(&pause_menu, catalog.as_deref()) {
        return;
    }

    let frame_start = Instant::now();
    let current_gen = loader.generation;
    let mut saw_hydration = false;

    // Drain completed worker results immediately so `in_flight` slots free up
    // on the same frame without stalling background decode throughput.
    while loader.staged_tiles.len() < BASE_ATLAS_MAX_UPLOADS_PER_FRAME
        && frame_start.elapsed() < BASE_RECEIVE_FRAME_BUDGET
    {
        let Some(result) = loader.completed.pop_front() else {
            break;
        };
        let mut fallback_pending = None;
        if result.from_disk_cache {
            saw_hydration = true;
        } else if loader
            .in_flight
            .get(&result.image_id)
            .is_some_and(|(c, _, _)| c.same_work(&result.cancel))
        {
            if let Some((_, pos, meta)) = loader.in_flight.remove(&result.image_id) {
                fallback_pending = Some((pos, meta));
            }
        }
        if result.generation != current_gen || result.cancel.is_cancelled() {
            continue;
        }
        // Reject stale hydration hits or decodes from an earlier media
        // revision without touching the newer revision's pending entry.
        if atlas.visual_hash_of(result.image_id) != Some(result.visual_hash) {
            continue;
        }
        if let Some(pending) = loader.remove_pending(result.image_id) {
            if fallback_pending.is_none() {
                fallback_pending = Some(pending);
            }
        }
        let Some(tile) = result.tile else {
            if !atlas.has_tile(result.image_id) && loader.failed_ids.insert(result.image_id) {
                loader.failed_revision = loader.failed_revision.wrapping_add(1);
            }
            continue;
        };
        loader.push_staged(StagedBaseTile {
            image_id: result.image_id,
            visual_hash: result.visual_hash,
            fallback_pending,
            tile,
        });
    }

    if loader.staged_tiles.is_empty() {
        if loader.cache.should_flush(BASE_CACHE_FLUSH_INTERVAL_SECS) {
            loader.cache.flush_async();
        }
        return;
    }

    // Coalesce tiny cold-decode trickles briefly so we submit batched texture
    // copies (~35-40/s) instead of an extra Vulkan queue submit every 240Hz
    // frame, while still flushing immediately on hydration, large batches,
    // first arrival, or when all in-flight work finishes.
    let flush_now = saw_hydration
        || loader.hydration_active.load(Ordering::Acquire)
        || loader.staged_tiles.len() >= BASE_TRICKLE_IMMEDIATE_THRESHOLD
        || loader.in_flight.is_empty()
        || loader
            .last_upload_flush
            .is_none_or(|t| t.elapsed() >= BASE_TRICKLE_COALESCE_INTERVAL);
    if !flush_now {
        if loader.cache.should_flush(BASE_CACHE_FLUSH_INTERVAL_SECS) {
            loader.cache.flush_async();
        }
        return;
    }

    let cam_pos = camera_query
        .single()
        .map(|t| t.translation)
        .unwrap_or(Vec3::ZERO);
    let mut uploaded = 0usize;
    let mut uploaded_bytes = 0usize;

    while uploaded < BASE_ATLAS_MAX_UPLOADS_PER_FRAME
        && frame_start.elapsed() < BASE_RECEIVE_FRAME_BUDGET
    {
        let Some(staged) = loader.pop_staged() else {
            break;
        };
        let StagedBaseTile {
            image_id,
            visual_hash,
            fallback_pending,
            tile,
        } = staged;
        if atlas.visual_hash_of(image_id) != Some(visual_hash) {
            continue;
        }
        let bytes = tile.mips.len();
        let evicted =
            atlas.install_tile(image_id, tile, &mut bridge, Some(&mut chunk_vis), cam_pos);
        if atlas.has_tile(image_id) {
            loader.remove_pending(image_id);
            loader.failed_ids.remove(&image_id);
            if hero_state.is_loaded(image_id) {
                atlas.set_hidden_by_hero(image_id, true);
            } else {
                cloud.set_point_visible(image_id, false);
            }
            uploaded += 1;
            uploaded_bytes += bytes;
        } else if let Some((pos, meta)) = fallback_pending {
            loader.push_pending_meta(pos, meta);
        }
        if let Some(victim_id) = evicted {
            if !hero_state.is_loaded(victim_id) {
                cloud.set_point_visible(victim_id, true);
            }
            if let (Some(scene), Some(index)) =
                (scene_ctx.scene.as_deref(), scene_ctx.point_index.as_deref())
            {
                if let Some(slot) = index.get(victim_id) {
                    if let Some(victim_point) = scene.image_points.get(slot) {
                        loader.enqueue_point(victim_point, Some(&scene_ctx.video_times));
                    }
                }
            }
        }
    }

    loader.last_upload_count = uploaded;
    loader.last_upload_bytes = uploaded_bytes;
    if uploaded > 0 {
        loader.last_upload_flush = Some(Instant::now());
    }

    if loader.cache.should_flush(BASE_CACHE_FLUSH_INTERVAL_SECS) {
        loader.cache.flush_async();
    }
}

/// Flushes any dirty BC1+zstd cache writes synchronously when the viewer exits.
pub fn flush_tile_cache_on_exit(
    mut exit: MessageReader<AppExit>,
    loader: Option<Res<BaseTileLoader>>,
) {
    if exit.read().count() > 0 {
        if let Some(loader) = loader {
            let _ = loader.cache.flush_sync();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_point(id: usize, pos: Vec3) -> BillboardPoint {
        BillboardPoint {
            image_id: id,
            point_key: None,
            status: PointStatus::Ready,
            path: format!("img_{id}.png").into(),
            display_face_path: Some(format!("img_{id}.png").into()),
            position: pos,
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            semantic_target_eligible: false,
            is_video: false,
            duration_seconds: None,
            source_size: Some(UVec2::splat(512)),
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        }
    }

    fn sample_tile() -> EncodedBaseTile {
        EncodedBaseTile {
            source_size: UVec2::splat(512),
            avg_rgba: [128, 128, 128, 255],
            has_alpha: false,
            bc1: true,
            mips: vec![0u8; crate::media_decode::BASE_TILE_BC1_BYTES],
        }
    }

    #[test]
    fn ram_only_loader_tracks_pending_mark_tiled_and_moves() {
        let mut loader = BaseTileLoader::in_memory(4);
        assert!(!loader.cache_stats().enabled);
        let atlas = BaseBillboardAtlas::default();
        let points = vec![
            sample_point(1, Vec3::Z * 5.0),
            sample_point(2, Vec3::Z * 10.0),
        ];
        loader.reset_for_points(&points, None, &atlas, 4, true, false);
        assert_eq!(loader.pending_count(), 2);
        assert!(loader.workers_idle());

        loader.update_pending_position(2, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(
            loader.pending_positions[loader.pending_slots[&2]],
            Vec3::new(1.0, 2.0, 3.0)
        );

        loader.mark_tiled(1);
        assert_eq!(loader.pending_count(), 1);
        loader.cancel_all();
        assert_eq!(loader.pending_count(), 0);
    }

    fn test_encoded_tile() -> EncodedBaseTile {
        let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([90, 140, 200, 255]));
        encode_base_tile_from_rgba(img.as_raw(), 16, 16, UVec2::splat(256), true)
    }

    #[test]
    fn yield_keeps_pending_and_requeue_missing_restores_evicted_points() {
        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            crate::media_decode::BillboardTextureEncoding {
                format: crate::media_decode::BillboardTextureFormat::Bc7,
                max_texture_side: 256,
            },
            4,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();

        let points: Vec<BillboardPoint> = (0..4)
            .map(|id| sample_point(id, Vec3::new(id as f32, 0.0, -5.0)))
            .collect();
        let budget = 2 * 1024 * 1024;
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                budget,
                false,
            );
        }

        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&points, None, &atlas, 4, true, false);
        assert_eq!(loader.pending_count(), 4);

        // Simulate point 0 in flight and points 1..3 pending when GPU yield hits.
        let (pos0, meta0) = loader.remove_pending(0).expect("pending 0");
        loader
            .in_flight
            .insert(0, (CancelToken::new(), pos0, meta0));
        assert_eq!(loader.pending_count(), 3);
        loader.cancel_workers_keep_pending();
        assert_eq!(loader.in_flight_count(), 0);
        assert_eq!(
            loader.pending_count(),
            4,
            "yield must preserve pending items and return cancelled in-flight items to pending"
        );

        // Install 2 tiles, shrink to 0 (evict both), regrow budget, and requeue_missing.
        atlas.install_tile(0, test_encoded_tile(), &mut bridge, None, Vec3::ZERO);
        atlas.install_tile(1, test_encoded_tile(), &mut bridge, None, Vec3::ZERO);
        loader.mark_tiled(0);
        loader.mark_tiled(1);
        assert_eq!(loader.pending_count(), 2);

        let (evicted, _) = atlas.enforce_budget(0, &mut bridge, &mut materials, None);
        assert_eq!(evicted.len(), 2);
        let (_, grew) = atlas.enforce_budget(budget, &mut bridge, &mut materials, None);
        assert!(grew);
        loader.requeue_missing(&points, None, &atlas);
        assert_eq!(
            loader.pending_count(),
            4,
            "requeue_missing must restore all untiled eligible points after budget regrow"
        );
    }

    #[test]
    fn stale_hydration_result_is_rejected_without_dropping_revised_pending() {
        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            crate::media_decode::BillboardTextureEncoding {
                format: crate::media_decode::BillboardTextureFormat::Bc7,
                max_texture_side: 256,
            },
            2,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();

        let mut p1 = sample_point(1, Vec3::new(0.0, 0.0, -5.0));
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &[p1.clone()],
                4.0,
                2 * 1024 * 1024,
                false,
            );
        }
        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&[p1.clone()], None, &atlas, 4, true, false);
        let old_hash = point_visual_hash(&p1);
        let current_gen = loader.generation;

        // Simulate a stale hydration hit from media_rev=0 arriving after media_rev=1 revision.
        p1.media_rev = 1;
        atlas.invalidate_tile(1, &p1, None);
        loader.enqueue_revised(&p1, None);
        loader.completed.push(BaseTileWorkResult {
            generation: current_gen,
            image_id: 1,
            visual_hash: old_hash,
            from_disk_cache: true,
            tile: Some(test_encoded_tile()),
            cancel: CancelToken::new(),
        });

        let mut app = App::new();
        app.insert_resource(loader)
            .insert_resource(atlas)
            .insert_resource(bridge)
            .insert_resource(ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 2, 0))
            .insert_resource(PauseMenuState::default())
            .insert_resource(PointCloud::default())
            .add_systems(Update, receive_base_tiles);
        app.update();

        let atlas = app.world().resource::<BaseBillboardAtlas>();
        let loader = app.world().resource::<BaseTileLoader>();
        assert!(
            !atlas.has_tile(1),
            "stale hydration hit must not install into revised slot"
        );
        assert_eq!(
            loader.pending_count(),
            1,
            "rejecting a stale hit must not remove the revised pending entry"
        );
    }

    #[test]
    fn active_flag_drop_guard_scopes_to_its_own_pass() {
        let mut loader = BaseTileLoader::in_memory(2);
        let pass1 = Arc::new(AtomicBool::new(true));
        loader.hydration_active = Arc::clone(&pass1);
        let guard1 = ActiveFlagGuard(Arc::clone(&pass1));

        let pass2 = Arc::new(AtomicBool::new(true));
        loader.hydration_active = Arc::clone(&pass2);
        drop(guard1);

        assert!(!pass1.load(Ordering::Acquire));
        assert!(
            loader.hydration_active.load(Ordering::Acquire),
            "cancelled pass 1 dropping must not clear replacement pass 2's active flag"
        );
        assert_eq!(loader.pending_demand(), 0);
    }

    #[test]
    fn randomized_lifecycle_preserves_hero_tile_or_visible_cube_and_queued_invariant() {
        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        // 256x256 = 4 tiles/layer, max 4 layers -> small enough to trigger frequent
        // multi-layer relocations, evictions, and budget shrinks.
        atlas.configure_device(
            crate::media_decode::BillboardTextureEncoding {
                format: crate::media_decode::BillboardTextureFormat::Bc7,
                max_texture_side: 256,
            },
            4,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        let mut cloud_mats = Assets::<crate::point_cloud::PointCloudMaterial>::default();
        let mut cloud = PointCloud::default();

        let mut all_points: Vec<BillboardPoint> = (0..12)
            .map(|id| sample_point(id, Vec3::new(id as f32 * 2.0, 0.0, -10.0)))
            .collect();
        let mut active_ids: Vec<usize> = (0..12).collect();
        let mut hero_loaded: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut budget_layers: u32 = 3;
        let mut yielding = false;

        let budget_for_layers = |atlas: &BaseBillboardAtlas, layers: u32| -> usize {
            if layers == 0 {
                0
            } else {
                atlas.bytes_per_layer() * layers as usize * 5
            }
        };

        let rebuild_cloud = |world: &mut World,
                             cloud: &mut PointCloud,
                             meshes: &mut Assets<Mesh>,
                             cloud_mats: &mut Assets<crate::point_cloud::PointCloudMaterial>,
                             pts: &[BillboardPoint]| {
            let mut commands = world.commands();
            cloud.rebuild(
                &mut commands,
                meshes,
                cloud_mats,
                pts.iter()
                    .map(|p| crate::point_cloud::PointCloudPoint {
                        image_id: p.image_id,
                        position: p.position,
                        color: [1.0, 1.0, 1.0, 1.0],
                    })
                    .collect(),
                0.2,
            );
        };

        let mut loader = BaseTileLoader::in_memory(4);
        let current_points = |all: &[BillboardPoint], ids: &[usize]| -> Vec<BillboardPoint> {
            ids.iter().map(|&id| all[id].clone()).collect()
        };

        let pts = current_points(&all_points, &active_ids);
        rebuild_cloud(&mut world, &mut cloud, &mut meshes, &mut cloud_mats, &pts);
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &pts,
                4.0,
                budget_for_layers(&atlas, budget_layers),
                false,
            );
        }
        loader.reset_for_points(&pts, None, &atlas, 4, true, false);

        let mut rng: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_rand = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..160 {
            let pts = current_points(&all_points, &active_ids);
            match next_rand() % 7 {
                0 | 1 => {
                    // Install a tile for a pending point (simulating receive_base_tiles).
                    if !yielding && atlas.tile_capacity() > 0 && !loader.pending_meta.is_empty() {
                        let pick = (next_rand() as usize) % loader.pending_meta.len();
                        let id = loader.pending_meta[pick].image_id;
                        loader.remove_pending(id);
                        let evicted = atlas.install_tile(
                            id,
                            test_encoded_tile(),
                            &mut bridge,
                            None,
                            Vec3::ZERO,
                        );
                        if atlas.has_tile(id) {
                            if hero_loaded.contains(&id) {
                                atlas.set_hidden_by_hero(id, true);
                            } else {
                                cloud.set_point_visible(id, false);
                            }
                        }
                        if let Some(victim) = evicted {
                            if !hero_loaded.contains(&victim) {
                                cloud.set_point_visible(victim, true);
                            }
                            if active_ids.contains(&victim) {
                                loader.enqueue_point(&all_points[victim], None);
                            }
                        }
                    }
                }
                2 => {
                    // Toggle Hero residency on a random active point.
                    if !active_ids.is_empty() {
                        let id = active_ids[(next_rand() as usize) % active_ids.len()];
                        if hero_loaded.remove(&id) {
                            atlas.set_hidden_by_hero(id, false);
                            if !atlas.has_tile(id) {
                                cloud.set_point_visible(id, true);
                            }
                        } else if !yielding {
                            hero_loaded.insert(id);
                            atlas.set_hidden_by_hero(id, true);
                            cloud.set_point_visible(id, false);
                        }
                    }
                }
                3 => {
                    // Toggle GPU yield (budget 0 + cancel_workers_keep_pending vs resume).
                    yielding = !yielding;
                    if yielding {
                        loader.cancel_workers_keep_pending();
                        let (evicted, _) =
                            atlas.enforce_budget(0, &mut bridge, &mut materials, None);
                        for id in evicted {
                            if !hero_loaded.contains(&id) {
                                cloud.set_point_visible(id, true);
                            }
                        }
                    } else {
                        let (evicted, grew) = atlas.enforce_budget(
                            budget_for_layers(&atlas, budget_layers),
                            &mut bridge,
                            &mut materials,
                            None,
                        );
                        for id in &evicted {
                            if !hero_loaded.contains(id) {
                                cloud.set_point_visible(*id, true);
                            }
                        }
                        if !evicted.is_empty() || grew {
                            loader.requeue_missing(&pts, None, &atlas);
                        }
                    }
                }
                4 => {
                    // Change VRAM budget layers between 1..=3.
                    budget_layers = 1 + (next_rand() % 3) as u32;
                    if !yielding {
                        let (evicted, grew) = atlas.enforce_budget(
                            budget_for_layers(&atlas, budget_layers),
                            &mut bridge,
                            &mut materials,
                            None,
                        );
                        for id in &evicted {
                            if !hero_loaded.contains(id) {
                                cloud.set_point_visible(*id, true);
                            }
                        }
                        if !evicted.is_empty() || grew {
                            loader.requeue_missing(&pts, None, &atlas);
                        }
                    }
                }
                5 => {
                    // Folder close/reopen relayout preserving surviving tiles.
                    let subset_len = 3 + (next_rand() as usize) % 10;
                    active_ids = (0..12)
                        .filter(|id| (*id + step) % 12 < subset_len)
                        .collect();
                    hero_loaded.retain(|id| active_ids.contains(id));
                    let next_pts = current_points(&all_points, &active_ids);
                    rebuild_cloud(
                        &mut world,
                        &mut cloud,
                        &mut meshes,
                        &mut cloud_mats,
                        &next_pts,
                    );
                    let eff_budget = if yielding {
                        0
                    } else {
                        budget_for_layers(&atlas, budget_layers)
                    };
                    {
                        let mut commands = world.commands();
                        atlas.rebuild_for_points(
                            &mut commands,
                            &mut meshes,
                            &images,
                            &buffers,
                            &mut materials,
                            &mut bridge,
                            &next_pts,
                            4.0,
                            eff_budget,
                            true,
                        );
                    }
                    for p in &next_pts {
                        if hero_loaded.contains(&p.image_id) {
                            atlas.set_hidden_by_hero(p.image_id, true);
                            cloud.set_point_visible(p.image_id, false);
                        } else if atlas.has_tile(p.image_id) {
                            cloud.set_point_visible(p.image_id, false);
                        }
                    }
                    loader.reset_for_points(&next_pts, None, &atlas, 4, false, yielding);
                    let (evicted, grew) =
                        atlas.enforce_budget(eff_budget, &mut bridge, &mut materials, None);
                    for id in &evicted {
                        if !hero_loaded.contains(id) {
                            cloud.set_point_visible(*id, true);
                        }
                    }
                    if (!evicted.is_empty() || grew) && !yielding {
                        loader.requeue_missing(&next_pts, None, &atlas);
                    }
                }
                _ => {
                    // Revise a point's media_rev and occasionally flip Ready <-> Generating.
                    if !active_ids.is_empty() {
                        let id = active_ids[(next_rand() as usize) % active_ids.len()];
                        all_points[id].media_rev += 1;
                        if next_rand() % 3 == 0 {
                            all_points[id].status = if all_points[id].status == PointStatus::Ready {
                                PointStatus::Generating
                            } else {
                                PointStatus::Ready
                            };
                        }
                        atlas.invalidate_tile(id, &all_points[id], None);
                        loader.enqueue_revised(&all_points[id], None);
                        if !hero_loaded.contains(&id) {
                            cloud.set_point_visible(id, true);
                        }
                    }
                }
            }

            // Assert global lifecycle invariant after every step.
            for &id in &active_ids {
                let point = &all_points[id];
                if hero_loaded.contains(&id) {
                    assert!(
                        !cloud.is_point_visible(id),
                        "step {step} id {id}: Hero resident must hide point-cloud cube"
                    );
                    assert!(
                        !atlas.is_tile_visible_on_base(id),
                        "step {step} id {id}: Hero resident must hide Tier-0 base tile"
                    );
                } else if atlas.has_tile(id) {
                    assert!(
                        !cloud.is_point_visible(id),
                        "step {step} id {id}: resident Tier-0 tile must hide cube"
                    );
                    assert!(
                        atlas.is_tile_visible_on_base(id),
                        "step {step} id {id}: resident Tier-0 tile without Hero must be visible"
                    );
                } else {
                    assert!(
                        cloud.is_point_visible(id),
                        "step {step} id {id}: point with neither Hero nor Tier-0 tile must show cube"
                    );
                    if !yielding && atlas.tile_capacity() > 0 && eligible_for_base_tile(point) {
                        assert!(
                            loader.pending_slots.contains_key(&id)
                                || loader.in_flight.contains_key(&id),
                            "step {step} id {id}: eligible untiled point must be queued in loader"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reset_for_points_while_paused_queues_pending_without_starting_disk_hydration() {
        let dir =
            std::env::temp_dir().join(format!("spatial_base_loader_yield_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pack = dir.join("base_tiles_v1.pack");
        let cache = TileDiskCache::open(Some(pack), TileCacheConfig::new(true, 64));

        let points: Vec<BillboardPoint> = (0..4)
            .map(|id| sample_point(id, Vec3::new(id as f32, 0.0, -5.0)))
            .collect();
        let stamp = TileStamp::default();
        for p in &points {
            let key = tile_cache_key_with_rev(p.display_face_path.as_deref().unwrap(), 0, None);
            assert!(cache.put(key, stamp, &test_encoded_tile()));
        }
        cache.flush_sync().unwrap();

        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            crate::media_decode::BillboardTextureEncoding {
                format: crate::media_decode::BillboardTextureFormat::Bc7,
                max_texture_side: 256,
            },
            2,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                2 * 1024 * 1024,
                false,
            );
        }

        let mut loader = BaseTileLoader::with_cache(cache, 4);
        // Layout rebuild while GPU yield is active (`uploads_paused = true`):
        // must queue pending items without spawning disk hydration so
        // `workers_idle()` stays true for `yield_ack_seq`.
        loader.reset_for_points(&points, None, &atlas, 4, false, true);
        assert_eq!(loader.pending_count(), 4);
        assert!(loader.hydration_cancel.is_none());
        assert!(
            loader.workers_idle(),
            "rebuild during GPU yield must not start disk hydration or break workers_idle()"
        );

        // Zero-capacity atlas (budget=0) must likewise skip hydration even if not paused.
        let _ = atlas.enforce_budget(0, &mut bridge, &mut materials, None);
        assert_eq!(atlas.tile_capacity(), 0);
        loader.reset_for_points(&points, None, &atlas, 4, false, false);
        assert_eq!(loader.pending_count(), 4);
        assert!(loader.hydration_cancel.is_none());
        assert!(loader.workers_idle());

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn cancelled_worker_pushing_after_cancel_all_does_not_block_workers_idle() {
        let mut loader = BaseTileLoader::in_memory(2);
        let stale_queue = loader.completed.clone();
        let stale_gen = loader.generation;
        loader.cancel_all();

        // Simulate a slow cancelled worker (e.g. ffmpeg still decode) finishing
        // after switching to splat mode where `receive_base_tiles` no longer runs.
        stale_queue.push(BaseTileWorkResult {
            generation: stale_gen,
            image_id: 99,
            visual_hash: 0,
            from_disk_cache: false,
            tile: None,
            cancel: CancelToken::new(),
        });
        assert!(
            loader.workers_idle(),
            "late push from a cancelled worker into its orphaned queue must not wedge workers_idle()"
        );
    }

    #[test]
    fn adaptive_worker_cap_throttles_under_load_and_batches_candidates() {
        let mut loader = BaseTileLoader::in_memory(12);
        assert_eq!(loader.effective_max_in_flight(), 4);

        // Steady 60 Hz and 30 Hz VSync with light CPU work must NOT throttle.
        for _ in 0..40 {
            loader.record_frame_timing(1.0 / 60.0, Some(2.0), Some(60_000));
        }
        assert_eq!(
            loader.effective_max_in_flight(),
            4,
            "steady 60 Hz vsync must keep full background concurrency"
        );
        for _ in 0..40 {
            loader.record_frame_timing(1.0 / 30.0, Some(2.0), Some(30_000));
        }
        assert_eq!(
            loader.effective_max_in_flight(),
            4,
            "steady 30 Hz vsync must keep full background concurrency"
        );

        // Dropping frames well past 60 Hz refresh budget (> 1.35x = 22.5 ms) -> 2 workers.
        for _ in 0..40 {
            loader.record_frame_timing(0.026, Some(2.0), Some(60_000));
        }
        assert_eq!(loader.effective_max_in_flight(), 2);

        // Severe frame overrun (> 1.85x = 30.8 ms) -> 1 worker.
        for _ in 0..40 {
            loader.record_frame_timing(0.036, Some(2.0), Some(60_000));
        }
        assert_eq!(loader.effective_max_in_flight(), 1);

        // Recover when frames return to smooth 240 Hz, and do not choke when a
        // 240 Hz display runs around 80 FPS under light CPU work.
        for _ in 0..50 {
            loader.record_frame_timing(0.004, Some(1.5), Some(240_000));
        }
        assert_eq!(loader.effective_max_in_flight(), 4);
        for _ in 0..50 {
            loader.record_frame_timing(0.0125, Some(2.0), Some(240_000));
        }
        assert_eq!(
            loader.effective_max_in_flight(),
            4,
            "80 FPS on a 240 Hz display with light CPU work must keep full concurrency"
        );

        // High main-thread CPU work time throttles even when refresh rate is unknown.
        let mut no_monitor_loader = BaseTileLoader::in_memory(12);
        for _ in 0..40 {
            no_monitor_loader.record_frame_timing(1.0 / 60.0, Some(10.0), None);
        }
        assert_eq!(no_monitor_loader.effective_max_in_flight(), 2);
        for _ in 0..40 {
            no_monitor_loader.record_frame_timing(1.0 / 60.0, Some(16.0), None);
        }
        assert_eq!(no_monitor_loader.effective_max_in_flight(), 1);

        // Batched candidate selection picks nearest points first and drains O(1)
        // from the cached batch without losing items.
        let points: Vec<BillboardPoint> = (0..100)
            .map(|id| sample_point(id, Vec3::new(0.0, 0.0, -(id as f32 + 1.0) * 2.0)))
            .collect();
        let atlas = BaseBillboardAtlas::default();
        loader.reset_for_points(&points, None, &atlas, 12, false, false);
        let hero = ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 4, 0);
        let bounds = ViewBounds::default();
        let batch1 = loader.take_top_candidates(4, Vec3::ZERO, Vec3::NEG_Z, 4.0, &bounds, &hero);
        let batch2 = loader.take_top_candidates(4, Vec3::ZERO, Vec3::NEG_Z, 4.0, &bounds, &hero);
        let ids1: Vec<usize> = batch1.iter().map(|(_, m)| m.image_id).collect();
        let ids2: Vec<usize> = batch2.iter().map(|(_, m)| m.image_id).collect();
        assert_eq!(ids1, vec![0, 1, 2, 3]);
        assert_eq!(ids2, vec![4, 5, 6, 7]);
        assert_eq!(loader.pending_count(), 92);
    }

    #[test]
    fn decode_backlog_tracks_cold_fill_and_settles_when_full_or_exhausted() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            crate::media_decode::BillboardTextureEncoding {
                format: crate::media_decode::BillboardTextureFormat::Bc7,
                max_texture_side: 256, // 2x2 = 4 tile slots per layer
            },
            1,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let points: Vec<BillboardPoint> = (0..6)
            .map(|id| sample_point(id, Vec3::new(0.0, 0.0, -(id as f32 + 1.0) * 10.0)))
            .collect();
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                64 * 1024 * 1024,
                false,
            );
        }
        queue.apply(&mut world);
        assert_eq!(atlas.tile_capacity(), 4);

        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&points, None, &atlas, 4, false, false);
        assert_eq!(
            loader.decode_backlog(&atlas, false, 64 * 1024 * 1024),
            4,
            "cold fill must report pending schedulable tiles capped by free atlas slots"
        );
        assert_eq!(
            loader.decode_backlog(&atlas, true, 64 * 1024 * 1024),
            0,
            "GPU yield must report zero pending backlog once workers are idle"
        );

        // When all pending points are outside view bounds, candidate scan marks
        // exhausted and backlog settles to 0 without repeated scans.
        let hero = ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 4, 0);
        let mut tight_bounds = ViewBounds::default();
        tight_bounds.radius = 1.0;
        assert!(loader
            .take_top_candidates(4, Vec3::ZERO, Vec3::NEG_Z, 4.0, &tight_bounds, &hero)
            .is_empty());
        assert!(loader.candidate_exhausted);
        assert_eq!(loader.decode_backlog(&atlas, false, 64 * 1024 * 1024), 0);

        // A small camera move (< 0.5 * ref_dist) that brings a point inside
        // finite view bounds must wake an exhausted search immediately.
        let mut edge_bounds = ViewBounds::default();
        edge_bounds.radius = 9.9;
        assert!(loader
            .take_top_candidates(4, Vec3::ZERO, Vec3::NEG_Z, 4.0, &edge_bounds, &hero)
            .is_empty());
        assert!(loader.candidate_exhausted);
        let micro_found = loader.take_top_candidates(
            1,
            Vec3::new(0.0, 0.0, -0.2),
            Vec3::NEG_Z,
            4.0,
            &edge_bounds,
            &hero,
        );
        assert_eq!(micro_found.len(), 1);
        assert!(!loader.candidate_exhausted);

        // Expanding bounds wakes candidate search and backlog.
        let open_bounds = ViewBounds::default();
        let found =
            loader.take_top_candidates(1, Vec3::ZERO, Vec3::NEG_Z, 4.0, &open_bounds, &hero);
        assert_eq!(found.len(), 1);
        assert!(!loader.candidate_exhausted);

        // Filling all 4 atlas slots settles pending backlog to 0 even with 2 points left.
        for id in 0..4 {
            atlas.install_tile(id, sample_tile(), &mut bridge, None, Vec3::ZERO);
            loader.mark_tiled(id);
        }
        assert_eq!(loader.decode_backlog(&atlas, false, 64 * 1024 * 1024), 0);
    }

    #[test]
    fn requeue_missing_skips_staged_tiles() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        let mut atlas = BaseBillboardAtlas::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let points = vec![sample_point(1, Vec3::NEG_Z * 5.0)];
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                64 * 1024 * 1024,
                false,
            );
        }
        queue.apply(&mut world);

        let mut loader = BaseTileLoader::in_memory(4);
        loader.push_staged(StagedBaseTile {
            image_id: 1,
            visual_hash: point_visual_hash(&points[0]),
            fallback_pending: None,
            tile: sample_tile(),
        });
        loader.requeue_missing(&points, None, &atlas);
        assert_eq!(
            loader.pending_count(),
            0,
            "requeue_missing must not duplicate a point already staged for upload"
        );
        assert!(loader.is_tracked(1));
    }

    #[test]
    fn receive_base_tiles_tracks_failures_clears_on_revise_and_requeues_install_mismatch() {
        let mut world = World::new();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            crate::media_decode::BillboardTextureEncoding {
                format: crate::media_decode::BillboardTextureFormat::Bc7,
                max_texture_side: 256,
            },
            2,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();

        let mut points = vec![
            sample_point(1, Vec3::new(0.0, 0.0, -50.0)),
            sample_point(2, Vec3::new(0.0, 0.0, -60.0)),
        ];
        {
            let mut commands = world.commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                &points,
                4.0,
                64 * 1024 * 1024,
                false,
            );
        }
        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&points, None, &atlas, 4, true, false);
        assert!(loader.seeded_for_atlas());
        assert_eq!(loader.failed_revision(), 0);

        // Push a real current-generation failed decode through receive_base_tiles.
        let hash2 = point_visual_hash(&points[1]);
        loader.push_completed_failure_for_test(2, hash2);

        // Also push a mismatched-format tile (bc1=false into a BC1 atlas) for
        // point 1 to verify the install_tile fallback returns it to pending.
        let hash1 = point_visual_hash(&points[0]);
        let mut mismatched = test_encoded_tile();
        mismatched.bc1 = false;
        loader.completed.push(BaseTileWorkResult {
            generation: loader.generation,
            image_id: 1,
            visual_hash: hash1,
            from_disk_cache: false,
            tile: Some(mismatched),
            cancel: CancelToken::new(),
        });

        let mut app = App::new();
        app.insert_resource(loader)
            .insert_resource(atlas)
            .insert_resource(bridge)
            .insert_resource(ImageLoadingState::new(
                points.clone(),
                64 * 1024 * 1024,
                4,
                0,
            ))
            .insert_resource(PauseMenuState::default())
            .insert_resource(PointCloud::default())
            .add_systems(Update, receive_base_tiles);
        app.update();

        {
            let atlas = app.world().resource::<BaseBillboardAtlas>();
            let loader = app.world().resource::<BaseTileLoader>();
            assert!(
                loader.seeded_for_atlas(),
                "a failed decode must not drop seeded_for_atlas"
            );
            assert!(loader.failed_ids().contains(&2));
            assert_eq!(loader.failed_revision(), 1);
            assert!(!loader.is_tracked(2));
            assert!(!atlas.has_tile(1));
            assert!(
                loader.is_tracked(1) && !loader.failed_ids().contains(&1),
                "a rejected install_tile must return the point to pending instead of orphaning it"
            );
        }

        // Duplicate failure for the same id must not bump failed_revision again.
        app.world()
            .resource::<BaseTileLoader>()
            .push_completed_failure_for_test(2, hash2);
        app.update();
        assert_eq!(
            app.world().resource::<BaseTileLoader>().failed_revision(),
            1
        );

        // enqueue_revised clears failed_ids and re-tracks the revised point.
        points[1].media_rev = 1;
        {
            let mut atlas = app.world_mut().resource_mut::<BaseBillboardAtlas>();
            atlas.invalidate_tile(2, &points[1], None);
        }
        {
            let mut loader = app.world_mut().resource_mut::<BaseTileLoader>();
            loader.enqueue_revised(&points[1], None);
            assert!(!loader.failed_ids().contains(&2));
            assert!(loader.is_tracked(2));
        }

        // Failing again bumps failed_revision to 2; requeue_missing clears it.
        let revised_hash2 = point_visual_hash(&points[1]);
        app.world()
            .resource::<BaseTileLoader>()
            .push_completed_failure_for_test(2, revised_hash2);
        app.update();
        assert_eq!(
            app.world().resource::<BaseTileLoader>().failed_revision(),
            2
        );
        assert!(app
            .world()
            .resource::<BaseTileLoader>()
            .failed_ids()
            .contains(&2));

        app.world_mut()
            .resource_scope(|world, mut loader: Mut<BaseTileLoader>| {
                let atlas = world.resource::<BaseBillboardAtlas>();
                loader.requeue_missing(&points, None, atlas);
                assert!(loader.failed_ids().is_empty());
                assert!(loader.is_tracked(2));
            });
    }
}
