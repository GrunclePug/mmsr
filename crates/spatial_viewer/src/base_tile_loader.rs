//! Data-oriented Tier-0 base tile worker lane and sequential disk-cache hydrator.
//!
//! Driven directly by [`crate::tier_classifier::BillboardTierStore`] via the unified
//! per-frame scheduler — zero wall-clock timers, zero frame-time worker throttles,
//! zero upload-coalescing delays, and zero stale candidate queues:
//! - On catalog load with disk caching enabled, only entries already indexed in
//!   `base_tiles_v1.pack` are streamed sequentially off NVMe/disk without
//!   blocking background decode workers from filling uncached or Hero items.
//! - Background decode workers are dispatched on demand for any `image_id`
//!   classified as `BillboardTier::Base` by the unified classifier, using the
//!   zero-`to_rgba8()` fast RGB path for JPEGs and opaque PNGs.
//! - Completed tiles upload immediately to [`BaseBillboardAtlas`] every frame.

use std::{
    collections::{HashMap, VecDeque},
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use bevy::{ecs::system::SystemParam, prelude::*};
use spatial_api::PointStatus;
use spatial_viewer_ui::{BillboardControls, PauseMenuState, PauseScreen, StartMenuState};

use crate::{
    background_work::{spawn_background, CancelToken, CompletedWork},
    base_atlas::{
        point_visual_hash, BaseAtlasChunkEntity, BaseAtlasRenderBridge, BaseBillboardAtlas,
        BASE_ATLAS_MAX_UPLOADS_PER_FRAME,
    },
    broken_files::{FileProblem, FileRole},
    image_loading::{
        BillboardPoint, FrameUploadBudget, HeroSurfaceReadinessBridge, ImageLoadingState,
    },
    manual_spacing::ImagePointIndex,
    media_decode::{
        decode_video_still, encode_base_tile_from_decoded, encode_base_tile_from_dynamic,
        open_image_dynamic, EncodedBaseTile, BASE_TILE_SIDE,
    },
    point_cloud::PointCloud,
    tier_classifier::{BillboardTierStore, ClassifierView},
    tile_cache::{
        default_tile_cache_path, tile_cache_key_with_rev, CacheLookupItem, TileCacheConfig,
        TileCacheStats, TileDiskCache, TileStamp,
    },
    video_controls::OptionalVideoStillTimes,
    ExplorerScene, FlyCamera,
};

const BASE_RECEIVE_FRAME_BUDGET: Duration = Duration::from_millis(3);
const BASE_CACHE_FLUSH_INTERVAL_SECS: f32 = 2.0;
/// Backpressure ceiling on the completed queue during sequential disk
/// hydration so pausing the viewer cannot buffer tens of thousands of tiles in
/// RAM.
const HYDRATION_QUEUE_HIGH_WATER: usize = 1024;

struct ActiveFlagGuard(Arc<AtomicBool>);

impl Drop for ActiveFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Hands in a decode's result however the decode ends, so none is in flight
/// for good: without a tile until it has one, and as a crash of the decoder's
/// after a panic.
struct BaseWorkerGuard {
    workers: Arc<AtomicUsize>,
    completed: CompletedWork<BaseTileWorkResult>,
    role: FileRole,
    result: Option<BaseTileWorkResult>,
}

impl BaseWorkerGuard {
    fn finish(mut self, tile: Result<EncodedBaseTile, Option<Box<FileProblem>>>) {
        if let Some(result) = self.result.as_mut() {
            match tile {
                Ok(tile) => result.tile = Some(tile),
                Err(problem) => result.problem = problem,
            }
        }
    }
}

impl Drop for BaseWorkerGuard {
    fn drop(&mut self) {
        if let Some(mut result) = self.result.take() {
            if std::thread::panicking() {
                result.problem = Some(Box::new(FileProblem::decoder_crash(self.role)));
            }
            self.completed.push(result);
        }
        self.workers.fetch_sub(1, Ordering::Release);
    }
}

#[derive(Clone)]
struct BasePendingMeta {
    image_id: usize,
    visual_hash: u64,
    face_path: Option<Arc<str>>,
    role: FileRole,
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
    /// Why there is no tile, when the file is to blame.
    problem: Option<Box<FileProblem>>,
    cancel: CancelToken,
}

struct StagedBaseTile {
    image_id: usize,
    visual_hash: u64,
    fallback_pending: Option<BasePendingMeta>,
    tile: EncodedBaseTile,
}

/// Main-world DOP resource executing Tier-0 base tile hydration and background
/// decode jobs selected by [`BillboardTierStore`].
#[derive(Resource)]
pub struct BaseTileLoader {
    cache: TileDiskCache,
    last_synced_config: Option<TileCacheConfig>,
    /// O(1) metadata store for eligible untiled points awaiting Base decode.
    pending_meta: HashMap<usize, BasePendingMeta>,
    in_flight: HashMap<usize, (CancelToken, BasePendingMeta)>,
    completed: CompletedWork<BaseTileWorkResult>,
    /// Validated tiles ready for immediate GPU upload on the current/next frame.
    /// Deduplication and failure state are owned exclusively by
    /// [`BillboardTierStore`] (`ST_STAGED_BASE`, `ST_BASE_FAILED`).
    staged_tiles: VecDeque<StagedBaseTile>,
    /// The files that failed: image id, visual hash and why.
    problems: Vec<(usize, u64, FileProblem)>,
    /// True once `reset_for_points` / `requeue_missing` seeded eligible points.
    seeded_for_atlas: bool,
    hydration_cancel: Option<CancelToken>,
    hydration_active: Arc<AtomicBool>,
    workers_active: Arc<AtomicUsize>,
    generation: u64,
    last_upload_count: usize,
    last_upload_bytes: usize,
    /// Classifier-selected lowest-importance Base tile when the atlas is full.
    preferred_eviction_victim: Option<usize>,
    /// Classifier-computed schedulable Base count from the latest frame
    /// (`None` before the first classified frame or after a reset).
    last_schedulable_base: Option<usize>,
}

impl BaseTileLoader {
    pub fn open_with_config(config: TileCacheConfig, _max_in_flight: usize) -> Self {
        let path = default_tile_cache_path();
        let mut loader = Self::with_cache(TileDiskCache::open(path, config));
        loader.last_synced_config = Some(config);
        loader
    }

    pub fn in_memory(_max_in_flight: usize) -> Self {
        let mut loader = Self::with_cache(TileDiskCache::in_memory_disabled());
        loader.last_synced_config = Some(TileCacheConfig::new(false, 0));
        loader
    }

    fn with_cache(cache: TileDiskCache) -> Self {
        Self {
            cache,
            last_synced_config: None,
            pending_meta: HashMap::new(),
            in_flight: HashMap::new(),
            completed: CompletedWork::default(),
            staged_tiles: VecDeque::new(),
            problems: Vec::new(),
            seeded_for_atlas: false,
            hydration_cancel: None,
            hydration_active: Arc::new(AtomicBool::new(false)),
            workers_active: Arc::new(AtomicUsize::new(0)),
            generation: 0,
            last_upload_count: 0,
            last_upload_bytes: 0,
            preferred_eviction_victim: None,
            last_schedulable_base: None,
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

    pub(crate) fn has_pending_upload_work(&self) -> bool {
        !self.staged_tiles.is_empty() || !self.completed.is_empty()
    }

    pub(crate) fn take_problems(&mut self) -> Vec<(usize, u64, FileProblem)> {
        std::mem::take(&mut self.problems)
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
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn is_tracked(&self, image_id: usize) -> bool {
        self.pending_meta.contains_key(&image_id)
            || self.in_flight.contains_key(&image_id)
            || self.staged_queue_contains(image_id)
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn is_in_flight(&self, image_id: usize) -> bool {
        self.in_flight.contains_key(&image_id)
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn in_flight_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.in_flight.keys().copied()
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn has_pending_hydration_work(&self) -> bool {
        self.hydration_active.load(Ordering::Acquire) || !self.completed.is_empty()
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn staged_queue_contains(&self, image_id: usize) -> bool {
        self.staged_tiles.iter().any(|s| s.image_id == image_id)
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn staged_queue_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.staged_tiles.iter().map(|s| s.image_id)
    }

    #[cfg(test)]
    pub(crate) fn seeded_for_atlas(&self) -> bool {
        self.seeded_for_atlas
    }

    pub(crate) fn set_frame_classification_hints(
        &mut self,
        preferred_victim: Option<usize>,
        schedulable_base: Option<usize>,
    ) {
        self.preferred_eviction_victim = preferred_victim;
        self.last_schedulable_base = schedulable_base;
    }

    /// Revalidates and consumes the frame's lowest-value Base eviction victim
    /// for a `Mid -> Base` piggyback when the Base atlas is full, preserving
    /// `stay_margin` without an O(n) scan.
    pub(crate) fn take_validated_base_victim(
        &mut self,
        incoming_id: usize,
        atlas: &BaseBillboardAtlas,
        tiers: &BillboardTierStore,
        view: &ClassifierView<'_>,
    ) -> Option<usize> {
        let victim = self.preferred_eviction_victim?;
        if victim == incoming_id || !atlas.has_tile(victim) {
            return None;
        }
        let v_in = tiers.base_value_for_id(incoming_id, view);
        let floor = tiers.base_value_for_id(victim, view) * tiers.displacement_ratio();
        if v_in > floor {
            self.preferred_eviction_victim = None;
            Some(victim)
        } else {
            None
        }
    }

    #[cfg(test)]
    pub(crate) fn push_completed_failure_for_test(&self, image_id: usize, visual_hash: u64) {
        self.completed.push(BaseTileWorkResult {
            generation: self.generation,
            image_id,
            visual_hash,
            from_disk_cache: false,
            tile: None,
            problem: None,
            cancel: CancelToken::new(),
        });
    }

    #[cfg(test)]
    pub(crate) fn mock_dispatch_image_id(
        &mut self,
        image_id: usize,
        tiers: &mut BillboardTierStore,
        tile: Option<EncodedBaseTile>,
    ) -> bool {
        if self.in_flight.contains_key(&image_id) || tiers.is_staged_base(image_id) {
            return false;
        }
        let Some(meta) = self.pending_meta.remove(&image_id) else {
            return false;
        };
        let cancel = CancelToken::new();
        let visual_hash = meta.visual_hash;
        self.in_flight.insert(image_id, (cancel.clone(), meta));
        tiers.set_base_in_flight(image_id, true);
        self.completed.push(BaseTileWorkResult {
            generation: self.generation,
            image_id,
            visual_hash,
            from_disk_cache: false,
            tile,
            problem: None,
            cancel,
        });
        true
    }

    #[cfg(test)]
    pub(crate) fn push_hydration_result_for_test(
        &self,
        image_id: usize,
        visual_hash: u64,
        tile: Option<EncodedBaseTile>,
        tiers: &mut BillboardTierStore,
    ) {
        tiers.set_cached_base(image_id, true);
        self.completed.push(BaseTileWorkResult {
            generation: self.generation,
            image_id,
            visual_hash,
            from_disk_cache: true,
            tile,
            problem: None,
            cancel: CancelToken::new(),
        });
    }

    /// Outstanding Tier-0 work for session viewport backlog reporting.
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
        let pending = if !uploads_paused && total_budget_bytes > 0 && atlas.is_active() {
            self.last_schedulable_base
                .unwrap_or_else(|| self.pending_meta.len().min(free_slots))
        } else {
            0
        };
        u32::try_from(active.saturating_add(pending)).unwrap_or(u32::MAX)
    }

    fn push_staged(&mut self, item: StagedBaseTile, tiers: &mut BillboardTierStore) -> bool {
        // Validate store row presence BEFORE queuing so orphan tiles can never
        // lodge in `staged_tiles` or block `workers_idle()`.
        if !tiers.contains(item.image_id) || tiers.is_staged_base(item.image_id) {
            return false;
        }
        tiers.set_staged_base(item.image_id, true);
        self.staged_tiles.push_back(item);
        true
    }

    fn pop_staged(&mut self, tiers: &mut BillboardTierStore) -> Option<StagedBaseTile> {
        let item = self.staged_tiles.pop_front()?;
        tiers.set_staged_base(item.image_id, false);
        Some(item)
    }

    fn clear_staged(&mut self, tiers: &mut BillboardTierStore) {
        for item in self.staged_tiles.drain(..) {
            tiers.set_staged_base(item.image_id, false);
        }
    }

    fn remove_staged(&mut self, image_id: usize, tiers: &mut BillboardTierStore) {
        tiers.set_staged_base(image_id, false);
        if !self.staged_tiles.is_empty() {
            self.staged_tiles.retain(|item| item.image_id != image_id);
        }
    }

    fn drain_staged_to_pending(&mut self, tiers: &mut BillboardTierStore) {
        let staged: Vec<StagedBaseTile> = self.staged_tiles.drain(..).collect();
        for item in staged {
            tiers.set_staged_base(item.image_id, false);
            if let Some(meta) = item.fallback_pending {
                self.push_pending_meta(meta);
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

    pub fn cancel_all(&mut self, tiers: &mut BillboardTierStore) {
        self.generation = self.generation.wrapping_add(1);
        if let Some(cancel) = self.hydration_cancel.take() {
            cancel.cancel();
        }
        for (cancel, _) in self.in_flight.values() {
            cancel.cancel();
        }
        self.in_flight.clear();
        self.completed = CompletedWork::default();
        self.problems.clear();
        self.clear_staged(tiers);
        self.pending_meta.clear();
        self.seeded_for_atlas = false;
        tiers.clear_base_workers();
        tiers.clear_base_failures();
        self.preferred_eviction_victim = None;
        self.last_schedulable_base = None;
    }

    /// Cancels active hydration and in-flight workers (e.g. when entering GPU
    /// yield) while preserving pending metadata and returning cancelled
    /// in-flight/staged items back to pending so resume refills cleanly.
    pub fn cancel_workers_keep_pending(&mut self, tiers: &mut BillboardTierStore) {
        self.generation = self.generation.wrapping_add(1);
        if let Some(cancel) = self.hydration_cancel.take() {
            cancel.cancel();
        }
        let cancelled: Vec<BasePendingMeta> = self
            .in_flight
            .drain()
            .map(|(_, (cancel, meta))| {
                cancel.cancel();
                meta
            })
            .collect();
        for meta in cancelled {
            self.push_pending_meta(meta);
        }
        self.completed = CompletedWork::default();
        self.drain_staged_to_pending(tiers);
        tiers.clear_base_workers();
        self.preferred_eviction_victim = None;
        self.last_schedulable_base = None;
    }

    /// Resets pending Tier-0 work for a catalog snapshot and kicks off one
    /// sequential disk-cache hydration pass for entries already present in the
    /// pack index when uploads are not paused and the atlas has capacity.
    ///
    /// Marks indexed disk-cache hits directly in [`BillboardTierStore`] so
    /// decode workers jump straight to uncached items and Hero upgrades on
    /// frame 1.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reset_for_points(
        &mut self,
        points: &[BillboardPoint],
        video_still_times: Option<&OptionalVideoStillTimes>,
        atlas: &BaseBillboardAtlas,
        _max_in_flight: usize,
        begin_new_session: bool,
        uploads_paused: bool,
        tiers: &mut BillboardTierStore,
    ) -> Vec<usize> {
        self.cancel_all(tiers);
        if begin_new_session {
            self.cache.begin_session();
        }
        if !atlas.is_active() {
            return Vec::new();
        }
        self.seeded_for_atlas = true;
        self.last_schedulable_base = None;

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
            let indexed = self.cache.filter_indexed_items(&lookup_items);
            if !indexed.is_empty() {
                let ids: Vec<usize> = indexed.iter().map(|it| it.image_id).collect();
                tiers.mark_cached_base_batch(&ids);
                self.spawn_hydration(indexed);
                return ids;
            }
        }
        Vec::new()
    }

    /// Ensures every eligible point currently missing a Tier-0 tile is queued
    /// (called on yield exit, VRAM budget growth, or budget shrink evictions)
    /// and kicks off sequential disk hydration for indexed pack entries.
    pub(crate) fn requeue_missing(
        &mut self,
        points: &[BillboardPoint],
        video_still_times: Option<&OptionalVideoStillTimes>,
        atlas: &BaseBillboardAtlas,
        tiers: &mut BillboardTierStore,
    ) -> Vec<usize> {
        if !atlas.is_active() || atlas.tile_capacity() == 0 {
            return Vec::new();
        }
        let mut lookup_items = Vec::new();
        for point in points {
            if !eligible_for_base_tile(point) || atlas.has_tile(point.image_id) {
                continue;
            }
            let still_secs = video_still_seconds(point, video_still_times);
            let visual_hash = point_visual_hash(point);
            if !self.in_flight.contains_key(&point.image_id)
                && !tiers.is_staged_base(point.image_id)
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
        tiers.clear_base_failures();
        self.last_schedulable_base = None;
        if !lookup_items.is_empty()
            && atlas.use_bc1()
            && self.cache.is_disk_active()
            && !self.hydration_active.load(Ordering::Acquire)
        {
            let indexed = self.cache.filter_indexed_items(&lookup_items);
            if !indexed.is_empty() {
                let ids: Vec<usize> = indexed.iter().map(|it| it.image_id).collect();
                tiers.mark_cached_base_batch(&ids);
                self.spawn_hydration(indexed);
                return ids;
            }
        }
        Vec::new()
    }

    /// Re-queues a single evicted or missing point without cancelling active work.
    pub(crate) fn enqueue_point(
        &mut self,
        point: &BillboardPoint,
        video_still_times: Option<&OptionalVideoStillTimes>,
        tiers: &mut BillboardTierStore,
    ) {
        if !eligible_for_base_tile(point)
            || self.pending_meta.contains_key(&point.image_id)
            || self.in_flight.contains_key(&point.image_id)
            || tiers.is_staged_base(point.image_id)
        {
            return;
        }
        tiers.set_base_failed(point.image_id, false);
        let still_secs = video_still_seconds(point, video_still_times);
        let visual_hash = point_visual_hash(point);
        self.push_pending(point, still_secs, visual_hash);
    }

    /// Re-queues one revised point after its display face or media revision changed.
    pub(crate) fn enqueue_revised(
        &mut self,
        point: &BillboardPoint,
        video_still_times: Option<&OptionalVideoStillTimes>,
        tiers: &mut BillboardTierStore,
    ) {
        self.remove_point(point.image_id, tiers);
        if eligible_for_base_tile(point) {
            let still_secs = video_still_seconds(point, video_still_times);
            let visual_hash = point_visual_hash(point);
            self.push_pending(point, still_secs, visual_hash);
        }
    }

    /// Removes all pending, in-flight, staged, and failed Tier-0 state for
    /// `image_id` (e.g. before a point becomes non-decodable or is revised).
    pub(crate) fn remove_point(&mut self, image_id: usize, tiers: &mut BillboardTierStore) {
        self.pending_meta.remove(&image_id);
        if let Some((cancel, _)) = self.in_flight.remove(&image_id) {
            cancel.cancel();
        }
        tiers.set_base_in_flight(image_id, false);
        self.remove_staged(image_id, tiers);
        tiers.set_base_failed(image_id, false);
        tiers.set_cached_base(image_id, false);
    }

    /// Marks `image_id` as already tiled (e.g. piggybacked from a Hero decode),
    /// removing it from pending and cancelling any redundant in-flight decode.
    pub fn mark_tiled(&mut self, image_id: usize, tiers: &mut BillboardTierStore) {
        self.pending_meta.remove(&image_id);
        if let Some((cancel, _)) = self.in_flight.remove(&image_id) {
            cancel.cancel();
        }
        tiers.set_base_in_flight(image_id, false);
        self.remove_staged(image_id, tiers);
        tiers.set_base_failed(image_id, false);
        tiers.set_cached_base(image_id, false);
    }

    fn worker_guard(&self, meta: &BasePendingMeta, cancel: CancelToken) -> BaseWorkerGuard {
        self.workers_active.fetch_add(1, Ordering::Relaxed);
        BaseWorkerGuard {
            workers: Arc::clone(&self.workers_active),
            completed: self.completed.clone(),
            role: meta.role,
            result: Some(BaseTileWorkResult {
                generation: self.generation,
                image_id: meta.image_id,
                visual_hash: meta.visual_hash,
                from_disk_cache: false,
                tile: None,
                problem: None,
                cancel,
            }),
        }
    }

    /// Dispatches one classifier-selected Base tile decode onto the shared
    /// background worker pool. Returns `true` if a worker was spawned.
    pub(crate) fn dispatch_image_id(
        &mut self,
        image_id: usize,
        use_bc1: bool,
        tiers: &mut BillboardTierStore,
    ) -> bool {
        if self.in_flight.contains_key(&image_id) || tiers.is_staged_base(image_id) {
            return false;
        }
        let Some(meta) = self.pending_meta.remove(&image_id) else {
            return false;
        };
        let cancel = CancelToken::new();
        let worker_meta = meta.clone();
        self.in_flight.insert(image_id, (cancel.clone(), meta));
        tiers.set_base_in_flight(image_id, true);
        let cache = self.cache.clone();
        let guard = self.worker_guard(&worker_meta, cancel.clone());
        spawn_background(move || {
            let tile = decode_single_base_tile(&worker_meta, use_bc1, &cache, &cancel);
            guard.finish(tile);
        });
        true
    }

    /// Uncapped pending Base demand for the shared [`crate::decode_budget::DecodeBudget`].
    pub fn pending_demand(&self) -> usize {
        self.pending_meta.len()
    }

    fn push_pending(&mut self, point: &BillboardPoint, still_secs: Option<f32>, visual_hash: u64) {
        self.push_pending_meta(BasePendingMeta {
            image_id: point.image_id,
            visual_hash,
            face_path: point.display_face_path.clone(),
            role: FileRole::of(point),
            media_rev: point.media_rev,
            video_still_seconds: still_secs,
            source_size: point.source_size,
            tile_face: point.tile.clone(),
        });
    }

    fn push_pending_meta(&mut self, meta: BasePendingMeta) {
        self.pending_meta.entry(meta.image_id).or_insert(meta);
    }

    fn spawn_hydration(&mut self, items: Vec<CacheLookupItem>) {
        if let Some(prev) = self.hydration_cancel.take() {
            prev.cancel();
        }
        let cancel = CancelToken::new();
        self.hydration_cancel = Some(cancel.clone());
        let active_flag = Arc::new(AtomicBool::new(true));
        self.hydration_active = Arc::clone(&active_flag);
        let cache = self.cache.clone();
        let completed = self.completed.clone();
        let generation = self.generation;
        spawn_background(move || {
            let _guard = ActiveFlagGuard(active_flag);
            cache.hydrate_batch_with_misses(
                &items,
                || cancel.is_cancelled(),
                |hit| {
                    while completed.len() >= HYDRATION_QUEUE_HIGH_WATER && !cancel.is_cancelled() {
                        std::thread::sleep(Duration::from_millis(2));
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
                        problem: None,
                        cancel: cancel.clone(),
                    });
                },
                |image_id, visual_hash| {
                    if cancel.is_cancelled() {
                        return;
                    }
                    completed.push(BaseTileWorkResult {
                        generation,
                        image_id,
                        visual_hash,
                        from_disk_cache: true,
                        tile: None,
                        problem: None,
                        cancel: cancel.clone(),
                    });
                },
            );
        });
    }
}

fn eligible_for_base_tile(point: &BillboardPoint) -> bool {
    point.is_decodable() && point.status != PointStatus::Generating
}

pub(crate) fn video_still_seconds(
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

fn decode_single_base_tile(
    meta: &BasePendingMeta,
    use_bc1: bool,
    cache: &TileDiskCache,
    cancel: &CancelToken,
) -> Result<EncodedBaseTile, Option<Box<FileProblem>>> {
    if cancel.is_cancelled() {
        return Err(None);
    }
    if let Some(face) = &meta.tile_face {
        let decoded = crate::kind_tile::render_tile(face);
        return encode_base_tile_from_decoded(&decoded, meta.source_size, use_bc1).ok_or(None);
    }
    let face_path = meta.face_path.as_deref().ok_or(None)?;
    let path = Path::new(face_path);
    let key = tile_cache_key_with_rev(face_path, meta.media_rev, meta.video_still_seconds);
    let stamp = TileStamp::from_path(path, meta.media_rev);

    if use_bc1 {
        if let Some(hit) = cache.get(key, stamp) {
            return Ok(hit);
        }
    }
    if cancel.is_cancelled() {
        return Err(None);
    }

    let broken = |error: anyhow::Error| {
        (!cancel.is_cancelled()).then(|| Box::new(FileProblem::new(&error, path, meta.role)))
    };
    let tile = if let Some(still_seconds) = meta.video_still_seconds {
        let frame = decode_video_still(path, still_seconds, BASE_TILE_SIDE).map_err(broken)?;
        encode_base_tile_from_decoded(&frame, meta.source_size, use_bc1).ok_or(None)?
    } else {
        let source = open_image_dynamic(path).map_err(broken)?;
        if cancel.is_cancelled() {
            return Err(None);
        }
        encode_base_tile_from_dynamic(&source, use_bc1).ok_or(None)?
    };

    if use_bc1 && !cancel.is_cancelled() {
        cache.put(key, stamp, &tile);
    }
    Ok(tile)
}

#[derive(SystemParam)]
pub(crate) struct BaseReceiveSceneContext<'w> {
    scene: Option<Res<'w, ExplorerScene>>,
    point_index: Option<Res<'w, ImagePointIndex>>,
    video_times: OptionalVideoStillTimes<'w>,
    tiers: ResMut<'w, BillboardTierStore>,
    hero_readiness: Option<Res<'w, HeroSurfaceReadinessBridge>>,
}

/// Drains completed Tier-0 tiles (both sequential disk hydration hits and
/// background decodes) into [`BaseBillboardAtlas`] immediately with zero
/// artificial coalescing delay, updating [`BillboardTierStore`] in lockstep.
#[allow(clippy::too_many_arguments)]
pub(crate) fn receive_base_tiles(
    mut loader: ResMut<BaseTileLoader>,
    mut atlas: ResMut<BaseBillboardAtlas>,
    mut bridge: ResMut<BaseAtlasRenderBridge>,
    hero_state: Res<ImageLoadingState>,
    pause_menu: Res<PauseMenuState>,
    catalog: Option<Res<StartMenuState>>,
    mut cloud: ResMut<PointCloud>,
    mut scene_ctx: BaseReceiveSceneContext,
    camera_query: Query<&Transform, With<FlyCamera>>,
    mut chunk_vis: Query<&mut Visibility, With<BaseAtlasChunkEntity>>,
    mut upload_budget: Option<ResMut<FrameUploadBudget>>,
) {
    loader.last_upload_count = 0;
    loader.last_upload_bytes = 0;

    if hero_state.uploads_paused() || hero_state.total_texture_budget_bytes() == 0 {
        if !loader.in_flight.is_empty()
            || !loader.staged_tiles.is_empty()
            || loader.hydration_active.load(Ordering::Acquire)
        {
            loader.cancel_workers_keep_pending(&mut scene_ctx.tiers);
        } else {
            while loader.completed.pop_front().is_some() {}
            scene_ctx.tiers.clear_base_workers();
        }
        return;
    }
    if work_paused(&pause_menu, catalog.as_deref()) {
        return;
    }

    let frame_start = Instant::now();
    let current_gen = loader.generation;

    // Drain completed results immediately so worker slots and cache misses
    // update on the exact frame they arrive.
    while loader.staged_tiles.len() < BASE_ATLAS_MAX_UPLOADS_PER_FRAME
        && frame_start.elapsed() < BASE_RECEIVE_FRAME_BUDGET
    {
        let Some(result) = loader.completed.pop_front() else {
            break;
        };
        let mut fallback_pending = None;
        if !result.from_disk_cache
            && loader
                .in_flight
                .get(&result.image_id)
                .is_some_and(|(c, _)| c.same_work(&result.cancel))
        {
            if let Some((_, meta)) = loader.in_flight.remove(&result.image_id) {
                fallback_pending = Some(meta);
            }
            scene_ctx.tiers.set_base_in_flight(result.image_id, false);
        }
        if result.generation != current_gen || result.cancel.is_cancelled() {
            continue;
        }
        if atlas.visual_hash_of(result.image_id) != Some(result.visual_hash)
            || !scene_ctx.tiers.contains(result.image_id)
        {
            if result.from_disk_cache {
                scene_ctx.tiers.set_cached_base(result.image_id, false);
            }
            continue;
        }
        let Some(tile) = result.tile else {
            if result.from_disk_cache {
                // Stale stamp or CRC miss during hydration: clear the cached
                // hint so background decode workers immediately pick it up.
                scene_ctx.tiers.set_cached_base(result.image_id, false);
            } else {
                loader.pending_meta.remove(&result.image_id);
                if !atlas.has_tile(result.image_id)
                    && !loader.in_flight.contains_key(&result.image_id)
                    && !scene_ctx.tiers.is_staged_base(result.image_id)
                {
                    scene_ctx.tiers.set_base_failed(result.image_id, true);
                    if let Some(problem) = result.problem {
                        loader
                            .problems
                            .push((result.image_id, result.visual_hash, *problem));
                    }
                    scene_ctx.tiers.set_cached_base(result.image_id, false);
                }
            }
            continue;
        };
        if let Some(pending) = loader.pending_meta.remove(&result.image_id) {
            if fallback_pending.is_none() {
                fallback_pending = Some(pending);
            }
        }
        let _ = loader.push_staged(
            StagedBaseTile {
                image_id: result.image_id,
                visual_hash: result.visual_hash,
                fallback_pending,
                tile,
            },
            &mut scene_ctx.tiers,
        );
    }

    if loader.staged_tiles.is_empty() {
        if loader.cache.should_flush(BASE_CACHE_FLUSH_INTERVAL_SECS) {
            loader.cache.flush_async();
        }
        return;
    }

    let cam_pos = camera_query
        .single()
        .map(|t| t.translation)
        .unwrap_or(Vec3::ZERO);
    let atlas_pipeline_ready = scene_ctx
        .hero_readiness
        .as_deref()
        .is_none_or(HeroSurfaceReadinessBridge::atlas_pipeline_ready);
    let mut fallback_budget = FrameUploadBudget::default();
    if upload_budget.is_none() {
        fallback_budget.record_hero(hero_state.last_upload_bytes());
    }
    let frame_budget: &mut FrameUploadBudget = match upload_budget.as_deref_mut() {
        Some(b) => b,
        None => &mut fallback_budget,
    };
    let mut uploaded = 0usize;
    let mut uploaded_bytes = 0usize;

    while uploaded < BASE_ATLAS_MAX_UPLOADS_PER_FRAME
        && frame_start.elapsed() < BASE_RECEIVE_FRAME_BUDGET
    {
        let Some(next_bytes) = loader.staged_tiles.front().map(|s| s.tile.mips.len()) else {
            break;
        };
        if !frame_budget.can_upload_base(next_bytes) {
            frame_budget.note_base_blocked();
            break;
        }
        let Some(staged) = loader.pop_staged(&mut scene_ctx.tiers) else {
            break;
        };
        let StagedBaseTile {
            image_id,
            visual_hash,
            fallback_pending,
            tile,
        } = staged;
        if atlas.visual_hash_of(image_id) != Some(visual_hash) {
            scene_ctx.tiers.set_cached_base(image_id, false);
            continue;
        }
        let bytes = tile.mips.len();
        let victim_hint = loader.preferred_eviction_victim;
        let evicted = atlas.install_tile_with_victim(
            image_id,
            tile,
            &mut bridge,
            Some(&mut chunk_vis),
            cam_pos,
            victim_hint,
            &mut scene_ctx.tiers,
        );
        // Only consume `preferred_eviction_victim` when Base actually evicted
        // it so a same-frame `Mid -> Base` piggyback can still use it!
        if evicted.is_some() && evicted == loader.preferred_eviction_victim {
            loader.preferred_eviction_victim = None;
        }
        if atlas.has_tile(image_id) {
            loader.pending_meta.remove(&image_id);
            if hero_state.is_drawable(image_id) {
                atlas.set_hidden_by_hero(image_id, true);
            } else if atlas_pipeline_ready {
                cloud.set_point_visible(image_id, false);
            }
            uploaded += 1;
            uploaded_bytes += bytes;
            frame_budget.record_base(bytes);
        } else {
            scene_ctx.tiers.set_cached_base(image_id, false);
            if let Some(meta) = fallback_pending {
                loader.push_pending_meta(meta);
            }
        }
        if let Some(victim_id) = evicted {
            if !hero_state.is_drawable(victim_id) && !atlas.has_any_tile(victim_id) {
                cloud.set_point_visible(victim_id, true);
            }
            if let (Some(scene), Some(index)) =
                (scene_ctx.scene.as_deref(), scene_ctx.point_index.as_deref())
            {
                if let Some(slot) = index.get(victim_id) {
                    if let Some(victim_point) = scene.image_points.get(slot) {
                        loader.enqueue_point(
                            victim_point,
                            Some(&scene_ctx.video_times),
                            &mut scene_ctx.tiers,
                        );
                    }
                }
            }
        }
    }

    loader.last_upload_count = uploaded;
    loader.last_upload_bytes = uploaded_bytes;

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
    use crate::media_decode::encode_base_tile_from_rgba;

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

    fn test_encoded_tile() -> EncodedBaseTile {
        let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([90, 140, 200, 255]));
        encode_base_tile_from_rgba(img.as_raw(), 16, 16, UVec2::splat(256), true)
    }

    #[test]
    fn ram_only_loader_tracks_pending_and_mark_tiled() {
        let mut loader = BaseTileLoader::in_memory(4);
        assert!(!loader.cache_stats().enabled);
        let atlas = BaseBillboardAtlas::default();
        let mut tiers = BillboardTierStore::default();
        let points = vec![
            sample_point(1, Vec3::Z * 5.0),
            sample_point(2, Vec3::Z * 10.0),
        ];
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        loader.reset_for_points(&points, None, &atlas, 4, true, false, &mut tiers);
        assert_eq!(loader.pending_count(), 2);
        assert!(loader.workers_idle());

        loader.mark_tiled(1, &mut tiers);
        assert_eq!(loader.pending_count(), 1);
        loader.cancel_all(&mut tiers);
        assert_eq!(loader.pending_count(), 0);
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
        let mut tiers = BillboardTierStore::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();

        let points: Vec<BillboardPoint> = (0..4)
            .map(|id| sample_point(id, Vec3::new(id as f32, 0.0, -5.0)))
            .collect();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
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
                &mut tiers,
            );
        }

        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&points, None, &atlas, 4, true, false, &mut tiers);
        assert_eq!(loader.pending_count(), 4);

        let meta0 = loader.pending_meta.remove(&0).expect("pending 0");
        loader.in_flight.insert(0, (CancelToken::new(), meta0));
        tiers.set_base_in_flight(0, true);
        assert_eq!(loader.pending_count(), 3);
        loader.cancel_workers_keep_pending(&mut tiers);
        assert_eq!(loader.in_flight_count(), 0);
        assert_eq!(
            loader.pending_count(),
            4,
            "yield must preserve pending items and return cancelled in-flight items to pending"
        );

        atlas.install_tile(
            0,
            test_encoded_tile(),
            &mut bridge,
            None,
            Vec3::ZERO,
            &mut tiers,
        );
        atlas.install_tile(
            1,
            test_encoded_tile(),
            &mut bridge,
            None,
            Vec3::ZERO,
            &mut tiers,
        );
        loader.mark_tiled(0, &mut tiers);
        loader.mark_tiled(1, &mut tiers);
        assert_eq!(loader.pending_count(), 2);

        let (evicted, _) = atlas.enforce_budget(0, &mut bridge, &mut materials, None, &mut tiers);
        assert_eq!(evicted.len(), 2);
        let (_, grew) = atlas.enforce_budget(budget, &mut bridge, &mut materials, None, &mut tiers);
        assert!(grew);
        loader.requeue_missing(&points, None, &atlas, &mut tiers);
        assert_eq!(loader.pending_count(), 4);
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
        let mut tiers = BillboardTierStore::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();

        let mut p1 = sample_point(1, Vec3::new(0.0, 0.0, -5.0));
        tiers.rebuild_for_points(&[p1.clone()], false, |_| 4 * 1024 * 1024);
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
                &mut tiers,
            );
        }
        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&[p1.clone()], None, &atlas, 4, true, false, &mut tiers);
        let old_hash = point_visual_hash(&p1);
        let current_gen = loader.generation;

        p1.media_rev = 1;
        atlas.invalidate_tile(1, &p1, None, &mut tiers);
        loader.enqueue_revised(&p1, None, &mut tiers);
        loader.completed.push(BaseTileWorkResult {
            generation: current_gen,
            image_id: 1,
            visual_hash: old_hash,
            from_disk_cache: true,
            tile: Some(test_encoded_tile()),
            problem: None,
            cancel: CancelToken::new(),
        });

        let mut app = App::new();
        app.insert_resource(loader)
            .insert_resource(atlas)
            .insert_resource(bridge)
            .insert_resource(tiers)
            .insert_resource(ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 2, 0))
            .insert_resource(PauseMenuState::default())
            .insert_resource(PointCloud::default())
            .add_systems(Update, receive_base_tiles);
        app.update();

        let atlas = app.world().resource::<BaseBillboardAtlas>();
        let loader = app.world().resource::<BaseTileLoader>();
        assert!(!atlas.has_tile(1));
        assert_eq!(loader.pending_count(), 1);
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
        assert!(loader.hydration_active.load(Ordering::Acquire));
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
        let mut tiers = BillboardTierStore::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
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
                &mut tiers,
            );
        }

        let mut loader = BaseTileLoader::with_cache(cache);
        let indexed = loader.reset_for_points(&points, None, &atlas, 4, false, true, &mut tiers);
        assert!(indexed.is_empty());
        assert_eq!(loader.pending_count(), 4);
        assert!(loader.hydration_cancel.is_none());
        assert!(loader.workers_idle());

        let _ = atlas.enforce_budget(0, &mut bridge, &mut materials, None, &mut tiers);
        assert_eq!(atlas.tile_capacity(), 0);
        let indexed = loader.reset_for_points(&points, None, &atlas, 4, false, false, &mut tiers);
        assert!(indexed.is_empty());
        assert_eq!(loader.pending_count(), 4);
        assert!(loader.hydration_cancel.is_none());
        assert!(loader.workers_idle());

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn cancelled_worker_pushing_after_cancel_all_does_not_block_workers_idle() {
        let mut loader = BaseTileLoader::in_memory(2);
        let mut tiers = BillboardTierStore::default();
        let stale_queue = loader.completed.clone();
        let stale_gen = loader.generation;
        loader.cancel_all(&mut tiers);

        stale_queue.push(BaseTileWorkResult {
            generation: stale_gen,
            image_id: 99,
            visual_hash: 0,
            from_disk_cache: false,
            tile: None,
            problem: None,
            cancel: CancelToken::new(),
        });
        assert!(loader.workers_idle());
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
        let mut tiers = BillboardTierStore::default();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();

        let mut points = vec![
            sample_point(1, Vec3::new(0.0, 0.0, -50.0)),
            sample_point(2, Vec3::new(0.0, 0.0, -60.0)),
        ];
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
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
                &mut tiers,
            );
        }
        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&points, None, &atlas, 4, true, false, &mut tiers);
        assert!(loader.seeded_for_atlas());
        assert_eq!(tiers.base_failed_revision(), 0);

        let hash2 = point_visual_hash(&points[1]);
        loader.push_completed_failure_for_test(2, hash2);

        let hash1 = point_visual_hash(&points[0]);
        let mut mismatched = test_encoded_tile();
        mismatched.bc1 = false;
        loader.completed.push(BaseTileWorkResult {
            generation: loader.generation,
            image_id: 1,
            visual_hash: hash1,
            from_disk_cache: false,
            tile: Some(mismatched),
            problem: None,
            cancel: CancelToken::new(),
        });

        let mut app = App::new();
        app.insert_resource(loader)
            .insert_resource(atlas)
            .insert_resource(bridge)
            .insert_resource(tiers)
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
            let tiers = app.world().resource::<BillboardTierStore>();
            assert!(loader.seeded_for_atlas());
            assert!(tiers.is_base_failed(2));
            assert_eq!(tiers.base_failed_revision(), 1);
            assert!(!loader.is_tracked(2));
            assert!(!atlas.has_tile(1));
            assert!(loader.is_tracked(1) && !tiers.is_base_failed(1));
        }

        // Duplicate failure must not bump base_failed_revision again.
        app.world()
            .resource::<BaseTileLoader>()
            .push_completed_failure_for_test(2, hash2);
        app.update();
        assert_eq!(
            app.world()
                .resource::<BillboardTierStore>()
                .base_failed_revision(),
            1
        );

        // enqueue_revised clears ST_BASE_FAILED and re-tracks the revised point.
        points[1].media_rev = 1;
        app.world_mut()
            .resource_scope(|world, mut tiers: Mut<BillboardTierStore>| {
                world
                    .resource_mut::<BaseBillboardAtlas>()
                    .invalidate_tile(2, &points[1], None, &mut tiers);
                let mut loader = world.resource_mut::<BaseTileLoader>();
                loader.enqueue_revised(&points[1], None, &mut tiers);
                assert!(!tiers.is_base_failed(2));
                assert!(loader.is_tracked(2));
            });

        // Failing again bumps base_failed_revision to 2; requeue_missing clears it.
        let revised_hash2 = point_visual_hash(&points[1]);
        app.world()
            .resource::<BaseTileLoader>()
            .push_completed_failure_for_test(2, revised_hash2);
        app.update();
        assert_eq!(
            app.world()
                .resource::<BillboardTierStore>()
                .base_failed_revision(),
            2
        );

        app.world_mut()
            .resource_scope(|world, mut tiers: Mut<BillboardTierStore>| {
                world.resource_scope(|world, mut loader: Mut<BaseTileLoader>| {
                    let atlas = world.resource::<BaseBillboardAtlas>();
                    loader.requeue_missing(&points, None, atlas, &mut tiers);
                    assert_eq!(tiers.base_failed_count(), 0);
                    assert!(loader.is_tracked(2));
                });
            });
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
        let mut tiers = BillboardTierStore::default();
        let points = vec![sample_point(1, Vec3::NEG_Z * 5.0)];
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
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
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        let mut loader = BaseTileLoader::in_memory(4);
        assert!(loader.push_staged(
            StagedBaseTile {
                image_id: 1,
                visual_hash: point_visual_hash(&points[0]),
                fallback_pending: None,
                tile: sample_tile(),
            },
            &mut tiers,
        ));
        loader.requeue_missing(&points, None, &atlas, &mut tiers);
        assert_eq!(loader.pending_count(), 0);
        assert!(loader.is_tracked(1));
        assert!(tiers.is_staged_base(1));
    }

    #[test]
    fn decode_backlog_tracks_cold_fill_and_settles_on_yield_or_full_atlas() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            crate::media_decode::BillboardTextureEncoding {
                format: crate::media_decode::BillboardTextureFormat::Bc7,
                max_texture_side: 256,
            },
            1,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let points: Vec<BillboardPoint> = (0..6)
            .map(|id| sample_point(id, Vec3::new(0.0, 0.0, -(id as f32 + 1.0) * 10.0)))
            .collect();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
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
                &mut tiers,
            );
        }
        queue.apply(&mut world);
        assert_eq!(atlas.tile_capacity(), 4);

        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&points, None, &atlas, 4, false, false, &mut tiers);
        assert_eq!(loader.decode_backlog(&atlas, false, 64 * 1024 * 1024), 4);
        assert_eq!(loader.decode_backlog(&atlas, true, 64 * 1024 * 1024), 0);

        for id in 0..4 {
            atlas.install_tile(id, sample_tile(), &mut bridge, None, Vec3::ZERO, &mut tiers);
            loader.mark_tiled(id, &mut tiers);
        }
        assert_eq!(loader.decode_backlog(&atlas, false, 64 * 1024 * 1024), 0);

        // When untiled points remain in `pending_meta` with free atlas slots
        // (e.g. beyond ViewBounds), trusting `Some(0)` from the classifier lets
        // the backlog settle to 0 instead of sticking forever.
        loader.reset_for_points(&points, None, &atlas, 4, false, false, &mut tiers);
        loader.set_frame_classification_hints(None, Some(0));
        assert_eq!(loader.decode_backlog(&atlas, false, 64 * 1024 * 1024), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_tile_given_up_part_way_is_not_the_files_fault() {
        let folder = crate::ffmpeg_pipe::test_support::TempDirGuard::new("tile_given_up");
        let cancel = CancelToken::new();
        let _ffmpeg = crate::media_decode::ffmpeg_cancelled_part_way(folder.path(), &cancel);
        let path = folder.path().join("clip.mp4");
        std::fs::write(&path, b"a video").unwrap();
        let meta = BasePendingMeta {
            image_id: 1,
            visual_hash: 1,
            face_path: Some(path.to_string_lossy().into()),
            role: FileRole::Video,
            media_rev: 0,
            video_still_seconds: Some(0.0),
            source_size: None,
            tile_face: None,
        };
        let cache = TileDiskCache::in_memory_disabled();
        let tile = decode_single_base_tile(&meta, false, &cache, &cancel);
        assert!(matches!(tile, Err(None)));
    }

    #[test]
    fn a_decode_that_panics_still_hands_in_a_result() {
        let loader = BaseTileLoader::in_memory(2);
        let meta = BasePendingMeta {
            image_id: 1,
            visual_hash: 7,
            face_path: None,
            role: FileRole::Image,
            media_rev: 0,
            video_still_seconds: None,
            source_size: None,
            tile_face: None,
        };
        let guard = loader.worker_guard(&meta, CancelToken::new());
        assert!(!loader.workers_idle());
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = guard;
            panic!("simulated decoder panic");
        }));
        assert!(unwound.is_err());
        let results = loader.completed.drain();
        assert!(loader.workers_idle());
        let [result] = &results[..] else {
            panic!("one result, not {}", results.len());
        };
        assert_eq!((result.image_id, result.visual_hash), (1, 7));
        let crash = FileProblem::decoder_crash(FileRole::Image);
        assert!(result.tile.is_none() && result.problem.as_deref() == Some(&crash));
    }

    #[test]
    fn a_problem_does_not_reach_the_next_catalog() {
        let mut loader = BaseTileLoader::in_memory(2);
        let problem = FileProblem::decoder_crash(FileRole::Image);
        loader.problems.push((1, 0, problem));
        loader.cancel_all(&mut BillboardTierStore::default());
        assert!(loader.take_problems().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn decode_single_base_tile_times_out_and_cleans_up_hanging_video() {
        use crate::ffmpeg_pipe::test_support::{
            assert_single_pid_reaped, run_with_watchdog, write_hanging_stand_in, TempDirGuard,
        };
        use crate::media_decode::VideoStillFfmpegGuard;

        let dir_guard = TempDirGuard::new("spatial_viewer_base_tile_hang");
        let dir = dir_guard.path();

        let pid_file = dir.join("pids.txt");
        let (script, _cleanup) = write_hanging_stand_in(dir, &pid_file);
        let _ffmpeg_guard = VideoStillFfmpegGuard::new(&script, Duration::from_millis(750));

        let video_path = dir.join("hang_base.mp4");
        std::fs::write(&video_path, b"synthetic video").unwrap();
        let meta = BasePendingMeta {
            image_id: 1,
            visual_hash: 1,
            face_path: Some(video_path.to_string_lossy().into()),
            role: FileRole::Video,
            media_rev: 0,
            video_still_seconds: Some(1.0),
            source_size: Some(UVec2::new(128, 128)),
            tile_face: None,
        };

        let started = Instant::now();
        let tile = run_with_watchdog(
            Duration::from_secs(10),
            "decode_single_base_tile hanging video",
            move || {
                let cache = TileDiskCache::in_memory_disabled();
                let cancel = CancelToken::new();
                decode_single_base_tile(&meta, false, &cache, &cancel)
            },
        );
        assert!(matches!(tile, Err(Some(_))), "the file is to blame");
        assert!(started.elapsed() < Duration::from_secs(4));
        assert_single_pid_reaped(&pid_file, "base tile loader");
    }
}
