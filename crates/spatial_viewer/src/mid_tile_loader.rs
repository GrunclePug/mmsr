//! Data-oriented Tier-1 Mid (`512x512` BC7 / RGBA8) tile worker lane.
//!
//! Strictly VRAM-resident (zero disk cache, zero scattered thumbnail files) and
//! driven directly by [`crate::tier_classifier::BillboardTierStore`] via the
//! unified per-frame scheduler:
//! - Background decode workers run on the shared [`crate::decode_budget::DecodeBudget`]
//!   and `AsyncComputeTaskPool` alongside Tier-0 Base and Hero workers.
//! - Normal Mid decodes optionally piggyback a Tier-0 Base tile from the exact
//!   same decoded [`image::DynamicImage`] (or video poster frame) via the
//!   canonical Base encoder so neither file I/O nor decoding is ever repeated.
//! - Post-Hero `Hero -> Mid` piggybacks push into the same completed queue after
//!   the Hero surface has already been delivered, installing only into free or
//!   hidden-behind-Hero Mid slots without ever evicting a visible Mid tile.

use std::{
    collections::{HashMap, VecDeque},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use bevy::{ecs::system::SystemParam, prelude::*, window::PrimaryWindow};
use spatial_api::PointStatus;
use spatial_viewer_ui::{PauseMenuState, PauseScreen, StartMenuState};

use crate::{
    background_work::{spawn_background, CancelToken, CompletedWork},
    base_atlas::{
        point_visual_hash, BaseAtlasChunkEntity, BaseAtlasRenderBridge, BaseBillboardAtlas,
        BaseBillboardMaterial, MidInstallOutcome,
    },
    base_tile_loader::{video_still_seconds, BaseTileLoader},
    folders::BillboardHover,
    image_loading::{
        camera_focal_length_px, scheduling_view, BillboardPoint, BillboardWorldSize,
        FrameUploadBudget, HeroSurfaceReadinessBridge, ImageLoadingState,
    },
    manual_spacing::ImagePointIndex,
    media_decode::{
        decode_video_still, encode_mid_and_optional_base_tile_from_decoded_cancellable,
        encode_mid_and_optional_base_tile_from_dynamic_cancellable, open_image_dynamic,
        EncodedBaseTile, EncodedMidTile, BASE_TILE_SIDE, MID_TILE_SIDE,
    },
    point_cloud::{PointCloud, ViewBounds},
    tier_classifier::{BillboardTierStore, CameraMotionTracker, ClassifierView},
    tile_cache::{tile_cache_key_with_rev, TileDiskCache, TileStamp},
    video_controls::OptionalVideoStillTimes,
    ExplorerScene, FlyCamera, NavigationSettings,
};

const MID_RECEIVE_FRAME_BUDGET: Duration = Duration::from_millis(3);
const MID_ATLAS_MAX_UPLOADS_PER_FRAME: usize = 16;

struct WorkerCountGuard(Arc<AtomicUsize>);

impl Drop for WorkerCountGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

#[derive(Clone)]
struct MidPendingMeta {
    image_id: usize,
    visual_hash: u64,
    face_path: Option<Arc<str>>,
    media_rev: u64,
    video_still_seconds: Option<f32>,
    source_size: Option<UVec2>,
    scale: f32,
}

pub(crate) struct MidTileWorkResult {
    pub(crate) generation: u64,
    pub(crate) image_id: usize,
    pub(crate) visual_hash: u64,
    pub(crate) from_hero_piggyback: bool,
    pub(crate) tile: Option<EncodedMidTile>,
    pub(crate) piggyback_base: Option<EncodedBaseTile>,
    pub(crate) cancel: CancelToken,
}

struct StagedMidTile {
    image_id: usize,
    visual_hash: u64,
    from_hero_piggyback: bool,
    fallback_pending: Option<MidPendingMeta>,
    tile: EncodedMidTile,
    piggyback_base: Option<EncodedBaseTile>,
}

/// Main-world DOP resource executing Tier-1 Mid (`512x512`) background decode
/// jobs selected by [`BillboardTierStore`]. Strictly VRAM-only with zero disk
/// cache.
#[derive(Resource)]
pub struct MidTileLoader {
    pending_meta: HashMap<usize, MidPendingMeta>,
    in_flight: HashMap<usize, (CancelToken, MidPendingMeta)>,
    completed: CompletedWork<MidTileWorkResult>,
    staged_tiles: VecDeque<StagedMidTile>,
    workers_active: Arc<AtomicUsize>,
    generation: u64,
    last_upload_count: usize,
    last_upload_bytes: usize,
    preferred_eviction_victim: Option<usize>,
    preferred_eviction_victim_hidden_by_hero: bool,
    last_mid_replace_floor: f32,
    last_schedulable_mid: Option<usize>,
}

impl Default for MidTileLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl MidTileLoader {
    pub fn new() -> Self {
        Self {
            pending_meta: HashMap::new(),
            in_flight: HashMap::new(),
            completed: CompletedWork::default(),
            staged_tiles: VecDeque::new(),
            workers_active: Arc::new(AtomicUsize::new(0)),
            generation: 0,
            last_upload_count: 0,
            last_upload_bytes: 0,
            preferred_eviction_victim: None,
            preferred_eviction_victim_hidden_by_hero: false,
            last_mid_replace_floor: 0.0,
            last_schedulable_mid: None,
        }
    }

    pub(crate) fn completed_sender(&self) -> CompletedWork<MidTileWorkResult> {
        self.completed.clone()
    }

    pub(crate) fn workers_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.workers_active)
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn last_upload_count(&self) -> usize {
        self.last_upload_count
    }

    pub fn last_upload_bytes(&self) -> usize {
        self.last_upload_bytes
    }

    pub(crate) fn has_pending_upload_work(&self) -> bool {
        !self.staged_tiles.is_empty() || !self.completed.is_empty()
    }

    pub fn pending_demand(&self) -> usize {
        self.pending_meta.len()
    }

    #[cfg(test)]
    pub fn pending_count(&self) -> usize {
        self.pending_meta.len()
    }

    pub fn workers_idle(&self) -> bool {
        self.in_flight.is_empty()
            && self.workers_active.load(Ordering::Acquire) == 0
            && self.completed.is_empty()
            && self.staged_tiles.is_empty()
    }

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
    pub(crate) fn staged_queue_contains(&self, image_id: usize) -> bool {
        self.staged_tiles.iter().any(|s| s.image_id == image_id)
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn staged_queue_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.staged_tiles.iter().map(|s| s.image_id)
    }

    pub(crate) fn set_frame_classification_hints(
        &mut self,
        preferred_victim: Option<usize>,
        replace_floor: f32,
        victim_hidden_by_hero: bool,
        schedulable_mid: Option<usize>,
    ) {
        self.preferred_eviction_victim = preferred_victim;
        self.last_mid_replace_floor = replace_floor;
        self.preferred_eviction_victim_hidden_by_hero = victim_hidden_by_hero;
        self.last_schedulable_mid = schedulable_mid;
    }

    #[cfg(test)]
    pub(crate) fn push_completed_for_test(
        &self,
        image_id: usize,
        visual_hash: u64,
        from_hero_piggyback: bool,
        tile: Option<EncodedMidTile>,
        piggyback_base: Option<EncodedBaseTile>,
    ) {
        self.completed.push(MidTileWorkResult {
            generation: self.generation,
            image_id,
            visual_hash,
            from_hero_piggyback,
            tile,
            piggyback_base,
            cancel: CancelToken::new(),
        });
    }

    #[cfg(test)]
    pub(crate) fn mock_dispatch_image_id(
        &mut self,
        image_id: usize,
        tiers: &mut BillboardTierStore,
        tile: Option<EncodedMidTile>,
        piggyback_base: Option<EncodedBaseTile>,
    ) -> bool {
        if self.in_flight.contains_key(&image_id) || tiers.is_staged_mid(image_id) {
            return false;
        }
        let Some(meta) = self.pending_meta.remove(&image_id) else {
            return false;
        };
        let cancel = CancelToken::new();
        let visual_hash = meta.visual_hash;
        self.in_flight.insert(image_id, (cancel.clone(), meta));
        tiers.set_mid_in_flight(image_id, true);
        self.completed.push(MidTileWorkResult {
            generation: self.generation,
            image_id,
            visual_hash,
            from_hero_piggyback: false,
            tile,
            piggyback_base,
            cancel,
        });
        true
    }

    /// Outstanding Tier-1 Mid work for session viewport backlog reporting.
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
            .saturating_add(self.staged_tiles.len());
        let mid_cap = atlas.mid_max_tile_capacity();
        let free_slots = mid_cap.saturating_sub(atlas.mid_resident_tile_count());
        let pending =
            if !uploads_paused && total_budget_bytes > 0 && atlas.is_active() && mid_cap > 0 {
                self.last_schedulable_mid
                    .unwrap_or_else(|| self.pending_meta.len().min(free_slots))
            } else {
                0
            };
        u32::try_from(active.saturating_add(pending)).unwrap_or(u32::MAX)
    }

    fn push_staged(&mut self, item: StagedMidTile, tiers: &mut BillboardTierStore) -> bool {
        if !tiers.contains(item.image_id) {
            return false;
        }
        if tiers.is_staged_mid(item.image_id) {
            if let Some(existing) = self
                .staged_tiles
                .iter_mut()
                .find(|s| s.image_id == item.image_id)
            {
                if !item.from_hero_piggyback {
                    // Normal Mid completion upgrades a staged Hero piggyback:
                    // lift piggyback-only constraints, preserve retry metadata,
                    // and keep any Base piggyback payload.
                    existing.from_hero_piggyback = false;
                    existing.visual_hash = item.visual_hash;
                    existing.tile = item.tile;
                    if item.piggyback_base.is_some() {
                        existing.piggyback_base = item.piggyback_base;
                    }
                }
                if existing.fallback_pending.is_none() {
                    existing.fallback_pending = item.fallback_pending;
                }
            }
            return false;
        }
        tiers.set_staged_mid(item.image_id, true);
        self.staged_tiles.push_back(item);
        true
    }

    fn pop_staged(&mut self, tiers: &mut BillboardTierStore) -> Option<StagedMidTile> {
        let item = self.staged_tiles.pop_front()?;
        tiers.set_staged_mid(item.image_id, false);
        Some(item)
    }

    fn clear_staged(&mut self, tiers: &mut BillboardTierStore) {
        for item in self.staged_tiles.drain(..) {
            tiers.set_staged_mid(item.image_id, false);
        }
    }

    fn remove_staged(&mut self, image_id: usize, tiers: &mut BillboardTierStore) {
        tiers.set_staged_mid(image_id, false);
        if !self.staged_tiles.is_empty() {
            self.staged_tiles.retain(|item| item.image_id != image_id);
        }
    }

    fn drain_staged_to_pending(&mut self, tiers: &mut BillboardTierStore) {
        let staged: Vec<StagedMidTile> = self.staged_tiles.drain(..).collect();
        for item in staged {
            tiers.set_staged_mid(item.image_id, false);
            if let Some(meta) = item.fallback_pending {
                self.push_pending_meta(meta);
            }
        }
    }

    pub fn cancel_all(&mut self, tiers: &mut BillboardTierStore) {
        self.generation = self.generation.wrapping_add(1);
        for (cancel, _) in self.in_flight.values() {
            cancel.cancel();
        }
        self.in_flight.clear();
        self.completed = CompletedWork::default();
        self.clear_staged(tiers);
        self.pending_meta.clear();
        tiers.clear_mid_workers();
        tiers.clear_mid_failures();
        self.preferred_eviction_victim = None;
        self.preferred_eviction_victim_hidden_by_hero = false;
        self.last_mid_replace_floor = 0.0;
        self.last_schedulable_mid = None;
    }

    /// Cancels active workers and staged tiles (e.g. on GPU yield or Mid
    /// disable) while returning cancelled in-flight/staged items to pending so
    /// re-enabling Mid resumes cleanly.
    pub fn cancel_workers_keep_pending(&mut self, tiers: &mut BillboardTierStore) {
        self.generation = self.generation.wrapping_add(1);
        let cancelled: Vec<MidPendingMeta> = self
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
        tiers.clear_mid_workers();
        self.preferred_eviction_victim = None;
        self.preferred_eviction_victim_hidden_by_hero = false;
        self.last_mid_replace_floor = 0.0;
        self.last_schedulable_mid = None;
    }

    /// Cooperatively cancels a single in-flight Mid job (e.g. when hovered Hero
    /// preempts it or when Hero commits), restoring its pending metadata so
    /// future Hero eviction can still decode Mid if needed.
    pub(crate) fn cancel_in_flight_keep_pending(
        &mut self,
        image_id: usize,
        tiers: &mut BillboardTierStore,
    ) -> bool {
        let Some((cancel, meta)) = self.in_flight.remove(&image_id) else {
            return false;
        };
        cancel.cancel();
        tiers.set_mid_in_flight(image_id, false);
        self.push_pending_meta(meta);
        true
    }

    /// Cancels in-flight Mid workers whose points are now beyond `bounds`,
    /// freeing their worker slots immediately and keeping metadata pending.
    pub(crate) fn cancel_unreachable(
        &mut self,
        camera_pos: Vec3,
        bounds: &ViewBounds,
        tiers: &mut BillboardTierStore,
    ) -> usize {
        if self.in_flight.is_empty() {
            return 0;
        }
        let unreachable: Vec<usize> = self
            .in_flight
            .iter()
            .filter_map(|(&id, (_, meta))| {
                let pos = tiers.position_of(id)?;
                bounds.is_beyond(camera_pos, pos, meta.scale).then_some(id)
            })
            .collect();
        for id in &unreachable {
            self.cancel_in_flight_keep_pending(*id, tiers);
        }
        unreachable.len()
    }

    pub(crate) fn reset_for_points(
        &mut self,
        points: &[BillboardPoint],
        video_still_times: Option<&OptionalVideoStillTimes>,
        atlas: &BaseBillboardAtlas,
        tiers: &mut BillboardTierStore,
    ) {
        self.cancel_all(tiers);
        if !atlas.is_active() {
            return;
        }
        for point in points {
            if !eligible_for_mid_tile(point) || atlas.has_mid_tile(point.image_id) {
                continue;
            }
            let still_secs = video_still_seconds(point, video_still_times);
            let visual_hash = point_visual_hash(point);
            self.push_pending(point, still_secs, visual_hash);
        }
    }

    pub(crate) fn requeue_missing(
        &mut self,
        points: &[BillboardPoint],
        video_still_times: Option<&OptionalVideoStillTimes>,
        atlas: &BaseBillboardAtlas,
        tiers: &mut BillboardTierStore,
    ) {
        if !atlas.is_active() || atlas.mid_max_tile_capacity() == 0 {
            return;
        }
        for point in points {
            if !eligible_for_mid_tile(point) || atlas.has_mid_tile(point.image_id) {
                continue;
            }
            if !self.in_flight.contains_key(&point.image_id) && !tiers.is_staged_mid(point.image_id)
            {
                let still_secs = video_still_seconds(point, video_still_times);
                let visual_hash = point_visual_hash(point);
                self.push_pending(point, still_secs, visual_hash);
            }
        }
        tiers.clear_mid_failures();
        self.last_schedulable_mid = None;
    }

    pub(crate) fn enqueue_point(
        &mut self,
        point: &BillboardPoint,
        video_still_times: Option<&OptionalVideoStillTimes>,
        tiers: &mut BillboardTierStore,
    ) {
        if !eligible_for_mid_tile(point)
            || self.pending_meta.contains_key(&point.image_id)
            || self.in_flight.contains_key(&point.image_id)
            || tiers.is_staged_mid(point.image_id)
        {
            return;
        }
        tiers.set_mid_failed(point.image_id, false);
        let still_secs = video_still_seconds(point, video_still_times);
        let visual_hash = point_visual_hash(point);
        self.push_pending(point, still_secs, visual_hash);
    }

    pub(crate) fn enqueue_revised(
        &mut self,
        point: &BillboardPoint,
        video_still_times: Option<&OptionalVideoStillTimes>,
        tiers: &mut BillboardTierStore,
    ) {
        self.remove_point(point.image_id, tiers);
        if eligible_for_mid_tile(point) {
            let still_secs = video_still_seconds(point, video_still_times);
            let visual_hash = point_visual_hash(point);
            self.push_pending(point, still_secs, visual_hash);
        }
    }

    pub(crate) fn remove_point(&mut self, image_id: usize, tiers: &mut BillboardTierStore) {
        self.pending_meta.remove(&image_id);
        if let Some((cancel, _)) = self.in_flight.remove(&image_id) {
            cancel.cancel();
        }
        tiers.set_mid_in_flight(image_id, false);
        self.remove_staged(image_id, tiers);
        tiers.set_mid_failed(image_id, false);
    }

    /// Dispatches one classifier-selected Tier-1 Mid decode onto the shared
    /// background worker pool, optionally piggybacking a Tier-0 Base tile from
    /// the exact same decoded image.
    pub(crate) fn dispatch_image_id(
        &mut self,
        image_id: usize,
        use_bc7: bool,
        piggyback_base_bc1: Option<bool>,
        base_cache: Option<TileDiskCache>,
        tiers: &mut BillboardTierStore,
    ) -> bool {
        if self.in_flight.contains_key(&image_id) || tiers.is_staged_mid(image_id) {
            return false;
        }
        let Some(meta) = self.pending_meta.remove(&image_id) else {
            return false;
        };
        let cancel = CancelToken::new();
        let worker_meta = meta.clone();
        self.in_flight.insert(image_id, (cancel.clone(), meta));
        tiers.set_mid_in_flight(image_id, true);
        let completed = self.completed.clone();
        let workers = Arc::clone(&self.workers_active);
        let generation = self.generation;
        workers.fetch_add(1, Ordering::Relaxed);
        spawn_background(move || {
            let _worker_guard = WorkerCountGuard(workers);
            let (tile, piggyback_base) = decode_single_mid_tile(
                &worker_meta,
                use_bc7,
                piggyback_base_bc1,
                base_cache.as_ref(),
                &cancel,
            );
            completed.push(MidTileWorkResult {
                generation,
                image_id: worker_meta.image_id,
                visual_hash: worker_meta.visual_hash,
                from_hero_piggyback: false,
                tile,
                piggyback_base,
                cancel,
            });
        });
        true
    }

    fn push_pending(&mut self, point: &BillboardPoint, still_secs: Option<f32>, visual_hash: u64) {
        self.push_pending_meta(MidPendingMeta {
            image_id: point.image_id,
            visual_hash,
            face_path: point.display_face_path.clone(),
            media_rev: point.media_rev,
            video_still_seconds: still_secs,
            source_size: point.source_size,
            scale: point.scale,
        });
    }

    fn push_pending_meta(&mut self, meta: MidPendingMeta) {
        self.pending_meta.entry(meta.image_id).or_insert(meta);
    }
}

pub(crate) fn eligible_for_mid_tile(point: &BillboardPoint) -> bool {
    if !point.is_decodable() || point.status == PointStatus::Generating || point.tile.is_some() {
        return false;
    }
    if let Some(size) = point.source_size.filter(|s| s.x > 0 && s.y > 0) {
        if size.x.max(size.y) <= BASE_TILE_SIDE {
            return false;
        }
    }
    true
}

fn work_paused(menu: &PauseMenuState, catalog: Option<&StartMenuState>) -> bool {
    menu.paused
        && !(menu.screen == PauseScreen::CatalogOptions
            && catalog.is_some_and(|catalog| catalog.loading))
}

fn decode_single_mid_tile(
    meta: &MidPendingMeta,
    use_bc7: bool,
    piggyback_base_bc1: Option<bool>,
    base_cache: Option<&TileDiskCache>,
    cancel: &CancelToken,
) -> (Option<EncodedMidTile>, Option<EncodedBaseTile>) {
    if cancel.is_cancelled() {
        return (None, None);
    }
    let Some(face_path) = meta.face_path.as_deref() else {
        return (None, None);
    };
    let path = Path::new(face_path);

    let (mid_tile, base_tile) = if let Some(still_seconds) = meta.video_still_seconds {
        let Ok(frame) = decode_video_still(path, still_seconds, MID_TILE_SIDE) else {
            return (None, None);
        };
        if cancel.is_cancelled() {
            return (None, None);
        }
        encode_mid_and_optional_base_tile_from_decoded_cancellable(
            &frame,
            meta.source_size,
            use_bc7,
            piggyback_base_bc1,
            || cancel.is_cancelled(),
        )
    } else {
        let Ok(source) = open_image_dynamic(path) else {
            return (None, None);
        };
        if cancel.is_cancelled() {
            return (None, None);
        }
        encode_mid_and_optional_base_tile_from_dynamic_cancellable(
            &source,
            use_bc7,
            piggyback_base_bc1,
            || cancel.is_cancelled(),
        )
    };

    if let (Some(tile), Some(cache)) = (base_tile.as_ref(), base_cache) {
        if tile.bc1 && !cancel.is_cancelled() {
            let key = tile_cache_key_with_rev(face_path, meta.media_rev, meta.video_still_seconds);
            let stamp = TileStamp::from_path(path, meta.media_rev);
            cache.put(key, stamp, tile);
        }
    }
    (mid_tile, base_tile)
}

#[derive(SystemParam)]
pub(crate) struct MidReceiveSceneContext<'w, 's> {
    scene: Option<Res<'w, ExplorerScene>>,
    point_index: Option<Res<'w, ImagePointIndex>>,
    video_times: OptionalVideoStillTimes<'w>,
    tiers: ResMut<'w, BillboardTierStore>,
    navigation: Option<Res<'w, NavigationSettings>>,
    view_bounds: Option<Res<'w, ViewBounds>>,
    motion_tracker: Option<Res<'w, CameraMotionTracker>>,
    hover: Option<Res<'w, BillboardHover>>,
    world_size: Option<Res<'w, BillboardWorldSize>>,
    hero_readiness: Option<Res<'w, HeroSurfaceReadinessBridge>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    camera_query: Query<'w, 's, (&'static Transform, &'static FlyCamera, &'static Projection)>,
}

/// Drains completed Tier-1 Mid tiles (both normal classifier dispatches and
/// post-Hero piggybacks) into [`BaseBillboardAtlas`], respecting the shared
/// per-frame GPU upload byte budget, exact arrival victim revalidation, and
/// atlas pipeline readiness before hiding [`PointCloud`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn receive_mid_tiles(
    mut loader: ResMut<MidTileLoader>,
    mut base_loader: Option<ResMut<BaseTileLoader>>,
    mut atlas: ResMut<BaseBillboardAtlas>,
    mut bridge: ResMut<BaseAtlasRenderBridge>,
    mut base_materials: ResMut<Assets<BaseBillboardMaterial>>,
    hero_state: Res<ImageLoadingState>,
    pause_menu: Res<PauseMenuState>,
    catalog: Option<Res<StartMenuState>>,
    mut cloud: ResMut<PointCloud>,
    mut scene_ctx: MidReceiveSceneContext,
    mut chunk_vis: Query<&mut Visibility, With<BaseAtlasChunkEntity>>,
    mut upload_budget: Option<ResMut<FrameUploadBudget>>,
) {
    loader.last_upload_count = 0;
    loader.last_upload_bytes = 0;

    if hero_state.uploads_paused()
        || hero_state.total_texture_budget_bytes() == 0
        || atlas.mid_max_tile_capacity() == 0
    {
        if !loader.in_flight.is_empty() || !loader.staged_tiles.is_empty() {
            loader.cancel_workers_keep_pending(&mut scene_ctx.tiers);
        } else {
            while loader.completed.pop_front().is_some() {}
            scene_ctx.tiers.clear_mid_workers();
        }
        return;
    }
    if work_paused(&pause_menu, catalog.as_deref()) {
        return;
    }

    let frame_start = Instant::now();
    let current_gen = loader.generation;

    while loader.staged_tiles.len() < MID_ATLAS_MAX_UPLOADS_PER_FRAME
        && frame_start.elapsed() < MID_RECEIVE_FRAME_BUDGET
    {
        let Some(result) = loader.completed.pop_front() else {
            break;
        };
        let mut fallback_pending = None;
        if !result.from_hero_piggyback
            && loader
                .in_flight
                .get(&result.image_id)
                .is_some_and(|(c, _)| c.same_work(&result.cancel))
        {
            if let Some((_, meta)) = loader.in_flight.remove(&result.image_id) {
                fallback_pending = Some(meta);
            }
            scene_ctx.tiers.set_mid_in_flight(result.image_id, false);
        }
        if result.generation != current_gen || result.cancel.is_cancelled() {
            continue;
        }
        if atlas.visual_hash_of(result.image_id) != Some(result.visual_hash)
            || !scene_ctx.tiers.contains(result.image_id)
        {
            continue;
        }
        if result.from_hero_piggyback && atlas.has_mid_tile(result.image_id) {
            continue;
        }
        let Some(tile) = result.tile else {
            if !result.from_hero_piggyback {
                loader.pending_meta.remove(&result.image_id);
                if !atlas.has_mid_tile(result.image_id)
                    && !loader.in_flight.contains_key(&result.image_id)
                    && !scene_ctx.tiers.is_staged_mid(result.image_id)
                {
                    scene_ctx.tiers.set_mid_failed(result.image_id, true);
                }
            }
            continue;
        };
        if let Some(pending) = loader.pending_meta.remove(&result.image_id) {
            if fallback_pending.is_none() {
                fallback_pending = Some(pending);
            }
        }
        if !loader.push_staged(
            StagedMidTile {
                image_id: result.image_id,
                visual_hash: result.visual_hash,
                from_hero_piggyback: result.from_hero_piggyback,
                fallback_pending,
                tile,
                piggyback_base: result.piggyback_base,
            },
            &mut scene_ctx.tiers,
        ) {
            // Already staged; keep existing staged tile.
        }
    }

    if loader.staged_tiles.is_empty() {
        atlas.clear_mid_growth_wait();
        return;
    }

    let atlas_pipeline_ready = scene_ctx
        .hero_readiness
        .as_deref()
        .is_none_or(HeroSurfaceReadinessBridge::atlas_pipeline_ready);
    let mut fallback_budget = FrameUploadBudget::default();
    if upload_budget.is_none() {
        fallback_budget.record_hero(hero_state.last_upload_bytes());
        fallback_budget.record_base(
            base_loader
                .as_deref()
                .map_or(0, BaseTileLoader::last_upload_bytes),
        );
    }
    let frame_budget: &mut FrameUploadBudget = match upload_budget.as_deref_mut() {
        Some(b) => b,
        None => &mut fallback_budget,
    };

    let default_bounds = ViewBounds::default();
    let bounds = scene_ctx.view_bounds.as_deref().unwrap_or(&default_bounds);
    let nav_ref_dist = scene_ctx
        .navigation
        .as_deref()
        .map_or(40.0, |n| n.reference_distance);
    let cam_tuple = scene_ctx.camera_query.single().ok();
    let cam_pos = cam_tuple.map_or(Vec3::ZERO, |(t, _, _)| t.translation);
    let clf_view = match (cam_tuple, scene_ctx.navigation.as_deref()) {
        (Some((transform, fly, proj)), Some(nav)) => Some(ClassifierView {
            scheduling: scheduling_view(Some((transform, fly)), nav),
            bounds,
            reference_distance: nav_ref_dist,
            focal_length_px: camera_focal_length_px(scene_ctx.windows.single().ok(), Some(proj)),
            billboard_world_size: scene_ctx.world_size.as_deref().map_or(0.0, |s| s.0),
            hovered_image_id: scene_ctx
                .hover
                .as_deref()
                .and_then(BillboardHover::image_id),
            motion_rate: scene_ctx
                .motion_tracker
                .as_deref()
                .map_or(0.0, CameraMotionTracker::rate),
        }),
        _ => None,
    };
    let base_usable = atlas.is_base_usable();
    // Charge peak live + committed Hero bytes (so an in-place staged Hero
    // replacement + its live predecessor are BOTH accounted for) plus Base and
    // retiring atlas bytes before admitting a transient `old + next` Mid copy.
    let hero_peak_vram = hero_state
        .live_texture_bytes()
        .max(hero_state.committed_texture_bytes());
    let max_mid_vram_budget = Some(
        hero_state.total_texture_budget_bytes().saturating_sub(
            hero_peak_vram
                .saturating_add(atlas.base_allocated_vram_bytes())
                .saturating_add(bridge.retiring_vram_bytes()),
        ),
    );

    let mut uploaded = 0usize;
    let mut uploaded_bytes = 0usize;
    let mut preferred_victim = loader.preferred_eviction_victim.take();
    let preferred_victim_hidden_by_hero =
        std::mem::take(&mut loader.preferred_eviction_victim_hidden_by_hero);

    while uploaded < MID_ATLAS_MAX_UPLOADS_PER_FRAME
        && frame_start.elapsed() < MID_RECEIVE_FRAME_BUDGET
    {
        // Gate Mid uploads on Mid's own tile bytes ONLY so an optional
        // `Mid -> Base` piggyback never blocks a Mid tile (e.g. RGBA8 floor).
        let Some((front_id, front_piggyback, mid_bytes)) = loader
            .staged_tiles
            .front()
            .map(|s| (s.image_id, s.from_hero_piggyback, s.tile.mips.len()))
        else {
            break;
        };
        if !frame_budget.can_upload_mid(mid_bytes) {
            frame_budget.note_mid_blocked();
            break;
        }
        // Normal Mid growth checks transient `old + next` headroom BEFORE
        // popping `staged`: if Hero holds those bytes, wait up to 2 frames so
        // Hero trims cleanly; if wait exhausts, fall back to `allow_grow = false`
        // eviction against a validated Mid victim without dropping the tile!
        let growth_exhausted = if !front_piggyback {
            match atlas.prepare_mid_slot_headroom(
                front_id,
                true,
                max_mid_vram_budget,
                &mut bridge,
                Some(&mut base_materials),
            ) {
                crate::base_atlas::MidHeadroomResult::Ready => false,
                crate::base_atlas::MidHeadroomResult::WaitForHeroTrim => break,
                crate::base_atlas::MidHeadroomResult::WaitExhaustedUseEviction => true,
            }
        } else {
            false
        };
        let Some(staged) = loader.pop_staged(&mut scene_ctx.tiers) else {
            break;
        };
        let StagedMidTile {
            image_id,
            visual_hash,
            from_hero_piggyback,
            fallback_pending,
            tile,
            piggyback_base,
        } = staged;
        if atlas.visual_hash_of(image_id) != Some(visual_hash) {
            continue;
        }

        let allow_grow = !from_hero_piggyback && !growth_exhausted;
        let (allow_eviction, victim_opt) = if atlas.has_mid_tile(image_id)
            || atlas.mid_has_allocated_free_slot()
            || (allow_grow && atlas.mid_has_free_room())
        {
            (false, None)
        } else if from_hero_piggyback {
            // Post-Hero piggybacks NEVER grow Mid layers and ONLY reclaim a
            // slot whose victim is explicitly covered by a resident Hero
            // (`hidden_by_hero == true`), never an uncovered out-of-bounds Mid tile.
            let hidden_victim = if let Some(ref view) = clf_view {
                scene_ctx
                    .tiers
                    .evaluate_mid_victim(view, base_usable, Some(image_id))
                    .filter(|&(_, _, hidden_by_hero)| hidden_by_hero)
                    .map(|(vid, _, _)| vid)
            } else if preferred_victim_hidden_by_hero {
                preferred_victim.take().filter(|&v| v != image_id)
            } else {
                None
            };
            match hidden_victim {
                Some(vid) => (true, Some(vid)),
                None => {
                    if let Some(meta) = fallback_pending {
                        loader.push_pending_meta(meta);
                    }
                    continue;
                }
            }
        } else if let Some(ref view) = clf_view {
            let Some((vid, floor, _)) =
                scene_ctx
                    .tiers
                    .evaluate_mid_victim(view, base_usable, Some(image_id))
            else {
                if let Some(meta) = fallback_pending {
                    loader.push_pending_meta(meta);
                }
                continue;
            };
            let v_mid = scene_ctx
                .tiers
                .mid_value_for_id(image_id, view, base_usable);
            if v_mid <= floor {
                if let Some(meta) = fallback_pending {
                    loader.push_pending_meta(meta);
                }
                continue;
            }
            (true, Some(vid))
        } else if let Some(vid) = preferred_victim.take().filter(|&v| v != image_id) {
            (true, Some(vid))
        } else {
            if let Some(meta) = fallback_pending {
                loader.push_pending_meta(meta);
            }
            continue;
        };

        let bytes = tile.mips.len();
        let outcome = atlas.install_mid_tile_with_victim(
            image_id,
            tile,
            &mut bridge,
            Some(&mut base_materials),
            Some(&mut chunk_vis),
            victim_opt,
            allow_grow,
            allow_eviction,
            max_mid_vram_budget,
            &mut scene_ctx.tiers,
        );
        let evicted_mid = match outcome {
            MidInstallOutcome::Installed { evicted } => {
                loader.pending_meta.remove(&image_id);
                if hero_state.is_drawable(image_id) {
                    atlas.set_hidden_by_hero(image_id, true);
                } else if atlas_pipeline_ready {
                    cloud.set_point_visible(image_id, false);
                }
                uploaded += 1;
                uploaded_bytes += bytes;
                frame_budget.record_mid(bytes);
                evicted
            }
            MidInstallOutcome::WaitingForGrowthHeadroom(returned_tile) => {
                // Retain the already-decoded tile at the front of `staged_tiles`
                // instead of dropping it and re-decoding on the next frame!
                loader.staged_tiles.push_front(StagedMidTile {
                    image_id,
                    visual_hash,
                    from_hero_piggyback,
                    fallback_pending,
                    tile: *returned_tile,
                    piggyback_base,
                });
                scene_ctx.tiers.set_staged_mid(image_id, true);
                break;
            }
            MidInstallOutcome::Rejected => {
                if let Some(meta) = fallback_pending {
                    loader.push_pending_meta(meta);
                }
                None
            }
        };

        if let Some(victim_id) = evicted_mid {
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

        // Optional `Mid -> Base` piggyback install: only when Base fits inside
        // the shared 4 MiB upload budget AND Base has free slots or `image_id`
        // strictly beats the frame's validated Base victim by `stay_margin`.
        if let Some(base_tile) = piggyback_base {
            let base_bytes = base_tile.mips.len();
            if !atlas.has_tile(image_id)
                && atlas.tile_capacity() > 0
                && frame_budget.can_upload_base(base_bytes)
            {
                let base_has_free = atlas.resident_tile_count() < atlas.tile_capacity();
                let validated_base_victim = if base_has_free {
                    Some(None)
                } else if let (Some(view), Some(b_loader)) =
                    (clf_view.as_ref(), base_loader.as_deref_mut())
                {
                    b_loader
                        .take_validated_base_victim(image_id, &atlas, &scene_ctx.tiers, view)
                        .map(Some)
                } else {
                    None
                };
                if let Some(base_victim_opt) = validated_base_victim {
                    let evicted_base = atlas.install_tile_with_victim(
                        image_id,
                        base_tile,
                        &mut bridge,
                        Some(&mut chunk_vis),
                        cam_pos,
                        base_victim_opt,
                        &mut scene_ctx.tiers,
                    );
                    if atlas.has_tile(image_id) {
                        if let Some(b_loader) = base_loader.as_deref_mut() {
                            b_loader.mark_tiled(image_id, &mut scene_ctx.tiers);
                        }
                        if hero_state.is_drawable(image_id) {
                            atlas.set_hidden_by_hero(image_id, true);
                        } else if atlas_pipeline_ready {
                            cloud.set_point_visible(image_id, false);
                        }
                        uploaded_bytes += base_bytes;
                        frame_budget.record_mid_base_piggyback(base_bytes);
                    }
                    if let Some(victim_id) = evicted_base {
                        if !hero_state.is_drawable(victim_id) && !atlas.has_any_tile(victim_id) {
                            cloud.set_point_visible(victim_id, true);
                        }
                        if let (Some(b_loader), Some(scene), Some(index)) = (
                            base_loader.as_deref_mut(),
                            scene_ctx.scene.as_deref(),
                            scene_ctx.point_index.as_deref(),
                        ) {
                            if let Some(slot) = index.get(victim_id) {
                                if let Some(victim_point) = scene.image_points.get(slot) {
                                    b_loader.enqueue_point(
                                        victim_point,
                                        Some(&scene_ctx.video_times),
                                        &mut scene_ctx.tiers,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if loader.staged_tiles.is_empty() {
        atlas.clear_mid_growth_wait();
    }
    loader.last_upload_count = uploaded;
    loader.last_upload_bytes = uploaded_bytes;
}

/// Synchronizes live `BaseAtlasChunkEntity` visibility AND `PointCloud`
/// marker hiding atomically across `atlas_pipeline_ready` transitions:
/// - While `!atlas_pipeline_ready` (initial warm-up or live HDR/tonemapping/
///   prepass pipeline-gen reset), live `BaseAtlasChunkEntity` chunks stay
///   `Visibility::Hidden` (while the warm-up sentinels stay `Visibility::Visible`
///   to compile pipelines and emit the readiness ack) and `PointCloud` markers
///   stay visible so both never draw simultaneously and no black hole appears.
/// - On the exact frame `atlas_pipeline_ready` flips `false -> true`, flips
///   live `BaseAtlasChunkEntity` to `Visibility::Visible` in the SAME frame
///   that `PointCloud` hides all non-Hero resident Base/Mid markers.
/// - On the exact frame `atlas_pipeline_ready` flips `true -> false`, hides
///   live `BaseAtlasChunkEntity` back to `Visibility::Hidden` in the SAME frame
///   that `PointCloud` restores markers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_atlas_point_cloud_hiding(
    mut atlas: ResMut<BaseBillboardAtlas>,
    hero_state: Res<ImageLoadingState>,
    hero_readiness: Option<Res<HeroSurfaceReadinessBridge>>,
    mut cloud: ResMut<PointCloud>,
    mut chunk_vis: Query<&mut Visibility, With<BaseAtlasChunkEntity>>,
    added_chunks: Query<(), Added<BaseAtlasChunkEntity>>,
    mut synced_ready: Local<Option<bool>>,
) {
    let ready = hero_readiness
        .as_deref()
        .is_none_or(HeroSurfaceReadinessBridge::atlas_pipeline_ready);
    let edge = *synced_ready != Some(ready);
    if edge || !added_chunks.is_empty() {
        atlas.sync_chunk_visibility_for_pipeline(ready, &mut chunk_vis);
    }
    if !ready {
        if *synced_ready == Some(true) && atlas.is_active() {
            for id in atlas.resident_tile_ids() {
                if !hero_state.is_drawable(id) {
                    cloud.set_point_visible(id, true);
                }
            }
            for id in atlas.resident_mid_tile_ids() {
                if !hero_state.is_drawable(id) {
                    cloud.set_point_visible(id, true);
                }
            }
        }
        *synced_ready = Some(false);
        return;
    }
    if *synced_ready == Some(true) || !atlas.is_active() {
        *synced_ready = Some(true);
        return;
    }
    *synced_ready = Some(true);
    for id in atlas.resident_tile_ids() {
        if !hero_state.is_drawable(id) {
            cloud.set_point_visible(id, false);
        }
    }
    for id in atlas.resident_mid_tile_ids() {
        if !hero_state.is_drawable(id) {
            cloud.set_point_visible(id, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog_load::point_cloud_points,
        media_decode::{
            encode_mid_tile_from_dynamic, BillboardTextureEncoding, BillboardTextureFormat,
            BASE_TILE_BC1_BYTES, MID_TILE_BC7_BYTES,
        },
        point_cloud::{apply_point_cloud_edits, PointCloudMaterial},
    };

    fn sample_point(id: usize, pos: Vec3, side: u32) -> BillboardPoint {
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
            source_size: Some(UVec2::splat(side)),
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        }
    }

    fn dummy_mid_tile() -> EncodedMidTile {
        EncodedMidTile {
            source_size: UVec2::splat(1024),
            avg_rgba: [120, 140, 160, 255],
            has_alpha: false,
            bc7: true,
            mips: vec![0u8; MID_TILE_BC7_BYTES],
        }
    }

    fn dummy_base_tile() -> EncodedBaseTile {
        EncodedBaseTile {
            source_size: UVec2::splat(1024),
            avg_rgba: [120, 140, 160, 255],
            has_alpha: false,
            bc1: true,
            mips: vec![0u8; BASE_TILE_BC1_BYTES],
        }
    }

    #[test]
    fn mid_loader_lifecycle_piggyback_rules_atlas_readiness_and_urgent_point_cloud_reveal() {
        let mut app = App::new();
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let encoding = BillboardTextureEncoding {
            format: BillboardTextureFormat::Bc7,
            max_texture_side: 4096,
        };
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(encoding, 16);
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let points = vec![
            sample_point(1, Vec3::new(0.0, 0.0, -10.0), 1024),
            sample_point(2, Vec3::new(2.0, 0.0, -14.0), 128), // <=128: Mid-redundant!
            sample_point(3, Vec3::new(-2.0, 0.0, -18.0), 1024),
        ];
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);

        let gib = 1024 * 1024 * 1024usize;
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut base_mats = Assets::<BaseBillboardMaterial>::default();
        let mut pc_mats = Assets::<PointCloudMaterial>::default();
        let mut pc_bridge = crate::point_cloud::PointCloudRenderBridge::default();
        let mut cloud = PointCloud::default();
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, app.world());
            cloud.rebuild(
                &mut commands,
                &mut meshes,
                &buffers,
                &mut pc_mats,
                &mut pc_bridge,
                point_cloud_points(&points),
                0.12,
            );
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut base_mats,
                &mut bridge,
                &points,
                4.68,
                6 * gib,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(app.world_mut());

        let mut base_loader = BaseTileLoader::in_memory(4);
        base_loader.reset_for_points(&points, None, &atlas, 4, true, false, &mut tiers);
        let mut mid_loader = MidTileLoader::new();
        mid_loader.reset_for_points(&points, None, &atlas, &mut tiers);
        assert_eq!(
            mid_loader.pending_count(),
            2,
            "128px image must be skipped by eligible_for_mid_tile"
        );

        // Start with atlas_pipeline_ready = false so PointCloud stays visible
        // AND live BaseAtlasChunkEntity meshes stay Hidden while warm-up
        // sentinels remain Visible to compile shaders!
        let mut readiness = HeroSurfaceReadinessBridge::new(true);
        readiness.set_atlas_pipeline_ready_for_test(false);
        let (warmup_opaque, warmup_masked) = crate::base_atlas::spawn_atlas_pipeline_warmup(
            &mut app.world_mut().commands(),
            &mut meshes,
            &images,
            &buffers,
            &mut base_mats,
            &mut bridge,
        );
        readiness.set_atlas_warmup_entities(warmup_opaque, warmup_masked);
        app.world_mut().flush();

        let state = ImageLoadingState::new(points.clone(), 6 * gib, 4, 0);
        app.insert_resource(state)
            .insert_resource(atlas)
            .insert_resource(bridge)
            .insert_resource(base_loader)
            .insert_resource(mid_loader)
            .insert_resource(tiers)
            .insert_resource(readiness)
            .insert_resource(pause_menu)
            .insert_resource(cloud)
            .insert_resource(meshes)
            .insert_resource(base_mats)
            .insert_resource(pc_mats)
            .insert_resource(NavigationSettings::new(4.0, 4.68))
            .insert_resource(ViewBounds::default())
            .insert_resource(BillboardWorldSize(4.68))
            .add_systems(
                Update,
                (
                    receive_mid_tiles,
                    sync_atlas_point_cloud_hiding,
                    apply_point_cloud_edits,
                )
                    .chain(),
            );
        app.world_mut().spawn((
            Transform::IDENTITY,
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            Projection::Perspective(PerspectiveProjection::default()),
        ));

        let live_chunk_visibilities = |world: &mut World| -> Vec<Visibility> {
            world
                .query_filtered::<&Visibility, With<BaseAtlasChunkEntity>>()
                .iter(world)
                .copied()
                .collect()
        };

        // Deliver Mid + Mid->Base piggyback for id=1 while atlas_pipeline_ready == false.
        let hash1 = point_visual_hash(&points[0]);
        app.world()
            .resource::<MidTileLoader>()
            .push_completed_for_test(
                1,
                hash1,
                false,
                Some(dummy_mid_tile()),
                Some(dummy_base_tile()),
            );
        app.update();

        assert!(app.world().resource::<BaseBillboardAtlas>().has_mid_tile(1));
        assert!(
            app.world().resource::<BaseBillboardAtlas>().has_tile(1),
            "Mid->Base piggyback must install Base tile into free Base room"
        );
        assert!(
            app.world().resource::<PointCloud>().is_point_visible(1),
            "PointCloud must remain visible until atlas_pipeline_ready flips true"
        );
        let hidden_chunks = live_chunk_visibilities(app.world_mut());
        assert!(!hidden_chunks.is_empty());
        assert!(
            hidden_chunks.iter().all(|v| *v == Visibility::Hidden),
            "live BaseAtlasChunkEntity meshes must stay Hidden while !atlas_pipeline_ready, got: {hidden_chunks:?}"
        );
        assert_eq!(
            *app.world().get::<Visibility>(warmup_opaque).unwrap(),
            Visibility::Visible,
            "warm-up opaque sentinel must stay Visible while pipelines compile"
        );
        assert_eq!(
            *app.world().get::<Visibility>(warmup_masked).unwrap(),
            Visibility::Visible,
            "warm-up masked sentinel must stay Visible while pipelines compile"
        );

        // Once atlas_pipeline_ready becomes true, sync_atlas_point_cloud_hiding
        // flips live BaseAtlasChunkEntity to Visible AND hides PointCloud on the SAME frame!
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .set_atlas_pipeline_ready_for_test(true);
        app.update();
        assert!(!app.world().resource::<PointCloud>().is_point_visible(1));
        let visible_chunks = live_chunk_visibilities(app.world_mut());
        assert!(
            visible_chunks.contains(&Visibility::Visible),
            "live opaque BaseAtlasChunkEntity must flip Visible atomically on atlas_pipeline_ready"
        );

        // Live pipeline-gen reset (`atlas_pipeline_ready: true -> false`):
        // Live chunks MUST hide back to Hidden in the SAME frame PointCloud restores
        // fallback markers (zero double-draw, zero black hole!), while warm-up
        // sentinels remain Visible!
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .bump_view_pipeline_gen();
        app.update();
        assert!(
            app.world().resource::<PointCloud>().is_point_visible(1),
            "dropping atlas_pipeline_ready on a live pipeline-gen change must restore PointCloud fallback"
        );
        let rehidden_chunks = live_chunk_visibilities(app.world_mut());
        assert!(
            rehidden_chunks.iter().all(|v| *v == Visibility::Hidden),
            "live BaseAtlasChunkEntity meshes must flip back to Hidden on pipeline-gen reset, got: {rehidden_chunks:?}"
        );
        assert_eq!(
            *app.world().get::<Visibility>(warmup_opaque).unwrap(),
            Visibility::Visible
        );
        assert_eq!(
            *app.world().get::<Visibility>(warmup_masked).unwrap(),
            Visibility::Visible
        );
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .set_atlas_pipeline_ready_for_test(true);
        app.update();
        assert!(!app.world().resource::<PointCloud>().is_point_visible(1));
        assert!(
            live_chunk_visibilities(app.world_mut()).contains(&Visibility::Visible),
            "live BaseAtlasChunkEntity must reveal again once pipeline readiness recovers"
        );

        // Evicting id=1 on GPU yield reveals PointCloud and rebakes its urgent chunk same frame!
        app.world_mut()
            .resource_scope(|world, mut atlas: Mut<BaseBillboardAtlas>| {
                world.resource_scope(|world, mut bridge: Mut<BaseAtlasRenderBridge>| {
                    world.resource_scope(|world, mut mats: Mut<Assets<BaseBillboardMaterial>>| {
                        world.resource_scope(|world, mut tiers: Mut<BillboardTierStore>| {
                            world.resource_scope(|_, mut cloud: Mut<PointCloud>| {
                                let enf = atlas.enforce_budget_tiered(
                                    0,
                                    0,
                                    true,
                                    None,
                                    None,
                                    Vec3::ZERO,
                                    &mut bridge,
                                    &mut mats,
                                    None,
                                    &mut tiers,
                                );
                                assert!(enf.evicted_mid.contains(&1));
                                cloud.set_point_visible(1, true);
                            });
                        });
                    });
                });
            });
        app.update();
        assert!(app.world().resource::<PointCloud>().is_point_visible(1));
        assert!(!app.world().resource::<BaseBillboardAtlas>().has_any_tile(1));
    }

    #[test]
    fn hero_mid_piggyback_skips_oob_uncovered_victim_and_normal_collision_preserves_retry_meta() {
        let mut world = World::new();
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let encoding = BillboardTextureEncoding {
            format: BillboardTextureFormat::Bc7,
            max_texture_side: 4096,
        };
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(encoding, 16);
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        let mut points: Vec<BillboardPoint> = (0..260)
            .map(|id| {
                let pos = if id == 0 {
                    // Outside ViewBounds radius = 50 -> `v_mid == 0.0`, NOT Hero-covered!
                    Vec3::new(0.0, 0.0, -200.0)
                } else {
                    Vec3::new(0.0, 0.0, -(5.0 + (id % 30) as f32))
                };
                sample_point(id, pos, 1024)
            })
            .collect();
        points[259].position = Vec3::new(0.0, 0.0, -4.0);
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);

        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut base_mats = Assets::<BaseBillboardMaterial>::default();
        let mut pc_mats = Assets::<PointCloudMaterial>::default();
        let mut pc_bridge = crate::point_cloud::PointCloudRenderBridge::default();
        let mut cloud = PointCloud::default();
        let budget_4layers = 400 * 1024 * 1024usize;
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            cloud.rebuild(
                &mut commands,
                &mut meshes,
                &buffers,
                &mut pc_mats,
                &mut pc_bridge,
                point_cloud_points(&points),
                0.12,
            );
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut base_mats,
                &mut bridge,
                &points,
                4.68,
                budget_4layers,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);
        assert_eq!(atlas.mid_max_tile_capacity(), 256);

        for id in 0..256 {
            let outcome = atlas.install_mid_tile_with_victim(
                id,
                dummy_mid_tile(),
                &mut bridge,
                Some(&mut base_mats),
                None,
                None,
                true,
                false,
                None,
                &mut tiers,
            );
            assert_eq!(outcome, MidInstallOutcome::Installed { evicted: None });
        }

        let mut mid_loader = MidTileLoader::new();
        mid_loader.reset_for_points(&points, None, &atlas, &mut tiers);

        let mut bounds = ViewBounds::default();
        bounds.radius = 50.0;
        let mut app = App::new();
        let state = ImageLoadingState::new(points.clone(), budget_4layers, 4, 0);
        app.insert_resource(state)
            .insert_resource(atlas)
            .insert_resource(bridge)
            .insert_resource(mid_loader)
            .insert_resource(tiers)
            .insert_resource(pause_menu)
            .insert_resource(cloud)
            .insert_resource(meshes)
            .insert_resource(base_mats)
            .insert_resource(pc_mats)
            .insert_resource(NavigationSettings::new(4.0, 4.68))
            .insert_resource(bounds)
            .insert_resource(BillboardWorldSize(4.68))
            .add_systems(Update, receive_mid_tiles);
        app.world_mut().spawn((
            Transform::IDENTITY,
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            Projection::Perspective(PerspectiveProjection::default()),
        ));

        let hash258 = point_visual_hash(&points[258]);
        app.world()
            .resource::<MidTileLoader>()
            .push_completed_for_test(258, hash258, true, Some(dummy_mid_tile()), None);
        app.update();
        assert!(
            app.world().resource::<BaseBillboardAtlas>().has_mid_tile(0),
            "Hero->Mid piggyback must NOT evict uncovered out-of-bounds Mid tile with v_mid == 0"
        );
        assert!(!app
            .world()
            .resource::<BaseBillboardAtlas>()
            .has_mid_tile(258));

        let hash259 = point_visual_hash(&points[259]);
        app.world_mut()
            .resource_scope(|world, mut loader: Mut<MidTileLoader>| {
                let mut tiers = world.resource_mut::<BillboardTierStore>();
                let staged_ok = loader.push_staged(
                    StagedMidTile {
                        image_id: 259,
                        visual_hash: hash259,
                        from_hero_piggyback: true,
                        fallback_pending: None,
                        tile: dummy_mid_tile(),
                        piggyback_base: None,
                    },
                    &mut tiers,
                );
                assert!(staged_ok);
                let meta = loader
                    .pending_meta
                    .remove(&259)
                    .expect("pending meta for 259");
                let _ = loader.push_staged(
                    StagedMidTile {
                        image_id: 259,
                        visual_hash: hash259,
                        from_hero_piggyback: false,
                        fallback_pending: Some(meta),
                        tile: dummy_mid_tile(),
                        piggyback_base: None,
                    },
                    &mut tiers,
                );
                assert!(
                    !loader.staged_tiles[0].from_hero_piggyback,
                    "normal Mid completion must upgrade staged Hero piggyback"
                );
                assert!(
                    loader.staged_tiles[0].fallback_pending.is_some(),
                    "retry metadata must be preserved on staged collision"
                );
            });
        app.update();
        assert!(
            app.world()
                .resource::<BaseBillboardAtlas>()
                .has_mid_tile(259),
            "upgraded normal Mid completion must install via normal eviction"
        );
        assert!(!app.world().resource::<BaseBillboardAtlas>().has_mid_tile(0));
    }

    #[test]
    fn real_bc7_mid_tile_encode_matches_spec_and_reports_cpu_cost() {
        for (label, w, h) in [("4MP", 2048u32, 2048u32), ("12MP", 4000u32, 3000u32)] {
            let mut rgb = vec![0u8; (w * h * 3) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 3) as usize;
                    rgb[i] = ((x * 255) / w) as u8;
                    rgb[i + 1] = ((y * 255) / h) as u8;
                    rgb[i + 2] = 128;
                }
            }
            let img = image::DynamicImage::ImageRgb8(
                image::RgbImage::from_raw(w, h, rgb).expect("valid rgb buffer"),
            );
            let start = Instant::now();
            let mid = encode_mid_tile_from_dynamic(&img, true).expect("mid bc7 encode");
            let ms = start.elapsed().as_secs_f64() * 1_000.0;
            assert!(mid.bc7);
            assert!(!mid.has_alpha);
            assert_eq!(mid.source_size, UVec2::new(w, h));
            assert_eq!(mid.mips.len(), MID_TILE_BC7_BYTES);
            assert_eq!(mid.avg_rgba[3], 255);
            println!(
                "MID_BC7_ENCODE {label} ({w}x{h}): {ms:.2} ms ({} B)",
                mid.mips.len()
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn decode_single_mid_tile_times_out_and_cleans_up_hanging_video() {
        use crate::ffmpeg_pipe::test_support::{
            assert_single_pid_reaped, run_with_watchdog, write_hanging_stand_in, TempDirGuard,
        };
        use crate::media_decode::VideoStillFfmpegGuard;

        let dir_guard = TempDirGuard::new("spatial_viewer_mid_tile_hang");
        let dir = dir_guard.path();

        let pid_file = dir.join("pids.txt");
        let (script, _cleanup) = write_hanging_stand_in(dir, &pid_file);
        let _ffmpeg_guard = VideoStillFfmpegGuard::new(&script, Duration::from_millis(750));

        let video_path = dir.join("hang_mid.mp4");
        std::fs::write(&video_path, b"synthetic video").unwrap();
        let meta = MidPendingMeta {
            image_id: 1,
            visual_hash: 1,
            face_path: Some(video_path.to_string_lossy().into()),
            media_rev: 0,
            video_still_seconds: Some(1.0),
            source_size: Some(UVec2::new(128, 128)),
            scale: 1.0,
        };

        let started = Instant::now();
        let (mid, base) = run_with_watchdog(
            Duration::from_secs(10),
            "decode_single_mid_tile hanging video",
            move || {
                let cancel = CancelToken::new();
                decode_single_mid_tile(&meta, false, None, None, &cancel)
            },
        );
        assert!(mid.is_none() && base.is_none());
        assert!(started.elapsed() < Duration::from_secs(4));
        assert_single_pid_reaped(&pid_file, "mid tile loader");
    }
}
