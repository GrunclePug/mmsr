use std::{
    any::TypeId,
    cmp::Ordering,
    collections::{BinaryHeap, HashMap, HashSet},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        Arc,
    },
    time::{Duration, Instant},
};

use crate::label_font::LabelFont;
#[cfg(test)]
use anyhow::Context;
use bevy::{
    camera::visibility::NoFrustumCulling,
    core_pipeline::{
        core_3d::AlphaMask3d,
        prepass::{AlphaMask3dPrepass, Opaque3dPrepass},
    },
    ecs::system::SystemParam,
    math::primitives::Rectangle,
    pbr::{
        write_material_bind_group_buffers, MaterialBindGroupAllocators, PreparedMaterial,
        SpecializedMaterialPipelineCache, SpecializedPrepassMaterialPipelineCache,
    },
    prelude::*,
    render::{
        camera::TemporalJitter,
        erased_render_asset::ErasedRenderAssets,
        render_phase::ViewBinnedRenderPhases,
        render_resource::PipelineCache,
        sync_world::MainEntity,
        view::{ExtractedView, RetainedViewEntity},
        MainWorld, Render, RenderApp, RenderSystems,
    },
    window::PrimaryWindow,
};
use spatial_geometry::normalized_or;
use spatial_viewer_ui::{
    BillboardCacheChurn, BillboardControls, BillboardFacingAxis, BillboardFacingSettings,
    BillboardStats, NavigationSettings, PauseMenuState, PauseScreen, ScoreHudState, StartMenuState,
};

use spatial_api::{PointStatus, ProjectionPoint};

use crate::{
    axis_gizmo::{render_label_text_with_shadow, LabelShadow, LabelTextLine, AXIS_TEXT_COLORS},
    background_work::{drop_in_background_if_ready, spawn_background, CancelToken, CompletedWork},
    base_atlas::{
        point_visual_hash, BaseAtlasChunkEntity, BaseAtlasRenderBridge, BaseBillboardAtlas,
        BaseBillboardMaterial,
    },
    base_tile_loader::BaseTileLoader,
    broken_files::{BrokenFiles, FileProblem, FileRole, LoadError},
    decode_budget::{DecodeBudget, DecodeSlots},
    folders::{BillboardGrowth, BillboardHover},
    load_sampling::load_utility_at,
    media_decode::{
        billboard_surface_bytes, billboard_surface_to_bevy_image, decode_video_still,
        effective_hero_side_cap, encode_base_tile_from_decoded, encode_billboard_surface,
        encode_mid_tile_from_captured_mip, encode_mid_tile_from_decoded,
        encode_mid_tile_from_dynamic, encode_still_billboard_surface_with_piggybacks,
        open_image_dynamic, BillboardTextureEncoding, BillboardTextureFormat, CapturedHeroMip,
        DecodedBillboardImage, DecodedImage, EncodedBaseTile, SurfaceEncodeTally,
    },
    mid_tile_loader::{MidTileLoader, MidTileWorkResult},
    point_cloud::{PointCloud, ViewBounds},
    tier_classifier::{
        BillboardTier, BillboardTierStore, CameraMotionTracker, ClassifierView,
        FrameVisibilitySummary, HeroFallbackTiers,
    },
    tile_cache::{tile_cache_key_with_rev, TileDiskCache, TileStamp},
    video_controls::VideoStillTimes,
    FlyCamera,
};

/// Coordinate label block height contributed per text line, as a fraction of
/// the billboard's world size (e.g. 3 axis lines get 3x this block height).
const COORDINATE_LABEL_LINE_HEIGHT_FACTOR: f32 = 0.085;
/// Gap between the bottom of a billboard and the top of its coordinate
/// label, as a fraction of the billboard's world size.
const COORDINATE_LABEL_GAP_FACTOR: f32 = 0.10;
/// Small nudge toward the camera so the label never z-fights the billboard
/// plane it hangs below.
const COORDINATE_LABEL_FORWARD_OFFSET_FACTOR: f32 = 0.01;
/// Cap on how wide (in billboard-size multiples) the coordinate text is
/// allowed to grow before it wraps onto another line.
const COORDINATE_LABEL_MAX_WIDTH_FACTOR: f32 = 2.5;
const COORDINATE_LABEL_FONT_SIZE: f32 = 46.0;

const BILLBOARD_ORIENTATION_MAX_DISTANCE_FACTOR: f32 = 96.0;
const BILLBOARD_NEAR_VISIBLE_DOT: f32 = -0.15;
const BILLBOARD_COORDINATE_LABEL_SPAWNS_PER_FRAME: usize = 2;
const BILLBOARD_RECEIVE_MAX_UPLOADS_PER_FRAME: usize = 8;
const BILLBOARD_RECEIVE_MAX_SPAWNS_PER_FRAME: usize = 8;
const BILLBOARD_RECEIVE_FRAME_BUDGET: Duration = Duration::from_millis(6);
/// Soft ceiling on texture bytes uploaded per frame at 240 fps and above, and
/// the least any frame allows. Slower frames allow more (see
/// [`FrameUploadBudget::pace`]).
///
/// A billboard's texture is one contiguous surface, so this cannot split a
/// large image across frames — `upload_fits_frame_budget` always admits the
/// first upload of a frame however large it is, and this then stops anything
/// else joining it. The median catalog image is ~8.9 MB of BC7 and the
/// largest ~90 MB.
pub const BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME: usize = 4 * 1024 * 1024;
/// Texture bytes allowed per second between 60 and 240 fps: what the per-frame
/// ceiling allows at 240 fps. Loading can still be slower for other reasons.
const BILLBOARD_GPU_UPLOAD_BYTES_PER_SECOND: usize = BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME * 240;
/// Most texture bytes one frame allows however slow frames get: the rate above
/// at 60 fps. Uploading takes frame time itself, so an open-ended allowance
/// could make slow frames slower still. No other cap has been measured.
const BILLBOARD_GPU_UPLOAD_MAX_BYTES_PER_FRAME: usize = 16 * 1024 * 1024;
/// Recent frame times the allowance follows. It uses their median, so a
/// hitch of up to four frames never earns a bigger upload.
const UPLOAD_PACING_FRAMES: usize = 9;
/// Guaranteed per-frame Tier-0 Base upload floor (`700 KiB` >= 64 BC1 Base
/// tiles or 8 RGBA8 Base tiles) so Hero streaming never starves Base cache
/// hydration.
pub(crate) const BASE_UPLOAD_FLOOR_BYTES: usize = 700 * 1024;
/// Guaranteed per-frame Tier-1 Mid BC7 upload floor (`2` BC7 Mid tiles plus
/// their optional `Mid -> Base` piggybacks ≈ `704 KiB`) so Hero streaming
/// never starves Mid uploads while combined uploads stay within the frame's limit.
pub(crate) const MID_UPLOAD_FLOOR_BYTES: usize =
    2 * (crate::media_decode::MID_TILE_BC7_BYTES + crate::media_decode::BASE_TILE_BC1_BYTES);

/// Unified per-frame GPU texture upload byte tracker shared across Hero
/// (`receive_image_loads`), Tier-0 Base (`receive_base_tiles`), and Tier-1 Mid
/// (`receive_mid_tiles`).
///
/// Enforces the combined [`Self::limit_bytes`] cap (4 MiB at 240 fps) across
/// ALL physical GPU uploads (including `Hero -> Base` and `Mid -> Base`
/// piggybacks), while reserving guaranteed floors for Base (`~700 KiB`, 64 BC1
/// tiles) and Mid (`~700 KiB`, 2 BC7 tiles) whenever those lanes have queued
/// work. An oversized single Hero texture (> cap) is allowed ONLY when
/// `total_uploaded_bytes == 0` on that frame.
#[derive(Resource, Debug, Clone)]
pub struct FrameUploadBudget {
    limit_bytes: usize,
    recent_frames: [Duration; UPLOAD_PACING_FRAMES],
    oldest_frame: usize,
    total_uploaded_bytes: usize,
    hero_uploaded_bytes: usize,
    base_uploaded_bytes: usize,
    mid_uploaded_bytes: usize,
    base_reserved_floor: usize,
    mid_reserved_floor: usize,
    mid_floor_bytes: usize,
    /// Set when Base or Mid could not upload its guaranteed floor on a frame
    /// dominated by a large (> `hero_cap`) Hero texture; the next frame defers
    /// oversized Hero admissions so Base/Mid floors drain cleanly inside 4 MiB.
    starved_floor_this_frame: bool,
    defer_oversized_hero: bool,
}

impl Default for FrameUploadBudget {
    fn default() -> Self {
        Self {
            limit_bytes: BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME,
            recent_frames: [Duration::ZERO; UPLOAD_PACING_FRAMES],
            oldest_frame: 0,
            total_uploaded_bytes: 0,
            hero_uploaded_bytes: 0,
            base_uploaded_bytes: 0,
            mid_uploaded_bytes: 0,
            base_reserved_floor: 0,
            mid_reserved_floor: 0,
            mid_floor_bytes: MID_UPLOAD_FLOOR_BYTES,
            starved_floor_this_frame: false,
            defer_oversized_hero: false,
        }
    }
}

impl FrameUploadBudget {
    /// Texture bytes this frame may upload, across every tier.
    pub fn limit_bytes(&self) -> usize {
        self.limit_bytes
    }

    /// Sets this frame's limit from recent frame times, so that the allowance
    /// per second stays the same when frames take longer, down to 60 fps.
    pub fn pace(&mut self, last_frame: Duration) {
        self.recent_frames[self.oldest_frame] = last_frame;
        self.oldest_frame = (self.oldest_frame + 1) % UPLOAD_PACING_FRAMES;
        let mut sorted = self.recent_frames;
        sorted.sort_unstable();
        let typical = sorted[UPLOAD_PACING_FRAMES / 2].as_secs_f64();
        self.limit_bytes = ((typical * BILLBOARD_GPU_UPLOAD_BYTES_PER_SECOND as f64) as usize)
            .clamp(
                BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME,
                BILLBOARD_GPU_UPLOAD_MAX_BYTES_PER_FRAME,
            );
    }

    /// Resets per-frame counters and reserves Base/Mid floors ONLY when those
    /// lanes have queued/staged upload work so an idle Base/Mid lane leaves the
    /// full cap available for Hero.
    pub fn begin_frame(&mut self, base_has_work: bool, mid_has_work: bool, mid_use_bc7: bool) {
        self.defer_oversized_hero =
            self.starved_floor_this_frame && (base_has_work || mid_has_work);
        self.starved_floor_this_frame = false;
        self.total_uploaded_bytes = 0;
        self.hero_uploaded_bytes = 0;
        self.base_uploaded_bytes = 0;
        self.mid_uploaded_bytes = 0;
        let mid_floor = if mid_use_bc7 {
            MID_UPLOAD_FLOOR_BYTES
        } else {
            crate::media_decode::MID_TILE_RGBA8_BYTES
        };
        self.mid_floor_bytes = mid_floor;
        self.base_reserved_floor = if base_has_work {
            BASE_UPLOAD_FLOOR_BYTES
        } else {
            0
        };
        self.mid_reserved_floor = if mid_has_work { mid_floor } else { 0 };
    }

    #[cfg(test)]
    pub fn total_uploaded_bytes(&self) -> usize {
        self.total_uploaded_bytes
    }

    /// Whether a Hero upload of `bytes` (including any `Hero -> Base` piggyback)
    /// fits within the shared cap minus active Base/Mid floors.
    ///
    /// Ordinary Hero uploads ALWAYS respect Base/Mid reservations. A single
    /// Hero larger than `hero_cap` is admitted ONLY on an otherwise empty frame
    /// (`total_uploaded_bytes == 0`) when Base/Mid floors were not starved on
    /// the preceding frame.
    pub fn can_upload_hero(&self, bytes: usize) -> bool {
        let hero_cap = self
            .limit_bytes
            .saturating_sub(self.base_reserved_floor)
            .saturating_sub(self.mid_reserved_floor);
        if self.total_uploaded_bytes.saturating_add(bytes) <= hero_cap {
            return true;
        }
        self.total_uploaded_bytes == 0 && !self.defer_oversized_hero
    }

    pub fn record_hero(&mut self, bytes: usize) {
        self.hero_uploaded_bytes = self.hero_uploaded_bytes.saturating_add(bytes);
        self.total_uploaded_bytes = self.total_uploaded_bytes.saturating_add(bytes);
    }

    pub fn record_hero_base_piggyback(&mut self, bytes: usize) {
        self.base_uploaded_bytes = self.base_uploaded_bytes.saturating_add(bytes);
        self.total_uploaded_bytes = self.total_uploaded_bytes.saturating_add(bytes);
    }

    /// Whether a Base tile upload fits strictly inside the combined cap
    /// (up to `BASE_UPLOAD_FLOOR_BYTES` regardless of Mid's reservation, and up
    /// to `limit_bytes - mid_reserved_floor` beyond the floor).
    pub fn can_upload_base(&self, bytes: usize) -> bool {
        if self.total_uploaded_bytes.saturating_add(bytes) > self.limit_bytes {
            return false;
        }
        if self.base_uploaded_bytes.saturating_add(bytes) <= BASE_UPLOAD_FLOOR_BYTES {
            return true;
        }
        let shared_cap = self.limit_bytes.saturating_sub(self.mid_reserved_floor);
        self.total_uploaded_bytes.saturating_add(bytes) <= shared_cap
    }

    pub fn note_base_blocked(&mut self) {
        if self.base_uploaded_bytes < self.base_reserved_floor {
            self.starved_floor_this_frame = true;
        }
    }

    pub fn record_base(&mut self, bytes: usize) {
        self.base_uploaded_bytes = self.base_uploaded_bytes.saturating_add(bytes);
        self.total_uploaded_bytes = self.total_uploaded_bytes.saturating_add(bytes);
    }

    /// Whether a Mid tile payload (excluding optional `Mid -> Base` piggybacks,
    /// which are checked separately via [`Self::can_upload_base`]) fits
    /// strictly inside the shared combined cap.
    pub fn can_upload_mid(&self, bytes: usize) -> bool {
        self.total_uploaded_bytes.saturating_add(bytes) <= self.limit_bytes
    }

    pub fn note_mid_blocked(&mut self) {
        if self.mid_uploaded_bytes < self.mid_reserved_floor {
            self.starved_floor_this_frame = true;
        }
    }

    pub fn record_mid(&mut self, bytes: usize) {
        self.mid_uploaded_bytes = self.mid_uploaded_bytes.saturating_add(bytes);
        self.total_uploaded_bytes = self.total_uploaded_bytes.saturating_add(bytes);
    }

    pub fn record_mid_base_piggyback(&mut self, bytes: usize) {
        self.base_uploaded_bytes = self.base_uploaded_bytes.saturating_add(bytes);
        self.total_uploaded_bytes = self.total_uploaded_bytes.saturating_add(bytes);
    }
}

/// Runs before anything uploads, so every tier and the renderer's own limit
/// share one allowance.
pub fn pace_gpu_uploads(
    time: Res<Time<Real>>,
    loading: Res<ImageLoadingState>,
    mut budget: ResMut<FrameUploadBudget>,
) {
    // A yielded GPU waits between frames on purpose. Those are not slow frames.
    if !loading.uploads_paused() {
        budget.pace(time.delta());
    }
}

/// Largest square side a video frame is decoded to.
///
/// Stills are decoded at source resolution, but a playing video replaces its
/// frame at its playback rate, so spending a large upload on one would waste
/// the budget on pixels discarded before they are seen.
pub const BILLBOARD_VIDEO_TEXTURE_SIDE: u32 = 1024;
const BILLBOARD_CAMERA_MOVE_THRESHOLD_SQUARED: f32 = 0.0025;
const BILLBOARD_CAMERA_ROTATION_DOT_THRESHOLD: f32 = 0.999_98;
/// How far ahead of the camera quality and priority decisions look, in
/// seconds of travel at the current velocity. Sized to cover a decode plus
/// its GPU upload so an image the camera is flying toward is decoded once,
/// at the resolution it needs on arrival, instead of being previewed low and
/// immediately re-decoded.
const BILLBOARD_QUALITY_LOOKAHEAD_SECONDS: f32 = 0.75;
/// Cap on the lookahead displacement, in scene reference distances. Without
/// it a fast cruise would place the projected camera far across the catalog
/// and ask for full quality nearly everywhere.
const BILLBOARD_QUALITY_LOOKAHEAD_MAX_STEPS: f32 = 12.0;
/// Maximum fine spatial cells yielding admissible candidates evaluated per
/// frame by the best-first search. Branch-and-bound normally proves top-K
/// optimality in a handful of cells; this bounds work when many nearby cells
/// admit candidates.
const BILLBOARD_PENDING_CELLS_PER_FRAME: usize = 192;
/// Higher upper bound on total fine cells scanned per frame, including cells
/// whose points are all blocked by the budget, so a small admissible image
/// sitting behind more than [`BILLBOARD_PENDING_CELLS_PER_FRAME`] blocked cells
/// is not permanently starved while still bounding worst-case per-frame CPU.
const BILLBOARD_PENDING_SCAN_CELLS_PER_FRAME: usize = 2048;
/// Fine cells per axis grouped into one coarse cell in [`SpatialPendingIndex`].
const COARSE_CELL_SPAN: i32 = 4;
/// How many times more an image must be worth than each resident it would
/// displace before a decode is started to replace them. See
/// [`DisplacementBar::ToStart`].
const BILLBOARD_REPLACEMENT_START_VALUE_RATIO: f32 = 4.0;

/// What an item's saved settings are kept under: `point:` and its key when
/// it has one, else its path. A path-keyed entry saved by an earlier version
/// is adopted under the key the first time the item is seen (see
/// [`crate::media_settings::MediaSettings::adopt`]).
pub fn settings_key(point_key: Option<&str>, path: &str) -> Arc<str> {
    match point_key {
        Some(key) => Arc::from(format!("point:{key}")),
        None => Arc::from(path),
    }
}

/// Every billboard is drawn at its layout's size times its growth.
#[derive(Component)]
#[require(BillboardGrowth)]
pub struct MediaBillboard {
    pub image_id: usize,
    pub point_key: Option<Arc<str>>,
    /// Revision of the primary file used by the playback streams.
    pub primary_rev: u64,
    /// What the item's saved settings are kept under.
    pub settings_key: Arc<str>,
    pub path: Arc<str>,
    pub is_video: bool,
    pub duration_seconds: Option<f32>,
    /// Source pixel dimensions, when the catalog knows them.
    pub source_size: Option<UVec2>,
    pub texture_side: u32,
    pub surface_assets: BillboardSurfaceAssets,
}

impl MediaBillboard {
    /// Half extents, in billboard-local units, of the picture inside the
    /// square billboard of `world_size`. Sources are letterboxed into the
    /// square with transparent padding, so a landscape picture leaves empty
    /// bands above and below it; an unknown size fills the square.
    ///
    /// Videos use the dimensions of the displayed frame or poster.
    pub fn content_half_extents(&self, world_size: f32) -> Vec2 {
        content_half_extents(self.source_size, world_size)
    }

    pub(crate) fn update_media(&mut self, point: &BillboardPoint) {
        self.update_identity_metadata(point);
        self.source_size = point.source_size;
    }

    pub(crate) fn update_identity_metadata(&mut self, point: &BillboardPoint) {
        self.point_key = point.point_key.clone();
        self.primary_rev = point.primary_rev;
        self.settings_key = point.settings_key();
        self.path = point.path.clone();
        self.is_video = point.is_video;
        self.duration_seconds = point.duration_seconds;
    }

    pub fn remove_assets(
        &self,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) {
        self.surface_assets.remove(images, materials);
    }
}

/// See [`MediaBillboard::content_half_extents`].
pub(crate) fn content_half_extents(source_size: Option<UVec2>, world_size: f32) -> Vec2 {
    let half_size = world_size * 0.5;
    match source_size {
        Some(size) if size.x > 0 && size.y > 0 => {
            let longest_side = size.max_element() as f32;
            size.as_vec2() / longest_side * half_size
        }
        _ => Vec2::splat(half_size),
    }
}

/// Marker on the child quad entity that renders a Hero billboard's image
/// surface, enabling disjoint in-place `MeshMaterial3d` / `Transform` swaps on
/// Hero-to-Hero visual refreshes without spawning an overlapping quad.
#[derive(Component)]
pub struct BillboardSurfaceEntity;

type BillboardSurfaceQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut MeshMaterial3d<StandardMaterial>,
        &'static mut Transform,
    ),
    (
        With<BillboardSurfaceEntity>,
        Without<MediaBillboard>,
        Without<FlyCamera>,
    ),
>;

/// Maximum active (non-paused) main-world frames a staged Hero surface may
/// wait for render-world `PreparedMaterial`, bind-group, and pipeline
/// readiness before expiring so a permanently failing material/pipeline cannot
/// hold VRAM or block Hero dispatch indefinitely.
const MAX_PENDING_READY_FRAMES: u32 = 300;

/// Main-world bridge tracking Hero materials staged for GPU preparation and
/// acknowledgements returned from the render world once each surface's
/// `PreparedMaterial`, bind-group slab, and Hero render pipeline(s) are ready
/// to draw.
#[derive(Resource, Default)]
pub struct HeroSurfaceReadinessBridge {
    /// True when the render world is active (or explicitly enabled in deferred
    /// readiness unit tests) so Hero promotions wait for GPU readiness acks
    /// instead of hiding Base on the submit frame.
    requires_render_ack: bool,
    /// Monotonic generation bumped whenever the scene camera's HDR,
    /// tonemapping, MSAA, or prepass components change so acknowledgements
    /// emitted against the previous view pipeline cannot commit before the new
    /// pipeline finishes compiling.
    view_pipeline_gen: u64,
    /// Warm-up entity whose specialized pipeline(s) in `PipelineCache` gate
    /// Hero promotion across startup and HDR/tonemapping/prepass switches.
    warmup_entity: Option<Entity>,
    /// Warm-up entities `(opaque, masked)` for the unified dual-tier atlas
    /// (`BaseBillboardMaterial`), gating `PointCloud` hiding until both forward
    /// and prepass atlas pipelines are compiled.
    atlas_warmup_entities: Option<(Entity, Entity)>,
    /// Currently staged Hero materials awaiting render-world preparation, keyed
    /// by `(image_id, stage_gen)`.
    pending_checks: HashMap<(usize, u64), AssetId<StandardMaterial>>,
    /// Acknowledgements `(image_id, stage_gen, view_pipeline_gen)` delivered
    /// from the render world on `ExtractSchedule` and consumed by
    /// [`commit_ready_hero_billboards`].
    ready_acks: Vec<(usize, u64, u64)>,
    /// Mirrored from render world for diagnostics/tests.
    hero_pipeline_ready: bool,
    /// True once both opaque and masked `BaseBillboardMaterial` pipelines are
    /// compiled for active scene views under `view_pipeline_gen`.
    atlas_pipeline_ready: bool,
}

impl HeroSurfaceReadinessBridge {
    pub fn new(requires_render_ack: bool) -> Self {
        Self {
            requires_render_ack,
            ..Default::default()
        }
    }

    pub fn requires_render_ack(&self) -> bool {
        self.requires_render_ack
    }

    pub fn view_pipeline_gen(&self) -> u64 {
        self.view_pipeline_gen
    }

    /// Invalidates in-flight readiness acknowledgements from prior view pipeline
    /// configurations after mutating camera HDR, tonemapping, prepass, or MSAA.
    pub fn bump_view_pipeline_gen(&mut self) {
        self.view_pipeline_gen = self.view_pipeline_gen.wrapping_add(1);
        self.hero_pipeline_ready = false;
        self.atlas_pipeline_ready = false;
    }

    pub fn set_warmup_entity(&mut self, entity: Entity) {
        self.warmup_entity = Some(entity);
    }

    pub fn set_atlas_warmup_entities(&mut self, opaque: Entity, masked: Entity) {
        self.atlas_warmup_entities = Some((opaque, masked));
    }

    /// True when the unified Base/Mid atlas pipelines are compiled for active
    /// scene views (or immediately true in headless tests without `RenderApp`).
    pub fn atlas_pipeline_ready(&self) -> bool {
        !self.requires_render_ack || self.atlas_pipeline_ready
    }

    pub fn register_pending(
        &mut self,
        image_id: usize,
        stage_gen: u64,
        material_id: AssetId<StandardMaterial>,
    ) {
        self.pending_checks
            .insert((image_id, stage_gen), material_id);
    }

    pub fn cancel_pending(&mut self, image_id: usize, stage_gen: u64) {
        self.pending_checks.remove(&(image_id, stage_gen));
    }

    pub fn prune_stale_checks(&mut self, mut keep: impl FnMut(usize, u64) -> bool) {
        self.pending_checks
            .retain(|&(image_id, stage_gen), _| keep(image_id, stage_gen));
    }

    #[cfg(test)]
    pub fn push_ready_ack_for_test(&mut self, image_id: usize, stage_gen: u64) {
        let view_gen = self.view_pipeline_gen;
        self.push_ready_ack_with_view_gen_for_test(image_id, stage_gen, view_gen);
    }

    #[cfg(test)]
    pub fn push_ready_ack_with_view_gen_for_test(
        &mut self,
        image_id: usize,
        stage_gen: u64,
        view_pipeline_gen: u64,
    ) {
        self.pending_checks.remove(&(image_id, stage_gen));
        self.ready_acks
            .push((image_id, stage_gen, view_pipeline_gen));
    }

    #[cfg(test)]
    pub fn pending_check_count(&self) -> usize {
        self.pending_checks.len()
    }

    #[cfg(test)]
    pub fn set_hero_pipeline_ready_for_test(&mut self, ready: bool) {
        self.hero_pipeline_ready = ready;
    }

    #[cfg(test)]
    pub fn set_atlas_pipeline_ready_for_test(&mut self, ready: bool) {
        self.atlas_pipeline_ready = ready;
    }
}

#[derive(Resource, Default)]
struct ExtractedHeroReadiness {
    warmup_entity: Option<MainEntity>,
    atlas_warmup_entities: Option<(MainEntity, MainEntity)>,
    view_pipeline_gen: u64,
    scene_cameras: Vec<MainEntity>,
    pending_checks: Vec<((usize, u64), AssetId<StandardMaterial>)>,
}

#[derive(Resource, Default)]
struct RenderHeroReadinessState {
    ready_for_main: Vec<(usize, u64, u64)>,
    hero_pipeline_ready: bool,
    atlas_pipeline_ready: bool,
}

/// Registers the render-world readiness probe that confirms Hero `GpuImage`,
/// `PreparedMaterial`, bind group slab, and specialized forward/prepass render
/// pipelines are compiled before Main World hides Tier-0 Base billboards.
pub struct HeroReadinessPlugin;

impl Plugin for HeroReadinessPlugin {
    fn build(&self, app: &mut App) {
        let has_render_app = app.get_sub_app_mut(RenderApp).is_some();
        app.insert_resource(HeroSurfaceReadinessBridge::new(has_render_app));
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<ExtractedHeroReadiness>()
                .init_resource::<RenderHeroReadinessState>()
                .add_systems(ExtractSchedule, extract_hero_surface_readiness)
                .add_systems(
                    Render,
                    check_hero_surface_readiness
                        .in_set(RenderSystems::PrepareBindGroups)
                        .after(write_material_bind_group_buffers),
                );
        }
    }
}

fn extract_hero_surface_readiness(
    mut main_world: ResMut<MainWorld>,
    mut extracted: ResMut<ExtractedHeroReadiness>,
    mut render_state: ResMut<RenderHeroReadinessState>,
) {
    extracted.scene_cameras.clear();
    let mut cam_query = main_world.query_filtered::<(Entity, &Camera), With<FlyCamera>>();
    for (entity, camera) in cam_query.iter(&main_world) {
        if camera.is_active {
            extracted.scene_cameras.push(MainEntity::from(entity));
        }
    }

    let Some(mut bridge) = main_world.get_resource_mut::<HeroSurfaceReadinessBridge>() else {
        extracted.warmup_entity = None;
        extracted.atlas_warmup_entities = None;
        extracted.pending_checks.clear();
        return;
    };
    bridge.requires_render_ack = true;
    let current_view_gen = bridge.view_pipeline_gen;
    let mut all_matched = true;
    for (image_id, stage_gen, ack_view_gen) in render_state.ready_for_main.drain(..) {
        if ack_view_gen == current_view_gen {
            bridge.pending_checks.remove(&(image_id, stage_gen));
            bridge.ready_acks.push((image_id, stage_gen, ack_view_gen));
        } else {
            all_matched = false;
        }
    }
    bridge.hero_pipeline_ready = render_state.hero_pipeline_ready
        && extracted.view_pipeline_gen == current_view_gen
        && all_matched;
    bridge.atlas_pipeline_ready =
        render_state.atlas_pipeline_ready && extracted.view_pipeline_gen == current_view_gen;
    extracted.warmup_entity = bridge.warmup_entity.map(MainEntity::from);
    extracted.atlas_warmup_entities = bridge
        .atlas_warmup_entities
        .map(|(o, m)| (MainEntity::from(o), MainEntity::from(m)));
    extracted.view_pipeline_gen = current_view_gen;
    extracted.pending_checks.clear();
    extracted
        .pending_checks
        .extend(bridge.pending_checks.iter().map(|(&k, &v)| (k, v)));
}

#[allow(clippy::too_many_arguments)]
fn check_hero_surface_readiness(
    extracted: Res<ExtractedHeroReadiness>,
    mut render_state: ResMut<RenderHeroReadinessState>,
    render_materials: Res<ErasedRenderAssets<PreparedMaterial>>,
    bind_group_allocators: Res<MaterialBindGroupAllocators>,
    pipeline_cache: Res<PipelineCache>,
    views: Query<(&ExtractedView, Has<TemporalJitter>)>,
    alpha_mask_phases: Res<ViewBinnedRenderPhases<AlphaMask3d>>,
    specialized_cache: Res<SpecializedMaterialPipelineCache>,
    prepass_phases: Option<Res<ViewBinnedRenderPhases<AlphaMask3dPrepass>>>,
    opaque_prepass_phases: Option<Res<ViewBinnedRenderPhases<Opaque3dPrepass>>>,
    prepass_cache: Option<Res<SpecializedPrepassMaterialPipelineCache>>,
    mut prev_view_jitter: Local<HashMap<RetainedViewEntity, bool>>,
) {
    let mut checked_views = 0usize;
    let mut hero_all_ready = extracted.warmup_entity.is_some();
    let mut atlas_all_ready = extracted.atlas_warmup_entities.is_some();
    let mut seen_views = Vec::new();
    for (view, has_jitter) in &views {
        if !extracted
            .scene_cameras
            .contains(&view.retained_view_entity.main_entity)
            || !alpha_mask_phases.contains_key(&view.retained_view_entity)
        {
            continue;
        }
        checked_views += 1;
        seen_views.push(view.retained_view_entity);
        // Hold readiness for one frame whenever `TemporalJitter` attaches or
        // detaches (e.g. DLSS toggling in `ManageViews`), so no ack is emitted
        // for the previous jitter pipeline while the newly specialized pipeline
        // compiles.
        let jitter_toggled = prev_view_jitter
            .insert(view.retained_view_entity, has_jitter)
            .is_some_and(|was| was != has_jitter);
        if jitter_toggled {
            hero_all_ready = false;
            atlas_all_ready = false;
            continue;
        }
        let view_spec = specialized_cache.get(&view.retained_view_entity);
        let view_prepass = prepass_cache
            .as_deref()
            .and_then(|cache| cache.get(&view.retained_view_entity));
        let has_alpha_prepass = prepass_phases
            .as_deref()
            .is_some_and(|phases| phases.contains_key(&view.retained_view_entity));
        let has_opaque_prepass = opaque_prepass_phases
            .as_deref()
            .is_some_and(|phases| phases.contains_key(&view.retained_view_entity));

        if let Some(warmup) = extracted.warmup_entity {
            let forward_ready = view_spec
                .and_then(|cache| cache.get(&warmup))
                .is_some_and(|&(_, pid)| pipeline_cache.get_render_pipeline(pid).is_some());
            if !forward_ready {
                hero_all_ready = false;
            } else if has_alpha_prepass {
                let prepass_ready = view_prepass
                    .and_then(|cache| cache.get(&warmup))
                    .is_some_and(|&(_, pid)| pipeline_cache.get_render_pipeline(pid).is_some());
                if !prepass_ready {
                    hero_all_ready = false;
                }
            }
        }

        if let Some((atlas_opaque, atlas_masked)) = extracted.atlas_warmup_entities {
            let opaque_fwd = view_spec
                .and_then(|cache| cache.get(&atlas_opaque))
                .is_some_and(|&(_, pid)| pipeline_cache.get_render_pipeline(pid).is_some());
            let masked_fwd = view_spec
                .and_then(|cache| cache.get(&atlas_masked))
                .is_some_and(|&(_, pid)| pipeline_cache.get_render_pipeline(pid).is_some());
            let opaque_pre = !has_opaque_prepass
                || view_prepass
                    .and_then(|cache| cache.get(&atlas_opaque))
                    .is_some_and(|&(_, pid)| pipeline_cache.get_render_pipeline(pid).is_some());
            let masked_pre = !has_alpha_prepass
                || view_prepass
                    .and_then(|cache| cache.get(&atlas_masked))
                    .is_some_and(|&(_, pid)| pipeline_cache.get_render_pipeline(pid).is_some());
            if !(opaque_fwd && masked_fwd && opaque_pre && masked_pre) {
                atlas_all_ready = false;
            }
        }
    }
    prev_view_jitter.retain(|view_entity, _| seen_views.contains(view_entity));
    let hero_ready = checked_views > 0 && hero_all_ready;
    let atlas_ready = checked_views > 0 && atlas_all_ready;
    render_state.hero_pipeline_ready = hero_ready;
    render_state.atlas_pipeline_ready = atlas_ready;
    if !hero_ready {
        return;
    }
    let Some(std_allocator) = bind_group_allocators.get(&TypeId::of::<StandardMaterial>()) else {
        return;
    };
    for &((image_id, stage_gen), material_id) in &extracted.pending_checks {
        let ready_to_draw = render_materials
            .get(material_id.untyped())
            .and_then(|prepared| std_allocator.get(prepared.binding.group))
            .and_then(|slab| slab.bind_group())
            .is_some();
        if ready_to_draw {
            render_state
                .ready_for_main
                .push((image_id, stage_gen, extracted.view_pipeline_gen));
        }
    }
}

/// Spawns the invisible `NoFrustumCulling` warm-up quad using Hero's exact
/// `StandardMaterial` pipeline key (`AlphaMode::Mask(0.05)`, `unlit: true`,
/// `cull_mode: None`) and active `TextureFormat` so the Hero render pipeline(s)
/// compile ahead of the first Hero promotion and re-gate automatically whenever
/// HDR, tonemapping, MSAA, or prepass settings change.
pub fn spawn_hero_pipeline_warmup(
    commands: &mut Commands,
    billboard_mesh: &Handle<Mesh>,
    format: BillboardTextureFormat,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
) -> Entity {
    let decoded = DecodedImage::full(4, vec![0u8; 4 * 4 * 4]);
    let surface = encode_billboard_surface(&decoded, format)
        .surface
        .expect("4x4 warmup surface");
    let texture_handle = images.add(billboard_surface_to_bevy_image(surface));
    let material_handle = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(texture_handle),
        alpha_mode: BILLBOARD_SURFACE_ALPHA_MODE,
        cull_mode: None,
        unlit: true,
        ..default()
    });
    commands
        .spawn((
            Mesh3d(billboard_mesh.clone()),
            MeshMaterial3d(material_handle),
            Transform::from_scale(Vec3::splat(1e-4)),
            Visibility::Inherited,
            NoFrustumCulling,
            Name::new("hero pipeline warmup"),
        ))
        .id()
}

/// The one quad, texture and material that draw a billboard's image.
///
/// A billboard used to own a grid of these. Collapsing to one surface is
/// what removes the seam (see [`BillboardSurface`]); it also cuts the mean
/// billboard from 14.4 draw calls to 1.
#[derive(Clone, Default)]
pub struct BillboardSurfaceAssets {
    /// `None` before the surface has been attached, and for the degenerate
    /// decode that produced no image pixels at all.
    pub entity: Option<Entity>,
    pub texture_handle: Option<Handle<Image>>,
    pub material_handle: Option<Handle<StandardMaterial>>,
}

impl BillboardSurfaceAssets {
    pub(crate) fn remove(
        &self,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) {
        if let Some(material) = &self.material_handle {
            materials.remove(material.id());
        }
        if let Some(texture) = &self.texture_handle {
            if let Some(removed) = images.remove(texture.id()) {
                if removed
                    .data
                    .as_ref()
                    .is_some_and(|d| d.len() >= 1024 * 1024)
                {
                    drop_in_background_if_ready(removed);
                }
            }
        }
    }
}

/// Strings are shared (`Arc<str>`) because the whole point list is cloned
/// into the loading state on every catalog snapshot; with 50k points, owned
/// strings made that clone alone cost tens of milliseconds on the main
/// thread.
#[derive(Clone)]
pub struct BillboardPoint {
    pub semantic_target_eligible: bool,
    pub image_id: usize,
    pub point_key: Option<Arc<str>>,
    pub status: PointStatus,
    pub path: Arc<str>,
    pub display_face_path: Option<Arc<str>>,
    pub position: Vec3,
    /// Underlying continuous coordinates in cube units when the layout
    /// snapped `position` (e.g. even grid), for distance-indicator overlays.
    pub metric_position: Option<Vec3>,
    /// Size relative to a full billboard: below 1 for the small previews a
    /// closed folder shows.
    pub scale: f32,
    pub score: Option<f32>,
    pub is_query: bool,
    pub is_video: bool,
    pub duration_seconds: Option<f32>,
    /// Source pixel dimensions, when the catalog knows them. Used to charge
    /// a texture against the VRAM budget *before* it is decoded, so a burst
    /// of scheduled loads cannot overshoot the budget on arrival.
    pub source_size: Option<UVec2>,
    /// Human-readable dimension value backing each axis (e.g. an acquisition
    /// date or seed), aligned to the currently selected X/Y/Z dimensions;
    /// `None` where an axis has no dimension assigned.
    pub coordinate_labels: [Option<Arc<str>>; 3],
    /// Bumped by the host whenever this item's visual media changes, so the
    /// texture and what is derived from it reload.
    pub media_rev: u64,
    pub primary_rev: u64,
    /// What an item with no picture of its own is drawn as.
    pub tile: Option<crate::kind_tile::TileFace>,
}

/// Provisional VRAM side for unprobed media before dimensions arrive.
/// Sized close enough to typical images to prevent unprobed far billboards from
/// oversubscribing tight free gaps while still fitting small catalogs inside a
/// modest budget.
const BILLBOARD_UNKNOWN_SOURCE_SIDE: u32 = 2048;

impl BillboardPoint {
    pub(crate) fn update_projection_metadata(&mut self, point: &ProjectionPoint) {
        self.semantic_target_eligible = point.semantic_target_eligible;
        self.point_key = point.point_key.as_deref().map(Arc::from);
        self.path = Arc::from(point.path.as_str());
        self.display_face_path = point.display_face_path().map(Arc::from);
        self.status = point.status;
        self.score = crate::scores::normalized_score(point.score);
        self.is_video = point.media_type == "video";
        self.duration_seconds = point.duration_seconds;
        self.tile = crate::kind_tile::face_for(point);
        self.source_size = if self.tile.is_some() {
            Some(UVec2::splat(crate::kind_tile::TILE_SIDE))
        } else {
            point.width.zip(point.height).map(|(w, h)| UVec2::new(w, h))
        };
        self.coordinate_labels =
            std::array::from_fn(|axis| point.coordinate_labels[axis].as_deref().map(Arc::from));
        self.metric_position = point.metric_position.map(Vec3::from_array);
        self.media_rev = point.media_rev;
        self.primary_rev = point.playback_revision();
    }

    pub fn is_decodable(&self) -> bool {
        !self.is_query
            && (self.tile.is_some()
                || (matches!(self.status, PointStatus::Ready | PointStatus::Generating)
                    && self.display_face_path.is_some()))
    }

    pub(crate) fn decodes_video_still(&self) -> bool {
        self.status == PointStatus::Ready
            && self.is_video
            && self.tile.is_none()
            && self.display_face_path.as_deref() == Some(self.path.as_ref())
    }

    fn visual(&self) -> BillboardVisual {
        BillboardVisual {
            point_key: self.point_key.clone(),
            face_path: self.display_face_path.clone(),
            media_rev: self.media_rev,
            tile: self.tile.clone(),
            status: self.status,
            video_still: self.decodes_video_still(),
        }
    }

    pub(crate) fn same_item(&self, other: &Self) -> bool {
        self.point_key == other.point_key && (self.point_key.is_some() || self.path == other.path)
    }

    /// What the point's settings are kept under: its key when it has one,
    /// else its path.
    pub fn settings_key(&self) -> Arc<str> {
        settings_key(self.point_key.as_deref(), &self.path)
    }

    /// VRAM this point's texture will occupy once resident.
    ///
    /// Counts only the image rectangle, which is all the decode encodes: a
    /// portrait image on a square canvas leaves a wide letterbox margin that
    /// is never encoded or uploaded.
    #[cfg(test)]
    pub fn texture_bytes(&self, format: BillboardTextureFormat) -> usize {
        estimated_texture_bytes(self.source_size, format, 0)
    }

    pub(crate) fn texture_bytes_capped(
        &self,
        format: BillboardTextureFormat,
        max_texture_side: u32,
    ) -> usize {
        if self.decodes_video_still() {
            let side = crate::media_decode::video_decode_side(max_texture_side);
            return billboard_surface_bytes(UVec2::splat(side), format);
        }
        estimated_texture_bytes(self.source_size, format, max_texture_side)
    }
}

fn fitted_source_size(source: UVec2, max_texture_side: u32) -> UVec2 {
    if max_texture_side == 0 || source.x == 0 || source.y == 0 {
        return source;
    }
    let source_side = source.x.max(source.y);
    let target_side = source_side.min(max_texture_side.max(1));
    if target_side == source_side {
        return source;
    }
    let scale = target_side as f32 / source_side as f32;
    let width = ((source.x as f32 * scale).round() as u32).clamp(1, target_side);
    let height = ((source.y as f32 * scale).round() as u32).clamp(1, target_side);
    UVec2::new(width, height)
}

fn estimated_texture_bytes(
    size: Option<UVec2>,
    format: BillboardTextureFormat,
    max_texture_side: u32,
) -> usize {
    let source = size.unwrap_or(UVec2::splat(BILLBOARD_UNKNOWN_SOURCE_SIDE));
    billboard_surface_bytes(fitted_source_size(source, max_texture_side), format)
}

#[derive(Clone, PartialEq, Eq)]
struct BillboardVisual {
    point_key: Option<Arc<str>>,
    face_path: Option<Arc<str>>,
    media_rev: u64,
    tile: Option<crate::kind_tile::TileFace>,
    status: PointStatus,
    video_still: bool,
}

#[derive(Resource)]
pub struct BillboardMesh(pub Handle<Mesh>);

/// World-space size of a billboard's square mesh, needed to scale and
/// position its coordinate label relative to it.
#[derive(Resource)]
pub struct BillboardWorldSize(pub f32);

/// Human-readable name of the dimension currently assigned to each of the
/// X/Y/Z projection axes (e.g. "Seed", "Acquisition Date"); `None` where an
/// axis has no dimension assigned. Updated whenever the projection reloads
/// with a different axis selection.
#[derive(Resource, Default)]
pub struct BillboardAxisLabels(pub [Option<String>; 3]);

/// Font used to render each billboard's coordinate label; shared with the
/// axis gizmo and video control labels. `None` when the bundled font failed
/// to load, in which case no coordinate labels are rendered.
#[derive(Resource)]
pub struct BillboardLabelFont(pub Option<LabelFont>);

/// Marker for a billboard's coordinate-text child entity, toggled by the
/// "Show coordinates" checkbox.
#[derive(Component)]
pub struct BillboardCoordinateLabel;

#[derive(Component)]
pub(crate) struct BillboardCoordinateLabelReady([Option<Arc<str>>; 3]);

/// A billboard whose point left the scene, handed back to the caller of
/// [`ImageLoadingState::update_points`], which owns taking it off screen.
pub struct RetiredBillboard {
    pub image_id: usize,
    pub entity: Entity,
    pub scale: f32,
    pub surface_assets: BillboardSurfaceAssets,
}

#[derive(Resource)]
pub struct ImageLoadingState {
    pending: SpatialPendingIndex,
    scored_points: usize,
    /// Bumped whenever the point set is replaced or updated, so systems
    /// that derive per-billboard state from points know to refresh it.
    points_revision: u64,
    coverage_revision: u64,
    in_flight: HashMap<usize, InFlightLoad>,
    /// Hero surfaces submitted to Bevy's asset stores (`Assets<Image>` and
    /// `Assets<StandardMaterial>`) while awaiting render-world preparation
    /// (`GpuImage` + `PreparedMaterial` + compiled Hero render pipeline) before
    /// spawning the Hero entity and hiding Base/PointCloud atomically.
    pending_ready: HashMap<usize, PendingReadyHero>,
    /// Staged Hero surfaces invalidated by catalog/point updates that lacked
    /// direct `&mut Assets<Image>` access; drained and freed on the same frame.
    stale_pending_surfaces: Vec<UploadedBillboardSurface>,
    next_stage_gen: u64,
    catalog_gen: u64,
    loaded: HashMap<usize, LoadedBillboardRecord>,
    /// Residents whose bounds come from the displayed video, a fallback
    /// card, or a preserved prior surface. Catalog patches leave those
    /// bounds in place until the surface is replaced.
    preserved_surface_sizes: HashSet<usize>,
    failed: HashMap<usize, BillboardVisual>,
    /// The files that cannot be shown, whose items are drawn as cards.
    pub(crate) broken: BrokenFiles,
    completed: CompletedWork<ImageLoadResult>,
    decode_workers: Arc<AtomicUsize>,
    /// Active post-Hero Mid piggyback tails still running on worker threads
    /// after Hero completion was pushed to `completed`, so scheduler admission
    /// and `yield_complete()` never under-count them.
    piggyback_tail_active: Arc<AtomicUsize>,
    effective_budget_override: Option<usize>,
    gpu_yield: bool,
    budget_draining: bool,
    /// Latest live visibility and perceptual quality summary emitted by
    /// [`BillboardTierStore::classify_frame`] (replaces the old periodic scan timer).
    last_visibility: Option<FrameVisibilitySummary>,
    /// Exact Hero schedulable count from the latest classifier pass, when active.
    last_schedulable_hero: Option<usize>,
    /// VRAM ceiling for resident Hero billboard textures (the user's slider
    /// minus the Tier-0 base atlas reservation).
    texture_budget_bytes: usize,
    /// Full user/session VRAM budget before subtracting the Tier-0 base atlas.
    total_texture_budget_bytes: usize,
    max_in_flight: usize,
    /// User-configured resolution cap (`0` = uncapped), synced each scheduling
    /// frame from [`BillboardControls`] so byte reservations match actual
    /// decode sizes.
    max_texture_side: u32,
    /// Device maximum 2D texture side, synced from [`BillboardTextureEncoding`].
    device_max_texture_side: u32,
    /// Format decodes encode their surface in, decided once from the
    /// negotiated render device.
    texture_format: BillboardTextureFormat,
    /// Actual decoded bytes observed for unprobed points (`source_size: None`)
    /// so a discarded or evicted unprobed image is not re-estimated at the
    /// provisional default on the next frame. Keyed to the observed visual so
    /// a path or media revision change drops the stale size.
    observed_bytes: HashMap<usize, ObservedTextureBytes>,
    last_reported_completed: usize,
    last_upload_count: usize,
    last_upload_bytes: usize,
    /// Running total of how alpha classification encoded every image
    /// decoded this run.
    encode_tally: SurfaceEncodeTally,
    /// Running total of evictions and the work they cost this run.
    cache_churn: BillboardCacheChurn,
    /// Images evicted from the current catalog, so a later admission of one
    /// can be counted as a reload. Cleared with the catalog, because image
    /// ids are only unique within one.
    evicted_ids: HashSet<usize>,
    /// Suppresses periodic stdout progress summaries during headless
    /// in-memory benchmarks.
    #[cfg(test)]
    quiet_progress_logs: bool,
    /// Disables the wall-clock `BILLBOARD_RECEIVE_FRAME_BUDGET` guard during
    /// deterministic in-memory benchmark runs so host CPU jitter cannot alter
    /// per-frame receive counts.
    #[cfg(test)]
    ignore_receive_time_budget: bool,
}

struct ObservedTextureBytes {
    visual: BillboardVisual,
    texture_limit: u32,
    format: BillboardTextureFormat,
    bytes: usize,
}

struct InFlightLoad {
    point: BillboardPoint,
    texture_limit: u32,
    /// Cancels this decode when its billboard is evicted before it finishes.
    cancel: CancelToken,
    /// Residents this load was scheduled to displace. They stay on screen
    /// until it lands, but their room is already spoken for: no other load
    /// may count on it, and the budget treats it as freed.
    reserved_victims: Vec<usize>,
}

struct LoadedBillboardRecord {
    point: BillboardPoint,
    visual: BillboardVisual,
    resident_bytes: usize,
    entity: Entity,
    texture_side: u32,
    texture_limit: u32,
    surface_assets: BillboardSurfaceAssets,
}

struct PendingReadyHero {
    stage_gen: u64,
    catalog_gen: u64,
    point: BillboardPoint,
    visual: BillboardVisual,
    resident_bytes: usize,
    texture_side: u32,
    texture_limit: u32,
    uploaded_surface: Option<UploadedBillboardSurface>,
    used_fallback: bool,
    video_source_size: Option<UVec2>,
    into_free_room: bool,
    /// Residents reserved for displacement on commit so cancelling a staged
    /// Hero never evicts live billboards prematurely.
    reserved_victims: Vec<usize>,
    /// Active (non-paused) frames elapsed while awaiting GPU readiness ack.
    pending_frames: u32,
}

struct ImageLoadResult {
    point: BillboardPoint,
    texture_limit: u32,
    /// How alpha classification encoded this image, captured at decode time.
    ///
    /// Held separately from `result` because the surface is moved out of it
    /// on upload, so the decoded image is not intact by the time the
    /// receiving system finishes with it.
    encode_tally: SurfaceEncodeTally,
    /// Set once the tally has been folded into the run total, so a result
    /// revisited across frames is counted exactly once.
    encode_tally_counted: bool,
    result: Result<DecodedBillboardImage, LoadError>,
    /// Set when the worker stopped early because the load was cancelled. The
    /// receiving system drops such results without recording a failure: the
    /// image did not fail to decode, it simply stopped being wanted.
    cancel: CancelToken,
    /// Set once the surface has been uploaded, which happens in a single
    /// step: unlike the tile grid this replaced, there is no partial state
    /// to carry across frames.
    uploaded_surface: Option<UploadedBillboardSurface>,
    /// True when an unreadable `Generating` live preview fell back to a
    /// procedural StatusCard instead of decoding the preview file.
    used_fallback: bool,
    /// Optional 128x128 Tier-0 base tile encoded from the same decoded pixels
    /// so future Hero eviction demotes cleanly without re-decoding.
    base_tile: Option<EncodedBaseTile>,
}

#[cfg(test)]
struct DecodedBillboardOutcome {
    image: crate::media_decode::DecodedImage,
    used_fallback: bool,
}

struct UploadedBillboardSurface {
    layout: BillboardSurfaceLayout,
    texture_handle: Handle<Image>,
    material_handle: Handle<StandardMaterial>,
    bytes: usize,
}

/// Where a billboard's surface sits on its square, in texel coordinates.
#[derive(Clone, Copy)]
struct BillboardSurfaceLayout {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct SchedulingView {
    pub(crate) position: Vec3,
    pub(crate) forward: Vec3,
    /// Where the camera is expected to be after
    /// [`BILLBOARD_QUALITY_LOOKAHEAD_SECONDS`] of travel at its current
    /// velocity, clamped to [`BILLBOARD_QUALITY_LOOKAHEAD_MAX_STEPS`] scene
    /// steps. Equal to `position` when the camera is stationary.
    pub(crate) lookahead_position: Vec3,
}

impl SchedulingView {
    /// Distance from `position` to the camera's approach segment
    /// `[position, lookahead_position]` and the best alignment with `forward`
    /// from either endpoint.
    ///
    /// Evaluating the segment rather than only the nearer endpoint prevents a
    /// point directly ahead of the camera from flipping to behind-camera
    /// alignment once `lookahead_position` passes it during flight.
    pub(crate) fn approach_distance_and_alignment(self, position: Vec3) -> (f32, f32) {
        let travel = self.lookahead_position - self.position;
        let travel_len_sq = travel.length_squared();
        let closest_on_segment = if travel_len_sq <= f32::EPSILON {
            self.position
        } else {
            let t = ((position - self.position).dot(travel) / travel_len_sq).clamp(0.0, 1.0);
            self.position + travel * t
        };
        let distance = position.distance(closest_on_segment);
        let align_from = |origin: Vec3| {
            let offset = position - origin;
            let len = offset.length();
            if len <= f32::EPSILON {
                1.0
            } else {
                (offset / len).dot(self.forward)
            }
        };
        let alignment = if travel_len_sq <= f32::EPSILON {
            align_from(self.position)
        } else {
            align_from(self.position).max(align_from(self.lookahead_position))
        };
        (distance, alignment)
    }
}

#[derive(Clone, Copy)]
pub struct BillboardFacingSnapshot {
    position: Vec3,
    rotation: Quat,
    axis: BillboardFacingAxis,
}

/// A pending point identified by where it sits in the index, so it can be
/// evaluated by the candidate search without being removed and then put back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PendingCandidate {
    cell: SpatialCell,
    index: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct SpatialCell {
    x: i32,
    y: i32,
    z: i32,
}

impl SpatialCell {
    fn coarse(self) -> Self {
        Self {
            x: self.x.div_euclid(COARSE_CELL_SPAN),
            y: self.y.div_euclid(COARSE_CELL_SPAN),
            z: self.z.div_euclid(COARSE_CELL_SPAN),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SearchNodeKind {
    Coarse(SpatialCell),
    Fine(SpatialCell),
}

/// A coarse or fine spatial cell waiting to be explored by the branch-and-bound
/// candidate search, ordered by the maximum utility any point inside it could
/// achieve. Ties fall back to deterministic node order.
struct SearchNode {
    bound: f32,
    kind: SearchNodeKind,
}

impl Ord for SearchNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.bound
            .total_cmp(&other.bound)
            .then_with(|| other.kind.cmp(&self.kind))
    }
}

impl PartialOrd for SearchNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for SearchNode {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for SearchNode {}

#[derive(Default)]
struct PendingCell {
    points: Vec<BillboardPoint>,
    scored_count: usize,
}

#[derive(Default)]
struct CoarsePendingCell {
    fine_cells: Vec<SpatialCell>,
    scored_count: usize,
}

/// Pending-load spatial index for a whole point set, built ahead of the scene
/// change it is for (on the catalog load thread), which then costs only what
/// is loaded.
pub struct PreparedPendingIndex {
    index: SpatialPendingIndex,
    scored_points: usize,
    /// No two points share an image id.
    pub(crate) unique: bool,
}

impl PreparedPendingIndex {
    pub fn new(points: Vec<BillboardPoint>) -> Self {
        let scored_points = points.iter().filter(|point| point.score.is_some()).count();
        let ids: HashSet<_> = points.iter().map(|point| point.image_id).collect();
        Self {
            unique: ids.len() == points.len(),
            index: SpatialPendingIndex::new(points),
            scored_points,
        }
    }

    /// Changes how one point is to be loaded.
    pub(crate) fn change(&mut self, image_id: usize, change: impl FnOnce(&mut BillboardPoint)) {
        if let Some(mut point) = self.index.remove(image_id) {
            change(&mut point);
            self.index.insert(point);
        }
    }
}

/// Points with no texture yet, organized in a two-level coarse/fine spatial
/// grid so branch-and-bound search finds the highest-utility admissible
/// candidates in bounded time regardless of camera position, empty cavities,
/// or distant outliers.
pub struct SpatialPendingIndex {
    cell_size: f32,
    cells: HashMap<SpatialCell, PendingCell>,
    coarse_cells: HashMap<SpatialCell, CoarsePendingCell>,
    slots: HashMap<usize, PendingCandidate>,
    len: usize,
    /// Per-frame priority queue scratch, kept to reuse its allocation.
    walk_heap: BinaryHeap<SearchNode>,
}

pub fn create_billboard_mesh(meshes: &mut Assets<Mesh>, world_size: f32) -> BillboardMesh {
    BillboardMesh(meshes.add(Rectangle::new(world_size, world_size)))
}

impl ImageLoadingState {
    pub fn new(
        points: Vec<BillboardPoint>,
        texture_budget_bytes: usize,
        max_in_flight: usize,
        _max_texture_side: u32,
    ) -> Self {
        let pending = PreparedPendingIndex::new(points);
        Self {
            pending: pending.index,
            scored_points: pending.scored_points,
            points_revision: 0,
            coverage_revision: 0,
            in_flight: HashMap::new(),
            pending_ready: HashMap::new(),
            stale_pending_surfaces: Vec::new(),
            next_stage_gen: 0,
            catalog_gen: 0,
            loaded: HashMap::new(),
            preserved_surface_sizes: HashSet::new(),
            failed: HashMap::new(),
            broken: BrokenFiles::default(),
            completed: CompletedWork::default(),
            decode_workers: Arc::default(),
            piggyback_tail_active: Arc::default(),
            effective_budget_override: None,
            gpu_yield: false,
            budget_draining: false,
            last_visibility: None,
            last_schedulable_hero: None,
            texture_budget_bytes,
            total_texture_budget_bytes: texture_budget_bytes,
            max_in_flight: max_in_flight.max(1),
            max_texture_side: 0,
            device_max_texture_side: 0,
            texture_format: BillboardTextureFormat::default(),
            observed_bytes: HashMap::new(),
            last_reported_completed: 0,
            last_upload_count: 0,
            last_upload_bytes: 0,
            encode_tally: SurfaceEncodeTally::default(),
            cache_churn: BillboardCacheChurn::default(),
            evicted_ids: HashSet::new(),
            #[cfg(test)]
            quiet_progress_logs: false,
            #[cfg(test)]
            ignore_receive_time_budget: false,
        }
    }

    /// Configures negotiated GPU encoding and max texture side ahead of the
    /// initial [`BillboardTierStore`] build so startup VRAM weights match runtime.
    pub(crate) fn configure_encoding(
        &mut self,
        encoding: BillboardTextureEncoding,
        max_texture_side: u32,
    ) {
        self.texture_format = encoding.format;
        self.device_max_texture_side = encoding.max_texture_side;
        self.max_texture_side = max_texture_side;
    }

    /// Replaces every loading structure for a new point set, with the
    /// pending index already built off-thread. The outgoing state (tens of thousands of points and their hash maps for
    /// a large catalog) is dropped on a background thread so its
    /// deallocation does not land in this frame either.
    pub fn reset_with_pending(
        &mut self,
        pending: PreparedPendingIndex,
        texture_budget_bytes: usize,
        max_in_flight: usize,
        _max_texture_side: u32,
    ) {
        let outgoing_pending = std::mem::replace(&mut self.pending, pending.index);
        self.scored_points = pending.scored_points;
        self.points_revision += 1;
        self.coverage_revision += 1;
        self.catalog_gen += 1;
        let outgoing_in_flight = std::mem::take(&mut self.in_flight);
        let outgoing_pending_ready = std::mem::take(&mut self.pending_ready);
        for (_, mut pending) in outgoing_pending_ready {
            if let Some(surface) = pending.uploaded_surface.take() {
                self.stale_pending_surfaces.push(surface);
            }
        }
        let outgoing_loaded = std::mem::take(&mut self.loaded);
        self.preserved_surface_sizes.clear();
        // Every decode for the outgoing catalog is now pointless work.
        for load in outgoing_in_flight.values() {
            load.cancel.cancel();
        }
        self.failed.clear();
        self.evicted_ids.clear();
        self.observed_bytes.clear();
        self.completed = CompletedWork::default();
        self.last_visibility = None;
        self.last_schedulable_hero = None;
        self.texture_budget_bytes = self
            .effective_budget_override
            .unwrap_or(texture_budget_bytes);
        self.total_texture_budget_bytes = self.texture_budget_bytes;
        self.max_in_flight = max_in_flight.max(1);
        self.last_reported_completed = 0;
        self.last_upload_count = 0;
        self.last_upload_bytes = 0;
        spawn_background(move || {
            drop(outgoing_pending);
            drop(outgoing_in_flight);
            drop(outgoing_loaded);
        });
    }

    pub fn clear_staged_uploads(
        &mut self,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) {
        while let Some(completed) = self.completed.pop_front() {
            remove_uploaded_billboard_surface(&completed.uploaded_surface, images, materials);
        }
        for (_, pending) in self.pending_ready.drain() {
            remove_uploaded_billboard_surface(&pending.uploaded_surface, images, materials);
        }
        self.drain_stale_pending_surfaces(images, materials, None);
    }

    pub(crate) fn drain_stale_pending_surfaces(
        &mut self,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
        readiness: Option<&mut HeroSurfaceReadinessBridge>,
    ) {
        for surface in self.stale_pending_surfaces.drain(..) {
            remove_uploaded_billboard_surface(&Some(surface), images, materials);
        }
        if let Some(bridge) = readiness {
            let pending_ready = &self.pending_ready;
            bridge.prune_stale_checks(|image_id, stage_gen| {
                pending_ready
                    .get(&image_id)
                    .is_some_and(|pending| pending.stage_gen == stage_gen)
            });
        }
    }

    /// Adopts new positions and queues individual visual replacements. A
    /// resident's old texture stays attached until its replacement is uploaded.
    /// Duplicate image IDs cannot share a loading slot.
    pub fn update_points(&mut self, points: Vec<BillboardPoint>) -> Option<Vec<RetiredBillboard>> {
        let points = PreparedPendingIndex::new(points);
        points.unique.then(|| self.adopt_points(points))
    }

    /// [`Self::update_points`] for points indexed ahead, which must be
    /// [`PreparedPendingIndex::unique`].
    pub(crate) fn adopt_points(&mut self, points: PreparedPendingIndex) -> Vec<RetiredBillboard> {
        self.scored_points = points.scored_points;
        let mut points = points.index;

        self.in_flight.retain(|id, load| {
            let Some(next) = points
                .get(*id)
                .filter(|next| next.visual() == load.point.visual())
            else {
                load.cancel.cancel();
                return false;
            };
            load.point = next.clone();
            true
        });
        let stale_pending_surfaces = &mut self.stale_pending_surfaces;
        self.pending_ready.retain(|id, pending| {
            let Some(next) = points
                .get(*id)
                .filter(|next| next.same_item(&pending.point) && next.visual() == pending.visual)
            else {
                if let Some(surface) = pending.uploaded_surface.take() {
                    stale_pending_surfaces.push(surface);
                }
                return false;
            };
            pending.point = next.clone();
            true
        });
        self.failed.retain(|id, failed| {
            !self.loaded.contains_key(id)
                && points
                    .get(*id)
                    .is_some_and(|point| point.visual() == *failed)
        });
        self.observed_bytes.retain(|id, observed| {
            points.get(*id).is_some_and(|point| {
                point.source_size.is_none() && point.visual() == observed.visual
            })
        });
        let mut retired = Vec::new();
        self.loaded.retain(|id, record| {
            if let Some(next) = points.get(*id).filter(|next| next.same_item(&record.point)) {
                record.point = next.clone();
                return true;
            }
            retired.push(RetiredBillboard {
                image_id: *id,
                entity: record.entity,
                scale: record.point.scale,
                surface_assets: record.surface_assets.clone(),
            });
            self.preserved_surface_sizes.remove(id);
            false
        });
        self.points_revision += 1;
        self.coverage_revision += 1;
        let started = self.loaded.keys().chain(self.pending_ready.keys());
        let started = started.chain(self.in_flight.keys());
        for &id in started.chain(self.failed.keys()) {
            points.remove(id);
        }
        drop_in_background_if_ready(std::mem::replace(&mut self.pending, points));
        self.last_visibility = None;
        self.last_schedulable_hero = None;
        retired
    }

    /// Adopts metadata at its existing position and invalidates only work
    /// whose display face changed. The resident keeps its old texture until
    /// the replacement arrives.
    pub(crate) fn patch_point_metadata(
        &mut self,
        previous: &BillboardPoint,
        next: &BillboardPoint,
    ) -> Option<RetiredBillboard> {
        let id = next.image_id;
        let visual = next.visual();
        // Metadata moves nothing, and the layout may have an item elsewhere
        // than it is shown.
        let next = &BillboardPoint {
            position: self.place_of(id).unwrap_or(next.position),
            ..next.clone()
        };
        if let Some(load) = self.in_flight.get_mut(&id) {
            if load.point.visual() == visual && next.is_decodable() {
                load.point = next.clone();
            } else if let Some(load) = self.in_flight.remove(&id) {
                load.cancel.cancel();
            }
        }
        if let Some(pending) = self.pending_ready.get_mut(&id) {
            if pending.visual == visual && next.is_decodable() {
                pending.point = next.clone();
            } else if let Some(mut pending) = self.pending_ready.remove(&id) {
                self.coverage_revision += 1;
                if let Some(surface) = pending.uploaded_surface.take() {
                    self.stale_pending_surfaces.push(surface);
                }
            }
        }
        if self.failed.get(&id).is_some_and(|failed| *failed != visual) {
            self.failed.remove(&id);
        }
        let mut retired = None;
        if !next.is_decodable() {
            if let Some(record) = self.loaded.remove(&id) {
                self.coverage_revision += 1;
                self.preserved_surface_sizes.remove(&id);
                retired = Some(RetiredBillboard {
                    image_id: id,
                    entity: record.entity,
                    scale: record.point.scale,
                    surface_assets: record.surface_assets,
                });
            }
        }
        if previous.visual() != visual || next.source_size.is_some() {
            self.observed_bytes.remove(&id);
        }
        if let Some(record) = self.loaded.get_mut(&id) {
            record.point = next.clone();
        } else if next.is_decodable() {
            if !self.in_flight.contains_key(&id)
                && !self.pending_ready.contains_key(&id)
                && !self.failed.contains_key(&id)
                && !self.pending.replace_in_place(id, next.clone())
            {
                self.return_to_pending(next.clone());
            }
        } else if self.pending.remove(id).is_some() {
            self.coverage_revision += 1;
        }
        if previous.score != next.score || previous.status != next.status {
            self.points_revision += 1;
        }
        if previous.score != next.score {
            match (previous.score, next.score) {
                (None, Some(_)) => self.scored_points += 1,
                (Some(_), None) => self.scored_points = self.scored_points.saturating_sub(1),
                _ => {}
            }
        }
        retired
    }

    fn resident_replacements(&self) -> impl Iterator<Item = &BillboardPoint> {
        self.loaded.iter().filter_map(|(id, record)| {
            (record.visual != record.point.visual()
                && !self.in_flight.contains_key(id)
                && !self.pending_ready.contains_key(id)
                && !self.failed.contains_key(id))
            .then_some(&record.point)
        })
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn resident_replacements_count(&self) -> usize {
        self.resident_replacements().count()
    }

    fn schedulable_replacements<'a>(
        &'a self,
        valuation: Valuation<'a>,
    ) -> impl Iterator<Item = &'a BillboardPoint> {
        let reserved = self.reserved_victims();
        self.resident_replacements().filter(move |point| {
            !reserved.contains(&point.image_id) && valuation.of_point(point) > 0.0
        })
    }

    fn discard_decode(
        &mut self,
        result: ImageLoadResult,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) -> bool {
        remove_uploaded_billboard_surface(&result.uploaded_surface, images, materials);
        let id = result.point.image_id;
        let removed = if self
            .in_flight
            .get(&id)
            .is_some_and(|load| load.cancel.same_work(&result.cancel))
        {
            if let Some(load) = self.in_flight.remove(&id) {
                self.return_to_pending(load.point);
            }
            true
        } else {
            false
        };
        drop_in_background_if_ready(result);
        removed
    }

    fn return_to_pending(&mut self, point: BillboardPoint) {
        if !point.is_decodable()
            || self.loaded.contains_key(&point.image_id)
            || self.pending_ready.contains_key(&point.image_id)
            || self.in_flight.contains_key(&point.image_id)
            || self.failed.contains_key(&point.image_id)
        {
            return;
        }
        self.pending.insert(point);
        self.coverage_revision += 1;
    }

    /// VRAM the cache is committed to once everything in flight has landed:
    /// the resident textures, plus what the in-flight decodes will occupy,
    /// less the residents those decodes will displace.
    ///
    /// In-flight loads are charged before they arrive because a decode takes
    /// hundreds of milliseconds: a budget that only counted what had already
    /// landed would admit a whole frame's worth of scheduling and overshoot
    /// once they all completed. Their reserved victims are credited for the
    /// same reason in reverse: charging an arrival without crediting what it
    /// replaces made the cache read as over budget, so residents were evicted
    /// before their replacements were ready to take their place.
    pub(crate) fn committed_texture_bytes(&self) -> usize {
        self.committed_with_resident_bytes(self.resident_texture_bytes())
    }

    /// Total GPU texture bytes currently allocated (resident plus all live
    /// staged `pending_ready` surfaces) plus committed by active
    /// (non-cancelled) in-flight decodes and resident promotions (net of
    /// displaced residents), for host viewport reporting.
    #[allow(dead_code)]
    pub(crate) fn committed_vram_bytes(&self) -> u64 {
        let live = self.live_texture_bytes();
        if self.uploads_paused() {
            return live as u64;
        }
        let mut net_incoming = 0usize;
        for (id, load) in &self.in_flight {
            if load.cancel.is_cancelled() {
                continue;
            }
            let next_bytes = self.point_texture_bytes(&load.point);
            let displaced: usize = if let Some(record) = self.loaded.get(id) {
                record.resident_bytes
            } else {
                load.reserved_victims
                    .iter()
                    .filter_map(|victim| self.loaded.get(victim))
                    .map(|record| record.resident_bytes)
                    .sum()
            };
            net_incoming = net_incoming.saturating_add(next_bytes.saturating_sub(displaced));
        }
        live.saturating_add(net_incoming) as u64
    }

    /// Whether `image_id` is resident and its displayed visual differs from
    /// its current point metadata, requiring an in-place texture reload (not
    /// already suppressed by a failed refresh for that same visual).
    pub(crate) fn is_revised_resident(&self, image_id: usize) -> bool {
        !self.failed.contains_key(&image_id)
            && self
                .loaded
                .get(&image_id)
                .is_some_and(|record| record.visual != record.point.visual())
    }

    /// Has the picture of `point` loaded, on no entity.
    #[cfg(test)]
    pub(crate) fn insert_loaded_for_test(&mut self, point: BillboardPoint) {
        let record = LoadedBillboardRecord {
            visual: point.visual(),
            resident_bytes: 0,
            entity: Entity::PLACEHOLDER,
            texture_side: 0,
            texture_limit: 0,
            surface_assets: BillboardSurfaceAssets::default(),
            point,
        };
        self.loaded.insert(record.point.image_id, record);
    }

    /// Lets an item that failed be read again as it is.
    pub(crate) fn forget_failure(&mut self, image_id: usize) {
        self.failed.remove(&image_id);
    }

    /// The point of a picture that waits to be loaded.
    #[cfg(test)]
    pub(crate) fn pending_point(&self, image_id: usize) -> Option<&BillboardPoint> {
        self.pending.get(image_id)
    }

    /// Whether the loaded picture is of the item as it is now, not of a file
    /// that changed since.
    pub(crate) fn shows_newest(&self, image_id: usize) -> bool {
        self.loaded
            .get(&image_id)
            .is_some_and(|record| record.visual == record.point.visual())
    }

    /// Syncs a resident [`MediaBillboard`]'s metadata from `point`, preserving
    /// `billboard.source_size` while a visual reload is pending or when the
    /// attached surface has its own dimensions.
    pub(crate) fn sync_resident_billboard_metadata(
        &self,
        billboard: &mut MediaBillboard,
        point: &BillboardPoint,
    ) {
        if self.is_revised_resident(point.image_id)
            || self.preserved_surface_sizes.contains(&point.image_id)
        {
            billboard.update_identity_metadata(point);
        } else {
            billboard.update_media(point);
        }
    }

    /// Updates a resident video billboard's tracked texture handle and VRAM
    /// charge when live playback swaps the still image for its single-mip
    /// RGBA8 [`crate::video_texture::VideoFrameTexture`].
    pub(crate) fn update_resident_video_texture(
        &mut self,
        image_id: usize,
        texture_handle: Handle<Image>,
        bytes: usize,
        images: &mut Assets<Image>,
    ) {
        let Some(record) = self.loaded.get_mut(&image_id) else {
            return;
        };
        let new_id = texture_handle.id();
        if let Some(old_texture) = record.surface_assets.texture_handle.replace(texture_handle) {
            if old_texture.id() != new_id {
                if let Some(removed) = images.remove(old_texture.id()) {
                    if removed
                        .data
                        .as_ref()
                        .is_some_and(|d| d.len() >= 1024 * 1024)
                    {
                        drop_in_background_if_ready(removed);
                    }
                }
            }
        }
        record.resident_bytes = bytes;
        self.preserved_surface_sizes.insert(image_id);
        self.coverage_revision += 1;
    }

    /// Raw GPU bytes held by staged `pending_ready` surfaces (before netting
    /// against replaced residents or deferred displacement victims).
    fn pending_ready_raw_bytes(&self) -> usize {
        self.pending_ready
            .values()
            .map(|pending| pending.resident_bytes)
            .sum()
    }

    /// Actual live GPU texture bytes currently allocated across committed
    /// residents and staged `pending_ready` surfaces (used for host/HUD VRAM
    /// reporting while scheduler admission uses [`Self::resident_texture_bytes`]).
    pub(crate) fn live_texture_bytes(&self) -> usize {
        self.loaded
            .values()
            .map(|record| record.resident_bytes)
            .sum::<usize>()
            .saturating_add(self.pending_ready_raw_bytes())
    }

    /// Incremental budget bytes committed by staged `pending_ready` surfaces:
    /// in-place Hero-to-Hero refreshes charge only `new.saturating_sub(old)` so
    /// refreshing at a full budget never triggers an over-budget cancel loop,
    /// and new Heroes credit their deferred `reserved_victims`.
    fn pending_ready_net_bytes(&self) -> usize {
        self.pending_ready
            .iter()
            .map(|(id, pending)| {
                let displaced: usize = if let Some(record) = self.loaded.get(id) {
                    record.resident_bytes
                } else {
                    pending
                        .reserved_victims
                        .iter()
                        .filter_map(|victim| self.loaded.get(victim))
                        .map(|record| record.resident_bytes)
                        .sum()
                };
                pending.resident_bytes.saturating_sub(displaced)
            })
            .sum()
    }

    fn resident_texture_bytes(&self) -> usize {
        self.loaded
            .values()
            .map(|record| record.resident_bytes)
            .sum::<usize>()
            .saturating_add(self.pending_ready_net_bytes())
    }

    #[cfg(test)]
    pub(crate) fn set_budgets_for_test(&mut self, total: usize, hero: usize) {
        self.total_texture_budget_bytes = total;
        self.texture_budget_bytes = hero;
    }

    /// Effective decoded VRAM cost of `point` under the current format,
    /// resolution cap, and any previously observed decode size for unprobed
    /// media.
    pub(crate) fn point_texture_bytes(&self, point: &BillboardPoint) -> usize {
        estimate_point_texture_bytes(
            point,
            self.max_texture_side,
            self.device_max_texture_side,
            self.texture_format,
            &self.observed_bytes,
        )
    }

    pub(crate) fn last_upload_bytes(&self) -> usize {
        self.last_upload_bytes
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn is_failed(&self, image_id: usize) -> bool {
        self.failed.contains_key(&image_id)
    }

    #[cfg(test)]
    pub(crate) fn mark_failed_for_test(&mut self, point: &BillboardPoint) {
        self.pending.remove(point.image_id);
        self.failed.insert(point.image_id, point.visual());
    }

    pub(crate) fn any_scored(&self) -> bool {
        self.scored_points != 0
    }

    /// Committed-byte reduction from evicting resident `image_id` now.
    ///
    /// An unreserved resident frees all of its bytes. A reserved displacement
    /// victim frees only the portion of its bytes exceeding what its reserving
    /// load needed to cover `incoming`, so cutting the VRAM budget can evict a
    /// large far reserved resident instead of sacrificing a smaller near
    /// unreserved one while still avoiding early eviction of victims that
    /// would free zero committed bytes.
    fn committed_reduction_if_evicted(&self, image_id: usize) -> usize {
        let Some(record) = self.loaded.get(&image_id) else {
            return 0;
        };
        let mut freed_bytes = record.resident_bytes;
        // Evicting a resident with an in-place staged replacement also drops
        // its staged incremental charge.
        if let Some(pending) = self.pending_ready.get(&image_id) {
            freed_bytes = freed_bytes
                .saturating_add(pending.resident_bytes.saturating_sub(record.resident_bytes));
        }
        let resident_bytes = record.resident_bytes;
        let mut net_incoming_delta = 0usize;
        for (in_flight_id, load) in &self.in_flight {
            if self.loaded.contains_key(in_flight_id) || !load.reserved_victims.contains(&image_id)
            {
                continue;
            }
            let incoming = self.point_texture_bytes(&load.point);
            let displaced: usize = load
                .reserved_victims
                .iter()
                .filter_map(|id| self.loaded.get(id))
                .map(|rec| rec.resident_bytes)
                .sum();
            let before = incoming.saturating_sub(displaced);
            let after = incoming.saturating_sub(displaced.saturating_sub(resident_bytes));
            net_incoming_delta = net_incoming_delta.saturating_add(after.saturating_sub(before));
        }
        for (pending_id, pending) in &self.pending_ready {
            if self.loaded.contains_key(pending_id) || !pending.reserved_victims.contains(&image_id)
            {
                continue;
            }
            let incoming = pending.resident_bytes;
            let displaced: usize = pending
                .reserved_victims
                .iter()
                .filter_map(|id| self.loaded.get(id))
                .map(|rec| rec.resident_bytes)
                .sum();
            let before = incoming.saturating_sub(displaced);
            let after = incoming.saturating_sub(displaced.saturating_sub(resident_bytes));
            net_incoming_delta = net_incoming_delta.saturating_add(after.saturating_sub(before));
        }
        freed_bytes.saturating_sub(net_incoming_delta)
    }

    fn committed_with_resident_bytes(&self, resident: usize) -> usize {
        // Each in-flight replacement can credit at most its own incoming bytes
        // from its reserved victims: a small arrival reserving a larger victim
        // must never manufacture negative net bytes ("phantom free room") while
        // the victim is still resident, or other arrivals land first and
        // overshoot the VRAM budget.
        let net_incoming: usize = self
            .in_flight
            .iter()
            .filter(|(id, _)| !self.loaded.contains_key(id))
            .map(|(_, load)| {
                let incoming = self.point_texture_bytes(&load.point);
                let displaced: usize = load
                    .reserved_victims
                    .iter()
                    .filter_map(|image_id| self.loaded.get(image_id))
                    .map(|record| record.resident_bytes)
                    .sum();
                incoming.saturating_sub(displaced)
            })
            .sum();
        resident.saturating_add(net_incoming)
    }

    /// Residents some in-flight or staged `pending_ready` load is scheduled to
    /// displace, plus residents currently holding an active staged in-place
    /// replacement so another arrival cannot displace them mid-refresh.
    fn reserved_victims(&self) -> HashSet<usize> {
        self.in_flight
            .values()
            .flat_map(|load| load.reserved_victims.iter().copied())
            .chain(
                self.pending_ready
                    .values()
                    .flat_map(|pending| pending.reserved_victims.iter().copied()),
            )
            .chain(
                self.pending_ready
                    .keys()
                    .filter(|id| self.loaded.contains_key(id))
                    .copied(),
            )
            .collect()
    }

    /// Poster decodes currently running, counted against the decode budget.
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Whether `image_id` has a committed, GPU-ready Hero billboard entity on
    /// screen. Staged `pending_ready` surfaces return `false` until the render
    /// world acknowledges preparation so Base tiles never hide prematurely.
    pub(crate) fn is_drawable(&self, image_id: usize) -> bool {
        self.loaded.contains_key(&image_id)
    }

    pub(crate) fn is_loaded(&self, image_id: usize) -> bool {
        self.is_drawable(image_id)
    }

    #[cfg(test)]
    pub(crate) fn is_pending_ready(&self, image_id: usize) -> bool {
        self.pending_ready.contains_key(&image_id)
    }

    #[cfg(test)]
    pub(crate) fn pending_ready_stage_gen(&self, image_id: usize) -> Option<u64> {
        self.pending_ready
            .get(&image_id)
            .map(|pending| pending.stage_gen)
    }

    pub(crate) fn for_each_known_point(&self, mut f: impl FnMut(&BillboardPoint)) {
        for record in self.loaded.values() {
            f(&record.point);
        }
        for (id, pending) in &self.pending_ready {
            if !self.loaded.contains_key(id) {
                f(&pending.point);
            }
        }
        for (id, load) in &self.in_flight {
            if !self.loaded.contains_key(id) && !self.pending_ready.contains_key(id) {
                f(&load.point);
            }
        }
        for cell in self.pending.cells.values() {
            for point in &cell.points {
                f(point);
            }
        }
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn resident_bytes_of(&self, image_id: usize) -> Option<usize> {
        self.loaded
            .get(&image_id)
            .map(|record| record.resident_bytes)
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn has_active_hero_worker(&self, image_id: usize) -> bool {
        self.in_flight.contains_key(&image_id)
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn has_staged_hero(&self, image_id: usize) -> bool {
        self.pending_ready.contains_key(&image_id)
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn loaded_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.loaded.keys().copied()
    }

    /// Derives every Hero-tier state bit (`ST_RESIDENT_HERO`,
    /// `ST_IN_FLIGHT_HERO`, `ST_STAGED_HERO`, `ST_HERO_FAILED`,
    /// `ST_REVISED_HERO`) and resident byte size into `tiers` from the
    /// physical Hero ownership maps.
    pub(crate) fn sync_hero_bits(&self, tiers: &mut BillboardTierStore) {
        for (&id, record) in &self.loaded {
            tiers.set_resident_hero(id, true, Some(record.resident_bytes));
            if record.visual != record.point.visual() && !self.failed.contains_key(&id) {
                tiers.set_revised_hero(id, true);
            }
        }
        for &id in self.in_flight.keys() {
            tiers.set_hero_in_flight(id, true);
        }
        for &id in self.pending_ready.keys() {
            tiers.set_hero_staged(id, true);
        }
        for &id in self.failed.keys() {
            tiers.set_hero_failed(id, true);
        }
    }

    /// Re-derives every Hero-tier state bit for one point (used after
    /// `patch_point_metadata`).
    pub(crate) fn sync_hero_bits_for_id(&self, image_id: usize, tiers: &mut BillboardTierStore) {
        if let Some(record) = self.loaded.get(&image_id) {
            tiers.set_resident_hero(image_id, true, Some(record.resident_bytes));
            tiers.set_revised_hero(
                image_id,
                record.visual != record.point.visual() && !self.failed.contains_key(&image_id),
            );
        } else {
            let est_bytes = self
                .pending
                .get(image_id)
                .map(|p| self.point_texture_bytes(p));
            tiers.set_resident_hero(image_id, false, est_bytes);
        }
        tiers.set_hero_in_flight(image_id, self.in_flight.contains_key(&image_id));
        tiers.set_hero_staged(image_id, self.pending_ready.contains_key(&image_id));
        tiers.set_hero_failed(image_id, self.failed.contains_key(&image_id));
    }

    /// Re-derives Hero state bits for all currently loaded residents (e.g.
    /// after an in-place position `update_points` that drops failed refresh
    /// entries for loaded IDs without rebuilding the full tier store).
    pub(crate) fn sync_hero_bits_for_loaded(&self, tiers: &mut BillboardTierStore) {
        for &id in self.loaded.keys() {
            self.sync_hero_bits_for_id(id, tiers);
        }
    }

    /// Outstanding Hero decode and upload demand for the session viewport
    /// (Hero-only fallback scanning resident records).
    #[cfg(test)]
    pub fn decode_backlog(&self) -> u32 {
        self.decode_backlog_with_tiers(None)
    }

    /// Outstanding Hero decode and upload demand using the O(1)/sparse
    /// [`BillboardTierStore::revised_hero_count`] when available, falling back
    /// to scanning resident records when the tier store is empty or absent.
    pub(crate) fn decode_backlog_with_tiers(&self, tiers: Option<&BillboardTierStore>) -> u32 {
        let revised = match tiers {
            Some(tiers) if !tiers.is_empty() => tiers.revised_hero_count(),
            _ => self.resident_replacements().count(),
        };
        let active = self
            .in_flight
            .len()
            .saturating_add(self.completed.len())
            .saturating_add(self.pending_ready.len())
            .saturating_add(revised);
        let pending = if self.uploads_paused() || self.effective_texture_budget_bytes() == 0 {
            0
        } else if let Some(schedulable) = self.last_schedulable_hero {
            schedulable
        } else if self.committed_texture_bytes() < self.effective_texture_budget_bytes() {
            self.pending.len()
        } else {
            0
        };
        u32::try_from(active.saturating_add(pending)).unwrap_or(u32::MAX)
    }

    /// Decode slots the image scheduler could put to use right now, used as
    /// the demand signal for the decode budget.
    pub(crate) fn pending_demand(
        &self,
        camera: Option<(&Transform, &FlyCamera)>,
        navigation: &NavigationSettings,
        bounds: &ViewBounds,
    ) -> usize {
        if let Some(schedulable) = self.last_schedulable_hero {
            return schedulable.min(self.max_in_flight);
        }
        let valuation = self.scheduling_valuation(camera, navigation, bounds);
        (self.pending.len() + self.schedulable_replacements(valuation).count())
            .min(self.max_in_flight)
    }

    fn scheduling_valuation<'a>(
        &self,
        camera: Option<(&Transform, &FlyCamera)>,
        navigation: &NavigationSettings,
        bounds: &'a ViewBounds,
    ) -> Valuation<'a> {
        Valuation {
            view: scheduling_view(camera, navigation),
            bounds,
            reference_distance: navigation.reference_distance,
            any_scored: self.scored_points != 0,
        }
    }

    /// Records a manually moved position for a loaded, in-flight, or pending
    /// billboard so eviction scoring, branch-and-bound selection, an arriving
    /// Hero spawn, and a later return to the pending queue keep the new
    /// location.
    pub fn update_loaded_position(&mut self, image_id: usize, position: Vec3) {
        let mut updated = false;
        if let Some(record) = self.loaded.get_mut(&image_id) {
            record.point.position = position;
            updated = true;
        }
        if let Some(pending) = self.pending_ready.get_mut(&image_id) {
            pending.point.position = position;
            updated = true;
        }
        if let Some(load) = self.in_flight.get_mut(&image_id) {
            load.point.position = position;
            updated = true;
        } else if !updated && self.pending.move_point(image_id, position) {
            updated = true;
        }
        if updated {
            self.coverage_revision += 1;
        }
    }

    pub(crate) fn points_revision(&self) -> u64 {
        self.points_revision
    }

    /// Where and how large a loaded billboard belongs, which its entity
    /// must follow.
    pub fn loaded_point(&self, image_id: usize) -> Option<&BillboardPoint> {
        self.loaded.get(&image_id).map(|record| &record.point)
    }

    /// Where an item is as far as loading is concerned.
    pub(crate) fn place_of(&self, image_id: usize) -> Option<Vec3> {
        let pending_ready = self.pending_ready.get(&image_id).map(|p| &p.point);
        let in_flight = self.in_flight.get(&image_id).map(|load| &load.point);
        let pending = self.pending.slots.get(&image_id);
        let pending = pending.map(|slot| &self.pending.cells[&slot.cell].points[slot.index]);
        self.loaded_point(image_id)
            .or(pending_ready)
            .or(in_flight)
            .or(pending)
            .map(|point| point.position)
    }

    pub fn loaded_entity(&self, image_id: usize) -> Option<Entity> {
        self.loaded.get(&image_id).map(|record| record.entity)
    }

    /// Whether admitting `point` would exceed the VRAM budget.
    fn cache_is_full_for(&self, point: &BillboardPoint) -> bool {
        self.cache_is_full_for_bytes(self.point_texture_bytes(point))
    }

    fn cache_is_full_for_bytes(&self, bytes: usize) -> bool {
        self.committed_texture_bytes().saturating_add(bytes) > self.texture_budget_bytes
    }

    fn cache_over_limit(&self) -> bool {
        // Finite catalogs keep one image even when it exceeds the slider.
        let total_held = self.loaded.len()
            + self
                .pending_ready
                .keys()
                .filter(|id| !self.loaded.contains_key(id))
                .count();
        if total_held <= 1
            && self.effective_budget_override.is_none()
            && self.texture_budget_bytes != 0
        {
            return false;
        }
        let bytes = if self.uploads_paused() {
            self.resident_texture_bytes()
        } else {
            self.committed_texture_bytes()
        };
        bytes > self.texture_budget_bytes
    }

    #[cfg(test)]
    pub(crate) fn set_session_gpu_policy(&mut self, budget: usize, yielding: bool) {
        self.set_session_gpu_policy_constrained(budget, yielding, true);
    }

    /// Applies a session GPU policy while preserving whether the session
    /// actually constrains the UI slider (yielding or a server ceiling below
    /// the slider). When unconstrained, `effective_budget_override` is cleared
    /// so normal UI slider changes retain their 450 ms debounce and do not
    /// wipe pending Mid growth reservations.
    pub(crate) fn set_session_gpu_policy_constrained(
        &mut self,
        budget: usize,
        yielding: bool,
        constrained: bool,
    ) {
        let entering_yield = yielding && !self.gpu_yield;
        let was_draining = self.budget_draining;
        if constrained {
            self.budget_draining = self.effective_budget_override.is_some_and(|previous| {
                budget < previous
                    || (budget == previous && self.budget_draining && !self.yield_complete())
            });
            self.effective_budget_override = Some(budget);
            self.texture_budget_bytes = budget;
            self.total_texture_budget_bytes = budget;
        } else {
            self.budget_draining = false;
            self.effective_budget_override = None;
        }
        self.gpu_yield = yielding;
        if entering_yield || (self.budget_draining && !was_draining && !yielding) {
            for load in self.in_flight.values_mut() {
                load.cancel.cancel();
                load.reserved_victims.clear();
            }
            for pending in self.pending_ready.values_mut() {
                pending.reserved_victims.clear();
            }
        }
    }

    /// Whether the GPU is lent out, by the user or to a plugin.
    pub(crate) fn gpu_yielded(&self) -> bool {
        self.gpu_yield
    }

    pub(crate) fn uploads_paused(&self) -> bool {
        self.gpu_yield || self.budget_draining
    }

    pub(crate) fn effective_texture_budget_bytes(&self) -> usize {
        self.texture_budget_bytes
    }

    pub(crate) fn total_texture_budget_bytes(&self) -> usize {
        self.total_texture_budget_bytes
    }

    pub(crate) fn effective_hero_side_cap(&self) -> u32 {
        effective_hero_side_cap(self.max_texture_side, self.device_max_texture_side)
    }

    pub(crate) fn yield_complete(&self) -> bool {
        self.in_flight.is_empty()
            && self.pending_ready.is_empty()
            && self.decode_workers.load(AtomicOrdering::Acquire) == 0
            && self.piggyback_tail_active.load(AtomicOrdering::Acquire) == 0
            && self.completed.is_empty()
            && !self.cache_over_limit()
    }

    /// Cancels in-flight decodes for points the camera can no longer reach,
    /// returning how many were stopped.
    ///
    /// A point outside [`ViewBounds`] is hidden behind the opaque boundary
    /// wall: finishing its decode could not show the user anything, and the
    /// worker it holds is one a visible point could have used. This matters
    /// more than it used to — a decode now also pays for block compression,
    /// so an abandoned one wastes several times what it did before.
    ///
    /// The test is exactly the one [`candidate_value`] scores zero for, so a
    /// load is only cancelled on the same grounds that would have stopped it
    /// from ever being scheduled.
    fn cancel_unreachable_loads(&mut self, view: SchedulingView, bounds: &ViewBounds) -> usize {
        let mut cancelled = 0;
        for load in self.in_flight.values() {
            if load.cancel.is_cancelled() {
                continue;
            }
            if bounds.is_beyond(view.position, load.point.position, load.point.scale) {
                load.cancel.cancel();
                cancelled += 1;
            }
        }
        cancelled
    }

    /// Selects up to `capacity` highest-utility admissible pending points to
    /// decode, removing them from the pending index in descending utility order.
    fn draw_load_candidates(
        &mut self,
        valuation: Valuation,
        capacity: usize,
    ) -> Vec<BillboardPoint> {
        if capacity == 0 || self.pending.is_empty() {
            return Vec::new();
        }
        let gate = self.admission_gate(valuation);
        let max_texture_side = self.max_texture_side;
        let device_max_texture_side = self.device_max_texture_side;
        let texture_format = self.texture_format;
        let observed_bytes = &self.observed_bytes;
        let candidates = self
            .pending
            .select_candidates(capacity, valuation, &gate, |point| {
                estimate_point_texture_bytes(
                    point,
                    max_texture_side,
                    device_max_texture_side,
                    texture_format,
                    observed_bytes,
                )
            });
        let points = self.pending.take_candidates(candidates);
        if !points.is_empty() {
            self.coverage_revision += 1;
        }
        points
    }

    /// Exact admission gate for this frame: records remaining free bytes and
    /// the cumulative displacement-floor curve across all unreserved residents
    /// sorted least-valuable first, so any candidate's exact eligibility for
    /// its byte size is checked in O(log R).
    fn admission_gate(&self, valuation: Valuation) -> AdmissionGate {
        let reserved = self.reserved_victims();
        let mut unreserved: Vec<(f32, usize, usize)> = self
            .loaded
            .values()
            .filter(|record| !reserved.contains(&record.point.image_id))
            .map(|record| {
                (
                    valuation.of_resident(&record.point),
                    record.point.image_id,
                    record.resident_bytes,
                )
            })
            .collect();
        unreserved.sort_unstable_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
        });
        let ratio = DisplacementBar::ToStart.value_ratio();
        let mut cum_bytes = 0usize;
        let mut displacement_steps = Vec::with_capacity(unreserved.len());
        for (value, _, bytes) in unreserved {
            cum_bytes = cum_bytes.saturating_add(bytes);
            displacement_steps.push((cum_bytes, value * ratio));
        }
        let min_displacement_floor = displacement_steps
            .first()
            .map_or(f32::INFINITY, |&(_, floor)| floor);
        AdmissionGate {
            budget_bytes: self.texture_budget_bytes,
            free_bytes: self
                .texture_budget_bytes
                .saturating_sub(self.committed_texture_bytes()),
            displacement_steps,
            min_displacement_floor,
            has_residents: !self.loaded.is_empty(),
            #[cfg(test)]
            texture_format: self.texture_format,
            #[cfg(test)]
            max_texture_side: self.max_texture_side,
            #[cfg(test)]
            device_max_texture_side: self.device_max_texture_side,
        }
    }

    /// Resident image ids, least valuable first: the order in which they give
    /// up their room. Ties fall back to the image id so the order does not
    /// depend on hash-map iteration.
    fn eviction_order(&self, valuation: Valuation) -> Vec<usize> {
        let mut valued = self
            .loaded
            .values()
            .map(|record| (valuation.of_resident(&record.point), record.point.image_id))
            .collect::<Vec<_>>();
        valued.sort_unstable_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
        });
        valued.into_iter().map(|(_, image_id)| image_id).collect()
    }

    /// The residents to evict so `candidate` fits the VRAM budget, taken
    /// from the front of `eviction_order`, skipping any another load has
    /// already reserved, or `None` when it cannot be made to fit without displacing
    /// an image worth more than it.
    ///
    /// The set is all-or-nothing. Images differ ~100x in size, so one evicted
    /// resident often frees far less than a large arrival needs; evicting it
    /// anyway and then dropping the arrival for lack of room cost both
    /// images, and each was redrawn, reloaded and displaced again.
    fn replacement_victims(
        &self,
        candidate: &BillboardPoint,
        valuation: Valuation,
        eviction_order: &[usize],
        bar: DisplacementBar,
    ) -> Option<Vec<usize>> {
        let bytes = match bar {
            DisplacementBar::ToStart => self.point_texture_bytes(candidate),
            DisplacementBar::OnArrival(bytes) => bytes,
        };
        let mut excess = self
            .committed_texture_bytes()
            .saturating_add(bytes)
            .saturating_sub(self.texture_budget_bytes);
        let reserved = self.reserved_victims();
        let mut victims = Vec::new();
        for image_id in eviction_order {
            if excess == 0 {
                break;
            }
            if reserved.contains(image_id) {
                continue;
            }
            let resident = self
                .loaded
                .get(image_id)
                .expect("eviction order is taken from the current residents");
            if !replacement_improves_cache(candidate, resident, valuation, bar) {
                return None;
            }
            excess = excess.saturating_sub(resident.resident_bytes);
            victims.push(*image_id);
        }
        (excess == 0).then_some(victims)
    }
}

/// One unit of decode work the scheduler may start this frame: a point with
/// no texture yet, referenced by its slot in the pending index so only the
/// drawn ones are removed from it.
///
/// Every image is decoded once at source resolution, so there is no second
/// kind of work (a quality refresh) to compete with these.
struct LoadCandidate {
    candidate: PendingCandidate,
}

/// Sizes the shared decode budget before the scheduler draws from it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_decode_budget(
    time: Res<Time>,
    state: Res<ImageLoadingState>,
    base_loader: Option<Res<BaseTileLoader>>,
    mid_loader: Option<Res<MidTileLoader>>,
    navigation: Res<NavigationSettings>,
    view_bounds: Res<ViewBounds>,
    camera_query: Query<(&Transform, &FlyCamera)>,
    mut budget: ResMut<DecodeBudget>,
) {
    let hero_demand = state.pending_demand(camera_query.single().ok(), &navigation, &view_bounds);
    let base_demand = base_loader
        .as_deref()
        .map_or(0, BaseTileLoader::pending_demand);
    let mid_demand = mid_loader
        .as_deref()
        .map_or(0, MidTileLoader::pending_demand);
    let total_in_flight = state
        .in_flight_count()
        .saturating_add(
            base_loader
                .as_deref()
                .map_or(0, BaseTileLoader::in_flight_count),
        )
        .saturating_add(
            mid_loader
                .as_deref()
                .map_or(0, MidTileLoader::in_flight_count),
        );
    budget.update(
        hero_demand
            .saturating_add(base_demand)
            .saturating_add(mid_demand),
        total_in_flight,
        time.delta_secs(),
    );
}

#[derive(SystemParam)]
pub(crate) struct BaseScheduleContext<'w, 's> {
    atlas: Option<ResMut<'w, BaseBillboardAtlas>>,
    loader: Option<ResMut<'w, BaseTileLoader>>,
    mid_loader: Option<ResMut<'w, MidTileLoader>>,
    tiers: ResMut<'w, BillboardTierStore>,
    motion_tracker: Option<ResMut<'w, CameraMotionTracker>>,
    real_time: Option<Res<'w, Time<Real>>>,
    hero_readiness: Option<ResMut<'w, HeroSurfaceReadinessBridge>>,
    hover: Option<Res<'w, BillboardHover>>,
    world_size: Option<Res<'w, BillboardWorldSize>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    camera_proj: Query<'w, 's, &'static Projection, With<FlyCamera>>,
}

impl BaseScheduleContext<'_, '_> {
    fn focal_length_px(&self) -> f32 {
        camera_focal_length_px(self.windows.single().ok(), self.camera_proj.single().ok())
    }

    fn billboard_world_size(&self) -> f32 {
        self.world_size.as_deref().map_or(0.0, |s| s.0)
    }

    fn hovered_image_id(&self) -> Option<usize> {
        self.hover.as_deref().and_then(BillboardHover::image_id)
    }
}

#[derive(SystemParam)]
pub(crate) struct BaseReceiveContext<'w, 's> {
    atlas: Option<ResMut<'w, BaseBillboardAtlas>>,
    bridge: Option<ResMut<'w, BaseAtlasRenderBridge>>,
    loader: Option<ResMut<'w, BaseTileLoader>>,
    mid_loader: Option<ResMut<'w, MidTileLoader>>,
    tiers: ResMut<'w, BillboardTierStore>,
    motion_tracker: Option<Res<'w, CameraMotionTracker>>,
    hero_readiness: Option<ResMut<'w, HeroSurfaceReadinessBridge>>,
    score_hud: Option<Res<'w, ScoreHudState>>,
    controls: Option<Res<'w, BillboardControls>>,
    hover: Option<Res<'w, BillboardHover>>,
    scene: Option<Res<'w, crate::ExplorerScene>>,
    point_index: Option<Res<'w, crate::manual_spacing::ImagePointIndex>>,
    video_times: crate::video_controls::OptionalVideoStillTimes<'w>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    camera_proj: Query<'w, 's, &'static Projection, With<FlyCamera>>,
    chunk_vis: Query<'w, 's, &'static mut Visibility, With<BaseAtlasChunkEntity>>,
    surface_query: BillboardSurfaceQuery<'w, 's>,
}

impl BaseReceiveContext<'_, '_> {
    fn classifier_view<'a>(
        &self,
        scheduling: SchedulingView,
        bounds: &'a ViewBounds,
        reference_distance: f32,
        billboard_world_size: f32,
    ) -> ClassifierView<'a> {
        ClassifierView {
            scheduling,
            bounds,
            reference_distance,
            focal_length_px: camera_focal_length_px(
                self.windows.single().ok(),
                self.camera_proj.single().ok(),
            ),
            billboard_world_size,
            hovered_image_id: self.hover.as_deref().and_then(BillboardHover::image_id),
            motion_rate: self
                .motion_tracker
                .as_deref()
                .map_or(0.0, CameraMotionTracker::rate),
        }
    }
}

pub(crate) fn camera_focal_length_px(
    window: Option<&Window>,
    projection: Option<&Projection>,
) -> f32 {
    let viewport_h = window.map_or(0.0, |w| w.resolution.physical_height() as f32);
    match projection {
        Some(Projection::Perspective(p)) if viewport_h > 0.0 && p.fov > 0.0 => {
            (viewport_h * 0.5) / (p.fov * 0.5).tan().max(1e-4)
        }
        Some(Projection::Orthographic(o)) if viewport_h > 0.0 && o.area.height() > 0.0 => {
            viewport_h / o.area.height()
        }
        _ => 0.0,
    }
}

#[derive(SystemParam)]
pub(crate) struct AtlasBudgetContext<'w, 's> {
    atlas: ResMut<'w, BaseBillboardAtlas>,
    bridge: ResMut<'w, BaseAtlasRenderBridge>,
    base_materials: ResMut<'w, Assets<BaseBillboardMaterial>>,
    base_loader: Option<ResMut<'w, BaseTileLoader>>,
    mid_loader: Option<ResMut<'w, MidTileLoader>>,
    tiers: ResMut<'w, BillboardTierStore>,
    scene: Option<Res<'w, crate::ExplorerScene>>,
    point_index: Option<Res<'w, crate::manual_spacing::ImagePointIndex>>,
    video_times: crate::video_controls::OptionalVideoStillTimes<'w>,
    motion_tracker: Option<Res<'w, CameraMotionTracker>>,
    hover: Option<Res<'w, BillboardHover>>,
    world_size: Option<Res<'w, BillboardWorldSize>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    camera_query: Query<'w, 's, (&'static Transform, &'static FlyCamera, &'static Projection)>,
    chunk_vis: Query<'w, 's, &'static mut Visibility, With<BaseAtlasChunkEntity>>,
}

/// Enforces the single-slider VRAM budget across the unified Base + Mid atlas
/// BEFORE `schedule_tiered_billboard_loads` computes Hero's remaining budget
/// and BEFORE `apply_point_cloud_edits` bakes urgent `PointCloud` reveals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn enforce_billboard_atlas_budget(
    state: Res<ImageLoadingState>,
    controls: Res<BillboardControls>,
    pause_menu: Res<PauseMenuState>,
    catalog: Option<Res<StartMenuState>>,
    navigation: Res<NavigationSettings>,
    view_bounds: Res<ViewBounds>,
    texture_encoding: Res<BillboardTextureEncoding>,
    real_time: Option<Res<Time<Real>>>,
    mut cloud: ResMut<PointCloud>,
    mut ctx: AtlasBudgetContext,
) {
    let paused = billboard_work_paused(&pause_menu, catalog.as_deref());
    let total_budget = state
        .effective_budget_override
        .unwrap_or_else(|| controls.texture_budget_bytes());
    if paused && state.effective_budget_override.is_none() && total_budget > 0 {
        return;
    }

    let hero_side_cap =
        effective_hero_side_cap(controls.max_texture_side, texture_encoding.max_texture_side);
    let now_secs = real_time.as_deref().map(Time::elapsed_secs_f64);
    let cam_tuple = ctx.camera_query.single().ok();
    let cam_pos = cam_tuple.map_or(Vec3::ZERO, |(t, _, _)| t.translation);
    let clf_view = cam_tuple.map(|(transform, fly, proj)| ClassifierView {
        scheduling: scheduling_view(Some((transform, fly)), &navigation),
        bounds: &view_bounds,
        reference_distance: navigation.reference_distance,
        focal_length_px: camera_focal_length_px(ctx.windows.single().ok(), Some(proj)),
        billboard_world_size: ctx.world_size.as_deref().map_or(0.0, |s| s.0),
        hovered_image_id: ctx.hover.as_deref().and_then(BillboardHover::image_id),
        motion_rate: ctx
            .motion_tracker
            .as_deref()
            .map_or(0.0, CameraMotionTracker::rate),
    });

    let immediate_override = state.effective_budget_override.is_some();
    let enforcement = ctx.atlas.enforce_budget_tiered(
        total_budget,
        hero_side_cap,
        immediate_override,
        now_secs,
        clf_view.as_ref(),
        cam_pos,
        &mut ctx.bridge,
        &mut ctx.base_materials,
        Some(&mut ctx.chunk_vis),
        &mut ctx.tiers,
    );

    for &id in enforcement
        .evicted_base
        .iter()
        .chain(enforcement.evicted_mid.iter())
    {
        if !state.is_drawable(id) && !ctx.atlas.has_any_tile(id) {
            cloud.set_point_visible(id, true);
        }
    }

    if ctx.atlas.mid_max_tile_capacity() == 0 {
        if let Some(mid_loader) = ctx.mid_loader.as_deref_mut() {
            mid_loader.cancel_workers_keep_pending(&mut ctx.tiers);
        }
    }

    if let (Some(scene), Some(index)) = (ctx.scene.as_deref(), ctx.point_index.as_deref()) {
        if let Some(base_loader) = ctx.base_loader.as_deref_mut() {
            if enforcement.base_grew && !state.uploads_paused() && total_budget > 0 {
                base_loader.requeue_missing(
                    &scene.image_points,
                    Some(&ctx.video_times),
                    &ctx.atlas,
                    &mut ctx.tiers,
                );
            } else {
                for &id in &enforcement.evicted_base {
                    if let Some(slot) = index.get(id) {
                        if let Some(point) = scene.image_points.get(slot) {
                            base_loader.enqueue_point(
                                point,
                                Some(&ctx.video_times),
                                &mut ctx.tiers,
                            );
                        }
                    }
                }
            }
        }
        if let Some(mid_loader) = ctx.mid_loader.as_deref_mut() {
            if enforcement.mid_grew && !state.uploads_paused() && total_budget > 0 {
                mid_loader.requeue_missing(
                    &scene.image_points,
                    Some(&ctx.video_times),
                    &ctx.atlas,
                    &mut ctx.tiers,
                );
            } else {
                for &id in &enforcement.evicted_mid {
                    if let Some(slot) = index.get(id) {
                        if let Some(point) = scene.image_points.get(slot) {
                            mid_loader.enqueue_point(point, Some(&ctx.video_times), &mut ctx.tiers);
                        }
                    }
                }
            }
        }
    }
}

fn billboard_work_paused(pause_menu: &PauseMenuState, catalog: Option<&StartMenuState>) -> bool {
    pause_menu.paused
        && !(pause_menu.screen == PauseScreen::CatalogOptions
            && catalog.is_some_and(|catalog| catalog.loading))
}

fn classifier_eviction_order(
    state: &ImageLoadingState,
    view: &ClassifierView<'_>,
    tiers: &BillboardTierStore,
) -> Vec<usize> {
    let mut valued: Vec<(f32, usize)> = state
        .loaded
        .keys()
        .map(|&id| {
            let has_base = tiers.effective_has_base_for_id(id);
            let has_mid = tiers.is_resident_mid(id);
            (
                tiers.hero_retention_density_for_id_tiered(
                    id,
                    view,
                    HeroFallbackTiers { has_base, has_mid },
                ),
                id,
            )
        })
        .collect();
    valued.sort_unstable_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
    });
    valued.into_iter().map(|(_, id)| id).collect()
}

#[allow(clippy::too_many_arguments)]
fn replacement_victims_by_classifier(
    state: &ImageLoadingState,
    candidate: &BillboardPoint,
    candidate_bytes: usize,
    candidate_has_base: bool,
    candidate_has_mid: bool,
    view: &ClassifierView<'_>,
    tiers: &BillboardTierStore,
    eviction_order: &[usize],
    reserved: &HashSet<usize>,
    require_margin: bool,
) -> Option<Vec<usize>> {
    let candidate_density = tiers.hero_retention_density_for_id_tiered(
        candidate.image_id,
        view,
        HeroFallbackTiers {
            has_base: candidate_has_base,
            has_mid: candidate_has_mid,
        },
    );
    if candidate_density <= 0.0 {
        return None;
    }
    let ratio = if require_margin {
        tiers.displacement_ratio()
    } else {
        1.0
    };
    let mut excess = state
        .committed_texture_bytes()
        .saturating_add(candidate_bytes)
        .saturating_sub(state.texture_budget_bytes);
    let mut victims = Vec::new();
    for &image_id in eviction_order {
        if excess == 0 {
            break;
        }
        if reserved.contains(&image_id) {
            continue;
        }
        let Some(resident) = state.loaded.get(&image_id) else {
            continue;
        };
        let res_has_base = tiers.effective_has_base_for_id(image_id);
        let res_has_mid = tiers.is_resident_mid(image_id);
        let res_density = tiers.hero_retention_density_for_id_tiered(
            image_id,
            view,
            HeroFallbackTiers {
                has_base: res_has_base,
                has_mid: res_has_mid,
            },
        );
        if candidate_density <= res_density * ratio {
            return None;
        }
        excess = excess.saturating_sub(resident.resident_bytes);
        victims.push(image_id);
    }
    (excess == 0).then_some(victims)
}

/// Unified per-frame DOP billboard tier classifier and worker dispatcher.
///
/// Evaluates every billboard in a single flat SoA pass via
/// [`BillboardTierStore`] and dispatches Tier-0 Base, Tier-1 Mid, and
/// full-resolution Hero decodes through the shared [`DecodeBudget`], with zero
/// wall-clock timers, zero binary screen-size cliffs, and bit-identical
/// retention-density math across admission and eviction.
#[allow(clippy::too_many_arguments)]
pub fn schedule_tiered_billboard_loads(
    mut commands: Commands,
    mut state: ResMut<ImageLoadingState>,
    controls: Res<BillboardControls>,
    pause_menu: Res<PauseMenuState>,
    catalog: Option<Res<StartMenuState>>,
    navigation: Res<NavigationSettings>,
    view_bounds: Res<ViewBounds>,
    texture_encoding: Res<BillboardTextureEncoding>,
    mut budget: ResMut<DecodeBudget>,
    video_still_times: VideoStillTimes,
    camera_query: Query<(&Transform, &FlyCamera)>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cloud: ResMut<PointCloud>,
    mut base_ctx: BaseScheduleContext,
) {
    let focal_length_px = base_ctx.focal_length_px();
    let billboard_world_size = base_ctx.billboard_world_size();
    let hovered_image_id = base_ctx.hovered_image_id();
    let base_tile_bc1 = base_ctx.atlas.as_deref().map(BaseBillboardAtlas::use_bc1);
    let tile_cache = base_ctx.loader.as_deref().map(BaseTileLoader::cache);
    let mid_piggyback_sink = base_ctx.mid_loader.as_deref().map(|loader| {
        (
            loader.completed_sender(),
            loader.workers_counter(),
            loader.generation(),
        )
    });
    let cam = camera_query.single().ok();
    let dt = base_ctx
        .real_time
        .as_deref()
        .map_or(1.0 / 60.0, Time::delta_secs);
    let motion_rate = if let (Some(tracker), Some((transform, _))) =
        (base_ctx.motion_tracker.as_deref_mut(), cam)
    {
        if !billboard_work_paused(&pause_menu, catalog.as_deref()) {
            tracker.update(
                transform.translation,
                *transform.forward(),
                navigation.reference_distance,
                dt,
            )
        } else {
            tracker.rate()
        }
    } else {
        0.0
    };
    state.drain_stale_pending_surfaces(
        &mut images,
        &mut materials,
        base_ctx.hero_readiness.as_deref_mut(),
    );
    let atlas_pipeline_ready = base_ctx
        .hero_readiness
        .as_deref()
        .is_none_or(HeroSurfaceReadinessBridge::atlas_pipeline_ready);

    if !base_ctx.tiers.is_empty() {
        schedule_tiered_billboard_loads_with_dispatch_3tier(
            &mut commands,
            &mut state,
            &controls,
            &pause_menu,
            catalog.as_deref(),
            &navigation,
            &view_bounds,
            *texture_encoding,
            &mut budget,
            |point| initial_video_still_seconds(point, &video_still_times),
            cam,
            focal_length_px,
            billboard_world_size,
            hovered_image_id,
            motion_rate,
            atlas_pipeline_ready,
            &mut images,
            &mut materials,
            &mut cloud,
            base_ctx.atlas.as_deref_mut(),
            base_ctx.loader.as_deref_mut(),
            base_ctx.mid_loader.as_deref_mut(),
            &mut base_ctx.tiers,
            |state, point, texture_limit, still_secs, victims, has_base, mid_piggyback_bc7| {
                let piggyback_base = if has_base { None } else { base_tile_bc1 };
                let mid_req = mid_piggyback_bc7.and_then(|use_bc7| {
                    let (completed, workers_active, generation) = mid_piggyback_sink.as_ref()?;
                    Some(MidPiggybackRequest {
                        use_bc7,
                        completed: completed.clone(),
                        workers_active: Arc::clone(workers_active),
                        generation: *generation,
                        visual_hash: point_visual_hash(&point),
                    })
                });
                start_image_load_with_base_and_mid(
                    state,
                    point,
                    texture_limit,
                    still_secs,
                    victims,
                    piggyback_base,
                    tile_cache.clone(),
                    mid_req,
                );
            },
            |loader, image_id, use_bc1, tiers| loader.dispatch_image_id(image_id, use_bc1, tiers),
            |loader, image_id, use_bc7, piggyback_base_bc1, tiers| {
                loader.dispatch_image_id(
                    image_id,
                    use_bc7,
                    piggyback_base_bc1,
                    tile_cache.clone(),
                    tiers,
                )
            },
        );
    } else {
        schedule_hero_only_with_dispatcher(
            &mut commands,
            &mut state,
            &controls,
            &pause_menu,
            catalog.as_deref(),
            &navigation,
            &view_bounds,
            *texture_encoding,
            &mut budget,
            |point| initial_video_still_seconds(point, &video_still_times),
            cam,
            &mut images,
            &mut materials,
            &mut cloud,
            base_ctx.atlas.as_deref_mut(),
            atlas_pipeline_ready,
            |state, point, texture_limit, still_secs, victims| {
                start_image_load_with_base(
                    state,
                    point,
                    texture_limit,
                    still_secs,
                    victims,
                    base_tile_bc1,
                    tile_cache.clone(),
                );
            },
        );
    }
    state.drain_stale_pending_surfaces(
        &mut images,
        &mut materials,
        base_ctx.hero_readiness.as_deref_mut(),
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_tiered_billboard_loads_with_dispatch(
    commands: &mut Commands,
    state: &mut ImageLoadingState,
    controls: &BillboardControls,
    pause_menu: &PauseMenuState,
    catalog: Option<&StartMenuState>,
    navigation: &NavigationSettings,
    view_bounds: &ViewBounds,
    texture_encoding: BillboardTextureEncoding,
    budget: &mut DecodeBudget,
    video_still_seconds_for: impl Fn(&BillboardPoint) -> Option<f32>,
    camera: Option<(&Transform, &FlyCamera)>,
    focal_length_px: f32,
    billboard_world_size: f32,
    hovered_image_id: Option<usize>,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    cloud: &mut PointCloud,
    base_atlas: Option<&mut BaseBillboardAtlas>,
    base_loader: Option<&mut BaseTileLoader>,
    tiers: &mut BillboardTierStore,
    mut dispatch_hero: impl FnMut(
        &mut ImageLoadingState,
        BillboardPoint,
        u32,
        Option<f32>,
        Vec<usize>,
        bool,
    ),
    dispatch_base: impl FnMut(&mut BaseTileLoader, usize, bool, &mut BillboardTierStore) -> bool,
) {
    schedule_tiered_billboard_loads_with_dispatch_3tier(
        commands,
        state,
        controls,
        pause_menu,
        catalog,
        navigation,
        view_bounds,
        texture_encoding,
        budget,
        video_still_seconds_for,
        camera,
        focal_length_px,
        billboard_world_size,
        hovered_image_id,
        0.0,
        true,
        images,
        materials,
        cloud,
        base_atlas,
        base_loader,
        None,
        tiers,
        |state, point, limit, still, victims, has_base, _mid_piggyback| {
            dispatch_hero(state, point, limit, still, victims, has_base);
        },
        dispatch_base,
        |_, _, _, _, _| false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_tiered_billboard_loads_with_dispatch_3tier(
    commands: &mut Commands,
    state: &mut ImageLoadingState,
    controls: &BillboardControls,
    pause_menu: &PauseMenuState,
    catalog: Option<&StartMenuState>,
    navigation: &NavigationSettings,
    view_bounds: &ViewBounds,
    texture_encoding: BillboardTextureEncoding,
    budget: &mut DecodeBudget,
    video_still_seconds_for: impl Fn(&BillboardPoint) -> Option<f32>,
    camera: Option<(&Transform, &FlyCamera)>,
    focal_length_px: f32,
    billboard_world_size: f32,
    hovered_image_id: Option<usize>,
    motion_rate: f32,
    atlas_pipeline_ready: bool,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    cloud: &mut PointCloud,
    mut base_atlas: Option<&mut BaseBillboardAtlas>,
    mut base_loader: Option<&mut BaseTileLoader>,
    mut mid_loader: Option<&mut MidTileLoader>,
    tiers: &mut BillboardTierStore,
    mut dispatch_hero: impl FnMut(
        &mut ImageLoadingState,
        BillboardPoint,
        u32,
        Option<f32>,
        Vec<usize>,
        bool,
        Option<bool>,
    ),
    mut dispatch_base: impl FnMut(&mut BaseTileLoader, usize, bool, &mut BillboardTierStore) -> bool,
    mut dispatch_mid: impl FnMut(
        &mut MidTileLoader,
        usize,
        bool,
        Option<bool>,
        &mut BillboardTierStore,
    ) -> bool,
) {
    if let Some(loader) = base_loader.as_deref_mut() {
        loader.sync_config(controls);
    }
    let paused = billboard_work_paused(pause_menu, catalog);
    if paused && state.effective_budget_override.is_none() {
        return;
    }
    let encoding_changed = state.texture_format != texture_encoding.format
        || state.max_texture_side != controls.max_texture_side
        || state.device_max_texture_side != texture_encoding.max_texture_side;
    state.texture_format = texture_encoding.format;
    state.max_texture_side = controls.max_texture_side;
    state.device_max_texture_side = texture_encoding.max_texture_side;
    if encoding_changed && !tiers.is_empty() {
        tiers.refresh_estimated_hero_bytes(|id| {
            state
                .pending
                .get(id)
                .map(|point| state.point_texture_bytes(point))
        });
    }

    let immediate_override = state.effective_budget_override.is_some();
    let raw_total_budget = state
        .effective_budget_override
        .unwrap_or_else(|| controls.texture_budget_bytes());
    let hero_side_cap =
        effective_hero_side_cap(controls.max_texture_side, texture_encoding.max_texture_side);
    // Symmetric slider debounce: during the 450 ms UI slider settle window,
    // Hero partitions against the same applied budget as Base + Mid so scrubbing
    // the slider never evicts Hero down to 0 and reloads 450 ms later. Session
    // GPU overrides and GPU yield (`0`) apply immediately.
    let total_budget = base_atlas.as_deref().map_or(raw_total_budget, |atlas| {
        atlas.effective_total_budget_bytes(raw_total_budget, hero_side_cap, immediate_override)
    });
    let pending_only = state
        .pending_ready
        .keys()
        .filter(|id| !state.loaded.contains_key(id))
        .count();
    let total_points =
        state.pending.len() + state.loaded.len() + state.in_flight.len() + pending_only;
    let partition = base_atlas.as_deref().map(|atlas| {
        if mid_loader.is_some() {
            atlas.partition_budgets(total_budget, total_points, hero_side_cap)
        } else {
            // 2-tier callers without a `MidTileLoader` reserve Base only.
            let base_reserved = atlas
                .base_allocated_vram_bytes()
                .max(atlas.planned_vram_bytes(total_points, total_budget))
                .min(total_budget);
            let base_layers = atlas.max_layers_for_budget(total_budget);
            crate::base_atlas::TierVramPartition {
                base_max_layers: base_layers,
                base_target_layers: base_layers,
                base_planned_bytes: base_reserved,
                mid_enabled: false,
                mid_max_layers: 0,
                mid_max_tiles: 0,
                hero_budget_bytes: total_budget.saturating_sub(base_reserved),
            }
        }
    });
    let next_budget = partition
        .as_ref()
        .map_or(total_budget, |p| p.hero_budget_bytes);
    state.total_texture_budget_bytes = total_budget;
    state.texture_budget_bytes = next_budget;
    if paused
        && !state.uploads_paused()
        && !(state.effective_budget_override.is_some() && state.cache_over_limit())
    {
        return;
    }

    let sched_view = scheduling_view(camera, navigation);
    let clf_view = ClassifierView {
        scheduling: sched_view,
        bounds: view_bounds,
        reference_distance: navigation.reference_distance,
        focal_length_px,
        billboard_world_size,
        hovered_image_id,
        motion_rate,
    };

    state.cancel_unreachable_loads(sched_view, view_bounds);
    if let Some(loader) = mid_loader.as_deref_mut() {
        loader.cancel_unreachable(sched_view.position, view_bounds, tiers);
    }
    cancel_unreachable_pending_ready(
        state,
        sched_view,
        view_bounds,
        images,
        materials,
        Some(tiers),
    );

    if state.uploads_paused() || state.texture_budget_bytes == 0 {
        cancel_all_pending_ready(state, images, materials, Some(tiers));
    } else if state.cache_over_limit() {
        cancel_over_budget_pending_ready(
            state,
            sched_view.position,
            images,
            materials,
            Some(tiers),
        );
    }

    if state.cache_over_limit() {
        let eviction_order = if !tiers.is_empty() {
            classifier_eviction_order(state, &clf_view, tiers)
        } else {
            state.eviction_order(Valuation {
                view: sched_view,
                bounds: view_bounds,
                reference_distance: navigation.reference_distance,
                any_scored: state.scored_points != 0,
            })
        };
        let (other_residents, refreshing_residents): (Vec<usize>, Vec<usize>) = eviction_order
            .into_iter()
            .partition(|id| !state.pending_ready.contains_key(id));
        for image_id in other_residents.into_iter().chain(refreshing_residents) {
            if !state.cache_over_limit() {
                break;
            }
            if state.committed_reduction_if_evicted(image_id) == 0 {
                continue;
            }
            evict_loaded_billboard(
                commands,
                state,
                image_id,
                images,
                materials,
                cloud,
                base_atlas.as_deref_mut(),
                Some(tiers),
                atlas_pipeline_ready,
                EvictionCause::OverBudget,
            );
        }
    }

    if paused || state.uploads_paused() || total_budget == 0 {
        state.last_schedulable_hero = Some(0);
        if let Some(loader) = base_loader.as_deref_mut() {
            loader.set_frame_classification_hints(None, Some(0));
        }
        if let Some(loader) = mid_loader.as_deref_mut() {
            loader.set_frame_classification_hints(None, 0.0, false, Some(0));
        }
        return;
    }

    let base_in_flight = base_loader
        .as_deref()
        .map_or(0, BaseTileLoader::in_flight_count);
    let mid_in_flight = mid_loader
        .as_deref()
        .map_or(0, MidTileLoader::in_flight_count);
    let piggyback_tail = state.piggyback_tail_active.load(AtomicOrdering::Acquire);
    let total_in_flight = state
        .in_flight
        .len()
        .saturating_add(piggyback_tail)
        .saturating_add(base_in_flight)
        .saturating_add(mid_in_flight);
    let worker_slots = state
        .max_in_flight
        .saturating_sub(total_in_flight)
        .min(budget.remaining());

    // Even when the decode pool is saturated (`worker_slots == 0`), a hovered
    // item that currently holds an in-flight Mid job can cancel that Mid job
    // to free its own slot and dispatch Hero immediately!
    let hovered_can_preempt_mid = worker_slots == 0
        && budget.remaining() > 0
        && mid_loader.is_some()
        && hovered_image_id.is_some_and(|hid| {
            tiers.is_mid_in_flight(hid)
                && !state.in_flight.contains_key(&hid)
                && !state.pending_ready.contains_key(&hid)
                && (state.pending.get(hid).is_some()
                    || (state.loaded.contains_key(&hid) && state.is_revised_resident(hid)))
        });

    let (
        base_active,
        base_capacity,
        base_resident,
        base_use_bc1,
        mid_use_bc7,
        mid_resident,
        mid_has_allocated_free_slot,
    ) = match base_atlas.as_deref() {
        Some(atlas) => (
            atlas.is_active(),
            atlas.tile_capacity(),
            atlas.resident_tile_count(),
            atlas.use_bc1(),
            atlas.mid_use_bc7(),
            atlas.mid_resident_tile_count(),
            atlas.mid_has_allocated_free_slot(),
        ),
        None => (false, 0, 0, true, true, 0, false),
    };
    let mid_capacity = base_atlas
        .as_deref()
        .map_or(0, BaseBillboardAtlas::mid_max_tile_capacity)
        .min(partition.as_ref().map_or(0, |p| p.mid_max_tiles));
    let mid_active = base_active
        && mid_loader.is_some()
        && partition.as_ref().is_some_and(|p| p.mid_enabled)
        && mid_capacity > 0;
    let mut reserved_heroes = state.reserved_victims();

    let candidate_limit = if worker_slots > 0 {
        worker_slots
            .saturating_mul(2)
            .max(worker_slots.saturating_add(8))
    } else if hovered_can_preempt_mid {
        16
    } else {
        0
    };
    let classification = tiers.classify_frame_tiered(
        &clf_view,
        state.texture_budget_bytes,
        state.committed_texture_bytes(),
        &reserved_heroes,
        base_active,
        base_capacity,
        base_resident,
        mid_active,
        mid_capacity,
        mid_resident,
        candidate_limit,
    );

    state.last_visibility = Some(classification.visibility);
    state.last_schedulable_hero = classification.schedulable_hero_known;
    if let Some(loader) = base_loader.as_deref_mut() {
        loader.set_frame_classification_hints(
            classification.base_eviction_victim,
            classification.schedulable_base_known,
        );
    }
    if let Some(loader) = mid_loader.as_deref_mut() {
        loader.set_frame_classification_hints(
            classification.mid_eviction_victim,
            classification.mid_replace_floor,
            classification.mid_eviction_victim_hidden_by_hero,
            classification.schedulable_mid_known,
        );
    }

    let schedulable = [
        classification.schedulable_hero_known,
        classification.schedulable_mid_known,
        classification.schedulable_base_known,
    ];
    let max_in_flight = state.max_in_flight;
    let slots_after =
        |started| DecodeSlots::after_starting(started, total_in_flight, max_in_flight, schedulable);
    budget.slots = Some(slots_after(0));

    if (worker_slots == 0 && !hovered_can_preempt_mid) || classification.dispatches.is_empty() {
        return;
    }

    let effective_slots = if worker_slots > 0 { worker_slots } else { 1 };
    let mut dispatched = 0usize;
    let mut hero_eviction_order: Option<Vec<usize>> = None;
    for action in classification.dispatches {
        if dispatched >= effective_slots || budget.remaining() == 0 {
            break;
        }
        if worker_slots == 0
            && !(action.tier == BillboardTier::Hero
                && hovered_image_id == Some(action.image_id)
                && tiers.is_mid_in_flight(action.image_id))
        {
            continue;
        }
        match action.tier {
            BillboardTier::Base => {
                if let Some(loader) = base_loader.as_deref_mut() {
                    if dispatch_base(loader, action.image_id, base_use_bc1, tiers) {
                        budget.take_allowance(1);
                        dispatched += 1;
                    }
                }
            }
            BillboardTier::Mid => {
                if let Some(loader) = mid_loader.as_deref_mut() {
                    let piggyback_base_bc1 = (base_active
                        && base_capacity > 0
                        && !tiers.effective_has_base_for_id(action.image_id))
                    .then_some(base_use_bc1);
                    if dispatch_mid(
                        loader,
                        action.image_id,
                        mid_use_bc7,
                        piggyback_base_bc1,
                        tiers,
                    ) {
                        budget.take_allowance(1);
                        dispatched += 1;
                    }
                }
            }
            BillboardTier::Hero => {
                if action.is_replacement {
                    if reserved_heroes.contains(&action.image_id)
                        || state.in_flight.contains_key(&action.image_id)
                        || state.pending_ready.contains_key(&action.image_id)
                    {
                        continue;
                    }
                    let Some(point) = state.loaded.get(&action.image_id).map(|r| r.point.clone())
                    else {
                        continue;
                    };
                    if budget.take_allowance(1) == 0 {
                        break;
                    }
                    if tiers.is_mid_in_flight(action.image_id) {
                        if let Some(loader) = mid_loader.as_deref_mut() {
                            loader.cancel_in_flight_keep_pending(action.image_id, tiers);
                        }
                    }
                    let has_base = tiers.is_resident_base(point.image_id);
                    let mid_piggyback = (mid_active
                        && mid_has_allocated_free_slot
                        && !tiers.is_resident_mid(point.image_id)
                        && !tiers.is_mid_redundant(point.image_id))
                    .then_some(mid_use_bc7);
                    let texture_limit =
                        billboard_texture_limit(controls, texture_encoding, point.is_video);
                    let video_still_seconds = video_still_seconds_for(&point);
                    dispatch_hero(
                        state,
                        point,
                        texture_limit,
                        video_still_seconds,
                        vec![action.image_id],
                        has_base,
                        mid_piggyback,
                    );
                    tiers.set_hero_in_flight(action.image_id, true);
                    dispatched += 1;
                } else {
                    if state.loaded.contains_key(&action.image_id)
                        || state.in_flight.contains_key(&action.image_id)
                        || state.pending_ready.contains_key(&action.image_id)
                    {
                        continue;
                    }
                    let Some(point) = state.pending.remove(action.image_id) else {
                        continue;
                    };
                    let effective_has_base = tiers.effective_has_base_for_id(point.image_id);
                    let has_mid = tiers.is_resident_mid(point.image_id);
                    let reserved_victims = if state.cache_is_full_for(&point) {
                        let order = hero_eviction_order.get_or_insert_with(|| {
                            classifier_eviction_order(state, &clf_view, tiers)
                        });
                        let cand_bytes = state.point_texture_bytes(&point);
                        let Some(victims) = replacement_victims_by_classifier(
                            state,
                            &point,
                            cand_bytes,
                            effective_has_base,
                            has_mid,
                            &clf_view,
                            tiers,
                            order,
                            &reserved_heroes,
                            true,
                        ) else {
                            state.return_to_pending(point);
                            continue;
                        };
                        victims
                    } else {
                        Vec::new()
                    };
                    if budget.take_allowance(1) == 0 {
                        state.return_to_pending(point);
                        break;
                    }
                    // Hovered Hero preempts an in-flight Mid decode cleanly.
                    if tiers.is_mid_in_flight(action.image_id) {
                        if let Some(loader) = mid_loader.as_deref_mut() {
                            loader.cancel_in_flight_keep_pending(action.image_id, tiers);
                        }
                    }
                    for &victim in &reserved_victims {
                        reserved_heroes.insert(victim);
                    }
                    let has_base = tiers.is_resident_base(point.image_id);
                    let mid_piggyback = (mid_active
                        && mid_has_allocated_free_slot
                        && !has_mid
                        && !tiers.is_mid_redundant(point.image_id))
                    .then_some(mid_use_bc7);
                    let texture_limit =
                        billboard_texture_limit(controls, texture_encoding, point.is_video);
                    let video_still_seconds = video_still_seconds_for(&point);
                    state.coverage_revision += 1;
                    dispatch_hero(
                        state,
                        point,
                        texture_limit,
                        video_still_seconds,
                        reserved_victims,
                        has_base,
                        mid_piggyback,
                    );
                    tiers.set_hero_in_flight(action.image_id, true);
                    dispatched += 1;
                }
            }
            BillboardTier::Unloaded => {}
        }
    }
    budget.slots = Some(slots_after(dispatched));
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_image_loads_with_dispatcher(
    commands: &mut Commands,
    state: &mut ImageLoadingState,
    controls: &BillboardControls,
    pause_menu: &PauseMenuState,
    catalog: Option<&StartMenuState>,
    navigation: &NavigationSettings,
    view_bounds: &ViewBounds,
    texture_encoding: BillboardTextureEncoding,
    budget: &mut DecodeBudget,
    video_still_seconds_for: impl Fn(&BillboardPoint) -> Option<f32>,
    camera: Option<(&Transform, &FlyCamera)>,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    cloud: &mut PointCloud,
    dispatch: impl FnMut(&mut ImageLoadingState, BillboardPoint, u32, Option<f32>, Vec<usize>),
) {
    schedule_hero_only_with_dispatcher(
        commands,
        state,
        controls,
        pause_menu,
        catalog,
        navigation,
        view_bounds,
        texture_encoding,
        budget,
        video_still_seconds_for,
        camera,
        images,
        materials,
        cloud,
        None,
        true,
        dispatch,
    );
}

#[allow(clippy::too_many_arguments)]
fn schedule_hero_only_with_dispatcher(
    commands: &mut Commands,
    state: &mut ImageLoadingState,
    controls: &BillboardControls,
    pause_menu: &PauseMenuState,
    catalog: Option<&StartMenuState>,
    navigation: &NavigationSettings,
    view_bounds: &ViewBounds,
    texture_encoding: BillboardTextureEncoding,
    budget: &mut DecodeBudget,
    video_still_seconds_for: impl Fn(&BillboardPoint) -> Option<f32>,
    camera: Option<(&Transform, &FlyCamera)>,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    cloud: &mut PointCloud,
    base_atlas: Option<&mut BaseBillboardAtlas>,
    atlas_pipeline_ready: bool,
    mut dispatch: impl FnMut(&mut ImageLoadingState, BillboardPoint, u32, Option<f32>, Vec<usize>),
) {
    let paused = billboard_work_paused(pause_menu, catalog);
    if paused && state.effective_budget_override.is_none() {
        return;
    }
    state.texture_format = texture_encoding.format;
    state.max_texture_side = controls.max_texture_side;
    state.device_max_texture_side = texture_encoding.max_texture_side;
    let total_budget = state
        .effective_budget_override
        .unwrap_or_else(|| controls.texture_budget_bytes());
    let base_reserved = base_atlas.as_deref().map_or(0, |atlas| {
        let total_points = state.pending.len() + state.loaded.len() + state.in_flight.len();
        atlas
            .allocated_vram_bytes()
            .max(atlas.planned_vram_bytes(total_points, total_budget))
            .min(total_budget)
    });
    let next_budget = total_budget.saturating_sub(base_reserved);
    state.total_texture_budget_bytes = total_budget;
    state.texture_budget_bytes = next_budget;
    if paused
        && !state.uploads_paused()
        && !(state.effective_budget_override.is_some() && state.cache_over_limit())
    {
        return;
    }

    let valuation = Valuation {
        view: scheduling_view(camera, navigation),
        bounds: view_bounds,
        reference_distance: navigation.reference_distance,
        any_scored: state.scored_points != 0,
    };

    state.cancel_unreachable_loads(valuation.view, view_bounds);
    cancel_unreachable_pending_ready(state, valuation.view, view_bounds, images, materials, None);

    if state.uploads_paused() || state.texture_budget_bytes == 0 {
        cancel_all_pending_ready(state, images, materials, None);
    } else if state.cache_over_limit() {
        cancel_over_budget_pending_ready(state, valuation.view.position, images, materials, None);
    }

    evict_over_cache_limit(
        commands,
        state,
        images,
        materials,
        cloud,
        base_atlas,
        atlas_pipeline_ready,
        valuation,
    );

    if paused || state.uploads_paused() || state.texture_budget_bytes == 0 {
        return;
    }

    let capacity = state
        .max_in_flight
        .saturating_sub(state.in_flight.len())
        .min(budget.remaining());
    if capacity == 0 {
        return;
    }
    let mut replacements: Vec<_> = state.schedulable_replacements(valuation).cloned().collect();
    replacements.sort_unstable_by(|a, b| {
        valuation
            .of_point(b)
            .total_cmp(&valuation.of_point(a))
            .then(a.image_id.cmp(&b.image_id))
    });
    let replacements: Vec<_> = replacements.into_iter().take(capacity).collect();
    let first_load_slots = capacity - replacements.len();
    let first_loads = state.draw_load_candidates(valuation, first_load_slots);
    let mut started_first_load = false;
    let mut deferred_first_load = false;
    let mut eviction_order = None;
    for point in replacements.into_iter().chain(first_loads) {
        let is_resident = state.loaded.contains_key(&point.image_id);
        if budget.take_allowance(1) == 0 {
            if !is_resident {
                deferred_first_load = true;
            }
            state.return_to_pending(point);
            continue;
        }
        let reserved_victims = if is_resident {
            vec![point.image_id]
        } else if state.cache_is_full_for(&point) {
            let eviction_order =
                eviction_order.get_or_insert_with(|| state.eviction_order(valuation));
            let Some(victims) = state.replacement_victims(
                &point,
                valuation,
                eviction_order,
                DisplacementBar::ToStart,
            ) else {
                state.return_to_pending(point);
                continue;
            };
            victims
        } else {
            Vec::new()
        };
        if !is_resident {
            started_first_load = true;
        }
        let texture_limit = billboard_texture_limit(controls, texture_encoding, point.is_video);
        let video_still_seconds = video_still_seconds_for(&point);
        dispatch(
            state,
            point,
            texture_limit,
            video_still_seconds,
            reserved_victims,
        );
    }
    if first_load_slots > 0 {
        state.last_schedulable_hero =
            if state.pending.is_empty() || (!started_first_load && !deferred_first_load) {
                Some(0)
            } else {
                Some(state.pending.len())
            };
    }
}

fn initial_video_still_seconds(point: &BillboardPoint, times: &VideoStillTimes) -> Option<f32> {
    point
        .decodes_video_still()
        .then(|| times.still_seconds(point.image_id, &point.settings_key()))
}

#[derive(Clone, Copy, PartialEq)]
struct CoverageView {
    pose: Option<Transform>,
    window_size: Option<UVec2>,
    max_distance: f32,
}

#[derive(Default)]
pub(crate) struct LoadingStatsCache {
    scanned_view: Option<CoverageView>,
    coverage_revision: Option<u64>,
    base_resident_tiles: usize,
    resident_bytes: usize,
    counts: (usize, usize),
}

impl LoadingStatsCache {
    fn update(
        &mut self,
        state: &ImageLoadingState,
        base_atlas: Option<&BaseBillboardAtlas>,
        view: CoverageView,
    ) {
        let revision_changed = self.coverage_revision != Some(state.coverage_revision);
        if let Some(vis) = state.last_visibility {
            // Exact per-frame counts produced for free by BillboardTierStore.
            self.counts = (vis.visible_billboards, vis.visible_textured);
            self.scanned_view = Some(view);
        } else {
            let base_tiles = base_atlas.map_or(0, BaseBillboardAtlas::resident_tile_count);
            let base_changed = self.base_resident_tiles != base_tiles;
            let view_changed = self.scanned_view != Some(view);
            if revision_changed || view_changed || base_changed {
                let pose = view.pose.unwrap_or(Transform::IDENTITY);
                let forward = if view.pose.is_some() {
                    *pose.forward()
                } else {
                    Vec3::Z
                };
                self.counts = visible_coverage_counts(
                    state,
                    base_atlas,
                    pose.translation,
                    forward,
                    view.max_distance,
                );
                self.scanned_view = Some(view);
                self.base_resident_tiles = base_tiles;
            }
        }
        if revision_changed {
            self.resident_bytes = state.live_texture_bytes();
            self.coverage_revision = Some(state.coverage_revision);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_image_loading_stats(
    state: Res<ImageLoadingState>,
    base_atlas: Option<Res<BaseBillboardAtlas>>,
    base_loader: Option<Res<BaseTileLoader>>,
    mid_loader: Option<Res<MidTileLoader>>,
    tiers: Option<Res<BillboardTierStore>>,
    navigation: Res<NavigationSettings>,
    camera_query: Query<&Transform, With<FlyCamera>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut cache: Local<LoadingStatsCache>,
    mut stats: ResMut<BillboardStats>,
) {
    let base_atlas_ref = base_atlas.as_deref();
    let base_loader_ref = base_loader.as_deref();
    let mid_loader_ref = mid_loader.as_deref();
    let total_atlas_vram = base_atlas_ref.map_or(0, BaseBillboardAtlas::allocated_vram_bytes);
    let base_vram = base_atlas_ref.map_or(0, BaseBillboardAtlas::base_allocated_vram_bytes);
    let mid_vram = base_atlas_ref.map_or(0, BaseBillboardAtlas::mid_allocated_vram_bytes);
    let mut next = *stats;
    next.loaded = state.loaded.len();
    next.failed = state.failed.len() + state.broken.len();
    next.in_flight = state.in_flight.len();
    next.pending = state.pending.len();
    next.schedulable_pending = state.last_schedulable_hero.unwrap_or(state.pending.len());
    next.uploaded_textures = state
        .last_upload_count
        .saturating_add(base_loader_ref.map_or(0, BaseTileLoader::last_upload_count))
        .saturating_add(mid_loader_ref.map_or(0, MidTileLoader::last_upload_count));
    next.uploaded_bytes = state
        .last_upload_bytes
        .saturating_add(base_loader_ref.map_or(0, BaseTileLoader::last_upload_bytes))
        .saturating_add(mid_loader_ref.map_or(0, MidTileLoader::last_upload_bytes));
    next.upload_queue = state
        .completed
        .len()
        .saturating_add(state.pending_ready.len());
    next.base_tiled = base_atlas_ref.map_or(0, BaseBillboardAtlas::resident_tile_count);
    next.base_in_flight = base_loader_ref.map_or(0, BaseTileLoader::in_flight_count);
    next.base_busy = base_loader_ref.is_some_and(|loader| !loader.workers_idle());
    next.base_vram_bytes = base_vram;
    next.mid_tiled = base_atlas_ref.map_or(0, BaseBillboardAtlas::mid_resident_tile_count);
    next.mid_in_flight = mid_loader_ref.map_or(0, MidTileLoader::in_flight_count);
    next.mid_busy = mid_loader_ref.is_some_and(|loader| !loader.workers_idle());
    next.mid_vram_bytes = mid_vram;
    next.unique_covered = tiers.as_deref().map_or(
        next.loaded.saturating_add(next.base_tiled),
        BillboardTierStore::unique_covered_count,
    );
    if let Some(loader) = base_loader_ref {
        let cs = loader.cache_stats();
        next.tile_cache_enabled = cs.enabled;
        next.tile_cache_demoted = cs.demoted_to_memory_only;
        next.tile_cache_entries = cs.entry_count;
        next.tile_cache_used_bytes = cs.used_bytes;
        next.tile_cache_max_bytes = cs.max_bytes;
    }
    let view = CoverageView {
        pose: camera_query.single().ok().copied(),
        window_size: windows
            .single()
            .ok()
            .map(|window| window.resolution.physical_size()),
        max_distance: billboard_orientation_max_distance(&navigation),
    };
    cache.update(&state, base_atlas_ref, view);
    next.texture_bytes_used = state
        .committed_with_resident_bytes(cache.resident_bytes)
        .saturating_add(total_atlas_vram);
    next.texture_budget_bytes = if base_atlas_ref.is_some() {
        state.total_texture_budget_bytes
    } else {
        state.texture_budget_bytes
    };

    if let Some(vis) = state.last_visibility {
        next.visible_billboards = vis.visible_billboards;
        next.visible_textured = vis.visible_textured;
        next.visible_mid = vis.visible_mid;
        next.visible_hero = vis.visible_hero;
        next.perceptual_quality = if vis.perceptual_weight_sum > 0.0 {
            (vis.perceptual_quality_sum / vis.perceptual_weight_sum) as f32
        } else {
            1.0
        };
    } else {
        let (visible, textured) = cache.counts;
        next.visible_billboards = visible;
        next.visible_textured = textured;
        next.visible_mid = 0;
        next.visible_hero = next.loaded.min(visible);
        next.perceptual_quality = if visible > 0 {
            (textured as f32 / visible as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    let tally = &state.encode_tally;
    next.encode_opaque_surfaces = tally.opaque_surfaces;
    next.encode_mixed_surfaces = tally.mixed_surfaces;
    next.encode_opaque_texels = tally.opaque_texels;
    next.encode_mixed_texels = tally.mixed_texels;
    next.encode_opaque_nanos = tally.opaque_encode_nanos;
    next.encode_mixed_nanos = tally.mixed_encode_nanos;
    next.cache_churn = state.cache_churn;
    stats.set_if_neq(next);
}

/// Points near enough and in front of the camera to be worth showing, and
/// how many of those actually have a texture (either full-res Hero or Tier-0
/// base atlas tile).
///
/// "In view" reuses the orientation test rather than inventing a second
/// notion of visibility, so this counts exactly the billboards the renderer
/// is turning toward the camera.
fn visible_coverage_counts(
    state: &ImageLoadingState,
    base_atlas: Option<&BaseBillboardAtlas>,
    camera_position: Vec3,
    camera_forward: Vec3,
    max_distance: f32,
) -> (usize, usize) {
    let max_distance_squared = max_distance * max_distance;
    let in_view = |position: Vec3| {
        billboard_should_update(
            camera_position,
            camera_forward,
            position,
            max_distance_squared,
        )
    };
    let mut textured = state
        .loaded
        .values()
        .filter(|record| in_view(record.point.position))
        .count();
    let mut missing = 0usize;
    for (image_id, position) in state.pending.id_positions() {
        if !in_view(position) {
            continue;
        }
        if base_atlas.is_some_and(|atlas| atlas.has_any_tile(image_id)) {
            textured += 1;
        } else {
            missing += 1;
        }
    }
    (textured + missing, textured)
}

#[allow(clippy::too_many_arguments)]
pub fn receive_image_loads(
    mut commands: Commands,
    mut state: ResMut<ImageLoadingState>,
    pause_menu: Res<PauseMenuState>,
    catalog: Option<Res<StartMenuState>>,
    billboard_mesh: Res<BillboardMesh>,
    billboard_world_size: Res<BillboardWorldSize>,
    navigation: Res<NavigationSettings>,
    view_bounds: Res<ViewBounds>,
    camera_query: Query<(&Transform, &FlyCamera)>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cloud: ResMut<PointCloud>,
    mut billboard_query: Query<&mut MediaBillboard>,
    mut base_ctx: BaseReceiveContext,
    mut upload_budget: Option<ResMut<FrameUploadBudget>>,
) {
    state.last_upload_count = 0;
    state.last_upload_bytes = 0;
    let base_has_work = base_ctx
        .loader
        .as_deref()
        .is_some_and(BaseTileLoader::has_pending_upload_work);
    let mid_has_work = base_ctx
        .mid_loader
        .as_deref()
        .is_some_and(MidTileLoader::has_pending_upload_work);
    let mid_use_bc7 = base_ctx
        .atlas
        .as_deref()
        .is_none_or(BaseBillboardAtlas::mid_use_bc7);
    let mut fallback_budget = FrameUploadBudget::default();
    let frame_budget: &mut FrameUploadBudget = match upload_budget.as_deref_mut() {
        Some(b) => b,
        None => &mut fallback_budget,
    };
    frame_budget.begin_frame(base_has_work, mid_has_work, mid_use_bc7);
    state.drain_stale_pending_surfaces(
        &mut images,
        &mut materials,
        base_ctx.hero_readiness.as_deref_mut(),
    );
    if state.uploads_paused() || state.texture_budget_bytes == 0 {
        cancel_all_pending_ready(
            &mut state,
            &mut images,
            &mut materials,
            Some(&mut base_ctx.tiers),
        );
        state.drain_stale_pending_surfaces(
            &mut images,
            &mut materials,
            base_ctx.hero_readiness.as_deref_mut(),
        );
        while let Some(completed) = state.completed.pop_front() {
            let id = completed.point.image_id;
            if state.discard_decode(completed, &mut images, &mut materials) {
                base_ctx.tiers.set_hero_in_flight(id, false);
            }
        }
        return;
    }
    if billboard_work_paused(&pause_menu, catalog.as_deref()) {
        return;
    }

    let score_strength = match (base_ctx.score_hud.as_deref(), base_ctx.controls.as_deref()) {
        (Some(hud), Some(controls)) => crate::scores::effective_strength(hud, controls),
        _ => 0.0,
    };
    let defer_until_gpu_ready = base_ctx
        .hero_readiness
        .as_deref()
        .is_some_and(HeroSurfaceReadinessBridge::requires_render_ack);
    let atlas_pipeline_ready = base_ctx
        .hero_readiness
        .as_deref()
        .is_none_or(HeroSurfaceReadinessBridge::atlas_pipeline_ready);

    let frame_start = Instant::now();
    let view = scheduling_view(camera_query.single().ok(), &navigation);
    let mut uploaded_textures = 0;
    let mut uploaded_bytes = 0usize;
    let mut spawned_billboards = 0;
    let mut processed_results = 0;

    #[cfg(test)]
    let ignore_time_budget = state.ignore_receive_time_budget;
    #[cfg(not(test))]
    let ignore_time_budget = false;

    while uploaded_textures < BILLBOARD_RECEIVE_MAX_UPLOADS_PER_FRAME
        && spawned_billboards < BILLBOARD_RECEIVE_MAX_SPAWNS_PER_FRAME
        && (ignore_time_budget || frame_start.elapsed() < BILLBOARD_RECEIVE_FRAME_BUDGET)
    {
        let Some(mut completed) = state.completed.pop_front() else {
            break;
        };
        let keep_existing_on_fallback =
            completed.used_fallback && state.loaded.contains_key(&completed.point.image_id);
        let completed_bytes = if keep_existing_on_fallback {
            0
        } else {
            completed
                .uploaded_surface
                .as_ref()
                .map(|surface| surface.bytes)
                .or_else(|| {
                    completed
                        .result
                        .as_ref()
                        .ok()
                        .and_then(|decoded| decoded.surface.as_ref())
                        .map(|surface| surface.pixels.len())
                })
                .unwrap_or(0)
        };
        if !frame_budget.can_upload_hero(completed_bytes) {
            state.completed.push_front(completed);
            break;
        }
        processed_results += 1;

        // Count the encode split once per decode, before any of the paths
        // below can drop or requeue this result. The work was performed by
        // the worker regardless of whether the surface ends up on screen.
        if !completed.encode_tally_counted {
            completed.encode_tally_counted = true;
            let tally = completed.encode_tally;
            state.encode_tally.add(&tally);
        }

        if completed.cancel.is_cancelled() {
            let id = completed.point.image_id;
            if state.discard_decode(completed, &mut images, &mut materials) {
                base_ctx.tiers.set_hero_in_flight(id, false);
            }
            continue;
        }

        let Some(in_flight) = state
            .in_flight
            .get(&completed.point.image_id)
            .filter(|load| load.cancel.same_work(&completed.cancel))
        else {
            remove_uploaded_billboard_surface(
                &completed.uploaded_surface,
                &mut images,
                &mut materials,
            );
            drop_in_background_if_ready(completed);
            continue;
        };
        if in_flight.texture_limit != completed.texture_limit {
            let in_flight = state
                .in_flight
                .remove(&completed.point.image_id)
                .expect("in-flight load was inspected above");
            base_ctx
                .tiers
                .set_hero_in_flight(completed.point.image_id, false);
            remove_uploaded_billboard_surface(
                &completed.uploaded_surface,
                &mut images,
                &mut materials,
            );
            state.return_to_pending(in_flight.point);
            drop_in_background_if_ready(completed);
            continue;
        }

        let point = in_flight.point.clone();

        let keep_existing_on_fallback =
            completed.used_fallback && state.loaded.contains_key(&point.image_id);
        if !keep_existing_on_fallback {
            if let Ok(decoded) = &mut completed.result {
                if let Some(surface) = decoded.surface.take() {
                    let layout = BillboardSurfaceLayout {
                        x: surface.x,
                        y: surface.y,
                        width: surface.width,
                        height: surface.height,
                    };
                    let texture_handle = images.add(billboard_surface_to_bevy_image(surface));
                    let base_color =
                        crate::scores::billboard_surface_color(score_strength, point.score);
                    let material_handle = materials.add(StandardMaterial {
                        base_color,
                        base_color_texture: Some(texture_handle.clone()),
                        alpha_mode: BILLBOARD_SURFACE_ALPHA_MODE,
                        cull_mode: None,
                        unlit: true,
                        ..default()
                    });
                    completed.uploaded_surface = Some(UploadedBillboardSurface {
                        layout,
                        texture_handle,
                        material_handle,
                        bytes: completed_bytes,
                    });
                    uploaded_textures += 1;
                    uploaded_bytes += completed_bytes;
                    frame_budget.record_hero(completed_bytes);
                } else if completed.uploaded_surface.is_some() {
                    uploaded_textures += 1;
                    uploaded_bytes += completed_bytes;
                    frame_budget.record_hero(completed_bytes);
                }
            }
        }

        state.in_flight.remove(&point.image_id);
        base_ctx.tiers.set_hero_in_flight(point.image_id, false);
        let had_base_before_piggyback = base_ctx.tiers.effective_has_base_for_id(point.image_id);
        let had_mid_before_piggyback = base_ctx.tiers.is_resident_mid(point.image_id);
        let piggyback_tile = completed.base_tile.take();
        match completed.result {
            Ok(decoded) => {
                if let Some(tile) = piggyback_tile {
                    if !completed.used_fallback {
                        if let (Some(atlas), Some(bridge)) = (
                            base_ctx.atlas.as_deref_mut(),
                            base_ctx.bridge.as_deref_mut(),
                        ) {
                            let base_bytes = tile.mips.len();
                            if !frame_budget.can_upload_base(base_bytes) {
                                frame_budget.note_base_blocked();
                                // Skip optional Hero -> Base GPU piggyback on an
                                // already-full/oversized Hero upload frame so
                                // combined uploads never bypass the 4 MiB cap.
                            } else {
                                let evicted = atlas.install_tile(
                                    point.image_id,
                                    tile,
                                    bridge,
                                    Some(&mut base_ctx.chunk_vis),
                                    view.position,
                                    &mut base_ctx.tiers,
                                );
                                if atlas.is_active() && atlas.has_tile(point.image_id) {
                                    uploaded_bytes += base_bytes;
                                    frame_budget.record_hero_base_piggyback(base_bytes);
                                    if let Some(loader) = base_ctx.loader.as_deref_mut() {
                                        loader.mark_tiled(point.image_id, &mut base_ctx.tiers);
                                    }
                                    if atlas_pipeline_ready
                                        && !state.is_drawable(point.image_id)
                                        && atlas.is_tile_visible_on_base(point.image_id)
                                    {
                                        cloud.set_point_visible(point.image_id, false);
                                    }
                                }
                                if let Some(victim_id) = evicted {
                                    if !state.is_drawable(victim_id)
                                        && !atlas.has_any_tile(victim_id)
                                    {
                                        cloud.set_point_visible(victim_id, true);
                                    }
                                    if let (Some(loader), Some(scene), Some(index)) = (
                                        base_ctx.loader.as_deref_mut(),
                                        base_ctx.scene.as_deref(),
                                        base_ctx.point_index.as_deref(),
                                    ) {
                                        if let Some(slot) = index.get(victim_id) {
                                            if let Some(victim_point) = scene.image_points.get(slot)
                                            {
                                                loader.enqueue_point(
                                                    victim_point,
                                                    Some(&base_ctx.video_times),
                                                    &mut base_ctx.tiers,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let texture_side = decoded.side;
                let resident_bytes = completed
                    .uploaded_surface
                    .as_ref()
                    .map_or(0, |surface| surface.bytes);
                if point.source_size.is_none() && resident_bytes > 0 {
                    let format = state.texture_format;
                    state.observed_bytes.insert(
                        point.image_id,
                        ObservedTextureBytes {
                            visual: point.visual(),
                            texture_limit: completed.texture_limit,
                            format,
                            bytes: resident_bytes,
                        },
                    );
                    base_ctx
                        .tiers
                        .set_estimated_hero_bytes(point.image_id, resident_bytes);
                }

                let is_replacement = state.loaded.contains_key(&point.image_id);
                if is_replacement && completed.used_fallback {
                    // A transient read failure for a newer live preview must not
                    // clobber an already-resident preview or rich StatusCard with
                    // a blank fallback card.
                    remove_uploaded_billboard_surface(
                        &completed.uploaded_surface,
                        &mut images,
                        &mut materials,
                    );
                    let entity = state.loaded[&point.image_id].entity;
                    if let Ok(mut billboard) = billboard_query.get_mut(entity) {
                        billboard.update_identity_metadata(&point);
                    }
                    let record = state
                        .loaded
                        .get_mut(&point.image_id)
                        .expect("loaded billboard was inspected above");
                    record.visual = point.visual();
                    record.point = point;
                    state
                        .preserved_surface_sizes
                        .insert(completed.point.image_id);
                    base_ctx
                        .tiers
                        .set_revised_hero(completed.point.image_id, false);
                    state.coverage_revision += 1;
                    continue;
                }

                // Never stage or commit an empty surface (e.g. a degenerate
                // zero-content decode) that would hide Base/PointCloud without
                // drawing a Hero quad.
                if completed.uploaded_surface.is_none() {
                    if is_replacement {
                        let failed_visual = state
                            .loaded
                            .get(&point.image_id)
                            .map_or_else(|| point.visual(), |record| record.point.visual());
                        state.failed.insert(point.image_id, failed_visual);
                        state.preserved_surface_sizes.insert(point.image_id);
                        base_ctx.tiers.set_hero_failed(point.image_id, true);
                        base_ctx.tiers.set_revised_hero(point.image_id, false);
                    } else {
                        state.failed.insert(point.image_id, point.visual());
                        base_ctx.tiers.set_hero_failed(point.image_id, true);
                    }
                    eprintln!(
                        "Skipping empty decoded surface for image {}",
                        point.image_id
                    );
                    continue;
                }

                let (into_free_room, reserved_victims) = if is_replacement {
                    (false, Vec::new())
                } else {
                    // A new billboard needs room. Residents are reserved now
                    // and evicted atomically on commit (not at staging), so
                    // cancelling a staged Hero never displaces live residents.
                    let victims = if state.cache_is_full_for_bytes(resident_bytes) {
                        if !base_ctx.tiers.is_empty() {
                            let clf_view = base_ctx.classifier_view(
                                view,
                                &view_bounds,
                                navigation.reference_distance,
                                billboard_world_size.0,
                            );
                            let order =
                                classifier_eviction_order(&state, &clf_view, &base_ctx.tiers);
                            let reserved = state.reserved_victims();
                            replacement_victims_by_classifier(
                                &state,
                                &point,
                                resident_bytes,
                                had_base_before_piggyback,
                                had_mid_before_piggyback,
                                &clf_view,
                                &base_ctx.tiers,
                                &order,
                                &reserved,
                                false,
                            )
                        } else {
                            let valuation = Valuation {
                                view,
                                bounds: &view_bounds,
                                reference_distance: navigation.reference_distance,
                                any_scored: state.scored_points != 0,
                            };
                            let eviction_order = state.eviction_order(valuation);
                            state.replacement_victims(
                                &point,
                                valuation,
                                &eviction_order,
                                DisplacementBar::OnArrival(resident_bytes),
                            )
                        }
                    } else {
                        Some(Vec::new())
                    };
                    let Some(victims) = victims else {
                        remove_uploaded_billboard_surface(
                            &completed.uploaded_surface,
                            &mut images,
                            &mut materials,
                        );
                        // Even if Hero couldn't displace a resident, its piggybacked
                        // Tier-0 tile was installed above so hide the cube if tiled
                        // and atlas pipelines are compiled.
                        if atlas_pipeline_ready
                            && base_ctx.atlas.as_deref().is_some_and(|atlas| {
                                atlas.is_active() && atlas.is_tile_visible_on_base(point.image_id)
                            })
                        {
                            cloud.set_point_visible(point.image_id, false);
                        }
                        state.cache_churn.discarded_decodes += 1;
                        state.return_to_pending(point);
                        continue;
                    };
                    let free_room = victims.is_empty();
                    (free_room, victims)
                };

                // Drop any older superseded pending-ready entry for this image.
                if let Some(old_pending) = state.pending_ready.remove(&point.image_id) {
                    if let Some(bridge) = base_ctx.hero_readiness.as_deref_mut() {
                        bridge.cancel_pending(point.image_id, old_pending.stage_gen);
                    }
                    remove_uploaded_billboard_surface(
                        &old_pending.uploaded_surface,
                        &mut images,
                        &mut materials,
                    );
                }

                let image_id = point.image_id;
                state.next_stage_gen = state.next_stage_gen.wrapping_add(1).max(1);
                let stage_gen = state.next_stage_gen;
                let catalog_gen = state.catalog_gen;
                let mat_id = completed
                    .uploaded_surface
                    .as_ref()
                    .map(|surface| surface.material_handle.id());
                let visual = point.visual();
                state.pending_ready.insert(
                    image_id,
                    PendingReadyHero {
                        stage_gen,
                        catalog_gen,
                        point,
                        visual,
                        resident_bytes,
                        texture_side,
                        texture_limit: completed.texture_limit,
                        uploaded_surface: completed.uploaded_surface,
                        used_fallback: completed.used_fallback,
                        video_source_size: decoded.video_source_size,
                        into_free_room,
                        reserved_victims,
                        pending_frames: 0,
                    },
                );
                base_ctx.tiers.set_hero_staged(image_id, true);
                state.coverage_revision += 1;

                if let (true, Some(material_id)) = (defer_until_gpu_ready, mat_id) {
                    // Prepare-first: wait for render world to confirm `PreparedMaterial`,
                    // bind-group slab, and compiled Hero render pipeline(s) before hiding
                    // Base or swapping an existing Hero surface.
                    if let Some(bridge) = base_ctx.hero_readiness.as_deref_mut() {
                        bridge.register_pending(image_id, stage_gen, material_id);
                    }
                } else if commit_pending_ready_hero(
                    image_id,
                    stage_gen,
                    score_strength,
                    &mut commands,
                    &mut state,
                    &billboard_mesh.0,
                    billboard_world_size.0,
                    &mut images,
                    &mut materials,
                    &mut cloud,
                    base_ctx.atlas.as_deref_mut(),
                    base_ctx.mid_loader.as_deref_mut(),
                    Some(&mut base_ctx.tiers),
                    atlas_pipeline_ready,
                    &mut billboard_query,
                    &mut base_ctx.surface_query,
                ) {
                    spawned_billboards += 1;
                }
            }
            Err(error) => {
                remove_uploaded_billboard_surface(
                    &completed.uploaded_surface,
                    &mut images,
                    &mut materials,
                );
                if let Some(record) = state.loaded.get(&point.image_id) {
                    let failed_visual = record.point.visual();
                    state.failed.insert(point.image_id, failed_visual);
                    state.preserved_surface_sizes.insert(point.image_id);
                    base_ctx.tiers.set_revised_hero(point.image_id, false);
                } else {
                    state.failed.insert(point.image_id, point.visual());
                }
                base_ctx.tiers.set_hero_failed(point.image_id, true);
                match error {
                    LoadError::File(problem) => {
                        let visual_hash = point_visual_hash(&point);
                        state.broken.note(point.image_id, visual_hash, problem);
                    }
                    LoadError::Stopped(reason) => {
                        eprintln!("Failed to load image {}: {reason}", point.image_id);
                    }
                }
            }
        }
    }

    state.last_upload_count = uploaded_textures;
    state.last_upload_bytes = uploaded_bytes;

    if processed_results == 0 {
        return;
    }
    report_image_loading_progress(&mut state);
}

fn report_image_loading_progress(state: &mut ImageLoadingState) {
    // A resident Hero whose in-place refresh failed remains in both `loaded`
    // and `failed`; count it once so progress totals never double-count.
    let non_resident_failed = state
        .failed
        .keys()
        .filter(|id| !state.loaded.contains_key(*id))
        .count();
    let completed_count = state.loaded.len() + non_resident_failed;
    let finished_loading_window = state.committed_texture_bytes() >= state.texture_budget_bytes
        || (state.pending.is_empty()
            && state.in_flight.is_empty()
            && state.pending_ready.is_empty()
            && state.completed.is_empty());
    if completed_count >= state.last_reported_completed + 50
        || (finished_loading_window && completed_count != state.last_reported_completed)
    {
        #[cfg(test)]
        let quiet = state.quiet_progress_logs;
        #[cfg(not(test))]
        let quiet = false;
        if !quiet {
            println!(
                "Loaded {} image textures ({} failed, {} in flight, {} pending, {} queued, {:.1}/{:.1} GiB VRAM)",
                state.loaded.len(),
                state.failed.len() + state.broken.len(),
                state.in_flight.len(),
                state.pending.len(),
                state.completed.len() + state.pending_ready.len(),
                state.committed_texture_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                state.texture_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        state.last_reported_completed = completed_count;
    }
}

#[derive(SystemParam)]
pub struct CommitHeroContext<'w> {
    readiness: Option<ResMut<'w, HeroSurfaceReadinessBridge>>,
    base_atlas: Option<ResMut<'w, BaseBillboardAtlas>>,
    mid_loader: Option<ResMut<'w, MidTileLoader>>,
    tiers: ResMut<'w, BillboardTierStore>,
    pause_menu: Option<Res<'w, PauseMenuState>>,
    catalog: Option<Res<'w, StartMenuState>>,
    score_hud: Option<Res<'w, ScoreHudState>>,
    controls: Option<Res<'w, BillboardControls>>,
}

/// Single main-world owner for committing GPU-prepared Hero surfaces:
/// drains render-world readiness acknowledgements from
/// [`HeroSurfaceReadinessBridge`] and atomically spawns Hero entities (or swaps
/// existing Hero surfaces in-place) while hiding Base/PointCloud on the exact
/// same frame.
#[allow(clippy::too_many_arguments)]
pub fn commit_ready_hero_billboards(
    mut commands: Commands,
    mut state: ResMut<ImageLoadingState>,
    billboard_mesh: Res<BillboardMesh>,
    billboard_world_size: Res<BillboardWorldSize>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cloud: ResMut<PointCloud>,
    mut billboard_query: Query<&mut MediaBillboard>,
    mut surface_query: BillboardSurfaceQuery,
    mut ctx: CommitHeroContext,
) {
    state.drain_stale_pending_surfaces(&mut images, &mut materials, ctx.readiness.as_deref_mut());
    let Some(bridge) = ctx.readiness.as_deref_mut() else {
        return;
    };
    let score_strength = match (ctx.score_hud.as_deref(), ctx.controls.as_deref()) {
        (Some(hud), Some(controls)) => crate::scores::effective_strength(hud, controls),
        _ => 0.0,
    };
    let current_view_gen = bridge.view_pipeline_gen();
    let atlas_pipeline_ready = bridge.atlas_pipeline_ready();
    let acks = std::mem::take(&mut bridge.ready_acks);
    let mut changed = false;
    for (image_id, stage_gen, ack_view_gen) in acks {
        if ack_view_gen != current_view_gen {
            // The scene camera's HDR/tonemapping/prepass/MSAA pipeline changed
            // after this ack was emitted; re-register the still-staged material
            // so it re-validates on the new pipeline before hiding Base.
            if let Some(pending) = state
                .pending_ready
                .get(&image_id)
                .filter(|p| p.stage_gen == stage_gen && p.catalog_gen == state.catalog_gen)
            {
                if let Some(surface) = pending.uploaded_surface.as_ref() {
                    bridge.register_pending(image_id, stage_gen, surface.material_handle.id());
                }
            }
            continue;
        }
        if commit_pending_ready_hero(
            image_id,
            stage_gen,
            score_strength,
            &mut commands,
            &mut state,
            &billboard_mesh.0,
            billboard_world_size.0,
            &mut images,
            &mut materials,
            &mut cloud,
            ctx.base_atlas.as_deref_mut(),
            ctx.mid_loader.as_deref_mut(),
            Some(&mut ctx.tiers),
            atlas_pipeline_ready,
            &mut billboard_query,
            &mut surface_query,
        ) {
            changed = true;
        }
    }

    let paused = ctx
        .pause_menu
        .as_deref()
        .is_some_and(|pm| billboard_work_paused(pm, ctx.catalog.as_deref()));
    if !paused
        && !state.uploads_paused()
        && bridge.hero_pipeline_ready
        && !state.pending_ready.is_empty()
    {
        let mut expired = Vec::new();
        for (&image_id, pending) in &mut state.pending_ready {
            pending.pending_frames = pending.pending_frames.saturating_add(1);
            if pending.pending_frames >= MAX_PENDING_READY_FRAMES {
                expired.push(image_id);
            }
        }
        for image_id in expired {
            let Some(pending) = state.pending_ready.remove(&image_id) else {
                continue;
            };
            bridge.cancel_pending(image_id, pending.stage_gen);
            remove_uploaded_billboard_surface(
                &pending.uploaded_surface,
                &mut images,
                &mut materials,
            );
            eprintln!(
                "Hero surface for image {image_id} expired after {MAX_PENDING_READY_FRAMES} frames awaiting GPU readiness"
            );
            ctx.tiers.set_hero_staged(image_id, false);
            if let Some(record) = state.loaded.get(&image_id) {
                let failed_visual = record.point.visual();
                state.failed.insert(image_id, failed_visual);
                state.preserved_surface_sizes.insert(image_id);
                ctx.tiers.set_hero_failed(image_id, true);
                ctx.tiers.set_revised_hero(image_id, false);
            } else {
                state.failed.insert(image_id, pending.visual);
                ctx.tiers.set_hero_failed(image_id, true);
            }
            state.coverage_revision += 1;
            changed = true;
        }
    }

    if changed {
        report_image_loading_progress(&mut state);
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_pending_ready_hero(
    image_id: usize,
    stage_gen: u64,
    score_strength: f32,
    commands: &mut Commands,
    state: &mut ImageLoadingState,
    billboard_mesh: &Handle<Mesh>,
    billboard_world_size: f32,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    cloud: &mut PointCloud,
    mut base_atlas: Option<&mut BaseBillboardAtlas>,
    mid_loader: Option<&mut MidTileLoader>,
    mut tiers: Option<&mut BillboardTierStore>,
    atlas_pipeline_ready: bool,
    billboard_query: &mut Query<&mut MediaBillboard>,
    surface_query: &mut BillboardSurfaceQuery,
) -> bool {
    let matches_current = state.pending_ready.get(&image_id).is_some_and(|pending| {
        pending.stage_gen == stage_gen && pending.catalog_gen == state.catalog_gen
    });
    if !matches_current {
        return false;
    }
    let pending = state
        .pending_ready
        .remove(&image_id)
        .expect("verified pending_ready entry above");
    let source_size = if pending.used_fallback {
        Some(UVec2::splat(pending.texture_side))
    } else {
        pending.video_source_size.or(pending.point.source_size)
    };
    if pending.used_fallback || pending.video_source_size.is_some() {
        state.preserved_surface_sizes.insert(image_id);
    } else {
        state.preserved_surface_sizes.remove(&image_id);
    }

    // Recompute score dimming at commit time so toggling scores while the Hero
    // was awaiting GPU readiness never leaves the committed material stuck with
    // a stale tint. Only call `get_mut` when the color actually changed so
    // unchanged materials do not trigger redundant render re-preparation.
    if let Some(surface) = pending.uploaded_surface.as_ref() {
        let expected_color =
            crate::scores::billboard_surface_color(score_strength, pending.point.score);
        if materials
            .get(&surface.material_handle)
            .is_some_and(|mat| mat.base_color != expected_color)
        {
            if let Some(mat) = materials.get_mut(&surface.material_handle) {
                mat.base_color = expected_color;
            }
        }
    }

    if state.loaded.contains_key(&image_id) {
        let (entity, old_assets) = {
            let record = &state.loaded[&image_id];
            (record.entity, record.surface_assets.clone())
        };
        let surface_assets = match (old_assets.entity, pending.uploaded_surface) {
            (Some(surface_entity), Some(new_surface)) => {
                // Swap material and layout transform in-place on the existing
                // surface child entity so zero overlapping Hero quads exist.
                let new_transform = billboard_surface_transform(
                    new_surface.layout,
                    pending.texture_side,
                    billboard_world_size,
                );
                if let Ok((mut mat, mut transform)) = surface_query.get_mut(surface_entity) {
                    mat.0 = new_surface.material_handle.clone();
                    *transform = new_transform;
                    BillboardSurfaceAssets {
                        entity: Some(surface_entity),
                        texture_handle: Some(new_surface.texture_handle),
                        material_handle: Some(new_surface.material_handle),
                    }
                } else {
                    attach_billboard_surface(
                        commands,
                        entity,
                        billboard_mesh,
                        pending.texture_side,
                        billboard_world_size,
                        Some(new_surface),
                    )
                }
            }
            (None, Some(new_surface)) => attach_billboard_surface(
                commands,
                entity,
                billboard_mesh,
                pending.texture_side,
                billboard_world_size,
                Some(new_surface),
            ),
            (Some(old_entity), None) => {
                commands.entity(old_entity).despawn();
                BillboardSurfaceAssets::default()
            }
            (None, None) => BillboardSurfaceAssets::default(),
        };
        old_assets.remove(images, materials);
        if let Ok(mut billboard) = billboard_query.get_mut(entity) {
            billboard.update_identity_metadata(&pending.point);
            billboard.source_size = source_size;
            billboard.texture_side = pending.texture_side;
            billboard.surface_assets = surface_assets.clone();
        }
        let record = state
            .loaded
            .get_mut(&image_id)
            .expect("loaded billboard was inspected above");
        record.visual = pending.visual;
        record.resident_bytes = pending.resident_bytes;
        record.point = pending.point;
        record.texture_side = pending.texture_side;
        record.texture_limit = pending.texture_limit;
        record.surface_assets = surface_assets;
        let record_differs = record.visual != record.point.visual();
        state.failed.remove(&image_id);
        let still_revised = record_differs && !state.failed.contains_key(&image_id);
        if let Some(tiers) = tiers {
            tiers.set_resident_hero(image_id, true, Some(pending.resident_bytes));
            tiers.set_revised_hero(image_id, still_revised);
        }
        state.coverage_revision += 1;
        return false;
    }

    // Evict deferred displacement victims atomically as the new Hero commits.
    for victim_id in pending.reserved_victims {
        if victim_id != image_id && state.loaded.contains_key(&victim_id) {
            evict_loaded_billboard(
                commands,
                state,
                victim_id,
                images,
                materials,
                cloud,
                base_atlas.as_deref_mut(),
                tiers.as_deref_mut(),
                atlas_pipeline_ready,
                EvictionCause::Arrival,
            );
        }
    }

    let entity = commands
        .spawn((
            Transform::from_translation(pending.point.position)
                .with_scale(Vec3::splat(pending.point.scale)),
            Visibility::Inherited,
            Name::new(format!("media billboard {}", pending.point.image_id)),
        ))
        .id();
    let surface_assets = attach_billboard_surface(
        commands,
        entity,
        billboard_mesh,
        pending.texture_side,
        billboard_world_size,
        pending.uploaded_surface,
    );
    commands.entity(entity).insert(MediaBillboard {
        image_id: pending.point.image_id,
        point_key: pending.point.point_key.clone(),
        primary_rev: pending.point.primary_rev,
        settings_key: pending.point.settings_key(),
        path: pending.point.path.clone(),
        is_video: pending.point.is_video,
        duration_seconds: pending.point.duration_seconds,
        source_size,
        texture_side: pending.texture_side,
        surface_assets: surface_assets.clone(),
    });

    cloud.set_point_visible(image_id, false);
    if let Some(atlas) = base_atlas {
        atlas.set_hidden_by_hero(image_id, true);
    }
    if let (Some(loader), Some(tiers)) = (mid_loader, tiers.as_deref_mut()) {
        loader.cancel_in_flight_keep_pending(image_id, tiers);
    }
    if state.evicted_ids.contains(&image_id) {
        state.cache_churn.reloads += 1;
        if pending.into_free_room {
            state.cache_churn.reloads_into_free_room += 1;
        }
    }
    state.coverage_revision += 1;
    if let Some(tiers) = tiers {
        tiers.set_resident_hero(image_id, true, Some(pending.resident_bytes));
    }
    state.loaded.insert(
        image_id,
        LoadedBillboardRecord {
            visual: pending.visual,
            resident_bytes: pending.resident_bytes,
            point: pending.point,
            entity,
            texture_side: pending.texture_side,
            texture_limit: pending.texture_limit,
            surface_assets,
        },
    );
    true
}

#[cfg(test)]
fn upload_fits_frame_budget(
    uploaded_count: usize,
    uploaded_bytes: usize,
    next_bytes: usize,
) -> bool {
    uploaded_count == 0
        || uploaded_bytes.saturating_add(next_bytes) <= BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_visible_coordinate_labels(
    mut commands: Commands,
    controls: Res<BillboardControls>,
    state: Res<ImageLoadingState>,
    label_font: Res<BillboardLabelFont>,
    axis_labels: Res<BillboardAxisLabels>,
    billboard_world_size: Res<BillboardWorldSize>,
    ready: Query<(&BillboardCoordinateLabelReady, Option<&Children>)>,
    labels: Query<(), With<BillboardCoordinateLabel>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if !controls.show_coordinates || state.uploads_paused() {
        return;
    }
    let Some(font) = label_font.0.as_ref() else {
        return;
    };

    let candidates = state
        .loaded
        .values()
        .filter(|record| {
            ready.get(record.entity).map_or(true, |(cached, _)| {
                cached.0 != record.point.coordinate_labels
            })
        })
        .take(BILLBOARD_COORDINATE_LABEL_SPAWNS_PER_FRAME)
        .map(|record| {
            (
                record.entity,
                record.point.coordinate_labels.clone(),
                labelled_at_scale(record.point.scale),
            )
        })
        .collect::<Vec<_>>();
    for (entity, coordinate_labels, visible) in candidates {
        if let Ok((_, Some(children))) = ready.get(entity) {
            for &child in children {
                if labels.get(child).is_ok() {
                    commands.entity(child).despawn();
                }
            }
        }
        let lines = coordinate_label_lines(&axis_labels.0, &coordinate_labels);
        commands
            .entity(entity)
            .insert(BillboardCoordinateLabelReady(coordinate_labels));
        spawn_coordinate_label(
            &mut commands,
            &mut meshes,
            &mut materials,
            &mut images,
            font,
            entity,
            &lines,
            billboard_world_size.0,
            visible,
        );
    }
}

/// Only a full-size billboard shows its coordinates: a folder's small
/// previews would each repeat the folder's coordinate, too small to read.
fn labelled_at_scale(scale: f32) -> bool {
    scale >= 1.0
}

#[allow(clippy::too_many_arguments)]
pub fn face_billboards_to_camera(
    settings: Res<BillboardFacingSettings>,
    navigation: Res<NavigationSettings>,
    pause_menu: Res<PauseMenuState>,
    catalog: Option<Res<StartMenuState>>,
    mut stats: ResMut<BillboardStats>,
    camera_query: Query<&Transform, (With<FlyCamera>, Without<MediaBillboard>)>,
    mut billboard_query: Query<(&mut Transform, Ref<MediaBillboard>)>,
    mut last_snapshot: Local<Option<BillboardFacingSnapshot>>,
) {
    if billboard_work_paused(&pause_menu, catalog.as_deref()) {
        let skipped = billboard_query.iter().len();
        if stats.orientation_updated != 0
            || stats.orientation_checked != 0
            || stats.orientation_skipped != skipped
        {
            stats.orientation_updated = 0;
            stats.orientation_checked = 0;
            stats.orientation_skipped = skipped;
        }
        return;
    }
    let Ok(camera_transform) = camera_query.single() else {
        return;
    };

    let snapshot = BillboardFacingSnapshot {
        position: camera_transform.translation,
        rotation: camera_transform.rotation,
        axis: settings.axis,
    };
    // A still camera leaves every billboard facing it already, except those
    // spawned since: they start unturned, wherever they are.
    let camera_moved =
        last_snapshot.is_none_or(|previous| billboard_facing_snapshot_changed(previous, snapshot));
    if camera_moved {
        *last_snapshot = Some(snapshot);
    }

    let camera_position = camera_transform.translation;
    let camera_forward = camera_transform.rotation.mul_vec3(Vec3::NEG_Z);
    let camera_up = camera_transform.rotation.mul_vec3(Vec3::Y);
    let viewport_normal = camera_transform.rotation.mul_vec3(Vec3::Z);
    let max_distance = billboard_orientation_max_distance(&navigation);
    let max_distance_squared = max_distance * max_distance;
    let mut updated = 0;
    let mut checked = 0;
    let mut skipped = 0;
    for (mut transform, billboard) in &mut billboard_query {
        checked += 1;
        let wanted = billboard.is_added()
            || (camera_moved
                && billboard_should_update(
                    camera_position,
                    camera_forward,
                    transform.translation,
                    max_distance_squared,
                ));
        if !wanted {
            skipped += 1;
            continue;
        }
        let to_camera = camera_transform.translation - transform.translation;
        if to_camera.length_squared() <= f32::EPSILON {
            skipped += 1;
            continue;
        }
        transform.rotation = billboard_rotation(
            to_camera.normalize(),
            viewport_normal,
            camera_up,
            settings.axis,
        );
        updated += 1;
    }
    if stats.orientation_updated != updated
        || stats.orientation_checked != checked
        || stats.orientation_skipped != skipped
    {
        stats.orientation_updated = updated;
        stats.orientation_checked = checked;
        stats.orientation_skipped = skipped;
    }
}

fn billboard_should_update(
    camera_position: Vec3,
    camera_forward: Vec3,
    billboard_position: Vec3,
    max_distance_squared: f32,
) -> bool {
    let to_billboard = billboard_position - camera_position;
    if to_billboard.length_squared() > max_distance_squared {
        return false;
    }
    normalized_or(to_billboard, camera_forward).dot(camera_forward) >= BILLBOARD_NEAR_VISIBLE_DOT
}

fn billboard_orientation_max_distance(navigation: &NavigationSettings) -> f32 {
    navigation.reference_distance * BILLBOARD_ORIENTATION_MAX_DISTANCE_FACTOR
}

fn billboard_facing_snapshot_changed(
    previous: BillboardFacingSnapshot,
    current: BillboardFacingSnapshot,
) -> bool {
    if previous.axis != current.axis {
        return true;
    }
    if previous.position.distance_squared(current.position)
        > BILLBOARD_CAMERA_MOVE_THRESHOLD_SQUARED
    {
        return true;
    }
    previous.rotation.dot(current.rotation).abs() < BILLBOARD_CAMERA_ROTATION_DOT_THRESHOLD
}

/// Builds one "Axis label: value" line per axis that has both a dimension
/// assigned and a recorded value for this point (e.g. "Acquisition Date:
/// 2024-03-15"), with the axis it is for; axes with no dimension selected
/// are omitted entirely.
fn coordinate_label_lines(
    axis_labels: &[Option<String>; 3],
    coordinate_labels: &[Option<Arc<str>>; 3],
) -> Vec<(usize, String)> {
    axis_labels
        .iter()
        .zip(coordinate_labels.iter())
        .enumerate()
        .filter_map(|(axis, (axis_label, value))| {
            Some((
                axis,
                format!("{}: {}", axis_label.as_deref()?, value.as_deref()?),
            ))
        })
        .collect()
}

/// Bakes each of `lines` into a text texture and spawns it as a child of the
/// billboard entity, hanging just below it. As a child, the label inherits
/// the billboard's camera-facing rotation for free instead of needing its
/// own per-frame orientation system. Spawns nothing if `lines` is empty (no
/// dimension is assigned to any axis).
#[allow(clippy::too_many_arguments)]
fn spawn_coordinate_label(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
    font: &LabelFont,
    billboard_entity: Entity,
    lines: &[(usize, String)],
    billboard_world_size: f32,
    visible: bool,
) {
    if lines.is_empty() {
        return;
    }
    let text_lines: Vec<LabelTextLine> = lines
        .iter()
        // Each line in its axis's color, so the axes tell apart at a glance.
        .map(|(axis, line)| LabelTextLine {
            text: line,
            font_size: COORDINATE_LABEL_FONT_SIZE,
            color: AXIS_TEXT_COLORS[*axis],
        })
        .collect();
    // Labels hang over whatever sits below the billboard, often another
    // picture, so they get a dark halo rather than just a drop shadow.
    let rendered = render_label_text_with_shadow(
        font,
        &text_lines,
        billboard_world_size * COORDINATE_LABEL_LINE_HEIGHT_FACTOR * lines.len() as f32,
        billboard_world_size * COORDINATE_LABEL_MAX_WIDTH_FACTOR,
        LabelShadow::Halo,
    );
    let texture = images.add(rendered.image);
    let mesh = meshes.add(Rectangle::new(rendered.world_size.x, rendered.world_size.y));
    let material = materials.add(StandardMaterial {
        base_color_texture: Some(texture),
        // Texture is premultiplied (see `render_label_text`/`blend_label_pixel`).
        alpha_mode: AlphaMode::Premultiplied,
        cull_mode: None,
        unlit: true,
        ..default()
    });
    let offset = Vec3::new(
        0.0,
        -(billboard_world_size * 0.5)
            - billboard_world_size * COORDINATE_LABEL_GAP_FACTOR
            - rendered.world_size.y * 0.5,
        billboard_world_size * COORDINATE_LABEL_FORWARD_OFFSET_FACTOR,
    );
    commands.entity(billboard_entity).with_children(|parent| {
        parent.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(material),
            Transform::from_translation(offset),
            if visible {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            BillboardCoordinateLabel,
            Name::new("billboard coordinates"),
        ));
    });
}

/// Shows or hides every billboard's coordinate label when the "Show
/// coordinates" checkbox changes or the points change size (a folder opening
/// or closing); labels are already baked at spawn time, so this only ever
/// flips visibility, never re-renders text.
pub fn update_billboard_coordinate_label_visibility(
    controls: Res<BillboardControls>,
    state: Res<ImageLoadingState>,
    billboards: Query<&MediaBillboard>,
    mut labels: Query<(&ChildOf, &mut Visibility), With<BillboardCoordinateLabel>>,
    mut applied_points_revision: Local<Option<u64>>,
) {
    if !controls.is_changed() && *applied_points_revision == Some(state.points_revision) {
        return;
    }
    *applied_points_revision = Some(state.points_revision);
    for (parent, mut label_visibility) in &mut labels {
        let full_size = billboards
            .get(parent.parent())
            .ok()
            .and_then(|billboard| state.loaded_point(billboard.image_id))
            .is_none_or(|point| labelled_at_scale(point.scale));
        let visibility = if controls.show_coordinates && full_size {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        label_visibility.set_if_neq(visibility);
    }
}

#[allow(clippy::too_many_arguments)]
fn evict_over_cache_limit(
    commands: &mut Commands,
    state: &mut ImageLoadingState,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    cloud: &mut PointCloud,
    mut base_atlas: Option<&mut BaseBillboardAtlas>,
    atlas_pipeline_ready: bool,
    valuation: Valuation,
) {
    if !state.cache_over_limit() {
        return;
    }
    let eviction_order = state.eviction_order(valuation);
    // Skip residents whose eviction would not reduce committed bytes (i.e. a
    // reserved victim whose entire size is already credited to cover its
    // reserving load's incoming size). Oversized reserved victims do reduce
    // committed bytes and remain eligible so a budget cut evicts far residents
    // before better near ones.
    let (other_residents, refreshing_residents): (Vec<usize>, Vec<usize>) = eviction_order
        .into_iter()
        .partition(|id| !state.pending_ready.contains_key(id));
    for image_id in other_residents.into_iter().chain(refreshing_residents) {
        if !state.cache_over_limit() {
            break;
        }
        if state.committed_reduction_if_evicted(image_id) == 0 {
            continue;
        }
        evict_loaded_billboard(
            commands,
            state,
            image_id,
            images,
            materials,
            cloud,
            base_atlas.as_deref_mut(),
            None,
            atlas_pipeline_ready,
            EvictionCause::OverBudget,
        );
    }
}

/// Why a resident gave up its texture, so churn can be attributed.
#[derive(Clone, Copy)]
enum EvictionCause {
    /// An arriving decode needed its room.
    Arrival,
    /// The cache, counting decodes still in flight, was over its budget.
    OverBudget,
}

fn cancel_pending_ready_hero(
    state: &mut ImageLoadingState,
    image_id: usize,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    tiers: Option<&mut BillboardTierStore>,
    return_pending: bool,
) {
    let Some(pending) = state.pending_ready.remove(&image_id) else {
        return;
    };
    remove_uploaded_billboard_surface(&pending.uploaded_surface, images, materials);
    state.coverage_revision += 1;
    if let Some(record) = state.loaded.get(&image_id) {
        let revised =
            record.visual != record.point.visual() && !state.failed.contains_key(&image_id);
        if let Some(tiers) = tiers {
            tiers.set_revised_hero(image_id, revised);
            tiers.set_hero_staged(image_id, false);
        }
    } else {
        if let Some(tiers) = tiers {
            tiers.set_hero_staged(image_id, false);
        }
        if return_pending {
            state.return_to_pending(pending.point);
        }
    }
}

fn cancel_all_pending_ready(
    state: &mut ImageLoadingState,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    mut tiers: Option<&mut BillboardTierStore>,
) {
    let ids: Vec<usize> = state.pending_ready.keys().copied().collect();
    for id in ids {
        cancel_pending_ready_hero(state, id, images, materials, tiers.as_deref_mut(), true);
    }
}

fn cancel_unreachable_pending_ready(
    state: &mut ImageLoadingState,
    view: SchedulingView,
    bounds: &ViewBounds,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    mut tiers: Option<&mut BillboardTierStore>,
) {
    let unreachable: Vec<usize> = state
        .pending_ready
        .iter()
        .filter(|(_, pending)| {
            bounds.is_beyond(view.position, pending.point.position, pending.point.scale)
        })
        .map(|(&id, _)| id)
        .collect();
    for id in unreachable {
        cancel_pending_ready_hero(state, id, images, materials, tiers.as_deref_mut(), true);
    }
}

fn cancel_over_budget_pending_ready(
    state: &mut ImageLoadingState,
    camera_pos: Vec3,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    mut tiers: Option<&mut BillboardTierStore>,
) {
    if state.pending_ready.is_empty() {
        return;
    }
    let allow_cancel_replacements =
        state.uploads_paused() || state.texture_budget_bytes == 0 || state.budget_draining;
    let mut order: Vec<(bool, f32, usize)> = state
        .pending_ready
        .iter()
        .filter_map(|(&id, pending)| {
            let is_loaded = state.loaded.contains_key(&id);
            // Exempt in-place staged replacements unless an explicit budget
            // drain/yield/zero-budget forces cancellation, preventing a
            // full-budget Hero-to-Hero refresh from looping cancel -> retry.
            if is_loaded && !allow_cancel_replacements {
                return None;
            }
            let dist_sq = pending.point.position.distance_squared(camera_pos);
            Some((is_loaded, dist_sq, id))
        })
        .collect();
    // Cancel uncommitted new Heroes before Hero-to-Hero replacements, farthest first.
    order.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });
    for (_, _, id) in order {
        if !state.cache_over_limit() {
            break;
        }
        cancel_pending_ready_hero(state, id, images, materials, tiers.as_deref_mut(), true);
    }
}

#[allow(clippy::too_many_arguments)]
fn evict_loaded_billboard(
    commands: &mut Commands,
    state: &mut ImageLoadingState,
    image_id: usize,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    cloud: &mut PointCloud,
    base_atlas: Option<&mut BaseBillboardAtlas>,
    tiers: Option<&mut BillboardTierStore>,
    atlas_pipeline_ready: bool,
    cause: EvictionCause,
) {
    // Any refresh still decoding or staged for GPU readiness is now for a
    // texture nothing will display.
    let mut removed_staged = false;
    if let Some(load) = state.in_flight.remove(&image_id) {
        load.cancel.cancel();
        removed_staged = true;
    }
    if let Some(pending) = state.pending_ready.remove(&image_id) {
        remove_uploaded_billboard_surface(&pending.uploaded_surface, images, materials);
        state.coverage_revision += 1;
        removed_staged = true;
    }
    let Some(record) = state.loaded.remove(&image_id) else {
        if removed_staged {
            if let Some(tiers) = tiers {
                tiers.clear_hero_work(image_id);
            }
        }
        return;
    };
    if let Some(tiers) = tiers {
        tiers.clear_hero_work(image_id);
        let restored_bytes = state.point_texture_bytes(&record.point);
        tiers.set_resident_hero(image_id, false, Some(restored_bytes));
    }
    state.coverage_revision += 1;
    state.preserved_surface_sizes.remove(&image_id);
    commands.entity(record.entity).despawn();
    record.surface_assets.remove(images, materials);
    let demoted_to_atlas = if let Some(atlas) = base_atlas {
        atlas.set_hidden_by_hero(image_id, false);
        atlas_pipeline_ready && atlas.is_active() && atlas.has_any_tile(image_id)
    } else {
        false
    };
    if !demoted_to_atlas {
        cloud.set_point_visible(record.point.image_id, true);
    }
    match cause {
        EvictionCause::Arrival => state.cache_churn.evicted_for_arrivals += 1,
        EvictionCause::OverBudget => state.cache_churn.evicted_over_budget += 1,
    }
    state.evicted_ids.insert(image_id);
    state.return_to_pending(record.point);
}

struct MidPiggybackRequest {
    use_bc7: bool,
    completed: CompletedWork<MidTileWorkResult>,
    workers_active: Arc<AtomicUsize>,
    generation: u64,
    visual_hash: u64,
}

enum MidPiggybackSource {
    HeroMip(CapturedHeroMip),
    Still(image::DynamicImage),
    VideoFrame {
        frame: DecodedImage,
        source_size: Option<UVec2>,
    },
}

struct HeroWorkerGuard {
    workers: Arc<AtomicUsize>,
    fallback: Option<(
        CompletedWork<ImageLoadResult>,
        BillboardPoint,
        u32,
        CancelToken,
    )>,
}

impl HeroWorkerGuard {
    fn new(
        workers: Arc<AtomicUsize>,
        completed: CompletedWork<ImageLoadResult>,
        point: BillboardPoint,
        texture_limit: u32,
        cancel: CancelToken,
    ) -> Self {
        workers.fetch_add(1, AtomicOrdering::AcqRel);
        Self {
            workers,
            fallback: Some((completed, point, texture_limit, cancel)),
        }
    }

    fn disarm(&mut self) {
        self.fallback = None;
    }
}

impl Drop for HeroWorkerGuard {
    fn drop(&mut self) {
        if let Some((completed, point, texture_limit, cancel)) = self.fallback.take() {
            let error = if std::thread::panicking() {
                LoadError::File(FileProblem::decoder_crash(FileRole::of(&point)))
            } else {
                LoadError::Stopped("decode worker dropped")
            };
            completed.push(ImageLoadResult {
                point,
                texture_limit,
                encode_tally: SurfaceEncodeTally::default(),
                encode_tally_counted: false,
                result: Err(error),
                cancel,
                uploaded_surface: None,
                used_fallback: false,
                base_tile: None,
            });
        }
        self.workers.fetch_sub(1, AtomicOrdering::Release);
    }
}

struct PiggybackTailGuard(Arc<AtomicUsize>);

impl Drop for PiggybackTailGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, AtomicOrdering::Release);
    }
}

struct MidWorkerGuard(Arc<AtomicUsize>);

impl Drop for MidWorkerGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, AtomicOrdering::Release);
    }
}

/// `video_still_seconds` is `Some` for a video: the time its still frame is
/// decoded at (see [`VideoStillTimes`]). `reserved_victims` are the
/// residents it will displace, empty when it fits the room left.
///
/// When `base_tile_bc1` is `Some(use_bc1)`, still and video decodes piggyback a
/// 128x128 Tier-0 base tile from the same decoded pixels (and persist it into
/// `tile_cache` when `use_bc1` is true) so future Hero eviction demotes cleanly
/// without ever decoding the file twice.
fn start_image_load_with_base(
    state: &mut ImageLoadingState,
    point: BillboardPoint,
    texture_limit: u32,
    video_still_seconds: Option<f32>,
    reserved_victims: Vec<usize>,
    base_tile_bc1: Option<bool>,
    tile_cache: Option<TileDiskCache>,
) {
    start_image_load_with_base_and_mid(
        state,
        point,
        texture_limit,
        video_still_seconds,
        reserved_victims,
        base_tile_bc1,
        tile_cache,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn start_image_load_with_base_and_mid(
    state: &mut ImageLoadingState,
    point: BillboardPoint,
    texture_limit: u32,
    video_still_seconds: Option<f32>,
    reserved_victims: Vec<usize>,
    base_tile_bc1: Option<bool>,
    tile_cache: Option<TileDiskCache>,
    mid_piggyback: Option<MidPiggybackRequest>,
) {
    let cancel = CancelToken::new();
    state.in_flight.insert(
        point.image_id,
        InFlightLoad {
            point: point.clone(),
            texture_limit,
            cancel: cancel.clone(),
            reserved_victims,
        },
    );

    let texture_format = state.texture_format;
    let completed = state.completed.clone();
    let workers = state.decode_workers.clone();
    let piggyback_tail = state.piggyback_tail_active.clone();
    // Construct the RAII worker guard BEFORE spawning so even a task dropped
    // before running (or panicking mid-decode) pushes a failed completion and
    // decrements `decode_workers`, never stranding `in_flight` or `yield_complete()`.
    let mut hero_guard = HeroWorkerGuard::new(
        workers,
        completed.clone(),
        point.clone(),
        texture_limit,
        cancel.clone(),
    );
    spawn_background(move || {
        let piggyback_bc1 = (point.status != PointStatus::Generating)
            .then_some(base_tile_bc1)
            .flatten();
        let want_mid = mid_piggyback.is_some()
            && point.status != PointStatus::Generating
            && point.tile.is_none();
        let image_id = point.image_id;
        let (result, used_fallback, base_tile, mid_source) = decode_and_encode_billboard(
            &point,
            texture_limit,
            video_still_seconds,
            texture_format,
            piggyback_bc1,
            tile_cache.as_ref(),
            want_mid,
            &cancel,
        );
        let encode_tally = result
            .as_ref()
            .map(|decoded| decoded.encode_tally)
            .unwrap_or_default();
        // Acquire RAII tail guards BEFORE delivering Hero to the main thread so
        // scheduler admission (`total_in_flight`) and `yield_complete()` never
        // observe a gap where this active worker thread is uncounted.
        let pending_mid_tail = match (mid_piggyback, mid_source) {
            (Some(req), Some(source)) if !used_fallback && !cancel.is_cancelled() => {
                piggyback_tail.fetch_add(1, AtomicOrdering::AcqRel);
                let tail_guard = PiggybackTailGuard(piggyback_tail);
                req.workers_active.fetch_add(1, AtomicOrdering::AcqRel);
                let mid_guard = MidWorkerGuard(Arc::clone(&req.workers_active));
                Some((req, source, tail_guard, mid_guard))
            }
            _ => None,
        };
        // Deliver Hero immediately BEFORE encoding the optional post-Hero Mid
        // piggyback so Hero latency sees zero added overhead.
        hero_guard.disarm();
        completed.push(ImageLoadResult {
            point,
            texture_limit,
            encode_tally,
            encode_tally_counted: false,
            result,
            cancel: cancel.clone(),
            uploaded_surface: None,
            used_fallback,
            base_tile,
        });
        drop(hero_guard);
        if let Some((req, source, _tail_guard, _mid_guard)) = pending_mid_tail {
            if !cancel.is_cancelled() {
                let tile = match source {
                    MidPiggybackSource::HeroMip(mip) => {
                        Some(encode_mid_tile_from_captured_mip(&mip, req.use_bc7))
                    }
                    MidPiggybackSource::Still(img) => {
                        encode_mid_tile_from_dynamic(&img, req.use_bc7)
                    }
                    MidPiggybackSource::VideoFrame { frame, source_size } => {
                        encode_mid_tile_from_decoded(&frame, source_size, req.use_bc7)
                    }
                };
                if !cancel.is_cancelled() && tile.is_some() {
                    req.completed.push(MidTileWorkResult {
                        generation: req.generation,
                        image_id,
                        visual_hash: req.visual_hash,
                        from_hero_piggyback: true,
                        tile,
                        piggyback_base: None,
                        cancel,
                    });
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn decode_and_encode_billboard(
    point: &BillboardPoint,
    texture_limit: u32,
    video_still_seconds: Option<f32>,
    texture_format: BillboardTextureFormat,
    piggyback_base_bc1: Option<bool>,
    tile_cache: Option<&TileDiskCache>,
    want_mid_source: bool,
    cancel: &CancelToken,
) -> (
    Result<DecodedBillboardImage, LoadError>,
    bool,
    Option<EncodedBaseTile>,
    Option<MidPiggybackSource>,
) {
    if cancel.is_cancelled() {
        return (
            Err(LoadError::Stopped("Decode cancelled")),
            false,
            None,
            None,
        );
    }
    if let Some(face) = &point.tile {
        let decoded = crate::kind_tile::render_tile(face);
        if cancel.is_cancelled() {
            return (
                Err(LoadError::Stopped("Decode cancelled")),
                false,
                None,
                None,
            );
        }
        let base_tile = piggyback_base_bc1
            .and_then(|bc1| encode_base_tile_from_decoded(&decoded, point.source_size, bc1));
        return (
            Ok(encode_billboard_surface(&decoded, texture_format)),
            false,
            base_tile,
            None,
        );
    }
    let broken = |error: &anyhow::Error, path: &Path| {
        if cancel.is_cancelled() {
            LoadError::Stopped("Decode cancelled")
        } else {
            LoadError::File(FileProblem::new(error, path, FileRole::of(point)))
        }
    };
    if let Some(still_seconds) = video_still_seconds {
        let frame = match decode_video_still(Path::new(&*point.path), still_seconds, texture_limit)
        {
            Ok(frame) => frame,
            Err(error) => {
                return (
                    Err(broken(&error, Path::new(&*point.path))),
                    false,
                    None,
                    None,
                )
            }
        };
        if cancel.is_cancelled() {
            return (
                Err(LoadError::Stopped("Decode cancelled")),
                false,
                None,
                None,
            );
        }
        let base_tile = piggyback_base_bc1
            .and_then(|bc1| encode_base_tile_from_decoded(&frame, point.source_size, bc1));
        if let (Some(tile), Some(cache), Some(face_path)) = (
            base_tile.as_ref(),
            tile_cache,
            point.display_face_path.as_deref(),
        ) {
            if tile.bc1 {
                let key = tile_cache_key_with_rev(face_path, point.media_rev, Some(still_seconds));
                let stamp = TileStamp::from_path(Path::new(face_path), point.media_rev);
                cache.put(key, stamp, tile);
            }
        }
        let mut encoded = encode_billboard_surface(&frame, texture_format);
        encoded.video_source_size = frame.video_picture_size(point.source_size);
        let mid_source = want_mid_source.then_some(MidPiggybackSource::VideoFrame {
            frame,
            source_size: point.source_size,
        });
        return (Ok(encoded), false, base_tile, mid_source);
    }

    let Some(face_path) = point.display_face_path.as_deref() else {
        return (
            Err(LoadError::Stopped("missing display face")),
            false,
            None,
            None,
        );
    };
    let path = Path::new(face_path);
    match open_image_dynamic(path) {
        Ok(source) => {
            if cancel.is_cancelled() {
                return (
                    Err(LoadError::Stopped("Decode cancelled")),
                    false,
                    None,
                    None,
                );
            }
            let video_source_size = (point.is_video && point.status == PointStatus::Ready)
                .then(|| UVec2::new(source.width(), source.height()));
            let (mut encoded, base_tile, mid_source) =
                match encode_still_billboard_surface_with_piggybacks(
                    source,
                    texture_limit,
                    texture_format,
                    piggyback_base_bc1,
                    want_mid_source,
                ) {
                    Ok((encoded, base_tile, Some(mip), _)) => {
                        (encoded, base_tile, Some(MidPiggybackSource::HeroMip(mip)))
                    }
                    Ok((encoded, base_tile, None, Some(fallback_src))) => (
                        encoded,
                        base_tile,
                        Some(MidPiggybackSource::Still(fallback_src)),
                    ),
                    Ok((encoded, base_tile, None, None)) => (encoded, base_tile, None),
                    Err(error) => return (Err(broken(&error, path)), false, None, None),
                };
            encoded.video_source_size = video_source_size;
            if cancel.is_cancelled() {
                return (
                    Err(LoadError::Stopped("Decode cancelled")),
                    false,
                    None,
                    None,
                );
            }
            if let (Some(tile), Some(cache)) = (base_tile.as_ref(), tile_cache) {
                if tile.bc1 {
                    let key = tile_cache_key_with_rev(face_path, point.media_rev, None);
                    let stamp = TileStamp::from_path(path, point.media_rev);
                    cache.put(key, stamp, tile);
                }
            }
            (Ok(encoded), false, base_tile, mid_source)
        }
        Err(_) if cancel.is_cancelled() => (
            Err(LoadError::Stopped("Decode cancelled")),
            false,
            None,
            None,
        ),
        Err(error) if point.status == PointStatus::Generating => {
            eprintln!(
                "Live preview for image {} unavailable ({error:#}); falling back to status card",
                point.image_id
            );
            let card = crate::kind_tile::render_status_card_fallback(point);
            (
                Ok(encode_billboard_surface(&card, texture_format)),
                true,
                None,
                None,
            )
        }
        Err(error) => (Err(broken(&error, path)), false, None, None),
    }
}

/// Runs one poster decode on a worker thread, polling `cancel` at each point
/// where the remaining work is expensive. A cancelled decode returns an error
/// the receiving system discards rather than recording as a failure.
#[cfg(test)]
fn decode_billboard_image(
    point: &BillboardPoint,
    texture_limit: u32,
    video_still_seconds: Option<f32>,
    cancel: &CancelToken,
) -> anyhow::Result<DecodedBillboardOutcome> {
    if cancel.is_cancelled() {
        anyhow::bail!("cancelled");
    }
    if let Some(face) = &point.tile {
        return Ok(DecodedBillboardOutcome {
            image: crate::kind_tile::render_tile(face),
            used_fallback: false,
        });
    }
    if let Some(still_seconds) = video_still_seconds {
        let frame = decode_video_still(Path::new(&*point.path), still_seconds, texture_limit)?;
        if cancel.is_cancelled() {
            anyhow::bail!("cancelled");
        }
        return Ok(DecodedBillboardOutcome {
            image: frame,
            used_fallback: false,
        });
    }

    let path = point
        .display_face_path
        .as_deref()
        .context("missing display face")?;
    let decoded = crate::media_decode::open_image_file(Path::new(path)).and_then(|source| {
        if cancel.is_cancelled() {
            anyhow::bail!("cancelled");
        }
        crate::media_decode::fit_image_to_square(source, texture_limit)
    });
    match decoded {
        Ok(image) => Ok(DecodedBillboardOutcome {
            image,
            used_fallback: false,
        }),
        Err(_) if cancel.is_cancelled() => anyhow::bail!("cancelled"),
        Err(error) if point.status == PointStatus::Generating => {
            eprintln!(
                "Live preview for image {} unavailable ({error:#}); falling back to status card",
                point.image_id
            );
            Ok(DecodedBillboardOutcome {
                image: crate::kind_tile::render_status_card_fallback(point),
                used_fallback: true,
            })
        }
        Err(error) => Err(error),
    }
}

fn remove_uploaded_billboard_surface(
    surface: &Option<UploadedBillboardSurface>,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
) {
    let Some(surface) = surface else {
        return;
    };
    materials.remove(surface.material_handle.id());
    if let Some(removed) = images.remove(surface.texture_handle.id()) {
        if removed
            .data
            .as_ref()
            .is_some_and(|d| d.len() >= 1024 * 1024)
        {
            drop_in_background_if_ready(removed);
        }
    }
}

fn attach_billboard_surface(
    commands: &mut Commands,
    billboard_entity: Entity,
    billboard_mesh: &Handle<Mesh>,
    texture_side: u32,
    billboard_world_size: f32,
    surface: Option<UploadedBillboardSurface>,
) -> BillboardSurfaceAssets {
    let Some(surface) = surface else {
        return BillboardSurfaceAssets::default();
    };
    let transform = billboard_surface_transform(surface.layout, texture_side, billboard_world_size);
    let mut entity = None;
    commands.entity(billboard_entity).with_children(|parent| {
        entity = Some(
            parent
                .spawn((
                    BillboardSurfaceEntity,
                    Mesh3d(billboard_mesh.clone()),
                    MeshMaterial3d(surface.material_handle.clone()),
                    transform,
                    Name::new("billboard image surface"),
                ))
                .id(),
        );
    });
    BillboardSurfaceAssets {
        entity,
        texture_handle: Some(surface.texture_handle),
        material_handle: Some(surface.material_handle),
    }
}

/// Billboard surfaces are alpha-masked, not alpha-blended.
///
/// `AlphaMode::Blend` puts a mesh in the sorted `Transparent3d` phase, which
/// disables depth writes and orders draws by the view-space Z of the mesh
/// *origin* alone. Neither property survives this scene:
///
/// * Without depth writes, a nearer billboard cannot occlude a farther one,
///   so the phase order is the only thing deciding what is on top.
/// * Camera-facing quads intersect and interleave whenever their planes are
///   not parallel to each other, and a single per-mesh distance cannot order
///   meshes that overlap in depth. Two billboards a hair apart also swap
///   order the instant the camera moves across the midpoint between them.
///
/// The result is quads that flicker in front of each other and swap layering
/// as the camera moves — z-fighting in the phase sort rather than in the
/// depth buffer, which is why nudging positions never fixed it.
///
/// `Mask` discards below the cutoff and treats the rest as opaque, which
/// routes surfaces into the depth-writing `AlphaMask3d` phase. Depth then
/// resolves overlap per fragment, at any camera angle, independent of draw
/// order.
///
/// The surface is cropped to the image rectangle, so the letterbox padding
/// is not in the texture at all and the mask has nothing of its own to
/// discard. What it still does is honour a source image's own transparency:
/// the 6.8% of this catalog's PNGs that carry alpha. The cutoff is low so a
/// feathered edge stays visible rather than being cut away.
const BILLBOARD_SURFACE_ALPHA_MODE: AlphaMode = AlphaMode::Mask(0.05);

/// Places the surface's quad on the billboard's square, in texel
/// coordinates.
///
/// The surface covers only the image rectangle, not the whole square, so the
/// letterbox margin is simply not drawn. Coordinates stay relative to the
/// square so the placement is independent of how the image sits within it,
/// and every billboard keeps the same world footprint whatever its aspect.
fn billboard_surface_transform(
    surface: BillboardSurfaceLayout,
    texture_side: u32,
    billboard_world_size: f32,
) -> Transform {
    let side = texture_side.max(1) as f32;
    let width_fraction = surface.width as f32 / side;
    let height_fraction = surface.height as f32 / side;
    let center_x = (surface.x as f32 + surface.width as f32 * 0.5) / side - 0.5;
    let center_y = 0.5 - (surface.y as f32 + surface.height as f32 * 0.5) / side;
    Transform {
        translation: Vec3::new(
            center_x * billboard_world_size,
            center_y * billboard_world_size,
            0.0,
        ),
        scale: Vec3::new(width_fraction, height_fraction, 1.0),
        ..default()
    }
}

impl SpatialPendingIndex {
    fn new(mut points: Vec<BillboardPoint>) -> Self {
        points.retain(BillboardPoint::is_decodable);
        let cell_size = pending_cell_size(&points);
        let mut index = Self {
            cell_size,
            cells: HashMap::new(),
            coarse_cells: HashMap::new(),
            slots: HashMap::new(),
            len: 0,
            walk_heap: BinaryHeap::new(),
        };
        for point in points {
            index.insert(point);
        }
        index
    }

    fn get(&self, image_id: usize) -> Option<&BillboardPoint> {
        let slot = self.slots.get(&image_id)?;
        self.cells.get(&slot.cell)?.points.get(slot.index)
    }

    fn insert(&mut self, point: BillboardPoint) {
        if !point.is_decodable() || self.slots.contains_key(&point.image_id) {
            return;
        }
        let cell = self.cell_for(point.position);
        let is_scored = point.score.is_some();
        let inserted_fine = !self.cells.contains_key(&cell);
        let entry = self.cells.entry(cell).or_default();
        self.slots.insert(
            point.image_id,
            PendingCandidate {
                cell,
                index: entry.points.len(),
            },
        );
        entry.points.push(point);
        if is_scored {
            entry.scored_count += 1;
        }
        let coarse = self.coarse_cells.entry(cell.coarse()).or_default();
        if inserted_fine {
            coarse.fine_cells.push(cell);
        }
        if is_scored {
            coarse.scored_count += 1;
        }
        self.len += 1;
    }

    fn replace_in_place(&mut self, image_id: usize, next: BillboardPoint) -> bool {
        let Some(&slot) = self.slots.get(&image_id) else {
            return false;
        };
        let Some(entry) = self.cells.get_mut(&slot.cell) else {
            return false;
        };
        let Some(existing) = entry.points.get_mut(slot.index) else {
            return false;
        };
        let was_scored = existing.score.is_some();
        let now_scored = next.score.is_some();
        *existing = next;
        if was_scored != now_scored {
            let coarse = self
                .coarse_cells
                .get_mut(&slot.cell.coarse())
                .expect("coarse cell tracks occupied fine cell");
            if now_scored {
                entry.scored_count += 1;
                coarse.scored_count += 1;
            } else {
                entry.scored_count = entry.scored_count.saturating_sub(1);
                coarse.scored_count = coarse.scored_count.saturating_sub(1);
            }
        }
        true
    }

    /// The most [`Valuation::of_point`] could be for any point inside `cell`:
    /// the utility at the cell's nearest distance and its best alignment
    /// with the view, from whichever camera position is more favourable;
    /// zero when the whole cell is beyond the render boundary.
    #[cfg(test)]
    fn cell_value_bound(&self, cell: SpatialCell, valuation: Valuation) -> f32 {
        let minimum = Vec3::new(cell.x as f32, cell.y as f32, cell.z as f32) * self.cell_size;
        let maximum = minimum + Vec3::splat(self.cell_size);
        box_value_bound(minimum, maximum, true, valuation)
    }

    /// Finds up to `capacity` highest-utility admissible pending candidates
    /// using best-first branch-and-bound over occupied coarse and fine cells.
    ///
    /// Because every occupied coarse cell is seeded directly, this works
    /// identically whether the camera sits inside the cloud, outside its
    /// bounding box, in an empty cavity between clusters, or on a 2D plane.
    ///
    /// When a higher-utility candidate cannot fit in remaining free room and
    /// cannot displace residents (`AdmissionKind::Blocked`), its value raises
    /// a `slack_floor` (`max_blocked / ToStart_ratio`) so low-value distant
    /// images never pour into fragmentation slack only to be immediately
    /// evicted on the next arrival.
    fn select_candidates(
        &mut self,
        capacity: usize,
        valuation: Valuation,
        gate: &AdmissionGate,
        point_bytes: impl Fn(&BillboardPoint) -> usize,
    ) -> Vec<LoadCandidate> {
        if capacity == 0 || self.cells.is_empty() {
            return Vec::new();
        }

        let mut heap = std::mem::take(&mut self.walk_heap);
        heap.clear();

        let coarse_span = self.cell_size * COARSE_CELL_SPAN as f32;
        let initial_floor = if gate.free_bytes == 0 {
            gate.min_displacement_floor
        } else {
            0.0
        };

        for (&coarse_cell, entry) in &self.coarse_cells {
            let minimum = Vec3::new(
                coarse_cell.x as f32,
                coarse_cell.y as f32,
                coarse_cell.z as f32,
            ) * coarse_span;
            let maximum = minimum + Vec3::splat(coarse_span);
            let bound = box_value_bound(minimum, maximum, entry.scored_count > 0, valuation);
            if bound > initial_floor {
                heap.push(SearchNode {
                    bound,
                    kind: SearchNodeKind::Coarse(coarse_cell),
                });
            }
        }

        // Top-`capacity` selected candidates, kept sorted by (value DESC, image_id ASC).
        let mut selected: Vec<(f32, usize, bool, PendingCandidate)> =
            Vec::with_capacity(capacity + 1);
        let mut max_blocked_value = 0.0f32;
        let mut slack_floor = 0.0f32;
        let mut admissible_cells_visited = 0usize;
        let mut total_fine_cells_visited = 0usize;

        let evaluate_candidate = |point: &BillboardPoint,
                                  slot: PendingCandidate,
                                  selected: &mut Vec<(f32, usize, bool, PendingCandidate)>,
                                  max_blocked_value: &mut f32,
                                  slack_floor: &mut f32|
         -> bool {
            let value = valuation.of_point(point);
            if value <= 0.0 {
                return false;
            }
            let bytes = point_bytes(point);
            match gate.classify(bytes, value) {
                AdmissionKind::Blocked => {
                    if gate.has_residents
                        && bytes <= gate.budget_bytes
                        && value > *max_blocked_value
                    {
                        *max_blocked_value = value;
                        *slack_floor = *max_blocked_value / DisplacementBar::ToStart.value_ratio();
                        selected.retain(|&(v, _, via_free, _)| !via_free || v >= *slack_floor);
                    }
                    false
                }
                AdmissionKind::FreeRoom => {
                    if value >= *slack_floor {
                        insert_top_k(selected, capacity, (value, point.image_id, true, slot));
                        true
                    } else {
                        false
                    }
                }
                AdmissionKind::Displacement => {
                    insert_top_k(selected, capacity, (value, point.image_id, false, slot));
                    true
                }
            }
        };

        while let Some(top) = heap.peek() {
            let stop_bound = if selected.len() >= capacity {
                selected[capacity - 1].0
            } else if gate.free_bytes == 0 {
                gate.min_displacement_floor
            } else if max_blocked_value > 0.0 {
                slack_floor.min(gate.min_displacement_floor)
            } else {
                0.0
            };
            if top.bound <= stop_bound {
                break;
            }
            let node = heap.pop().expect("peeked node exists");
            match node.kind {
                SearchNodeKind::Coarse(coarse_cell) => {
                    let Some(coarse) = self.coarse_cells.get(&coarse_cell) else {
                        continue;
                    };
                    for &fine_cell in &coarse.fine_cells {
                        let Some(entry) = self.cells.get(&fine_cell) else {
                            continue;
                        };
                        let minimum =
                            Vec3::new(fine_cell.x as f32, fine_cell.y as f32, fine_cell.z as f32)
                                * self.cell_size;
                        let maximum = minimum + Vec3::splat(self.cell_size);
                        let bound =
                            box_value_bound(minimum, maximum, entry.scored_count > 0, valuation);
                        if bound > stop_bound {
                            heap.push(SearchNode {
                                bound,
                                kind: SearchNodeKind::Fine(fine_cell),
                            });
                        }
                    }
                }
                SearchNodeKind::Fine(fine_cell) => {
                    let Some(entry) = self.cells.get(&fine_cell) else {
                        continue;
                    };
                    total_fine_cells_visited += 1;
                    let mut cell_admitted = false;
                    for (index, point) in entry.points.iter().enumerate() {
                        if evaluate_candidate(
                            point,
                            PendingCandidate {
                                cell: fine_cell,
                                index,
                            },
                            &mut selected,
                            &mut max_blocked_value,
                            &mut slack_floor,
                        ) {
                            cell_admitted = true;
                        }
                    }
                    if cell_admitted {
                        admissible_cells_visited += 1;
                    }
                    if admissible_cells_visited >= BILLBOARD_PENDING_CELLS_PER_FRAME
                        || total_fine_cells_visited >= BILLBOARD_PENDING_SCAN_CELLS_PER_FRAME
                    {
                        break;
                    }
                }
            }
        }

        self.walk_heap = heap;
        selected
            .into_iter()
            .map(|(_, _, _, candidate)| LoadCandidate { candidate })
            .collect()
    }

    /// Removes the selected points from the index and returns them in their
    /// original priority order (highest utility first).
    ///
    /// Removal is `swap_remove`, which moves a cell's last point into the
    /// vacated slot, so within each cell the highest index is taken first and
    /// every remaining index in the batch stays valid.
    fn take_candidates(&mut self, candidates: Vec<LoadCandidate>) -> Vec<BillboardPoint> {
        let mut indexed: Vec<(usize, PendingCandidate)> = candidates
            .into_iter()
            .enumerate()
            .map(|(rank, LoadCandidate { candidate })| (rank, candidate))
            .collect();
        indexed.sort_by(|(_, left), (_, right)| {
            left.cell
                .cmp(&right.cell)
                .then_with(|| right.index.cmp(&left.index))
        });
        let mut taken: Vec<(usize, BillboardPoint)> = Vec::with_capacity(indexed.len());
        for (rank, candidate) in indexed {
            taken.push((rank, self.take_slot(candidate)));
        }
        taken.sort_unstable_by_key(|(rank, _)| *rank);
        taken.into_iter().map(|(_, point)| point).collect()
    }

    #[cfg(test)]
    fn get_mut(&mut self, image_id: usize) -> Option<&mut BillboardPoint> {
        let slot = self.slots.get(&image_id)?;
        self.cells.get_mut(&slot.cell)?.points.get_mut(slot.index)
    }

    /// Most floating pictures move within one cell. Preserve the pending
    /// slot and its score/generation counts until a cell boundary is crossed.
    fn move_point(&mut self, image_id: usize, position: Vec3) -> bool {
        let Some(&slot) = self.slots.get(&image_id) else {
            return false;
        };
        if self.cell_for(position) == slot.cell {
            self.cells.get_mut(&slot.cell).expect("indexed cell").points[slot.index].position =
                position;
        } else {
            let mut point = self.take_slot(slot);
            point.position = position;
            self.insert(point);
        }
        true
    }

    fn remove(&mut self, image_id: usize) -> Option<BillboardPoint> {
        let slot = *self.slots.get(&image_id)?;
        Some(self.take_slot(slot))
    }

    fn take_slot(&mut self, slot: PendingCandidate) -> BillboardPoint {
        let entry = self.cells.get_mut(&slot.cell).expect("indexed cell");
        let point = entry.points.swap_remove(slot.index);
        if let Some(moved) = entry.points.get(slot.index) {
            self.slots.insert(moved.image_id, slot);
        }
        let was_scored = point.score.is_some();
        if was_scored {
            entry.scored_count = entry.scored_count.saturating_sub(1);
        }
        let became_empty = entry.points.is_empty();
        if became_empty {
            self.cells.remove(&slot.cell);
        }
        let coarse_key = slot.cell.coarse();
        if let Some(coarse) = self.coarse_cells.get_mut(&coarse_key) {
            if was_scored {
                coarse.scored_count = coarse.scored_count.saturating_sub(1);
            }
            if became_empty {
                if let Some(pos) = coarse.fine_cells.iter().position(|c| *c == slot.cell) {
                    coarse.fine_cells.swap_remove(pos);
                }
                if coarse.fine_cells.is_empty() {
                    self.coarse_cells.remove(&coarse_key);
                }
            }
        }
        self.slots.remove(&point.image_id);
        self.len -= 1;
        point
    }

    fn cell_for(&self, position: Vec3) -> SpatialCell {
        const MAX_COORD: f32 = (i32::MAX / (COARSE_CELL_SPAN * 2)) as f32;
        let to_coord = |v: f32| (v / self.cell_size).floor().clamp(-MAX_COORD, MAX_COORD) as i32;
        SpatialCell {
            x: to_coord(position.x),
            y: to_coord(position.y),
            z: to_coord(position.z),
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    /// Where every point still awaiting a texture sits, for coverage stats.
    #[cfg(test)]
    fn positions(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.cells
            .values()
            .flat_map(|cell| cell.points.iter().map(|point| point.position))
    }

    fn id_positions(&self) -> impl Iterator<Item = (usize, Vec3)> + '_ {
        self.cells.values().flat_map(|cell| {
            cell.points
                .iter()
                .map(|point| (point.image_id, point.position))
        })
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

fn box_value_bound(minimum: Vec3, maximum: Vec3, has_scored: bool, valuation: Valuation) -> f32 {
    let Valuation {
        view,
        bounds,
        reference_distance,
        ..
    } = valuation;
    // Clamping gives the box's nearest point on every axis at once, so
    // if even a full-size billboard there is beyond the boundary, every
    // point in the box is.
    if bounds.is_beyond(view.position, view.position.clamp(minimum, maximum), 1.0) {
        return 0.0;
    }
    let centre = (minimum + maximum) * 0.5;
    let radius = (maximum - minimum).length() * 0.5;
    let best_alignment_from = |origin: Vec3| {
        let to_centre = centre - origin;
        let centre_distance = to_centre.length();
        if centre_distance <= radius {
            return 1.0;
        }
        // The box lies inside a cone of half-angle asin(radius /
        // distance) around its centre, so its best alignment is the
        // centre's angle to the view axis less that half-angle.
        let sin_spread = radius / centre_distance;
        let cos_spread = (1.0 - sin_spread * sin_spread).sqrt();
        let cos_centre = to_centre.dot(view.forward) / centre_distance;
        let sin_centre = (1.0 - cos_centre * cos_centre).max(0.0).sqrt();
        if cos_centre >= cos_spread {
            1.0
        } else {
            cos_centre * cos_spread + sin_centre * sin_spread
        }
    };
    let seg_min = view.position.min(view.lookahead_position);
    let seg_max = view.position.max(view.lookahead_position);
    let gap = (minimum - seg_max).max(seg_min - maximum).max(Vec3::ZERO);
    let nearest = gap.length();
    let best_alignment =
        best_alignment_from(view.position).max(best_alignment_from(view.lookahead_position));
    let score_multiplier = if has_scored {
        valuation.max_score_multiplier()
    } else {
        1.0
    };
    load_utility_at(nearest, best_alignment, reference_distance) * score_multiplier
}

fn insert_top_k(
    selected: &mut Vec<(f32, usize, bool, PendingCandidate)>,
    capacity: usize,
    item: (f32, usize, bool, PendingCandidate),
) {
    let cmp = |a: &(f32, usize, bool, PendingCandidate),
               b: &(f32, usize, bool, PendingCandidate)| {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    };
    if selected.len() >= capacity && cmp(&item, &selected[capacity - 1]) != Ordering::Less {
        return;
    }
    let pos = selected
        .iter()
        .position(|existing| cmp(&item, existing) == Ordering::Less)
        .unwrap_or(selected.len());
    selected.insert(pos, item);
    if selected.len() > capacity {
        selected.truncate(capacity);
    }
}

fn axis_robust_span(values: &mut [f32]) -> f32 {
    if values.len() < 2 {
        return 0.0;
    }
    let lo_idx = values.len() / 20;
    let hi_idx = values.len().saturating_sub(1).saturating_sub(lo_idx);
    let (_, lo, _) = values.select_nth_unstable_by(lo_idx, f32::total_cmp);
    let lo = *lo;
    let (_, hi, _) = values.select_nth_unstable_by(hi_idx, f32::total_cmp);
    let hi = *hi;
    (hi - lo).max(0.0)
}

fn pending_cell_size(points: &[BillboardPoint]) -> f32 {
    if points.len() <= 1 {
        return 1.0;
    }

    // Use the 5th-to-95th percentile span per axis so a few distant outliers do
    // not blow up `cell_size` and collapse dense clusters into a single cell.
    let mut xs: Vec<f32> = points.iter().map(|p| p.position.x).collect();
    let mut ys: Vec<f32> = points.iter().map(|p| p.position.y).collect();
    let mut zs: Vec<f32> = points.iter().map(|p| p.position.z).collect();
    let robust_extent = axis_robust_span(&mut xs)
        .max(axis_robust_span(&mut ys))
        .max(axis_robust_span(&mut zs));

    let max_extent = if robust_extent > 1e-3 {
        robust_extent
    } else {
        let mut min = points[0].position;
        let mut max = points[0].position;
        for point in points.iter().skip(1) {
            min = min.min(point.position);
            max = max.max(point.position);
        }
        let extent = max - min;
        extent.x.max(extent.y).max(extent.z)
    }
    .max(1.0);

    let target_cells_per_axis = (points.len() as f32).cbrt().ceil().max(1.0);
    (max_extent / target_cells_per_axis).max(1.0)
}

/// Builds the view every scheduling decision reads, including where the
/// camera will be shortly. The projection comes from the fly camera's own
/// velocity rather than a frame-to-frame position delta: the velocity is
/// already inertia-smoothed, is available on the very first frame of a move,
/// and does not read as motion when the camera is only rotating.
pub(crate) fn scheduling_view(
    camera: Option<(&Transform, &FlyCamera)>,
    navigation: &NavigationSettings,
) -> SchedulingView {
    let Some((transform, fly_camera)) = camera else {
        return SchedulingView {
            position: Vec3::ZERO,
            forward: Vec3::Z,
            lookahead_position: Vec3::ZERO,
        };
    };

    let max_lookahead = navigation.reference_distance * BILLBOARD_QUALITY_LOOKAHEAD_MAX_STEPS;
    let travel = fly_camera.velocity * BILLBOARD_QUALITY_LOOKAHEAD_SECONDS;
    let lookahead = travel.clamp_length_max(max_lookahead);
    SchedulingView {
        position: transform.translation,
        forward: transform.rotation.mul_vec3(Vec3::NEG_Z),
        lookahead_position: transform.translation + lookahead,
    }
}

/// Resolution every billboard decode targets.
///
/// One value, not a ladder. Sizing images down by distance cost a visible
/// quality drop on nearly four in five on-screen billboards while saving
/// only ~12% of decode time, because reading and parsing the file dominates
/// a decode regardless of the target size. `max_texture_side` is a global
/// cap, `0` meaning source resolution.
///
/// Videos stay capped at [`BILLBOARD_VIDEO_TEXTURE_SIDE`]: a playing video
/// replaces its frame at its playback rate, so decoding one at source
/// resolution would spend the upload budget on pixels discarded unseen.
fn billboard_texture_limit(
    controls: &BillboardControls,
    encoding: BillboardTextureEncoding,
    is_video: bool,
) -> u32 {
    billboard_texture_limit_for(
        controls.max_texture_side,
        encoding.max_texture_side,
        is_video,
    )
}

fn billboard_texture_limit_for(
    max_texture_side: u32,
    device_max_texture_side: u32,
    is_video: bool,
) -> u32 {
    let requested = if is_video {
        if max_texture_side == 0 {
            BILLBOARD_VIDEO_TEXTURE_SIDE
        } else {
            max_texture_side.min(BILLBOARD_VIDEO_TEXTURE_SIDE)
        }
    } else {
        max_texture_side
    };
    // `0` means source resolution, which the device limit still bounds: the
    // whole image is one texture now, so a source larger than
    // `max_texture_dimension_2d` would be rejected outright by wgpu rather
    // than merely look wrong.
    if device_max_texture_side == 0 {
        requested
    } else if requested == 0 {
        device_max_texture_side
    } else {
        requested.min(device_max_texture_side)
    }
}

fn estimate_point_texture_bytes(
    point: &BillboardPoint,
    max_texture_side: u32,
    device_max_texture_side: u32,
    texture_format: BillboardTextureFormat,
    observed_bytes: &HashMap<usize, ObservedTextureBytes>,
) -> usize {
    let limit =
        billboard_texture_limit_for(max_texture_side, device_max_texture_side, point.is_video);
    if point.source_size.is_none() {
        if let Some(observed) = observed_bytes.get(&point.image_id) {
            if observed.texture_limit == limit
                && observed.format == texture_format
                && observed.visual == point.visual()
            {
                return observed.bytes;
            }
        }
    }
    point.texture_bytes_capped(texture_format, limit)
}

/// Weight of a candidate of `scale` at `position`: its [`load_utility_at`], measured from
/// the closest point along the camera's approach segment to its lookahead
/// position, so an image being flown toward is weighted as though already close.
///
/// Returns exactly zero beyond what [`ViewBounds`] has loaded. That is not a cap on how
/// far candidate search may reach — it is the fact that those points are hidden
/// behind the opaque boundary walls and cannot be seen at any quality, so
/// decoding one could never show the user anything. Every point that *is*
/// rendered keeps a non-zero weight, however small.
fn candidate_value(
    position: Vec3,
    scale: f32,
    view: SchedulingView,
    view_bounds: &ViewBounds,
    reference_distance: f32,
) -> f32 {
    if view_bounds.is_beyond(view.position, position, scale) {
        return 0.0;
    }
    let (distance, alignment) = view.approach_distance_and_alignment(position);
    load_utility_at(distance, alignment, reference_distance)
}

/// What a billboard is worth to the cache this frame, combining its
/// spatial utility and any match score (used by standalone Hero-only unit tests
/// that run without [`BillboardTierStore`]).
#[derive(Clone, Copy)]
struct Valuation<'a> {
    view: SchedulingView,
    bounds: &'a ViewBounds,
    reference_distance: f32,
    any_scored: bool,
}

impl Valuation<'_> {
    fn of_point(&self, point: &BillboardPoint) -> f32 {
        candidate_value(
            point.position,
            point.scale,
            self.view,
            self.bounds,
            self.reference_distance,
        ) * score_priority_multiplier(point.score, self.any_scored)
    }

    fn of_resident(&self, point: &BillboardPoint) -> f32 {
        self.of_point(point)
    }

    fn max_score_multiplier(&self) -> f32 {
        score_priority_multiplier(Some(1.0), self.any_scored)
    }
}

fn score_priority_multiplier(score: Option<f32>, any_scored: bool) -> f32 {
    if !any_scored {
        return 1.0;
    }
    crate::scores::normalized_score(score).map_or(1.0, |score| 1.0 + 15.0 * score)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AdmissionKind {
    FreeRoom,
    Displacement,
    Blocked,
}

/// Which pending points the cache could take this frame. See
/// [`ImageLoadingState::admission_gate`].
struct AdmissionGate {
    budget_bytes: usize,
    free_bytes: usize,
    /// Prefix sums `(cumulative_freed_bytes, victim_value * ToStart_ratio)`
    /// over unreserved residents in ascending value order.
    displacement_steps: Vec<(usize, f32)>,
    /// Lowest displacement floor across all unreserved residents (`INFINITY`
    /// when none exist).
    min_displacement_floor: f32,
    has_residents: bool,
    #[cfg(test)]
    texture_format: BillboardTextureFormat,
    #[cfg(test)]
    max_texture_side: u32,
    #[cfg(test)]
    device_max_texture_side: u32,
}

impl AdmissionGate {
    /// Admits everything, for drawing without a cache to fill.
    #[cfg(test)]
    fn open() -> Self {
        Self {
            budget_bytes: usize::MAX,
            free_bytes: usize::MAX,
            displacement_steps: Vec::new(),
            min_displacement_floor: f32::NEG_INFINITY,
            has_residents: false,
            texture_format: BillboardTextureFormat::default(),
            max_texture_side: 0,
            device_max_texture_side: 0,
        }
    }

    fn classify(&self, bytes: usize, value: f32) -> AdmissionKind {
        if bytes <= self.free_bytes {
            return AdmissionKind::FreeRoom;
        }
        if value <= self.min_displacement_floor {
            return AdmissionKind::Blocked;
        }
        let excess = bytes - self.free_bytes;
        let idx = self
            .displacement_steps
            .partition_point(|&(cum, _)| cum < excess);
        if let Some(&(_, floor)) = self.displacement_steps.get(idx) {
            if value > floor {
                return AdmissionKind::Displacement;
            }
        }
        AdmissionKind::Blocked
    }

    #[cfg(test)]
    fn admits(&self, point: &BillboardPoint, value: f32) -> bool {
        let limit = billboard_texture_limit_for(
            self.max_texture_side,
            self.device_max_texture_side,
            point.is_video,
        );
        let bytes = point.texture_bytes_capped(self.texture_format, limit);
        self.classify(bytes, value) != AdmissionKind::Blocked
    }
}

/// Whether admitting `candidate` in place of `resident` improves the cache.
///
/// Enforces hysteresis between starting a replacement decode (`ToStart`) and
/// committing it on arrival (`OnArrival`), so minor valuation noise or stale
/// in-flight work cannot churn residents back and forth.
fn replacement_improves_cache(
    candidate: &BillboardPoint,
    resident: &LoadedBillboardRecord,
    valuation: Valuation,
    bar: DisplacementBar,
) -> bool {
    valuation.of_point(candidate) > valuation.of_resident(&resident.point) * bar.value_ratio()
}

/// How clearly a candidate must beat the residents it would displace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DisplacementBar {
    /// Before a decode starts. Values change continuously as the camera
    /// moves, so a swap between near-equals is often stale by the time its
    /// decode lands, and the image it evicted is soon wanted back. Requiring
    /// a clear margin spends decodes on swaps that are worth it — after a
    /// turn, the image in view is worth thousands of times the one behind.
    ToStart,
    /// When a decode has landed. It is already paid for, so any improvement
    /// is taken.
    OnArrival(usize),
}

impl DisplacementBar {
    fn value_ratio(self) -> f32 {
        match self {
            Self::ToStart => BILLBOARD_REPLACEMENT_START_VALUE_RATIO,
            Self::OnArrival(_) => 1.0,
        }
    }
}

pub(crate) fn billboard_rotation(
    to_camera: Vec3,
    viewport_normal: Vec3,
    camera_up: Vec3,
    axis: BillboardFacingAxis,
) -> Quat {
    match axis {
        BillboardFacingAxis::All => all_axes_billboard_rotation(viewport_normal, camera_up),
        BillboardFacingAxis::X | BillboardFacingAxis::Y | BillboardFacingAxis::Z => {
            axis_locked_billboard_rotation(to_camera, axis_vector(axis))
        }
    }
}

fn axis_locked_billboard_rotation(to_camera: Vec3, up: Vec3) -> Quat {
    let normal = projected_normal(to_camera, up).unwrap_or_else(|| fallback_normal(up));
    rotation_from_axes(up.cross(normal).normalize(), up, normal)
}

fn all_axes_billboard_rotation(viewport_normal: Vec3, camera_up: Vec3) -> Quat {
    let normal = normalized_or(viewport_normal, Vec3::Z);
    let up = projected_normal(camera_up, normal).unwrap_or_else(|| fallback_normal(normal));
    rotation_from_axes(
        up.cross(normal).normalize(),
        normal.cross(up.cross(normal)).normalize(),
        normal,
    )
}

fn rotation_from_axes(right: Vec3, up: Vec3, normal: Vec3) -> Quat {
    Quat::from_mat3(&Mat3::from_cols(right, up, normal))
}

fn projected_normal(vector: Vec3, fixed_axis: Vec3) -> Option<Vec3> {
    let projected = vector - fixed_axis * vector.dot(fixed_axis);
    (projected.length_squared() > f32::EPSILON).then(|| projected.normalize())
}

fn fallback_normal(fixed_axis: Vec3) -> Vec3 {
    let candidate = if fixed_axis.dot(Vec3::Y).abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    projected_normal(candidate, fixed_axis).unwrap_or(Vec3::X)
}

fn axis_vector(axis: BillboardFacingAxis) -> Vec3 {
    match axis {
        BillboardFacingAxis::X => Vec3::X,
        BillboardFacingAxis::Y => Vec3::Y,
        BillboardFacingAxis::Z => Vec3::Z,
        BillboardFacingAxis::All => unreachable!("all-axes billboards do not use a locked axis"),
    }
}

#[cfg(test)]
pub(crate) struct SimulatedCompletion {
    pub(crate) point: BillboardPoint,
    pub(crate) texture_limit: u32,
    pub(crate) cancel: CancelToken,
    pub(crate) decoded_side: u32,
    pub(crate) decoded_width: u32,
    pub(crate) decoded_height: u32,
    pub(crate) resident_bytes: usize,
}

#[cfg(test)]
impl ImageLoadingState {
    pub(crate) fn set_quiet_progress_logs(&mut self, quiet: bool) {
        self.quiet_progress_logs = quiet;
    }

    pub(crate) fn set_ignore_receive_time_budget(&mut self, ignore: bool) {
        self.ignore_receive_time_budget = ignore;
    }

    pub(crate) fn set_texture_format(&mut self, format: BillboardTextureFormat) {
        self.texture_format = format;
    }

    pub(crate) fn register_simulated_in_flight(
        &mut self,
        point: BillboardPoint,
        texture_limit: u32,
        reserved_victims: Vec<usize>,
    ) -> CancelToken {
        let cancel = CancelToken::new();
        self.in_flight.insert(
            point.image_id,
            InFlightLoad {
                point,
                texture_limit,
                cancel: cancel.clone(),
                reserved_victims,
            },
        );
        cancel
    }

    pub(crate) fn push_simulated_completion(
        &mut self,
        completion: SimulatedCompletion,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) {
        let SimulatedCompletion {
            point,
            texture_limit,
            cancel,
            decoded_side,
            decoded_width,
            decoded_height,
            resident_bytes,
        } = completion;
        let result = if cancel.is_cancelled() {
            Err(LoadError::Stopped("Decode cancelled"))
        } else {
            Ok(DecodedBillboardImage {
                video_source_size: None,
                side: decoded_side,
                surface: None,
                encode_tally: SurfaceEncodeTally::default(),
            })
        };
        let uploaded_surface = if result.is_ok() {
            let texture_handle = images.add(Image::default());
            let material_handle = materials.add(StandardMaterial::default());
            Some(UploadedBillboardSurface {
                layout: BillboardSurfaceLayout {
                    x: 0,
                    y: 0,
                    width: decoded_width,
                    height: decoded_height,
                },
                texture_handle,
                material_handle,
                bytes: resident_bytes,
            })
        } else {
            None
        };
        self.completed.push(ImageLoadResult {
            point,
            texture_limit,
            encode_tally: SurfaceEncodeTally::default(),
            encode_tally_counted: false,
            result,
            cancel,
            uploaded_surface,
            used_fallback: false,
            base_tile: None,
        });
    }

    pub(crate) fn loaded_len(&self) -> usize {
        self.loaded.len()
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.resident_texture_bytes()
    }

    pub(crate) fn cache_churn(&self) -> BillboardCacheChurn {
        self.cache_churn
    }

    pub(crate) fn point_value(
        &self,
        point: &BillboardPoint,
        camera: Option<(&Transform, &FlyCamera)>,
        navigation: &NavigationSettings,
        bounds: &ViewBounds,
    ) -> f32 {
        self.scheduling_valuation(camera, navigation, bounds)
            .of_point(point)
    }
}

#[cfg(test)]
pub(crate) fn make_test_resident(
    world: &mut World,
    point: BillboardPoint,
) -> (Entity, AssetId<Image>) {
    let texture = world.resource_mut::<Assets<Image>>().add(Image::default());
    let assets = BillboardSurfaceAssets {
        texture_handle: Some(texture.clone()),
        ..default()
    };
    let entity = world
        .spawn((
            Transform::from_translation(point.position).with_scale(Vec3::splat(point.scale)),
            MediaBillboard {
                image_id: point.image_id,
                point_key: point.point_key.clone(),
                primary_rev: point.primary_rev,
                settings_key: point.settings_key(),
                path: point.path.clone(),
                is_video: false,
                duration_seconds: None,
                source_size: point.source_size,
                texture_side: 64,
                surface_assets: assets.clone(),
            },
        ))
        .id();
    let mut state = world.resource_mut::<ImageLoadingState>();
    let resident_bytes = point.texture_bytes(state.texture_format);
    state.coverage_revision += 1;
    state.loaded.insert(
        point.image_id,
        LoadedBillboardRecord {
            visual: point.visual(),
            resident_bytes,
            point,
            entity,
            texture_side: 64,
            texture_limit: 64,
            surface_assets: assets,
        },
    );
    (entity, texture.id())
}

#[cfg(test)]
mod tests {
    use spatial_viewer_ui::PlaybackSettings;

    use super::*;
    use crate::media_decode::hero_mip_level_count;
    use crate::media_settings::MediaSettings;
    use crate::video_controls::VideoControlsState;

    /// Surfaces must stay in a depth-writing phase. A blended alpha mode
    /// moves them into the sorted transparent phase, where per-mesh distance
    /// sorting cannot order intersecting camera-facing quads, so billboards
    /// visibly swap layering as the camera moves.
    #[test]
    fn billboard_surfaces_use_a_depth_writing_alpha_mode() {
        assert!(
            matches!(
                BILLBOARD_SURFACE_ALPHA_MODE,
                AlphaMode::Opaque | AlphaMode::Mask(_)
            ),
            "billboard surfaces must not be alpha-blended: {BILLBOARD_SURFACE_ALPHA_MODE:?}"
        );
    }

    /// The cutoff exists for a source image's own transparency: fully
    /// transparent texels must be discarded while a feathered edge survives.
    #[test]
    fn billboard_alpha_cutoff_discards_transparency_without_clipping_soft_edges() {
        let AlphaMode::Mask(cutoff) = BILLBOARD_SURFACE_ALPHA_MODE else {
            panic!("expected a masked alpha mode: {BILLBOARD_SURFACE_ALPHA_MODE:?}");
        };
        assert!(cutoff > 0.0, "fully transparent texels must be discarded");
        assert!(
            cutoff <= 0.1,
            "cutoff {cutoff} would clip a source image's own soft edges"
        );
    }

    /// A billboard draws exactly one quad, so there is no interior edge for
    /// float error to open a seam along.
    ///
    /// This is the whole reason for the single surface. The tile grid it
    /// replaced put each tile on its own model matrix; two neighbours
    /// reached their shared edge through different matrices and differed by
    /// an ULP or two once rotation and world position were applied, so with
    /// MSAA off a boundary pixel was claimed by both quads or by neither —
    /// the latter showing the clear colour as a dark line.
    #[test]
    fn a_billboard_draws_one_quad_with_no_interior_edge() {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>();

        let (billboard, mesh, surface) = {
            let world = app.world_mut();
            let billboard = world.spawn(Transform::default()).id();
            let mesh = world
                .resource_mut::<Assets<Mesh>>()
                .add(Rectangle::new(1.0, 1.0));
            let texture = world.resource_mut::<Assets<Image>>().add(Image::default());
            let material = world
                .resource_mut::<Assets<StandardMaterial>>()
                .add(StandardMaterial::default());
            (
                billboard,
                mesh,
                UploadedBillboardSurface {
                    layout: BillboardSurfaceLayout {
                        x: 0,
                        y: 512,
                        width: 2048,
                        height: 1024,
                    },
                    texture_handle: texture,
                    material_handle: material,
                    bytes: 0,
                },
            )
        };

        let mut queue = bevy::ecs::world::CommandQueue::default();
        let assets = {
            let mut commands = Commands::new(&mut queue, app.world());
            attach_billboard_surface(&mut commands, billboard, &mesh, 2048, 2.0, Some(surface))
        };
        queue.apply(app.world_mut());

        let quad = assets.entity.expect("the surface is attached as one quad");
        assert_eq!(
            app.world()
                .entity(billboard)
                .get::<Children>()
                .map(|c| c.len()),
            Some(1),
            "a billboard draws exactly one quad"
        );
        let transform = app
            .world()
            .entity(quad)
            .get::<Transform>()
            .expect("the quad is placed");
        // A 2048x1024 surface on a 2048 square: full width, half height,
        // centred vertically because the letterbox margin is symmetric.
        assert!((transform.scale.x - 1.0).abs() < 1e-6);
        assert!((transform.scale.y - 0.5).abs() < 1e-6);
        assert!(transform.translation.abs_diff_eq(Vec3::ZERO, 1e-6));
    }

    /// A billboard's texture is one contiguous surface, so the device's
    /// `max_texture_dimension_2d` bounds the whole image rather than a
    /// single 1024 px tile. Exceeding it is not a soft failure — wgpu
    /// rejects the texture — so source resolution has to be clamped to it.
    #[test]
    fn source_resolution_is_still_bounded_by_the_device_texture_limit() {
        let encoding = BillboardTextureEncoding {
            format: BillboardTextureFormat::Bc7,
            max_texture_side: 8192,
        };
        // `0` means source resolution, which is where the catalog's 11656 px
        // images would otherwise land.
        let controls = BillboardControls::new(1024, 0);
        assert_eq!(
            billboard_texture_limit(&controls, encoding, false),
            8192,
            "source resolution must be clamped to what the device accepts"
        );

        // An explicit cap below the device limit still wins.
        let capped = BillboardControls::new(1024, 4096);
        assert_eq!(billboard_texture_limit(&capped, encoding, false), 4096);

        // And a cap above it does not.
        let over = BillboardControls::new(1024, 16384);
        assert_eq!(billboard_texture_limit(&over, encoding, false), 8192);

        // Video is capped tighter still, because its frames are replaced 12
        // times a second.
        assert_eq!(
            billboard_texture_limit(&controls, encoding, true),
            BILLBOARD_VIDEO_TEXTURE_SIDE
        );
    }

    /// A surface covering only part of the square must be centred on the
    /// image it came from, not on the square.
    #[test]
    fn a_cropped_surface_stays_centred_on_its_image() {
        // A 1024-wide image centred on a 3072 square sits dead centre and
        // occupies a third of the billboard's width.
        let centre = billboard_surface_transform(
            BillboardSurfaceLayout {
                x: 1024,
                y: 1024,
                width: 1024,
                height: 1024,
            },
            3072,
            3.0,
        );
        assert!(centre.translation.abs_diff_eq(Vec3::ZERO, 1e-6));
        assert!((centre.scale.x - 1.0 / 3.0).abs() < 1e-6);
    }

    /// An off-centre surface must be placed off-centre by the same fraction
    /// of the billboard, so a letterboxed image lands where its pixels are.
    #[test]
    fn a_surface_is_placed_where_it_sits_on_the_square() {
        // Occupies the left half of a 2048 square: centre at x = -1/4 of the
        // billboard, i.e. -0.5 world units at world size 2.
        let left = billboard_surface_transform(
            BillboardSurfaceLayout {
                x: 0,
                y: 0,
                width: 1024,
                height: 2048,
            },
            2048,
            2.0,
        );
        assert!((left.translation.x + 0.5).abs() < 1e-6);
        assert!((left.scale.x - 0.5).abs() < 1e-6);
        assert!((left.scale.y - 1.0).abs() < 1e-6);
    }

    /// Values billboards from `view` at a scene scale of one unit per width.
    fn unit_valuation(view: SchedulingView, bounds: &ViewBounds) -> Valuation<'_> {
        Valuation {
            view,
            bounds,
            reference_distance: 1.0,
            any_scored: false,
        }
    }

    fn stationary_view(position: Vec3, forward: Vec3) -> SchedulingView {
        SchedulingView {
            position,
            forward,
            lookahead_position: position,
        }
    }

    fn test_point(image_id: usize, position: Vec3) -> BillboardPoint {
        BillboardPoint {
            semantic_target_eligible: false,
            image_id,
            point_key: None,
            status: PointStatus::Ready,
            path: format!("image-{image_id}.png").into(),
            display_face_path: Some(format!("image-{image_id}.png").into()),
            position,
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            is_video: false,
            duration_seconds: None,
            source_size: None,
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        }
    }

    #[test]
    fn initial_still_uses_the_saved_time_for_each_key_sharing_a_video_path() {
        use bevy::ecs::system::RunSystemOnce;

        let mut one = test_point(1, Vec3::ZERO);
        one.path = "shared.mp4".into();
        one.display_face_path = Some(one.path.clone());
        one.point_key = Some("one".into());
        one.is_video = true;
        let mut two = one.clone();
        two.image_id = 2;
        two.point_key = Some("two".into());
        let mut settings = MediaSettings::in_memory();
        settings.update(&one.path, |video| video.resume_seconds = Some(3.0));
        settings.update(&one.settings_key(), |video| {
            video.resume_seconds = Some(10.0)
        });
        settings.update(&two.settings_key(), |video| {
            video.resume_seconds = Some(20.0)
        });
        let mut world = World::new();
        world.init_resource::<VideoControlsState>();
        world.insert_resource(PlaybackSettings {
            remember_position: true,
        });
        world.insert_resource(settings);
        let times = world
            .run_system_once(move |times: VideoStillTimes| {
                [
                    initial_video_still_seconds(&one, &times),
                    initial_video_still_seconds(&two, &times),
                ]
            })
            .unwrap();
        assert_eq!(times, [Some(10.0), Some(20.0)]);
    }

    /// Draws from the pending index the way the scheduler does.
    fn draw_pending(
        pending: &mut SpatialPendingIndex,
        view: SchedulingView,
        bounds: &ViewBounds,
        navigation: &NavigationSettings,
        capacity: usize,
        _seed: u64,
    ) -> Vec<BillboardPoint> {
        let valuation = Valuation {
            view,
            bounds,
            reference_distance: navigation.reference_distance,
            any_scored: false,
        };
        let gate = AdmissionGate::open();
        let candidates = pending.select_candidates(capacity, valuation, &gate, |point| {
            point.texture_bytes(BillboardTextureFormat::default())
        });
        pending.take_candidates(candidates)
    }

    /// Where a full cache's draws go when the camera holds still: the
    /// scenario behind "looking at billboards does not load them".
    struct ReachReport {
        /// Draws inside the 45° view cone, by distance in billboard widths.
        /// The buckets reach past the grid's far corner, so none is a
        /// catch-all.
        ahead_by_distance: [usize; REACH_BUCKETS],
        /// Pending billboards in each of those buckets, so a bucket's draws
        /// can be read per billboard, free of how the grid happens to fill
        /// each distance band.
        ahead_population: [usize; REACH_BUCKETS],
        side: usize,
        behind: usize,
        /// Draws the full cache would actually admit: the rest cost a worker
        /// slot and do nothing.
        admissible: usize,
        draws: usize,
        micros_per_frame: f64,
    }

    const REACH_BUCKETS: usize = 24;
    const REACH_GRID_SIDE: i32 = 30;
    /// Residents fill a hemisphere of this radius behind the camera, as they
    /// would after loading while facing that way and then turning around.
    const REACH_RESIDENT_RADIUS: f32 = 9.0;
    const REACH_FRAMES: u64 = 10_000;
    const REACH_DRAWS_PER_FRAME: usize = 8;

    /// A dense grid, one billboard per width, with the camera at its centre
    /// facing +X. The cache is exactly full of the residents behind it, and
    /// every draw is rejected and returned to the index, so the report is
    /// the scheduler's proposal distribution in that state, unchanged by
    /// what it proposes.
    fn measure_reach() -> ReachReport {
        let half = REACH_GRID_SIDE / 2;
        let forward = Vec3::X;
        let (residents, pending): (Vec<_>, Vec<_>) = (0..REACH_GRID_SIDE.pow(3))
            .map(|index| {
                let x = index % REACH_GRID_SIDE - half;
                let y = (index / REACH_GRID_SIDE) % REACH_GRID_SIDE - half;
                let z = index / (REACH_GRID_SIDE * REACH_GRID_SIDE) - half;
                // Offset by half a width so no billboard sits on the camera.
                sized_point(
                    index as usize,
                    Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5),
                    512,
                )
            })
            .partition(|point| {
                point.position.dot(forward) < 0.0
                    && point.position.length() <= REACH_RESIDENT_RADIUS
            });
        let mut state = ImageLoadingState::new(pending, 0, REACH_DRAWS_PER_FRAME, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        for point in residents {
            state.loaded.insert(
                point.image_id,
                LoadedBillboardRecord {
                    visual: point.visual(),
                    resident_bytes: point.texture_bytes(state.texture_format),
                    point,
                    entity: Entity::PLACEHOLDER,
                    texture_side: 512,
                    texture_limit: 0,
                    surface_assets: BillboardSurfaceAssets::default(),
                },
            );
        }
        state.texture_budget_bytes = state.committed_texture_bytes();
        let view = stationary_view(Vec3::ZERO, forward);
        let bounds = ViewBounds::default();
        let cone_cos = std::f32::consts::FRAC_PI_4.cos();
        let ahead_bucket = |position: Vec3| {
            let offset = position - view.position;
            (normalized_or(offset, forward).dot(forward) >= cone_cos)
                .then(|| (offset.length() as usize).min(REACH_BUCKETS - 1))
        };
        let mut ahead_population = [0; REACH_BUCKETS];
        for position in state.pending.positions() {
            if let Some(bucket) = ahead_bucket(position) {
                ahead_population[bucket] += 1;
            }
        }

        let mut report = ReachReport {
            ahead_by_distance: [0; REACH_BUCKETS],
            ahead_population,
            side: 0,
            behind: 0,
            admissible: 0,
            draws: 0,
            micros_per_frame: 0.0,
        };
        // Residents never change here, so neither does the order they would
        // give up room in.
        let valuation = Valuation {
            view,
            bounds: &bounds,
            reference_distance: 1.0,
            any_scored: false,
        };
        let eviction_order = state.eviction_order(valuation);
        let mut drawing = Duration::ZERO;
        for _ in 0..REACH_FRAMES {
            let started = Instant::now();
            let drawn = state.draw_load_candidates(valuation, REACH_DRAWS_PER_FRAME);
            drawing += started.elapsed();
            for point in drawn {
                let alignment = normalized_or(point.position - view.position, forward).dot(forward);
                if let Some(bucket) = ahead_bucket(point.position) {
                    report.ahead_by_distance[bucket] += 1;
                } else if alignment >= 0.0 {
                    report.side += 1;
                } else {
                    report.behind += 1;
                }
                if state
                    .replacement_victims(
                        &point,
                        valuation,
                        &eviction_order,
                        DisplacementBar::ToStart,
                    )
                    .is_some()
                {
                    report.admissible += 1;
                }
                report.draws += 1;
                state.pending.insert(point);
            }
        }
        report.micros_per_frame = drawing.as_secs_f64() * 1.0e6 / REACH_FRAMES as f64;
        report
    }

    /// Prints [`measure_reach`]. Run with
    /// `cargo test --release -p spatial_viewer --bin spatial_viewer reach_report -- --ignored --nocapture`.
    #[test]
    #[ignore = "measurement report, not a check"]
    fn reach_report() {
        let report = measure_reach();
        let share = |count: usize| 100.0 * count as f64 / report.draws.max(1) as f64;
        println!(
            "draws {}  cost {:.1} us/frame",
            report.draws, report.micros_per_frame
        );
        println!(
            "behind {:.1}%  side {:.1}%  admissible {:.1}%",
            share(report.behind),
            share(report.side),
            share(report.admissible)
        );
        for (distance, (count, population)) in report
            .ahead_by_distance
            .iter()
            .zip(report.ahead_population)
            .enumerate()
        {
            println!(
                "ahead {distance:2}: {count}  per-billboard {:.3}",
                *count as f64 / population.max(1) as f64
            );
        }
    }

    #[test]
    fn near_visible_points_dominate_the_draw() {
        let bounds = ViewBounds::default();
        let navigation = NavigationSettings::new(4.0, 10.0);
        let view = stationary_view(Vec3::ZERO, Vec3::Z);

        // One near point ahead, one far ahead, one just behind. Over many
        // independent single draws the near one should win nearly always,
        // without the far ones being formally excluded.
        let mut near_wins = 0;
        let trials = 200;
        for seed in 0..trials {
            let mut pending = SpatialPendingIndex::new(vec![
                test_point(1, Vec3::new(0.0, 0.0, 100.0)),
                test_point(2, Vec3::new(0.0, 0.0, 3.0)),
                test_point(3, Vec3::new(0.0, 0.0, -1.0)),
            ]);
            let drawn = draw_pending(&mut pending, view, &bounds, &navigation, 1, seed);
            assert_eq!(drawn.len(), 1);
            assert_eq!(pending.len(), 2, "only the drawn point leaves the index");
            if drawn[0].image_id == 2 {
                near_wins += 1;
            }
        }

        assert!(
            near_wins > trials * 3 / 4,
            "near point won {near_wins}/{trials} draws; expected a large majority"
        );
    }

    #[test]
    fn points_outside_the_render_boundary_are_never_drawn() {
        let navigation = NavigationSettings::new(4.0, 10.0);
        let view = stationary_view(Vec3::ZERO, Vec3::Z);
        // Boundary walls hide anything past this radius, so decoding it
        // could not show the user anything.
        let mut bounds = ViewBounds::default();
        bounds.radius = 50.0;

        assert_eq!(
            candidate_value(Vec3::Z * 500.0, 1.0, view, &bounds, 40.0),
            0.0,
            "a point behind the boundary wall has no value at any distance"
        );

        for seed in 0..40 {
            let mut pending =
                SpatialPendingIndex::new(vec![test_point(1, Vec3::new(0.0, 0.0, 500.0))]);
            let drawn = draw_pending(&mut pending, view, &bounds, &navigation, 4, seed);
            assert!(drawn.is_empty(), "out-of-bounds point was drawn");
        }
    }

    #[test]
    fn a_draw_removes_exactly_the_points_it_returns() {
        let bounds = ViewBounds::default();
        let navigation = NavigationSettings::new(4.0, 10.0);
        let view = stationary_view(Vec3::ZERO, Vec3::Z);
        // All in one cell, so every removal is a `swap_remove` that shuffles
        // the indices recorded when the batch was offered.
        let mut pending = SpatialPendingIndex::new(
            (0..12)
                .map(|index| test_point(index, Vec3::Z * (index as f32 + 1.0)))
                .collect(),
        );

        let drawn = draw_pending(&mut pending, view, &bounds, &navigation, 5, 9);

        let returned = drawn
            .iter()
            .map(|point| point.image_id)
            .collect::<HashSet<_>>();
        assert_eq!(returned.len(), 5, "no point may be returned twice");
        assert_eq!(pending.len(), 7);
        let remaining = pending
            .cells
            .values()
            .flat_map(|cell| cell.points.iter())
            .map(|point| point.image_id)
            .collect::<HashSet<_>>();
        assert!(
            remaining.is_disjoint(&returned),
            "a returned point must no longer be in the index"
        );
        assert_eq!(remaining.len(), 7);
    }

    #[test]
    fn every_pending_point_stays_reachable_across_repeated_draws() {
        let bounds = ViewBounds::default();
        let navigation = NavigationSettings::new(4.0, 10.0);
        let view = stationary_view(Vec3::ZERO, Vec3::Z);
        // Spread across the near field: with no lanes and no caps, draining
        // must not strand anything, which is the property that replaces the
        // old deterministic queue's exhaustiveness.
        let mut pending = SpatialPendingIndex::new(
            (0..60)
                .map(|index| {
                    test_point(
                        index,
                        Vec3::new((index % 5) as f32 * 4.0, 0.0, (index / 5) as f32 * 4.0),
                    )
                })
                .collect(),
        );

        let mut drained = HashSet::new();
        for seed in 0..200 {
            if pending.is_empty() {
                break;
            }
            for point in draw_pending(&mut pending, view, &bounds, &navigation, 4, seed) {
                assert!(drained.insert(point.image_id), "point drawn twice");
            }
        }

        assert_eq!(
            drained.len(),
            60,
            "the sampler must eventually reach every point"
        );
        assert!(pending.is_empty());
    }

    #[test]
    fn a_decode_the_camera_left_behind_is_cancelled() {
        let mut state = ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 4, 0);
        let point = test_point(1, Vec3::Z * 20.0);
        let cancel = CancelToken::new();
        state.in_flight.insert(
            point.image_id,
            InFlightLoad {
                point,
                texture_limit: 0,
                cancel: cancel.clone(),
                reserved_victims: Vec::new(),
            },
        );
        let mut bounds = ViewBounds::default();
        bounds.radius = 100.0;

        // Inside the boundary: the decode can still be shown.
        let near = stationary_view(Vec3::ZERO, Vec3::Z);
        assert_eq!(state.cancel_unreachable_loads(near, &bounds), 0);
        assert!(!cancel.is_cancelled());

        // The camera fled far enough that the point is behind the boundary
        // wall, so finishing the decode could not show the user anything.
        let far = stationary_view(Vec3::Z * -600.0, Vec3::Z);
        assert_eq!(state.cancel_unreachable_loads(far, &bounds), 1);
        assert!(cancel.is_cancelled());
        // Idempotent: a second pass does not re-count an already-stopped load.
        assert_eq!(state.cancel_unreachable_loads(far, &bounds), 0);
    }

    #[test]
    fn pending_index_deduplicates_returned_points() {
        let point = test_point(7, Vec3::ONE);
        let mut pending = SpatialPendingIndex::new(Vec::new());

        pending.insert(point.clone());
        pending.insert(point);

        assert_eq!(pending.len(), 1);
    }

    #[test]
    fn lookahead_is_capped_and_ignores_a_stationary_camera() {
        let navigation = NavigationSettings::new(4.0, 10.0);
        let transform = Transform::from_translation(Vec3::ZERO);
        let stopped = FlyCamera {
            yaw: 0.0,
            pitch: 0.0,
            sensitivity: 1.0,
            velocity: Vec3::ZERO,
            velocity_response: 1.0,
        };
        let view = scheduling_view(Some((&transform, &stopped)), &navigation);
        assert_eq!(view.lookahead_position, view.position);

        let sprinting = FlyCamera {
            velocity: Vec3::Z * 10_000.0,
            ..stopped
        };
        let view = scheduling_view(Some((&transform, &sprinting)), &navigation);
        assert_eq!(
            view.lookahead_position.length(),
            navigation.reference_distance * BILLBOARD_QUALITY_LOOKAHEAD_MAX_STEPS
        );
    }

    #[test]
    fn approach_distance_keeps_corridor_ahead_and_never_boosts_behind() {
        let view = SchedulingView {
            position: Vec3::ZERO,
            forward: Vec3::Z,
            lookahead_position: Vec3::Z * 50.0,
        };
        // Behind the camera: keeps its direct distance and behind alignment.
        let (behind_dist, behind_align) = view.approach_distance_and_alignment(Vec3::Z * -20.0);
        assert!((behind_dist - 20.0).abs() < 1e-5);
        assert!((behind_align - (-1.0)).abs() < 1e-5);

        // Halfway between the camera and lookahead: stays on the corridor with
        // forward alignment instead of flipping behind the lookahead point.
        let (mid_dist, mid_align) = view.approach_distance_and_alignment(Vec3::Z * 25.0);
        assert!(mid_dist.abs() < 1e-5);
        assert!((mid_align - 1.0).abs() < 1e-5);
    }

    /// A point of a known source size, so byte-budget tests can state their
    /// expectations in whole textures rather than in magic numbers.
    fn sized_point(image_id: usize, position: Vec3, side: u32) -> BillboardPoint {
        let mut point = test_point(image_id, position);
        point.source_size = Some(UVec2::new(side, side));
        point
    }

    #[test]
    fn a_texture_costs_its_block_aligned_square_in_the_chosen_format() {
        let point = sized_point(1, Vec3::ZERO, 1024);
        // Full mip chain: BC7 is ~1.33 bytes/texel (+ tail block padding), RGBA8 ~5.33.
        assert_eq!(
            point.texture_bytes(BillboardTextureFormat::Bc7),
            BillboardTextureFormat::Bc7.surface_bytes(1024, 1024)
        );
        assert_eq!(
            point.texture_bytes(BillboardTextureFormat::Rgba8),
            BillboardTextureFormat::Rgba8.surface_bytes(1024, 1024)
        );

        // An unaligned source is charged for the block-aligned square actually decoded.
        let odd = sized_point(2, Vec3::ZERO, 1023);
        assert_eq!(
            odd.texture_bytes(BillboardTextureFormat::Bc7),
            BillboardTextureFormat::Bc7.surface_bytes(1024, 1024)
        );
    }

    #[test]
    fn a_point_of_unknown_size_is_charged_rather_than_free() {
        // A catalog does not always report dimensions. Charging zero would
        // admit such points without limit and make them un-evictable for
        // size, so they carry a provisional cost.
        let unknown = test_point(1, Vec3::ZERO);
        assert_eq!(unknown.source_size, None);
        assert_eq!(
            unknown.texture_bytes(BillboardTextureFormat::Bc7),
            billboard_surface_bytes(
                UVec2::splat(BILLBOARD_UNKNOWN_SOURCE_SIDE),
                BillboardTextureFormat::Bc7,
            )
        );
        assert_eq!(
            unknown.texture_bytes(BillboardTextureFormat::Rgba8),
            billboard_surface_bytes(
                UVec2::splat(BILLBOARD_UNKNOWN_SOURCE_SIDE),
                BillboardTextureFormat::Rgba8,
            )
        );
    }

    #[test]
    fn coverage_reuses_stationary_counts_and_refreshes_immediately_on_view_and_queue_changes() {
        let count = 2_000usize;
        let points = (0..count)
            .map(|id| test_point(id, Vec3::NEG_Z * 5.0))
            .collect();
        let mut state = ImageLoadingState::new(points, 1024, 1, 0);
        let mut cache = LoadingStatsCache::default();
        let mut view = CoverageView {
            pose: Some(Transform::IDENTITY),
            window_size: Some(UVec2::new(1280, 720)),
            max_distance: 100.0,
        };
        cache.update(&state, None, view);
        assert_eq!(cache.counts, (count, 0));

        // Turning away updates immediately on the same frame with zero timer lag.
        view.pose = Some(Transform::from_rotation(Quat::from_rotation_y(
            std::f32::consts::PI,
        )));
        cache.update(&state, None, view);
        assert_eq!(cache.counts, (0, 0));

        view.pose = Some(Transform::IDENTITY);
        state.return_to_pending(test_point(count, Vec3::NEG_Z * 5.0));
        cache.update(&state, None, view);
        assert_eq!(cache.counts, (count + 1, 0));
    }

    #[test]
    fn scenery_motion_preserves_pending_slots_until_crossing_a_cell() {
        let mut state = ImageLoadingState::new(
            vec![test_point(1, Vec3::ZERO), test_point(2, Vec3::ZERO)],
            1024,
            2,
            0,
        );
        let first = state.pending.slots[&1];
        let within = Vec3::Y * (state.pending.cell_size * 0.25);
        state.update_loaded_position(1, within);
        assert_eq!(state.place_of(1), Some(within));
        assert_eq!(state.pending.slots[&1].index, first.index);
        assert_eq!(state.pending.slots[&1].cell, first.cell);
        state.update_loaded_position(1, within * 8.);
        assert_eq!(state.place_of(1), Some(within * 8.));
        assert_ne!(state.pending.slots[&1].cell, first.cell);
        assert_eq!(state.place_of(2), Some(Vec3::ZERO));
        assert_eq!(state.pending.len(), 2);
    }

    #[test]
    fn metadata_edits_a_pending_slot_without_rebuilding_the_spatial_index() {
        let first = test_point(1, Vec3::ZERO);
        let second = test_point(2, Vec3::ZERO);
        let mut state = ImageLoadingState::new(vec![first.clone(), second.clone()], 1024, 2, 0);
        state.pending.cell_size = 7.0;
        let mut revised = first.clone();
        revised.source_size = Some(UVec2::new(640, 480));
        revised.media_rev = 2;
        state.patch_point_metadata(&first, &revised);
        let pending = state.pending.get_mut(1).unwrap();
        assert_eq!(pending.source_size, revised.source_size);
        assert_eq!(pending.media_rev, 2);
        assert_eq!(state.pending.cell_size, 7.0);

        revised.status = PointStatus::Queued;
        state.patch_point_metadata(&first, &revised);
        assert!(state.pending.get_mut(1).is_none());
        assert_eq!(state.pending.get_mut(2).unwrap().image_id, 2);
        assert_eq!(state.decode_backlog(), 1);
    }

    #[test]
    fn eviction_frees_bytes_until_the_resident_set_fits_the_budget() {
        // Three mipmapped 1024px BC7 textures; a 2-texture budget fits two.
        let unit = BillboardTextureFormat::Bc7.surface_bytes(1024, 1024);
        let mut state = ImageLoadingState::new(Vec::new(), 2 * unit, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        for (image_id, distance) in [(1usize, 5.0f32), (2, 50.0), (3, 500.0)] {
            let point = sized_point(image_id, Vec3::Z * distance, 1024);
            state.loaded.insert(
                image_id,
                LoadedBillboardRecord {
                    visual: point.visual(),
                    resident_bytes: point.texture_bytes(state.texture_format),
                    point,
                    entity: Entity::PLACEHOLDER,
                    texture_side: 1024,
                    texture_limit: 0,
                    surface_assets: BillboardSurfaceAssets::default(),
                },
            );
        }
        assert_eq!(state.committed_texture_bytes(), 3 * unit);
        assert!(state.cache_over_limit());

        // Evicting the worst-placed resident is enough to fit the budget,
        // and the farthest one is the one that goes.
        let view = stationary_view(Vec3::ZERO, Vec3::Z);
        let bounds = ViewBounds::default();
        let farthest = state.eviction_order(unit_valuation(view, &bounds))[0];
        assert_eq!(farthest, 3, "the farthest billboard is evicted first");
        state.loaded.remove(&farthest);
        assert!(!state.cache_over_limit());
    }

    #[test]
    fn a_budget_smaller_than_one_texture_still_keeps_one() {
        // Otherwise the loader would evict everything, re-decode, and evict
        // again forever — showing an empty view rather than one image.
        let mut state = ImageLoadingState::new(Vec::new(), 1, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        state.loaded.insert(
            1,
            LoadedBillboardRecord {
                visual: sized_point(1, Vec3::ZERO, 4096).visual(),
                resident_bytes: sized_point(1, Vec3::ZERO, 4096)
                    .texture_bytes(state.texture_format),
                point: sized_point(1, Vec3::ZERO, 4096),
                entity: Entity::PLACEHOLDER,
                texture_side: 4096,
                texture_limit: 0,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );

        assert!(state.committed_texture_bytes() > state.texture_budget_bytes);
        assert!(
            !state.cache_over_limit(),
            "the last resident is never evicted"
        );
    }

    #[test]
    fn a_large_texture_is_charged_more_than_a_small_one() {
        // The whole point of a byte budget over a count: catalog images
        // differ ~100x in size, so counting them cannot bound VRAM.
        let small = sized_point(1, Vec3::ZERO, 1024);
        let large = sized_point(2, Vec3::ZERO, 8192);
        let small_bytes = small.texture_bytes(BillboardTextureFormat::Bc7);
        let large_bytes = large.texture_bytes(BillboardTextureFormat::Bc7);
        assert_eq!(
            large_bytes,
            BillboardTextureFormat::Bc7.surface_bytes(8192, 8192)
        );
        // 8x side = 64x area (within sub-block tail mip padding).
        assert!(large_bytes > 63 * small_bytes && large_bytes <= 64 * small_bytes);
    }

    #[test]
    fn nearer_visible_candidate_replaces_farther_resident() {
        let view = SchedulingView {
            position: Vec3::ZERO,
            forward: Vec3::Z,
            lookahead_position: Vec3::ZERO,
        };
        let candidate = test_point(2, Vec3::Z * 5.0);
        let resident = LoadedBillboardRecord {
            visual: test_point(1, Vec3::Z * 100.0).visual(),
            resident_bytes: test_point(1, Vec3::Z * 100.0)
                .texture_bytes(BillboardTextureFormat::default()),
            point: test_point(1, Vec3::Z * 100.0),
            entity: Entity::PLACEHOLDER,
            texture_side: 64,
            texture_limit: 64,
            surface_assets: BillboardSurfaceAssets::default(),
        };

        let bounds = ViewBounds::default();
        let valuation = unit_valuation(view, &bounds);
        for bar in [DisplacementBar::ToStart, DisplacementBar::OnArrival(0)] {
            assert!(replacement_improves_cache(
                &candidate, &resident, valuation, bar
            ));
            assert!(!replacement_improves_cache(
                &resident.point,
                &resident,
                valuation,
                bar
            ));
        }
    }

    #[test]
    fn a_marginal_swap_is_not_started_but_is_taken_once_paid_for() {
        // A candidate slightly nearer than the resident is worth a little
        // more: not enough to spend a decode on, but enough to keep if its
        // decode has already landed.
        let view = stationary_view(Vec3::ZERO, Vec3::Z);
        let bounds = ViewBounds::default();
        let valuation = unit_valuation(view, &bounds);
        let candidate = test_point(2, Vec3::Z * 9.5);
        let resident = LoadedBillboardRecord {
            visual: test_point(1, Vec3::Z * 10.0).visual(),
            resident_bytes: test_point(1, Vec3::Z * 10.0)
                .texture_bytes(BillboardTextureFormat::default()),
            point: test_point(1, Vec3::Z * 10.0),
            entity: Entity::PLACEHOLDER,
            texture_side: 64,
            texture_limit: 0,
            surface_assets: BillboardSurfaceAssets::default(),
        };
        let ratio = valuation.of_point(&candidate) / valuation.of_point(&resident.point);
        assert!(ratio > 1.0 && ratio < BILLBOARD_REPLACEMENT_START_VALUE_RATIO);

        assert!(!replacement_improves_cache(
            &candidate,
            &resident,
            valuation,
            DisplacementBar::ToStart
        ));
        assert!(replacement_improves_cache(
            &candidate,
            &resident,
            valuation,
            DisplacementBar::OnArrival(0)
        ));
    }

    #[test]
    fn a_cell_bound_is_never_below_the_value_of_a_point_inside_it() {
        // The walk visits cells in order of this bound and stops at its
        // budget, so a bound below a point's real value could skip the
        // cell that matters most.
        let index = SpatialPendingIndex::new(vec![
            test_point(1, Vec3::splat(-8.0)),
            test_point(2, Vec3::splat(8.0)),
        ]);
        let bounds = ViewBounds::default();
        let mut rng = crate::load_sampling::Rng::new(11);
        let mut unit = || rng.next_unit();
        for _ in 0..400 {
            let position = Vec3::new(unit(), unit(), unit()) * 16.0 - 8.0;
            let forward = (Vec3::new(unit(), unit(), unit()) - 0.5).normalize_or(Vec3::Z);
            let lookahead = position + (Vec3::new(unit(), unit(), unit()) - 0.5) * 4.0;
            let view = SchedulingView {
                position,
                forward,
                lookahead_position: lookahead,
            };
            let valuation = Valuation {
                any_scored: true,
                ..unit_valuation(view, &bounds)
            };
            let cell = SpatialCell {
                x: (unit() * 8.0) as i32 - 4,
                y: (unit() * 8.0) as i32 - 4,
                z: (unit() * 8.0) as i32 - 4,
            };
            let bound = index.cell_value_bound(cell, valuation);
            let corner = Vec3::new(cell.x as f32, cell.y as f32, cell.z as f32) * index.cell_size;
            for _ in 0..20 {
                let inside = corner + Vec3::new(unit(), unit(), unit()) * index.cell_size;
                let mut point = test_point(0, inside);
                point.score = Some(1.0);
                let value = valuation.of_point(&point);
                assert!(
                    value <= bound * (1.0 + 1e-4),
                    "point worth {value} in a cell bounded at {bound}"
                );
            }
        }
    }

    #[test]
    fn a_cell_beyond_the_render_boundary_is_worth_nothing() {
        let index = SpatialPendingIndex::new(vec![test_point(1, Vec3::ZERO)]);
        let mut bounds = ViewBounds::default();
        bounds.radius = 10.0;
        let valuation = unit_valuation(stationary_view(Vec3::ZERO, Vec3::Z), &bounds);
        let beyond = index.cell_for(Vec3::Z * 30.0);
        let within = index.cell_for(Vec3::Z * 5.0);

        assert_eq!(index.cell_value_bound(beyond, valuation), 0.0);
        assert!(index.cell_value_bound(within, valuation) > 0.0);
    }

    #[test]
    fn a_resident_behind_the_camera_is_evicted_before_a_farther_one_ahead() {
        // The billboard you are looking at, even far off, is worth more than
        // one close behind you: the old eviction score had this backwards.
        let mut state = ImageLoadingState::new(Vec::new(), 0, 4, 0);
        for (image_id, position) in [(1usize, Vec3::NEG_Z * 3.0), (2, Vec3::Z * 6.0)] {
            state.loaded.insert(
                image_id,
                LoadedBillboardRecord {
                    visual: test_point(image_id, position).visual(),
                    resident_bytes: test_point(image_id, position)
                        .texture_bytes(state.texture_format),
                    point: test_point(image_id, position),
                    entity: Entity::PLACEHOLDER,
                    texture_side: 64,
                    texture_limit: 0,
                    surface_assets: BillboardSurfaceAssets::default(),
                },
            );
        }
        let bounds = ViewBounds::default();
        let view = stationary_view(Vec3::ZERO, Vec3::Z);

        assert_eq!(
            state.eviction_order(unit_valuation(view, &bounds)),
            vec![1, 2]
        );
    }

    #[test]
    fn a_full_cache_only_draws_candidates_that_could_displace_a_resident() {
        // One resident ahead fills the budget exactly. Behind the camera,
        // a candidate nearer than it is still worth less, so it can never
        // be admitted and must never take a worker; the candidates ahead
        // of the resident are the only draws.
        let resident = sized_point(1, Vec3::Z * 4.0, 512);
        let worth_less = sized_point(2, Vec3::NEG_Z * 2.0, 512);
        let worth_more = sized_point(3, Vec3::Z * 2.0, 512);
        let mut state = ImageLoadingState::new(vec![worth_less, worth_more], 0, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        state.loaded.insert(
            resident.image_id,
            LoadedBillboardRecord {
                visual: resident.visual(),
                resident_bytes: resident.texture_bytes(state.texture_format),
                point: resident,
                entity: Entity::PLACEHOLDER,
                texture_side: 512,
                texture_limit: 0,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );
        state.texture_budget_bytes = state.committed_texture_bytes();
        let bounds = ViewBounds::default();
        let valuation = unit_valuation(stationary_view(Vec3::ZERO, Vec3::Z), &bounds);

        for _ in 0..50 {
            let drawn = state.draw_load_candidates(valuation, 4);
            let ids = drawn.iter().map(|point| point.image_id).collect::<Vec<_>>();
            assert_eq!(ids, vec![3]);
            for point in drawn {
                state.pending.insert(point);
            }
        }
    }

    #[test]
    fn replacement_decode_does_not_evict_before_it_is_ready() {
        let mut state = ImageLoadingState::new(Vec::new(), 1, 2, 1024);
        let resident = test_point(1, Vec3::Z * 100.0);
        state.loaded.insert(
            resident.image_id,
            LoadedBillboardRecord {
                visual: resident.visual(),
                resident_bytes: resident.texture_bytes(state.texture_format),
                point: resident,
                entity: Entity::PLACEHOLDER,
                texture_side: 64,
                texture_limit: 64,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );
        state.in_flight.insert(
            2,
            InFlightLoad {
                point: test_point(2, Vec3::Z * 5.0),
                texture_limit: 64,
                cancel: CancelToken::new(),
                reserved_victims: Vec::new(),
            },
        );

        assert_eq!(state.loaded.len(), 1);
        assert!(!state.cache_over_limit());
        // The in-flight replacement is charged against the budget before it
        // lands, so a burst of scheduling cannot overshoot on arrival.
        assert_eq!(
            state.committed_texture_bytes(),
            2 * billboard_surface_bytes(
                UVec2::splat(BILLBOARD_UNKNOWN_SOURCE_SIDE),
                BillboardTextureFormat::default(),
            )
        );
    }

    /// Runs one `schedule_image_loads` pass with a `budget_mib` texture
    /// budget and `decode_slots` decode workers. With no camera, the view
    /// sits at the origin looking down +Z.
    fn schedule_once(
        state: ImageLoadingState,
        budget_mib: u32,
        decode_slots: usize,
    ) -> ImageLoadingState {
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let mut app = scheduler_app(state, budget_mib, decode_slots, pause_menu);
        app.update();
        app.world_mut()
            .remove_resource::<ImageLoadingState>()
            .expect("the loading state outlives the pass")
    }

    fn scheduler_app(
        state: ImageLoadingState,
        budget_mib: u32,
        decode_slots: usize,
        pause_menu: PauseMenuState,
    ) -> App {
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let mut app = App::new();
        app.insert_resource(state)
            .insert_resource(BillboardControls::new(budget_mib, 1024))
            .insert_resource(pause_menu)
            .insert_resource(NavigationSettings::new(4.0, 10.0))
            .insert_resource(ViewBounds::default())
            .insert_resource(BillboardTextureEncoding::default())
            .insert_resource(DecodeBudget::new(decode_slots))
            .init_resource::<VideoControlsState>()
            .insert_resource(MediaSettings::in_memory())
            .init_resource::<PlaybackSettings>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<PointCloud>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, schedule_tiered_billboard_loads);
        app
    }

    /// The benchmark blames the decode slots only for loads they kept waiting.
    #[test]
    fn the_scheduler_says_whether_decode_slots_limit_loading() {
        let slots_after_one_pass = |count: usize| {
            let points: Vec<_> = (0..count)
                .map(|id| sized_point(id, Vec3::new(id as f32 * 0.1, 0.0, 5.0), 256))
                .collect();
            let state = ImageLoadingState::new(points.clone(), 256 * 1024 * 1024, 8, 1024);
            let mut tiers = BillboardTierStore::default();
            tiers.rebuild_for_points(&points, false, |point| state.point_texture_bytes(point));
            let mut pause_menu = PauseMenuState::default();
            pause_menu.resume();
            let mut app = scheduler_app(state, 256, 8, pause_menu);
            app.insert_resource(tiers);
            let mut budget = app.world_mut().resource_mut::<DecodeBudget>();
            budget.update(count, 0, 0.0);
            assert_eq!(budget.slots, None, "the scheduler has not run");
            app.update();
            app.world().resource::<DecodeBudget>().slots.unwrap()
        };

        let one = slots_after_one_pass(1);
        assert_eq!((one.used, one.capacity, one.waiting), (1, 8, Some(0)));
        assert_eq!(one.limits_loading(), Some(false));
        let full = slots_after_one_pass(8);
        assert_eq!((full.used, full.capacity, full.waiting), (8, 8, Some(0)));
        assert_eq!(full.limits_loading(), Some(false));
        let too_many = slots_after_one_pass(20);
        assert_eq!(
            (too_many.used, too_many.capacity, too_many.waiting),
            (8, 8, Some(12))
        );
        assert_eq!(too_many.limits_loading(), Some(true));
    }

    #[test]
    fn catalog_loading_schedules_progressive_billboards_behind_the_menu() {
        let state = ImageLoadingState::new(
            vec![sized_point(1, Vec3::Z, 256)],
            256 * 1024 * 1024,
            1,
            1024,
        );
        let menu = PauseMenuState {
            paused: true,
            screen: PauseScreen::CatalogOptions,
            ..default()
        };
        let mut app = scheduler_app(state, 256, 1, menu);
        app.init_resource::<StartMenuState>();
        app.update();
        assert_eq!(
            app.world()
                .resource::<ImageLoadingState>()
                .in_flight_count(),
            0
        );

        app.world_mut().resource_mut::<StartMenuState>().loading = true;
        app.world_mut().resource_mut::<PauseMenuState>().screen = PauseScreen::Settings;
        app.update();
        assert_eq!(
            app.world()
                .resource::<ImageLoadingState>()
                .in_flight_count(),
            0
        );

        app.world_mut().resource_mut::<PauseMenuState>().screen = PauseScreen::CatalogOptions;
        app.update();
        assert_eq!(
            app.world()
                .resource::<ImageLoadingState>()
                .in_flight_count(),
            1
        );
    }

    fn resident_record(
        point: BillboardPoint,
        format: BillboardTextureFormat,
    ) -> LoadedBillboardRecord {
        LoadedBillboardRecord {
            visual: point.visual(),
            resident_bytes: point.texture_bytes(format),
            point,
            entity: Entity::PLACEHOLDER,
            texture_side: 512,
            texture_limit: 0,
            surface_assets: BillboardSurfaceAssets::default(),
        }
    }

    #[test]
    fn pending_demand_counts_only_replacements_inside_view_bounds() {
        let near = test_point(1, Vec3::Z);
        let far = test_point(2, Vec3::Z * 50.0);
        let mut state = ImageLoadingState::new(Vec::new(), 1024, 2, 0);
        for mut point in [near, far] {
            let mut record = resident_record(point.clone(), state.texture_format);
            point.media_rev += 1;
            record.point = point;
            state.loaded.insert(record.point.image_id, record);
        }
        let navigation = NavigationSettings::new(1.0, 1.0);
        let mut bounds = ViewBounds::default();
        bounds.radius = 10.0;
        assert_eq!(state.pending_demand(None, &navigation, &bounds), 1);
        bounds.radius = 100.0;
        assert_eq!(state.pending_demand(None, &navigation, &bounds), 2);
    }

    #[test]
    fn a_new_media_revision_reloads_the_texture_kept_under_the_same_key_and_path() {
        let mut point = test_point(1, Vec3::ZERO);
        point.point_key = Some("k1".into());
        let mut state = ImageLoadingState::new(Vec::new(), 512 * 1024 * 1024, 1, 0);
        state
            .loaded
            .insert(1, resident_record(point.clone(), state.texture_format));

        // The same revision keeps the resident texture.
        let retired = state.update_points(vec![point.clone()]).expect("kept");
        assert!(retired.is_empty());
        assert!(state.loaded.contains_key(&1));

        point.media_rev = 1;
        let retired = state
            .update_points(vec![point.clone()])
            .expect("reconciled");
        assert!(retired.is_empty());
        assert_eq!(state.loaded[&1].visual.media_rev, 0);
        assert_eq!(
            state
                .resident_replacements()
                .map(|point| point.image_id)
                .collect::<Vec<_>>(),
            [1]
        );

        let state = receive_decoded(state, Vec::new(), point, None);
        assert_eq!(state.loaded[&1].visual.media_rev, 1);
        assert!(state.resident_replacements().next().is_none());
    }

    #[test]
    fn a_failed_decode_retries_when_the_visual_revision_changes() {
        let mut point = test_point(1, Vec3::ZERO);
        let mut state = ImageLoadingState::new(Vec::new(), 1024, 1, 0);
        state.failed.insert(1, point.visual());
        state.update_points(vec![point.clone()]).unwrap();
        assert!(state.pending.is_empty());
        point.media_rev += 1;
        state.update_points(vec![point]).unwrap();
        assert!(state.failed.is_empty());
        assert_eq!(
            state.pending.slots.keys().copied().collect::<HashSet<_>>(),
            HashSet::from([1])
        );
    }

    #[test]
    fn items_without_a_picture_are_decodable_as_tiles_and_charged_a_tile() {
        let mut point = test_point(1, Vec3::ZERO);
        point.path = "".into();
        point.status = PointStatus::Failed;
        assert!(!point.is_decodable());
        let pdf_tile = crate::kind_tile::face_for(&spatial_api::ProjectionPoint {
            image_id: 1,
            point_key: None,
            path: "a.pdf".to_owned(),
            position: [0.0; 3],
            metric_position: None,
            group: None,
            width: None,
            height: None,
            media_type: "pdf".to_owned(),
            duration_seconds: None,
            coordinate_labels: [None, None, None],
            web: None,
            score: None,
            status: PointStatus::Ready,
            semantic_target_eligible: false,
            mutable_position: false,
            media_rev: 0,
            primary_rev: 0,
            caps: Vec::new(),
            face_path: None,
            face_label: None,
            score_detail: None,
            progress: None,
            position_provisional: false,
        })
        .expect("tile");
        let crate::kind_tile::TileFace::Kind { kind, .. } = pdf_tile else {
            panic!("expected Kind tile");
        };
        point.tile = Some(crate::kind_tile::TileFace::Kind {
            kind,
            label: "Report".into(),
        });
        assert!(point.is_decodable());
        point.is_query = true;
        assert!(!point.is_decodable());
    }

    #[test]
    fn placeholders_have_distinct_colors_and_promote_after_previously_failing() {
        let mut point = test_point(1, Vec3::ZERO);
        point.point_key = Some("point".into());
        let mut state = ImageLoadingState::new(vec![point.clone()], 16, 1, 0);
        state.failed.insert(point.image_id, point.visual());
        let saved_face_path = point.display_face_path.take();
        let mut colors = Vec::new();
        for status in [
            PointStatus::Unexplored,
            PointStatus::Queued,
            PointStatus::Generating,
            PointStatus::Failed,
            PointStatus::Unknown,
        ] {
            point.status = status;
            assert!(!point.is_decodable());
            assert!(state.update_points(vec![point.clone()]).unwrap().is_empty());
            assert!(state.pending.is_empty());
            let color = crate::scores::scored_point_color(&point, 1.0);
            assert!(!colors.contains(&color));
            colors.push(color);
        }
        point.display_face_path = saved_face_path;
        point.status = PointStatus::Generating;
        assert!(
            point.is_decodable(),
            "Generating with a live preview path must be decodable"
        );
        point.status = PointStatus::Ready;
        assert!(state.update_points(vec![point]).unwrap().is_empty());
        assert!(state.failed.is_empty());
        assert_eq!(
            state.pending.slots.keys().copied().collect::<HashSet<_>>(),
            HashSet::from([1])
        );
    }

    #[test]
    fn paused_yield_drains_decodes_and_evicts_only_the_requested_shortfall() {
        let mut app = App::new();
        let controls = BillboardControls::new(6144, 0);
        let pause_menu = PauseMenuState {
            paused: true,
            ..default()
        };
        app.insert_resource(ImageLoadingState::new(Vec::new(), 512 * 1024 * 1024, 2, 0))
            .insert_resource(controls)
            .insert_resource(pause_menu)
            .insert_resource(BillboardMesh(Handle::default()))
            .insert_resource(BillboardWorldSize(1.0))
            .insert_resource(NavigationSettings::new(4.0, 10.0))
            .insert_resource(DecodeBudget::new(2))
            .insert_resource(MediaSettings::in_memory())
            .init_resource::<ViewBounds>()
            .init_resource::<BillboardTextureEncoding>()
            .init_resource::<VideoControlsState>()
            .init_resource::<PlaybackSettings>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<PointCloud>()
            .init_resource::<BillboardTierStore>()
            .add_systems(
                Update,
                (schedule_tiered_billboard_loads, receive_image_loads).chain(),
            );
        let point = sized_point(1, Vec3::Z, 256);
        let sibling = sized_point(2, Vec3::Z * 3.0, 256);
        let (first, _) = make_test_resident(app.world_mut(), point.clone());
        let (second, _) = make_test_resident(app.world_mut(), sibling);
        let incoming = test_point(3, Vec3::Z * 4.0);
        let cancel = CancelToken::new();
        let staged = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        let staged_id = staged.id();
        let staged_material = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());
        let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
        state.in_flight.insert(
            3,
            InFlightLoad {
                point: incoming.clone(),
                texture_limit: 0,
                cancel: cancel.clone(),
                reserved_victims: vec![1],
            },
        );
        state.completed.push(ImageLoadResult {
            point: incoming,
            texture_limit: 0,
            cancel: cancel.clone(),
            encode_tally: SurfaceEncodeTally::default(),
            encode_tally_counted: false,
            result: Err(LoadError::Stopped("Cancelled")),
            uploaded_surface: Some(UploadedBillboardSurface {
                layout: BillboardSurfaceLayout {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                },
                texture_handle: staged,
                material_handle: staged_material,
                bytes: 0,
            }),
            used_fallback: false,
            base_tile: None,
        });
        let single = point.texture_bytes(state.texture_format);
        state.set_session_gpu_policy(single, true);
        assert!(cancel.is_cancelled());
        assert!(!state.yield_complete());
        app.update();

        let state = app.world().resource::<ImageLoadingState>();
        assert!(state.yield_complete());
        assert_eq!(state.in_flight_count(), 0);
        assert_eq!(state.loaded.len(), 1);
        assert_eq!(state.committed_texture_bytes(), single);
        assert!(state.pending.slots.contains_key(&3));
        assert!(!app.world().resource::<Assets<Image>>().contains(staged_id));
        assert_eq!(
            [first, second]
                .into_iter()
                .filter(|&e| app.world().get_entity(e).is_ok())
                .count(),
            1
        );

        app.world_mut()
            .resource_mut::<ImageLoadingState>()
            .set_session_gpu_policy(0, true);
        app.update();
        let state = app.world().resource::<ImageLoadingState>();
        assert!(state.yield_complete());
        assert_eq!(state.loaded.len(), 0);
        assert_eq!(state.texture_budget_bytes, 0);

        app.world_mut()
            .resource_mut::<ImageLoadingState>()
            .set_session_gpu_policy(512 * 1024 * 1024, false);
        app.update();
        assert_eq!(
            app.world()
                .resource::<ImageLoadingState>()
                .texture_budget_bytes,
            512 * 1024 * 1024
        );
    }

    #[test]
    fn non_decodable_markers_never_enter_the_pending_index() {
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::new);
        let image = test_point(1, Vec3::ZERO);
        let mut query = test_point(2, Vec3::ONE);
        query.is_query = true;
        query.score = Some(1.0);
        let mut empty = test_point(3, Vec3::Z);
        empty.path = "".into();
        empty.display_face_path = None;
        let points = vec![image, query.clone(), empty.clone()];

        let mut index = SpatialPendingIndex::new(points.clone());
        index.insert(query.clone());
        index.insert(empty.clone());
        assert_eq!(
            index.slots.keys().copied().collect::<HashSet<_>>(),
            HashSet::from([1])
        );

        let mut state = ImageLoadingState::new(points.clone(), 16, 1, 0);
        assert_ne!(state.scored_points, 0);
        assert_eq!(
            state.pending.slots.keys().copied().collect::<HashSet<_>>(),
            HashSet::from([1])
        );
        assert!(state
            .update_points(vec![query.clone(), empty.clone()])
            .unwrap()
            .is_empty());
        assert_ne!(state.scored_points, 0);
        state.return_to_pending(query.clone());
        state.return_to_pending(empty);
        assert!(state.pending.slots.is_empty());
        state.reset_with_pending(PreparedPendingIndex::new(points), 16, 1, 0);
        assert_ne!(state.scored_points, 0);
        assert_eq!(
            state.pending.slots.keys().copied().collect::<HashSet<_>>(),
            HashSet::from([1])
        );
        state.reset_with_pending(PreparedPendingIndex::new(Vec::new()), 16, 1, 0);
        assert_eq!(state.scored_points, 0);
    }

    #[test]
    fn score_valuation_agrees_across_cache_decisions_and_stays_within_cell_bound() {
        let bounds = ViewBounds::default();
        let mut valuation = unit_valuation(stationary_view(Vec3::ZERO, Vec3::X), &bounds);
        let mut highest = sized_point(1, Vec3::X, 512);
        highest.score = Some(1.0);
        let mut middle = sized_point(2, Vec3::X, 512);
        middle.score = Some(0.5);
        let plain = sized_point(3, Vec3::X, 512);
        assert_eq!(valuation.of_point(&highest), valuation.of_point(&plain));
        valuation.any_scored = true;
        assert_eq!(
            valuation.of_point(&highest),
            valuation.of_point(&plain) * 16.0
        );
        assert_eq!(
            valuation.of_point(&middle),
            valuation.of_point(&plain) * 8.5
        );

        let mut state = ImageLoadingState::new(vec![highest.clone()], 0, 1, 0);
        state.texture_budget_bytes = middle.texture_bytes(state.texture_format) * 2;
        state
            .loaded
            .insert(2, resident_record(middle.clone(), state.texture_format));
        state
            .loaded
            .insert(3, resident_record(plain.clone(), state.texture_format));
        let cell = state.pending.cell_for(highest.position);
        let bound = state.pending.cell_value_bound(cell, valuation);
        assert!(bound >= valuation.of_point(&highest));
        assert!(
            state.pending.cell_value_bound(
                cell,
                Valuation {
                    any_scored: false,
                    ..valuation
                }
            ) < valuation.of_point(&highest)
        );

        let gate = state.admission_gate(valuation);
        assert!(gate.admits(&highest, valuation.of_point(&highest)));
        assert!(!gate.admits(&plain, valuation.of_point(&plain)));
        let order = state.eviction_order(valuation);
        assert_eq!(order, vec![3, 2]);
        assert_eq!(
            state.replacement_victims(&highest, valuation, &order, DisplacementBar::ToStart),
            Some(vec![3])
        );
        assert_eq!(state.draw_load_candidates(valuation, 1)[0].image_id, 1);
    }

    #[test]
    fn score_only_updates_keep_resident_surfaces_and_refresh_rims_and_dimming() {
        use crate::scores::{sync_score_rims, ScoreRim, ScoreRimAssets};
        use spatial_viewer_ui::ScoreHudState;

        let mut app = App::new();
        let mut controls = BillboardControls::new(64, 0);
        controls.score_strength = 1.0;
        app.insert_resource(controls)
            .insert_resource(BillboardWorldSize(2.0))
            .init_resource::<ScoreHudState>()
            .init_resource::<ScoreRimAssets>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_systems(Update, sync_score_rims);

        let mut first = test_point(1, Vec3::ZERO);
        first.source_size = Some(UVec2::new(64, 32));
        let mut second = test_point(2, Vec3::ONE);
        let mut state = ImageLoadingState::new(vec![first.clone(), second.clone()], 1024, 1, 0);
        let world = app.world_mut();
        let mut billboards = Vec::new();
        for point in [&first, &second] {
            let texture = world.resource_mut::<Assets<Image>>().add(Image::default());
            let material = world
                .resource_mut::<Assets<StandardMaterial>>()
                .add(StandardMaterial {
                    base_color_texture: Some(texture.clone()),
                    ..default()
                });
            let surface = world.spawn_empty().id();
            let surface_assets = BillboardSurfaceAssets {
                entity: Some(surface),
                texture_handle: Some(texture.clone()),
                material_handle: Some(material.clone()),
            };
            let entity = world
                .spawn(MediaBillboard {
                    image_id: point.image_id,
                    point_key: point.point_key.clone(),
                    primary_rev: point.primary_rev,
                    settings_key: point.settings_key(),
                    path: point.path.clone(),
                    source_size: point.source_size,
                    is_video: false,
                    duration_seconds: None,
                    texture_side: 64,
                    surface_assets: surface_assets.clone(),
                })
                .add_child(surface)
                .id();
            state.loaded.insert(
                point.image_id,
                LoadedBillboardRecord {
                    entity,
                    surface_assets,
                    ..resident_record(point.clone(), state.texture_format)
                },
            );
            billboards.push((entity, surface, texture, material));
        }
        world.insert_resource(state);
        app.update();
        let mut rims = app
            .world_mut()
            .query_filtered::<(Entity, &ChildOf), With<ScoreRim>>();
        assert!(rims.iter(app.world()).next().is_none());

        first.score = Some(0.5);
        let world = app.world_mut();
        world.resource_mut::<ScoreHudState>().has_scores = true;
        assert!(world
            .resource_mut::<ImageLoadingState>()
            .update_points(vec![first.clone(), second.clone()])
            .unwrap()
            .is_empty());
        app.update();
        let (rim_entity, parent) = rims.single(app.world()).expect("score rim");
        assert_eq!(parent.parent(), billboards[0].0);
        let rim_transform = app.world().get::<Transform>(rim_entity).unwrap();
        assert_eq!(
            rim_transform.scale.y,
            1.0 + 2.0 * crate::manual_spacing::HIGHLIGHT_RIM_FRACTION * 0.8
        );
        assert!(
            rim_transform.translation.z
                < -2.0 * crate::manual_spacing::HIGHLIGHT_BEHIND_OFFSET_FACTOR
        );

        let brightness = |world: &World, index: usize| {
            world
                .resource::<Assets<StandardMaterial>>()
                .get(&billboards[index].3)
                .unwrap()
                .base_color
        };
        assert_eq!(brightness(app.world(), 0), Color::WHITE);
        assert!((brightness(app.world(), 1).to_linear().red - 0.35).abs() < 1e-6);

        second.score = first.score;
        app.world_mut()
            .resource_mut::<ImageLoadingState>()
            .update_points(vec![first.clone(), second.clone()])
            .unwrap();
        app.update();
        let world = app.world();
        let material_handles = rims
            .iter(world)
            .map(|(entity, _)| {
                world
                    .get::<MeshMaterial3d<StandardMaterial>>(entity)
                    .unwrap()
                    .0
                    .id()
            })
            .collect::<Vec<_>>();
        assert_eq!(material_handles.len(), 2);
        assert_eq!(material_handles[0], material_handles[1]);
        assert_eq!(brightness(world, 1), Color::WHITE);

        app.world_mut()
            .resource_mut::<BillboardControls>()
            .score_strength = 0.0;
        app.update();
        assert!(rims.iter(app.world()).next().is_none());
        assert_eq!(brightness(app.world(), 1), Color::WHITE);
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .score_strength = 1.0;
        app.update();
        assert_eq!(rims.iter(app.world()).count(), 2);

        first.score = None;
        second.score = None;
        let world = app.world_mut();
        world.resource_mut::<ScoreHudState>().has_scores = false;
        world
            .resource_mut::<ImageLoadingState>()
            .update_points(vec![first, second])
            .unwrap();
        app.update();
        let world = app.world();
        assert!(rims.iter(world).next().is_none());
        let state = world.resource::<ImageLoadingState>();
        for (index, (entity, surface, texture, material)) in billboards.iter().enumerate() {
            let record = &state.loaded[&(index + 1)];
            assert_eq!(record.point.score, None);
            assert_eq!(record.entity, *entity);
            assert_eq!(record.surface_assets.entity, Some(*surface));
            assert_eq!(record.surface_assets.texture_handle.as_ref(), Some(texture));
            assert_eq!(
                record.surface_assets.material_handle.as_ref(),
                Some(material)
            );
            assert_eq!(brightness(world, index), Color::WHITE);
        }
    }

    #[test]
    fn a_full_cache_runs_several_replacements_at_once_on_disjoint_residents() {
        // Two mipmapped 512px RGBA8 residents (~1.33 MiB each = ~2.67 MiB) fill
        // a 3 MiB budget (slack < 1.33 MiB), and two nearer candidates each
        // need one of them gone. Both decodes start in the same pass, each
        // reserving a different resident, and both residents stay on screen
        // until their replacements land.
        let mut state = ImageLoadingState::new(
            vec![
                sized_point(11, Vec3::Z * 2.0, 512),
                sized_point(12, Vec3::Z * 3.0, 512),
            ],
            0,
            4,
            1024,
        );
        for (image_id, distance) in [(1usize, 40.0f32), (2, 50.0)] {
            state.loaded.insert(
                image_id,
                resident_record(
                    sized_point(image_id, Vec3::Z * distance, 512),
                    state.texture_format,
                ),
            );
        }

        let state = schedule_once(state, 3, 4);

        assert!(state.in_flight.contains_key(&11));
        assert!(state.in_flight.contains_key(&12));
        assert_eq!(
            state.loaded.len(),
            2,
            "no resident leaves before its replacement lands"
        );
        let mut reserved = state
            .in_flight
            .values()
            .flat_map(|load| load.reserved_victims.clone())
            .collect::<Vec<_>>();
        reserved.sort();
        assert_eq!(reserved, vec![1, 2]);
        assert!(state.committed_texture_bytes() <= state.texture_budget_bytes);
        assert!(!state.cache_over_limit());
    }

    #[test]
    fn a_reserved_resident_is_neither_double_booked_nor_evicted_early() {
        // Resident 1 is reserved by in-flight load 9, which credits its room
        // to the budget: the cache is exactly full, not over. A third
        // candidate must not count on resident 1's room as well, and with
        // no other resident it cannot be admitted.
        let mut state = ImageLoadingState::new(Vec::new(), 0, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        state.loaded.insert(
            1,
            resident_record(sized_point(1, Vec3::Z * 40.0, 512), state.texture_format),
        );
        state.in_flight.insert(
            9,
            InFlightLoad {
                point: sized_point(9, Vec3::Z * 2.0, 512),
                texture_limit: 0,
                cancel: CancelToken::new(),
                reserved_victims: vec![1],
            },
        );
        state.texture_budget_bytes =
            sized_point(0, Vec3::ZERO, 512).texture_bytes(BillboardTextureFormat::Bc7);

        assert_eq!(state.committed_texture_bytes(), state.texture_budget_bytes);
        assert!(!state.cache_over_limit());
        let bounds = ViewBounds::default();
        let valuation = unit_valuation(stationary_view(Vec3::ZERO, Vec3::Z), &bounds);
        let order = state.eviction_order(valuation);
        assert_eq!(
            state.replacement_victims(
                &sized_point(10, Vec3::Z * 3.0, 512),
                valuation,
                &order,
                DisplacementBar::OnArrival(state.texture_budget_bytes)
            ),
            None
        );
    }

    #[test]
    fn full_cache_schedules_nearer_candidate_without_evicting_resident() {
        // Mipmapped 512px RGBA8 (~1.33 MiB) fills the 2 MiB budget with slack
        // smaller than a second image, so the candidate fits only in its place.
        let resident = sized_point(1, Vec3::Z * 100.0, 512);
        let candidate = sized_point(2, Vec3::Z * 5.0, 512);
        let mut state = ImageLoadingState::new(vec![candidate], 2, 2, 1024);
        state.loaded.insert(
            resident.image_id,
            LoadedBillboardRecord {
                visual: resident.visual(),
                resident_bytes: resident.texture_bytes(state.texture_format),
                point: resident,
                entity: Entity::PLACEHOLDER,
                texture_side: 64,
                texture_limit: 64,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );
        let state = schedule_once(state, 2, 2);
        assert!(state.in_flight.contains_key(&2));
        assert!(state.loaded.contains_key(&1));
        assert_eq!(state.loaded.len(), 1);
    }

    /// Makes `residents` resident, hands `point` to the receiving system as a
    /// finished decode the way a worker would, then runs one receive pass.
    /// With no camera, the scheduling view sits at the origin looking down
    /// +Z.
    fn receive_decoded(
        mut state: ImageLoadingState,
        residents: Vec<BillboardPoint>,
        point: BillboardPoint,
        decoded_size: Option<UVec2>,
    ) -> ImageLoadingState {
        let mut app = App::new();
        if let Some(record) = state.loaded.get_mut(&point.image_id) {
            record.entity = app.world_mut().spawn_empty().id();
        }
        // Eviction despawns a resident's entity, so each needs a real one.
        for resident in residents {
            let side = resident.source_size.map_or(0, |size| size.max_element());
            state.loaded.insert(
                resident.image_id,
                LoadedBillboardRecord {
                    visual: resident.visual(),
                    resident_bytes: resident.texture_bytes(state.texture_format),
                    point: resident,
                    entity: app.world_mut().spawn_empty().id(),
                    texture_side: side,
                    texture_limit: 0,
                    surface_assets: BillboardSurfaceAssets::default(),
                },
            );
        }
        let size = decoded_size
            .or(point.source_size)
            .unwrap_or(UVec2::splat(BILLBOARD_UNKNOWN_SOURCE_SIDE));
        let side = size.max_element();
        let surface = crate::media_decode::BillboardSurface {
            x: 0,
            y: 0,
            width: size.x,
            height: size.y,
            mip_level_count: hero_mip_level_count(size.x, size.y),
            pixels: vec![0; billboard_surface_bytes(size, state.texture_format)],
            format: state.texture_format,
        };
        let cancel = CancelToken::new();
        state.in_flight.insert(
            point.image_id,
            InFlightLoad {
                point: point.clone(),
                texture_limit: 0,
                cancel: cancel.clone(),
                reserved_victims: Vec::new(),
            },
        );
        state.completed.push(ImageLoadResult {
            point,
            texture_limit: 0,
            encode_tally: SurfaceEncodeTally::default(),
            encode_tally_counted: false,
            result: Ok(DecodedBillboardImage {
                video_source_size: None,
                side,
                surface: Some(surface),
                encode_tally: SurfaceEncodeTally::default(),
            }),
            cancel,
            uploaded_surface: None,
            used_fallback: false,
            base_tile: None,
        });
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();

        app.insert_resource(state)
            .insert_resource(pause_menu)
            .insert_resource(BillboardMesh(Handle::default()))
            .insert_resource(BillboardWorldSize(1.0))
            .insert_resource(NavigationSettings::new(4.0, 10.0))
            .insert_resource(ViewBounds::default())
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<PointCloud>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, receive_image_loads);
        app.update();
        app.world_mut()
            .remove_resource::<ImageLoadingState>()
            .expect("the loading state outlives the pass")
    }

    #[test]
    fn an_unprobed_resident_is_charged_for_its_uploaded_bytes() {
        let mut state = ImageLoadingState::new(Vec::new(), 16 * 1024 * 1024, 1, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        let point = test_point(1, Vec3::Z);
        let reservation = point.texture_bytes(state.texture_format);
        let decoded_size = UVec2::new(2048, 1536);

        let state = receive_decoded(state, Vec::new(), point, Some(decoded_size));

        assert_eq!(
            reservation,
            billboard_surface_bytes(
                UVec2::splat(BILLBOARD_UNKNOWN_SOURCE_SIDE),
                BillboardTextureFormat::Bc7,
            )
        );
        let expected_bytes = billboard_surface_bytes(decoded_size, BillboardTextureFormat::Bc7);
        assert_ne!(reservation, expected_bytes);
        assert_eq!(state.loaded[&1].point.source_size, None);
        assert_eq!(state.committed_texture_bytes(), expected_bytes);
        assert_eq!(state.decode_backlog(), 0);
    }

    #[test]
    fn decode_backlog_settles_to_zero_when_catalog_exceeds_budget() {
        let near_a = sized_point(1, Vec3::NEG_Z * 2.0, 512);
        let near_b = sized_point(2, Vec3::NEG_Z * 2.0, 512);
        let far_a = sized_point(3, Vec3::NEG_Z * 20.0, 512);
        let far_b = sized_point(4, Vec3::NEG_Z * 20.0, 512);
        let tile = near_a.texture_bytes(BillboardTextureFormat::Bc7);
        // Budget fits two 512px tiles with slack smaller than a third tile.
        let budget = tile * 2 + tile / 2;
        let mut state = ImageLoadingState::new(vec![far_a, far_b], budget, 2, 1024);
        state.texture_format = BillboardTextureFormat::Bc7;
        assert_eq!(state.decode_backlog(), 2);

        state = receive_decoded(state, Vec::new(), near_a, Some(UVec2::splat(512)));
        state = receive_decoded(state, Vec::new(), near_b, Some(UVec2::splat(512)));
        assert!(state.committed_texture_bytes() < state.effective_texture_budget_bytes());

        // Far pending candidates cannot fit in remaining slack and cannot beat
        // the near residents' displacement bar, so three consecutive rejected
        // scheduling passes mark pending inadmissible without flickering on a
        // single unlucky weighted sample.
        state.effective_budget_override = Some(budget);
        let mut menu = PauseMenuState::default();
        menu.resume();
        let mut app = scheduler_app(state, 1, 2, menu);
        for _ in 0..3 {
            app.update();
        }
        let state = app.world().resource::<ImageLoadingState>();
        assert_eq!(state.in_flight.len(), 0);
        assert_eq!(state.pending.len(), 2);
        assert_eq!(state.decode_backlog(), 0);

        // Exact-full budget also reports zero backlog without a scheduler pass.
        let mut full =
            ImageLoadingState::new(vec![sized_point(5, Vec3::NEG_Z * 20.0, 512)], tile, 1, 1024);
        full.texture_format = BillboardTextureFormat::Bc7;
        full = receive_decoded(
            full,
            Vec::new(),
            sized_point(6, Vec3::NEG_Z * 2.0, 512),
            Some(UVec2::splat(512)),
        );
        assert_eq!(full.decode_backlog(), 0);
    }

    #[test]
    fn an_arrival_evicts_as_many_worse_residents_as_it_needs_room_for() {
        // Four mipmapped 512px BC7 residents fill the budget. A nearer 1024px
        // image needs all four gone, and is better placed than each of them.
        let budget = 4 * BillboardTextureFormat::Bc7.surface_bytes(512, 512);
        let mut state = ImageLoadingState::new(Vec::new(), budget, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        let residents = [(1usize, 100.0f32), (2, 110.0), (3, 120.0), (4, 130.0)]
            .map(|(image_id, distance)| sized_point(image_id, Vec3::Z * distance, 512))
            .to_vec();

        let state = receive_decoded(state, residents, sized_point(9, Vec3::Z * 5.0, 1024), None);

        assert!(
            state.loaded.contains_key(&9),
            "the arrival must land once enough worse residents make room"
        );
        assert_eq!(state.loaded.len(), 1);
        assert!(state.committed_texture_bytes() <= state.texture_budget_bytes);
        assert_eq!(state.cache_churn.evicted_for_arrivals, 4);
        assert_eq!(state.cache_churn.discarded_decodes, 0);
    }

    #[test]
    fn an_arrival_that_cannot_make_room_evicts_nothing() {
        // Making room for the 1024px arrival would mean evicting the 512px
        // resident in front of it too. It cannot displace a better-placed
        // image, so it is dropped — and the farther resident, which alone
        // could never have made room, must not be evicted on the way.
        let mut state = ImageLoadingState::new(Vec::new(), 1024 * 1024, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        let residents = vec![
            sized_point(1, Vec3::Z * 3.0, 512),
            sized_point(2, Vec3::Z * 100.0, 512),
        ];

        let state = receive_decoded(state, residents, sized_point(9, Vec3::Z * 5.0, 1024), None);

        assert!(!state.loaded.contains_key(&9));
        assert!(state.loaded.contains_key(&1));
        assert!(
            state.loaded.contains_key(&2),
            "a resident evicted for an arrival that is then dropped is pure churn"
        );
        assert_eq!(state.cache_churn.evictions(), 0);
        assert_eq!(state.cache_churn.discarded_decodes, 1);
        assert!(
            state.pending.slots.contains_key(&9),
            "a dropped arrival stays schedulable"
        );
    }

    #[test]
    fn upload_budget_allows_one_oversized_texture_but_not_a_burst() {
        assert!(upload_fits_frame_budget(
            0,
            0,
            BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME * 2
        ));
        assert!(!upload_fits_frame_budget(
            1,
            BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME,
            1
        ));
    }

    #[test]
    fn points_behind_the_camera_keep_a_small_but_real_weight() {
        let view = stationary_view(Vec3::ZERO, Vec3::Z);
        let bounds = ViewBounds::default();
        let reference_distance = 10.0;

        // The old scheduler deferred everything behind the camera outside a
        // fixed buffer radius. The sampler instead down-weights it: a
        // turn-around still finds a warm cache, and distance decides the odds
        // rather than a hard radius.
        let just_behind =
            candidate_value(Vec3::NEG_Z * 20.0, 1.0, view, &bounds, reference_distance);
        let far_behind =
            candidate_value(Vec3::NEG_Z * 250.0, 1.0, view, &bounds, reference_distance);
        let ahead = candidate_value(Vec3::Z * 20.0, 1.0, view, &bounds, reference_distance);

        assert!(ahead > just_behind);
        assert!(just_behind > far_behind);
        assert!(far_behind > 0.0, "nothing renderable is excluded outright");
    }

    #[test]
    fn camera_snapshot_ignores_sub_threshold_motion() {
        let previous = BillboardFacingSnapshot {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            axis: BillboardFacingAxis::Y,
        };
        let current = BillboardFacingSnapshot {
            position: Vec3::new(0.01, 0.0, 0.0),
            rotation: Quat::IDENTITY,
            axis: BillboardFacingAxis::Y,
        };

        assert!(!billboard_facing_snapshot_changed(previous, current));
    }

    #[test]
    fn camera_snapshot_tracks_axis_changes() {
        let previous = BillboardFacingSnapshot {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            axis: BillboardFacingAxis::Y,
        };
        let current = BillboardFacingSnapshot {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            axis: BillboardFacingAxis::Z,
        };

        assert!(billboard_facing_snapshot_changed(previous, current));
    }

    #[test]
    fn default_billboard_axis_is_all() {
        assert_eq!(
            BillboardFacingSettings::default().axis,
            BillboardFacingAxis::All
        );
    }

    #[test]
    fn billboard_update_guard_rejects_behind_camera() {
        assert!(!billboard_should_update(
            Vec3::ZERO,
            Vec3::Z,
            Vec3::NEG_Z,
            100.0,
        ));
    }

    #[test]
    fn billboard_update_guard_rejects_far_billboard() {
        assert!(!billboard_should_update(
            Vec3::ZERO,
            Vec3::Z,
            Vec3::Z * 20.0,
            100.0,
        ));
    }

    #[test]
    fn billboard_update_guard_accepts_near_billboard_in_front() {
        assert!(billboard_should_update(
            Vec3::ZERO,
            Vec3::Z,
            Vec3::Z * 5.0,
            100.0,
        ));
    }

    #[test]
    fn face_billboards_system_runs_without_query_conflicts() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(BillboardFacingSettings::default());
        app.insert_resource(NavigationSettings::new(4.0, 10.0));
        app.insert_resource(PauseMenuState::default());
        app.insert_resource(BillboardStats::default());
        app.add_systems(Update, face_billboards_to_camera);

        app.update();
    }

    #[test]
    fn billboard_rotation_around_y_preserves_vertical_axis() {
        let rotation = billboard_rotation(
            Vec3::new(1.0, 1.0, 1.0).normalize(),
            Vec3::Z,
            Vec3::Y,
            BillboardFacingAxis::Y,
        );

        assert_vec3_close(rotation.mul_vec3(Vec3::Y), Vec3::Y);
    }

    #[test]
    fn billboard_rotation_preserves_selected_axis_as_image_up() {
        for (axis, expected_up) in [
            (BillboardFacingAxis::X, Vec3::X),
            (BillboardFacingAxis::Y, Vec3::Y),
            (BillboardFacingAxis::Z, Vec3::Z),
        ] {
            let rotation =
                billboard_rotation(Vec3::new(1.0, 1.0, 1.0).normalize(), Vec3::Z, Vec3::Y, axis);

            assert_vec3_close(rotation.mul_vec3(Vec3::Y), expected_up);
        }
    }

    #[test]
    fn billboard_rotation_tracks_projected_camera_direction_for_each_axis() {
        for (axis, to_camera) in [
            (BillboardFacingAxis::X, Vec3::new(0.0, 1.0, 1.0)),
            (BillboardFacingAxis::Y, Vec3::new(1.0, 0.0, 1.0)),
            (BillboardFacingAxis::Z, Vec3::new(1.0, 1.0, 0.0)),
        ] {
            let axis_vector = axis_vector(axis);
            let expected_normal =
                (to_camera - axis_vector * to_camera.dot(axis_vector)).normalize();
            let rotation = billboard_rotation(to_camera.normalize(), Vec3::Z, Vec3::Y, axis);

            assert_vec3_close(rotation.mul_vec3(Vec3::Z), expected_normal);
        }
    }

    #[test]
    fn all_axes_billboard_rotation_points_normal_to_viewport() {
        let viewport_normal = Vec3::new(0.3, -0.2, 1.0).normalize();

        let rotation =
            billboard_rotation(Vec3::X, viewport_normal, Vec3::Y, BillboardFacingAxis::All);

        assert_vec3_close(rotation.mul_vec3(Vec3::Z), viewport_normal);
    }

    fn assert_vec3_close(actual: Vec3, expected: Vec3) {
        let delta = actual - expected;
        assert!(
            delta.length() < 0.0001,
            "actual {actual:?} was not close to expected {expected:?}"
        );
    }

    #[test]
    fn content_half_extents_follow_the_letterboxed_source_aspect() {
        let billboard = |source_size| MediaBillboard {
            image_id: 0,
            point_key: None,
            primary_rev: 0,
            settings_key: "video.mp4".into(),
            path: "video.mp4".into(),
            is_video: true,
            duration_seconds: None,
            source_size,
            texture_side: 64,
            surface_assets: BillboardSurfaceAssets::default(),
        };
        let landscape = billboard(Some(UVec2::new(1920, 1080))).content_half_extents(2.0);
        assert!((landscape - Vec2::new(1.0, 0.5625)).length() < 1e-5);
        let portrait = billboard(Some(UVec2::new(500, 1000))).content_half_extents(2.0);
        assert!((portrait - Vec2::new(0.5, 1.0)).length() < 1e-5);
        assert_eq!(billboard(None).content_half_extents(2.0), Vec2::ONE);
    }

    #[test]
    fn patch_point_metadata_does_not_requeue_in_flight_or_failed_points() {
        let mut state = ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 4, 0);
        let inflight_before = test_point(1, Vec3::Z * 10.0);
        let mut inflight_after = inflight_before.clone();
        inflight_after.source_size = Some(UVec2::new(2048, 2048));
        state.in_flight.insert(
            1,
            InFlightLoad {
                point: inflight_before.clone(),
                texture_limit: 0,
                cancel: CancelToken::new(),
                reserved_victims: Vec::new(),
            },
        );

        let failed_before = test_point(2, Vec3::Z * 20.0);
        let mut failed_after = failed_before.clone();
        failed_after.source_size = Some(UVec2::new(1024, 1024));
        state.failed.insert(2, failed_before.visual());

        assert!(state
            .patch_point_metadata(&inflight_before, &inflight_after)
            .is_none());
        assert!(state
            .patch_point_metadata(&failed_before, &failed_after)
            .is_none());
        assert!(
            !state.pending.slots.contains_key(&1),
            "in-flight point must not be duplicated into pending on a probe update"
        );
        assert_eq!(
            state.in_flight[&1].point.source_size,
            Some(UVec2::new(2048, 2048))
        );
        assert!(
            !state.pending.slots.contains_key(&2),
            "failed point with unchanged visual must stay out of pending"
        );
    }

    #[test]
    fn small_replacement_reserving_large_victim_creates_no_phantom_free_room() {
        let mut state = ImageLoadingState::new(Vec::new(), 0, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        let large_resident = sized_point(1, Vec3::Z * 100.0, 3072);
        let resident_bytes = large_resident.texture_bytes(BillboardTextureFormat::Bc7);
        state.loaded.insert(
            1,
            resident_record(large_resident, BillboardTextureFormat::Bc7),
        );
        state.texture_budget_bytes = resident_bytes;
        state.in_flight.insert(
            2,
            InFlightLoad {
                point: sized_point(2, Vec3::Z * 5.0, 512),
                texture_limit: 0,
                cancel: CancelToken::new(),
                reserved_victims: vec![1],
            },
        );

        assert_eq!(
            state.committed_texture_bytes(),
            resident_bytes,
            "reserving a larger victim must never reduce committed bytes below resident bytes"
        );
    }

    #[test]
    fn capped_max_texture_side_bounds_scheduled_byte_reservations() {
        let mut state = ImageLoadingState::new(Vec::new(), 2 * 1024 * 1024, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        state.max_texture_side = 1024;
        let large = sized_point(1, Vec3::Z * 5.0, 3072);
        assert_eq!(
            state.point_texture_bytes(&large),
            BillboardTextureFormat::Bc7.surface_bytes(1024, 1024)
        );
        assert!(!state.cache_is_full_for(&large));
    }

    #[test]
    fn discarded_unprobed_decode_remembers_observed_bytes_to_stop_retry_loops() {
        // Budget fits one mipmapped 1024px BC7 resident + 512 KiB slack; an
        // unprobed candidate further away decodes to 3072px, fails arrival
        // replacement, and is returned to pending with its true mipmapped
        // cost remembered so it is not re-admitted as a provisional 2048px tile.
        let near = sized_point(1, Vec3::Z * 2.0, 1024);
        let far_unprobed = test_point(2, Vec3::Z * 20.0);
        let budget = BillboardTextureFormat::Bc7.surface_bytes(1024, 1024) + 512 * 1024;
        let mut state = ImageLoadingState::new(Vec::new(), budget, 2, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        let state = receive_decoded(
            state,
            vec![near],
            far_unprobed.clone(),
            Some(UVec2::splat(3072)),
        );
        assert_eq!(state.cache_churn.discarded_decodes, 1);
        assert_eq!(
            state.point_texture_bytes(&far_unprobed),
            billboard_surface_bytes(UVec2::splat(3072), BillboardTextureFormat::Bc7)
        );
        let bounds = ViewBounds::default();
        let valuation = unit_valuation(stationary_view(Vec3::ZERO, Vec3::Z), &bounds);
        let mut state = state;
        assert!(
            state.draw_load_candidates(valuation, 2).is_empty(),
            "observed oversized unprobed candidate must not be immediately re-drawn"
        );
    }

    #[test]
    fn small_admissible_image_beyond_192_blocked_cells_is_not_starved() {
        // Place 300 large blocked pending images across > 250 distinct fine
        // cells closer than a small admissible image that fits in remaining
        // free room and clears `slack_floor`. Counting blocked cells against
        // the 192-cell cap would starve the small image indefinitely.
        let mut points = Vec::new();
        let mut next_id = 1usize;
        // One high-value resident so `has_residents == true` and large pending
        // points are blocked from displacing it.
        let resident_pt = sized_point(next_id, Vec3::Z * 1.0, 2048);
        next_id += 1;

        // Place 294 large pending points at integer spacing 1.0 in z = [25, 30]
        // (so `cell_size == 1.0` puts each point in its own fine cell, placing
        // > 250 distinct blocked fine cells ahead of `small_pt`) while keeping
        // `small_value >= max_blocked / 4` ((32 / 25)^4 ~= 2.68 < 4.0).
        for ix in -3..=3 {
            for iy in -3..=3 {
                for iz in 0..6 {
                    let pos = Vec3::new(ix as f32, iy as f32, 25.0 + iz as f32);
                    points.push(sized_point(next_id, pos, 2048));
                    next_id += 1;
                }
            }
        }
        // Small 128px BC7 image (16 KiB) sitting behind > 250 blocked fine
        // cells, still well above `max_blocked_value / 4.0`.
        let small_id = next_id;
        let small_pt = sized_point(small_id, Vec3::new(0.0, 0.0, 32.0), 128);
        points.push(small_pt.clone());

        let resident_bytes = 2048 * 2048; // 4 MiB BC7
        let budget = resident_bytes + 1024 * 1024; // 1 MiB free room (< 4 MiB, > 16 KiB)
        let mut state = ImageLoadingState::new(points, budget, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        state.loaded.insert(
            resident_pt.image_id,
            LoadedBillboardRecord {
                visual: resident_pt.visual(),
                point: resident_pt,
                resident_bytes,
                entity: Entity::PLACEHOLDER,
                texture_side: 2048,
                texture_limit: 0,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );

        let bounds = ViewBounds::default();
        let valuation = unit_valuation(stationary_view(Vec3::ZERO, Vec3::Z), &bounds);
        let small_value = valuation.of_point(&small_pt);
        let preceding_cells = state
            .pending
            .cells
            .keys()
            .filter(|&&cell| state.pending.cell_value_bound(cell, valuation) > small_value)
            .count();
        assert!(
            preceding_cells > BILLBOARD_PENDING_CELLS_PER_FRAME,
            "test setup must place >{} blocked cells ahead of the small image (got {preceding_cells})",
            BILLBOARD_PENDING_CELLS_PER_FRAME
        );
        let drawn = state.draw_load_candidates(valuation, 4);
        assert!(
            drawn.iter().any(|pt| pt.image_id == small_id),
            "small admissible candidate behind {preceding_cells} blocked cells must not be starved (drawn={})",
            drawn.len()
        );
    }

    #[test]
    fn lowering_budget_evicts_oversized_far_reserved_resident_before_near_resident() {
        // Far 9 MiB resident reserved by a small 1 MiB in-flight load, alongside
        // a near 1 MiB unreserved resident. Cutting budget to 4 MiB must evict
        // the far 9 MiB resident (freeing 8 MiB of committed bytes) and preserve
        // the near 1 MiB resident.
        let far = sized_point(1, Vec3::Z * 40.0, 3072); // 9 MiB BC7
        let near = sized_point(2, Vec3::Z * 2.0, 1024); // 1 MiB BC7
        let incoming = sized_point(3, Vec3::Z * 3.0, 1024); // 1 MiB BC7

        let mut app = App::new();
        let mut state = ImageLoadingState::new(Vec::new(), 12 * 1024 * 1024, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;

        let far_entity = app.world_mut().spawn_empty().id();
        let near_entity = app.world_mut().spawn_empty().id();
        state.loaded.insert(
            far.image_id,
            LoadedBillboardRecord {
                visual: far.visual(),
                point: far,
                resident_bytes: 9 * 1024 * 1024,
                entity: far_entity,
                texture_side: 3072,
                texture_limit: 0,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );
        state.loaded.insert(
            near.image_id,
            LoadedBillboardRecord {
                visual: near.visual(),
                point: near,
                resident_bytes: 1024 * 1024,
                entity: near_entity,
                texture_side: 1024,
                texture_limit: 0,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );
        state.in_flight.insert(
            incoming.image_id,
            InFlightLoad {
                point: incoming,
                texture_limit: 0,
                cancel: CancelToken::new(),
                reserved_victims: vec![1],
            },
        );

        // Cut budget to 4 MiB.
        state.texture_budget_bytes = 4 * 1024 * 1024;
        app.insert_resource(state)
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<PointCloud>();

        let bounds = ViewBounds::default();
        let valuation = unit_valuation(stationary_view(Vec3::ZERO, Vec3::Z), &bounds);
        let world = app.world_mut();
        world.resource_scope(|world, mut state: Mut<ImageLoadingState>| {
            world.resource_scope(|world, mut images: Mut<Assets<Image>>| {
                world.resource_scope(|world, mut materials: Mut<Assets<StandardMaterial>>| {
                    world.resource_scope(|world, mut cloud: Mut<PointCloud>| {
                        let mut queue = bevy::ecs::world::CommandQueue::default();
                        let mut commands = Commands::new(&mut queue, world);
                        evict_over_cache_limit(
                            &mut commands,
                            &mut state,
                            &mut images,
                            &mut materials,
                            &mut cloud,
                            None,
                            true,
                            valuation,
                        );
                        queue.apply(world);
                    });
                });
            });
        });

        let state = app.world().resource::<ImageLoadingState>();
        assert!(
            !state.loaded.contains_key(&1),
            "oversized far reserved resident must be evicted to satisfy lowered budget"
        );
        assert!(
            state.loaded.contains_key(&2),
            "better near resident must survive budget cut once far reserved resident frees room"
        );
        assert!(!state.cache_over_limit());
    }

    #[test]
    fn update_points_clears_observed_bytes_when_media_visual_changes() {
        let original = test_point(1, Vec3::Z * 5.0);
        let mut state = ImageLoadingState::new(vec![original.clone()], 16 * 1024 * 1024, 2, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        state.observed_bytes.insert(
            1,
            ObservedTextureBytes {
                visual: original.visual(),
                texture_limit: 0,
                format: BillboardTextureFormat::Bc7,
                bytes: 9 * 1024 * 1024,
            },
        );
        assert_eq!(state.point_texture_bytes(&original), 9 * 1024 * 1024);

        // Changing media_rev on an unprobed point invalidates the old observed size.
        let mut revised = original.clone();
        revised.media_rev = 2;
        state.update_points(vec![revised.clone()]);
        assert!(
            !state.observed_bytes.contains_key(&1),
            "update_points must drop observed_bytes when the point's visual changes"
        );
        assert_eq!(
            state.point_texture_bytes(&revised),
            revised.texture_bytes_capped(BillboardTextureFormat::Bc7, 0)
        );
    }

    fn projection_point(id: usize, status: PointStatus) -> ProjectionPoint {
        ProjectionPoint {
            image_id: id,
            point_key: Some(format!("reactive:test:{id}")),
            path: String::new(),
            face_path: None,
            position: [0.0, 0.0, 2.0],
            metric_position: None,
            group: None,
            width: None,
            height: None,
            media_type: "image".to_owned(),
            duration_seconds: None,
            coordinate_labels: [None, None, None],
            web: None,
            score: None,
            score_detail: None,
            status,
            semantic_target_eligible: false,
            mutable_position: false,
            media_rev: 0,
            primary_rev: 0,
            caps: Vec::new(),
            face_label: None,
            progress: None,
            position_provisional: true,
        }
    }

    #[test]
    fn generating_live_preview_reloads_via_revised_residents_and_promotes_in_place() {
        let queued_api = projection_point(1, PointStatus::Queued);
        let mut current = test_point(1, Vec3::Z * 2.0);
        current.update_projection_metadata(&queued_api);
        assert!(current.is_decodable());
        assert!(current.tile.is_some());

        let mut state = ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 2, 0);
        state = receive_decoded(
            state,
            Vec::new(),
            current.clone(),
            Some(UVec2::splat(crate::kind_tile::TILE_SIDE)),
        );
        let original_entity = state.loaded_entity(1).expect("resident queued card");
        assert!(!state.is_revised_resident(1));

        // Transition Queued -> Generating (25% progress, no preview): stays resident on the
        // same entity and schedules an in-place StatusCard reload via `revised_residents`.
        let mut gen_card_api = queued_api.clone();
        gen_card_api.status = PointStatus::Generating;
        gen_card_api.progress = Some(0.25);
        gen_card_api.face_label = Some("Drafting".to_owned());
        let mut next = current.clone();
        next.update_projection_metadata(&gen_card_api);
        assert!(next.tile.is_some());
        assert!(state.patch_point_metadata(&current, &next).is_none());
        assert!(state.is_revised_resident(1));
        assert_eq!(state.loaded_entity(1), Some(original_entity));
        state = receive_decoded(
            state,
            Vec::new(),
            next.clone(),
            Some(UVec2::splat(crate::kind_tile::TILE_SIDE)),
        );
        assert!(!state.is_revised_resident(1));
        current = next;

        // Quantized progress jitter within the same 5% bucket does not re-dirty the resident.
        let mut jitter_api = gen_card_api.clone();
        jitter_api.progress = Some(0.26);
        let mut jitter = current.clone();
        jitter.update_projection_metadata(&jitter_api);
        assert!(state.patch_point_metadata(&current, &jitter).is_none());
        assert!(
            !state.is_revised_resident(1),
            "progress jitter in the same bucket must not thrash revised_residents"
        );

        // Live preview rev 1 arrives: `tile` clears, `display_face_path` populates, and the
        // resident StatusCard stays displayed until preview rev 1 finishes decoding.
        let mut preview1_api = gen_card_api.clone();
        preview1_api.face_path = Some("/cache/preview_1.png".to_owned());
        preview1_api.media_rev = 1;
        preview1_api.width = Some(512);
        preview1_api.height = Some(512);
        let mut preview1 = current.clone();
        preview1.update_projection_metadata(&preview1_api);
        assert!(preview1.tile.is_none());
        assert!(preview1.is_decodable());
        assert!(state.patch_point_metadata(&current, &preview1).is_none());
        assert!(state.is_revised_resident(1));
        // Resident visual still shows the previous StatusCard while preview 1 is decoding.
        assert!(state.loaded[&1].visual.tile.is_some());

        // Superseding preview rev 2 while rev 1 is in flight cancels rev 1 without retiring the
        // resident StatusCard and keeps `1` queued in `revised_residents`.
        let cancel_rev1 = CancelToken::new();
        state.in_flight.insert(
            1,
            InFlightLoad {
                point: preview1.clone(),
                texture_limit: 0,
                cancel: cancel_rev1.clone(),
                reserved_victims: vec![1],
            },
        );
        let mut preview2_api = preview1_api.clone();
        preview2_api.face_path = Some("/cache/preview_2.png".to_owned());
        preview2_api.media_rev = 2;
        let mut preview2 = preview1.clone();
        preview2.update_projection_metadata(&preview2_api);
        assert!(state.patch_point_metadata(&preview1, &preview2).is_none());
        assert!(cancel_rev1.is_cancelled());
        assert!(state.is_revised_resident(1));
        assert!(state.loaded[&1].visual.tile.is_some());

        state = receive_decoded(state, Vec::new(), preview2.clone(), Some(UVec2::splat(512)));
        assert!(!state.is_revised_resident(1));
        assert_eq!(state.loaded[&1].visual.media_rev, 2);
        assert_eq!(state.loaded[&1].visual.status, PointStatus::Generating);
        assert!(state.loaded[&1].visual.tile.is_none());

        // Final promotion to Ready at media_rev = 3 swaps texture in-place without retiring.
        let mut ready_api = preview2_api;
        ready_api.status = PointStatus::Ready;
        ready_api.path = "/out/final.png".to_owned();
        ready_api.face_path = None;
        ready_api.media_rev = 3;
        ready_api.width = Some(1024);
        ready_api.height = Some(1024);
        let mut ready = preview2.clone();
        ready.update_projection_metadata(&ready_api);
        assert!(state.patch_point_metadata(&preview2, &ready).is_none());
        assert!(state.is_revised_resident(1));
        assert_eq!(state.loaded[&1].visual.media_rev, 2);

        state = receive_decoded(state, Vec::new(), ready, Some(UVec2::splat(1024)));
        assert!(!state.is_revised_resident(1));
        assert_eq!(state.loaded[&1].visual.status, PointStatus::Ready);
        assert_eq!(state.loaded[&1].visual.media_rev, 3);
        assert_eq!(state.loaded[&1].point.path.as_ref(), "/out/final.png");
    }

    #[test]
    fn generating_preview_falls_back_to_status_card_when_unreadable_and_decodes_when_valid() {
        let missing = std::env::temp_dir().join(format!(
            "spatial_viewer_missing_preview_{}.png",
            std::process::id()
        ));
        let mut point = test_point(7, Vec3::Z);
        point.status = PointStatus::Generating;
        point.path = "".into();
        point.display_face_path = Some(missing.to_string_lossy().into_owned().into());
        point.tile = None;
        point.media_rev = 1;

        let cancel = CancelToken::new();
        let fallback = decode_billboard_image(&point, 512, None, &cancel)
            .expect("unreadable Generating preview falls back to StatusCard");
        assert!(fallback.used_fallback);
        let expected_card = crate::kind_tile::render_status_card_fallback(&point);
        assert_eq!(fallback.image.side, expected_card.side);
        assert_eq!(fallback.image.rgba, expected_card.rgba);

        // Generating video with a live preview image must NOT invoke ffmpeg video decoding.
        let mut gen_video = point.clone();
        gen_video.is_video = true;
        gen_video.path = "/out/clip.mp4".into();
        assert!(!gen_video.decodes_video_still());

        // Once a valid preview PNG exists on disk at the next media_rev, decode reads it.
        let preview_path = std::env::temp_dir().join(format!(
            "spatial_viewer_valid_preview_{}.png",
            std::process::id()
        ));
        let solid = image::RgbaImage::from_pixel(16, 16, image::Rgba([20, 180, 90, 255]));
        solid.save(&preview_path).expect("write preview png");
        point.display_face_path = Some(preview_path.to_string_lossy().into_owned().into());
        point.media_rev = 2;

        let decoded = decode_billboard_image(&point, 512, None, &cancel)
            .expect("valid Generating preview decodes");
        let _ = std::fs::remove_file(&preview_path);
        assert!(!decoded.used_fallback);
        assert_eq!(decoded.image.side, 16);
        assert_ne!(decoded.image.rgba, expected_card.rgba);
        assert_eq!(&decoded.image.rgba[0..4], &[20, 180, 90, 255]);
    }

    #[test]
    fn fallback_preserves_resident_surface_and_sets_square_source_size_on_first_load() {
        let mut first_point = test_point(10, Vec3::Z);
        first_point.status = PointStatus::Generating;
        first_point.display_face_path = Some("/cache/missing_preview.png".into());
        first_point.tile = None;
        first_point.source_size = Some(UVec2::new(1024, 512));
        first_point.media_rev = 1;

        let mut app = App::new();
        let mut state = ImageLoadingState::new(Vec::new(), 16 * 1024 * 1024, 1, 0);
        let side = crate::kind_tile::TILE_SIDE;
        let fallback_surface = crate::media_decode::BillboardSurface {
            x: 0,
            y: 0,
            width: side,
            height: side,
            mip_level_count: hero_mip_level_count(side, side),
            pixels: vec![0; billboard_surface_bytes(UVec2::splat(side), state.texture_format)],
            format: state.texture_format,
        };
        let cancel1 = CancelToken::new();
        state.in_flight.insert(
            10,
            InFlightLoad {
                point: first_point.clone(),
                texture_limit: 0,
                cancel: cancel1.clone(),
                reserved_victims: Vec::new(),
            },
        );
        state.completed.push(ImageLoadResult {
            point: first_point.clone(),
            texture_limit: 0,
            encode_tally: SurfaceEncodeTally::default(),
            encode_tally_counted: false,
            result: Ok(DecodedBillboardImage {
                video_source_size: None,
                side,
                surface: Some(fallback_surface),
                encode_tally: SurfaceEncodeTally::default(),
            }),
            cancel: cancel1,
            uploaded_surface: None,
            used_fallback: true,
            base_tile: None,
        });
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        app.insert_resource(state)
            .insert_resource(pause_menu)
            .insert_resource(BillboardMesh(Handle::default()))
            .insert_resource(BillboardWorldSize(1.0))
            .insert_resource(NavigationSettings::new(4.0, 10.0))
            .insert_resource(ViewBounds::default())
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<PointCloud>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, receive_image_loads);
        app.update();

        // First-load fallback uploads a square 256x256 card and aligns `source_size` to square.
        let (entity, first_tex) = {
            let state = app.world().resource::<ImageLoadingState>();
            let record = &state.loaded[&10];
            (
                record.entity,
                record
                    .surface_assets
                    .texture_handle
                    .as_ref()
                    .expect("first-load fallback texture")
                    .id(),
            )
        };
        let billboard = app.world().get::<MediaBillboard>(entity).unwrap();
        assert_eq!(billboard.source_size, Some(UVec2::splat(side)));

        // Now deliver a real 512x256 preview at media_rev = 2, followed by an unreadable rev 3
        // fallback: rev 3 must preserve rev 2's resident texture and source_size!
        let mut rev2 = first_point.clone();
        rev2.display_face_path = Some("/cache/preview_2.png".into());
        rev2.source_size = Some(UVec2::new(512, 256));
        rev2.media_rev = 2;
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            let cancel2 = CancelToken::new();
            state.in_flight.insert(
                10,
                InFlightLoad {
                    point: rev2.clone(),
                    texture_limit: 0,
                    cancel: cancel2.clone(),
                    reserved_victims: vec![10],
                },
            );
            state.completed.push(ImageLoadResult {
                point: rev2.clone(),
                texture_limit: 0,
                encode_tally: SurfaceEncodeTally::default(),
                encode_tally_counted: false,
                result: Ok(DecodedBillboardImage {
                    video_source_size: None,
                    side: 512,
                    surface: Some(crate::media_decode::BillboardSurface {
                        x: 0,
                        y: 0,
                        width: 512,
                        height: 256,
                        mip_level_count: hero_mip_level_count(512, 256),
                        pixels: vec![
                            0;
                            billboard_surface_bytes(
                                UVec2::new(512, 256),
                                state.texture_format
                            )
                        ],
                        format: state.texture_format,
                    }),
                    encode_tally: SurfaceEncodeTally::default(),
                }),
                cancel: cancel2,
                uploaded_surface: None,
                used_fallback: false,
                base_tile: None,
            });
        }
        app.update();
        let rev2_tex = app.world().resource::<ImageLoadingState>().loaded[&10]
            .surface_assets
            .texture_handle
            .as_ref()
            .unwrap()
            .id();
        assert_ne!(rev2_tex, first_tex);
        assert_eq!(
            app.world()
                .get::<MediaBillboard>(entity)
                .unwrap()
                .source_size,
            Some(UVec2::new(512, 256))
        );

        let mut rev3 = rev2.clone();
        rev3.display_face_path = Some("/cache/preview_3_partial.png".into());
        rev3.source_size = Some(UVec2::new(1024, 1024));
        rev3.media_rev = 3;
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.loaded.get_mut(&10).unwrap().point = rev3.clone();
            let cancel3 = CancelToken::new();
            state.in_flight.insert(
                10,
                InFlightLoad {
                    point: rev3.clone(),
                    texture_limit: 0,
                    cancel: cancel3.clone(),
                    reserved_victims: vec![10],
                },
            );
            state.completed.push(ImageLoadResult {
                point: rev3.clone(),
                texture_limit: 0,
                encode_tally: SurfaceEncodeTally::default(),
                encode_tally_counted: false,
                result: Ok(DecodedBillboardImage {
                    video_source_size: None,
                    side,
                    surface: Some(crate::media_decode::BillboardSurface {
                        x: 0,
                        y: 0,
                        width: side,
                        height: side,
                        mip_level_count: hero_mip_level_count(side, side),
                        pixels: vec![
                            0;
                            billboard_surface_bytes(
                                UVec2::splat(side),
                                state.texture_format
                            )
                        ],
                        format: state.texture_format,
                    }),
                    encode_tally: SurfaceEncodeTally::default(),
                }),
                cancel: cancel3,
                uploaded_surface: None,
                used_fallback: true,
                base_tile: None,
            });
        }
        app.update();

        let state = app.world().resource::<ImageLoadingState>();
        assert_eq!(
            state.loaded[&10]
                .surface_assets
                .texture_handle
                .as_ref()
                .unwrap()
                .id(),
            rev2_tex,
            "unreadable fallback must preserve already-resident preview texture"
        );
        assert!(!state.is_revised_resident(10));
        assert_eq!(state.loaded[&10].visual.media_rev, 3);
        assert_eq!(
            app.world()
                .get::<MediaBillboard>(entity)
                .unwrap()
                .source_size,
            Some(UVec2::new(512, 256)),
            "preserving resident surface must keep its matching source_size"
        );

        // A subsequent non-visual metadata sync must continue preserving `512x256` until a real
        // replacement texture lands.
        let loaded_point = app
            .world()
            .resource::<ImageLoadingState>()
            .loaded_point(10)
            .unwrap()
            .clone();
        app.world_mut()
            .resource_scope(|world, state: Mut<ImageLoadingState>| {
                let mut billboard = world.get_mut::<MediaBillboard>(entity).unwrap();
                state.sync_resident_billboard_metadata(&mut billboard, &loaded_point);
            });
        assert_eq!(
            app.world()
                .get::<MediaBillboard>(entity)
                .unwrap()
                .source_size,
            Some(UVec2::new(512, 256))
        );
    }

    #[test]
    fn committed_vram_bytes_tracks_resident_promotions_first_loads_and_gpu_yield() {
        let mut world = World::new();

        let mut card = test_point(1, Vec3::Z);
        card.status = PointStatus::Queued;
        card.tile = Some(crate::kind_tile::TileFace::StatusCard(
            crate::kind_tile::StatusCardFace::new(
                crate::kind_tile::StatusCardKind::Queued,
                "",
                None,
            ),
        ));
        card.source_size = Some(UVec2::splat(crate::kind_tile::TILE_SIDE));

        let entity = world.spawn_empty().id();
        let mut state = ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 4, 0);
        let card_bytes = state.point_texture_bytes(&card);
        state.loaded.insert(
            1,
            LoadedBillboardRecord {
                visual: card.visual(),
                resident_bytes: card_bytes,
                point: card.clone(),
                entity,
                texture_side: crate::kind_tile::TILE_SIDE,
                texture_limit: 0,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );
        assert_eq!(state.committed_vram_bytes(), card_bytes as u64);

        // Resident promotion from 256x256 card to 1024x1024 Ready image includes net growth.
        let mut promoted = test_point(1, Vec3::Z);
        promoted.source_size = Some(UVec2::splat(1024));
        let promoted_bytes = state.point_texture_bytes(&promoted);
        assert!(promoted_bytes > card_bytes);
        let promo_cancel = CancelToken::new();
        state.in_flight.insert(
            1,
            InFlightLoad {
                point: promoted,
                texture_limit: 0,
                cancel: promo_cancel.clone(),
                reserved_victims: vec![1],
            },
        );
        assert_eq!(state.committed_vram_bytes(), promoted_bytes as u64);

        // Concurrent first load adds its incoming bytes cleanly.
        let mut first = test_point(2, Vec3::Z * 2.0);
        first.source_size = Some(UVec2::splat(512));
        let first_bytes = state.point_texture_bytes(&first);
        let first_cancel = CancelToken::new();
        state.in_flight.insert(
            2,
            InFlightLoad {
                point: first,
                texture_limit: 0,
                cancel: first_cancel.clone(),
                reserved_victims: Vec::new(),
            },
        );
        assert_eq!(
            state.committed_vram_bytes(),
            (promoted_bytes + first_bytes) as u64
        );

        // Cancelled in-flight load is excluded immediately.
        first_cancel.cancel();
        assert_eq!(state.committed_vram_bytes(), promoted_bytes as u64);

        // GPU yield pauses uploads and reports only actually resident texture bytes.
        state.set_session_gpu_policy(card_bytes, true);
        assert!(promo_cancel.is_cancelled());
        assert_eq!(state.committed_vram_bytes(), card_bytes as u64);
    }

    fn build_test_base_atlas(
        points: &[BillboardPoint],
        budget_bytes: usize,
        tile_ids: &[usize],
    ) -> (BaseBillboardAtlas, BaseAtlasRenderBridge) {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 16_384,
            },
            256,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(points, false, |_| 4 * 1024 * 1024);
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
                points,
                1.0,
                budget_bytes,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);
        for &id in tile_ids {
            let tile = EncodedBaseTile {
                source_size: UVec2::splat(512),
                avg_rgba: [128, 128, 128, 255],
                has_alpha: false,
                bc1: true,
                mips: vec![0u8; crate::media_decode::BASE_TILE_BC1_BYTES],
            };
            atlas.install_tile(id, tile, &mut bridge, None, Vec3::ZERO, &mut tiers);
        }
        (atlas, bridge)
    }

    #[test]
    fn unified_classifier_dispatches_near_hero_and_midfield_base_and_promotes_hovered_immediately()
    {
        let near = sized_point(1, Vec3::NEG_Z * 4.0, 2048); // very close -> direct Hero
        let mid_far = sized_point(2, Vec3::NEG_Z * 45.0, 2048); // mid-field -> fast Base first
        let hovered_far = sized_point(3, Vec3::NEG_Z * 80.0, 2048); // far hovered -> Hero!
        let points = vec![near.clone(), mid_far.clone(), hovered_far.clone()];
        let budget = 256 * 1024 * 1024;

        let (mut atlas, _bridge) = build_test_base_atlas(&points, budget, &[]);
        let mut state = ImageLoadingState::new(points.clone(), budget, 8, 0);
        let encoding = BillboardTextureEncoding {
            format: BillboardTextureFormat::Bc7,
            max_texture_side: 16_384,
        };
        state.configure_encoding(encoding, 0);
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(&points, false, |p| state.point_texture_bytes(p));
        let mut loader = BaseTileLoader::in_memory(8);
        loader.reset_for_points(&points, None, &atlas, 8, false, false, &mut tiers);

        let mut world = World::new();
        let mut queue = bevy::ecs::world::CommandQueue::default();
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let mut cloud = PointCloud::default();
        let controls = BillboardControls::new(256, 0);
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let nav = NavigationSettings::new(4.0, 4.0);
        let bounds = ViewBounds::default();
        let mut decode_budget = DecodeBudget::new(8);
        decode_budget.update(8, 0, 0.016);
        let cam_t = Transform::IDENTITY;
        let cam_fly = FlyCamera {
            yaw: 0.0,
            pitch: 0.0,
            sensitivity: 0.0025,
            velocity: Vec3::ZERO,
            velocity_response: 6.5,
        };
        let focal_length_px = (1440.0 * 0.5) / (60.0f32.to_radians() * 0.5).tan();

        let mut hero_dispatched = Vec::new();
        let mut base_dispatched = Vec::new();
        {
            let mut commands = Commands::new(&mut queue, &world);
            schedule_tiered_billboard_loads_with_dispatch(
                &mut commands,
                &mut state,
                &controls,
                &pause_menu,
                None,
                &nav,
                &bounds,
                encoding,
                &mut decode_budget,
                |_| None,
                Some((&cam_t, &cam_fly)),
                focal_length_px,
                4.0,
                Some(3),
                &mut images,
                &mut materials,
                &mut cloud,
                Some(&mut atlas),
                Some(&mut loader),
                &mut tiers,
                |_state, point, _, _, _, _| {
                    hero_dispatched.push(point.image_id);
                },
                |_loader, id, _, _| {
                    base_dispatched.push(id);
                    true
                },
            );
        }
        queue.apply(&mut world);

        assert!(
            hero_dispatched.contains(&1),
            "very close untextured image must go direct to Hero"
        );
        assert!(
            hero_dispatched.contains(&3),
            "hovered distant image must promote immediately to Hero"
        );
        assert!(
            base_dispatched.contains(&2),
            "mid-field untextured image must dispatch to fast Base first"
        );
    }

    #[test]
    fn hero_eviction_demotes_cleanly_to_tier0_without_popping_point_cloud() {
        let tiled_point = sized_point(1, Vec3::Z * 40.0, 512);
        let untiled_point = sized_point(2, Vec3::Z * 45.0, 512);
        let points = vec![tiled_point.clone(), untiled_point.clone()];
        let (mut atlas, _bridge) = build_test_base_atlas(&points, 64 * 1024 * 1024, &[1]);
        atlas.set_hidden_by_hero(1, true);
        assert!(
            !atlas.is_tile_visible_on_base(1),
            "Hero should hide underlying Tier-0 tile to prevent z-fighting"
        );

        let mut world = World::new();
        let e1 = world.spawn_empty().id();
        let e2 = world.spawn_empty().id();
        let mut state = ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 2, 0);
        for (p, e) in [(tiled_point.clone(), e1), (untiled_point.clone(), e2)] {
            state.loaded.insert(
                p.image_id,
                LoadedBillboardRecord {
                    visual: p.visual(),
                    resident_bytes: p.texture_bytes(state.texture_format),
                    point: p,
                    entity: e,
                    texture_side: 512,
                    texture_limit: 0,
                    surface_assets: BillboardSurfaceAssets::default(),
                },
            );
        }
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let mut cloud = PointCloud::default();
        let mut meshes = Assets::<Mesh>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut cloud_mats = Assets::<crate::point_cloud::PointCloudMaterial>::default();
        let mut pc_bridge = crate::point_cloud::PointCloudRenderBridge::default();
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            cloud.rebuild(
                &mut commands,
                &mut meshes,
                &buffers,
                &mut cloud_mats,
                &mut pc_bridge,
                vec![
                    crate::point_cloud::PointCloudPoint {
                        image_id: 1,
                        position: tiled_point.position,
                        color: [1.0, 1.0, 1.0, 1.0],
                    },
                    crate::point_cloud::PointCloudPoint {
                        image_id: 2,
                        position: untiled_point.position,
                        color: [1.0, 1.0, 1.0, 1.0],
                    },
                ],
                0.2,
            );
            cloud.set_point_visible(1, false);
            cloud.set_point_visible(2, false);

            evict_loaded_billboard(
                &mut commands,
                &mut state,
                1,
                &mut images,
                &mut materials,
                &mut cloud,
                Some(&mut atlas),
                None,
                true,
                EvictionCause::Arrival,
            );
            evict_loaded_billboard(
                &mut commands,
                &mut state,
                2,
                &mut images,
                &mut materials,
                &mut cloud,
                Some(&mut atlas),
                None,
                true,
                EvictionCause::Arrival,
            );
        }
        queue.apply(&mut world);

        assert!(
            atlas.is_tile_visible_on_base(1),
            "evicted Hero with Tier-0 tile must unhide its base tile immediately"
        );
        assert!(
            !cloud.is_point_visible(1),
            "point-cloud cube must stay hidden when demoted to Tier-0 tile"
        );
        assert!(
            cloud.is_point_visible(2),
            "evicted Hero without a Tier-0 tile must restore its point-cloud cube"
        );
    }

    #[test]
    fn base_atlas_reserves_vram_slice_and_enforces_dynamic_budget_shrink() {
        let points: Vec<BillboardPoint> = (0..1500)
            .map(|id| sized_point(id, Vec3::new(id as f32, 0.0, 5.0), 512))
            .collect();
        let total_budget = 256 * 1024 * 1024;
        let (mut atlas, mut bridge) = build_test_base_atlas(&points, total_budget, &[0, 1100]);
        let initial_vram = atlas.allocated_vram_bytes();
        // 1500 points need 2 layers of 1024 tiles (~21.3 MiB BC1).
        assert!(initial_vram > 0 && initial_vram <= total_budget / 4);

        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        // Dropping budget to 0 (e.g. GPU yield) releases all atlas layers and returns evicted IDs.
        let (evicted, grew) =
            atlas.enforce_budget(0, &mut bridge, &mut materials, None, &mut tiers);
        assert!(!grew);
        assert_eq!(atlas.allocated_vram_bytes(), 0);
        assert_eq!(atlas.resident_tile_count(), 0);
        assert!(evicted.contains(&0));
        assert!(evicted.contains(&1100));
    }

    #[test]
    fn dragging_in_flight_hero_updates_in_flight_spawn_position() {
        let point = sized_point(42, Vec3::new(1.0, 2.0, -5.0), 512);
        let mut state = ImageLoadingState::new(Vec::new(), 64 * 1024 * 1024, 2, 0);
        state.in_flight.insert(
            42,
            InFlightLoad {
                point,
                texture_limit: 0,
                cancel: CancelToken::new(),
                reserved_victims: Vec::new(),
            },
        );
        let moved = Vec3::new(9.0, 3.0, -7.0);
        state.update_loaded_position(42, moved);
        assert_eq!(
            state.in_flight[&42].point.position, moved,
            "dragging while Hero decode is in flight must update the arriving spawn position"
        );
    }

    #[test]
    fn receive_base_tiles_failures_unlock_hero_fallback_through_classifier() {
        let points = vec![
            sized_point(10, Vec3::new(0.0, 0.0, -40.0), 512),
            sized_point(5, Vec3::new(0.0, 0.0, -50.0), 512),
        ];
        let budget = 256 * 1024 * 1024;
        let (atlas, _) = build_test_base_atlas(&points, budget, &[]);
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(&points, false, |_| 4 * 1024 * 1024);
        let mut loader = BaseTileLoader::in_memory(4);
        loader.reset_for_points(&points, None, &atlas, 4, false, false, &mut tiers);
        loader.push_completed_failure_for_test(5, crate::base_atlas::point_visual_hash(&points[1]));

        let mut app = App::new();
        app.insert_resource(loader)
            .insert_resource(atlas)
            .insert_resource(BaseAtlasRenderBridge::default())
            .insert_resource(ImageLoadingState::new(points.clone(), budget, 8, 0))
            .insert_resource(tiers)
            .insert_resource(spatial_viewer_ui::PauseMenuState::default())
            .insert_resource(crate::point_cloud::PointCloud::default())
            .add_systems(Update, crate::base_tile_loader::receive_base_tiles);
        app.update();

        let bounds = ViewBounds::default();
        let view = ClassifierView {
            scheduling: stationary_view(Vec3::ZERO, Vec3::NEG_Z),
            bounds: &bounds,
            reference_distance: 4.0,
            focal_length_px: 1200.0,
            billboard_world_size: 4.0,
            hovered_image_id: None,
            motion_rate: 0.0,
        };
        let mut tiers = app.world_mut().resource_mut::<BillboardTierStore>();
        let out = tiers.classify_frame(&view, budget, 0, &HashSet::new(), true, 1024, 0, 8);
        let d5 = out
            .dispatches
            .iter()
            .find(|d| d.image_id == 5)
            .expect("failed Base tile must be dispatched to Hero fallback");
        assert_eq!(d5.tier, BillboardTier::Hero);
        let d10 = out
            .dispatches
            .iter()
            .find(|d| d.image_id == 10)
            .expect("healthy distant point must still dispatch");
        assert_eq!(d10.tier, BillboardTier::Base);
    }

    #[test]
    fn hero_arrival_with_piggybacked_base_tile_uses_pre_piggyback_valuation() {
        // Resident 1 is untiled and farther away (z = -60); candidate 2 is
        // closer (z = -30), was dispatched untiled, and arrives with a
        // piggybacked Base tile. Because the piggyback tile installs before the
        // Hero eviction check, valuing candidate 2 as "already has Base" would
        // slash its density by (1 - qb) and reject it after a full BC7 decode.
        // Using `had_base_before_piggyback` keeps dispatch and arrival aligned.
        let p_far = sized_point(1, Vec3::new(0.0, 0.0, -60.0), 1024);
        let p_mid = sized_point(2, Vec3::new(0.0, 0.0, -30.0), 1024);
        let bytes = p_mid.texture_bytes(BillboardTextureFormat::Bc7);
        let points = vec![p_far.clone(), p_mid.clone()];
        let (_atlas, _) = build_test_base_atlas(&points, 64 * 1024 * 1024, &[2]);
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(&points, false, |_| bytes);
        tiers.set_resident_hero(1, true, Some(bytes));
        tiers.set_resident_base(2, true);
        let mut state = ImageLoadingState::new(vec![p_mid.clone()], bytes, 4, 0);
        state.texture_format = BillboardTextureFormat::Bc7;
        state.loaded.insert(
            1,
            LoadedBillboardRecord {
                visual: p_far.visual(),
                resident_bytes: bytes,
                point: p_far,
                entity: Entity::PLACEHOLDER,
                texture_side: 1024,
                texture_limit: 0,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );
        let bounds = ViewBounds::default();
        let view = ClassifierView {
            scheduling: stationary_view(Vec3::ZERO, Vec3::NEG_Z),
            bounds: &bounds,
            reference_distance: 4.0,
            focal_length_px: 1200.0,
            billboard_world_size: 4.0,
            hovered_image_id: None,
            motion_rate: 0.0,
        };
        let order = classifier_eviction_order(&state, &view, &tiers);
        let victims_pre_piggyback = replacement_victims_by_classifier(
            &state,
            &p_mid,
            bytes,
            false,
            false,
            &view,
            &tiers,
            &order,
            &HashSet::new(),
            false,
        );
        assert_eq!(
            victims_pre_piggyback,
            Some(vec![1]),
            "arrival must value an untiled Hero with its pre-piggyback Base state"
        );
    }

    #[test]
    fn classifier_and_dispatcher_agree_bit_for_bit_across_random_full_vram_states() {
        // Differential property test (N3): across 64 randomized heterogeneous
        // full-VRAM states with varied image sizes (1..16 MiB), positions,
        // Base residency, and reserved residents, every Hero candidate admitted
        // by `BillboardTierStore::classify_frame` must be accepted with
        // `Some(victims)` by `replacement_victims_by_classifier` under the same
        // reserved set (zero dead dispatches).
        let bounds = ViewBounds::default();
        let view = ClassifierView {
            scheduling: stationary_view(Vec3::ZERO, Vec3::NEG_Z),
            bounds: &bounds,
            reference_distance: 4.0,
            focal_length_px: 1200.0,
            billboard_world_size: 4.0,
            hovered_image_id: None,
            motion_rate: 0.0,
        };
        let mb = 1024 * 1024usize;
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u32 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        for trial in 0..64 {
            let n = 24usize;
            let mut points = Vec::with_capacity(n);
            let mut bytes_by_id = HashMap::new();
            let mut has_base_ids = Vec::new();
            for id in 0..n {
                let z = -3.0 - ((next_u32() % 90) as f32);
                let x = ((next_u32() % 40) as f32) - 20.0;
                let size_mb = 1 + (next_u32() % 12) as usize;
                let pt = sized_point(id, Vec3::new(x, 0.0, z), 1024);
                bytes_by_id.insert(id, size_mb * mb);
                if (next_u32() & 1) == 0 {
                    has_base_ids.push(id);
                }
                points.push(pt);
            }
            let (atlas, _) = build_test_base_atlas(&points, 128 * mb, &has_base_ids);

            let budget = (16 + (next_u32() % 24) as usize) * mb;
            let mut resident_ids = HashSet::new();
            let mut committed = 0usize;
            for id in 0..10 {
                let b = bytes_by_id[&id];
                if committed + b <= budget {
                    committed += b;
                    resident_ids.insert(id);
                }
            }
            let mut reserved = HashSet::new();
            for &id in &resident_ids {
                if (next_u32() % 4) == 0 {
                    reserved.insert(id);
                }
            }

            let mut state = ImageLoadingState::new(Vec::new(), budget, 8, 0);
            state.texture_format = BillboardTextureFormat::Bc7;
            for pt in &points {
                let b = bytes_by_id[&pt.image_id];
                if resident_ids.contains(&pt.image_id) {
                    state.loaded.insert(
                        pt.image_id,
                        LoadedBillboardRecord {
                            visual: pt.visual(),
                            resident_bytes: b,
                            point: pt.clone(),
                            entity: Entity::PLACEHOLDER,
                            texture_side: 1024,
                            texture_limit: 0,
                            surface_assets: BillboardSurfaceAssets::default(),
                        },
                    );
                } else {
                    state.return_to_pending(pt.clone());
                }
            }
            let mut tiers = BillboardTierStore::default();
            tiers.rebuild_for_points(&points, false, |p| bytes_by_id[&p.image_id]);
            for &id in &has_base_ids {
                if atlas.has_tile(id) {
                    tiers.set_resident_base(id, true);
                }
            }
            state.sync_hero_bits(&mut tiers);

            let out = tiers.classify_frame(
                &view,
                budget,
                committed,
                &reserved,
                true,
                1024,
                has_base_ids.len(),
                12,
            );
            let order = classifier_eviction_order(&state, &view, &tiers);
            for action in out.dispatches {
                if action.tier != BillboardTier::Hero || action.is_replacement {
                    continue;
                }
                let pt = &points[action.image_id];
                let cand_bytes = bytes_by_id[&pt.image_id];
                if !state.cache_is_full_for_bytes(cand_bytes) {
                    continue;
                }
                let cand_has_base = tiers.effective_has_base_for_id(pt.image_id);
                let cand_has_mid = tiers.is_resident_mid(pt.image_id);
                let victims = replacement_victims_by_classifier(
                    &state,
                    pt,
                    cand_bytes,
                    cand_has_base,
                    cand_has_mid,
                    &view,
                    &tiers,
                    &order,
                    &reserved,
                    true,
                );
                assert!(
                    victims.is_some(),
                    "trial {trial}: classifier admitted Hero {} ({} MiB) but dispatcher refused it",
                    pt.image_id,
                    cand_bytes / mb
                );
            }
        }
    }

    fn make_test_base_tile(source_size: UVec2) -> EncodedBaseTile {
        EncodedBaseTile {
            source_size,
            avg_rgba: [128, 128, 128, 255],
            has_alpha: false,
            bc1: false,
            mips: vec![0u8; crate::media_decode::BASE_TILE_RGBA8_BYTES],
        }
    }

    fn make_test_base_tile_fmt(source_size: UVec2, bc1: bool, has_alpha: bool) -> EncodedBaseTile {
        EncodedBaseTile {
            source_size,
            avg_rgba: [128, 128, 128, if has_alpha { 180 } else { 255 }],
            has_alpha,
            bc1,
            mips: vec![0u8; EncodedBaseTile::expected_byte_len(bc1)],
        }
    }

    fn make_test_mid_tile_fmt(
        source_size: UVec2,
        bc7: bool,
        has_alpha: bool,
    ) -> crate::media_decode::EncodedMidTile {
        crate::media_decode::EncodedMidTile {
            source_size,
            avg_rgba: [128, 128, 128, if has_alpha { 180 } else { 255 }],
            has_alpha,
            bc7,
            mips: vec![0u8; crate::media_decode::EncodedMidTile::expected_byte_len(bc7)],
        }
    }

    fn push_test_hero_completion(
        state: &mut ImageLoadingState,
        point: BillboardPoint,
        width: u32,
        height: u32,
        reserved_victims: Vec<usize>,
    ) {
        let side = width.max(height);
        let format = state.texture_format;
        let surface = crate::media_decode::BillboardSurface {
            x: 0,
            y: 0,
            width,
            height,
            mip_level_count: hero_mip_level_count(width, height),
            pixels: vec![0u8; format.surface_bytes(width, height)],
            format,
        };
        let cancel = CancelToken::new();
        state.in_flight.insert(
            point.image_id,
            InFlightLoad {
                point: point.clone(),
                texture_limit: 0,
                cancel: cancel.clone(),
                reserved_victims,
            },
        );
        state.completed.push(ImageLoadResult {
            point,
            texture_limit: 0,
            encode_tally: SurfaceEncodeTally::default(),
            encode_tally_counted: false,
            result: Ok(DecodedBillboardImage {
                video_source_size: None,
                side,
                surface: Some(surface),
                encode_tally: SurfaceEncodeTally::default(),
            }),
            cancel,
            uploaded_surface: None,
            used_fallback: false,
            base_tile: None,
        });
    }

    fn deferred_readiness_test_app(points: Vec<BillboardPoint>, budget_bytes: usize) -> App {
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let mut app = App::new();
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Rgba8,
                max_texture_side: 2048,
            },
            4,
        );
        let mut bridge = BaseAtlasRenderBridge::default();
        app.insert_resource(ImageLoadingState::new(points.clone(), budget_bytes, 4, 0))
            .insert_resource(HeroSurfaceReadinessBridge::new(true))
            .insert_resource(pause_menu)
            .insert_resource(BillboardMesh(Handle::default()))
            .insert_resource(BillboardWorldSize(1.0))
            .insert_resource(NavigationSettings::new(4.0, 10.0))
            .insert_resource(ViewBounds::default())
            .insert_resource(BillboardControls::new(512, 0))
            .insert_resource(ScoreHudState::default())
            .insert_resource(BillboardTextureEncoding {
                format: BillboardTextureFormat::Rgba8,
                max_texture_side: 2048,
            })
            .insert_resource(DecodeBudget::new(4))
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
            .init_resource::<Assets<crate::base_atlas::BaseBillboardMaterial>>()
            .init_resource::<PointCloud>()
            .init_resource::<BillboardTierStore>();

        // Build base atlas chunks & install tiles for all test points.
        let mut cmd_queue = bevy::ecs::world::CommandQueue::default();
        {
            let world = app.world_mut();
            let mut meshes = world.remove_resource::<Assets<Mesh>>().unwrap();
            let images = world.remove_resource::<Assets<Image>>().unwrap();
            let buffers = world
                .remove_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
                .unwrap();
            let mut base_mats = world
                .remove_resource::<Assets<crate::base_atlas::BaseBillboardMaterial>>()
                .unwrap();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            {
                let mut commands = Commands::new(&mut cmd_queue, world);
                atlas.rebuild_for_points(
                    &mut commands,
                    &mut meshes,
                    &images,
                    &buffers,
                    &mut base_mats,
                    &mut bridge,
                    &points,
                    1.0,
                    512 * 1024 * 1024,
                    false,
                    &mut tiers,
                );
            }
            for pt in &points {
                atlas.install_tile(
                    pt.image_id,
                    make_test_base_tile(pt.source_size.unwrap_or(UVec2::splat(256))),
                    &mut bridge,
                    None,
                    Vec3::ZERO,
                    &mut tiers,
                );
            }
            world.insert_resource(meshes);
            world.insert_resource(images);
            world.insert_resource(buffers);
            world.insert_resource(base_mats);
            world.insert_resource(tiers);
        }
        cmd_queue.apply(app.world_mut());
        app.insert_resource(atlas).insert_resource(bridge);
        app.add_systems(
            Update,
            (receive_image_loads, commit_ready_hero_billboards).chain(),
        );
        app
    }

    #[test]
    fn video_poster_commit_keeps_picture_dimensions_through_catalog_updates() {
        let dir = crate::ffmpeg_pipe::test_support::TempDirGuard::new("spatial_video_poster");
        let mut point = test_point(1, Vec3::NEG_Z * 5.0);
        point.is_video = true;
        point.path = "clip.mp4".into();
        point.source_size = Some(UVec2::new(320, 180));
        let mut app = deferred_readiness_test_app(vec![point.clone()], 64 * 1024 * 1024);

        let mut entity = None;
        for (revision, size) in [(1, UVec2::new(180, 320)), (2, UVec2::new(240, 320))] {
            let poster = dir.path().join(format!("poster-{revision}.png"));
            image::RgbaImage::from_pixel(size.x, size.y, image::Rgba([20, 180, 90, 255]))
                .save(&poster)
                .unwrap();
            let previous = point.clone();
            point.media_rev = revision;
            point.display_face_path = Some(poster.to_str().unwrap().into());
            let world = app.world_mut();
            let mut loading = world.resource_mut::<ImageLoadingState>();
            assert!(loading.patch_point_metadata(&previous, &point).is_none());
            loading.pending.remove(point.image_id);
            start_image_load_with_base(&mut loading, point.clone(), 128, None, vec![], None, None);

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let stage = loop {
                app.update();
                let loading = app.world().resource::<ImageLoadingState>();
                if let Some(stage) = loading.pending_ready_stage_gen(point.image_id) {
                    break stage;
                }
                assert!(std::time::Instant::now() < deadline, "poster did not stage");
                std::thread::sleep(std::time::Duration::from_millis(2));
            };
            app.world_mut()
                .resource_mut::<HeroSurfaceReadinessBridge>()
                .push_ready_ack_for_test(point.image_id, stage);
            app.update();

            point.duration_seconds = Some(revision as f32);
            app.world_mut()
                .resource_scope(|world, loading: Mut<ImageLoadingState>| {
                    let resident = loading.loaded[&point.image_id].entity;
                    assert_eq!(*entity.get_or_insert(resident), resident);
                    let mut billboard = world.get_mut::<MediaBillboard>(resident).unwrap();
                    assert_eq!(billboard.source_size, Some(size));
                    loading.sync_resident_billboard_metadata(&mut billboard, &point);
                    assert_eq!(billboard.source_size, Some(size));
                    assert_eq!(billboard.duration_seconds, point.duration_seconds);
                });
        }
    }

    #[test]
    fn deferred_hero_promotion_waits_for_readiness_ack_then_commits_atomically() {
        let mut pt = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt.source_size = Some(UVec2::splat(64));
        pt.score = None;
        let mut app = deferred_readiness_test_app(vec![pt.clone()], 64 * 1024 * 1024);
        // Enable active scores so we also verify score-dimming is baked at material creation.
        app.world_mut().resource_mut::<ScoreHudState>().has_scores = true;
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .score_strength = 1.0;

        let expected_bytes = BillboardTextureFormat::Rgba8.surface_bytes(64, 64);
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt.clone(), 64, 64, Vec::new());
        }
        app.update();

        // Before GPU readiness ack: Hero is staged, NOT spawned, Base stays visible, VRAM charged.
        let stage_gen = {
            let state = app.world().resource::<ImageLoadingState>();
            assert!(state.is_pending_ready(1));
            assert!(!state.is_drawable(1));
            assert!(state.loaded_entity(1).is_none());
            assert_eq!(state.resident_texture_bytes(), expected_bytes);
            let atlas = app.world().resource::<BaseBillboardAtlas>();
            assert!(
                atlas.is_tile_visible_on_base(1),
                "Base must stay visible until render world acknowledges Hero readiness"
            );
            let bridge = app.world().resource::<HeroSurfaceReadinessBridge>();
            assert_eq!(bridge.pending_check_count(), 1);
            let mat_id = *bridge.pending_checks.values().next().unwrap();
            let mat = app
                .world()
                .resource::<Assets<StandardMaterial>>()
                .get(mat_id)
                .expect("staged material exists");
            assert_eq!(
                mat.base_color,
                crate::scores::billboard_surface_color(1.0, None),
                "Hero score-dimming must be applied at material creation"
            );
            state.pending_ready_stage_gen(1).unwrap()
        };

        // Deliver render-world readiness ack -> atomic Hero spawn + Base hide in one frame.
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, stage_gen);
        app.update();

        let state = app.world().resource::<ImageLoadingState>();
        assert!(!state.is_pending_ready(1));
        assert!(state.is_drawable(1));
        assert!(state.loaded_entity(1).is_some());
        assert_eq!(state.resident_texture_bytes(), expected_bytes);
        let atlas = app.world().resource::<BaseBillboardAtlas>();
        assert!(
            !atlas.is_tile_visible_on_base(1),
            "Base must hide atomically in the exact commit frame"
        );
    }

    #[test]
    fn budget_drop_evicts_pending_ready_hero_and_ignores_stale_ack() {
        let mut pt = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt.source_size = Some(UVec2::splat(64));
        let mut app = deferred_readiness_test_app(vec![pt.clone()], 64 * 1024 * 1024);
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt.clone(), 64, 64, Vec::new());
        }
        app.update();

        let (stage_gen, staged_mat_id) = {
            let state = app.world().resource::<ImageLoadingState>();
            let bridge = app.world().resource::<HeroSurfaceReadinessBridge>();
            assert!(state.is_pending_ready(1));
            assert_eq!(bridge.pending_check_count(), 1);
            (
                state.pending_ready_stage_gen(1).unwrap(),
                *bridge.pending_checks.values().next().unwrap(),
            )
        };

        // Trigger GPU yield / zero-budget before readiness ack arrives.
        app.world_mut()
            .resource_mut::<ImageLoadingState>()
            .set_session_gpu_policy(0, true);
        app.update();

        {
            let state = app.world().resource::<ImageLoadingState>();
            assert!(!state.is_pending_ready(1));
            assert!(!state.is_drawable(1));
            assert_eq!(state.resident_texture_bytes(), 0);
            assert!(state.yield_complete());
            assert!(
                app.world()
                    .resource::<Assets<StandardMaterial>>()
                    .get(staged_mat_id)
                    .is_none(),
                "evicted pending material must be removed without leaking"
            );
            assert_eq!(
                app.world()
                    .resource::<HeroSurfaceReadinessBridge>()
                    .pending_check_count(),
                0
            );
            assert!(app
                .world()
                .resource::<BaseBillboardAtlas>()
                .is_tile_visible_on_base(1));
        }

        // A late/stale ack arriving after cancellation must be silently ignored.
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, stage_gen);
        app.update();

        let state = app.world().resource::<ImageLoadingState>();
        assert!(!state.is_drawable(1));
        assert!(app
            .world()
            .resource::<BaseBillboardAtlas>()
            .is_tile_visible_on_base(1));
    }

    #[test]
    fn catalog_reset_with_slot_reuse_ignores_stale_readiness_ack() {
        let mut pt = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt.source_size = Some(UVec2::splat(64));
        let mut app = deferred_readiness_test_app(vec![pt.clone()], 64 * 1024 * 1024);
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt.clone(), 64, 64, Vec::new());
        }
        app.update();

        let old_stage_gen = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();

        // Simulate catalog reset reusing image_id = 1 in the new catalog.
        let mut new_pt = test_point(1, Vec3::new(10.0, 0.0, -5.0));
        new_pt.path = "/new_catalog/1.png".into();
        new_pt.display_face_path = Some("/new_catalog/1.png".into());
        new_pt.source_size = Some(UVec2::splat(64));
        {
            let world = app.world_mut();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut state = world.resource_mut::<ImageLoadingState>();
            state.clear_staged_uploads(&mut images, &mut materials);
            state.reset_with_pending(
                PreparedPendingIndex::new(vec![new_pt]),
                64 * 1024 * 1024,
                4,
                0,
            );
            world.insert_resource(images);
            world.insert_resource(materials);
        }

        // Stale ack for old catalog's image_id 1 must not commit.
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, old_stage_gen);
        app.update();

        let state = app.world().resource::<ImageLoadingState>();
        assert!(!state.is_drawable(1));
        assert!(state.loaded_entity(1).is_none());
    }

    #[test]
    fn pending_hero_adopts_moved_position_and_preserves_base_hover_growth() {
        let mut pt = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt.source_size = Some(UVec2::splat(64));
        let mut app = deferred_readiness_test_app(vec![pt.clone()], 64 * 1024 * 1024);
        app.world_mut()
            .resource_mut::<BaseBillboardAtlas>()
            .set_hover_growth(1, 1.35);
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt.clone(), 64, 64, Vec::new());
        }
        app.update();

        let moved_pos = Vec3::new(7.5, -2.0, -4.0);
        let stage_gen = {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.update_loaded_position(1, moved_pos);
            assert_eq!(state.place_of(1), Some(moved_pos));
            state.pending_ready_stage_gen(1).unwrap()
        };
        assert!(app
            .world()
            .resource::<BaseBillboardAtlas>()
            .is_tile_visible_on_base(1));

        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, stage_gen);
        app.update();

        let entity = app
            .world()
            .resource::<ImageLoadingState>()
            .loaded_entity(1)
            .expect("Hero committed");
        let transform = app.world().get::<Transform>(entity).unwrap();
        assert_eq!(transform.translation, moved_pos);
    }

    #[test]
    fn base_tile_arriving_while_hero_pending_stays_visible_until_commit() {
        let mut pt = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt.source_size = Some(UVec2::splat(64));
        // Start with NO Base tile installed (mimics off-screen return / cold start).
        let mut app = deferred_readiness_test_app(vec![pt.clone()], 64 * 1024 * 1024);
        {
            let world = app.world_mut();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            world
                .resource_mut::<BaseBillboardAtlas>()
                .invalidate_tile(1, &pt, None, &mut tiers);
            world.insert_resource(tiers);
        }
        assert!(!app.world().resource::<BaseBillboardAtlas>().has_tile(1));

        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt.clone(), 64, 64, Vec::new());
        }
        app.update();

        let stage_gen = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();

        // Simulate `receive_base_tiles` installing Base tile while Hero is pending_ready.
        {
            let world = app.world_mut();
            let hero_drawable = world.resource::<ImageLoadingState>().is_drawable(1);
            let mut bridge = world.remove_resource::<BaseAtlasRenderBridge>().unwrap();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            let mut atlas = world.resource_mut::<BaseBillboardAtlas>();
            atlas.install_tile(
                1,
                make_test_base_tile(UVec2::splat(64)),
                &mut bridge,
                None,
                Vec3::ZERO,
                &mut tiers,
            );
            if hero_drawable {
                atlas.set_hidden_by_hero(1, true);
            }
            assert!(
                atlas.is_tile_visible_on_base(1),
                "Base tile arriving while Hero is pending_ready must NOT be hidden yet"
            );
            world.insert_resource(bridge);
            world.insert_resource(tiers);
        }

        // Now ack Hero -> Base hides and Hero becomes drawable atomically.
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, stage_gen);
        app.update();

        assert!(app.world().resource::<ImageLoadingState>().is_drawable(1));
        assert!(!app
            .world()
            .resource::<BaseBillboardAtlas>()
            .is_tile_visible_on_base(1));
    }

    #[test]
    fn hero_to_hero_refresh_charges_both_surfaces_and_swaps_in_place() {
        let mut pt1 = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt1.source_size = Some(UVec2::splat(64));
        pt1.media_rev = 1;
        let mut app = deferred_readiness_test_app(vec![pt1.clone()], 64 * 1024 * 1024);

        let bytes1 = BillboardTextureFormat::Rgba8.surface_bytes(64, 64);
        let bytes2 = BillboardTextureFormat::Rgba8.surface_bytes(128, 64);

        // Commit initial Hero surface (64x64).
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt1.clone(), 64, 64, Vec::new());
        }
        app.update();
        let gen1 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, gen1);
        app.update();

        let (hero_entity, surface_entity_1, mat1, tex1) = {
            let state = app.world().resource::<ImageLoadingState>();
            let rec = &state.loaded[&1];
            (
                rec.entity,
                rec.surface_assets.entity.expect("surface child"),
                rec.surface_assets.material_handle.as_ref().unwrap().id(),
                rec.surface_assets.texture_handle.as_ref().unwrap().id(),
            )
        };
        assert_eq!(
            app.world()
                .resource::<ImageLoadingState>()
                .resident_texture_bytes(),
            bytes1
        );

        // Stage a Hero-to-Hero refresh with a different silhouette (128x64, media_rev = 2).
        let mut pt2 = pt1.clone();
        pt2.source_size = Some(UVec2::new(128, 64));
        pt2.media_rev = 2;
        pt2.display_face_path = Some("/cache/rev2.png".into());
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.loaded.get_mut(&1).unwrap().point = pt2.clone();
            push_test_hero_completion(&mut state, pt2.clone(), 128, 64, vec![1]);
        }
        app.update();

        // While pending: budget charges incremental `old + new.saturating_sub(old)`
        // (matching in-flight replacement accounting so a full budget never loops),
        // while both raw GPU surfaces stay alive on screen until commit with only
        // ONE BillboardSurfaceEntity (zero dual-quad Z-fight).
        let gen2 = {
            let state = app.world().resource::<ImageLoadingState>();
            assert!(state.is_drawable(1));
            assert!(state.is_pending_ready(1));
            assert_eq!(
                state.resident_texture_bytes(),
                bytes2,
                "Hero-to-Hero refresh must charge incremental new.saturating_sub(old) on budget"
            );
            assert_eq!(
                state.pending_ready_raw_bytes(),
                bytes2,
                "staged replacement surface remains live alongside resident until commit"
            );
            assert_eq!(
                state.committed_vram_bytes(),
                (bytes1 + bytes2) as u64,
                "host VRAM report must reflect actual live allocated GPU surfaces"
            );
            assert!(app.world().resource::<Assets<Image>>().get(tex1).is_some());
            assert!(app
                .world()
                .resource::<Assets<StandardMaterial>>()
                .get(mat1)
                .is_some());
            state.pending_ready_stage_gen(1).unwrap()
        };
        let surface_count_before = app
            .world_mut()
            .query_filtered::<Entity, With<BillboardSurfaceEntity>>()
            .iter(app.world())
            .count();
        assert_eq!(surface_count_before, 1);

        // Ack replacement -> atomic in-place swap on existing surface child entity!
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, gen2);
        app.update();

        let surface_count_after = app
            .world_mut()
            .query_filtered::<Entity, With<BillboardSurfaceEntity>>()
            .iter(app.world())
            .count();
        assert_eq!(
            surface_count_after, 1,
            "in-place swap must never create a second overlapping surface quad"
        );
        let state = app.world().resource::<ImageLoadingState>();
        assert!(!state.is_pending_ready(1));
        assert_eq!(state.resident_texture_bytes(), bytes2);
        let rec = &state.loaded[&1];
        assert_eq!(rec.entity, hero_entity);
        assert_eq!(
            rec.surface_assets.entity,
            Some(surface_entity_1),
            "existing surface child entity must be reused in-place"
        );
        let mat2 = rec.surface_assets.material_handle.as_ref().unwrap().id();
        let tex2 = rec.surface_assets.texture_handle.as_ref().unwrap().id();
        assert_ne!(mat2, mat1);
        assert_ne!(tex2, tex1);
        assert!(
            app.world().resource::<Assets<Image>>().get(tex1).is_none(),
            "old Hero texture must be removed after commit"
        );
        assert!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(mat1)
                .is_none(),
            "old Hero material must be removed after commit"
        );
        let surface_mat = app
            .world()
            .get::<MeshMaterial3d<StandardMaterial>>(surface_entity_1)
            .unwrap();
        assert_eq!(surface_mat.0.id(), mat2);
    }

    #[test]
    fn base_score_dimming_flags_and_uniform_factor_match_hero_and_skip_dirty_on_slider() {
        let mut pt_scored = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt_scored.score = Some(0.85);
        let mut pt_unscored = test_point(2, Vec3::new(2.0, 0.0, -5.0));
        pt_unscored.score = None;
        let mut app = deferred_readiness_test_app(vec![pt_scored, pt_unscored], 64 * 1024 * 1024);
        app.init_resource::<crate::scores::ScoreRimAssets>()
            .add_systems(Update, crate::scores::sync_score_rims);

        // Initial build sets BASE_FLAG_SCORE_DIMMED on unmatched points only, factor = 1.0.
        {
            let atlas = app.world().resource::<BaseBillboardAtlas>();
            assert!(!atlas.is_score_dimmed(1));
            assert!(atlas.is_score_dimmed(2));
            assert_eq!(atlas.score_dim_factor(), 1.0);
        }

        // Activate scores at strength = 1.0 -> factor = 0.35 matching Hero unmatched_brightness.
        app.world_mut().resource_mut::<ScoreHudState>().has_scores = true;
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .score_strength = 1.0;
        app.update();
        {
            let world = app.world_mut();
            let mut bridge = world.remove_resource::<BaseAtlasRenderBridge>().unwrap();
            let mut atlas = world.resource_mut::<BaseBillboardAtlas>();
            assert!((atlas.score_dim_factor() - 0.35).abs() < 1e-6);
            atlas.flush_dirty_instances(&mut bridge);
            // Clear bridge patches so we can verify slider drag emits zero instance patches.
            bridge = BaseAtlasRenderBridge::default();
            world.insert_resource(bridge);
        }

        // Dragging the score slider updates uniform factor ONLY (zero dirty instance slots).
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .score_strength = 0.5;
        app.update();
        let atlas = app.world().resource::<BaseBillboardAtlas>();
        assert!((atlas.score_dim_factor() - 0.675).abs() < 1e-6);
        assert_eq!(
            atlas.dirty_slot_count(),
            0,
            "score strength slider drag must be uniform-only with zero dirty instance slots"
        );
        assert!(!atlas.is_score_dimmed(1));
        assert!(atlas.is_score_dimmed(2));
    }

    #[test]
    fn full_budget_hero_to_hero_refresh_does_not_cancel_or_loop() {
        let mut pt1 = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        let mut pt2 = test_point(2, Vec3::new(2.0, 0.0, -5.0));
        pt1.source_size = Some(UVec2::splat(256));
        pt2.source_size = Some(UVec2::splat(256));
        pt1.media_rev = 1;
        pt2.media_rev = 1;
        let resident_bytes = 50 * 1024 * 1024;
        let full_budget = 2 * resident_bytes; // 100 MiB for 2 x 50 MiB residents
        let mut app = deferred_readiness_test_app(vec![pt1.clone(), pt2.clone()], full_budget);
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .texture_budget_mib = 100;

        // Commit two 50 MiB residents filling 100% of the 100 MiB budget.
        for pt in [&pt1, &pt2] {
            let cancel = CancelToken::new();
            let world = app.world_mut();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut state = world.resource_mut::<ImageLoadingState>();
            state.pending.remove(pt.image_id);
            state.in_flight.insert(
                pt.image_id,
                InFlightLoad {
                    point: pt.clone(),
                    texture_limit: 0,
                    cancel: cancel.clone(),
                    reserved_victims: Vec::new(),
                },
            );
            state.push_simulated_completion(
                SimulatedCompletion {
                    point: pt.clone(),
                    texture_limit: 0,
                    cancel,
                    decoded_side: 256,
                    decoded_width: 256,
                    decoded_height: 256,
                    resident_bytes,
                },
                &mut images,
                &mut materials,
            );
            world.insert_resource(images);
            world.insert_resource(materials);
        }
        // Two 50 MiB uploads span two frames under the 64 MiB/frame upload cap.
        app.update();
        app.update();
        let gen1 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();
        let gen2 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(2)
            .unwrap();
        {
            let mut bridge = app.world_mut().resource_mut::<HeroSurfaceReadinessBridge>();
            bridge.push_ready_ack_for_test(1, gen1);
            bridge.push_ready_ack_for_test(2, gen2);
        }
        app.update();

        // Stage a same-size 50 MiB refresh on resident 1 at the full 100 MiB budget.
        let mut pt1_rev = pt1.clone();
        pt1_rev.media_rev = 2;
        pt1_rev.display_face_path = Some("/cache/rev2.png".into());
        {
            let cancel = CancelToken::new();
            let world = app.world_mut();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut state = world.resource_mut::<ImageLoadingState>();
            state.loaded.get_mut(&1).unwrap().point = pt1_rev.clone();
            state.in_flight.insert(
                1,
                InFlightLoad {
                    point: pt1_rev.clone(),
                    texture_limit: 0,
                    cancel: cancel.clone(),
                    reserved_victims: vec![1],
                },
            );
            state.push_simulated_completion(
                SimulatedCompletion {
                    point: pt1_rev.clone(),
                    texture_limit: 0,
                    cancel,
                    decoded_side: 256,
                    decoded_width: 256,
                    decoded_height: 256,
                    resident_bytes,
                },
                &mut images,
                &mut materials,
            );
            world.insert_resource(images);
            world.insert_resource(materials);
        }
        app.update();

        // Run tiered scheduling with the refresh staged on the full 100 MiB budget:
        // it must NOT be seen as over-budget, cancelled, or re-dispatched in a loop.
        let mut dispatched = 0usize;
        for _ in 0..3 {
            let world = app.world_mut();
            let mut cmd_queue = bevy::ecs::world::CommandQueue::default();
            let mut state = world.remove_resource::<ImageLoadingState>().unwrap();
            let controls = world.remove_resource::<BillboardControls>().unwrap();
            let pause_menu = world.remove_resource::<PauseMenuState>().unwrap();
            let navigation = world.remove_resource::<NavigationSettings>().unwrap();
            let view_bounds = world.remove_resource::<ViewBounds>().unwrap();
            let encoding = *world.resource::<BillboardTextureEncoding>();
            let mut budget = world.remove_resource::<DecodeBudget>().unwrap();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut cloud = world.remove_resource::<PointCloud>().unwrap();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            {
                let mut commands = Commands::new(&mut cmd_queue, world);
                schedule_tiered_billboard_loads_with_dispatch(
                    &mut commands,
                    &mut state,
                    &controls,
                    &pause_menu,
                    None,
                    &navigation,
                    &view_bounds,
                    encoding,
                    &mut budget,
                    |_| None,
                    None,
                    1200.0,
                    1.0,
                    None,
                    &mut images,
                    &mut materials,
                    &mut cloud,
                    None,
                    None,
                    &mut tiers,
                    |_, _, _, _, _, _| {
                        dispatched += 1;
                    },
                    |_, _, _, _| false,
                );
            }
            assert!(
                !state.cache_over_limit(),
                "same-size staged refresh on full budget must not read over limit"
            );
            assert!(
                state.is_pending_ready(1),
                "staged Hero-to-Hero refresh must stay staged across scheduler ticks"
            );
            assert_eq!(state.loaded.len(), 2);
            world.insert_resource(state);
            world.insert_resource(controls);
            world.insert_resource(pause_menu);
            world.insert_resource(navigation);
            world.insert_resource(view_bounds);
            world.insert_resource(budget);
            world.insert_resource(images);
            world.insert_resource(materials);
            world.insert_resource(cloud);
            world.insert_resource(tiers);
            cmd_queue.apply(world);
        }
        assert_eq!(
            dispatched, 0,
            "staged refresh must not trigger cancel/retry dispatch loop"
        );

        let rev_gen = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, rev_gen);
        app.update();
        let state = app.world().resource::<ImageLoadingState>();
        assert!(!state.is_pending_ready(1));
        assert!(state.is_drawable(1));
        assert!(state.is_drawable(2));
        assert_eq!(state.loaded[&1].point.media_rev, 2);
    }

    #[test]
    fn stale_view_pipeline_gen_ack_is_rejected_and_requeued_without_hiding_base() {
        let mut pt = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt.source_size = Some(UVec2::splat(64));
        let mut app = deferred_readiness_test_app(vec![pt.clone()], 64 * 1024 * 1024);

        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt.clone(), 64, 64, Vec::new());
        }
        app.update();

        let stage_gen = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();
        let old_view_gen = app
            .world()
            .resource::<HeroSurfaceReadinessBridge>()
            .view_pipeline_gen();

        // Simulate a render-world ack emitted against old_view_gen followed by
        // an HDR/tonemapping/prepass toggle bumping view_pipeline_gen before commit.
        {
            let mut bridge = app.world_mut().resource_mut::<HeroSurfaceReadinessBridge>();
            bridge.push_ready_ack_with_view_gen_for_test(1, stage_gen, old_view_gen);
            bridge.bump_view_pipeline_gen();
        }
        app.update();

        {
            let state = app.world().resource::<ImageLoadingState>();
            assert!(
                !state.is_drawable(1),
                "stale view_pipeline_gen ack must NOT commit Hero"
            );
            assert!(
                state.is_pending_ready(1),
                "rejected ack must leave Hero staged for re-validation"
            );
            assert!(
                app.world()
                    .resource::<BaseBillboardAtlas>()
                    .is_tile_visible_on_base(1),
                "Base must stay visible when stale view_pipeline_gen ack is rejected"
            );
            assert_eq!(
                app.world()
                    .resource::<HeroSurfaceReadinessBridge>()
                    .pending_check_count(),
                1,
                "rejected material must be re-registered for the new view_pipeline_gen"
            );
        }

        // Ack tagged with the new view_pipeline_gen commits cleanly.
        let new_view_gen = app
            .world()
            .resource::<HeroSurfaceReadinessBridge>()
            .view_pipeline_gen();
        assert_ne!(new_view_gen, old_view_gen);
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_with_view_gen_for_test(1, stage_gen, new_view_gen);
        app.update();

        assert!(app.world().resource::<ImageLoadingState>().is_drawable(1));
        assert!(!app
            .world()
            .resource::<BaseBillboardAtlas>()
            .is_tile_visible_on_base(1));
    }

    #[test]
    fn pending_ready_expires_after_max_frames_without_wedging_vram_or_dispatch() {
        let mut pt1 = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        let mut pt2 = test_point(2, Vec3::new(2.0, 0.0, -5.0));
        pt1.source_size = Some(UVec2::splat(64));
        pt2.source_size = Some(UVec2::splat(64));
        let mut app = deferred_readiness_test_app(vec![pt1.clone(), pt2.clone()], 64 * 1024 * 1024);

        // Commit Hero 2 first so we test expiry on BOTH a new Hero (1) and a refresh (2).
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(2);
            push_test_hero_completion(&mut state, pt2.clone(), 64, 64, Vec::new());
        }
        app.update();
        let gen2 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(2)
            .unwrap();
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(2, gen2);
        app.update();

        let existing_entity_2 = app
            .world()
            .resource::<ImageLoadingState>()
            .loaded_entity(2)
            .unwrap();

        // Stage new Hero 1 and refresh on Hero 2, neither of which will ever get an ack.
        let mut pt2_rev = pt2.clone();
        pt2_rev.media_rev = 2;
        pt2_rev.display_face_path = Some("/cache/rev2.png".into());
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            state.loaded.get_mut(&2).unwrap().point = pt2_rev.clone();
            push_test_hero_completion(&mut state, pt1.clone(), 64, 64, Vec::new());
            push_test_hero_completion(&mut state, pt2_rev.clone(), 64, 64, vec![2]);
        }
        // Frame 1 stages both and ticks pending_frames to 1.
        app.update();
        let staged_mat_1 = app.world().resource::<ImageLoadingState>().pending_ready[&1]
            .uploaded_surface
            .as_ref()
            .unwrap()
            .material_handle
            .id();
        let staged_mat_2 = app.world().resource::<ImageLoadingState>().pending_ready[&2]
            .uploaded_surface
            .as_ref()
            .unwrap()
            .material_handle
            .id();

        // Frames while hero_pipeline_ready == false (e.g. pipeline recompile or
        // minimized 0x0 window) must NOT advance expiry.
        assert!(
            !app.world()
                .resource::<HeroSurfaceReadinessBridge>()
                .hero_pipeline_ready
        );
        for _ in 0..10 {
            app.update();
        }
        assert_eq!(
            app.world().resource::<ImageLoadingState>().pending_ready[&1].pending_frames,
            0,
            "frames while hero_pipeline_ready is false must not advance expiry"
        );

        // Mark Hero pipeline ready -> Frame 1 advances pending_frames to 1.
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .set_hero_pipeline_ready_for_test(true);
        app.update();
        assert_eq!(
            app.world().resource::<ImageLoadingState>().pending_ready[&1].pending_frames,
            1
        );

        // Paused frames must NOT advance expiry even when hero_pipeline_ready is true.
        app.world_mut().resource_mut::<PauseMenuState>().paused = true;
        for _ in 0..10 {
            app.update();
        }
        assert_eq!(
            app.world().resource::<ImageLoadingState>().pending_ready[&1].pending_frames,
            1
        );
        app.world_mut().resource_mut::<PauseMenuState>().paused = false;

        // Run up to MAX_PENDING_READY_FRAMES - 1 active frames: still staged.
        for _ in 1..(MAX_PENDING_READY_FRAMES - 1) {
            app.update();
        }
        {
            let state = app.world().resource::<ImageLoadingState>();
            assert!(state.is_pending_ready(1));
            assert!(state.is_pending_ready(2));
        }

        // One more active frame hits MAX_PENDING_READY_FRAMES -> terminal expiry.
        app.update();
        let state = app.world().resource::<ImageLoadingState>();
        assert!(!state.is_pending_ready(1));
        assert!(!state.is_pending_ready(2));
        assert!(!state.is_drawable(1));
        assert!(
            state.is_failed(1),
            "expired new Hero must be marked failed so dispatch does not loop"
        );
        assert!(
            state.is_drawable(2),
            "expired refresh must preserve the existing drawable Hero"
        );
        assert_eq!(state.loaded_entity(2), Some(existing_entity_2));
        assert!(
            !state.is_revised_resident(2),
            "expired refresh must clear revised_residents so it does not re-queue forever"
        );
        assert_eq!(
            app.world()
                .resource::<HeroSurfaceReadinessBridge>()
                .pending_check_count(),
            0
        );
        assert!(app
            .world()
            .resource::<Assets<StandardMaterial>>()
            .get(staged_mat_1)
            .is_none());
        assert!(app
            .world()
            .resource::<Assets<StandardMaterial>>()
            .get(staged_mat_2)
            .is_none());
        assert!(app
            .world()
            .resource::<BaseBillboardAtlas>()
            .is_tile_visible_on_base(1));
    }

    #[test]
    fn toggling_scores_off_while_hero_pending_commits_un_dimmed_material() {
        let mut pt = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        pt.source_size = Some(UVec2::splat(64));
        pt.score = None;
        let mut app = deferred_readiness_test_app(vec![pt.clone()], 64 * 1024 * 1024);

        // Stage while scores are active -> material is initially created dimmed (0.35).
        app.world_mut().resource_mut::<ScoreHudState>().has_scores = true;
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .score_strength = 1.0;
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt.clone(), 64, 64, Vec::new());
        }
        app.update();

        let stage_gen = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();

        // Turn scores OFF before the readiness ack arrives.
        app.world_mut().resource_mut::<ScoreHudState>().has_scores = false;
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, stage_gen);
        app.update();

        let mat_id = app.world().resource::<ImageLoadingState>().loaded[&1]
            .surface_assets
            .material_handle
            .as_ref()
            .unwrap()
            .id();
        let mat = app
            .world()
            .resource::<Assets<StandardMaterial>>()
            .get(mat_id)
            .unwrap();
        assert_eq!(
            mat.base_color,
            Color::WHITE,
            "committed Hero must recompute score tint at commit time when scores turn off"
        );
    }

    #[test]
    fn cancelling_staged_new_hero_leaves_reserved_victims_intact() {
        let mut pt_far = test_point(1, Vec3::new(0.0, 0.0, -25.0));
        let mut pt_near = test_point(2, Vec3::new(0.0, 0.0, -5.0));
        pt_far.source_size = Some(UVec2::splat(64));
        pt_near.source_size = Some(UVec2::splat(64));
        let single_bytes = BillboardTextureFormat::Rgba8.surface_bytes(64, 64);
        // Budget fits exactly ONE Hero.
        let mut app =
            deferred_readiness_test_app(vec![pt_far.clone(), pt_near.clone()], single_bytes);

        // Commit resident 1 (farther) filling 100% of the budget.
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(1);
            push_test_hero_completion(&mut state, pt_far.clone(), 64, 64, Vec::new());
        }
        app.update();
        let gen1 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, gen1);
        app.update();
        assert!(app.world().resource::<ImageLoadingState>().is_drawable(1));

        // Stage closer Hero 2 (which reserves resident 1 for displacement on commit).
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(2);
            push_test_hero_completion(&mut state, pt_near.clone(), 64, 64, vec![1]);
        }
        app.update();

        {
            let state = app.world().resource::<ImageLoadingState>();
            assert!(state.is_pending_ready(2));
            assert!(
                state.is_drawable(1),
                "reserved victim must remain drawable while incoming Hero is staged"
            );
            assert!(state.reserved_victims().contains(&1));
            assert_eq!(state.resident_texture_bytes(), single_bytes);
        }

        // Cancel staged Hero 2 before commit -> resident 1 stays completely intact!
        {
            let world = app.world_mut();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut state = world.resource_mut::<ImageLoadingState>();
            cancel_pending_ready_hero(&mut state, 2, &mut images, &mut materials, None, true);
            world.insert_resource(images);
            world.insert_resource(materials);
        }
        {
            let state = app.world().resource::<ImageLoadingState>();
            assert!(!state.is_pending_ready(2));
            assert!(
                state.is_drawable(1),
                "cancelling a staged Hero must leave its reserved victims intact"
            );
            assert_eq!(state.cache_churn.evicted_for_arrivals, 0);
        }

        // Stage Hero 2 again and ack it -> resident 1 is evicted atomically on commit.
        {
            let mut state = app.world_mut().resource_mut::<ImageLoadingState>();
            state.pending.remove(2);
            push_test_hero_completion(&mut state, pt_near.clone(), 64, 64, vec![1]);
        }
        app.update();
        let gen2 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(2)
            .unwrap();
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(2, gen2);
        app.update();

        let state = app.world().resource::<ImageLoadingState>();
        assert!(state.is_drawable(2));
        assert!(!state.is_drawable(1));
        assert_eq!(state.resident_texture_bytes(), single_bytes);
        assert_eq!(state.cache_churn.evicted_for_arrivals, 1);
    }

    #[test]
    fn growing_hero_refresh_evicts_neighbor_instead_of_itself() {
        let mut pt_far = test_point(1, Vec3::new(0.0, 0.0, -25.0));
        let mut pt_near = test_point(2, Vec3::new(0.0, 0.0, -5.0));
        pt_far.source_size = Some(UVec2::splat(256));
        pt_near.source_size = Some(UVec2::splat(256));
        pt_far.media_rev = 1;
        pt_near.media_rev = 1;
        let bytes_50 = 50 * 1024 * 1024;
        let bytes_70 = 70 * 1024 * 1024;
        let full_budget = 2 * bytes_50; // 100 MiB
        let mut app =
            deferred_readiness_test_app(vec![pt_far.clone(), pt_near.clone()], full_budget);
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .texture_budget_mib = 100;

        for pt in [&pt_far, &pt_near] {
            let cancel = CancelToken::new();
            let world = app.world_mut();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut state = world.resource_mut::<ImageLoadingState>();
            state.pending.remove(pt.image_id);
            state.in_flight.insert(
                pt.image_id,
                InFlightLoad {
                    point: pt.clone(),
                    texture_limit: 0,
                    cancel: cancel.clone(),
                    reserved_victims: Vec::new(),
                },
            );
            state.push_simulated_completion(
                SimulatedCompletion {
                    point: pt.clone(),
                    texture_limit: 0,
                    cancel,
                    decoded_side: 256,
                    decoded_width: 256,
                    decoded_height: 256,
                    resident_bytes: bytes_50,
                },
                &mut images,
                &mut materials,
            );
            world.insert_resource(images);
            world.insert_resource(materials);
        }
        app.update();
        app.update();
        let gen1 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();
        let gen2 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(2)
            .unwrap();
        {
            let mut bridge = app.world_mut().resource_mut::<HeroSurfaceReadinessBridge>();
            bridge.push_ready_ack_for_test(1, gen1);
            bridge.push_ready_ack_for_test(2, gen2);
        }
        app.update();

        // Stage a growing 50 MiB -> 70 MiB refresh on the FARTHER resident (id=1),
        // which sits first in eviction_order. Over-budget eviction must evict
        // neighbor id=2 instead of killing id=1 and its staged refresh.
        let mut pt_far_rev = pt_far.clone();
        pt_far_rev.media_rev = 2;
        pt_far_rev.display_face_path = Some("/cache/far_rev2.png".into());
        {
            let cancel = CancelToken::new();
            let world = app.world_mut();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut state = world.resource_mut::<ImageLoadingState>();
            state.loaded.get_mut(&1).unwrap().point = pt_far_rev.clone();
            state.in_flight.insert(
                1,
                InFlightLoad {
                    point: pt_far_rev.clone(),
                    texture_limit: 0,
                    cancel: cancel.clone(),
                    reserved_victims: vec![1],
                },
            );
            state.push_simulated_completion(
                SimulatedCompletion {
                    point: pt_far_rev.clone(),
                    texture_limit: 0,
                    cancel,
                    decoded_side: 256,
                    decoded_width: 256,
                    decoded_height: 256,
                    resident_bytes: bytes_70,
                },
                &mut images,
                &mut materials,
            );
            world.insert_resource(images);
            world.insert_resource(materials);
        }
        app.update();
        assert!(app
            .world()
            .resource::<ImageLoadingState>()
            .cache_over_limit());
        assert_eq!(
            app.world()
                .resource::<ImageLoadingState>()
                .committed_vram_bytes(),
            (2 * bytes_50 + bytes_70) as u64
        );

        {
            let world = app.world_mut();
            let mut cmd_queue = bevy::ecs::world::CommandQueue::default();
            let mut state = world.remove_resource::<ImageLoadingState>().unwrap();
            let controls = world.remove_resource::<BillboardControls>().unwrap();
            let pause_menu = world.remove_resource::<PauseMenuState>().unwrap();
            let navigation = world.remove_resource::<NavigationSettings>().unwrap();
            let view_bounds = world.remove_resource::<ViewBounds>().unwrap();
            let encoding = *world.resource::<BillboardTextureEncoding>();
            let mut budget = world.remove_resource::<DecodeBudget>().unwrap();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut cloud = world.remove_resource::<PointCloud>().unwrap();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            {
                let mut commands = Commands::new(&mut cmd_queue, world);
                schedule_tiered_billboard_loads_with_dispatch(
                    &mut commands,
                    &mut state,
                    &controls,
                    &pause_menu,
                    None,
                    &navigation,
                    &view_bounds,
                    encoding,
                    &mut budget,
                    |_| None,
                    None,
                    1200.0,
                    1.0,
                    None,
                    &mut images,
                    &mut materials,
                    &mut cloud,
                    None,
                    None,
                    &mut tiers,
                    |_, _, _, _, _, _| {},
                    |_, _, _, _| false,
                );
            }
            assert!(
                state.is_drawable(1) && state.is_pending_ready(1),
                "growing in-place refresh must stay alive instead of evicting itself"
            );
            assert!(
                !state.is_drawable(2),
                "neighbor must be evicted to make room for the growing in-place refresh"
            );
            assert!(!state.cache_over_limit());
            world.insert_resource(state);
            world.insert_resource(controls);
            world.insert_resource(pause_menu);
            world.insert_resource(navigation);
            world.insert_resource(view_bounds);
            world.insert_resource(budget);
            world.insert_resource(images);
            world.insert_resource(materials);
            world.insert_resource(cloud);
            world.insert_resource(tiers);
            cmd_queue.apply(world);
        }

        let rev_gen = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, rev_gen);
        app.update();
        let state = app.world().resource::<ImageLoadingState>();
        assert!(state.is_drawable(1));
        assert!(!state.is_pending_ready(1));
        assert_eq!(state.loaded[&1].resident_bytes, bytes_70);
    }

    #[test]
    fn evicting_playing_video_restores_poster_estimate_in_classifier() {
        let mut video = test_point(1, Vec3::new(0.0, 0.0, -10.0));
        video.is_video = true;
        video.path = "clip.mp4".into();
        video.display_face_path = Some("clip.mp4".into());
        video.source_size = Some(UVec2::new(1920, 1080));
        let poster_bytes = billboard_surface_bytes(
            UVec2::splat(BILLBOARD_VIDEO_TEXTURE_SIDE),
            BillboardTextureFormat::Bc7,
        );
        let playback_rgba_bytes =
            BILLBOARD_VIDEO_TEXTURE_SIDE as usize * BILLBOARD_VIDEO_TEXTURE_SIDE as usize * 4;
        assert!(playback_rgba_bytes > poster_bytes * 2);

        let mut app = deferred_readiness_test_app(vec![video.clone()], 64 * 1024 * 1024);
        {
            let world = app.world_mut();
            let mut state = world.resource_mut::<ImageLoadingState>();
            state.texture_format = BillboardTextureFormat::Bc7;
            state.pending.remove(1);
            let mut tiers = world.resource_mut::<BillboardTierStore>();
            tiers.rebuild_for_points(std::slice::from_ref(&video), false, |_| poster_bytes);
        }
        {
            let cancel = CancelToken::new();
            let world = app.world_mut();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut state = world.resource_mut::<ImageLoadingState>();
            state.in_flight.insert(
                1,
                InFlightLoad {
                    point: video.clone(),
                    texture_limit: BILLBOARD_VIDEO_TEXTURE_SIDE,
                    cancel: cancel.clone(),
                    reserved_victims: Vec::new(),
                },
            );
            state.push_simulated_completion(
                SimulatedCompletion {
                    point: video.clone(),
                    texture_limit: BILLBOARD_VIDEO_TEXTURE_SIDE,
                    cancel,
                    decoded_side: BILLBOARD_VIDEO_TEXTURE_SIDE,
                    decoded_width: BILLBOARD_VIDEO_TEXTURE_SIDE,
                    decoded_height: BILLBOARD_VIDEO_TEXTURE_SIDE,
                    resident_bytes: poster_bytes,
                },
                &mut images,
                &mut materials,
            );
            world.insert_resource(images);
            world.insert_resource(materials);
        }
        app.update();
        let gen1 = app
            .world()
            .resource::<ImageLoadingState>()
            .pending_ready_stage_gen(1)
            .unwrap();
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .push_ready_ack_for_test(1, gen1);
        app.update();

        // Simulate live video playback switching to single-mip 1024x1024 RGBA8 (~4 MiB).
        {
            let world = app.world_mut();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let live_handle = images.reserve_handle();
            world
                .resource_mut::<ImageLoadingState>()
                .update_resident_video_texture(1, live_handle, playback_rgba_bytes, &mut images);
            world
                .resource_mut::<BillboardTierStore>()
                .set_resident_hero_bytes(1, playback_rgba_bytes);
            world.insert_resource(images);
        }
        assert_eq!(
            app.world()
                .resource::<BillboardTierStore>()
                .hero_bytes_for_test(1),
            Some(playback_rgba_bytes)
        );

        // Evict the video billboard -> BillboardTierStore must restore the BC7 poster byte estimate.
        {
            let world = app.world_mut();
            let mut cmd_queue = bevy::ecs::world::CommandQueue::default();
            let mut state = world.remove_resource::<ImageLoadingState>().unwrap();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut cloud = world.remove_resource::<PointCloud>().unwrap();
            let mut atlas = world.remove_resource::<BaseBillboardAtlas>().unwrap();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            {
                let mut commands = Commands::new(&mut cmd_queue, world);
                evict_loaded_billboard(
                    &mut commands,
                    &mut state,
                    1,
                    &mut images,
                    &mut materials,
                    &mut cloud,
                    Some(&mut atlas),
                    Some(&mut tiers),
                    true,
                    EvictionCause::OverBudget,
                );
            }
            assert_eq!(
                tiers.hero_bytes_for_test(1),
                Some(poster_bytes),
                "evicting a playing video must restore its BC7 poster byte estimate in BillboardTierStore"
            );
            world.insert_resource(state);
            world.insert_resource(images);
            world.insert_resource(materials);
            world.insert_resource(cloud);
            world.insert_resource(atlas);
            world.insert_resource(tiers);
            cmd_queue.apply(world);
        }
    }

    #[test]
    fn randomized_multi_op_consistency_property_holds_across_all_lifecycle_transitions() {
        use crate::base_tile_loader::receive_base_tiles;
        use crate::catalog_load::{
            patch_billboard_point_stores, point_cloud_points, sync_billboard_tier_stores_for_points,
        };
        use crate::mid_tile_loader::{receive_mid_tiles, MidTileLoader};
        use crate::point_cloud::PointCloudMaterial;
        use crate::tier_classifier::audit_state_consistency_full;
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);

        let make_pt = |id: usize, rev: u64, decodable: bool, key_ver: u64| -> BillboardPoint {
            let mut p = test_point(
                id,
                Vec3::new((id % 6) as f32 * 3.0 - 7.5, 0.0, -5.0 - (id as f32) * 5.0),
            );
            p.point_key = Some(format!("k_{id}_v{key_ver}").into());
            // Mix 12 MP (4000x3000) and 4 MP (2048x2048) stills spanning 7m..62m so
            // all 3-tier paths (`Unloaded->Base`, `Unloaded->Mid + Mid->Base piggyback`,
            // `Base->Mid`, `Hero + Hero->Mid piggyback`, and hover preemption) fire naturally.
            p.source_size = Some(if id.is_multiple_of(2) {
                UVec2::new(4000, 3000)
            } else {
                UVec2::splat(2048)
            });
            p.media_rev = rev;
            p.display_face_path = decodable.then(|| format!("/img_{id}_r{rev}.png").into());
            p.status = if decodable {
                PointStatus::Ready
            } else {
                PointStatus::Unexplored
            };
            p
        };

        let mut points: Vec<BillboardPoint> = (0..12).map(|id| make_pt(id, 0, true, 0)).collect();
        // Mirror the Mid candidate across the camera. Hover cancels one job,
        // while the other finishes and opens a Mid layer for Hero piggybacks.
        points[3].position.z = points[2].position.z;
        points[3].source_size = points[2].source_size;
        let initial_budget = 1024 * 1024 * 1024usize;

        let mut app = App::new();
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let mut atlas = BaseBillboardAtlas::default();
        let encoding = BillboardTextureEncoding {
            format: BillboardTextureFormat::Bc7,
            max_texture_side: 2048,
        };
        atlas.configure_device(encoding, 16);
        let bridge = BaseAtlasRenderBridge::default();
        let tiers = BillboardTierStore::default();
        let mut state = ImageLoadingState::new(points.clone(), initial_budget, 4, 0);
        state.configure_encoding(encoding, 0);
        let loader = BaseTileLoader::in_memory(4);
        let mid_loader = MidTileLoader::new();
        let mut readiness = HeroSurfaceReadinessBridge::new(true);
        readiness.set_atlas_pipeline_ready_for_test(true);

        app.insert_resource(state)
            .insert_resource(readiness)
            .insert_resource(pause_menu)
            .insert_resource(BillboardMesh(Handle::default()))
            .insert_resource(BillboardWorldSize(4.68))
            .insert_resource(NavigationSettings::new(4.0, 10.0))
            .insert_resource(ViewBounds::default())
            .insert_resource(BillboardControls::new(1024, 0))
            .insert_resource(ScoreHudState::default())
            .insert_resource(encoding)
            .insert_resource(DecodeBudget::new(4))
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<PointCloudMaterial>>()
            .init_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
            .init_resource::<Assets<crate::base_atlas::BaseBillboardMaterial>>()
            .init_resource::<PointCloud>()
            .insert_resource(atlas)
            .insert_resource(bridge)
            .insert_resource(loader)
            .insert_resource(mid_loader)
            .insert_resource(tiers)
            .add_systems(
                Update,
                (
                    receive_image_loads,
                    commit_ready_hero_billboards,
                    receive_base_tiles,
                    receive_mid_tiles,
                )
                    .chain(),
            );

        let run_shared_rebuild =
            |world: &mut World, pts: &[BillboardPoint], preserve_tiles: bool, new_session: bool| {
                let mut q = bevy::ecs::world::CommandQueue::default();
                let st = world.remove_resource::<ImageLoadingState>().unwrap();
                let _old_cloud = world.remove_resource::<PointCloud>().unwrap();
                let mut meshes = world.remove_resource::<Assets<Mesh>>().unwrap();
                let mut pc_mats = world
                    .remove_resource::<Assets<PointCloudMaterial>>()
                    .unwrap();
                let imgs = world.remove_resource::<Assets<Image>>().unwrap();
                let buffers = world
                    .remove_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
                    .unwrap();
                let mut base_mats = world
                    .remove_resource::<Assets<crate::base_atlas::BaseBillboardMaterial>>()
                    .unwrap();
                let mut atlas = world.remove_resource::<BaseBillboardAtlas>().unwrap();
                let mut bridge = world.remove_resource::<BaseAtlasRenderBridge>().unwrap();
                let mut loader = world.remove_resource::<BaseTileLoader>().unwrap();
                let mut mid_loader = world.remove_resource::<MidTileLoader>().unwrap();
                let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                let mut pc_bridge = crate::point_cloud::PointCloudRenderBridge::default();
                let mut cloud = {
                    let mut commands = Commands::new(&mut q, world);
                    let mut c = PointCloud::default();
                    c.rebuild(
                        &mut commands,
                        &mut meshes,
                        &buffers,
                        &mut pc_mats,
                        &mut pc_bridge,
                        point_cloud_points(pts),
                        0.12,
                    );
                    for p in pts {
                        if st.is_drawable(p.image_id) {
                            c.set_point_visible(p.image_id, false);
                        }
                    }
                    sync_billboard_tier_stores_for_points(
                        &mut commands,
                        pts,
                        4.68,
                        4,
                        preserve_tiles,
                        new_session,
                        true,
                        &st,
                        Some(&mut c),
                        Some(&mut meshes),
                        &imgs,
                        Some(&mut atlas),
                        Some(&mut bridge),
                        Some(&mut base_mats),
                        Some(&buffers),
                        Some(&mut loader),
                        Some(&mut mid_loader),
                        None,
                        &mut tiers,
                    );
                    c
                };
                if !atlas.is_active() {
                    for p in pts {
                        if !st.is_drawable(p.image_id) {
                            cloud.set_point_visible(p.image_id, true);
                        }
                    }
                }
                q.apply(world);
                world.insert_resource(st);
                world.insert_resource(cloud);
                world.insert_resource(meshes);
                world.insert_resource(pc_mats);
                world.insert_resource(imgs);
                world.insert_resource(buffers);
                world.insert_resource(base_mats);
                world.insert_resource(atlas);
                world.insert_resource(bridge);
                world.insert_resource(loader);
                world.insert_resource(mid_loader);
                world.insert_resource(tiers);
            };

        run_shared_rebuild(app.world_mut(), &points, false, true);

        let audit = |world: &World| {
            let atlas_ready = world
                .resource::<HeroSurfaceReadinessBridge>()
                .atlas_pipeline_ready();
            audit_state_consistency_full(
                world.resource::<BillboardTierStore>(),
                world.resource::<ImageLoadingState>(),
                world.resource::<BaseBillboardAtlas>(),
                Some(world.resource::<BaseTileLoader>()),
                Some(world.resource::<MidTileLoader>()),
                Some(world.resource::<PointCloud>()),
                atlas_ready,
            );
        };
        audit(app.world());

        let mut rng = 0xD00D_F00D_CAFE_BABEu64;
        let mut next_u32 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };
        let mut splat_on = false;
        let mut yielding = false;
        let mut active_budget = initial_budget;
        let mut active_max_side: u32 = 0;
        let mut saw_scheduler_hero_dispatch = false;
        let mut saw_scheduler_base_dispatch = false;
        let mut saw_scheduler_mid_dispatch = false;
        let mut saw_hero_mid_piggyback = false;
        let mut saw_mid_base_piggyback = false;
        let mut saw_hover_preempt_mid = false;
        let mut saw_hydration = false;

        for step in 0..180u32 {
            // Seed deterministic coverage before 173 random fuzz steps:
            // - step 0: disk-cache hydration (`ST_CACHED_BASE`)
            // - step 1: fill the worker pool, leaving the first Mid in flight
            // - step 2: hover that Mid so Hero preempts it before any completions drain
            // - steps 3..=6: exercise additional loads and piggybacks across frames
            let op = match step {
                0 => 11,
                1 | 5 => 12,
                2..=4 | 6 => 0,
                _ => next_u32() % 15,
            };
            match op {
                0 | 12 => {
                    // Drive real production `schedule_tiered_billboard_loads_with_dispatch_3tier`
                    // with mock Hero + Base + Mid dispatchers (including Mid->Base and
                    // Hero->Mid piggybacks + hovered Hero preempting in-flight Mid).
                    if splat_on || points.is_empty() {
                        continue;
                    }
                    let cam_transform = Transform::from_xyz(0.0, 0.0, 2.0);
                    let fly = FlyCamera {
                        yaw: 0.0,
                        pitch: 0.0,
                        sensitivity: 0.002,
                        velocity: Vec3::ZERO,
                        velocity_response: 6.5,
                    };
                    let hero_outcome = if step <= 6 { 2 } else { next_u32() % 5 };
                    let base_outcome = if step <= 6 { 1 } else { next_u32() % 4 };
                    let mid_outcome = if step <= 6 { 1 } else { next_u32() % 4 };
                    let mid_alpha = (next_u32() & 1) == 0;
                    let base_alpha = (next_u32() & 1) == 0;
                    // When a Mid is in flight, hover that ID to exercise preemption.
                    let hover_id = {
                        let ml = app.world().resource::<MidTileLoader>();
                        ml.in_flight_ids()
                            .min()
                            .or_else(|| Some(points[(step as usize) % points.len()].image_id))
                    };
                    let mid_had_in_flight_hover = hover_id.is_some_and(|id| {
                        app.world()
                            .resource::<BillboardTierStore>()
                            .is_mid_in_flight(id)
                    });
                    let mid_completed_sink =
                        app.world().resource::<MidTileLoader>().completed_sender();
                    let mid_gen = app.world().resource::<MidTileLoader>().generation();
                    {
                        let world = app.world_mut();
                        let mut q = bevy::ecs::world::CommandQueue::default();
                        let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                        let controls = BillboardControls::new(
                            ((active_budget / (1024 * 1024)) as u32).max(1),
                            active_max_side,
                        );
                        let pause_menu = world.remove_resource::<PauseMenuState>().unwrap();
                        let navigation = world.remove_resource::<NavigationSettings>().unwrap();
                        let view_bounds = world.remove_resource::<ViewBounds>().unwrap();
                        let encoding = *world.resource::<BillboardTextureEncoding>();
                        let mut budget = DecodeBudget::new(4);
                        if step == 1 {
                            budget.update(st.max_in_flight, 0, 0.0);
                        }
                        let mut imgs = world.remove_resource::<Assets<Image>>().unwrap();
                        let mut mats = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
                        let mut cloud = world.remove_resource::<PointCloud>().unwrap();
                        let mut atlas = world.remove_resource::<BaseBillboardAtlas>().unwrap();
                        let mut loader = world.remove_resource::<BaseTileLoader>().unwrap();
                        let mut mid_loader = world.remove_resource::<MidTileLoader>().unwrap();
                        let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                        let atlas_ready = world
                            .resource::<HeroSurfaceReadinessBridge>()
                            .atlas_pipeline_ready();
                        {
                            let mut commands = Commands::new(&mut q, world);
                            schedule_tiered_billboard_loads_with_dispatch_3tier(
                                &mut commands,
                                &mut st,
                                &controls,
                                &pause_menu,
                                None,
                                &navigation,
                                &view_bounds,
                                encoding,
                                &mut budget,
                                |_| None,
                                Some((&cam_transform, &fly)),
                                1200.0,
                                4.68,
                                hover_id,
                                0.0,
                                atlas_ready,
                                &mut imgs,
                                &mut mats,
                                &mut cloud,
                                Some(&mut atlas),
                                Some(&mut loader),
                                Some(&mut mid_loader),
                                &mut tiers,
                                |state,
                                 point,
                                 texture_limit,
                                 _,
                                 reserved_victims,
                                 _,
                                 mid_piggyback_bc7| {
                                    saw_scheduler_hero_dispatch = true;
                                    if mid_had_in_flight_hover && hover_id == Some(point.image_id) {
                                        saw_hover_preempt_mid = true;
                                    }
                                    match hero_outcome {
                                        0 => {
                                            let cancel = state.register_simulated_in_flight(
                                                point.clone(),
                                                texture_limit,
                                                reserved_victims,
                                            );
                                            state.completed.push(ImageLoadResult {
                                                point,
                                                texture_limit,
                                                encode_tally: SurfaceEncodeTally::default(),
                                                encode_tally_counted: false,
                                                result: Err(LoadError::Stopped(
                                                    "simulated decode err",
                                                )),
                                                cancel,
                                                uploaded_surface: None,
                                                used_fallback: false,
                                                base_tile: None,
                                            });
                                        }
                                        1 => {
                                            let cancel = state.register_simulated_in_flight(
                                                point.clone(),
                                                texture_limit,
                                                reserved_victims,
                                            );
                                            state.completed.push(ImageLoadResult {
                                                point,
                                                texture_limit,
                                                encode_tally: SurfaceEncodeTally::default(),
                                                encode_tally_counted: false,
                                                result: Ok(DecodedBillboardImage {
                                                    video_source_size: None,
                                                    side: 64,
                                                    surface: None,
                                                    encode_tally: SurfaceEncodeTally::default(),
                                                }),
                                                cancel,
                                                uploaded_surface: None,
                                                used_fallback: false,
                                                base_tile: None,
                                            });
                                        }
                                        _ => {
                                            let vhash = point_visual_hash(&point);
                                            let id = point.image_id;
                                            push_test_hero_completion(
                                                state,
                                                point,
                                                64,
                                                64,
                                                reserved_victims,
                                            );
                                            if let Some(use_bc7) = mid_piggyback_bc7 {
                                                saw_hero_mid_piggyback = true;
                                                mid_completed_sink.push(MidTileWorkResult {
                                                    generation: mid_gen,
                                                    image_id: id,
                                                    visual_hash: vhash,
                                                    from_hero_piggyback: true,
                                                    tile: Some(make_test_mid_tile_fmt(
                                                        UVec2::splat(1024),
                                                        use_bc7,
                                                        mid_alpha,
                                                    )),
                                                    piggyback_base: None,
                                                    cancel: CancelToken::new(),
                                                });
                                            }
                                        }
                                    }
                                },
                                |loader, image_id, use_bc1, tiers| {
                                    let tile = (base_outcome != 0).then(|| {
                                        make_test_base_tile_fmt(
                                            UVec2::splat(1024),
                                            use_bc1,
                                            base_alpha,
                                        )
                                    });
                                    let dispatched =
                                        loader.mock_dispatch_image_id(image_id, tiers, tile);
                                    if dispatched {
                                        saw_scheduler_base_dispatch = true;
                                    }
                                    dispatched
                                },
                                |loader, image_id, use_bc7, piggyback_base_bc1, tiers| {
                                    let tile = (mid_outcome != 0).then(|| {
                                        make_test_mid_tile_fmt(
                                            UVec2::splat(1024),
                                            use_bc7,
                                            mid_alpha,
                                        )
                                    });
                                    let pb_base = tile.as_ref().and_then(|_| {
                                        piggyback_base_bc1.map(|bc1| {
                                            saw_mid_base_piggyback = true;
                                            make_test_base_tile_fmt(
                                                UVec2::splat(1024),
                                                bc1,
                                                base_alpha,
                                            )
                                        })
                                    });
                                    let dispatched = loader
                                        .mock_dispatch_image_id(image_id, tiers, tile, pb_base);
                                    if dispatched {
                                        saw_scheduler_mid_dispatch = true;
                                    }
                                    dispatched
                                },
                            );
                        }
                        q.apply(world);
                        world.insert_resource(st);
                        world.insert_resource(pause_menu);
                        world.insert_resource(navigation);
                        world.insert_resource(view_bounds);
                        world.insert_resource(imgs);
                        world.insert_resource(mats);
                        world.insert_resource(cloud);
                        world.insert_resource(atlas);
                        world.insert_resource(loader);
                        world.insert_resource(mid_loader);
                        world.insert_resource(tiers);
                    }
                    // Audit while newly dispatched Base/Mid/Hero workers are actively in_flight!
                    audit(app.world());
                    if step == 1 {
                        let world = app.world();
                        let state = world.resource::<ImageLoadingState>();
                        let mid = world.resource::<MidTileLoader>().in_flight_count();
                        assert!(mid >= 2, "one Mid job must survive hover preemption");
                        assert_eq!(
                            state.in_flight.len()
                                + world.resource::<BaseTileLoader>().in_flight_count()
                                + mid,
                            state.max_in_flight,
                            "hover must exercise a full worker pool"
                        );
                    }
                    if op == 0 {
                        app.update();
                    }
                }
                1 => {
                    // Ack a staged pending_ready Hero (atomic commit!).
                    let ack = {
                        let st = app.world().resource::<ImageLoadingState>();
                        st.pending_ready
                            .iter()
                            .next()
                            .map(|(&id, p)| (id, p.stage_gen))
                    };
                    if let Some((id, gen)) = ack {
                        app.world_mut()
                            .resource_mut::<HeroSurfaceReadinessBridge>()
                            .push_ready_ack_for_test(id, gen);
                        app.update();
                    }
                }
                2 => {
                    // Evict a loaded Hero.
                    let victim = app
                        .world()
                        .resource::<ImageLoadingState>()
                        .loaded
                        .keys()
                        .next()
                        .copied();
                    if let Some(id) = victim {
                        let world = app.world_mut();
                        let mut q = bevy::ecs::world::CommandQueue::default();
                        let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                        let mut imgs = world.remove_resource::<Assets<Image>>().unwrap();
                        let mut mats = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
                        let mut cloud = world.remove_resource::<PointCloud>().unwrap();
                        let mut atlas = world.remove_resource::<BaseBillboardAtlas>().unwrap();
                        let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                        {
                            let atlas_ready = world
                                .resource::<HeroSurfaceReadinessBridge>()
                                .atlas_pipeline_ready();
                            let mut commands = Commands::new(&mut q, world);
                            evict_loaded_billboard(
                                &mut commands,
                                &mut st,
                                id,
                                &mut imgs,
                                &mut mats,
                                &mut cloud,
                                Some(&mut atlas),
                                Some(&mut tiers),
                                atlas_ready,
                                EvictionCause::OverBudget,
                            );
                        }
                        q.apply(world);
                        world.insert_resource(st);
                        world.insert_resource(imgs);
                        world.insert_resource(mats);
                        world.insert_resource(cloud);
                        world.insert_resource(atlas);
                        world.insert_resource(tiers);
                    }
                }
                3 => {
                    // Install a Base tile directly or push a Base failure.
                    if splat_on || yielding || points.is_empty() {
                        continue;
                    }
                    let pt = points[(next_u32() as usize) % points.len()].clone();
                    if !pt.is_decodable() {
                        continue;
                    }
                    let id = pt.image_id;
                    if (next_u32() & 1) == 0 {
                        let world = app.world_mut();
                        let mut bridge = world.remove_resource::<BaseAtlasRenderBridge>().unwrap();
                        let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                        let mut loader = world.remove_resource::<BaseTileLoader>().unwrap();
                        let mut cloud = world.remove_resource::<PointCloud>().unwrap();
                        let st = world.remove_resource::<ImageLoadingState>().unwrap();
                        let mut atlas = world.resource_mut::<BaseBillboardAtlas>();
                        let bc1 = atlas.use_bc1();
                        let evicted = atlas.install_tile(
                            id,
                            make_test_base_tile_fmt(UVec2::splat(1024), bc1, (next_u32() & 1) == 0),
                            &mut bridge,
                            None,
                            Vec3::ZERO,
                            &mut tiers,
                        );
                        if atlas.has_tile(id) {
                            loader.mark_tiled(id, &mut tiers);
                            if !st.is_drawable(id) {
                                cloud.set_point_visible(id, false);
                            }
                        }
                        if let Some(vid) = evicted {
                            if !st.is_drawable(vid) && !atlas.has_any_tile(vid) {
                                cloud.set_point_visible(vid, true);
                            }
                        }
                        world.insert_resource(bridge);
                        world.insert_resource(tiers);
                        world.insert_resource(loader);
                        world.insert_resource(cloud);
                        world.insert_resource(st);
                    } else {
                        let vhash = crate::base_atlas::point_visual_hash(&pt);
                        app.world()
                            .resource::<BaseTileLoader>()
                            .push_completed_failure_for_test(id, vhash);
                        app.update();
                    }
                }
                4 => {
                    // Shared production `patch_billboard_point_stores` for layout-preserving
                    // metadata updates (visual rev bump or score flip; decodable flips route
                    // through full rebuild just like `delta_preserves_layout` in production).
                    if splat_on || points.is_empty() {
                        continue;
                    }
                    let idx = (next_u32() as usize) % points.len();
                    let prev = points[idx].clone();
                    let mut next = prev.clone();
                    let flip_decodable = (next_u32() % 3) == 1;
                    if flip_decodable {
                        let new_dec = !prev.is_decodable();
                        next.status = if new_dec {
                            PointStatus::Ready
                        } else {
                            PointStatus::Unexplored
                        };
                        next.display_face_path = new_dec.then(|| {
                            format!("/img_{}_r{}.png", next.image_id, next.media_rev).into()
                        });
                        points[idx] = next;
                        let world = app.world_mut();
                        let mut q = bevy::ecs::world::CommandQueue::default();
                        let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                        let mut imgs = world.remove_resource::<Assets<Image>>().unwrap();
                        let mut mats = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
                        if let Some(retired) = st.update_points(points.clone()) {
                            let mut commands = Commands::new(&mut q, world);
                            for r in retired {
                                r.surface_assets.remove(&mut imgs, &mut mats);
                                commands.entity(r.entity).despawn();
                            }
                        }
                        q.apply(world);
                        world.insert_resource(st);
                        world.insert_resource(imgs);
                        world.insert_resource(mats);
                        run_shared_rebuild(world, &points, true, false);
                    } else {
                        if (next_u32() & 1) == 0 {
                            next.media_rev += 1;
                            if next.is_decodable() {
                                next.display_face_path = Some(
                                    format!("/img_{}_r{}.png", next.image_id, next.media_rev)
                                        .into(),
                                );
                            }
                        } else {
                            next.score = if prev.score.is_some() {
                                None
                            } else {
                                Some(0.8)
                            };
                        }
                        points[idx] = next.clone();
                        let world = app.world_mut();
                        let mut q = bevy::ecs::world::CommandQueue::default();
                        let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                        let mut cloud = world.remove_resource::<PointCloud>().unwrap();
                        let mut imgs = world.remove_resource::<Assets<Image>>().unwrap();
                        let mut mats = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
                        let mut atlas = world.remove_resource::<BaseBillboardAtlas>().unwrap();
                        let mut loader = world.remove_resource::<BaseTileLoader>().unwrap();
                        let mut mid_loader = world.remove_resource::<MidTileLoader>().unwrap();
                        let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                        {
                            let atlas_ready = world
                                .resource::<HeroSurfaceReadinessBridge>()
                                .atlas_pipeline_ready();
                            let mut commands = Commands::new(&mut q, world);
                            let _ = patch_billboard_point_stores(
                                &mut commands,
                                &prev,
                                &next,
                                &mut st,
                                &mut cloud,
                                &mut imgs,
                                &mut mats,
                                Some(&mut atlas),
                                Some(&mut loader),
                                Some(&mut mid_loader),
                                None,
                                None,
                                atlas_ready,
                                &mut tiers,
                            );
                        }
                        q.apply(world);
                        world.insert_resource(st);
                        world.insert_resource(cloud);
                        world.insert_resource(imgs);
                        world.insert_resource(mats);
                        world.insert_resource(atlas);
                        world.insert_resource(loader);
                        world.insert_resource(mid_loader);
                        world.insert_resource(tiers);
                    }
                }
                5 => {
                    // Shared production 5-step derivation `update_points` rebuild.
                    if splat_on {
                        continue;
                    }
                    let mut next_points = Vec::new();
                    for id in 0..14usize {
                        let roll = next_u32() % 5;
                        if roll == 0 {
                            continue;
                        }
                        let rev = u64::from((step + roll) % 3);
                        let key_ver = u64::from(roll == 1);
                        let decodable = roll != 2;
                        next_points.push(make_pt(id, rev, decodable, key_ver));
                    }
                    points = next_points;
                    let world = app.world_mut();
                    let mut q = bevy::ecs::world::CommandQueue::default();
                    let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                    let mut imgs = world.remove_resource::<Assets<Image>>().unwrap();
                    let mut mats = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
                    if let Some(retired) = st.update_points(points.clone()) {
                        let mut commands = Commands::new(&mut q, world);
                        for r in retired {
                            r.surface_assets.remove(&mut imgs, &mut mats);
                            commands.entity(r.entity).despawn();
                        }
                    }
                    q.apply(world);
                    world.insert_resource(st);
                    world.insert_resource(imgs);
                    world.insert_resource(mats);
                    run_shared_rebuild(world, &points, true, false);
                }
                6 | 13 => {
                    // Dynamic Base + Mid budget shrink / grow AND `max_texture_side` 0 <-> 512 toggles.
                    if splat_on {
                        continue;
                    }
                    if op == 13 {
                        active_max_side = if active_max_side == 512 { 0 } else { 512 };
                    } else {
                        active_budget = match next_u32() % 3 {
                            0 => 0,
                            1 => 512 * 1024 * 1024,
                            _ => 2048 * 1024 * 1024,
                        };
                    }
                    let effective_budget = if yielding { 0 } else { active_budget };
                    let world = app.world_mut();
                    let mut bridge = world.remove_resource::<BaseAtlasRenderBridge>().unwrap();
                    let mut base_mats = world
                        .remove_resource::<Assets<crate::base_atlas::BaseBillboardMaterial>>()
                        .unwrap();
                    let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                    let mut loader = world.remove_resource::<BaseTileLoader>().unwrap();
                    let mut mid_loader = world.remove_resource::<MidTileLoader>().unwrap();
                    let mut cloud = world.remove_resource::<PointCloud>().unwrap();
                    let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                    st.configure_encoding(encoding, active_max_side);
                    let hero_side_cap = st.effective_hero_side_cap();
                    let mut atlas = world.resource_mut::<BaseBillboardAtlas>();
                    let enf = atlas.enforce_budget_tiered(
                        effective_budget,
                        hero_side_cap,
                        true,
                        None,
                        None,
                        Vec3::ZERO,
                        &mut bridge,
                        &mut base_mats,
                        None,
                        &mut tiers,
                    );
                    for &id in enf.evicted_base.iter().chain(enf.evicted_mid.iter()) {
                        if !st.is_drawable(id) && !atlas.has_any_tile(id) {
                            cloud.set_point_visible(id, true);
                        }
                    }
                    if atlas.mid_max_tile_capacity() == 0 {
                        mid_loader.cancel_workers_keep_pending(&mut tiers);
                    }
                    if (!enf.evicted_base.is_empty() || enf.base_grew) && !yielding {
                        loader.requeue_missing(&points, None, &atlas, &mut tiers);
                    }
                    if (!enf.evicted_mid.is_empty() || enf.mid_grew) && !yielding {
                        mid_loader.requeue_missing(&points, None, &atlas, &mut tiers);
                    }
                    world.insert_resource(bridge);
                    world.insert_resource(base_mats);
                    world.insert_resource(tiers);
                    world.insert_resource(loader);
                    world.insert_resource(mid_loader);
                    world.insert_resource(cloud);
                    world.insert_resource(st);
                }
                7 => {
                    // GPU yield enter / exit.
                    yielding = !yielding;
                    let world = app.world_mut();
                    let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                    let mut loader = world.remove_resource::<BaseTileLoader>().unwrap();
                    let mut mid_loader = world.remove_resource::<MidTileLoader>().unwrap();
                    let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                    let atlas = world.remove_resource::<BaseBillboardAtlas>().unwrap();
                    let mut imgs = world.remove_resource::<Assets<Image>>().unwrap();
                    let mut mats = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
                    st.set_session_gpu_policy(if yielding { 0 } else { active_budget }, yielding);
                    if yielding {
                        cancel_all_pending_ready(&mut st, &mut imgs, &mut mats, Some(&mut tiers));
                        loader.cancel_workers_keep_pending(&mut tiers);
                        mid_loader.cancel_workers_keep_pending(&mut tiers);
                    } else if !splat_on {
                        loader.requeue_missing(&points, None, &atlas, &mut tiers);
                        mid_loader.requeue_missing(&points, None, &atlas, &mut tiers);
                    }
                    world.insert_resource(st);
                    world.insert_resource(loader);
                    world.insert_resource(mid_loader);
                    world.insert_resource(tiers);
                    world.insert_resource(atlas);
                    world.insert_resource(imgs);
                    world.insert_resource(mats);
                }
                8 => {
                    // Splat toggle (active -> inactive -> active handoff via shared helper).
                    splat_on = !splat_on;
                    let world = app.world_mut();
                    let mut q = bevy::ecs::world::CommandQueue::default();
                    let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                    let mut imgs = world.remove_resource::<Assets<Image>>().unwrap();
                    let mut mats = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
                    let mut base_mats = world
                        .remove_resource::<Assets<crate::base_atlas::BaseBillboardMaterial>>()
                        .unwrap();
                    let mut atlas = world.remove_resource::<BaseBillboardAtlas>().unwrap();
                    let mut bridge = world.remove_resource::<BaseAtlasRenderBridge>().unwrap();
                    let mut loader = world.remove_resource::<BaseTileLoader>().unwrap();
                    let mut mid_loader = world.remove_resource::<MidTileLoader>().unwrap();
                    let mut cloud = world.remove_resource::<PointCloud>().unwrap();
                    let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                    if splat_on {
                        let entities: Vec<Entity> = st.loaded.values().map(|r| r.entity).collect();
                        let mut commands = Commands::new(&mut q, world);
                        for e in entities {
                            commands.entity(e).despawn();
                        }
                        st.clear_staged_uploads(&mut imgs, &mut mats);
                        st.reset_with_pending(
                            PreparedPendingIndex::new(points.clone()),
                            active_budget,
                            4,
                            active_max_side,
                        );
                        loader.cancel_all(&mut tiers);
                        mid_loader.cancel_all(&mut tiers);
                        tiers.rebuild_for_points(&[], false, |_| 0);
                        atlas.set_active(false, &mut bridge, &mut base_mats, &mut tiers);
                        for p in &points {
                            cloud.set_point_visible(p.image_id, true);
                        }
                        q.apply(world);
                        world.insert_resource(st);
                        world.insert_resource(imgs);
                        world.insert_resource(mats);
                        world.insert_resource(base_mats);
                        world.insert_resource(atlas);
                        world.insert_resource(bridge);
                        world.insert_resource(loader);
                        world.insert_resource(mid_loader);
                        world.insert_resource(cloud);
                        world.insert_resource(tiers);
                    } else {
                        st.reset_with_pending(
                            PreparedPendingIndex::new(points.clone()),
                            active_budget,
                            4,
                            active_max_side,
                        );
                        atlas.set_active(true, &mut bridge, &mut base_mats, &mut tiers);
                        q.apply(world);
                        world.insert_resource(st);
                        world.insert_resource(imgs);
                        world.insert_resource(mats);
                        world.insert_resource(base_mats);
                        world.insert_resource(atlas);
                        world.insert_resource(bridge);
                        world.insert_resource(loader);
                        world.insert_resource(mid_loader);
                        world.insert_resource(cloud);
                        world.insert_resource(tiers);
                        run_shared_rebuild(world, &points, false, true);
                    }
                }
                9 => {
                    // Drive pending_ready terminal expiry when a surface is staged.
                    if !splat_on
                        && !yielding
                        && !app
                            .world()
                            .resource::<ImageLoadingState>()
                            .pending_ready
                            .is_empty()
                    {
                        app.world_mut()
                            .resource_mut::<HeroSurfaceReadinessBridge>()
                            .set_hero_pipeline_ready_for_test(true);
                        for p in app
                            .world_mut()
                            .resource_mut::<ImageLoadingState>()
                            .pending_ready
                            .values_mut()
                        {
                            p.pending_frames = MAX_PENDING_READY_FRAMES - 1;
                        }
                        app.update();
                    }
                }
                10 => {
                    // Cancel a staged pending_ready Hero.
                    let staged = app
                        .world()
                        .resource::<ImageLoadingState>()
                        .pending_ready
                        .keys()
                        .next()
                        .copied();
                    if let Some(id) = staged {
                        let world = app.world_mut();
                        let mut st = world.remove_resource::<ImageLoadingState>().unwrap();
                        let mut imgs = world.remove_resource::<Assets<Image>>().unwrap();
                        let mut mats = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
                        let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                        cancel_pending_ready_hero(
                            &mut st,
                            id,
                            &mut imgs,
                            &mut mats,
                            Some(&mut tiers),
                            true,
                        );
                        world.insert_resource(st);
                        world.insert_resource(imgs);
                        world.insert_resource(mats);
                        world.insert_resource(tiers);
                    }
                }
                14 => {
                    // Push a Mid completion failure or Hero->Mid piggyback directly.
                    if splat_on || yielding || points.is_empty() {
                        continue;
                    }
                    let pt = points[(next_u32() as usize) % points.len()].clone();
                    if !pt.is_decodable() {
                        continue;
                    }
                    let id = pt.image_id;
                    let vhash = point_visual_hash(&pt);
                    let use_bc7 = app.world().resource::<BaseBillboardAtlas>().mid_use_bc7();
                    if (next_u32() & 1) == 0 {
                        app.world()
                            .resource::<MidTileLoader>()
                            .push_completed_for_test(id, vhash, false, None, None);
                    } else {
                        app.world()
                            .resource::<MidTileLoader>()
                            .push_completed_for_test(
                                id,
                                vhash,
                                true,
                                Some(make_test_mid_tile_fmt(
                                    UVec2::splat(1024),
                                    use_bc7,
                                    (next_u32() & 1) == 0,
                                )),
                                None,
                            );
                    }
                    app.update();
                }
                _ => {
                    // Mock disk-cache hydration (hit or miss -> sets `ST_CACHED_BASE`
                    // + pushes completion -> audits before AND after `receive_base_tiles`).
                    if splat_on || yielding || points.is_empty() {
                        continue;
                    }
                    let start = (next_u32() as usize) % points.len();
                    let found = (0..points.len()).find_map(|off| {
                        let pt = &points[(start + off) % points.len()];
                        if !pt.is_decodable() {
                            return None;
                        }
                        let id = pt.image_id;
                        let atlas = app.world().resource::<BaseBillboardAtlas>();
                        let tiers = app.world().resource::<BillboardTierStore>();
                        (atlas.is_active()
                            && !atlas.has_tile(id)
                            && tiers.contains(id)
                            && !tiers.is_staged_base(id)
                            && !tiers.is_base_in_flight(id)
                            && !tiers.is_base_failed(id))
                        .then(|| (pt.clone(), atlas.use_bc1()))
                    });
                    if let Some((pt, use_bc1)) = found {
                        let id = pt.image_id;
                        let vhash = crate::base_atlas::point_visual_hash(&pt);
                        let tile = ((next_u32() & 1) == 0)
                            .then(|| make_test_base_tile_fmt(UVec2::splat(1024), use_bc1, false));
                        let world = app.world_mut();
                        let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
                        world
                            .resource::<BaseTileLoader>()
                            .push_hydration_result_for_test(id, vhash, tile, &mut tiers);
                        world.insert_resource(tiers);
                        saw_hydration = true;
                        audit(app.world());
                        app.update();
                    }
                }
            }
            // Mechanical anti-drift + visibility mutual-exclusion assertion after EVERY step!
            audit(app.world());
        }

        assert!(
            saw_scheduler_hero_dispatch,
            "property test must exercise real scheduler Hero dispatch"
        );
        assert!(
            saw_scheduler_base_dispatch,
            "property test must exercise real scheduler Base dispatch"
        );
        assert!(
            saw_scheduler_mid_dispatch,
            "property test must exercise real scheduler Mid dispatch"
        );
        assert!(
            saw_hero_mid_piggyback,
            "property test must exercise Hero->Mid piggybacks"
        );
        assert!(
            saw_mid_base_piggyback,
            "property test must exercise Mid->Base piggybacks"
        );
        assert!(
            saw_hover_preempt_mid,
            "property test must exercise hovered Hero preempting in-flight Mid"
        );
        assert!(
            saw_hydration,
            "property test must exercise ST_CACHED_BASE hydration lifecycle"
        );
    }

    #[test]
    fn expired_hero_refresh_preserves_old_visual_and_aspect_ratio_and_retries_on_reload() {
        let mut p_v1 = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        p_v1.point_key = Some("item-1".into());
        p_v1.display_face_path = Some("/img_1_v1.png".into());
        p_v1.source_size = Some(UVec2::new(512, 256));
        p_v1.media_rev = 0;

        let mut app = deferred_readiness_test_app(vec![p_v1.clone()], 64 * 1024 * 1024);
        let (entity, _) = make_test_resident(app.world_mut(), p_v1.clone());
        let old_visual = p_v1.visual();
        {
            let world = app.world_mut();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            let st = world.resource::<ImageLoadingState>();
            tiers.rebuild_for_points(std::slice::from_ref(&p_v1), false, |p| {
                st.point_texture_bytes(p)
            });
            st.sync_hero_bits(&mut tiers);
            world.insert_resource(tiers);
        }

        // Patch metadata to visual V2 (different aspect 1024x1024, media_rev 1).
        let mut p_v2 = p_v1.clone();
        p_v2.display_face_path = Some("/img_1_v2.png".into());
        p_v2.source_size = Some(UVec2::new(1024, 1024));
        p_v2.media_rev = 1;
        {
            let world = app.world_mut();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            let mut st = world.resource_mut::<ImageLoadingState>();
            assert!(st.patch_point_metadata(&p_v1, &p_v2).is_none());
            tiers.patch_point(&p_v2, false, st.point_texture_bytes(&p_v2), true);
            st.sync_hero_bits_for_id(1, &mut tiers);
            assert!(st.is_revised_resident(1));
            assert_eq!(tiers.revised_hero_count(), 1);
            push_test_hero_completion(&mut st, p_v2.clone(), 64, 64, vec![1]);
            tiers.set_hero_in_flight(1, true);
            world.insert_resource(tiers);
        }
        app.update();
        assert!(app
            .world()
            .resource::<ImageLoadingState>()
            .is_pending_ready(1));

        // Drive terminal expiry of the staged V2 refresh.
        app.world_mut()
            .resource_mut::<HeroSurfaceReadinessBridge>()
            .set_hero_pipeline_ready_for_test(true);
        app.world_mut()
            .resource_mut::<ImageLoadingState>()
            .pending_ready
            .get_mut(&1)
            .unwrap()
            .pending_frames = MAX_PENDING_READY_FRAMES - 1;
        app.update();

        // After expiry: old visual V1 stays on `record.visual`, V2 is recorded in
        // `failed`, `is_revised_resident` is false (no dispatch loop), and old
        // aspect ratio `512x256` is preserved across subsequent metadata syncs.
        {
            let st = app.world().resource::<ImageLoadingState>();
            let tiers = app.world().resource::<BillboardTierStore>();
            assert!(
                st.loaded[&1].visual == old_visual,
                "abandoning a Hero refresh must NOT overwrite record.visual"
            );
            assert!(st.is_failed(1));
            assert!(!st.is_revised_resident(1));
            assert_eq!(tiers.revised_hero_count(), 0);
            assert_eq!(
                st.decode_backlog_with_tiers(Some(tiers)),
                st.decode_backlog()
            );
        }
        let mut p_v2_scored = p_v2.clone();
        p_v2_scored.score = Some(0.9);
        {
            let world = app.world_mut();
            let st = world.remove_resource::<ImageLoadingState>().unwrap();
            let mut billboard = world.get_mut::<MediaBillboard>(entity).unwrap();
            st.sync_resident_billboard_metadata(&mut billboard, &p_v2_scored);
            assert_eq!(
                billboard.source_size,
                Some(UVec2::new(512, 256)),
                "preserved old GPU surface must keep its 512x256 aspect ratio after expired refresh"
            );
            world.insert_resource(st);
        }

        // Next catalog reload (`update_points`) drops `failed` for loaded IDs so V2
        // retries cleanly since `record.visual` still holds V1!
        {
            let world = app.world_mut();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            let mut st = world.resource_mut::<ImageLoadingState>();
            let retired = st.update_points(vec![p_v2_scored.clone()]).unwrap();
            assert!(retired.is_empty());
            assert!(
                !st.is_failed(1),
                "catalog reload must drop failed refresh marker for loaded residents"
            );
            assert!(
                st.is_revised_resident(1),
                "resident whose record.visual stayed V1 must become revised again on reload"
            );
            tiers.rebuild_for_points(std::slice::from_ref(&p_v2_scored), st.any_scored(), |p| {
                st.point_texture_bytes(p)
            });
            st.sync_hero_bits(&mut tiers);
            assert_eq!(tiers.revised_hero_count(), 1);
            let bounds = ViewBounds::default();
            let view = ClassifierView {
                scheduling: SchedulingView {
                    position: Vec3::ZERO,
                    forward: Vec3::NEG_Z,
                    lookahead_position: Vec3::ZERO,
                },
                bounds: &bounds,
                reference_distance: 4.0,
                focal_length_px: 1200.0,
                billboard_world_size: 1.0,
                hovered_image_id: None,
                motion_rate: 0.0,
            };
            let out = tiers.classify_frame(
                &view,
                64 * 1024 * 1024,
                st.committed_texture_bytes(),
                &HashSet::new(),
                false,
                0,
                0,
                4,
            );
            assert_eq!(out.dispatches.len(), 1);
            assert_eq!(out.dispatches[0].image_id, 1);
            assert_eq!(out.dispatches[0].tier, BillboardTier::Hero);
            assert!(out.dispatches[0].is_replacement);
            world.insert_resource(tiers);
        }
    }

    #[test]
    fn decode_backlog_with_tiers_matches_resident_replacements_across_hero_lifecycle() {
        let mut p1 = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        p1.point_key = Some("item-1".into());
        p1.display_face_path = Some("/img_1_v1.png".into());
        p1.source_size = Some(UVec2::splat(64));

        let mut app = deferred_readiness_test_app(vec![p1.clone()], 64 * 1024 * 1024);
        let _ = make_test_resident(app.world_mut(), p1.clone());
        app.world_mut()
            .resource_mut::<ImageLoadingState>()
            .pending
            .remove(1);
        {
            let world = app.world_mut();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            let st = world.resource::<ImageLoadingState>();
            tiers.rebuild_for_points(std::slice::from_ref(&p1), false, |p| {
                st.point_texture_bytes(p)
            });
            st.sync_hero_bits(&mut tiers);
            assert_eq!(tiers.revised_hero_count(), 0);
            assert_eq!(st.decode_backlog_with_tiers(Some(&tiers)), 0);
            assert_eq!(st.decode_backlog(), 0);
            world.insert_resource(tiers);
        }

        // Revise visual -> both `decode_backlog_with_tiers` and fallback report 1.
        let mut p1_v2 = p1.clone();
        p1_v2.media_rev = 1;
        p1_v2.display_face_path = Some("/img_1_v2.png".into());
        {
            let world = app.world_mut();
            let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
            let mut st = world.resource_mut::<ImageLoadingState>();
            assert!(st.patch_point_metadata(&p1, &p1_v2).is_none());
            tiers.patch_point(&p1_v2, false, st.point_texture_bytes(&p1_v2), true);
            st.sync_hero_bits_for_id(1, &mut tiers);
            assert_eq!(tiers.revised_hero_count(), 1);
            assert_eq!(st.decode_backlog_with_tiers(Some(&tiers)), 1);
            assert_eq!(st.decode_backlog(), 1);

            // Once in-flight, revised_hero_count drops to 0 so active work isn't double-counted.
            let _cancel = st.register_simulated_in_flight(p1_v2.clone(), 0, vec![1]);
            tiers.set_hero_in_flight(1, true);
            assert_eq!(tiers.revised_hero_count(), 0);
            assert_eq!(
                st.decode_backlog_with_tiers(Some(&tiers)),
                st.decode_backlog()
            );
            assert_eq!(st.decode_backlog_with_tiers(Some(&tiers)), 1);
            world.insert_resource(tiers);
        }
    }

    /// Runs `budget` for `frames` frames of `base` plus the time the previous
    /// frame's full allowance takes to upload, returning the last frame time.
    fn run_uploading(
        budget: &mut FrameUploadBudget,
        frames: usize,
        base: Duration,
        upload_per_mib: Duration,
    ) -> Duration {
        let mut frame = base;
        for _ in 0..frames {
            budget.pace(frame);
            frame = base + upload_per_mib.mul_f64(budget.limit_bytes() as f64 / 1_048_576.0);
        }
        frame
    }

    #[test]
    fn upload_rate_per_second_does_not_depend_on_frame_rate() {
        for fps in [60usize, 90, 144, 240] {
            let mut budget = FrameUploadBudget::default();
            run_uploading(
                &mut budget,
                20,
                Duration::from_secs_f64(1.0 / fps as f64),
                Duration::ZERO,
            );
            let per_second = budget.limit_bytes() * fps;
            assert!(
                per_second.abs_diff(BILLBOARD_GPU_UPLOAD_BYTES_PER_SECOND) < 1024 * 1024,
                "{fps} fps uploads {per_second} bytes per second"
            );
            // The raised limit is what the tiers may actually spend.
            budget.begin_frame(false, false, true);
            assert!(budget.can_upload_hero(budget.limit_bytes()));
            budget.record_hero(budget.limit_bytes());
            assert!(!budget.can_upload_base(1) && !budget.can_upload_mid(1));
        }
        // Faster displays keep the whole per-frame allowance.
        let mut budget = FrameUploadBudget::default();
        run_uploading(
            &mut budget,
            20,
            Duration::from_secs_f64(1.0 / 500.0),
            Duration::ZERO,
        );
        assert_eq!(budget.limit_bytes(), BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME);
    }

    #[test]
    fn slow_frames_do_not_feed_back_into_bigger_uploads() {
        let refresh = Duration::from_secs_f64(1.0 / 240.0);
        let mut budget = FrameUploadBudget::default();
        run_uploading(&mut budget, 20, refresh, Duration::ZERO);
        let settled = budget.limit_bytes();

        // A hitch earns nothing, on any of its frames or the ones after it.
        for frame in [Duration::from_millis(200); 4]
            .into_iter()
            .chain([refresh; 20])
        {
            budget.pace(frame);
            assert_eq!(budget.limit_bytes(), settled);
        }

        // Uploads that take frame time settle instead of growing, and the
        // limit comes back down after a long stall.
        let upload_per_mib = Duration::from_micros(250);
        let base = Duration::from_millis(6);
        let steady = run_uploading(&mut budget, 200, base, upload_per_mib);
        assert!(steady < Duration::from_millis(9), "settled at {steady:?}");
        run_uploading(&mut budget, 30, Duration::from_millis(300), upload_per_mib);
        let recovered = run_uploading(&mut budget, 200, base, upload_per_mib);
        assert!(recovered.abs_diff(steady) < Duration::from_micros(50));

        // A link too slow to ever settle stops at the ceiling.
        run_uploading(&mut budget, 200, base, Duration::from_millis(50));
        assert_eq!(
            budget.limit_bytes(),
            BILLBOARD_GPU_UPLOAD_MAX_BYTES_PER_FRAME
        );
    }

    #[test]
    fn frame_upload_budget_reserves_base_and_mid_floors_and_counts_piggybacks() {
        use crate::media_decode::{BASE_TILE_BC1_BYTES, MID_TILE_BC7_BYTES, MID_TILE_RGBA8_BYTES};

        // 1. A 3 MiB Hero (> hero_cap = 4 MiB - Base floor - Mid floor) is
        //    admitted alone on an empty frame, and Base/Mid NEVER push combined
        //    uploads above the 4 MiB cap (no 4.55 MiB overshoot!). Any floor
        //    starved on frame 1 defers oversized Hero on frame 2 so Base & Mid
        //    drain their full guaranteed floors strictly inside 4 MiB!
        let mut budget = FrameUploadBudget::default();
        budget.begin_frame(true, true, true);
        let hero_3mib = 3 * 1024 * 1024usize;
        assert!(budget.can_upload_hero(hero_3mib));
        budget.record_hero(hero_3mib);
        assert!(
            !budget.can_upload_hero(1024),
            "second Hero must not join a >hero_cap Hero on the same frame"
        );
        let mut base_f1 = 0usize;
        while budget.can_upload_base(BASE_TILE_BC1_BYTES) {
            budget.record_base(BASE_TILE_BC1_BYTES);
            base_f1 += 1;
        }
        budget.note_base_blocked();
        assert!(base_f1 >= 64);
        let mut mid_f1 = 0usize;
        while budget.can_upload_mid(MID_TILE_BC7_BYTES) {
            budget.record_mid(MID_TILE_BC7_BYTES);
            mid_f1 += 1;
        }
        budget.note_mid_blocked();
        assert!(
            budget.total_uploaded_bytes() <= BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME,
            "3 MiB Hero + Base + Mid frame must NEVER exceed 4 MiB (got {})",
            budget.total_uploaded_bytes()
        );
        assert!(mid_f1 < 2, "Mid floor was starved on the 3 MiB Hero frame");

        // Frame 2: oversized Hero defers so Base (>=64) + Mid (>=2) drain cleanly <= 4 MiB.
        budget.begin_frame(true, true, true);
        assert!(
            !budget.can_upload_hero(hero_3mib),
            "oversized Hero must yield 1 frame after starving Mid floor"
        );
        let mut base_f2 = 0usize;
        while budget.can_upload_base(BASE_TILE_BC1_BYTES) {
            budget.record_base(BASE_TILE_BC1_BYTES);
            base_f2 += 1;
        }
        let mut mid_f2 = 0usize;
        while budget.can_upload_mid(MID_TILE_BC7_BYTES) {
            budget.record_mid(MID_TILE_BC7_BYTES);
            mid_f2 += 1;
        }
        assert!(base_f2 >= 64);
        assert!(mid_f2 >= 2);
        assert!(budget.total_uploaded_bytes() <= BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME);

        // 2. Truly oversized 8.9 MiB Hero uploads alone on frame 3; its
        //    optional `Hero -> Base` piggyback MUST NOT pass `can_upload_base`
        //    on that oversized frame! Frame 4 gives RGBA8 Mid (1,398,080 B)
        //    its full floor without optional Base piggyback blocking Mid!
        budget.begin_frame(true, true, false);
        let huge_hero = 8_900_000usize;
        assert!(budget.can_upload_hero(huge_hero));
        budget.record_hero(huge_hero);
        assert!(
            !budget.can_upload_base(BASE_TILE_BC1_BYTES),
            "Hero -> Base piggyback must be blocked after an oversized Hero upload"
        );
        budget.note_base_blocked();
        assert!(!budget.can_upload_mid(MID_TILE_RGBA8_BYTES));
        budget.note_mid_blocked();
        assert_eq!(budget.total_uploaded_bytes(), huge_hero);

        budget.begin_frame(true, true, false);
        assert!(!budget.can_upload_hero(huge_hero));
        assert!(budget.can_upload_mid(MID_TILE_RGBA8_BYTES));
        budget.record_mid(MID_TILE_RGBA8_BYTES);
        assert!(budget.total_uploaded_bytes() <= BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME);

        // 3. Normal frame with ordinary Hero (<= hero_cap) + Base + Mid + piggybacks
        //    uploads all three strictly <= 4 MiB on the exact same frame!
        budget.begin_frame(true, true, true);
        let hero_bytes = 2_000_000usize;
        assert!(budget.can_upload_hero(hero_bytes + BASE_TILE_BC1_BYTES));
        budget.record_hero(hero_bytes);
        budget.record_hero_base_piggyback(BASE_TILE_BC1_BYTES);
        // Second 2 MiB Hero would violate Hero's post-floor cap (`4 MiB - 1400 KiB`).
        assert!(!budget.can_upload_hero(hero_bytes));

        let mut normal_base = 0usize;
        while budget.can_upload_base(BASE_TILE_BC1_BYTES) {
            budget.record_base(BASE_TILE_BC1_BYTES);
            normal_base += 1;
        }
        assert!(normal_base >= 64);

        let mut normal_mid = 0usize;
        while budget.can_upload_mid(MID_TILE_BC7_BYTES) {
            budget.record_mid(MID_TILE_BC7_BYTES);
            if budget.can_upload_base(BASE_TILE_BC1_BYTES) {
                budget.record_mid_base_piggyback(BASE_TILE_BC1_BYTES);
            }
            normal_mid += 1;
        }
        assert!(normal_mid >= 2);
        assert!(
            budget.total_uploaded_bytes() <= BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME,
            "combined uploads ({}) must stay <= 4 MiB ({})",
            budget.total_uploaded_bytes(),
            BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME
        );

        // 3. When Base and Mid are idle, Hero gets the full 4 MiB cap.
        budget.begin_frame(false, false, true);
        assert!(budget.can_upload_hero(2_000_000));
        budget.record_hero(2_000_000);
        assert!(budget.can_upload_hero(2_000_000));
        budget.record_hero(2_000_000);
        assert!(!budget.can_upload_hero(300_000));
    }

    #[test]
    fn evicting_hero_while_atlas_pipeline_not_ready_reveals_point_cloud() {
        let pt = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut base_mats = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        let mut pc_mats = Assets::<crate::point_cloud::PointCloudMaterial>::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(
            BillboardTextureEncoding {
                format: BillboardTextureFormat::Bc7,
                max_texture_side: 4096,
            },
            16,
        );
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(std::slice::from_ref(&pt), false, |_| 4 * 1024 * 1024);
        let mut cloud = PointCloud::default();
        let mut pc_bridge = crate::point_cloud::PointCloudRenderBridge::default();
        let mut state = ImageLoadingState::new(vec![pt.clone()], 64 * 1024 * 1024, 4, 0);
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            cloud.rebuild(
                &mut commands,
                &mut meshes,
                &buffers,
                &mut pc_mats,
                &mut pc_bridge,
                vec![crate::point_cloud::PointCloudPoint {
                    image_id: 1,
                    position: pt.position,
                    color: [1.0, 1.0, 1.0, 1.0],
                }],
                0.2,
            );
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut base_mats,
                &mut bridge,
                std::slice::from_ref(&pt),
                4.68,
                64 * 1024 * 1024,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        // Install Base tile, mark Hero resident, and hide PointCloud.
        atlas.install_tile(
            1,
            make_test_base_tile_fmt(UVec2::splat(1024), true, false),
            &mut bridge,
            None,
            Vec3::ZERO,
            &mut tiers,
        );
        assert!(atlas.has_any_tile(1));
        atlas.set_hidden_by_hero(1, true);
        cloud.set_point_visible(1, false);
        let entity = world.spawn_empty().id();
        state.loaded.insert(
            1,
            LoadedBillboardRecord {
                entity,
                visual: pt.visual(),
                resident_bytes: 1024,
                point: pt,
                texture_side: 64,
                texture_limit: 0,
                surface_assets: BillboardSurfaceAssets::default(),
            },
        );
        tiers.set_resident_hero(1, true, Some(1024));

        // Evict Hero while `atlas_pipeline_ready == false`: MUST reveal PointCloud
        // even though `atlas.has_any_tile(1)` is true!
        {
            let mut commands = Commands::new(&mut queue, &world);
            evict_loaded_billboard(
                &mut commands,
                &mut state,
                1,
                &mut images,
                &mut materials,
                &mut cloud,
                Some(&mut atlas),
                Some(&mut tiers),
                false,
                EvictionCause::OverBudget,
            );
        }
        queue.apply(&mut world);
        assert!(
            cloud.is_point_visible(1),
            "Hero demotion must reveal PointCloud when atlas_pipeline_ready is false"
        );
    }

    #[test]
    fn saturated_worker_pool_hovered_hero_preempts_in_flight_mid_via_scheduler() {
        use crate::mid_tile_loader::MidTileLoader;
        let p0 = {
            let mut p = test_point(10, Vec3::new(0.0, 0.0, -5.0));
            p.source_size = Some(UVec2::splat(2048));
            p
        };
        let p1 = {
            let mut p = test_point(11, Vec3::new(1.0, 0.0, -6.0));
            p.source_size = Some(UVec2::splat(2048));
            p
        };
        let points = vec![p0, p1];
        let encoding = BillboardTextureEncoding {
            format: BillboardTextureFormat::Bc7,
            max_texture_side: 4096,
        };
        let gib = 1024 * 1024 * 1024usize;
        // Max concurrency = 2; saturate ALL 2 worker slots with in-flight Mid jobs!
        let mut state = ImageLoadingState::new(points.clone(), 4 * gib, 2, 0);
        state.configure_encoding(encoding, 0);
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut base_mats = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        let mut bridge = BaseAtlasRenderBridge::default();
        let mut atlas = BaseBillboardAtlas::default();
        atlas.configure_device(encoding, 16);
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(&points, false, |p| state.point_texture_bytes(p));
        let mut cloud = PointCloud::default();
        let mut queue = bevy::ecs::world::CommandQueue::default();
        {
            let mut commands = Commands::new(&mut queue, &world);
            atlas.rebuild_for_points_with_cap(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut base_mats,
                &mut bridge,
                &points,
                4.68,
                4 * gib,
                0,
                false,
                &mut tiers,
            );
        }
        queue.apply(&mut world);

        let mut mid_loader = MidTileLoader::new();
        mid_loader.reset_for_points(&points, None, &atlas, &mut tiers);
        // Saturate both worker slots (`max_in_flight == 2`, `mid_in_flight == 2` -> `worker_slots == 0`!).
        assert!(mid_loader.mock_dispatch_image_id(10, &mut tiers, None, None));
        assert!(mid_loader.mock_dispatch_image_id(11, &mut tiers, None, None));
        assert_eq!(mid_loader.in_flight_count(), 2);
        assert!(tiers.is_mid_in_flight(10));

        let controls = BillboardControls::new(4096, 0);
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let nav = NavigationSettings::new(4.0, 4.68);
        let bounds = ViewBounds::default();
        let mut budget = DecodeBudget::new(4);
        let cam_t = Transform::IDENTITY;
        let fly = FlyCamera {
            yaw: 0.0,
            pitch: 0.0,
            sensitivity: 0.002,
            velocity: Vec3::ZERO,
            velocity_response: 6.5,
        };
        let mut hero_dispatched = Vec::new();
        {
            let mut commands = Commands::new(&mut queue, &world);
            schedule_tiered_billboard_loads_with_dispatch_3tier(
                &mut commands,
                &mut state,
                &controls,
                &pause_menu,
                None,
                &nav,
                &bounds,
                encoding,
                &mut budget,
                |_| None,
                Some((&cam_t, &fly)),
                1200.0,
                4.68,
                Some(10),
                0.0,
                true,
                &mut images,
                &mut materials,
                &mut cloud,
                Some(&mut atlas),
                None,
                Some(&mut mid_loader),
                &mut tiers,
                |st, point, limit, _, victims, _, _| {
                    hero_dispatched.push(point.image_id);
                    let _ = st.register_simulated_in_flight(point, limit, victims);
                },
                |_, _, _, _| false,
                |_, _, _, _, _| false,
            );
        }
        queue.apply(&mut world);

        assert_eq!(
            hero_dispatched,
            vec![10],
            "hovered Hero must preempt its in-flight Mid job even when worker pool is saturated (worker_slots == 0)"
        );
        assert!(
            !tiers.is_mid_in_flight(10),
            "preempted Mid job for hovered id=10 must be cancelled"
        );
        assert!(
            tiers.is_hero_in_flight(10),
            "hovered id=10 must now be in-flight as Hero"
        );
        assert!(
            tiers.is_mid_in_flight(11),
            "non-hovered in-flight Mid job id=11 must remain untouched"
        );
    }

    #[test]
    fn worker_raii_guards_release_on_panic_and_piggyback_tail_gates_admission_and_yield() {
        // End-to-end panic unwind test across BOTH active and GPU-yield states:
        // a panicking Hero task must decrement `decode_workers`, push a failed
        // completion into `state.completed`, allow `receive_image_loads` to
        // clear `in_flight`, reservations, and `tiers.hero_in_flight`, and
        // unblock `yield_complete()`.
        for gpu_yield in [false, true] {
            let mut p = test_point(7, Vec3::new(0.0, 0.0, -5.0));
            p.source_size = Some(UVec2::new(1024, 1024));
            let mut state = ImageLoadingState::new(vec![p.clone()], 64 * 1024 * 1024, 2, 0);
            state.ignore_receive_time_budget = true;
            if gpu_yield {
                state.set_session_gpu_policy_constrained(64 * 1024 * 1024, true, true);
            }
            let cancel = CancelToken::new();
            state.in_flight.insert(
                p.image_id,
                InFlightLoad {
                    point: p.clone(),
                    texture_limit: 2048,
                    cancel: cancel.clone(),
                    reserved_victims: vec![99],
                },
            );
            let mut tiers = BillboardTierStore::default();
            tiers.rebuild_for_points(std::slice::from_ref(&p), false, |_| 4 * 1024 * 1024);
            tiers.set_hero_in_flight(p.image_id, true);

            let guard = HeroWorkerGuard::new(
                Arc::clone(&state.decode_workers),
                state.completed.clone(),
                p.clone(),
                2048,
                cancel,
            );
            state
                .piggyback_tail_active
                .fetch_add(1, AtomicOrdering::AcqRel);
            let tail_guard = PiggybackTailGuard(Arc::clone(&state.piggyback_tail_active));
            assert!(!state.yield_complete());

            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _hero_guard = guard;
                let _tail_guard = tail_guard;
                panic!("simulated worker panic");
            }));
            assert!(unwind.is_err());
            assert_eq!(
                state.decode_workers.load(AtomicOrdering::Acquire),
                0,
                "HeroWorkerGuard must decrement decode_workers on unwind"
            );
            assert_eq!(
                state.piggyback_tail_active.load(AtomicOrdering::Acquire),
                0,
                "PiggybackTailGuard must decrement piggyback_tail_active on unwind"
            );
            assert!(
                !state.completed.is_empty(),
                "HeroWorkerGuard drop must enqueue panic fallback completion"
            );

            let mut app = App::new();
            let mut pause_menu = PauseMenuState::default();
            pause_menu.resume();
            let mut meshes = Assets::<Mesh>::default();
            let bb_mesh = BillboardMesh(meshes.add(Rectangle::new(1.0, 1.0)));
            app.insert_resource(state)
                .insert_resource(pause_menu)
                .insert_resource(bb_mesh)
                .insert_resource(BillboardWorldSize(4.68))
                .insert_resource(NavigationSettings::new(4.68, 20.0))
                .insert_resource(ViewBounds::default())
                .insert_resource(Assets::<Image>::default())
                .insert_resource(Assets::<StandardMaterial>::default())
                .insert_resource(PointCloud::default())
                .insert_resource(tiers)
                .add_systems(Update, receive_image_loads);
            app.update();

            let state = app.world().resource::<ImageLoadingState>();
            let tiers = app.world().resource::<BillboardTierStore>();
            assert!(
                state.in_flight.is_empty(),
                "receive_image_loads must remove panicked in_flight entry (gpu_yield={gpu_yield})"
            );
            assert!(
                !tiers.is_hero_in_flight(p.image_id),
                "tiers hero_in_flight bit must clear after panicked Hero completion"
            );
            assert!(
                state.yield_complete(),
                "yield_complete() must unblock after panicked Hero completion drains (gpu_yield={gpu_yield})"
            );
        }

        // Verify `piggyback_tail_active` blocks `yield_complete()` AND consumes a
        // scheduler worker slot in `schedule_tiered_billboard_loads`.
        let mut p = test_point(1, Vec3::new(0.0, 0.0, -5.0));
        p.source_size = Some(UVec2::new(1024, 1024));
        let mut state = ImageLoadingState::new(vec![p.clone()], 64 * 1024 * 1024, 1, 0);
        assert!(state.yield_complete());
        state
            .piggyback_tail_active
            .store(1, AtomicOrdering::Release);
        assert!(
            !state.yield_complete(),
            "yield_complete() must stay false while a post-Hero Mid piggyback tail is active"
        );

        let world = World::new();
        let mut queue = bevy::ecs::world::CommandQueue::default();
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let mut cloud = PointCloud::default();
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(std::slice::from_ref(&p), false, |_| 4 * 1024 * 1024);
        let controls = BillboardControls::new(4096, 64);
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let nav = NavigationSettings::new(4.68, 20.0);
        let bounds = ViewBounds::default();
        let encoding = BillboardTextureEncoding {
            format: BillboardTextureFormat::Bc7,
            max_texture_side: 4096,
        };
        let mut budget = DecodeBudget::new(1);
        let cam_t = Transform::from_translation(Vec3::ZERO);
        let fly = FlyCamera {
            yaw: 0.0,
            pitch: 0.0,
            sensitivity: 0.0025,
            velocity: Vec3::ZERO,
            velocity_response: 10.0,
        };
        let mut dispatched = Vec::new();
        {
            let mut commands = Commands::new(&mut queue, &world);
            schedule_tiered_billboard_loads_with_dispatch_3tier(
                &mut commands,
                &mut state,
                &controls,
                &pause_menu,
                None,
                &nav,
                &bounds,
                encoding,
                &mut budget,
                |_| None,
                Some((&cam_t, &fly)),
                1200.0,
                4.68,
                None,
                0.0,
                true,
                &mut images,
                &mut materials,
                &mut cloud,
                None,
                None,
                None,
                &mut tiers,
                |_, pt, _, _, _, _, _| dispatched.push(pt.image_id),
                |_, _, _, _| false,
                |_, _, _, _, _| false,
            );
        }
        assert!(
            dispatched.is_empty(),
            "with max_in_flight=1 and piggyback_tail_active=1, scheduler must not over-admit"
        );

        state
            .piggyback_tail_active
            .store(0, AtomicOrdering::Release);
        assert!(state.yield_complete());
    }

    #[cfg(unix)]
    #[test]
    fn a_video_still_given_up_part_way_is_not_the_files_fault() {
        let folder = crate::ffmpeg_pipe::test_support::TempDirGuard::new("hero_given_up");
        let cancel = CancelToken::new();
        let _ffmpeg = crate::media_decode::ffmpeg_cancelled_part_way(folder.path(), &cancel);
        let path: Arc<str> = folder.path().join("clip.mp4").to_string_lossy().into();
        std::fs::write(&*path, b"a video").unwrap();
        let mut point = test_point(1, Vec3::ZERO);
        (point.path, point.display_face_path) = (path.clone(), Some(path));
        let format = BillboardTextureFormat::Bc7;
        let (result, ..) =
            decode_and_encode_billboard(&point, 64, Some(0.0), format, None, None, false, &cancel);
        assert!(matches!(result, Err(LoadError::Stopped(_))));
    }

    #[cfg(unix)]
    #[test]
    fn hanging_video_still_worker_completes_and_marks_billboard_failed() {
        use crate::ffmpeg_pipe::test_support::{
            assert_single_pid_reaped, write_hanging_stand_in, TempDirGuard,
        };
        use crate::media_decode::VideoStillFfmpegGuard;

        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);

        let dir_guard = TempDirGuard::new("spatial_viewer_image_loading_hang");
        let dir = dir_guard.path();

        let pid_file = dir.join("pids.txt");
        let (script, _cleanup) = write_hanging_stand_in(dir, &pid_file);
        let _ffmpeg_guard = VideoStillFfmpegGuard::new(&script, Duration::from_millis(750));

        let video_path = dir.join("hang_loader.mp4");
        std::fs::write(&video_path, b"synthetic video").unwrap();
        let video_arc: Arc<str> = video_path.to_string_lossy().into();

        let mut point = test_point(42, Vec3::new(0.0, 0.0, -5.0));
        point.path = video_arc.clone();
        point.display_face_path = Some(video_arc);

        let mut state = ImageLoadingState::new(vec![point.clone()], 64 * 1024 * 1024, 2, 0);
        state.ignore_receive_time_budget = true;
        let mut tiers = BillboardTierStore::default();
        tiers.rebuild_for_points(std::slice::from_ref(&point), false, |_| 4 * 1024 * 1024);
        tiers.set_hero_in_flight(point.image_id, true);

        let started = Instant::now();
        start_image_load_with_base_and_mid(
            &mut state,
            point.clone(),
            64,
            Some(1.0),
            Vec::new(),
            None,
            None,
            None,
        );

        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while state.decode_workers.load(AtomicOrdering::Acquire) > 0 || state.completed.is_empty() {
            assert!(
                Instant::now() < wait_deadline,
                "image loader worker hung on hanging video still"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "image loader worker took too long: {:?}",
            started.elapsed()
        );
        assert_eq!(state.decode_workers.load(AtomicOrdering::Acquire), 0);

        // Inspect the queued completion message before feeding it through
        // `receive_image_loads`, proving the outermost Display text seen by
        // `image_loading` names both the file and the timeout.
        let completion = state
            .completed
            .pop_front()
            .expect("completed queue must hold failed video still");
        let err_message = match &completion.result {
            Err(error) => {
                assert!(matches!(error, LoadError::File(_)), "the file is to blame");
                error.to_string()
            }
            Ok(_) => panic!("hanging video still must not succeed"),
        };
        assert!(
            err_message.contains("hang_loader.mp4") && err_message.contains("0.8s"),
            "image loader error message must name file and timeout, got: {err_message}"
        );
        state.completed.push_front(completion);

        let mut app = App::new();
        let mut pause_menu = PauseMenuState::default();
        pause_menu.resume();
        let mut meshes = Assets::<Mesh>::default();
        let bb_mesh = BillboardMesh(meshes.add(Rectangle::new(1.0, 1.0)));
        app.insert_resource(state)
            .insert_resource(pause_menu)
            .insert_resource(bb_mesh)
            .insert_resource(BillboardWorldSize(4.68))
            .insert_resource(NavigationSettings::new(4.68, 20.0))
            .insert_resource(ViewBounds::default())
            .insert_resource(Assets::<Image>::default())
            .insert_resource(Assets::<StandardMaterial>::default())
            .insert_resource(PointCloud::default())
            .insert_resource(tiers)
            .add_systems(Update, receive_image_loads);
        app.update();

        let state = app.world().resource::<ImageLoadingState>();
        let tiers = app.world().resource::<BillboardTierStore>();
        assert!(state.in_flight.is_empty());
        assert!(state.failed.contains_key(&point.image_id));
        assert!(!tiers.is_hero_in_flight(point.image_id));
        assert!(state.yield_complete());
        assert_single_pid_reaped(&pid_file, "image loader");
    }
}
