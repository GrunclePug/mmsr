//! Discover preview & original texture loader (uncompressed `Rgba8UnormSrgb`
//! at exact native pixel dimensions with linear-light premultiplied-alpha
//! anti-ringed Lanczos3 mipmap pyramids and 16x anisotropic trilinear sampling),
//! full-resolution E6 original preview & world-card loader (50 MP / 256 MiB
//! decode cap checked before pixel allocation, multi-card concurrent LRU cache),
//! and private mode-0700 viewer temp-file lifecycle for `Open in default app`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, SystemTime};

use bevy::app::AppExit;
use bevy::image::{
    ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor,
    TRANSPARENT_IMAGE_HANDLE,
};
use bevy::prelude::*;
use bevy::render::render_asset::{prepare_assets, RenderAssets};
use bevy::render::renderer::RenderDevice;
use bevy::render::texture::GpuImage;
use bevy::render::{ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems};
use bevy::winit::{EventLoopProxy, EventLoopProxyWrapper, WinitUserEvent};
use crossbeam_channel::{unbounded, Receiver, Sender};
use spatial_api::{OriginalBytes, OriginalReadError, SpatialApiClient};
use spatial_viewer_ui::discovery_panel::review::ReviewTileSlot;
use spatial_viewer_ui::discovery_panel::{
    DiscoveryWorkspace, OriginalLoadStatus, Panel, PreviewTextureBank,
};
use spatial_viewer_ui::PauseMenuState;

use crate::billboard_menu;
use crate::image_loading::ImageLoadingState;
use crate::media_decode::{
    billboard_surface_to_bevy_image, hero_mip_level_count, BillboardSurface,
    BillboardTextureEncoding, BillboardTextureFormat,
};
use crate::session_stream::{apply_session_gpu_policy, report_session_viewport};

/// Maximum concurrent thumbnail fetches to the host (§8.9).
const MAX_CONCURRENT_THUMBS: usize = 8;
/// Bounded GPU thumbnail cache size (count ceiling).
const MAX_CACHED_THUMBS: usize = 256;
/// GPU texture byte ceiling across resident + staged Discover previews.
/// Discover always uploads lossless uncompressed `Rgba8UnormSrgb` (never lossy
/// BC7 ultra-fast compression); 512 MiB holds ~96 1024² or ~24 2048² mipmapped
/// textures concurrently without eviction thrash.
const MAX_CACHED_THUMB_BYTES_RGBA8: usize = 512 << 20;
/// Cap on decoded previews waiting for GPU upload while Bevy's per-frame
/// upload budget drains, sized so multiple 2048px uncompressed RGBA8 surfaces
/// never stall worker admission.
const MAX_STAGED_THUMBS: usize = 16;
const MAX_STAGED_THUMB_BYTES: usize = 128 << 20;
/// Maximum concurrent full-resolution original fetches for materialized Review
/// tiles, popped-out cards, and the lightbox. Up to 4 normal images fetch and
/// decode in parallel, gated by [`OriginalCpuDecodeGate`] so aggregate active
/// decode working sets plus queued decoded replies stay within the 256 MiB
/// ceiling (a giant image runs solo).
const MAX_CONCURRENT_ORIGINALS: usize = 4;
/// Conservative per-in-flight-worker GPU byte reserve used to taper parallel
/// original spawns down to serial admission near the 1 GiB GPU cache ceiling
/// so workers do not race to download/decode originals that would be discarded
/// as `BudgetFull`.
const IN_FLIGHT_ORIGINAL_RESERVE_BYTES: usize = 64 << 20;
/// Bounded GPU cache size for non-pinned originals (materialized Review scroll
/// area + overscan buffer, active world cards, and the open preview digest are
/// pinned while active).
const MAX_CACHED_ORIGINALS: usize = 128;
/// GPU texture byte ceiling for cached uncompressed RGBA8 Discover originals (1 GiB).
const MAX_CACHED_ORIGINAL_BYTES: usize = 1024 << 20;
/// Direct-from-mip-0 threshold (4 MP = 2048²): every mip level of a texture at
/// or below this pixel count is resampled straight from mip 0 with zero
/// octave-to-octave blur compounding. Larger originals build mip 1 from mip 0
/// and levels 2..N straight from mip 1.
const DIRECT_MIP0_PIXEL_LIMIT: u64 = 4_194_304;
/// How long the textures stay on the GPU after Discover closes, so that a quick
/// return to it does not load them again.
const CLOSED_RETENTION: Duration = Duration::from_secs(30);
/// Most threads that help the decoding threads build mip levels at any time.
const MAX_MIP_HELPERS: usize = 8;
/// Smallest source image (512x512) worth starting helper threads for.
const MIN_SHARED_MIP_SOURCE_BYTES: usize = 512 * 512 * 4;

/// Trilinear clamped sampler with 16x anisotropic filtering used by all
/// Discover previews, popped-out originals, and the 3D Discover UI surface.
pub(crate) fn discover_trilinear_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        address_mode_w: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..Default::default()
    })
}

fn discover_surface_to_bevy_image(surface: BillboardSurface) -> Image {
    let mut image = billboard_surface_to_bevy_image(surface);
    image.sampler = discover_trilinear_sampler();
    image
}
/// Maximum decoded image megapixels for in-modal preview (§8.7, §13 E6).
pub const MAX_PREVIEW_PIXELS: u64 = 50_000_000;
/// Maximum decoded RGBA byte footprint for in-modal preview (256 MiB, §8.7).
pub const MAX_DECODED_RGBA_BYTES: u64 = 256 * 1024 * 1024;
/// Conservative fallback ceiling for GPU `max_texture_dimension_2d` when no
/// `RenderDevice` limit has been queried yet (H8).
pub const DEFAULT_MAX_TEXTURE_DIMENSION: u32 = 8192;
/// Prefix of per-process private discovery temp directories in `temp_dir()`.
const TEMP_DIR_PREFIX: &str = "spatial-viewer-discovery-";
/// Age threshold for sweeping orphaned temp folders from crashed viewers (24 h).
const STALE_TEMP_AGE: Duration = Duration::from_secs(24 * 3600);
/// Hourly sweep interval while viewer stays open.
const SWEEP_INTERVAL_SECS: f64 = 3600.0;

/// Main-world bridge that holds newly uploaded Discover preview `Handle<Image>`s
/// until the render world confirms `RenderAssets<GpuImage>` has finished
/// uploading them (avoiding blank frames when Bevy's 4 MiB/frame upload budget
/// defers large replacement textures across frames).
#[derive(Resource, Default)]
struct DiscoveryPreviewGpuReadiness {
    requires_render_ack: bool,
    pending: HashSet<AssetId<Image>>,
    ready: HashSet<AssetId<Image>>,
    last_session_gen: u64,
}

#[derive(Resource, Default)]
struct ExtractedPreviewGpuReadiness {
    pending: Vec<AssetId<Image>>,
}

#[derive(Resource, Default)]
struct RenderPreviewGpuReadinessState {
    ready_for_main: Vec<AssetId<Image>>,
}

pub struct DiscoveryPreviewsPlugin;

impl Plugin for DiscoveryPreviewsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<DiscoveryPreviewGpuReadiness>()
            .init_resource::<DiscoveryTempDir>()
            .add_systems(Startup, sweep_stale_temp_dirs_startup)
            .add_systems(
                Update,
                (
                    (
                        poll_preview_loader,
                        release_unwanted_previews
                            .after(apply_session_gpu_policy)
                            .before(report_session_viewport),
                    )
                        .chain(),
                    hourly_temp_sweep,
                ),
            )
            .add_systems(Last, cleanup_on_exit);
    }

    fn finish(&self, app: &mut App) {
        if app.get_sub_app(RenderApp).is_none() {
            return;
        }
        if let Some(mut readiness) = app
            .world_mut()
            .get_resource_mut::<DiscoveryPreviewGpuReadiness>()
        {
            readiness.requires_render_ack = true;
        }
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<ExtractedPreviewGpuReadiness>()
            .init_resource::<RenderPreviewGpuReadinessState>()
            .add_systems(ExtractSchedule, extract_preview_gpu_readiness)
            .add_systems(
                Render,
                check_preview_gpu_readiness
                    .in_set(RenderSystems::PrepareAssets)
                    .after(prepare_assets::<GpuImage>),
            );
    }
}

fn extract_preview_gpu_readiness(
    mut main_world: ResMut<MainWorld>,
    mut extracted: ResMut<ExtractedPreviewGpuReadiness>,
    mut render_state: ResMut<RenderPreviewGpuReadinessState>,
) {
    let Some(mut readiness) = main_world.get_resource_mut::<DiscoveryPreviewGpuReadiness>() else {
        extracted.pending.clear();
        render_state.ready_for_main.clear();
        return;
    };
    readiness.requires_render_ack = true;
    for id in render_state.ready_for_main.drain(..) {
        if readiness.pending.remove(&id) {
            readiness.ready.insert(id);
        }
    }
    extracted.pending.clear();
    extracted.pending.extend(readiness.pending.iter().copied());
}

fn check_preview_gpu_readiness(
    extracted: Res<ExtractedPreviewGpuReadiness>,
    mut render_state: ResMut<RenderPreviewGpuReadinessState>,
    gpu_images: Res<RenderAssets<GpuImage>>,
) {
    for &id in &extracted.pending {
        if gpu_images.get(id).is_some() {
            render_state.ready_for_main.push(id);
        }
    }
}

/// A Discover texture on the GPU, or on its way there.
struct UploadedPreview {
    digest: String,
    bytes: usize,
}

struct StagedThumbUpload {
    key: (String, u32),
    handle: Handle<Image>,
    size: UVec2,
    surface_bytes: usize,
}

struct StagedOriginalUpload {
    digest: String,
    handle: Handle<Image>,
    size: UVec2,
    surface_bytes: usize,
}

struct DecodedBillboardPreview {
    source_width: u32,
    source_height: u32,
    surface: BillboardSurface,
}

enum PreviewReply {
    Thumb {
        session_id: String,
        session_gen: u64,
        digest: String,
        bucket: u32,
        result: Result<DecodedBillboardPreview, String>,
    },
    Original {
        session_id: String,
        session_gen: u64,
        digest: String,
        raw: Option<OriginalBytes>,
        status: OriginalDecodeOutcome,
        _cpu_permit: Option<OriginalCpuDecodePermit>,
    },
    OpenExternal {
        digest: String,
        result: Result<PathBuf, String>,
    },
}

enum OriginalDecodeOutcome {
    Ready(DecodedBillboardPreview),
    TooLarge(String),
    BudgetFull {
        message: String,
        spawn_reserved_bytes: usize,
    },
    Unavailable(String),
    Error(String),
}

struct OriginalCpuDecodeGateState {
    in_use: u64,
    next_ticket: u64,
    waiters: VecDeque<u64>,
}

struct OriginalCpuDecodeGate {
    limit_bytes: u64,
    state: Mutex<OriginalCpuDecodeGateState>,
    cv: Condvar,
}

struct OriginalCpuDecodePermit {
    gate: Arc<OriginalCpuDecodeGate>,
    bytes: u64,
}

impl OriginalCpuDecodePermit {
    /// Reduces the reserved byte count once transient decode scratch has been
    /// freed and only the retained reply payload remains live in the channel.
    fn downgrade(&mut self, new_bytes: u64) {
        let clamped = new_bytes.min(self.bytes);
        let delta = self.bytes.saturating_sub(clamped);
        if delta == 0 {
            return;
        }
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_use = state.in_use.saturating_sub(delta);
        self.bytes = clamped;
        self.gate.cv.notify_all();
    }
}

impl Drop for OriginalCpuDecodePermit {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_use = state.in_use.saturating_sub(self.bytes);
        self.gate.cv.notify_all();
    }
}

impl OriginalCpuDecodeGate {
    fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            state: Mutex::new(OriginalCpuDecodeGateState {
                in_use: 0,
                next_ticket: 0,
                waiters: VecDeque::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn acquire(self: &Arc<Self>, raw_bytes: u64) -> OriginalCpuDecodePermit {
        let bytes = raw_bytes.min(self.limit_bytes);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let needs_wait = !state.waiters.is_empty()
            || (state.in_use > 0 && state.in_use.saturating_add(bytes) > self.limit_bytes);
        if needs_wait {
            let ticket = state.next_ticket;
            state.next_ticket = state.next_ticket.wrapping_add(1);
            state.waiters.push_back(ticket);
            while state.waiters.front() != Some(&ticket)
                || (state.in_use > 0 && state.in_use.saturating_add(bytes) > self.limit_bytes)
            {
                state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.waiters.pop_front();
        }
        state.in_use = state.in_use.saturating_add(bytes);
        if !state.waiters.is_empty() {
            self.cv.notify_all();
        }
        OriginalCpuDecodePermit {
            gate: Arc::clone(self),
            bytes,
        }
    }

    #[cfg(test)]
    fn in_use_bytes(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).in_use
    }
}

/// Asynchronous loader and LRU cache manager for Discover thumbnails and E6 originals.
#[derive(Resource)]
pub struct DiscoveryPreviewLoader {
    tx: Sender<PreviewReply>,
    rx: Receiver<PreviewReply>,
    decode_gate: Arc<OriginalCpuDecodeGate>,
    active_session: Option<String>,
    /// Monotonic generation bumped on every session transition so late replies
    /// from a prior session never clear the new session's in-flight entries.
    session_gen: u64,
    /// Total live background worker threads across all sessions (including
    /// stale-session workers still winding down) so concurrency caps always hold.
    active_thumb_workers: usize,
    active_original_workers: usize,
    in_flight_thumbs: HashSet<(String, u32)>,
    pending_thumbs: VecDeque<(String, u32)>,
    lru_order: VecDeque<(String, u32)>,
    /// Uploaded GPU byte size (across all mip levels) of each resident thumbnail.
    thumb_bytes: HashMap<(String, u32), usize>,
    total_thumb_bytes: usize,
    thumb_byte_budget: usize,
    max_staged_thumb_bytes: usize,
    in_flight_originals: HashSet<String>,
    pending_originals: VecDeque<String>,
    original_lru: VecDeque<String>,
    /// Uploaded GPU byte size (across all mip levels) of each resident original.
    original_bytes: HashMap<String, usize>,
    total_original_bytes: usize,
    /// Sum of `original_bytes` currently pinned by materialized Review tiles,
    /// open world cards, and the active preview digest.
    pinned_original_bytes: usize,
    /// `reserved_original_bytes()` watermark recorded when any tile hit
    /// `BudgetFull`; once `reserved_original_bytes()` drops below this
    /// watermark (because pinned tiles unpinned or an unpinned staged upload
    /// drained), pinned `BudgetFull` entries clear so visible tiles retry.
    last_budget_full_reserved_bytes: Option<usize>,
    original_byte_budget: usize,
    /// Newly added `Handle<Image>` textures waiting for GPU upload confirmation
    /// before swapping into `PreviewTextureBank`.
    staging_thumbs: Vec<StagedThumbUpload>,
    staging_originals: Vec<StagedOriginalUpload>,
    /// Every texture this loader made that something still holds: the bank, a
    /// popped-out card or a tile of the closed panel.
    uploaded: HashMap<AssetId<Image>, UploadedPreview>,
    /// The only digests that may hold textures, or `None` for no such limit.
    wanted: Option<HashSet<String>>,
    /// Last fetched original raw bytes (reused by `Open in default app` without re-fetching).
    cached_original_raw: Option<(String, OriginalBytes)>,
    /// Queried GPU `max_texture_dimension_2d` (or [`DEFAULT_MAX_TEXTURE_DIMENSION`]).
    pub max_texture_dim: u32,
    /// Negotiated billboard GPU texture format (BC7 when supported, else RGBA8).
    pub texture_format: BillboardTextureFormat,
    /// Toast messages produced by async `Open in default app` errors.
    pub pending_notices: Vec<String>,
}

impl Default for DiscoveryPreviewLoader {
    fn default() -> Self {
        let (tx, rx) = unbounded();
        Self {
            tx,
            rx,
            decode_gate: Arc::new(OriginalCpuDecodeGate::new(MAX_DECODED_RGBA_BYTES)),
            active_session: None,
            session_gen: 0,
            active_thumb_workers: 0,
            active_original_workers: 0,
            in_flight_thumbs: HashSet::new(),
            pending_thumbs: VecDeque::new(),
            lru_order: VecDeque::new(),
            thumb_bytes: HashMap::new(),
            total_thumb_bytes: 0,
            thumb_byte_budget: MAX_CACHED_THUMB_BYTES_RGBA8,
            max_staged_thumb_bytes: MAX_STAGED_THUMB_BYTES,
            in_flight_originals: HashSet::new(),
            pending_originals: VecDeque::new(),
            original_lru: VecDeque::new(),
            original_bytes: HashMap::new(),
            total_original_bytes: 0,
            pinned_original_bytes: 0,
            last_budget_full_reserved_bytes: None,
            original_byte_budget: MAX_CACHED_ORIGINAL_BYTES,
            staging_thumbs: Vec::new(),
            staging_originals: Vec::new(),
            uploaded: HashMap::new(),
            wanted: None,
            cached_original_raw: None,
            max_texture_dim: DEFAULT_MAX_TEXTURE_DIMENSION,
            texture_format: BillboardTextureFormat::Rgba8,
            pending_notices: Vec::new(),
        }
    }
}

impl DiscoveryPreviewLoader {
    /// Resets session-scoped caches when the session changes.
    pub fn sync_session(&mut self, session_id: Option<&str>, bank: &mut PreviewTextureBank) {
        if self.active_session.as_deref() == session_id {
            return;
        }
        self.active_session = session_id.map(str::to_owned);
        self.session_gen = self.session_gen.wrapping_add(1);
        self.in_flight_thumbs.clear();
        self.pending_thumbs.clear();
        self.lru_order.clear();
        self.thumb_bytes.clear();
        self.total_thumb_bytes = 0;
        self.in_flight_originals.clear();
        self.pending_originals.clear();
        self.original_lru.clear();
        self.original_bytes.clear();
        self.total_original_bytes = 0;
        self.pinned_original_bytes = 0;
        self.last_budget_full_reserved_bytes = None;
        self.staging_thumbs.clear();
        self.staging_originals.clear();
        self.cached_original_raw = None;
        // Drop cache handles. A world card may still own the same texture.
        bank.thumbnails.clear();
        bank.failed_thumbnails.clear();
        bank.originals.clear();
        bank.image_sizes.clear();
        bank.original_status.clear();
    }

    /// GPU memory of every Discover texture, wherever it is shown.
    pub(crate) fn gpu_bytes(&self) -> usize {
        self.uploaded.values().map(|preview| preview.bytes).sum()
    }

    /// Whether textures that are to be freed still take up GPU memory.
    pub(crate) fn is_releasing(&self) -> bool {
        self.uploaded
            .values()
            .any(|preview| !self.wants(&preview.digest))
    }

    /// A loader with one texture, which is either wanted or on its way out.
    #[cfg(test)]
    pub(crate) fn holding_for_test(bytes: usize, wanted: bool) -> Self {
        let digest = "held".to_owned();
        Self {
            wanted: Some(wanted.then(|| digest.clone()).into_iter().collect()),
            uploaded: HashMap::from([(AssetId::default(), UploadedPreview { digest, bytes })]),
            ..Self::default()
        }
    }

    fn wants(&self, digest: &str) -> bool {
        self.wanted
            .as_ref()
            .is_none_or(|wanted| wanted.contains(digest))
    }

    fn upload(
        &mut self,
        images: &mut Assets<Image>,
        digest: &str,
        image: Image,
        bytes: usize,
    ) -> Handle<Image> {
        let handle = images.add(image);
        let digest = digest.to_owned();
        self.uploaded
            .insert(handle.id(), UploadedPreview { digest, bytes });
        handle
    }

    /// Drops the cached textures, waiting uploads and queued requests that are
    /// not wanted. Workers already running finish; their replies are dropped.
    fn drop_unwanted(&mut self, bank: &mut PreviewTextureBank) {
        let Some(wanted) = self.wanted.take() else {
            return;
        };
        self.pending_thumbs
            .retain(|(digest, _)| wanted.contains(digest));
        self.staging_thumbs
            .retain(|staged| wanted.contains(&staged.key.0));
        let (kept, dropped) = std::mem::take(&mut self.lru_order)
            .into_iter()
            .partition(|(digest, _)| wanted.contains(digest));
        self.lru_order = kept;
        for key in dropped {
            self.drop_thumb(bank, &key);
        }

        let dropped_requests = self
            .pending_originals
            .iter()
            .chain(self.staging_originals.iter().map(|staged| &staged.digest))
            .filter(|digest| !wanted.contains(*digest));
        for digest in dropped_requests {
            bank.original_status.remove(digest);
        }
        self.pending_originals
            .retain(|digest| wanted.contains(digest));
        self.staging_originals
            .retain(|staged| wanted.contains(&staged.digest));
        let (kept, dropped) = std::mem::take(&mut self.original_lru)
            .into_iter()
            .partition(|digest| wanted.contains(digest));
        self.original_lru = kept;
        for digest in dropped {
            self.drop_original(bank, &digest);
        }
        self.cached_original_raw
            .take_if(|(digest, _)| !wanted.contains(digest));
        self.wanted = Some(wanted);
    }

    /// Takes a thumbnail that already left `lru_order` out of the bank.
    fn drop_thumb(&mut self, bank: &mut PreviewTextureBank, key: &(String, u32)) {
        if let Some(bytes) = self.thumb_bytes.remove(key) {
            self.total_thumb_bytes = self.total_thumb_bytes.saturating_sub(bytes);
        }
        if let Some(removed) = bank.thumbnails.remove(key) {
            bank.prune_unreferenced_size(removed.id());
        }
    }

    /// Takes an original that already left `original_lru` out of the bank.
    fn drop_original(&mut self, bank: &mut PreviewTextureBank, digest: &str) {
        if let Some(bytes) = self.original_bytes.remove(digest) {
            self.total_original_bytes = self.total_original_bytes.saturating_sub(bytes);
        }
        if let Some(removed) = bank.originals.remove(digest) {
            bank.prune_unreferenced_size(removed.id());
        }
        if matches!(
            bank.original_status.get(digest),
            Some(OriginalLoadStatus::Ready)
        ) {
            bank.original_status.remove(digest);
        }
    }

    /// Queues bucketed thumbnail requests (`256`/`512`/`768`/`1024`), respecting
    /// the 8-concurrent cap and skipping items that already have an equal or
    /// larger mipmapped texture cached.
    pub fn queue_thumbnails(
        &mut self,
        requests: Vec<(String, u32)>,
        client: &SpatialApiClient,
        session_id: &str,
        bank: &PreviewTextureBank,
        wake: Option<EventLoopProxy<WinitUserEvent>>,
    ) {
        for (digest, bucket) in requests {
            let key = (digest, bucket);
            if bank.has_at_least(&key.0, key.1)
                || bank.failed_thumbnails.contains(&key)
                || self.in_flight_thumbs.contains(&key)
                || self.pending_thumbs.contains(&key)
                || self
                    .staging_thumbs
                    .iter()
                    .any(|staged| staged.key.0 == key.0 && staged.key.1 >= key.1)
            {
                continue;
            }
            self.pending_thumbs.push_back(key);
        }
        self.pump_thumb_queue(client, session_id, wake);
    }

    fn staged_thumb_bytes(&self) -> usize {
        self.staging_thumbs.iter().map(|s| s.surface_bytes).sum()
    }

    fn in_flight_thumb_bytes(&self) -> usize {
        self.in_flight_thumbs
            .iter()
            .map(|(_, bucket)| self.texture_format.surface_bytes(*bucket, *bucket))
            .sum()
    }

    fn staged_original_bytes(&self) -> usize {
        self.staging_originals.iter().map(|s| s.surface_bytes).sum()
    }

    fn can_admit_thumb_worker(&self, next_bucket: u32) -> bool {
        if self.active_thumb_workers >= MAX_CONCURRENT_THUMBS
            || self.staging_thumbs.len() + self.active_thumb_workers >= MAX_STAGED_THUMBS
        {
            return false;
        }
        let limit = self.max_staged_thumb_bytes.min(self.thumb_byte_budget);
        let reserved = self
            .staged_thumb_bytes()
            .saturating_add(self.in_flight_thumb_bytes());
        let next_bytes = self.texture_format.surface_bytes(next_bucket, next_bucket);
        if reserved == 0 && self.active_thumb_workers == 0 && self.staging_thumbs.is_empty() {
            return next_bytes <= self.thumb_byte_budget;
        }
        reserved.saturating_add(next_bytes) <= limit
    }

    fn pump_thumb_queue(
        &mut self,
        client: &SpatialApiClient,
        session_id: &str,
        wake: Option<EventLoopProxy<WinitUserEvent>>,
    ) {
        while let Some(&(_, next_bucket)) = self.pending_thumbs.front() {
            if !self.can_admit_thumb_worker(next_bucket) {
                break;
            }
            let Some((digest, bucket)) = self.pending_thumbs.pop_front() else {
                break;
            };
            self.in_flight_thumbs.insert((digest.clone(), bucket));
            self.active_thumb_workers += 1;
            let tx = self.tx.clone();
            let client = client.clone();
            let sid = session_id.to_owned();
            let session_gen = self.session_gen;
            let wake_c = wake.clone();
            let max_dim = self.max_texture_dim;
            let format = self.texture_format;
            thread::spawn(move || {
                let result = client
                    .discovery_thumbnail_sized(&sid, &digest, Some(bucket))
                    .and_then(|bytes| decode_billboard_preview(&bytes, max_dim, format));
                let _ = tx.send(PreviewReply::Thumb {
                    session_id: sid,
                    session_gen,
                    digest,
                    bucket,
                    result,
                });
                if let Some(proxy) = wake_c {
                    let _ = proxy.send_event(WinitUserEvent::WakeUp);
                }
            });
        }
    }

    /// Drops queued original requests whose digest is no longer pinned by the
    /// Review scroll area + overscan buffer (`materialized_tile_digests`), any
    /// active world card, or the preview lightbox so rapid scrolling/stepping
    /// skips superseded items without decoding them.
    fn prune_stale_pending_originals(
        &mut self,
        bank: &mut PreviewTextureBank,
        panel: Option<&Panel>,
    ) {
        let Some(panel) = panel else {
            return;
        };
        let mut i = 0;
        while i < self.pending_originals.len() {
            if is_original_pinned(Some(panel), &self.pending_originals[i]) {
                i += 1;
            } else {
                let stale = self.pending_originals.remove(i).unwrap();
                if matches!(
                    bank.original_status.get(&stale),
                    Some(OriginalLoadStatus::Loading)
                ) {
                    bank.original_status.remove(&stale);
                }
            }
        }
    }

    /// Fetches and decodes the E6 full-resolution original for materialized
    /// Review tiles, popped-out world cards, and the in-modal preview, with the
    /// 50 MP / 256 MiB pre-decode header guard and lossless `Rgba8` linear-light
    /// mipmap encoding.
    pub fn request_original(
        &mut self,
        digest: String,
        client: &SpatialApiClient,
        session_id: &str,
        bank: &mut PreviewTextureBank,
        panel: Option<&Panel>,
        wake: Option<EventLoopProxy<WinitUserEvent>>,
    ) {
        self.prune_stale_pending_originals(bank, panel);
        if !self.original_bytes.is_empty() {
            self.pinned_original_bytes =
                recompute_pinned_original_bytes(&self.original_bytes, panel);
        }
        if matches!(
            bank.original_status.get(&digest),
            Some(OriginalLoadStatus::Ready)
        ) && bank.originals.contains_key(&digest)
        {
            touch_lru(&mut self.original_lru, &digest);
            return;
        }
        if self.in_flight_originals.contains(&digest)
            || self.pending_originals.contains(&digest)
            || self
                .staging_originals
                .iter()
                .any(|staged| staged.digest == digest)
        {
            return;
        }
        bank.original_status
            .insert(digest.clone(), OriginalLoadStatus::Loading);
        self.pending_originals.push_back(digest);
        self.pump_original_queue(client, session_id, bank, panel, wake);
    }

    /// Total GPU original texture bytes currently reserved by pinned resident
    /// originals plus in-flight staged GPU uploads.
    fn reserved_original_bytes(&self) -> usize {
        self.pinned_original_bytes
            .saturating_add(self.staged_original_bytes())
    }

    fn record_budget_full_watermark(&mut self) {
        let reserved = self.reserved_original_bytes();
        self.last_budget_full_reserved_bytes = Some(
            self.last_budget_full_reserved_bytes
                .map_or(reserved, |prev| prev.max(reserved)),
        );
    }

    /// Maximum concurrent original workers allowed for `remaining_bytes` so
    /// near-ceiling queues taper down to serial admission instead of launching
    /// parallel workers whose decoded replies would be discarded as `BudgetFull`.
    fn allowed_concurrent_original_workers(remaining_bytes: usize) -> usize {
        if remaining_bytes == 0 {
            return 0;
        }
        (remaining_bytes / IN_FLIGHT_ORIGINAL_RESERVE_BYTES).clamp(1, MAX_CONCURRENT_ORIGINALS)
    }

    fn pump_original_queue(
        &mut self,
        client: &SpatialApiClient,
        session_id: &str,
        bank: &mut PreviewTextureBank,
        panel: Option<&Panel>,
        wake: Option<EventLoopProxy<WinitUserEvent>>,
    ) {
        self.prune_stale_pending_originals(bank, panel);
        if !self.original_bytes.is_empty() {
            self.pinned_original_bytes =
                recompute_pinned_original_bytes(&self.original_bytes, panel);
        }
        while self.active_original_workers < MAX_CONCURRENT_ORIGINALS {
            let spawn_reserved_bytes = self.reserved_original_bytes();
            let remaining_bytes = self
                .original_byte_budget
                .saturating_sub(spawn_reserved_bytes);
            let allowed_workers = Self::allowed_concurrent_original_workers(remaining_bytes);
            if remaining_bytes > 0 && self.active_original_workers >= allowed_workers {
                break;
            }
            let Some(digest) = self.pending_originals.pop_front() else {
                break;
            };
            if remaining_bytes == 0 {
                bank.original_status.insert(
                    digest,
                    OriginalLoadStatus::BudgetFull(
                        "Original texture budget is full; showing thumbnail instead.".to_owned(),
                    ),
                );
                self.record_budget_full_watermark();
                continue;
            }
            self.in_flight_originals.insert(digest.clone());
            self.active_original_workers += 1;
            let tx = self.tx.clone();
            let client = client.clone();
            let sid = session_id.to_owned();
            let session_gen = self.session_gen;
            let device_max_dim = self.max_texture_dim;
            let format = self.texture_format;
            let decode_gate = Arc::clone(&self.decode_gate);
            let wake_c = wake.clone();
            thread::spawn(move || {
                let (raw, status, cpu_permit) = match client.discovery_original(&sid, &digest) {
                    Ok(orig) => {
                        let (mut st, mut permit) = decode_original_guarded_with_budget_and_gate(
                            &orig.bytes,
                            device_max_dim,
                            remaining_bytes,
                            format,
                            Some(&decode_gate),
                        );
                        if let OriginalDecodeOutcome::BudgetFull {
                            spawn_reserved_bytes: ref mut recorded,
                            ..
                        } = st
                        {
                            *recorded = spawn_reserved_bytes;
                        }
                        if let Some(p) = permit.as_mut() {
                            let retained_bytes = match &st {
                                OriginalDecodeOutcome::Ready(decoded) => {
                                    (decoded.surface.pixels.len() as u64)
                                        .saturating_add(orig.bytes.len() as u64)
                                }
                                _ => orig.bytes.len() as u64,
                            };
                            p.downgrade(retained_bytes);
                        }
                        (Some(orig), st, permit)
                    }
                    Err(OriginalReadError::Unavailable(msg)) => {
                        (None, OriginalDecodeOutcome::Unavailable(msg), None)
                    }
                    Err(OriginalReadError::TooLarge(_)) => (
                        None,
                        OriginalDecodeOutcome::TooLarge(
                            "Too large to preview here. Open it in the default app.".to_owned(),
                        ),
                        None,
                    ),
                    Err(OriginalReadError::Other(msg)) => {
                        (None, OriginalDecodeOutcome::Error(msg), None)
                    }
                };
                let _ = tx.send(PreviewReply::Original {
                    session_id: sid,
                    session_gen,
                    digest,
                    raw,
                    status,
                    _cpu_permit: cpu_permit,
                });
                if let Some(proxy) = wake_c {
                    let _ = proxy.send_event(WinitUserEvent::WakeUp);
                }
            });
        }
    }

    /// Writes the original bytes for `digest` into the viewer's private mode-0700
    /// temp folder and launches the OS default app (§13 E6).
    pub fn open_in_default_app(
        &mut self,
        digest: String,
        client: &SpatialApiClient,
        session_id: &str,
        temp_dir: &DiscoveryTempDir,
        wake: Option<EventLoopProxy<WinitUserEvent>>,
    ) {
        let dir = temp_dir.path.clone();
        let cached = self
            .cached_original_raw
            .as_ref()
            .filter(|(d, _)| *d == digest)
            .map(|(_, b)| b.clone());
        let tx = self.tx.clone();
        let client = client.clone();
        let sid = session_id.to_owned();
        thread::spawn(move || {
            let result = (|| -> Result<PathBuf, String> {
                let orig = match cached {
                    Some(b) => b,
                    None => client
                        .discovery_original(&sid, &digest)
                        .map_err(|e| e.to_string())?,
                };
                write_private_temp_file(&dir, &digest, &orig.extension, &orig.bytes)
            })();
            if let Ok(ref path) = result {
                billboard_menu::open_in_default_app(&path.to_string_lossy());
            }
            let _ = tx.send(PreviewReply::OpenExternal { digest, result });
            if let Some(proxy) = wake {
                let _ = proxy.send_event(WinitUserEvent::WakeUp);
            }
        });
    }
}

fn touch_lru<T: PartialEq + Clone>(order: &mut VecDeque<T>, key: &T) {
    if let Some(pos) = order.iter().position(|k| k == key) {
        order.remove(pos);
    }
    order.push_back(key.clone());
}

/// Decoded image header metadata extracted without allocating pixels, capturing
/// both the decoded pixel buffer (`decoded_bytes`, e.g. 8 B/px for RGBA16) and
/// the codec's peak working decode allocation (`decode_phase_bytes`, e.g. 7 B/px
/// for opaque lossless WebP or i16 DCT coefficient buffers for progressive JPEG).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodedImageHeader {
    width: u32,
    height: u32,
    decoded_bytes: u64,
    decode_phase_bytes: u64,
}

impl DecodedImageHeader {
    #[cfg(test)]
    fn rgba8(width: u32, height: u32) -> Self {
        let decoded_bytes = u64::from(width)
            .saturating_mul(u64::from(height))
            .saturating_mul(4);
        Self {
            width,
            height,
            decoded_bytes,
            decode_phase_bytes: decoded_bytes.saturating_add(DECODER_WORK_OVERHEAD_BYTES),
        }
    }
}

/// Estimates WebP frame decode scratch for a sequence of RIFF chunks containing
/// a single frame payload (`ALPH` + `VP8 ` or `VP8L`) with declared rectangle
/// `(expected_w, expected_h)` inside canvas `(canvas_w, canvas_h)`.
///
/// Always validates and sizes against the embedded `VP8 ` / `VP8L` bitstream
/// header dimensions (`expected.max(embedded)`, falling back to canvas
/// dimensions if the embedded header is missing/malformed) because `image-webp`
/// allocates YUV / RGBA planes from the embedded frame header before checking
/// them against the enclosing `ANMF` rectangle.
fn webp_frame_scratch_bytes(
    mut chunks: &[u8],
    expected_w: u64,
    expected_h: u64,
    canvas_w: u64,
    canvas_h: u64,
    mut alpha: bool,
    input: u64,
) -> u64 {
    let mut lossless: Option<bool> = None;
    let mut eff_w = expected_w;
    let mut eff_h = expected_h;
    while chunks.len() >= 8 {
        let kind = &chunks[..4];
        let len = u32::from_le_bytes([chunks[4], chunks[5], chunks[6], chunks[7]]) as usize;
        let body = &chunks[8..];
        let padded = len.saturating_add(len & 1);
        if len > body.len() {
            break;
        }
        let data = &body[..len];
        match kind {
            b"ALPH" => alpha = true,
            b"VP8L" if data.len() >= 5 && data[0] == 0x2f => {
                let bits = u32::from_le_bytes([data[1], data[2], data[3], data[4]]);
                let emb_w = u64::from(bits & 0x3fff) + 1;
                let emb_h = u64::from((bits >> 14) & 0x3fff) + 1;
                eff_w = eff_w.max(emb_w);
                eff_h = eff_h.max(emb_h);
                lossless = Some(true);
                if data[4] & 16 != 0 {
                    alpha = true;
                }
                break;
            }
            b"VP8 " => {
                if data.len() >= 10 && data[3..6] == [0x9d, 0x01, 0x2a] {
                    let emb_w = u64::from(u16::from_le_bytes([data[6], data[7]]) & 0x3fff);
                    let emb_h = u64::from(u16::from_le_bytes([data[8], data[9]]) & 0x3fff);
                    if emb_w > 0 && emb_h > 0 {
                        eff_w = eff_w.max(emb_w);
                        eff_h = eff_h.max(emb_h);
                    } else {
                        eff_w = eff_w.max(canvas_w);
                        eff_h = eff_h.max(canvas_h);
                    }
                } else {
                    eff_w = eff_w.max(canvas_w);
                    eff_h = eff_h.max(canvas_h);
                }
                lossless = Some(false);
                break;
            }
            _ => {}
        }
        if padded > body.len() {
            break;
        }
        chunks = &body[padded..];
    }
    let pixels = eff_w.saturating_mul(eff_h);
    match lossless {
        Some(true) => {
            // Opaque VP8L in `image-webp` decodes into a 4 B/px RGBA scratch
            // image and copies into a 3 B/px RGB output (7 B/px), plus
            // quarter-resolution transform maps and input copy.
            let bpp = if alpha { 4u64 } else { 7u64 };
            pixels
                .saturating_mul(bpp)
                .saturating_add(
                    12u64
                        .saturating_mul(eff_w.div_ceil(4))
                        .saturating_mul(eff_h.div_ceil(4)),
                )
                .saturating_add(input)
        }
        Some(false) => {
            let planes = eff_w
                .next_multiple_of(16)
                .saturating_mul(eff_h.next_multiple_of(16))
                .saturating_mul(3)
                / 2;
            let bpp = if alpha { 9u64 } else { 3u64 };
            planes
                .saturating_add(input)
                .saturating_add(pixels.saturating_mul(bpp))
        }
        None => canvas_w
            .saturating_mul(canvas_h)
            .saturating_mul(4)
            .saturating_add(input),
    }
}

/// Estimates codec-specific peak heap allocation during `ImageReader::decode()`
/// (including `image-webp`'s 7 B/px RGBA scratch + RGB copy on opaque lossless
/// `VP8L`, lossy `VP8 ` YUV/alpha scratch, animated WebP canvas + first-`ANMF`
/// frame scratch, and `zune-jpeg`'s progressive DCT coefficient buffers) BEFORE
/// decoding pixels.
fn codec_decode_phase_bytes(
    bytes: &[u8],
    format: Option<image::ImageFormat>,
    width: u32,
    height: u32,
    decoded_bytes: u64,
) -> u64 {
    let w = u64::from(width);
    let h = u64::from(height);
    let pixels = w.saturating_mul(h);
    let input = bytes.len() as u64;
    let base = decoded_bytes.saturating_add(DECODER_WORK_OVERHEAD_BYTES);
    match format {
        Some(image::ImageFormat::WebP) => {
            if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
                let mut rest = &bytes[12..];
                let mut alpha = false;
                let mut animated = false;
                let mut first_anmf: Option<(u64, u64, &[u8])> = None;
                let mut has_still_frame = false;
                while rest.len() >= 8 {
                    let kind = &rest[..4];
                    let len = u32::from_le_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize;
                    let body = &rest[8..];
                    let padded = len.saturating_add(len & 1);
                    if len > body.len() {
                        break;
                    }
                    let data = &body[..len];
                    match kind {
                        b"VP8X" if !data.is_empty() => {
                            alpha = data[0] & 16 != 0;
                            if data[0] & 2 != 0 {
                                animated = true;
                            }
                        }
                        b"ALPH" => {
                            alpha = true;
                        }
                        b"ANIM" => {
                            animated = true;
                        }
                        b"ANMF" => {
                            animated = true;
                            if data.len() >= 16 {
                                let fw = 1 + u64::from(u32::from_le_bytes([
                                    data[6], data[7], data[8], 0,
                                ]));
                                let fh = 1 + u64::from(u32::from_le_bytes([
                                    data[9], data[10], data[11], 0,
                                ]));
                                first_anmf = Some((fw, fh, &data[16..]));
                            }
                            break;
                        }
                        b"VP8L" | b"VP8 " => {
                            has_still_frame = true;
                            break;
                        }
                        _ => {}
                    }
                    if padded > body.len() {
                        break;
                    }
                    rest = &body[padded..];
                }
                let codec = if animated {
                    // Animated WebP uses canvas dimensions for the output buffer
                    // (`decoded_bytes`) and RGBA compositing canvas (`pixels * 4`),
                    // and the first `ANMF` sub-frame dimensions for codec scratch.
                    let frame_scratch = match first_anmf {
                        Some((fw, fh, subchunks)) => {
                            webp_frame_scratch_bytes(subchunks, fw, fh, w, h, alpha, 0)
                        }
                        None => pixels.saturating_mul(4),
                    };
                    decoded_bytes
                        .saturating_add(pixels.saturating_mul(4))
                        .saturating_add(frame_scratch)
                        .saturating_add(input)
                } else if has_still_frame {
                    webp_frame_scratch_bytes(&bytes[12..], w, h, w, h, alpha, input)
                } else {
                    decoded_bytes
                        .saturating_add(pixels.saturating_mul(4))
                        .saturating_add(input)
                };
                base.max(codec.saturating_add(DECODER_WORK_OVERHEAD_BYTES))
            } else {
                base.max(decoded_bytes.saturating_add(pixels.saturating_mul(4)))
            }
        }
        Some(image::ImageFormat::Jpeg) => {
            if bytes.starts_with(&[0xff, 0xd8]) {
                let mut rest = &bytes[2..];
                while let Some(pos) = rest.iter().position(|&b| b == 0xff) {
                    rest = &rest[pos..];
                    while rest.first() == Some(&0xff) {
                        rest = &rest[1..];
                    }
                    let Some((&marker, tail)) = rest.split_first() else {
                        break;
                    };
                    rest = tail;
                    if marker == 0xda || marker == 0xd9 {
                        break;
                    }
                    if matches!(marker, 0x00 | 0x01 | 0xd0..=0xd8) {
                        continue;
                    }
                    if rest.len() < 2 {
                        break;
                    }
                    let len = u16::from_be_bytes([rest[0], rest[1]]) as usize;
                    if len < 2 || len > rest.len() {
                        break;
                    }
                    let segment = &rest[2..len];
                    rest = &rest[len..];
                    if matches!(marker, 0xc0..=0xc2) && segment.len() >= 6 {
                        let components = u64::from(segment[5]).clamp(1, 4);
                        let output = pixels.saturating_mul(components.min(3));
                        let coefficients = if marker == 0xc2 {
                            w.next_multiple_of(32)
                                .saturating_mul(h.next_multiple_of(32))
                                .saturating_mul(components)
                                .saturating_mul(2)
                        } else {
                            0
                        };
                        let codec = output
                            .saturating_add(coefficients)
                            .saturating_add(input.saturating_mul(2));
                        return base.max(codec.saturating_add(DECODER_WORK_OVERHEAD_BYTES));
                    }
                }
            }
            base.max(decoded_bytes.saturating_add(input.saturating_mul(2)))
        }
        _ => base,
    }
}

/// Checks image header dimensions against `MAX_PREVIEW_PIXELS` (50 MP),
/// `MAX_DECODED_RGBA_BYTES` (256 MiB), and GPU `max_texture_dimension_2d`
/// BEFORE allocating a pixel buffer (§8.7, H8).
#[cfg(test)]
pub fn check_decode_budget(bytes: &[u8]) -> Result<(u32, u32), OriginalReadError> {
    check_decode_budget_with_max_dim(bytes, DEFAULT_MAX_TEXTURE_DIMENSION)
}

/// Checks image header dimensions, decoded pixel buffer size, and codec-specific
/// peak decode memory against `MAX_PREVIEW_PIXELS`, `MAX_DECODED_RGBA_BYTES`,
/// and `max_texture_dim` BEFORE allocating pixels.
fn check_decode_budget_header(
    bytes: &[u8],
    max_texture_dim: u32,
) -> Result<DecodedImageHeader, OriginalReadError> {
    use image::ImageDecoder;

    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| OriginalReadError::Other(e.to_string()))?;
    let format = reader.format();
    // Disable default decoder limits during the header-only probe so we always
    // enforce our exact 50 MP / 256 MiB / GPU max dimension policy as `TooLarge`.
    reader.no_limits();
    let decoder = reader.into_decoder().map_err(|e| match e {
        image::ImageError::Limits(_) => OriginalReadError::TooLarge(
            "Too large to preview here. Open it in the default app.".to_owned(),
        ),
        other => OriginalReadError::Other(other.to_string()),
    })?;
    let (w, h) = decoder.dimensions();
    let decoded_bytes = decoder.total_bytes();
    drop(decoder);
    if w == 0 || h == 0 {
        return Err(OriginalReadError::Other("Image has zero dimensions".into()));
    }
    let max_dim = if max_texture_dim == 0 {
        DEFAULT_MAX_TEXTURE_DIMENSION
    } else {
        max_texture_dim
    };
    let pixels = u64::from(w).saturating_mul(u64::from(h));
    let rgba_bytes = pixels.saturating_mul(4);
    let decode_phase_bytes = codec_decode_phase_bytes(bytes, format, w, h, decoded_bytes);
    if w > max_dim
        || h > max_dim
        || pixels > MAX_PREVIEW_PIXELS
        || rgba_bytes > MAX_DECODED_RGBA_BYTES
        || decoded_bytes > MAX_DECODED_RGBA_BYTES
        || (bytes.len() as u64).saturating_add(decode_phase_bytes) > MAX_DECODED_RGBA_BYTES
    {
        return Err(OriginalReadError::TooLarge(
            "Too large to preview here. Open it in the default app.".to_owned(),
        ));
    }
    Ok(DecodedImageHeader {
        width: w,
        height: h,
        decoded_bytes,
        decode_phase_bytes,
    })
}

/// Checks image header dimensions against `MAX_PREVIEW_PIXELS`,
/// `MAX_DECODED_RGBA_BYTES`, and an explicit `max_texture_dim` GPU texture side
/// ceiling (falling back to [`DEFAULT_MAX_TEXTURE_DIMENSION`] if `0`).
#[cfg(test)]
pub fn check_decode_budget_with_max_dim(
    bytes: &[u8],
    max_texture_dim: u32,
) -> Result<(u32, u32), OriginalReadError> {
    check_decode_budget_header(bytes, max_texture_dim).map(|hdr| (hdr.width, hdr.height))
}

/// Conservative working overhead inside `image` decoders (zlib/huffman/filter
/// scratch) added to peak CPU decode budget accounting.
const DECODER_WORK_OVERHEAD_BYTES: u64 = 4 << 20;

/// Exact uncompressed `Rgba8UnormSrgb` mip-chain byte count produced by
/// `decode_billboard_preview` for `(source_width, source_height)` clamped to
/// `cap` pixels on the long side (zero 4-pixel block padding).
fn encoded_surface_bytes_for_cap(
    source_width: u32,
    source_height: u32,
    cap: u32,
    _format: BillboardTextureFormat,
) -> usize {
    let source_side = source_width.max(source_height);
    let target_side_limit = if cap == 0 { source_side } else { cap.max(1) };
    let (width, height) = spatial_api::resample::fit_dimensions_in_cap(
        source_width,
        source_height,
        target_side_limit,
    );
    BillboardTextureFormat::Rgba8.surface_bytes(width, height)
}

/// Computes the peak concurrent CPU RAM (in bytes) required by
/// [`decode_billboard_preview`] for an original with actual decoded buffer size
/// `header.decoded_bytes` and `download_bytes` compressed input bytes decoded
/// to `cap`, accounting for overlapping allocations across decode, optional
/// downscale, conversion / worst-case `Vec` growth to the packed mip chain,
/// and in-place mip generation.
fn peak_original_decode_bytes(header: DecodedImageHeader, cap: u32, download_bytes: u64) -> u64 {
    let source_width = header.width;
    let source_height = header.height;
    let source_side = source_width.max(source_height);
    let target_side_limit = if cap == 0 { source_side } else { cap.max(1) };
    let (width, height) = spatial_api::resample::fit_dimensions_in_cap(
        source_width,
        source_height,
        target_side_limit,
    );
    let decoded_bytes = header.decoded_bytes;
    let mip0_bytes = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(4);
    let surface_bytes = BillboardTextureFormat::Rgba8.surface_bytes(width, height) as u64;
    let mip_level_count = hero_mip_level_count(width, height);
    let direct_from_mip0 =
        u64::from(width).saturating_mul(u64::from(height)) <= DIRECT_MIP0_PIXEL_LIMIT;
    let ring = |(sw, sh): (u32, u32), mip: u32| {
        let (mw, mh) = ((width >> mip).max(1), (height >> mip).max(1));
        spatial_api::resample::resample_ring_scratch_bytes(sw, sh, mw, mh)
    };
    // Levels from one source are built at the same time (`resample_levels`).
    let mip_rings: u64 = if direct_from_mip0 {
        (1..mip_level_count)
            .map(|mip| ring((width, height), mip))
            .sum()
    } else {
        let mip1 = ((width >> 1).max(1), (height >> 1).max(1));
        let smaller: u64 = (2..mip_level_count).map(|mip| ring(mip1, mip)).sum();
        smaller.max(ring((width, height), 1))
    };

    let peak_work = if width == source_width && height == source_height {
        // Native path: decoded buffer (`decoded_bytes`, e.g. 8 B/px for RGBA16)
        // overlaps with `surface_bytes` during in-place realloc or direct
        // conversion into the packed mip-chain buffer, then mips 1..N fill
        // in-place via `split_at_mut`.
        let decode_phase = header.decode_phase_bytes;
        let convert_phase = decoded_bytes.saturating_add(surface_bytes);
        let mip_phase = surface_bytes.saturating_add(mip_rings);
        decode_phase.max(convert_phase).max(mip_phase)
    } else {
        // Downscale path: stream directly from decoded rows (`&DynamicImage`)
        // into `mip0`, drop `DynamicImage`, grow `mip0` to `surface_bytes`,
        // then fill mips 1..N in-place via `split_at_mut`.
        let decode_phase = header.decode_phase_bytes;
        let resize_ring = spatial_api::resample::resample_ring_scratch_bytes(
            source_width,
            source_height,
            width,
            height,
        );
        let resize_phase = decoded_bytes
            .saturating_add(mip0_bytes)
            .saturating_add(resize_ring);
        let grow_phase = mip0_bytes.saturating_add(surface_bytes);
        let mip_phase = surface_bytes.saturating_add(mip_rings);
        decode_phase
            .max(resize_phase)
            .max(grow_phase)
            .max(mip_phase)
    };
    download_bytes.saturating_add(peak_work)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OriginalCapReject {
    TooLarge,
    BudgetFull,
}

/// Computes the largest aspect-preserving long-side cap `<= device_max` that
/// fits BOTH the GPU cache budget (`encoded_surface_bytes <= remaining_bytes`)
/// AND the single-image peak CPU decode budget
/// (`peak_original_decode_bytes <= MAX_DECODED_RGBA_BYTES`).
fn fit_original_cap_to_budget(
    header: DecodedImageHeader,
    device_max: u32,
    remaining_bytes: usize,
    download_bytes: u64,
    format: BillboardTextureFormat,
) -> Result<u32, OriginalCapReject> {
    let source_side = header.width.max(header.height);
    let full_cap = source_side.min(device_max);
    let fits_gpu = |cap: u32| {
        encoded_surface_bytes_for_cap(header.width, header.height, cap, format) <= remaining_bytes
    };
    let fits_cpu = |cap: u32| {
        peak_original_decode_bytes(header, cap, download_bytes) <= MAX_DECODED_RGBA_BYTES
    };
    if fits_gpu(full_cap) && fits_cpu(full_cap) {
        return Ok(full_cap);
    }
    let floor = source_side
        .min(spatial_api::THUMBNAIL_BUCKETS[1])
        .min(device_max);
    if !fits_cpu(floor) {
        return Err(OriginalCapReject::TooLarge);
    }
    if !fits_gpu(floor) {
        return Err(OriginalCapReject::BudgetFull);
    }
    let mut lo = floor;
    let mut hi = if full_cap == source_side {
        full_cap.saturating_sub(1).max(floor)
    } else {
        full_cap
    };
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits_gpu(mid) && fits_cpu(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Ok(lo)
}

#[cfg(test)]
fn decode_original_guarded(
    bytes: &[u8],
    max_texture_dim: u32,
    format: BillboardTextureFormat,
) -> OriginalDecodeOutcome {
    decode_original_guarded_with_budget(bytes, max_texture_dim, MAX_CACHED_ORIGINAL_BYTES, format)
}

#[cfg(test)]
fn decode_original_guarded_with_budget(
    bytes: &[u8],
    device_max_texture_dim: u32,
    remaining_bytes: usize,
    format: BillboardTextureFormat,
) -> OriginalDecodeOutcome {
    decode_original_guarded_with_budget_and_gate(
        bytes,
        device_max_texture_dim,
        remaining_bytes,
        format,
        None,
    )
    .0
}

fn decode_original_guarded_with_budget_and_gate(
    bytes: &[u8],
    device_max_texture_dim: u32,
    remaining_bytes: usize,
    format: BillboardTextureFormat,
    decode_gate: Option<&Arc<OriginalCpuDecodeGate>>,
) -> (OriginalDecodeOutcome, Option<OriginalCpuDecodePermit>) {
    match check_decode_budget_header(bytes, device_max_texture_dim) {
        Err(OriginalReadError::TooLarge(msg)) => (OriginalDecodeOutcome::TooLarge(msg), None),
        Err(OriginalReadError::Unavailable(msg)) => (OriginalDecodeOutcome::Unavailable(msg), None),
        Err(OriginalReadError::Other(msg)) => (OriginalDecodeOutcome::Error(msg), None),
        Ok(header) => {
            let device_max = if device_max_texture_dim == 0 {
                DEFAULT_MAX_TEXTURE_DIMENSION
            } else {
                device_max_texture_dim
            };
            let encode_cap = match fit_original_cap_to_budget(
                header,
                device_max,
                remaining_bytes,
                bytes.len() as u64,
                format,
            ) {
                Ok(cap) => cap,
                Err(OriginalCapReject::TooLarge) => {
                    return (
                        OriginalDecodeOutcome::TooLarge(
                            "Too large to preview here. Open it in the default app.".to_owned(),
                        ),
                        None,
                    );
                }
                Err(OriginalCapReject::BudgetFull) => {
                    return (
                        OriginalDecodeOutcome::BudgetFull {
                            message: "Original texture budget is full; showing thumbnail instead."
                                .to_owned(),
                            spawn_reserved_bytes: 0,
                        },
                        None,
                    );
                }
            };
            let need_cpu = peak_original_decode_bytes(header, encode_cap, bytes.len() as u64);
            let permit = decode_gate.map(|gate| gate.acquire(need_cpu));
            let outcome =
                match decode_billboard_preview(bytes, encode_cap, BillboardTextureFormat::Rgba8) {
                    Ok(decoded) => {
                        if decoded.source_width > device_max || decoded.source_height > device_max {
                            OriginalDecodeOutcome::TooLarge(
                                "Too large to preview here. Open it in the default app.".to_owned(),
                            )
                        } else {
                            OriginalDecodeOutcome::Ready(decoded)
                        }
                    }
                    Err(msg) => OriginalDecodeOutcome::Error(msg),
                };
            (outcome, permit)
        }
    }
}

#[inline]
fn u16_to_u8_rounded(v: u16) -> u8 {
    ((u32::from(v) * 255 + 32_768) / 65_535) as u8
}

/// Converts a decoded `DynamicImage` directly into an RGBA8 mip-chain buffer of
/// exact length `total_bytes`, reusing the decoded pixel allocation in-place for
/// 8-bit formats and writing directly into a single `total_bytes` allocation for
/// 16-bit/float formats (avoiding intermediate `into_rgba8()` + `resize` copies).
fn dynamic_image_into_rgba8_surface(dyn_img: image::DynamicImage, total_bytes: usize) -> Vec<u8> {
    match dyn_img {
        image::DynamicImage::ImageRgba8(buf) => {
            let mut raw = buf.into_raw();
            raw.resize(total_bytes, 0);
            raw
        }
        image::DynamicImage::ImageRgb8(buf) => {
            let pixel_count = (buf.width() as usize) * (buf.height() as usize);
            let mut raw = buf.into_raw();
            raw.resize(total_bytes, 0);
            for i in (0..pixel_count).rev() {
                let s = i * 3;
                let d = i * 4;
                let [r, g, b] = [raw[s], raw[s + 1], raw[s + 2]];
                raw[d] = r;
                raw[d + 1] = g;
                raw[d + 2] = b;
                raw[d + 3] = 255;
            }
            raw
        }
        image::DynamicImage::ImageLuma8(buf) => {
            let pixel_count = (buf.width() as usize) * (buf.height() as usize);
            let mut raw = buf.into_raw();
            raw.resize(total_bytes, 0);
            for i in (0..pixel_count).rev() {
                let y = raw[i];
                let d = i * 4;
                raw[d] = y;
                raw[d + 1] = y;
                raw[d + 2] = y;
                raw[d + 3] = 255;
            }
            raw
        }
        image::DynamicImage::ImageLumaA8(buf) => {
            let pixel_count = (buf.width() as usize) * (buf.height() as usize);
            let mut raw = buf.into_raw();
            raw.resize(total_bytes, 0);
            for i in (0..pixel_count).rev() {
                let y = raw[i * 2];
                let a = raw[i * 2 + 1];
                let d = i * 4;
                raw[d] = y;
                raw[d + 1] = y;
                raw[d + 2] = y;
                raw[d + 3] = a;
            }
            raw
        }
        image::DynamicImage::ImageRgba16(buf) => {
            let mut out = vec![0u8; total_bytes];
            for (dst, px) in out.chunks_exact_mut(4).zip(buf.as_raw().chunks_exact(4)) {
                dst[0] = u16_to_u8_rounded(px[0]);
                dst[1] = u16_to_u8_rounded(px[1]);
                dst[2] = u16_to_u8_rounded(px[2]);
                dst[3] = u16_to_u8_rounded(px[3]);
            }
            out
        }
        image::DynamicImage::ImageRgb16(buf) => {
            let mut out = vec![0u8; total_bytes];
            for (dst, px) in out.chunks_exact_mut(4).zip(buf.as_raw().chunks_exact(3)) {
                dst[0] = u16_to_u8_rounded(px[0]);
                dst[1] = u16_to_u8_rounded(px[1]);
                dst[2] = u16_to_u8_rounded(px[2]);
                dst[3] = 255;
            }
            out
        }
        image::DynamicImage::ImageLuma16(buf) => {
            let mut out = vec![0u8; total_bytes];
            for (dst, &y) in out.chunks_exact_mut(4).zip(buf.as_raw().iter()) {
                let y8 = u16_to_u8_rounded(y);
                dst[0] = y8;
                dst[1] = y8;
                dst[2] = y8;
                dst[3] = 255;
            }
            out
        }
        image::DynamicImage::ImageLumaA16(buf) => {
            let mut out = vec![0u8; total_bytes];
            for (dst, px) in out.chunks_exact_mut(4).zip(buf.as_raw().chunks_exact(2)) {
                let y8 = u16_to_u8_rounded(px[0]);
                dst[0] = y8;
                dst[1] = y8;
                dst[2] = y8;
                dst[3] = u16_to_u8_rounded(px[1]);
            }
            out
        }
        image::DynamicImage::ImageRgb32F(buf) => {
            let mut out = vec![0u8; total_bytes];
            for (dst, px) in out.chunks_exact_mut(4).zip(buf.as_raw().chunks_exact(3)) {
                dst[0] = (px[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst[1] = (px[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst[2] = (px[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst[3] = 255;
            }
            out
        }
        image::DynamicImage::ImageRgba32F(buf) => {
            let mut out = vec![0u8; total_bytes];
            for (dst, px) in out.chunks_exact_mut(4).zip(buf.as_raw().chunks_exact(4)) {
                dst[0] = (px[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst[1] = (px[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst[2] = (px[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst[3] = (px[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
            out
        }
        other => {
            let mut out = vec![0u8; total_bytes];
            let rgba = other.into_rgba8();
            let raw = rgba.as_raw();
            out[..raw.len()].copy_from_slice(raw);
            out
        }
    }
}

/// Streams rows directly from `&image::DynamicImage` (including 16-bit and float
/// formats without intermediate `into_rgba8()` conversion) into a tightly packed
/// RGBA8 output slice using our shared linear-light premultiplied-alpha
/// anti-ringed Lanczos3 resampler.
fn downsample_dynamic_image_into(
    img: &image::DynamicImage,
    dst_w: u32,
    dst_h: u32,
    out: &mut [u8],
) {
    use image::GenericImageView;

    let src_w = img.width();
    let src_h = img.height();
    let lut = spatial_api::resample::srgb_u8_to_linear_lut();
    spatial_api::resample::downsample_rows_linear_antiring_into(
        src_w,
        src_h,
        dst_w,
        dst_h,
        out,
        |sy, buf| match img {
            image::DynamicImage::ImageRgba8(rgba) => {
                let stride = src_w as usize * 4;
                let row = &rgba.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(4)) {
                    let a = f32::from(px[3]) * (1.0 / 255.0);
                    *dst_px = [
                        lut[px[0] as usize] * a,
                        lut[px[1] as usize] * a,
                        lut[px[2] as usize] * a,
                        a,
                    ];
                }
            }
            image::DynamicImage::ImageRgb8(rgb) => {
                let stride = src_w as usize * 3;
                let row = &rgb.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(3)) {
                    *dst_px = [
                        lut[px[0] as usize],
                        lut[px[1] as usize],
                        lut[px[2] as usize],
                        1.0,
                    ];
                }
            }
            image::DynamicImage::ImageLuma8(luma) => {
                let stride = src_w as usize;
                let row = &luma.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, &y) in buf.iter_mut().zip(row.iter()) {
                    let l = lut[y as usize];
                    *dst_px = [l, l, l, 1.0];
                }
            }
            image::DynamicImage::ImageLumaA8(luma_a) => {
                let stride = src_w as usize * 2;
                let row = &luma_a.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(2)) {
                    let a = f32::from(px[1]) * (1.0 / 255.0);
                    let l = lut[px[0] as usize] * a;
                    *dst_px = [l, l, l, a];
                }
            }
            image::DynamicImage::ImageRgba16(rgba16) => {
                let stride = src_w as usize * 4;
                let row = &rgba16.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(4)) {
                    let a = f32::from(px[3]) * (1.0 / 65535.0);
                    *dst_px = [
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[0]) * (1.0 / 65535.0),
                        ) * a,
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[1]) * (1.0 / 65535.0),
                        ) * a,
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[2]) * (1.0 / 65535.0),
                        ) * a,
                        a,
                    ];
                }
            }
            image::DynamicImage::ImageRgb16(rgb16) => {
                let stride = src_w as usize * 3;
                let row = &rgb16.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(3)) {
                    *dst_px = [
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[0]) * (1.0 / 65535.0),
                        ),
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[1]) * (1.0 / 65535.0),
                        ),
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[2]) * (1.0 / 65535.0),
                        ),
                        1.0,
                    ];
                }
            }
            image::DynamicImage::ImageLuma16(luma16) => {
                let stride = src_w as usize;
                let row = &luma16.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, &y) in buf.iter_mut().zip(row.iter()) {
                    let l =
                        spatial_api::resample::srgb_f32_to_linear(f32::from(y) * (1.0 / 65535.0));
                    *dst_px = [l, l, l, 1.0];
                }
            }
            image::DynamicImage::ImageLumaA16(luma_a16) => {
                let stride = src_w as usize * 2;
                let row = &luma_a16.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(2)) {
                    let a = f32::from(px[1]) * (1.0 / 65535.0);
                    let l = spatial_api::resample::srgb_f32_to_linear(
                        f32::from(px[0]) * (1.0 / 65535.0),
                    ) * a;
                    *dst_px = [l, l, l, a];
                }
            }
            image::DynamicImage::ImageRgb32F(rgb32) => {
                let stride = src_w as usize * 3;
                let row = &rgb32.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(3)) {
                    *dst_px = [
                        spatial_api::resample::srgb_f32_to_linear(px[0]),
                        spatial_api::resample::srgb_f32_to_linear(px[1]),
                        spatial_api::resample::srgb_f32_to_linear(px[2]),
                        1.0,
                    ];
                }
            }
            image::DynamicImage::ImageRgba32F(rgba32) => {
                let stride = src_w as usize * 4;
                let row = &rgba32.as_raw()[sy as usize * stride..(sy as usize + 1) * stride];
                for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(4)) {
                    let a = px[3].clamp(0.0, 1.0);
                    *dst_px = [
                        spatial_api::resample::srgb_f32_to_linear(px[0]) * a,
                        spatial_api::resample::srgb_f32_to_linear(px[1]) * a,
                        spatial_api::resample::srgb_f32_to_linear(px[2]) * a,
                        a,
                    ];
                }
            }
            other => {
                for (sx, dst_px) in buf.iter_mut().enumerate() {
                    let px = other.get_pixel(sx as u32, sy).0;
                    let a = f32::from(px[3]) * (1.0 / 255.0);
                    *dst_px = [
                        lut[px[0] as usize] * a,
                        lut[px[1] as usize] * a,
                        lut[px[2] as usize] * a,
                        a,
                    ];
                }
            }
        },
    );
}

/// One mip level to build into the packed mip chain.
struct MipLevel<'a> {
    width: u32,
    height: u32,
    pixels: &'a mut [u8],
}

/// Fills mip levels 1 and up behind mip 0 in the packed chain `pixels`: each
/// straight from mip 0, or for a texture over [`DIRECT_MIP0_PIXEL_LIMIT`]
/// from mip 1.
fn build_mip_levels(pixels: &mut [u8], width: u32, height: u32, mip_level_count: u32) {
    let (mip0, mut rest) = pixels.split_at_mut((width as usize) * (height as usize) * 4);
    let mut levels = Vec::with_capacity(mip_level_count as usize);
    for mip in 1..mip_level_count {
        let (width, height) = ((width >> mip).max(1), (height >> mip).max(1));
        let (pixels, tail) = rest.split_at_mut((width as usize) * (height as usize) * 4);
        levels.push(MipLevel {
            width,
            height,
            pixels,
        });
        rest = tail;
    }
    debug_assert!(rest.is_empty());
    if u64::from(width) * u64::from(height) <= DIRECT_MIP0_PIXEL_LIMIT {
        resample_levels(mip0, width, height, levels);
        return;
    }
    let mut smaller = levels.into_iter();
    let Some(mip1) = smaller.next() else {
        return;
    };
    spatial_api::resample::downsample_rgba8_linear_antiring_into(
        mip0,
        width,
        height,
        mip1.width,
        mip1.height,
        mip1.pixels,
    );
    resample_levels(mip1.pixels, mip1.width, mip1.height, smaller.collect());
}

/// Resamples `levels` from one source image on this thread and the helpers
/// there is room for. No level reads another, so the pixels do not depend on
/// how the work was shared.
///
/// The helpers are threads of their own: on `AsyncComputeTaskPool`, waiting
/// for them can mean running a queue of unrelated decodes first.
fn resample_levels(source: &[u8], width: u32, height: u32, levels: Vec<MipLevel>) {
    let helper_limit = if source.len() < MIN_SHARED_MIP_SOURCE_BYTES {
        0
    } else {
        bevy::tasks::available_parallelism()
            .saturating_sub(crate::NON_DECODE_THREAD_RESERVE)
            .min(MAX_MIP_HELPERS)
    };
    let waiting = Mutex::new(levels.into_iter());
    let next = || {
        let mut waiting = waiting.lock().unwrap_or_else(|e| e.into_inner());
        (waiting.next(), waiting.len())
    };
    let build = |level: MipLevel| {
        spatial_api::resample::downsample_rgba8_linear_antiring_into(
            source,
            width,
            height,
            level.width,
            level.height,
            level.pixels,
        );
    };
    thread::scope(|scope| {
        let mut helpers = 0;
        while let (Some(level), waiting) = next() {
            // Looks again for every level: another image may have finished
            // with its helpers.
            while helpers < waiting {
                let Some(helper) = MipHelper::take(&MIP_HELPERS, helper_limit) else {
                    break;
                };
                helpers += 1;
                scope.spawn(move || {
                    let _helper = helper;
                    #[cfg(target_os = "linux")]
                    crate::lower_background_worker_priority();
                    while let (Some(level), _) = next() {
                        build(level);
                    }
                });
            }
            build(level);
        }
    });
}

/// Leave for one thread to help build mip levels, one of the few there are
/// for all images together.
struct MipHelper(&'static AtomicUsize);

static MIP_HELPERS: AtomicUsize = AtomicUsize::new(0);

impl MipHelper {
    /// Counts one more helper in `helpers`, unless it holds `limit` already.
    fn take(helpers: &'static AtomicUsize, limit: usize) -> Option<Self> {
        helpers
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |helpers| {
                (helpers < limit).then_some(helpers + 1)
            })
            .ok()
            .map(|_| Self(helpers))
    }
}

impl Drop for MipHelper {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Decodes a Discover preview or original directly to lossless uncompressed
/// `Rgba8UnormSrgb` at exact native pixel dimensions (never lossy BC7 block
/// compression or 4-pixel padding), building its full mipmap pyramid in-place
/// with our shared linear-light premultiplied-alpha anti-ringed Lanczos3 resampler.
fn decode_billboard_preview(
    bytes: &[u8],
    max_texture_dim: u32,
    _format: BillboardTextureFormat,
) -> Result<DecodedBillboardPreview, String> {
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_DECODED_RGBA_BYTES);
    reader.limits(limits);
    let dyn_img = reader.decode().map_err(|e| e.to_string())?;
    let source_width = dyn_img.width();
    let source_height = dyn_img.height();
    if source_width == 0 || source_height == 0 {
        return Err("Image has zero dimensions".into());
    }
    let cap = if max_texture_dim == 0 {
        DEFAULT_MAX_TEXTURE_DIMENSION
    } else {
        max_texture_dim
    };
    let (width, height) =
        spatial_api::resample::fit_dimensions_in_cap(source_width, source_height, cap);
    let mip_level_count = hero_mip_level_count(width, height);
    let total_bytes = BillboardTextureFormat::Rgba8.surface_bytes(width, height);
    let mip0_len = (width as usize) * (height as usize) * 4;
    let mut pixels = if width == source_width && height == source_height {
        dynamic_image_into_rgba8_surface(dyn_img, total_bytes)
    } else {
        // Allocate only mip 0 while `dyn_img` is live, drop `dyn_img`, then
        // extend the same buffer to `total_bytes` for in-place mip generation.
        let mut mip0 = vec![0u8; mip0_len];
        downsample_dynamic_image_into(&dyn_img, width, height, &mut mip0);
        drop(dyn_img);
        mip0.resize(total_bytes, 0);
        mip0
    };

    build_mip_levels(&mut pixels, width, height, mip_level_count);

    Ok(DecodedBillboardPreview {
        source_width,
        source_height,
        surface: BillboardSurface {
            x: 0,
            y: 0,
            width,
            height,
            mip_level_count,
            pixels,
            format: BillboardTextureFormat::Rgba8,
        },
    })
}

fn is_original_pinned(panel: Option<&Panel>, digest: &str) -> bool {
    panel.is_some_and(|p| {
        p.world_cards.contains(digest)
            || p.review.preview_digest.as_deref() == Some(digest)
            || p.materialized_tile_digests.contains(digest)
    })
}

fn recompute_pinned_original_bytes(
    original_bytes: &HashMap<String, usize>,
    panel: Option<&Panel>,
) -> usize {
    original_bytes
        .iter()
        .filter(|(digest, _)| is_original_pinned(panel, digest))
        .map(|(_, &bytes)| bytes)
        .sum()
}

/// Collects the exact `(digest, bucket)` thumbnail keys currently displayed by
/// materialized Review grid slots, the Pools latest-staged strip, the lightbox,
/// or active world cards — sharing [`PreviewTextureBank::displayed_thumbnail_bucket`]
/// with rendering so eviction never drops the actively displayed bucket.
fn collect_pinned_thumb_keys(
    bank: &PreviewTextureBank,
    panel: Option<&Panel>,
    review_slots: &Query<&ReviewTileSlot>,
) -> HashSet<(String, u32)> {
    let mut pinned = HashSet::new();
    let mut pin = |digest: &str| {
        if let Some(side) = bank.displayed_thumbnail_bucket(digest) {
            pinned.insert((digest.to_owned(), side));
        }
    };
    for slot in review_slots.iter() {
        if !slot.digest.is_empty() {
            pin(&slot.digest);
        }
    }
    if let Some(panel) = panel {
        for item in &panel.pools.latest_staged {
            pin(&item.digest);
        }
        if let Some(digest) = panel.review.preview_digest.as_deref() {
            pin(digest);
        }
        for digest in &panel.world_cards {
            pin(digest);
        }
    }
    pinned
}

fn evict_thumbs_for_incoming(
    loader: &mut DiscoveryPreviewLoader,
    bank: &mut PreviewTextureBank,
    panel: Option<&Panel>,
    review_slots: &Query<&ReviewTileSlot>,
    incoming_bytes: usize,
    incoming_key: Option<&(String, u32)>,
) {
    let existing_bytes = incoming_key
        .and_then(|k| loader.thumb_bytes.get(k).copied())
        .unwrap_or(0);
    let replacing_existing = incoming_key.is_some_and(|k| bank.thumbnails.contains_key(k));
    let staged_count = loader.staging_thumbs.len();
    let staged_bytes = loader.staged_thumb_bytes();
    let mut pinned: Option<HashSet<(String, u32)>> = None;
    let mut skipped = 0usize;
    while skipped < loader.lru_order.len() {
        let projected_count = bank
            .thumbnails
            .len()
            .saturating_sub(usize::from(replacing_existing))
            .saturating_add(staged_count)
            .saturating_add(usize::from(incoming_bytes > 0));
        let projected_bytes = loader
            .total_thumb_bytes
            .saturating_sub(existing_bytes)
            .saturating_add(staged_bytes)
            .saturating_add(incoming_bytes);
        if projected_count <= MAX_CACHED_THUMBS && projected_bytes <= loader.thumb_byte_budget {
            break;
        }
        let pinned_set =
            pinned.get_or_insert_with(|| collect_pinned_thumb_keys(bank, panel, review_slots));
        let Some(evict) = loader.lru_order.pop_front() else {
            break;
        };
        if pinned_set.contains(&evict) || incoming_key.is_some_and(|k| k == &evict) {
            loader.lru_order.push_back(evict);
            skipped += 1;
            continue;
        }
        loader.drop_thumb(bank, &evict);
    }
}

fn evict_unpinned_originals_for_incoming(
    loader: &mut DiscoveryPreviewLoader,
    bank: &mut PreviewTextureBank,
    panel: Option<&Panel>,
    incoming_bytes: usize,
    incoming_digest: Option<&str>,
) {
    let existing_bytes = incoming_digest
        .and_then(|d| loader.original_bytes.get(d).copied())
        .unwrap_or(0);
    let replacing_existing = incoming_digest.is_some_and(|d| bank.originals.contains_key(d));
    let staged_count = loader.staging_originals.len();
    let staged_bytes = loader.staged_original_bytes();
    let mut skipped = 0usize;
    while skipped < loader.original_lru.len() {
        let projected_count = bank
            .originals
            .len()
            .saturating_sub(usize::from(replacing_existing))
            .saturating_add(staged_count)
            .saturating_add(usize::from(incoming_bytes > 0));
        let projected_bytes = loader
            .total_original_bytes
            .saturating_sub(existing_bytes)
            .saturating_add(staged_bytes)
            .saturating_add(incoming_bytes);
        if projected_count <= MAX_CACHED_ORIGINALS && projected_bytes <= loader.original_byte_budget
        {
            break;
        }
        let Some(candidate) = loader.original_lru.pop_front() else {
            break;
        };
        if is_original_pinned(panel, &candidate) || incoming_digest.is_some_and(|d| d == candidate)
        {
            loader.original_lru.push_back(candidate);
            skipped += 1;
            continue;
        }
        loader.drop_original(bank, &candidate);
    }
    loader.pinned_original_bytes = recompute_pinned_original_bytes(&loader.original_bytes, panel);
}

fn commit_ready_thumb(
    loader: &mut DiscoveryPreviewLoader,
    bank: &mut PreviewTextureBank,
    panel: Option<&Panel>,
    review_slots: &Query<&ReviewTileSlot>,
    staged: StagedThumbUpload,
) {
    bank.record_size(&staged.handle, staged.size);
    if let Some(old) = bank.thumbnails.insert(staged.key.clone(), staged.handle) {
        bank.prune_unreferenced_size(old.id());
    }
    if let Some(prev_bytes) = loader
        .thumb_bytes
        .insert(staged.key.clone(), staged.surface_bytes)
    {
        loader.total_thumb_bytes = loader.total_thumb_bytes.saturating_sub(prev_bytes);
    }
    loader.total_thumb_bytes = loader
        .total_thumb_bytes
        .saturating_add(staged.surface_bytes);
    touch_lru(&mut loader.lru_order, &staged.key);
    evict_thumbs_for_incoming(loader, bank, panel, review_slots, 0, None);
}

fn commit_ready_original(
    loader: &mut DiscoveryPreviewLoader,
    bank: &mut PreviewTextureBank,
    panel: Option<&Panel>,
    staged: StagedOriginalUpload,
) {
    bank.record_size(&staged.handle, staged.size);
    if let Some(old) = bank.originals.insert(staged.digest.clone(), staged.handle) {
        bank.prune_unreferenced_size(old.id());
    }
    if let Some(prev_bytes) = loader
        .original_bytes
        .insert(staged.digest.clone(), staged.surface_bytes)
    {
        loader.total_original_bytes = loader.total_original_bytes.saturating_sub(prev_bytes);
    }
    loader.total_original_bytes = loader
        .total_original_bytes
        .saturating_add(staged.surface_bytes);
    touch_lru(&mut loader.original_lru, &staged.digest);
    evict_unpinned_originals_for_incoming(loader, bank, panel, 0, None);
    bank.original_status
        .insert(staged.digest, OriginalLoadStatus::Ready);
}

#[allow(clippy::too_many_arguments)]
fn poll_preview_loader(
    mut loader: ResMut<DiscoveryPreviewLoader>,
    mut bank: ResMut<PreviewTextureBank>,
    mut images: ResMut<Assets<Image>>,
    mut readiness: Option<ResMut<DiscoveryPreviewGpuReadiness>>,
    panel: Option<Res<Panel>>,
    review_slots: Query<&ReviewTileSlot>,
    render_device: Option<Res<RenderDevice>>,
    texture_encoding: Option<Res<BillboardTextureEncoding>>,
    scene: Option<Res<crate::ExplorerScene>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    let device_max = render_device
        .as_deref()
        .map(|d| d.limits().max_texture_dimension_2d)
        .or_else(|| {
            texture_encoding
                .as_deref()
                .map(|e| e.max_texture_side)
                .filter(|&m| m > 0)
        })
        .unwrap_or(DEFAULT_MAX_TEXTURE_DIMENSION);
    loader.max_texture_dim = device_max.max(1);
    loader.texture_format = BillboardTextureFormat::Rgba8;

    let mut pumped_thumbs = false;
    let mut pumped_originals = false;

    loader.pinned_original_bytes = if loader.original_bytes.is_empty() {
        0
    } else {
        recompute_pinned_original_bytes(&loader.original_bytes, panel.as_deref())
    };

    let requires_render_ack = readiness
        .as_deref()
        .is_some_and(|bridge| bridge.requires_render_ack);
    if let Some(bridge) = readiness.as_deref_mut() {
        if bridge.last_session_gen != loader.session_gen {
            bridge.pending.clear();
            bridge.ready.clear();
            bridge.last_session_gen = loader.session_gen;
        }
        // Commit any staged thumbnails/originals whose GPU upload has completed.
        let mut ready_thumbs = Vec::new();
        let mut i = 0;
        while i < loader.staging_thumbs.len() {
            let id = loader.staging_thumbs[i].handle.id();
            if !bridge.requires_render_ack || bridge.ready.remove(&id) {
                bridge.pending.remove(&id);
                ready_thumbs.push(loader.staging_thumbs.remove(i));
            } else {
                i += 1;
            }
        }
        if !ready_thumbs.is_empty() {
            pumped_thumbs = true;
            for staged in ready_thumbs {
                commit_ready_thumb(
                    &mut loader,
                    &mut bank,
                    panel.as_deref(),
                    &review_slots,
                    staged,
                );
            }
        }

        let mut ready_originals = Vec::new();
        let mut j = 0;
        while j < loader.staging_originals.len() {
            let id = loader.staging_originals[j].handle.id();
            if !bridge.requires_render_ack || bridge.ready.remove(&id) {
                bridge.pending.remove(&id);
                ready_originals.push(loader.staging_originals.remove(j));
            } else {
                j += 1;
            }
        }
        if !ready_originals.is_empty() {
            pumped_originals = true;
            for staged in ready_originals {
                commit_ready_original(&mut loader, &mut bank, panel.as_deref(), staged);
            }
        }
    }

    // Clear prior-frame `BudgetFull` entries whenever reserved GPU bytes
    // (pinned + staged) have dropped below the recorded watermark — before
    // draining new replies so same-frame `BudgetFull` outcomes are never
    // immediately wiped by a stale watermark.
    if loader
        .last_budget_full_reserved_bytes
        .is_some_and(|recorded| loader.reserved_original_bytes() < recorded)
    {
        bank.original_status
            .retain(|_, status| !matches!(status, OriginalLoadStatus::BudgetFull(_)));
        loader.last_budget_full_reserved_bytes = None;
    }

    while let Ok(reply) = loader.rx.try_recv() {
        match reply {
            PreviewReply::Thumb {
                session_id,
                session_gen,
                digest,
                bucket,
                result,
            } => {
                loader.active_thumb_workers = loader.active_thumb_workers.saturating_sub(1);
                pumped_thumbs = true;
                if session_gen != loader.session_gen
                    || loader.active_session.as_deref() != Some(session_id.as_str())
                {
                    continue;
                }
                let key = (digest, bucket);
                loader.in_flight_thumbs.remove(&key);
                if !loader.wants(&key.0) {
                    continue;
                }
                match result {
                    Ok(decoded)
                        if decoded.surface.width <= loader.max_texture_dim
                            && decoded.surface.height <= loader.max_texture_dim =>
                    {
                        let size = UVec2::new(decoded.source_width, decoded.source_height);
                        let surface_bytes = decoded.surface.pixels.len();
                        // Reclaim resident LRU thumbnails BEFORE uploading and
                        // enforce the thumbnail byte ceiling if pinned tiles
                        // alone saturate the budget (keeping existing textures
                        // and deferring the upgrade rather than overshooting).
                        evict_thumbs_for_incoming(
                            &mut loader,
                            &mut bank,
                            panel.as_deref(),
                            &review_slots,
                            surface_bytes,
                            Some(&key),
                        );
                        let existing_bytes = loader.thumb_bytes.get(&key).copied().unwrap_or(0);
                        let projected_bytes = loader
                            .total_thumb_bytes
                            .saturating_sub(existing_bytes)
                            .saturating_add(loader.staged_thumb_bytes())
                            .saturating_add(surface_bytes);
                        if projected_bytes > loader.thumb_byte_budget {
                            continue;
                        }
                        let image = discover_surface_to_bevy_image(decoded.surface);
                        let handle = loader.upload(&mut images, &key.0, image, surface_bytes);
                        let staged = StagedThumbUpload {
                            key,
                            handle,
                            size,
                            surface_bytes,
                        };
                        if requires_render_ack {
                            if let Some(bridge) = readiness.as_deref_mut() {
                                bridge.pending.insert(staged.handle.id());
                            }
                            loader.staging_thumbs.push(staged);
                        } else {
                            commit_ready_thumb(
                                &mut loader,
                                &mut bank,
                                panel.as_deref(),
                                &review_slots,
                                staged,
                            );
                        }
                    }
                    Ok(_) | Err(_) => {
                        bank.failed_thumbnails.insert(key);
                    }
                }
            }
            PreviewReply::Original {
                session_id,
                session_gen,
                digest,
                raw,
                status,
                _cpu_permit,
            } => {
                loader.active_original_workers = loader.active_original_workers.saturating_sub(1);
                pumped_originals = true;
                if session_gen != loader.session_gen
                    || loader.active_session.as_deref() != Some(session_id.as_str())
                {
                    continue;
                }
                loader.in_flight_originals.remove(&digest);
                if !loader.wants(&digest) {
                    bank.original_status.remove(&digest);
                    continue;
                }
                if let Some(bytes) = raw {
                    loader.cached_original_raw = Some((digest.clone(), bytes));
                }
                match status {
                    OriginalDecodeOutcome::Ready(decoded) => {
                        if decoded.surface.width > loader.max_texture_dim
                            || decoded.surface.height > loader.max_texture_dim
                        {
                            bank.original_status.insert(
                                digest,
                                OriginalLoadStatus::TooLarge(
                                    "Too large to preview here. Open it in the default app."
                                        .to_owned(),
                                ),
                            );
                        } else {
                            let size = UVec2::new(decoded.source_width, decoded.source_height);
                            let surface_bytes = decoded.surface.pixels.len();
                            // Reclaim unpinned originals BEFORE GPU upload and
                            // refuse to overshoot the budget when pinned cards
                            // alone saturate it (card keeps its crisp thumbnail).
                            evict_unpinned_originals_for_incoming(
                                &mut loader,
                                &mut bank,
                                panel.as_deref(),
                                surface_bytes,
                                Some(&digest),
                            );
                            let existing_bytes =
                                loader.original_bytes.get(&digest).copied().unwrap_or(0);
                            let projected_bytes = loader
                                .total_original_bytes
                                .saturating_sub(existing_bytes)
                                .saturating_add(loader.staged_original_bytes())
                                .saturating_add(surface_bytes);
                            if projected_bytes > loader.original_byte_budget {
                                bank.original_status.insert(
                                    digest,
                                    OriginalLoadStatus::BudgetFull(
                                        "Original texture budget is full; showing thumbnail instead."
                                            .to_owned(),
                                    ),
                                );
                                loader.record_budget_full_watermark();
                            } else {
                                let image = discover_surface_to_bevy_image(decoded.surface);
                                let handle =
                                    loader.upload(&mut images, &digest, image, surface_bytes);
                                let staged = StagedOriginalUpload {
                                    digest,
                                    handle,
                                    size,
                                    surface_bytes,
                                };
                                if requires_render_ack {
                                    if let Some(bridge) = readiness.as_deref_mut() {
                                        bridge.pending.insert(staged.handle.id());
                                    }
                                    loader.staging_originals.push(staged);
                                } else {
                                    commit_ready_original(
                                        &mut loader,
                                        &mut bank,
                                        panel.as_deref(),
                                        staged,
                                    );
                                }
                            }
                        }
                    }
                    OriginalDecodeOutcome::TooLarge(msg) => {
                        bank.original_status
                            .insert(digest, OriginalLoadStatus::TooLarge(msg));
                    }
                    OriginalDecodeOutcome::BudgetFull {
                        message,
                        spawn_reserved_bytes,
                    } => {
                        if loader.reserved_original_bytes() < spawn_reserved_bytes {
                            // Reserved VRAM already dropped while this worker was
                            // in flight; drop `Loading` so the tile retries on the
                            // next frame instead of latching a stale `BudgetFull`.
                            if matches!(
                                bank.original_status.get(&digest),
                                Some(OriginalLoadStatus::Loading)
                            ) {
                                bank.original_status.remove(&digest);
                            }
                        } else {
                            bank.original_status
                                .insert(digest, OriginalLoadStatus::BudgetFull(message));
                            loader.record_budget_full_watermark();
                        }
                    }
                    OriginalDecodeOutcome::Unavailable(msg) => {
                        bank.original_status
                            .insert(digest, OriginalLoadStatus::Unavailable(msg));
                    }
                    OriginalDecodeOutcome::Error(msg) => {
                        bank.original_status
                            .insert(digest, OriginalLoadStatus::Failed(msg));
                    }
                }
            }
            PreviewReply::OpenExternal { digest, result } => {
                if let Err(err) = result {
                    loader
                        .pending_notices
                        .push(format!("Could not open {digest}: {err}"));
                }
            }
        }
    }

    loader.prune_stale_pending_originals(&mut bank, panel.as_deref());
    loader.pinned_original_bytes = if loader.original_bytes.is_empty() {
        0
    } else {
        recompute_pinned_original_bytes(&loader.original_bytes, panel.as_deref())
    };
    if let Some(panel) = panel.as_deref() {
        // Release `BudgetFull` entries once a tile leaves the pinned set.
        bank.original_status.retain(|digest, status| {
            !matches!(status, OriginalLoadStatus::BudgetFull(_))
                || is_original_pinned(Some(panel), digest)
        });
        if !bank
            .original_status
            .values()
            .any(|status| matches!(status, OriginalLoadStatus::BudgetFull(_)))
        {
            loader.last_budget_full_reserved_bytes = None;
        }
    }

    if let (Some(scene), Some(sid)) = (scene.as_deref(), loader.active_session.clone()) {
        let wake = proxy.as_deref().map(|p| (**p).clone());
        if pumped_thumbs && !loader.pending_thumbs.is_empty() {
            loader.pump_thumb_queue(&scene.client, &sid, wake.clone());
        }
        if pumped_originals && !loader.pending_originals.is_empty() {
            loader.pump_original_queue(&scene.client, &sid, &mut bank, panel.as_deref(), wake);
        }
    }
}

/// The digests Discover shows, or is about to scroll to.
fn digests_on_display(panel: &Panel, review_slots: &Query<&ReviewTileSlot>) -> HashSet<String> {
    let mut shown = HashSet::new();
    match panel.workspace {
        DiscoveryWorkspace::Review => {
            shown.extend(review_slots.iter().map(|slot| slot.digest.clone()));
            shown.extend(panel.materialized_tile_digests.iter().cloned());
            shown.extend(panel.review.preview_digest.clone());
        }
        DiscoveryWorkspace::Pools => {
            let staged = panel.pools.latest_staged.iter();
            shown.extend(staged.map(|item| item.digest.clone()));
        }
        DiscoveryWorkspace::Target => {}
    }
    shown
}

/// Frees the textures nobody needs: all of them [`CLOSED_RETENTION`] after
/// Discover closes, or at once while the GPU is yielded. Popped-out cards keep
/// theirs, and so does what an open Discover shows.
#[allow(clippy::too_many_arguments)]
fn release_unwanted_previews(
    mut loader: ResMut<DiscoveryPreviewLoader>,
    mut bank: ResMut<PreviewTextureBank>,
    images: Res<Assets<Image>>,
    mut readiness: ResMut<DiscoveryPreviewGpuReadiness>,
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    loading: Res<ImageLoadingState>,
    review_slots: Query<&ReviewTileSlot>,
    mut nodes: Query<&mut ImageNode>,
    time: Res<Time<Real>>,
    mut closed_at: Local<Option<Duration>>,
) {
    if pause.discovering() {
        *closed_at = None;
    } else if closed_at.is_none() {
        *closed_at = Some(time.elapsed());
    }
    let lapsed = closed_at.is_some_and(|at| time.elapsed() - at >= CLOSED_RETENTION);
    loader.wanted = (lapsed || loading.gpu_yielded()).then(|| {
        let mut wanted: HashSet<String> = panel.world_cards.iter().cloned().collect();
        if closed_at.is_none() {
            wanted.extend(digests_on_display(&panel, &review_slots));
        }
        wanted
    });

    loader.uploaded.retain(|&id, _| images.contains(id));
    readiness.pending.retain(|&id| images.contains(id));
    readiness.ready.retain(|&id| images.contains(id));
    loader.drop_unwanted(&mut bank);
    if !loader.is_releasing() {
        return;
    }
    // Hidden tiles still hold the texture they last showed.
    for mut node in &mut nodes {
        let unwanted = loader
            .uploaded
            .get(&node.image.id())
            .is_some_and(|preview| !loader.wants(&preview.digest));
        if unwanted {
            node.image = TRANSPARENT_IMAGE_HANDLE;
        }
    }
}

// ---------------------------------------------------------------------------
// Private 0700 viewer temp-file lifecycle (§13 E6)
// ---------------------------------------------------------------------------

/// Owns the per-process private mode-0700 temp directory for `Open in default app`.
/// Files stay alive across modal closes so external viewers keep reading them,
/// and the folder is removed on clean exit (`cleanup_on_exit` + `Drop`).
#[derive(Resource)]
pub struct DiscoveryTempDir {
    pub path: PathBuf,
    last_sweep_secs: f64,
}

impl Default for DiscoveryTempDir {
    fn default() -> Self {
        Self {
            path: std::env::temp_dir().join(format!("{TEMP_DIR_PREFIX}{}", std::process::id())),
            last_sweep_secs: 0.0,
        }
    }
}

impl Drop for DiscoveryTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn sanitize_token(raw: &str, fallback: &str) -> String {
    let clean: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(96)
        .collect();
    if clean.is_empty() {
        fallback.to_owned()
    } else {
        clean
    }
}

/// Ensures `dir` exists with mode `0o700` on Unix and writes `<digest>.<ext>` inside it.
pub fn write_private_temp_file(
    dir: &Path,
    digest: &str,
    extension: &str,
    bytes: &[u8],
) -> Result<PathBuf, String> {
    ensure_private_dir(dir)?;
    let safe_digest = sanitize_token(digest, "image");
    let safe_ext = sanitize_token(extension, "bin");
    let file_path = dir.join(format!("{safe_digest}.{safe_ext}"));
    std::fs::write(&file_path, bytes).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&file_path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(file_path)
}

fn ensure_private_dir(dir: &Path) -> Result<(), String> {
    if !dir.exists() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)
                .map_err(|e| e.to_string())?;
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Removes sibling `spatial-viewer-discovery-*` folders inside `parent` whose
/// modification time is older than `max_age`, never touching `own_dir`.
pub fn sweep_stale_temp_dirs_in(parent: &Path, own_dir: &Path, max_age: Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if path == own_dir || !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with(TEMP_DIR_PREFIX) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        let age = now.duration_since(modified).unwrap_or(Duration::ZERO);
        if age >= max_age && std::fs::remove_dir_all(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

fn sweep_stale_temp_dirs_startup(temp_dir: Res<DiscoveryTempDir>) {
    let _ = sweep_stale_temp_dirs_in(&std::env::temp_dir(), &temp_dir.path, STALE_TEMP_AGE);
}

fn hourly_temp_sweep(mut temp_dir: ResMut<DiscoveryTempDir>, time: Option<Res<Time<Real>>>) {
    let now = time.as_deref().map_or(0.0, Time::elapsed_secs_f64);
    if now - temp_dir.last_sweep_secs >= SWEEP_INTERVAL_SECS {
        temp_dir.last_sweep_secs = now;
        let _ = sweep_stale_temp_dirs_in(&std::env::temp_dir(), &temp_dir.path, STALE_TEMP_AGE);
    }
}

pub(crate) fn cleanup_on_exit(
    mut exit_events: MessageReader<AppExit>,
    temp_dir: Option<Res<DiscoveryTempDir>>,
) {
    if exit_events.read().next().is_some() {
        if let Some(dir) = temp_dir {
            let _ = std::fs::remove_dir_all(&dir.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                if crc & 1 != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(4 + data.len());
        body.extend_from_slice(kind);
        body.extend_from_slice(data);
        let crc = crc32(&body);
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    /// Synthesizes a minimal valid PNG header with arbitrary `(width, height)`
    /// (without allocating a giant pixel buffer) to prove `check_decode_budget`
    /// rejects > 50 MP / > 256 MiB BEFORE decoding pixels!
    fn png_header_only(width: u32, height: u32) -> Vec<u8> {
        let mut ihdr_data = Vec::with_capacity(13);
        ihdr_data.extend_from_slice(&width.to_be_bytes());
        ihdr_data.extend_from_slice(&height.to_be_bytes());
        ihdr_data.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        out.extend_from_slice(&png_chunk(b"IHDR", &ihdr_data));
        out.extend_from_slice(&png_chunk(
            b"IDAT",
            &[
                0x78, 0x01, 0x01, 0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x01,
            ],
        ));
        out.extend_from_slice(&png_chunk(b"IEND", &[]));
        out
    }

    /// The mip chain as one thread builds it, level after level.
    fn serial_mip_levels(pixels: &mut [u8], width: u32, height: u32, mip_level_count: u32) {
        let mip0_len = (width as usize) * (height as usize) * 4;
        let direct_from_mip0 = u64::from(width) * u64::from(height) <= DIRECT_MIP0_PIXEL_LIMIT;
        let mut offset = mip0_len;
        let mut mip1_span: Option<(usize, usize, u32, u32)> = None;
        for mip in 1..mip_level_count {
            let mw = (width >> mip).max(1);
            let mh = (height >> mip).max(1);
            let level_bytes = (mw as usize) * (mh as usize) * 4;
            let (prev_mips, rest) = pixels.split_at_mut(offset);
            let dst_slice = &mut rest[..level_bytes];
            if direct_from_mip0 || mip == 1 {
                spatial_api::resample::downsample_rgba8_linear_antiring_into(
                    &prev_mips[..mip0_len],
                    width,
                    height,
                    mw,
                    mh,
                    dst_slice,
                );
            } else if let Some((start, end, m1w, m1h)) = mip1_span {
                spatial_api::resample::downsample_rgba8_linear_antiring_into(
                    &prev_mips[start..end],
                    m1w,
                    m1h,
                    mw,
                    mh,
                    dst_slice,
                );
            } else {
                spatial_api::resample::downsample_rgba8_linear_antiring_into(
                    &prev_mips[..mip0_len],
                    width,
                    height,
                    mw,
                    mh,
                    dst_slice,
                );
            }
            if !direct_from_mip0 && mip == 1 {
                mip1_span = Some((offset, offset + level_bytes, mw, mh));
            }
            offset += level_bytes;
        }
        assert_eq!(offset, pixels.len());
    }

    #[test]
    fn mip_levels_built_in_parallel_match_a_serial_build_byte_for_byte() {
        // Odd sides, strips, a single pixel, and one past the size where
        // levels come from mip 1 instead of mip 0.
        for (width, height) in [
            (1, 1),
            (1, 37),
            (513, 1),
            (255, 129),
            (301, 777),
            (1024, 1024),
            (2049, 2051),
        ] {
            let levels = hero_mip_level_count(width, height);
            let mut parallel =
                vec![0u8; BillboardTextureFormat::Rgba8.surface_bytes(width, height)];
            let mip0 = (width as usize) * (height as usize) * 4;
            // Noise in every channel, with clear and opaque stretches.
            let mut state = 0x9e37_79b9u32 ^ width.rotate_left(16) ^ height;
            for (i, pixel) in parallel[..mip0].chunks_exact_mut(4).enumerate() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                pixel.copy_from_slice(&state.to_le_bytes());
                match i / 50 % 3 {
                    0 => pixel[3] = 0,
                    1 => pixel[3] = 255,
                    _ => {}
                }
            }
            let mut serial = parallel.clone();
            build_mip_levels(&mut parallel, width, height, levels);
            serial_mip_levels(&mut serial, width, height, levels);
            assert!(parallel == serial, "{width}x{height} differs");
        }
    }

    #[test]
    fn mip_helpers_are_limited_and_come_back() {
        static HELPERS: AtomicUsize = AtomicUsize::new(0);
        for _ in 0..2 {
            let helpers: Vec<_> = (0..5)
                .filter_map(|_| MipHelper::take(&HELPERS, 3))
                .collect();
            assert_eq!(helpers.len(), 3);
            assert_eq!(HELPERS.load(Ordering::Relaxed), 3);
        }
        assert_eq!(HELPERS.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn decode_budget_rejects_over_50mp_before_allocating_pixels() {
        let huge = png_header_only(10_000, 6_000); // 60 MP -> 240 MiB, > 50 MP
        let err = check_decode_budget(&huge).expect_err("60 MP must be rejected");
        assert!(
            matches!(err, OriginalReadError::TooLarge(_)),
            "expected TooLarge, got {err:?}"
        );

        let over_256mib = png_header_only(16_000, 16_000); // 256 MP -> 1 GiB
        let err2 = check_decode_budget(&over_256mib).expect_err("256 MP must be rejected");
        assert!(
            matches!(err2, OriginalReadError::TooLarge(_)),
            "expected TooLarge, got {err2:?}"
        );

        let ok = png_header_only(4_000, 3_000); // 12 MP -> 48 MiB
        assert_eq!(check_decode_budget(&ok).unwrap(), (4_000, 3_000));

        // H8: Very wide / tall images under 50 MP that exceed GPU max_texture_dimension_2d must be TooLarge!
        let wide_banner = png_header_only(16_384, 100); // 1.6 MP, but 16384 > 8192
        assert!(matches!(
            check_decode_budget_with_max_dim(&wide_banner, 8192),
            Err(OriginalReadError::TooLarge(_))
        ));
        let tall_strip = png_header_only(100, 12_000); // 1.2 MP, but 12000 > 8192
        assert!(matches!(
            check_decode_budget_with_max_dim(&tall_strip, 8192),
            Err(OriginalReadError::TooLarge(_))
        ));
        assert_eq!(
            check_decode_budget_with_max_dim(&wide_banner, 16_384).unwrap(),
            (16_384, 100)
        );
    }

    #[test]
    fn private_temp_folder_mode_0700_sanitizes_and_sweeps_stale() {
        let base = std::env::temp_dir().join(format!(
            "spatial-viewer-test-discovery-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let own = base.join(format!("{TEMP_DIR_PREFIX}own"));
        let path = write_private_temp_file(&own, "../bad/digest_1", "png", b"hello").unwrap();
        assert!(path.starts_with(&own));
        assert!(path
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .ends_with(".png"));
        assert_eq!(std::fs::read(&path).unwrap(), b"hello");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&own).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "private temp dir must have mode 0700");
        }

        // Sibling stale folder gets swept with max_age = ZERO while own dir is spared.
        let sibling = base.join(format!("{TEMP_DIR_PREFIX}999999"));
        std::fs::create_dir_all(&sibling).unwrap();
        let unrelated = base.join("unrelated-dir");
        std::fs::create_dir_all(&unrelated).unwrap();

        let swept = sweep_stale_temp_dirs_in(&base, &own, Duration::ZERO);
        assert_eq!(swept, 1);
        assert!(!sibling.exists());
        assert!(own.exists());
        assert!(unrelated.exists());

        let _ = std::fs::remove_dir_all(&base);
    }

    fn encoded_png(width: u32, height: u32) -> Vec<u8> {
        let mut img = image::RgbImage::new(width, height);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgb([
                ((x * 255) / width.max(1)) as u8,
                ((y * 255) / height.max(1)) as u8,
                ((x ^ y) & 0xff) as u8,
            ]);
        }
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, image::ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }

    #[test]
    fn preview_decode_reuses_billboard_mipmaps_and_anisotropic_sampler() {
        use bevy::image::{ImageFilterMode, ImageSampler};

        // Non-multiple-of-4 odd dimensions must stay exact without padding or BC7 loss.
        let png = encoded_png(321, 181);
        for requested_format in [BillboardTextureFormat::Rgba8, BillboardTextureFormat::Bc7] {
            let decoded = decode_billboard_preview(&png, 4096, requested_format).unwrap();
            assert_eq!((decoded.source_width, decoded.source_height), (321, 181));
            assert_eq!((decoded.surface.width, decoded.surface.height), (321, 181));
            assert_eq!(decoded.surface.format, BillboardTextureFormat::Rgba8);
            assert_eq!(
                decoded.surface.mip_level_count,
                crate::media_decode::hero_mip_level_count(
                    decoded.surface.width,
                    decoded.surface.height
                )
            );
            assert!(decoded.surface.mip_level_count > 1);
            let image = discover_surface_to_bevy_image(decoded.surface);
            assert_eq!(
                image.texture_descriptor.mip_level_count,
                crate::media_decode::hero_mip_level_count(image.width(), image.height())
            );
            match image.sampler {
                ImageSampler::Descriptor(desc) => {
                    assert_eq!(desc.min_filter, ImageFilterMode::Linear);
                    assert_eq!(desc.mag_filter, ImageFilterMode::Linear);
                    assert_eq!(desc.mipmap_filter, ImageFilterMode::Linear);
                    assert_eq!(desc.anisotropy_clamp, 16);
                }
                other => panic!("expected explicit 16x anisotropic sampler, got {other:?}"),
            }
        }
    }

    #[test]
    fn multiple_originals_stay_resident_and_world_cards_are_pinned_against_eviction() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.active_session = Some("sess-1".into());
        }
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.world_cards.insert("card-a".into());
            panel.world_cards.insert("card-b".into());
        }

        let png_a = encoded_png(128, 96);
        let png_b = encoded_png(96, 128);
        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        let session_gen = app.world().resource::<DiscoveryPreviewLoader>().session_gen;
        for (digest, bytes) in [("card-a", &png_a), ("card-b", &png_b)] {
            let status = decode_original_guarded(bytes, 4096, BillboardTextureFormat::Rgba8);
            tx.send(PreviewReply::Original {
                session_id: "sess-1".into(),
                session_gen,
                digest: digest.into(),
                raw: None,
                status,
                _cpu_permit: None,
            })
            .unwrap();
        }
        app.update();

        let bank = app.world().resource::<PreviewTextureBank>();
        let handle_a = bank.originals.get("card-a").expect("card-a original kept");
        let handle_b = bank.originals.get("card-b").expect("card-b original kept");
        assert_eq!(
            bank.image_sizes.get(&handle_a.id()),
            Some(&UVec2::new(128, 96))
        );
        assert_eq!(
            bank.image_sizes.get(&handle_b.id()),
            Some(&UVec2::new(96, 128))
        );

        // Overflow MAX_CACHED_ORIGINALS with unpinned digests: pinned world cards must stay!
        let small_png = encoded_png(16, 16);
        for i in 0..(MAX_CACHED_ORIGINALS + 8) {
            let status = decode_original_guarded(&small_png, 4096, BillboardTextureFormat::Rgba8);
            tx.send(PreviewReply::Original {
                session_id: "sess-1".into(),
                session_gen,
                digest: format!("extra-{i}"),
                raw: None,
                status,
                _cpu_permit: None,
            })
            .unwrap();
        }
        app.update();

        let bank = app.world().resource::<PreviewTextureBank>();
        assert!(bank.originals.contains_key("card-a"));
        assert!(bank.originals.contains_key("card-b"));
        assert!(bank.originals.len() <= MAX_CACHED_ORIGINALS);
    }

    #[test]
    fn original_cache_enforces_byte_budget_and_caps_new_cards_when_pinned_fill_budget() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        let png_big = encoded_png(128, 128);
        let one_surface_bytes =
            match decode_original_guarded(&png_big, 4096, BillboardTextureFormat::Rgba8) {
                OriginalDecodeOutcome::Ready(d) => d.surface.pixels.len(),
                _ => panic!("expected ready decode"),
            };
        // Budget fits ~1.5 surfaces: 2 unpinned surfaces must evict the older one,
        // and 2 pinned surfaces fill the budget and clamp new decodes to MAX_THUMBNAIL_SIDE.
        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.active_session = Some("sess-budget".into());
            loader.original_byte_budget = one_surface_bytes + one_surface_bytes / 2;
        }
        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        let session_gen = app.world().resource::<DiscoveryPreviewLoader>().session_gen;
        for digest in ["unpinned-1", "unpinned-2"] {
            let status = decode_original_guarded(&png_big, 4096, BillboardTextureFormat::Rgba8);
            tx.send(PreviewReply::Original {
                session_id: "sess-budget".into(),
                session_gen,
                digest: digest.into(),
                raw: None,
                status,
                _cpu_permit: None,
            })
            .unwrap();
        }
        app.update();
        let bank = app.world().resource::<PreviewTextureBank>();
        assert!(
            !bank.originals.contains_key("unpinned-1") && bank.originals.contains_key("unpinned-2"),
            "byte budget must evict older unpinned original even below count cap"
        );

        // Pin two cards: the first fits in the 1.5x budget, while the second
        // exceeds the remaining budget and must NOT upload to Assets<Image>,
        // keeping pinned + resident strictly <= original_byte_budget.
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.world_cards.insert("pinned-1".into());
            panel.world_cards.insert("pinned-2".into());
        }
        let images_before_pinned = app.world().resource::<Assets<Image>>().len();
        for digest in ["pinned-1", "pinned-2"] {
            let status = decode_original_guarded(&png_big, 4096, BillboardTextureFormat::Rgba8);
            tx.send(PreviewReply::Original {
                session_id: "sess-budget".into(),
                session_gen,
                digest: digest.into(),
                raw: None,
                status,
                _cpu_permit: None,
            })
            .unwrap();
        }
        app.update();
        let loader = app.world().resource::<DiscoveryPreviewLoader>();
        let bank = app.world().resource::<PreviewTextureBank>();
        assert!(bank.originals.contains_key("pinned-1"));
        assert!(
            !bank.originals.contains_key("pinned-2"),
            "second pinned original exceeding budget must not upload or bypass cap"
        );
        assert!(matches!(
            bank.original_status.get("pinned-2"),
            Some(OriginalLoadStatus::BudgetFull(_))
        ));
        assert!(loader.total_original_bytes <= loader.original_byte_budget);
        assert_eq!(
            app.world().resource::<Assets<Image>>().len(),
            images_before_pinned + 1,
            "rejected over-budget original must not allocate a GPU Image asset"
        );

        // Aspect-exact budget fitting: with 32 MiB free on RGBA8, a panoramic
        // 6000x1000 original (~30.5 MiB with mips) fits at FULL 6000x1000 instead
        // of being shrunk to a ~2504px square estimate.
        let pano_cap = fit_original_cap_to_budget(
            DecodedImageHeader::rgba8(6000, 1000),
            8192,
            32 << 20,
            0,
            BillboardTextureFormat::Rgba8,
        )
        .expect("6000x1000 panoramic RGBA8 mip chain (~30.5 MiB) fits inside 32 MiB");
        assert_eq!(pano_cap, 6000);

        // With 12 MiB remaining on RGBA8, a 2048x1024 photo (~10.7 MiB) fits at
        // full resolution, while with 6 MiB remaining it scales cleanly to the
        // largest fitting size instead of being falsely rejected as TooLarge.
        let wide_photo = encoded_png(2048, 1024);
        match decode_original_guarded_with_budget(
            &wide_photo,
            8192,
            6 << 20,
            BillboardTextureFormat::Rgba8,
        ) {
            OriginalDecodeOutcome::Ready(decoded) => {
                assert_eq!((decoded.source_width, decoded.source_height), (2048, 1024));
                assert!(
                    decoded.surface.pixels.len() <= (6 << 20),
                    "encoded surface bytes ({}) must fit inside 6 MiB remaining budget",
                    decoded.surface.pixels.len()
                );
                assert!(
                    decoded.surface.width >= spatial_api::THUMBNAIL_BUCKETS[1],
                    "2048x1024 with 6 MiB budget must keep >= 1024 px width, got {}",
                    decoded.surface.width
                );
            }
            _ => panic!("valid 2048x1024 photo must downscale cleanly rather than fail TooLarge"),
        }
        // When pinned bytes fully consume the budget (0 bytes remaining),
        // decode_original_guarded_with_budget returns BudgetFull (keeping
        // "Open in default app" enabled while falling back to the thumbnail).
        assert!(matches!(
            decode_original_guarded_with_budget(
                &wide_photo,
                8192,
                0,
                BillboardTextureFormat::Rgba8,
            ),
            OriginalDecodeOutcome::BudgetFull { .. }
        ));
    }

    #[test]
    fn thumbnail_cache_enforces_byte_budget_and_pauses_staging_when_full() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<DiscoveryPreviewGpuReadiness>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        let png = encoded_png(128, 128);
        let one_thumb_bytes = decode_billboard_preview(&png, 4096, BillboardTextureFormat::Rgba8)
            .unwrap()
            .surface
            .pixels
            .len();

        // Active workers reserve worst-case staging bytes so concurrent workers
        // cannot overshoot max_staged_thumb_bytes (e.g. 6 x 2048² RGBA8 = 128 MiB).
        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.texture_format = BillboardTextureFormat::Rgba8;
            loader.thumb_byte_budget = MAX_CACHED_THUMB_BYTES_RGBA8;
            loader.max_staged_thumb_bytes = MAX_STAGED_THUMB_BYTES;
            for i in 0..6 {
                loader.in_flight_thumbs.insert((format!("w-{i}"), 2048));
            }
            loader.active_thumb_workers = 6;
            assert!(
                !loader.can_admit_thumb_worker(2048),
                "7th concurrent 2048² RGBA8 worker would exceed 128 MiB staging cap"
            );
            loader.in_flight_thumbs.clear();
            loader.active_thumb_workers = 0;
        }

        // Budget fits 1.5 thumbnails: uploading 2 must evict the first BEFORE
        // resident bytes exceed thumb_byte_budget.
        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.active_session = Some("sess-thumb".into());
            loader.thumb_byte_budget = one_thumb_bytes + one_thumb_bytes / 2;
            loader.max_staged_thumb_bytes = one_thumb_bytes;
        }
        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        let session_gen = app.world().resource::<DiscoveryPreviewLoader>().session_gen;
        for digest in ["thumb-1", "thumb-2"] {
            let decoded = decode_billboard_preview(&png, 4096, BillboardTextureFormat::Rgba8);
            tx.send(PreviewReply::Thumb {
                session_id: "sess-thumb".into(),
                session_gen,
                digest: digest.into(),
                bucket: 512,
                result: decoded,
            })
            .unwrap();
        }
        app.update();
        {
            let bank = app.world().resource::<PreviewTextureBank>();
            let loader = app.world().resource::<DiscoveryPreviewLoader>();
            assert!(!bank.thumbnails.contains_key(&("thumb-1".into(), 512)));
            assert!(bank.thumbnails.contains_key(&("thumb-2".into(), 512)));
            assert!(loader.total_thumb_bytes <= loader.thumb_byte_budget);
        }

        // With render-world ack enabled, staging one thumbnail hits
        // max_staged_thumb_bytes and pauses new thumbnail worker admission
        // until the GPU ack drains the staged texture.
        {
            app.world_mut()
                .resource_mut::<DiscoveryPreviewGpuReadiness>()
                .requires_render_ack = true;
        }
        let decoded = decode_billboard_preview(&png, 4096, BillboardTextureFormat::Rgba8);
        tx.send(PreviewReply::Thumb {
            session_id: "sess-thumb".into(),
            session_gen,
            digest: "thumb-3".into(),
            bucket: 512,
            result: decoded,
        })
        .unwrap();
        app.update();
        assert!(
            !app.world()
                .resource::<DiscoveryPreviewLoader>()
                .can_admit_thumb_worker(128),
            "staging queue at max_staged_thumb_bytes must pause new thumb workers"
        );
        // Existing resident thumb-2 must already have been evicted before thumb-3 uploaded.
        assert!(
            !app.world()
                .resource::<PreviewTextureBank>()
                .thumbnails
                .contains_key(&("thumb-2".into(), 512)),
            "resident thumbnail must evict before staged upload exceeds byte budget"
        );

        let pending_id = *app
            .world()
            .resource::<DiscoveryPreviewGpuReadiness>()
            .pending
            .iter()
            .next()
            .unwrap();
        {
            let mut readiness = app
                .world_mut()
                .resource_mut::<DiscoveryPreviewGpuReadiness>();
            readiness.pending.remove(&pending_id);
            readiness.ready.insert(pending_id);
        }
        app.update();
        assert!(
            app.world()
                .resource::<DiscoveryPreviewLoader>()
                .can_admit_thumb_worker(128),
            "draining staged thumbnails must reopen worker admission"
        );
        assert!(app
            .world()
            .resource::<PreviewTextureBank>()
            .thumbnails
            .contains_key(&("thumb-3".into(), 512)));

        // Pin thumb-3 so the resident budget is saturated; a new incoming thumb
        // that cannot fit must NOT allocate an Image asset or exceed thumb_byte_budget.
        app.world_mut().spawn(ReviewTileSlot {
            row: 0,
            col: 0,
            digest: "thumb-3".into(),
            bucket: 512,
        });
        let images_before_overflow = app.world().resource::<Assets<Image>>().len();
        let decoded = decode_billboard_preview(&png, 4096, BillboardTextureFormat::Rgba8);
        tx.send(PreviewReply::Thumb {
            session_id: "sess-thumb".into(),
            session_gen,
            digest: "thumb-overflow".into(),
            bucket: 512,
            result: decoded,
        })
        .unwrap();
        app.update();
        assert_eq!(
            app.world().resource::<Assets<Image>>().len(),
            images_before_overflow,
            "over-budget thumbnail reply must defer upload when pinned thumbs fill budget"
        );
        let loader = app.world().resource::<DiscoveryPreviewLoader>();
        assert!(loader.total_thumb_bytes <= loader.thumb_byte_budget);
    }

    #[test]
    fn pinned_review_slot_thumbnails_survive_byte_budget_eviction() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        // Materialize two live Review grid slots requesting 768 px. When visible-a
        // has BOTH 768 and 1024 cached, rendering displays 1024 (the largest bucket),
        // so eviction must pin 1024 and evict the unused 768 & offscreen tiles.
        app.world_mut().spawn(ReviewTileSlot {
            row: 0,
            col: 0,
            digest: "visible-a".into(),
            bucket: 768,
        });
        app.world_mut().spawn(ReviewTileSlot {
            row: 0,
            col: 1,
            digest: "visible-b".into(),
            bucket: 768,
        });

        let png = encoded_png(128, 128);
        let one_thumb_bytes = decode_billboard_preview(&png, 4096, BillboardTextureFormat::Rgba8)
            .unwrap()
            .surface
            .pixels
            .len();
        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.active_session = Some("sess-pin-thumb".into());
            // Budget fits 2.5 thumbnails: holds both visible tiles' displayed buckets
            // (visible-a@1024 + visible-b@768) while forcing eviction of visible-a@768
            // and offscreen-1@768.
            loader.thumb_byte_budget = one_thumb_bytes * 2 + one_thumb_bytes / 2;
        }
        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        let session_gen = app.world().resource::<DiscoveryPreviewLoader>().session_gen;

        for (digest, bucket) in [
            ("visible-a", 768u32),
            ("visible-a", 1024u32),
            ("offscreen-1", 768u32),
            ("visible-b", 768u32),
        ] {
            let decoded = decode_billboard_preview(&png, 4096, BillboardTextureFormat::Rgba8);
            tx.send(PreviewReply::Thumb {
                session_id: "sess-pin-thumb".into(),
                session_gen,
                digest: digest.into(),
                bucket,
                result: decoded,
            })
            .unwrap();
        }
        app.update();

        let bank = app.world().resource::<PreviewTextureBank>();
        assert!(
            bank.thumbnails.contains_key(&("visible-a".into(), 1024)),
            "rendering displays visible-a@1024, so eviction must pin 1024 (not 768)"
        );
        assert!(
            bank.thumbnails.contains_key(&("visible-b".into(), 768)),
            "materialized visible-b 768 thumbnail must remain pinned"
        );
        assert!(
            !bank.thumbnails.contains_key(&("offscreen-1".into(), 768)),
            "off-screen unpinned thumbnail must evict under budget pressure"
        );
        assert!(
            !bank.thumbnails.contains_key(&("visible-a".into(), 768)),
            "unused 768 bucket for visible-a must evict once 1024 is displayed"
        );
    }

    #[test]
    fn rapid_lightbox_navigation_drops_stale_pending_originals() {
        let mut loader = DiscoveryPreviewLoader::default();
        let mut bank = PreviewTextureBank::default();
        let mut panel = Panel::default();
        panel.world_cards.insert("card-keep".into());
        panel.review.preview_digest = Some("lightbox-d".into());

        for digest in ["lightbox-b", "lightbox-c", "card-keep", "lightbox-d"] {
            loader.pending_originals.push_back(digest.into());
            bank.original_status
                .insert(digest.into(), OriginalLoadStatus::Loading);
        }

        loader.prune_stale_pending_originals(&mut bank, Some(&panel));

        let remaining: Vec<&str> = loader
            .pending_originals
            .iter()
            .map(String::as_str)
            .collect();
        assert_eq!(remaining, vec!["card-keep", "lightbox-d"]);
        assert!(!bank.original_status.contains_key("lightbox-b"));
        assert!(!bank.original_status.contains_key("lightbox-c"));
        assert_eq!(
            bank.original_status.get("card-keep"),
            Some(&OriginalLoadStatus::Loading)
        );
        assert_eq!(
            bank.original_status.get("lightbox-d"),
            Some(&OriginalLoadStatus::Loading)
        );
    }

    #[test]
    fn gpu_readiness_holds_replacement_textures_until_render_world_confirms_upload() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<DiscoveryPreviewGpuReadiness>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        let existing_thumb = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.active_session = Some("sess-gpu".into());
            let mut readiness = app
                .world_mut()
                .resource_mut::<DiscoveryPreviewGpuReadiness>();
            readiness.requires_render_ack = true;
            let mut bank = app.world_mut().resource_mut::<PreviewTextureBank>();
            bank.thumbnails
                .insert(("dig-swap".into(), 256), existing_thumb.clone());
        }

        let png = encoded_png(128, 96);
        let status = decode_original_guarded(&png, 4096, BillboardTextureFormat::Rgba8);
        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        let session_gen = app.world().resource::<DiscoveryPreviewLoader>().session_gen;
        tx.send(PreviewReply::Original {
            session_id: "sess-gpu".into(),
            session_gen,
            digest: "dig-swap".into(),
            raw: None,
            status,
            _cpu_permit: None,
        })
        .unwrap();
        app.update();

        // Before the render world confirms GpuImage upload, the bank must NOT
        // expose the un-uploaded original handle (existing 256 px thumb stays bound).
        assert!(
            !app.world()
                .resource::<PreviewTextureBank>()
                .originals
                .contains_key("dig-swap"),
            "replacement original must stay staged until render world confirms GPU upload"
        );
        let pending_id = {
            let readiness = app.world().resource::<DiscoveryPreviewGpuReadiness>();
            assert_eq!(readiness.pending.len(), 1);
            *readiness.pending.iter().next().unwrap()
        };

        // Simulate RenderWorld confirming GpuImage readiness on a later frame.
        {
            let mut readiness = app
                .world_mut()
                .resource_mut::<DiscoveryPreviewGpuReadiness>();
            readiness.pending.remove(&pending_id);
            readiness.ready.insert(pending_id);
        }
        app.update();

        let bank = app.world().resource::<PreviewTextureBank>();
        let committed = bank
            .originals
            .get("dig-swap")
            .expect("original commits once GPU upload is confirmed");
        assert_eq!(committed.id(), pending_id);
        assert_eq!(
            bank.original_status.get("dig-swap"),
            Some(&OriginalLoadStatus::Ready)
        );
    }

    #[test]
    fn stale_session_replies_never_clear_active_in_flight_entries_and_release_worker_slots() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        let old_gen;
        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            let mut bank = PreviewTextureBank::default();
            loader.sync_session(Some("sess-a"), &mut bank);
            old_gen = loader.session_gen;
            loader.active_thumb_workers = 1;
            loader.active_original_workers = 1;
            // Switch to session B and register fresh in-flight entries for the same digest.
            loader.sync_session(Some("sess-b"), &mut bank);
            loader.in_flight_thumbs.insert(("same-digest".into(), 512));
            loader.in_flight_originals.insert("same-digest".into());
            loader.active_thumb_workers += 1;
            loader.active_original_workers += 1;
        }

        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        tx.send(PreviewReply::Thumb {
            session_id: "sess-a".into(),
            session_gen: old_gen,
            digest: "same-digest".into(),
            bucket: 512,
            result: Err("late".into()),
        })
        .unwrap();
        tx.send(PreviewReply::Original {
            session_id: "sess-a".into(),
            session_gen: old_gen,
            digest: "same-digest".into(),
            raw: None,
            status: OriginalDecodeOutcome::Error("late".into()),
            _cpu_permit: None,
        })
        .unwrap();
        app.update();

        let loader = app.world().resource::<DiscoveryPreviewLoader>();
        assert!(
            loader
                .in_flight_thumbs
                .contains(&("same-digest".into(), 512)),
            "late session-A thumbnail reply must not remove session-B's in-flight entry"
        );
        assert!(
            loader.in_flight_originals.contains("same-digest"),
            "late session-A original reply must not remove session-B's in-flight entry"
        );
        assert_eq!(loader.active_thumb_workers, 1);
        assert_eq!(loader.active_original_workers, 1);
    }

    #[test]
    fn original_decode_bounds_peak_cpu_memory_separately_from_gpu_budget() {
        let png_header_rgba16 = |width: u32, height: u32| -> Vec<u8> {
            let mut ihdr_data = Vec::with_capacity(13);
            ihdr_data.extend_from_slice(&width.to_be_bytes());
            ihdr_data.extend_from_slice(&height.to_be_bytes());
            ihdr_data.extend_from_slice(&[16, 6, 0, 0, 0]); // 16-bit RGBA
            let mut out = Vec::new();
            out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
            out.extend_from_slice(&png_chunk(b"IHDR", &ihdr_data));
            out.extend_from_slice(&png_chunk(
                b"IDAT",
                &[
                    0x78, 0x01, 0x01, 0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x01,
                ],
            ));
            out.extend_from_slice(&png_chunk(b"IEND", &[]));
            out
        };

        // A 7000x7000 RGBA8 original (49 MP) is admitted by `check_decode_budget`,
        // yet holding source + full mip chain would exceed 256 MiB even when
        // 1 GiB of GPU cache is free. Peak CPU accounting must cap it below
        // 7000 so overlapping decode + resize + mip buffers stay <= 256 MiB.
        let hdr_7k = DecodedImageHeader::rgba8(7000, 7000);
        let cap_7k = fit_original_cap_to_budget(
            hdr_7k,
            8192,
            MAX_CACHED_ORIGINAL_BYTES,
            8 << 20,
            BillboardTextureFormat::Rgba8,
        )
        .expect("7000x7000 must still fit above the 1024px floor inside 256 MiB peak CPU");
        assert!(
            (3500..7000).contains(&cap_7k),
            "7000x7000 should downscale moderately to keep peak CPU <= 256 MiB (got {cap_7k})"
        );
        assert!(
            peak_original_decode_bytes(hdr_7k, cap_7k, 8 << 20) <= MAX_DECODED_RGBA_BYTES,
            "chosen cap {cap_7k} must keep peak CPU decode strictly <= 256 MiB"
        );
        assert!(
            peak_original_decode_bytes(hdr_7k, 7000, 8 << 20) > MAX_DECODED_RGBA_BYTES,
            "unscaled 7000x7000 native path exceeds 256 MiB peak CPU"
        );

        // Even at maximum 32 MiB compressed download size, 7000x7000 stays <= 256 MiB peak.
        let cap_7k_max_dl = fit_original_cap_to_budget(
            hdr_7k,
            8192,
            MAX_CACHED_ORIGINAL_BYTES,
            spatial_api::MAX_ORIGINAL_BYTES,
            BillboardTextureFormat::Rgba8,
        )
        .expect("7000x7000 with 32 MiB download still fits above 1024px floor");
        assert!(
            peak_original_decode_bytes(hdr_7k, cap_7k_max_dl, spatial_api::MAX_ORIGINAL_BYTES)
                <= MAX_DECODED_RGBA_BYTES
        );

        // 5000x5000 RGBA8 with an 8 MiB download fits natively inside both budgets.
        let cap_5k = fit_original_cap_to_budget(
            DecodedImageHeader::rgba8(5000, 5000),
            8192,
            MAX_CACHED_ORIGINAL_BYTES,
            8 << 20,
            BillboardTextureFormat::Rgba8,
        )
        .expect("5000x5000 RGBA8 fits natively");
        assert_eq!(cap_5k, 5000);

        // 5000x5000 RGBA16 PNG decodes to 190.7 MiB (8 bytes/px): native
        // conversion overlaps at > 317 MiB, so admission MUST downscale directly
        // from decoded 16-bit rows to keep peak CPU <= 256 MiB!
        let hdr_5k_16 = check_decode_budget_header(&png_header_rgba16(5000, 5000), 8192)
            .expect("5000x5000 RGBA16 header admits under 50 MP / 256 MiB decoded size");
        assert_eq!(hdr_5k_16.decoded_bytes, 5000 * 5000 * 8);
        assert!(
            peak_original_decode_bytes(hdr_5k_16, 5000, 4 << 20) > MAX_DECODED_RGBA_BYTES,
            "5000x5000 RGBA16 native conversion exceeds 256 MiB peak"
        );
        let cap_5k_16 = fit_original_cap_to_budget(
            hdr_5k_16,
            8192,
            MAX_CACHED_ORIGINAL_BYTES,
            4 << 20,
            BillboardTextureFormat::Rgba8,
        )
        .expect("5000x5000 RGBA16 downscales cleanly inside 256 MiB peak CPU");
        assert!(
            (3000..5000).contains(&cap_5k_16),
            "5000x5000 RGBA16 must downscale below native to respect 256 MiB peak (got {cap_5k_16})"
        );
        assert!(
            peak_original_decode_bytes(hdr_5k_16, cap_5k_16, 4 << 20) <= MAX_DECODED_RGBA_BYTES
        );

        // 6500x6500 RGBA16 PNG (~322 MiB decoded pixel buffer) is rejected BEFORE decoding pixels.
        assert!(matches!(
            check_decode_budget_header(&png_header_rgba16(6500, 6500), 8192),
            Err(OriginalReadError::TooLarge(_))
        ));

        // Codec-specific scratch accounting: a 7000x7000 opaque lossless WebP
        // (VP8L, no alpha) decodes via a 4 B/px RGBA scratch + 3 B/px RGB copy
        // (> 327 MiB heap peak), and a 7000x7000 progressive JPEG (SOF2) retains
        // ~295 MiB of i16 DCT coefficients alongside the 147 MiB RGB output.
        // Both must be rejected pre-decode as TooLarge!
        let mut webp_vp8l_7k = Vec::new();
        let vp8l_bits: u32 = (7000 - 1) | ((7000 - 1) << 14); // alpha bit 28 == 0
        let vp8l_payload: [u8; 5] = [
            0x2f,
            (vp8l_bits & 0xff) as u8,
            ((vp8l_bits >> 8) & 0xff) as u8,
            ((vp8l_bits >> 16) & 0xff) as u8,
            ((vp8l_bits >> 24) & 0xff) as u8,
        ];
        webp_vp8l_7k.extend_from_slice(b"RIFF");
        webp_vp8l_7k.extend_from_slice(&(4u32 + 8 + 6).to_le_bytes());
        webp_vp8l_7k.extend_from_slice(b"WEBP");
        webp_vp8l_7k.extend_from_slice(b"VP8L");
        webp_vp8l_7k.extend_from_slice(&5u32.to_le_bytes());
        webp_vp8l_7k.extend_from_slice(&vp8l_payload);
        webp_vp8l_7k.push(0); // even chunk padding
        assert!(
            codec_decode_phase_bytes(
                &webp_vp8l_7k,
                Some(image::ImageFormat::WebP),
                7000,
                7000,
                7000 * 7000 * 3,
            ) > MAX_DECODED_RGBA_BYTES,
            "opaque 7000x7000 VP8L WebP codec peak must exceed 256 MiB"
        );
        assert!(matches!(
            check_decode_budget_header(&webp_vp8l_7k, 8192),
            Err(OriginalReadError::TooLarge(_))
        ));

        let mut prog_jpeg_7k = vec![0xff, 0xd8, 0xff, 0xc2, 0x00, 17, 8];
        prog_jpeg_7k.extend_from_slice(&7000u16.to_be_bytes());
        prog_jpeg_7k.extend_from_slice(&7000u16.to_be_bytes());
        prog_jpeg_7k.push(3); // 3 components
        prog_jpeg_7k.extend_from_slice(&[1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
        prog_jpeg_7k.extend_from_slice(&[0xff, 0xd9]);
        assert!(
            codec_decode_phase_bytes(
                &prog_jpeg_7k,
                Some(image::ImageFormat::Jpeg),
                7000,
                7000,
                7000 * 7000 * 3,
            ) > MAX_DECODED_RGBA_BYTES,
            "7000x7000 progressive JPEG codec peak must exceed 256 MiB"
        );

        // Animated WebP uses canvas dimensions for output + compositing canvas
        // and the first ANMF sub-frame dimensions for codec scratch: a 5500x5500
        // animation with a small 64x64 first frame fits inside 256 MiB, while a
        // 5500x5500 animation with a full-canvas 5500x5500 first frame exceeds it.
        let build_anim_webp = |canvas_side: u32, frame_side: u32| -> Vec<u8> {
            let cw = canvas_side - 1;
            let fw = frame_side - 1;
            let mut vp8x = [0u8; 10];
            vp8x[0] = 0x12; // animation (0x02) + alpha (0x10)
            vp8x[4..7].copy_from_slice(&cw.to_le_bytes()[..3]);
            vp8x[7..10].copy_from_slice(&cw.to_le_bytes()[..3]);
            let anim = [0u8; 6];
            let vp8l_bits: u32 = fw | (fw << 14) | (1 << 28);
            let mut anmf = Vec::new();
            anmf.extend_from_slice(&[0u8; 6]); // frame x, y
            anmf.extend_from_slice(&fw.to_le_bytes()[..3]);
            anmf.extend_from_slice(&fw.to_le_bytes()[..3]);
            anmf.extend_from_slice(&[0u8; 4]); // duration + flags
            anmf.extend_from_slice(b"VP8L");
            anmf.extend_from_slice(&5u32.to_le_bytes());
            anmf.push(0x2f);
            anmf.extend_from_slice(&vp8l_bits.to_le_bytes());
            anmf.push(0); // pad
            let mut body = Vec::new();
            body.extend_from_slice(b"WEBP");
            body.extend_from_slice(b"VP8X");
            body.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
            body.extend_from_slice(&vp8x);
            body.extend_from_slice(b"ANIM");
            body.extend_from_slice(&(anim.len() as u32).to_le_bytes());
            body.extend_from_slice(&anim);
            body.extend_from_slice(b"ANMF");
            body.extend_from_slice(&(anmf.len() as u32).to_le_bytes());
            body.extend_from_slice(&anmf);
            let mut out = Vec::new();
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
            out
        };
        let anim_small_frame = build_anim_webp(5500, 64);
        assert!(
            codec_decode_phase_bytes(
                &anim_small_frame,
                Some(image::ImageFormat::WebP),
                5500,
                5500,
                5500 * 5500 * 4,
            ) <= MAX_DECODED_RGBA_BYTES,
            "5500x5500 animated WebP with small 64x64 first ANMF frame must fit <= 256 MiB"
        );
        let anim_full_frame = build_anim_webp(5500, 5500);
        assert!(
            codec_decode_phase_bytes(
                &anim_full_frame,
                Some(image::ImageFormat::WebP),
                5500,
                5500,
                5500 * 5500 * 4,
            ) > MAX_DECODED_RGBA_BYTES,
            "5500x5500 animated WebP with full-canvas first ANMF frame must exceed 256 MiB"
        );

        // Mismatched ANMF vs embedded lossy VP8 dimensions: ANMF claims 64x64
        // while the embedded VP8 keyframe header claims 5500x5500. Preflight
        // must size YUV scratch against the embedded 5500x5500 VP8 dimensions
        // and exceed 256 MiB instead of trusting the smaller ANMF rectangle.
        let anim_mismatched_vp8 = {
            let cw = 5500u32 - 1;
            let fw = 64u32 - 1;
            let mut vp8x = [0u8; 10];
            vp8x[0] = 0x12; // animation + alpha
            vp8x[4..7].copy_from_slice(&cw.to_le_bytes()[..3]);
            vp8x[7..10].copy_from_slice(&cw.to_le_bytes()[..3]);
            let anim = [0u8; 6];
            let mut vp8 = [0u8; 10];
            vp8[3..6].copy_from_slice(&[0x9d, 0x01, 0x2a]);
            vp8[6..8].copy_from_slice(&(5500u16).to_le_bytes());
            vp8[8..10].copy_from_slice(&(5500u16).to_le_bytes());
            let mut anmf = Vec::new();
            anmf.extend_from_slice(&[0u8; 6]);
            anmf.extend_from_slice(&fw.to_le_bytes()[..3]);
            anmf.extend_from_slice(&fw.to_le_bytes()[..3]);
            anmf.extend_from_slice(&[0u8; 4]);
            anmf.extend_from_slice(b"VP8 ");
            anmf.extend_from_slice(&(vp8.len() as u32).to_le_bytes());
            anmf.extend_from_slice(&vp8);
            let mut body = Vec::new();
            body.extend_from_slice(b"WEBP");
            body.extend_from_slice(b"VP8X");
            body.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
            body.extend_from_slice(&vp8x);
            body.extend_from_slice(b"ANIM");
            body.extend_from_slice(&(anim.len() as u32).to_le_bytes());
            body.extend_from_slice(&anim);
            body.extend_from_slice(b"ANMF");
            body.extend_from_slice(&(anmf.len() as u32).to_le_bytes());
            body.extend_from_slice(&anmf);
            let mut out = Vec::new();
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
            out
        };
        assert!(
            codec_decode_phase_bytes(
                &anim_mismatched_vp8,
                Some(image::ImageFormat::WebP),
                5500,
                5500,
                5500 * 5500 * 4,
            ) > MAX_DECODED_RGBA_BYTES,
            "mismatched ANMF (64x64) with embedded 5500x5500 VP8 keyframe must exceed 256 MiB"
        );

        // GPU budget exhaustion returns BudgetFull while CPU peak overflow returns TooLarge.
        assert_eq!(
            fit_original_cap_to_budget(
                DecodedImageHeader::rgba8(2048, 2048),
                8192,
                1 << 20,
                1 << 20,
                BillboardTextureFormat::Rgba8,
            ),
            Err(OriginalCapReject::BudgetFull)
        );
        assert_eq!(
            fit_original_cap_to_budget(
                hdr_7k,
                8192,
                MAX_CACHED_ORIGINAL_BYTES,
                100 << 20,
                BillboardTextureFormat::Rgba8,
            ),
            Err(OriginalCapReject::TooLarge)
        );

        // Verify in-place RGBA8 conversion, direct 16-bit conversion, and
        // streaming downscale across RGBA8, RGB8, Luma8, LumaA8, and RGBA16.
        let mut rgba = image::RgbaImage::new(96, 64);
        let mut rgb = image::RgbImage::new(96, 64);
        let mut luma = image::GrayImage::new(96, 64);
        let mut luma_a = image::GrayAlphaImage::new(96, 64);
        let mut rgba16 = image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::new(96, 64);
        for y in 0..64 {
            for x in 0..96 {
                let r = ((x * 255) / 95) as u8;
                let g = ((y * 255) / 63) as u8;
                let b = ((x ^ y) & 0xff) as u8;
                let a = if (x + y) % 3 == 0 { 0 } else { 200 };
                rgba.put_pixel(x, y, image::Rgba([r, g, b, a]));
                rgb.put_pixel(x, y, image::Rgb([r, g, b]));
                luma.put_pixel(x, y, image::Luma([r]));
                luma_a.put_pixel(x, y, image::LumaA([r, a]));
                rgba16.put_pixel(
                    x,
                    y,
                    image::Rgba([
                        u16::from(r) * 257,
                        u16::from(g) * 257,
                        u16::from(b) * 257,
                        u16::from(a) * 257,
                    ]),
                );
            }
        }
        for dyn_img in [
            image::DynamicImage::ImageRgba8(rgba),
            image::DynamicImage::ImageRgb8(rgb),
            image::DynamicImage::ImageLuma8(luma),
            image::DynamicImage::ImageLumaA8(luma_a),
            image::DynamicImage::ImageRgba16(rgba16),
        ] {
            let expected_native = dyn_img.to_rgba8().into_raw();
            let mut png = Cursor::new(Vec::new());
            dyn_img.write_to(&mut png, image::ImageFormat::Png).unwrap();
            let bytes = png.into_inner();

            let decoded_native =
                decode_billboard_preview(&bytes, 128, BillboardTextureFormat::Rgba8).unwrap();
            assert_eq!(
                &decoded_native.surface.pixels[..expected_native.len()],
                expected_native.as_slice(),
                "native conversion must be bit-exact"
            );

            let decoded_scaled =
                decode_billboard_preview(&bytes, 48, BillboardTextureFormat::Rgba8).unwrap();
            assert_eq!(
                (decoded_scaled.surface.width, decoded_scaled.surface.height),
                (48, 32)
            );
            let expected_scaled = spatial_api::resample::downsample_rgba8_linear_antiring(
                &expected_native,
                96,
                64,
                48,
                32,
            );
            assert_eq!(
                &decoded_scaled.surface.pixels[..expected_scaled.len()],
                expected_scaled.as_slice(),
                "streamed dynamic-image downscale must match RGBA8 reference bit-for-bit"
            );
        }
    }

    #[test]
    fn original_cpu_decode_gate_bounds_concurrent_peak_and_unblocks_on_drop() {
        let gate = Arc::new(OriginalCpuDecodeGate::new(100));
        let mut p1 = gate.acquire(40);
        let p2 = gate.acquire(40);
        assert_eq!(gate.in_use_bytes(), 80);

        let gate_bg = Arc::clone(&gate);
        let (tx, rx) = crossbeam_channel::bounded(1);
        let handle = thread::spawn(move || {
            let _p3 = gate_bg.acquire(60);
            tx.send(gate_bg.in_use_bytes()).unwrap();
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(25)).is_err(),
            "third decode exceeding 100-byte ceiling must wait while 80 bytes are in use"
        );
        // Downgrading p1 from 40 to 10 leaves 50 in use -> 50 + 60 = 110 > 100, still waits.
        p1.downgrade(10);
        assert_eq!(gate.in_use_bytes(), 50);
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());

        // Dropping p1 frees the last 10 bytes (40 in use -> 40 + 60 = 100 <= 100), waking p3.
        drop(p1);
        let observed = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("dropping p1 must immediately wake the waiting 60-byte decode");
        assert!(observed <= 100);
        handle.join().unwrap();
        drop(p2);
        assert_eq!(gate.in_use_bytes(), 0);
    }

    #[test]
    fn original_cpu_decode_gate_preserves_fifo_order_for_large_waiter() {
        let gate = Arc::new(OriginalCpuDecodeGate::new(100));
        let p1 = gate.acquire(60);

        // Large waiter (70 bytes) queues first; small waiter (20 bytes) queues behind it
        // and must NOT jump ahead of the large waiter.
        let (tx_large, rx_large) = crossbeam_channel::bounded(1);
        let gate_l = Arc::clone(&gate);
        let h_large = thread::spawn(move || {
            let _p = gate_l.acquire(70);
            tx_large.send(()).unwrap();
        });
        // Wait until large waiter has entered the FIFO queue.
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while gate.state.lock().unwrap().waiters.is_empty() && std::time::Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(2));
        }

        let (tx_small, rx_small) = crossbeam_channel::bounded(1);
        let gate_s = Arc::clone(&gate);
        let h_small = thread::spawn(move || {
            let _p = gate_s.acquire(20);
            tx_small.send(()).unwrap();
        });
        assert!(
            rx_small.recv_timeout(Duration::from_millis(25)).is_err(),
            "small waiter must respect FIFO behind queued large waiter"
        );
        drop(p1);
        rx_large
            .recv_timeout(Duration::from_secs(2))
            .expect("large waiter must run first");
        rx_small
            .recv_timeout(Duration::from_secs(2))
            .expect("small waiter must run after large waiter finishes");
        h_large.join().unwrap();
        h_small.join().unwrap();
        assert_eq!(gate.in_use_bytes(), 0);
    }

    #[test]
    fn budget_full_retries_automatically_when_pinned_bytes_drop() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        let png_big = encoded_png(128, 128);
        let one_surface_bytes =
            match decode_original_guarded(&png_big, 4096, BillboardTextureFormat::Rgba8) {
                OriginalDecodeOutcome::Ready(d) => d.surface.pixels.len(),
                _ => panic!("expected ready decode"),
            };
        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.active_session = Some("sess-retry".into());
            loader.original_byte_budget = one_surface_bytes + one_surface_bytes / 2;
        }
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel
                .materialized_tile_digests
                .insert("old-overscan".into());
            panel
                .materialized_tile_digests
                .insert("visible-tile".into());
        }
        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        let session_gen = app.world().resource::<DiscoveryPreviewLoader>().session_gen;
        for digest in ["old-overscan", "visible-tile"] {
            let status = decode_original_guarded(&png_big, 4096, BillboardTextureFormat::Rgba8);
            tx.send(PreviewReply::Original {
                session_id: "sess-retry".into(),
                session_gen,
                digest: digest.into(),
                raw: None,
                status,
                _cpu_permit: None,
            })
            .unwrap();
        }
        app.update();
        assert!(
            matches!(
                app.world()
                    .resource::<PreviewTextureBank>()
                    .original_status
                    .get("visible-tile"),
                Some(OriginalLoadStatus::BudgetFull(_))
            ),
            "second pinned tile should hit BudgetFull while old-overscan pins the budget"
        );

        // User scrolls away from `old-overscan` while `visible-tile` stays pinned:
        // pinned VRAM drops, so `visible-tile`'s BudgetFull status must clear automatically!
        app.world_mut()
            .resource_mut::<Panel>()
            .materialized_tile_digests
            .remove("old-overscan");
        app.update();
        assert!(
            !app.world()
                .resource::<PreviewTextureBank>()
                .original_status
                .contains_key("visible-tile"),
            "pinned visible tile must automatically clear BudgetFull once pinned VRAM drops"
        );
    }

    #[test]
    fn budget_full_retries_when_unpinned_staged_upload_drains_without_same_frame_churn() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<DiscoveryPreviewGpuReadiness>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        let png_big = encoded_png(128, 128);
        let one_surface_bytes =
            match decode_original_guarded(&png_big, 4096, BillboardTextureFormat::Rgba8) {
                OriginalDecodeOutcome::Ready(d) => d.surface.pixels.len(),
                _ => panic!("expected ready decode"),
            };
        {
            let mut readiness = app
                .world_mut()
                .resource_mut::<DiscoveryPreviewGpuReadiness>();
            readiness.requires_render_ack = true;
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.active_session = Some("sess-staged-retry".into());
            loader.original_byte_budget = one_surface_bytes;
        }
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel
                .materialized_tile_digests
                .insert("visible-tile".into());
        }
        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        let session_gen = app.world().resource::<DiscoveryPreviewLoader>().session_gen;

        // First reply is unpinned and enters `staging_originals`, filling the
        // budget (`pinned = 0`, `staged = one_surface_bytes`); second pinned
        // reply overflows and hits `BudgetFull` in the same frame — it must NOT
        // be wiped in the same frame.
        for digest in ["unpinned-staged", "visible-tile"] {
            let status = decode_original_guarded(&png_big, 4096, BillboardTextureFormat::Rgba8);
            tx.send(PreviewReply::Original {
                session_id: "sess-staged-retry".into(),
                session_gen,
                digest: digest.into(),
                raw: None,
                status,
                _cpu_permit: None,
            })
            .unwrap();
        }
        app.update();
        assert!(
            matches!(
                app.world()
                    .resource::<PreviewTextureBank>()
                    .original_status
                    .get("visible-tile"),
                Some(OriginalLoadStatus::BudgetFull(_))
            ),
            "visible-tile must remain BudgetFull while unpinned upload is still staged"
        );

        // Once the render world acknowledges the unpinned staged upload,
        // `staged_original_bytes()` drops to 0 while `pinned_original_bytes` is
        // still 0, so `reserved_original_bytes()` drops and `BudgetFull` clears!
        let staged_id = app
            .world()
            .resource::<DiscoveryPreviewLoader>()
            .staging_originals[0]
            .handle
            .id();
        {
            let mut readiness = app
                .world_mut()
                .resource_mut::<DiscoveryPreviewGpuReadiness>();
            readiness.pending.remove(&staged_id);
            readiness.ready.insert(staged_id);
        }
        app.update();
        assert!(
            !app.world()
                .resource::<PreviewTextureBank>()
                .original_status
                .contains_key("visible-tile"),
            "draining an unpinned staged upload must clear BudgetFull so visible-tile retries"
        );
    }

    #[test]
    fn in_flight_budget_full_reply_does_not_latch_after_reserved_bytes_drop() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .add_systems(Update, poll_preview_loader);

        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.active_session = Some("sess-inflight".into());
            loader.active_original_workers = 1;
            loader.in_flight_originals.insert("visible-tile".into());
        }
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel
                .materialized_tile_digests
                .insert("visible-tile".into());
            app.world_mut()
                .resource_mut::<PreviewTextureBank>()
                .original_status
                .insert("visible-tile".into(), OriginalLoadStatus::Loading);
        }

        // Worker rejected at spawn when 900 MiB were reserved, but by reply
        // time reserved bytes dropped to 0: must clear `Loading` for immediate
        // retry instead of latching `BudgetFull` at watermark 0.
        let tx = app.world().resource::<DiscoveryPreviewLoader>().tx.clone();
        let session_gen = app.world().resource::<DiscoveryPreviewLoader>().session_gen;
        tx.send(PreviewReply::Original {
            session_id: "sess-inflight".into(),
            session_gen,
            digest: "visible-tile".into(),
            raw: None,
            status: OriginalDecodeOutcome::BudgetFull {
                message: "full".into(),
                spawn_reserved_bytes: 900 << 20,
            },
            _cpu_permit: None,
        })
        .unwrap();
        app.update();

        assert!(
            !app.world()
                .resource::<PreviewTextureBank>()
                .original_status
                .contains_key("visible-tile"),
            "stale in-flight BudgetFull must clear Loading rather than latch when space is already free"
        );
        assert!(
            app.world()
                .resource::<DiscoveryPreviewLoader>()
                .last_budget_full_reserved_bytes
                .is_none(),
            "stale in-flight BudgetFull must not latch a 0-byte watermark"
        );
    }

    #[test]
    fn allowed_concurrent_original_workers_tapers_near_budget_ceiling() {
        assert_eq!(
            DiscoveryPreviewLoader::allowed_concurrent_original_workers(0),
            0
        );
        assert_eq!(
            DiscoveryPreviewLoader::allowed_concurrent_original_workers(32 << 20),
            1
        );
        assert_eq!(
            DiscoveryPreviewLoader::allowed_concurrent_original_workers(128 << 20),
            2
        );
        assert_eq!(
            DiscoveryPreviewLoader::allowed_concurrent_original_workers(512 << 20),
            MAX_CONCURRENT_ORIGINALS
        );
    }

    /// Discover open on the tile "tile" with a card popped out of "card", all
    /// loaded, and one second between frames.
    fn release_app() -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs(1)))
            .init_asset::<Image>()
            .init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<DiscoveryPreviewGpuReadiness>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<Panel>()
            .init_resource::<PauseMenuState>()
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 20, 4, 0))
            .add_systems(
                Update,
                (poll_preview_loader, release_unwanted_previews).chain(),
            );
        let world = app.world_mut();
        world.resource_mut::<PauseMenuState>().open_discovery();
        world
            .resource_mut::<DiscoveryPreviewLoader>()
            .active_session = Some("session".into());
        let mut panel = world.resource_mut::<Panel>();
        panel.workspace = DiscoveryWorkspace::Review;
        panel.materialized_tile_digests.insert("tile".into());
        panel.world_cards.insert("card".into());
        for digest in ["tile", "card"] {
            finish_load(&mut app, digest);
        }
        app.update();
        // The tile's node outlives the panel, which is only hidden.
        let shown = texture(&app, "tile").unwrap();
        app.world_mut().spawn(ImageNode::new(shown));
        app
    }

    /// Lets a worker hand in the original and a thumbnail of `digest`.
    fn finish_load(app: &mut App, digest: &str) {
        let png = encoded_png(64, 64);
        let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
        loader.active_original_workers += 1;
        loader.active_thumb_workers += 1;
        loader.in_flight_originals.insert(digest.into());
        loader.in_flight_thumbs.insert((digest.into(), 64));
        let (session_id, session_gen) = ("session".to_owned(), loader.session_gen);
        loader
            .tx
            .send(PreviewReply::Original {
                session_id: session_id.clone(),
                session_gen,
                digest: digest.into(),
                raw: None,
                status: decode_original_guarded(&png, 4096, BillboardTextureFormat::Rgba8),
                _cpu_permit: None,
            })
            .unwrap();
        loader
            .tx
            .send(PreviewReply::Thumb {
                session_id,
                session_gen,
                digest: digest.into(),
                bucket: 64,
                result: decode_billboard_preview(&png, 4096, BillboardTextureFormat::Rgba8),
            })
            .unwrap();
    }

    fn texture(app: &App, digest: &str) -> Option<Handle<Image>> {
        let bank = app.world().resource::<PreviewTextureBank>();
        let thumb = bank.thumbnails.get(&(digest.to_owned(), 64));
        let original = bank.originals.get(digest);
        assert_eq!(thumb.is_some(), original.is_some(), "{digest}");
        original.cloned()
    }

    fn gpu_bytes(app: &App) -> usize {
        app.world().resource::<DiscoveryPreviewLoader>().gpu_bytes()
    }

    fn update_times(app: &mut App, frames: usize) {
        for _ in 0..frames {
            app.update();
        }
    }

    #[test]
    fn textures_outlive_a_closed_discover_by_thirty_seconds() {
        let mut app = release_app();
        let both = gpu_bytes(&app);
        let menu = |app: &mut App, open: bool| {
            let mut pause = app.world_mut().resource_mut::<PauseMenuState>();
            if open {
                pause.open_discovery();
            } else {
                pause.close_discovery();
            }
        };
        // Closed for 29 seconds, twice, with a short visit in between.
        menu(&mut app, false);
        update_times(&mut app, 30);
        menu(&mut app, true);
        app.update();
        menu(&mut app, false);
        update_times(&mut app, 30);
        assert!(texture(&app, "tile").is_some());
        assert_eq!(gpu_bytes(&app), both);

        app.update();
        assert!(texture(&app, "tile").is_none());
        let card = texture(&app, "card").expect("a popped-out card keeps its texture");
        app.update();
        assert_eq!(gpu_bytes(&app), both / 2);
        assert!(app.world().resource::<Assets<Image>>().contains(&card));

        // Nothing marks the tile as loaded or failed, so it loads again.
        menu(&mut app, true);
        app.update();
        let bank = app.world().resource::<PreviewTextureBank>();
        assert!(!bank.original_status.contains_key("tile"));
        assert!(bank.failed_thumbnails.is_empty());
        finish_load(&mut app, "tile");
        app.update();
        assert!(texture(&app, "tile").is_some());
        assert_eq!(gpu_bytes(&app), both);
    }

    #[test]
    fn a_yielded_gpu_keeps_only_the_textures_on_display() {
        let mut app = release_app();
        let both = gpu_bytes(&app);
        finish_load(&mut app, "scrolled past");
        app.update();
        assert_eq!(gpu_bytes(&app), both / 2 * 3);

        app.world_mut()
            .resource_mut::<ImageLoadingState>()
            .set_session_gpu_policy(1 << 20, true);
        update_times(&mut app, 2);
        assert!(texture(&app, "scrolled past").is_none());
        assert!(texture(&app, "tile").is_some());
        assert_eq!(gpu_bytes(&app), both);

        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        app.update();
        assert!(texture(&app, "tile").is_none());
        let loader = app.world().resource::<DiscoveryPreviewLoader>();
        assert!(loader.is_releasing(), "still on the GPU in this frame");
        app.update();
        let loader = app.world().resource::<DiscoveryPreviewLoader>();
        assert!(!loader.is_releasing());
        assert!(texture(&app, "card").is_some());
        assert_eq!(gpu_bytes(&app), both / 2);
    }

    #[test]
    fn a_load_that_ends_after_the_release_uploads_nothing() {
        let mut app = release_app();
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        app.world_mut()
            .resource_mut::<PreviewTextureBank>()
            .original_status
            .insert("late".into(), OriginalLoadStatus::Loading);
        update_times(&mut app, 32);
        let released = gpu_bytes(&app);

        finish_load(&mut app, "late");
        app.update();
        assert!(texture(&app, "late").is_none());
        assert_eq!(gpu_bytes(&app), released);
        let bank = app.world().resource::<PreviewTextureBank>();
        assert!(!bank.original_status.contains_key("late"));
        let loader = app.world().resource::<DiscoveryPreviewLoader>();
        assert_eq!(loader.active_original_workers, 0);
        assert_eq!(loader.active_thumb_workers, 0);
        assert!(loader.in_flight_originals.is_empty() && loader.in_flight_thumbs.is_empty());
    }
}
