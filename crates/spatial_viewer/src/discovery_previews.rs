//! Discover thumbnail cache (bucketed 256/512/768/1024 px, max 8 concurrent),
//! full-resolution E6 original preview & world-card loader (50 MP / 256 MiB
//! decode cap checked before pixel allocation, multi-card concurrent LRU cache),
//! reusing the viewer's Hero billboard texture pipeline (linear-light mipmaps,
//! BC7/RGBA8 encoding, anisotropic trilinear sampler), and private mode-0700
//! viewer temp-file lifecycle for `Open in default app`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime};

use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::render::render_asset::{prepare_assets, RenderAssets};
use bevy::render::renderer::RenderDevice;
use bevy::render::texture::GpuImage;
use bevy::render::{ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems};
use bevy::winit::{EventLoopProxy, EventLoopProxyWrapper, WinitUserEvent};
use crossbeam_channel::{unbounded, Receiver, Sender};
use spatial_api::{OriginalBytes, OriginalReadError, SpatialApiClient};
use spatial_viewer_ui::discovery_panel::review::ReviewTileSlot;
use spatial_viewer_ui::discovery_panel::{OriginalLoadStatus, Panel, PreviewTextureBank};

use crate::billboard_menu;
use crate::media_decode::{
    billboard_surface_to_bevy_image, encode_still_billboard_surface_with_piggybacks,
    BillboardSurface, BillboardTextureEncoding, BillboardTextureFormat,
};

/// Maximum concurrent thumbnail fetches to the host (§8.9).
const MAX_CONCURRENT_THUMBS: usize = 8;
/// Bounded GPU thumbnail cache size (count ceiling).
const MAX_CACHED_THUMBS: usize = 256;
/// GPU texture byte ceiling across resident + staged Discover thumbnails on BC7
/// GPUs (128 MiB holds ~160 768² or ~91 1024² mipmapped tiles).
const MAX_CACHED_THUMB_BYTES_BC7: usize = 128 << 20;
/// GPU texture byte ceiling on RGBA8 fallback GPUs without BC7 (256 MiB holds
/// ~80 768² tiles, covering an 8-column Review grid + overscan without thrash).
const MAX_CACHED_THUMB_BYTES_RGBA8: usize = 256 << 20;
/// Cap on decoded thumbnails waiting for GPU upload while Bevy's per-frame
/// upload budget drains, preventing unbounded staging buildup.
const MAX_STAGED_THUMBS: usize = 16;
const MAX_STAGED_THUMB_BYTES: usize = 16 << 20;
/// Maximum concurrent full-resolution original fetches for popped-out cards and
/// the in-modal preview lightbox. Serialized to 1 so peak CPU decode memory
/// stays within the 256 MiB single-image budget and pinned GPU bytes are exact
/// before starting the next original.
const MAX_CONCURRENT_ORIGINALS: usize = 1;
/// Bounded GPU cache size for non-pinned originals (active world cards and the
/// open preview digest are never evicted).
const MAX_CACHED_ORIGINALS: usize = 64;
/// GPU texture byte ceiling for cached Discover originals (512 MiB). Unpinned
/// LRU entries evict before new GPU uploads; when pinned world cards fill the
/// budget so no original fits, newly opened cards keep their high-res thumbnail.
const MAX_CACHED_ORIGINAL_BYTES: usize = 512 << 20;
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
            .add_systems(Update, (poll_preview_loader, hourly_temp_sweep))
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
    },
    OpenExternal {
        digest: String,
        result: Result<PathBuf, String>,
    },
}

enum OriginalDecodeOutcome {
    Ready(DecodedBillboardPreview),
    TooLarge(String),
    BudgetFull(String),
    Unavailable(String),
    Error(String),
}

/// Asynchronous loader and LRU cache manager for Discover thumbnails and E6 originals.
#[derive(Resource)]
pub struct DiscoveryPreviewLoader {
    tx: Sender<PreviewReply>,
    rx: Receiver<PreviewReply>,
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
    /// Sum of `original_bytes` currently pinned by open world cards / preview.
    pinned_original_bytes: usize,
    original_byte_budget: usize,
    /// Newly added `Handle<Image>` textures waiting for GPU upload confirmation
    /// before swapping into `PreviewTextureBank`.
    staging_thumbs: Vec<StagedThumbUpload>,
    staging_originals: Vec<StagedOriginalUpload>,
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
            original_byte_budget: MAX_CACHED_ORIGINAL_BYTES,
            staging_thumbs: Vec::new(),
            staging_originals: Vec::new(),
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

    /// Drops queued original requests whose digest is no longer open in the
    /// preview lightbox or on any active world card so rapid stepping jumps
    /// straight to the current item without decoding skipped intermediates.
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

    /// Fetches and decodes the E6 full-resolution original for popped-out world
    /// cards and the in-modal preview, with the 50 MP / 256 MiB pre-decode
    /// header guard and full Hero mipmap/BC7 texture encoding.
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

    /// Remaining GPU original texture budget after pinned + staged originals.
    fn remaining_original_bytes(&self) -> usize {
        let reserved = self
            .pinned_original_bytes
            .saturating_add(self.staged_original_bytes());
        self.original_byte_budget.saturating_sub(reserved)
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
            let Some(digest) = self.pending_originals.pop_front() else {
                break;
            };
            let remaining_bytes = self.remaining_original_bytes();
            if remaining_bytes == 0 {
                bank.original_status.insert(
                    digest,
                    OriginalLoadStatus::BudgetFull(
                        "Original texture budget is full; showing thumbnail instead.".to_owned(),
                    ),
                );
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
            let wake_c = wake.clone();
            thread::spawn(move || {
                let (raw, status) = match client.discovery_original(&sid, &digest) {
                    Ok(orig) => {
                        let st = decode_original_guarded_with_budget(
                            &orig.bytes,
                            device_max_dim,
                            remaining_bytes,
                            format,
                        );
                        (Some(orig), st)
                    }
                    Err(OriginalReadError::Unavailable(msg)) => {
                        (None, OriginalDecodeOutcome::Unavailable(msg))
                    }
                    Err(OriginalReadError::TooLarge(_)) => (
                        None,
                        OriginalDecodeOutcome::TooLarge(
                            "Too large to preview here. Open it in the default app.".to_owned(),
                        ),
                    ),
                    Err(OriginalReadError::Other(msg)) => (None, OriginalDecodeOutcome::Error(msg)),
                };
                let _ = tx.send(PreviewReply::Original {
                    session_id: sid,
                    session_gen,
                    digest,
                    raw,
                    status,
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

/// Checks image header dimensions against `MAX_PREVIEW_PIXELS` (50 MP),
/// `MAX_DECODED_RGBA_BYTES` (256 MiB), and GPU `max_texture_dimension_2d`
/// BEFORE allocating a pixel buffer (§8.7, H8).
#[cfg(test)]
pub fn check_decode_budget(bytes: &[u8]) -> Result<(u32, u32), OriginalReadError> {
    check_decode_budget_with_max_dim(bytes, DEFAULT_MAX_TEXTURE_DIMENSION)
}

/// Checks image header dimensions against `MAX_PREVIEW_PIXELS`,
/// `MAX_DECODED_RGBA_BYTES`, and an explicit `max_texture_dim` GPU texture side
/// ceiling (falling back to [`DEFAULT_MAX_TEXTURE_DIMENSION`] if `0`).
pub fn check_decode_budget_with_max_dim(
    bytes: &[u8],
    max_texture_dim: u32,
) -> Result<(u32, u32), OriginalReadError> {
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| OriginalReadError::Other(e.to_string()))?;
    // Disable default decoder limits during the header-only dimension read so we
    // always enforce our exact 50 MP / 256 MiB / GPU max dimension policy as `TooLarge`.
    reader.no_limits();
    let (w, h) = reader.into_dimensions().map_err(|e| match e {
        image::ImageError::Limits(_) => OriginalReadError::TooLarge(
            "Too large to preview here. Open it in the default app.".to_owned(),
        ),
        other => OriginalReadError::Other(other.to_string()),
    })?;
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
    if w > max_dim
        || h > max_dim
        || pixels > MAX_PREVIEW_PIXELS
        || rgba_bytes > MAX_DECODED_RGBA_BYTES
    {
        return Err(OriginalReadError::TooLarge(
            "Too large to preview here. Open it in the default app.".to_owned(),
        ));
    }
    Ok((w, h))
}

/// Exact padded surface mip-chain byte count produced by
/// `encode_still_billboard_surface_with_piggybacks` for `(source_width, source_height)`
/// when clamped to `cap` pixels on the long side.
fn encoded_surface_bytes_for_cap(
    source_width: u32,
    source_height: u32,
    cap: u32,
    format: BillboardTextureFormat,
) -> usize {
    let source_side = source_width.max(source_height);
    let target_side_limit = if cap == 0 { source_side } else { cap.max(1) };
    let unaligned_side = source_side.min(target_side_limit);
    let side = unaligned_side.div_ceil(4).saturating_mul(4).max(4);
    let scale = unaligned_side as f32 / source_side as f32;
    let target_width = ((source_width as f32 * scale).round() as u32).clamp(1, side);
    let target_height = ((source_height as f32 * scale).round() as u32).clamp(1, side);
    let offset_x = ((side - target_width) / 2) & !3;
    let offset_y = ((side - target_height) / 2) & !3;
    let content_end_x = (offset_x + target_width)
        .div_ceil(4)
        .saturating_mul(4)
        .min(side);
    let content_end_y = (offset_y + target_height)
        .div_ceil(4)
        .saturating_mul(4)
        .min(side);
    let width = (content_end_x - offset_x).max(4);
    let height = (content_end_y - offset_y).max(4);
    format.surface_bytes(width, height)
}

/// Computes the largest aspect-preserving long-side cap `<= device_max` whose
/// actual padded mip-chain byte count fits within `remaining_bytes` (and within
/// `MAX_DECODED_RGBA_BYTES` on RGBA8). Returns `None` if even the thumbnail
/// floor (or the native size for small images) cannot fit in `remaining_bytes`.
fn fit_original_cap_to_budget(
    source_width: u32,
    source_height: u32,
    device_max: u32,
    remaining_bytes: usize,
    format: BillboardTextureFormat,
) -> Option<u32> {
    let cpu_cap = if format == BillboardTextureFormat::Rgba8 {
        MAX_DECODED_RGBA_BYTES as usize
    } else {
        usize::MAX
    };
    let byte_limit = remaining_bytes.min(cpu_cap);
    let source_side = source_width.max(source_height);
    let full_cap = source_side.min(device_max);
    if encoded_surface_bytes_for_cap(source_width, source_height, full_cap, format) <= byte_limit {
        return Some(full_cap);
    }
    let floor = source_side
        .min(spatial_api::MAX_THUMBNAIL_SIDE)
        .min(device_max);
    if encoded_surface_bytes_for_cap(source_width, source_height, floor, format) > byte_limit {
        return None;
    }
    let mut lo = floor;
    let mut hi = full_cap;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if encoded_surface_bytes_for_cap(source_width, source_height, mid, format) <= byte_limit {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(lo)
}

#[cfg(test)]
fn decode_original_guarded(
    bytes: &[u8],
    max_texture_dim: u32,
    format: BillboardTextureFormat,
) -> OriginalDecodeOutcome {
    decode_original_guarded_with_budget(bytes, max_texture_dim, MAX_CACHED_ORIGINAL_BYTES, format)
}

fn decode_original_guarded_with_budget(
    bytes: &[u8],
    device_max_texture_dim: u32,
    remaining_bytes: usize,
    format: BillboardTextureFormat,
) -> OriginalDecodeOutcome {
    match check_decode_budget_with_max_dim(bytes, device_max_texture_dim) {
        Err(OriginalReadError::TooLarge(msg)) => OriginalDecodeOutcome::TooLarge(msg),
        Err(OriginalReadError::Unavailable(msg)) => OriginalDecodeOutcome::Unavailable(msg),
        Err(OriginalReadError::Other(msg)) => OriginalDecodeOutcome::Error(msg),
        Ok((w, h)) => {
            let device_max = if device_max_texture_dim == 0 {
                DEFAULT_MAX_TEXTURE_DIMENSION
            } else {
                device_max_texture_dim
            };
            let Some(encode_cap) =
                fit_original_cap_to_budget(w, h, device_max, remaining_bytes, format)
            else {
                return OriginalDecodeOutcome::BudgetFull(
                    "Original texture budget is full; showing thumbnail instead.".to_owned(),
                );
            };
            match decode_billboard_preview(bytes, encode_cap, format) {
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
            }
        }
    }
}

fn decode_billboard_preview(
    bytes: &[u8],
    max_texture_dim: u32,
    format: BillboardTextureFormat,
) -> Result<DecodedBillboardPreview, String> {
    let dyn_img = image::load_from_memory(bytes).map_err(|e| e.to_string())?;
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
    let (encoded, _, _, _) =
        encode_still_billboard_surface_with_piggybacks(dyn_img, cap, format, None, false)
            .map_err(|e| e.to_string())?;
    let surface = encoded
        .surface
        .ok_or_else(|| "Decoded image produced empty surface".to_owned())?;
    Ok(DecodedBillboardPreview {
        source_width,
        source_height,
        surface,
    })
}

fn is_original_pinned(panel: Option<&Panel>, digest: &str) -> bool {
    panel.is_some_and(|p| {
        p.world_cards.contains(digest) || p.review.preview_digest.as_deref() == Some(digest)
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
        if let Some(bytes) = loader.thumb_bytes.remove(&evict) {
            loader.total_thumb_bytes = loader.total_thumb_bytes.saturating_sub(bytes);
        }
        if let Some(removed) = bank.thumbnails.remove(&evict) {
            bank.prune_unreferenced_size(removed.id());
        }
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
        if let Some(bytes) = loader.original_bytes.remove(&candidate) {
            loader.total_original_bytes = loader.total_original_bytes.saturating_sub(bytes);
        }
        if let Some(handle) = bank.originals.remove(&candidate) {
            bank.prune_unreferenced_size(handle.id());
        }
        if matches!(
            bank.original_status.get(&candidate),
            Some(OriginalLoadStatus::Ready)
        ) {
            bank.original_status.remove(&candidate);
        }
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
    if let Some(encoding) = texture_encoding.as_deref() {
        loader.texture_format = encoding.format;
        if matches!(
            loader.thumb_byte_budget,
            MAX_CACHED_THUMB_BYTES_BC7 | MAX_CACHED_THUMB_BYTES_RGBA8
        ) {
            loader.thumb_byte_budget = match encoding.format {
                BillboardTextureFormat::Bc7 => MAX_CACHED_THUMB_BYTES_BC7,
                BillboardTextureFormat::Rgba8 => MAX_CACHED_THUMB_BYTES_RGBA8,
            };
        }
    }

    let mut pumped_thumbs = false;
    let mut pumped_originals = false;

    if !loader.original_bytes.is_empty() {
        loader.pinned_original_bytes =
            recompute_pinned_original_bytes(&loader.original_bytes, panel.as_deref());
    }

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
                        let handle = images.add(billboard_surface_to_bevy_image(decoded.surface));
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
            } => {
                loader.active_original_workers = loader.active_original_workers.saturating_sub(1);
                pumped_originals = true;
                if session_gen != loader.session_gen
                    || loader.active_session.as_deref() != Some(session_id.as_str())
                {
                    continue;
                }
                loader.in_flight_originals.remove(&digest);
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
                            } else {
                                let handle =
                                    images.add(billboard_surface_to_bevy_image(decoded.surface));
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
                    OriginalDecodeOutcome::BudgetFull(msg) => {
                        bank.original_status
                            .insert(digest, OriginalLoadStatus::BudgetFull(msg));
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
    if !loader.original_bytes.is_empty() {
        loader.pinned_original_bytes =
            recompute_pinned_original_bytes(&loader.original_bytes, panel.as_deref());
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

        let png = encoded_png(320, 180);
        for format in [BillboardTextureFormat::Rgba8, BillboardTextureFormat::Bc7] {
            let decoded = decode_billboard_preview(&png, 4096, format).unwrap();
            assert_eq!((decoded.source_width, decoded.source_height), (320, 180));
            assert_eq!(decoded.surface.format, format);
            assert_eq!(
                decoded.surface.mip_level_count,
                crate::media_decode::hero_mip_level_count(
                    decoded.surface.width,
                    decoded.surface.height
                )
            );
            assert!(decoded.surface.mip_level_count > 1);
            let image = billboard_surface_to_bevy_image(decoded.surface);
            assert_eq!(
                image.texture_descriptor.mip_level_count,
                crate::media_decode::hero_mip_level_count(image.width(), image.height())
            );
            match image.sampler {
                ImageSampler::Descriptor(desc) => {
                    assert_eq!(desc.min_filter, ImageFilterMode::Linear);
                    assert_eq!(desc.mag_filter, ImageFilterMode::Linear);
                    assert_eq!(desc.mipmap_filter, ImageFilterMode::Linear);
                    assert!(desc.anisotropy_clamp >= 4);
                }
                other => panic!("expected explicit anisotropic sampler, got {other:?}"),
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
        let pano_cap =
            fit_original_cap_to_budget(6000, 1000, 8192, 32 << 20, BillboardTextureFormat::Rgba8)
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
                    decoded.surface.width >= spatial_api::MAX_THUMBNAIL_SIDE,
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
            OriginalDecodeOutcome::BudgetFull(_)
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
        // cannot overshoot max_staged_thumb_bytes (e.g. 8 x 1024² RGBA8 = 42.7 MiB).
        {
            let mut loader = app.world_mut().resource_mut::<DiscoveryPreviewLoader>();
            loader.texture_format = BillboardTextureFormat::Rgba8;
            loader.thumb_byte_budget = MAX_CACHED_THUMB_BYTES_RGBA8;
            loader.max_staged_thumb_bytes = MAX_STAGED_THUMB_BYTES;
            for i in 0..3 {
                loader.in_flight_thumbs.insert((format!("w-{i}"), 1024));
            }
            loader.active_thumb_workers = 3;
            assert!(
                !loader.can_admit_thumb_worker(1024),
                "4th concurrent 1024² RGBA8 worker would exceed 16 MiB staging cap"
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
}
