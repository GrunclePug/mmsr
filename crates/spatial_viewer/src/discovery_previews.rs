//! Discover thumbnail cache (bucketed 256/384/448 px, max 8 concurrent),
//! full-resolution E6 original preview loader (50 MP / 256 MiB decode cap
//! checked before pixel allocation), and private mode-0700 viewer temp-file
//! lifecycle for `Open in default app`.

use std::collections::{HashSet, VecDeque};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime};

use bevy::app::AppExit;
use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::render::renderer::RenderDevice;
use bevy::winit::{EventLoopProxy, EventLoopProxyWrapper, WinitUserEvent};
use crossbeam_channel::{unbounded, Receiver, Sender};
use spatial_api::{OriginalBytes, OriginalReadError, SpatialApiClient};
use spatial_viewer_ui::discovery_panel::{OriginalLoadStatus, PreviewTextureBank};

use crate::billboard_menu;

/// Maximum concurrent thumbnail fetches to the host (§8.9).
const MAX_CONCURRENT_THUMBS: usize = 8;
/// Bounded GPU thumbnail cache size (evicts LRU textures to free VRAM).
const MAX_CACHED_THUMBS: usize = 256;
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

pub struct DiscoveryPreviewsPlugin;

impl Plugin for DiscoveryPreviewsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<DiscoveryPreviewLoader>()
            .init_resource::<DiscoveryTempDir>()
            .add_systems(Startup, sweep_stale_temp_dirs_startup)
            .add_systems(Update, (poll_preview_loader, hourly_temp_sweep))
            .add_systems(Last, cleanup_on_exit);
    }
}

struct DecodedRgba {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

enum PreviewReply {
    Thumb {
        session_id: String,
        digest: String,
        bucket: u32,
        result: Result<DecodedRgba, String>,
    },
    Original {
        session_id: String,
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
    Ready(DecodedRgba),
    TooLarge(String),
    Unavailable(String),
    Error(String),
}

/// Asynchronous loader and LRU cache manager for Discover thumbnails and E6 originals.
#[derive(Resource)]
pub struct DiscoveryPreviewLoader {
    tx: Sender<PreviewReply>,
    rx: Receiver<PreviewReply>,
    active_session: Option<String>,
    in_flight_thumbs: HashSet<(String, u32)>,
    pending_thumbs: VecDeque<(String, u32)>,
    lru_order: VecDeque<(String, u32)>,
    /// Currently requested preview original digest (supersedes older replies).
    wanted_original: Option<String>,
    /// Last fetched original raw bytes (reused by `Open in default app` without re-fetching).
    cached_original_raw: Option<(String, OriginalBytes)>,
    /// Active preview original GPU handle (freed when preview changes).
    active_original_handle: Option<Handle<Image>>,
    /// Queried GPU `max_texture_dimension_2d` (or [`DEFAULT_MAX_TEXTURE_DIMENSION`]).
    pub max_texture_dim: u32,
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
            in_flight_thumbs: HashSet::new(),
            pending_thumbs: VecDeque::new(),
            lru_order: VecDeque::new(),
            wanted_original: None,
            cached_original_raw: None,
            active_original_handle: None,
            max_texture_dim: DEFAULT_MAX_TEXTURE_DIMENSION,
            pending_notices: Vec::new(),
        }
    }
}

impl DiscoveryPreviewLoader {
    /// Resets session-scoped caches when the session changes.
    pub fn sync_session(
        &mut self,
        session_id: Option<&str>,
        bank: &mut PreviewTextureBank,
        images: &mut Assets<Image>,
    ) {
        if self.active_session.as_deref() == session_id {
            return;
        }
        self.active_session = session_id.map(str::to_owned);
        self.in_flight_thumbs.clear();
        self.pending_thumbs.clear();
        self.lru_order.clear();
        self.wanted_original = None;
        self.cached_original_raw = None;
        for (_, h) in bank.thumbnails.drain() {
            images.remove(h.id());
        }
        bank.failed_thumbnails.clear();
        for (_, h) in bank.originals.drain() {
            images.remove(h.id());
        }
        bank.original_status.clear();
        if let Some(h) = self.active_original_handle.take() {
            images.remove(h.id());
        }
    }

    /// Queues bucketed thumbnail requests (`256`/`384`/`448`), respecting the
    /// 8-concurrent cap and deduplicating cached/in-flight entries.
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
            if bank.thumbnails.contains_key(&key)
                || bank.failed_thumbnails.contains(&key)
                || self.in_flight_thumbs.contains(&key)
                || self.pending_thumbs.contains(&key)
            {
                continue;
            }
            self.pending_thumbs.push_back(key);
        }
        self.pump_thumb_queue(client, session_id, wake);
    }

    fn pump_thumb_queue(
        &mut self,
        client: &SpatialApiClient,
        session_id: &str,
        wake: Option<EventLoopProxy<WinitUserEvent>>,
    ) {
        while self.in_flight_thumbs.len() < MAX_CONCURRENT_THUMBS {
            let Some((digest, bucket)) = self.pending_thumbs.pop_front() else {
                break;
            };
            self.in_flight_thumbs.insert((digest.clone(), bucket));
            let tx = self.tx.clone();
            let client = client.clone();
            let sid = session_id.to_owned();
            let wake_c = wake.clone();
            thread::spawn(move || {
                let result = client
                    .discovery_thumbnail_sized(&sid, &digest, Some(bucket))
                    .and_then(|bytes| decode_image_bytes(&bytes, false));
                let _ = tx.send(PreviewReply::Thumb {
                    session_id: sid,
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

    /// Fetches and decodes the E6 full-resolution original for the in-modal preview
    /// with the 50 MP / 256 MiB pre-decode header guard.
    pub fn request_original(
        &mut self,
        digest: String,
        client: &SpatialApiClient,
        session_id: &str,
        bank: &mut PreviewTextureBank,
        wake: Option<EventLoopProxy<WinitUserEvent>>,
    ) {
        if matches!(
            bank.original_status.get(&digest),
            Some(OriginalLoadStatus::Ready)
        ) && bank.originals.contains_key(&digest)
        {
            return;
        }
        self.wanted_original = Some(digest.clone());
        bank.original_status
            .insert(digest.clone(), OriginalLoadStatus::Loading);

        let tx = self.tx.clone();
        let client = client.clone();
        let sid = session_id.to_owned();
        let max_dim = self.max_texture_dim;
        thread::spawn(move || {
            let (raw, status) = match client.discovery_original(&sid, &digest) {
                Ok(orig) => {
                    let st = decode_original_guarded(&orig.bytes, max_dim);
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
                digest,
                raw,
                status,
            });
            if let Some(proxy) = wake {
                let _ = proxy.send_event(WinitUserEvent::WakeUp);
            }
        });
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

/// Checks image header dimensions against `MAX_PREVIEW_PIXELS` (50 MP),
/// `MAX_DECODED_RGBA_BYTES` (256 MiB), and GPU `max_texture_dimension_2d`
/// BEFORE allocating a pixel buffer (§8.7, H8).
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

fn decode_original_guarded(bytes: &[u8], max_texture_dim: u32) -> OriginalDecodeOutcome {
    match check_decode_budget_with_max_dim(bytes, max_texture_dim) {
        Err(OriginalReadError::TooLarge(msg)) => OriginalDecodeOutcome::TooLarge(msg),
        Err(OriginalReadError::Unavailable(msg)) => OriginalDecodeOutcome::Unavailable(msg),
        Err(OriginalReadError::Other(msg)) => OriginalDecodeOutcome::Error(msg),
        Ok(_) => match decode_image_bytes(bytes, false) {
            Ok(decoded) => {
                let max_dim = if max_texture_dim == 0 {
                    DEFAULT_MAX_TEXTURE_DIMENSION
                } else {
                    max_texture_dim
                };
                if decoded.width > max_dim || decoded.height > max_dim {
                    OriginalDecodeOutcome::TooLarge(
                        "Too large to preview here. Open it in the default app.".to_owned(),
                    )
                } else {
                    OriginalDecodeOutcome::Ready(decoded)
                }
            }
            Err(msg) => OriginalDecodeOutcome::Error(msg),
        },
    }
}

fn decode_image_bytes(bytes: &[u8], check_budget: bool) -> Result<DecodedRgba, String> {
    if check_budget {
        check_decode_budget(bytes).map_err(|e| e.to_string())?;
    }
    let dyn_img = image::load_from_memory(bytes).map_err(|e| e.to_string())?;
    let rgba = dyn_img.to_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(DecodedRgba {
        width,
        height,
        rgba: rgba.into_raw(),
    })
}

fn bevy_image_from_rgba(decoded: DecodedRgba) -> Image {
    Image::new(
        Extent3d {
            width: decoded.width.max(1),
            height: decoded.height.max(1),
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        decoded.rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

fn poll_preview_loader(
    mut loader: ResMut<DiscoveryPreviewLoader>,
    mut bank: ResMut<PreviewTextureBank>,
    mut images: ResMut<Assets<Image>>,
    render_device: Option<Res<RenderDevice>>,
    texture_encoding: Option<Res<crate::media_decode::BillboardTextureEncoding>>,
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

    let mut pumped = false;
    while let Ok(reply) = loader.rx.try_recv() {
        match reply {
            PreviewReply::Thumb {
                session_id,
                digest,
                bucket,
                result,
            } => {
                let key = (digest, bucket);
                loader.in_flight_thumbs.remove(&key);
                pumped = true;
                if loader.active_session.as_deref() != Some(session_id.as_str()) {
                    continue;
                }
                match result {
                    Ok(decoded)
                        if decoded.width <= loader.max_texture_dim
                            && decoded.height <= loader.max_texture_dim =>
                    {
                        let handle = images.add(bevy_image_from_rgba(decoded));
                        if let Some(prev) = bank.thumbnails.insert(key.clone(), handle) {
                            images.remove(prev.id());
                        }
                        loader.lru_order.push_back(key);
                        while loader.lru_order.len() > MAX_CACHED_THUMBS {
                            if let Some(evict) = loader.lru_order.pop_front() {
                                if let Some(h) = bank.thumbnails.remove(&evict) {
                                    images.remove(h.id());
                                }
                            }
                        }
                    }
                    Ok(_) | Err(_) => {
                        bank.failed_thumbnails.insert(key);
                    }
                }
            }
            PreviewReply::Original {
                session_id,
                digest,
                raw,
                status,
            } => {
                if loader.active_session.as_deref() != Some(session_id.as_str()) {
                    continue;
                }
                if let Some(bytes) = raw {
                    loader.cached_original_raw = Some((digest.clone(), bytes));
                }
                if loader.wanted_original.as_deref() != Some(digest.as_str()) {
                    continue;
                }
                let ui_status = match status {
                    OriginalDecodeOutcome::Ready(decoded) => {
                        if decoded.width > loader.max_texture_dim
                            || decoded.height > loader.max_texture_dim
                        {
                            OriginalLoadStatus::TooLarge(
                                "Too large to preview here. Open it in the default app.".to_owned(),
                            )
                        } else {
                            for (_, old) in bank.originals.drain() {
                                images.remove(old.id());
                            }
                            if let Some(old) = loader.active_original_handle.take() {
                                images.remove(old.id());
                            }
                            let handle = images.add(bevy_image_from_rgba(decoded));
                            loader.active_original_handle = Some(handle.clone());
                            bank.originals.insert(digest.clone(), handle);
                            OriginalLoadStatus::Ready
                        }
                    }
                    OriginalDecodeOutcome::TooLarge(msg) => OriginalLoadStatus::TooLarge(msg),
                    OriginalDecodeOutcome::Unavailable(msg) => OriginalLoadStatus::Unavailable(msg),
                    OriginalDecodeOutcome::Error(msg) => OriginalLoadStatus::Failed(msg),
                };
                bank.original_status.insert(digest, ui_status);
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

    if pumped && !loader.pending_thumbs.is_empty() {
        if let (Some(scene), Some(sid)) = (scene.as_deref(), loader.active_session.clone()) {
            let wake = proxy.as_deref().map(|p| (**p).clone());
            loader.pump_thumb_queue(&scene.client, &sid, wake);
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
}
