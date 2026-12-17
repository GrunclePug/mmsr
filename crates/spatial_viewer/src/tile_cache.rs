//! Single-file, user-bounded BC1+zstd disk cache for Tier-0 base billboard tiles.
//!
//! Stores all cached 128x128 BC1+6-mip tiles inside one flat binary pack file
//! (`base_tiles_v1.pack`) under the viewer's cache directory — never creating
//! loose thumbnail files or touching user media folders.
//!
//! Two user-selectable modes:
//! - **Disk-backed mode (default)**: enabled with a user-bounded disk cap
//!   (default 128 MiB, sized for ~12–13k real images at ~9–10 KiB per BC1+zstd
//!   tile).
//!   Old-session entries are evicted LRU; if the current session's active
//!   working set fills the cap, new writes gracefully demote to RAM-only mode
//!   without thrashing the disk.
//! - **RAM-only mode**: disk cache disabled; zero disk reads or writes, relying
//!   solely on in-memory Hero demotion and on-demand decoding.

use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant, UNIX_EPOCH},
};

use anyhow::{bail, Context, Result};
use bevy::prelude::UVec2;

use crate::media_decode::{EncodedBaseTile, BASE_TILE_BC1_BYTES};

const PACK_MAGIC: [u8; 8] = *b"SPATIL01";
/// Pack format version: v2 stores linear-light downsampled BC1+6-mip tiles.
const PACK_VERSION: u32 = 2;
const PACK_HEADER_BYTES: usize = 32;
const PACK_ENTRY_BYTES: usize = 64;
const PACK_FOOTER_BYTES: usize = 16;
const PACK_FILE_NAME: &str = "base_tiles_v1.pack";
/// Zstd compression level: fast encode (~200+ MB/s) and ~1.2 GB/s decode on
/// BC1 blocks, cutting 10,920 B tiles to ~5–6 KiB.
const ZSTD_LEVEL: i32 = 3;
/// Compact the pack file when dead bytes exceed 25% of the active ceiling or
/// total file size overshoots the ceiling.
const COMPACT_DEAD_NUMERATOR: u64 = 1;
const COMPACT_DEAD_DENOMINATOR: u64 = 4;

const TILE_FLAG_ALPHA: u8 = 1 << 0;
const TILE_FLAG_BC1: u8 = 1 << 1;

/// User configuration for the Tier-0 tile disk cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCacheConfig {
    /// Disk-backed cache (`true`, default) vs RAM-only (`false`).
    pub enabled: bool,
    /// Maximum pack file size on disk, in bytes.
    pub max_bytes: u64,
}

impl TileCacheConfig {
    pub fn new(enabled: bool, max_mib: u32) -> Self {
        Self {
            enabled,
            max_bytes: u64::from(max_mib) * 1024 * 1024,
        }
    }

    pub fn disk_active(self) -> bool {
        self.enabled && self.max_bytes >= (PACK_HEADER_BYTES + PACK_FOOTER_BYTES + 4096) as u64
    }
}

/// Live telemetry for HUD readouts and benchmarks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TileCacheStats {
    pub enabled: bool,
    pub demoted_to_memory_only: bool,
    pub entry_count: usize,
    pub used_bytes: u64,
    pub max_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub evictions: u64,
}

/// Content-identity stamp for a local or revisioned media item.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TileStamp {
    pub file_size: u64,
    pub mtime_ns: i64,
    pub media_rev: u64,
}

impl TileStamp {
    /// Reads `(size, mtime_ns)` from `path`'s filesystem metadata without
    /// opening the file. Returns zeroed file fields if metadata is unavailable
    /// (e.g. non-file/synthetic sources).
    pub fn from_path(path: &Path, media_rev: u64) -> Self {
        let Ok(meta) = fs::metadata(path) else {
            return Self {
                file_size: 0,
                mtime_ns: 0,
                media_rev,
            };
        };
        let mtime_ns = meta
            .modified()
            .ok()
            .map(|time| match time.duration_since(UNIX_EPOCH) {
                Ok(d) => d.as_nanos().min(i64::MAX as u128) as i64,
                Err(e) => -(e.duration().as_nanos().min(i64::MAX as u128) as i64),
            })
            .unwrap_or(0);
        Self {
            file_size: meta.len(),
            mtime_ns,
            media_rev,
        }
    }
}

/// Default cache directory for the single-file pack (`$XDG_CACHE_HOME/spatial_viewer`
/// on Linux, `%LOCALAPPDATA%\spatial_viewer` on Windows), falling back to the
/// viewer's user state directory.
pub fn default_tile_cache_path() -> Option<PathBuf> {
    let base = dirs::cache_dir()
        .map(|dir| dir.join("spatial_viewer"))
        .or_else(crate::catalog_session::user_state_directory)?;
    Some(base.join(PACK_FILE_NAME))
}

/// Computes the 128-bit cache key for a display face, media revision, and
/// optional video still timestamp.
pub fn tile_cache_key_with_rev(
    face_path: &str,
    media_rev: u64,
    video_still_seconds: Option<f32>,
) -> u128 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"spatial-base-tile-v1:");
    hasher.update(face_path.as_bytes());
    hasher.update(&media_rev.to_le_bytes());
    if let Some(seconds) = video_still_seconds {
        let millis = (seconds.max(0.0) * 1000.0).round() as u64;
        // Versioned video-poster key (`:vid3:`) invalidates legacy video tiles
        // whose pack index stored unrotated coded dimensions while preserving
        // all still tiles.
        hasher.update(b":vid3:");
        hasher.update(&millis.to_le_bytes());
    }
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    let lo = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    u128::from(lo) | (u128::from(hi) << 64)
}

/// Fixed 64-byte on-disk index record:
/// `0..16 key | 16..24 file_size | 24..32 mtime_ns | 32..40 payload_offset |`
/// `40..48 last_access_epoch | 48..52 payload_len | 52..56 payload_crc32 |`
/// `56..58 source_width | 58..60 source_height | 60..63 avg_rgb | 63 tile_flags`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PackEntry {
    key: u128,
    file_size: u64,
    mtime_ns: i64,
    payload_offset: u64,
    last_access_epoch: u64,
    payload_len: u32,
    payload_crc32: u32,
    source_width: u16,
    source_height: u16,
    avg_rgb: [u8; 3],
    tile_flags: u8,
}

impl PackEntry {
    fn encode(&self, out: &mut [u8; PACK_ENTRY_BYTES]) {
        let key_lo = self.key as u64;
        let key_hi = (self.key >> 64) as u64;
        out[0..8].copy_from_slice(&key_lo.to_le_bytes());
        out[8..16].copy_from_slice(&key_hi.to_le_bytes());
        out[16..24].copy_from_slice(&self.file_size.to_le_bytes());
        out[24..32].copy_from_slice(&self.mtime_ns.to_le_bytes());
        out[32..40].copy_from_slice(&self.payload_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.last_access_epoch.to_le_bytes());
        out[48..52].copy_from_slice(&self.payload_len.to_le_bytes());
        out[52..56].copy_from_slice(&self.payload_crc32.to_le_bytes());
        out[56..58].copy_from_slice(&self.source_width.to_le_bytes());
        out[58..60].copy_from_slice(&self.source_height.to_le_bytes());
        out[60..63].copy_from_slice(&self.avg_rgb);
        out[63] = self.tile_flags;
    }

    fn decode(bytes: &[u8; PACK_ENTRY_BYTES]) -> Self {
        let key_lo = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let key_hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        Self {
            key: u128::from(key_lo) | (u128::from(key_hi) << 64),
            file_size: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            mtime_ns: i64::from_le_bytes(bytes[24..32].try_into().unwrap()),
            payload_offset: u64::from_le_bytes(bytes[32..40].try_into().unwrap()),
            last_access_epoch: u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
            payload_len: u32::from_le_bytes(bytes[48..52].try_into().unwrap()),
            payload_crc32: u32::from_le_bytes(bytes[52..56].try_into().unwrap()),
            source_width: u16::from_le_bytes(bytes[56..58].try_into().unwrap()),
            source_height: u16::from_le_bytes(bytes[58..60].try_into().unwrap()),
            avg_rgb: [bytes[60], bytes[61], bytes[62]],
            tile_flags: bytes[63],
        }
    }

    fn matches_stamp(&self, stamp: TileStamp) -> bool {
        self.file_size == stamp.file_size && self.mtime_ns == stamp.mtime_ns
    }

    fn has_alpha(&self) -> bool {
        (self.tile_flags & TILE_FLAG_ALPHA) != 0
    }

    fn is_bc1(&self) -> bool {
        (self.tile_flags & TILE_FLAG_BC1) != 0
    }
}

fn pack_aspect_u16(size: UVec2) -> (u16, u16) {
    let w = size.x.max(1);
    let h = size.y.max(1);
    if w <= u32::from(u16::MAX) && h <= u32::from(u16::MAX) {
        return (w as u16, h as u16);
    }
    let scale = f32::from(u16::MAX) / w.max(h) as f32;
    (
        ((w as f32 * scale).round() as u32).clamp(1, u32::from(u16::MAX)) as u16,
        ((h as f32 * scale).round() as u32).clamp(1, u32::from(u16::MAX)) as u16,
    )
}

/// Request for one tile during batch warm hydration.
#[derive(Debug, Clone)]
pub struct CacheLookupItem {
    pub image_id: usize,
    pub key: u128,
    pub path: Arc<str>,
    pub media_rev: u64,
    pub visual_hash: u64,
}

/// Hydrated tile read back from the single-file pack cache.
#[derive(Debug, Clone)]
pub struct CachedTileHit {
    pub image_id: usize,
    pub visual_hash: u64,
    pub tile: EncodedBaseTile,
}

struct PendingWrite {
    entry: PackEntry,
    compressed: Arc<[u8]>,
}

/// Advisory lock guard held for the lifetime of a writable [`TilePackState`]
/// so a second viewer instance opens the pack read-only instead of clobbering
/// concurrent appends/compactions.
struct PackWriteLock {
    _file: File,
}

impl PackWriteLock {
    fn try_acquire(pack_path: &Path) -> Option<Self> {
        if let Some(parent) = pack_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let lock_path = pack_path.with_extension("pack.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)
            .ok()?;
        match file.try_lock() {
            Ok(()) => {
                sweep_orphan_temp_files(pack_path);
                Some(Self { _file: file })
            }
            Err(_) => None,
        }
    }
}

/// Deletes any crash-orphaned `*.pack.tmp` files belonging to `pack_path`.
/// Only called once the exclusive [`PackWriteLock`] is held so a read-only
/// second instance can never unlink another writer's live compaction file.
fn sweep_orphan_temp_files(pack_path: &Path) {
    let Some(parent) = pack_path.parent() else {
        return;
    };
    let Some(stem) = pack_path.file_stem().and_then(|s| s.to_str()) else {
        return;
    };
    let prefix = format!("{stem}.");
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.starts_with(&prefix) && name.ends_with(".pack.tmp") {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Removes an uncommitted compaction temp file on any error or panic unless
/// explicitly disarmed after atomic rename succeeds.
struct TempFileCleanup(Option<PathBuf>);

impl TempFileCleanup {
    fn new(path: PathBuf) -> Self {
        Self(Some(path))
    }

    fn path(&self) -> &Path {
        self.0
            .as_deref()
            .expect("temp file cleanup accessed after disarm")
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

struct FlushFlagGuard(Arc<AtomicBool>);

impl Drop for FlushFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Debounce before running cap enforcement / compaction after the user drags
/// the disk cache cap slider.
const CONFIG_SHRINK_DEBOUNCE: Duration = Duration::from_millis(500);
/// Maximum time `flush_sync` waits for an in-flight background flush on exit.
const FLUSH_SYNC_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Data-oriented in-memory index and write buffer for the single-file BC1+zstd
/// tile pack.
struct TilePackState {
    path: Option<PathBuf>,
    config: TileCacheConfig,
    /// Advisory lock; `None` when no disk path or another instance holds write
    /// ownership (in which case this instance serves warm reads read-only).
    write_lock: Option<PackWriteLock>,
    read_only: bool,
    /// Shared read-only handle to the live pack file on Unix so concurrent
    /// worker `get()` calls use positional `pread` without opening/closing a
    /// file descriptor under the mutex. Replaced atomically on compaction.
    #[cfg(unix)]
    read_file: Option<Arc<File>>,
    /// Flat SoA tables indexed by `0..entries.len()`.
    entries: Vec<PackEntry>,
    /// Session epoch in which each entry was last hit or inserted. Entries
    /// from earlier sessions (`< session_epoch`) are evicted LRU before new
    /// inserts demote to in-memory-only mode.
    session_touched: Vec<u64>,
    key_to_slot: HashMap<u128, usize>,
    /// Newly compressed payloads not yet flushed to disk, keyed by `key`.
    pending_writes: HashMap<u128, PendingWrite>,
    /// Byte offset where the next crash-safe append starts (past the current
    /// index + footer so an interrupted append never clobbers the live index).
    file_end: u64,
    /// Live compressed payload bytes + index entry bytes across all entries.
    active_bytes: u64,
    /// Dead bytes left in the on-disk file from evicted/superseded entries and
    /// superseded trailing indexes from crash-safe appends.
    dead_bytes: u64,
    /// Current session epoch (strictly greater than every epoch loaded from disk).
    session_epoch: u64,
    /// Monotonic access tick for fine-grained LRU ordering.
    access_clock: u64,
    /// True once the current session's working set fills `config.max_bytes`
    /// and no old-session entries remain to evict (graceful RAM-only fallback).
    demoted_to_memory_only: bool,
    /// Index or arena modified since the last flush to disk.
    dirty: bool,
    /// True when an existing on-disk pack file was rejected on open (e.g. an
    /// incompatible older `PACK_VERSION` or corrupted header/footer) and must
    /// be atomically replaced via compaction rather than overwritten in-place,
    /// so stale trailing bytes never survive on disk.
    force_rewrite: bool,
    /// True when the user changed `config.max_bytes` and bulk cap enforcement
    /// should run off the main thread after debounce.
    config_needs_enforce: bool,
    config_changed_at: Instant,
    last_flush: Instant,
    consecutive_flush_failures: u32,
    flush_backoff_until: Option<Instant>,
    hits: u64,
    misses: u64,
    writes: u64,
    evictions: u64,
}

impl TilePackState {
    fn new(path: Option<PathBuf>, config: TileCacheConfig) -> Self {
        let (write_lock, read_only) = match path.as_deref() {
            Some(pack_path) if config.disk_active() => {
                match PackWriteLock::try_acquire(pack_path) {
                    Some(lock) => (Some(lock), false),
                    None => (None, true),
                }
            }
            _ => (None, false),
        };
        let now = Instant::now();
        let mut state = Self {
            path,
            config,
            write_lock,
            read_only,
            #[cfg(unix)]
            read_file: None,
            entries: Vec::new(),
            session_touched: Vec::new(),
            key_to_slot: HashMap::new(),
            pending_writes: HashMap::new(),
            file_end: PACK_HEADER_BYTES as u64,
            active_bytes: (PACK_HEADER_BYTES + PACK_FOOTER_BYTES) as u64,
            dead_bytes: 0,
            session_epoch: 1,
            access_clock: 1,
            demoted_to_memory_only: false,
            dirty: false,
            force_rewrite: false,
            config_needs_enforce: false,
            config_changed_at: now,
            last_flush: now,
            consecutive_flush_failures: 0,
            flush_backoff_until: None,
            hits: 0,
            misses: 0,
            writes: 0,
            evictions: 0,
        };
        if config.disk_active() {
            state.load_index_from_disk();
        }
        state
    }

    fn ensure_write_lock(&mut self) {
        if self.write_lock.is_some() || self.read_only {
            return;
        }
        if let Some(pack_path) = self.path.as_deref() {
            match PackWriteLock::try_acquire(pack_path) {
                Some(lock) => self.write_lock = Some(lock),
                None => self.read_only = true,
            }
        }
    }

    fn entry_accounting_bytes(payload_len: u32) -> u64 {
        u64::from(payload_len) + PACK_ENTRY_BYTES as u64
    }

    fn load_index_from_disk(&mut self) {
        let Some(path) = self.path.as_deref() else {
            return;
        };
        let Ok(mut file) = File::open(path) else {
            return;
        };
        // Any early return below means an incompatible or corrupt file already
        // exists on disk; force an atomic rewrite on the next flush so a small
        // new pack never leaves a large stale tail behind.
        self.force_rewrite = true;
        let Ok(meta) = file.metadata() else {
            return;
        };
        let file_len = meta.len();
        if file_len < (PACK_HEADER_BYTES + PACK_FOOTER_BYTES) as u64 {
            return;
        }
        let mut header = [0u8; PACK_HEADER_BYTES];
        if file.read_exact(&mut header).is_err() {
            return;
        }
        if header[0..8] != PACK_MAGIC {
            return;
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        if version != PACK_VERSION {
            return;
        }
        let expected_header_crc = u32::from_le_bytes(header[28..32].try_into().unwrap());
        if crc32fast::hash(&header[0..28]) != expected_header_crc {
            return;
        }
        let index_offset = u64::from_le_bytes(header[16..24].try_into().unwrap());
        let entry_count = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
        let index_bytes = match entry_count.checked_mul(PACK_ENTRY_BYTES) {
            Some(bytes) => bytes as u64,
            None => return,
        };
        // Allow trailing unreferenced bytes past the valid index+footer so an
        // interrupted crash-safe append never discards the last committed index.
        let Some(index_end) = index_offset
            .checked_add(index_bytes)
            .and_then(|v| v.checked_add(PACK_FOOTER_BYTES as u64))
        else {
            return;
        };
        if index_offset < PACK_HEADER_BYTES as u64 || index_end > file_len {
            return;
        }
        if file.seek(SeekFrom::Start(index_offset)).is_err() {
            return;
        }
        let mut table_buf = vec![0u8; index_bytes as usize + PACK_FOOTER_BYTES];
        if file.read_exact(&mut table_buf).is_err() {
            return;
        }
        let footer = &table_buf[index_bytes as usize..];
        if footer[8..16] != PACK_MAGIC {
            return;
        }
        let footer_count = u32::from_le_bytes(footer[4..8].try_into().unwrap()) as usize;
        let footer_crc = u32::from_le_bytes(footer[0..4].try_into().unwrap());
        if footer_count != entry_count
            || crc32fast::hash(&table_buf[..index_bytes as usize]) != footer_crc
        {
            return;
        }

        self.entries.clear();
        self.session_touched.clear();
        self.key_to_slot.clear();
        self.entries.reserve(entry_count);
        self.session_touched.reserve(entry_count);
        self.key_to_slot.reserve(entry_count);

        let mut max_epoch = 0u64;
        let mut live_payload_bytes = 0u64;
        for chunk in table_buf[..index_bytes as usize]
            .as_chunks::<PACK_ENTRY_BYTES>()
            .0
        {
            let entry = PackEntry::decode(chunk);
            let end = entry
                .payload_offset
                .saturating_add(u64::from(entry.payload_len));
            if entry.payload_offset < PACK_HEADER_BYTES as u64 || end > index_offset {
                continue;
            }
            if !entry.is_bc1() || entry.payload_len == 0 {
                continue;
            }
            max_epoch = max_epoch.max(entry.last_access_epoch);
            live_payload_bytes = live_payload_bytes.saturating_add(u64::from(entry.payload_len));
            let slot = self.entries.len();
            self.key_to_slot.insert(entry.key, slot);
            self.entries.push(entry);
            self.session_touched.push(0);
        }

        self.file_end = file_len;
        self.active_bytes = (PACK_HEADER_BYTES + PACK_FOOTER_BYTES) as u64
            + live_payload_bytes
            + (self.entries.len() as u64) * PACK_ENTRY_BYTES as u64;
        let non_live_bytes = file_len.saturating_sub(self.active_bytes);
        self.dead_bytes = non_live_bytes;
        self.session_epoch = 1;
        self.access_clock = max_epoch.saturating_add(1);
        self.force_rewrite = false;

        // Enforce user cap immediately using bulk O(N log N) eviction if the
        // saved cap is below what is currently on disk.
        self.enforce_cap_on_existing();
    }

    #[cfg(unix)]
    fn shared_read_file(&mut self) -> Option<Arc<File>> {
        if let Some(file) = &self.read_file {
            return Some(Arc::clone(file));
        }
        let path = self.path.as_deref()?;
        let file = Arc::new(File::open(path).ok()?);
        self.read_file = Some(Arc::clone(&file));
        Some(file)
    }

    fn remove_slot(&mut self, slot: usize) -> PackEntry {
        let removed = self.entries.swap_remove(slot);
        self.session_touched.swap_remove(slot);
        self.key_to_slot.remove(&removed.key);
        if let Some(moved) = self.entries.get(slot) {
            self.key_to_slot.insert(moved.key, slot);
        }
        self.active_bytes = self
            .active_bytes
            .saturating_sub(Self::entry_accounting_bytes(removed.payload_len));
        if self.pending_writes.remove(&removed.key).is_none()
            && removed.payload_offset >= PACK_HEADER_BYTES as u64
        {
            self.dead_bytes = self
                .dead_bytes
                .saturating_add(u64::from(removed.payload_len));
        }
        self.dirty = true;
        removed
    }

    /// Removes any in-memory entries that have no flushed payload on disk
    /// (`payload_offset < PACK_HEADER_BYTES`), keeping `entries` and
    /// `pending_writes` coherent when disk caching is toggled off.
    fn purge_unbacked_entries(&mut self) {
        self.pending_writes.clear();
        let unbacked: Vec<u128> = self
            .entries
            .iter()
            .filter(|e| e.payload_offset < PACK_HEADER_BYTES as u64)
            .map(|e| e.key)
            .collect();
        for key in unbacked {
            if let Some(&slot) = self.key_to_slot.get(&key) {
                self.remove_slot(slot);
            }
        }
    }

    /// Bulk O(N log N) LRU eviction down to `target_bytes`, avoiding O(N^2)
    /// per-entry scans when shrinking large caches or hitting cap at steady state.
    fn evict_down_to(&mut self, target_bytes: u64, only_previous_sessions: bool) -> bool {
        if self.active_bytes <= target_bytes {
            return true;
        }
        let current = self.session_epoch;
        let mut candidates: Vec<(u64, u64, u128)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|&(slot, _)| !only_previous_sessions || self.session_touched[slot] < current)
            .map(|(slot, entry)| {
                (
                    self.session_touched[slot],
                    entry.last_access_epoch,
                    entry.key,
                )
            })
            .collect();
        if candidates.is_empty() {
            return false;
        }
        candidates.sort_unstable_by_key(|&(touched, access, _)| (touched, access));
        for (_, _, key) in candidates {
            if self.active_bytes <= target_bytes {
                break;
            }
            if let Some(&slot) = self.key_to_slot.get(&key) {
                self.remove_slot(slot);
                self.evictions += 1;
            }
        }
        self.active_bytes <= target_bytes
    }

    /// Low-water mark (90% of cap) so eviction leaves headroom for fast
    /// crash-safe appends instead of triggering full compaction on every flush.
    fn low_water_bytes(&self) -> u64 {
        let min_overhead = (PACK_HEADER_BYTES + PACK_FOOTER_BYTES) as u64;
        ((self.config.max_bytes * 9) / 10).max(min_overhead)
    }

    fn enforce_cap_on_existing(&mut self) {
        self.config_needs_enforce = false;
        if !self.config.disk_active() {
            self.demoted_to_memory_only = false;
            return;
        }
        if self.active_bytes > self.config.max_bytes {
            let target = self.low_water_bytes().min(self.config.max_bytes);
            if !self.evict_down_to(target, true) {
                self.evict_down_to(target, false);
            }
        }
        if self.active_bytes < self.config.max_bytes {
            self.demoted_to_memory_only = false;
        }
    }

    fn stats(&self) -> TileCacheStats {
        TileCacheStats {
            enabled: self.config.enabled,
            demoted_to_memory_only: self.demoted_to_memory_only,
            entry_count: self.entries.len(),
            used_bytes: if self.config.disk_active() {
                self.active_bytes
                    .saturating_sub((PACK_HEADER_BYTES + PACK_FOOTER_BYTES) as u64)
            } else {
                0
            },
            max_bytes: if self.config.enabled {
                self.config.max_bytes
            } else {
                0
            },
            hits: self.hits,
            misses: self.misses,
            writes: self.writes,
            evictions: self.evictions,
        }
    }
}

/// Lock-free telemetry and flush-readiness snapshot mirrored from
/// [`TilePackState`] so the main render thread never contends on the cache
/// mutex while background workers decode or flush.
struct CacheAtomics {
    origin: Instant,
    has_path: AtomicBool,
    enabled: AtomicBool,
    disk_active: AtomicBool,
    read_only: AtomicBool,
    demoted_to_memory_only: AtomicBool,
    dirty: AtomicBool,
    config_needs_enforce: AtomicBool,
    entry_count: AtomicUsize,
    pending_writes_len: AtomicUsize,
    used_bytes: AtomicU64,
    max_bytes: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    writes: AtomicU64,
    evictions: AtomicU64,
    last_flush_ms: AtomicU64,
    config_changed_ms: AtomicU64,
    backoff_until_ms: AtomicU64,
}

impl CacheAtomics {
    fn new(state: &TilePackState) -> Self {
        let origin = Instant::now();
        let atomics = Self {
            origin,
            has_path: AtomicBool::new(state.path.is_some()),
            enabled: AtomicBool::new(false),
            disk_active: AtomicBool::new(false),
            read_only: AtomicBool::new(false),
            demoted_to_memory_only: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
            config_needs_enforce: AtomicBool::new(false),
            entry_count: AtomicUsize::new(0),
            pending_writes_len: AtomicUsize::new(0),
            used_bytes: AtomicU64::new(0),
            max_bytes: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            last_flush_ms: AtomicU64::new(0),
            config_changed_ms: AtomicU64::new(0),
            backoff_until_ms: AtomicU64::new(0),
        };
        atomics.publish(state);
        atomics
    }

    fn elapsed_ms(&self, instant: Instant) -> u64 {
        instant
            .saturating_duration_since(self.origin)
            .as_millis()
            .min(u64::MAX as u128) as u64
    }

    fn now_ms(&self) -> u64 {
        self.elapsed_ms(Instant::now())
    }

    fn publish(&self, state: &TilePackState) {
        let stats = state.stats();
        self.has_path.store(state.path.is_some(), Ordering::Relaxed);
        self.enabled.store(stats.enabled, Ordering::Relaxed);
        self.disk_active
            .store(state.config.disk_active(), Ordering::Release);
        self.read_only.store(state.read_only, Ordering::Relaxed);
        self.demoted_to_memory_only
            .store(stats.demoted_to_memory_only, Ordering::Relaxed);
        self.entry_count.store(stats.entry_count, Ordering::Relaxed);
        self.pending_writes_len
            .store(state.pending_writes.len(), Ordering::Relaxed);
        self.used_bytes.store(stats.used_bytes, Ordering::Relaxed);
        self.max_bytes.store(stats.max_bytes, Ordering::Relaxed);
        self.hits.store(stats.hits, Ordering::Relaxed);
        self.misses.store(stats.misses, Ordering::Relaxed);
        self.writes.store(stats.writes, Ordering::Relaxed);
        self.evictions.store(stats.evictions, Ordering::Relaxed);
        self.last_flush_ms
            .store(self.elapsed_ms(state.last_flush), Ordering::Relaxed);
        self.config_changed_ms
            .store(self.elapsed_ms(state.config_changed_at), Ordering::Relaxed);
        let backoff_ms = state
            .flush_backoff_until
            .map_or(0, |until| self.elapsed_ms(until).max(1));
        self.backoff_until_ms.store(backoff_ms, Ordering::Relaxed);
        self.config_needs_enforce
            .store(state.config_needs_enforce, Ordering::Relaxed);
        self.dirty.store(state.dirty, Ordering::Release);
    }

    fn stats(&self) -> TileCacheStats {
        TileCacheStats {
            enabled: self.enabled.load(Ordering::Relaxed),
            demoted_to_memory_only: self.demoted_to_memory_only.load(Ordering::Relaxed),
            entry_count: self.entry_count.load(Ordering::Relaxed),
            used_bytes: self.used_bytes.load(Ordering::Relaxed),
            max_bytes: self.max_bytes.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            writes: self.writes.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

/// Thread-safe handle to the bounded single-file BC1+zstd tile cache.
#[derive(Clone)]
pub struct TileDiskCache {
    state: Arc<Mutex<TilePackState>>,
    atomics: Arc<CacheAtomics>,
    flush_in_flight: Arc<AtomicBool>,
}

impl TileDiskCache {
    pub fn open(path: Option<PathBuf>, config: TileCacheConfig) -> Self {
        let state = TilePackState::new(path, config);
        let atomics = Arc::new(CacheAtomics::new(&state));
        Self {
            state: Arc::new(Mutex::new(state)),
            atomics,
            flush_in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn in_memory_disabled() -> Self {
        Self::open(None, TileCacheConfig::new(false, 0))
    }

    /// Updates user configuration (disk cache toggle or size cap slider).
    /// Defers bulk eviction/compaction off the main thread so slider drags stay
    /// O(1) per frame.
    pub fn set_config(&self, config: TileCacheConfig) -> bool {
        let mut guard = self.state.lock().unwrap();
        if guard.config == config {
            return false;
        }
        let was_active = guard.config.disk_active();
        let now_active = config.disk_active();
        let grew = config.max_bytes > guard.config.max_bytes;
        let shrunk = config.max_bytes < guard.config.max_bytes;
        guard.config = config;
        if !now_active {
            guard.demoted_to_memory_only = false;
            guard.config_needs_enforce = false;
            #[cfg(unix)]
            {
                guard.read_file = None;
            }
            guard.purge_unbacked_entries();
            self.atomics.publish(&guard);
            return false;
        }
        guard.ensure_write_lock();
        if !was_active && guard.entries.is_empty() {
            guard.load_index_from_disk();
        }
        if grew {
            guard.demoted_to_memory_only = false;
        }
        if shrunk || guard.active_bytes > config.max_bytes {
            guard.config_needs_enforce = true;
            guard.config_changed_at = Instant::now();
            guard.dirty = true;
        }
        self.atomics.publish(&guard);
        false
    }

    /// Starts a new catalog session epoch so entries from previous catalogs can
    /// be evicted LRU while current-session entries stay protected against disk
    /// thrashing.
    pub fn begin_session(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.session_epoch = guard.session_epoch.saturating_add(1);
        guard.demoted_to_memory_only = false;
        self.atomics.publish(&guard);
    }

    /// Lock-free telemetry snapshot safe to call every frame from the main thread.
    pub fn stats(&self) -> TileCacheStats {
        self.atomics.stats()
    }

    /// Lock-free check for whether disk caching is active.
    pub fn is_disk_active(&self) -> bool {
        self.atomics.disk_active.load(Ordering::Acquire)
    }

    /// Looks up a single tile (validating `(file_size, mtime_ns)`). Returns
    /// `None` immediately when RAM-only mode is active or on cache miss.
    pub fn get(&self, key: u128, stamp: TileStamp) -> Option<EncodedBaseTile> {
        if !self.is_disk_active() {
            return None;
        }
        let (disk_file, entry, pending_blob) = {
            let mut guard = self.state.lock().unwrap();
            if !guard.config.disk_active() {
                return None;
            }
            let Some(&slot) = guard.key_to_slot.get(&key) else {
                guard.misses += 1;
                self.atomics.misses.store(guard.misses, Ordering::Relaxed);
                return None;
            };
            let entry = guard.entries[slot];
            if !entry.matches_stamp(stamp) {
                guard.remove_slot(slot);
                guard.misses += 1;
                self.atomics.publish(&guard);
                return None;
            }
            let pending = guard.pending_writes.get(&key).map(|w| w.compressed.clone());
            // Acquire the live file handle under the lock so a concurrent
            // atomic rename from compaction cannot mismatch our snapshotted
            // payload_offset.
            let disk_file = if pending.is_none() {
                if entry.payload_offset < PACK_HEADER_BYTES as u64 {
                    guard.remove_slot(slot);
                    guard.misses += 1;
                    self.atomics.publish(&guard);
                    return None;
                }
                #[cfg(unix)]
                let opened = guard.shared_read_file();
                #[cfg(not(unix))]
                let opened = guard.path.as_deref().and_then(|p| File::open(p).ok());
                opened
            } else {
                None
            };
            guard.access_clock = guard.access_clock.saturating_add(1);
            let tick = guard.access_clock;
            guard.entries[slot].last_access_epoch = tick;
            guard.session_touched[slot] = guard.session_epoch;
            guard.dirty = true;
            guard.hits += 1;
            self.atomics.publish(&guard);
            (disk_file, entry, pending)
        };

        let compressed = match pending_blob {
            Some(bytes) => bytes,
            None => {
                #[cfg(unix)]
                let read = disk_file
                    .as_deref()
                    .and_then(|file| read_payload_at(file, entry).ok());
                #[cfg(not(unix))]
                let read = disk_file
                    .and_then(|mut file| read_payload_from_open_file(&mut file, entry).ok());
                match read {
                    Some(bytes) => Arc::from(bytes),
                    None => {
                        self.remove_if_unchanged(entry);
                        return None;
                    }
                }
            }
        };
        match decompress_entry(entry, &compressed) {
            Ok(tile) => Some(tile),
            Err(_) => {
                self.remove_if_unchanged(entry);
                None
            }
        }
    }

    fn remove_if_unchanged(&self, snapshot: PackEntry) {
        let mut guard = self.state.lock().unwrap();
        if let Some(&slot) = guard.key_to_slot.get(&snapshot.key) {
            let current = guard.entries[slot];
            if current.payload_offset == snapshot.payload_offset
                && current.payload_crc32 == snapshot.payload_crc32
            {
                guard.remove_slot(slot);
                self.atomics.publish(&guard);
            }
        }
    }

    /// Returns only the items whose keys currently exist in the in-memory pack
    /// index (pure in-memory lookup, zero disk I/O). Lets the caller mark
    /// cached items for sequential NVMe hydration while uncached items start
    /// decoding on background workers immediately.
    pub fn filter_indexed_items(&self, items: &[CacheLookupItem]) -> Vec<CacheLookupItem> {
        if items.is_empty() || !self.is_disk_active() {
            return Vec::new();
        }
        let guard = self.state.lock().unwrap();
        if !guard.config.disk_active() || guard.entries.is_empty() {
            return Vec::new();
        }
        items
            .iter()
            .filter(|item| guard.key_to_slot.contains_key(&item.key))
            .cloned()
            .collect()
    }

    /// Batch warm hydration: resolves matching entries in the SoA index, marks
    /// them active for this session, opens the pack file under the lock so
    /// concurrent compaction cannot mismatch offsets, sorts on-disk reads by
    /// `payload_offset` for sequential I/O, and streams decompressed BC1 tiles
    /// through `emit` (stopping early when `cancelled` returns true).
    #[cfg(test)]
    pub fn hydrate_batch(
        &self,
        items: &[CacheLookupItem],
        cancelled: impl Fn() -> bool,
        emit: impl FnMut(CachedTileHit),
    ) {
        self.hydrate_batch_with_misses(items, cancelled, emit, |_, _| {});
    }

    /// Like [`Self::hydrate_batch`], also invoking `on_miss(image_id, visual_hash)`
    /// for any requested item that missed, had a stale file stamp, or failed
    /// checksum validation so callers can release it to decode workers promptly.
    pub fn hydrate_batch_with_misses(
        &self,
        items: &[CacheLookupItem],
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(CachedTileHit),
        mut on_miss: impl FnMut(usize, u64),
    ) {
        if items.is_empty() || cancelled() {
            return;
        }
        let (mut disk_file, mut disk_jobs, mem_jobs, immediate_misses) = {
            let mut guard = self.state.lock().unwrap();
            if !guard.config.disk_active() || guard.entries.is_empty() {
                drop(guard);
                for item in items {
                    on_miss(item.image_id, item.visual_hash);
                }
                return;
            }
            let session_epoch = guard.session_epoch;
            struct PendingHydrateJob {
                image_id: usize,
                visual_hash: u64,
                entry: PackEntry,
                compressed: Arc<[u8]>,
                path: Arc<str>,
                media_rev: u64,
            }
            let mut disk_jobs: Vec<(usize, u64, PackEntry, Arc<str>, u64)> = Vec::new();
            let mut mem_jobs: Vec<PendingHydrateJob> = Vec::new();
            let mut immediate_misses: Vec<(usize, u64)> = Vec::new();
            for item in items {
                let Some(&slot) = guard.key_to_slot.get(&item.key) else {
                    immediate_misses.push((item.image_id, item.visual_hash));
                    continue;
                };
                // Protect the active catalog's working set immediately so
                // concurrent Hero puts cannot evict items still being hydrated.
                guard.session_touched[slot] = session_epoch;
                let entry = guard.entries[slot];
                if let Some(pending) = guard.pending_writes.get(&item.key) {
                    mem_jobs.push(PendingHydrateJob {
                        image_id: item.image_id,
                        visual_hash: item.visual_hash,
                        entry,
                        compressed: Arc::clone(&pending.compressed),
                        path: item.path.clone(),
                        media_rev: item.media_rev,
                    });
                } else if entry.payload_offset >= PACK_HEADER_BYTES as u64 {
                    disk_jobs.push((
                        item.image_id,
                        item.visual_hash,
                        entry,
                        item.path.clone(),
                        item.media_rev,
                    ));
                } else {
                    immediate_misses.push((item.image_id, item.visual_hash));
                }
            }
            // Open the backing file while holding the mutex so a concurrent
            // compaction renaming a new file over `path` leaves our file
            // descriptor bound to the exact inode our snapshotted offsets read.
            let disk_file = if disk_jobs.is_empty() {
                None
            } else {
                guard.path.as_deref().and_then(|p| File::open(p).ok())
            };
            (disk_file, disk_jobs, mem_jobs, immediate_misses)
        };

        for (image_id, visual_hash) in immediate_misses {
            if cancelled() {
                break;
            }
            on_miss(image_id, visual_hash);
        }

        let mut touched_keys = Vec::with_capacity(disk_jobs.len() + mem_jobs.len());
        let mut stale_entries: Vec<PackEntry> = Vec::new();
        let mut scratch = Vec::with_capacity(BASE_TILE_BC1_BYTES);

        for job in mem_jobs {
            if cancelled() {
                break;
            }
            let stamp = TileStamp::from_path(Path::new(&*job.path), job.media_rev);
            if !job.entry.matches_stamp(stamp) {
                stale_entries.push(job.entry);
                on_miss(job.image_id, job.visual_hash);
                continue;
            }
            if let Ok(tile) = decompress_entry_into(job.entry, &job.compressed, &mut scratch) {
                touched_keys.push(job.entry.key);
                emit(CachedTileHit {
                    image_id: job.image_id,
                    visual_hash: job.visual_hash,
                    tile,
                });
            } else {
                stale_entries.push(job.entry);
                on_miss(job.image_id, job.visual_hash);
            }
        }

        if !disk_jobs.is_empty() && !cancelled() {
            // Sort by physical file offset for 100% sequential SSD/OS page-cache reads.
            disk_jobs.sort_unstable_by_key(|(_, _, entry, _, _)| entry.payload_offset);
            if let Some(file) = disk_file.as_mut() {
                let mut read_buf = Vec::with_capacity(BASE_TILE_BC1_BYTES);
                for (image_id, visual_hash, entry, item_path, media_rev) in disk_jobs {
                    if cancelled() {
                        break;
                    }
                    let stamp = TileStamp::from_path(Path::new(&*item_path), media_rev);
                    if !entry.matches_stamp(stamp) {
                        stale_entries.push(entry);
                        on_miss(image_id, visual_hash);
                        continue;
                    }
                    read_buf.resize(entry.payload_len as usize, 0);
                    if file.seek(SeekFrom::Start(entry.payload_offset)).is_err()
                        || file.read_exact(&mut read_buf).is_err()
                    {
                        on_miss(image_id, visual_hash);
                        continue;
                    }
                    if let Ok(tile) = decompress_entry_into(entry, &read_buf, &mut scratch) {
                        touched_keys.push(entry.key);
                        emit(CachedTileHit {
                            image_id,
                            visual_hash,
                            tile,
                        });
                    } else {
                        stale_entries.push(entry);
                        on_miss(image_id, visual_hash);
                    }
                }
            } else {
                for (image_id, visual_hash, ..) in disk_jobs {
                    if cancelled() {
                        break;
                    }
                    on_miss(image_id, visual_hash);
                }
            }
        }

        if !touched_keys.is_empty() || !stale_entries.is_empty() {
            let mut guard = self.state.lock().unwrap();
            let epoch = guard.session_epoch;
            for key in touched_keys {
                if let Some(&slot) = guard.key_to_slot.get(&key) {
                    guard.access_clock = guard.access_clock.saturating_add(1);
                    let tick = guard.access_clock;
                    guard.entries[slot].last_access_epoch = tick;
                    guard.session_touched[slot] = epoch;
                    guard.hits += 1;
                    guard.dirty = true;
                }
            }
            // Only remove an entry if its offset and CRC still match what we
            // checked, so a concurrent newer `put()` is never purged.
            for snapshot in stale_entries {
                if let Some(&slot) = guard.key_to_slot.get(&snapshot.key) {
                    let current = guard.entries[slot];
                    if current.payload_offset == snapshot.payload_offset
                        && current.payload_crc32 == snapshot.payload_crc32
                    {
                        guard.remove_slot(slot);
                    }
                }
            }
            self.atomics.publish(&guard);
        }
    }

    /// Compresses and inserts `tile` into the bounded BC1+zstd cache.
    ///
    /// Evicts old-session LRU entries in bulk down to a 90% low-water mark to
    /// make room. If the current session's working set already fills
    /// `max_bytes`, sets `demoted_to_memory_only` and skips writing to disk
    /// (graceful RAM-only fallback).
    pub fn put(&self, key: u128, stamp: TileStamp, tile: &EncodedBaseTile) -> bool {
        if !tile.bc1
            || tile.mips.len() != BASE_TILE_BC1_BYTES
            || !self.is_disk_active()
            || self.atomics.read_only.load(Ordering::Relaxed)
            || self.atomics.demoted_to_memory_only.load(Ordering::Relaxed)
        {
            return false;
        }
        // Quick short-locked precheck before spending CPU on zstd.
        {
            let guard = self.state.lock().unwrap();
            if !guard.config.disk_active() || guard.read_only || guard.demoted_to_memory_only {
                return false;
            }
            if let Some(&slot) = guard.key_to_slot.get(&key) {
                let existing = guard.entries[slot];
                let has_backing = existing.payload_offset >= PACK_HEADER_BYTES as u64
                    || guard.pending_writes.contains_key(&key);
                if has_backing && existing.matches_stamp(stamp) {
                    return true;
                }
            }
        }

        let Ok(compressed) = zstd::bulk::compress(&tile.mips, ZSTD_LEVEL) else {
            return false;
        };
        let Ok(payload_len) = u32::try_from(compressed.len()) else {
            return false;
        };
        if payload_len == 0 {
            return false;
        }
        let payload_crc32 = crc32fast::hash(&compressed);
        let (source_width, source_height) = pack_aspect_u16(tile.source_size);
        let tile_flags = TILE_FLAG_BC1 | if tile.has_alpha { TILE_FLAG_ALPHA } else { 0 };
        let needed = TilePackState::entry_accounting_bytes(payload_len);

        let mut guard = self.state.lock().unwrap();
        if !guard.config.disk_active() || guard.read_only {
            return false;
        }
        if let Some(&slot) = guard.key_to_slot.get(&key) {
            let existing = guard.entries[slot];
            let has_backing = existing.payload_offset >= PACK_HEADER_BYTES as u64
                || guard.pending_writes.contains_key(&key);
            if has_backing && existing.matches_stamp(stamp) {
                guard.access_clock = guard.access_clock.saturating_add(1);
                let tick = guard.access_clock;
                guard.entries[slot].last_access_epoch = tick;
                guard.session_touched[slot] = guard.session_epoch;
                guard.dirty = true;
                self.atomics.publish(&guard);
                return true;
            }
            guard.remove_slot(slot);
        }

        if guard.active_bytes.saturating_add(needed) > guard.config.max_bytes {
            let max_after_needed = guard.config.max_bytes.saturating_sub(needed);
            let low_water = guard.low_water_bytes().min(max_after_needed);
            guard.evict_down_to(low_water, true);
            if guard.active_bytes.saturating_add(needed) > guard.config.max_bytes {
                // Current session working set has filled the disk cap: demote
                // cleanly to RAM-only rather than thrashing disk writes.
                guard.demoted_to_memory_only = true;
                self.atomics.publish(&guard);
                return false;
            }
        }

        guard.access_clock = guard.access_clock.saturating_add(1);
        let tick = guard.access_clock;
        let entry = PackEntry {
            key,
            file_size: stamp.file_size,
            mtime_ns: stamp.mtime_ns,
            payload_offset: 0, // assigned on flush
            last_access_epoch: tick,
            payload_len,
            payload_crc32,
            source_width,
            source_height,
            avg_rgb: [tile.avg_rgba[0], tile.avg_rgba[1], tile.avg_rgba[2]],
            tile_flags,
        };
        let compressed: Arc<[u8]> = Arc::from(compressed);
        let slot = guard.entries.len();
        let session_epoch = guard.session_epoch;
        guard.key_to_slot.insert(key, slot);
        guard.entries.push(entry);
        guard.session_touched.push(session_epoch);
        guard
            .pending_writes
            .insert(key, PendingWrite { entry, compressed });
        guard.active_bytes = guard.active_bytes.saturating_add(needed);
        guard.writes += 1;
        guard.dirty = true;
        self.atomics.publish(&guard);
        true
    }

    /// Lock-free check for whether enough dirty writes/evictions have
    /// accumulated (or a debounced config shrink is ready) to justify a
    /// background flush. Safe to call every frame on the main thread.
    pub fn should_flush(&self, min_interval_secs: f32) -> bool {
        if self.flush_in_flight.load(Ordering::Acquire) {
            return false;
        }
        if !self.atomics.disk_active.load(Ordering::Acquire)
            || self.atomics.read_only.load(Ordering::Relaxed)
            || !self.atomics.dirty.load(Ordering::Acquire)
            || !self.atomics.has_path.load(Ordering::Relaxed)
        {
            return false;
        }
        let now_ms = self.atomics.now_ms();
        let backoff_ms = self.atomics.backoff_until_ms.load(Ordering::Relaxed);
        if backoff_ms != 0 && now_ms < backoff_ms {
            return false;
        }
        if self.atomics.config_needs_enforce.load(Ordering::Relaxed) {
            let changed_ms = self.atomics.config_changed_ms.load(Ordering::Relaxed);
            return now_ms.saturating_sub(changed_ms) >= CONFIG_SHRINK_DEBOUNCE.as_millis() as u64;
        }
        if self.atomics.pending_writes_len.load(Ordering::Relaxed) >= 256 {
            return true;
        }
        let last_flush_ms = self.atomics.last_flush_ms.load(Ordering::Relaxed);
        let interval_ms = (min_interval_secs.max(0.0) * 1000.0) as u64;
        now_ms.saturating_sub(last_flush_ms) >= interval_ms
    }

    /// Schedules a non-blocking flush on a background thread when dirty.
    pub fn flush_async(&self) {
        if self.flush_in_flight.swap(true, Ordering::AcqRel) {
            return;
        }
        let cache = self.clone();
        std::thread::spawn(move || {
            let _guard = FlushFlagGuard(Arc::clone(&cache.flush_in_flight));
            let _ = cache.flush_sync_inner();
        });
    }

    /// Flushes all pending tiles and compacts if needed synchronously (used on
    /// shutdown and in tests). Bounded so a stalled I/O thread cannot hang exit.
    pub fn flush_sync(&self) -> Result<()> {
        let deadline = Instant::now() + FLUSH_SYNC_WAIT_TIMEOUT;
        while self.flush_in_flight.swap(true, Ordering::AcqRel) {
            if Instant::now() >= deadline {
                bail!("timed out waiting for in-flight tile cache flush");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let _guard = FlushFlagGuard(Arc::clone(&self.flush_in_flight));
        self.flush_sync_inner()
    }

    fn flush_sync_inner(&self) -> Result<()> {
        let (
            path,
            max_bytes,
            needs_compact,
            ignore_existing_file,
            entries_snapshot,
            pending_snapshot,
            file_end,
        ) = {
            let mut guard = self.state.lock().unwrap();
            if !guard.config.disk_active() || guard.read_only || !guard.dirty {
                return Ok(());
            }
            guard.ensure_write_lock();
            if guard.read_only {
                self.atomics.publish(&guard);
                return Ok(());
            }
            if guard.config_needs_enforce {
                guard.enforce_cap_on_existing();
            }
            let Some(path) = guard.path.clone() else {
                guard.dirty = false;
                self.atomics.publish(&guard);
                return Ok(());
            };
            guard.last_flush = Instant::now();
            self.atomics.publish(&guard);
            let pending_bytes: u64 = guard
                .pending_writes
                .values()
                .map(|w| u64::from(w.entry.payload_len))
                .sum();
            let projected_file_len = guard
                .file_end
                .saturating_add(pending_bytes)
                .saturating_add((guard.entries.len() as u64) * PACK_ENTRY_BYTES as u64)
                .saturating_add(PACK_FOOTER_BYTES as u64);
            let dead_threshold =
                (guard.config.max_bytes * COMPACT_DEAD_NUMERATOR) / COMPACT_DEAD_DENOMINATOR;
            let needs_compact = !path.exists()
                || guard.force_rewrite
                || guard.file_end < PACK_HEADER_BYTES as u64
                || guard.dead_bytes > dead_threshold
                || projected_file_len > guard.config.max_bytes;
            let pending_list: Vec<PendingWrite> = guard
                .pending_writes
                .values()
                .map(|w| PendingWrite {
                    entry: w.entry,
                    compressed: Arc::clone(&w.compressed),
                })
                .collect();
            (
                path,
                guard.config.max_bytes,
                needs_compact,
                guard.force_rewrite,
                guard.entries.clone(),
                pending_list,
                guard.file_end,
            )
        };

        let result = if needs_compact {
            compact_pack_file_to_temp(
                &path,
                max_bytes,
                ignore_existing_file,
                entries_snapshot,
                pending_snapshot,
            )
        } else {
            append_pack_file(&path, file_end, entries_snapshot, pending_snapshot)
                .map(|outcome| (None, outcome))
        };

        let mut guard = self.state.lock().unwrap();
        let commit_result = result.and_then(|(mut pending_temp, outcome)| {
            // Perform atomic rename and in-memory offset updates under the same
            // mutex so concurrent `get()` / `hydrate_batch()` calls can never
            // open the newly compacted file while reading pre-compaction offsets.
            if let Some(temp) = pending_temp.as_mut() {
                fs::rename(temp.path(), &path)
                    .with_context(|| format!("failed to replace tile cache {}", path.display()))?;
                temp.disarm();
            }
            Ok(outcome)
        });

        match commit_result {
            Ok(FlushDiskOutcome {
                updated_offsets,
                dropped_keys,
                new_file_end,
                compacted,
            }) => {
                for (key, crc, offset) in updated_offsets {
                    if let Some(&slot) = guard.key_to_slot.get(&key) {
                        if guard.entries[slot].payload_crc32 == crc {
                            guard.entries[slot].payload_offset = offset;
                        }
                    }
                    if guard
                        .pending_writes
                        .get(&key)
                        .is_some_and(|w| w.entry.payload_crc32 == crc)
                    {
                        guard.pending_writes.remove(&key);
                    }
                }
                for key in dropped_keys {
                    if !guard.pending_writes.contains_key(&key) {
                        if let Some(&slot) = guard.key_to_slot.get(&key) {
                            guard.remove_slot(slot);
                        }
                    }
                }
                guard.file_end = new_file_end;
                if compacted {
                    guard.dead_bytes = 0;
                    guard.force_rewrite = false;
                    #[cfg(unix)]
                    {
                        // Drop the cached reader handle under the same mutex
                        // that committed the atomic rename so subsequent reads
                        // bind to the compacted inode while any in-flight
                        // reader keeps its Arc<File> to the old inode.
                        guard.read_file = None;
                    }
                } else {
                    guard.dead_bytes = new_file_end.saturating_sub(guard.active_bytes);
                }
                guard.consecutive_flush_failures = 0;
                guard.flush_backoff_until = None;
                if guard.pending_writes.is_empty() && !guard.config_needs_enforce {
                    guard.dirty = false;
                }
                self.atomics.publish(&guard);
                Ok(())
            }
            Err(error) => {
                // Re-mark dirty with exponential backoff so a full or read-only
                // disk does not spin spawning compaction threads every frame.
                guard.dirty = true;
                guard.consecutive_flush_failures =
                    guard.consecutive_flush_failures.saturating_add(1);
                let shift = guard.consecutive_flush_failures.min(5);
                guard.flush_backoff_until =
                    Some(Instant::now() + Duration::from_secs(1u64 << shift));
                self.atomics.publish(&guard);
                Err(error)
            }
        }
    }
}

#[cfg(unix)]
fn read_payload_at(file: &File, entry: PackEntry) -> Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let mut buf = vec![0u8; entry.payload_len as usize];
    let mut read_total = 0usize;
    while read_total < buf.len() {
        let n = file.read_at(
            &mut buf[read_total..],
            entry.payload_offset + read_total as u64,
        )?;
        if n == 0 {
            bail!("unexpected EOF reading cached tile payload");
        }
        read_total += n;
    }
    Ok(buf)
}

#[cfg(not(unix))]
fn read_payload_from_open_file(file: &mut File, entry: PackEntry) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(entry.payload_offset))?;
    let mut buf = vec![0u8; entry.payload_len as usize];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

fn decompress_entry(entry: PackEntry, compressed: &[u8]) -> Result<EncodedBaseTile> {
    let mut scratch = Vec::with_capacity(BASE_TILE_BC1_BYTES);
    decompress_entry_into(entry, compressed, &mut scratch)
}

fn decompress_entry_into(
    entry: PackEntry,
    compressed: &[u8],
    scratch: &mut Vec<u8>,
) -> Result<EncodedBaseTile> {
    if crc32fast::hash(compressed) != entry.payload_crc32 {
        bail!("corrupt tile cache payload crc");
    }
    scratch.clear();
    let decoded = zstd::bulk::decompress(compressed, BASE_TILE_BC1_BYTES)
        .context("failed to zstd-decompress cached tile")?;
    if decoded.len() != BASE_TILE_BC1_BYTES {
        bail!(
            "unexpected cached tile byte length {} (expected {})",
            decoded.len(),
            BASE_TILE_BC1_BYTES
        );
    }
    Ok(EncodedBaseTile {
        source_size: UVec2::new(
            u32::from(entry.source_width.max(1)),
            u32::from(entry.source_height.max(1)),
        ),
        avg_rgba: [entry.avg_rgb[0], entry.avg_rgb[1], entry.avg_rgb[2], 255],
        has_alpha: entry.has_alpha(),
        bc1: true,
        mips: decoded,
    })
}

fn write_pack_header(writer: &mut impl Write, index_offset: u64, entry_count: u32) -> Result<()> {
    let mut header = [0u8; PACK_HEADER_BYTES];
    header[0..8].copy_from_slice(&PACK_MAGIC);
    header[8..12].copy_from_slice(&PACK_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&0u32.to_le_bytes());
    header[16..24].copy_from_slice(&index_offset.to_le_bytes());
    header[24..28].copy_from_slice(&entry_count.to_le_bytes());
    let crc = crc32fast::hash(&header[0..28]);
    header[28..32].copy_from_slice(&crc.to_le_bytes());
    writer.write_all(&header)?;
    Ok(())
}

fn write_index_and_footer(writer: &mut impl Write, entries: &[PackEntry]) -> Result<()> {
    let mut table = vec![0u8; entries.len() * PACK_ENTRY_BYTES];
    for (i, entry) in entries.iter().enumerate() {
        let slice: &mut [u8; PACK_ENTRY_BYTES] = (&mut table
            [i * PACK_ENTRY_BYTES..(i + 1) * PACK_ENTRY_BYTES])
            .try_into()
            .unwrap();
        entry.encode(slice);
    }
    let crc = crc32fast::hash(&table);
    writer.write_all(&table)?;
    let mut footer = [0u8; PACK_FOOTER_BYTES];
    footer[0..4].copy_from_slice(&crc.to_le_bytes());
    footer[4..8].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    footer[8..16].copy_from_slice(&PACK_MAGIC);
    writer.write_all(&footer)?;
    Ok(())
}

struct FlushDiskOutcome {
    updated_offsets: Vec<(u128, u32, u64)>,
    dropped_keys: Vec<u128>,
    new_file_end: u64,
    compacted: bool,
}

/// Crash-safe append: writes newly compressed payloads + updated index + footer
/// strictly AFTER the previous end-of-file (`write_offset`), syncs data, and
/// only then updates the 32-byte header pointing to the new index. An
/// interrupted append leaves the previous header and index completely intact.
fn append_pack_file(
    path: &Path,
    write_offset: u64,
    mut entries: Vec<PackEntry>,
    pending: Vec<PendingWrite>,
) -> Result<FlushDiskOutcome> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    let write_start = write_offset.max(PACK_HEADER_BYTES as u64);
    file.seek(SeekFrom::Start(write_start))?;

    let mut key_to_idx = HashMap::with_capacity(entries.len());
    for (i, e) in entries.iter().enumerate() {
        key_to_idx.insert(e.key, i);
    }

    let mut updated_offsets = Vec::with_capacity(pending.len());
    let mut cursor = write_start;
    {
        let mut writer = BufWriter::new(&mut file);
        for item in &pending {
            writer.write_all(&item.compressed)?;
            if let Some(&idx) = key_to_idx.get(&item.entry.key) {
                entries[idx].payload_offset = cursor;
            }
            updated_offsets.push((item.entry.key, item.entry.payload_crc32, cursor));
            cursor += item.compressed.len() as u64;
        }
        write_index_and_footer(&mut writer, &entries)?;
        writer.flush()?;
    }
    let final_len =
        cursor + (entries.len() as u64) * PACK_ENTRY_BYTES as u64 + PACK_FOOTER_BYTES as u64;
    file.set_len(final_len)?;
    file.sync_data()?;
    file.seek(SeekFrom::Start(0))?;
    write_pack_header(&mut file, cursor, entries.len() as u32)?;
    file.flush()?;
    Ok(FlushDiskOutcome {
        updated_offsets,
        dropped_keys: Vec::new(),
        new_file_end: final_len,
        compacted: false,
    })
}

/// Atomic full rewrite phase 1: streams all live payloads (both existing
/// on-disk ones and newly pending ones) into a unique sibling `.pack.tmp` file,
/// writes header + trailing index + footer, syncs, and returns a drop-guarded
/// temp path for the caller to rename atomically under the state mutex.
fn compact_pack_file_to_temp(
    path: &Path,
    _max_bytes: u64,
    ignore_existing_file: bool,
    mut entries: Vec<PackEntry>,
    pending: Vec<PendingWrite>,
) -> Result<(Option<TempFileCleanup>, FlushDiskOutcome)> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let pending_map: HashMap<u128, (u32, Arc<[u8]>)> = pending
        .into_iter()
        .map(|w| (w.entry.key, (w.entry.payload_crc32, w.compressed)))
        .collect();
    let mut existing_file = if ignore_existing_file {
        None
    } else {
        File::open(path).ok()
    };

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_extension(format!("{}.{seq}.pack.tmp", std::process::id()));
    let temp_cleanup = TempFileCleanup::new(tmp_path.clone());
    let mut tmp = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&tmp_path)?;

    let mut updated_offsets = Vec::with_capacity(entries.len());
    let mut dropped_keys = Vec::new();
    let mut retained_entries = Vec::with_capacity(entries.len());
    let mut cursor = PACK_HEADER_BYTES as u64;
    {
        let mut writer = BufWriter::new(&mut tmp);
        writer.write_all(&[0u8; PACK_HEADER_BYTES])?;

        // Sort disk-backed reads by offset so compaction reads sequentially.
        entries.sort_unstable_by_key(|e| e.payload_offset);
        let mut copy_buf = Vec::with_capacity(BASE_TILE_BC1_BYTES);

        for mut entry in entries {
            if let Some((crc, bytes)) = pending_map.get(&entry.key) {
                writer.write_all(bytes)?;
                entry.payload_offset = cursor;
                cursor += bytes.len() as u64;
                updated_offsets.push((entry.key, *crc, entry.payload_offset));
                retained_entries.push(entry);
            } else if let Some(src) = existing_file.as_mut() {
                if entry.payload_offset < PACK_HEADER_BYTES as u64 {
                    dropped_keys.push(entry.key);
                    continue;
                }
                copy_buf.resize(entry.payload_len as usize, 0);
                if src.seek(SeekFrom::Start(entry.payload_offset)).is_err()
                    || src.read_exact(&mut copy_buf).is_err()
                {
                    dropped_keys.push(entry.key);
                    continue;
                }
                if crc32fast::hash(&copy_buf) != entry.payload_crc32 {
                    dropped_keys.push(entry.key);
                    continue;
                }
                writer.write_all(&copy_buf)?;
                entry.payload_offset = cursor;
                cursor += copy_buf.len() as u64;
                updated_offsets.push((entry.key, entry.payload_crc32, entry.payload_offset));
                retained_entries.push(entry);
            } else {
                dropped_keys.push(entry.key);
            }
        }
        write_index_and_footer(&mut writer, &retained_entries)?;
        writer.flush()?;
    }
    let final_len = cursor
        + (retained_entries.len() as u64) * PACK_ENTRY_BYTES as u64
        + PACK_FOOTER_BYTES as u64;
    tmp.seek(SeekFrom::Start(0))?;
    write_pack_header(&mut tmp, cursor, retained_entries.len() as u32)?;
    tmp.sync_data()?;
    drop(tmp);
    drop(existing_file);
    Ok((
        Some(temp_cleanup),
        FlushDiskOutcome {
            updated_offsets,
            dropped_keys,
            new_file_end: final_len,
            compacted: true,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_decode::encode_base_tile_from_rgba;
    use image::{Rgba, RgbaImage};
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrd};

    fn temp_pack_path(name: &str) -> (PathBuf, PathBuf) {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "spatial_tile_cache_{}_{}_{}",
            name,
            std::process::id(),
            SEQ.fetch_add(1, AtomicOrd::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let pack = dir.join(PACK_FILE_NAME);
        (dir, pack)
    }

    fn sample_bc1_tile(seed: u8, width: u32, height: u32, with_alpha: bool) -> EncodedBaseTile {
        let mut img = RgbaImage::new(128, 128);
        for (x, y, p) in img.enumerate_pixels_mut() {
            let a = if with_alpha && x > 96 { 0 } else { 255 };
            *p = Rgba([
                ((x as u8).wrapping_add(seed)).wrapping_mul(3),
                ((y as u8).wrapping_add(seed.wrapping_mul(7))),
                ((x ^ y) as u8).wrapping_add(seed),
                a,
            ]);
        }
        encode_base_tile_from_rgba(img.as_raw(), 128, 128, UVec2::new(width, height), true)
    }

    #[test]
    fn disk_cache_round_trips_bc1_zstd_tiles_across_reopen() {
        let (dir, pack) = temp_pack_path("roundtrip");
        let config = TileCacheConfig::new(true, 64);
        let cache = TileDiskCache::open(Some(pack.clone()), config);
        let t1 = sample_bc1_tile(1, 2048, 3072, false);
        let t2 = sample_bc1_tile(2, 1600, 900, true);
        let k1 = tile_cache_key_with_rev("/art/a.png", 1, None);
        let k2 = tile_cache_key_with_rev("/art/b.png", 1, None);
        let s1 = TileStamp {
            file_size: 12345,
            mtime_ns: 999,
            media_rev: 1,
        };
        let s2 = TileStamp {
            file_size: 54321,
            mtime_ns: 888,
            media_rev: 1,
        };

        assert!(cache.put(k1, s1, &t1));
        assert!(cache.put(k2, s2, &t2));
        cache.flush_sync().expect("flush");
        assert!(pack.exists());
        drop(cache);

        // Reopen fresh instance from disk and verify exact BC1 mip bytes + metadata.
        let reopened = TileDiskCache::open(Some(pack.clone()), config);
        let hit1 = reopened.get(k1, s1).expect("k1 hit");
        assert_eq!(hit1.mips, t1.mips);
        assert_eq!(hit1.source_size, UVec2::new(2048, 3072));
        assert!(!hit1.has_alpha);

        let hit2 = reopened.get(k2, s2).expect("k2 hit");
        assert_eq!(hit2.mips, t2.mips);
        assert_eq!(hit2.source_size, UVec2::new(1600, 900));
        assert!(hit2.has_alpha);

        // Stale mtime invalidates cleanly.
        let stale = TileStamp {
            mtime_ns: 1000,
            ..s1
        };
        assert!(reopened.get(k1, stale).is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn ram_only_mode_performs_zero_disk_writes_or_reads() {
        let (dir, pack) = temp_pack_path("ram_only");
        let cache = TileDiskCache::open(Some(pack.clone()), TileCacheConfig::new(false, 64));
        let tile = sample_bc1_tile(7, 1024, 1024, false);
        let key = tile_cache_key_with_rev("/art/c.png", 0, None);
        let stamp = TileStamp::default();

        assert!(!cache.put(key, stamp, &tile));
        assert!(cache.get(key, stamp).is_none());
        cache.flush_sync().expect("flush");
        assert!(
            !pack.exists(),
            "RAM-only mode must never create a disk cache file"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn evicts_old_session_lru_and_demotes_to_ram_only_when_current_session_fills_cap() {
        let (dir, pack) = temp_pack_path("evict_and_demote");
        // Tight cap: holds ~3–4 compressed tiles (~16 KiB total).
        let config = TileCacheConfig {
            enabled: true,
            max_bytes: 18 * 1024,
        };
        let cache = TileDiskCache::open(Some(pack.clone()), config);
        let stamp = TileStamp::default();

        // Session 1: fill until current session demotes to RAM-only mode.
        let mut session1_written = 0usize;
        for i in 0..12u8 {
            let tile = sample_bc1_tile(i.wrapping_mul(19), 512, 512, false);
            let key = tile_cache_key_with_rev(&format!("/s1/{i}.png"), 0, None);
            if cache.put(key, stamp, &tile) {
                session1_written += 1;
            }
        }
        assert!((1..12).contains(&session1_written));
        assert!(
            cache.stats().demoted_to_memory_only,
            "current session filling cap must demote to RAM-only rather than thrashing"
        );
        cache.flush_sync().expect("flush session 1");
        let size_s1 = fs::metadata(&pack).unwrap().len();
        assert!(size_s1 <= config.max_bytes, "pack exceeded cap: {size_s1}");
        drop(cache);

        // Session 2: new entries must evict old-session entries LRU!
        let reopened = TileDiskCache::open(Some(pack.clone()), config);
        let s2_tile = sample_bc1_tile(200, 640, 480, false);
        let s2_key = tile_cache_key_with_rev("/s2/fresh.png", 0, None);
        assert!(
            reopened.put(s2_key, stamp, &s2_tile),
            "new session must evict old-session LRU entries to admit fresh tiles"
        );
        assert!(reopened.stats().evictions >= 1);
        reopened.flush_sync().expect("flush session 2");
        let size_s2 = fs::metadata(&pack).unwrap().len();
        assert!(
            size_s2 <= config.max_bytes,
            "compacted pack exceeded cap: {size_s2}"
        );
        assert!(reopened.get(s2_key, stamp).is_some());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn corrupt_payload_is_rejected_without_panicking() {
        let (dir, pack) = temp_pack_path("corrupt");
        let config = TileCacheConfig::new(true, 64);
        let cache = TileDiskCache::open(Some(pack.clone()), config);
        let tile = sample_bc1_tile(3, 512, 512, false);
        let key = tile_cache_key_with_rev("/art/corrupt.png", 0, None);
        let stamp = TileStamp::default();
        assert!(cache.put(key, stamp, &tile));
        cache.flush_sync().unwrap();
        drop(cache);

        // Flip a byte inside the payload region (right after the 32-byte header).
        let mut raw = fs::read(&pack).unwrap();
        raw[PACK_HEADER_BYTES] ^= 0xFF;
        fs::write(&pack, &raw).unwrap();

        let reopened = TileDiskCache::open(Some(pack.clone()), config);
        assert!(reopened.get(key, stamp).is_none());
        // M3 regression: corrupt entry was purged so a subsequent `put()` heals it.
        assert!(reopened.put(key, stamp, &tile));
        assert_eq!(
            reopened.get(key, stamp).expect("healed tile").mips,
            tile.mips
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn toggle_off_and_on_purges_unbacked_entries_so_subsequent_put_succeeds() {
        let (dir, pack) = temp_pack_path("toggle_off_on");
        let config = TileCacheConfig::new(true, 64);
        let cache = TileDiskCache::open(Some(pack.clone()), config);
        let tile = sample_bc1_tile(11, 512, 512, false);
        let key = tile_cache_key_with_rev("/art/unflushed.png", 0, None);
        let stamp = TileStamp::default();

        // Insert without flushing (entry sits at offset 0 in pending_writes).
        assert!(cache.put(key, stamp, &tile));
        // Toggle disk cache off then back on: unbacked entry must be purged, not stranded.
        cache.set_config(TileCacheConfig::new(false, 64));
        cache.set_config(config);
        assert!(cache.get(key, stamp).is_none());
        assert!(cache.put(key, stamp, &tile));
        assert_eq!(
            cache.get(key, stamp).expect("re-inserted tile").mips,
            tile.mips
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn second_instance_opens_read_only_and_crash_safe_append_preserves_old_index() {
        let (dir, pack) = temp_pack_path("multi_instance");
        let config = TileCacheConfig::new(true, 64);
        let primary = TileDiskCache::open(Some(pack.clone()), config);
        let t1 = sample_bc1_tile(21, 512, 512, false);
        let k1 = tile_cache_key_with_rev("/art/one.png", 0, None);
        let stamp = TileStamp::default();
        assert!(primary.put(k1, stamp, &t1));
        primary.flush_sync().unwrap();

        // Second concurrent viewer instance sees existing entries read-only and never writes.
        let secondary = TileDiskCache::open(Some(pack.clone()), config);
        assert_eq!(
            secondary.get(k1, stamp).expect("read-only hit").mips,
            t1.mips
        );
        let t2 = sample_bc1_tile(22, 512, 512, false);
        let k2 = tile_cache_key_with_rev("/art/two.png", 0, None);
        assert!(
            !secondary.put(k2, stamp, &t2),
            "second instance must not write while primary holds advisory lock"
        );
        drop(secondary);

        // Append a second entry via crash-safe append, then append garbage trailing bytes
        // simulating an interrupted append before header rewrite.
        assert!(primary.put(k2, stamp, &t2));
        primary.flush_sync().unwrap();
        drop(primary);

        {
            let mut file = OpenOptions::new().append(true).open(&pack).unwrap();
            file.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x42]).unwrap();
        }
        let recovered = TileDiskCache::open(Some(pack.clone()), config);
        assert_eq!(recovered.get(k1, stamp).expect("k1 intact").mips, t1.mips);
        assert_eq!(recovered.get(k2, stamp).expect("k2 intact").mips, t2.mips);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn hydration_survives_concurrent_compaction_without_purging_entries() {
        let (dir, pack) = temp_pack_path("hydrate_vs_compact");
        let config = TileCacheConfig::new(true, 64);
        let cache = TileDiskCache::open(Some(pack.clone()), config);
        let stamp = TileStamp::default();
        let mut items = Vec::new();
        for i in 0..16u8 {
            let path: Arc<str> = format!("/nonexistent/hydrate_{i}.png").into();
            let key = tile_cache_key_with_rev(&path, 0, None);
            let tile = sample_bc1_tile(i.wrapping_mul(13), 512, 512, false);
            assert!(cache.put(key, stamp, &tile));
            items.push(CacheLookupItem {
                image_id: i as usize,
                key,
                path,
                media_rev: 0,
                visual_hash: i as u64,
            });
        }
        cache.flush_sync().unwrap();

        // Trigger a compaction on another thread right while hydrate_batch streams.
        let mut received = 0usize;
        let cache_for_compact = cache.clone();
        let mut compacted_once = false;
        cache.hydrate_batch(
            &items,
            || false,
            |_hit| {
                received += 1;
                if !compacted_once {
                    compacted_once = true;
                    // Insert a new entry and force compaction while hydration holds the old fd.
                    let extra = sample_bc1_tile(99, 512, 512, false);
                    let extra_key = tile_cache_key_with_rev("/nonexistent/extra.png", 0, None);
                    cache_for_compact.put(extra_key, stamp, &extra);
                    cache_for_compact.state.lock().unwrap().dead_bytes = u64::MAX / 2;
                    cache_for_compact.flush_sync().unwrap();
                }
            },
        );
        assert_eq!(
            received, 16,
            "all 16 entries must hydrate despite concurrent compaction"
        );
        assert!(
            cache.stats().entry_count >= 16,
            "concurrent compaction must not purge valid hydrated entries"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn failed_compaction_cleans_up_temp_file_and_lock_acquisition_sweeps_orphans() {
        let (dir, pack) = temp_pack_path("temp_cleanup");
        let config = TileCacheConfig::new(true, 64);
        let cache = TileDiskCache::open(Some(pack.clone()), config);
        let stamp = TileStamp::default();
        let key = tile_cache_key_with_rev("/art/fail_rename.png", 0, None);
        assert!(cache.put(key, stamp, &sample_bc1_tile(5, 512, 512, false)));

        // Place a non-empty directory at `pack` so atomic rename fails during compaction.
        fs::create_dir_all(pack.join("blocker")).unwrap();
        assert!(cache.flush_sync().is_err());

        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".pack.tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "failed compaction must remove its .pack.tmp file, found: {:?}",
            leftovers.iter().map(|e| e.file_name()).collect::<Vec<_>>()
        );

        // Simulate a crash-orphaned temp file from a previous run.
        drop(cache);
        let _ = fs::remove_dir_all(&pack);
        let orphan = dir.join("base_tiles_v1.99999.0.pack.tmp");
        fs::write(&orphan, b"orphan-data").unwrap();
        assert!(orphan.exists());

        // Exclusive writer sweeps orphans on lock acquisition.
        let writer = TileDiskCache::open(Some(pack.clone()), config);
        assert!(
            !orphan.exists(),
            "acquiring write lock must sweep crash-orphaned *.pack.tmp files"
        );

        // A secondary read-only instance must NOT sweep the primary writer's temp file.
        let active_tmp = dir.join("base_tiles_v1.88888.0.pack.tmp");
        fs::write(&active_tmp, b"in-progress").unwrap();
        let reader = TileDiskCache::open(Some(pack.clone()), config);
        assert!(
            active_tmp.exists(),
            "read-only secondary instance must not delete writer's live .pack.tmp"
        );
        drop(reader);
        drop(writer);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn concurrent_get_during_repeated_compactions_never_observes_rename_offset_mismatch() {
        let (dir, pack) = temp_pack_path("atomic_rename_lock");
        let config = TileCacheConfig::new(true, 64);
        let cache = TileDiskCache::open(Some(pack.clone()), config);
        let stamp = TileStamp::default();
        let keys: Vec<u128> = (0..24u8)
            .map(|i| {
                let k = tile_cache_key_with_rev(&format!("/art/race_{i}.png"), 0, None);
                assert!(cache.put(
                    k,
                    stamp,
                    &sample_bc1_tile(i.wrapping_mul(11), 512, 512, false)
                ));
                k
            })
            .collect();
        cache.flush_sync().unwrap();

        let done = Arc::new(AtomicBool::new(false));
        let misses = Arc::new(AtomicU64::new(0));
        let reader_cache = cache.clone();
        let reader_keys = keys.clone();
        let reader_done = Arc::clone(&done);
        let reader_misses = Arc::clone(&misses);
        let reader = std::thread::spawn(move || {
            while !reader_done.load(Ordering::Acquire) {
                for &k in &reader_keys {
                    if reader_cache.get(k, stamp).is_none() {
                        reader_misses.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        });

        for round in 0..8u8 {
            let extra_key = tile_cache_key_with_rev(&format!("/art/extra_{round}.png"), 0, None);
            assert!(cache.put(
                extra_key,
                stamp,
                &sample_bc1_tile(round.wrapping_add(100), 512, 512, false),
            ));
            // Force full compaction + rename while reader thread hammers `get()`.
            cache.state.lock().unwrap().dead_bytes = u64::MAX / 2;
            cache.flush_sync().unwrap();
        }
        done.store(true, Ordering::Release);
        reader.join().unwrap();

        assert_eq!(
            misses.load(Ordering::Relaxed),
            0,
            "atomic rename under state mutex must eliminate compaction/get offset mismatch"
        );
        for &k in &keys {
            assert!(cache.get(k, stamp).is_some());
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn holding_state_mutex_does_not_block_lock_free_stats_or_should_flush() {
        let (dir, pack) = temp_pack_path("lock_free_main_thread");
        let cache = TileDiskCache::open(Some(pack), TileCacheConfig::new(true, 64));
        let stamp = TileStamp::default();
        let key = tile_cache_key_with_rev("/art/lock_free.png", 0, None);
        assert!(cache.put(key, stamp, &sample_bc1_tile(7, 256, 256, false)));

        // Hold the state mutex on this thread: any main-thread helper that tries
        // to lock `self.state` would deadlock here.
        let _guard = cache.state.lock().unwrap();
        assert!(cache.is_disk_active());
        let stats = cache.stats();
        assert_eq!(stats.entry_count, 1);
        assert_eq!(stats.writes, 1);
        assert!(!cache.should_flush(5.0));
        drop(_guard);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn incompatible_v1_pack_forces_atomic_rewrite_and_truncates_stale_tail() {
        let (dir, pack) = temp_pack_path("v1_stale_tail");
        // Write a large (256 KiB) synthetic v1 pack file on disk.
        let mut stale = vec![0xAAu8; 256 * 1024];
        stale[0..8].copy_from_slice(&PACK_MAGIC);
        stale[8..12].copy_from_slice(&1u32.to_le_bytes());
        stale[12..16].copy_from_slice(&0u32.to_le_bytes());
        stale[16..24].copy_from_slice(&(32u64).to_le_bytes());
        stale[24..28].copy_from_slice(&0u32.to_le_bytes());
        let crc = crc32fast::hash(&stale[0..28]);
        stale[28..32].copy_from_slice(&crc.to_le_bytes());
        fs::write(&pack, &stale).unwrap();

        let cache = TileDiskCache::open(Some(pack.clone()), TileCacheConfig::new(true, 64));
        assert_eq!(
            cache.stats().entry_count,
            0,
            "v1 pack must be ignored when PACK_VERSION is v2"
        );

        let stamp = TileStamp {
            file_size: 4096,
            mtime_ns: 123_456,
            media_rev: 1,
        };
        let key = tile_cache_key_with_rev("/art/fresh_v2.png", 1, None);
        let tile = sample_bc1_tile(42, 512, 384, false);
        assert!(cache.put(key, stamp, &tile));
        cache.flush_sync().unwrap();

        let physical_len = fs::metadata(&pack).unwrap().len();
        let expected_len = cache.state.lock().unwrap().file_end;
        assert_eq!(
            physical_len, expected_len,
            "small v2 write over a large v1 pack must truncate cleanly to exact v2 length"
        );
        assert!(
            physical_len < 16 * 1024,
            "stale 256 KiB v1 tail must be eliminated (got {physical_len} bytes)"
        );

        let header = fs::read(&pack).unwrap();
        assert_eq!(
            u32::from_le_bytes(header[8..12].try_into().unwrap()),
            PACK_VERSION
        );

        drop(cache);
        let reopened = TileDiskCache::open(Some(pack), TileCacheConfig::new(true, 64));
        assert_eq!(reopened.stats().entry_count, 1);
        let loaded = reopened.get(key, stamp).expect("v2 tile must round-trip");
        assert_eq!(loaded.mips, tile.mips);

        let _ = fs::remove_dir_all(dir);
    }
}
