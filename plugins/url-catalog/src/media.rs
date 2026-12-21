use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use reqwest::blocking::Client;
use reqwest::header::{HeaderName, HeaderValue, CONTENT_LENGTH, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spatial_api::{MediaStream, UrlCatalog};
use spatial_plugin_protocol::{ContentStamp, MediaFetchResult, RepresentationRole};
use spatial_sdk::{cleanup_old_cache_versions, CancelToken};
use tempfile::NamedTempFile;
use url_catalog::{
    DownloadProgress, FetchError, FetchEvent, FetchOptions, FetchedCatalog, FetchedItem, MediaKind,
};

use crate::schema::PluginSettings;

pub use url_catalog::legacy_cache_dir;

pub const CACHE_VERSION: &str = "1";
pub const CACHE_VERSION_DIR: &str = "v1";
const FETCH_CHUNK_BYTES: usize = 64 * 1024;
const FETCH_TIMEOUT: Duration = Duration::from_secs(60);

/// Directory layout owned by the plugin under `<data_dir>/cache/v<ver>/`.
#[derive(Debug, Clone)]
pub struct CachePaths {
    pub cache_root: PathBuf,
    pub version_dir: PathBuf,
    pub catalogs_dir: PathBuf,
    pub downloads_dir: PathBuf,
    pub fetched_dir: PathBuf,
}

#[derive(Debug, Serialize, Deserialize)]
struct CacheMetadata {
    cache_version: String,
    config_fingerprint: String,
}

const FETCHED_LOCK_FILE: &str = ".fetched.lock";

/// Ensures `<data_dir>/cache/v<CACHE_VERSION>/` exists, cleans superseded cache
/// version entries under `<data_dir>/cache/`, writes metadata, and prunes
/// orphaned/pre-v2 fetched files only when exclusive ownership of the cache
/// lock is available (no live worker holds the shared lock).
pub fn ensure_versioned_cache(data_dir: &Path, settings: &PluginSettings) -> Result<CachePaths> {
    let paths = refresh_versioned_cache(data_dir, settings)?;
    let lock_file = open_fetched_lock(&paths.version_dir)?;
    if lock_file.try_lock().is_ok() {
        cleanup_fetched_cache(&paths.fetched_dir, settings.max_cache_mib);
    }
    Ok(paths)
}

/// Ensures versioned cache directories exist and updates `cache-meta.json`
/// without pruning any files inside `fetched/`.
pub(crate) fn refresh_versioned_cache(
    data_dir: &Path,
    settings: &PluginSettings,
) -> Result<CachePaths> {
    let cache_root = data_dir.join("cache");
    let version_dir = cache_root.join(CACHE_VERSION_DIR);
    let downloads_dir = version_dir.join("downloads");
    let fetched_dir = version_dir.join("fetched");
    let catalogs_dir = match &settings.cache_dir {
        Some(custom) => custom.join(CACHE_VERSION_DIR).join("catalogs"),
        None => version_dir.join("catalogs"),
    };

    fs::create_dir_all(&catalogs_dir)
        .with_context(|| format!("create catalog cache dir {}", catalogs_dir.display()))?;
    fs::create_dir_all(&downloads_dir)
        .with_context(|| format!("create downloads dir {}", downloads_dir.display()))?;
    fs::create_dir_all(&fetched_dir)
        .with_context(|| format!("create fetched cache dir {}", fetched_dir.display()))?;

    let _ = cleanup_old_cache_versions(&cache_root, CACHE_VERSION_DIR)?;

    let meta = CacheMetadata {
        cache_version: CACHE_VERSION.to_owned(),
        config_fingerprint: settings.fingerprint(),
    };
    let meta_path = version_dir.join("cache-meta.json");
    publish_file(&meta_path, |file| {
        serde_json::to_writer_pretty(file, &meta)?;
        Ok(())
    })?;

    Ok(CachePaths {
        cache_root,
        version_dir,
        catalogs_dir,
        downloads_dir,
        fetched_dir,
    })
}

/// Attempts startup cleanup under an exclusive lock, then holds a shared lock
/// for the worker's lifetime so other workers cannot evict its live media.
pub(crate) fn init_cache_for_worker(
    data_dir: &Path,
    settings: &PluginSettings,
) -> Result<(CachePaths, File)> {
    let paths = refresh_versioned_cache(data_dir, settings)?;
    let lock_file = open_fetched_lock(&paths.version_dir)?;
    match lock_file.try_lock() {
        Ok(()) => {
            cleanup_fetched_cache(&paths.fetched_dir, settings.max_cache_mib);
            #[cfg(not(unix))]
            let _ = lock_file.unlock();
            lock_file
                .lock_shared()
                .context("downgrade fetched cache lock to shared")?;
        }
        Err(fs::TryLockError::WouldBlock) => {
            lock_file
                .lock_shared()
                .context("acquire shared fetched cache lock")?;
        }
        Err(fs::TryLockError::Error(error)) => {
            return Err(error).context("lock fetched cache for startup cleanup");
        }
    }
    Ok((paths, lock_file))
}

fn open_fetched_lock(version_dir: &Path) -> Result<File> {
    let path = version_dir.join(FETCHED_LOCK_FILE);
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
        .with_context(|| format!("open fetched cache lock {}", path.display()))
}

pub use spatial_sdk::file_stamp;

/// Abstraction over `url_catalog` operations so tests can inject deterministic
/// offline implementations without touching external networks.
pub trait MediaBackend: Send + Sync + 'static {
    fn fetch_catalog(
        &self,
        catalog: &UrlCatalog,
        page_step: u32,
        options: &FetchOptions,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(FetchEvent),
    ) -> Result<FetchedCatalog, FetchError>;

    fn resolve_stream(
        &self,
        item: &FetchedItem,
        catalog_dir: &Path,
        options: &FetchOptions,
    ) -> Result<MediaStream, String>;

    fn save_media(
        &self,
        item: &FetchedItem,
        catalog_dir: &Path,
        destination: Option<&Path>,
        options: &FetchOptions,
        cancel: &AtomicBool,
    ) -> Result<PathBuf, String>;

    fn save_media_with_progress(
        &self,
        item: &FetchedItem,
        catalog_dir: &Path,
        destination: Option<&Path>,
        options: &FetchOptions,
        cancel: &AtomicBool,
        _progress: DownloadProgress,
    ) -> Result<PathBuf, String> {
        self.save_media(item, catalog_dir, destination, options, cancel)
    }

    fn saved_copy(&self, catalog_dir: &Path, source_url: &str) -> Option<PathBuf>;
}

/// Production backend backed by the `url_catalog` crate.
#[derive(Debug, Default, Clone, Copy)]
pub struct UrlCatalogBackend;

impl MediaBackend for UrlCatalogBackend {
    fn fetch_catalog(
        &self,
        catalog: &UrlCatalog,
        page_step: u32,
        options: &FetchOptions,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(FetchEvent),
    ) -> Result<FetchedCatalog, FetchError> {
        url_catalog::fetch_catalog_stepped(catalog, page_step, options, cancel, on_event)
    }

    fn resolve_stream(
        &self,
        item: &FetchedItem,
        catalog_dir: &Path,
        options: &FetchOptions,
    ) -> Result<MediaStream, String> {
        url_catalog::resolve_stream(item, catalog_dir, options)
    }

    fn save_media(
        &self,
        item: &FetchedItem,
        catalog_dir: &Path,
        destination: Option<&Path>,
        options: &FetchOptions,
        cancel: &AtomicBool,
    ) -> Result<PathBuf, String> {
        url_catalog::save_media(item, catalog_dir, destination, options, cancel)
    }

    fn save_media_with_progress(
        &self,
        item: &FetchedItem,
        catalog_dir: &Path,
        destination: Option<&Path>,
        options: &FetchOptions,
        cancel: &AtomicBool,
        progress: DownloadProgress,
    ) -> Result<PathBuf, String> {
        url_catalog::save_media_with_progress(
            item,
            catalog_dir,
            destination,
            options,
            cancel,
            Some(progress),
        )
    }

    fn saved_copy(&self, catalog_dir: &Path, source_url: &str) -> Option<PathBuf> {
        url_catalog::saved_copy(catalog_dir, source_url)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct FetchSidecar {
    path: String,
    mime: String,
    stamp: ContentStamp,
}

/// Downloads or copies a bounded local representation into `<data_dir>/cache/v1/fetched/`
/// for opt-in enrichers, returning no cookies or credentials.
#[allow(clippy::too_many_arguments)]
pub fn fetch_bounded_copy(
    backend: &dyn MediaBackend,
    item: &FetchedItem,
    catalog_dir: &Path,
    options: &FetchOptions,
    fetched_dir: &Path,
    role: RepresentationRole,
    requested_mime: &str,
    max_bytes: u64,
    cancel: &CancelToken,
) -> Result<MediaFetchResult> {
    cancel.check()?;
    fs::create_dir_all(fetched_dir)?;

    let origin_url = item
        .stream
        .as_ref()
        .map_or(item.media_url.as_str(), |stream| stream.url.as_str());
    let key = fetch_cache_key(origin_url, role, requested_mime);
    // Older indexes point to mutable files named by the request key.
    let sidecar_path = fetched_dir.join(format!("{key}.v2.meta.json"));

    if let Some(cached) = try_reuse_cached(&sidecar_path, fetched_dir, max_bytes) {
        let _ = OpenOptions::new()
            .write(true)
            .open(&sidecar_path)
            .and_then(|file| file.set_modified(SystemTime::now()));
        return Ok(cached);
    }

    // Prefer an already-local file when the item is not streamed or has a saved copy.
    let existing_local = if item.stream.is_none() && item.path.is_file() {
        Some(item.path.clone())
    } else {
        item.stream
            .as_ref()
            .and_then(|stream| backend.saved_copy(catalog_dir, &stream.url))
            .filter(|path| path.is_file())
    };

    let ((canonical, stamp), mime) = if let Some(local_path) = existing_local {
        let mime = if !requested_mime.is_empty() && requested_mime != "*/*" {
            requested_mime.to_owned()
        } else {
            mime_for_path(&local_path, item.media_kind)
        };
        let ext = extension_for_mime(&mime, Some(&local_path));
        let dest = copy_file_bounded(&local_path, fetched_dir, ext, max_bytes, cancel)?;
        (dest, mime)
    } else {
        let stream = backend
            .resolve_stream(item, catalog_dir, options)
            .map_err(|error| anyhow::anyhow!("resolve stream for media.fetch failed: {error}"))?;
        cancel.check()?;
        if stream.video.url.starts_with("http://") || stream.video.url.starts_with("https://") {
            download_http_bounded(
                &stream.video.url,
                &stream.video.http_headers,
                fetched_dir,
                requested_mime,
                item.media_kind,
                max_bytes,
                cancel,
            )?
        } else {
            let local_path = PathBuf::from(&stream.video.url);
            if !local_path.is_file() {
                bail!(
                    "resolved stream path does not exist: {}",
                    local_path.display()
                );
            }
            let mime = if !requested_mime.is_empty() && requested_mime != "*/*" {
                requested_mime.to_owned()
            } else {
                mime_for_path(&local_path, item.media_kind)
            };
            let ext = extension_for_mime(&mime, Some(&local_path));
            let dest = copy_file_bounded(&local_path, fetched_dir, ext, max_bytes, cancel)?;
            (dest, mime)
        }
    };

    let path_str = canonical.to_string_lossy().into_owned();

    // Persist sidecar metadata containing only local path, mime, and file stamp (no credentials).
    let sidecar = FetchSidecar {
        path: path_str.clone(),
        mime: mime.clone(),
        stamp: stamp.clone(),
    };
    let _ = publish_file(&sidecar_path, |file| {
        serde_json::to_writer(file, &sidecar)?;
        Ok(())
    });

    Ok(MediaFetchResult {
        path: path_str,
        mime,
        stamp: Some(stamp),
    })
}

fn fetch_cache_key(origin_url: &str, role: RepresentationRole, requested_mime: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(origin_url.as_bytes());
    hasher.update(b"\0");
    hasher.update(format!("{role:?}").as_bytes());
    hasher.update(b"\0");
    hasher.update(requested_mime.as_bytes());
    hex::encode(&hasher.finalize()[..16])
}

fn try_reuse_cached(
    sidecar_path: &Path,
    fetched_dir: &Path,
    max_bytes: u64,
) -> Option<MediaFetchResult> {
    let raw = fs::read_to_string(sidecar_path).ok()?;
    let sidecar: FetchSidecar = serde_json::from_str(&raw).ok()?;
    let cached_path = PathBuf::from(&sidecar.path);
    let canonical_dir = fetched_dir.canonicalize().ok()?;
    let canonical_file = cached_path.canonicalize().ok()?;
    if !canonical_file.starts_with(&canonical_dir) || !canonical_file.is_file() {
        return None;
    }
    let metadata = fs::metadata(&canonical_file).ok()?;
    if metadata.len() > max_bytes {
        return None;
    }
    let current_stamp = file_stamp(&canonical_file).ok()?;
    if current_stamp != sidecar.stamp {
        if !stamped_without_identity(&sidecar.stamp, &current_stamp) {
            return None;
        }
        // Keep a copy whose source may be gone, under the stamp it has now.
        let restamped = FetchSidecar {
            path: sidecar.path.clone(),
            mime: sidecar.mime.clone(),
            stamp: current_stamp.clone(),
        };
        let _ = publish_file(sidecar_path, |file| {
            serde_json::to_writer(file, &restamped)?;
            Ok(())
        });
    }
    Some(MediaFetchResult {
        path: canonical_file.to_string_lossy().into_owned(),
        mime: sidecar.mime,
        stamp: Some(current_stamp),
    })
}

/// Whether `recorded` is `current` as stamped before Windows stamps carried
/// the file's identity (#57): `dev` and `ino` 0, with the same size and
/// modification time. No file stamped since has both 0.
fn stamped_without_identity(recorded: &ContentStamp, current: &ContentStamp) -> bool {
    matches!(
        (recorded, current),
        (
            ContentStamp::File { dev: 0, ino: 0, size, mtime_ns },
            ContentStamp::File { size: current_size, mtime_ns: current_mtime_ns, .. },
        ) if size == current_size && mtime_ns == current_mtime_ns
    )
}

fn is_lower_hex(stem: &str, len: usize) -> bool {
    stem.len() == len
        && stem
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn read_sidecar_target(sidecar_path: &Path, canonical_dir: &Path) -> Option<PathBuf> {
    let raw = fs::read_to_string(sidecar_path).ok()?;
    let sidecar: FetchSidecar = serde_json::from_str(&raw).ok()?;
    let canonical_file = PathBuf::from(&sidecar.path).canonicalize().ok()?;
    canonical_file
        .starts_with(canonical_dir)
        .then_some(canonical_file)
}

/// Removes pre-v2 mutable request-keyed fetched files (`<32-hex>.meta.json` and
/// `<32-hex>.<ext>`) and unreferenced SHA-256 blobs (`<64-hex>.<ext>`) left
/// behind by earlier sessions. Kept out of the live fetch path so concurrent
/// callers holding distinct immutable blob paths are never unlinked underneath
/// them.
fn cleanup_fetched_cache(fetched_dir: &Path, max_cache_mib: u64) {
    let Ok(canonical_dir) = fetched_dir.canonicalize() else {
        return;
    };
    let Ok(entries) = fs::read_dir(fetched_dir) else {
        return;
    };
    let mut paths = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else {
            return;
        };
        paths.push(entry.path());
    }
    let mut referenced = HashMap::<PathBuf, Vec<&Path>>::new();
    let mut sidecars_complete = true;
    for path in &paths {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !name.ends_with(".v2.meta.json") {
            continue;
        }
        match read_sidecar_target(path, &canonical_dir) {
            Some(target) => {
                referenced.entry(target).or_default().push(path);
            }
            None => sidecars_complete = false,
        }
    }
    for path in &paths {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.ends_with(".v2.meta.json") {
            continue;
        }
        let is_legacy = name
            .strip_suffix(".meta.json")
            .is_some_and(|stem| is_lower_hex(stem, 32))
            || name
                .split_once('.')
                .is_some_and(|(stem, ext)| !ext.is_empty() && is_lower_hex(stem, 32));
        let is_orphaned_blob = sidecars_complete
            && name
                .split_once('.')
                .is_some_and(|(stem, ext)| !ext.is_empty() && is_lower_hex(stem, 64))
            && path
                .canonicalize()
                .ok()
                .is_some_and(|canonical| !referenced.contains_key(&canonical));
        if (is_legacy || is_orphaned_blob)
            && fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_file())
        {
            let _ = fs::remove_file(path);
        }
    }
    if max_cache_mib == 0 || !sidecars_complete {
        return;
    }
    let mut entries = Vec::new();
    let mut total = 0_u64;
    for (blob, sidecars) in referenced {
        let Some((stem, _)) = blob
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.split_once('.'))
        else {
            continue;
        };
        if !is_lower_hex(stem, 64) {
            continue;
        }
        let Ok(metadata) = fs::symlink_metadata(&blob) else {
            continue;
        };
        if !metadata.is_file() {
            continue;
        }
        let mut size = metadata.len();
        let mut last_used = metadata.modified().unwrap_or(UNIX_EPOCH);
        for sidecar in &sidecars {
            if let Ok(metadata) = fs::symlink_metadata(sidecar) {
                size = size.saturating_add(metadata.len());
                last_used = last_used.max(metadata.modified().unwrap_or(UNIX_EPOCH));
            }
        }
        total = total.saturating_add(size);
        entries.push((last_used, blob, sidecars, size));
    }
    entries.sort_unstable();
    let limit = max_cache_mib.saturating_mul(1024 * 1024);
    for (_, blob, sidecars, size) in entries {
        if total <= limit {
            break;
        }
        if fs::remove_file(blob).is_ok() {
            total = total.saturating_sub(size);
            for sidecar in sidecars {
                let _ = fs::remove_file(sidecar);
            }
        }
    }
}

fn copy_file_bounded(
    source_path: &Path,
    fetched_dir: &Path,
    ext: &str,
    max_bytes: u64,
    cancel: &CancelToken,
) -> Result<(PathBuf, ContentStamp)> {
    let metadata = fs::metadata(source_path)
        .with_context(|| format!("stat source file {}", source_path.display()))?;
    if metadata.len() > max_bytes {
        bail!(
            "media size ({} bytes) exceeds max_fetch_bytes limit ({max_bytes} bytes)",
            metadata.len()
        );
    }
    let mut reader = File::open(source_path)?;
    stream_to_immutable_file(&mut reader, fetched_dir, ext, max_bytes, cancel)
}

fn shared_fetch_client() -> Result<Client> {
    static CLIENT: Mutex<Option<Client>> = Mutex::new(None);
    let mut guard = CLIENT.lock().unwrap_or_else(|poison| poison.into_inner());
    if let Some(client) = guard.as_ref() {
        return Ok(client.clone());
    }
    let client = Client::builder()
        .timeout(FETCH_TIMEOUT)
        .build()
        .context("build HTTP client for media.fetch")?;
    *guard = Some(client.clone());
    Ok(client)
}

fn download_http_bounded(
    url: &str,
    http_headers: &[(String, String)],
    fetched_dir: &Path,
    requested_mime: &str,
    media_kind: MediaKind,
    max_bytes: u64,
    cancel: &CancelToken,
) -> Result<((PathBuf, ContentStamp), String)> {
    let client = shared_fetch_client()?;
    let mut request = client.get(url);
    for (name, value) in http_headers {
        if let (Ok(header_name), Ok(header_value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            request = request.header(header_name, header_value);
        }
    }
    let mut response = request
        .send()
        .with_context(|| format!("fetch media from {url}"))?
        .error_for_status()
        .with_context(|| format!("HTTP error fetching media from {url}"))?;

    if let Some(len) = response
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
    {
        if len > max_bytes {
            bail!(
                "media Content-Length ({len} bytes) exceeds max_fetch_bytes limit ({max_bytes} bytes)"
            );
        }
    }

    let response_mime = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(str::trim)
        .filter(|value| !value.is_empty() && *value != "application/octet-stream")
        .map(str::to_ascii_lowercase);

    let mime = response_mime
        .or_else(|| {
            (!requested_mime.is_empty() && requested_mime != "*/*")
                .then(|| requested_mime.to_ascii_lowercase())
        })
        .unwrap_or_else(|| default_mime_for_kind(media_kind).to_owned());

    let url_path_hint = reqwest::Url::parse(url)
        .ok()
        .map(|parsed| PathBuf::from(parsed.path()));
    let ext = extension_for_mime(&mime, url_path_hint.as_deref());
    let dest = stream_to_immutable_file(&mut response, fetched_dir, ext, max_bytes, cancel)?;
    Ok((dest, mime))
}

struct DigestLockEntry {
    key: PathBuf,
    mutex: Arc<Mutex<()>>,
}

impl DigestLockEntry {
    fn acquire(key: PathBuf) -> Self {
        let mut map = digest_locks()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mutex = map
            .entry(key.clone())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        Self { key, mutex }
    }
}

impl Drop for DigestLockEntry {
    fn drop(&mut self) {
        let mut map = digest_locks()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if map
            .get(&self.key)
            .is_some_and(|entry| Arc::ptr_eq(entry, &self.mutex) && Arc::strong_count(entry) == 2)
        {
            map.remove(&self.key);
        }
    }
}

fn digest_locks() -> &'static Mutex<HashMap<PathBuf, Arc<Mutex<()>>>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stream_to_immutable_file(
    reader: &mut impl Read,
    fetched_dir: &Path,
    ext: &str,
    max_bytes: u64,
    cancel: &CancelToken,
) -> Result<(PathBuf, ContentStamp)> {
    let mut staging = NamedTempFile::new_in(fetched_dir)?;
    let mut digest = Sha256::new();
    let mut buf = [0u8; FETCH_CHUNK_BYTES];
    let mut remaining = max_bytes;
    let mut written: u64 = 0;
    loop {
        cancel.check()?;
        let read = reader.read(&mut buf)?;
        if read == 0 {
            break;
        }
        remaining = remaining.checked_sub(read as u64).with_context(|| {
            format!("media stream exceeded max_fetch_bytes limit ({max_bytes} bytes)")
        })?;
        staging.write_all(&buf[..read])?;
        digest.update(&buf[..read]);
        written += read as u64;
    }
    staging.as_file().sync_all()?;
    let expected_digest: [u8; 32] = digest.finalize().into();
    let file_name = format!("{}.{ext}", hex::encode(expected_digest));
    let dest = fetched_dir.join(&file_name);
    match staging.persist_noclobber(&dest) {
        Ok(_) => {
            let canonical = dest.canonicalize().unwrap_or(dest);
            let stamp = file_stamp(&canonical)?;
            Ok((canonical, stamp))
        }
        Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {
            let lock_key = fetched_dir
                .canonicalize()
                .unwrap_or_else(|_| fetched_dir.to_path_buf())
                .join(&file_name);
            let entry = DigestLockEntry::acquire(lock_key);
            let _thread_guard = entry
                .mutex
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            #[cfg(unix)]
            let _dir_lock = {
                let dir = File::open(fetched_dir).with_context(|| {
                    format!("open {} for blob repair lock", fetched_dir.display())
                })?;
                dir.lock()
                    .with_context(|| format!("lock {} for blob repair", fetched_dir.display()))?;
                dir
            };
            if !file_matches_digest(&dest, written, &expected_digest) {
                error
                    .file
                    .persist(&dest)
                    .map_err(|persist_err| persist_err.error)
                    .with_context(|| format!("Repair {}", dest.display()))?;
            }
            let canonical = dest.canonicalize().unwrap_or(dest);
            let stamp = file_stamp(&canonical)?;
            Ok((canonical, stamp))
        }
        Err(error) => Err(error.error).with_context(|| format!("Publish {}", dest.display())),
    }
}

fn file_matches_digest(path: &Path, expected_len: u64, expected_digest: &[u8; 32]) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.file_type().is_file() || meta.len() != expected_len {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut hasher = Sha256::new();
    let mut buf = [0u8; FETCH_CHUNK_BYTES];
    let mut total: u64 = 0;
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(read) => {
                total += read as u64;
                if total > expected_len {
                    return false;
                }
                hasher.update(&buf[..read]);
            }
            Err(_) => return false,
        }
    }
    total == expected_len && hasher.finalize().as_slice() == expected_digest
}

pub(crate) fn publish_file(dest: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let parent = dest
        .parent()
        .context("Cache file has no parent directory")?;
    let mut staging = NamedTempFile::new_in(parent)?;
    write(staging.as_file_mut())?;
    staging.as_file().sync_all()?;
    staging
        .persist(dest)
        .with_context(|| format!("Publish {}", dest.display()))?;
    Ok(())
}

pub fn default_mime_for_kind(kind: MediaKind) -> &'static str {
    match kind {
        MediaKind::Image => "image/jpeg",
        MediaKind::Video => "video/mp4",
    }
}

pub fn mime_for_path(path: &Path, fallback_kind: MediaKind) -> String {
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase);
    let detected = match ext.as_deref() {
        Some("jpg" | "jpeg") => Some("image/jpeg"),
        Some("png") => Some("image/png"),
        Some("webp") => Some("image/webp"),
        Some("gif") => Some("image/gif"),
        Some("bmp") => Some("image/bmp"),
        Some("avif") => Some("image/avif"),
        Some("mp4" | "m4v") => Some("video/mp4"),
        Some("webm") => Some("video/webm"),
        Some("mkv") => Some("video/x-matroska"),
        Some("mov") => Some("video/quicktime"),
        Some("ogv") => Some("video/ogg"),
        _ => None,
    };
    detected
        .unwrap_or_else(|| default_mime_for_kind(fallback_kind))
        .to_owned()
}

fn extension_for_mime(mime: &str, hint_path: Option<&Path>) -> &'static str {
    match mime.to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" => "jpg",
        "image/png" => "png",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/bmp" => "bmp",
        "image/avif" => "avif",
        "video/mp4" | "video/x-m4v" => "mp4",
        "video/webm" => "webm",
        "video/x-matroska" => "mkv",
        "video/quicktime" => "mov",
        _ => match hint_path
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("jpg" | "jpeg") => "jpg",
            Some("png") => "png",
            Some("webp") => "webp",
            Some("gif") => "gif",
            Some("mp4" | "m4v") => "mp4",
            Some("webm") => "webm",
            Some("mkv") => "mkv",
            Some("mov") => "mov",
            _ => "bin",
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn an_oversized_fetch_does_not_remove_another_fetchs_staging_file() {
        struct PausedReader<'a> {
            started: Option<mpsc::Sender<()>>,
            resume: mpsc::Receiver<()>,
            bytes: Cursor<&'a [u8]>,
        }

        impl Read for PausedReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if let Some(started) = self.started.take() {
                    started.send(()).unwrap();
                    self.resume.recv_timeout(Duration::from_secs(5)).unwrap();
                }
                self.bytes.read(buf)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (started, ready) = mpsc::channel();
        let (resume, pause) = mpsc::channel();
        let bytes = b"video-ok";
        let (dest, _stamp) = thread::scope(|scope| {
            let good = scope.spawn(|| {
                stream_to_immutable_file(
                    &mut PausedReader {
                        started: Some(started),
                        resume: pause,
                        bytes: Cursor::new(bytes),
                    },
                    dir.path(),
                    "mp4",
                    bytes.len() as u64,
                    &CancelToken::default(),
                )
            });
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
            let too_large = stream_to_immutable_file(
                &mut Cursor::new(b"video-too-long"),
                dir.path(),
                "mp4",
                bytes.len() as u64,
                &CancelToken::default(),
            );
            resume.send(()).unwrap();
            assert!(too_large
                .unwrap_err()
                .to_string()
                .contains("max_fetch_bytes"));
            good.join().unwrap().unwrap()
        });
        assert_eq!(fs::read(dest).unwrap(), bytes);
        assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    }

    struct LocalStubBackend;

    impl MediaBackend for LocalStubBackend {
        fn fetch_catalog(
            &self,
            _: &UrlCatalog,
            _: u32,
            _: &FetchOptions,
            _: &AtomicBool,
            _: &mut dyn FnMut(FetchEvent),
        ) -> Result<FetchedCatalog, FetchError> {
            unreachable!()
        }

        fn resolve_stream(
            &self,
            _: &FetchedItem,
            _: &Path,
            _: &FetchOptions,
        ) -> Result<MediaStream, String> {
            unreachable!()
        }

        fn save_media(
            &self,
            _: &FetchedItem,
            _: &Path,
            _: Option<&Path>,
            _: &FetchOptions,
            _: &AtomicBool,
        ) -> Result<PathBuf, String> {
            unreachable!()
        }

        fn saved_copy(&self, _: &Path, _: &str) -> Option<PathBuf> {
            None
        }
    }

    fn local_item(url: &str, path: PathBuf) -> FetchedItem {
        FetchedItem {
            path,
            media_kind: MediaKind::Video,
            media_url: url.to_owned(),
            page_url: "https://example.com/gallery".to_owned(),
            links_to: None,
            stream: None,
            hierarchy: url_catalog::UrlHierarchy {
                catalog: "example.com/gallery".to_owned(),
                page: "start".to_owned(),
                linked_page: "/gallery".to_owned(),
            },
            page_number: None,
        }
    }

    /// #57: a copy fetched before Windows stamps carried the file's
    /// identity is kept and restamped; one whose size changed is not.
    #[test]
    fn a_copy_stamped_without_identity_is_reused_and_restamped() {
        let dir = tempfile::tempdir().unwrap();
        let fetched = dir.path().join("fetched");
        fs::create_dir(&fetched).unwrap();
        let blob = fetched.join("blob.mp4");
        fs::write(&blob, [0xAB_u8; 128]).unwrap();
        let blob = blob.canonicalize().unwrap();
        let current = file_stamp(&blob).unwrap();
        let ContentStamp::File { size, mtime_ns, .. } = current else {
            panic!("a local file has a file stamp")
        };
        let sidecar_path = fetched.join("key.v2.meta.json");
        let write_sidecar = |size| {
            let sidecar = FetchSidecar {
                path: blob.to_string_lossy().into_owned(),
                mime: "video/mp4".into(),
                stamp: ContentStamp::File {
                    dev: 0,
                    ino: 0,
                    size,
                    mtime_ns,
                },
            };
            fs::write(&sidecar_path, serde_json::to_vec(&sidecar).unwrap()).unwrap();
        };

        write_sidecar(size + 1);
        assert!(try_reuse_cached(&sidecar_path, &fetched, 1024).is_none());

        write_sidecar(size);
        let reused = try_reuse_cached(&sidecar_path, &fetched, 1024).unwrap();
        assert_eq!(reused.stamp.as_ref(), Some(&current));
        let restamped: FetchSidecar =
            serde_json::from_slice(&fs::read(&sidecar_path).unwrap()).unwrap();
        assert_eq!(restamped.stamp, current);
    }

    #[test]
    fn refetch_repairs_damaged_blob_at_matching_digest_path() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source.mp4");
        let fetched = dir.path().join("fetched");
        let payload = vec![0xAB_u8; 128];
        fs::write(&source, &payload).unwrap();
        let item = local_item("https://example.com/video.mp4", source);

        let first = fetch_bounded_copy(
            &LocalStubBackend,
            &item,
            dir.path(),
            &FetchOptions::new(dir.path()),
            &fetched,
            RepresentationRole::Primary,
            "video/mp4",
            1024,
            &CancelToken::default(),
        )
        .unwrap();
        let blob_path = PathBuf::from(&first.path);
        assert_eq!(fs::read(&blob_path).unwrap(), payload);

        // Corrupt/truncate the immutable blob in place so its stamp changes.
        fs::write(&blob_path, &payload[..16]).unwrap();
        assert_eq!(fs::metadata(&blob_path).unwrap().len(), 16);

        let repaired = fetch_bounded_copy(
            &LocalStubBackend,
            &item,
            dir.path(),
            &FetchOptions::new(dir.path()),
            &fetched,
            RepresentationRole::Primary,
            "video/mp4",
            1024,
            &CancelToken::default(),
        )
        .unwrap();
        assert_eq!(repaired.path, first.path);
        assert_eq!(fs::read(&blob_path).unwrap(), payload);
        assert_eq!(repaired.stamp, Some(file_stamp(&blob_path).unwrap()));
    }

    #[test]
    fn rewriting_sidecar_prunes_unreferenced_blob_and_keeps_shared_blob() {
        let dir = tempfile::tempdir().unwrap();
        let source_a = dir.path().join("a.mp4");
        let source_b = dir.path().join("b.mp4");
        let fetched = dir.path().join("fetched");
        fs::write(&source_a, b"shared-payload-v1").unwrap();
        fs::write(&source_b, b"shared-payload-v1").unwrap();

        let item_one = local_item("https://example.com/one.mp4", source_a.clone());
        let item_two = local_item("https://example.com/two.mp4", source_b.clone());
        let first_one = fetch_bounded_copy(
            &LocalStubBackend,
            &item_one,
            dir.path(),
            &FetchOptions::new(dir.path()),
            &fetched,
            RepresentationRole::Primary,
            "video/mp4",
            1024,
            &CancelToken::default(),
        )
        .unwrap();
        let first_two = fetch_bounded_copy(
            &LocalStubBackend,
            &item_two,
            dir.path(),
            &FetchOptions::new(dir.path()),
            &fetched,
            RepresentationRole::Primary,
            "video/mp4",
            1024,
            &CancelToken::default(),
        )
        .unwrap();
        let blob_v1 = PathBuf::from(&first_one.path);
        assert_eq!(first_one.path, first_two.path);
        assert!(blob_v1.is_file());

        // Replace source content and force refetch with a tighter byte limit
        // smaller than the 17-byte v1 blob so both sidecars rewrite to v2.
        fs::write(&source_a, b"small-v2").unwrap();
        fs::write(&source_b, b"small-v2").unwrap();
        let second_one = fetch_bounded_copy(
            &LocalStubBackend,
            &item_one,
            dir.path(),
            &FetchOptions::new(dir.path()),
            &fetched,
            RepresentationRole::Primary,
            "video/mp4",
            10,
            &CancelToken::default(),
        )
        .unwrap();
        let blob_v2 = PathBuf::from(&second_one.path);
        assert_ne!(blob_v1, blob_v2);
        // Live refetches keep prior blobs for in-flight readers; startup cleanup
        // preserves blobs still referenced by another sidecar and removes orphans.
        cleanup_fetched_cache(&fetched, 0);
        assert!(blob_v1.is_file(), "blob still referenced by second sidecar");

        let second_two = fetch_bounded_copy(
            &LocalStubBackend,
            &item_two,
            dir.path(),
            &FetchOptions::new(dir.path()),
            &fetched,
            RepresentationRole::Primary,
            "video/mp4",
            10,
            &CancelToken::default(),
        )
        .unwrap();
        assert_eq!(second_two.path, second_one.path);
        assert!(blob_v1.is_file(), "live fetch does not unlink prior blob");
        cleanup_fetched_cache(&fetched, 0);
        assert!(
            !blob_v1.exists(),
            "unreferenced previous blob pruned on startup cleanup"
        );
        assert!(blob_v2.is_file());
    }

    #[test]
    fn ensure_versioned_cache_cleans_legacy_fetched_files_and_orphan_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let fetched = dir
            .path()
            .join("cache")
            .join(CACHE_VERSION_DIR)
            .join("fetched");
        fs::create_dir_all(&fetched).unwrap();
        let legacy_key = "0123456789abcdef0123456789abcdef";
        let sha_live = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let sha_orphan = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
        let legacy_meta = fetched.join(format!("{legacy_key}.meta.json"));
        let legacy_blob = fetched.join(format!("{legacy_key}.jpg"));
        let v2_meta = fetched.join(format!("{legacy_key}.v2.meta.json"));
        let v2_blob = fetched.join(format!("{sha_live}.jpg"));
        let orphan_blob = fetched.join(format!("{sha_orphan}.jpg"));
        for path in [&legacy_meta, &legacy_blob, &v2_blob, &orphan_blob] {
            fs::write(path, b"x").unwrap();
        }
        let sidecar = FetchSidecar {
            path: v2_blob
                .canonicalize()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            mime: "image/jpeg".to_owned(),
            stamp: file_stamp(&v2_blob).unwrap(),
        };
        fs::write(&v2_meta, serde_json::to_vec(&sidecar).unwrap()).unwrap();

        ensure_versioned_cache(dir.path(), &PluginSettings::default()).unwrap();
        assert!(!legacy_meta.exists());
        assert!(!legacy_blob.exists());
        assert!(!orphan_blob.exists());
        assert!(v2_meta.is_file());
        assert!(v2_blob.is_file());
    }

    #[test]
    fn concurrent_repairs_of_damaged_blob_return_identical_stamp() {
        use std::sync::Barrier;

        let dir = tempfile::tempdir().unwrap();
        let payload = vec![0xCD_u8; 256];
        let (initial_path, _) = stream_to_immutable_file(
            &mut Cursor::new(&payload),
            dir.path(),
            "mp4",
            1024,
            &CancelToken::default(),
        )
        .unwrap();
        // Damage the existing blob in place.
        fs::write(&initial_path, &payload[..16]).unwrap();

        let workers = 6;
        let barrier = Barrier::new(workers);
        let outcomes: Vec<(PathBuf, ContentStamp)> = thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        stream_to_immutable_file(
                            &mut Cursor::new(&payload),
                            dir.path(),
                            "mp4",
                            1024,
                            &CancelToken::default(),
                        )
                        .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let final_stamp = file_stamp(&initial_path).unwrap();
        assert_eq!(fs::read(&initial_path).unwrap(), payload);
        for (path, stamp) in outcomes {
            assert_eq!(path, initial_path);
            assert_eq!(stamp, final_stamp);
        }
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn startup_budget_evicts_least_recently_used_unlocked_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let mut settings = PluginSettings {
            max_cache_mib: 0,
            ..PluginSettings::default()
        };
        let paths = refresh_versioned_cache(dir.path(), &settings).unwrap();
        let put = |name: char, timestamp| {
            let blob = paths
                .fetched_dir
                .join(format!("{}.mp4", name.to_string().repeat(64)));
            let file = File::create(&blob).unwrap();
            file.set_len(650 * 1024).unwrap();
            file.set_modified(timestamp).unwrap();
            let sidecar = paths.fetched_dir.join(format!("{name}.v2.meta.json"));
            fs::write(
                &sidecar,
                serde_json::to_vec(&FetchSidecar {
                    path: blob.to_string_lossy().into_owned(),
                    mime: "video/mp4".into(),
                    stamp: file_stamp(&blob).unwrap(),
                })
                .unwrap(),
            )
            .unwrap();
            OpenOptions::new()
                .write(true)
                .open(&sidecar)
                .unwrap()
                .set_modified(timestamp)
                .unwrap();
            (blob, sidecar)
        };
        let (old, old_sidecar) = put('a', UNIX_EPOCH + Duration::from_secs(1));
        let (recent, recent_sidecar) = put('b', UNIX_EPOCH + Duration::from_secs(2));
        ensure_versioned_cache(dir.path(), &settings).unwrap();
        assert!(old.exists() && recent.exists());
        let active = open_fetched_lock(&paths.version_dir).unwrap();
        active.lock_shared().unwrap();
        settings.max_cache_mib = 1;
        ensure_versioned_cache(dir.path(), &settings).unwrap();
        assert!(old.exists() && recent.exists());
        drop(active);
        ensure_versioned_cache(dir.path(), &settings).unwrap();
        assert!(!old.exists() && !old_sidecar.exists());
        assert!(recent.exists() && recent_sidecar.exists());
    }

    #[test]
    fn media_fetch_reuses_http_keepalive_connection() {
        use std::io::{BufRead, BufReader};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let accepts = Arc::new(AtomicUsize::new(0));
        let accepts_server = Arc::clone(&accepts);

        let server = std::thread::spawn(move || {
            let mut served = 0usize;
            while served < 2 {
                let (stream, _) = listener.accept().unwrap();
                accepts_server.fetch_add(1, Ordering::SeqCst);
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut writer = stream;
                while served < 2 {
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        break;
                    }
                    loop {
                        let mut header = String::new();
                        let n = reader.read_line(&mut header).unwrap_or(0);
                        if n == 0 || header == "\r\n" || header == "\n" {
                            break;
                        }
                    }
                    let body = format!("img-{served}");
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    writer.write_all(resp.as_bytes()).unwrap();
                    writer.flush().unwrap();
                    served += 1;
                }
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let cancel = CancelToken::default();
        for idx in 0..2 {
            let url = format!("http://{addr}/item-{idx}.png");
            let ((path, _), mime) = download_http_bounded(
                &url,
                &[],
                dir.path(),
                "image/png",
                MediaKind::Image,
                1024,
                &cancel,
            )
            .unwrap();
            assert_eq!(mime, "image/png");
            assert_eq!(fs::read(&path).unwrap(), format!("img-{idx}").as_bytes());
        }
        server.join().unwrap();
        assert_eq!(
            accepts.load(Ordering::SeqCst),
            1,
            "consecutive media fetches should reuse one pooled keep-alive TCP connection"
        );
    }
}
