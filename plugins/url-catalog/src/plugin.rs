use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use reqwest::Url;
use sha2::{Digest, Sha256};
use spatial_api::{
    ActionJobState, MediaDownload, MediaStream, OpenSourcesMode, PointStatus, SourceSchema,
    TypedEffect, UrlCatalog,
};
use spatial_plugin_protocol::content::ActionUpdate;
use spatial_plugin_protocol::{
    ActionCancelParams, ActionExecuteParams, ActionExecuteResult, ActionListResult,
    ActionStateParams, ContentStamp, FacetValue, ItemKey, MediaDownloadParams, MediaFetchParams,
    MediaFetchResult, MediaResolveStreamParams, PluginConfigureParams, PluginHealthResult,
    Representation, RepresentationAccess, RepresentationRole, RpcError, SourceIngestParams,
    SourceItem, SourceItemsBatchParams, SourceValidateParams, SourceValidateResult,
};
use spatial_sdk::{
    ActionHandler, CancelToken, PluginContext, PluginLifecycle, RpcFailure, SourceHandler,
};
use url_catalog::{FetchError, FetchEvent, FetchOptions, FetchedCatalog, FetchedItem, MediaKind};

use crate::actions::{
    action_descriptors, cancelled_state, compute_linked_page_entries, BeginDownload,
    DownloadTracker, ACTION_COPY_SOURCE_URL, ACTION_DOWNLOAD, ACTION_OPEN_LINKED_PAGE,
    ACTION_OPEN_SOURCE_URL, CAP_DOWNLOADED, CAP_HAS_LINKED_PAGE, CAP_HAS_SOURCE_URL, CAP_ORIGIN,
    CAP_STREAMABLE,
};
use crate::lock_file::LockFile;
use crate::media::{
    default_mime_for_kind, fetch_bounded_copy, file_stamp, init_cache_for_worker, legacy_cache_dir,
    mime_for_path, refresh_versioned_cache, CachePaths, MediaBackend, UrlCatalogBackend,
    CACHE_VERSION,
};
use crate::schema::{
    parse_catalog_entry, require_http_url, source_schema, validate_source_config,
    ParsedCatalogEntry, PluginSettings, PLUGIN_ID,
};

pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");
const INGEST_BATCH_SIZE: usize = 16;
const INGEST_FLUSH_INTERVAL: Duration = Duration::from_millis(1800);
const CANCEL_BRIDGE_POLL: Duration = Duration::from_millis(20);

#[derive(Clone)]
struct HandleRecord {
    ingest_id: u64,
    item_key: ItemKey,
    item: FetchedItem,
    catalog_dir: PathBuf,
    fetch_options: FetchOptions,
}

#[derive(Clone)]
struct ItemRecord {
    ingest_id: u64,
    item_key: ItemKey,
    source_url: String,
    links_to: Option<String>,
    item: FetchedItem,
    catalog_dir: PathBuf,
    fetch_options: FetchOptions,
}

#[derive(Default)]
struct IngestRegistry {
    scopes: BTreeMap<u64, IngestScope>,
}

#[derive(Default)]
struct IngestScope {
    handles: HashMap<String, HandleRecord>,
    items: HashMap<ItemKey, ItemRecord>,
}

impl IngestRegistry {
    fn lookup_handle(&self, handle: &str) -> Option<&HandleRecord> {
        let (ingest, _) = handle.strip_prefix('i')?.split_once("-h")?;
        self.scopes.get(&ingest.parse().ok()?)?.handles.get(handle)
    }

    fn lookup_item(&self, item_key: &ItemKey, ingest_id: Option<u64>) -> Option<&ItemRecord> {
        if let Some(ingest_id) = ingest_id {
            self.scopes.get(&ingest_id)?.items.get(item_key)
        } else {
            self.scopes
                .values()
                .rev()
                .find_map(|scope| scope.items.get(item_key))
        }
    }

    fn record(&mut self, ingest_id: u64, handle: Option<(String, HandleRecord)>, item: ItemRecord) {
        if let Some(scope) = self.scopes.get_mut(&ingest_id) {
            if let Some((handle, record)) = handle {
                scope.handles.insert(handle, record);
            }
            scope.items.insert(item.item_key.clone(), item);
        }
    }
}

fn download_scope(ingest_id: u64) -> String {
    format!("ingest-{ingest_id}:")
}

fn download_key(ingest_id: u64, key: &ItemKey) -> ItemKey {
    ItemKey::parse(format!("{}{key}", download_scope(ingest_id))).expect("scoped download key")
}

struct CachedInit {
    data_dir: PathBuf,
    fingerprint: String,
    paths: CachePaths,
    _shared_lock: LockFile,
}

struct Inner {
    backend: Arc<dyn MediaBackend>,
    settings: RwLock<PluginSettings>,
    registry: RwLock<IngestRegistry>,
    downloads: Arc<DownloadTracker>,
    handle_seq: AtomicU64,
    cache_initialized: Mutex<Option<CachedInit>>,
}

/// Bundled `builtin:url-catalog` source and action plugin.
#[derive(Clone)]
pub struct UrlCatalogPlugin {
    inner: Arc<Inner>,
}

impl Default for UrlCatalogPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl UrlCatalogPlugin {
    pub fn new() -> Self {
        Self::with_backend(Arc::new(UrlCatalogBackend))
    }

    pub fn with_backend(backend: Arc<dyn MediaBackend>) -> Self {
        Self {
            inner: Arc::new(Inner {
                backend,
                settings: RwLock::new(PluginSettings::default()),
                registry: RwLock::new(IngestRegistry::default()),
                downloads: Arc::new(DownloadTracker::default()),
                handle_seq: AtomicU64::new(1),
                cache_initialized: Mutex::new(None),
            }),
        }
    }

    /// Returns a snapshot of the current plugin settings.
    pub fn settings(&self) -> PluginSettings {
        self.inner
            .settings
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Returns the tracked download state for an item, verifying on-disk presence.
    pub fn download_state(&self, item_key: &ItemKey) -> Option<ActionJobState> {
        let record = self.lookup_item(item_key, None).ok()?;
        let existing_saved = self.saved_copy(&record);
        self.with_download_scope(record.ingest_id, |tracker| {
            tracker.state_for(&download_key(record.ingest_id, item_key), existing_saved)
        })
        .flatten()
    }

    /// Initializes the cache with current settings before the worker uses it.
    pub fn prepare_cache_dir(&self, data_dir: &Path) -> Result<CachePaths> {
        let settings = self.settings();
        let fingerprint = settings.fingerprint();
        let mut init = self
            .inner
            .cache_initialized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = init.as_mut() {
            if cached.data_dir == data_dir {
                if cached.fingerprint != fingerprint {
                    cached.paths = refresh_versioned_cache(data_dir, &settings)?;
                    cached.fingerprint = fingerprint;
                }
                return Ok(cached.paths.clone());
            }
        }
        let (paths, shared_lock) = init_cache_for_worker(data_dir, &settings)?;
        *init = Some(CachedInit {
            data_dir: data_dir.to_path_buf(),
            fingerprint,
            paths: paths.clone(),
            _shared_lock: shared_lock,
        });
        Ok(paths)
    }

    fn ensure_cache(&self, ctx: &PluginContext) -> Result<CachePaths> {
        let data_dir = ctx.data_dir();
        if data_dir.as_os_str().is_empty() {
            return Err(invalid_params("plugin data_dir is not configured"));
        }
        self.prepare_cache_dir(data_dir)
    }

    fn lookup_handle(&self, item_key: &ItemKey, handle: &str) -> Result<HandleRecord> {
        let registry = self
            .inner
            .registry
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(record) = registry.lookup_handle(handle) else {
            return Err(invalid_params(format!(
                "unknown or stale stream handle `{handle}`"
            )));
        };
        if &record.item_key != item_key {
            return Err(invalid_params(format!(
                "stream handle `{handle}` does not match item `{item_key}`"
            )));
        }
        Ok(record.clone())
    }

    fn lookup_item(&self, item_key: &ItemKey, ingest_id: Option<u64>) -> Result<ItemRecord> {
        let registry = self
            .inner
            .registry
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry
            .lookup_item(item_key, ingest_id)
            .cloned()
            .ok_or_else(|| invalid_params(format!("unknown item `{item_key}`")))
    }

    fn with_download_scope<T>(
        &self,
        ingest_id: u64,
        use_tracker: impl FnOnce(&DownloadTracker) -> T,
    ) -> Option<T> {
        let registry = self
            .inner
            .registry
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry
            .scopes
            .contains_key(&ingest_id)
            .then(|| use_tracker(&self.inner.downloads))
    }

    fn saved_copy(&self, record: &ItemRecord) -> Option<PathBuf> {
        let stream = record.item.stream.as_ref()?;
        self.inner
            .backend
            .saved_copy(&record.catalog_dir, &stream.url)
    }

    fn next_handle(&self, ingest_id: u64) -> String {
        let seq = self.inner.handle_seq.fetch_add(1, Ordering::Relaxed);
        format!("i{ingest_id}-h{seq}")
    }

    fn build_source_item(
        &self,
        ingest_id: u64,
        alias: &str,
        catalog_hash: &str,
        catalog_dir: &Path,
        fetch_options: &FetchOptions,
        item: &FetchedItem,
    ) -> (SourceItem, Option<(String, HandleRecord)>, ItemRecord) {
        let item_key = stable_item_key(catalog_hash, item);
        let source_url = item
            .stream
            .as_ref()
            .map_or_else(|| item.media_url.clone(), |stream| stream.url.clone());

        let has_saved_copy = item
            .stream
            .as_ref()
            .and_then(|stream| self.inner.backend.saved_copy(catalog_dir, &stream.url))
            .is_some_and(|path| path.is_file());
        let is_downloaded = has_saved_copy || (item.stream.is_none() && item.path.is_file()) || {
            self.inner
                .downloads
                .state_for(&download_key(ingest_id, &item_key), None)
                .is_some_and(|state| state.status == spatial_api::ActionJobStatus::Completed)
        };

        let mut representations = Vec::new();
        let mut handle_entry = None;
        let mut known_width = item.stream.as_ref().and_then(|s| s.width);
        let mut known_height = item.stream.as_ref().and_then(|s| s.height);
        let known_duration = item.stream.as_ref().and_then(|s| s.duration_seconds);

        if let Some(stream) = &item.stream {
            let handle = self.next_handle(ingest_id);
            let stream_mime = stream_mime_for_url(&stream.url);
            let stream_version = hex::encode(&Sha256::digest(stream.url.as_bytes())[..8]);
            representations.push(Representation {
                role: RepresentationRole::Primary,
                mime: stream_mime,
                access: RepresentationAccess::PluginStream {
                    handle: handle.clone(),
                },
                stamp: Some(ContentStamp::Stream {
                    version: stream_version,
                }),
                width: stream.width,
                height: stream.height,
                duration_seconds: stream.duration_seconds,
            });
            handle_entry = Some((
                handle,
                HandleRecord {
                    ingest_id,
                    item_key: item_key.clone(),
                    item: item.clone(),
                    catalog_dir: catalog_dir.to_path_buf(),
                    fetch_options: fetch_options.clone(),
                },
            ));

            // Emit thumbnail only when it actually exists on disk; when thumbnail
            // download fails, omit it and rely on `face_label` + `PluginStream`.
            if !item.path.as_os_str().is_empty() && item.path.is_file() {
                let thumb_path = item
                    .path
                    .canonicalize()
                    .unwrap_or_else(|_| item.path.clone());
                let (tw, th) = probe_image_dimensions(&thumb_path);
                if known_width.is_none() {
                    known_width = tw;
                }
                if known_height.is_none() {
                    known_height = th;
                }
                representations.push(Representation {
                    role: RepresentationRole::Thumbnail,
                    mime: mime_for_path(&thumb_path, MediaKind::Image),
                    access: RepresentationAccess::FilePath {
                        path: thumb_path.to_string_lossy().into_owned(),
                    },
                    stamp: file_stamp(&thumb_path).ok(),
                    width: tw,
                    height: th,
                    duration_seconds: None,
                });
            }
        } else if !item.path.as_os_str().is_empty() && item.path.is_file() {
            let local_path = item
                .path
                .canonicalize()
                .unwrap_or_else(|_| item.path.clone());
            let (w, h) = if item.media_kind == MediaKind::Image {
                probe_image_dimensions(&local_path)
            } else {
                (None, None)
            };
            known_width = w;
            known_height = h;
            let handle = self.next_handle(ingest_id);
            representations.push(Representation {
                role: RepresentationRole::Primary,
                mime: mime_for_path(&local_path, item.media_kind),
                access: RepresentationAccess::FilePath {
                    path: local_path.to_string_lossy().into_owned(),
                },
                stamp: file_stamp(&local_path).ok(),
                width: w,
                height: h,
                duration_seconds: None,
            });
            handle_entry = Some((
                handle,
                HandleRecord {
                    ingest_id,
                    item_key: item_key.clone(),
                    item: item.clone(),
                    catalog_dir: catalog_dir.to_path_buf(),
                    fetch_options: fetch_options.clone(),
                },
            ));
        }

        let mut facets = BTreeMap::from([(
            "std.source".into(),
            FacetValue::Text(item.hierarchy.catalog.clone()),
        )]);
        facets.insert(
            "std.hierarchy".to_owned(),
            FacetValue::List(vec![
                item.hierarchy.catalog.clone(),
                item.hierarchy.page.clone(),
                item.hierarchy.linked_page.clone(),
            ]),
        );
        if !source_url.is_empty() {
            facets.insert(
                "std.source_url".to_owned(),
                FacetValue::Text(source_url.clone()),
            );
        }
        if let Some(links_to) = &item.links_to {
            facets.insert(
                "std.links_to".to_owned(),
                FacetValue::Text(links_to.clone()),
            );
        }
        if let Some(width) = known_width {
            facets.insert("std.width".to_owned(), FacetValue::Int(i64::from(width)));
        }
        if let Some(height) = known_height {
            facets.insert("std.height".to_owned(), FacetValue::Int(i64::from(height)));
        }
        if let Some(duration) = known_duration {
            facets.insert(
                "std.duration_s".to_owned(),
                FacetValue::Float(f64::from(duration)),
            );
        }

        let facet_prefix = if alias.is_empty() {
            "url-catalog"
        } else {
            alias
        };
        facets.insert(
            format!("{facet_prefix}.catalog"),
            FacetValue::Text(item.hierarchy.catalog.clone()),
        );
        facets.insert(
            format!("{facet_prefix}.page"),
            FacetValue::Text(item.hierarchy.page.clone()),
        );
        facets.insert(
            format!("{facet_prefix}.linked_page"),
            FacetValue::Text(item.hierarchy.linked_page.clone()),
        );
        facets.insert(
            format!("{facet_prefix}.page_url"),
            FacetValue::Text(item.page_url.clone()),
        );
        if let Some(host) = Url::parse(&item.page_url)
            .ok()
            .or_else(|| Url::parse(&source_url).ok())
            .and_then(|url| url.host_str().map(str::to_owned))
        {
            facets.insert(format!("{facet_prefix}.host"), FacetValue::Text(host));
        }
        if let Some(page_number) = item.page_number {
            facets.insert(
                format!("{facet_prefix}.page_number"),
                FacetValue::Int(i64::from(page_number)),
            );
        }
        facets.insert(
            format!("{facet_prefix}.streamed"),
            FacetValue::Bool(item.stream.is_some()),
        );
        if let Some(title) = item
            .stream
            .as_ref()
            .and_then(|stream| stream.title.as_ref())
        {
            facets.insert(
                format!("{facet_prefix}.title"),
                FacetValue::Text(title.clone()),
            );
        }

        let mut caps = vec![CAP_ORIGIN.to_owned()];
        if !source_url.is_empty() {
            caps.push(CAP_HAS_SOURCE_URL.to_owned());
        }
        if item.links_to.is_some() {
            caps.push(CAP_HAS_LINKED_PAGE.to_owned());
        }
        if item.stream.is_some() {
            caps.push(CAP_STREAMABLE.to_owned());
        }
        if is_downloaded {
            caps.push(CAP_DOWNLOADED.to_owned());
        }

        let face_label = Some(human_readable_label(item, &source_url));

        let source_item = SourceItem {
            item_key: item_key.clone(),
            primary_kind: item.media_kind.media_type().to_owned(),
            status: PointStatus::Ready,
            local_file: None,
            face_label,
            representations,
            facets,
            caps,
        };
        let item_record = ItemRecord {
            ingest_id,
            item_key,
            source_url,
            links_to: item.links_to.clone(),
            item: item.clone(),
            catalog_dir: catalog_dir.to_path_buf(),
            fetch_options: fetch_options.clone(),
        };
        (source_item, handle_entry, item_record)
    }
}

impl PluginLifecycle for UrlCatalogPlugin {
    fn plugin_version(&self) -> &str {
        PLUGIN_VERSION
    }

    fn capabilities(&self) -> Vec<String> {
        vec!["source".to_owned(), "action".to_owned()]
    }

    fn cache_version(&self) -> Option<&str> {
        Some(CACHE_VERSION)
    }

    fn configure(&self, ctx: &PluginContext, params: PluginConfigureParams) -> Result<()> {
        let parsed = PluginSettings::from_control_values(&params.settings);
        {
            let mut settings = self
                .inner
                .settings
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *settings = parsed;
        }
        if !ctx.data_dir().as_os_str().is_empty() {
            self.prepare_cache_dir(ctx.data_dir())?;
        }
        Ok(())
    }

    fn health(&self, _ctx: &PluginContext) -> Result<PluginHealthResult> {
        Ok(PluginHealthResult {
            ok: true,
            message: None,
        })
    }

    fn shutdown(&self, _ctx: &PluginContext) -> Result<()> {
        self.inner.downloads.cancel_all();
        Ok(())
    }
}

impl SourceHandler for UrlCatalogPlugin {
    fn schema(&self, ctx: &PluginContext) -> Result<SourceSchema> {
        Ok(source_schema(ctx.plugin_id(), ctx.alias()))
    }

    fn validate(
        &self,
        _ctx: &PluginContext,
        params: SourceValidateParams,
    ) -> Result<SourceValidateResult> {
        Ok(validate_source_config(&params.config))
    }

    fn ingest(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: SourceIngestParams,
    ) -> Result<()> {
        let ingest_id = params.ingest_id;
        {
            let mut registry = self
                .inner
                .registry
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cancel.check()?;
            registry.scopes.entry(ingest_id).or_default();
        }
        let cache = self.ensure_cache(ctx)?;
        let settings = self.settings();
        let alias = ctx.alias().to_owned();

        let sink = |batch| ctx.send_source_items(batch);
        let mut batch = CrawlBatch::new(ingest_id, &sink);

        for entry in &params.entries {
            cancel.check()?;
            if UrlCatalog::is_animal_demo(&entry.config) {
                let directory = cache.catalogs_dir.join(crate::demo::CACHE_NAME);
                let hash = catalog_hash(crate::demo::CACHE_NAME);
                let options = FetchOptions {
                    cookies_from_browser: None,
                    ..FetchOptions::new(&cache.catalogs_dir)
                };
                crate::demo::load(&directory, cancel, |event| match event {
                    FetchEvent::Item(item) => {
                        let (source, handle, record) = self.build_source_item(
                            ingest_id, &alias, &hash, &directory, &options, &item,
                        );
                        self.inner
                            .registry
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .record(ingest_id, handle, record);
                        batch.push(source)
                    }
                    FetchEvent::Progress(message) => batch.send(Some(message), vec![], false),
                    FetchEvent::Warning(message) => batch.send(None, vec![message], false),
                })?;
                continue;
            }
            let parsed =
                parse_catalog_entry(&entry.config, settings.default_cookie_browser.as_deref())
                    .map_err(|error| invalid_params(error.to_string()))?;
            let (cat_hash, variant) = catalog_variant(&parsed);
            let fetch_options = FetchOptions {
                cache_dir: if variant {
                    cache.catalogs_dir.join("variants").join(&cat_hash)
                } else {
                    cache.catalogs_dir.clone()
                },
                fallback_cache_dirs: vec![cache.catalogs_dir.clone(), legacy_cache_dir()],
                yt_dlp: settings.yt_dlp_path.clone(),
                gallery_dl: settings.gallery_dl_path.clone(),
                cookies_from_browser: parsed.cookies_from_browser.clone(),
            };
            let catalog_dir =
                url_catalog::catalog_directory(&fetch_options.cache_dir, &parsed.catalog);
            let mut seen = HashSet::new();
            let emit = |item: &FetchedItem,
                        directory: &Path,
                        seen: &mut HashSet<ItemKey>,
                        batch: &mut CrawlBatch| {
                if parsed.max_items.is_some_and(|limit| seen.len() >= limit) {
                    return Ok(());
                }
                let (source, handle, record) = self.build_source_item(
                    ingest_id,
                    &alias,
                    &cat_hash,
                    directory,
                    &fetch_options,
                    item,
                );
                if seen.insert(source.item_key.clone()) {
                    self.inner
                        .registry
                        .write()
                        .unwrap_or_else(|err| err.into_inner())
                        .record(ingest_id, handle, record);
                    batch.push(source)?;
                }
                Ok::<_, anyhow::Error>(())
            };
            let entry_cancel = Arc::new(AtomicBool::new(false));
            let _bridge = CancelBridge::spawn(cancel.clone(), Arc::clone(&entry_cancel));
            let fetch_result = drive_crawl(
                &entry_cancel,
                |on_event| {
                    self.inner.backend.fetch_catalog(
                        &parsed.catalog,
                        parsed.page_step,
                        &fetch_options,
                        &entry_cancel,
                        on_event,
                    )
                },
                |event| {
                    cancel.check()?;
                    match event {
                        Some(FetchEvent::Item(item)) => {
                            emit(&item, &catalog_dir, &mut seen, &mut batch)
                        }
                        Some(FetchEvent::Progress(message)) => {
                            batch.send(Some(message), Vec::new(), false)
                        }
                        Some(FetchEvent::Warning(message)) => {
                            batch.send(None, vec![message], false)
                        }
                        None => batch.flush_due(),
                    }
                },
            )?;
            cancel.check()?;
            match fetch_result {
                Ok(fetched) => {
                    for item in &fetched.items {
                        cancel.check()?;
                        emit(item, &fetched.directory, &mut seen, &mut batch)?;
                    }
                }
                Err(FetchError::Cancelled) => {
                    return Err(RpcFailure {
                        code: RpcError::CANCELLED,
                        message: "source ingest cancelled".to_owned(),
                    }
                    .into());
                }
                Err(FetchError::InvalidUrl(message)) => return Err(invalid_params(message)),
                Err(FetchError::Io(error)) => {
                    return Err(error).context("failed to read or write URL catalog cache");
                }
            }
        }
        cancel.check()?;
        batch.send(None, Vec::new(), true)?;
        Ok(())
    }

    fn release_ingest(&self, ingest_id: u64) {
        let mut registry = self
            .inner
            .registry
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if registry.scopes.remove(&ingest_id).is_some() {
            self.inner
                .downloads
                .forget_scope(&download_scope(ingest_id));
        }
    }

    fn resolve_stream(
        &self,
        _ctx: &PluginContext,
        cancel: &CancelToken,
        params: MediaResolveStreamParams,
    ) -> Result<MediaStream> {
        cancel.check()?;
        let record = self.lookup_handle(&params.item_key, &params.handle)?;
        self.inner
            .backend
            .resolve_stream(&record.item, &record.catalog_dir, &record.fetch_options)
            .map_err(|error| anyhow::anyhow!("resolve stream failed: {error}"))
    }

    fn download(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: MediaDownloadParams,
    ) -> Result<MediaDownload> {
        cancel.check()?;
        let cache = self.ensure_cache(ctx)?;
        let record = self.lookup_handle(&params.item_key, &params.handle)?;
        let target_dir = params
            .directory
            .as_deref()
            .map(str::trim)
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from)
            .unwrap_or(cache.downloads_dir);

        let atomic_cancel = Arc::new(AtomicBool::new(false));
        let _bridge = CancelBridge::spawn(cancel.clone(), Arc::clone(&atomic_cancel));
        let saved = self
            .inner
            .backend
            .save_media(
                &record.item,
                &record.catalog_dir,
                Some(&target_dir),
                &record.fetch_options,
                &atomic_cancel,
            )
            .map_err(|error| {
                if cancel.is_cancelled() {
                    RpcFailure {
                        code: RpcError::CANCELLED,
                        message: "download cancelled".to_owned(),
                    }
                    .into()
                } else {
                    anyhow::anyhow!("media download failed: {error}")
                }
            })?;
        drop(_bridge);
        cancel.check()?;

        let canonical = saved.canonicalize().unwrap_or(saved);
        self.with_download_scope(record.ingest_id, |tracker| {
            tracker.record_completed(
                download_key(record.ingest_id, &params.item_key),
                canonical.clone(),
            );
        });
        Ok(MediaDownload {
            saved_path: canonical.to_string_lossy().into_owned(),
        })
    }

    fn fetch(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: MediaFetchParams,
    ) -> Result<MediaFetchResult> {
        cancel.check()?;
        let cache = self.ensure_cache(ctx)?;
        let settings = self.settings();
        let record = self.lookup_handle(&params.item_key, &params.handle)?;

        fetch_bounded_copy(
            self.inner.backend.as_ref(),
            &record.item,
            &record.catalog_dir,
            &record.fetch_options,
            &cache.fetched_dir,
            params.role,
            &params.mime,
            settings.max_fetch_bytes,
            cancel,
        )
    }
}

impl ActionHandler for UrlCatalogPlugin {
    fn list(&self, ctx: &PluginContext) -> Result<ActionListResult> {
        Ok(ActionListResult {
            actions: action_descriptors(ctx.plugin_id()),
        })
    }

    fn state(&self, ctx: &PluginContext, params: ActionStateParams) -> Result<ActionListResult> {
        let descriptor = self
            .lookup_item(&params.item_key, params.ingest_id)
            .ok()
            .and_then(|record| {
                let existing_saved = self.saved_copy(&record);
                self.with_download_scope(record.ingest_id, |tracker| {
                    tracker.descriptor_for(
                        ctx.plugin_id(),
                        &download_key(record.ingest_id, &params.item_key),
                        existing_saved,
                    )
                })
            })
            .unwrap_or_else(|| {
                self.inner
                    .downloads
                    .descriptor_for(ctx.plugin_id(), &params.item_key, None)
            });
        Ok(ActionListResult {
            actions: vec![descriptor],
        })
    }

    fn execute(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: ActionExecuteParams,
    ) -> Result<ActionExecuteResult> {
        cancel.check()?;
        let item_key = params
            .item_keys
            .first()
            .ok_or_else(|| invalid_params("action requires a target item_key"))?
            .clone();
        let record = self.lookup_item(&item_key, params.ingest_ids.first().copied().flatten())?;

        match params.action_id.as_str() {
            ACTION_COPY_SOURCE_URL => {
                if record.source_url.is_empty() {
                    return Err(invalid_params("item has no source URL"));
                }
                Ok(ActionExecuteResult {
                    effects: vec![
                        TypedEffect::CopyText {
                            text: record.source_url,
                        },
                        TypedEffect::Toast {
                            message: "Copied source address".to_owned(),
                            is_error: false,
                        },
                    ],
                    state: None,
                })
            }
            ACTION_OPEN_SOURCE_URL => {
                let url = require_http_url(&record.source_url)
                    .map_err(|error| invalid_params(error.to_string()))?;
                Ok(ActionExecuteResult {
                    effects: vec![TypedEffect::OpenUrl { url }],
                    state: None,
                })
            }
            ACTION_OPEN_LINKED_PAGE => {
                let target_url = record
                    .links_to
                    .as_deref()
                    .ok_or_else(|| invalid_params("item has no linked page"))?;
                let plugin_id = if ctx.plugin_id().is_empty() {
                    PLUGIN_ID
                } else {
                    ctx.plugin_id()
                };
                let entries =
                    compute_linked_page_entries(&params.current_entries, target_url, plugin_id)
                        .map_err(|error| invalid_params(error.to_string()))?;
                Ok(ActionExecuteResult {
                    effects: vec![
                        TypedEffect::OpenSources {
                            entries,
                            mode: OpenSourcesMode::Replace,
                            push_history: true,
                        },
                        TypedEffect::Toast {
                            message: "Opening the linked page\u{2026}".to_owned(),
                            is_error: false,
                        },
                    ],
                    state: None,
                })
            }
            ACTION_DOWNLOAD => {
                let target_dir = match params
                    .download_directory
                    .as_deref()
                    .map(str::trim)
                    .filter(|dir| !dir.is_empty())
                {
                    Some(dir) => PathBuf::from(dir),
                    None => self.ensure_cache(ctx)?.downloads_dir,
                };
                let existing_saved = self.saved_copy(&record);
                let job_key = download_key(record.ingest_id, &item_key);
                let download = self
                    .with_download_scope(record.ingest_id, |tracker| {
                        tracker.begin(job_key.clone(), params.job_id.clone(), existing_saved)
                    })
                    .ok_or_else(|| invalid_params("catalog ingest was released"))?;
                match download {
                    BeginDownload::AlreadyCompleted { path, state } => Ok(ActionExecuteResult {
                        effects: vec![TypedEffect::RevealPath { path }],
                        state: Some(state),
                    }),
                    BeginDownload::AlreadyRunning { job_id, state } => Ok(ActionExecuteResult {
                        effects: vec![TypedEffect::SetActionState {
                            job_id,
                            state: state.clone(),
                        }],
                        state: Some(state),
                    }),
                    BeginDownload::Started {
                        cancel: job_cancel,
                        state,
                    } => {
                        let backend = Arc::clone(&self.inner.backend);
                        let tracker = Arc::clone(&self.inner.downloads);
                        let job_id = params.job_id.clone();
                        let item = record.item;
                        let catalog_dir = record.catalog_dir;
                        let fetch_options = record.fetch_options;

                        let reporter = ctx.clone();
                        let worker_tracker = tracker.clone();
                        let worker_key = job_key.clone();
                        let worker_job_id = job_id.clone();
                        let progress: url_catalog::DownloadProgress = {
                            let (ctx, tracker, key, job_id) = (
                                ctx.clone(),
                                tracker.clone(),
                                job_key.clone(),
                                job_id.clone(),
                            );
                            Arc::new(move |progress| {
                                if let Some(state) = tracker.progress(&key, &job_id, progress) {
                                    let _ = ctx.send_action_update(ActionUpdate {
                                        job_id: job_id.clone(),
                                        state,
                                    });
                                }
                            })
                        };
                        let spawn = thread::Builder::new()
                            .name("url-catalog-download".into())
                            .spawn(move || {
                                let outcome = backend.save_media_with_progress(
                                    &item,
                                    &catalog_dir,
                                    Some(&target_dir),
                                    &fetch_options,
                                    &job_cancel,
                                    progress,
                                );
                                let cancelled = job_cancel.load(Ordering::Acquire);
                                if let Some(state) = worker_tracker.finish(
                                    &worker_key,
                                    &worker_job_id,
                                    outcome,
                                    cancelled,
                                ) {
                                    let _ = reporter.send_action_update(ActionUpdate {
                                        job_id: worker_job_id,
                                        state,
                                    });
                                }
                            });
                        if let Err(error) = spawn {
                            tracker.finish(&job_key, &job_id, Err(error.to_string()), false);
                            return Err(error).context("spawn download worker");
                        }

                        Ok(ActionExecuteResult {
                            effects: vec![
                                TypedEffect::SetActionState {
                                    job_id: params.job_id,
                                    state: state.clone(),
                                },
                                TypedEffect::Toast {
                                    message: "Saving media\u{2026}".to_owned(),
                                    is_error: false,
                                },
                            ],
                            state: Some(state),
                        })
                    }
                }
            }
            other => Err(invalid_params(format!("unknown action `{other}`"))),
        }
    }

    fn cancel(&self, ctx: &PluginContext, params: ActionCancelParams) -> Result<()> {
        if self.inner.downloads.cancel(&params.job_id) {
            ctx.send_action_update(ActionUpdate {
                job_id: params.job_id,
                state: cancelled_state(),
            })?;
        }
        Ok(())
    }
}

fn catalog_variant(parsed: &ParsedCatalogEntry) -> (String, bool) {
    let crawl_fields = |catalog: &UrlCatalog, page_step| {
        (
            catalog.first_page,
            catalog.page_limit,
            page_step,
            catalog.search_depth,
            catalog.max_items,
            catalog.scroll_for_more,
        )
    };
    let catalog = &parsed.catalog;
    let fields = crawl_fields(catalog, parsed.page_step);
    let variant = fields != crawl_fields(&UrlCatalog::default(), 1);
    let hash = if variant {
        let identity =
            serde_json::to_string(&(&catalog.url, fields)).expect("catalog identity encodes");
        catalog_hash(&identity)
    } else {
        catalog_hash(&catalog.url)
    };
    (hash, variant)
}

/// The crawl can be blocked on network I/O while a partial batch is ready.
fn drive_crawl(
    cancel: &AtomicBool,
    fetch: impl FnOnce(&mut dyn FnMut(FetchEvent)) -> Result<FetchedCatalog, FetchError> + Send,
    mut receive: impl FnMut(Option<FetchEvent>) -> Result<()>,
) -> Result<Result<FetchedCatalog, FetchError>> {
    thread::scope(|scope| {
        let (tx, rx) = mpsc::sync_channel(INGEST_BATCH_SIZE);
        let task = scope.spawn(move || {
            fetch(&mut |event| {
                if tx.send(event).is_err() {
                    cancel.store(true, Ordering::Release);
                }
            })
        });
        loop {
            let event = match rx.recv_timeout(INGEST_FLUSH_INTERVAL) {
                Ok(event) => Some(event),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            if let Err(error) = receive(event) {
                cancel.store(true, Ordering::Release);
                return Err(error);
            }
        }
        task.join()
            .map_err(|_| anyhow::anyhow!("URL crawl worker panicked"))
    })
}

struct CrawlBatch<'a> {
    sink: &'a dyn Fn(SourceItemsBatchParams) -> Result<()>,
    ingest_id: u64,
    seq: u64,
    items: Vec<SourceItem>,
    since: Option<Instant>,
}

impl<'a> CrawlBatch<'a> {
    fn new(ingest_id: u64, sink: &'a dyn Fn(SourceItemsBatchParams) -> Result<()>) -> Self {
        Self {
            sink,
            ingest_id,
            seq: 0,
            items: Vec::with_capacity(INGEST_BATCH_SIZE),
            since: None,
        }
    }

    fn push(&mut self, item: SourceItem) -> Result<()> {
        self.since.get_or_insert_with(Instant::now);
        self.items.push(item);
        if self.items.len() >= INGEST_BATCH_SIZE {
            self.send(None, Vec::new(), false)?;
        } else {
            self.flush_due()?;
        }
        Ok(())
    }

    fn flush_due(&mut self) -> Result<()> {
        if self
            .since
            .is_some_and(|since| since.elapsed() >= INGEST_FLUSH_INTERVAL)
        {
            self.send(None, Vec::new(), false)?;
        }
        Ok(())
    }

    fn send(
        &mut self,
        progress_message: Option<String>,
        warnings: Vec<String>,
        complete: bool,
    ) -> Result<()> {
        (self.sink)(SourceItemsBatchParams {
            ingest_id: self.ingest_id,
            seq: self.seq,
            items: std::mem::take(&mut self.items),
            removals: Vec::new(),
            progress_message,
            warnings,
            complete,
        })?;
        self.seq += 1;
        self.since = None;
        Ok(())
    }
}

/// Computes the deterministic catalog hash from the catalog URL (never cache paths).
pub fn catalog_hash(catalog_url: &str) -> String {
    let digest = Sha256::digest(catalog_url.trim().as_bytes());
    hex::encode(&digest[..8])
}

/// Computes the stable origin-keyed [`ItemKey`] (`url:<catalog-hash>:<item-hash>`)
/// independent of local cache file paths.
pub fn stable_item_key(catalog_hash: &str, item: &FetchedItem) -> ItemKey {
    let origin_id = if let Some(links_to) = &item.links_to {
        format!("link:{}", links_to.trim())
    } else if let Some(stream) = &item.stream {
        format!("stream:{}", stream.url.trim())
    } else {
        format!("media:{}", item.media_url.trim())
    };
    let digest = Sha256::digest(origin_id.as_bytes());
    let item_hash = hex::encode(&digest[..8]);
    ItemKey::url_catalog(catalog_hash, &item_hash)
}

fn human_readable_label(item: &FetchedItem, source_url: &str) -> String {
    if let Some(title) = item
        .stream
        .as_ref()
        .and_then(|stream| stream.title.as_deref())
        .map(str::trim)
        .filter(|title| !title.is_empty())
    {
        return title.to_owned();
    }
    if !item.path.as_os_str().is_empty() {
        if let Some(name) = item
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
        {
            return name.to_owned();
        }
    }
    if let Ok(parsed) = Url::parse(source_url) {
        if let Some(segment) = parsed
            .path_segments()
            .and_then(|segments| segments.rev().find(|segment| !segment.is_empty()))
        {
            return segment.to_owned();
        }
        if let Some(host) = parsed.host_str().filter(|host| !host.is_empty()) {
            return host.to_owned();
        }
    }
    if !source_url.is_empty() {
        source_url.to_owned()
    } else {
        item.media_kind.media_type().to_owned()
    }
}

fn stream_mime_for_url(url: &str) -> String {
    if let Ok(parsed) = Url::parse(url) {
        let path = Path::new(parsed.path());
        if let Some(ext) = path.extension().and_then(|ext| ext.to_str()) {
            match ext.to_ascii_lowercase().as_str() {
                "webm" => return "video/webm".to_owned(),
                "mkv" => return "video/x-matroska".to_owned(),
                "mov" => return "video/quicktime".to_owned(),
                "mp4" | "m4v" => return "video/mp4".to_owned(),
                _ => {}
            }
        }
    }
    default_mime_for_kind(MediaKind::Video).to_owned()
}

fn probe_image_dimensions(path: &Path) -> (Option<u32>, Option<u32>) {
    imagesize::size(path)
        .ok()
        .and_then(|size| {
            Some((
                u32::try_from(size.width).ok()?,
                u32::try_from(size.height).ok()?,
            ))
        })
        .unzip()
}

fn invalid_params(message: impl Into<String>) -> anyhow::Error {
    RpcFailure {
        code: RpcError::INVALID_PARAMS,
        message: message.into(),
    }
    .into()
}

/// Bridges a `spatial_sdk::CancelToken` to an `AtomicBool` for blocking `url_catalog` calls.
struct CancelBridge {
    done: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl CancelBridge {
    fn spawn(token: CancelToken, target: Arc<AtomicBool>) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let done_flag = Arc::clone(&done);
        let handle = thread::Builder::new()
            .name("url-catalog-cancel-bridge".into())
            .spawn(move || {
                while !done_flag.load(Ordering::Acquire) {
                    if token.is_cancelled() {
                        target.store(true, Ordering::Release);
                        return;
                    }
                    thread::sleep(CANCEL_BRIDGE_POLL);
                }
            })
            .ok();
        Self { done, handle }
    }
}

impl Drop for CancelBridge {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;
    use spatial_api::ControlValue;

    #[test]
    fn one_item_flushes_while_the_fetcher_is_waiting() {
        let cancel = AtomicBool::new(false);
        let (release, wait) = mpsc::channel();
        let sink = |batch: SourceItemsBatchParams| {
            assert!(!batch.complete);
            assert_eq!(batch.items.len(), 1);
            assert_eq!(batch.seq, 0);
            release.send(()).unwrap();
            Ok(())
        };
        let mut batch = CrawlBatch::new(42, &sink);
        drive_crawl(
            &cancel,
            move |event| {
                // The fake fetcher stays open until the partial batch is sent.
                event(FetchEvent::Item(Box::new(FetchedItem {
                    path: PathBuf::new(),
                    media_kind: MediaKind::Image,
                    media_url: "https://example.test/fixture.png".into(),
                    page_url: "https://example.test".into(),
                    links_to: None,
                    stream: None,
                    hierarchy: url_catalog::UrlHierarchy {
                        catalog: "Gallery".into(),
                        page: "1".into(),
                        linked_page: "Gallery".into(),
                    },
                    page_number: None,
                })));
                wait.recv_timeout(Duration::from_secs(5))
                    .map_err(|_| FetchError::Cancelled)?;
                Ok(FetchedCatalog {
                    catalog: UrlCatalog::default(),
                    directory: PathBuf::new(),
                    items: Vec::new(),
                })
            },
            |event| match event {
                Some(FetchEvent::Item(_)) => batch.push(
                    serde_json::from_value(serde_json::json!({
                        "item_key": "fixture:image", "primary_kind": "image",
                    }))
                    .unwrap(),
                ),
                None => batch.flush_due(),
                _ => panic!("unexpected crawl event"),
            },
        )
        .unwrap()
        .unwrap();
        assert!(batch.items.is_empty());
        assert_eq!(batch.seq, 1);
    }

    #[test]
    fn crawl_variants_have_distinct_item_namespaces() {
        let item = FetchedItem {
            path: PathBuf::new(),
            media_kind: MediaKind::Image,
            media_url: "https://example.test/fixture.png".into(),
            page_url: "https://example.test/page/1".into(),
            links_to: None,
            stream: None,
            hierarchy: url_catalog::UrlHierarchy {
                catalog: "Gallery".into(),
                page: "1".into(),
                linked_page: "Gallery".into(),
            },
            page_number: Some(1),
        };
        let key = |entries: &[(&str, ControlValue)], browser: &str| {
            let settings = PluginSettings {
                default_cookie_browser: Some(browser.into()),
                ..PluginSettings::default()
            };
            let mut config = crate::schema::default_entry_config("https://example.test/page/*");
            config.extend(
                entries
                    .iter()
                    .map(|(key, val)| ((*key).to_owned(), val.clone())),
            );
            let parsed =
                parse_catalog_entry(&config, settings.default_cookie_browser.as_deref()).unwrap();
            stable_item_key(&catalog_variant(&parsed).0, &item)
        };
        let variants = [
            key(&[], "firefox"),
            key(&[("page_start", ControlValue::Number(2.0))], "firefox"),
            key(&[("page_end", ControlValue::Number(3.0))], "firefox"),
            key(&[("page_step", ControlValue::Number(2.0))], "firefox"),
            key(&[("search_depth", ControlValue::Number(1.0))], "firefox"),
            key(&[("max_items", ControlValue::Number(10.0))], "firefox"),
            key(&[("scroll_for_more", ControlValue::Bool(true))], "firefox"),
        ];
        assert_eq!(
            variants.iter().collect::<HashSet<_>>().len(),
            variants.len()
        );
        for crawl in [None, Some(("max_items", ControlValue::Number(10.0)))] {
            let baseline: Vec<_> = crawl.into_iter().collect();
            let expected = key(&baseline, "firefox");
            assert_eq!(expected, key(&baseline, "chromium"));
            for option in [
                ("cookies_from_browser", ControlValue::Text("none".into())),
                ("max_video_height", ControlValue::Text("1080".into())),
                ("save_videos_to_disk", ControlValue::Bool(true)),
                ("as_folder", ControlValue::Bool(true)),
            ] {
                let mut config = baseline.clone();
                config.push(option);
                assert_eq!(expected, key(&config, "firefox"), "{config:?}");
            }
        }
    }
}
