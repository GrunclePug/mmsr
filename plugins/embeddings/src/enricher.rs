use spatial_plugin_protocol::{
    EnrichBatchParams, EnrichBatchResult, EnricherItemState, ResourcePauseParams,
    ResourcePauseResult, ResourceReclaimParams, ResourceReclaimResult, ResourceResumeParams,
};
use spatial_sdk::{
    item_result, CancelToken, EnrichItemOutputExt, EnricherHandler, PluginContext, Result,
};

use crate::{Embeddings, Runtime};

/// Cooperative `plugin.resource_pause` entrypoint for the embeddings lifecycle.
#[allow(dead_code)]
pub(crate) fn on_resource_pause(
    runtime: &Runtime,
    ctx: &PluginContext,
    params: ResourcePauseParams,
) -> Result<ResourcePauseResult> {
    #[cfg(unix)]
    {
        runtime.daemon.handle_resource_pause(ctx, params)
    }
    #[cfg(not(unix))]
    {
        let _ = (runtime, ctx, params);
        Ok(ResourcePauseResult {
            paused: true,
            retained_vram_mib: 0,
            retained_ram_mib: 0,
            message: None,
        })
    }
}

/// Cooperative `plugin.resource_resume` entrypoint for the embeddings lifecycle.
#[allow(dead_code)]
pub(crate) fn on_resource_resume(
    runtime: &Runtime,
    ctx: &PluginContext,
    params: ResourceResumeParams,
) {
    #[cfg(unix)]
    {
        runtime.daemon.handle_resource_resume(ctx, params);
    }
    #[cfg(not(unix))]
    {
        let _ = (runtime, ctx, params);
    }
}

/// Cooperative `plugin.resource_reclaim` entrypoint for the embeddings lifecycle.
#[allow(dead_code)]
pub(crate) fn on_resource_reclaim(
    runtime: &Runtime,
    ctx: &PluginContext,
    params: ResourceReclaimParams,
) -> Result<ResourceReclaimResult> {
    #[cfg(unix)]
    {
        runtime.daemon.handle_resource_reclaim(ctx, params)
    }
    #[cfg(not(unix))]
    {
        let _ = (runtime, ctx, params);
        Ok(ResourceReclaimResult::default())
    }
}

#[cfg(any(not(unix), test))]
pub(crate) const UNIX_ONLY: &str = "media-index is Unix-only";

#[cfg(any(not(unix), test))]
fn unix_only() -> EnricherItemState {
    EnricherItemState::NotApplicable {
        reason: UNIX_ONLY.to_owned(),
    }
}

impl EnricherHandler for Embeddings {
    fn enrich(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: EnrichBatchParams,
    ) -> Result<EnrichBatchResult> {
        anyhow::ensure!(params.enricher_id == "embeddings", "Unknown enricher");
        #[cfg(unix)]
        {
            unix::enrich(&self.runtime(), ctx, cancel, params)
        }
        #[cfg(not(unix))]
        {
            let _ = ctx;
            cancel.check()?;
            let results = params
                .items
                .iter()
                .map(|item| item_result(item).with_state(unix_only()))
                .collect();
            Ok(EnrichBatchResult {
                results,
                ..EnrichBatchResult::default()
            })
        }
    }
}

#[cfg(unix)]
pub(crate) use unix::BulkState;

#[cfg(unix)]
mod unix {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, Instant, SystemTime};

    use anyhow::Context;
    use sha2::{Digest, Sha256};
    use spatial_plugin_protocol::{
        ContentStamp, EnrichBatchItem, EnrichItemOutput, RepresentationAccess, RepresentationRole,
    };

    use super::*;
    use crate::client::{
        can_reuse_connection, is_cuda_oom, is_retryable, DaemonIdentity, EstimateTotals,
        GpuBlocked, RemoteError, RootPending, Row, Rows, RunTelemetry, Scope, Wire,
        HOST_CAP_RESOURCE_SCHEDULER,
    };
    use crate::store::{
        distinct_space, lock_cancellable, similarity, MediaKind, SearchPath, StoredItem, Vector,
    };
    use crate::{panel, Runtime};

    const ROOT_RETRY_MIN: Duration = Duration::from_secs(2);
    const ROOT_RETRY_MAX: Duration = Duration::from_secs(16);
    const EXTERNAL_PROGRESS_INTERVAL: Duration = Duration::from_secs(10);
    /// Starting GPU indexing batch size; adapts downward (`8 -> 4 -> 2 -> 1`) if
    /// media-index reports CUDA OOM while sharing VRAM with the viewer.
    const INDEX_BATCH_SIZE: usize = 8;
    /// Roots with more than this many pending files run continuously with
    /// `wait=false` while `lend_gpu` is enabled so GPU utilization stays flat.
    const BACKGROUND_INDEX_THRESHOLD: usize = 32;
    /// Starting batch size for continuous `wait=false` GPU indexing (`32 -> 16 -> ... -> 1`).
    const BACKGROUND_BATCH_SIZE: usize = 32;
    const BACKGROUND_POLL_INTERVAL: Duration = Duration::from_secs(1);
    const BACKGROUND_POLL_BUDGET: Duration = Duration::from_secs(3);
    const POLL_SLICE: Duration = Duration::from_millis(50);
    const IDLE_MAX_SLICE_FILES: usize = 64;
    const LEND_GPU_MAX_SLICE_FILES: usize = 256;
    const LEND_GPU_MIN_SLICE_TIME: Duration = Duration::from_secs(8);
    /// Cap one ephemeral `embed_paths` RPC batch well below the host's 120 s
    /// `ENRICH_TIMEOUT` so slow devices return partial progress instead of
    /// timing out and requeuing the whole batch.
    const EPHEMERAL_BATCH_BUDGET: Duration = Duration::from_secs(20);

    pub(super) fn enrich(
        runtime: &Runtime,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: EnrichBatchParams,
    ) -> Result<EnrichBatchResult> {
        let scope = Scope {
            cancel,
            superseded: None,
        };
        let query = panel::query(&params.control_values);
        let texts: Vec<_> = (!query.is_empty()).then_some(query).into_iter().collect();
        let query_token =
            runtime
                .enrich_query
                .lock()
                .unwrap()
                .begin(params.session, params.request_id, &texts);
        let query_scope = Scope {
            cancel,
            superseded: Some(&query_token),
        };
        register(runtime, &params);

        let query = if texts.is_empty() {
            Ok(None)
        } else if params.cache_only {
            let Some(query) = runtime.daemon.cached_query(&query_scope, &texts[0])? else {
                return Ok(EnrichBatchResult {
                    results: params
                        .items
                        .iter()
                        .map(|item| item_result(item).with_state(EnricherItemState::Pending))
                        .collect(),
                    ..Default::default()
                });
            };
            Ok(Some(query))
        } else {
            runtime
                .daemon
                .text(ctx, &query_scope, &texts, crate::layout::TEXT_WAIT)
                .map(|mut vectors| vectors.pop())
        };
        query_scope.check()?;

        let mut results = vec![Outcome::pending(); params.items.len()];
        let inputs: Vec<_> = params
            .items
            .iter()
            .enumerate()
            .filter_map(|(index, item)| {
                let RepresentationAccess::FilePath { path } = &item.repr.access else {
                    results[index] =
                        Outcome::not_applicable("Embedding requires a local file path");
                    return None;
                };
                Some(Input::new(index, item, path))
            })
            .collect();

        let mut sections = Vec::new();
        if !inputs.is_empty() {
            let result = collect(
                runtime,
                ctx,
                &scope,
                &params,
                &inputs,
                &mut results,
                &mut sections,
            );
            scope.check()?;
            if let Err(error) = result {
                let outcome = rpc_outcome(&error);
                for result in &mut results {
                    if result.state == EnricherItemState::Pending {
                        result.clone_from(&outcome);
                    }
                }
            }
        }
        query_scope.check()?;
        let mut store = runtime.store.lock().unwrap();
        query_scope.check()?;
        let outputs: Vec<_> = params
            .items
            .iter()
            .zip(results)
            .filter_map(|(item, outcome)| {
                let stored = store.items.get_mut(&item.item_id)?;
                if stored.request_id != params.request_id || stored.gen != item.gen {
                    return None;
                }
                stored.state.clone_from(&outcome.state);
                stored.vector.clone_from(&outcome.vector);
                stored.search_path = outcome.search_path;
                let mut output = item_result(item).with_state(outcome.state);
                output.background_pending = outcome.background_pending;
                let Some(vector) = outcome.vector else {
                    return Some(output);
                };
                Some(match &query {
                    Ok(Some(query)) => match vector.cosine(query) {
                        Some(cosine) => output.with_score("similarity", similarity(cosine)),
                        None => output.not_applicable(distinct_space(&vector.space)),
                    },
                    Ok(None) => output,
                    Err(error) if is_retryable(error) => {
                        output.background_pending = true;
                        output.with_state(EnricherItemState::Pending)
                    }
                    Err(error) => output.failed(format!("{error:#}")),
                })
            })
            .collect();
        drop(store);
        let pending = |output: &EnrichItemOutput| output.state == Some(EnricherItemState::Pending);
        let blocked = outputs
            .iter()
            .any(pending)
            .then(|| runtime.daemon.absence())
            .flatten()
            .map(|absence| absence.message().to_owned());
        Ok(EnrichBatchResult {
            results: outputs,
            sections,
            blocked,
            ..EnrichBatchResult::default()
        })
    }

    fn register(runtime: &Runtime, params: &EnrichBatchParams) {
        let mut store = runtime.store.lock().unwrap();
        for item in &params.items {
            let entry = store.items.entry(item.item_id);
            entry
                .and_modify(|stored| {
                    if stored.request_id <= params.request_id {
                        if stored.item_rev != item.item_rev || stored.repr != item.repr {
                            stored.vector = None;
                            stored.search_path = None;
                            stored.state = EnricherItemState::Pending;
                        }
                        stored.item_rev = item.item_rev;
                        stored.repr.clone_from(&item.repr);
                        stored.kind = MediaKind::from_repr(&item.repr.mime, &item.repr.access);
                        stored.request_id = params.request_id;
                        stored.gen.clone_from(&item.gen);
                    }
                })
                .or_insert_with(|| StoredItem {
                    item_rev: item.item_rev,
                    kind: MediaKind::from_repr(&item.repr.mime, &item.repr.access),
                    repr: item.repr.clone(),
                    request_id: params.request_id,
                    gen: item.gen.clone(),
                    state: EnricherItemState::Pending,
                    vector: None,
                    search_path: None,
                });
        }
    }

    fn rpc_outcome(error: &anyhow::Error) -> Outcome {
        if is_retryable(error) {
            Outcome::background_pending()
        } else {
            Outcome::failed(format!("{error:#}"))
        }
    }

    struct Input {
        index: usize,
        path: String,
        local_primary: bool,
        stamp: Option<ContentStamp>,
    }

    impl Input {
        fn new(index: usize, item: &EnrichBatchItem, path: &str) -> Self {
            let disk_path = Path::new(path);
            let canonical = fs::canonicalize(disk_path).ok();
            let owned_path = canonical
                .as_deref()
                .and_then(Path::to_str)
                .unwrap_or(path)
                .to_owned();
            let local_primary = item.repr.role == RepresentationRole::Primary
                && item.item_key.as_str().strip_prefix("file:") == Some(owned_path.as_str());
            let stamp = spatial_sdk::file_stamp(disk_path)
                .ok()
                .or_else(|| item.repr.stamp.clone());
            Self {
                index,
                path: owned_path,
                local_primary,
                stamp,
            }
        }
    }

    fn approved_roots(roots: impl IntoIterator<Item = String>) -> Vec<PathBuf> {
        roots
            .into_iter()
            .filter_map(|root| fs::canonicalize(root).ok())
            .filter(|root| root.is_dir())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    #[derive(Default)]
    pub(crate) struct BulkState {
        identity: Option<DaemonIdentity>,
        indexed_roots: Option<(Instant, Vec<PathBuf>)>,
        indexed: BTreeMap<PathBuf, IndexSnapshot>,
        ephemeral: BTreeMap<String, Cached>,
        path_batch_size: SliceSize,
    }

    struct IndexSnapshot {
        rows: Rows,
        /// Incremental `vectors(since=...)` watermark returned by media-index.
        vectors_cursor: Option<f64>,
        /// Monotonic deletion/prune generation returned by media-index.
        vectors_generation: Option<u64>,
        /// Session id for which `delivered` tracks already-returned cached rows.
        delivered_session: u64,
        /// Paths whose current cached row was already delivered to the current session.
        delivered: BTreeSet<String>,
        started: SystemTime,
        observed: BTreeMap<String, ContentStamp>,
        failures: BTreeMap<String, String>,
        phase: IndexPhase,
        size: SliceSize,
        max_batch_size: usize,
        background_batch_size: usize,
        remaining: Option<usize>,
        estimate_totals: Option<EstimateTotals>,
        telemetry: Option<RunTelemetry>,
        started_background_job: bool,
        background_request_id: Option<serde_json::Value>,
        paused_by_us: bool,
        last_attempt: Option<Instant>,
        last_refresh: Option<Instant>,
        refresh_needed: bool,
        retry: Option<IndexRetry>,
        last_lend_epoch: u64,
        was_lending: bool,
    }

    struct IndexRetry {
        due: Instant,
        delay: Duration,
        reason: String,
        gpu_blocked: bool,
    }

    #[derive(Debug, Default, PartialEq, Eq)]
    enum IndexPhase {
        #[default]
        Indexing,
        Paused,
        Running,
        Complete,
        Stalled,
        Failed(String),
    }

    impl IndexPhase {
        fn settled(&self) -> bool {
            matches!(self, Self::Complete | Self::Stalled | Self::Failed(_))
        }
    }

    struct Cached {
        stamp: Option<ContentStamp>,
        vector: Arc<Vector>,
    }

    #[derive(Clone)]
    struct Outcome {
        state: EnricherItemState,
        vector: Option<Arc<Vector>>,
        search_path: Option<SearchPath>,
        background_pending: bool,
    }

    impl Outcome {
        fn pending() -> Self {
            Self {
                state: EnricherItemState::Pending,
                vector: None,
                search_path: None,
                background_pending: false,
            }
        }

        fn background_pending() -> Self {
            Self {
                background_pending: true,
                ..Self::pending()
            }
        }

        fn done(vector: Arc<Vector>) -> Self {
            Self {
                state: EnricherItemState::Done,
                vector: Some(vector),
                search_path: None,
                background_pending: false,
            }
        }

        fn failed(reason: impl Into<String>) -> Self {
            Self {
                state: EnricherItemState::Failed {
                    reason: reason.into(),
                },
                vector: None,
                search_path: None,
                background_pending: false,
            }
        }

        fn not_applicable(reason: impl Into<String>) -> Self {
            Self {
                state: EnricherItemState::NotApplicable {
                    reason: reason.into(),
                },
                vector: None,
                search_path: None,
                background_pending: false,
            }
        }

        fn from_row(row: &Row) -> Self {
            match row {
                Row::Ready(vector) => Self::done(Arc::clone(vector)),
                Row::Failed(reason) => Self::failed(reason),
                Row::NotApplicable(reason) => Self::not_applicable(reason),
                Row::Unchanged { .. } => Self::failed(
                    "media-index returned unchanged without a matching cached embedding",
                ),
            }
        }
    }

    impl BulkState {
        fn sync_identity(
            &mut self,
            runtime: &Runtime,
            ctx: &PluginContext,
            wire: &mut Wire<'_, '_>,
        ) {
            if self.identity.as_ref() != Some(wire.identity()) {
                runtime.daemon.disarm_background_watchdog();
                runtime
                    .daemon
                    .release_background_resource_lease_with_wire(Some(wire), Some(ctx));
                runtime.daemon.gpu.release_background_borrow(ctx);
                *self = BulkState {
                    identity: Some(wire.identity().clone()),
                    ..BulkState::default()
                };
            }
        }
    }

    impl IndexSnapshot {
        fn begin_session(&mut self, session: u64) {
            if self.delivered_session != session {
                self.delivered.clear();
                self.delivered_session = session;
            }
        }

        fn observe_refreshed(
            &mut self,
            scope: &Scope<'_>,
            items: &[&Input],
            cache_only: bool,
        ) -> Result<()> {
            // Indexing can still be catching up when the viewer becomes idle.
            // Only advance an edited file's stamp when the row matches its bytes.
            for item in items {
                let Some(stamp) = &item.stamp else { continue };
                if self.changed(item) {
                    match self.rows.get(&item.path) {
                        Some(Row::Ready(vector)) if vector.sha256.is_some() => {
                            if file_sha256(&item.path, scope)? != vector.sha256 {
                                continue;
                            }
                        }
                        // Only ordinary indexing can settle a changed file
                        // without a digest or report a terminal failure.
                        _ if cache_only => continue,
                        _ => {}
                    }
                }
                self.observed.insert(item.path.clone(), stamp.clone());
            }
            Ok(())
        }

        fn deliver(
            &mut self,
            root: &Path,
            items: Vec<&Input>,
            results: &mut [Outcome],
            cache_only: bool,
        ) {
            for item in items {
                if self.changed(item) {
                    continue;
                }
                if let Some(stamp) = &item.stamp {
                    self.observed.insert(item.path.clone(), stamp.clone());
                }
                let mut outcome = match self.rows.get(&item.path) {
                    Some(row) => {
                        self.delivered.insert(item.path.clone());
                        Outcome::from_row(row)
                    }
                    None if cache_only => Outcome::pending(),
                    None if self.retry.is_some() => Outcome::background_pending(),
                    None => match &self.phase {
                        IndexPhase::Complete => {
                            Outcome::not_applicable("File has no indexed embedding")
                        }
                        IndexPhase::Failed(reason) => Outcome::failed(reason.clone()),
                        IndexPhase::Stalled => Outcome::failed("media-index indexing stalled"),
                        IndexPhase::Paused => Outcome::background_pending(),
                        _ => Outcome::pending(),
                    },
                };
                if outcome.vector.is_some() {
                    outcome.search_path = Some(SearchPath {
                        path: item.path.clone(),
                        root: root.to_str().map(str::to_owned),
                    });
                }
                results[item.index] = outcome;
            }
        }
    }

    fn collect(
        runtime: &Runtime,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        params: &EnrichBatchParams,
        inputs: &[Input],
        results: &mut [Outcome],
        sections: &mut Vec<serde_json::Value>,
    ) -> Result<()> {
        let _enrich_guard = runtime.daemon.enter_enrich();
        let mut bulk = lock_cancellable(&runtime.bulk, || scope.check())?;
        if runtime.daemon.take_watchdog_paused() || runtime.daemon.take_scheduler_paused() {
            for snapshot in bulk.indexed.values_mut() {
                if snapshot.started_background_job {
                    snapshot.started_background_job = false;
                    snapshot.paused_by_us = true;
                    snapshot.phase = IndexPhase::Paused;
                }
            }
        }
        let mut restore = Vec::new();
        let mut root_failure_reported = false;
        let result = runtime.daemon.with_bulk(scope, |wire| {
            bulk.sync_identity(runtime, ctx, wire);
            if !params.cache_only && !params.lend_gpu && !runtime.daemon.has_active_resource_lease()
            {
                let mut had_background = false;
                for snapshot in bulk.indexed.values_mut() {
                    if snapshot.started_background_job {
                        had_background = true;
                        snapshot.started_background_job = false;
                        snapshot.paused_by_us = true;
                        snapshot.phase = IndexPhase::Paused;
                    }
                }
                if had_background {
                    if runtime.daemon.is_resource_paused() {
                        runtime.daemon.disarm_background_watchdog();
                        runtime.daemon.gpu.clear_scheduled_progress(ctx);
                        runtime.daemon.gpu.release_background_borrow(ctx);
                    } else {
                        let pause_result = wire.pause_and_wait_quiet();
                        let wire_synced = pause_result.is_ok();
                        runtime.daemon.disarm_background_watchdog();
                        runtime.daemon.release_background_resource_lease_with_wire(
                            wire_synced.then_some(&mut *wire),
                            Some(ctx),
                        );
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        if let Err(error) = pause_result {
                            if !can_reuse_connection(&error) {
                                return Err(error);
                            }
                        }
                    }
                }
            }
            let roots = if inputs.iter().any(|input| input.local_primary) {
                let configured = runtime
                    .config
                    .roots
                    .iter()
                    .cloned()
                    .chain(panel::roots(&params.control_values));
                let mut roots = approved_roots(configured);
                let has_uncovered =
                    inputs
                        .iter()
                        .filter(|input| input.local_primary)
                        .any(|input| {
                            !roots
                                .iter()
                                .any(|root| Path::new(&input.path).starts_with(root))
                        });
                if has_uncovered {
                    if bulk
                        .indexed_roots
                        .as_ref()
                        .is_none_or(|(time, _)| time.elapsed() >= Duration::from_secs(10))
                    {
                        let indexed = match wire.indexed_roots() {
                            Ok(roots) => approved_roots(roots),
                            Err(error)
                                if error
                                    .downcast_ref::<RemoteError>()
                                    .is_some_and(|error| error.code == "unknown_command") =>
                            {
                                Vec::new()
                            }
                            Err(error) => return Err(error),
                        };
                        bulk.indexed_roots = Some((Instant::now(), indexed));
                    }
                    roots.extend(bulk.indexed_roots.as_ref().unwrap().1.iter().cloned());
                    roots.sort_unstable();
                    roots.dedup();
                }
                roots
            } else {
                Vec::new()
            };
            let mut persistent = BTreeMap::<&PathBuf, Vec<&Input>>::new();
            let mut ephemeral = Vec::new();
            for input in inputs {
                let root = input
                    .local_primary
                    .then(|| {
                        roots
                            .iter()
                            .filter(|root| Path::new(&input.path).starts_with(root))
                            .max_by_key(|root| root.components().count())
                    })
                    .flatten();
                if let Some(root) = root {
                    persistent.entry(root).or_default().push(input);
                } else if let Some(cached) = bulk.ephemeral.get(&input.path).filter(|cached| {
                    !wire.is_v2() && input.stamp.is_some() && cached.stamp == input.stamp
                }) {
                    results[input.index] = Outcome::done(Arc::clone(&cached.vector));
                } else {
                    ephemeral.push(input);
                }
            }

            if params.cache_only {
                // Each root gets its own call below so a dropped connection
                // cannot prevent subsequent roots from loading.
                restore.extend(
                    persistent
                        .into_iter()
                        .map(|(root, items)| (root.clone(), items)),
                );
                return Ok(());
            }

            // When the viewer newly enables GPU lending (including a fresh
            // lend_gpu_epoch when no batch ran while lending was off), wake
            // GPU-blocked roots once immediately without busy-spinning if VRAM
            // stays short.
            for root in persistent.keys() {
                if let Some(snapshot) = bulk.indexed.get_mut(*root) {
                    snapshot.begin_session(params.session);
                    if !params.lend_gpu {
                        snapshot.was_lending = false;
                    } else {
                        let new_activation = if params.lend_gpu_epoch != 0 {
                            params.lend_gpu_epoch != snapshot.last_lend_epoch
                        } else {
                            !snapshot.was_lending
                        };
                        if new_activation
                            && snapshot
                                .retry
                                .as_ref()
                                .is_some_and(|retry| retry.gpu_blocked)
                        {
                            snapshot.retry = None;
                        }
                        if params.lend_gpu_epoch != 0 {
                            snapshot.last_lend_epoch = params.lend_gpu_epoch;
                        }
                        snapshot.was_lending = true;
                    }
                }
            }

            // Give one root a slice per batch, rotating among the roots with work.
            // If one root currently owns the continuous background job, keep polling
            // it until it finishes or pauses so roots never contend on one borrow.
            // Roots that already have loaded vectors matching undelivered items in
            // this batch settle those items immediately without blocking on daemon RPCs.
            let active_background_root = bulk
                .indexed
                .iter()
                .find_map(|(root, snap)| snap.started_background_job.then(|| root.clone()));
            let next_root = persistent
                .iter()
                .filter(|(root, items)| {
                    bulk.indexed.get(**root).is_none_or(|snapshot| {
                        let fast_cached = snapshot.last_refresh.is_some()
                            && !snapshot.files_changed(items)
                            && snapshot.retry.is_none()
                            && snapshot.has_undelivered_rows(items);
                        !fast_cached
                            && (snapshot.files_changed(items)
                                || snapshot.retry.as_ref().map_or_else(
                                    || !snapshot.phase.settled(),
                                    |retry| Instant::now() >= retry.due,
                                ))
                    })
                })
                .min_by_key(|(root, _)| {
                    let is_active = active_background_root
                        .as_ref()
                        .is_some_and(|active| active == **root);
                    (
                        !is_active,
                        bulk.indexed
                            .get(**root)
                            .and_then(|snapshot| snapshot.last_attempt),
                    )
                })
                .map(|(root, _)| *root);
            let mut index_error = None;
            if let Some(root) = next_root {
                let other_owns_background = active_background_root
                    .as_ref()
                    .is_some_and(|active| active != root);
                // Sum progress and telemetry from all other known roots so multi-root
                // activity reports stay aggregate instead of alternating per root.
                let other_progress = bulk
                    .indexed
                    .iter()
                    .filter(|(other, _)| *other != root)
                    .filter_map(|(_, snap)| snap.progress())
                    .fold((0u64, 0u64), |(acc_done, acc_total), (done, total)| {
                        (
                            acc_done.saturating_add(done),
                            acc_total.saturating_add(total),
                        )
                    });
                let other_telemetry: Vec<RunTelemetry> = bulk
                    .indexed
                    .iter()
                    .filter(|(other, _)| *other != root)
                    .filter_map(|(_, snap)| snap.telemetry.clone())
                    .collect();
                let snapshot = bulk
                    .indexed
                    .entry(root.clone())
                    .or_insert_with(IndexSnapshot::new);
                snapshot.begin_session(params.session);
                if params.lend_gpu {
                    if params.lend_gpu_epoch != 0 {
                        snapshot.last_lend_epoch = params.lend_gpu_epoch;
                    }
                    snapshot.was_lending = true;
                } else {
                    snapshot.was_lending = false;
                }
                let items = &persistent[root];
                if snapshot.files_changed(items) {
                    snapshot.invalidate(items);
                }
                snapshot.last_attempt = Some(Instant::now());
                let error = snapshot
                    .step(
                        wire,
                        scope,
                        runtime,
                        ctx,
                        params.session,
                        root,
                        items,
                        params.lend_gpu,
                        other_owns_background,
                        other_progress,
                        &other_telemetry,
                    )
                    .err();
                scope.check()?;
                snapshot.observe_refreshed(scope, items, false)?;
                if let Some(error) = error {
                    snapshot.record_error(&error);
                    if !can_reuse_connection(&error) {
                        // A transport or framing error can leave unread bytes on the wire.
                        index_error = Some(error);
                    }
                }
            }
            for (root, items) in persistent {
                let Some(snapshot) = bulk.indexed.get_mut(root) else {
                    continue;
                };
                snapshot.deliver(root, items, results, false);
            }
            if let Some(error) = index_error {
                root_failure_reported = true;
                return Err(error);
            }
            if !ephemeral.is_empty() {
                if let Err(error) = embed_paths(
                    wire,
                    scope,
                    runtime,
                    ctx,
                    &mut bulk,
                    &ephemeral,
                    params.lend_gpu,
                    results,
                ) {
                    let outcome = rpc_outcome(&error);
                    for item in &ephemeral {
                        if results[item.index].state == EnricherItemState::Pending {
                            results[item.index].clone_from(&outcome);
                        }
                    }
                    if !can_reuse_connection(&error) {
                        root_failure_reported = true;
                        return Err(error);
                    }
                }
            }
            Ok(())
        });
        for (root, items) in restore {
            let Some(path) = root.to_str() else { continue };
            let read = runtime.daemon.with_bulk(scope, |wire| {
                bulk.sync_identity(runtime, ctx, wire);
                let snapshot = bulk
                    .indexed
                    .entry(root.clone())
                    .or_insert_with(IndexSnapshot::new);
                snapshot.begin_session(params.session);
                if items
                    .iter()
                    .any(|item| !snapshot.rows.contains_key(&item.path))
                    || snapshot.files_changed(&items)
                {
                    snapshot.refresh_vectors(wire, path, false)?;
                    snapshot.observe_refreshed(scope, &items, true)?;
                }
                Ok(())
            });
            if read.is_err() {
                // A failed cache read leaves missing rows pending. The host
                // schedules retries and normal indexing when allowed.
                scope.check()?;
            }
            if let Some(snapshot) = bulk.indexed.get_mut(&root) {
                snapshot.deliver(&root, items, results, true);
            }
        }
        let diagnostics = bulk
            .indexed
            .iter()
            .filter(|(root, _)| {
                inputs
                    .iter()
                    .any(|item| Path::new(&item.path).starts_with(root))
            })
            .map(|(root, index)| (root.to_string_lossy(), index.status()))
            .collect::<Vec<_>>();
        sections.extend(panel::indexing_section(&diagnostics));
        if !root_failure_reported {
            result?;
        }
        for input in inputs {
            let outcome = &mut results[input.index];
            if outcome.vector.is_some() && outcome.search_path.is_none() {
                outcome.search_path = Some(SearchPath {
                    path: input.path.clone(),
                    root: None,
                });
            }
        }
        Ok(())
    }

    impl IndexSnapshot {
        fn new() -> Self {
            Self {
                rows: BTreeMap::new(),
                vectors_cursor: None,
                vectors_generation: None,
                delivered_session: 0,
                delivered: BTreeSet::new(),
                started: SystemTime::now(),
                observed: BTreeMap::new(),
                failures: BTreeMap::new(),
                phase: IndexPhase::Indexing,
                size: SliceSize::default(),
                max_batch_size: INDEX_BATCH_SIZE,
                background_batch_size: BACKGROUND_BATCH_SIZE,
                remaining: None,
                estimate_totals: None,
                telemetry: None,
                started_background_job: false,
                background_request_id: None,
                paused_by_us: false,
                last_attempt: None,
                last_refresh: None,
                refresh_needed: true,
                retry: None,
                last_lend_epoch: 0,
                was_lending: false,
            }
        }

        fn on_root_paused(&mut self, daemon_resource_paused: bool) {
            self.started_background_job = false;
            self.phase = IndexPhase::Paused;
            if daemon_resource_paused {
                self.paused_by_us = true;
            }
        }

        fn refresh_vectors(
            &mut self,
            wire: &mut Wire<'_, '_>,
            root: &str,
            force_full: bool,
        ) -> Result<()> {
            let since = (!force_full && self.last_refresh.is_some())
                .then_some(self.vectors_cursor)
                .flatten();
            let mut page = wire.vectors_since(&[root], None, since)?;
            if page.incremental
                && self.vectors_generation.is_some()
                && page.generation != self.vectors_generation
            {
                page = wire.vectors_since(&[root], None, None)?;
            }
            if page.incremental {
                for (path, row) in page.rows {
                    self.rows.insert(path.clone(), row);
                    self.delivered.remove(&path);
                    self.failures.remove(&path);
                }
            } else {
                self.rows = page.rows;
                self.delivered.retain(|path| self.rows.contains_key(path));
                self.failures
                    .retain(|path, _| !self.rows.contains_key(path));
            }
            if let Some(cursor) = page.cursor {
                self.vectors_cursor = Some(cursor);
            }
            if let Some(generation) = page.generation {
                self.vectors_generation = Some(generation);
            }
            self.last_refresh = Some(Instant::now());
            self.refresh_needed = false;
            Ok(())
        }

        fn apply_failures(&mut self) {
            for (path, reason) in &self.failures {
                self.rows
                    .entry(path.clone())
                    .or_insert_with(|| Row::Failed(reason.clone()));
            }
        }

        fn mark_telemetry_complete(&mut self) {
            if let Some(telemetry) = &mut self.telemetry {
                telemetry.eta_seconds = None;
                for detail in &mut telemetry.details {
                    detail.done_count = detail.total_count;
                    detail.done_bytes = detail.total_bytes;
                }
            }
        }

        fn combined_telemetry(&self, other: &[RunTelemetry]) -> Option<RunTelemetry> {
            RunTelemetry::merge(other.iter().chain(self.telemetry.iter()))
        }

        fn has_undelivered_rows(&self, inputs: &[&Input]) -> bool {
            inputs.iter().any(|input| {
                !self.changed(input)
                    && self.rows.contains_key(&input.path)
                    && !self.delivered.contains(&input.path)
            })
        }

        fn changed(&self, input: &Input) -> bool {
            if let Some(previous) = self.observed.get(&input.path) {
                return Some(previous) != input.stamp.as_ref();
            }
            fs::metadata(&input.path)
                .and_then(|meta| meta.modified())
                .is_ok_and(|time| time > self.started)
                || (matches!(self.phase, IndexPhase::Complete)
                    && !self.rows.contains_key(&input.path))
        }

        fn files_changed(&self, inputs: &[&Input]) -> bool {
            inputs.iter().any(|input| self.changed(input))
        }

        fn invalidate(&mut self, inputs: &[&Input]) {
            // Keep the previous stamp until observe_refreshed verifies the new row.
            for input in inputs
                .iter()
                .filter(|input| self.changed(input))
                .copied()
                .collect::<Vec<_>>()
            {
                self.rows.remove(&input.path);
                self.delivered.remove(&input.path);
                self.failures.remove(&input.path);
            }
            self.started = SystemTime::now();
            self.vectors_cursor = None;
            self.remaining = None;
            self.estimate_totals = None;
            self.refresh_needed = true;
            self.retry = None;
            if self.phase.settled() {
                self.phase = IndexPhase::Indexing;
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn step(
            &mut self,
            wire: &mut Wire<'_, '_>,
            scope: &Scope<'_>,
            runtime: &Runtime,
            ctx: &PluginContext,
            session: u64,
            root: &Path,
            inputs: &[&Input],
            lend_gpu: bool,
            other_owns_background: bool,
            other_progress: (u64, u64),
            other_telemetry: &[RunTelemetry],
        ) -> Result<()> {
            let combine = |own: Option<(u64, u64)>| {
                own.map(|(done, total)| {
                    (
                        other_progress.0.saturating_add(done),
                        other_progress.1.saturating_add(total),
                    )
                })
            };
            let root = root.to_str().context("Indexed root is not UTF-8")?;
            if runtime.config.auto_index == "off" {
                self.refresh_vectors(wire, root, false)?;
                self.remaining = Some(0);
                self.phase = IndexPhase::Complete;
                self.retry = None;
                self.mark_telemetry_complete();
                let telemetry = self.combined_telemetry(other_telemetry);
                runtime
                    .daemon
                    .index_progress(ctx, combine(self.progress()), telemetry.as_ref());
                return Ok(());
            }
            // Only call `estimate` (a full directory walk in media-index) when the
            // remaining count is unknown; subsequent slices track `step.remaining`
            // or live `status.indexing.requests[]` progress.
            let estimate = wire.is_v2() && self.remaining.is_none();
            let follow_job = self.started_background_job
                || self.retry.is_some()
                || matches!(self.phase, IndexPhase::Paused | IndexPhase::Running);
            let check = match wire.pending_files_with_telemetry(
                root,
                estimate,
                follow_job,
                self.estimate_totals.as_ref(),
                self.background_request_id.as_ref(),
            ) {
                Ok(check) => check,
                Err(error) => {
                    if self.started_background_job {
                        let wire_synced = if can_reuse_connection(&error) {
                            wire.pause_and_wait_quiet().is_ok()
                        } else {
                            runtime.daemon.pause_background_best_effort();
                            false
                        };
                        self.started_background_job = false;
                        self.paused_by_us = true;
                        self.phase = IndexPhase::Paused;
                        runtime.daemon.disarm_background_watchdog();
                        let release_wire = wire_synced.then_some(&mut *wire);
                        runtime
                            .daemon
                            .release_background_resource_lease_with_wire(release_wire, Some(ctx));
                        runtime.daemon.gpu.release_background_borrow(ctx);
                    }
                    return Err(error);
                }
            };
            if let Some(totals) = check.estimate_totals {
                self.estimate_totals = Some(totals);
            }
            if let Some(telemetry) = check.telemetry {
                self.telemetry = Some(telemetry);
            } else if check.scanning {
                if let Some(telemetry) = &mut self.telemetry {
                    telemetry.eta_seconds = None;
                }
            }
            if let Some(run_remaining) = check.run_remaining {
                self.remaining = Some(run_remaining);
            }
            if !check.failed_paths.is_empty() {
                self.failures.extend(check.failed_paths);
            }
            let host_scheduled = ctx.host_supports(HOST_CAP_RESOURCE_SCHEDULER);
            let next_phase = match check.pending {
                RootPending::Paused => {
                    if self.paused_by_us
                        && (lend_gpu || host_scheduled)
                        && !other_owns_background
                        && !runtime.daemon.is_closing()
                        && !runtime.daemon.is_resource_paused()
                        && wire.is_v2()
                        && runtime.config.device != "cpu"
                    {
                        let telemetry = self.combined_telemetry(other_telemetry);
                        runtime.daemon.prepare_background_gpu(
                            wire,
                            ctx,
                            session,
                            combine(self.progress()),
                            telemetry.as_ref(),
                            lend_gpu,
                        )?;
                        let resume_result = match runtime.daemon.begin_gpu_start() {
                            Ok(_start_guard) => wire.resume_indexing_background(),
                            Err(err) => {
                                runtime.daemon.gpu.clear_scheduled_progress(ctx);
                                return Err(err);
                            }
                        };
                        match resume_result {
                            Ok(start) => {
                                self.paused_by_us = false;
                                if let Some(req) = start.request {
                                    self.background_request_id = Some(req);
                                }
                                if matches!(start.state.as_str(), "running" | "waiting") {
                                    self.started_background_job = true;
                                    self.phase = IndexPhase::Running;
                                    self.retry = None;
                                    runtime.daemon.arm_background_watchdog(ctx);
                                    return self.poll_background_job(
                                        wire,
                                        scope,
                                        runtime,
                                        ctx,
                                        root,
                                        inputs,
                                        other_progress,
                                        other_telemetry,
                                    );
                                }
                                runtime.daemon.disarm_background_watchdog();
                                runtime.daemon.release_background_resource_lease_with_wire(
                                    Some(wire),
                                    Some(ctx),
                                );
                                runtime.daemon.gpu.release_background_borrow(ctx);
                                self.refresh_needed = true;
                                IndexPhase::Indexing
                            }
                            Err(error) => {
                                let wire_synced = if !can_reuse_connection(&error) {
                                    runtime.daemon.pause_background_best_effort();
                                    false
                                } else {
                                    wire.pause_and_wait_quiet().is_ok()
                                };
                                runtime.daemon.disarm_background_watchdog();
                                let release_wire = wire_synced.then_some(&mut *wire);
                                runtime.daemon.release_background_resource_lease_with_wire(
                                    release_wire,
                                    Some(ctx),
                                );
                                runtime.daemon.gpu.release_background_borrow(ctx);
                                return Err(error);
                            }
                        }
                    } else {
                        if self.started_background_job {
                            let resource_paused = runtime.daemon.is_resource_paused();
                            self.on_root_paused(
                                resource_paused || runtime.daemon.take_scheduler_paused(),
                            );
                            runtime.daemon.disarm_background_watchdog();
                            if !resource_paused {
                                runtime.daemon.release_background_resource_lease_with_wire(
                                    Some(wire),
                                    Some(ctx),
                                );
                            } else {
                                runtime.daemon.gpu.clear_scheduled_progress(ctx);
                            }
                            runtime.daemon.gpu.release_background_borrow(ctx);
                        }
                        IndexPhase::Paused
                    }
                }
                RootPending::Running => {
                    if self.started_background_job
                        && (lend_gpu || host_scheduled)
                        && !runtime.daemon.is_resource_paused()
                    {
                        let telemetry = self.combined_telemetry(other_telemetry);
                        if runtime.daemon.has_active_resource_lease() {
                            runtime.daemon.gpu.report_scheduled_progress(
                                ctx,
                                combine(self.progress()),
                                telemetry.as_ref(),
                            );
                        } else {
                            runtime.daemon.gpu.update_background_borrow(
                                ctx,
                                combine(self.progress()),
                                telemetry.as_ref(),
                            );
                        }
                        runtime.daemon.arm_background_watchdog(ctx);
                        return self.poll_background_job(
                            wire,
                            scope,
                            runtime,
                            ctx,
                            root,
                            inputs,
                            other_progress,
                            other_telemetry,
                        );
                    }
                    IndexPhase::Running
                }
                RootPending::Failed(reason) => {
                    if self.started_background_job {
                        self.started_background_job = false;
                        self.background_request_id = None;
                        runtime.daemon.disarm_background_watchdog();
                        runtime
                            .daemon
                            .release_background_resource_lease_with_wire(Some(wire), Some(ctx));
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        if is_oom_message(&reason)
                            && self.background_batch_size > 1
                            && (lend_gpu || host_scheduled)
                        {
                            self.background_batch_size = (self.background_batch_size / 2).max(1);
                            self.retry = None;
                            self.phase = IndexPhase::Indexing;
                            return Ok(());
                        }
                    }
                    IndexPhase::Failed(reason)
                }
                pending => {
                    if self.started_background_job {
                        self.started_background_job = false;
                        self.background_request_id = None;
                        self.paused_by_us = false;
                        runtime.daemon.disarm_background_watchdog();
                        runtime
                            .daemon
                            .release_background_resource_lease_with_wire(Some(wire), Some(ctx));
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        self.refresh_needed = true;
                    }
                    let remaining = match pending {
                        RootPending::Remaining(count) => Some(count),
                        _ => self.remaining,
                    };
                    // Unknown counts or initial hydration load existing vectors once
                    // before deciding whether an indexing slice is needed.
                    if self.last_refresh.is_none()
                        || (self.refresh_needed && matches!(remaining, None | Some(0)))
                    {
                        self.refresh_vectors(wire, root, false)?;
                    }
                    self.apply_failures();
                    let all_present = !inputs.is_empty()
                        && inputs
                            .iter()
                            .all(|input| self.rows.contains_key(&input.path));
                    // Persist the known estimate before inference so a GPU-blocked
                    // failure keeps this root's progress in multi-root aggregates.
                    self.remaining = remaining;
                    if remaining == Some(0) || (remaining.is_none() && all_present) {
                        self.phase = IndexPhase::Complete;
                        self.retry = None;
                        self.mark_telemetry_complete();
                        let telemetry = self.combined_telemetry(other_telemetry);
                        runtime.daemon.index_progress(
                            ctx,
                            combine(self.progress()),
                            telemetry.as_ref(),
                        );
                        return Ok(());
                    }
                    // If the loaded snapshot already satisfies undelivered items in this
                    // batch (e.g. after a restart), settle them immediately instead of
                    // blocking behind an indexing slice first.
                    if self.has_undelivered_rows(inputs) {
                        self.phase = IndexPhase::Indexing;
                        self.retry = None;
                        let telemetry = self.combined_telemetry(other_telemetry);
                        runtime.daemon.index_progress(
                            ctx,
                            combine(self.progress()),
                            telemetry.as_ref(),
                        );
                        return Ok(());
                    }
                    let use_background = (lend_gpu || host_scheduled)
                        && !other_owns_background
                        && !runtime.daemon.is_closing()
                        && !runtime.daemon.is_resource_paused()
                        && wire.is_v2()
                        && runtime.config.device != "cpu"
                        && remaining.is_some_and(|count| count > BACKGROUND_INDEX_THRESHOLD);
                    if use_background {
                        let telemetry = self.combined_telemetry(other_telemetry);
                        runtime.daemon.prepare_background_gpu(
                            wire,
                            ctx,
                            session,
                            combine(self.progress()),
                            telemetry.as_ref(),
                            lend_gpu,
                        )?;
                        let start_result = match runtime.daemon.begin_gpu_start() {
                            Ok(_start_guard) => {
                                wire.start_background_index(root, self.background_batch_size, "gpu")
                            }
                            Err(err) => {
                                runtime.daemon.gpu.clear_scheduled_progress(ctx);
                                return Err(err);
                            }
                        };
                        match start_result {
                            Ok(start) => {
                                if matches!(start.state.as_str(), "idle" | "completed" | "done")
                                    || start.remaining == Some(0)
                                {
                                    runtime.daemon.disarm_background_watchdog();
                                    runtime.daemon.release_background_resource_lease_with_wire(
                                        Some(wire),
                                        Some(ctx),
                                    );
                                    runtime.daemon.gpu.release_background_borrow(ctx);
                                    self.refresh_vectors(wire, root, false)?;
                                    self.apply_failures();
                                    self.remaining = start.remaining.or(Some(0));
                                    if self.remaining == Some(0) {
                                        self.phase = IndexPhase::Complete;
                                        self.mark_telemetry_complete();
                                    } else {
                                        self.phase = IndexPhase::Indexing;
                                    }
                                    self.retry = None;
                                    let telemetry = self.combined_telemetry(other_telemetry);
                                    runtime.daemon.index_progress(
                                        ctx,
                                        combine(self.progress()),
                                        telemetry.as_ref(),
                                    );
                                    return Ok(());
                                }
                                self.started_background_job = true;
                                self.background_request_id = start.request;
                                self.paused_by_us = false;
                                self.phase = IndexPhase::Running;
                                self.retry = None;
                                runtime.daemon.arm_background_watchdog(ctx);
                                return self.poll_background_job(
                                    wire,
                                    scope,
                                    runtime,
                                    ctx,
                                    root,
                                    inputs,
                                    other_progress,
                                    other_telemetry,
                                );
                            }
                            Err(error) => {
                                if !can_reuse_connection(&error) {
                                    // Reply may have been lost after the daemon accepted the job.
                                    runtime.daemon.pause_background_best_effort();
                                    self.paused_by_us = true;
                                }
                                runtime.daemon.disarm_background_watchdog();
                                let release_wire =
                                    can_reuse_connection(&error).then_some(&mut *wire);
                                runtime.daemon.release_background_resource_lease_with_wire(
                                    release_wire,
                                    Some(ctx),
                                );
                                runtime.daemon.gpu.release_background_borrow(ctx);
                                if is_cuda_oom(&error)
                                    && self.background_batch_size > 1
                                    && can_reuse_connection(&error)
                                {
                                    self.background_batch_size =
                                        (self.background_batch_size / 2).max(1);
                                }
                                return Err(error);
                            }
                        }
                    }
                    let max_files = if lend_gpu {
                        LEND_GPU_MAX_SLICE_FILES
                    } else {
                        IDLE_MAX_SLICE_FILES
                    };
                    let progress = combine(self.progress());
                    let telemetry = self.combined_telemetry(other_telemetry);
                    let (target_files, step, elapsed) = loop {
                        scope.check()?;
                        let min_files = if lend_gpu { self.max_batch_size } else { 1 };
                        let target_files = self
                            .size
                            .count
                            .clamp(min_files, max_files)
                            .min(remaining.unwrap_or(usize::MAX))
                            .max(1);
                        let batch_size = target_files.min(self.max_batch_size).max(1);
                        let steps = target_files.div_ceil(batch_size);
                        match runtime.daemon.background_inference(
                            wire,
                            ctx,
                            target_files,
                            progress,
                            telemetry.as_ref(),
                            lend_gpu,
                            |wire, device| {
                                let start = Instant::now();
                                let step = wire.index_folders(root, steps, batch_size, device)?;
                                Ok((step, start.elapsed()))
                            },
                        ) {
                            Ok((step, elapsed)) => break (target_files, step, elapsed),
                            Err(error)
                                if batch_size > 1
                                    && is_cuda_oom(&error)
                                    && can_reuse_connection(&error) =>
                            {
                                self.max_batch_size = (batch_size / 2).max(1);
                                self.size.count = self
                                    .size
                                    .count
                                    .min(self.max_batch_size.saturating_mul(4))
                                    .max(1);
                            }
                            Err(error) => return Err(error),
                        }
                    };
                    self.refresh_needed |= step.indexed > 0;
                    self.failures.extend(step.errors);
                    let stalled = step.indexed == 0
                        && self.remaining.is_some_and(|old| step.remaining >= old);
                    if !matches!(step.state.as_str(), "paused" | "running" | "waiting") {
                        self.remaining = Some(step.remaining);
                    }
                    match step.state.as_str() {
                        "paused" => IndexPhase::Paused,
                        "running" | "waiting" => IndexPhase::Running,
                        "failed" => {
                            IndexPhase::Failed(format!("media-index could not index {root}"))
                        }
                        _ if step.remaining == 0 => IndexPhase::Complete,
                        _ if stalled => IndexPhase::Stalled,
                        _ => {
                            let target_time = if lend_gpu {
                                runtime.config.batch_time.max(LEND_GPU_MIN_SLICE_TIME)
                            } else {
                                runtime.config.batch_time
                            };
                            self.size.count = target_files;
                            self.size.observe(elapsed, target_time, max_files);
                            IndexPhase::Indexing
                        }
                    }
                }
            };
            self.refresh_needed |= self.phase != next_phase;
            self.phase = next_phase;
            let external_progress = matches!(self.phase, IndexPhase::Paused | IndexPhase::Running)
                && self
                    .last_refresh
                    .is_some_and(|last| last.elapsed() >= EXTERNAL_PROGRESS_INTERVAL);
            if self.refresh_needed || external_progress {
                self.refresh_vectors(wire, root, false)?;
            }
            self.apply_failures();
            if matches!(self.phase, IndexPhase::Complete) {
                self.mark_telemetry_complete();
            }
            self.retry = None;
            let telemetry = self.combined_telemetry(other_telemetry).map(|t| {
                if matches!(self.phase, IndexPhase::Running | IndexPhase::Indexing) {
                    t
                } else {
                    t.without_eta()
                }
            });
            runtime
                .daemon
                .index_progress(ctx, combine(self.progress()), telemetry.as_ref());
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn poll_background_job(
            &mut self,
            wire: &mut Wire<'_, '_>,
            scope: &Scope<'_>,
            runtime: &Runtime,
            ctx: &PluginContext,
            root: &str,
            inputs: &[&Input],
            other_progress: (u64, u64),
            other_telemetry: &[RunTelemetry],
        ) -> Result<()> {
            let combine = |own: Option<(u64, u64)>| {
                own.map(|(done, total)| {
                    (
                        other_progress.0.saturating_add(done),
                        other_progress.1.saturating_add(total),
                    )
                })
            };
            let budget_start = Instant::now();
            loop {
                let sleep_until = Instant::now() + BACKGROUND_POLL_INTERVAL;
                while Instant::now() < sleep_until {
                    if runtime.daemon.is_resource_paused() {
                        self.started_background_job = false;
                        self.paused_by_us = true;
                        self.phase = IndexPhase::Paused;
                        runtime.daemon.disarm_background_watchdog();
                        runtime.daemon.gpu.clear_scheduled_progress(ctx);
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        return Ok(());
                    }
                    if let Err(cancel_err) = scope.check() {
                        let wire_synced = wire.pause_and_wait_quiet().is_ok();
                        self.started_background_job = false;
                        self.paused_by_us = true;
                        self.phase = IndexPhase::Paused;
                        runtime.daemon.disarm_background_watchdog();
                        runtime.daemon.release_background_resource_lease_with_wire(
                            wire_synced.then_some(&mut *wire),
                            Some(ctx),
                        );
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        return Err(cancel_err);
                    }
                    let rem = sleep_until.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    std::thread::sleep(rem.min(POLL_SLICE));
                }
                let check = match wire.pending_files_with_telemetry(
                    root,
                    false,
                    true,
                    self.estimate_totals.as_ref(),
                    self.background_request_id.as_ref(),
                ) {
                    Ok(check) => check,
                    Err(error) => {
                        let wire_synced = if can_reuse_connection(&error) {
                            wire.pause_and_wait_quiet().is_ok()
                        } else {
                            runtime.daemon.pause_background_best_effort();
                            false
                        };
                        self.started_background_job = false;
                        self.paused_by_us = true;
                        self.phase = IndexPhase::Paused;
                        runtime.daemon.disarm_background_watchdog();
                        let release_wire = wire_synced.then_some(&mut *wire);
                        runtime
                            .daemon
                            .release_background_resource_lease_with_wire(release_wire, Some(ctx));
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        return Err(error);
                    }
                };
                if let Some(telemetry) = check.telemetry {
                    self.telemetry = Some(telemetry);
                } else if check.scanning {
                    if let Some(telemetry) = &mut self.telemetry {
                        telemetry.eta_seconds = None;
                    }
                }
                if let Some(run_remaining) = check.run_remaining {
                    self.remaining = Some(run_remaining);
                }
                if !check.failed_paths.is_empty() {
                    self.failures.extend(check.failed_paths);
                }
                if let Err(error) = self.refresh_vectors(wire, root, false) {
                    let wire_synced = if can_reuse_connection(&error) {
                        wire.pause_and_wait_quiet().is_ok()
                    } else {
                        runtime.daemon.pause_background_best_effort();
                        false
                    };
                    self.started_background_job = false;
                    self.paused_by_us = true;
                    self.phase = IndexPhase::Paused;
                    runtime.daemon.disarm_background_watchdog();
                    let release_wire = wire_synced.then_some(&mut *wire);
                    runtime
                        .daemon
                        .release_background_resource_lease_with_wire(release_wire, Some(ctx));
                    runtime.daemon.gpu.release_background_borrow(ctx);
                    return Err(error);
                }
                self.apply_failures();
                match check.pending {
                    RootPending::Running => {
                        self.phase = IndexPhase::Running;
                        let telemetry = self.combined_telemetry(other_telemetry);
                        if runtime.daemon.has_active_resource_lease() {
                            runtime.daemon.gpu.report_scheduled_progress(
                                ctx,
                                combine(self.progress()),
                                telemetry.as_ref(),
                            );
                        } else {
                            runtime.daemon.gpu.update_background_borrow(
                                ctx,
                                combine(self.progress()),
                                telemetry.as_ref(),
                            );
                        }
                        if self.has_undelivered_rows(inputs)
                            || budget_start.elapsed() >= BACKGROUND_POLL_BUDGET
                        {
                            return Ok(());
                        }
                    }
                    RootPending::Paused => {
                        let resource_paused = runtime.daemon.is_resource_paused();
                        self.on_root_paused(
                            resource_paused || runtime.daemon.take_scheduler_paused(),
                        );
                        runtime.daemon.disarm_background_watchdog();
                        if !resource_paused {
                            runtime
                                .daemon
                                .release_background_resource_lease_with_wire(Some(wire), Some(ctx));
                        } else {
                            runtime.daemon.gpu.clear_scheduled_progress(ctx);
                        }
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        let telemetry = self
                            .combined_telemetry(other_telemetry)
                            .map(|t| t.without_eta());
                        runtime.daemon.index_progress(
                            ctx,
                            combine(self.progress()),
                            telemetry.as_ref(),
                        );
                        return Ok(());
                    }
                    RootPending::Failed(reason) => {
                        self.started_background_job = false;
                        self.background_request_id = None;
                        runtime.daemon.disarm_background_watchdog();
                        runtime
                            .daemon
                            .release_background_resource_lease_with_wire(Some(wire), Some(ctx));
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        if is_oom_message(&reason) && self.background_batch_size > 1 {
                            self.background_batch_size = (self.background_batch_size / 2).max(1);
                            self.phase = IndexPhase::Indexing;
                            self.retry = None;
                            return Ok(());
                        }
                        self.phase = IndexPhase::Failed(reason);
                        let telemetry = self
                            .combined_telemetry(other_telemetry)
                            .map(|t| t.without_eta());
                        runtime.daemon.index_progress(
                            ctx,
                            combine(self.progress()),
                            telemetry.as_ref(),
                        );
                        return Ok(());
                    }
                    RootPending::Remaining(rem) => {
                        self.started_background_job = false;
                        self.background_request_id = None;
                        self.paused_by_us = false;
                        self.remaining = Some(rem);
                        runtime.daemon.disarm_background_watchdog();
                        runtime
                            .daemon
                            .release_background_resource_lease_with_wire(Some(wire), Some(ctx));
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        if rem == 0 {
                            self.phase = IndexPhase::Complete;
                            self.mark_telemetry_complete();
                        } else {
                            self.phase = IndexPhase::Indexing;
                        }
                        let telemetry = self
                            .combined_telemetry(other_telemetry)
                            .map(|t| t.without_eta());
                        runtime.daemon.index_progress(
                            ctx,
                            combine(self.progress()),
                            telemetry.as_ref(),
                        );
                        return Ok(());
                    }
                    RootPending::Unknown => {
                        self.started_background_job = false;
                        self.background_request_id = None;
                        self.paused_by_us = false;
                        runtime.daemon.disarm_background_watchdog();
                        runtime
                            .daemon
                            .release_background_resource_lease_with_wire(Some(wire), Some(ctx));
                        runtime.daemon.gpu.release_background_borrow(ctx);
                        let all_present = !inputs.is_empty()
                            && inputs
                                .iter()
                                .all(|input| self.rows.contains_key(&input.path));
                        if all_present {
                            self.remaining = Some(0);
                            self.phase = IndexPhase::Complete;
                            self.mark_telemetry_complete();
                        } else {
                            self.phase = IndexPhase::Indexing;
                        }
                        let telemetry = self
                            .combined_telemetry(other_telemetry)
                            .map(|t| t.without_eta());
                        runtime.daemon.index_progress(
                            ctx,
                            combine(self.progress()),
                            telemetry.as_ref(),
                        );
                        return Ok(());
                    }
                }
            }
        }

        fn progress(&self) -> Option<(u64, u64)> {
            let done = self.rows.len() as u64;
            self.remaining
                .map(|remaining| (done, done.saturating_add(remaining as u64)))
        }

        fn record_error(&mut self, error: &anyhow::Error) {
            if matches!(self.phase, IndexPhase::Failed(_)) {
                self.retry = None;
            } else if !is_retryable(error) {
                self.phase = IndexPhase::Failed(format!("{error:#}"));
                self.retry = None;
            } else {
                self.refresh_needed = true;
                let delay = self.retry.as_ref().map_or(ROOT_RETRY_MIN, |retry| {
                    (retry.delay * 2).min(ROOT_RETRY_MAX)
                });
                self.retry = Some(IndexRetry {
                    due: Instant::now() + delay,
                    delay,
                    reason: format!("{error:#}"),
                    gpu_blocked: error.is::<GpuBlocked>() || is_cuda_oom(error),
                });
            }
        }

        fn status(&self) -> String {
            let ready = self
                .rows
                .values()
                .filter(|row| matches!(row, Row::Ready(_)))
                .count();
            let total = self.rows.len().saturating_add(self.remaining.unwrap_or(0));
            let progress = if self.remaining.is_some() {
                format!("{ready} / {total}")
            } else {
                ready.to_string()
            };
            if let Some(retry) = &self.retry {
                return format!("Indexing {progress} · retrying · {}", retry.reason);
            }
            match &self.phase {
                IndexPhase::Indexing | IndexPhase::Running => format!("Indexing {progress}"),
                IndexPhase::Paused => format!("Indexing paused · {progress}"),
                IndexPhase::Complete if self.failures.is_empty() => format!("Indexed {progress}"),
                IndexPhase::Complete => {
                    format!("Indexed {progress} · {} failed", self.failures.len())
                }
                IndexPhase::Stalled => format!("Indexing stalled · {progress}"),
                IndexPhase::Failed(reason) => format!("Indexing failed · {reason}"),
            }
        }
    }

    fn needs_path_embedding(path: &str, known: Option<&str>, scope: &Scope<'_>) -> Result<bool> {
        if !Path::new(path).is_file() {
            return Ok(false);
        }
        let Some(known) = known else {
            return Ok(true);
        };
        Ok(file_sha256(path, scope)?.is_some_and(|actual| actual != known))
    }

    fn file_sha256(path: &str, scope: &Scope<'_>) -> Result<Option<String>> {
        let Ok(mut file) = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)
        else {
            return Ok(None);
        };
        if !file.metadata().is_ok_and(|meta| meta.is_file()) {
            return Ok(None);
        }
        let mut sha256 = Sha256::new();
        let mut buffer = [0; 64 * 1024];
        loop {
            scope.check()?;
            let count = match file.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Ok(None),
            };
            sha256.update(&buffer[..count]);
        }
        Ok(Some(hex::encode(sha256.finalize())))
    }

    #[allow(clippy::too_many_arguments)]
    fn embed_paths(
        wire: &mut Wire<'_, '_>,
        scope: &Scope<'_>,
        runtime: &Runtime,
        ctx: &PluginContext,
        bulk: &mut BulkState,
        inputs: &[&Input],
        lend_gpu: bool,
        results: &mut [Outcome],
    ) -> Result<()> {
        let mut by_path = BTreeMap::<&str, Vec<&Input>>::new();
        for input in inputs {
            by_path.entry(&input.path).or_default().push(input);
        }
        let mut batches = by_path.into_iter().peekable();
        let budget_start = Instant::now();
        let mut completed_any = false;
        while batches.peek().is_some() {
            if runtime.daemon.is_resource_paused() {
                break;
            }
            if completed_any && budget_start.elapsed() >= EPHEMERAL_BATCH_BUDGET {
                break;
            }
            scope.check()?;
            let start = Instant::now();
            let batch: Vec<_> = batches.by_ref().take(bulk.path_batch_size.count).collect();
            let paths: Vec<_> = batch.iter().map(|(path, _)| (*path).to_owned()).collect();
            let known: BTreeMap<_, _> = batch
                .iter()
                .filter_map(|(path, _)| {
                    Some((*path, bulk.ephemeral.get(*path)?.vector.sha256.as_deref()?))
                })
                .collect();
            let mut may_infer = false;
            if runtime.config.device != "cpu" {
                for path in &paths {
                    if needs_path_embedding(path, known.get(path.as_str()).copied(), scope)? {
                        may_infer = true;
                        break;
                    }
                }
            }
            let mut reply = if may_infer {
                match runtime.daemon.background_inference(
                    wire,
                    ctx,
                    paths.len(),
                    None,
                    None,
                    lend_gpu,
                    |wire, device| wire.embed_paths(&paths, &known, device),
                ) {
                    Ok(reply) => reply,
                    Err(error) => {
                        if is_cuda_oom(&error) && bulk.path_batch_size.count > 1 {
                            bulk.path_batch_size.count = (bulk.path_batch_size.count / 2).max(1);
                        }
                        return Err(error);
                    }
                }
            } else {
                wire.embed_paths(&paths, &known, "cpu")?
            };
            let retry_paths: Vec<_> = paths
                .iter()
                .filter(|path| {
                    matches!(reply.get(*path), Some(Row::Unchanged { space, sha256 })
                    if matching_digest(&bulk.ephemeral, path, space, sha256).is_none())
                })
                .cloned()
                .collect();
            for path in &retry_paths {
                bulk.ephemeral.remove(path);
            }
            let retry_error = if retry_paths.is_empty() {
                None
            } else {
                match runtime.daemon.background_inference(
                    wire,
                    ctx,
                    retry_paths.len(),
                    None,
                    None,
                    lend_gpu,
                    |wire, device| wire.embed_paths(&retry_paths, &BTreeMap::new(), device),
                ) {
                    Ok(mut retry) => {
                        for path in &retry_paths {
                            reply.remove(path);
                            if let Some(row) = retry.remove(path) {
                                reply.insert(path.clone(), row);
                            }
                        }
                        None
                    }
                    Err(error) => Some(error),
                }
            };
            let retry_outcome = retry_error.as_ref().map(rpc_outcome);
            for (path, items) in batch {
                let outcome = match reply.remove(path) {
                    _ if retry_outcome.is_some()
                        && retry_paths.iter().any(|retry| retry == path) =>
                    {
                        retry_outcome.as_ref().unwrap().clone()
                    }
                    Some(Row::Ready(vector)) => {
                        bulk.ephemeral.insert(
                            path.to_owned(),
                            Cached {
                                stamp: items[0].stamp.clone(),
                                vector: Arc::clone(&vector),
                            },
                        );
                        Outcome::done(vector)
                    }
                    Some(
                        ref row @ Row::Unchanged {
                            ref space,
                            ref sha256,
                        },
                    ) => matching_digest(&bulk.ephemeral, path, space, sha256).map_or_else(
                        || Outcome::from_row(row),
                        |cached| Outcome::done(Arc::clone(&cached.vector)),
                    ),
                    Some(row) => {
                        bulk.ephemeral.remove(path);
                        Outcome::from_row(&row)
                    }
                    None => {
                        bulk.ephemeral.remove(path);
                        Outcome::not_applicable("File has no embedding")
                    }
                };
                for item in items {
                    results[item.index].clone_from(&outcome);
                }
            }
            if let Some(error) = retry_error {
                return Err(error);
            }
            bulk.path_batch_size
                .observe(start.elapsed(), runtime.config.batch_time, 32);
            completed_any = true;
        }
        Ok(())
    }

    fn is_oom_message(message: &str) -> bool {
        let lower = message.to_ascii_lowercase();
        lower.contains("cuda out of memory")
            || lower.contains("out of memory")
            || lower.contains("outofmemoryerror")
            || lower.contains("cublas_status_alloc_failed")
    }

    fn matching_digest<'a>(
        cache: &'a BTreeMap<String, Cached>,
        path: &str,
        space: &crate::store::Space,
        sha256: &Option<String>,
    ) -> Option<&'a Cached> {
        cache.get(path).filter(|cached| {
            &cached.vector.space == space && sha256.is_some() && &cached.vector.sha256 == sha256
        })
    }

    struct SliceSize {
        count: usize,
    }

    impl Default for SliceSize {
        fn default() -> Self {
            Self { count: 1 }
        }
    }

    impl SliceSize {
        fn observe(&mut self, elapsed: Duration, target: Duration, max: usize) {
            let ratio = (target.as_secs_f64() / elapsed.as_secs_f64()).clamp(0.25, 2.0);
            self.count = ((self.count as f64 * ratio).round() as usize).clamp(1, max);
        }
    }

    #[cfg(test)]
    mod unix_tests {
        use super::*;

        #[test]
        fn scheduler_paused_root_sets_paused_by_us_while_external_pause_does_not() {
            let mut snap = IndexSnapshot::new();
            snap.started_background_job = true;
            snap.paused_by_us = false;
            snap.phase = IndexPhase::Running;

            // Scheduler-initiated preemption marks `paused_by_us = true` so `step()` resumes
            // once `plugin.resource_resume` clears `daemon.is_resource_paused()`.
            snap.on_root_paused(true);
            assert!(!snap.started_background_job);
            assert_eq!(snap.phase, IndexPhase::Paused);
            assert!(snap.paused_by_us);

            // External daemon pause (not resource-paused) leaves `paused_by_us` untouched.
            let mut ext = IndexSnapshot::new();
            ext.started_background_job = true;
            ext.paused_by_us = false;
            ext.phase = IndexPhase::Running;
            ext.on_root_paused(false);
            assert!(!ext.started_background_job);
            assert_eq!(ext.phase, IndexPhase::Paused);
            assert!(!ext.paused_by_us);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_fallback_is_explicitly_not_applicable() {
        assert_eq!(
            unix_only(),
            EnricherItemState::NotApplicable {
                reason: "media-index is Unix-only".into()
            }
        );
    }
}
