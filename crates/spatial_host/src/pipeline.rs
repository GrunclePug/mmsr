use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use anyhow::Result;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use spatial_api::{
    ControlPanel, ControlPersist, ControlValue, ControlValues, ControlWidget, LocalActionKind,
    ProjectionPage, ProjectionRequest, SourceEntry, StatLine, UrlCatalog, ViewKeyInput,
    ViewportRequest, ViewportTrigger,
};
use spatial_plugin_protocol::content::{methods::*, SelectorMatch};
use spatial_plugin_protocol::panel_ast::{strip_plugin_controls, PluginSectionInput};
use spatial_plugin_protocol::{
    CanonicalPluginId, EnrichBatchParams, EnrichBatchResult, EnrichItemOutput, EnricherDecl,
    EnricherItemState, EnricherResource, EnsureLocalSourceResult, FacetColumn, FacetSchema,
    HostUnprojectParams, ItemKey, LayoutFacetInputs, LayoutPointOutput, LayoutProjectParams,
    LayoutProjectResult, LayoutUnprojectParams, LayoutUnprojectResult, MediaFetchParams,
    MediaFetchResult, NeighborMetric, NullspacePrior, PluginActivityNotice, ReactiveControlsParams,
    ReactivePanelState, ReactiveSessionCloseParams, ReactiveSessionOpenParams, Representation,
    RepresentationAccess, ResourceProfile, RpcError, RpcId, RpcResponse, ScoreAxisPolicy,
    SessionPointsRemoveParams, SessionPointsRemoveResult, SessionPointsUpsertParams,
    SessionPointsUpsertResult, SourceIngestParams, SourceItem, SourceItemsBatchParams,
    SourceValidateParams, SourceValidateResult, UnprojectHint, ViewportEventAck,
    ViewportEventParams, MAX_UNPROJECT_K,
};

use crate::catalog::{
    approved_path, dock_block_dims, dock_cell_offset, dock_point, generation, layout_columns,
    local_source_paths, qualify, validated_source_roots, Attachments, Catalog, Enricher, Fence,
    Identities, Item, Origin, ScoreBindings, ScoreFilter,
};
use crate::composer::{self, Panel, PanelInput, Rejection, HIGHLIGHT, LAYOUT, PLACE, UNMAPPED};
use crate::core_builtin::{self, GRID, LOCAL_FS};
use crate::fs_watch::{self, FsWatchEvent, LocalWatchManager};
use crate::probe::{ImageProbePool, ProbeOutput, ProbeResult, ProbeTask, IMAGE_PROBE_CHUNK};
use crate::reactive::{DwellDispatch, DwellGate, ExistingLocalRoot, ReactiveDwellConfig};
use crate::resources::HOST_SCHEDULER_ACTIVITY_ID;
use crate::scheduler::{Lane, Permit, Scheduler};
use crate::supervisor::{
    CallOptions, Failure, PendingCall, Plugin, ReadGrant, SourceReadRoots, Supervisor,
};
use crate::viewport_page::{select_resident_with_protected, squared_distance};
use crate::wake::Wake;
use crate::warm_cache::{CachedProjection, Envelope, WarmCache, MAX_ITEMS, MAX_LAYOUTS};

const LOCAL_RESCAN: Duration = Duration::from_secs(30);
const ROOT_CHECK: Duration = Duration::from_secs(1);
const PENDING_RETRY_DELAY: Duration = Duration::from_secs(2);
/// How much of a plugin's `blocked` reason a task shows.
const MAX_BLOCKED_CHARS: usize = 200;
const JOB_TIMEOUT: Duration = Duration::from_secs(25);
const ENRICH_TIMEOUT: Duration = Duration::from_secs(120);
const SOURCE_CONCURRENCY: usize = 4;
const SOURCE_TIMEOUT: Duration = Duration::from_secs(6 * 60 * 60);
const CPU_ENRICH_BATCH_SIZE: usize = 256;
const GPU_ENRICH_BATCH_SIZE: usize = 1024;
const SCAN_INITIAL_CHUNK: usize = 64;
const SCAN_CHUNK: usize = 512;
const SCAN_CHANNEL_CAPACITY: usize = 64;
const MAX_PAGE: usize = 100_000;
/// Items per layout slice when a first page reads every placed item.
const LAYOUT_SLICE: usize = 4096;
/// Smallest slice after a plugin reports a reply over the frame limit.
const MIN_LAYOUT_SLICE: usize = 16;
/// Bounds on the delay a layout asks for before the host projects it again.
const LAYOUT_RETRY_DELAYS: (Duration, Duration) =
    (Duration::from_millis(100), Duration::from_secs(30));
/// Times the host projects one view again for a layout that still waits.
const LAYOUT_RETRIES: u32 = 240;
/// Smallest slice, and the number of halvings, after timed-out slices. A
/// timeout costs a full call deadline, so it shrinks less far.
const MIN_TIMED_OUT_SLICE: usize = 256;
const TIMED_OUT_SLICE_RETRIES: u32 = 4;
const DIMENSIONS_AXES: [&str; 3] = ["x_axis", "y_axis", "z_axis"];

pub struct Pipeline {
    pub catalog: Catalog,
    pub values: ControlValues,
    pub rejection: Option<Rejection>,
    pub deferred_rejections: VecDeque<Rejection>,
    pub applied_submit: u64,
    pub request: ProjectionRequest,
    pub plugins: BTreeMap<String, Plugin>,
    pub supervisor: Supervisor,
    cache: PathBuf,
    pub(crate) scheduler: Scheduler,
    wake: Wake,
    plugins_rev: u64,
    warm: Option<WarmCache>,
    persisted_layouts: VecDeque<CachedProjection>,
    identities: Identities,
    cache_rev: u64,
    lookup_rev: u64,
    layouts_rev: u64,
    scene_cache: RefCell<Option<(String, Arc<Scene>)>>,
    camera: Option<Camera>,
    camera_requests: u64,
    camera_planned: BTreeMap<(String, Enricher), u64>,
    /// Coordinate frame of the last built scene.
    built_frame: RefCell<String>,
    /// Coordinate frame the stream last published, and its `coord_revision`.
    published_frame: Option<(String, u64)>,
    positions: RefCell<BTreeMap<u64, [f32; 3]>>,
    positions_rev: std::cell::Cell<u64>,
    page: RefCell<ResidentPage>,
    page_rev: u64,
    session: u64,
    session_str_id: String,
    current_coord_revision: u64,
    current_stream_epoch: u64,
    projection_seq: u64,
    base_entries: Vec<SourceEntry>,
    base_roots: Vec<PathBuf>,
    dynamic_sources: Vec<DynamicLocalSource>,
    entries: Vec<SourceEntry>,
    source_specs: BTreeMap<SourceKey, (Origin, SourceEntry)>,
    next_origin: usize,
    source_validation: BTreeMap<SourceKey, SourceValidation>,
    source_read_roots: SourceReadRoots,
    local_watcher: Option<LocalWatchManager>,
    watcher_enabled: bool,
    watched_roots: BTreeMap<PathBuf, bool>,
    scan: Option<Scan>,
    cancelled: Arc<AtomicBool>,
    scan_epoch: ScanEpoch,
    scan_seen: BTreeMap<Origin, BTreeSet<ItemKey>>,
    scan_notices: BTreeMap<Origin, Vec<String>>,
    scan_due: Instant,
    scan_started: bool,
    /// True once the initial local filesystem scan for the current local
    /// sources has finished (or when there are no local sources). Subsequent
    /// periodic rescans reconcile additions/removals without flipping
    /// `catalog_complete` back to false when nothing changed.
    initial_scan_complete: bool,
    root_stamps: Vec<Option<SystemTime>>,
    discovery_dirs: BTreeMap<PathBuf, fs_watch::DirIdentity>,
    discovery_saves: BTreeMap<u64, DiscoverySave>,
    fingerprints: crate::discovery::Fingerprints,
    root_check_due: Instant,
    roots_changed: bool,
    extensions: BTreeSet<String>,
    image_probes: ImageProbePool,
    probe_pending: BTreeSet<u64>,
    media_probes: Vec<MediaProbe>,
    probe_media: VecDeque<u64>,
    probe_done: u64,
    probe_roots_gen: u64,
    probe_order: Option<(u64, u64, [f32; 3])>,
    probed: BTreeMap<u64, u64>,
    unapproved_probes: BTreeSet<u64>,
    sources: BTreeMap<SourceKey, SourceWork>,
    pub source_notices: BTreeMap<(usize, &'static str), Value>,
    layouts: BTreeMap<String, CachedLayout>,
    /// Per-plugin revision bumped when a plugin's own enrichers settle items
    /// (covering plugin-internal state like embedding vectors that is not in
    /// `facet_columns`). Scoped per plugin so background enrichment in one
    /// plugin never forces unrelated layouts to rerun.
    plugin_layout_rev: BTreeMap<String, u64>,
    plugin_layout_changes: BTreeMap<String, LayoutChanges>,
    /// Coalescing window for facet/score enrichment updates. Throttles rapid
    /// layout updates while facets stream in, without forcing a layout run
    /// when the active layout's `facets_revision` did not change.
    facet_layout_changes: Option<LayoutChanges>,
    enrich_columns: BTreeMap<(String, Enricher), EnrichColumn>,
    enrich_idle: BTreeMap<(String, Enricher), EnrichIdle>,
    retry_delay: BTreeMap<(String, Enricher), Duration>,
    gpu_waits: BTreeMap<String, String>,
    seen_lend_epoch: u64,
    pending_layout: Option<LayoutWork>,
    /// Slice size each layout last read at, so later reads skip re-shrinking.
    layout_slice_limits: BTreeMap<String, usize>,
    layout_attempt: Option<String>,
    last_layout_request: Option<(String, u64)>,
    failed_layout: Option<(String, String)>,
    layout_retry: Option<LayoutRetry>,
    layout_input_rev: Option<(String, String)>,
    submits: VecDeque<Submit>,
    last_submit: u64,
    /// Qualified control keys submitted without an `activated` widget (for
    /// example via `PatchLayoutControls` or view restoration) that may not yet
    /// appear in the plugin's previously emitted panel sections.
    unlisted_submitted_keys: BTreeSet<String>,
    sections: BTreeMap<(String, String), Vec<Value>>,
    sections_rev: u64,
    schemas: BTreeMap<String, FacetSchema>,
    enrichment: BTreeMap<(String, Enricher), EnrichWork>,
    retry_batches: BTreeMap<(String, Enricher), VecDeque<Vec<u64>>>,
    pending_retry: BTreeMap<(String, Enricher, u64), PendingRetry>,
    poisoned: BTreeMap<(Enricher, u64), String>,
    fetches: BTreeMap<(u64, usize), Fetch>,
    fetch_attempted: BTreeMap<(u64, usize), String>,
    known_scores: BTreeSet<String>,
    announced: BTreeSet<(String, String, u64, u64)>,
    dwell_gate: DwellGate,
    reactive_sessions: BTreeMap<String, ReactiveSessionState>,
    pending_unprojects: Vec<PendingUnproject>,
    reactive_scene_dirty: bool,
}

#[derive(Clone)]
struct DynamicLocalSource {
    entry: SourceEntry,
    canonical_path: PathBuf,
    recursive: bool,
    watch: bool,
}

struct ReactiveSessionState {
    worker_gen: u64,
    reactive_id: String,
    open_call: Option<PendingCall>,
    opened: bool,
    controls_call: Option<(PendingCall, Submit)>,
    viewport_calls: Vec<PendingCall>,
    stats: Vec<StatLine>,
}

struct PendingUnproject {
    call: PendingCall,
    layout_id: String,
    coord_revision: u64,
    include_facets: bool,
    facet_keys: Vec<String>,
    can_catalog_read: bool,
    target: UnprojectTarget,
}

struct ViewportEventTarget {
    plugin_id: String,
    stream_epoch: u64,
    layout_id: String,
    dispatch: DwellDispatch,
    speed: f32,
    active: bool,
    nearest_point_key: Option<String>,
    nearest_distance_cube: Option<f32>,
}

enum UnprojectTarget {
    HostRpc {
        plugin_id: String,
        worker_gen: u64,
        rpc_id: RpcId,
    },
    ViewportEvent(Box<ViewportEventTarget>),
}

pub(crate) type SourceKey = (String, String, usize);

/// A placed item and its position in the scene's coordinate frame.
type PlacedPosition = (u64, [f32; 3]);

/// A camera report, valid only in the published `coord_revision` it names.
struct Camera {
    coord_revision: u64,
    position: [f32; 3],
    /// The resident item the viewer is nearest to.
    pinned: Option<u64>,
    /// Pending around-camera request, as a `camera_requests` generation.
    request: Option<u64>,
}

/// The items kept on a capped first page while the camera moves, and the
/// placed candidates they were chosen from.
#[derive(Clone, Default)]
pub(crate) struct ResidentPage {
    /// Published `coord_revision` the residents belong to; a new one starts over.
    coord_revision: u64,
    ids: BTreeSet<u64>,
    protected: BTreeSet<u64>,
    candidates: Vec<PlacedPosition>,
    capacity: usize,
}

impl ResidentPage {
    fn select(&self, viewport: [f32; 3], pinned: Option<u64>) -> BTreeSet<u64> {
        let distances: Vec<_> = self
            .candidates
            .iter()
            .map(|(id, position)| (*id, squared_distance(*position, viewport)))
            .collect();
        select_resident_with_protected(
            &self.ids,
            &distances,
            self.capacity,
            pinned,
            &self.protected,
        )
    }
}

enum SourceValidation {
    Pending(PendingCall),
    Settled(BTreeSet<PathBuf>),
}

struct SourceWork {
    origin: Origin,
    generation: u64,
    config_rev: u64,
    ingest: u64,
    seen: BTreeSet<ItemKey>,
    warnings: BTreeSet<String>,
    complete: bool,
    failed: bool,
    replied: Option<Instant>,
    call: Option<PendingCall>,
    permit: Option<Permit>,
}

// A scan is a snapshot taken before any of these live mutations. Prefix
// tombstones and single-file events share one clock across overlapping roots.
#[derive(Default)]
struct ScanEpoch {
    sequence: u64,
    keys: BTreeMap<ItemKey, (u64, Option<SourceItem>)>,
    prefixes: BTreeMap<PathBuf, u64>,
}
impl ScanEpoch {
    fn key(&mut self, key: ItemKey, item: Option<SourceItem>) {
        self.sequence += 1;
        self.keys.insert(key, (self.sequence, item));
    }
    fn prefix(&mut self, path: PathBuf) {
        self.sequence += 1;
        self.prefixes.insert(path, self.sequence);
    }
    fn latest(&self, key: &ItemKey) -> Option<Option<&SourceItem>> {
        let prefix = key
            .as_str()
            .strip_prefix("file:")
            .and_then(|path| {
                Path::new(path)
                    .ancestors()
                    .filter_map(|p| self.prefixes.get(p))
                    .max()
            })
            .copied()
            .unwrap_or_default();
        match self.keys.get(key) {
            Some((seq, item)) if *seq > prefix => Some(item.as_ref()),
            _ if prefix != 0 => Some(None),
            _ => None,
        }
    }
    fn reconcile(&self, root: &Path, recursive: bool, seen: &mut BTreeSet<ItemKey>) {
        seen.retain(|k| !matches!(self.latest(k), Some(None)));
        for key in self.keys.keys() {
            if let Some(Some(_)) = self.latest(key) {
                if let Some(path) = key.as_str().strip_prefix("file:").map(Path::new) {
                    if path.starts_with(root) && (recursive || path.parent() == Some(root)) {
                        seen.insert(key.clone());
                    }
                }
            }
        }
    }
}

struct Scan {
    rx: Receiver<ScanEvent>,
    cancelled: Arc<AtomicBool>,
}

impl Drop for Scan {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

enum ScanEvent {
    Items(Origin, Vec<SourceItem>),
    Notice(Origin, Vec<String>),
    Complete,
}

struct MediaProbe {
    id: u64,
    primary_rev: u64,
    rx: Receiver<Option<ProbeOutput>>,
    cancellation: Arc<AtomicBool>,
}

enum SaveUntil {
    Enriched,
    Projected,
}

struct DiscoverySave {
    /// A thumbnail backlog can block ordinary GPU work for the whole session.
    pending: BTreeMap<Enricher, SaveUntil>,
    /// Allow one retry interval to start placement. Fall back to the dock
    /// when work is stalled or paused, never between in-flight stages.
    dock_due: Option<Instant>,
}

enum BatchSource {
    Column,
    Split(usize, Vec<u64>),
    FilteredFresh(Vec<u64>),
}

#[derive(PartialEq)]
struct EnrichColumnKey {
    catalog_rev: u64,
    probe_done: u64,
    worker_gen: u64,
    config_rev: u64,
    controls_sig: String,
    positions_rev: u64,
    camera_pos: Option<[f32; 3]>,
    camera_request: Option<u64>,
    probing: bool,
}

/// Contiguous, camera-ordered work column for one enricher, regenerated only
/// when inputs, plugin revision, or camera pose change.
struct EnrichColumn {
    key: EnrichColumnKey,
    /// Unsettled item IDs to pop sequentially via `cursor`.
    ids: Vec<u64>,
    cursor: usize,
    /// O(1) progress counters seeded on column build and incremented on settle.
    settled: u64,
    total: u64,
    /// Whether this enricher skipped an item waiting for `core:probe` (e.g. a
    /// video awaiting poster generation), so probe progress triggers a rebuild.
    waited_for_probe: bool,
}

#[derive(Clone)]
struct Submit {
    seq: u64,
    section: String,
    alias: String,
    layout: Option<String>,
    activated: String,
    changes: ControlValues,
    /// Newest earlier submit this one replaced while it was still queued, or
    /// 0. It has no outcome of its own: it settles together with this one.
    superseded: u64,
}

impl Submit {
    /// Whether `newer` targets the same control the same way.
    fn same_target(&self, newer: &Self) -> bool {
        (&self.alias, &self.layout, &self.activated)
            == (&newer.alias, &newer.layout, &newer.activated)
    }
}

/// Whether a submit may name `widget` as activated: it submits on its own, or
/// it swaps two enabled controls and either of them does.
fn submittable(panel: &ControlPanel, widget: &ControlWidget) -> bool {
    if widget.disabled() {
        return false;
    }
    let ControlWidget::LocalAction {
        action: LocalActionKind::SwapValues { first, second },
        ..
    } = widget
    else {
        return widget.submits();
    };
    let (Some(a), Some(b)) = (panel.find(first), panel.find(second)) else {
        return false;
    };
    [a, b]
        .iter()
        .all(|pole| !pole.disabled() && pole.value().is_some())
        && (a.submits() || b.submits())
}

struct LayoutWork {
    id: String,
    catalog_id: String,
    projection_seq: u64,
    /// Only acknowledge the save outputs available when the first slice started.
    projected_saves: BTreeMap<u64, Vec<Enricher>>,
    signature: String,
    request_key: String,
    call: PendingCall,
    submit: Option<Submit>,
    permit: Option<Permit>,
    cache_key: String,
    slices: Option<LayoutSlices>,
}

/// A first-page layout read in bounded slices, so every placed item can be
/// paged in and no single response approaches the frame size limit.
struct LayoutSlices {
    plugin_id: String,
    /// Parameters of the next slice; only the first carries `activated`.
    params: LayoutProjectParams,
    attachments: Attachments,
    merged: Option<LayoutProjectResult>,
    /// Raw point item IDs observed so far, used to detect paging progress.
    seen: BTreeSet<u64>,
    /// Item IDs that already have a placement, dock, or exclusion decision.
    decided: BTreeSet<u64>,
    restarted: bool,
    timeouts: u32,
}

impl LayoutSlices {
    /// Takes a slice reply, as [`Self::accept`] does, and asks again at half
    /// the size when the reply was too large; the smaller size stays for the
    /// rest of the read. A plugin that knows its reply exceeds the frame limit
    /// says so at once. Otherwise the transport drops the oversized reply and
    /// the call times out, so a timeout also halves the slice, a bounded
    /// number of times and not as far.
    fn reply(
        &mut self,
        reply: std::result::Result<LayoutProjectResult, Failure>,
    ) -> Result<Option<LayoutProjectResult>> {
        let failure = match reply {
            Ok(result) => return self.accept(result),
            Err(failure) => failure,
        };
        let floor = match failure {
            Failure::ResponseTooLarge(_) => MIN_LAYOUT_SLICE,
            Failure::TimedOut if self.timeouts < TIMED_OUT_SLICE_RETRIES => MIN_TIMED_OUT_SLICE,
            _ => return Err(failure.into()),
        };
        if self.params.limit <= floor {
            return Err(failure.into());
        }
        if matches!(failure, Failure::TimedOut) {
            self.timeouts += 1;
        }
        self.params.limit = (self.params.limit / 2).max(floor);
        Ok(None)
    }

    /// Takes the reply to `params` and returns the whole layout when the
    /// slices end, or `None` after advancing `params` to the next slice.
    ///
    /// A short slice, or one without new items (a layout that ignores
    /// `offset`), ends the read. Synthetic points count toward a slice, as
    /// layouts that emit them do when they slice by `offset`.
    fn accept(&mut self, result: LayoutProjectResult) -> Result<Option<LayoutProjectResult>> {
        if result.error.is_some() {
            return Ok(Some(result));
        }
        if self
            .merged
            .as_ref()
            .is_some_and(|merged| merged.frame_id != result.frame_id)
        {
            // Slices of different frames cannot be combined; read the new one.
            if self.restarted {
                anyhow::bail!("The layout changed while it was being read");
            }
            self.restarted = true;
            self.merged = None;
            self.seen.clear();
            self.decided.clear();
            self.params.offset = 0;
            return Ok(None);
        }
        let returned = result.points.len() + result.synthetic_points.len();
        if !self.merge(result)? || returned < self.params.limit {
            return Ok(self.merged.take());
        }
        self.params.offset += returned;
        Ok(None)
    }

    /// Merges `slice` and reports whether its raw `points` contained any item
    /// ID not seen in an earlier slice's `points`. Each item keeps the
    /// placement, dock, or exclusion decision from the first slice that
    /// mentioned it.
    fn merge(&mut self, mut slice: LayoutProjectResult) -> Result<bool> {
        let new_raw_points: Vec<u64> = slice
            .points
            .iter()
            .map(|point| point.item_id)
            .filter(|id| !self.seen.contains(id))
            .collect();
        let progressed = !new_raw_points.is_empty();
        let mut seen_in_slice = BTreeSet::new();
        slice.points.retain(|point| {
            !self.decided.contains(&point.item_id) && seen_in_slice.insert(point.item_id)
        });
        slice
            .unmapped_reasons
            .retain(|id, _| !self.decided.contains(id));
        slice.excluded_ids.retain(|id| !self.decided.contains(id));
        let record_decided = |decided: &mut BTreeSet<u64>, part: &LayoutProjectResult| {
            decided.extend(part.points.iter().map(|point| point.item_id));
            decided.extend(part.unmapped_reasons.keys().copied());
            decided.extend(part.excluded_ids.iter().copied());
        };
        let Some(merged) = &mut self.merged else {
            self.seen.extend(new_raw_points);
            record_decided(&mut self.decided, &slice);
            self.merged = Some(slice);
            return Ok(progressed);
        };
        match (&mut merged.scores, slice.scores.take()) {
            (Some(scores), Some(slice)) => {
                if (&scores.label, scores.places, scores.filters)
                    != (&slice.label, slice.places, slice.filters)
                {
                    anyhow::bail!("The layout changed its score channel while it was being read");
                }
                for (id, score) in slice.values {
                    scores.values.entry(id).or_insert(score);
                }
            }
            (scores @ None, slice) => *scores = slice,
            (Some(_), None) => {}
        }
        self.seen.extend(new_raw_points);
        record_decided(&mut self.decided, &slice);
        merged.points.append(&mut slice.points);
        for (id, reason) in slice.unmapped_reasons {
            merged.unmapped_reasons.entry(id).or_insert(reason);
        }
        merged.excluded_ids.extend(slice.excluded_ids);
        Ok(progressed)
    }
}

/// A layout that asked to be projected again, because it waits on work that
/// outlasts a request.
struct LayoutRetry {
    id: String,
    /// The inputs it was projected with. Other inputs are projected anyway.
    signature: String,
    due: Instant,
    attempts: u32,
}

struct CachedLayout {
    catalog_id: String,
    cache_key: String,
    projection_seq: u64,
    result: LayoutProjectResult,
}

struct LayoutChanges {
    ids: BTreeSet<u64>,
    due: Instant,
    delay: Duration,
}

struct EnrichWork {
    permit: Permit,
    cache_only: bool,
    call: PendingCall,
    fences: BTreeMap<u64, (Fence, String)>,
    generation: u64,
    submit: Option<Submit>,
    lend_gpu_epoch: u64,
}

type EnrichIdle = ((u64, u64), Instant);

/// The inputs an enricher's batch planning shares across items.
#[derive(Clone, Copy)]
struct EnrichPlan<'a> {
    plugin: &'a Plugin,
    decl: &'a EnricherDecl,
    enricher: &'a Enricher,
    controls: &'a ControlValues,
    request_id: u64,
    probing: bool,
}

/// What an enricher's next batch does with one item.
enum EnrichStep {
    /// Nothing to send: missing, unprobed, current, or its file changed.
    Skip,
    /// Settles without a call.
    Settle(Fence, EnricherItemState),
    /// Fetches this representation first.
    Fetch(usize, Fence),
    /// Goes into the batch with its poison generation.
    Dispatch(Fence, String),
}

struct PendingRetry {
    due: Instant,
    cache_miss: bool,
}

struct Fetch {
    call: PendingCall,
    origin: Origin,
    key: ItemKey,
    repr: Representation,
    generation: u64,
    item_rev: u64,
}

#[derive(Clone)]
pub struct Scene {
    pub frame: String,
    pub page: ProjectionPage,
    pub panel: Panel,
    pub view_key: ViewKeyInput,
    pub submit_seq: u64,
    pub roots: Vec<String>,
    pub complete: bool,
    /// Identity of the coordinate frame: axis labels, paging, view key and
    /// roots. The stream advances `coord_revision` when it changes.
    pub coordinate_frame: String,
    pub(crate) resident_page: ResidentPage,
}

impl Pipeline {
    #[cfg(test)]
    pub fn new(
        supervisor: Supervisor,
        session: u64,
        cache: PathBuf,
        request: ProjectionRequest,
        identities: Identities,
    ) -> Self {
        Self::with_scheduler(
            supervisor,
            session,
            cache,
            request,
            identities,
            Scheduler::default(),
        )
    }

    #[cfg(test)]
    pub(crate) fn with_scheduler(
        supervisor: Supervisor,
        session: u64,
        cache: PathBuf,
        request: ProjectionRequest,
        identities: Identities,
        scheduler: Scheduler,
    ) -> Self {
        Self::with_scheduler_and_wake(
            supervisor,
            session,
            cache,
            request,
            identities,
            scheduler,
            Wake::noop(),
        )
    }

    pub(crate) fn with_scheduler_and_wake(
        supervisor: Supervisor,
        session: u64,
        cache: PathBuf,
        request: ProjectionRequest,
        identities: Identities,
        scheduler: Scheduler,
        wake: Wake,
    ) -> Self {
        let seen_lend_epoch = scheduler.lend_epoch();
        let cancelled = Arc::new(AtomicBool::new(false));
        let image_probes = ImageProbePool::new(
            cache.join("posters"),
            scheduler.cpu_workers(),
            Arc::clone(&cancelled),
            wake.clone(),
        );
        let mut pipeline = Self {
            catalog: Catalog::with_identities(identities.clone()),
            values: request.control_values.clone(),
            rejection: None,
            deferred_rejections: VecDeque::new(),
            applied_submit: 0,
            request,
            plugins: BTreeMap::new(),
            supervisor,
            cache,
            scheduler,
            wake,
            plugins_rev: 0,
            warm: None,
            persisted_layouts: VecDeque::new(),
            identities,
            cache_rev: 0,
            lookup_rev: 0,
            layouts_rev: 0,
            scene_cache: RefCell::default(),
            camera: None,
            camera_requests: 0,
            camera_planned: BTreeMap::new(),
            built_frame: RefCell::default(),
            published_frame: None,
            positions: RefCell::default(),
            positions_rev: std::cell::Cell::default(),
            page: RefCell::default(),
            page_rev: 0,
            session,
            session_str_id: format!("session-{session}"),
            current_coord_revision: 1,
            current_stream_epoch: 1,
            projection_seq: 0,
            base_entries: Vec::new(),
            base_roots: Vec::new(),
            dynamic_sources: Vec::new(),
            entries: Vec::new(),
            source_specs: BTreeMap::new(),
            next_origin: 0,
            source_validation: BTreeMap::new(),
            source_read_roots: Arc::default(),
            local_watcher: None,
            watcher_enabled: false,
            watched_roots: BTreeMap::new(),
            scan: None,
            cancelled,
            scan_epoch: ScanEpoch::default(),
            scan_seen: BTreeMap::new(),
            scan_notices: BTreeMap::new(),
            scan_due: Instant::now(),
            scan_started: false,
            initial_scan_complete: false,
            root_stamps: Vec::new(),
            discovery_dirs: BTreeMap::new(),
            discovery_saves: BTreeMap::new(),
            fingerprints: Default::default(),
            root_check_due: Instant::now(),
            roots_changed: false,
            extensions: BTreeSet::new(),
            image_probes,
            probe_pending: BTreeSet::new(),
            media_probes: Vec::new(),
            probe_media: VecDeque::new(),
            probe_done: 0,
            probe_roots_gen: 0,
            probe_order: None,
            probed: BTreeMap::new(),
            unapproved_probes: BTreeSet::new(),
            sources: BTreeMap::new(),
            source_notices: BTreeMap::new(),
            layouts: BTreeMap::new(),
            plugin_layout_rev: BTreeMap::new(),
            plugin_layout_changes: BTreeMap::new(),
            facet_layout_changes: None,
            enrich_columns: BTreeMap::new(),
            enrich_idle: BTreeMap::new(),
            retry_delay: BTreeMap::new(),
            gpu_waits: BTreeMap::new(),
            seen_lend_epoch,
            pending_layout: None,
            layout_slice_limits: BTreeMap::new(),
            layout_attempt: None,
            last_layout_request: None,
            failed_layout: None,
            layout_retry: None,
            layout_input_rev: None,
            submits: VecDeque::new(),
            last_submit: 0,
            unlisted_submitted_keys: BTreeSet::new(),
            sections: BTreeMap::new(),
            sections_rev: 0,
            schemas: BTreeMap::new(),
            enrichment: BTreeMap::new(),
            retry_batches: BTreeMap::new(),
            pending_retry: BTreeMap::new(),
            poisoned: BTreeMap::new(),
            fetches: BTreeMap::new(),
            fetch_attempted: BTreeMap::new(),
            known_scores: BTreeSet::new(),
            announced: BTreeSet::new(),
            dwell_gate: DwellGate::new(1, 1),
            reactive_sessions: BTreeMap::new(),
            pending_unprojects: Vec::new(),
            reactive_scene_dirty: false,
        };
        pipeline.refresh_plugins();
        pipeline.configure_sources();
        pipeline.restore_cache();
        pipeline
    }

    pub(crate) fn set_session_str_id(&mut self, id: String) {
        self.session_str_id = id;
    }

    pub(crate) fn enable_local_watcher(&mut self) {
        self.watcher_enabled = true;
        self.ensure_local_watcher();
        self.sync_watcher_roots();
    }

    pub(crate) fn take_reactive_scene_dirty(&mut self) -> bool {
        std::mem::take(&mut self.reactive_scene_dirty)
    }

    pub(crate) fn current_sources(&self) -> Vec<SourceEntry> {
        self.entries.clone()
    }

    pub(crate) fn current_roots(&self) -> Vec<String> {
        self.catalog
            .roots
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect()
    }

    pub(crate) fn existing_local_roots(&self) -> Vec<ExistingLocalRoot> {
        self.entries
            .iter()
            .filter(|entry| entry.plugin_id == LOCAL_FS)
            .filter_map(|entry| {
                let raw = core_builtin::local_path(&entry.config)?;
                let canonical_path = core_builtin::canonical_local_root(Path::new(raw)).ok()?;
                Some(ExistingLocalRoot {
                    canonical_path,
                    recursive: core_builtin::local_recursive(&entry.config),
                })
            })
            .collect()
    }

    fn base_catalog_id(&self) -> String {
        signature(&self.base_entries)
    }

    fn ensure_local_watcher(&mut self) -> bool {
        if self.local_watcher.is_some() {
            return true;
        }
        let wake = self.wake.clone();
        match LocalWatchManager::start(
            self.extensions.clone(),
            self.scan_exclusions(),
            Some(Arc::new(move || wake.wake())),
        ) {
            Ok(manager) => {
                self.local_watcher = Some(manager);
                true
            }
            Err(_) => false,
        }
    }

    fn sync_watcher_roots(&mut self) {
        if !self.watcher_enabled && self.local_watcher.is_none() {
            return;
        }
        let mut desired: BTreeMap<PathBuf, bool> = BTreeMap::new();
        for (_, entry) in self.source_specs.values() {
            if entry.plugin_id != LOCAL_FS {
                continue;
            }
            let Some(raw) = core_builtin::local_path(&entry.config) else {
                continue;
            };
            let Ok(canonical) = core_builtin::canonical_local_root(Path::new(raw)) else {
                continue;
            };
            let recursive = core_builtin::local_recursive(&entry.config);
            let want_watch = self.watcher_enabled
                || self
                    .dynamic_sources
                    .iter()
                    .any(|dyn_src| dyn_src.canonical_path == canonical && dyn_src.watch);
            if want_watch {
                desired
                    .entry(canonical)
                    .and_modify(|existing| *existing |= recursive)
                    .or_insert(recursive);
            }
        }
        if desired.is_empty() {
            let removed: Vec<PathBuf> = self.watched_roots.keys().cloned().collect();
            if let Some(watcher) = &self.local_watcher {
                for root in removed {
                    watcher.remove_root(&root);
                }
            }
            self.watched_roots.clear();
            return;
        }
        if !self.ensure_local_watcher() {
            return;
        }
        let stale: Vec<PathBuf> = self
            .watched_roots
            .keys()
            .filter(|root| !desired.contains_key(*root))
            .cloned()
            .collect();
        if let Some(watcher) = &self.local_watcher {
            for root in stale {
                watcher.remove_root(&root);
                self.watched_roots.remove(&root);
            }
            for (root, recursive) in desired {
                if self.watched_roots.get(&root) != Some(&recursive)
                    && watcher.add_root(root.clone(), recursive).is_ok()
                {
                    self.watched_roots.insert(root, recursive);
                }
            }
        }
    }

    pub(crate) fn add_dynamic_local_source(
        &mut self,
        canonical_path: PathBuf,
        label: Option<String>,
        recursive: bool,
        watch: bool,
    ) -> Result<EnsureLocalSourceResult> {
        let canonical_str = canonical_path.to_string_lossy().into_owned();
        let existing_match = self.entries.iter().find(|entry| {
            entry.plugin_id == LOCAL_FS
                && core_builtin::local_path(&entry.config)
                    .and_then(|raw| core_builtin::canonical_local_root(Path::new(raw)).ok())
                    .is_some_and(|existing| {
                        let existing_recursive = core_builtin::local_recursive(&entry.config);
                        if recursive {
                            existing_recursive && canonical_path.starts_with(&existing)
                        } else {
                            canonical_path == existing
                                || (existing_recursive && canonical_path.starts_with(&existing))
                        }
                    })
        });
        if let Some(existing) = existing_match {
            let entry_id = if existing.entry_id.is_empty() {
                canonical_str.clone()
            } else {
                existing.entry_id.clone()
            };
            let mut watching = self.watched_roots.iter().any(|(root, &rec)| {
                canonical_path == *root || (rec && canonical_path.starts_with(root))
            });
            if watch && !watching && self.ensure_local_watcher() {
                if let Some(watcher) = &self.local_watcher {
                    if watcher.add_root(canonical_path.clone(), recursive).is_ok() {
                        self.watched_roots.insert(canonical_path.clone(), recursive);
                        watching = true;
                    }
                }
            }
            return Ok(EnsureLocalSourceResult {
                entry_id,
                canonical_path: canonical_str,
                added: false,
                watching,
                sources: self.entries.clone(),
            });
        }

        let mut config = BTreeMap::from([
            ("path".into(), ControlValue::Text(canonical_str.clone())),
            ("recursive".into(), ControlValue::Bool(recursive)),
        ]);
        if let Some(label) = label.filter(|l| !l.trim().is_empty()) {
            config.insert("label".into(), ControlValue::Text(label));
        }
        let entry = SourceEntry {
            plugin_id: LOCAL_FS.into(),
            entry_id: canonical_str.clone(),
            config,
        };
        self.dynamic_sources.push(DynamicLocalSource {
            entry: entry.clone(),
            canonical_path: canonical_path.clone(),
            recursive,
            watch,
        });
        let index = self.entries.len();
        self.entries.push(entry.clone());
        self.catalog.add_root(canonical_path.clone());
        self.root_stamps = self.root_stamps();
        self.root_check_due = Instant::now() + ROOT_CHECK;

        let count = self
            .source_specs
            .keys()
            .filter(|(pid, eid, _)| pid == LOCAL_FS && eid == &canonical_str)
            .count();
        let key = (LOCAL_FS.to_owned(), canonical_str.clone(), count);
        let origin = Origin {
            order: self.next_origin,
            plugin_id: LOCAL_FS.into(),
            alias: LOCAL_FS.into(),
        };
        self.next_origin += 1;
        self.source_specs.insert(key, (origin, entry));
        let mut order: BTreeMap<usize, usize> = self
            .source_specs
            .values()
            .enumerate()
            .map(|(idx, (orig, _))| (orig.order, idx))
            .collect();
        order.entry(self.next_origin - 1).or_insert(index);
        self.catalog.set_origin_order(order);
        self.lookup_rev += 1;

        let mut watching = false;
        if watch && self.ensure_local_watcher() {
            if let Some(watcher) = &self.local_watcher {
                if watcher.add_root(canonical_path.clone(), recursive).is_ok() {
                    self.watched_roots.insert(canonical_path.clone(), recursive);
                    watching = true;
                }
            }
        }
        // Cancel any in-flight scan before triggering a fresh one so a stale
        // scan (which never walked the newly approved root) cannot reconcile
        // the new origin against an empty `seen` set and evict watched/promoted items.
        self.scan = None;
        self.scan_seen.clear();
        self.scan_epoch = ScanEpoch::default();
        self.scan_notices.clear();
        self.scan_due = Instant::now();
        self.roots_changed = true;
        self.reactive_scene_dirty = true;

        Ok(EnsureLocalSourceResult {
            entry_id: canonical_str.clone(),
            canonical_path: canonical_str,
            added: true,
            watching,
            sources: self.entries.clone(),
        })
    }

    fn restore_cache(&mut self) {
        let mut warm = WarmCache::new(&self.cache, &self.base_entries);
        if let Some(saved) = warm.load() {
            let remap = self.identities.restore(saved.identities);
            for mut item in saved.items {
                item.sources.retain_mut(|(origin, source)| {
                    let Some((current, _)) = saved
                        .origins
                        .get(&origin.order)
                        .and_then(|key| self.source_specs.get(key))
                    else {
                        return false;
                    };
                    if origin.alias != current.alias {
                        return false;
                    }
                    *origin = current.clone();
                    let roots = self.representation_roots(Some(origin));
                    source.representations.retain(|repr| match &repr.access {
                        RepresentationAccess::FilePath { path } => {
                            roots.iter().any(|root| Path::new(path).starts_with(root))
                        }
                        _ => true,
                    });
                    true
                });
                if let Some((id, rev)) = self.catalog.restore_item(item) {
                    self.probed.insert(id, rev);
                }
            }
            self.persisted_layouts = saved
                .layouts
                .into_iter()
                .map(|mut cached| {
                    let result = &mut cached.result;
                    result.points.retain_mut(|point| {
                        let Some(id) = remap.get(&point.item_id) else {
                            return false;
                        };
                        point.item_id = *id;
                        true
                    });
                    result.excluded_ids = std::mem::take(&mut result.excluded_ids)
                        .into_iter()
                        .filter_map(|id| remap.get(&id).copied())
                        .collect();
                    result.unmapped_reasons =
                        remap_values(&remap, std::mem::take(&mut result.unmapped_reasons));
                    if let Some(scores) = &mut result.scores {
                        scores.values = remap_values(&remap, std::mem::take(&mut scores.values));
                    }
                    cached
                })
                .collect();
            warm.mark_saved((self.catalog.source_revision, self.cache_rev));
        }
        self.warm = Some(warm);
        self.restore_layout();
    }

    fn restore_layout(&mut self) {
        let id = self.active_layout();
        if self.layouts.contains_key(&id) {
            return;
        }
        let Some((plugin, decl)) = self.layout_plugin(&id) else {
            return;
        };
        let bindings = self.bindings();
        let key = self.layout_cache_key(plugin, &id, None, &bindings, decl.score_axis);
        if let Some(cached) = self
            .persisted_layouts
            .iter()
            .find(|entry| entry.id == id && entry.request_key == key)
        {
            self.sections.insert(
                (plugin.id.to_string(), id.clone()),
                cached.result.sections.clone(),
            );
            self.layouts.insert(
                id,
                CachedLayout {
                    catalog_id: self.base_catalog_id(),
                    cache_key: key,
                    projection_seq: 0,
                    result: cached.result.clone(),
                },
            );
            self.layouts_rev += 1;
        }
    }

    fn layout_cache_key(
        &self,
        plugin: &Plugin,
        id: &str,
        submit: Option<&Submit>,
        bindings: &ScoreBindings,
        policy: ScoreAxisPolicy,
    ) -> String {
        let mut values = std::borrow::Cow::Borrowed(&self.values);
        if let Some(submit) = submit {
            values.to_mut().extend(submit.changes.clone());
        }
        let (mut controls, _) = strip_plugin_controls(&plugin.alias, &values, None);
        canonical_grid_order(plugin, &mut controls);
        signature(&(
            id,
            &plugin.settings,
            &plugin.manifest.version,
            controls,
            bindings.axis_channel(policy),
            &bindings.filters,
            self.request.offset,
            self.page_limit(),
        ))
    }

    fn save_cache(&mut self, now: Instant, force: bool) {
        self.save_cache_mode(now, force, false);
    }

    fn save_cache_sync(&mut self, now: Instant) {
        self.save_cache_mode(now, true, true);
    }

    fn save_cache_mode(&mut self, now: Instant, force: bool, sync: bool) {
        let revision = (self.catalog.source_revision, self.cache_rev);
        if let Some(warm) = self.warm.as_mut() {
            warm.poll_saved();
            if sync || warm.due(revision, now, force) {
                let items = self.catalog.cache_items(&self.probed);
                let mut identities = self.identities.snapshot();
                for item in &items {
                    if let Some(live) = self.catalog.by_key(&item.key) {
                        identities.insert(item.key.clone(), live.id);
                    }
                }
                let envelope = Envelope {
                    version: 0,
                    origins: self
                        .source_specs
                        .iter()
                        .map(|(key, (origin, _))| (origin.order, key.clone()))
                        .collect(),
                    identities,
                    items,
                    layouts: self.persisted_layouts.iter().cloned().collect(),
                };
                if sync {
                    warm.save_sync(revision, envelope);
                } else {
                    warm.save_async(revision, envelope);
                }
            }
        }
    }

    pub fn update_request(&mut self, request: ProjectionRequest) -> Result<Option<Rejection>> {
        if request.submit_seq != 0 && request.submit_seq <= self.last_submit {
            return Ok(None);
        }
        self.last_submit = self.last_submit.max(request.submit_seq);
        let layout = self.active_layout();
        let default_frame = LayoutProjectResult::default();
        let cached = self.layouts.get(&layout).map(|cached| &cached.result);
        let frame = cached.unwrap_or(&default_frame);
        let policy = cached.map(|cached| cached.score_axis).unwrap_or_else(|| {
            self.layout_plugin(&layout)
                .map_or(ScoreAxisPolicy::ZOverride, |(_, decl)| decl.score_axis)
        });
        let panel = self.panel(&layout, frame, policy)?;
        let unchanged_base_sources = request.roots == self.request.roots
            && request.sources == self.request.sources
            && request.url_catalogs == self.request.url_catalogs;
        let echoes_effective_sources = !self.dynamic_sources.is_empty()
            && request.sources == self.entries
            && request.roots == self.current_roots()
            && request.url_catalogs == self.request.url_catalogs;
        let unchanged_sources = unchanged_base_sources || echoes_effective_sources;
        if let Some(activated) = request.activated.as_deref() {
            let Some((section, ids)) = panel.submit_scope(activated) else {
                anyhow::bail!("Unknown control {activated}");
            };
            let widget = panel.typed.find(activated).expect("scoped widget");
            let rejected = |message| Rejection {
                submit_seq: request.submit_seq,
                section: section.into(),
                message,
                clear_drafts: false,
            };
            if !submittable(&panel.typed, widget) {
                let rejection = rejected("This control cannot be submitted".to_owned());
                self.rejection = Some(rejection.clone());
                return Ok(Some(rejection));
            }
            let mut changes = ControlValues::new();
            for id in &ids {
                if let Some(value) = request.control_values.get(id) {
                    let control = panel.typed.find(id).expect("scoped value");
                    if !valid_value(control, value) {
                        let rejection = rejected(format!("Invalid value for {}", control.label()));
                        self.rejection = Some(rejection.clone());
                        return Ok(Some(rejection));
                    }
                    changes.insert(id.clone(), value.clone());
                }
            }
            let plugin = activated.split_once("::").map(|(alias, _)| alias);
            let active = self.active_layout();
            let active_alias = active.split_once("::").map(|(alias, _)| alias);
            let deferred = plugin.filter(|alias| {
                self.plugins.values().any(|candidate| {
                    candidate.alias.as_str() == *alias
                        && (active_alias == Some(*alias)
                            || !candidate.manifest.enrichers.is_empty()
                            || candidate.manifest.reactive.is_some())
                })
            });
            if let Some(alias) = deferred {
                let submit = Submit {
                    seq: request.submit_seq,
                    section: section.into(),
                    alias: alias.into(),
                    layout: (active_alias == Some(alias)).then_some(active),
                    activated: activated.into(),
                    changes,
                    superseded: 0,
                };
                // Each button press counts, but only the newest value does.
                let replaces_queued = !matches!(widget, ControlWidget::Button { .. });
                self.queue_submit(submit, replaces_queued);
            } else {
                self.values.extend(changes);
                self.applied_submit = self.applied_submit.max(request.submit_seq);
            }
        } else if !request.control_patch.is_empty() {
            let active = self.active_layout();
            if let Some((plugin, _)) = self.layout_plugin(&active) {
                let prefix = format!("{}::", plugin.alias);
                let changes: ControlValues = request
                    .control_patch
                    .iter()
                    .filter(|(key, _)| key.starts_with(&prefix))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect();
                if !changes.is_empty() {
                    let submit = Submit {
                        seq: request.submit_seq,
                        section: format!("{prefix}layout"),
                        alias: plugin.alias.to_string(),
                        layout: Some(active),
                        activated: String::new(),
                        changes,
                        superseded: 0,
                    };
                    self.queue_submit(submit, true);
                } else {
                    self.applied_submit = self.applied_submit.max(request.submit_seq);
                }
            } else {
                self.applied_submit = self.applied_submit.max(request.submit_seq);
            }
        } else {
            let mut listed_by_alias: BTreeMap<&str, Option<ControlValues>> = BTreeMap::new();
            for key in request.control_values.keys() {
                let Some((alias, local)) = key.split_once("::") else {
                    continue;
                };
                let listed = listed_by_alias.entry(alias).or_insert_with(|| {
                    self.plugins
                        .values()
                        .find(|plugin| plugin.alias.as_str() == alias)
                        .and_then(|plugin| self.plugin_control_defaults(plugin))
                });
                if listed
                    .as_ref()
                    .is_some_and(|defaults| !defaults.contains_key(local))
                {
                    self.unlisted_submitted_keys.insert(key.clone());
                }
            }
            self.values.extend(request.control_values.clone());
            self.applied_submit = self.applied_submit.max(request.submit_seq);
        }
        self.rejection = None;
        if echoes_effective_sources && !unchanged_base_sources {
            // Keep `self.request.{sources, roots}` anchored to the user's base
            // sources so host-emitted dynamic sources echoed back on subsequent
            // control submits never fold into `base_entries`/`base_roots` or
            // re-key `WarmCache`/`view_key`.
            let base_sources = std::mem::take(&mut self.request.sources);
            let base_roots = std::mem::take(&mut self.request.roots);
            self.request = request;
            self.request.control_patch.clear();
            self.request.sources = base_sources;
            self.request.roots = base_roots;
        } else {
            self.request = request;
            self.request.control_patch.clear();
        }
        if !unchanged_sources || self.active_layout() != layout {
            self.discovery_saves.clear();
        }
        if !unchanged_sources {
            self.save_cache_sync(Instant::now());
            self.configure_sources();
            self.warm = Some(WarmCache::new(&self.cache, &self.base_entries));
            self.persisted_layouts.clear();
        }
        self.restore_layout();
        Ok(None)
    }

    fn configure_sources(&mut self) {
        self.lookup_rev += 1;
        let mut base_entries: Vec<SourceEntry> = if self.request.sources.is_empty() {
            self.request
                .url_catalogs
                .iter()
                .map(UrlCatalog::to_source_entry)
                .collect()
        } else {
            self.request.sources.clone()
        };
        for configured in &self.request.roots {
            let canonical = core_builtin::canonical_local_root(Path::new(configured)).ok();
            if base_entries.iter().any(|entry| {
                entry.plugin_id == LOCAL_FS
                    && core_builtin::local_path(&entry.config).is_some_and(|path| {
                        path == configured
                            || canonical.as_ref().is_some_and(|canonical| {
                                Path::new(path).canonicalize().as_ref().ok() == Some(canonical)
                            })
                    })
            }) {
                continue;
            }
            let path = canonical
                .as_deref()
                .and_then(Path::to_str)
                .unwrap_or(configured);
            base_entries.push(SourceEntry {
                plugin_id: LOCAL_FS.into(),
                entry_id: path.to_owned(),
                config: BTreeMap::from([("path".into(), ControlValue::Text(path.to_owned()))]),
            });
        }
        self.base_roots = core_builtin::canonical_roots(
            base_entries
                .iter()
                .filter(|entry| entry.plugin_id == LOCAL_FS)
                .filter_map(|entry| core_builtin::local_path(&entry.config).map(str::to_owned)),
        );
        self.base_entries = base_entries;
        self.entries = self.base_entries.clone();
        for dynamic in &self.dynamic_sources {
            let covered = self.entries.iter().any(|entry| {
                entry.plugin_id == LOCAL_FS
                    && core_builtin::local_path(&entry.config)
                        .and_then(|raw| core_builtin::canonical_local_root(Path::new(raw)).ok())
                        .is_some_and(|existing| {
                            let existing_rec = core_builtin::local_recursive(&entry.config);
                            if dynamic.recursive {
                                existing_rec && dynamic.canonical_path.starts_with(&existing)
                            } else {
                                dynamic.canonical_path == existing
                                    || (existing_rec
                                        && dynamic.canonical_path.starts_with(&existing))
                            }
                        })
            });
            if !covered {
                self.entries.push(dynamic.entry.clone());
            }
        }
        let roots = core_builtin::canonical_roots(
            self.entries
                .iter()
                .filter(|entry| entry.plugin_id == LOCAL_FS)
                .filter_map(|entry| core_builtin::local_path(&entry.config).map(str::to_owned)),
        );
        if roots != self.catalog.roots {
            self.discovery_dirs.retain(|root, _| roots.contains(root));
            for root in &roots {
                if let Ok(id) = fs_watch::dir_identity(root) {
                    self.discovery_dirs.entry(root.clone()).or_insert(id);
                }
            }
            self.catalog.roots = roots;
            self.root_stamps = self.root_stamps();
            self.root_check_due = Instant::now() + ROOT_CHECK;
            let catalog = &self.catalog;
            let mut approved = Vec::new();
            self.unapproved_probes.retain(|id| {
                let Some((_, _, path)) = catalog.item(*id).and_then(Item::primary_file) else {
                    return false;
                };
                if approved_path(Path::new(path), &catalog.roots).is_some() {
                    approved.push(*id);
                    false
                } else {
                    true
                }
            });
            for id in approved {
                self.probed.remove(&id);
                self.catalog.dirty_probes.push_back(id);
            }
        }
        let mut previous = std::mem::take(&mut self.source_specs);
        let mut duplicates = BTreeMap::new();
        let mut order = BTreeMap::new();
        let mut changed_local = false;
        for (index, entry) in self.entries.iter().enumerate() {
            let entry_id = if entry.entry_id.is_empty() {
                signature(&entry.config)
            } else {
                entry.entry_id.clone()
            };
            let count = duplicates
                .entry((entry.plugin_id.clone(), entry_id.clone()))
                .or_insert(0);
            let key = (entry.plugin_id.clone(), entry_id, *count);
            *count += 1;
            let origin = match previous.remove(&key) {
                Some((origin, old)) => {
                    if old.config != entry.config {
                        self.source_validation.remove(&key);
                        if let Some(work) = self.sources.remove(&key) {
                            self.supervisor.unlisten_source(work.ingest);
                        }
                        self.catalog.reconcile(&origin, &BTreeSet::new());
                        self.source_notices
                            .retain(|(order, _), _| *order != origin.order);
                        changed_local |= entry.plugin_id == LOCAL_FS;
                    }
                    origin
                }
                None => {
                    let origin = Origin {
                        order: self.next_origin,
                        plugin_id: entry.plugin_id.clone(),
                        alias: self.plugins.get(&entry.plugin_id).map_or_else(
                            || entry.plugin_id.clone(),
                            |plugin| plugin.alias.to_string(),
                        ),
                    };
                    self.next_origin += 1;
                    changed_local |= entry.plugin_id == LOCAL_FS;
                    origin
                }
            };
            order.insert(origin.order, index);
            self.source_specs.insert(key, (origin, entry.clone()));
        }
        for (key, (origin, _)) in previous {
            self.source_validation.remove(&key);
            if let Some(work) = self.sources.remove(&key) {
                self.supervisor.unlisten_source(work.ingest);
            }
            self.catalog.reconcile(&origin, &BTreeSet::new());
            self.source_notices
                .retain(|(order, _), _| *order != origin.order);
            changed_local |= origin.plugin_id == LOCAL_FS;
        }
        self.catalog.set_origin_order(order);
        self.refresh_source_read_roots();
        self.sync_watcher_roots();
        if changed_local {
            self.scan = None;
            self.scan_due = Instant::now();
            self.scan_started = false;
            self.initial_scan_complete = false;
        }
    }

    pub fn refresh_plugins(&mut self) {
        let rev = self.supervisor.plugins_rev();
        if rev == self.plugins_rev {
            return;
        }
        let Ok(plugins) = self.supervisor.plugins() else {
            return;
        };
        let updated: BTreeMap<_, _> = plugins
            .into_iter()
            .map(|plugin| (plugin.id.to_string(), plugin))
            .collect();
        let extensions: BTreeSet<_> = updated
            .values()
            .filter(|plugin| plugin.enabled)
            .flat_map(|plugin| plugin.manifest.enrichers.iter())
            .flat_map(|enricher| &enricher.accepts)
            .flat_map(|selector| &selector.extensions)
            .map(|ext| ext.trim_start_matches('.').to_ascii_lowercase())
            .collect();
        if extensions != self.extensions {
            self.extensions = extensions;
            if let Some(watcher) = &self.local_watcher {
                watcher.set_extensions(self.extensions.clone());
            }
            self.scan_due = Instant::now();
            self.scan = None;
            self.initial_scan_complete = false;
        }
        let disabled: Vec<_> = self
            .plugins
            .iter()
            .filter(|(id, old)| {
                old.enabled && updated.get(*id).is_none_or(|plugin| !plugin.enabled)
            })
            .map(|(id, old)| (id.clone(), old.clone()))
            .collect();
        for (id, plugin) in &disabled {
            self.sources.retain(|_, work| {
                if &work.origin.plugin_id != id {
                    return true;
                }
                self.catalog.reconcile(&work.origin, &BTreeSet::new());
                self.supervisor.unlisten_source(work.ingest);
                false
            });
            let mut cancelled = Vec::new();
            self.enrichment.retain(|(owner, _), work| {
                if owner == id {
                    cancelled.extend(work.submit.take());
                    false
                } else {
                    true
                }
            });
            self.pending_retry.retain(|(owner, _, _), _| owner != id);
            self.enrich_columns.retain(|(owner, _), _| owner != id);
            self.enrich_idle.retain(|(owner, _), _| owner != id);
            self.plugin_layout_changes.remove(id);
            for decl in &plugin.manifest.enrichers {
                self.catalog.withdraw(&enricher(plugin, decl));
            }
            if !self
                .catalog
                .fail_plugin_placeholders(id, "Plugin disabled")
                .is_empty()
            {
                self.reactive_scene_dirty = true;
            }
            self.dwell_gate.remove_plugin(id);
            self.pending_unprojects.retain(|entry| {
                !matches!(&entry.target, UnprojectTarget::ViewportEvent(t) if t.plugin_id == *id)
            });
            if let Some(mut state) = self.reactive_sessions.remove(id) {
                if let Some((_, submit)) = state.controls_call.take() {
                    cancelled.push(submit);
                }
                let _ = self.supervisor.notify(
                    id,
                    REACTIVE_SESSION_CLOSE,
                    &ReactiveSessionCloseParams {
                        session_id: self.session_str_id.clone(),
                        reactive_id: state.reactive_id,
                        reason: Some("Plugin disabled".into()),
                    },
                );
            }
            let before_sections = self.sections.len();
            self.sections
                .retain(|(owner, role), _| !(owner == id && role.starts_with("reactive:")));
            if self.sections.len() != before_sections {
                self.sections_rev += 1;
            }
            let (rejected, retained): (VecDeque<_>, VecDeque<_>) =
                std::mem::take(&mut self.submits)
                    .into_iter()
                    .partition(|submit| submit.alias == plugin.alias.as_str());
            self.submits = retained;
            for submit in rejected.into_iter().chain(cancelled) {
                self.reject(&submit, "Plugin became unavailable".into(), false);
            }
        }
        self.source_validation.retain(|(id, _, _), _| {
            self.plugins
                .get(id)
                .zip(updated.get(id))
                .is_some_and(|(old, new)| {
                    new.enabled
                        && new.config_rev == old.config_rev
                        && new.worker_gen == old.worker_gen
                })
        });
        // A replacement worker knows neither the vectors nor the projection
        // sequence of the frame we can still display.
        for (id, plugin) in &updated {
            if self
                .plugins
                .get(id)
                .is_some_and(|old| old.worker_gen != plugin.worker_gen)
            {
                for decl in &plugin.manifest.layouts {
                    if let Some(layout) = self.layouts.get_mut(&plugin.layout_id(&decl.id)) {
                        layout.projection_seq = 0;
                    }
                }
            }
        }
        self.lookup_rev += 1;
        self.plugins_rev = rev;
        self.plugins = updated;
        self.refresh_source_read_roots();
        if let Some(watcher) = &self.local_watcher {
            watcher.set_exclusions(self.scan_exclusions());
        }
    }

    pub fn restart(&mut self, plugin_id: &str, generation: u64) {
        self.lookup_rev += 1;
        if self
            .plugins
            .get(plugin_id)
            .is_some_and(|plugin| plugin.worker_gen > generation)
        {
            return;
        }
        if !self
            .catalog
            .fail_plugin_placeholders(plugin_id, "Plugin restarted")
            .is_empty()
        {
            self.reactive_scene_dirty = true;
        }
        self.dwell_gate.remove_plugin(plugin_id);
        self.pending_unprojects.retain(|entry| {
            !matches!(&entry.target, UnprojectTarget::ViewportEvent(t) if t.plugin_id == plugin_id)
        });
        if let Some(mut state) = self.reactive_sessions.remove(plugin_id) {
            if let Some((_, submit)) = state.controls_call.take() {
                self.reject(&submit, "Plugin restarted".into(), false);
            }
        }
        self.sources.retain(|_, work| {
            if work.origin.plugin_id != plugin_id {
                return true;
            }
            self.catalog.invalidate_streams(&work.origin);
            self.supervisor.unlisten_source(work.ingest);
            false
        });
        self.source_validation
            .retain(|(id, _, _), _| id != plugin_id);
        self.refresh_source_read_roots();
        self.fetches
            .retain(|_, fetch| fetch.origin.plugin_id != plugin_id);
        self.fetch_attempted.clear();
        self.announced.retain(|(id, _, _, _)| id != plugin_id);
        self.pending_retry.retain(|(id, _, _), _| id != plugin_id);
        self.enrich_columns.retain(|(id, _), _| id != plugin_id);
        self.enrich_idle.retain(|(id, _), _| id != plugin_id);
    }

    pub(crate) fn lookup_revision(&self) -> u64 {
        self.lookup_rev
    }

    pub(crate) fn plugin_activity(&mut self, id: &str, notice: &PluginActivityNotice) {
        if id == HOST_SCHEDULER_ACTIVITY_ID {
            return;
        }
        let wait = notice
            .message
            .as_deref()
            .filter(|message| message.starts_with("Waiting for GPU memory"));
        if let Some(reason) = wait {
            self.gpu_waits.insert(id.into(), reason.into());
        } else {
            self.gpu_waits.remove(id);
        }
        if let Some(plugin) = self.plugins.get(id) {
            let update_telemetry = notice.eta_seconds.is_some()
                || !notice.details.is_empty()
                || notice.progress.is_some()
                || wait.is_some();
            let details: Option<Vec<spatial_api::TaskProgressDetail>> =
                (!notice.details.is_empty()).then(|| {
                    notice
                        .details
                        .iter()
                        .map(|detail| spatial_api::TaskProgressDetail {
                            label: detail.label.clone(),
                            done_bytes: detail.done_bytes,
                            total_bytes: detail.total_bytes,
                            bytes_per_sec: detail.bytes_per_sec,
                            done_count: detail.done_count,
                            total_count: detail.total_count,
                        })
                        .collect()
                });
            for decl in &plugin.manifest.enrichers {
                let task = enrich_task(plugin, decl);
                if let Some(reason) = wait {
                    self.scheduler.waiting(
                        self.session,
                        &task,
                        "Embedding media",
                        Lane::Gpu,
                        reason,
                    );
                }
                if update_telemetry {
                    self.scheduler.telemetry(
                        self.session,
                        &task,
                        if wait.is_some() {
                            None
                        } else {
                            notice.eta_seconds
                        },
                        details.clone(),
                    );
                }
            }
        }
    }

    /// Makes GPU-lane enricher retries due immediately so opting into GPU
    /// lending clears pending fences via the normal retry path on the next tick.
    pub(crate) fn wake_gpu_enrichers(&mut self, now: Instant) {
        let gpu_keys: Vec<(String, String)> = self
            .plugins
            .iter()
            .flat_map(|(plugin_id, plugin)| {
                plugin
                    .manifest
                    .enrichers
                    .iter()
                    .filter(|decl| decl.resources == EnricherResource::Gpu)
                    .map(move |decl| (plugin_id.clone(), decl.id.clone()))
            })
            .collect();
        let matches_gpu = |plugin_id: &str, enricher: &Enricher| {
            gpu_keys
                .iter()
                .any(|(gpu_plugin, gpu_id)| gpu_plugin == plugin_id && gpu_id == &enricher.id)
        };
        self.retry_delay
            .retain(|(plugin_id, enricher), _| !matches_gpu(plugin_id, enricher));
        self.enrich_idle
            .retain(|(plugin_id, enricher), _| !matches_gpu(plugin_id, enricher));
        self.enrich_columns
            .retain(|(plugin_id, enricher), _| !matches_gpu(plugin_id, enricher));
        for ((plugin_id, enricher, _), retry) in &mut self.pending_retry {
            if matches_gpu(plugin_id, enricher) {
                retry.due = retry.due.min(now);
            }
        }
    }

    fn sync_lend_epoch(&mut self, now: Instant) {
        let epoch = self.scheduler.lend_epoch();
        if epoch != self.seen_lend_epoch {
            self.seen_lend_epoch = epoch;
            self.wake_gpu_enrichers(now);
        }
    }

    pub fn session_id(&self) -> u64 {
        self.session
    }

    pub fn ingest_for_origin(&self, origin: &Origin) -> Option<u64> {
        self.sources
            .values()
            .find(|work| &work.origin == origin)
            .map(|work| work.ingest)
    }

    pub fn source_batch(&mut self, plugin: &str, generation: u64, batch: SourceItemsBatchParams) {
        let Some(work) = self.sources.values_mut().find(|work| {
            work.origin.plugin_id == plugin
                && work.ingest == batch.ingest_id
                && work.generation == generation
        }) else {
            return;
        };
        for item in batch.items {
            work.seen.insert(item.item_key.clone());
            self.catalog.upsert(&work.origin, item);
        }
        for key in batch.removals {
            work.seen.remove(&key);
            self.catalog.remove(&work.origin, &key);
        }
        if let Some(message) = batch.progress_message {
            source_progress(
                &mut self.source_notices,
                &work.origin,
                work.seen.len(),
                message,
            );
        } else if !work.complete && !work.seen.is_empty() {
            let count = work.seen.len();
            source_progress(
                &mut self.source_notices,
                &work.origin,
                count,
                format!("Discovered {count} items"),
            );
        }
        if !batch.warnings.is_empty() {
            work.warnings.extend(batch.warnings.iter().cloned());
            source_notice(
                &mut self.source_notices,
                &work.origin,
                "warning",
                batch.warnings.join("\n"),
            );
        }
        if batch.complete && !work.failed {
            self.catalog.reconcile(&work.origin, &work.seen);
            work.complete = true;
        }
        self.scheduler.progress(
            self.session,
            &format!("{}:source", work.origin.alias),
            work.seen.len() as u64,
            if work.complete {
                work.seen.len() as u64
            } else {
                0
            },
        );
        self.supervisor.credit(plugin, batch.ingest_id);
    }

    fn start_sources(&mut self, now: Instant) {
        let mut running = BTreeMap::<String, usize>::new();
        for work in self.sources.values().filter(|work| work.call.is_some()) {
            *running.entry(work.origin.plugin_id.clone()).or_default() += 1;
        }
        for (key, (origin, entry)) in &mut self.source_specs {
            let id = &entry.plugin_id;
            if id == LOCAL_FS || running.get(id).copied().unwrap_or_default() >= SOURCE_CONCURRENCY
            {
                continue;
            }
            if !self.plugins.get(id).is_some_and(|plugin| {
                plugin.enabled
                    && !plugin.manifest.sources.is_empty()
                    && !matches!(
                        plugin.status,
                        spatial_api::PluginStatus::Error | spatial_api::PluginStatus::Unknown
                    )
            }) {
                source_notice(
                    &mut self.source_notices,
                    origin,
                    "error",
                    format!("Source plugin {id} is unavailable"),
                );
                continue;
            }
            let Some(plugin) = self
                .plugins
                .get(id)
                .filter(|plugin| plugin.status == spatial_api::PluginStatus::Running)
            else {
                continue;
            };
            let task = format!("{}:source", origin.alias);
            let run_now = self.scheduler.run_requested(self.session, &task);
            if let Some(work) = self.sources.get(key) {
                if work.generation == plugin.worker_gen
                    && work.config_rev == plugin.config_rev
                    && !(run_now && work.call.is_none())
                {
                    continue;
                }
            }
            if let Some(old) = self.sources.remove(key) {
                self.supervisor.unlisten_source(old.ingest);
                self.catalog.invalidate_streams(&old.origin);
            }
            if origin.alias != plugin.alias.as_str() {
                self.catalog.reconcile(origin, &BTreeSet::new());
                origin.alias = plugin.alias.to_string();
            }
            if local_source_paths(&entry.config).next().is_some() {
                let validation = self
                    .source_validation
                    .entry(key.clone())
                    .or_insert_with(|| {
                        match self.supervisor.call_with_wake(
                            id,
                            SOURCE_VALIDATE,
                            &SourceValidateParams {
                                config: entry.config.clone(),
                            },
                            CallOptions {
                                timeout: JOB_TIMEOUT,
                                ..Default::default()
                            },
                            Some(self.wake.clone()),
                        ) {
                            Ok(call) => SourceValidation::Pending(call),
                            Err(_) => SourceValidation::Settled(BTreeSet::new()),
                        }
                    });
                if let SourceValidation::Pending(call) = validation {
                    let Some(result) = call.try_result::<SourceValidateResult>() else {
                        continue;
                    };
                    let roots = result.ok().filter(|result| result.valid).map_or_else(
                        BTreeSet::new,
                        |result| {
                            let normalized = result.normalized.as_ref().unwrap_or(&entry.config);
                            validated_source_roots(&entry.config, normalized)
                        },
                    );
                    *validation = SourceValidation::Settled(roots);
                }
            }
            let Some(permit) = self.scheduler.try_permit(
                self.session,
                &task,
                &format!("Loading {}", origin.alias),
                Lane::Source,
                0,
            ) else {
                continue;
            };
            let ingest = self.supervisor.id();
            let result = self
                .supervisor
                .listen_source(id, ingest, self.session)
                .and_then(|()| {
                    self.supervisor.call_with_wake(
                        id,
                        SOURCE_INGEST,
                        &SourceIngestParams {
                            ingest_id: ingest,
                            entries: vec![entry.clone()],
                            credit_window: 4,
                        },
                        CallOptions {
                            timeout: SOURCE_TIMEOUT,
                            ..Default::default()
                        },
                        Some(self.wake.clone()),
                    )
                });
            self.source_notices
                .retain(|(order, _), _| *order != origin.order);
            let (call, failed) = match result {
                Ok(call) => {
                    *running.entry(id.clone()).or_default() += 1;
                    source_progress(
                        &mut self.source_notices,
                        origin,
                        0,
                        format!("Loading {}", origin.alias),
                    );
                    (Some(call), false)
                }
                Err(error) => {
                    self.supervisor.unlisten_source(ingest);
                    source_notice(
                        &mut self.source_notices,
                        origin,
                        "error",
                        format!("{}: {error}", origin.alias),
                    );
                    (None, true)
                }
            };
            self.lookup_rev += 1;
            self.sources.insert(
                key.clone(),
                SourceWork {
                    origin: origin.clone(),
                    generation: plugin.worker_gen,
                    config_rev: plugin.config_rev,
                    ingest,
                    seen: BTreeSet::new(),
                    warnings: BTreeSet::new(),
                    complete: false,
                    failed,
                    replied: None,
                    permit: call.as_ref().map(|_| permit),
                    call,
                },
            );
        }
        self.refresh_source_read_roots();
        for work in self.sources.values_mut() {
            let task = format!("{}:source", work.origin.alias);
            if work.permit.as_ref().is_some_and(Permit::cancelled) {
                work.call = None;
                work.permit = None;
                self.supervisor.unlisten_source(work.ingest);
                work.failed = true;
                // Allow a later Resume or Run now to create a new ingest.
                work.generation = 0;
                self.lookup_rev += 1;
                continue;
            }
            if let Some(result) = work
                .call
                .as_mut()
                .and_then(PendingCall::try_result::<Value>)
            {
                work.call = None;
                work.permit = None;
                match result {
                    Ok(_) => work.replied = Some(now),
                    Err(error) => {
                        source_notice(
                            &mut self.source_notices,
                            &work.origin,
                            "error",
                            format!("{}: {error}", work.origin.alias),
                        );
                        work.failed = true;
                        self.scheduler
                            .failed(self.session, &task, error.to_string());
                    }
                }
            }
            if work.complete && work.call.is_none() {
                self.scheduler.finished(self.session, &task);
            }
            if !work.complete
                && !work.failed
                && work
                    .replied
                    .is_some_and(|time| now - time >= Duration::from_secs(2))
            {
                // The RPC reply can overtake batches waiting in the host's bounded event queue.
                source_notice(
                    &mut self.source_notices,
                    &work.origin,
                    "error",
                    format!("{} ended without a final source batch", work.origin.alias),
                );
                work.failed = true;
            }
        }
    }

    fn root_stamps(&self) -> Vec<Option<SystemTime>> {
        self.catalog
            .roots
            .iter()
            .map(|root| {
                std::fs::metadata(root)
                    .and_then(|metadata| metadata.modified())
                    .ok()
            })
            .collect()
    }

    fn poll_scan(&mut self, now: Instant) {
        // A root's directory stamp detects top-level additions without walking
        // it. The periodic scan still reconciles changes in nested directories.
        if now >= self.root_check_due {
            self.root_check_due = now + ROOT_CHECK;
            let stamps = self.root_stamps();
            self.roots_changed |= stamps != self.root_stamps;
            self.root_stamps = stamps;
        }
        if self.scan.is_none()
            && (now >= self.scan_due
                || self.roots_changed
                || self.scheduler.run_requested(self.session, "core:scan"))
        {
            self.start_scan();
        }
        let mut drained = 0usize;
        while drained < 64 {
            let event = match self.scan.as_ref().map(|scan| scan.rx.try_recv()) {
                Some(Ok(event)) => event,
                Some(Err(TryRecvError::Disconnected)) => {
                    self.scan = None;
                    self.scan_due = if self.scheduler.stopped(self.session, "core:scan") {
                        now
                    } else {
                        now + LOCAL_RESCAN
                    };
                    break;
                }
                _ => break,
            };
            drained += 1;
            match event {
                ScanEvent::Items(origin, items) => {
                    let seen = self.scan_seen.entry(origin.clone()).or_default();
                    for source in items {
                        if let Some(live) = self.scan_epoch.latest(&source.item_key) {
                            if live.is_some() {
                                seen.insert(source.item_key.clone());
                            }
                            continue;
                        }
                        seen.insert(source.item_key.clone());
                        let before = self.catalog.source_revision;
                        let id = self.catalog.upsert(&origin, source);
                        if self.catalog.source_revision != before {
                            if let Some(path) = self.catalog.item(id).and_then(Item::primary_path) {
                                self.fingerprints.invalidate(Path::new(path));
                            }
                        }
                    }
                    let count = seen.len();
                    self.scheduler
                        .progress(self.session, "core:scan", count as u64, 0);
                    source_progress(
                        &mut self.source_notices,
                        &origin,
                        count,
                        format!("Scanned {count} files"),
                    );
                }
                ScanEvent::Notice(origin, notices) => {
                    let message = (!notices.is_empty()).then(|| notices.join(". "));
                    self.scan_notices.insert(origin.clone(), notices);
                    if let Some(message) = message {
                        source_notice(&mut self.source_notices, &origin, "warning", message);
                    } else {
                        self.source_notices.remove(&(origin.order, "warning"));
                    }
                }
                ScanEvent::Complete => {
                    self.scheduler.finished(self.session, "core:scan");
                    let mut seen = std::mem::take(&mut self.scan_seen);
                    let notices = std::mem::take(&mut self.scan_notices);
                    for origin in self
                        .catalog
                        .origins()
                        .filter(|origin| origin.plugin_id == LOCAL_FS)
                    {
                        seen.entry(origin.clone()).or_default();
                    }
                    for (origin, mut seen) in seen {
                        if let Some((_, entry)) =
                            self.source_specs.values().find(|(o, _)| o == &origin)
                        {
                            if let Some(root) = core_builtin::local_path(&entry.config)
                                .and_then(|s| Path::new(s).canonicalize().ok())
                            {
                                self.scan_epoch.reconcile(
                                    &root,
                                    core_builtin::local_recursive(&entry.config),
                                    &mut seen,
                                );
                            }
                        }
                        let origin_notices = notices.get(&origin).map(Vec::as_slice).unwrap_or(&[]);
                        if fs_watch::should_reconcile_after_scan(origin_notices, false) {
                            let before = self.catalog.source_revision;
                            self.catalog.reconcile(&origin, &seen);
                            if self.catalog.source_revision != before {
                                self.fingerprints.retain(|path| {
                                    self.catalog.by_key(&ItemKey::file(path)).is_some()
                                });
                            }
                        }
                    }
                    self.scan_epoch = ScanEpoch::default();
                    self.initial_scan_complete = true;
                    self.scan = None;
                    self.scan_due = now + LOCAL_RESCAN;
                    break;
                }
            }
        }
        if drained == 64 && self.scan.is_some() {
            self.wake.wake();
        }
    }

    fn start_scan(&mut self) {
        let has_local_sources = self
            .source_specs
            .values()
            .any(|(_, entry)| entry.plugin_id == LOCAL_FS);
        if !has_local_sources {
            self.scan_started = true;
            self.initial_scan_complete = true;
            return;
        }
        if self.scheduler.stopped(self.session, "core:scan") {
            self.scan_started = true;
            return;
        }
        let Some(permit) =
            self.scheduler
                .try_permit(self.session, "core:scan", "Scanning files", Lane::Scan, 0)
        else {
            return;
        };
        self.scan_started = true;
        self.roots_changed = false;
        self.scan_seen.clear();
        self.scan_epoch = ScanEpoch::default();
        self.scan_notices.clear();
        let mut roots = Vec::new();
        let initial_scan = self.probed.is_empty();
        for (origin, entry) in self.source_specs.values() {
            if entry.plugin_id != LOCAL_FS {
                continue;
            }
            let recursive = core_builtin::local_recursive(&entry.config);
            let root = core_builtin::local_path(&entry.config);
            let validated = root
                .ok_or_else(|| "Local source requires a path".to_owned())
                .and_then(|path| {
                    core_builtin::canonical_local_root(Path::new(path))
                        .map_err(|error| format!("Local source {path} is unavailable: {error}"))
                })
                .and_then(|path| {
                    if self.catalog.roots.contains(&path) {
                        Ok(path)
                    } else {
                        Err(format!(
                            "Local source {} changed after validation; reload the catalog",
                            path.display()
                        ))
                    }
                });
            match validated {
                Ok(root) => {
                    if initial_scan {
                        source_progress(
                            &mut self.source_notices,
                            origin,
                            0,
                            format!("Scanning {}", root.display()),
                        );
                    }
                    roots.push((origin.clone(), root, recursive));
                }
                Err(message) => source_notice(&mut self.source_notices, origin, "warning", message),
            }
        }
        let extensions = self.extensions.clone();
        let excluded = self.scan_exclusions();
        let (tx, rx) = mpsc::sync_channel(SCAN_CHANNEL_CAPACITY);
        let cancelled = Arc::new(AtomicBool::new(false));
        let wake = self.wake.clone();
        self.scan = Some(Scan {
            rx,
            cancelled: cancelled.clone(),
        });
        thread::spawn(move || {
            let mut chunk_limit = SCAN_INITIAL_CHUNK;
            for (origin, root, recursive) in roots {
                if cancelled.load(Ordering::Acquire) || permit.cancelled() {
                    return;
                }
                let mut batch = Vec::with_capacity(chunk_limit);
                let notices = core_builtin::walk_local_recursive(
                    &root,
                    recursive,
                    &extensions,
                    &excluded,
                    || cancelled.load(Ordering::Acquire) || permit.cancelled(),
                    |item| {
                        batch.push(item);
                        if batch.len() < chunk_limit {
                            return true;
                        }
                        chunk_limit = SCAN_CHUNK;
                        let ok = tx
                            .send(ScanEvent::Items(origin.clone(), std::mem::take(&mut batch)))
                            .is_ok();
                        if ok {
                            wake.wake();
                        }
                        ok
                    },
                );
                if !batch.is_empty() {
                    if tx.send(ScanEvent::Items(origin.clone(), batch)).is_err() {
                        return;
                    }
                    wake.wake();
                }
                if tx.send(ScanEvent::Notice(origin, notices)).is_err() {
                    return;
                }
                wake.wake();
            }
            if !permit.cancelled() && tx.send(ScanEvent::Complete).is_ok() {
                wake.wake();
            }
        });
    }

    fn local_origin_for_path(&self, canonical_path: &Path) -> Option<Origin> {
        resolve_local_origin(&self.source_specs, canonical_path)
    }

    fn local_origin_for_root(&self, root: &Path) -> Option<Origin> {
        self.local_origin_for_path(root)
    }

    pub(crate) fn discovery_catalog(
        &self,
        key: Option<String>,
    ) -> Result<crate::discovery::CatalogInfo> {
        use anyhow::Context;
        let mut info = crate::discovery::CatalogInfo::default();
        if let Some(key) = key {
            let active = self.active_layout();
            let (plugin, _) = self.layout_plugin(&active).context("Layout unavailable")?;
            let layout = self
                .layouts
                .get(&active)
                .context("Projection unavailable")?;
            let seed = self
                .catalog
                .by_key(&ItemKey::parse(key)?)
                .context("Unknown seed")?;
            anyhow::ensure!(
                layout
                    .result
                    .points
                    .iter()
                    .any(|p| p.item_id == seed.id && p.semantic_target_eligible),
                "Select an eligible image in the active layout"
            );
            info.provider = plugin.id.to_string();
            info.item_id = seed.id;
            info.frame_id = layout.result.frame_id.clone();
            info.projection_seq = layout.projection_seq;
            info.session = self.session;
        } else {
            info.fingerprints = self.fingerprints.clone();
            info.files = self
                .catalog
                .items()
                .filter_map(Item::primary_path)
                .map(PathBuf::from)
                .collect();
        }
        Ok(info)
    }

    pub(crate) fn discovery_roots(&self) -> Vec<PathBuf> {
        let excluded = self.scan_exclusions();
        self.catalog
            .roots
            .iter()
            .filter(|r| {
                self.discovery_dirs.contains_key(*r) && !excluded.iter().any(|e| r.starts_with(e))
            })
            .cloned()
            .collect()
    }
    pub(crate) fn index_discovery(
        &mut self,
        root: &Path,
        path: &Path,
        identity: fs_watch::DirIdentity,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let check = || -> Result<()> {
            anyhow::ensure!(
                self.catalog.roots.iter().any(|r| r == root)
                    && self.discovery_dirs.get(root) == Some(&identity)
                    && fs_watch::dir_identity(root)? == identity
                    && path.starts_with(root)
                    && !self.scan_exclusions().iter().any(|p| path.starts_with(p)),
                "Destination no longer available"
            );
            Ok(())
        };
        check()?;
        publish()?;
        check()?;
        let count = self.catalog.len();
        let id = self
            .live_file(path)
            .ok_or_else(|| anyhow::anyhow!("Cannot index approved image"))?;
        let Some((plugin, _)) = self.layout_plugin(&self.active_layout()) else {
            return Ok(());
        };
        let pending: BTreeMap<_, _> = plugin
            .manifest
            .enrichers
            .iter()
            .filter(|decl| decl.resources == EnricherResource::Gpu)
            .map(|decl| {
                let until = if decl.supports_cache_only {
                    SaveUntil::Projected
                } else {
                    SaveUntil::Enriched
                };
                (enricher(plugin, decl), until)
            })
            .collect();
        if !pending.is_empty() && self.catalog.len() > count {
            self.discovery_saves.insert(
                id,
                DiscoverySave {
                    pending,
                    dock_due: Some(Instant::now() + PENDING_RETRY_DELAY),
                },
            );
        }
        Ok(())
    }
    fn live_file(&mut self, path: &Path) -> Option<u64> {
        self.fingerprints.invalidate(path);
        let mut id = None;
        for (origin, entry) in self
            .source_specs
            .values()
            .filter(|(_, e)| e.plugin_id == LOCAL_FS)
        {
            let Some(root) = core_builtin::local_path(&entry.config)
                .and_then(|s| Path::new(s).canonicalize().ok())
            else {
                continue;
            };
            if !self.catalog.roots.contains(&root)
                || !path.starts_with(&root)
                || (!core_builtin::local_recursive(&entry.config) && path.parent() != Some(&root))
            {
                continue;
            }
            if let Some(item) = fs_watch::source_item_in_root(&root, path, &self.extensions) {
                if self.scan.is_some() {
                    self.scan_epoch
                        .key(item.item_key.clone(), Some(item.clone()));
                }
                id = Some(self.catalog.upsert(origin, item));
            }
        }
        self.reactive_scene_dirty |= id.is_some();
        id
    }

    fn poll_fs_watch(&mut self) {
        let mut drained = 0usize;
        while drained < 64 {
            let event = match self.local_watcher.as_ref().map(LocalWatchManager::try_recv) {
                Some(Ok(event)) => event,
                _ => break,
            };
            drained += 1;
            match event {
                FsWatchEvent::Upserted { paths, .. } => {
                    for path in paths {
                        self.live_file(&path);
                    }
                }
                FsWatchEvent::Removed { paths, .. } => {
                    let mut changed = false;
                    for path in paths {
                        if self.scan.is_some() {
                            self.scan_epoch.key(ItemKey::file(&path), None);
                        }
                        self.fingerprints.invalidate(&path);
                        if !self.catalog.remove_local_file(&path).is_empty() {
                            changed = true;
                        }
                    }
                    if changed {
                        self.reactive_scene_dirty = true;
                    }
                }
                FsWatchEvent::RemovedPrefix { dir, .. } => {
                    self.fingerprints.retain(|path| !path.starts_with(&dir));
                    if self.scan.is_some() {
                        self.scan_epoch.prefix(dir.clone());
                    }
                    if !self.catalog.remove_local_prefix(&dir).is_empty() {
                        self.reactive_scene_dirty = true;
                    }
                }
                FsWatchEvent::RescanNeeded { .. } => {
                    self.scan_due = Instant::now();
                    self.roots_changed = true;
                }
                FsWatchEvent::WatcherDegraded { root, reason } => {
                    if let Some(origin) = self.local_origin_for_root(&root) {
                        source_notice(&mut self.source_notices, &origin, "warning", reason);
                    }
                }
            }
        }
        if drained == 64 {
            self.wake.wake();
        }
    }

    fn scan_exclusions(&self) -> BTreeSet<PathBuf> {
        std::iter::once(self.cache.clone())
            .chain(self.cache.parent().map(|p| p.join("discovery")))
            .chain(
                self.plugins
                    .values()
                    .map(|p| p.data_dir.join(spatial_api::DISCOVERY_TRANSFER)),
            )
            .chain(
                self.plugins
                    .values()
                    .map(|plugin| plugin.data_dir.join("cache")),
            )
            .chain(
                self.plugins
                    .get(UrlCatalog::SOURCE_PLUGIN_ID)
                    .and_then(|plugin| plugin.settings.get("cache_dir"))
                    .map(ControlValue::as_text)
                    .filter(|dir| !dir.trim().is_empty())
                    .into_iter()
                    .flat_map(|dir| {
                        let version_dir = PathBuf::from(dir.trim())
                            .join(spatial_plugin_url_catalog::CACHE_VERSION_DIR);
                        ["catalogs", "downloads"].map(|name| version_dir.join(name))
                    }),
            )
            .chain(core_builtin::legacy_url_cache())
            .map(|path| path.canonicalize().unwrap_or(path))
            .collect()
    }

    fn refresh_source_read_roots(&mut self) {
        let mut roots_by_plugin = BTreeMap::<_, BTreeSet<_>>::new();
        for ((owner, _, _), validation) in &self.source_validation {
            if let SourceValidation::Settled(roots) = validation {
                if !roots.is_empty() {
                    roots_by_plugin
                        .entry(owner.clone())
                        .or_default()
                        .extend(roots.iter().cloned());
                }
            }
        }
        let roots: BTreeMap<_, Vec<_>> = roots_by_plugin
            .into_iter()
            .map(|(owner, roots)| (owner, roots.into_iter().collect()))
            .collect();
        let previous = {
            let mut current = self.source_read_roots.write().expect("source roots");
            if *current == roots {
                return;
            }
            std::mem::replace(&mut *current, roots.clone())
        };
        let changed: Vec<_> = self
            .catalog
            .items()
            .filter_map(|item| {
                let (owner, _, path) = item.primary_file()?;
                let approved = |roots: &BTreeMap<String, Vec<PathBuf>>| {
                    roots
                        .get(&owner.plugin_id)
                        .is_some_and(|roots| approved_path(Path::new(path), roots).is_some())
                };
                (approved(&previous) != approved(&roots)).then_some(item.id)
            })
            .collect();
        for id in &changed {
            self.probed.remove(id);
            self.probe_pending.remove(id);
            self.catalog.dirty_probes.push_back(*id);
            for probe in self.media_probes.iter().filter(|probe| probe.id == *id) {
                probe.cancellation.store(true, Ordering::Release);
            }
            self.catalog.probe(*id, BTreeMap::new(), Vec::new());
        }
        if !changed.is_empty() {
            self.probe_roots_gen = self.probe_roots_gen.saturating_add(1);
            self.image_probes.cancel_column();
            let pending: Vec<_> = std::mem::take(&mut self.probe_pending)
                .into_iter()
                .collect();
            for id in pending {
                self.catalog.dirty_probes.push_back(id);
            }
        }
    }

    /// Records the scene's coordinate frame and resident page as published at
    /// `coord_revision`, so the first camera report in a new revision pins and
    /// applies hysteresis against the residents actually sent to the viewer.
    pub(crate) fn frame_published(&mut self, scene: &Scene, coord_revision: u64) {
        self.built_frame.replace(scene.coordinate_frame.clone());
        if self.published_frame.as_ref().is_none_or(|published| {
            published.0 != scene.coordinate_frame || published.1 != coord_revision
        }) {
            let mut adopted = scene.resident_page.clone();
            adopted.coord_revision = coord_revision;
            *self.page.borrow_mut() = adopted;
            self.published_frame = Some((scene.coordinate_frame.clone(), coord_revision));
            self.camera = None;
        }
    }

    /// Applies a camera report made in the published `coord_revision`.
    ///
    /// The camera ranks probe and enrichment work and, on a capped first page,
    /// chooses which placed items are resident; a resident `nearest_key` is
    /// never evicted. `around_camera` re-ranks queued work right away and asks
    /// each enricher to plan around the camera once. Camera state only counts
    /// while its revision is the published one and the scene is built in that
    /// frame; scenes built but never published leave it untouched.
    pub(crate) fn viewport(
        &mut self,
        coord_revision: u64,
        position: [f32; 3],
        nearest_key: Option<&str>,
        around_camera: bool,
    ) {
        let previous = self.camera.take();
        if !position.iter().all(|value| value.is_finite()) {
            return;
        }
        let pinned = nearest_key
            .and_then(|key| ItemKey::parse(key).ok())
            .and_then(|key| self.catalog.by_key(&key))
            .map(|item| item.id);
        let request = if around_camera {
            self.probe_order = None;
            self.camera_requests += 1;
            Some(self.camera_requests)
        } else {
            previous
                .filter(|previous| previous.coord_revision == coord_revision)
                .and_then(|previous| previous.request)
        };
        self.camera = Some(Camera {
            coord_revision,
            position,
            pinned,
            request,
        });
        let page = self.page.borrow();
        let changed = self.current_camera().is_some_and(|camera| {
            page.coord_revision != camera.coord_revision
                || (page.candidates.len() > page.capacity
                    && page.select(camera.position, camera.pinned) != page.ids)
        });
        drop(page);
        if changed {
            self.page_rev += 1;
        }
    }

    /// The camera, when it was reported in the published revision and the
    /// last built scene is in that revision's frame.
    fn current_camera(&self) -> Option<&Camera> {
        let (frame, revision) = self.published_frame.as_ref()?;
        self.camera.as_ref().filter(|camera| {
            camera.coord_revision == *revision && *frame == *self.built_frame.borrow()
        })
    }

    fn distance_to_view(&self, id: u64) -> u32 {
        let Some(camera) = self.current_camera() else {
            return 0;
        };
        let Some(point) = self.positions.borrow().get(&id).copied() else {
            return u32::MAX;
        };
        (squared_distance(point, camera.position) * 1024.0) as u32
    }

    fn poll_probe(&mut self) {
        self.unapproved_probes
            .retain(|id| self.catalog.item(*id).is_some());
        self.image_probes
            .set_target_workers(self.scheduler.effective_cpu_workers());

        for result in self.image_probes.drain() {
            self.finish_image_probe(result);
        }

        let mut index = 0;
        while index < self.media_probes.len() {
            let probe = &self.media_probes[index];
            let output = match probe.rx.try_recv() {
                Ok(output) => output,
                Err(TryRecvError::Disconnected) => None,
                Err(TryRecvError::Empty) => {
                    index += 1;
                    continue;
                }
            };
            let probe = self.media_probes.swap_remove(index);
            self.finish_media_probe(probe, output);
        }

        if self.image_probes.permit_cancelled() {
            self.image_probes.cancel_column();
            self.image_probes.take_permit();
            for id in std::mem::take(&mut self.probe_pending) {
                self.catalog.dirty_probes.push_back(id);
            }
        } else if self.image_probes.has_live_permit() && !self.image_probes.is_busy() {
            let remaining: Vec<u64> = self
                .probe_pending
                .iter()
                .copied()
                .filter(|&id| self.needs_probe_item(id).is_some())
                .collect();
            self.probe_pending.clear();
            if remaining.is_empty() {
                self.image_probes.take_permit();
            } else {
                for id in remaining {
                    self.catalog.dirty_probes.push_back(id);
                }
            }
        }

        if self.scheduler.stopped(self.session, "core:probe") {
            return;
        }

        // Partition newly dirty items into image probes and media (FFprobe) probes.
        if !self.catalog.dirty_probes.is_empty() {
            let dirty = std::mem::take(&mut self.catalog.dirty_probes);
            let mut seen = BTreeSet::new();
            for id in dirty {
                if !seen.insert(id) {
                    continue;
                }
                if self.needs_probe_item(id).is_none() {
                    if self.catalog.item(id).is_none() {
                        self.probed.remove(&id);
                        self.unapproved_probes.remove(&id);
                        self.probe_pending.remove(&id);
                    }
                    continue;
                }
                if self.is_media_probe(id) {
                    self.probe_media.push_back(id);
                } else {
                    self.catalog.dirty_probes.push_back(id);
                }
            }
        }

        let order = self.current_camera().map(|camera| {
            (
                self.catalog.source_revision,
                self.positions_rev.get(),
                camera.position,
            )
        });
        let order_changed = order.is_some() && self.probe_order != order;
        if order_changed {
            self.probe_order = order;
            let mut queue = std::mem::take(&mut self.catalog.dirty_probes);
            queue
                .make_contiguous()
                .sort_by_cached_key(|id| self.distance_to_view(*id));
            self.catalog.dirty_probes = queue;
            let mut media = std::mem::take(&mut self.probe_media);
            media
                .make_contiguous()
                .sort_by_cached_key(|id| self.distance_to_view(*id));
            self.probe_media = media;
        }

        if self.scheduler.parallel_media() {
            self.poll_media_probe();
        }

        let need_column = !self.catalog.dirty_probes.is_empty()
            || (order_changed && !self.probe_pending.is_empty());
        if need_column {
            self.rebuild_image_probe_column();
        }

        if self.catalog.dirty_probes.is_empty() && self.probe_pending.is_empty() {
            self.poll_media_probe();
        }

        let pending = self.catalog.dirty_probes.len()
            + self.probe_pending.len()
            + self.probe_media.len()
            + self.media_probes.len();
        if pending == 0 && !self.image_probes.is_busy() {
            self.image_probes.take_permit();
            self.scheduler.finished(self.session, "core:probe");
        } else {
            self.scheduler.progress(
                self.session,
                "core:probe",
                self.probe_done,
                self.probe_done + pending as u64,
            );
        }
    }

    fn rebuild_image_probe_column(&mut self) {
        let mut candidate_ids =
            Vec::with_capacity(self.probe_pending.len() + self.catalog.dirty_probes.len());
        let mut seen = BTreeSet::new();
        for &id in self
            .catalog
            .dirty_probes
            .iter()
            .chain(self.probe_pending.iter())
        {
            if seen.insert(id) && self.needs_probe_item(id).is_some() {
                candidate_ids.push(id);
            }
        }
        if candidate_ids.is_empty() {
            self.catalog.dirty_probes.clear();
            self.probe_pending.clear();
            self.image_probes.cancel_column();
            self.image_probes.take_permit();
            return;
        }
        if self.current_camera().is_some() {
            candidate_ids.sort_by_cached_key(|id| self.distance_to_view(*id));
        }
        let effective = self.scheduler.effective_cpu_workers();
        let wanted_slots = candidate_ids
            .len()
            .div_ceil(IMAGE_PROBE_CHUNK)
            .min(effective.saturating_sub(1).max(1))
            .max(1);
        let permit = if self.image_probes.has_live_permit()
            && self.image_probes.granted_slots() >= wanted_slots
            && self.image_probes.granted_slots() <= effective
        {
            None
        } else {
            // Drop any undersized or oversubscribed permit before requesting a
            // fresh slot count so the scheduler's CPU accounting stays exact.
            self.image_probes.take_permit();
            let distance = self.distance_to_view(candidate_ids[0]);
            let Some(granted) = self.scheduler.try_permits(
                self.session,
                "core:probe",
                "Reading file info",
                Lane::Cpu,
                distance,
                wanted_slots,
            ) else {
                // Stop any previously running column so no probe worker runs
                // outside the scheduler's CPU accounting after dropping the permit.
                self.image_probes.cancel_column();
                self.catalog.dirty_probes = candidate_ids.into_iter().collect();
                self.probe_pending.clear();
                return;
            };
            Some(granted)
        };

        self.catalog.dirty_probes.clear();
        self.probe_pending.clear();
        let source_roots_guard = self.source_read_roots.read().expect("source roots");
        let mut roots_cache: BTreeMap<usize, Arc<Vec<PathBuf>>> = BTreeMap::new();
        let mut tasks = Vec::with_capacity(candidate_ids.len());
        let roots_gen = self.probe_roots_gen;
        for id in candidate_ids {
            let Some(item) = self.needs_probe_item(id) else {
                continue;
            };
            let Some((owner, repr, _)) = item.primary_file() else {
                continue;
            };
            let primary_rev = item.primary_rev;
            let repr = repr.clone();
            let roots = roots_cache
                .entry(owner.order)
                .or_insert_with(|| {
                    let mut roots = self.representation_roots(Some(owner));
                    if let Some(extra) = source_roots_guard.get(&owner.plugin_id) {
                        roots.extend(extra.iter().cloned());
                    }
                    Arc::new(roots)
                })
                .clone();
            self.unapproved_probes.remove(&id);
            self.probe_pending.insert(id);
            tasks.push(ProbeTask {
                id,
                primary_rev,
                roots_gen,
                repr,
                roots,
            });
        }
        drop(source_roots_guard);
        self.image_probes.install_column(tasks, permit);
    }

    fn is_media_probe(&self, id: u64) -> bool {
        self.catalog
            .item(id)
            .and_then(Item::primary_file)
            .is_some_and(|(_, repr, _)| {
                repr.mime.starts_with("video/") || repr.mime.starts_with("audio/")
            })
    }

    fn poll_media_probe(&mut self) {
        let limit = self.scheduler.media_probe_limit();
        while self.media_probes.len() < limit {
            let Some(id) = self.probe_media.pop_front() else {
                break;
            };
            if !self.start_media_probe(id) {
                self.probe_media.push_front(id);
                break;
            }
        }
    }

    fn finish_image_probe(&mut self, result: ProbeResult) {
        if result.roots_gen != self.probe_roots_gen {
            return;
        }
        self.probe_pending.remove(&result.id);
        if self
            .catalog
            .item(result.id)
            .is_none_or(|item| item.primary_rev != result.primary_rev)
        {
            return;
        }
        if self.probed.get(&result.id) == Some(&result.primary_rev) {
            return;
        }
        self.probed.insert(result.id, result.primary_rev);
        if let Some((facets, reprs)) = result.output {
            self.catalog.probe(result.id, facets, reprs);
            self.cache_rev += 1;
        } else {
            self.unapproved_probes.insert(result.id);
        }
        self.probe_done += 1;
    }

    fn finish_media_probe(&mut self, probe: MediaProbe, output: Option<ProbeOutput>) {
        if self
            .catalog
            .item(probe.id)
            .is_none_or(|item| item.primary_rev != probe.primary_rev)
        {
            return;
        }
        if probe.cancellation.load(Ordering::Acquire) {
            if !self.media_probes.iter().any(|active| active.id == probe.id) {
                self.probed.remove(&probe.id);
                self.catalog.dirty_probes.push_back(probe.id);
            }
            return;
        }
        let already = self.probed.insert(probe.id, probe.primary_rev) == Some(probe.primary_rev);
        if let Some((facets, reprs)) = output {
            self.catalog.probe(probe.id, facets, reprs);
            self.cache_rev += 1;
        } else {
            self.unapproved_probes.insert(probe.id);
        }
        if !already {
            self.probe_done += 1;
        }
    }

    fn start_media_probe(&mut self, id: u64) -> bool {
        if self.pending_media_probe_item(id).is_none() {
            if self.catalog.item(id).is_none() {
                self.probed.remove(&id);
                self.unapproved_probes.remove(&id);
            }
            return true;
        }
        let Some(permit) = self.scheduler.try_permit(
            self.session,
            "core:probe",
            "Reading file info",
            Lane::MediaProbe,
            self.distance_to_view(id),
        ) else {
            return false;
        };
        let cancellation = permit.cancellation();
        let Some(item) = self.pending_media_probe_item(id) else {
            return true;
        };
        let Some((owner, repr, _)) = item.primary_file() else {
            return true;
        };
        let mut roots = self.representation_roots(Some(owner));
        if let Some(extra) = self
            .source_read_roots
            .read()
            .expect("source roots")
            .get(&owner.plugin_id)
        {
            roots.extend(extra.iter().cloned());
        }
        let repr = repr.clone();
        let primary_rev = item.primary_rev;
        let (result, rx) = mpsc::channel();
        self.unapproved_probes.remove(&id);
        self.media_probes.push(MediaProbe {
            id,
            primary_rev,
            rx,
            cancellation,
        });
        let cache = self.cache.join("posters");
        let session_cancelled = self.cancelled.clone();
        let wake = self.wake.clone();
        thread::spawn(move || {
            let cancelled = || session_cancelled.load(Ordering::Acquire) || permit.cancelled();
            if !cancelled() {
                let output = match &repr.access {
                    RepresentationAccess::FilePath { path }
                        if approved_path(Path::new(path), &roots).is_some() =>
                    {
                        Some(core_builtin::probe_file_cancellable(
                            &repr, &cache, cancelled,
                        ))
                    }
                    _ => None,
                };
                let _ = result.send(output);
                wake.wake();
            }
        });
        true
    }

    fn needs_probe_item(&self, id: u64) -> Option<&Item> {
        let item = self.catalog.item(id)?;
        if !item.is_ready() {
            return None;
        }
        if self.probed.get(&id) == Some(&item.primary_rev) {
            return None;
        }
        item.primary_file()?;
        Some(item)
    }

    fn pending_media_probe_item(&self, id: u64) -> Option<&Item> {
        let item = self.needs_probe_item(id)?;
        if self.media_probes.iter().any(|probe| {
            probe.id == id
                && probe.primary_rev == item.primary_rev
                && !probe.cancellation.load(Ordering::Acquire)
        }) {
            return None;
        }
        Some(item)
    }

    fn representation_roots(&self, owner: Option<&Origin>) -> Vec<PathBuf> {
        let mut roots = self.catalog.roots.clone();
        roots.push(self.cache.clone());
        if let Some(plugin) = owner.and_then(|origin| self.plugins.get(&origin.plugin_id)) {
            roots.push(plugin.data_dir.clone());
            if matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "url-catalog") {
                roots.extend(core_builtin::legacy_url_cache());
            }
        }
        roots
    }

    fn approved_representation(&self, path: &Path, owner: Option<&Origin>) -> bool {
        approved_path(path, &self.representation_roots(owner)).is_some()
            || owner.is_some_and(|origin| {
                self.source_read_roots
                    .read()
                    .expect("source roots")
                    .get(&origin.plugin_id)
                    .is_some_and(|roots| approved_path(path, roots).is_some())
            })
    }

    pub fn tick(&mut self, now: Instant) {
        self.refresh_plugins();
        self.poll_fs_watch();
        self.poll_scan(now);
        self.start_sources(now);
        self.poll_probe();
        self.poll_fetches();
        self.sync_lend_epoch(now);
        self.poll_enrichers();
        self.poll_layout();
        self.poll_discovery_saves(now);
        self.poll_reactive();
        self.save_cache(now, false);
    }

    fn poll_discovery_saves(&mut self, now: Instant) {
        if self.discovery_saves.is_empty() {
            return;
        }
        self.discovery_saves.retain(|id, save| {
            let Some(item) = self.catalog.item(*id) else {
                return false;
            };
            let projecting = self
                .pending_layout
                .as_ref()
                .is_some_and(|work| work.projected_saves.contains_key(id));
            // A crash can cancel the projection before the replacement
            // worker starts. Only a successful frame acknowledges the save.
            save.pending
                .retain(|target, until| match item.output_state(target) {
                    None | Some(EnricherItemState::Pending) => true,
                    Some(EnricherItemState::Done) => matches!(until, SaveUntil::Projected),
                    Some(_) => false,
                });
            if save.dock_due.is_some_and(|due| due <= now) {
                let enriching = self.enrichment.iter().any(|((_, target), work)| {
                    save.pending.contains_key(target) && work.fences.contains_key(id)
                });
                if enriching || projecting {
                    return true;
                }
                save.dock_due = None;
                self.layouts_rev += 1;
                self.reactive_scene_dirty = true;
            }
            save.dock_due.is_some() || !save.pending.is_empty()
        });
    }

    fn discovery_active(&self) -> bool {
        !self.scan_started
            || (self.scan.is_some() && !self.initial_scan_complete)
            || self.source_specs.iter().any(|(key, (_, entry))| {
                entry.plugin_id != LOCAL_FS
                    && self.plugins.get(&entry.plugin_id).is_some_and(|plugin| {
                        plugin.enabled
                            && !plugin.manifest.sources.is_empty()
                            && !matches!(
                                plugin.status,
                                spatial_api::PluginStatus::Error
                                    | spatial_api::PluginStatus::Unknown
                            )
                    })
                    && !self.scheduler.stopped(
                        self.session,
                        &format!("{}:source", self.source_specs[key].0.alias),
                    )
                    && self
                        .sources
                        .get(key)
                        .is_none_or(|work| !work.failed && (!work.complete || work.call.is_some()))
            })
    }

    pub fn ingest_active(&self) -> bool {
        self.discovery_active()
            || self.scan.is_some()
            || !self.enrichment.is_empty()
            || !self.fetches.is_empty()
    }

    pub fn layout_handoff_pending(&self, previous_layout: &str) -> bool {
        let active = self.active_layout();
        if active == previous_layout || self.scheduler.stopped(self.session, &layout_task(&active))
        {
            return false;
        }
        if self
            .pending_layout
            .as_ref()
            .is_some_and(|work| work.id == active)
        {
            return true;
        }
        !self.layouts.contains_key(&active)
            && self
                .layout_plugin(&active)
                .is_some_and(|(plugin, _)| plugin.status == spatial_api::PluginStatus::Running)
            && !self.failed_layout.as_ref().is_some_and(|(id, signature)| {
                id == &active
                    && self
                        .layout_input_rev
                        .as_ref()
                        .is_some_and(|(_, current)| current == signature)
            })
    }

    pub fn initial_load_settled(&self) -> bool {
        let active = self.active_layout();
        !self.discovery_active()
            && self.fetches.is_empty()
            && (active == GRID
                || self.scheduler.stopped(self.session, &layout_task(&active))
                || self.layouts.contains_key(&active)
                || self
                    .failed_layout
                    .as_ref()
                    .is_some_and(|(id, _)| id == &active)
                || self
                    .layout_plugin(&active)
                    .is_some_and(|(plugin, _)| plugin.status == spatial_api::PluginStatus::Error))
    }

    pub fn ready(&self) -> bool {
        let enricher_starting = self.plugins.values().any(|plugin| {
            plugin.enabled
                && plugin.status == spatial_api::PluginStatus::Starting
                && plugin.manifest.enrichers.iter().any(|decl| {
                    !self
                        .scheduler
                        .stopped(self.session, &enrich_task(plugin, decl))
                })
        });
        self.initial_load_settled()
            && self.pending_layout.is_none()
            && !self.ingest_active()
            && !enricher_starting
            && !self.image_probes.is_busy()
            && self.probe_pending.is_empty()
            && self.media_probes.is_empty()
            && self.catalog.dirty_probes.is_empty()
            && self.probe_media.is_empty()
    }

    /// Earliest future time-based deadline for the session worker to wake when
    /// no asynchronous completion event arrives sooner.
    ///
    /// Past or already-due entries (`due <= now`) are ignored: anything ready at
    /// `now` already had its chance to run during `tick(now)`, and anything
    /// blocked on a disabled plugin, stopped task, or scheduler gate wakes via
    /// explicit events rather than spinning on a zero timeout.
    pub(crate) fn next_deadline(&self, now: Instant) -> Option<Instant> {
        let mut earliest: Option<Instant> = None;
        let mut consider = |due: Instant| {
            if due > now {
                earliest = Some(earliest.map_or(due, |current| current.min(due)));
            }
        };
        let has_local = self
            .source_specs
            .values()
            .any(|(_, entry)| entry.plugin_id == LOCAL_FS);
        if has_local {
            consider(self.root_check_due);
            if self.scan.is_none() && !self.scheduler.stopped(self.session, "core:scan") {
                consider(self.scan_due);
            }
        }
        for work in self.sources.values() {
            if !work.complete && !work.failed {
                if let Some(replied) = work.replied {
                    consider(replied + Duration::from_secs(2));
                }
            }
        }
        for (_, due) in self.enrich_idle.values() {
            consider(*due);
        }
        for retry in self.pending_retry.values() {
            consider(retry.due);
        }
        for due in self
            .discovery_saves
            .values()
            .filter_map(|save| save.dock_due)
        {
            consider(due);
        }
        let active_layout = self.active_layout();
        if let Some((plugin, _)) = self.layout_plugin(&active_layout) {
            let plugin_id = plugin.id.to_string();
            if let Some(changes) = self
                .plugin_layout_changes
                .get(&plugin_id)
                .filter(|changes| !changes.ids.is_empty())
            {
                consider(changes.due);
            }
        }
        if let Some(changes) = self
            .facet_layout_changes
            .as_ref()
            .filter(|changes| !changes.ids.is_empty())
        {
            consider(changes.due);
        }
        if let Some(warm) = self.warm.as_ref() {
            if let Some(due) = warm.next_due((self.catalog.source_revision, self.cache_rev)) {
                consider(due);
            }
        }
        if let Some(due) = self.scheduler.next_deadline(self.session, now) {
            consider(due);
        }
        if let Some(retry) = &self.layout_retry {
            consider(retry.due);
        }
        earliest
    }

    pub(crate) fn active_layout(&self) -> String {
        let layout = composer::text_value(&self.values, LAYOUT, GRID);
        if self.layout_plugin(layout).is_some() {
            layout.into()
        } else {
            GRID.into()
        }
    }

    fn layout_plugin(&self, id: &str) -> Option<(&Plugin, &spatial_plugin_protocol::LayoutDecl)> {
        self.plugins
            .values()
            .filter(|plugin| plugin.enabled)
            .find_map(|plugin| {
                plugin
                    .manifest
                    .layouts
                    .iter()
                    .find(|decl| plugin.layout_id(&decl.id) == id)
                    .map(|decl| (plugin, decl))
            })
    }

    fn page_limit(&self) -> usize {
        if self.request.limit == 0 {
            MAX_PAGE
        } else {
            self.request.limit.min(MAX_PAGE)
        }
    }

    fn bindings(&self) -> ScoreBindings {
        let binding = |id| {
            let selected = composer::text_value(&self.values, id, "");
            (!selected.is_empty()).then(|| selected.to_owned())
        };
        ScoreBindings {
            highlight: binding(HIGHLIGHT),
            place: binding(PLACE),
            filters: self
                .known_scores
                .iter()
                .filter_map(|channel| {
                    let id = composer::filter_id(channel);
                    let parameter = composer::filter_value_id(channel);
                    let filter = match composer::text_value(&self.values, &id, "") {
                        "threshold" => ScoreFilter::Threshold(core_builtin::number(
                            &self.values,
                            &parameter,
                            0.0,
                        ) as f32),
                        "top" => ScoreFilter::Top(
                            core_builtin::number(&self.values, &parameter, 100.0)
                                .clamp(1.0, 100_000.0) as usize,
                        ),
                        _ => return None,
                    };
                    Some((channel.clone(), filter))
                })
                .collect(),
        }
    }

    fn current_plugin_controls(&self, plugin: &Plugin, submit: Option<&Submit>) -> ControlValues {
        let (mut controls, _) = strip_plugin_controls(&plugin.alias, &self.values, None);
        let submitted_keys: BTreeSet<String> = if let Some(submit) = submit {
            let (proposed, _) = strip_plugin_controls(&plugin.alias, &submit.changes, None);
            let keys = proposed.keys().cloned().collect();
            controls.extend(proposed);
            keys
        } else {
            BTreeSet::new()
        };
        let saved_order = saved_grid_order(plugin, &controls);
        if let Some(mut defaults) = self.plugin_control_defaults(plugin) {
            if matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "dimensions") {
                // Displayed automatic axes must be recalculated as facets arrive.
                for axis in DIMENSIONS_AXES.into_iter().chain(["x", "y", "z"]) {
                    defaults.remove(axis);
                    if let Some(value) = controls.remove(axis) {
                        defaults.insert(axis.to_owned(), value);
                    }
                }
            }
            if matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "shapes")
                && !controls.contains_key("shape")
            {
                defaults.remove("shape");
            }
            if matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "embeddings") {
                if let Some(order) = saved_order {
                    defaults.insert("grid_order".into(), order.clone());
                    controls.insert("grid_order".into(), order);
                }
                if !controls.contains_key("scale") {
                    defaults.remove("scale");
                }
                if !controls.contains_key("sampler")
                    && (controls.contains_key("mode") || controls.contains_key("layout"))
                {
                    defaults.remove("sampler");
                    defaults.remove("dimensions");
                    for legacy in ["mode", "layout", "text_plane", "pc_x", "pc_y", "pc_z"] {
                        if let Some(value) = controls.get(legacy) {
                            defaults.insert(legacy.to_owned(), value.clone());
                        }
                    }
                }
            }
            let prefix = format!("{}::", plugin.alias);
            for (key, value) in controls {
                if let Some(current) = defaults.get_mut(&key) {
                    *current = value;
                } else if submitted_keys.contains(&key)
                    || self
                        .unlisted_submitted_keys
                        .contains(&format!("{prefix}{key}"))
                {
                    defaults.insert(key, value);
                }
            }
            defaults
        } else {
            controls
        }
    }

    /// Current unqualified controls for `plugin`, including any in-flight or
    /// queued submits so action queries/executions see pending edits immediately.
    pub(crate) fn effective_plugin_controls(&self, plugin: &Plugin) -> ControlValues {
        let mut controls = self.current_plugin_controls(plugin, None);
        let mut overlay = |submit: &Submit| {
            if submit.alias == plugin.alias.as_str() {
                let (proposed, _) = strip_plugin_controls(&plugin.alias, &submit.changes, None);
                controls.extend(proposed);
            }
        };
        if let Some(submit) = self
            .pending_layout
            .as_ref()
            .and_then(|work| work.submit.as_ref())
        {
            overlay(submit);
        }
        for submit in &self.submits {
            overlay(submit);
        }
        controls
    }

    pub(crate) fn action_plugin_controls(&self) -> BTreeMap<String, ControlValues> {
        self.plugins
            .values()
            .filter(|plugin| plugin.enabled && !plugin.manifest.actions.is_empty())
            .map(|plugin| {
                (
                    plugin.id.to_string(),
                    self.effective_plugin_controls(plugin),
                )
            })
            .collect()
    }

    fn plugin_control_defaults(&self, plugin: &Plugin) -> Option<ControlValues> {
        let key = plugin.id.to_string();
        let sections: Vec<_> = self
            .sections
            .iter()
            .filter(|((id, role), _)| {
                id == &key
                    && (role.starts_with("enrich:")
                        || role.starts_with("reactive:")
                        || role == &self.active_layout())
            })
            .flat_map(|(_, sections)| sections.iter().cloned())
            .collect();
        if sections.is_empty() {
            return None;
        }
        let value = serde_json::json!([{"kind": "sections", "id": "plugin", "sections": sections}]);
        let widgets = serde_json::from_value::<Vec<ControlWidget>>(value).ok()?;
        let panel = spatial_api::ControlPanel {
            widgets,
            ..Default::default()
        };
        let defaults: ControlValues = panel
            .walk()
            .into_iter()
            .filter_map(|(widget, _)| Some((widget.id().to_owned(), widget.value()?)))
            .collect();
        (!defaults.is_empty()).then_some(defaults)
    }

    /// A warm frame contains positions, but a new worker can only project
    /// items it has processed. Removed items and terminal outcomes are final.
    fn restored_items<'a>(&'a self, cached: &'a CachedLayout) -> impl Iterator<Item = &'a Item> {
        cached
            .result
            .points
            .iter()
            .filter_map(|point| self.catalog.item(point.item_id))
            .filter(|item| item.is_ready())
    }

    fn awaiting_layout_inputs(
        &self,
        plugin: &Plugin,
        layout: &str,
        catalog_id: &str,
        cache_key: &str,
    ) -> bool {
        let Some(cached) = self.layouts.get(layout).filter(|cached| {
            cached.projection_seq == 0
                && cached.catalog_id == catalog_id
                && cached.cache_key == cache_key
        }) else {
            return false;
        };
        plugin
            .manifest
            .enrichers
            .iter()
            .filter(|decl| decl.supports_cache_only)
            .any(|decl| {
                let target = enricher(plugin, decl);
                self.restored_items(cached).any(|item| {
                    matches!(
                        item.worker_state(&target, plugin.worker_gen),
                        None | Some(EnricherItemState::Pending)
                    )
                })
            })
    }

    fn enrichment_settled(
        &self,
        plugin: &Plugin,
        eligible: &[&Item],
        catalog_complete: bool,
    ) -> bool {
        catalog_complete
            && plugin.manifest.enrichers.iter().all(|decl| {
                let target = enricher(plugin, decl);
                eligible.iter().all(|item| {
                    !matches!(
                        item.worker_state(&target, plugin.worker_gen),
                        None | Some(EnricherItemState::Pending)
                    )
                })
            })
    }

    fn poll_layout(&mut self) {
        let id = self.active_layout();
        let task_id = layout_task(&id);
        let run_now = self.scheduler.run_requested(self.session, &task_id);
        if let Some(retry) = &self.layout_retry {
            if retry.id != id {
                self.layout_retry = None;
            } else if Instant::now() >= retry.due
                && self.pending_layout.is_none()
                && self.layout_attempt.as_ref() == Some(&retry.signature)
            {
                // Project the same view again.
                self.layout_attempt = None;
                self.layout_input_rev = None;
            }
        }
        if self
            .pending_layout
            .as_ref()
            .is_some_and(|work| work.permit.as_ref().is_some_and(Permit::cancelled))
        {
            if let Some(submit) = self.pending_layout.take().and_then(|work| work.submit) {
                self.reject(&submit, "Layout cancelled".into(), false);
            }
            self.layout_attempt = None;
        }
        let available = self
            .layout_plugin(&id)
            .is_some_and(|(plugin, _)| plugin.status == spatial_api::PluginStatus::Running);
        if self
            .pending_layout
            .as_ref()
            .is_some_and(|work| work.id != id || !available)
        {
            if let Some(submit) = self.pending_layout.take().and_then(|work| work.submit) {
                self.reject(
                    &submit,
                    "Layout changed before the submission completed".into(),
                    false,
                );
            }
            self.layout_attempt = None;
        }
        let mut cancelled = Vec::new();
        self.submits.retain(|submit| {
            let keep = submit
                .layout
                .as_ref()
                .is_none_or(|layout| layout == &id && available);
            if !keep {
                cancelled.push(submit.clone());
            }
            keep
        });
        for submit in cancelled {
            self.reject(
                &submit,
                "Layout changed before the submission completed".into(),
                false,
            );
        }
        if self
            .failed_layout
            .as_ref()
            .is_some_and(|(failed_id, _)| failed_id != &id)
        {
            self.failed_layout = None;
            self.layout_attempt = None;
        }
        let Some((plugin, decl)) = self.layout_plugin(&id).filter(|_| available) else {
            return;
        };
        let bindings = self.bindings();
        let submit_index = self
            .submits
            .iter()
            .position(|submit| submit.layout.as_deref() == Some(id.as_str()));
        let in_flight_submit = self
            .pending_layout
            .as_ref()
            .and_then(|work| work.submit.as_ref());
        let queued_submit = submit_index.and_then(|index| self.submits.get(index));
        let submit = in_flight_submit.or(queued_submit);
        let superseded_by_submit = in_flight_submit.is_none() && queued_submit.is_some();
        let view_controls = self.current_plugin_controls(plugin, submit);
        let place_score_channel = bindings.axis_channel(decl.score_axis);
        let catalog_complete = !self.discovery_active() && self.fetches.is_empty();
        let cache_key = self.layout_cache_key(plugin, &id, submit, &bindings, decl.score_axis);
        let catalog_id = self.base_catalog_id();
        let request_key = signature(&(
            &catalog_id,
            &id,
            &view_controls,
            &place_score_channel,
            self.request.offset,
            self.page_limit(),
            plugin.worker_gen,
            plugin.config_rev,
            &bindings.filters,
        ));
        if !superseded_by_submit
            && self
                .pending_layout
                .as_ref()
                .is_some_and(|work| work.request_key == request_key)
        {
            self.complete_layout();
            if self.pending_layout.is_none() {
                // Check for newer layout inputs before the worker can report completion.
                self.poll_layout();
            }
            return;
        }
        let mut source_warnings = BTreeMap::new();
        for (key, (origin, _)) in &self.source_specs {
            let count = self.sources.get(key).map_or(0, |work| work.warnings.len());
            *source_warnings.entry(origin.plugin_id.clone()).or_default() += count;
        }
        let plugin_id = plugin.id.to_string();
        if self.scheduler.stopped(self.session, &task_id) && submit.is_none() {
            return;
        }
        // Projecting just the new save would dock every old item and
        // overwrite the last complete frame on disk.
        if submit.is_none()
            && !run_now
            && self.awaiting_layout_inputs(plugin, &id, &catalog_id, &cache_key)
        {
            return;
        }
        let now = Instant::now();
        let change_threshold = (self.catalog.len() / 20).max(256);
        let plugin_throttled = self
            .plugin_layout_changes
            .get(&plugin_id)
            .is_some_and(|changes| {
                !changes.ids.is_empty() && changes.ids.len() < change_threshold && changes.due > now
            });
        let plugin_changes_ready =
            self.plugin_layout_changes
                .get(&plugin_id)
                .is_some_and(|changes| {
                    !changes.ids.is_empty()
                        && (changes.ids.len() >= change_threshold || changes.due <= now)
                });
        let facet_throttled = self.facet_layout_changes.as_ref().is_some_and(|changes| {
            !changes.ids.is_empty() && changes.ids.len() < change_threshold && changes.due > now
        });
        if self.layouts.contains_key(&id)
            && submit.is_none()
            && !run_now
            && (plugin_throttled || (facet_throttled && !plugin_changes_ready))
            && self
                .last_layout_request
                .as_ref()
                .is_some_and(|(key, source_rev)| {
                    key == &request_key && *source_rev == self.catalog.source_revision
                })
            && catalog_complete
        {
            return;
        }
        let plugin_changes_pending = self
            .plugin_layout_changes
            .get(&plugin_id)
            .is_some_and(|changes| !changes.ids.is_empty());
        let plugin_enrichment_rev = self.plugin_layout_rev.get(&plugin_id).copied().unwrap_or(0)
            + u64::from(plugin_changes_pending);
        let request_inputs = (
            &request_key,
            &catalog_id,
            catalog_complete,
            &source_warnings,
            plugin_enrichment_rev,
        );
        let dirty_key = signature(&(
            self.catalog.output_revision,
            &request_inputs,
            &bindings.filters,
            &self.values,
            &self.schemas,
        ));
        if !superseded_by_submit
            && !run_now
            && self
                .layout_input_rev
                .as_ref()
                .is_some_and(|(observed, revision)| {
                    observed == &dirty_key && self.layout_attempt.as_ref() == Some(revision)
                })
        {
            if !facet_throttled {
                if let Some(changes) = &mut self.facet_layout_changes {
                    changes.ids.clear();
                }
            }
            self.complete_layout();
            return;
        }
        let items = self.catalog.ordered_ready_items();
        let filtered = bindings.filter(&items);
        let eligible: Vec<_> = items
            .into_iter()
            .filter(|item| !filtered.contains_key(&item.id))
            .collect();
        let item_ids: Vec<_> = eligible.iter().map(|item| item.id).collect();
        let enrichment_settled = self.enrichment_settled(plugin, &eligible, catalog_complete);
        let fixed = match &decl.facet_inputs {
            Some(LayoutFacetInputs::Fixed(keys)) => Some(keys.as_slice()),
            _ => None,
        };
        let dimensions =
            matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "dimensions");
        // Dimensions groups epoch timestamps into local days and needs the exact value.
        // Other layouts keep the numeric_f32 encoding for compatibility with existing workers.
        let (facet_columns, attachments) =
            layout_columns(&eligible, &self.schemas, fixed, dimensions);
        // Dimensions reports coordinate counts for every selectable facet.
        let facet_inputs = decl.facet_inputs.as_ref().filter(|_| !dimensions);
        let facets_revision = layout_facets_revision(
            &facet_columns,
            &attachments,
            facet_inputs,
            &view_controls,
            place_score_channel.as_deref(),
        );
        let signature = signature(&(
            &request_inputs,
            enrichment_settled,
            &bindings.filters,
            &item_ids,
            facets_revision,
        ));
        let layout_input_rev = Some((dirty_key, signature.clone()));
        if !superseded_by_submit && !run_now && self.layout_attempt.as_ref() == Some(&signature) {
            if !facet_throttled {
                if let Some(changes) = &mut self.facet_layout_changes {
                    changes.ids.clear();
                }
            }
            self.layout_input_rev = layout_input_rev;
            self.complete_layout();
            return;
        }
        let (_, activated) = strip_plugin_controls(
            &plugin.alias,
            &self.values,
            submit.map(|submit| submit.activated.as_str()),
        );
        let first_page = self.request.offset == 0;
        let limit = if first_page {
            self.layout_slice_limits
                .get(&id)
                .copied()
                .unwrap_or(LAYOUT_SLICE)
        } else {
            self.page_limit()
        };
        let projection_seq = self.projection_seq.saturating_add(1).max(1);
        let params = LayoutProjectParams {
            layout_id: decl.id.clone(),
            item_ids,
            catalog_id,
            session: self.session,
            projection_seq,
            catalog_complete,
            enrichment_settled,
            source_warnings,
            facet_columns,
            control_values: view_controls,
            activated,
            offset: self.request.offset,
            limit,
            place_score_channel,
        };
        let worker_gen = plugin.worker_gen;
        self.projection_seq = projection_seq;
        let slices = first_page.then(|| LayoutSlices {
            plugin_id: plugin_id.clone(),
            params: LayoutProjectParams {
                activated: None,
                ..params.clone()
            },
            attachments: attachments.clone(),
            merged: None,
            seen: BTreeSet::new(),
            decided: BTreeSet::new(),
            restarted: false,
            timeouts: 0,
        });
        let lane = if submit.is_some() {
            Lane::Interactive
        } else {
            Lane::Layout
        };
        // A submit bypasses foreground backpressure and can supersede its running layout.
        let permit_id = if lane == Lane::Interactive {
            "core:submit-layout"
        } else {
            &task_id
        };
        let old_submit = self.pending_layout.take().and_then(|work| work.submit);
        let Some(permit) =
            self.scheduler
                .try_permit(self.session, permit_id, "Updating layout", lane, 0)
        else {
            if let Some(submit) = old_submit {
                self.submits.push_front(submit);
            }
            return;
        };
        if let Some(changes) = self.plugin_layout_changes.get_mut(&plugin_id) {
            if !changes.ids.is_empty() {
                *self.plugin_layout_rev.entry(plugin_id.clone()).or_default() += 1;
                changes.ids.clear();
                changes.delay = (changes.delay * 2).min(Duration::from_secs(10));
            }
        }
        // A cancelled projection may already have drained its change list.
        let projected_saves = self
            .discovery_saves
            .iter()
            .filter_map(|(&id, save)| {
                let item = self.catalog.item(id)?;
                let ready: Vec<_> = save
                    .pending
                    .keys()
                    .filter(|target| {
                        matches!(
                            item.worker_state(target, worker_gen),
                            Some(EnricherItemState::Done)
                        )
                    })
                    .cloned()
                    .collect();
                (!ready.is_empty()).then_some((id, ready))
            })
            .collect();
        if let Some(changes) = &mut self.facet_layout_changes {
            if !changes.ids.is_empty() {
                changes.ids.clear();
                changes.delay = (changes.delay * 2).min(Duration::from_secs(10));
            }
        }
        let submit =
            old_submit.or_else(|| submit_index.and_then(|index| self.submits.remove(index)));
        let call = self.supervisor.call_with_wake(
            &plugin_id,
            LAYOUT_PROJECT,
            &params,
            CallOptions {
                timeout: JOB_TIMEOUT,
                attachments,
                grants: Vec::new(),
            },
            Some(self.wake.clone()),
        );
        self.layout_input_rev = layout_input_rev;
        self.last_layout_request = Some((request_key.clone(), self.catalog.source_revision));
        self.layout_attempt = Some(signature.clone());
        self.failed_layout = None;
        match call {
            Ok(call) => {
                self.pending_layout = Some(LayoutWork {
                    id,
                    catalog_id: params.catalog_id,
                    projection_seq,
                    projected_saves,
                    signature,
                    request_key,
                    call,
                    submit,
                    permit: Some(permit),
                    cache_key,
                    slices,
                })
            }
            Err(error) => self.fail_layout(id, signature, submit, error.to_string(), false),
        }
    }

    fn complete_layout(&mut self) {
        let Some(mut pending) = self.pending_layout.take() else {
            return;
        };
        match pending.call.try_result::<LayoutProjectResult>() {
            Some(reply) => self.apply_layout_reply(pending, reply),
            None => self.pending_layout = Some(pending),
        }
    }

    fn apply_layout_reply(
        &mut self,
        mut pending: LayoutWork,
        reply: std::result::Result<LayoutProjectResult, Failure>,
    ) {
        let succeeded = matches!(&reply, Ok(result) if result.error.is_none());
        match self.next_layout_slice(&mut pending, reply) {
            Ok(next) => {
                if succeeded {
                    if let Some(slices) = &pending.slices {
                        self.layout_slice_limits
                            .insert(pending.id.clone(), slices.params.limit);
                    }
                }
                match next {
                    Some(result) => self.handle_layout_result(pending, result),
                    None => self.pending_layout = Some(pending),
                }
            }
            Err(error) => self.fail_layout(
                pending.id,
                pending.signature,
                pending.submit,
                error.to_string(),
                false,
            ),
        }
    }

    /// Merges a first-page slice and requests the next one, returning the
    /// whole layout once the slices end.
    fn next_layout_slice(
        &self,
        pending: &mut LayoutWork,
        reply: std::result::Result<LayoutProjectResult, Failure>,
    ) -> Result<Option<LayoutProjectResult>> {
        let Some(slices) = pending.slices.as_mut() else {
            return Ok(Some(reply?));
        };
        if let Some(result) = slices.reply(reply)? {
            return Ok(Some(result));
        }
        pending.call = self.supervisor.call_with_wake(
            &slices.plugin_id,
            LAYOUT_PROJECT,
            &slices.params,
            CallOptions {
                timeout: JOB_TIMEOUT,
                attachments: slices.attachments.clone(),
                grants: Vec::new(),
            },
            Some(self.wake.clone()),
        )?;
        Ok(None)
    }

    /// When to project `pending`'s view again, if its plugin asked to and has
    /// not asked too often for these inputs.
    fn next_layout_retry(
        &self,
        pending: &LayoutWork,
        retry_after_ms: Option<u64>,
    ) -> Option<LayoutRetry> {
        let (shortest, longest) = LAYOUT_RETRY_DELAYS;
        let delay = Duration::from_millis(retry_after_ms?).clamp(shortest, longest);
        let attempts = match &self.layout_retry {
            Some(retry) if retry.id == pending.id && retry.signature == pending.signature => {
                retry.attempts + 1
            }
            _ => 1,
        };
        (attempts <= LAYOUT_RETRIES).then(|| LayoutRetry {
            id: pending.id.clone(),
            signature: pending.signature.clone(),
            due: Instant::now() + delay,
            attempts,
        })
    }

    fn fail_layout(
        &mut self,
        id: String,
        signature: String,
        submit: Option<Submit>,
        reason: String,
        clear_drafts: bool,
    ) {
        self.layouts_rev += 1;
        self.layout_retry = None;
        self.scheduler
            .failed(self.session, &layout_task(&id), reason.clone());
        self.failed_layout = Some((id, signature));
        if let Some(submit) = submit {
            self.reject(&submit, reason, clear_drafts);
        }
    }

    fn record_layout_diagnostics(
        &mut self,
        id: &str,
        catalog_id: &str,
        result: &mut LayoutProjectResult,
    ) {
        if let Some(previous) = self
            .layouts
            .get_mut(id)
            .filter(|cached| cached.catalog_id == catalog_id)
            .map(|cached| &mut cached.result)
        {
            previous
                .stats
                .retain(|stat| !result.stats.iter().any(|new| new.label == stat.label));
            previous.stats.append(&mut result.stats);
            return;
        }
        let sections = std::mem::take(&mut result.sections);
        if !sections.is_empty() {
            if let Some((plugin, _)) = self.layout_plugin(id) {
                self.sections
                    .insert((plugin.id.to_string(), id.to_owned()), sections.clone());
            }
        }
        if result.stats.is_empty() && sections.is_empty() {
            self.layouts.remove(id);
            return;
        }
        self.layouts.insert(
            id.into(),
            CachedLayout {
                catalog_id: catalog_id.into(),
                cache_key: String::new(),
                projection_seq: 0,
                result: LayoutProjectResult {
                    stats: std::mem::take(&mut result.stats),
                    sections,
                    layout_hint: result.layout_hint,
                    score_axis: result.score_axis,
                    ..Default::default()
                },
            },
        );
    }

    fn handle_layout_result(&mut self, pending: LayoutWork, mut result: LayoutProjectResult) {
        self.layouts_rev += 1;
        let task_id = layout_task(&pending.id);
        let retry = self.next_layout_retry(&pending, result.retry_after_ms.take());
        if let Some(reason) = result.error.take() {
            self.record_layout_diagnostics(&pending.id, &pending.catalog_id, &mut result);
            if retry.is_some() {
                // The plugin is still working on it: the scene keeps its
                // layout, and the controls stand.
                self.scheduler.waiting(
                    self.session,
                    &task_id,
                    "Updating layout",
                    Lane::Layout,
                    &reason,
                );
                if let Some(submit) = &pending.submit {
                    self.accept(submit);
                }
                self.layout_retry = retry;
                return;
            }
            self.fail_layout(
                pending.id,
                pending.signature,
                pending.submit,
                reason,
                result.clear_drafts,
            );
            return;
        }
        self.layout_retry = retry;
        self.scheduler.finished(self.session, &task_id);
        for (id, targets) in pending.projected_saves {
            if let Some(save) = self.discovery_saves.get_mut(&id) {
                for target in targets {
                    save.pending.remove(&target);
                }
            }
        }
        for point in &result.points {
            self.catalog.clear_provisional_after_layout(point.item_id);
            self.discovery_saves.remove(&point.item_id);
        }
        if let Some(submit) = &pending.submit {
            self.accept(submit);
        }
        let id = self
            .layout_plugin(&pending.id)
            .map(|(plugin, _)| plugin.id.to_string());
        if let Some(plugin_id) = id {
            self.sections
                .insert((plugin_id, pending.id.clone()), result.sections.clone());
            if let Some((plugin, _)) = self.layout_plugin(&pending.id) {
                let prefix = format!("{}::", plugin.alias);
                self.unlisted_submitted_keys
                    .retain(|key| !key.starts_with(&prefix));
                let view = self
                    .panel(&pending.id, &result, result.score_axis)
                    .ok()
                    .map(|panel| {
                        panel
                            .typed
                            .walk()
                            .into_iter()
                            .filter_map(|(widget, _)| {
                                let id = widget.id();
                                (id.starts_with(&prefix)
                                    && widget.value().is_some()
                                    && matches!(
                                        widget.own_persist(),
                                        ControlPersist::View | ControlPersist::Auto
                                    ))
                                .then_some(id.to_owned())
                            })
                            .collect()
                    });
                if let Some(view) = view {
                    self.supervisor.view_controls(&pending.id, view);
                }
            }
        }
        self.layout_attempt = Some(pending.signature);
        self.failed_layout = None;
        if result.points.len() <= MAX_ITEMS
            && result.unmapped_reasons.len() <= MAX_ITEMS
            && result.excluded_ids.len() <= MAX_ITEMS
            && result
                .scores
                .as_ref()
                .is_none_or(|scores| scores.values.len() <= MAX_ITEMS)
        {
            self.persisted_layouts
                .retain(|entry| entry.id != pending.id || entry.request_key != pending.cache_key);
            self.persisted_layouts.push_front(CachedProjection {
                id: pending.id.clone(),
                request_key: pending.cache_key.clone(),
                result: result.clone(),
            });
            self.persisted_layouts.truncate(MAX_LAYOUTS);
            self.cache_rev += 1;
        }
        self.layouts.insert(
            pending.id,
            CachedLayout {
                catalog_id: pending.catalog_id,
                cache_key: pending.cache_key,
                projection_seq: pending.projection_seq,
                result,
            },
        );
    }

    /// Queues a submit for its plugin. With `replaces_queued`, it takes the
    /// place of the newest queued submit if that has the same target. A
    /// dispatched submit is never replaced: dispatching moves it out of
    /// `self.submits` into the work that carries it.
    fn queue_submit(&mut self, mut submit: Submit, replaces_queued: bool) {
        match self.submits.back_mut() {
            Some(queued) if replaces_queued && queued.same_target(&submit) => {
                submit.superseded = queued.seq;
                let mut changes = std::mem::take(&mut queued.changes);
                changes.append(&mut submit.changes);
                submit.changes = changes;
                *queued = submit;
            }
            _ => self.submits.push_back(submit),
        }
    }

    fn accept(&mut self, submit: &Submit) {
        self.values.extend(submit.changes.clone());
        if let Some((alias, local)) = submit.activated.split_once("::") {
            if local == "even_grid"
                && self
                    .plugins
                    .values()
                    .any(|plugin| plugin.alias.as_str() == alias && matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "embeddings"))
            {
                self.values.remove(&format!("{alias}::scale"));
            }
        }
        self.applied_submit = self.applied_submit.max(submit.seq);
    }

    fn reject(&mut self, submit: &Submit, reason: String, clear_drafts: bool) {
        let rejection = Rejection {
            submit_seq: submit.seq,
            section: submit.section.clone(),
            message: reason,
            clear_drafts,
        };
        if submit.seq != 0 {
            self.deferred_rejections.push_back(rejection.clone());
        }
        // Nothing else will ever report the submits this one replaced.
        self.applied_submit = self.applied_submit.max(submit.superseded);
        self.rejection = Some(rejection);
    }

    fn poll_fetches(&mut self) {
        let completed: Vec<_> = self
            .fetches
            .iter_mut()
            .filter_map(|(id, fetch)| {
                fetch
                    .call
                    .try_result::<MediaFetchResult>()
                    .map(|result| (*id, result))
            })
            .collect();
        for (id, result) in completed {
            let fetch = self.fetches.remove(&id).expect("completed fetch");
            let Ok(output) = result else { continue };
            if self
                .plugins
                .get(&fetch.origin.plugin_id)
                .is_none_or(|plugin| plugin.worker_gen != fetch.generation)
                || self
                    .catalog
                    .item(id.0)
                    .is_none_or(|item| item.item_rev != fetch.item_rev)
            {
                continue;
            }
            let path = Path::new(&output.path);
            if !self.approved_representation(path, Some(&fetch.origin)) {
                continue;
            }
            let Ok(stamp) = core_builtin::file_stamp(path) else {
                continue;
            };
            let repr = Representation {
                access: RepresentationAccess::FilePath { path: output.path },
                mime: output.mime,
                stamp: Some(stamp),
                ..fetch.repr
            };
            self.catalog.add_fetched(&fetch.origin, &fetch.key, repr);
        }
    }

    fn fetch(&mut self, id: u64, index: usize) {
        let Some(item) = self.catalog.item(id) else {
            return;
        };
        let representations = item.representations();
        let Some((Some(origin), Some(local_key), repr)) = representations.get(index).copied()
        else {
            return;
        };
        let RepresentationAccess::PluginStream { handle } = &repr.access else {
            return;
        };
        let Some(plugin) = self.plugins.get(&origin.plugin_id) else {
            return;
        };
        let generation = plugin.worker_gen;
        let key = (id, index);
        let digest = signature(&(id, item.item_rev, generation, index));
        if self.fetches.contains_key(&key) || self.fetch_attempted.get(&key) == Some(&digest) {
            return;
        }
        let params = MediaFetchParams {
            item_key: local_key.clone(),
            handle: handle.clone(),
            role: repr.role,
            mime: repr.mime.clone(),
        };
        if let Ok(call) = self.supervisor.call_with_wake(
            &origin.plugin_id,
            MEDIA_FETCH,
            &params,
            CallOptions {
                timeout: ENRICH_TIMEOUT,
                ..Default::default()
            },
            Some(self.wake.clone()),
        ) {
            self.fetch_attempted.insert(key, digest);
            self.fetches.insert(
                key,
                Fetch {
                    call,
                    origin: origin.clone(),
                    key: local_key.clone(),
                    repr: repr.clone(),
                    generation,
                    item_rev: item.item_rev,
                },
            );
        }
    }

    fn poll_enrichers(&mut self) {
        let complete: Vec<_> = self
            .enrichment
            .iter_mut()
            .filter_map(|(key, work)| {
                if work.permit.cancelled() {
                    return None;
                }
                work.call
                    .try_result::<EnrichBatchResult>()
                    .map(|result| (key.clone(), result))
            })
            .collect();
        for (key, result) in complete {
            let work = self.enrichment.remove(&key).expect("completed batch");
            self.finish_enrichment(&key, work, result);
        }
        let plugins: Vec<_> = self
            .plugins
            .values()
            .filter(|plugin| plugin.enabled && plugin.status == spatial_api::PluginStatus::Running)
            .cloned()
            .collect();
        for plugin in &plugins {
            for decl in &plugin.manifest.enrichers {
                self.start_enrichment(plugin, decl);
            }
        }
    }

    fn discovery_batch(
        &self,
        target: &Enricher,
        splits: Option<&VecDeque<Vec<u64>>>,
        ready: impl Fn(&u64) -> bool,
    ) -> Option<BatchSource> {
        let pending = |id: &u64| {
            self.discovery_saves
                .get(id)
                .is_some_and(|save| save.pending.contains_key(target))
        };
        // Preserve crash isolation. Only a split made entirely of saves may
        // bypass idle, and a fresh batch must never draw from a split.
        let mut retry_ids = BTreeSet::new();
        for (index, batch) in splits.into_iter().flatten().enumerate() {
            if batch.iter().all(pending) && batch.iter().any(&ready) {
                return Some(BatchSource::Split(index, batch.clone()));
            }
            retry_ids.extend(batch.iter().copied());
        }
        let ids: Vec<_> = self
            .discovery_saves
            .keys()
            .copied()
            .filter(|id| pending(id) && !retry_ids.contains(id) && ready(id))
            .take(GPU_ENRICH_BATCH_SIZE)
            .collect();
        (!ids.is_empty()).then_some(BatchSource::FilteredFresh(ids))
    }

    fn start_enrichment(&mut self, plugin: &Plugin, decl: &EnricherDecl) {
        let enricher = enricher(plugin, decl);
        let key = (plugin.id.to_string(), enricher.clone());
        let task_id = enrich_task(plugin, decl);
        if let Some(work) = self.enrichment.get(&key) {
            if work.permit.cancelled() {
                let work = self.enrichment.remove(&key).expect("cancelled work");
                self.enrich_columns.remove(&key);
                for (id, (fence, _)) in &work.fences {
                    self.catalog.requeue(*id, &enricher, fence);
                }
                if let Some(submit) = work.submit {
                    self.reject(&submit, "Enrichment cancelled".into(), false);
                }
            }
            return;
        }
        let request_id = self.supervisor.id();
        let accepts_submit = !self
            .enrichment
            .iter()
            .any(|((owner, _), work)| owner == &key.0 && work.submit.is_some());
        let submit_index = accepts_submit
            .then(|| {
                self.submits.iter().position(|submit| {
                    submit.layout.is_none()
                        && submit.alias == plugin.alias.as_str()
                        && (self
                            .sections
                            .get(&(key.0.clone(), format!("enrich:{}", decl.id)))
                            .is_some_and(|sections| {
                                sections.iter().any(|section| {
                                    section["id"].as_str().is_some_and(|local| {
                                        submit.section == format!("{}::{local}", plugin.alias)
                                    })
                                })
                            }))
                })
            })
            .flatten();
        let has_submit = submit_index.is_some();
        let controls = self.enrich_controls(
            plugin,
            submit_index.and_then(|index| self.submits.get(index)),
        );
        let now = Instant::now();
        let lane = if decl.resources == EnricherResource::Gpu {
            Lane::Gpu
        } else {
            Lane::Cpu
        };
        let batch_size = enrich_batch_size(lane);
        let label = if key.0 == "builtin:embeddings" {
            "Embedding media"
        } else {
            plugin.alias.as_str()
        };
        let run_now = self.scheduler.run_requested(self.session, &task_id);
        if self.scheduler.stopped(self.session, &task_id) {
            return;
        }
        let always_gpu = lane == Lane::Gpu
            && matches!(
                plugin.settings.get("auto_index"),
                Some(ControlValue::Text(mode)) if mode == "always"
            );
        let probing = !self.scheduler.stopped(self.session, "core:probe");
        let plan = EnrichPlan {
            plugin,
            decl,
            enricher: &enricher,
            controls: &controls,
            request_id,
            probing,
        };
        let dispatchable = |this: &Self, id: &u64| {
            let retry = this
                .pending_retry
                .get(&(key.0.clone(), enricher.clone(), *id));
            if retry.is_some_and(|retry| now < retry.due && !has_submit && !run_now) {
                return false;
            }
            matches!(
                this.enrich_step(&plan, *id, retry.is_some()),
                EnrichStep::Dispatch(..)
            )
        };
        let splits = self
            .retry_batches
            .get(&key)
            .filter(|splits| !splits.is_empty());
        let owns_layout = lane == Lane::Gpu
            && self
                .layout_plugin(&self.active_layout())
                .is_some_and(|(owner, _)| owner.id == plugin.id);
        let automatic = owns_layout && !has_submit && !run_now;
        let save_batch = if automatic && !self.discovery_saves.is_empty() {
            self.discovery_batch(&enricher, splits, |id| dispatchable(self, id))
        } else {
            None
        };
        let restore_batch =
            if automatic && decl.supports_cache_only && save_batch.is_none() && splits.is_none() {
                self.layouts
                    .get(&self.active_layout())
                    .filter(|cached| cached.projection_seq == 0)
                    .and_then(|cached| {
                        // A different root can finish indexing while this save
                        // waits. Let ordinary work take over as soon as the
                        // viewer permits background indexing.
                        let retry_misses = !self.discovery_saves.is_empty()
                            && !always_gpu
                            && self.scheduler.viewers_block_background_gpu(now);
                        let ids: Vec<_> = self
                            .restored_items(cached)
                            .filter(
                                |item| match item.worker_state(&enricher, plugin.worker_gen) {
                                    None => true,
                                    Some(EnricherItemState::Pending) if retry_misses => self
                                        .pending_retry
                                        .get(&(key.0.clone(), enricher.clone(), item.id))
                                        .is_some_and(|retry| retry.cache_miss && now >= retry.due),
                                    Some(_) => false,
                                },
                            )
                            .map(|item| item.id)
                            .filter(|id| dispatchable(self, id))
                            .take(batch_size)
                            .collect();
                        (!ids.is_empty()).then_some(BatchSource::FilteredFresh(ids))
                    })
            } else {
                None
            };
        let cache_only = restore_batch.is_some();
        let priority_batch = save_batch.or(restore_batch);
        let priority = priority_batch.is_some();
        if lane == Lane::Gpu {
            self.scheduler.set_bypass_idle(
                self.session,
                &task_id,
                label,
                lane,
                always_gpu || priority,
            );
        }
        let mut resolved_profile = plugin
            .manifest
            .resources
            .merge(
                decl.resource_profile
                    .as_ref()
                    .unwrap_or(&ResourceProfile::default()),
            )
            .resolve(lane == Lane::Gpu);
        if !plugin.manifest.permissions.gpu {
            resolved_profile.vram_mib = 0;
            resolved_profile.gpu_exclusive = false;
        }
        self.scheduler.set_task_resource_profile(
            self.session,
            &task_id,
            Some(plugin.id.to_string()),
            resolved_profile,
        );
        let catalog_rev = self.enricher_column_catalog_rev(decl);
        let probe_rev = self.enrich_probe_rev(&key, decl);
        let planning_rev = (catalog_rev, probe_rev);
        let controls_sig = signature(&controls);
        let announcement = (
            key.0.clone(),
            decl.id.clone(),
            plugin.worker_gen,
            plugin.config_rev,
        );
        // An around-camera request this enricher has not served yet.
        let camera_request = self
            .current_camera()
            .and_then(|camera| camera.request)
            .filter(|request| self.camera_planned.get(&key) != Some(request));
        let around_camera = camera_request.is_some();
        let has_splits = splits.is_some();
        let has_any_retry = self
            .pending_retry
            .keys()
            .any(|(owner, target, _)| owner == &key.0 && target == &enricher);
        let column_all_settled = self.enrich_columns.get(&key).is_some_and(|column| {
            column.settled == column.total
                && column.total == self.catalog.ready_count() as u64
                && column.cursor >= column.ids.len()
                && !column.waited_for_probe
                && column.key.catalog_rev == catalog_rev
                && column.key.probe_done == probe_rev
                && column.key.worker_gen == plugin.worker_gen
                && column.key.config_rev == plugin.config_rev
                && column.key.controls_sig == controls_sig
                && column.key.probing == probing
        });
        if !has_submit
            && !run_now
            && !has_splits
            && !has_any_retry
            && column_all_settled
            && self.announced.contains(&announcement)
        {
            if let Some(request) = camera_request {
                self.camera_planned.insert(key.clone(), request);
            }
            self.scheduler.finished(self.session, &task_id);
            return;
        }
        if !has_submit && !run_now && lane == Lane::Gpu {
            let auto_index = plugin.settings.get("auto_index");
            let background = always_gpu
                || matches!(auto_index, Some(ControlValue::Text(mode)) if mode == "idle")
                || (key.0 == "builtin:embeddings" && auto_index.is_none());
            let prefix = format!("score:{}:", plugin.alias);
            let consumed = owns_layout || self.bindings().uses_prefix(&prefix);
            if !(background || consumed) {
                self.scheduler
                    .waiting(self.session, &task_id, label, lane, "Idle");
                return;
            }
        }
        if !has_submit
            && !run_now
            && !around_camera
            && !priority
            && !has_splits
            && self.enrich_idle.get(&key).is_some_and(|(rev, due)| {
                now < *due && (*rev == planning_rev || self.retry_delay.contains_key(&key))
            })
        {
            return;
        }
        self.enrich_idle.remove(&key);
        if !self
            .scheduler
            .may_prepare(self.session, &task_id, label, lane)
        {
            return;
        }
        let col_key = EnrichColumnKey {
            catalog_rev,
            probe_done: probe_rev,
            worker_gen: plugin.worker_gen,
            config_rev: plugin.config_rev,
            controls_sig,
            positions_rev: self.positions_rev.get(),
            camera_pos: self.current_camera().map(|camera| camera.position),
            camera_request,
            probing,
        };
        let has_due_retry = self
            .pending_retry
            .iter()
            .any(|((owner, target, _), retry)| {
                owner == &key.0
                    && target == &enricher
                    && (has_submit || run_now || now >= retry.due)
            });
        let need_rebuild = match self.enrich_columns.get(&key) {
            None => true,
            Some(column) => {
                column.key != col_key || (column.cursor >= column.ids.len() && has_due_retry)
            }
        };
        if need_rebuild {
            let mut ids = Vec::new();
            let mut settled = 0u64;
            let mut total = 0u64;
            for item in self.catalog.ready_items() {
                total += 1;
                let (gen, _) = input_gens(plugin, decl, &enricher, item, &controls);
                if item.has_generation(&enricher, &gen)
                    && !matches!(
                        item.output_state(&enricher),
                        Some(EnricherItemState::Pending)
                    )
                {
                    settled += 1;
                } else {
                    ids.push(item.id);
                }
            }
            if self.current_camera().is_some() {
                ids.sort_by_cached_key(|id| self.distance_to_view(*id));
            }
            self.enrich_columns.insert(
                key.clone(),
                EnrichColumn {
                    key: col_key,
                    ids,
                    cursor: 0,
                    settled,
                    total,
                    waited_for_probe: false,
                },
            );
        }

        let ranked = |mut ids: Vec<u64>| {
            if self.current_camera().is_some() {
                ids.sort_by_cached_key(|id| self.distance_to_view(*id));
            }
            ids
        };
        // Split retry batches keep their boundaries so a crashing item is
        // still isolated. A camera request ranks each intact split batch by
        // its nearest item against the nearest fresh item that needs work.
        let source = match (priority_batch, splits) {
            (Some(batch), _) => batch,
            (None, Some(splits)) if around_camera => {
                let split: BTreeSet<_> = splits.iter().flatten().copied().collect();
                let fresh: Vec<u64> = self.enrich_columns[&key]
                    .ids
                    .iter()
                    .copied()
                    .filter(|id| !split.contains(id))
                    .collect();
                // Rank by exactly what the batch below would send.
                let nearest_fresh = fresh
                    .iter()
                    .find(|id| dispatchable(self, id))
                    .map(|id| self.distance_to_view(*id));
                let nearest_split = splits
                    .iter()
                    .enumerate()
                    .filter_map(|(index, batch)| {
                        let nearest = batch
                            .iter()
                            .filter(|id| dispatchable(self, id))
                            .map(|id| self.distance_to_view(*id))
                            .min()?;
                        Some((nearest, index))
                    })
                    .min()
                    .filter(|(nearest, _)| nearest_fresh.is_none_or(|fresh| *nearest <= fresh));
                match nearest_split {
                    Some((_, index)) => BatchSource::Split(index, ranked(splits[index].clone())),
                    None => BatchSource::FilteredFresh(fresh),
                }
            }
            (None, Some(splits)) => BatchSource::Split(0, ranked(splits[0].clone())),
            (None, None) => BatchSource::Column,
        };
        let mut grants = Vec::new();
        let mut fences = BTreeMap::new();
        let mut batch = Vec::new();
        let mut fetches = Vec::new();
        let mut unavailable = Vec::new();
        let mut retry_due = None;
        let mut skipped_for_probe = false;
        let mut roots_cache: BTreeMap<Option<usize>, Arc<Vec<PathBuf>>> = BTreeMap::new();
        let mut next_cursor = None;

        let mut process_id = |this: &mut Self, id: u64| -> bool {
            let retry_key = (key.0.clone(), enricher.clone(), id);
            if let Some(retry) = this.pending_retry.get(&retry_key) {
                if now < retry.due && !has_submit && !run_now {
                    retry_due =
                        Some(retry_due.map_or(retry.due, |due: Instant| due.min(retry.due)));
                    return false;
                }
                this.pending_retry.remove(&retry_key);
                this.catalog.clear_pending(id, &enricher);
            }
            let (fence, poison_gen) = match this.enrich_step(&plan, id, false) {
                EnrichStep::Skip => {
                    if probing
                        && this.catalog.item(id).is_some_and(|item| {
                            item.primary_file().is_some()
                                && this.probed.get(&id) != Some(&item.primary_rev)
                        })
                    {
                        skipped_for_probe = true;
                    }
                    return false;
                }
                EnrichStep::Settle(fence, state) => {
                    unavailable.push((id, fence, state));
                    return false;
                }
                EnrichStep::Fetch(index, fence) => {
                    fetches.push((id, index));
                    unavailable.push((id, fence, EnricherItemState::Pending));
                    return false;
                }
                EnrichStep::Dispatch(fence, poison_gen) => (fence, poison_gen),
            };
            let item = this.catalog.item(id).expect("dispatchable item");
            let (owner, _, repr) = item.representations()[fence.repr_index];
            let input = item
                .enrich_input(&fence, &enricher)
                .expect("dispatchable input");
            if let RepresentationAccess::FilePath { path } = &repr.access {
                let owner_key = owner.map(|origin| origin.order);
                let roots = roots_cache
                    .entry(owner_key)
                    .or_insert_with(|| {
                        let mut roots = this.representation_roots(owner);
                        if owner.is_none() {
                            roots.push(plugin.data_dir.clone());
                        }
                        Arc::new(roots)
                    })
                    .clone();
                // The wire item contains exactly one selected representation.
                grants.push(ReadGrant {
                    item_id: id,
                    repr_index: 0,
                    path: PathBuf::from(path),
                    mime: input.repr.mime.clone(),
                    stamp: fence.stamp.clone(),
                    roots,
                    source_roots: owner
                        .map(|origin| (this.source_read_roots.clone(), origin.plugin_id.clone())),
                });
            }
            fences.insert(id, (fence, poison_gen));
            batch.push(input);
            batch.len() >= batch_size
        };

        let retry_index = match source {
            BatchSource::Column => {
                let start = self.enrich_columns[&key].cursor;
                let len = self.enrich_columns[&key].ids.len();
                let mut idx = start;
                while idx < len {
                    let id = self.enrich_columns[&key].ids[idx];
                    idx += 1;
                    if process_id(self, id) {
                        break;
                    }
                }
                next_cursor = Some(idx);
                None
            }
            BatchSource::Split(index, ids) => {
                for id in ids {
                    if process_id(self, id) {
                        break;
                    }
                }
                Some(index)
            }
            BatchSource::FilteredFresh(ids) => {
                for id in ids {
                    if process_id(self, id) {
                        break;
                    }
                }
                None
            }
        };

        if skipped_for_probe {
            if let Some(column) = self.enrich_columns.get_mut(&key) {
                column.waited_for_probe = true;
            }
        }
        for (id, index) in fetches {
            self.fetch(id, index);
        }
        let mut settled_now = 0u64;
        for (id, fence, state) in unavailable {
            if self.catalog.begin(id, &enricher, fence.clone())
                && state != EnricherItemState::Pending
                && self
                    .catalog
                    .settle(&enricher, failure_output(id, &fence, state))
            {
                settled_now += 1;
            }
        }
        if settled_now > 0 {
            if let Some(column) = self.enrich_columns.get_mut(&key) {
                column.settled = column.settled.saturating_add(settled_now).min(column.total);
            }
        }
        let defer_announce =
            skipped_for_probe || (self.catalog.ready_count() == 0 && self.discovery_active());
        if batch.is_empty()
            && submit_index.is_none()
            && !run_now
            && (self.announced.contains(&announcement) || defer_announce)
        {
            if let Some(cursor) = next_cursor {
                if let Some(column) = self.enrich_columns.get_mut(&key) {
                    column.cursor = cursor;
                }
            }
            if let Some(index) = retry_index {
                self.retry_batches
                    .get_mut(&key)
                    .and_then(|splits| splits.remove(index));
                return;
            }
            // Nothing near the camera, or anywhere else, needs this enricher.
            if let Some(request) = camera_request {
                self.camera_planned.insert(key.clone(), request);
            }
            // Also consider pending retries skipped in earlier batches of this sweep.
            if retry_due.is_none() {
                retry_due = self
                    .pending_retry
                    .iter()
                    .filter(|((owner, target, _), _)| owner == &key.0 && target == &enricher)
                    .map(|(_, retry)| retry.due)
                    .min();
            }
            if let Some(due) = retry_due {
                if due <= now {
                    // Ready retry items exist; rebuild on the next turn without idling.
                    self.enrich_columns.remove(&key);
                    self.wake.wake();
                    return;
                }
            }
            let updated_probe_rev = self.enrich_probe_rev(&key, decl);
            if !(self.catalog.ready_count() == 0 && self.discovery_active()) {
                self.enrich_idle.insert(
                    key,
                    (
                        (self.enricher_column_catalog_rev(decl), updated_probe_rev),
                        retry_due.unwrap_or(now + LOCAL_RESCAN),
                    ),
                );
            }
            if retry_due.is_none() && !skipped_for_probe {
                self.scheduler.finished(self.session, &task_id);
            }
            return;
        }
        let distance = batch
            .first()
            .map_or(0, |item| self.distance_to_view(item.item_id));
        let Some(permit) = self
            .scheduler
            .try_permit(self.session, &task_id, label, lane, distance)
        else {
            return;
        };
        if let Some(cursor) = next_cursor {
            if let Some(column) = self.enrich_columns.get_mut(&key) {
                column.cursor = cursor;
            }
        }
        if let Some(index) = retry_index {
            self.retry_batches
                .get_mut(&key)
                .and_then(|splits| splits.remove(index));
        }
        let (settled, total) = self
            .enrich_columns
            .get(&key)
            .map_or((0, self.catalog.ready_count() as u64), |col| {
                (col.settled, col.total)
            });
        self.scheduler
            .progress(self.session, &task_id, settled, total);
        for (id, (fence, _)) in &fences {
            self.catalog.begin(*id, &enricher, fence.clone());
        }
        let (lend_gpu, lend_gpu_epoch) = if lane == Lane::Gpu {
            self.scheduler.gpu_lending()
        } else {
            (false, 0)
        };
        let params = EnrichBatchParams {
            enricher_id: decl.id.clone(),
            request_id,
            session: self.session,
            items: batch,
            control_values: controls,
            cache_only,
            lend_gpu,
            lend_gpu_epoch,
        };
        match self.supervisor.call_with_wake(
            &key.0,
            ENRICH_BATCH,
            &params,
            CallOptions {
                timeout: ENRICH_TIMEOUT,
                grants,
                attachments: Vec::new(),
            },
            Some(self.wake.clone()),
        ) {
            Ok(call) => {
                self.announced.insert(announcement);
                if let Some(request) = camera_request.filter(|_| !priority) {
                    self.camera_planned.insert(key.clone(), request);
                }
                let submit = submit_index.and_then(|index| self.submits.remove(index));
                self.enrichment.insert(
                    key,
                    EnrichWork {
                        permit,
                        cache_only,
                        call,
                        fences,
                        generation: plugin.worker_gen,
                        submit,
                        lend_gpu_epoch,
                    },
                );
            }
            Err(error) => {
                self.enrich_columns.remove(&key);
                for (id, (fence, _)) in fences {
                    self.catalog.settle(
                        &enricher,
                        failure_output(
                            id,
                            &fence,
                            EnricherItemState::Failed {
                                reason: error.to_string(),
                            },
                        ),
                    );
                }
            }
        }
    }

    fn enricher_column_catalog_rev(&self, decl: &EnricherDecl) -> u64 {
        if decl.requires_facets.is_empty() {
            self.catalog.lookup_revision
        } else {
            self.catalog.output_revision
        }
    }

    /// Keeps `probe_done` pinned while a column sweep is in progress so newly
    /// probed media files do not reset `cursor` back to 0 mid-pass. Once the
    /// sweep completes, returns `self.probe_done` when facets or waited items
    /// depend on probe completion.
    fn enrich_probe_rev(&self, key: &(String, Enricher), decl: &EnricherDecl) -> u64 {
        match self.enrich_columns.get(key) {
            Some(column) if column.cursor < column.ids.len() => column.key.probe_done,
            Some(column) if !decl.requires_facets.is_empty() || column.waited_for_probe => {
                self.probe_done
            }
            None if !decl.requires_facets.is_empty() => self.probe_done,
            _ => 0,
        }
    }

    fn enrich_controls(&self, plugin: &Plugin, submit: Option<&Submit>) -> ControlValues {
        let mut controls = self.current_plugin_controls(plugin, submit);
        if !self.catalog.roots.is_empty() && !controls.contains_key("roots") {
            let roots = self
                .catalog
                .roots
                .iter()
                .map(|root| root.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("\n");
            controls.insert("roots".into(), ControlValue::Text(roots));
        }
        controls
    }

    /// Classifies one item for an enricher's next batch, without side
    /// effects, so planning ranks work by exactly what it would send.
    /// `retry_due` treats a due soft retry as cleared, as planning clears it
    /// before classifying.
    fn enrich_step(&self, plan: &EnrichPlan, id: u64, retry_due: bool) -> EnrichStep {
        let EnrichPlan {
            plugin,
            decl,
            enricher,
            controls,
            request_id,
            probing,
        } = *plan;
        let Some(item) = self.catalog.item(id) else {
            return EnrichStep::Skip;
        };
        if !item.is_ready() {
            return EnrichStep::Skip;
        }
        if probing
            && item.primary_file().is_some()
            && self.probed.get(&id) != Some(&item.primary_rev)
        {
            return EnrichStep::Skip;
        }
        let (gen, poison_gen) = input_gens(plugin, decl, enricher, item, controls);
        let cleared = retry_due && item.output_state(enricher) == Some(&EnricherItemState::Pending);
        if item.has_generation(enricher, &gen) && !cleared {
            return EnrichStep::Skip;
        }
        let pending = |index, stamp| Fence {
            request_id,
            worker_gen: plugin.worker_gen,
            gen: gen.clone(),
            repr_index: index,
            stamp,
        };
        let not_applicable = |reason: &str| {
            EnrichStep::Settle(
                pending(usize::MAX, None),
                EnricherItemState::NotApplicable {
                    reason: reason.into(),
                },
            )
        };
        if self.poisoned.get(&(enricher.clone(), id)) == Some(&poison_gen) {
            return EnrichStep::Settle(pending(usize::MAX, None), poison_state());
        }
        let facets = item.facets_without(Some(enricher));
        if decl
            .requires_facets
            .iter()
            .any(|key| !facets.contains_key(key))
        {
            return not_applicable("Missing prerequisite facets");
        }
        let index = match item.select(&decl.accepts, enricher) {
            SelectorMatch::Direct(index) => index,
            SelectorMatch::NeedsFetch(index) => {
                return EnrichStep::Fetch(index, pending(usize::MAX, None))
            }
            SelectorMatch::None => return not_applicable("No supported representation"),
        };
        let Some((_, _, repr)) = item.representations().get(index).copied() else {
            return EnrichStep::Skip;
        };
        let Some(fence) = self.enrich_fence(id, pending(index, repr.stamp.clone())) else {
            return EnrichStep::Skip;
        };
        if item.enrich_input(&fence, enricher).is_none() {
            return EnrichStep::Skip;
        }
        EnrichStep::Dispatch(fence, poison_gen)
    }

    /// Stamps `fence` with its file's current stamp, or `None` when the file
    /// changed since it was cataloged.
    fn enrich_fence(&self, id: u64, mut fence: Fence) -> Option<Fence> {
        let item = self.catalog.item(id)?;
        let (_, _, repr) = *item.representations().get(fence.repr_index)?;
        if let RepresentationAccess::FilePath { path } = &repr.access {
            let current = core_builtin::file_stamp(Path::new(path)).ok()?;
            if matches!(
                &repr.stamp,
                Some(spatial_plugin_protocol::ContentStamp::File { .. })
            ) && repr.stamp.as_ref() != Some(&current)
            {
                return None;
            }
            fence.stamp = Some(current);
        }
        Some(fence)
    }

    fn finish_enrichment(
        &mut self,
        key: &(String, Enricher),
        work: EnrichWork,
        result: std::result::Result<EnrichBatchResult, Failure>,
    ) {
        let (plugin_id, enricher) = key;
        match result {
            Ok(result) => {
                let current = self
                    .plugins
                    .get(plugin_id)
                    .and_then(|plugin| {
                        (plugin.worker_gen == work.generation && plugin.enabled).then_some(plugin)
                    })
                    .and_then(|plugin| {
                        plugin
                            .manifest
                            .enrichers
                            .iter()
                            .find(|decl| decl.id == enricher.id)
                            .map(|decl| (plugin, decl))
                    });
                let Some((plugin, decl)) = current else {
                    if let Some(submit) = work.submit {
                        self.reject(&submit, "Plugin became unavailable".into(), false);
                    }
                    return;
                };
                let controls = self.enrich_controls(plugin, work.submit.as_ref());
                let task_id = enrich_task(plugin, decl);
                let lane = if decl.resources == EnricherResource::Gpu {
                    Lane::Gpu
                } else {
                    Lane::Cpu
                };
                if let Some(hint) = &result.resource_hint {
                    let base = plugin
                        .manifest
                        .resources
                        .merge(
                            decl.resource_profile
                                .as_ref()
                                .unwrap_or(&ResourceProfile::default()),
                        )
                        .resolve(lane == Lane::Gpu);
                    let mut updated = base;
                    if plugin.manifest.permissions.gpu {
                        if hint.vram_mib > 0 {
                            updated.vram_mib = hint.vram_mib;
                        }
                        updated.gpu_exclusive = hint.gpu_exclusive;
                        updated.gpu_index = hint.gpu_index;
                    } else {
                        updated.vram_mib = 0;
                        updated.gpu_exclusive = false;
                    }
                    if hint.ram_mib > 0 {
                        updated.ram_mib = hint.ram_mib;
                    }
                    if hint.cpu_slots > 0 {
                        updated.cpu_slots = hint.cpu_slots;
                    }
                    self.scheduler.set_task_resource_profile(
                        self.session,
                        &task_id,
                        Some(plugin.id.to_string()),
                        updated,
                    );
                }
                self.scheduler.set_blocked(
                    self.session,
                    &task_id,
                    result
                        .blocked
                        .as_deref()
                        .map(|reason| reason.trim().chars().take(MAX_BLOCKED_CHARS).collect())
                        .filter(|reason: &String| !reason.is_empty()),
                );
                let deferred = result.results.iter().any(|output| {
                    output.background_pending
                        || (work.cache_only && output.state == Some(EnricherItemState::Pending))
                });
                let now = Instant::now();
                let newly_lent = lane == Lane::Gpu
                    && matches!(self.scheduler.gpu_lending(), (true, epoch) if epoch != work.lend_gpu_epoch);
                let delay = if deferred && newly_lent {
                    // Lending became active (or toggled to a new epoch) while this batch
                    // was in flight; retry immediately instead of sleeping through backoff.
                    self.retry_delay.remove(key);
                    self.enrich_idle.remove(key);
                    Duration::ZERO
                } else if deferred {
                    let delay = self
                        .retry_delay
                        .get(key)
                        .map_or(PENDING_RETRY_DELAY, |delay| {
                            (*delay * 2).min(Duration::from_secs(30))
                        });
                    self.retry_delay.insert(key.clone(), delay);
                    let probe_rev = self.enrich_probe_rev(key, decl);
                    self.enrich_idle.insert(
                        key.clone(),
                        (
                            (self.enricher_column_catalog_rev(decl), probe_rev),
                            now + delay,
                        ),
                    );
                    self.scheduler.waiting(
                        self.session,
                        &task_id,
                        if plugin_id == "builtin:embeddings" {
                            "Embedding media"
                        } else {
                            plugin.alias.as_str()
                        },
                        lane,
                        if lane == Lane::Gpu {
                            self.gpu_waits
                                .get(plugin_id)
                                .map_or("Retrying", String::as_str)
                        } else {
                            "Retrying"
                        },
                    );
                    delay
                } else {
                    self.retry_delay.remove(key);
                    PENDING_RETRY_DELAY
                };
                let mut remaining = work.fences;
                let mut pending_outputs = Vec::new();
                let mut settled_in_batch = 0u64;
                for output in result.results {
                    let id = output.item_id;
                    let Some((fence, _)) = remaining.get(&id) else {
                        continue;
                    };
                    let Some(item) = self.catalog.item(id) else {
                        continue;
                    };
                    if input_gens(plugin, decl, enricher, item, &controls).0 != fence.gen {
                        continue;
                    }
                    if output.state == Some(EnricherItemState::Pending)
                        && output.request_id == fence.request_id
                        && output.gen == fence.gen
                    {
                        remaining.remove(&id);
                        pending_outputs.push((id, output.background_pending));
                        continue;
                    }
                    let scores: Vec<_> = output
                        .scores
                        .keys()
                        .map(|name| format!("score:{}:{name}", enricher.alias))
                        .collect();
                    let old_facet_rev = item.facet_rev;
                    let placed_by_plugin = output.state == Some(EnricherItemState::Done)
                        && !plugin.manifest.layouts.is_empty();
                    if self.catalog.settle(enricher, output) {
                        settled_in_batch += 1;
                        if placed_by_plugin {
                            let changes = self
                                .plugin_layout_changes
                                .entry(plugin_id.clone())
                                .or_insert_with(|| LayoutChanges {
                                    ids: BTreeSet::new(),
                                    due: now,
                                    delay: PENDING_RETRY_DELAY,
                                });
                            if self
                                .discovery_saves
                                .get(&id)
                                .is_some_and(|save| save.pending.contains_key(enricher))
                            {
                                changes.due = now;
                            } else if changes.ids.is_empty() {
                                changes.due = now + changes.delay;
                            }
                            changes.ids.insert(id);
                        }
                        if self
                            .catalog
                            .item(id)
                            .is_some_and(|item| item.facet_rev != old_facet_rev)
                            || !scores.is_empty()
                        {
                            let changes =
                                self.facet_layout_changes
                                    .get_or_insert_with(|| LayoutChanges {
                                        ids: BTreeSet::new(),
                                        due: now,
                                        delay: PENDING_RETRY_DELAY,
                                    });
                            if changes.ids.is_empty() {
                                changes.due = now + changes.delay;
                            }
                            changes.ids.insert(id);
                        }
                        remaining.remove(&id);
                        self.pending_retry
                            .remove(&(plugin_id.clone(), enricher.clone(), id));
                        self.known_scores.extend(scores);
                    }
                }
                let had_pending_outputs = !pending_outputs.is_empty();
                for (id, background_pending) in pending_outputs {
                    let retry_after = if background_pending || work.cache_only {
                        delay
                    } else if settled_in_batch > 0 {
                        // Batch made forward progress; retry remaining items without a 2s stall
                        // once the current column sweep finishes.
                        Duration::ZERO
                    } else {
                        PENDING_RETRY_DELAY
                    };
                    self.pending_retry.insert(
                        (plugin_id.clone(), enricher.clone(), id),
                        PendingRetry {
                            due: now + retry_after,
                            cache_miss: work.cache_only,
                        },
                    );
                }
                let had_remaining = !remaining.is_empty();
                if had_remaining {
                    self.enrich_columns.remove(key);
                }
                for (id, (fence, _)) in remaining {
                    self.catalog.requeue(id, enricher, &fence);
                }
                let (settled, total) = if let Some(column) = self.enrich_columns.get_mut(key) {
                    column.settled = column
                        .settled
                        .saturating_add(settled_in_batch)
                        .min(column.total);
                    // A filtered batch can settle the last items out of order.
                    if column.settled == column.total {
                        column.cursor = column.ids.len();
                    }
                    (column.settled, column.total)
                } else {
                    enricher_progress(&self.catalog, plugin, decl, enricher, &controls)
                };
                self.scheduler
                    .progress(self.session, &task_id, settled, total);
                let has_pending_retry = self
                    .pending_retry
                    .keys()
                    .any(|(owner, target, _)| owner == plugin_id && target == enricher);
                let has_splits = self
                    .retry_batches
                    .get(key)
                    .is_some_and(|splits| !splits.is_empty());
                let column_complete = self.enrich_columns.get(key).is_some_and(|column| {
                    column.cursor >= column.ids.len()
                        && !column.waited_for_probe
                        && column.key.catalog_rev == self.enricher_column_catalog_rev(decl)
                });
                if !deferred
                    && !had_remaining
                    && !had_pending_outputs
                    && total > 0
                    && settled == total
                    && total == self.catalog.ready_count() as u64
                    && !has_pending_retry
                    && !has_splits
                    && column_complete
                {
                    self.scheduler.finished(self.session, &task_id);
                }
                let section = (plugin_id.clone(), format!("enrich:{}", enricher.id));
                if self.sections.get(&section) != Some(&result.sections) {
                    self.sections.insert(section, result.sections);
                    self.sections_rev += 1;
                }
                for mut schema in result.facet_schemas {
                    schema.key = qualify(&enricher.alias, &schema.key);
                    self.schemas.insert(schema.key.clone(), schema);
                }
                if let Some(submit) = work.submit {
                    self.accept(&submit);
                }
            }
            Err(Failure::Crashed {
                attributed: true, ..
            }) if !work.fences.is_empty() => {
                self.enrich_columns.remove(key);
                let mut ids: Vec<_> = work.fences.keys().copied().collect();
                if ids.len() == 1 {
                    let id = ids[0];
                    let (fence, poison_gen) = &work.fences[&id];
                    self.poisoned
                        .insert((enricher.clone(), id), poison_gen.clone());
                    self.catalog
                        .settle(enricher, failure_output(id, fence, poison_state()));
                } else {
                    let second = ids.split_off(ids.len() / 2);
                    let retries = self.retry_batches.entry(key.clone()).or_default();
                    retries.push_front(second);
                    retries.push_front(ids);
                    for (id, (fence, _)) in work.fences {
                        self.catalog.requeue(id, enricher, &fence);
                    }
                }
                if let Some(submit) = work.submit {
                    self.submits.push_front(submit);
                }
            }
            Err(
                Failure::Rejected(reason)
                | Failure::MethodNotFound(reason)
                | Failure::Protocol {
                    message: reason, ..
                },
            ) => {
                self.enrich_columns.remove(key);
                if let Some(plugin) = self.plugins.get(plugin_id) {
                    if let Some(decl) = plugin
                        .manifest
                        .enrichers
                        .iter()
                        .find(|decl| decl.id == enricher.id)
                    {
                        self.scheduler.failed(
                            self.session,
                            &enrich_task(plugin, decl),
                            reason.clone(),
                        );
                    }
                }

                for (id, (fence, _)) in work.fences {
                    self.catalog.settle(
                        enricher,
                        failure_output(
                            id,
                            &fence,
                            EnricherItemState::Failed {
                                reason: reason.clone(),
                            },
                        ),
                    );
                }
                if let Some(submit) = work.submit {
                    self.reject(&submit, reason, false);
                }
            }
            Err(_) => {
                self.enrich_columns.remove(key);
                for (id, (fence, _)) in work.fences {
                    self.catalog.requeue(id, enricher, &fence);
                }
                if let Some(submit) = work.submit {
                    self.reject(&submit, "Plugin became unavailable".into(), false);
                }
            }
        }
    }

    pub fn is_new_submit(&self, seq: u64) -> bool {
        seq > self.last_submit
    }

    fn unresolved_submits(&self) -> impl Iterator<Item = u64> + '_ {
        self.submits
            .iter()
            .chain(
                self.pending_layout
                    .iter()
                    .filter_map(|work| work.submit.as_ref()),
            )
            .chain(
                self.enrichment
                    .values()
                    .filter_map(|work| work.submit.as_ref()),
            )
            .chain(
                self.reactive_sessions
                    .values()
                    .filter_map(|state| state.controls_call.as_ref().map(|(_, submit)| submit)),
            )
            .map(|submit| submit.seq)
            .filter(|&seq| seq != 0)
    }

    pub fn pending_submit_count(&self) -> usize {
        self.unresolved_submits().count() + self.deferred_rejections.len()
    }

    pub fn published_submit(&self) -> u64 {
        self.unresolved_submits()
            .map(|seq| seq - 1)
            .fold(self.applied_submit, u64::min)
    }

    #[cfg(test)]
    pub fn scene(&self) -> Result<Scene> {
        Ok((*self.cached_scene()?).clone())
    }

    pub(crate) fn cached_scene(&self) -> Result<Arc<Scene>> {
        let rejection = self
            .rejection
            .as_ref()
            .map(|r| (r.submit_seq, &r.section, &r.message));
        let key = signature(&(
            self.catalog.output_revision,
            self.layouts_rev,
            self.plugins_rev,
            &self.values,
            &self.entries,
            self.request.offset,
            self.page_limit(),
            self.published_submit(),
            self.initial_load_settled(),
            self.sections_rev,
            &self.known_scores,
            rejection,
            self.page_rev,
        ));
        if let Some((_, scene)) = self
            .scene_cache
            .borrow()
            .as_ref()
            .filter(|(last, _)| last == &key)
        {
            return Ok(scene.clone());
        }
        let (scene, candidates) = self.build_scene()?;
        let scene = Arc::new(scene);
        let mut positions: BTreeMap<_, _> = candidates
            .into_iter()
            .filter(|(_, position)| position.iter().all(|value| value.is_finite()))
            .collect();
        positions.extend(
            scene
                .page
                .points
                .iter()
                .map(|point| (point.image_id as u64, point.position)),
        );
        if *self.positions.borrow() != positions {
            *self.positions.borrow_mut() = positions;
            self.positions_rev.set(self.positions_rev.get() + 1);
        }
        *self.scene_cache.borrow_mut() = Some((key, scene.clone()));
        Ok(scene)
    }

    /// Builds the scene and returns it with every placed candidate position.
    fn build_scene(&self) -> Result<(Scene, Vec<PlacedPosition>)> {
        let requested = self.active_layout();
        let active = if self.layouts.contains_key(&requested) {
            requested
        } else {
            GRID.into()
        };
        let bindings = self.bindings();
        let mut items = self.catalog.ordered_ready_items();
        let reasons = bindings.filter(&items);
        let offset = self.request.offset;
        let limit = self.page_limit();
        let grid;
        let frame = if let Some(cached) = self.layouts.get(&active) {
            &cached.result
        } else {
            let eligible: Vec<_> = items
                .iter()
                .filter(|item| !reasons.contains_key(&item.id))
                .map(|item| item.id)
                .collect();
            grid = core_builtin::grid(&eligible, &self.values, 0);
            &grid
        };
        let using_grid = active == GRID;
        let score_policy = if using_grid {
            ScoreAxisPolicy::ZOverride
        } else {
            frame.score_axis
        };
        let hidden = composer::text_value(&self.values, UNMAPPED, "dock") == "hide";
        let mut dock = BTreeMap::<String, Vec<&Item>>::new();
        let mut points = Vec::new();
        let mut placed: BTreeSet<_> = frame.points.iter().map(|point| point.item_id).collect();
        let layout_scores = frame.scores.as_ref();
        let layout_excludes = |id: &u64| {
            frame.excluded_ids.contains(id)
                || layout_scores
                    .is_some_and(|scores| scores.filters && !scores.values.contains_key(id))
        };
        let mut reactive_overlay_points = Vec::new();
        let mut reactive_non_ready_count = 0usize;
        for (&id, state) in self.catalog.reactive_items() {
            let Some(item) = self.catalog.item(id) else {
                continue;
            };
            let Some(pos) = state.position_cube else {
                continue;
            };
            if !pos.iter().all(|v| v.is_finite()) {
                continue;
            }
            let use_overlay = !item.is_ready()
                || state.pin_position
                || (state.provisional_position && !placed.contains(&id));
            if !use_overlay {
                continue;
            }
            if item.is_ready() && (layout_excludes(&id) || reasons.contains_key(&id)) {
                continue;
            }
            if !item.is_ready() {
                reactive_non_ready_count += 1;
            }
            placed.insert(id);
            reactive_overlay_points.push(LayoutPointOutput {
                item_id: id,
                position: pos,
                metric_position: None,
                group: state.group.clone(),
                coordinate_labels: state
                    .coordinate_labels
                    .clone()
                    .unwrap_or([None, None, None]),
                semantic_target_eligible: false,
                mutable_position: !state.pin_position,
            });
        }
        if !self.discovery_saves.is_empty() && !using_grid {
            items.retain(|item| {
                self.discovery_saves
                    .get(&item.id)
                    .is_none_or(|save| save.dock_due.is_none())
                    || placed.contains(&item.id)
                    || reasons.contains_key(&item.id)
            });
        }
        let visible_eligible = items
            .iter()
            .filter(|item| !layout_excludes(&item.id) && !reasons.contains_key(&item.id))
            .count();
        let visible_total = items
            .iter()
            .filter(|item| !layout_excludes(&item.id))
            .count()
            + reactive_non_ready_count;
        let synthetic: Vec<_> = {
            let mut keys = BTreeSet::new();
            frame
                .synthetic_points
                .iter()
                .filter(|point| {
                    point
                        .point_key
                        .as_deref()
                        .is_some_and(|key| key.starts_with("__") && keys.insert(key))
                        && point.position.iter().all(|value| value.is_finite())
                })
                .take(limit)
                .cloned()
                .collect()
        };
        let available = limit - synthetic.len();
        let project_point = |item: &Item, layout: &spatial_plugin_protocol::LayoutPointOutput| {
            let mut point = self
                .catalog
                .point(item, layout, bindings.highlight.as_deref());
            if let Some(scores) = layout_scores {
                let score = scores
                    .values
                    .get(&item.id)
                    .filter(|score| score.score.is_finite());
                point.score = score.map(|score| score.score);
                point.score_detail = score.and_then(|score| score.detail.clone());
            }
            point
        };
        let layout_places = layout_scores.is_some_and(|scores| scores.places);
        let panel = self.panel(&active, frame, score_policy)?;
        // Omit default/inactive `grid_order` so existing Even grid and non-grid
        // arrangements and cameras keep their exact canonical view key.
        let order_ids = self.layout_plugin(&active).and_then(|(plugin, _)| {
            matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "embeddings").then(
                || {
                    (
                        format!("{}::grid_order", plugin.alias),
                        format!("{}::even_grid", plugin.alias),
                    )
                },
            )
        });
        let even_grid_active = order_ids.as_ref().is_none_or(|(_, even_id)| {
            self.values
                .get(even_id)
                .map(ControlValue::as_bool)
                .or_else(|| {
                    panel
                        .typed
                        .find(even_id)
                        .and_then(ControlWidget::value)
                        .map(|v| v.as_bool())
                })
                .unwrap_or(true)
        });
        let view_values = panel
            .typed
            .walk()
            .into_iter()
            .filter_map(|(widget, _)| {
                let id = widget.id();
                let include = widget.own_persist() == ControlPersist::View
                    || (widget.own_persist() == ControlPersist::Auto
                        && active
                            .split_once("::")
                            .is_some_and(|(alias, _)| id.starts_with(&format!("{alias}::"))));
                if !include {
                    return None;
                }
                let is_order = order_ids
                    .as_ref()
                    .is_some_and(|(order_id, _)| order_id == id);
                let value = self
                    .values
                    .get(id)
                    .filter(|_| !is_order)
                    .cloned()
                    .or_else(|| widget.value())?;
                if is_order && (!even_grid_active || value.as_text() != "tight_neighbors") {
                    return None;
                }
                Some((id.into(), value))
            })
            .collect();
        let mut axis_labels = frame.axis_labels.clone();
        let mut axis_pole_labels = frame.axis_pole_labels.clone();
        if score_policy == ScoreAxisPolicy::ZOverride && !layout_places {
            if let Some(channel) = &bindings.place {
                axis_labels[2] = Some(composer::score_label(channel, &self.known_scores));
                if let Some(labels) = &mut axis_pole_labels {
                    labels[2] = None;
                }
            }
        }
        let view_key = ViewKeyInput {
            sources: self.base_entries.clone(),
            layout_id: active.clone(),
            view_values,
        };
        let base_roots: Vec<String> = self
            .base_roots
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        let roots: Vec<String> = self
            .catalog
            .roots
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        let coordinate_frame = signature(&(
            &axis_labels,
            &axis_pole_labels,
            limit,
            offset,
            &view_key,
            &base_roots,
        ));
        self.built_frame.replace(coordinate_frame.clone());
        // Only a scene in the published frame may use or change the camera's
        // resident page; any other build pages from a scratch copy.
        let published = self
            .published_frame
            .as_ref()
            .filter(|(frame, _)| *frame == coordinate_frame)
            .map(|(_, revision)| *revision);
        let mut positions = frame
            .points
            .iter()
            .filter(|position| {
                position.position.iter().all(|value| value.is_finite())
                    && !layout_excludes(&position.item_id)
                    && !reasons.contains_key(&position.item_id)
                    && self.catalog.item(position.item_id).is_some()
                    && !self
                        .catalog
                        .reactive_state(position.item_id)
                        .is_some_and(|state| state.pin_position && state.position_cube.is_some())
            })
            .chain(reactive_overlay_points.iter());
        let mut represented = BTreeSet::new();
        let mut placed_items = |positions: Vec<&spatial_plugin_protocol::LayoutPointOutput>| {
            positions
                .into_iter()
                .filter(|position| represented.insert(position.item_id))
                .filter_map(|position| {
                    let item = self.catalog.item(position.item_id)?;
                    let mut position = position.clone();
                    if !layout_places && item.is_ready() {
                        bindings.place(item, &mut position, score_policy);
                    }
                    Some((item, position))
                })
                .collect::<Vec<_>>()
        };
        let mut stored;
        let mut scratch;
        let page: &mut ResidentPage = match published {
            Some(coord_revision) => {
                stored = self.page.borrow_mut();
                if stored.coord_revision != coord_revision {
                    *stored = ResidentPage {
                        coord_revision,
                        ..ResidentPage::default()
                    };
                }
                &mut stored
            }
            None => {
                scratch = ResidentPage::default();
                &mut scratch
            }
        };
        let visible = if offset > 0 {
            page.ids.clear();
            page.protected.clear();
            page.candidates.clear();
            placed_items(if using_grid {
                positions.by_ref().skip(offset).take(available).collect()
            } else {
                positions.take(available).collect()
            })
        } else {
            let candidates = placed_items(positions.collect());
            page.capacity = available;
            page.protected = self.catalog.active_placeholder_ids(available);
            page.candidates = candidates
                .iter()
                .map(|(_, position)| (position.item_id, position.position))
                .collect();
            let camera = self.camera.as_ref().filter(|camera| {
                Some(camera.coord_revision) == published && candidates.len() > available
            });
            page.ids = match camera {
                Some(camera) => page.select(camera.position, camera.pinned),
                None => {
                    let mut ids = BTreeSet::new();
                    for &(id, _) in &page.candidates {
                        if page.protected.contains(&id) && ids.len() < available {
                            ids.insert(id);
                        }
                    }
                    for &(id, _) in &page.candidates {
                        if ids.len() >= available {
                            break;
                        }
                        ids.insert(id);
                    }
                    ids
                }
            };
            candidates
                .into_iter()
                .filter(|(_, position)| page.ids.contains(&position.item_id))
                .collect()
        };
        let resident_page = page.clone();
        let candidate_positions = page.candidates.clone();
        for (item, position) in visible {
            points.push(project_point(item, &position));
        }
        for item in items {
            if layout_excludes(&item.id) {
                continue;
            }
            let reason = reasons
                .get(&item.id)
                .cloned()
                .or_else(|| frame.unmapped_reasons.get(&item.id).cloned())
                .or_else(|| {
                    (!placed.contains(&item.id) && offset == 0 && visible_eligible <= limit)
                        .then(|| "Waiting for layout".into())
                });
            if let Some(reason) = reason {
                dock.entry(reason).or_default().push(item);
            }
        }
        let dock_total: usize = dock.values().map(Vec::len).sum();
        if !hidden {
            let skip_dock =
                offset.saturating_sub(visible_total.saturating_sub(dock_total) + synthetic.len());
            let remaining = available.saturating_sub(points.len());
            let dock_min = points
                .iter()
                .map(|point| point.position[1])
                .reduce(f32::min)
                .unwrap_or(0.0)
                - 3.0;
            let mut cursor_x = 0.0f32;
            let dock_groups: Vec<_> = dock
                .iter()
                .enumerate()
                .map(|(index, (reason, items))| {
                    let dims = dock_block_dims(items.len());
                    let width = dims[0] as f32;
                    let height = dims[1] as f32;
                    let center_x = cursor_x + (width - 1.0) * 0.5;
                    let center_y = dock_min - (height - 1.0) * 0.5;
                    cursor_x += width + 2.0;
                    (index, reason, items, dims, center_x, center_y)
                })
                .collect();
            points.extend(
                dock_groups
                    .into_iter()
                    .flat_map(|(index, reason, items, dims, center_x, center_y)| {
                        items.iter().enumerate().map(move |(slot, item)| {
                            (index, reason, slot, *item, dims, center_x, center_y)
                        })
                    })
                    .skip(skip_dock)
                    .take(remaining)
                    .map(|(index, reason, slot, item, dims, center_x, center_y)| {
                        let offset = dock_cell_offset(slot, dims);
                        let mut position = dock_point(item.id, reason, index as u32);
                        position.position = [center_x + offset[0], center_y + offset[1], offset[2]];
                        let group = position.group.as_mut().expect("dock group");
                        group.offset = offset;
                        project_point(item, &position)
                    }),
            );
        }
        points.extend(synthetic);
        Ok((
            Scene {
                complete: self.initial_load_settled(),
                frame: format!("{active}:{}", frame.frame_id),
                page: ProjectionPage {
                    axis_labels,
                    axis_pole_labels,
                    score_label: layout_scores
                        .map(|scores| scores.label.clone())
                        .or_else(|| {
                            bindings
                                .highlight
                                .as_deref()
                                .map(|channel| composer::score_label(channel, &self.known_scores))
                        }),
                    cap_table: self.catalog.caps().to_vec(),
                    offset,
                    limit,
                    total: visible_total.saturating_sub(if hidden { dock_total } else { 0 }),
                    points,
                },
                panel,
                view_key,
                submit_seq: self.published_submit(),
                roots,
                coordinate_frame,
                resident_page,
            },
            candidate_positions,
        ))
    }

    fn panel(
        &self,
        active: &str,
        frame: &LayoutProjectResult,
        score_policy: ScoreAxisPolicy,
    ) -> Result<Panel> {
        let layouts = std::iter::once((GRID.into(), "Grid".into()))
            .chain(
                self.plugins
                    .values()
                    .filter(|plugin| plugin.enabled)
                    .flat_map(|plugin| {
                        plugin
                            .manifest
                            .layouts
                            .iter()
                            .map(|layout| (plugin.layout_id(&layout.id), layout.label.clone()))
                    }),
            )
            .collect();
        let mut plugins = Vec::new();
        for (id, plugin) in &self.plugins {
            let status = composer::status(
                &plugin.alias,
                plugin.status,
                plugin.missed_health.is_some(),
                plugin.status_message().as_deref(),
            );
            if !plugin.enabled && status.is_none() {
                continue;
            }
            let mut sections = Vec::new();
            let mut stats = Vec::new();
            for ((owner, role), raw) in &self.sections {
                if owner != id {
                    continue;
                }
                if role.starts_with("enrich:") || role.starts_with("reactive:") || role == active {
                    sections.extend(raw.iter().cloned());
                }
            }
            if let Some(reactive) = self.reactive_sessions.get(id) {
                stats.extend(reactive.stats.iter().cloned());
            }
            for (layout, last) in &self.layouts {
                if layout != active && layout.starts_with(&format!("{}::", plugin.alias)) {
                    stats.extend(last.result.stats.iter().cloned());
                }
            }
            let mut input = PluginSectionInput {
                alias: plugin.alias.clone(),
                sections,
                submit_rejection: None,
                status,
                extra_stats: stats,
            };
            let check = spatial_plugin_protocol::compose_plugin_sections(
                String::new(),
                String::new(),
                Default::default(),
                Vec::new(),
                Vec::new(),
                vec![input.clone()],
                None,
                false,
            );
            if let Err(error) = check {
                input.sections.clear();
                input.status = composer::status(
                    &plugin.alias,
                    spatial_api::PluginStatus::Error,
                    false,
                    Some(&error.to_string()),
                );
            }
            plugins.push(input);
        }
        Ok(composer::compose(PanelInput {
            layouts: &layouts,
            active_layout: active,
            frame,
            score_policy,
            scores: &self.known_scores,
            values: &self.values,
            plugins,
            rejection: self.rejection.as_ref(),
        })?)
    }

    // -----------------------------------------------------------------------
    // Reactive Sessions, DwellGate, layout.unproject & Session Point Overlays
    // -----------------------------------------------------------------------

    pub(crate) fn on_coord_revision_change(&mut self, new_rev: u64) {
        if self.current_coord_revision == new_rev {
            return;
        }
        self.current_coord_revision = new_rev;
        self.dwell_gate.on_coord_revision_change(new_rev);
        if !self.catalog.on_coord_revision_change(new_rev).is_empty() {
            self.reactive_scene_dirty = true;
        }
        let pending = std::mem::take(&mut self.pending_unprojects);
        for entry in pending {
            if entry.coord_revision == new_rev {
                self.pending_unprojects.push(entry);
            } else if let UnprojectTarget::HostRpc {
                plugin_id,
                worker_gen,
                rpc_id,
            } = entry.target
            {
                self.supervisor.send_host_rpc_reply(
                    &plugin_id,
                    worker_gen,
                    RpcResponse::err(
                        rpc_id,
                        RpcError::new(
                            RpcError::STALE_COORD_REVISION,
                            "Coordinate revision changed before unprojection completed",
                        ),
                    ),
                );
            }
        }
    }

    pub(crate) fn set_stream_epoch(&mut self, new_epoch: u64) {
        self.current_stream_epoch = new_epoch;
        self.dwell_gate.set_stream_epoch(new_epoch);
    }

    pub(crate) fn cancel_host_rpc(&mut self, plugin_id: &str, worker_gen: u64, rpc_id: &RpcId) {
        self.pending_unprojects.retain(|entry| {
            !matches!(
                &entry.target,
                UnprojectTarget::HostRpc {
                    plugin_id: pid,
                    worker_gen: wgen,
                    rpc_id: rid,
                } if pid == plugin_id && *wgen == worker_gen && rid == rpc_id
            )
        });
    }

    pub(crate) fn apply_reactive_panel_state(
        &mut self,
        plugin_id: &str,
        reactive_id: &str,
        state: ReactivePanelState,
    ) {
        let Some(declared_reactive_id) = self
            .reactive_sessions
            .get(plugin_id)
            .map(|session| session.reactive_id.clone())
        else {
            return;
        };
        if !reactive_id.is_empty() && reactive_id != declared_reactive_id {
            return;
        }
        self.dwell_gate.apply_panel_state(plugin_id, &state);
        let key = (
            plugin_id.to_owned(),
            format!("reactive:{declared_reactive_id}"),
        );
        let has_panel = self
            .plugins
            .get(plugin_id)
            .and_then(|plugin| plugin.manifest.reactive.as_ref())
            .is_some_and(|decl| decl.has_panel);
        let mut changed = false;
        if has_panel && self.sections.get(&key) != Some(&state.sections) {
            self.sections.insert(key, state.sections);
            changed = true;
        }
        if let Some(session) = self.reactive_sessions.get_mut(plugin_id) {
            if session.stats != state.stats {
                session.stats = state.stats;
                changed = true;
            }
        }
        if changed {
            self.sections_rev += 1;
            self.reactive_scene_dirty = true;
        }
    }

    pub(crate) fn handle_host_unproject(
        &mut self,
        plugin_id: String,
        worker_gen: u64,
        can_catalog_read: bool,
        rpc_id: RpcId,
        params: HostUnprojectParams,
    ) {
        if params.coord_revision != self.current_coord_revision {
            self.supervisor.send_host_rpc_reply(
                &plugin_id,
                worker_gen,
                RpcResponse::err(
                    rpc_id,
                    RpcError::new(
                        RpcError::STALE_COORD_REVISION,
                        format!(
                            "coord_revision {} does not match active {}",
                            params.coord_revision, self.current_coord_revision
                        ),
                    ),
                ),
            );
            return;
        }
        if !params.position_cube.iter().all(|c| c.is_finite()) {
            self.supervisor.send_host_rpc_reply(
                &plugin_id,
                worker_gen,
                RpcResponse::err(
                    rpc_id,
                    RpcError::new(RpcError::INVALID_PARAMS, "position_cube must be finite"),
                ),
            );
            return;
        }
        match self.dispatch_layout_unproject(
            params.position_cube,
            params.hint,
            params.k,
            params.neighbor_metric,
            params.nullspace_prior,
            params.include_embedding,
            params.include_neighbor_embeddings,
        ) {
            Ok((layout_id, call)) => {
                self.pending_unprojects.push(PendingUnproject {
                    call,
                    layout_id,
                    coord_revision: self.current_coord_revision,
                    include_facets: params.include_facets,
                    facet_keys: params.facet_keys,
                    can_catalog_read,
                    target: UnprojectTarget::HostRpc {
                        plugin_id,
                        worker_gen,
                        rpc_id,
                    },
                });
            }
            Err((code, message)) => {
                self.supervisor.send_host_rpc_reply(
                    &plugin_id,
                    worker_gen,
                    RpcResponse::err(rpc_id, RpcError::new(code, message)),
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_layout_unproject(
        &self,
        position_cube: [f32; 3],
        hint: Option<UnprojectHint>,
        k: u32,
        neighbor_metric: NeighborMetric,
        nullspace_prior: NullspacePrior,
        include_embedding: bool,
        include_neighbor_embeddings: bool,
    ) -> std::result::Result<(String, PendingCall), (i64, String)> {
        let active = self.active_layout();
        if active == GRID {
            return Err((
                RpcError::UNPROJECT_UNSUPPORTED,
                "Active Grid layout does not support unprojection".into(),
            ));
        }
        let Some((plugin, decl)) = self
            .layout_plugin(&active)
            .filter(|(p, _)| p.status == spatial_api::PluginStatus::Running)
        else {
            return Err((
                RpcError::UNPROJECT_UNSUPPORTED,
                format!("Layout {active} is unavailable"),
            ));
        };
        if !decl.supports_unproject {
            return Err((
                RpcError::UNPROJECT_UNSUPPORTED,
                format!("Layout {active} does not support unprojection"),
            ));
        }
        let Some(cached) = self.layouts.get(&active) else {
            return Err((
                RpcError::FRAME_NOT_CACHED,
                format!("Layout {active} has no cached frame yet"),
            ));
        };
        if cached.projection_seq == 0 {
            return Err((
                RpcError::FRAME_NOT_CACHED,
                format!("Layout {active} has not projected a sequenced frame yet"),
            ));
        }
        let params = LayoutUnprojectParams {
            session: self.session,
            layout_id: decl.id.clone(),
            frame_id: cached.result.frame_id.clone(),
            projection_seq: cached.projection_seq,
            coord_revision: self.current_coord_revision,
            position_cube,
            hint,
            k: k.min(MAX_UNPROJECT_K),
            neighbor_metric,
            nullspace_prior,
            include_embedding,
            include_neighbor_embeddings,
        };
        let call = self
            .supervisor
            .call_with_wake(
                &plugin.id.to_string(),
                LAYOUT_UNPROJECT,
                &params,
                CallOptions {
                    timeout: JOB_TIMEOUT,
                    ..Default::default()
                },
                Some(self.wake.clone()),
            )
            .map_err(|error| (RpcError::INTERNAL_ERROR, error.to_string()))?;
        Ok((active, call))
    }

    fn enrich_unproject_result(
        &self,
        result: &mut LayoutUnprojectResult,
        dispatched_layout_id: &str,
        include_facets: bool,
        facet_keys: &[String],
        can_catalog_read: bool,
    ) {
        result.layout_id = dispatched_layout_id.to_owned();
        let allow_facets = include_facets && can_catalog_read;
        for neighbor in &mut result.neighbors {
            if let Some(item) = self.catalog.item(neighbor.item_id) {
                neighbor.item_key = item.key.to_string();
                neighbor.local_file = item.primary_file().map(|(_, _, path)| path.to_owned());
                if allow_facets {
                    let facets = item.facets();
                    if facet_keys.is_empty() {
                        neighbor.facets = facets;
                    } else {
                        neighbor.facets = facets
                            .into_iter()
                            .filter(|(k, _)| facet_keys.iter().any(|allowed| allowed == k))
                            .collect();
                    }
                } else {
                    neighbor.facets.clear();
                }
            } else if !allow_facets {
                neighbor.facets.clear();
            }
        }
    }

    pub(crate) fn evaluate_viewport_dwell(&mut self, request: &ViewportRequest, now: Instant) {
        let occupied = self.catalog.reactive_occupancy_points();
        let dispatches = self.dwell_gate.evaluate(now, request, &occupied);
        if dispatches.is_empty() {
            return;
        }
        let layout_id = self.active_layout();
        let stream_epoch = self.current_stream_epoch;
        let coord_revision = self.current_coord_revision;
        for dispatch in dispatches {
            let can_catalog_read = self
                .plugins
                .get(&dispatch.plugin_id)
                .is_some_and(|p| p.manifest.permissions.catalog_read);
            if !dispatch.attach_unproject {
                self.send_viewport_event(
                    &dispatch,
                    stream_epoch,
                    coord_revision,
                    &layout_id,
                    request.speed,
                    request.active,
                    request.nearest_point_key.clone(),
                    request.nearest_distance_cube,
                    None,
                    None,
                    false,
                );
                continue;
            }
            match self.dispatch_layout_unproject(
                dispatch.target_cube,
                dispatch.hint.clone(),
                dispatch.unproject_k,
                NeighborMetric::default(),
                NullspacePrior::default(),
                dispatch.include_embedding,
                false,
            ) {
                Ok((dispatched_layout_id, call)) => {
                    let plugin_id = dispatch.plugin_id.clone();
                    self.dwell_gate.mark_dispatched(&plugin_id);
                    self.pending_unprojects.push(PendingUnproject {
                        call,
                        layout_id: dispatched_layout_id.clone(),
                        coord_revision,
                        include_facets: dispatch.include_facets,
                        facet_keys: Vec::new(),
                        can_catalog_read,
                        target: UnprojectTarget::ViewportEvent(Box::new(ViewportEventTarget {
                            plugin_id,
                            stream_epoch,
                            layout_id: dispatched_layout_id,
                            dispatch,
                            speed: request.speed,
                            active: request.active,
                            nearest_point_key: request.nearest_point_key.clone(),
                            nearest_distance_cube: request.nearest_distance_cube,
                        })),
                    });
                }
                Err((_, reason)) => {
                    if dispatch.trigger == ViewportTrigger::Manual {
                        self.send_viewport_event(
                            &dispatch,
                            stream_epoch,
                            coord_revision,
                            &layout_id,
                            request.speed,
                            request.active,
                            request.nearest_point_key.clone(),
                            request.nearest_distance_cube,
                            None,
                            Some(reason),
                            false,
                        );
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn send_viewport_event(
        &mut self,
        dispatch: &DwellDispatch,
        stream_epoch: u64,
        coord_revision: u64,
        layout_id: &str,
        speed: f32,
        active: bool,
        nearest_point_key: Option<String>,
        nearest_distance_cube: Option<f32>,
        unproject: Option<LayoutUnprojectResult>,
        unproject_unavailable_reason: Option<String>,
        already_tracked: bool,
    ) -> bool {
        let Some(state) = self.reactive_sessions.get_mut(&dispatch.plugin_id) else {
            return false;
        };
        let params = ViewportEventParams {
            session_id: self.session_str_id.clone(),
            stream_epoch,
            coord_revision,
            layout_id: layout_id.to_owned(),
            trigger: dispatch.trigger,
            position_cube: dispatch.position_cube,
            forward: dispatch.forward,
            target_cube: dispatch.target_cube,
            speed,
            active,
            dwell_ms: dispatch.dwell_ms,
            nearest_point_key,
            nearest_distance_cube,
            unproject,
            unproject_unavailable_reason,
        };
        if let Ok(call) = self.supervisor.call_with_wake(
            &dispatch.plugin_id,
            REACTIVE_VIEWPORT_EVENT,
            &params,
            CallOptions {
                timeout: JOB_TIMEOUT,
                ..Default::default()
            },
            Some(self.wake.clone()),
        ) {
            state.viewport_calls.push(call);
            if !already_tracked {
                self.dwell_gate.mark_dispatched(&dispatch.plugin_id);
            }
            true
        } else {
            false
        }
    }

    fn poll_reactive(&mut self) {
        // 1. Open reactive sessions for enabled, running reactive plugins.
        let candidates: Vec<(String, u64, spatial_plugin_protocol::ReactiveDecl)> = self
            .plugins
            .iter()
            .filter_map(|(id, plugin)| {
                let decl = plugin.manifest.reactive.as_ref()?;
                (plugin.enabled && plugin.status == spatial_api::PluginStatus::Running)
                    .then(|| (id.clone(), plugin.worker_gen, decl.clone()))
            })
            .collect();
        for (id, worker_gen, decl) in candidates {
            let needs_open = self
                .reactive_sessions
                .get(&id)
                .is_none_or(|state| state.worker_gen != worker_gen);
            if needs_open {
                let mut config = ReactiveDwellConfig::from_decl(&decl);
                if !self
                    .plugins
                    .get(&id)
                    .is_some_and(|p| p.manifest.permissions.viewport_events)
                {
                    config.supports_dwell = false;
                    config.supports_manual = false;
                }
                self.dwell_gate.configure_plugin(id.clone(), config);
                let control_values = self
                    .plugins
                    .get(&id)
                    .map(|plugin| self.current_plugin_controls(plugin, None))
                    .unwrap_or_default();
                let params = ReactiveSessionOpenParams {
                    session_id: self.session_str_id.clone(),
                    reactive_id: decl.id.clone(),
                    layout_id: self.active_layout(),
                    coord_revision: self.current_coord_revision,
                    control_values,
                    roots: self.current_roots(),
                    sources: self.current_sources(),
                };
                let open_call = self
                    .supervisor
                    .call_with_wake(
                        &id,
                        REACTIVE_SESSION_OPEN,
                        &params,
                        CallOptions {
                            timeout: JOB_TIMEOUT,
                            ..Default::default()
                        },
                        Some(self.wake.clone()),
                    )
                    .ok();
                self.reactive_sessions.insert(
                    id,
                    ReactiveSessionState {
                        worker_gen,
                        reactive_id: decl.id,
                        open_call,
                        opened: false,
                        controls_call: None,
                        viewport_calls: Vec::new(),
                        stats: Vec::new(),
                    },
                );
            }
        }

        // 2. Poll open_call, controls_call, and viewport_calls on active reactive sessions.
        let mut completed_opens = Vec::new();
        let mut completed_controls = Vec::new();
        let mut completed_viewports = Vec::new();
        for (id, state) in &mut self.reactive_sessions {
            if let Some(call) = state.open_call.as_mut() {
                if let Some(reply) = call.try_result::<ReactivePanelState>() {
                    state.open_call = None;
                    state.opened = true;
                    completed_opens.push((id.clone(), state.reactive_id.clone(), reply));
                }
            }
            if let Some((call, _)) = state.controls_call.as_mut() {
                if let Some(reply) = call.try_result::<ReactivePanelState>() {
                    let (_, submit) = state.controls_call.take().expect("controls call");
                    completed_controls.push((id.clone(), state.reactive_id.clone(), submit, reply));
                }
            }
            let mut idx = 0;
            while idx < state.viewport_calls.len() {
                if state.viewport_calls[idx]
                    .try_result::<ViewportEventAck>()
                    .is_some()
                {
                    state.viewport_calls.swap_remove(idx);
                    completed_viewports.push(id.clone());
                } else {
                    idx += 1;
                }
            }
        }
        for (id, reactive_id, reply) in completed_opens {
            if let Ok(panel_state) = reply {
                self.apply_reactive_panel_state(&id, &reactive_id, panel_state);
            }
        }
        for (id, reactive_id, submit, reply) in completed_controls {
            match reply {
                Ok(mut panel_state) => {
                    if let Some(error) = panel_state.error.take() {
                        let clear_drafts = panel_state.clear_drafts;
                        self.apply_reactive_panel_state(&id, &reactive_id, panel_state);
                        self.reject(&submit, error, clear_drafts);
                    } else {
                        self.accept(&submit);
                        self.apply_reactive_panel_state(&id, &reactive_id, panel_state);
                    }
                }
                Err(error) => {
                    self.reject(&submit, error.to_string(), false);
                }
            }
        }
        for id in completed_viewports {
            self.dwell_gate.mark_completed(&id);
        }

        // 3. Dispatch queued submits targeting reactive sections.
        let reactive_ids: Vec<(String, String, String)> = self
            .reactive_sessions
            .iter()
            .filter_map(|(id, state)| {
                if state.controls_call.is_some() {
                    return None;
                }
                let plugin = self.plugins.get(id)?;
                Some((
                    id.clone(),
                    plugin.alias.to_string(),
                    state.reactive_id.clone(),
                ))
            })
            .collect();
        for (id, alias, reactive_id) in reactive_ids {
            let role = format!("reactive:{reactive_id}");
            let submit_idx = self.submits.iter().position(|submit| {
                submit.layout.is_none()
                    && submit.alias == alias
                    && self
                        .sections
                        .get(&(id.clone(), role.clone()))
                        .is_some_and(|sections| {
                            sections.iter().any(|section| {
                                section["id"].as_str().is_some_and(|local| {
                                    submit.section == format!("{alias}::{local}")
                                })
                            })
                        })
            });
            let Some(index) = submit_idx else {
                continue;
            };
            let submit = self.submits.remove(index).expect("reactive submit");
            let Some(plugin) = self.plugins.get(&id).cloned() else {
                self.reject(&submit, "Plugin became unavailable".into(), false);
                continue;
            };
            let control_values = self.current_plugin_controls(&plugin, Some(&submit));
            let (_, activated) =
                strip_plugin_controls(&plugin.alias, &self.values, Some(submit.activated.as_str()));
            let params = ReactiveControlsParams {
                session_id: self.session_str_id.clone(),
                reactive_id,
                layout_id: self.active_layout(),
                coord_revision: self.current_coord_revision,
                control_values,
                activated,
                sources: self.current_sources(),
            };
            match self.supervisor.call_with_wake(
                &id,
                REACTIVE_CONTROLS,
                &params,
                CallOptions {
                    timeout: JOB_TIMEOUT,
                    ..Default::default()
                },
                Some(self.wake.clone()),
            ) {
                Ok(call) => {
                    if let Some(state) = self.reactive_sessions.get_mut(&id) {
                        state.controls_call = Some((call, submit));
                    }
                }
                Err(error) => {
                    self.reject(&submit, error.to_string(), false);
                }
            }
        }

        // 4. Poll asynchronous `layout.unproject` calls (never blocking supervisor or session!).
        let mut completed_unprojects = Vec::new();
        let mut idx = 0;
        while idx < self.pending_unprojects.len() {
            if let Some(reply) = self.pending_unprojects[idx]
                .call
                .try_result::<LayoutUnprojectResult>()
            {
                let entry = self.pending_unprojects.swap_remove(idx);
                completed_unprojects.push((entry, reply));
            } else {
                idx += 1;
            }
        }
        for (entry, reply) in completed_unprojects {
            match entry.target {
                UnprojectTarget::HostRpc {
                    plugin_id,
                    worker_gen,
                    rpc_id,
                } => {
                    let response = match reply {
                        Ok(mut result) => {
                            if result.coord_revision != self.current_coord_revision {
                                RpcResponse::err(
                                    rpc_id,
                                    RpcError::new(
                                        RpcError::STALE_COORD_REVISION,
                                        "Coordinate revision changed during unprojection",
                                    ),
                                )
                            } else {
                                self.enrich_unproject_result(
                                    &mut result,
                                    &entry.layout_id,
                                    entry.include_facets,
                                    &entry.facet_keys,
                                    entry.can_catalog_read,
                                );
                                RpcResponse::ok(rpc_id, json!(result))
                            }
                        }
                        Err(Failure::Protocol { code, message }) => {
                            RpcResponse::err(rpc_id, RpcError::new(code, message))
                        }
                        Err(Failure::MethodNotFound(message)) => RpcResponse::err(
                            rpc_id,
                            RpcError::new(RpcError::UNPROJECT_UNSUPPORTED, message),
                        ),
                        Err(other) => RpcResponse::err(
                            rpc_id,
                            RpcError::new(RpcError::INTERNAL_ERROR, other.to_string()),
                        ),
                    };
                    self.supervisor
                        .send_host_rpc_reply(&plugin_id, worker_gen, response);
                }
                UnprojectTarget::ViewportEvent(target) => {
                    let ViewportEventTarget {
                        plugin_id,
                        stream_epoch,
                        layout_id,
                        dispatch,
                        speed,
                        active,
                        nearest_point_key,
                        nearest_distance_cube,
                    } = *target;
                    match reply {
                        Ok(mut result) => {
                            if self.dwell_gate.should_deliver_after_unproject(
                                &plugin_id,
                                dispatch.trigger,
                                stream_epoch,
                                &result,
                            ) {
                                self.enrich_unproject_result(
                                    &mut result,
                                    &entry.layout_id,
                                    entry.include_facets,
                                    &entry.facet_keys,
                                    entry.can_catalog_read,
                                );
                                let sent = self.send_viewport_event(
                                    &dispatch,
                                    stream_epoch,
                                    result.coord_revision,
                                    &layout_id,
                                    speed,
                                    active,
                                    nearest_point_key,
                                    nearest_distance_cube,
                                    Some(result),
                                    None,
                                    true,
                                );
                                if !sent {
                                    self.dwell_gate.mark_completed(&plugin_id);
                                }
                            } else {
                                self.dwell_gate.mark_completed(&plugin_id);
                            }
                        }
                        Err(error) => {
                            let sent = if dispatch.trigger == ViewportTrigger::Manual
                                && entry.coord_revision == self.current_coord_revision
                                && stream_epoch == self.current_stream_epoch
                            {
                                self.send_viewport_event(
                                    &dispatch,
                                    stream_epoch,
                                    entry.coord_revision,
                                    &layout_id,
                                    speed,
                                    active,
                                    nearest_point_key,
                                    nearest_distance_cube,
                                    None,
                                    Some(error.to_string()),
                                    true,
                                )
                            } else {
                                false
                            };
                            if !sent {
                                self.dwell_gate.mark_completed(&plugin_id);
                            }
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn upsert_session_points(
        &mut self,
        plugin_id: &str,
        plugin_alias: &str,
        plugin_data_dir: &Path,
        params: SessionPointsUpsertParams,
    ) -> std::result::Result<SessionPointsUpsertResult, (i64, String)> {
        let fallback_origin = self
            .source_specs
            .values()
            .find_map(|(origin, entry)| (entry.plugin_id == LOCAL_FS).then(|| origin.clone()))
            .unwrap_or_else(|| Origin {
                order: usize::MAX - 1,
                plugin_id: LOCAL_FS.into(),
                alias: LOCAL_FS.into(),
            });
        let source_specs = &self.source_specs;
        match self.catalog.upsert_reactive_points_with_origin_resolver(
            plugin_id,
            plugin_alias,
            Some(plugin_data_dir),
            &|canonical_path| {
                resolve_local_origin(source_specs, canonical_path)
                    .unwrap_or_else(|| fallback_origin.clone())
            },
            &self.extensions,
            self.current_coord_revision,
            params.coord_revision,
            &params.points,
            Instant::now(),
        ) {
            Ok(outcome) => {
                self.reactive_scene_dirty = true;
                if !outcome.promoted_ids.is_empty() {
                    let now = Instant::now();
                    let changes = self
                        .facet_layout_changes
                        .get_or_insert_with(|| LayoutChanges {
                            ids: BTreeSet::new(),
                            due: now,
                            delay: PENDING_RETRY_DELAY,
                        });
                    changes.due = now;
                    changes.ids.extend(outcome.promoted_ids);
                }
                Ok(SessionPointsUpsertResult {
                    accepted: outcome.accepted,
                })
            }
            Err(error) => Err((error.rpc_code(), error.message().to_owned())),
        }
    }

    pub(crate) fn remove_session_points(
        &mut self,
        plugin_id: &str,
        params: SessionPointsRemoveParams,
    ) -> SessionPointsRemoveResult {
        let removed = self
            .catalog
            .remove_reactive_points(plugin_id, &params.local_ids);
        if !removed.is_empty() {
            self.reactive_scene_dirty = true;
        }
        SessionPointsRemoveResult { removed }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        for entry in self.pending_unprojects.drain(..) {
            if let UnprojectTarget::HostRpc {
                plugin_id,
                worker_gen,
                rpc_id,
            } = entry.target
            {
                self.supervisor.send_host_rpc_reply(
                    &plugin_id,
                    worker_gen,
                    RpcResponse::err(rpc_id, RpcError::new(RpcError::CANCELLED, "Session closed")),
                );
            }
        }
        for (plugin_id, state) in &self.reactive_sessions {
            let _ = self.supervisor.notify(
                plugin_id,
                REACTIVE_SESSION_CLOSE,
                &ReactiveSessionCloseParams {
                    session_id: self.session_str_id.clone(),
                    reactive_id: state.reactive_id.clone(),
                    reason: Some("Session closed".into()),
                },
            );
        }
        self.local_watcher = None;
        self.save_cache_sync(Instant::now());
        self.scheduler.remove_session(self.session);
        self.cancelled.store(true, Ordering::Release);
        self.source_read_roots
            .write()
            .expect("source roots")
            .clear();
        self.scan = None;
        self.supervisor.unsubscribe(self.session);
    }
}

fn resolve_local_origin(
    source_specs: &BTreeMap<SourceKey, (Origin, SourceEntry)>,
    canonical_path: &Path,
) -> Option<Origin> {
    source_specs
        .values()
        .filter_map(|(origin, entry)| {
            if entry.plugin_id != LOCAL_FS {
                return None;
            }
            let raw = core_builtin::local_path(&entry.config)?;
            let canonical_root = core_builtin::canonical_local_root(Path::new(raw)).ok()?;
            if canonical_path == canonical_root || canonical_path.starts_with(&canonical_root) {
                Some((canonical_root.components().count(), origin.clone()))
            } else {
                None
            }
        })
        .max_by_key(|(depth, _)| *depth)
        .map(|(_, origin)| origin)
}

fn remap_values<T>(remap: &BTreeMap<u64, u64>, values: BTreeMap<u64, T>) -> BTreeMap<u64, T> {
    values
        .into_iter()
        .filter_map(|(id, value)| Some((*remap.get(&id)?, value)))
        .collect()
}

fn layout_task(id: &str) -> String {
    id.split_once("::").map_or_else(
        || "core:layout".into(),
        |(alias, _)| format!("{alias}:layout"),
    )
}

fn enrich_task(plugin: &Plugin, decl: &EnricherDecl) -> String {
    if plugin.manifest.enrichers.len() == 1 {
        format!("{}:enricher", plugin.alias)
    } else {
        format!("{}:enricher:{}", plugin.alias, decl.id)
    }
}

fn source_progress(
    notices: &mut BTreeMap<(usize, &'static str), Value>,
    origin: &Origin,
    count: usize,
    message: String,
) {
    source_notice(notices, origin, "progress", message);
    notices
        .get_mut(&(origin.order, "progress"))
        .expect("progress recorded")["count"] = json!(count);
}

fn source_notice(
    notices: &mut BTreeMap<(usize, &'static str), Value>,
    origin: &Origin,
    kind: &'static str,
    message: String,
) {
    notices.insert((origin.order, kind), json!({
        "kind": kind, "source": format!("{}:{}", origin.alias, origin.order), "message": message,
    }));
}

fn enricher(plugin: &Plugin, decl: &EnricherDecl) -> Enricher {
    Enricher {
        alias: plugin.alias.to_string(),
        id: decl.id.clone(),
        priority: decl.priority,
    }
}

/// Counts settled and total catalog items for an enricher independent of batch
/// caps, split retries, and viewport distance ordering.
fn enricher_progress(
    catalog: &Catalog,
    plugin: &Plugin,
    decl: &EnricherDecl,
    enricher: &Enricher,
    controls: &ControlValues,
) -> (u64, u64) {
    let mut settled = 0u64;
    let mut total = 0u64;
    for item in catalog.ready_items() {
        total += 1;
        let (gen, _) = input_gens(plugin, decl, enricher, item, controls);
        if item.has_generation(enricher, &gen)
            && !matches!(
                item.output_state(enricher),
                Some(EnricherItemState::Pending)
            )
        {
            settled += 1;
        }
    }
    (settled, total)
}

fn enrich_batch_size(lane: Lane) -> usize {
    if lane == Lane::Gpu {
        GPU_ENRICH_BATCH_SIZE
    } else {
        CPU_ENRICH_BATCH_SIZE
    }
}

fn input_gens(
    plugin: &Plugin,
    decl: &EnricherDecl,
    enricher: &Enricher,
    item: &Item,
    controls: &ControlValues,
) -> (String, String) {
    let facets_map;
    let facets: Vec<_> = if decl.requires_facets.is_empty() {
        Vec::new()
    } else {
        facets_map = item.facets_without(Some(enricher));
        decl.requires_facets
            .iter()
            .map(|key| {
                let revision = if decl.provides.contains(key) {
                    0
                } else {
                    item.facet_revision(key)
                };
                (key, facets_map.get(key), revision)
            })
            .collect()
    };
    let selected = match item.select(&decl.accepts, enricher) {
        SelectorMatch::Direct(index) | SelectorMatch::NeedsFetch(index) => item
            .representations()
            .get(index)
            .map(|(_, _, repr)| (*repr).clone()),
        SelectorMatch::None => None,
    };
    let upstream = (facets, selected);
    (
        generation(
            plugin.worker_gen,
            plugin.config_rev,
            controls,
            &upstream,
            item.item_rev,
        ),
        generation(0, plugin.config_rev, controls, &upstream, item.item_rev),
    )
}

fn poison_state() -> EnricherItemState {
    EnricherItemState::Failed {
        reason: "plugin crashed on this item".into(),
    }
}

fn failure_output(id: u64, fence: &Fence, state: EnricherItemState) -> EnrichItemOutput {
    EnrichItemOutput {
        item_id: id,
        request_id: fence.request_id,
        gen: fence.gen.clone(),
        attributes: BTreeMap::new(),
        scores: BTreeMap::new(),
        representations: Vec::new(),
        state: Some(state),
        background_pending: false,
    }
}

/// Normalize saved `grid_order` while preserving `tight_neighbors` even when `even_grid` is off.
fn saved_grid_order(plugin: &Plugin, controls: &ControlValues) -> Option<ControlValue> {
    if matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "embeddings") {
        let order = if controls
            .get("grid_order")
            .is_some_and(|value| value.as_text() == "tight_neighbors")
        {
            "tight_neighbors"
        } else {
            "projection"
        };
        Some(ControlValue::Text(order.into()))
    } else {
        None
    }
}

/// Normalize effective `grid_order` for layout cache keys without changing the saved order.
fn canonical_grid_order(plugin: &Plugin, controls: &mut ControlValues) {
    if matches!(&plugin.id, CanonicalPluginId::Builtin(name) if name == "embeddings") {
        let tight = controls.get("even_grid").is_none_or(ControlValue::as_bool)
            && controls
                .get("grid_order")
                .is_some_and(|value| value.as_text() == "tight_neighbors");
        let order = if tight {
            "tight_neighbors"
        } else {
            "projection"
        };
        controls.insert("grid_order".into(), ControlValue::Text(order.into()));
    }
}

fn layout_facets_revision(
    columns: &[FacetColumn],
    attachments: &Attachments,
    inputs: Option<&LayoutFacetInputs>,
    controls: &ControlValues,
    place_score_channel: Option<&str>,
) -> String {
    let selected = match inputs {
        Some(LayoutFacetInputs::Axes {
            controls: axes,
            dependencies,
        }) => {
            let mut selected = BTreeSet::new();
            for axis in axes
                .iter()
                .filter_map(|id| controls.get(id))
                .filter_map(|value| match value {
                    ControlValue::Text(key) => Some(key.as_str()),
                    _ => None,
                })
                .chain(place_score_channel)
            {
                selected.insert(axis);
                if let Some(keys) = dependencies.get(axis) {
                    selected.extend(keys.iter().map(String::as_str));
                }
            }
            Some(selected)
        }
        _ => None,
    };
    let mut hash = Sha256::new();
    for column in columns {
        let (key, name, attachment_id, numeric) = match column {
            FacetColumn::NumericF32 {
                key,
                display_name,
                attachment_id,
                ..
            }
            | FacetColumn::NumericF64 {
                key,
                display_name,
                attachment_id,
                ..
            } => (key, display_name, Some(*attachment_id), true),
            FacetColumn::Categorical {
                key,
                display_name,
                codes_attachment_id,
                ..
            } => (key, display_name, Some(*codes_attachment_id), false),
            FacetColumn::CategoricalInline {
                key, display_name, ..
            } => (key, display_name, None, false),
        };
        hash.update(serde_json::to_vec(&(key, name, numeric)).expect("serializable column header"));
        if selected.as_ref().is_none_or(|axes| {
            axes.contains(key.as_str())
                || axes.iter().any(|axis| {
                    axis.strip_prefix("std.url_")
                        .or_else(|| axis.strip_prefix("url-catalog."))
                        .is_some_and(|suffix| {
                            key.rsplit_once('.').is_some_and(|(_, name)| name == suffix)
                        })
                })
        }) {
            hash.update(serde_json::to_vec(column).expect("serializable column"));
            if let Some(id) = attachment_id {
                hash.update(Sha256::digest(&attachments[id as usize].1));
            }
        }
    }
    hex::encode(hash.finalize())
}

fn signature(value: &impl Serialize) -> String {
    hex::encode(Sha256::digest(
        serde_json::to_vec(value).expect("serializable request inputs"),
    ))
}

fn valid_value(widget: &ControlWidget, value: &ControlValue) -> bool {
    match (widget, value) {
        (
            ControlWidget::Select { options, .. } | ControlWidget::Segmented { options, .. },
            ControlValue::Text(value),
        ) => options.iter().any(|option| option.value == *value),
        (
            ControlWidget::Slider {
                minimum, maximum, ..
            },
            ControlValue::Number(value),
        ) => value.is_finite() && minimum <= value && value <= maximum,
        _ => widget.value().is_some_and(|default| {
            std::mem::discriminant(&default) == std::mem::discriminant(value)
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_plugin_protocol::FacetValue;

    fn drain_probe(pipeline: &mut Pipeline) {
        let deadline = Instant::now() + Duration::from_secs(2);
        pipeline.poll_probe();
        while pipeline.image_probes.is_busy()
            || !pipeline.probe_pending.is_empty()
            || !pipeline.catalog.dirty_probes.is_empty()
            || !pipeline.media_probes.is_empty()
            || !pipeline.probe_media.is_empty()
        {
            assert!(Instant::now() < deadline, "probe did not finish in time");
            thread::sleep(Duration::from_millis(2));
            pipeline.poll_probe();
        }
    }

    const FIXTURE_LAYOUT: &str = "fixture::example";

    /// A temporary directory named by its canonical path, the form the
    /// pipeline keeps its roots in. On Windows the plain temporary path
    /// lacks the `\\?\` prefix, so it never equals such a root.
    struct Scratch {
        _dir: tempfile::TempDir,
        path: PathBuf,
    }
    impl Scratch {
        fn path(&self) -> &Path {
            &self.path
        }
    }
    fn scratch_dir() -> Scratch {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap();
        Scratch { _dir: dir, path }
    }

    /// A pipeline over `count` image files named in grid order, bundled with a
    /// fixture plugin that declares a layout and an enricher.
    fn camera_fixture(
        scratch: &Path,
        count: usize,
        limit: usize,
        controls: ControlValues,
        workers: usize,
    ) -> (Pipeline, Vec<u64>) {
        let media = scratch.join("media");
        let bundled = scratch.join("plugins");
        std::fs::create_dir_all(bundled.join("fixture")).unwrap();
        std::fs::create_dir_all(&media).unwrap();
        std::fs::write(
            bundled.join("fixture").join("spatial-plugin.toml"),
            r#"
schema_version = 1
id = "fixture"
version = "1.0.0"
host_api = "^1"
runtime = "rust"
entry = "fixture"

[[layouts]]
id = "example"
label = "Example"

[[enrichers]]
id = "near"
[[enrichers.accepts]]
mime = ["image/*"]
role = "primary"
"#,
        )
        .unwrap();
        let supervisor = Supervisor::start(&scratch.join("state"), Some(&bundled), &[]).unwrap();
        let mut pipeline = Pipeline::with_scheduler(
            supervisor,
            1,
            scratch.join("cache"),
            ProjectionRequest::new(limit)
                .with_roots(vec![media.to_string_lossy().into_owned()])
                .with_controls(controls, None),
            Identities::default(),
            Scheduler::new(workers),
        );
        let origin = pipeline.source_specs.values().next().unwrap().0.clone();
        let ids = (0..count)
            .map(|index| {
                let path = media.join(format!("{index:03}.png"));
                std::fs::write(&path, b"\x89PNG\r\n\x1a\n").unwrap();
                pipeline.catalog.upsert(
                    &origin,
                    core_builtin::source_item(&path, &BTreeSet::new()).unwrap(),
                )
            })
            .collect();
        (pipeline, ids)
    }

    /// Publishes a fixture layout that puts each item on a line at its `x`.
    fn line_layout(pipeline: &mut Pipeline, points: impl IntoIterator<Item = (u64, f32)>) {
        let points = points
            .into_iter()
            .map(|(id, x)| spatial_plugin_protocol::LayoutPointOutput {
                item_id: id,
                position: [x, 0.0, 0.0],
                metric_position: None,
                group: None,
                coordinate_labels: [None, None, None],
                semantic_target_eligible: false,
                mutable_position: false,
            })
            .collect();
        pipeline.layouts.insert(
            FIXTURE_LAYOUT.into(),
            CachedLayout {
                catalog_id: signature(&pipeline.entries),
                cache_key: String::new(),
                projection_seq: 0,
                result: LayoutProjectResult {
                    frame_id: "line".into(),
                    points,
                    ..Default::default()
                },
            },
        );
        pipeline.layouts_rev += 1;
    }

    fn on_line(ids: &[u64], x: impl Fn(usize) -> f32) -> Vec<(u64, f32)> {
        ids.iter()
            .enumerate()
            .map(|(index, id)| (*id, x(index)))
            .collect()
    }

    fn fixture_layout() -> ControlValues {
        ControlValues::from([(LAYOUT.into(), ControlValue::Text(FIXTURE_LAYOUT.into()))])
    }

    /// Publishes the current scene as a stream would, advancing the
    /// revision when its frame changed, and returns that revision.
    fn publish(pipeline: &mut Pipeline) -> u64 {
        let scene = pipeline.cached_scene().unwrap();
        let revision = match &pipeline.published_frame {
            Some((published, revision)) if *published == scene.coordinate_frame => *revision,
            Some((_, revision)) => revision + 1,
            None => 1,
        };
        pipeline.frame_published(&scene, revision);
        revision
    }

    /// Reports the camera in the published frame of the current scene.
    fn report(pipeline: &mut Pipeline, position: [f32; 3], around_camera: bool) {
        let revision = publish(pipeline);
        pipeline.viewport(revision, position, None, around_camera);
    }

    fn mark_probed(pipeline: &mut Pipeline, ids: &[u64]) {
        for id in ids {
            let rev = pipeline.catalog.item(*id).unwrap().primary_rev;
            pipeline.probed.insert(*id, rev);
        }
        pipeline.catalog.dirty_probes.clear();
    }

    fn enricher_key(pipeline: &Pipeline) -> (Plugin, EnricherDecl, (String, Enricher)) {
        let plugin = pipeline
            .plugins
            .values()
            .find(|plugin| !plugin.manifest.enrichers.is_empty())
            .unwrap()
            .clone();
        let decl = plugin.manifest.enrichers[0].clone();
        let key = (plugin.id.to_string(), enricher(&plugin, &decl));
        (plugin, decl, key)
    }

    fn dispatched(pipeline: &Pipeline, key: &(String, Enricher)) -> BTreeSet<u64> {
        pipeline.enrichment[key].fences.keys().copied().collect()
    }

    fn page_ids(pipeline: &Pipeline) -> BTreeSet<u64> {
        let scene = pipeline.cached_scene().unwrap();
        scene
            .page
            .points
            .iter()
            .map(|point| point.image_id as u64)
            .collect()
    }

    #[test]
    fn an_unpublished_frame_leaves_the_camera_page_alone() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 24, 6, ControlValues::new(), 4);
        // Twelve grid columns: item 23 sits at the end of the second row.
        report(&mut pipeline, [13.2, 1.2, 0.0], false);
        let paged: BTreeSet<_> = [23, 22, 21, 11, 10, 9].map(|index| ids[index]).into();
        assert_eq!(page_ids(&pipeline), paged);
        let frame = pipeline.cached_scene().unwrap().coordinate_frame.clone();

        // A rejected submit renders its reply from a six-column scene that the
        // stream never publishes.
        let columns = |count: f64| {
            (
                core_builtin::COLUMNS.to_owned(),
                ControlValue::Number(count),
            )
        };
        pipeline.values.extend([columns(6.0)]);
        assert_ne!(pipeline.cached_scene().unwrap().coordinate_frame, frame);
        assert_eq!(page_ids(&pipeline), ids[..6].iter().copied().collect());
        assert_eq!(pipeline.page.borrow().ids, paged);
        pipeline.values.extend([columns(12.0)]);
        assert_eq!(pipeline.cached_scene().unwrap().coordinate_frame, frame);

        assert_eq!(page_ids(&pipeline), paged);
        assert_eq!(publish(&mut pipeline), 1);
        assert!(pipeline.current_camera().is_some());
    }

    #[test]
    fn publishing_a_new_frame_adopts_its_resident_page_for_pinning() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 24, 6, ControlValues::new(), 4);
        assert_eq!(publish(&mut pipeline), 1);
        pipeline
            .values
            .insert(core_builtin::COLUMNS.to_owned(), ControlValue::Number(6.0));
        let rev2 = publish(&mut pipeline);
        assert_eq!(rev2, 2);
        let pinned_id = ids[5];
        assert!(page_ids(&pipeline).contains(&pinned_id));
        let pinned_key = pipeline.catalog.item(pinned_id).unwrap().key.to_string();
        pipeline.viewport(rev2, [6.0, 3.6, 0.0], Some(&pinned_key), false);
        assert!(
            page_ids(&pipeline).contains(&pinned_id),
            "first viewport report in new revision evicted pinned resident {pinned_id}"
        );
    }

    #[test]
    fn later_slice_cannot_override_earlier_placement_dock_or_exclusion() {
        let (result, _) = read_slices(slices(4), |params| match params.offset {
            0 => LayoutProjectResult {
                frame_id: "rows".into(),
                points: line_points([0, 3, 4, 5].into_iter()),
                unmapped_reasons: BTreeMap::from([(1, "missing facet".into())]),
                excluded_ids: BTreeSet::from([2]),
                ..Default::default()
            },
            _ => LayoutProjectResult {
                frame_id: "rows".into(),
                points: line_points([1, 2, 6].into_iter()),
                unmapped_reasons: BTreeMap::from([
                    (0, "late dock".into()),
                    (1, "other reason".into()),
                    (2, "dock after exclude".into()),
                ]),
                excluded_ids: BTreeSet::from([0, 1]),
                ..Default::default()
            },
        })
        .unwrap();
        let placed: Vec<u64> = result.points.iter().map(|point| point.item_id).collect();
        assert_eq!(placed, [0, 3, 4, 5, 6]);
        assert_eq!(
            result.unmapped_reasons,
            BTreeMap::from([(1, "missing facet".into())])
        );
        assert_eq!(result.excluded_ids, BTreeSet::from([2]));
    }

    #[test]
    fn full_slice_of_previously_excluded_points_continues_paging() {
        let (result, offsets) = read_slices(slices(4), |params| match params.offset {
            0 => LayoutProjectResult {
                frame_id: "rows".into(),
                points: line_points([0, 1, 2, 3].into_iter()),
                unmapped_reasons: BTreeMap::from([(4, "docked".into()), (5, "docked".into())]),
                excluded_ids: BTreeSet::from([6, 7]),
                ..Default::default()
            },
            4 => LayoutProjectResult {
                frame_id: "rows".into(),
                points: line_points([4, 5, 6, 7].into_iter()),
                ..Default::default()
            },
            8 => LayoutProjectResult {
                frame_id: "rows".into(),
                points: line_points([8].into_iter()),
                ..Default::default()
            },
            other => panic!("unexpected offset {other}"),
        })
        .unwrap();
        let placed: Vec<u64> = result.points.iter().map(|point| point.item_id).collect();
        assert_eq!(offsets, 3);
        assert_eq!(placed, [0, 1, 2, 3, 8]);
        assert_eq!(
            result.unmapped_reasons,
            BTreeMap::from([(4, "docked".into()), (5, "docked".into())])
        );
        assert_eq!(result.excluded_ids, BTreeSet::from([6, 7]));
    }

    #[test]
    fn camera_requests_probe_off_page_items_nearest_the_camera_first() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 40, 4, ControlValues::new(), 4);
        assert_eq!(pipeline.cached_scene().unwrap().page.points.len(), 4);
        let positions = pipeline.positions.borrow().clone();
        assert!(ids.iter().all(|id| positions.contains_key(id)));
        let camera = positions[&ids[39]];
        report(&mut pipeline, camera, false);
        // The queue was ranked for this camera before the positions were known.
        pipeline.probe_order = Some((
            pipeline.catalog.source_revision,
            pipeline.positions_rev.get(),
            camera,
        ));
        report(&mut pipeline, camera, true);
        pipeline.poll_probe();

        let column = pipeline.image_probes.active_column_ids();
        assert_eq!(column.len(), 40);
        assert_eq!(column.first(), Some(&ids[39]));
        let distances: Vec<f32> = column
            .iter()
            .map(|id| squared_distance(positions[id], camera))
            .collect();
        assert!(distances.windows(2).all(|pair| pair[0] <= pair[1] + 1e-4));
    }

    #[test]
    fn probe_ranking_follows_new_positions_in_the_same_frame() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 10, 4, fixture_layout(), 1);
        line_layout(&mut pipeline, on_line(&ids, |index| index as f32));
        let frame = pipeline.cached_scene().unwrap().coordinate_frame.clone();
        report(&mut pipeline, [9.0, 0.0, 0.0], false);
        // Hold the only CPU slot so ranking happens without starting probes.
        let _busy = pipeline
            .scheduler
            .try_permit(1, "test:busy", "Busy", Lane::Cpu, 0)
            .unwrap();
        pipeline.poll_probe();
        assert_eq!(pipeline.catalog.dirty_probes.front(), Some(&ids[9]));

        line_layout(&mut pipeline, on_line(&ids, |index| 9.0 - index as f32));
        assert_eq!(pipeline.cached_scene().unwrap().coordinate_frame, frame);
        pipeline.poll_probe();
        assert_eq!(pipeline.catalog.dirty_probes.front(), Some(&ids[0]));
    }

    #[test]
    fn a_camera_request_waits_for_a_permit_before_it_is_served() {
        let scratch = scratch_dir();
        let total = CPU_ENRICH_BATCH_SIZE + 24;
        let (mut pipeline, ids) = camera_fixture(scratch.path(), total, 4, fixture_layout(), 1);
        line_layout(&mut pipeline, on_line(&ids, |index| index as f32));
        mark_probed(&mut pipeline, &ids);
        let (plugin, decl, key) = enricher_key(&pipeline);
        // Without the camera request, the queued split batch would go first.
        let far = vec![ids[0], ids[1]];
        pipeline
            .retry_batches
            .insert(key.clone(), VecDeque::from([far.clone()]));
        report(&mut pipeline, [(total - 1) as f32, 0.0, 0.0], true);

        // An older CPU request wins the permit after planning succeeds.
        let busy = pipeline
            .scheduler
            .try_permit(1, "test:busy", "Busy", Lane::Cpu, 0)
            .unwrap();
        assert!(pipeline
            .scheduler
            .try_permit(1, "test:waiting", "Waiting", Lane::Cpu, 0)
            .is_none());
        drop(busy);
        pipeline.start_enrichment(&plugin, &decl);
        assert!(!pipeline.enrichment.contains_key(&key));
        assert!(!pipeline.camera_planned.contains_key(&key));

        pipeline
            .scheduler
            .control(1, "test:waiting", spatial_api::TaskControlAction::Pause);
        pipeline.start_enrichment(&plugin, &decl);
        assert_eq!(
            dispatched(&pipeline, &key),
            ids[total - CPU_ENRICH_BATCH_SIZE..]
                .iter()
                .copied()
                .collect()
        );
        assert!(pipeline.camera_planned.contains_key(&key));
        assert_eq!(pipeline.retry_batches[&key], VecDeque::from([far]));
    }

    #[test]
    fn camera_requests_rank_split_retries_without_merging_them() {
        let scratch = scratch_dir();
        let total = CPU_ENRICH_BATCH_SIZE + 24;
        let (mut pipeline, ids) = camera_fixture(scratch.path(), total, 4, fixture_layout(), 4);
        line_layout(&mut pipeline, on_line(&ids, |index| index as f32));
        mark_probed(&mut pipeline, &ids);
        let (plugin, decl, key) = enricher_key(&pipeline);
        let far = vec![ids[0], ids[1]];
        let near = vec![ids[total - 10], ids[total - 1]];
        pipeline
            .retry_batches
            .insert(key.clone(), VecDeque::from([far.clone(), near.clone()]));

        // The nearest split batch beats fresh items and is sent intact.
        report(&mut pipeline, [(total - 1) as f32, 0.0, 0.0], true);
        pipeline.start_enrichment(&plugin, &decl);
        assert_eq!(dispatched(&pipeline, &key), near.iter().copied().collect());
        assert_eq!(pipeline.retry_batches[&key], VecDeque::from([far.clone()]));
        pipeline.enrichment.clear();

        // A nearer fresh item goes first, and the fresh batch leaves every
        // split item, however near, in its own batch.
        let mid = total / 2;
        let mixed = vec![ids[mid - 1], ids[2]];
        pipeline
            .retry_batches
            .insert(key.clone(), VecDeque::from([far.clone(), mixed.clone()]));
        report(&mut pipeline, [mid as f32, 0.0, 0.0], true);
        pipeline.start_enrichment(&plugin, &decl);
        let sent = dispatched(&pipeline, &key);
        assert_eq!(sent.len(), CPU_ENRICH_BATCH_SIZE);
        assert!(sent.contains(&ids[mid]));
        assert!(sent
            .iter()
            .all(|id| !far.contains(id) && !mixed.contains(id)));
        assert_eq!(pipeline.retry_batches[&key], VecDeque::from([far, mixed]));
    }

    #[test]
    fn camera_ranking_skips_items_the_batch_would_not_send() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 40, 4, fixture_layout(), 4);
        let origin = pipeline.source_specs.values().next().unwrap().0.clone();
        let video = scratch.path().join("media").join("clip.mp4");
        std::fs::write(&video, b"video").unwrap();
        let clip = pipeline.catalog.upsert(
            &origin,
            core_builtin::source_item(&video, &BTreeSet::new()).unwrap(),
        );
        let mut points = on_line(&ids, |index| index as f32);
        points.push((clip, 20.4));
        line_layout(&mut pipeline, points);
        mark_probed(&mut pipeline, &ids);
        mark_probed(&mut pipeline, &[clip]);
        let (plugin, decl, key) = enricher_key(&pipeline);
        let split = vec![ids[20]];
        pipeline
            .retry_batches
            .insert(key.clone(), VecDeque::from([split.clone()]));

        // The image-only enricher cannot take the video under the camera, so
        // the split item one step away goes before farther fresh images.
        report(&mut pipeline, [20.4, 0.0, 0.0], true);
        pipeline.start_enrichment(&plugin, &decl);
        assert_eq!(dispatched(&pipeline, &key), split.iter().copied().collect());
        assert!(pipeline.retry_batches[&key].is_empty());
    }

    fn slices(limit: usize) -> LayoutSlices {
        LayoutSlices {
            plugin_id: "fixture".into(),
            params: LayoutProjectParams {
                layout_id: "line".into(),
                item_ids: Vec::new(),
                catalog_id: String::new(),
                session: 1,
                projection_seq: 0,
                catalog_complete: true,
                enrichment_settled: true,
                source_warnings: BTreeMap::new(),
                facet_columns: Vec::new(),
                control_values: ControlValues::new(),
                activated: None,
                offset: 0,
                limit,
                place_score_channel: None,
            },
            attachments: Vec::new(),
            merged: None,
            seen: BTreeSet::new(),
            decided: BTreeSet::new(),
            restarted: false,
            timeouts: 0,
        }
    }

    /// Reads every slice from `layout`, failing if the read does not end.
    fn read_slices(
        slices: LayoutSlices,
        layout: impl Fn(&LayoutProjectParams) -> LayoutProjectResult,
    ) -> Result<(LayoutProjectResult, usize)> {
        try_read_slices(slices, |params| Ok(layout(params)))
    }

    fn try_read_slices(
        mut slices: LayoutSlices,
        layout: impl Fn(&LayoutProjectParams) -> std::result::Result<LayoutProjectResult, Failure>,
    ) -> Result<(LayoutProjectResult, usize)> {
        for calls in 1..=64 {
            if let Some(result) = slices.reply(layout(&slices.params))? {
                return Ok((result, calls));
            }
        }
        panic!("layout slices did not end");
    }

    fn line_points(
        ids: impl Iterator<Item = u64>,
    ) -> Vec<spatial_plugin_protocol::LayoutPointOutput> {
        ids.map(|id| spatial_plugin_protocol::LayoutPointOutput {
            item_id: id,
            position: [id as f32, 0.0, 0.0],
            metric_position: None,
            group: None,
            coordinate_labels: [None, None, None],
            semantic_target_eligible: false,
            mutable_position: false,
        })
        .collect()
    }

    #[test]
    fn layout_slices_keep_every_item_behind_a_synthetic_marker() {
        for count in [0_u64, 1, 3, 4, 7, 8, 9, 10] {
            // Like a search layout: a marker leads the first slice and offsets
            // count it, so each slice holds one fewer item than its limit.
            let (result, _) = read_slices(slices(4), |params| {
                let marker = usize::from(params.offset == 0 && params.limit > 0);
                LayoutProjectResult {
                    frame_id: "search".into(),
                    synthetic_points: (marker == 1)
                        .then(|| {
                            serde_json::from_value(json!({
                                "image_id": 0, "point_key": "__query", "path": "",
                                "position": [0.0, 0.0, 0.0], "media_type": "image",
                                "coordinate_labels": [null, null, null],
                            }))
                            .unwrap()
                        })
                        .into_iter()
                        .collect(),
                    points: line_points(
                        (0..count)
                            .skip(params.offset.saturating_sub(1))
                            .take(params.limit - marker),
                    ),
                    ..Default::default()
                }
            })
            .unwrap();
            let placed: Vec<_> = result.points.iter().map(|point| point.item_id).collect();
            assert_eq!(placed, (0..count).collect::<Vec<_>>(), "{count} items");
            assert_eq!(result.synthetic_points.len(), 1);
        }
    }

    #[test]
    fn layout_slices_read_past_the_page_cap_and_stop_when_offset_is_ignored() {
        let (result, calls) = read_slices(slices(4), |params| LayoutProjectResult {
            frame_id: "rows".into(),
            points: line_points((0..10).skip(params.offset).take(params.limit)),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(result.points.len(), 10);
        assert_eq!(calls, 3);

        let (result, calls) = read_slices(slices(4), |params| LayoutProjectResult {
            frame_id: "rows".into(),
            points: line_points((0..10).take(params.limit)),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(result.points.len(), 4);
        assert_eq!(calls, 2);
    }

    #[test]
    fn timed_out_slices_halve_and_keep_the_smaller_size() {
        // Replies above 512 points exceed the frame limit and time out.
        let limits = RefCell::new(Vec::new());
        let (result, calls) = try_read_slices(slices(2048), |params| {
            limits.borrow_mut().push(params.limit);
            if params.limit > 512 {
                return Err(Failure::TimedOut);
            }
            Ok(LayoutProjectResult {
                frame_id: "rows".into(),
                points: line_points((0..2000).skip(params.offset).take(params.limit)),
                ..Default::default()
            })
        })
        .unwrap();
        let placed: Vec<_> = result.points.iter().map(|point| point.item_id).collect();
        assert_eq!(placed, (0..2000).collect::<Vec<_>>());
        assert_eq!(*limits.borrow(), [2048, 1024, 512, 512, 512, 512]);
        assert_eq!(calls, 6);
    }

    #[test]
    fn timed_out_slices_fail_once_the_retries_run_out() {
        let limits = RefCell::new(Vec::new());
        let error = try_read_slices(slices(LAYOUT_SLICE), |params| {
            limits.borrow_mut().push(params.limit);
            Err(Failure::TimedOut)
        })
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<Failure>(),
            Some(Failure::TimedOut)
        ));
        assert_eq!(
            *limits.borrow(),
            [4096, 2048, 1024, 512, MIN_TIMED_OUT_SLICE]
        );

        // Other failures are not retried.
        let error = try_read_slices(slices(LAYOUT_SLICE), |_| {
            Err(Failure::Rejected("Layout rejected".into()))
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "Layout rejected");
    }

    #[test]
    fn oversized_slices_shrink_quickly_and_further_than_timeouts() {
        // A plugin that reports replies over 20 points as too large.
        let limits = RefCell::new(Vec::new());
        let (result, calls) = try_read_slices(slices(LAYOUT_SLICE), |params| {
            limits.borrow_mut().push(params.limit);
            if params.limit > 20 {
                return Err(Failure::ResponseTooLarge("too large".into()));
            }
            Ok(LayoutProjectResult {
                frame_id: "rows".into(),
                points: line_points((0..40).skip(params.offset).take(params.limit)),
                ..Default::default()
            })
        })
        .unwrap();
        let placed: Vec<_> = result.points.iter().map(|point| point.item_id).collect();
        assert_eq!(placed, (0..40).collect::<Vec<_>>());
        assert_eq!(
            *limits.borrow(),
            [4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 16, 16]
        );
        assert_eq!(calls, 11);

        let error = try_read_slices(slices(LAYOUT_SLICE), |_| {
            Err(Failure::ResponseTooLarge("too large".into()))
        })
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<Failure>(),
            Some(Failure::ResponseTooLarge(_))
        ));
    }

    fn priority(
        ids: impl IntoIterator<Item = u64>,
        score: f32,
    ) -> spatial_plugin_protocol::LayoutScores {
        spatial_plugin_protocol::LayoutScores {
            label: "Priority".into(),
            values: ids
                .into_iter()
                .map(|id| {
                    let score = spatial_plugin_protocol::LayoutScore {
                        score,
                        detail: None,
                    };
                    (id, score)
                })
                .collect(),
            places: false,
            filters: false,
        }
    }

    #[test]
    fn slices_with_conflicting_score_channels_fail_the_layout() {
        let changes: [fn(&mut spatial_plugin_protocol::LayoutScores); 3] = [
            |scores| scores.label = "Similarity".into(),
            |scores| scores.places = true,
            |scores| scores.filters = true,
        ];
        for change in changes {
            let error = read_slices(slices(4), |params| {
                let mut scores = priority(params.offset as u64..params.offset as u64 + 4, 1.0);
                if params.offset > 0 {
                    change(&mut scores);
                }
                LayoutProjectResult {
                    frame_id: "rows".into(),
                    points: line_points((0..10).skip(params.offset).take(params.limit)),
                    scores: Some(scores),
                    ..Default::default()
                }
            })
            .unwrap_err();
            assert!(error.to_string().contains("score channel"));
        }
    }

    #[test]
    fn a_repeated_item_keeps_its_first_slice_score() {
        // Each slice scores every item so far, with the slice's own value.
        let (result, _) = read_slices(slices(4), |params| LayoutProjectResult {
            frame_id: "rows".into(),
            points: line_points((0..10).skip(params.offset).take(params.limit)),
            scores: Some(priority(
                0..(params.offset as u64 + 4).min(10),
                params.offset as f32,
            )),
            ..Default::default()
        })
        .unwrap();
        let scores = result.scores.unwrap();
        let firsts: Vec<_> = (0..10).map(|id| scores.values[&id].score).collect();
        assert_eq!(firsts, [0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 4.0, 8.0, 8.0]);
    }

    #[test]
    fn a_score_channel_first_sent_on_a_later_slice_is_kept() {
        let scores = |ids: std::ops::Range<u64>| spatial_plugin_protocol::LayoutScores {
            label: "Priority".into(),
            values: ids
                .map(|id| {
                    let score = spatial_plugin_protocol::LayoutScore {
                        score: id as f32,
                        detail: None,
                    };
                    (id, score)
                })
                .collect(),
            places: false,
            filters: false,
        };
        let (result, calls) = read_slices(slices(4), |params| LayoutProjectResult {
            frame_id: "rows".into(),
            points: line_points((0..10).skip(params.offset).take(params.limit)),
            scores: match params.offset {
                0 => None,
                4 => Some(scores(4..8)),
                _ => Some(scores(8..10)),
            },
            ..Default::default()
        })
        .unwrap();
        assert_eq!(calls, 3);
        let scores = result.scores.unwrap();
        assert_eq!(scores.label, "Priority");
        assert_eq!(
            scores.values.keys().copied().collect::<Vec<_>>(),
            (4..10).collect::<Vec<_>>()
        );
    }

    #[test]
    fn layout_slices_restart_once_when_the_frame_changes() {
        let frames = RefCell::new(vec!["b", "b", "b", "a"]);
        let (result, calls) = read_slices(slices(4), |params| LayoutProjectResult {
            frame_id: frames.borrow_mut().pop().unwrap().into(),
            points: line_points((0..6).skip(params.offset).take(params.limit)),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(result.frame_id, "b");
        assert_eq!(result.points.len(), 6);
        assert_eq!(calls, 4);

        let frames = RefCell::new(vec!["c", "b", "b", "a"]);
        let error = read_slices(slices(4), |params| LayoutProjectResult {
            frame_id: frames.borrow_mut().pop().unwrap().into(),
            points: line_points((0..12).skip(params.offset).take(params.limit)),
            ..Default::default()
        })
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("changed while it was being read"));
    }

    #[test]
    fn warm_start_restores_layout_ids_and_probes_then_reconciles_changed_files() {
        let scratch = scratch_dir();
        let media = scratch.path().join("media");
        let bundled = scratch.path().join("plugins");
        let plugin = bundled.join("fixture");
        std::fs::create_dir_all(&plugin).unwrap();
        std::fs::create_dir(&media).unwrap();
        std::fs::write(
            plugin.join("spatial-plugin.toml"),
            r#"
schema_version = 1
id = "fixture"
version = "1.0.0"
host_api = "^1"
runtime = "rust"
entry = "fixture"

[[layouts]]
id = "example"
label = "Example"
"#,
        )
        .unwrap();
        let cache = scratch.path().join("cache");
        let state = scratch.path().join("state");
        let layout = "fixture::example";
        let request = ProjectionRequest::new(10)
            .with_roots(vec![media.to_string_lossy().into_owned()])
            .with_controls(
                ControlValues::from([(LAYOUT.into(), ControlValue::Text(layout.into()))]),
                None,
            );
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x02\x00\x00\x00\x03\x08\x02\x00\x00\x00\x00\x00\x00\x00";
        let keep = media.join("keep.png");
        let change = media.join("change.png");
        let delete = media.join("delete.png");
        for path in [&keep, &change, &delete] {
            std::fs::write(path, png).unwrap();
        }
        let first_supervisor = Supervisor::start(&state, Some(&bundled), &[]).unwrap();
        let mut first = Pipeline::new(
            first_supervisor,
            1,
            cache.clone(),
            request.clone(),
            Identities::default(),
        );
        let origin = first.source_specs.values().next().unwrap().0.clone();
        let before: Vec<_> = [&keep, &change, &delete]
            .into_iter()
            .map(|path| {
                first.catalog.upsert(
                    &origin,
                    core_builtin::source_item(path, &BTreeSet::new()).unwrap(),
                )
            })
            .collect();
        drain_probe(&mut first);
        let (plugin, decl) = first.layout_plugin(layout).unwrap();
        let key = first.layout_cache_key(plugin, layout, None, &first.bindings(), decl.score_axis);
        first.persisted_layouts.push_front(CachedProjection {
            id: layout.into(),
            request_key: key,
            result: LayoutProjectResult {
                frame_id: "cached".into(),
                points: before
                    .iter()
                    .map(|id| spatial_plugin_protocol::LayoutPointOutput {
                        item_id: *id,
                        position: [41.0, 0.0, 0.0],
                        metric_position: None,
                        group: None,
                        coordinate_labels: [None, None, None],
                        semantic_target_eligible: false,
                        mutable_position: false,
                    })
                    .collect(),
                ..Default::default()
            },
        });
        first.cache_rev += 1;
        first.save_cache(Instant::now(), false);
        assert!(
            !cache.exists(),
            "a dirty catalog is saved on the time budget"
        );
        drop(first);
        std::fs::remove_file(&delete).unwrap();
        std::fs::write(&change, b"changed").unwrap();

        let supervisor = Supervisor::start(&state, Some(&bundled), &[]).unwrap();
        let mut second = Pipeline::new(supervisor, 2, cache, request, Identities::default());
        let scene = second.cached_scene().unwrap();
        assert_eq!(scene.view_key.layout_id, layout);
        assert_eq!(scene.page.points.len(), 3);
        assert!(scene
            .page
            .points
            .iter()
            .all(|point| point.position[0] == 41.0));
        assert_eq!(scene.page.points[0].image_id as u64, before[0]);
        assert_eq!(scene.page.points[0].width, Some(2));
        assert!(Arc::ptr_eq(&scene, &second.cached_scene().unwrap()));
        let now = Instant::now();
        second.start_scan();
        let deadline = now + Duration::from_secs(2);
        while second.scan.is_some() {
            second.poll_scan(Instant::now());
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        assert!(second.scan_due >= now + Duration::from_secs(30));
        assert!(second.catalog.item(before[2]).is_none());
        assert_eq!(
            second.catalog.item(before[0]).unwrap().facets()["std.width"],
            FacetValue::Int(2)
        );
        assert!(!second
            .catalog
            .item(before[1])
            .unwrap()
            .facets()
            .contains_key("std.width"));
        assert_eq!(
            second.probed[&before[0]],
            second.catalog.item(before[0]).unwrap().primary_rev
        );
        assert_ne!(
            second.probed[&before[1]],
            second.catalog.item(before[1]).unwrap().primary_rev
        );
    }

    #[test]
    fn warm_start_restores_display_matrix_video_dimensions() {
        if !["ffmpeg", "ffprobe"].into_iter().all(|program| {
            std::process::Command::new(program)
                .arg("-version")
                .output()
                .is_ok_and(|output| output.status.success())
        }) {
            eprintln!("Skipping video probe test without ffmpeg and ffprobe");
            return;
        }
        let scratch = scratch_dir();
        let media = scratch.path().join("media");
        let bundled = scratch.path().join("plugins");
        let cache = scratch.path().join("cache");
        let state = scratch.path().join("state");
        std::fs::create_dir(&media).unwrap();
        std::fs::create_dir(&bundled).unwrap();
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/video-rotation");
        let request =
            ProjectionRequest::new(10).with_roots(vec![media.to_string_lossy().into_owned()]);
        let supervisor = Supervisor::start(&state, Some(&bundled), &[]).unwrap();
        let mut catalog = Pipeline::new(
            supervisor,
            1,
            cache.clone(),
            request.clone(),
            Identities::default(),
        );
        let origin = catalog.source_specs.values().next().unwrap().0.clone();
        let mut expected = Vec::new();
        for (name, size) in [
            ("0", (320, 180)),
            ("90", (180, 320)),
            ("180", (320, 180)),
            ("270", (180, 320)),
            ("sei-90", (180, 320)),
            ("sei-270", (180, 320)),
            ("two-tracks", (180, 320)),
        ] {
            let filename = format!("video-{name}.mp4");
            let path = media.join(&filename);
            std::fs::copy(fixtures.join(&filename), &path).unwrap();
            let source = core_builtin::source_item(&path, &BTreeSet::new()).unwrap();
            expected.push((catalog.catalog.upsert(&origin, source), size));
        }
        drain_probe(&mut catalog);
        let check_dimensions = |catalog: &Pipeline| {
            for &(id, (width, height)) in &expected {
                let item = catalog.catalog.item(id).unwrap();
                let record = item.inspection_record();
                assert_eq!((record.width, record.height), (Some(width), Some(height)));
                assert_eq!(catalog.probed.get(&id), Some(&item.primary_rev));
            }
        };
        check_dimensions(&catalog);
        catalog.save_cache_sync(Instant::now());
        drop(catalog);

        let supervisor = Supervisor::start(&state, Some(&bundled), &[]).unwrap();
        let warm = Pipeline::new(supervisor, 2, cache, request, Identities::default());
        check_dimensions(&warm);
    }

    #[test]
    fn initial_scene_settles_while_a_file_probe_is_in_flight() {
        let scratch = scratch_dir();
        let video = scratch.path().join("clip.mp4");
        std::fs::write(&video, b"video").unwrap();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().join("cache"),
            ProjectionRequest::new(10).with_roots(vec![video.to_string_lossy().into_owned()]),
            Identities::default(),
        );
        let origin = pipeline.source_specs.values().next().unwrap().0.clone();
        let id = pipeline.catalog.upsert(
            &origin,
            core_builtin::source_item(&video, &BTreeSet::new()).unwrap(),
        );
        let primary_rev = pipeline.catalog.item(id).unwrap().primary_rev;
        let (_tx, rx) = mpsc::channel();
        pipeline.media_probes.push(MediaProbe {
            id,
            primary_rev,
            rx,
            cancellation: Arc::default(),
        });
        pipeline.scan_started = true;
        assert!(pipeline.initial_load_settled());
        let scene = pipeline.cached_scene().unwrap();
        assert!(scene.complete);
        assert_eq!(scene.page.points[0].width, None);
    }

    #[test]
    fn layout_rpc_diagnostics_preserve_the_last_good_projection() {
        let scratch = scratch_dir();
        let bundled = scratch.path().join("plugins");
        let plugin = bundled.join("fixture");
        std::fs::create_dir_all(&plugin).unwrap();
        std::fs::write(
            plugin.join("spatial-plugin.toml"),
            r#"
schema_version = 1
id = "fixture"
version = "1.0.0"
host_api = "^1"
runtime = "rust"
entry = "fixture"

[[layouts]]
id = "example"
label = "Example"
"#,
        )
        .unwrap();
        let supervisor = Supervisor::start(scratch.path(), Some(&bundled), &[]).unwrap();
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().into(),
            ProjectionRequest::new(10),
            Identities::default(),
        );
        let id = "fixture::example";
        assert!(pipeline.layout_plugin(id).is_some());
        let frame = LayoutProjectResult {
            frame_id: "last good".into(),
            axis_labels: [Some("good axis".into()), None, None],
            points: vec![spatial_plugin_protocol::LayoutPointOutput {
                item_id: 1,
                position: [1.0, 2.0, 3.0],
                metric_position: None,
                group: None,
                coordinate_labels: [None, None, None],
                semantic_target_eligible: false,
                mutable_position: false,
            }],
            ..Default::default()
        };
        pipeline.layouts.insert(
            id.into(),
            CachedLayout {
                catalog_id: "original".into(),
                cache_key: String::new(),
                projection_seq: 0,
                result: frame.clone(),
            },
        );
        let mut failed = LayoutProjectResult {
            stats: vec![spatial_api::StatLine {
                label: "Text embeddings".into(),
                value: "Inference failed".into(),
            }],
            ..Default::default()
        };
        pipeline.record_layout_diagnostics(id, "original", &mut failed.clone());
        let mut retained = pipeline.layouts[id].result.clone();
        assert_eq!(retained.stats.pop().unwrap().value, "Inference failed");
        assert_eq!(retained, frame);

        let plugin_and_layout = ("builtin:fixture".to_owned(), id.to_owned());
        pipeline.sections.insert(
            plugin_and_layout.clone(),
            vec![json!({"id": "kept-controls"})],
        );
        pipeline.record_layout_diagnostics(id, "empty", &mut failed.clone());
        assert_eq!(
            pipeline.sections[&plugin_and_layout],
            [json!({"id": "kept-controls"})]
        );

        failed.sections.push(json!({"id": "new-controls"}));
        pipeline.record_layout_diagnostics(id, "new", &mut failed);
        let cached = &pipeline.layouts[id];
        assert_eq!(cached.catalog_id, "new");
        assert!(cached.result.frame_id.is_empty());
        assert!(cached.result.points.is_empty());
        assert_eq!(cached.result.stats[0].value, "Inference failed");
        assert_eq!(cached.result.sections, [json!({"id": "new-controls"})]);
    }

    #[test]
    fn dimensions_timestamp_attachments_preserve_fractional_epoch_values() {
        let mut catalog = Catalog::default();
        let origin = Origin {
            order: 0,
            plugin_id: "test".into(),
            alias: "test".into(),
        };
        let key = "std.created_at";
        let times = [1_735_707_599.875_f64, 1_735_707_600.125];
        for (index, time) in times.into_iter().enumerate() {
            catalog.upsert(
                &origin,
                SourceItem {
                    item_key: ItemKey::parse(format!("url:{index}")).unwrap(),
                    primary_kind: "image".into(),
                    status: Default::default(),
                    local_file: None,
                    face_label: None,
                    representations: Vec::new(),
                    facets: BTreeMap::from([(key.into(), FacetValue::Float(time))]),
                    caps: Vec::new(),
                },
            );
        }
        let schemas = BTreeMap::from([(
            key.into(),
            FacetSchema {
                key: key.into(),
                display_name: "Created at".into(),
                kind: spatial_plugin_protocol::FacetValueKind::Numeric,
            },
        )]);
        let keys = [key.into()];
        let (columns, attachments) =
            layout_columns(&catalog.ordered_items(), &schemas, Some(&keys), true);
        let [FacetColumn::NumericF64 {
            key: actual,
            attachment_id,
            len,
            ..
        }] = columns.as_slice()
        else {
            panic!("expected one numeric_f64 timestamp column");
        };
        assert_eq!(actual, key);
        assert_eq!(*len, times.len());
        assert_eq!(
            attachments,
            vec![(
                *attachment_id,
                times.into_iter().flat_map(f64::to_le_bytes).collect()
            )]
        );
    }

    #[test]
    fn queued_layout_submit_is_rejected_when_its_layout_is_replaced() {
        let scratch = scratch_dir();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().into(),
            ProjectionRequest::new(10),
            Identities::default(),
        );
        pipeline.submits.push_back(Submit {
            seq: 3,
            section: "demo::controls".into(),
            alias: "demo".into(),
            layout: Some("demo::rows".into()),
            activated: "demo::apply".into(),
            changes: ControlValues::new(),
            superseded: 0,
        });
        pipeline.applied_submit = 4;
        assert_eq!(pipeline.published_submit(), 2);
        pipeline.poll_layout();
        assert_eq!(pipeline.published_submit(), 4);
        assert_eq!(pipeline.deferred_rejections.front().unwrap().submit_seq, 3);
    }

    /// A pipeline whose active layout shows live controls: three text fields,
    /// a swap of the last two, a toggle and a button.
    fn live_controls_pipeline(scratch: &Path) -> Pipeline {
        let (mut pipeline, _) = camera_fixture(scratch, 1, 1, fixture_layout(), 1);
        let field = |id: &str, value: &str| {
            json!({"kind": "text", "id": id, "label": id, "value": value,
                   "submits": true, "commit_mode": "blur"})
        };
        let section = json!({"id": "axes", "label": "Axes", "children": [
            field("a", "alpha"), field("b", "beta"), field("c", "gamma"),
            {"kind": "local_action", "id": "swap", "label": "Swap",
             "action": {"kind": "swap_values", "first": "b", "second": "c"}},
            {"kind": "toggle", "id": "grid", "label": "Grid", "value": false, "submits": true},
            {"kind": "button", "id": "refit", "label": "Refit", "submits": true},
        ]});
        let (_, _, key) = enricher_key(&pipeline);
        pipeline
            .sections
            .insert((key.0, FIXTURE_LAYOUT.into()), vec![section]);
        pipeline
    }

    /// Submits `activated` with `changes` over the values the panel started with.
    fn submit_live(
        pipeline: &mut Pipeline,
        seq: u64,
        activated: &str,
        changes: &[(&str, &str)],
    ) -> Option<Rejection> {
        let mut request = pipeline.request.clone();
        request.submit_seq = seq;
        request.activated = Some(format!("fixture::{activated}"));
        for (id, value) in [("a", "alpha"), ("b", "beta"), ("c", "gamma")]
            .iter()
            .chain(changes)
        {
            request.control_values.insert(
                format!("fixture::{id}"),
                ControlValue::Text((*value).into()),
            );
        }
        request
            .control_values
            .insert("fixture::grid".into(), ControlValue::Bool(true));
        pipeline.update_request(request).unwrap()
    }

    fn live_value<'a>(values: &'a ControlValues, id: &str) -> Option<&'a str> {
        match values.get(&format!("fixture::{id}")) {
            Some(ControlValue::Text(value)) => Some(value),
            _ => None,
        }
    }

    fn queued(pipeline: &Pipeline) -> Vec<(u64, &str)> {
        pipeline
            .submits
            .iter()
            .map(|submit| (submit.seq, submit.activated.as_str()))
            .collect()
    }

    #[test]
    fn a_swap_waits_for_the_plugin_and_never_applies_a_rejected_edit() {
        let scratch = scratch_dir();
        let mut pipeline = live_controls_pipeline(scratch.path());
        assert_eq!(submit_live(&mut pipeline, 1, "a", &[("a", "x")]), None);
        // The viewer sends the unanswered edit along with the swap.
        let swapped = [("a", "x"), ("b", "gamma"), ("c", "beta")];
        assert_eq!(submit_live(&mut pipeline, 2, "swap", &swapped), None);
        assert_eq!(
            queued(&pipeline),
            [(1, "fixture::a"), (2, "fixture::swap")],
            "both wait for the plugin, in order"
        );
        assert_eq!(pipeline.published_submit(), 0);

        let edit = pipeline.submits.pop_front().unwrap();
        pipeline.reject(&edit, "No such word".into(), false);
        assert_eq!(pipeline.published_submit(), 0);
        assert_eq!(live_value(&pipeline.values, "a"), None);
        assert_eq!(live_value(&pipeline.values, "b"), None, "not applied yet");

        let swap = pipeline.submits.pop_front().unwrap();
        assert_eq!(
            swap.changes.keys().collect::<Vec<_>>(),
            ["fixture::b", "fixture::c"]
        );
        pipeline.accept(&swap);
        assert_eq!(pipeline.published_submit(), 2);
        assert_eq!(live_value(&pipeline.values, "a"), None);
        assert_eq!(live_value(&pipeline.values, "b"), Some("gamma"));
        assert_eq!(live_value(&pipeline.values, "c"), Some("beta"));
    }

    #[test]
    fn a_swap_applies_after_the_commit_of_the_text_it_exchanges() {
        let scratch = scratch_dir();
        let mut pipeline = live_controls_pipeline(scratch.path());
        submit_live(&mut pipeline, 1, "b", &[("b", "new")]);
        submit_live(&mut pipeline, 2, "swap", &[("b", "gamma"), ("c", "new")]);
        while let Some(submit) = pipeline.submits.pop_front() {
            pipeline.accept(&submit);
        }
        assert_eq!(live_value(&pipeline.values, "b"), Some("gamma"));
        assert_eq!(live_value(&pipeline.values, "c"), Some("new"));
    }

    #[test]
    fn a_swap_needs_two_enabled_controls_and_one_that_submits() {
        let scratch = scratch_dir();
        let mut pipeline = live_controls_pipeline(scratch.path());
        /// A child of the section (1 and 2 swap, 3 is the swap itself), and
        /// the field of it to set.
        type Edit = (usize, &'static str, Value);
        let cases: [(&[Edit], bool); 5] = [
            (&[(1, "submits", json!(false))], true),
            (
                &[(1, "submits", json!(false)), (2, "submits", json!(false))],
                false,
            ),
            (&[(1, "disabled", json!(true))], false),
            (&[(2, "disabled", json!(true))], false),
            (&[(3, "disabled", json!(true))], false),
        ];
        let original = pipeline.sections.clone();
        for (seq, (edits, allowed)) in (1..).zip(cases) {
            pipeline.sections = original.clone();
            let section = pipeline
                .sections
                .values_mut()
                .find_map(|sections| sections.iter_mut().find(|one| one["id"] == "axes"))
                .unwrap();
            for (child, field, value) in edits {
                section["children"][*child][*field] = value.clone();
            }
            let rejection = submit_live(&mut pipeline, seq, "swap", &[]);
            assert_eq!(rejection.is_none(), allowed, "{edits:?}: {rejection:?}");
            assert_eq!(pipeline.submits.pop_front().is_some(), allowed);
        }
    }

    #[test]
    fn queued_edits_of_one_control_coalesce_and_distinct_controls_stay_in_order() {
        let scratch = scratch_dir();
        let mut pipeline = live_controls_pipeline(scratch.path());
        submit_live(&mut pipeline, 1, "a", &[("a", "first")]);
        // Dispatching takes a submit off the queue, out of reach of later ones.
        let dispatched = pipeline.submits.pop_front().unwrap();
        for seq in 2..=200 {
            submit_live(&mut pipeline, seq, "a", &[("a", &format!("text {seq}"))]);
        }
        submit_live(&mut pipeline, 201, "grid", &[]);
        submit_live(&mut pipeline, 202, "a", &[("a", "last")]);
        submit_live(&mut pipeline, 203, "refit", &[]);
        submit_live(&mut pipeline, 204, "refit", &[]);
        assert_eq!(
            queued(&pipeline),
            [
                (200, "fixture::a"),
                (201, "fixture::grid"),
                (202, "fixture::a"),
                (203, "fixture::refit"),
                (204, "fixture::refit"),
            ]
        );
        assert_eq!(live_value(&dispatched.changes, "a"), Some("first"));
        assert_eq!(
            live_value(&pipeline.submits[0].changes, "a"),
            Some("text 200")
        );
    }

    #[test]
    fn rejecting_a_coalesced_submit_settles_the_ones_it_replaced() {
        let scratch = scratch_dir();
        let mut pipeline = live_controls_pipeline(scratch.path());
        for seq in 1..=3 {
            submit_live(&mut pipeline, seq, "a", &[("a", &format!("text {seq}"))]);
        }
        submit_live(&mut pipeline, 4, "grid", &[]);
        let newest = pipeline.submits.pop_front().unwrap();
        assert_eq!(pipeline.published_submit(), 0);
        pipeline.reject(&newest, "No such word".into(), false);
        // Submits 1 and 2 get no rejection of their own, so a viewer still
        // holding them learns here that they are done.
        assert_eq!(pipeline.deferred_rejections.len(), 1);
        assert_eq!(pipeline.deferred_rejections[0].submit_seq, 3);
        assert_eq!(pipeline.published_submit(), 2);
        assert_eq!(live_value(&pipeline.values, "a"), None);
    }

    #[test]
    fn source_edits_keep_the_other_entry_on_the_same_worker() {
        let scratch = scratch_dir();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let entry = |id: &str, url: &str| SourceEntry {
            entry_id: id.into(),
            ..UrlCatalog::new(url).to_source_entry()
        };
        let a = entry("a", "https://example.test/a");
        let b = entry("b", "https://example.test/b");
        let c = entry("b", "https://example.test/changed");
        let request = ProjectionRequest::new(8).with_sources(vec![a.clone(), b]);
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().into(),
            request,
            Identities::default(),
        );
        let mut ids = BTreeMap::new();
        for (key, (origin, entry)) in &pipeline.source_specs {
            let id = pipeline.catalog.upsert(
                origin,
                SourceItem {
                    item_key: ItemKey::parse(format!("url:{}", entry.entry_id)).unwrap(),
                    primary_kind: "video".into(),
                    status: Default::default(),
                    local_file: None,
                    face_label: None,
                    representations: vec![],
                    facets: BTreeMap::new(),
                    caps: Vec::new(),
                },
            );
            let ingest = 100 + id;
            ids.insert(entry.entry_id.clone(), (id, ingest));
            pipeline.sources.insert(
                key.clone(),
                SourceWork {
                    origin: origin.clone(),
                    generation: 1,
                    config_rev: 1,
                    ingest,
                    seen: BTreeSet::new(),
                    warnings: BTreeSet::new(),
                    complete: false,
                    failed: false,
                    replied: None,
                    call: None,
                    permit: None,
                },
            );
        }
        let (a_id, a_ingest) = ids["a"];
        let media_rev = pipeline.catalog.item(a_id).unwrap().media_rev;
        pipeline
            .update_request(ProjectionRequest::new(8).with_sources(vec![c, a]))
            .unwrap();
        assert_eq!(pipeline.sources.len(), 1);
        assert_eq!(pipeline.sources.values().next().unwrap().ingest, a_ingest);
        assert_eq!(pipeline.catalog.item(a_id).unwrap().media_rev, media_rev);
        assert!(pipeline.catalog.item(ids["b"].0).is_none());
    }

    #[test]
    fn adding_an_approved_root_reprobes_a_plugin_file() {
        let scratch = scratch_dir();
        let external = scratch.path().join("external");
        std::fs::create_dir(&external).unwrap();
        let image = external.join("picture.png");
        std::fs::write(&image, b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x02\x00\x00\x00\x03\x08\x02\x00\x00\x00\x00\x00\x00\x00").unwrap();
        let supervisor = Supervisor::start(&scratch.path().join("state"), None, &[]).unwrap();
        let request = ProjectionRequest::new(8)
            .with_url_catalogs(vec![UrlCatalog::new("https://example.test")]);
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().join("cache"),
            request,
            Identities::default(),
        );
        let (origin, entry) = pipeline.source_specs.values().next().unwrap();
        assert_eq!(entry.plugin_id, UrlCatalog::SOURCE_PLUGIN_ID);
        assert_eq!(imagesize::size(&image).unwrap().width, 2);
        let source = core_builtin::source_item(&image, &BTreeSet::new()).unwrap();
        let id = pipeline.catalog.upsert(origin, source);
        drain_probe(&mut pipeline);
        assert_eq!(
            pipeline.catalog.item(id).unwrap().facets().get("std.width"),
            None
        );
        pipeline
            .update_request(
                pipeline
                    .request
                    .clone()
                    .with_roots(vec![external.to_string_lossy().into_owned()]),
            )
            .unwrap();
        drain_probe(&mut pipeline);
        assert_eq!(
            pipeline.catalog.item(id).unwrap().facets().get("std.width"),
            Some(&FacetValue::Int(2))
        );
    }

    #[test]
    fn removing_a_validated_source_revokes_already_shared_read_roots() {
        let scratch = scratch_dir();
        let media = scratch.path().join("separate");
        std::fs::create_dir(&media).unwrap();
        let manifest = media.join("manifest.json");
        std::fs::write(&manifest, b"{}").unwrap();
        let sibling = media.join("cell.png");
        std::fs::write(&sibling, b"cell").unwrap();
        let entry = SourceEntry {
            plugin_id: "builtin:plot".into(),
            entry_id: "plot".into(),
            config: [(
                "path".into(),
                ControlValue::Text(manifest.to_string_lossy().into_owned()),
            )]
            .into(),
        };
        let supervisor = Supervisor::start(&scratch.path().join("state"), None, &[]).unwrap();
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().join("cache"),
            ProjectionRequest::new(8).with_sources(vec![entry.clone()]),
            Identities::default(),
        );
        let (key, (origin, _)) = pipeline.source_specs.first_key_value().unwrap();
        let (key, origin) = (key.clone(), origin.clone());
        pipeline.source_validation.insert(
            key,
            SourceValidation::Settled(validated_source_roots(&entry.config, &entry.config)),
        );
        pipeline.refresh_source_read_roots();
        let shared = pipeline.source_read_roots.clone();
        assert!(approved_path(&sibling, &shared.read().unwrap()[&origin.plugin_id]).is_some());
        assert!(pipeline.approved_representation(&sibling, Some(&origin)));
        pipeline.update_request(ProjectionRequest::new(8)).unwrap();
        assert!(shared.read().unwrap().is_empty());
        assert!(!pipeline.approved_representation(&sibling, Some(&origin)));
    }

    #[test]
    fn removed_items_do_not_keep_unapproved_probe_entries() {
        let scratch = scratch_dir();
        let external = scratch.path().join("external");
        std::fs::create_dir(&external).unwrap();
        let image = external.join("picture.png");
        std::fs::write(&image, b"image").unwrap();
        let supervisor = Supervisor::start(&scratch.path().join("state"), None, &[]).unwrap();
        let request = ProjectionRequest::new(8)
            .with_url_catalogs(vec![UrlCatalog::new("https://example.test")]);
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().join("cache"),
            request,
            Identities::default(),
        );
        let origin = pipeline.source_specs.values().next().unwrap().0.clone();
        let source = core_builtin::source_item(&image, &BTreeSet::new()).unwrap();
        let key = source.item_key.clone();
        let id = pipeline.catalog.upsert(&origin, source);
        drain_probe(&mut pipeline);
        assert!(pipeline.unapproved_probes.contains(&id));
        pipeline.catalog.remove(&origin, &key);
        pipeline.poll_probe();
        assert!(!pipeline.unapproved_probes.contains(&id));
    }

    #[test]
    fn a_source_facet_change_keeps_an_in_flight_primary_probe() {
        let scratch = scratch_dir();
        let media = scratch.path().join("media");
        std::fs::create_dir(&media).unwrap();
        let video = media.join("clip.mp4");
        std::fs::write(&video, b"fixture").unwrap();
        let supervisor = Supervisor::start(&scratch.path().join("state"), None, &[]).unwrap();
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().join("cache"),
            ProjectionRequest::new(100).with_roots(vec![media.to_string_lossy().into_owned()]),
            Identities::default(),
        );
        let origin = Origin {
            order: 0,
            plugin_id: LOCAL_FS.into(),
            alias: LOCAL_FS.into(),
        };
        let mut source = core_builtin::source_item(&video, &BTreeSet::new()).unwrap();
        let id = pipeline.catalog.upsert(&origin, source.clone());
        let primary_rev = pipeline.catalog.item(id).unwrap().primary_rev;
        let (tx, rx) = mpsc::channel();
        pipeline.media_probes.push(MediaProbe {
            id,
            primary_rev,
            rx,
            cancellation: Arc::default(),
        });
        pipeline.probed.insert(id, primary_rev);

        source
            .facets
            .insert("std.year".into(), FacetValue::Int(2026));
        pipeline.catalog.upsert(&origin, source);
        tx.send(Some((
            BTreeMap::from([("std.duration_s".into(), FacetValue::Float(1.0))]),
            Vec::new(),
        )))
        .unwrap();
        pipeline.poll_probe();

        assert!(pipeline.media_probes.is_empty());
        assert_eq!(
            pipeline
                .catalog
                .item(id)
                .unwrap()
                .facets()
                .get("std.duration_s"),
            Some(&FacetValue::Float(1.0))
        );
    }

    #[test]
    fn axis_layouts_ignore_unused_probe_values_and_track_selected_facets() {
        let inputs = LayoutFacetInputs::Axes {
            controls: vec!["x_axis".into()],
            dependencies: BTreeMap::from([(
                "std.media_length_bucket".into(),
                vec!["std.duration_s".into()],
            )]),
        };
        let columns = [FacetColumn::NumericF32 {
            key: "std.duration_s".into(),
            display_name: "Duration".into(),
            attachment_id: 0,
            len: 1,
        }];
        let revision = |seconds: f32, controls: &ControlValues| {
            layout_facets_revision(
                &columns,
                &vec![(0, seconds.to_le_bytes().to_vec())],
                Some(&inputs),
                controls,
                None,
            )
        };
        let unused = ControlValues::new();
        assert_eq!(revision(2.0, &unused), revision(5.0, &unused));
        let selected = ControlValues::from([(
            "x_axis".into(),
            ControlValue::Text("std.media_length_bucket".into()),
        )]);
        assert_ne!(revision(2.0, &selected), revision(5.0, &selected));
    }

    #[test]
    fn enricher_progress_counts_past_batch_size_and_ignores_plugin_progress() {
        let scratch = scratch_dir();
        let plugins_dir = scratch.path().join("plugins");
        let gpu_dir = plugins_dir.join("gpu_mock");
        let cpu_dir = plugins_dir.join("cpu_mock");
        std::fs::create_dir_all(&gpu_dir).unwrap();
        std::fs::create_dir_all(&cpu_dir).unwrap();
        let manifest_toml = |name: &str, id: &str, res: &str| {
            let gpu_perm = if res == "gpu" {
                "[permissions]\ngpu = true\n"
            } else {
                ""
            };
            format!(
                "id = \"{name}\"\nname = \"{name}\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
                 runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
                 {gpu_perm}\
                 [[enrichers]]\nid = \"{id}\"\nresources = \"{res}\"\n\
                 [[enrichers.accepts]]\nrole = \"primary\"\nmime = [\"image/*\"]\naccess = [\"file_path\"]\n"
            )
        };
        std::fs::write(
            gpu_dir.join("spatial-plugin.toml"),
            manifest_toml("gpu_mock", "embed", "gpu"),
        )
        .unwrap();
        std::fs::write(
            cpu_dir.join("spatial-plugin.toml"),
            manifest_toml("cpu_mock", "dims", "cpu"),
        )
        .unwrap();
        let media = scratch.path().join("media");
        std::fs::create_dir(&media).unwrap();
        let supervisor = Supervisor::start(&scratch.path().join("state"), None, &[]).unwrap();
        let mut pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().join("cache"),
            ProjectionRequest::new(200).with_roots(vec![media.to_string_lossy().into_owned()]),
            Identities::default(),
        );
        let load_plugin = |dir: &Path, name: &str, alias: &str| {
            let manifest = spatial_plugin_protocol::PluginManifest::parse_toml(
                &std::fs::read_to_string(dir.join("spatial-plugin.toml")).unwrap(),
            )
            .unwrap();
            let cid = CanonicalPluginId::builtin(name).unwrap();
            let plugin_alias = spatial_plugin_protocol::PluginAlias::assign(alias, &cid, |_| false);
            Plugin {
                id: cid,
                alias: plugin_alias,
                dir: dir.to_path_buf(),
                data_dir: dir.to_path_buf(),
                manifest,
                enabled: true,
                settings: ControlValues::new(),
                config_rev: 1,
                worker_gen: 1,
                status: spatial_api::PluginStatus::Running,
                message: None,
                missed_health: None,
            }
        };
        let gpu_plugin = load_plugin(&gpu_dir, "gpu_mock", "gpu_mock");
        let cpu_plugin = load_plugin(&cpu_dir, "cpu_mock", "cpu_mock");
        let decl = gpu_plugin.manifest.enrichers[0].clone();
        let gpu_enricher = Enricher {
            alias: "gpu_mock".into(),
            id: "embed".into(),
            priority: decl.priority,
        };
        let cpu_enricher = Enricher {
            alias: "cpu_mock".into(),
            id: "dims".into(),
            priority: cpu_plugin.manifest.enrichers[0].priority,
        };
        let task_id = enrich_task(&gpu_plugin, &decl);
        pipeline
            .plugins
            .insert("builtin:gpu_mock".into(), gpu_plugin.clone());
        pipeline
            .plugins
            .insert("builtin:cpu_mock".into(), cpu_plugin);

        let origin = Origin {
            order: 0,
            plugin_id: LOCAL_FS.into(),
            alias: LOCAL_FS.into(),
        };
        let total_items = CPU_ENRICH_BATCH_SIZE + 12;
        let controls = ControlValues::new();
        for i in 0..total_items {
            let p = media.join(format!("img_{i:03}.png"));
            std::fs::write(&p, b"png").unwrap();
            let src = core_builtin::source_item(&p, &BTreeSet::new()).unwrap();
            let id = pipeline.catalog.upsert(&origin, src);
            let item = pipeline.catalog.item(id).unwrap();
            let (gen, _) = input_gens(&gpu_plugin, &decl, &gpu_enricher, item, &controls);
            let fence = Fence {
                request_id: 1,
                worker_gen: gpu_plugin.worker_gen,
                gen: gen.clone(),
                repr_index: 0,
                stamp: None,
            };
            if i < 4 {
                // In-flight / deferred Pending fences share `gen` but are NOT settled.
                assert!(pipeline.catalog.begin(id, &gpu_enricher, fence));
            } else if i >= CPU_ENRICH_BATCH_SIZE {
                // Settle only items *past* the batch size so an early break would report 0.
                assert!(pipeline.catalog.begin(id, &gpu_enricher, fence));
                assert!(pipeline.catalog.settle(
                    &gpu_enricher,
                    EnrichItemOutput {
                        item_id: id,
                        request_id: 1,
                        gen,
                        attributes: BTreeMap::new(),
                        scores: BTreeMap::new(),
                        representations: Vec::new(),
                        state: Some(EnricherItemState::Done),
                        background_pending: false,
                    },
                ));
            }
        }

        let (settled, total) = enricher_progress(
            &pipeline.catalog,
            &gpu_plugin,
            &decl,
            &gpu_enricher,
            &controls,
        );
        assert_eq!((settled, total), (12, total_items as u64));

        // PluginActivityNotice.progress must not overwrite host catalog progress.
        let _permit = pipeline
            .scheduler
            .try_permit(1, &task_id, "Embedding media", Lane::Gpu, 0);
        pipeline.scheduler.progress(1, &task_id, settled, total);
        pipeline.plugin_activity(
            "builtin:gpu_mock",
            &PluginActivityNotice {
                busy_local_gpu: true,
                progress: Some((999, 1500)),
                ..Default::default()
            },
        );
        let summary = pipeline.scheduler.summary(1);
        let row = summary.tasks.iter().find(|t| t.id == task_id).unwrap();
        assert_eq!((row.done, row.total), (12, total_items as u64));

        // Global lend_epoch activation from another session wakes GPU retries by making
        // their deadlines due immediately (preserving entries so poll_enricher clears fences),
        // while leaving CPU backoff untouched.
        let now = Instant::now();
        let soon = now + Duration::from_secs(30);
        let gpu_key = ("builtin:gpu_mock".to_owned(), gpu_enricher.clone());
        let cpu_key = ("builtin:cpu_mock".to_owned(), cpu_enricher.clone());
        pipeline
            .retry_delay
            .insert(gpu_key.clone(), Duration::from_secs(16));
        pipeline
            .retry_delay
            .insert(cpu_key.clone(), Duration::from_secs(16));
        pipeline.enrich_idle.insert(gpu_key.clone(), ((0, 0), soon));
        pipeline.enrich_idle.insert(cpu_key.clone(), ((0, 0), soon));
        let gpu_retry_key = ("builtin:gpu_mock".to_owned(), gpu_enricher, 1);
        let cpu_retry_key = ("builtin:cpu_mock".to_owned(), cpu_enricher, 1);
        pipeline.pending_retry.insert(
            gpu_retry_key.clone(),
            PendingRetry {
                due: soon,
                cache_miss: false,
            },
        );
        pipeline.pending_retry.insert(
            cpu_retry_key.clone(),
            PendingRetry {
                due: soon,
                cache_miss: false,
            },
        );
        pipeline.scheduler.viewer_load(2, 0, false, true, now);
        pipeline.sync_lend_epoch(now);
        assert!(!pipeline.retry_delay.contains_key(&gpu_key));
        assert!(!pipeline.enrich_idle.contains_key(&gpu_key));
        assert!(pipeline.retry_delay.contains_key(&cpu_key));
        assert!(pipeline.enrich_idle.contains_key(&cpu_key));
        assert_eq!(
            pipeline.pending_retry.get(&gpu_retry_key).map(|r| r.due),
            Some(now)
        );
        assert_eq!(
            pipeline.pending_retry.get(&cpu_retry_key).map(|r| r.due),
            Some(soon)
        );
    }

    #[test]
    fn stale_probe_result_from_old_roots_generation_is_ignored() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 1, 1, ControlValues::new(), 2);
        let id = ids[0];
        let primary_rev = pipeline.catalog.item(id).unwrap().primary_rev;
        pipeline.probed.remove(&id);
        pipeline.unapproved_probes.remove(&id);
        pipeline.probe_roots_gen = 5;

        // Result from an older roots generation must neither mark the item probed
        // nor leave it stuck in unapproved_probes.
        pipeline.finish_image_probe(ProbeResult {
            id,
            primary_rev,
            roots_gen: 4,
            output: None,
        });
        assert!(!pipeline.probed.contains_key(&id));
        assert!(!pipeline.unapproved_probes.contains(&id));

        // Result matching the current roots generation commits normally.
        pipeline.finish_image_probe(ProbeResult {
            id,
            primary_rev,
            roots_gen: 5,
            output: Some((BTreeMap::new(), Vec::new())),
        });
        assert_eq!(pipeline.probed.get(&id), Some(&primary_rev));
    }

    #[test]
    fn next_deadline_ignores_expired_entries_for_stopped_or_disabled_tasks() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 1, 1, ControlValues::new(), 2);
        let now = Instant::now();
        let past = now - Duration::from_secs(5);
        let future = now + Duration::from_secs(12);
        let enricher = Enricher {
            alias: "fixture".into(),
            id: "work".into(),
            priority: 0,
        };
        let key = ("builtin:fixture".to_owned(), enricher.clone());
        // Cancel the enricher so tick() skips clearing its idle/retry timers.
        pipeline.scheduler.waiting(
            pipeline.session,
            "fixture:work",
            "fixture",
            Lane::Cpu,
            "Waiting",
        );
        assert!(pipeline.scheduler.control(
            pipeline.session,
            "fixture:work",
            spatial_api::TaskControlAction::Cancel,
        ));
        pipeline.enrich_idle.insert(key, ((0, 0), past));
        pipeline.pending_retry.insert(
            ("builtin:fixture".to_owned(), enricher, 1),
            PendingRetry {
                due: past,
                cache_miss: false,
            },
        );
        pipeline.facet_layout_changes = Some(LayoutChanges {
            ids: BTreeSet::from([1]),
            due: past,
            delay: PENDING_RETRY_DELAY,
        });
        pipeline.root_check_due = future;
        pipeline.scan_due = future;

        let next = pipeline.next_deadline(now);
        assert!(
            next.is_none_or(|due| due > now),
            "expired deadline must not cause a zero-wait busy spin: {next:?}"
        );
        assert_eq!(next, Some(future));
    }

    #[test]
    fn finished_gpu_enricher_does_not_requeue_when_viewer_is_busy_or_camera_moves() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 2, 1, ControlValues::new(), 2);
        let now = Instant::now();
        let manifest = spatial_plugin_protocol::PluginManifest::parse_toml(
            "id = \"embeddings\"\nname = \"Embeddings\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [permissions]\ngpu = true\n\
             [[enrichers]]\nid = \"embeddings\"\nresources = \"gpu\"\n\
             [[enrichers.accepts]]\nrole = \"primary\"\nmime = [\"image/*\"]\naccess = [\"file_path\"]\n",
        )
        .unwrap();
        let cid = CanonicalPluginId::builtin("embeddings").unwrap();
        let plugin_alias =
            spatial_plugin_protocol::PluginAlias::assign("embeddings", &cid, |_| false);
        let gpu_plugin = Plugin {
            id: cid,
            alias: plugin_alias,
            dir: scratch.path().to_path_buf(),
            data_dir: scratch.path().to_path_buf(),
            manifest,
            enabled: true,
            settings: ControlValues::new(),
            config_rev: 1,
            worker_gen: 1,
            status: spatial_api::PluginStatus::Running,
            message: None,
            missed_health: None,
        };
        let decl = gpu_plugin.manifest.enrichers[0].clone();
        let target = enricher(&gpu_plugin, &decl);
        let plugin_key = gpu_plugin.id.to_string();
        let key = (plugin_key.clone(), target.clone());
        let task_id = enrich_task(&gpu_plugin, &decl);
        pipeline.plugins.clear();
        pipeline
            .plugins
            .insert(plugin_key.clone(), gpu_plugin.clone());
        let controls = pipeline.enrich_controls(&gpu_plugin, None);
        let probing = !pipeline.scheduler.stopped(pipeline.session, "core:probe");
        let mut fences = BTreeMap::new();
        for &id in &ids {
            let item = pipeline.catalog.item(id).unwrap();
            let (gen, poison_gen) = input_gens(&gpu_plugin, &decl, &target, item, &controls);
            let fence = Fence {
                request_id: 1,
                worker_gen: gpu_plugin.worker_gen,
                gen: gen.clone(),
                repr_index: 0,
                stamp: None,
            };
            assert!(pipeline.catalog.begin(id, &target, fence.clone()));
            fences.insert(id, (fence, poison_gen));
        }
        pipeline.announced.insert((
            plugin_key.clone(),
            decl.id.clone(),
            gpu_plugin.worker_gen,
            gpu_plugin.config_rev,
        ));
        pipeline.enrich_columns.insert(
            key.clone(),
            EnrichColumn {
                key: EnrichColumnKey {
                    catalog_rev: pipeline.enricher_column_catalog_rev(&decl),
                    probe_done: 0,
                    worker_gen: gpu_plugin.worker_gen,
                    config_rev: gpu_plugin.config_rev,
                    controls_sig: signature(&controls),
                    positions_rev: pipeline.positions_rev.get(),
                    camera_pos: pipeline.current_camera().map(|camera| camera.position),
                    camera_request: None,
                    probing,
                },
                ids: ids.clone(),
                cursor: ids.len(),
                settled: 0,
                total: ids.len() as u64,
                waited_for_probe: false,
            },
        );
        pipeline
            .scheduler
            .viewer_load(pipeline.session, 0, false, true, now);
        let permit = pipeline
            .scheduler
            .try_permit(pipeline.session, &task_id, "Embedding media", Lane::Gpu, 0)
            .unwrap();
        let results = fences
            .iter()
            .map(
                |(&id, (fence, _))| spatial_plugin_protocol::EnrichItemOutput {
                    item_id: id,
                    request_id: fence.request_id,
                    gen: fence.gen.clone(),
                    state: Some(EnricherItemState::Done),
                    attributes: BTreeMap::new(),
                    representations: Vec::new(),
                    scores: BTreeMap::new(),
                    background_pending: false,
                },
            )
            .collect();
        let work = EnrichWork {
            permit,
            cache_only: false,
            call: PendingCall::mock_settled(),
            fences,
            generation: gpu_plugin.worker_gen,
            submit: None,
            lend_gpu_epoch: 1,
        };
        pipeline.finish_enrichment(
            &key,
            work,
            Ok(EnrichBatchResult {
                results,
                ..Default::default()
            }),
        );
        // Viewer becomes busy (not lending, moving camera) and start_enrichment runs again.
        pipeline
            .scheduler
            .viewer_load(pipeline.session, 4, true, false, now);
        pipeline.camera = Some(Camera {
            coord_revision: 0,
            position: [10.0, 2.0, -5.0],
            pinned: None,
            request: None,
        });
        pipeline.start_enrichment(&gpu_plugin, &decl);
        pipeline.start_enrichment(&gpu_plugin, &decl);

        let summary = pipeline.scheduler.summary(pipeline.session);
        assert_eq!(
            summary.queued, 0,
            "finished GPU enricher must not re-queue: {summary:?}"
        );
        assert!(
            summary.tasks.iter().all(|task| task.id != task_id),
            "finished GPU enricher must stay hidden after completion: {summary:?}"
        );
    }

    fn test_layout_plugin(dir: &Path, id: &str, manifest_toml: &str) -> Plugin {
        let manifest = spatial_plugin_protocol::PluginManifest::parse_toml(manifest_toml).unwrap();
        let cid = CanonicalPluginId::builtin(id).unwrap();
        let alias = spatial_plugin_protocol::PluginAlias::assign(id, &cid, |_| false);
        Plugin {
            id: cid,
            alias,
            dir: dir.to_path_buf(),
            data_dir: dir.to_path_buf(),
            manifest,
            enabled: true,
            settings: ControlValues::new(),
            config_rev: 1,
            worker_gen: 1,
            status: spatial_api::PluginStatus::Running,
            message: None,
            missed_health: None,
        }
    }

    fn save_in_busy_layout(
        pipeline: &mut Pipeline,
        scratch: &Path,
    ) -> (Plugin, (String, Enricher), u64) {
        let (mut plugin, _, key) = enricher_key(pipeline);
        plugin.manifest.enrichers[0].resources = EnricherResource::Gpu;
        pipeline.plugins.insert(key.0.clone(), plugin.clone());
        pipeline
            .scheduler
            .viewer_load(pipeline.session, 8000, false, false, Instant::now());

        let root = scratch.join("media");
        let file = root.join("approved.png");
        pipeline
            .index_discovery(&root, &file, fs_watch::dir_identity(&root).unwrap(), || {
                Ok(std::fs::write(&file, b"image")?)
            })
            .unwrap();
        // The watcher can report the same file while its probe is running.
        let id = pipeline.live_file(&file).unwrap();
        (plugin, key, id)
    }

    fn finish_save(pipeline: &mut Pipeline, key: &(String, Enricher), id: u64) {
        assert_eq!(dispatched(pipeline, key), BTreeSet::from([id]));
        let work = pipeline.enrichment.remove(key).unwrap();
        let output = failure_output(id, &work.fences[&id].0, EnricherItemState::Done);
        pipeline.finish_enrichment(
            key,
            work,
            Ok(EnrichBatchResult {
                results: vec![output],
                ..Default::default()
            }),
        );
    }

    #[test]
    fn a_blocked_batch_says_why_until_one_is_not() {
        let scratch = scratch_dir();
        let (mut pipeline, _) = restored_embeddings(scratch.path());
        let (plugin, key, saved) = save_in_busy_layout(&mut pipeline, scratch.path());
        mark_probed(&mut pipeline, &[saved]);
        pipeline.start_enrichment(&plugin, &plugin.manifest.enrichers[0]);
        let work = pipeline.enrichment.remove(&key).unwrap();
        let pending = EnrichItemOutput {
            background_pending: true,
            ..failure_output(saved, &work.fences[&saved].0, EnricherItemState::Pending)
        };
        pipeline.finish_enrichment(
            &key,
            work,
            Ok(EnrichBatchResult {
                results: vec![pending],
                blocked: Some(" tool is not installed\n".to_owned()),
                ..Default::default()
            }),
        );
        let task = |pipeline: &Pipeline| {
            let summary = pipeline.scheduler.summary(pipeline.session);
            (summary.tasks[0].reason.clone(), summary.queued)
        };
        // The next batch, for the other items, says so until it is back.
        let blocked = (Some("tool is not installed".to_owned()), 0);
        assert_eq!(task(&pipeline), blocked);
        pipeline.start_enrichment(&plugin, &plugin.manifest.enrichers[0]);
        assert_eq!(task(&pipeline), blocked);
        let id = enrich_task(&plugin, &plugin.manifest.enrichers[0]);
        let session = pipeline.session;
        pipeline.scheduler.set_blocked(session, &id, None);
        assert_ne!(task(&pipeline), blocked);
    }

    #[test]
    fn discovery_save_keeps_restored_positions_until_the_embedding_worker_is_ready() {
        let scratch = scratch_dir();
        let (mut pipeline, placed) = restored_embeddings(scratch.path());
        let before = pipeline.cached_scene().unwrap().page.points.clone();
        let mut combined = pipeline.persisted_layouts[0].result.clone();
        let (plugin, key, saved) = save_in_busy_layout(&mut pipeline, scratch.path());
        let decl = &plugin.manifest.enrichers[0];
        mark_probed(&mut pipeline, &[saved]);
        pipeline.start_enrichment(&plugin, decl);
        assert!(!pipeline.enrichment[&key].cache_only);
        finish_save(&mut pipeline, &key, saved);
        pipeline.poll_layout();
        assert!(
            pipeline.pending_layout.is_none(),
            "a worker with just the new vector would replace the whole layout"
        );
        assert_eq!(pipeline.cached_scene().unwrap().page.points, before);
        assert_eq!(pipeline.persisted_layouts[0].result, combined);

        pipeline.start_enrichment(&plugin, decl);
        assert_eq!(
            dispatched(&pipeline, &key),
            placed.iter().copied().collect()
        );
        finish_restore(&mut pipeline, &key, |_| EnricherItemState::Done);
        pipeline.poll_layout();
        let pending = pipeline
            .pending_layout
            .take()
            .expect("ready for the combined layout");
        combined.points.push(LayoutPointOutput {
            item_id: saved,
            position: [3.0, 0.0, 0.0],
            ..combined.points[0].clone()
        });
        pipeline.handle_layout_result(pending, combined.clone());
        assert_eq!(pipeline.persisted_layouts[0].result, combined);
        assert_eq!(
            pipeline
                .cached_scene()
                .unwrap()
                .page
                .points
                .iter()
                .filter(|p| p.group.is_none())
                .count(),
            placed.len() + 1
        );
    }

    fn restored_embeddings(scratch: &Path) -> (Pipeline, Vec<u64>) {
        let (mut pipeline, ids) = camera_fixture(scratch, 4, 10, ControlValues::new(), 2);
        let plugin = test_layout_plugin(scratch, "embeddings", spatial_plugin_embeddings::MANIFEST);
        let layout = plugin.layout_id("embeddings");
        pipeline.plugins.clear();
        pipeline
            .plugins
            .insert(plugin.id.to_string(), plugin.clone());
        pipeline
            .values
            .insert(LAYOUT.into(), ControlValue::Text(layout.clone()));
        mark_probed(&mut pipeline, &ids);
        // The fourth file never had an embedding. It must not hold up the other three.
        let placed = &ids[..3];
        line_layout(&mut pipeline, on_line(placed, |i| i as f32));
        let result = pipeline.layouts.remove(FIXTURE_LAYOUT).unwrap().result;
        let request_key = pipeline.layout_cache_key(
            &plugin,
            &layout,
            None,
            &pipeline.bindings(),
            plugin.manifest.layouts[0].score_axis,
        );
        pipeline.persisted_layouts.push_front(CachedProjection {
            id: layout,
            request_key,
            result,
        });
        pipeline.restore_layout();
        pipeline
            .scheduler
            .viewer_load(pipeline.session, 8000, false, false, Instant::now());
        (pipeline, placed.to_vec())
    }

    fn finish_restore(
        pipeline: &mut Pipeline,
        key: &(String, Enricher),
        state: impl Fn(u64) -> EnricherItemState,
    ) {
        let work = pipeline.enrichment.remove(key).unwrap();
        assert!(work.cache_only);
        let results = work
            .fences
            .iter()
            .map(|(&id, (fence, _))| failure_output(id, fence, state(id)))
            .collect();
        pipeline.finish_enrichment(
            key,
            work,
            Ok(EnrichBatchResult {
                results,
                ..Default::default()
            }),
        );
    }

    #[test]
    fn discovery_save_rechecks_due_cache_misses_and_leaves_ordinary_retries_alone() {
        let scratch = scratch_dir();
        let (mut pipeline, placed) = restored_embeddings(scratch.path());
        let (plugin, decl, key) = enricher_key(&pipeline);
        let missing = placed[0];
        pipeline.start_enrichment(&plugin, &decl);
        finish_restore(&mut pipeline, &key, |id| {
            if id == missing {
                EnricherItemState::Pending
            } else {
                EnricherItemState::Done
            }
        });
        pipeline.start_enrichment(&plugin, &decl);
        assert!(
            !pipeline.enrichment.contains_key(&key),
            "no repeated reads of the same cache"
        );
        pipeline.poll_layout();
        assert!(pipeline.pending_layout.is_none());

        let ordinary = (key.0.clone(), key.1.clone(), u64::MAX);
        let later = Instant::now() + Duration::from_secs(20);
        pipeline.pending_retry.insert(
            ordinary.clone(),
            PendingRetry {
                due: later,
                cache_miss: false,
            },
        );
        let (_, _, saved) = save_in_busy_layout(&mut pipeline, scratch.path());
        mark_probed(&mut pipeline, &[saved]);
        pipeline.start_enrichment(&plugin, &decl);
        finish_save(&mut pipeline, &key, saved);
        assert_eq!(pipeline.pending_retry[&ordinary].due, later);
        // The missing vector may be in another root, still being indexed.
        let retry = (key.0.clone(), key.1.clone(), missing);
        assert!(pipeline.pending_retry[&retry].due > Instant::now());
        pipeline.poll_discovery_saves(Instant::now() + PENDING_RETRY_DELAY);
        pipeline.pending_retry.get_mut(&retry).unwrap().due = Instant::now();
        pipeline.start_enrichment(&plugin, &decl);
        assert_eq!(dispatched(&pipeline, &key), BTreeSet::from([missing]));
        finish_restore(&mut pipeline, &key, |_| EnricherItemState::Pending);
        pipeline.start_enrichment(&plugin, &decl);
        assert!(!pipeline.enrichment.contains_key(&key));
        pipeline.pending_retry.get_mut(&retry).unwrap().due = Instant::now();
        pipeline.start_enrichment(&plugin, &decl);
        assert_eq!(dispatched(&pipeline, &key), BTreeSet::from([missing]));
        finish_restore(&mut pipeline, &key, |_| EnricherItemState::Done);
        pipeline.poll_layout();
        assert!(pipeline.pending_layout.is_some());
    }

    #[test]
    fn discovery_save_reaches_a_replacement_worker_before_the_first_combined_frame() {
        for live in [false, true] {
            let scratch = scratch_dir();
            let (mut pipeline, _) = restored_embeddings(scratch.path());
            let (mut plugin, key, saved) = save_in_busy_layout(&mut pipeline, scratch.path());
            let layout = pipeline.active_layout();
            if live {
                pipeline.layouts.get_mut(&layout).unwrap().projection_seq = 42;
            }
            mark_probed(&mut pipeline, &[saved]);
            pipeline.start_enrichment(&plugin, &plugin.manifest.enrichers[0]);
            finish_save(&mut pipeline, &key, saved);
            pipeline.poll_layout();
            if live {
                assert!(pipeline.pending_layout.is_some());
                // A crash is reported before the replacement worker starts.
                pipeline.plugins.get_mut(&key.0).unwrap().status =
                    spatial_api::PluginStatus::Crashed;
                pipeline.poll_layout();
            }
            assert!(pipeline.pending_layout.is_none());
            pipeline.poll_discovery_saves(Instant::now() + PENDING_RETRY_DELAY);
            assert!(pipeline.discovery_saves.contains_key(&saved));

            pipeline.restart(&key.0, plugin.worker_gen);
            plugin.worker_gen += 1;
            pipeline.plugins.insert(key.0.clone(), plugin.clone());
            pipeline.layouts.get_mut(&layout).unwrap().projection_seq = 0;
            pipeline.start_enrichment(&plugin, &plugin.manifest.enrichers[0]);
            assert_eq!(dispatched(&pipeline, &key), BTreeSet::from([saved]));
            finish_save(&mut pipeline, &key, saved);
            pipeline.start_enrichment(&plugin, &plugin.manifest.enrichers[0]);
            finish_restore(&mut pipeline, &key, |_| EnricherItemState::Done);
            pipeline.poll_layout();
            let pending = pipeline.pending_layout.take().unwrap();
            assert!(pending.projected_saves.contains_key(&saved));
            // Even if a successful projection leaves the image unmapped, the
            // worker has consumed the save and no longer needs priority.
            let mut result = pipeline.layouts[&layout].result.clone();
            result.unmapped_reasons.insert(saved, "No vector".into());
            pipeline.handle_layout_result(pending, result);
            pipeline.poll_discovery_saves(Instant::now() + PENDING_RETRY_DELAY);
            assert!(pipeline.discovery_saves.is_empty());
        }
    }

    #[test]
    fn restored_layout_does_not_wait_on_removed_items_or_terminal_errors() {
        let scratch = scratch_dir();
        let (mut pipeline, placed) = restored_embeddings(scratch.path());
        let (plugin, decl, key) = enricher_key(&pipeline);
        pipeline
            .catalog
            .remove_local_file(&scratch.path().join("media/000.png"));
        pipeline.start_enrichment(&plugin, &decl);
        assert_eq!(
            dispatched(&pipeline, &key),
            BTreeSet::from([placed[1], placed[2]])
        );
        finish_restore(&mut pipeline, &key, |id| {
            if id == placed[1] {
                EnricherItemState::Failed {
                    reason: "decode error".into(),
                }
            } else {
                EnricherItemState::Done
            }
        });
        pipeline.poll_layout();
        assert!(pipeline.pending_layout.is_some());
    }

    #[test]
    fn discovery_save_joins_the_active_layout_while_thumbnails_are_loading() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 3, 10, fixture_layout(), 2);
        line_layout(&mut pipeline, on_line(&ids, |index| index as f32));
        let before = pipeline.cached_scene().unwrap();
        let (plugin, key, saved) = save_in_busy_layout(&mut pipeline, scratch.path());
        let decl = &plugin.manifest.enrichers[0];
        mark_probed(&mut pipeline, &ids);
        pipeline.start_enrichment(&plugin, decl);
        assert!(!pipeline.enrichment.contains_key(&key));
        assert_eq!(
            pipeline.cached_scene().unwrap().page.points,
            before.page.points,
            "a pending save must not flash a separate waiting group"
        );

        mark_probed(&mut pipeline, &[saved]);
        report(&mut pipeline, [0.0; 3], true);
        pipeline.start_enrichment(&plugin, decl);
        assert!(
            pipeline.enrichment.contains_key(&key),
            "save blocked by thumbnail backlog"
        );
        let overdue = Instant::now() + PENDING_RETRY_DELAY;
        pipeline.poll_discovery_saves(overdue);
        assert_eq!(
            page_ids(&pipeline).len(),
            ids.len(),
            "docked during enrichment"
        );
        finish_save(&mut pipeline, &key, saved);
        assert!(!pipeline.camera_planned.contains_key(&key));
        let changes = &pipeline.plugin_layout_changes[&key.0];
        assert_eq!(changes.ids, BTreeSet::from([saved]));
        assert!(changes.due <= Instant::now());
        pipeline.plugins.get_mut(&key.0).unwrap().status = spatial_api::PluginStatus::Running;
        pipeline.poll_layout();
        assert!(pipeline.pending_layout.is_some());
        pipeline.poll_discovery_saves(overdue);
        assert_eq!(
            pipeline.cached_scene().unwrap().page.points,
            before.page.points
        );

        let pending = pipeline.pending_layout.take().unwrap();
        let mut result = pipeline.layouts[FIXTURE_LAYOUT].result.clone();
        result.points.push(LayoutPointOutput {
            item_id: saved,
            position: [3.0, 0.0, 0.0],
            ..result.points[0].clone()
        });
        pipeline.handle_layout_result(pending, result);
        assert!(pipeline.discovery_saves.is_empty());
        let after = pipeline.cached_scene().unwrap();
        assert_eq!(after.coordinate_frame, before.coordinate_frame);
        assert_eq!(after.page.total, ids.len() + 1);
        assert_eq!(after.page.points.len(), ids.len() + 1);
        assert_eq!(&after.page.points[..ids.len()], &before.page.points);
        let image = after.page.points.last().unwrap();
        assert_eq!(image.image_id as u64, saved);
        assert!(image.group.is_none());

        // Ordinary files must still respect the thumbnail backlog.
        pipeline.start_enrichment(&plugin, decl);
        assert!(!pipeline.enrichment.contains_key(&key));
    }

    #[test]
    fn discovery_save_is_not_hidden_by_an_unrelated_projection() {
        let scratch = scratch_dir();
        let (mut pipeline, _) = camera_fixture(scratch.path(), 0, 10, fixture_layout(), 2);
        line_layout(&mut pipeline, []);
        let (plugin, key, saved) = save_in_busy_layout(&mut pipeline, scratch.path());
        mark_probed(&mut pipeline, &[saved]);
        pipeline.start_enrichment(&plugin, &plugin.manifest.enrichers[0]);
        finish_save(&mut pipeline, &key, saved);
        pipeline.plugins.get_mut(&key.0).unwrap().status = spatial_api::PluginStatus::Running;
        pipeline.poll_layout();
        let pending = pipeline.pending_layout.take().unwrap();
        let mut result = pipeline.layouts[FIXTURE_LAYOUT].result.clone();
        result.unmapped_reasons.insert(saved, "No vector".into());
        pipeline.handle_layout_result(pending, result);

        let file = scratch.path().join("media/other.png");
        std::fs::write(&file, b"image").unwrap();
        pipeline.live_file(&file);
        pipeline.poll_layout();
        assert!(pipeline.pending_layout.is_some());
        pipeline.poll_discovery_saves(Instant::now() + PENDING_RETRY_DELAY);
        assert!(page_ids(&pipeline).contains(&saved));
    }

    #[test]
    fn discovery_save_preserves_a_full_page_with_an_unmapped_file() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 3, 3, fixture_layout(), 2);
        line_layout(&mut pipeline, on_line(&ids[..2], |index| index as f32));
        let before = page_ids(&pipeline);
        assert_eq!(before.len(), 3);
        save_in_busy_layout(&mut pipeline, scratch.path());
        assert_eq!(page_ids(&pipeline), before);
    }

    #[test]
    fn discovery_save_keeps_crash_retries_isolated() {
        for in_split in [false, true] {
            let scratch = scratch_dir();
            let (mut pipeline, ids) = camera_fixture(scratch.path(), 2, 10, fixture_layout(), 2);
            let (plugin, key, saved) = save_in_busy_layout(&mut pipeline, scratch.path());
            mark_probed(&mut pipeline, &ids);
            mark_probed(&mut pipeline, &[saved]);
            let mut retries = VecDeque::from([ids.clone()]);
            if in_split {
                retries.push_back(vec![saved]);
            }
            pipeline.retry_batches.insert(key.clone(), retries);
            pipeline.start_enrichment(&plugin, &plugin.manifest.enrichers[0]);
            assert!(
                pipeline.enrichment.contains_key(&key),
                "blocked by an unrelated retry"
            );
            finish_save(&mut pipeline, &key, saved);
            assert_eq!(pipeline.retry_batches[&key], VecDeque::from([ids]));
        }
    }

    #[test]
    fn discovery_save_can_reach_each_gpu_enricher_of_the_layout() {
        let scratch = scratch_dir();
        let (mut pipeline, _) = camera_fixture(scratch.path(), 0, 10, fixture_layout(), 2);
        let (plugin, mut second, key) = enricher_key(&pipeline);
        second.id = "second".into();
        second.resources = EnricherResource::Gpu;
        pipeline
            .plugins
            .get_mut(&key.0)
            .unwrap()
            .manifest
            .enrichers
            .push(second.clone());
        let second_key = (key.0.clone(), enricher(&plugin, &second));
        let (plugin, key, id) = save_in_busy_layout(&mut pipeline, scratch.path());
        mark_probed(&mut pipeline, &[id]);
        pipeline.start_enrichment(&plugin, &plugin.manifest.enrichers[0]);
        finish_save(&mut pipeline, &key, id);
        pipeline.poll_discovery_saves(Instant::now() + PENDING_RETRY_DELAY);
        pipeline.start_enrichment(&plugin, &second);
        assert!(
            pipeline.enrichment.contains_key(&second_key),
            "first enricher consumed the save"
        );
        finish_save(&mut pipeline, &second_key, id);
        pipeline.poll_discovery_saves(Instant::now() + PENDING_RETRY_DELAY);
        assert!(pipeline.discovery_saves.is_empty());
    }

    #[test]
    fn discovery_save_respects_pause_and_finishes_the_last_queued_item() {
        use spatial_api::TaskControlAction;
        let scratch = scratch_dir();
        let (mut pipeline, _) = camera_fixture(scratch.path(), 0, 10, fixture_layout(), 2);
        line_layout(&mut pipeline, []);
        let (plugin, key, id) = save_in_busy_layout(&mut pipeline, scratch.path());
        let decl = &plugin.manifest.enrichers[0];
        let task = enrich_task(&plugin, decl);
        pipeline.start_enrichment(&plugin, decl);
        assert!(pipeline
            .scheduler
            .control(pipeline.session, &task, TaskControlAction::Pause));
        mark_probed(&mut pipeline, &[id]);
        pipeline.start_enrichment(&plugin, decl);
        assert!(!pipeline.enrichment.contains_key(&key));
        assert!(pipeline.cached_scene().unwrap().page.points.is_empty());
        pipeline.poll_discovery_saves(Instant::now() + PENDING_RETRY_DELAY);
        let pending = pipeline.cached_scene().unwrap();
        assert_eq!(pending.page.points.len(), 1);
        assert_eq!(pending.page.points[0].image_id as u64, id);
        assert!(pending.page.points[0].group.is_some());
        assert!(pipeline
            .scheduler
            .control(pipeline.session, &task, TaskControlAction::Resume));
        pipeline.start_enrichment(&plugin, decl);
        finish_save(&mut pipeline, &key, id);
        pipeline.start_enrichment(&plugin, decl);
        let summary = pipeline.scheduler.summary(pipeline.session);
        assert!(
            summary.tasks.iter().all(|entry| entry.id != task),
            "{summary:?}"
        );
    }

    #[test]
    fn discovery_queued_approval_after_removal_never_publishes() {
        let scratch = scratch_dir();
        let (mut pipeline, _) = camera_fixture(scratch.path(), 0, 10, ControlValues::new(), 1);
        let root = scratch.path().join("media");
        let id = fs_watch::dir_identity(&root).unwrap();
        let path = root.join("approved.png");
        assert!(pipeline.discovery_roots().contains(&root));
        pipeline.catalog.roots.clear();
        assert!(pipeline
            .index_discovery(&root, &path, id, || Ok(std::fs::write(&path, b"image")?))
            .is_err());
        assert!(!path.exists());
        pipeline.catalog.roots.push(root.clone());
        std::fs::rename(&root, scratch.path().join("old")).unwrap();
        std::fs::create_dir(&root).unwrap();
        assert!(pipeline
            .index_discovery(
                &root,
                &path,
                fs_watch::dir_identity(&root).unwrap(),
                || panic!()
            )
            .is_err());
    }
    #[test]
    fn discovery_approval_survives_scan_and_prefix_ordering() {
        let scratch = scratch_dir();
        let (mut pipeline, _) = camera_fixture(scratch.path(), 0, 10, ControlValues::new(), 1);
        let root = scratch.path().join("media");
        let nested = root.join("nested");
        std::fs::create_dir(&nested).unwrap();
        let path = nested.join("approved.png");
        std::fs::write(&path, b"image").unwrap();
        let item = core_builtin::source_item(&path, &BTreeSet::new()).unwrap();
        let key = item.item_key.clone();
        let origin = pipeline.source_specs.values().next().unwrap().0.clone();
        let (tx, rx) = mpsc::sync_channel(4);
        pipeline.scan = Some(Scan {
            rx,
            cancelled: Arc::default(),
        });
        pipeline.scan_epoch.prefix(root.clone());
        pipeline
            .index_discovery(&root, &path, fs_watch::dir_identity(&root).unwrap(), || {
                Ok(())
            })
            .unwrap();
        for r in [&root, &nested] {
            let mut seen = BTreeSet::new();
            pipeline.scan_epoch.reconcile(r, true, &mut seen);
            assert!(seen.contains(&key));
        }
        tx.send(ScanEvent::Complete).unwrap();
        pipeline.poll_scan(Instant::now());
        assert_eq!(pipeline.catalog.len(), 1);
        let (tx, rx) = mpsc::sync_channel(4);
        pipeline.scan = Some(Scan {
            rx,
            cancelled: Arc::default(),
        });
        pipeline
            .index_discovery(&root, &path, fs_watch::dir_identity(&root).unwrap(), || {
                Ok(())
            })
            .unwrap();
        pipeline.scan_epoch.prefix(nested.clone());
        pipeline.catalog.remove_local_prefix(&nested);
        tx.send(ScanEvent::Items(origin, vec![item])).unwrap();
        tx.send(ScanEvent::Complete).unwrap();
        pipeline.poll_scan(Instant::now());
        assert_eq!(pipeline.catalog.len(), 0);
    }
    #[test]
    fn discovery_excludes_host_and_transfer_from_walk_and_watch() {
        let scratch = scratch_dir();
        let (pipeline, _) = camera_fixture(scratch.path(), 0, 10, ControlValues::new(), 1);
        let dirs = [
            scratch.path().join("discovery/pending"),
            pipeline
                .plugins
                .values()
                .next()
                .unwrap()
                .data_dir
                .join(spatial_api::DISCOVERY_TRANSFER),
        ];
        let excluded = pipeline.scan_exclusions();
        for dir in dirs {
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("private.png");
            std::fs::write(&path, b"image").unwrap();
            assert!(fs_watch::is_excluded_path(scratch.path(), &path, &excluded));
            core_builtin::walk_local(
                scratch.path(),
                &BTreeSet::new(),
                &excluded,
                || false,
                |item| {
                    assert_ne!(item.item_key, ItemKey::file(&path));
                    true
                },
            );
        }
    }
    #[test]
    fn periodic_local_rescan_without_changes_does_not_retrigger_layout() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 2, 1, ControlValues::new(), 2);
        let shapes = test_layout_plugin(
            scratch.path(),
            "shapes",
            "id = \"shapes\"\nname = \"Shapes\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [[layouts]]\nid = \"shapes\"\nlabel = \"Shapes\"\nfacet_inputs = [\"std.path\"]\n",
        );
        let shapes_layout_id = shapes.layout_id(&shapes.manifest.layouts[0].id);
        pipeline.plugins.clear();
        pipeline.plugins.insert(shapes.id.to_string(), shapes);
        pipeline
            .values
            .insert(LAYOUT.into(), ControlValue::Text(shapes_layout_id.clone()));
        pipeline.scan_started = true;
        pipeline.initial_scan_complete = true;

        // First poll starts the initial layout and records `layout_attempt` and
        // `layout_input_rev` for the settled inputs; finish it before rescanning.
        pipeline.poll_layout();
        let settled_attempt = pipeline
            .layout_attempt
            .clone()
            .expect("initial layout attempt recorded");
        assert!(!pipeline.discovery_active());
        pipeline.pending_layout = None;
        pipeline
            .scheduler
            .finished(pipeline.session, &layout_task(&shapes_layout_id));

        // Simulate a 30s periodic local rescan starting and finishing with the
        // exact same files (no additions, removals, or modifications).
        let origin = pipeline.source_specs.values().next().unwrap().0.clone();
        let media = scratch.path().join("media");
        let existing_items: Vec<SourceItem> = (0..2)
            .map(|index| {
                core_builtin::source_item(&media.join(format!("{index:03}.png")), &BTreeSet::new())
                    .unwrap()
            })
            .collect();
        let (tx, rx) = mpsc::sync_channel(8);
        pipeline.scan = Some(Scan {
            rx,
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        assert!(
            !pipeline.discovery_active(),
            "periodic rescan after initial discovery must not flip discovery_active"
        );
        assert!(
            pipeline.ingest_active(),
            "periodic rescan still keeps ingest_active true so large additions coalesce publications"
        );
        pipeline.poll_layout();
        assert_eq!(
            pipeline.layout_attempt.as_deref(),
            Some(settled_attempt.as_str())
        );
        assert!(
            pipeline.pending_layout.is_none(),
            "starting a periodic rescan must not launch Updating layout"
        );

        tx.send(ScanEvent::Items(origin, existing_items)).unwrap();
        tx.send(ScanEvent::Complete).unwrap();
        pipeline.poll_scan(Instant::now());
        assert!(pipeline.scan.is_none());
        assert!(!pipeline.ingest_active());
        pipeline.poll_layout();
        assert_eq!(
            pipeline.layout_attempt.as_deref(),
            Some(settled_attempt.as_str()),
            "no-op periodic rescan must not invalidate the settled layout signature"
        );
        assert!(
            pipeline.pending_layout.is_none(),
            "finishing a no-op periodic rescan must not launch Updating layout"
        );
        assert!(
            pipeline
                .scheduler
                .summary(pipeline.session)
                .tasks
                .iter()
                .all(|task| task.label != "Updating layout"),
            "no spurious Updating layout task should appear on a no-op rescan"
        );

        // When a periodic rescan actually removes files, layout DOES update.
        let (tx, rx) = mpsc::sync_channel(4);
        pipeline.scan = Some(Scan {
            rx,
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        tx.send(ScanEvent::Complete).unwrap();
        pipeline.poll_scan(Instant::now());
        pipeline.poll_layout();
        assert_ne!(
            pipeline.layout_attempt.as_deref(),
            Some(settled_attempt.as_str()),
            "a rescan that actually removes files must trigger a real layout update"
        );
    }

    #[test]
    fn unrelated_enrichment_does_not_retrigger_active_layout_but_owned_enrichment_does() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 2, 1, ControlValues::new(), 2);
        let shapes = test_layout_plugin(
            scratch.path(),
            "shapes",
            "id = \"shapes\"\nname = \"Shapes\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [[layouts]]\nid = \"shapes\"\nlabel = \"Shapes\"\nfacet_inputs = [\"std.path\"]\n",
        );
        let embeddings = test_layout_plugin(
            scratch.path(),
            "embeddings",
            "id = \"embeddings\"\nname = \"Embeddings\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [permissions]\ngpu = true\n\
             [[enrichers]]\nid = \"embeddings\"\nresources = \"gpu\"\n\
             [[enrichers.accepts]]\nrole = \"primary\"\nmime = [\"image/*\"]\naccess = [\"file_path\"]\n\
             [[layouts]]\nid = \"embeddings\"\nlabel = \"Embeddings\"\nfacet_inputs = []\n",
        );
        let shapes_id = shapes.layout_id(&shapes.manifest.layouts[0].id);
        let embeddings_id = embeddings.layout_id(&embeddings.manifest.layouts[0].id);
        let emb_decl = embeddings.manifest.enrichers[0].clone();
        let emb_target = enricher(&embeddings, &emb_decl);
        let emb_plugin_key = embeddings.id.to_string();
        pipeline.plugins.clear();
        pipeline.plugins.insert(shapes.id.to_string(), shapes);
        pipeline
            .plugins
            .insert(emb_plugin_key.clone(), embeddings.clone());
        pipeline
            .values
            .insert(LAYOUT.into(), ControlValue::Text(shapes_id.clone()));
        pipeline.scan_started = true;
        pipeline.initial_scan_complete = true;

        // Settle the initial shapes layout attempt.
        pipeline.poll_layout();
        let settled_shapes = pipeline
            .layout_attempt
            .clone()
            .expect("shapes layout attempt recorded");
        pipeline.pending_layout = None;
        pipeline
            .scheduler
            .finished(pipeline.session, &layout_task(&shapes_id));

        // Embeddings enriches an item and also emits an unrelated facet (`exif.lens`)
        // that `shapes` does not consume.
        let controls = pipeline.enrich_controls(&embeddings, None);
        let item_id = ids[0];
        let item = pipeline.catalog.item(item_id).unwrap();
        let (gen, poison_gen) = input_gens(&embeddings, &emb_decl, &emb_target, item, &controls);
        let fence = Fence {
            request_id: 1,
            worker_gen: embeddings.worker_gen,
            gen: gen.clone(),
            repr_index: 0,
            stamp: None,
        };
        assert!(pipeline.catalog.begin(item_id, &emb_target, fence.clone()));
        let permit = pipeline
            .scheduler
            .try_permit(
                pipeline.session,
                "embeddings:embeddings",
                "Embeddings",
                Lane::Gpu,
                1,
            )
            .unwrap();
        let mut attributes = BTreeMap::new();
        attributes.insert("exif.lens".into(), FacetValue::Text("50mm".into()));
        let work = EnrichWork {
            permit,
            cache_only: false,
            call: PendingCall::mock_settled(),
            fences: BTreeMap::from([(item_id, (fence.clone(), poison_gen))]),
            generation: embeddings.worker_gen,
            submit: None,
            lend_gpu_epoch: 1,
        };
        pipeline.finish_enrichment(
            &(emb_plugin_key.clone(), emb_target),
            work,
            Ok(EnrichBatchResult {
                results: vec![spatial_plugin_protocol::EnrichItemOutput {
                    item_id,
                    request_id: fence.request_id,
                    gen: fence.gen,
                    state: Some(EnricherItemState::Done),
                    attributes,
                    representations: Vec::new(),
                    scores: BTreeMap::new(),
                    background_pending: false,
                }],
                ..Default::default()
            }),
        );

        // Expire the coalescing window and re-poll while `shapes` is active.
        let past = Instant::now() - Duration::from_secs(1);
        if let Some(changes) = pipeline.plugin_layout_changes.get_mut(&emb_plugin_key) {
            changes.due = past;
        }
        if let Some(changes) = &mut pipeline.facet_layout_changes {
            changes.due = past;
        }
        pipeline.poll_layout();
        assert_eq!(
            pipeline.layout_attempt.as_deref(),
            Some(settled_shapes.as_str()),
            "unrelated embeddings enrichment and unused facets must not rerun shapes layout"
        );
        assert!(
            pipeline.pending_layout.is_none(),
            "unrelated enrichment must not start an Updating layout task for shapes"
        );
        assert!(
            pipeline
                .plugin_layout_changes
                .get(&emb_plugin_key)
                .is_some_and(|changes| !changes.ids.is_empty()),
            "embeddings' own pending layout change must remain queued until embeddings runs"
        );
        assert!(
            pipeline
                .facet_layout_changes
                .as_ref()
                .is_some_and(|changes| changes.ids.is_empty()),
            "evaluated no-op facet changes must be drained so no dead timer remains"
        );

        // Switching to `embeddings` consumes its queued plugin enrichment and
        // bumps its plugin-scoped revision.
        pipeline
            .values
            .insert(LAYOUT.into(), ControlValue::Text(embeddings_id));
        pipeline.poll_layout();
        assert_eq!(
            pipeline.plugin_layout_rev.get(&emb_plugin_key).copied(),
            Some(1),
            "active layout owning the enricher must consume its plugin enrichment update"
        );
    }

    #[test]
    fn a_layout_learns_when_its_enrichers_have_settled_every_listed_item() {
        let scratch = scratch_dir();
        let (mut pipeline, ids) = camera_fixture(scratch.path(), 2, 2, ControlValues::new(), 2);
        let embeddings = test_layout_plugin(
            scratch.path(),
            "embeddings",
            "id = \"embeddings\"\nname = \"Embeddings\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [[enrichers]]\nid = \"embeddings\"\n\
             [[enrichers.accepts]]\nrole = \"primary\"\nmime = [\"image/*\"]\naccess = [\"file_path\"]\n\
             [[layouts]]\nid = \"embeddings\"\nlabel = \"Embeddings\"\nfacet_inputs = []\n",
        );
        let layout = embeddings.layout_id(&embeddings.manifest.layouts[0].id);
        let decl = embeddings.manifest.enrichers[0].clone();
        let target = enricher(&embeddings, &decl);
        pipeline.plugins.clear();
        pipeline
            .plugins
            .insert(embeddings.id.to_string(), embeddings.clone());
        pipeline
            .values
            .insert(LAYOUT.into(), ControlValue::Text(layout.clone()));
        pipeline.scan_started = true;
        pipeline.initial_scan_complete = true;
        let controls = pipeline.enrich_controls(&embeddings, None);
        let fences: Vec<_> = ids
            .iter()
            .map(|&id| {
                let item = pipeline.catalog.item(id).unwrap();
                let (gen, _) = input_gens(&embeddings, &decl, &target, item, &controls);
                let fence = Fence {
                    request_id: 1,
                    worker_gen: embeddings.worker_gen,
                    gen,
                    repr_index: 0,
                    stamp: None,
                };
                assert!(pipeline.catalog.begin(id, &target, fence.clone()));
                fence
            })
            .collect();
        let project = |pipeline: &mut Pipeline| {
            pipeline.poll_layout();
            let work = pipeline.pending_layout.take()?;
            pipeline
                .scheduler
                .finished(pipeline.session, &layout_task(&layout));
            Some(work.slices.expect("first page").params.enrichment_settled)
        };

        // One item has its embedding, the other is still with the enricher.
        assert!(pipeline.catalog.settle(
            &target,
            failure_output(ids[0], &fences[0], EnricherItemState::Done)
        ));
        assert_eq!(project(&mut pipeline), Some(false));
        // The enricher turns out not to apply to the other one. Nothing else
        // changes, so the flag alone has to start a new projection.
        let not_applicable = EnricherItemState::NotApplicable {
            reason: "No supported representation".into(),
        };
        assert!(pipeline
            .catalog
            .settle(&target, failure_output(ids[1], &fences[1], not_applicable)));
        assert_eq!(project(&mut pipeline), Some(true));
        assert_eq!(project(&mut pipeline), None);
        // An incomplete catalog keeps the flag false even when current items are settled.
        pipeline.scan_started = false;
        assert_eq!(project(&mut pipeline), Some(false));
        pipeline.scan_started = true;
        assert_eq!(project(&mut pipeline), Some(true));
        // A new worker has answered for none of them yet.
        pipeline
            .plugins
            .get_mut(&embeddings.id.to_string())
            .unwrap()
            .worker_gen += 1;
        assert_eq!(project(&mut pipeline), Some(false));
    }

    #[test]
    fn stopping_first_scan_and_changing_extensions_preserve_initial_discovery() {
        let scratch = scratch_dir();
        let (mut pipeline, _) = camera_fixture(scratch.path(), 2, 1, ControlValues::new(), 2);

        // Pause `core:scan` before the initial walk runs: discovery must not
        // hang while stopped, nor mark `initial_scan_complete` prematurely.
        pipeline.scheduler.waiting(
            pipeline.session,
            "core:scan",
            "Scanning files",
            Lane::Scan,
            "Waiting",
        );
        assert!(pipeline.scheduler.control(
            pipeline.session,
            "core:scan",
            spatial_api::TaskControlAction::Cancel,
        ));
        pipeline.scan_started = false;
        pipeline.initial_scan_complete = false;
        pipeline.start_scan();
        assert!(pipeline.scan_started);
        assert!(
            !pipeline.initial_scan_complete,
            "stopping core:scan before the first walk must not mark initial_scan_complete"
        );
        assert!(
            !pipeline.discovery_active(),
            "a stopped scan with no active walker must not block discovery_active"
        );

        // Once resumed, the real first walk runs with discovery_active == true
        // until ScanEvent::Complete arrives.
        assert!(pipeline.scheduler.control(
            pipeline.session,
            "core:scan",
            spatial_api::TaskControlAction::Resume,
        ));
        let (tx, rx) = mpsc::sync_channel(4);
        pipeline.scan = Some(Scan {
            rx,
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        assert!(
            pipeline.discovery_active(),
            "resuming the stopped initial scan must report discovery_active while walking"
        );
        tx.send(ScanEvent::Complete).unwrap();
        pipeline.poll_scan(Instant::now());
        assert!(pipeline.initial_scan_complete);
        assert!(!pipeline.discovery_active());

        // Changing accepted plugin extensions forces a full rescan and resets
        // `initial_scan_complete` so partial additions are not presented as
        // `catalog_complete: true`.
        pipeline.extensions.insert("webp".into());
        pipeline.plugins_rev = pipeline.supervisor.plugins_rev().wrapping_sub(1);
        pipeline.refresh_plugins();
        assert!(
            !pipeline.initial_scan_complete,
            "accepted extension changes must reset initial_scan_complete for the forced rescan"
        );
    }

    #[test]
    fn unproject_fails_fast_on_zero_projection_seq_and_preserves_dispatched_layout_id() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 4, 4, fixture_layout(), 1);
        let layout_key = "demo::line";
        pipeline
            .values
            .insert(LAYOUT.into(), ControlValue::Text(layout_key.into()));
        // Seed a layout plugin declaring supports_unproject = true, but cached with projection_seq == 0.
        let mut plugin = Plugin {
            id: spatial_plugin_protocol::CanonicalPluginId::parse("builtin:demo").unwrap(),
            alias: spatial_plugin_protocol::PluginAlias::new("demo").unwrap(),
            dir: scratch.path().to_path_buf(),
            data_dir: scratch.path().to_path_buf(),
            manifest: spatial_plugin_protocol::PluginManifest::parse_toml(
                r#"schema_version = 1
id = "demo"
version = "1.0.0"
runtime = "rust"
entry = "demo"
host_api = "^1"
[[layouts]]
id = "line"
label = "Line"
supports_unproject = true
"#,
            )
            .unwrap(),
            enabled: true,
            settings: ControlValues::new(),
            config_rev: 1,
            worker_gen: 1,
            status: spatial_api::PluginStatus::Running,
            message: None,
            missed_health: None,
        };
        pipeline
            .plugins
            .insert("builtin:demo".into(), plugin.clone());
        pipeline.layouts.insert(
            layout_key.into(),
            CachedLayout {
                catalog_id: "fixture".into(),
                cache_key: String::new(),
                projection_seq: 0,
                result: LayoutProjectResult {
                    frame_id: "f0".into(),
                    ..Default::default()
                },
            },
        );
        // With projection_seq == 0, dispatch_layout_unproject must fail fast with FRAME_NOT_CACHED.
        let err = pipeline
            .dispatch_layout_unproject(
                [0.0, 0.0, 0.0],
                None,
                4,
                NeighborMetric::default(),
                NullspacePrior::default(),
                false,
                false,
            )
            .err()
            .expect("expected FRAME_NOT_CACHED");
        assert_eq!(err.0, RpcError::FRAME_NOT_CACHED);

        // When supports_unproject = false, fail fast with UNPROJECT_UNSUPPORTED.
        plugin.manifest.layouts[0].supports_unproject = false;
        pipeline.plugins.insert("builtin:demo".into(), plugin);
        let err2 = pipeline
            .dispatch_layout_unproject(
                [0.0, 0.0, 0.0],
                None,
                4,
                NeighborMetric::default(),
                NullspacePrior::default(),
                false,
                false,
            )
            .err()
            .expect("expected UNPROJECT_UNSUPPORTED");
        assert_eq!(err2.0, RpcError::UNPROJECT_UNSUPPORTED);

        // enrich_unproject_result stamps the dispatched layout_id even after switching active layout to Grid.
        pipeline
            .values
            .insert(LAYOUT.into(), ControlValue::Text(GRID.into()));
        let mut res = LayoutUnprojectResult {
            layout_id: "line".into(),
            frame_id: "f1".into(),
            coord_revision: 1,
            dimensions: None,
            embedding: None,
            neighbors: Vec::new(),
            suggested_group: None,
            coordinate_labels: [None, None, None],
            in_bounds: true,
            cell_occupied: false,
            cell_item_count: 0,
        };
        pipeline.enrich_unproject_result(&mut res, layout_key, false, &[], false);
        assert_eq!(res.layout_id, layout_key);
    }

    #[test]
    fn sources_updated_echo_on_control_submit_preserves_base_sources_and_warm_cache() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 2, 2, ControlValues::new(), 1);
        let dyn_dir = scratch.path().join("dynamic_out");
        std::fs::create_dir_all(&dyn_dir).unwrap();
        let dyn_canonical = core_builtin::canonical_local_root(&dyn_dir).unwrap();

        let base_entries_before = pipeline.base_entries.clone();
        let base_roots_before = pipeline.base_roots.clone();
        let base_catalog_before = pipeline.base_catalog_id();
        pipeline.persisted_layouts.push_front(CachedProjection {
            id: GRID.into(),
            request_key: "cached-grid".into(),
            result: LayoutProjectResult::default(),
        });

        let ensured = pipeline
            .add_dynamic_local_source(dyn_canonical, Some("Live Output".into()), true, false)
            .unwrap();
        assert!(ensured.added);
        assert_eq!(pipeline.base_entries, base_entries_before);
        assert_eq!(pipeline.base_roots, base_roots_before);
        assert_eq!(pipeline.base_catalog_id(), base_catalog_before);

        // Simulate the viewer echoing SourcesUpdated `{ sources, roots }` back
        // on the next control submit (e.g. toggling a reactive panel control).
        let mut echoed_req = pipeline.request.clone();
        echoed_req.submit_seq = pipeline.last_submit + 1;
        echoed_req.sources = ensured.sources;
        echoed_req.roots = pipeline.current_roots();
        echoed_req
            .control_values
            .insert("demo::enabled".into(), ControlValue::Bool(true));

        let rejection = pipeline.update_request(echoed_req).unwrap();
        assert!(rejection.is_none());
        assert_eq!(pipeline.base_entries, base_entries_before);
        assert_eq!(pipeline.base_roots, base_roots_before);
        assert_eq!(pipeline.base_catalog_id(), base_catalog_before);
        assert!(
            pipeline
                .persisted_layouts
                .iter()
                .any(|entry| entry.id == GRID),
            "control submit echoing dynamic sources must not clear persisted_layouts"
        );
        assert_eq!(
            pipeline.values.get("demo::enabled"),
            Some(&ControlValue::Bool(true))
        );
    }

    #[test]
    fn add_dynamic_local_source_cancels_inflight_scan_before_reconciling_new_origin() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 2, 2, ControlValues::new(), 1);
        let dyn_dir = scratch.path().join("dynamic_scan_race");
        std::fs::create_dir_all(&dyn_dir).unwrap();
        let dyn_canonical = core_builtin::canonical_local_root(&dyn_dir).unwrap();

        // Simulate a periodic local rescan already running before dynamic root approval.
        let (tx, rx) = mpsc::sync_channel(4);
        let cancelled = Arc::new(AtomicBool::new(false));
        pipeline.scan = Some(Scan {
            rx,
            cancelled: cancelled.clone(),
        });

        let ensured = pipeline
            .add_dynamic_local_source(dyn_canonical.clone(), None, true, false)
            .unwrap();
        assert!(ensured.added);
        assert!(
            cancelled.load(Ordering::Acquire),
            "in-flight scan must be cancelled when a dynamic local root is added"
        );
        assert!(pipeline.scan.is_none());

        // Even if the stale scan thread had sent Complete, the dropped receiver
        // ensures poll_scan never reconciles the newly approved origin against empty.
        assert!(tx.send(ScanEvent::Complete).is_err());
        let file = dyn_canonical.join("promoted.png");
        std::fs::write(&file, b"png").unwrap();
        let upsert = pipeline
            .upsert_session_points(
                "path:/demo",
                "demo",
                scratch.path(),
                SessionPointsUpsertParams {
                    session_id: "s1".into(),
                    coord_revision: Some(pipeline.current_coord_revision),
                    points: vec![spatial_plugin_protocol::ReactivePointUpsert {
                        local_id: "gen-1".into(),
                        status: spatial_api::PointStatus::Ready,
                        position_cube: Some([1.0, 2.0, 3.0]),
                        group: None,
                        coordinate_labels: None,
                        face_label: Some("Promoted".into()),
                        progress: Some(1.0),
                        preview_file: None,
                        local_file: None,
                        local_files: vec![file.to_string_lossy().into_owned()],
                        expected_prefix: None,
                        output_dir: Some(dyn_canonical.to_string_lossy().into_owned()),
                        facets: BTreeMap::new(),
                        pin_position: false,
                        error_detail: None,
                    }],
                },
            )
            .unwrap();
        assert_eq!(upsert.accepted.len(), 1);
        let count_before = pipeline.catalog.len();
        pipeline.poll_scan(Instant::now());
        assert_eq!(
            pipeline.catalog.len(),
            count_before,
            "promoted item in newly approved root must survive poll_scan"
        );
    }

    #[test]
    fn plugin_control_defaults_retains_reactive_controls_for_hybrid_plugins() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 2, 2, ControlValues::new(), 1);
        let hybrid = test_layout_plugin(
            scratch.path(),
            "hybrid",
            "id = \"hybrid\"\nname = \"Hybrid\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [[enrichers]]\nid = \"meta\"\n\
             [[enrichers.accepts]]\nrole = \"primary\"\nmime = [\"image/*\"]\naccess = [\"file_path\"]\n\
             [reactive]\nid = \"live\"\nhas_panel = true\n",
        );
        let plugin_key = hybrid.id.to_string();
        pipeline.sections.insert(
            (plugin_key.clone(), "enrich:meta".into()),
            vec![serde_json::json!({
                "id": "meta_sec",
                "label": "Metadata",
                "children": [
                    {"kind": "toggle", "id": "extract", "label": "Extract", "value": true}
                ]
            })],
        );
        pipeline.sections.insert(
            (plugin_key.clone(), "reactive:live".into()),
            vec![serde_json::json!({
                "id": "live_sec",
                "label": "Live",
                "children": [
                    {"kind": "toggle", "id": "live_enabled", "label": "Live", "value": false}
                ]
            })],
        );
        pipeline
            .values
            .insert("hybrid::live_enabled".into(), ControlValue::Bool(true));

        let controls = pipeline.current_plugin_controls(&hybrid, None);
        assert_eq!(
            controls.get("live_enabled"),
            Some(&ControlValue::Bool(true)),
            "reactive controls on hybrid enricher+reactive plugins must not be dropped by plugin_control_defaults"
        );
        assert_eq!(controls.get("extract"), Some(&ControlValue::Bool(true)));
    }

    #[test]
    fn embeddings_warm_restart_preserves_auto_scale_and_legacy_plane_migration() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 2, 2, ControlValues::new(), 1);
        let mut embeddings = test_layout_plugin(
            scratch.path(),
            "embeddings",
            "id = \"embeddings\"\nname = \"Embeddings\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [[layouts]]\nid = \"embeddings\"\nlabel = \"Embeddings\"\n",
        );
        embeddings.id = CanonicalPluginId::Builtin("embeddings".into());
        let alias = embeddings.alias.clone();
        let plugin_key = embeddings.id.to_string();
        pipeline
            .plugins
            .insert(plugin_key.clone(), embeddings.clone());
        pipeline.values.insert(
            composer::LAYOUT.into(),
            ControlValue::Text(format!("{alias}::embeddings")),
        );
        pipeline.sections.insert(
            (plugin_key, format!("{alias}::embeddings")),
            vec![serde_json::json!({
                "id": "axes",
                "label": "Axes",
                "children": [
                    {"kind": "segmented", "id": "dimensions", "label": "Dimensions", "value": "3d",
                     "options": [{"value": "3d", "label": "3D"}]},
                    {"kind": "segmented", "id": "sampler", "label": "Sampler", "value": "tsne",
                     "options": [{"value": "tsne", "label": "t-SNE"}]},
                    {"kind": "text", "id": "text_axis_x_pos", "label": "X+", "value": ""},
                    {"kind": "slider", "id": "scale", "label": "Scale", "value": 2.5, "minimum": 0.1, "maximum": 10.0},
                    {"kind": "toggle", "id": "even_grid", "label": "Even grid", "value": false}
                ]
            })],
        );

        // Auto-emitted scale in cached panel defaults must not look like a user-set scale.
        pipeline
            .values
            .insert(format!("{alias}::even_grid"), ControlValue::Bool(false));
        let auto_controls = pipeline.current_plugin_controls(&embeddings, None);
        assert!(
            !auto_controls.contains_key("scale"),
            "auto-emitted scale must be omitted when user has not set scale"
        );

        // Toggling even_grid clears any previously stored manual scale so warm restarts stay automatic.
        pipeline
            .values
            .insert(format!("{alias}::scale"), ControlValue::Number(7.0));
        pipeline.accept(&Submit {
            seq: 1,
            superseded: 0,
            section: format!("{alias}::axes"),
            alias: alias.to_string(),
            layout: Some(format!("{alias}::embeddings")),
            activated: format!("{alias}::even_grid"),
            changes: BTreeMap::from([(format!("{alias}::even_grid"), ControlValue::Bool(false))]),
        });
        assert!(!pipeline.values.contains_key(&format!("{alias}::scale")));

        // A hidden choice is dormant in both cache keys and requests. The
        // first re-enabled request must recover it from the saved view.
        let key = |pipeline: &Pipeline| {
            pipeline.layout_cache_key(
                &embeddings,
                "embeddings",
                None,
                &pipeline.bindings(),
                ScoreAxisPolicy::ZOverride,
            )
        };
        let off = key(&pipeline);
        let order = format!("{alias}::grid_order");
        pipeline
            .values
            .insert(order.clone(), ControlValue::Text("tight_neighbors".into()));
        // Cache key canonicalizes inactive grid_order to projection while
        // preserving the saved value in outgoing plugin controls.
        assert_eq!(off, key(&pipeline));
        assert_eq!(
            pipeline.current_plugin_controls(&embeddings, None)["grid_order"].as_text(),
            "tight_neighbors"
        );
        pipeline
            .values
            .insert(format!("{alias}::even_grid"), ControlValue::Bool(true));
        assert_eq!(
            pipeline.current_plugin_controls(&embeddings, None)["grid_order"].as_text(),
            "tight_neighbors"
        );
        let tight = key(&pipeline);
        pipeline.values.remove(&order);
        assert_ne!(tight, key(&pipeline));

        // Legacy saved view without `sampler` preserves `mode` + `text_plane` across warm restarts.
        pipeline.values.insert(
            format!("{alias}::mode"),
            ControlValue::Text("text_axes".into()),
        );
        pipeline.values.insert(
            format!("{alias}::text_plane"),
            ControlValue::Text("tsne_2d".into()),
        );
        pipeline.values.insert(
            format!("{alias}::text_axis_x_pos"),
            ControlValue::Text("east".into()),
        );
        let legacy_controls = pipeline.current_plugin_controls(&embeddings, None);
        assert!(!legacy_controls.contains_key("sampler"));
        assert_eq!(
            legacy_controls.get("mode"),
            Some(&ControlValue::Text("text_axes".into()))
        );
        assert_eq!(
            legacy_controls.get("text_plane"),
            Some(&ControlValue::Text("tsne_2d".into()))
        );
    }

    #[test]
    fn unlisted_submitted_controls_reach_next_layout_projection() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 2, 2, ControlValues::new(), 1);
        let mut embeddings = test_layout_plugin(
            scratch.path(),
            "embeddings",
            "id = \"embeddings\"\nname = \"Embeddings\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [[layouts]]\nid = \"embeddings\"\nlabel = \"Embeddings\"\n",
        );
        embeddings.id = CanonicalPluginId::Builtin("embeddings".into());
        let alias = embeddings.alias.clone();
        let plugin_key = embeddings.id.to_string();
        pipeline
            .plugins
            .insert(plugin_key.clone(), embeddings.clone());
        pipeline.values.insert(
            composer::LAYOUT.into(),
            ControlValue::Text(format!("{alias}::embeddings")),
        );
        pipeline.sections.insert(
            (plugin_key, format!("{alias}::embeddings")),
            vec![serde_json::json!({
                "id": "axes",
                "label": "Axes",
                "children": [
                    {"kind": "text", "id": "text_axis_x_pos", "label": "X+", "value": "forest"}
                ]
            })],
        );

        let mut req = pipeline.request.clone();
        req.submit_seq = 1;
        req.activated = None;
        req.control_values.insert(
            format!("{alias}::text_axis_x_exclude"),
            ControlValue::Text("sample.png".into()),
        );
        pipeline.update_request(req).unwrap();

        let controls = pipeline.current_plugin_controls(&embeddings, None);
        assert_eq!(
            controls.get("text_axis_x_exclude"),
            Some(&ControlValue::Text("sample.png".into()))
        );

        // Clearing unlisted keys (as when the exclude widget disappears) and then
        // re-submitting the same value must still forward it to the plugin.
        let prefix = format!("{alias}::");
        pipeline
            .unlisted_submitted_keys
            .retain(|key| !key.starts_with(&prefix));
        assert!(!pipeline
            .current_plugin_controls(&embeddings, None)
            .contains_key("text_axis_x_exclude"));

        let mut req2 = pipeline.request.clone();
        req2.submit_seq = 2;
        req2.activated = None;
        req2.control_values = ControlValues::from([(
            format!("{alias}::text_axis_x_exclude"),
            ControlValue::Text("sample.png".into()),
        )]);
        pipeline.update_request(req2).unwrap();
        assert_eq!(
            pipeline
                .current_plugin_controls(&embeddings, None)
                .get("text_axis_x_exclude"),
            Some(&ControlValue::Text("sample.png".into()))
        );
    }

    #[test]
    fn control_patches_defer_settlement_merge_keys_and_surface_in_effective_controls() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 2, 2, ControlValues::new(), 1);
        let mut embeddings = test_layout_plugin(
            scratch.path(),
            "embeddings",
            "id = \"embeddings\"\nname = \"Embeddings\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [[layouts]]\nid = \"embeddings\"\nlabel = \"Embeddings\"\n",
        );
        embeddings.id = CanonicalPluginId::Builtin("embeddings".into());
        let alias = embeddings.alias.clone();
        let plugin_key = embeddings.id.to_string();
        pipeline
            .plugins
            .insert(plugin_key.clone(), embeddings.clone());
        pipeline.values.insert(
            composer::LAYOUT.into(),
            ControlValue::Text(format!("{alias}::embeddings")),
        );
        pipeline.sections.insert(
            (plugin_key, format!("{alias}::embeddings")),
            vec![serde_json::json!({
                "id": "axes",
                "label": "Axes",
                "children": [
                    {"kind": "text", "id": "text_axis_x_pos", "label": "X+", "value": "forest"},
                    {"kind": "text", "id": "text_axis_y_pos", "label": "Y+", "value": "old.png"}
                ]
            })],
        );

        // First patch updates Y+ and must NOT bump applied_submit before layout completes.
        let mut req1 = pipeline.request.clone();
        req1.submit_seq = 1;
        req1.activated = None;
        req1.control_patch = ControlValues::from([(
            format!("{alias}::text_axis_y_pos"),
            ControlValue::Text("old.png, new.png".into()),
        )]);
        pipeline.update_request(req1).unwrap();
        assert_eq!(pipeline.published_submit(), 0);
        assert_eq!(
            pipeline
                .effective_plugin_controls(&embeddings)
                .get("text_axis_y_pos"),
            Some(&ControlValue::Text("old.png, new.png".into()))
        );

        // Second patch sets an unlisted X exclude while sending a stale Y+ in control_values.
        // Only control_patch merges, so Y+ is preserved and both keys appear in effective controls.
        let mut req2 = pipeline.request.clone();
        req2.submit_seq = 2;
        req2.activated = None;
        req2.control_values = ControlValues::from([(
            format!("{alias}::text_axis_y_pos"),
            ControlValue::Text("old.png".into()),
        )]);
        req2.control_patch = ControlValues::from([(
            format!("{alias}::text_axis_x_exclude"),
            ControlValue::Text("a.png".into()),
        )]);
        pipeline.update_request(req2).unwrap();
        assert_eq!(pipeline.published_submit(), 0);

        let effective = pipeline.effective_plugin_controls(&embeddings);
        assert_eq!(
            effective.get("text_axis_y_pos"),
            Some(&ControlValue::Text("old.png, new.png".into()))
        );
        assert_eq!(
            effective.get("text_axis_x_exclude"),
            Some(&ControlValue::Text("a.png".into()))
        );

        let queued = pipeline.submits.front().expect("deferred patch queued");
        let projected = pipeline.current_plugin_controls(&embeddings, Some(queued));
        assert_eq!(
            projected.get("text_axis_y_pos"),
            Some(&ControlValue::Text("old.png, new.png".into()))
        );
        assert_eq!(
            projected.get("text_axis_x_exclude"),
            Some(&ControlValue::Text("a.png".into()))
        );
    }

    #[test]
    fn default_and_inactive_grid_order_are_omitted_from_arrangement_view_key() {
        let scratch = scratch_dir();
        let (mut pipeline, _ids) = camera_fixture(scratch.path(), 2, 2, ControlValues::new(), 1);
        let mut embeddings = test_layout_plugin(
            scratch.path(),
            "embeddings",
            "id = \"embeddings\"\nname = \"Embeddings\"\ndescription = \"test\"\nversion = \"0.1.0\"\n\
             runtime = \"rust\"\nentry = \"worker\"\nhost_api = \"^1\"\ncache_version = \"1\"\n\
             [[layouts]]\nid = \"embeddings\"\nlabel = \"Embeddings\"\n",
        );
        embeddings.id = CanonicalPluginId::Builtin("embeddings".into());
        let alias = embeddings.alias.clone();
        let layout_id = format!("{alias}::embeddings");
        let plugin_key = embeddings.id.to_string();
        pipeline
            .plugins
            .insert(plugin_key.clone(), embeddings.clone());
        pipeline.plugins_rev += 1;
        pipeline.layouts.insert(
            layout_id.clone(),
            CachedLayout {
                catalog_id: String::new(),
                cache_key: String::new(),
                projection_seq: 1,
                result: LayoutProjectResult::default(),
            },
        );
        pipeline.layouts_rev += 1;
        pipeline.values.insert(
            composer::LAYOUT.into(),
            ControlValue::Text(layout_id.clone()),
        );
        let order_key = format!("{alias}::grid_order");
        let even_key = format!("{alias}::even_grid");

        let make_sections = |even: bool, order: &str| {
            vec![serde_json::json!({
                "id": "axes",
                "label": "Axes",
                "children": [
                    {"kind": "toggle", "id": "even_grid", "label": "Even grid", "value": even, "persist": "view"},
                    {"kind": "segmented", "id": "grid_order", "label": "Order", "value": order,
                     "disabled": !even, "persist": "view",
                     "options": [{"value": "projection", "label": "Projection"}, {"value": "tight_neighbors", "label": "Tight neighbors"}]}
                ]
            })]
        };

        // Pre-existing Even grid (no grid_order widget) vs default Projection must share exact key.
        pipeline.sections.insert(
            (plugin_key.clone(), layout_id.clone()),
            vec![serde_json::json!({
                "id": "axes",
                "label": "Axes",
                "children": [
                    {"kind": "toggle", "id": "even_grid", "label": "Even grid", "value": true, "persist": "view"}
                ]
            })],
        );
        pipeline.sections_rev += 1;
        let pre_upgrade_key = pipeline.scene().unwrap().view_key.canonical_json();

        pipeline.sections.insert(
            (plugin_key.clone(), layout_id.clone()),
            make_sections(true, "projection"),
        );
        pipeline.sections_rev += 1;
        let default_scene = pipeline.scene().unwrap();
        assert!(!default_scene.view_key.view_values.contains_key(&order_key));
        assert_eq!(default_scene.view_key.canonical_json(), pre_upgrade_key);

        // Active Tight neighbors adds grid_order to view_values.
        pipeline.sections.insert(
            (plugin_key.clone(), layout_id.clone()),
            make_sections(true, "tight_neighbors"),
        );
        pipeline.sections_rev += 1;
        pipeline
            .values
            .insert(even_key.clone(), ControlValue::Bool(true));
        pipeline.values.insert(
            order_key.clone(),
            ControlValue::Text("tight_neighbors".into()),
        );
        let tight_scene = pipeline.scene().unwrap();
        assert_eq!(
            tight_scene.view_key.view_values.get(&order_key),
            Some(&ControlValue::Text("tight_neighbors".into()))
        );
        assert_ne!(tight_scene.view_key.canonical_json(), pre_upgrade_key);

        // Even grid off omits disabled grid_order from view_values even when tight_neighbors is saved.
        pipeline.sections.insert(
            (plugin_key, layout_id),
            make_sections(false, "tight_neighbors"),
        );
        pipeline.sections_rev += 1;
        pipeline.values.insert(even_key, ControlValue::Bool(false));
        let off_scene = pipeline.scene().unwrap();
        assert!(!off_scene.view_key.view_values.contains_key(&order_key));
    }
}
