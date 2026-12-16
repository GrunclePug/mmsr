//! Stable item identities, per-origin contributions, and fenced enrichment.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{self, Write};
use std::ops::Bound::{Excluded, Unbounded};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spatial_api::{
    ControlValue, ControlValues, PointGroup, PointStatus, ProjectionPoint, WebMedia,
};
use spatial_plugin_protocol::content::{match_representations, SelectorMatch};
use spatial_plugin_protocol::{
    AcceptSelector, CatalogOrigin, CatalogRecord, CatalogSnapshot, CatalogSnapshotParams,
    ContentStamp, EnrichBatchItem, EnrichItemOutput, EnricherItemState, FacetColumn, FacetSchema,
    FacetValue, FacetValueKind, ItemKey, LayoutPointOutput, ReactivePointUpsert, Representation,
    RepresentationAccess, RepresentationRole, RpcError, ScoreAxisPolicy, SourceItem,
    UpsertedPointReceipt, MAX_CATALOG_SNAPSHOT_ITEMS, MAX_FRAME_BYTES,
};

use crate::reactive::ReactiveOccupancyPoint;
use crate::warm_cache::{CachedItem, MAX_ITEMS};

const CATALOG_PAGE_BYTES: usize = 8 * 1024 * 1024;
// Reserve space for the JSON-RPC response envelope.
const CATALOG_FRAME_BYTES: usize = MAX_FRAME_BYTES - 1024;

/// Maximum points accepted in a single `host.session_points_upsert` batch.
pub const MAX_REACTIVE_BATCH: usize = 64;

/// Maximum concurrent active non-`Ready` placeholders per plugin.
/// Promoted `Ready` items are uncapped.
pub const MAX_ACTIVE_PLACEHOLDERS_PER_PLUGIN: usize = 128;

/// Maximum concurrent active non-`Ready` placeholders across the entire session.
/// Promoted `Ready` items are uncapped.
pub const MAX_ACTIVE_PLACEHOLDERS_PER_SESSION: usize = 256;

/// Maximum serialized metadata byte size allowed on a single reactive point upsert.
pub const MAX_REACTIVE_METADATA_BYTES: usize = 16 * 1024;

/// Upper bound for `PointGroup::index` coordinates to prevent sparse-grid OOM.
pub const MAX_GROUP_SLOT_RANK: u32 = 65_536;

/// Maximum file size allowed for a `Generating` preview image (32 MiB).
pub const MAX_PREVIEW_BYTES: u64 = 32 * 1024 * 1024;

/// Reactive overlay metadata kept separate from core source provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct ReactiveItemState {
    pub plugin_id: String,
    pub local_id: String,
    pub status: PointStatus,
    pub placement_coord_revision: Option<u64>,
    pub position_cube: Option<[f32; 3]>,
    pub group: Option<PointGroup>,
    pub coordinate_labels: Option<[Option<String>; 3]>,
    pub face_label: Option<String>,
    pub progress: Option<f32>,
    pub preview_file: Option<PathBuf>,
    pub expected_file: Option<PathBuf>,
    pub expected_prefix: Option<(PathBuf, String)>,
    pub promoted_file: Option<PathBuf>,
    pub pin_position: bool,
    pub provisional_position: bool,
    pub error_detail: Option<String>,
    pub facets: BTreeMap<String, FacetValue>,
    pub created_at: Instant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExpectedPrefixWatch {
    output_dir: PathBuf,
    prefix: String,
    created_at: Instant,
    plugin_id: String,
}

/// Incremental patch description for `LookupIndex` consumers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LookupPatch {
    None,
    FullRebuild,
    Keys(BTreeSet<ItemKey>),
}

/// Errors returned by reactive placeholder upsert / promotion operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReactiveCatalogError {
    InvalidParams(String),
    StaleCoordRevision(String),
    PermissionDenied(String),
    CapExceeded(String),
    Conflict(String),
}

impl ReactiveCatalogError {
    pub fn rpc_code(&self) -> i64 {
        match self {
            Self::InvalidParams(_) | Self::CapExceeded(_) => RpcError::INVALID_PARAMS,
            Self::StaleCoordRevision(_) => RpcError::STALE_COORD_REVISION,
            Self::PermissionDenied(_) | Self::Conflict(_) => RpcError::PERMISSION_DENIED,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Self::InvalidParams(msg)
            | Self::StaleCoordRevision(msg)
            | Self::PermissionDenied(msg)
            | Self::CapExceeded(msg)
            | Self::Conflict(msg) => msg,
        }
    }
}

/// Output of a reactive batch upsert, including receipts and any absorbed
/// watcher-created temporary file keys that should be tombstoned in stream deltas.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReactiveUpsertOutcome {
    pub accepted: Vec<UpsertedPointReceipt>,
    pub absorbed_removals: Vec<ItemKey>,
    pub promoted_ids: Vec<u64>,
}

/// Builds the collision-free canonical reactive item key `reactive:<hash12>:<local_id>`.
pub fn reactive_item_key(
    plugin_id: &str,
    local_id: &str,
) -> std::result::Result<ItemKey, ReactiveCatalogError> {
    validate_reactive_local_id(local_id)?;
    let hash = short_plugin_hash(plugin_id);
    ItemKey::parse(format!("reactive:{hash}:{local_id}"))
        .map_err(|err| ReactiveCatalogError::InvalidParams(err.to_string()))
}

fn validate_reactive_local_id(local_id: &str) -> std::result::Result<(), ReactiveCatalogError> {
    if local_id.is_empty() || local_id.len() > 128 {
        return Err(ReactiveCatalogError::InvalidParams(
            "reactive local_id must be 1..=128 characters".into(),
        ));
    }
    if !local_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(ReactiveCatalogError::InvalidParams(
            "reactive local_id must match [A-Za-z0-9._-] (colons are forbidden)".into(),
        ));
    }
    Ok(())
}

fn short_plugin_hash(plugin_id: &str) -> String {
    let digest = hex::encode(Sha256::digest(plugin_id.as_bytes()));
    digest[..12].to_owned()
}

fn reactive_origin(plugin_id: &str) -> Origin {
    Origin {
        order: usize::MAX,
        plugin_id: format!("reactive:{plugin_id}"),
        alias: "reactive".into(),
    }
}

pub type Attachments = Vec<(u32, Vec<u8>)>;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub struct Origin {
    pub order: usize,
    pub plugin_id: String,
    pub alias: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Enricher {
    pub alias: String,
    pub id: String,
    pub priority: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fence {
    pub request_id: u64,
    pub worker_gen: u64,
    pub gen: String,
    pub repr_index: usize,
    pub stamp: Option<ContentStamp>,
}

#[derive(Debug, Clone)]
struct Enrichment {
    fence: Option<Fence>,
    input: Option<Representation>,
    state: EnricherItemState,
    attributes: BTreeMap<String, FacetValue>,
    scores: BTreeMap<String, f32>,
    representations: Vec<Representation>,
}

#[derive(Debug, Clone)]
struct FileIdentity {
    raw_path: String,
    raw_stamp: Option<ContentStamp>,
    path: PathBuf,
    stamp: Option<ContentStamp>,
}

impl FileIdentity {
    fn resolve(path: &str, stamp: Option<&ContentStamp>, cached: Option<&Self>) -> Self {
        if let Some(cached) = cached.filter(|cached| {
            stamp.is_some() && cached.raw_path == path && cached.raw_stamp.as_ref() == stamp
        }) {
            return cached.clone();
        }
        let raw_path = Path::new(path);
        Self {
            raw_path: path.to_owned(),
            raw_stamp: stamp.cloned(),
            path: raw_path
                .canonicalize()
                .unwrap_or_else(|_| raw_path.to_owned()),
            stamp: stamp
                .cloned()
                .or_else(|| crate::core_builtin::file_stamp(raw_path).ok()),
        }
    }

    fn changed(previous: Option<&Self>, next: Option<&Self>) -> bool {
        previous.map(|file| (&file.path, &file.stamp)) != next.map(|file| (&file.path, &file.stamp))
    }
}

#[derive(Debug)]
pub struct Item {
    pub id: u64,
    pub key: ItemKey,
    pub item_rev: u64,
    pub media_rev: u64,
    pub primary_rev: u64,
    primary_identity: Option<FileIdentity>,
    face_identity: Option<FileIdentity>,
    discovery_ordinal: usize,
    created_at: Instant,
    pub facet_rev: u64,
    facet_revisions: BTreeMap<String, u64>,
    sources: Vec<(Contribution, SourceItem)>,
    enrichment: BTreeMap<Enricher, Enrichment>,
    probe_facets: BTreeMap<String, FacetValue>,
    probe_reprs: Vec<Representation>,
    reactive_facets: BTreeMap<String, FacetValue>,
    preview_file: Option<String>,
}

type Contribution = (Origin, ItemKey);

fn origin_rank(order: &BTreeMap<usize, usize>, (origin, _): &Contribution) -> (usize, usize) {
    (
        order.get(&origin.order).copied().unwrap_or(origin.order),
        origin.order,
    )
}

#[derive(Debug, Default)]
pub struct Catalog {
    pub roots: Vec<PathBuf>,
    items: BTreeMap<ItemKey, Item>,
    ids: BTreeMap<u64, ItemKey>,
    contributions: BTreeMap<Contribution, ItemKey>,
    cap_table: Vec<String>,
    cap_index: BTreeMap<String, u16>,
    identities: Identities,
    pub revision: u64,
    pub(crate) dirty_probes: VecDeque<u64>,
    pub(crate) source_revision: u64,
    pub(crate) output_revision: u64,
    pub(crate) lookup_revision: u64,
    order_revision: u64,
    // Indices into the live items in BTreeMap key order.
    ordered: RefCell<((u64, u64), Vec<usize>)>,
    next_discovery_ordinal: usize,
    live_count: usize,
    ready_count: usize,
    origin_order: BTreeMap<usize, usize>,
    /// Separate reactive placeholder/overlay state keyed by `ItemId`.
    reactive: BTreeMap<u64, ReactiveItemState>,
    /// Canonical local path -> promoted reactive `ItemId` (keeps `point_key` & `ItemId` stable).
    file_aliases: BTreeMap<PathBuf, u64>,
    /// Canonical pre-declared expected path on a non-`Ready` placeholder -> placeholder `ItemId`.
    expected_file_index: BTreeMap<PathBuf, u64>,
    /// Expected filename prefix watches for Subcase B2 strict-timestamp absorption.
    expected_prefixes: BTreeMap<u64, ExpectedPrefixWatch>,
    /// Incrementally dirtied item keys for O(delta) `LookupIndex` patching.
    dirty_lookup_keys: BTreeSet<ItemKey>,
    /// Forces a full `LookupIndex` rebuild after bulk catalog operations.
    lookup_full_rebuild: bool,
    /// Incrementally dirtied `Ready` item IDs for O(delta) `EnrichColumn` patching.
    dirty_enrich_ids: BTreeSet<u64>,
    /// Monotonic clock floor so sequential default upserts have strictly ordered timestamps.
    last_clock: Option<Instant>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Identities(Arc<Mutex<IdentityState>>);

#[derive(Debug, Default)]
struct IdentityState {
    by_key: BTreeMap<ItemKey, u64>,
    used: BTreeSet<u64>,
    next: u64,
}

impl Identities {
    fn resolve(&self, key: &ItemKey) -> u64 {
        self.0.lock().expect("item identities").resolve(key)
    }

    fn release(&self, key: &ItemKey) {
        let mut state = self.0.lock().expect("item identities");
        if let Some(id) = state.by_key.remove(key) {
            state.used.remove(&id);
        }
    }

    pub(crate) fn snapshot(&self) -> BTreeMap<ItemKey, u64> {
        self.0
            .lock()
            .expect("item identities")
            .by_key
            .iter()
            .take(MAX_ITEMS)
            .map(|(key, &id)| (key.clone(), id))
            .collect()
    }

    pub(crate) fn restore(&self, saved: BTreeMap<ItemKey, u64>) -> BTreeMap<u64, u64> {
        let mut state = self.0.lock().expect("item identities");
        for (key, &id) in &saved {
            if id != 0 && !state.by_key.contains_key(key) && state.used.insert(id) {
                state.by_key.insert(key.clone(), id);
            }
        }
        saved
            .into_iter()
            .map(|(key, id)| (id, state.resolve(&key)))
            .collect()
    }
}

impl IdentityState {
    fn resolve(&mut self, key: &ItemKey) -> u64 {
        if let Some(&id) = self.by_key.get(key) {
            return id;
        }
        loop {
            self.next += 1;
            if self.used.insert(self.next) {
                self.by_key.insert(key.clone(), self.next);
                return self.next;
            }
        }
    }
}

pub fn approved_path(path: &Path, roots: &[PathBuf]) -> Option<PathBuf> {
    let canonical = path.canonicalize().ok()?;
    roots
        .iter()
        .any(|root| canonical.starts_with(root) && (canonical != *root || canonical.is_file()))
        .then_some(canonical)
}

pub(crate) fn local_source_paths(config: &ControlValues) -> impl Iterator<Item = &Path> {
    let path = |key| match config.get(key) {
        Some(ControlValue::Text(value)) => Some(value.as_str()),
        _ => None,
    };
    path("path")
        .into_iter()
        .chain(path("roots").into_iter().flat_map(str::lines))
        .map(str::trim)
        .filter(|value| !value.is_empty() && !value.contains("://"))
        .map(Path::new)
}

pub(crate) fn validated_source_roots(
    configured: &ControlValues,
    normalized: &ControlValues,
) -> BTreeSet<PathBuf> {
    let canonical = |config| {
        local_source_paths(config)
            .filter_map(|path| {
                if let Ok(relative) = path.strip_prefix("~") {
                    dirs::home_dir()?.join(relative).canonicalize().ok()
                } else {
                    path.canonicalize().ok()
                }
            })
            .collect::<BTreeSet<_>>()
    };
    let configured = canonical(configured);
    canonical(normalized)
        .intersection(&configured)
        .filter_map(|path| {
            if path.is_dir() {
                Some(path.clone())
            } else if path.is_file() {
                path.parent().map(Path::to_owned)
            } else {
                None
            }
        })
        .collect()
}

impl Catalog {
    pub(crate) fn with_identities(identities: Identities) -> Self {
        Self {
            identities,
            ..Self::default()
        }
    }

    pub fn items(&self) -> impl Iterator<Item = &Item> {
        self.items.values().filter(|item| !item.sources.is_empty())
    }

    pub(crate) fn inspection_page(
        &self,
        session_id: &str,
        params: &CatalogSnapshotParams,
    ) -> Result<CatalogSnapshot> {
        if let Some(key) = &params.item_key {
            let item = ItemKey::parse(key.as_str())
                .ok()
                .and_then(|key| self.by_key(&key));
            return self.inspection_page_from(session_id, item.into_iter(), 1, CATALOG_PAGE_BYTES);
        }

        let after = params.after.as_deref().map(ItemKey::parse).transpose()?;
        let start = after.as_ref().map_or(Unbounded, Excluded);
        let items = self
            .items
            .range((start, Unbounded))
            .map(|(_, item)| item)
            .filter(|item| !item.sources.is_empty());
        let limit = params
            .limit
            .unwrap_or(MAX_CATALOG_SNAPSHOT_ITEMS)
            .clamp(1, MAX_CATALOG_SNAPSHOT_ITEMS);
        self.inspection_page_from(session_id, items, limit, CATALOG_PAGE_BYTES)
    }

    fn inspection_page_from<'a>(
        &self,
        session_id: &str,
        items: impl Iterator<Item = &'a Item>,
        limit: usize,
        byte_budget: usize,
    ) -> Result<CatalogSnapshot> {
        let mut page = CatalogSnapshot {
            session_id: session_id.to_owned(),
            total: self.len(),
            next_cursor: None,
            items: Vec::new(),
        };
        let mut size = json_size(&page)?;
        let mut candidates = items.peekable();
        while let Some(item) = candidates.next() {
            if page.items.len() < limit {
                let record = item.inspection_record();
                let next_size = size
                    + json_size(&serde_json::to_value(&record)?)?
                    + usize::from(!page.items.is_empty());
                // When another record follows, the cursor replaces the null in the page header.
                let cursor_size = if candidates.peek().is_some() {
                    json_size(&item.key)?.saturating_sub(4)
                } else {
                    0
                };
                let with_cursor = next_size + cursor_size;
                if page.items.is_empty() || with_cursor <= byte_budget {
                    ensure!(
                        with_cursor <= CATALOG_FRAME_BYTES,
                        "Catalog record exceeds the plugin frame limit"
                    );
                    size = next_size;
                    page.items.push(record);
                    continue;
                }
            }
            page.next_cursor = page.items.last().map(|item| item.item_key.to_string());
            break;
        }
        Ok(page)
    }

    pub(crate) fn len(&self) -> usize {
        self.live_count
    }

    /// Count of live items whose authoritative status is [`PointStatus::Ready`].
    /// Excludes active non-`Ready` reactive placeholders so enricher settlement
    /// (`column_all_settled`) never livelocks while generations are in flight.
    pub fn ready_count(&self) -> usize {
        self.ready_count
    }

    /// Live items whose status is [`PointStatus::Ready`] (eligible for layout,
    /// probing, enrichment, and unmapped docks).
    pub fn ready_items(&self) -> impl Iterator<Item = &Item> {
        self.items().filter(|item| item.is_ready())
    }

    /// Ordered live items filtered to [`PointStatus::Ready`] only.
    pub fn ordered_ready_items(&self) -> Vec<&Item> {
        self.ordered_items()
            .into_iter()
            .filter(|item| item.is_ready())
            .collect()
    }

    /// Returns `true` if `id` is live and has status [`PointStatus::Ready`].
    pub fn is_ready(&self, id: u64) -> bool {
        self.item(id).is_some_and(Item::is_ready)
    }

    /// Appends `canonical_root` to `self.roots` if not already present.
    pub fn add_root(&mut self, canonical_root: PathBuf) -> bool {
        if self.roots.contains(&canonical_root) {
            return false;
        }
        self.roots.push(canonical_root);
        true
    }

    /// Drains incremental `LookupIndex` dirty state.
    pub fn take_dirty_lookup(&mut self) -> LookupPatch {
        if self.lookup_full_rebuild {
            self.lookup_full_rebuild = false;
            self.dirty_lookup_keys.clear();
            return LookupPatch::FullRebuild;
        }
        if self.dirty_lookup_keys.is_empty() {
            LookupPatch::None
        } else {
            LookupPatch::Keys(std::mem::take(&mut self.dirty_lookup_keys))
        }
    }

    /// Peeks at `Ready` item IDs newly added or changed since the last drain.
    pub fn dirty_enrich_ids(&self) -> &BTreeSet<u64> {
        &self.dirty_enrich_ids
    }

    /// Drains incrementally dirtied `Ready` item IDs for O(delta) `EnrichColumn` updates.
    pub fn take_dirty_enrich_ids(&mut self) -> BTreeSet<u64> {
        std::mem::take(&mut self.dirty_enrich_ids)
    }

    /// Returns active reactive overlay state for `id`, if any.
    pub fn reactive_state(&self, id: u64) -> Option<&ReactiveItemState> {
        self.reactive.get(&id)
    }

    /// Exposes the read-only reactive overlay map.
    pub fn reactive_items(&self) -> &BTreeMap<u64, ReactiveItemState> {
        &self.reactive
    }

    /// Exposes canonical path -> promoted reactive `ItemId` aliases.
    pub fn file_aliases(&self) -> &BTreeMap<PathBuf, u64> {
        &self.file_aliases
    }

    /// Returns up to `max_count` active in-flight (`Generating` / `Queued`)
    /// placeholder IDs (prioritizing `Generating` before `Queued`) for
    /// `ResidentPage` pinning. `Failed`, `Unexplored`, and `Ready` items are excluded.
    pub fn active_placeholder_ids(&self, max_count: usize) -> BTreeSet<u64> {
        if max_count == 0 {
            return BTreeSet::new();
        }
        let mut active: Vec<(u8, u64)> = self
            .reactive
            .iter()
            .filter_map(|(&id, state)| {
                self.item(id)?;
                let prio = match state.status {
                    PointStatus::Generating => 0,
                    PointStatus::Queued => 1,
                    _ => return None,
                };
                Some((prio, id))
            })
            .collect();
        active.sort_unstable();
        active
            .into_iter()
            .take(max_count)
            .map(|(_, id)| id)
            .collect()
    }

    /// Collects active AND promoted `Ready` reactive point positions for `DwellGate` dedup.
    pub fn reactive_occupancy_points(&self) -> Vec<ReactiveOccupancyPoint> {
        self.reactive
            .iter()
            .filter_map(|(&id, state)| {
                self.item(id)?;
                let position_cube = state.position_cube?;
                let slot = state.group.as_ref().map(|g| {
                    [
                        i64::from(g.index[0]),
                        i64::from(g.index[1]),
                        i64::from(g.index[2]),
                    ]
                });
                Some(ReactiveOccupancyPoint {
                    position_cube,
                    slot,
                })
            })
            .collect()
    }

    fn next_timestamp(&mut self) -> Instant {
        let now = Instant::now();
        let next = match self.last_clock {
            Some(prev) if now <= prev => prev + Duration::from_nanos(1),
            _ => now,
        };
        self.last_clock = Some(next);
        next
    }

    pub fn ordered_items(&self) -> Vec<&Item> {
        let items: Vec<_> = self.items().collect();
        let order_key = (self.source_revision, self.order_revision);
        let mut ordered = self.ordered.borrow_mut();
        if ordered.0 != order_key {
            let mut indices: Vec<_> = (0..items.len()).collect();
            indices.sort_unstable_by_key(|&index| {
                let item = items[index];
                let (key, _) = item.sources.first().expect("live item");
                let order = origin_rank(&self.origin_order, key);
                (order, item.discovery_ordinal)
            });
            *ordered = (order_key, indices);
        }
        ordered.1.iter().map(|&index| items[index]).collect()
    }

    pub fn set_origin_order(&mut self, order: BTreeMap<usize, usize>) {
        if self.origin_order != order {
            self.origin_order = order;
            self.order_revision += 1;
            self.output_revision += 1;
            self.lookup_revision += 1;
            self.lookup_full_rebuild = true;
            for item in self
                .items
                .values_mut()
                .filter(|item| item.sources.len() > 1)
            {
                let compare =
                    |(left, _): &(Contribution, SourceItem),
                     (right, _): &(Contribution, SourceItem)| {
                        origin_rank(&self.origin_order, left)
                            .cmp(&origin_rank(&self.origin_order, right))
                            .then(left.1.cmp(&right.1))
                    };
                if !item
                    .sources
                    .is_sorted_by(|left, right| compare(left, right).is_le())
                {
                    let was_ready = item.is_ready();
                    let old_facets = item.facets();
                    item.sources.sort_by(compare);
                    let now_ready = item.is_ready();
                    match (was_ready, now_ready) {
                        (false, true) => self.ready_count += 1,
                        (true, false) => self.ready_count = self.ready_count.saturating_sub(1),
                        _ => {}
                    }
                    if item.invalidate_inputs(old_facets) && now_ready {
                        self.dirty_probes.push_back(item.id);
                    }
                    if now_ready {
                        self.dirty_enrich_ids.insert(item.id);
                    }
                    self.source_revision += 1;
                }
            }
            self.revision += 1;
        }
    }

    pub fn item(&self, id: u64) -> Option<&Item> {
        self.items
            .get(self.ids.get(&id)?)
            .filter(|item| !item.sources.is_empty())
    }

    pub fn by_key(&self, key: &ItemKey) -> Option<&Item> {
        self.items.get(key).filter(|item| !item.sources.is_empty())
    }

    pub fn origins(&self) -> impl Iterator<Item = &Origin> {
        self.contributions.keys().map(|(origin, _)| origin)
    }

    pub fn requeue(&mut self, id: u64, enricher: &Enricher, fence: &Fence) {
        if let Some(output) = self
            .item_mut(id)
            .and_then(|item| item.enrichment.get_mut(enricher))
        {
            if output.fence.as_ref() == Some(fence) && output.state == EnricherItemState::Pending {
                output.fence = None;
                self.revision += 1;
            }
        }
    }

    pub fn clear_pending(&mut self, id: u64, enricher: &Enricher) {
        if let Some(output) = self
            .item_mut(id)
            .and_then(|item| item.enrichment.get_mut(enricher))
        {
            if output.state == EnricherItemState::Pending {
                output.fence = None;
            }
        }
    }

    pub fn caps(&self) -> &[String] {
        &self.cap_table
    }

    pub fn upsert(&mut self, origin: &Origin, source: SourceItem) -> u64 {
        let now = self.next_timestamp();
        self.upsert_at(origin, source, now)
    }

    /// Upserts a source item with an explicit arrival timestamp `now` (used for
    /// deterministic Subcase B2 strict-recency prefix absorption).
    pub fn upsert_at(&mut self, origin: &Origin, mut source: SourceItem, now: Instant) -> u64 {
        let local_key = source.item_key.clone();
        let contribution = (origin.clone(), local_key.clone());
        let local_file = source
            .local_file
            .as_deref()
            .and_then(|path| approved_path(Path::new(path), &self.roots));
        source.local_file = local_file
            .as_ref()
            .and_then(|path| path.to_str())
            .map(str::to_owned);

        if let Some(canonical_p) = &local_file {
            // 1. Existing promoted reactive alias: update in-place with zero duplicate.
            if let Some(&alias_id) = self.file_aliases.get(canonical_p) {
                if let Some(alias_key) = self.ids.get(&alias_id).cloned() {
                    return self.upsert_key_at(contribution, source, alias_key, now);
                }
            }
            // 2. Subcase B1: pre-declared expected_file_index hit on a non-Ready placeholder.
            if origin.plugin_id == crate::core_builtin::LOCAL_FS {
                if let Some(placeholder_id) = self.expected_file_index.remove(canonical_p) {
                    if let Some(promoted_id) = self.promote_from_watcher(
                        placeholder_id,
                        origin,
                        source.clone(),
                        canonical_p.clone(),
                        now,
                    ) {
                        return promoted_id;
                    }
                }
                // 3. Subcase B2 prefix absorption: ONLY absorbs arrivals strictly newer than
                //    placeholder creation (`now > watch.created_at`).
                if let Some(placeholder_id) = self.match_expected_prefix(canonical_p, now) {
                    if let Some(promoted_id) = self.promote_from_watcher(
                        placeholder_id,
                        origin,
                        source.clone(),
                        canonical_p.clone(),
                        now,
                    ) {
                        return promoted_id;
                    }
                }
            }
        }

        let key = local_file.map_or_else(
            || {
                let prefix = local_key.as_str().split(':').next().unwrap_or_default();
                if origin.plugin_id == crate::core_builtin::LOCAL_FS
                    || (prefix == origin.alias
                        && prefix != "file"
                        && prefix != "url"
                        && prefix != "reactive")
                {
                    return local_key.clone();
                }
                if prefix == "url"
                    && self.items.get(&local_key).is_none_or(|item| {
                        item.sources
                            .iter()
                            .all(|((owner, _), _)| owner.plugin_id == origin.plugin_id)
                    })
                {
                    return local_key.clone();
                }
                let namespace = match origin.alias.as_str() {
                    "file" => "source-file",
                    "reactive" => "source-reactive",
                    other => other,
                };
                ItemKey::parse(format!("{namespace}:{local_key}")).expect("nonempty key")
            },
            |path| ItemKey::file(&path),
        );
        self.upsert_key_at(contribution, source, key, now)
    }

    fn upsert_key(&mut self, contribution: Contribution, source: SourceItem, key: ItemKey) -> u64 {
        let now = self.next_timestamp();
        self.upsert_key_at(contribution, source, key, now)
    }

    fn upsert_key_at(
        &mut self,
        contribution: Contribution,
        source: SourceItem,
        key: ItemKey,
        now: Instant,
    ) -> u64 {
        if self
            .contributions
            .get(&contribution)
            .is_some_and(|old| old != &key)
        {
            self.remove(&contribution.0, &contribution.1);
        }
        self.contributions.insert(contribution.clone(), key.clone());
        for cap in &source.caps {
            if !self.cap_index.contains_key(cap) {
                if let Ok(index) = u16::try_from(self.cap_table.len()) {
                    self.cap_table.push(cap.clone());
                    self.cap_index.insert(cap.clone(), index);
                }
            }
        }
        let item = self.items.entry(key.clone()).or_insert_with(|| {
            let id = self.identities.resolve(&key);
            self.ids.insert(id, key.clone());
            self.next_discovery_ordinal += 1;
            Item {
                id,
                key: key.clone(),
                item_rev: 0,
                media_rev: 0,
                primary_rev: 0,
                primary_identity: None,
                face_identity: None,
                discovery_ordinal: self.next_discovery_ordinal,
                created_at: now,
                facet_rev: 0,
                facet_revisions: BTreeMap::new(),
                sources: Vec::new(),
                enrichment: BTreeMap::new(),
                probe_facets: BTreeMap::new(),
                probe_reprs: Vec::new(),
                reactive_facets: BTreeMap::new(),
                preview_file: None,
            }
        });
        let existing = item
            .sources
            .iter()
            .position(|(key, _)| *key == contribution);
        if existing.is_none_or(|index| item.sources[index].1 != source) {
            let was_empty = item.sources.is_empty();
            let was_ready = !was_empty && item.is_ready();
            if was_empty {
                self.live_count += 1;
                item.created_at = now;
            }
            let old_facets = item.facets();
            if let Some(index) = existing {
                item.sources[index].1 = source;
            } else {
                let rank = origin_rank(&self.origin_order, &contribution);
                let index = item.sources.partition_point(|(key, _)| {
                    (origin_rank(&self.origin_order, key), &key.1) < (rank, &contribution.1)
                });
                item.sources.insert(index, (contribution, source));
            }
            let now_ready = item.is_ready();
            match (was_ready, now_ready) {
                (false, true) => self.ready_count += 1,
                (true, false) => self.ready_count = self.ready_count.saturating_sub(1),
                _ => {}
            }
            if item.invalidate_inputs(old_facets) && now_ready {
                self.dirty_probes.push_back(item.id);
            }
            if now_ready {
                self.dirty_enrich_ids.insert(item.id);
            }
            self.dirty_lookup_keys.insert(key);
            self.source_revision += 1;
            self.output_revision += 1;
            self.lookup_revision += 1;
            self.revision += 1;
        }
        item.id
    }

    pub fn remove(&mut self, origin: &Origin, key: &ItemKey) {
        if let Some(global) = self.contributions.remove(&(origin.clone(), key.clone())) {
            let item = self.items.get_mut(&global).expect("indexed item");
            let was_live = !item.sources.is_empty();
            let was_ready = was_live && item.is_ready();
            let old_facets = item.facets();
            item.sources
                .retain(|((owner, local), _)| owner != origin || key != local);
            let now_live = !item.sources.is_empty();
            let now_ready = now_live && item.is_ready();
            let item_id = item.id;
            if was_live && !now_live {
                self.live_count = self.live_count.saturating_sub(1);
            }
            match (was_ready, now_ready) {
                (false, true) => self.ready_count += 1,
                (true, false) => self.ready_count = self.ready_count.saturating_sub(1),
                _ => {}
            }
            if item.invalidate_inputs(old_facets) && now_ready {
                self.dirty_probes.push_back(item_id);
            }
            if !now_live {
                item.reactive_facets.clear();
                item.preview_file = None;
                self.cleanup_reactive_indices(item_id);
                self.reactive.remove(&item_id);
                self.dirty_enrich_ids.remove(&item_id);
            } else if now_ready {
                self.dirty_enrich_ids.insert(item_id);
            }
            self.dirty_lookup_keys.insert(global);
            self.source_revision += 1;
            self.output_revision += 1;
            self.lookup_revision += 1;
            self.revision += 1;
        }
    }

    pub fn reconcile(&mut self, origin: &Origin, seen: &BTreeSet<ItemKey>) {
        let missing: Vec<_> = self
            .contributions
            .keys()
            .filter_map(|(owner, key)| {
                (owner == origin && !seen.contains(key)).then_some(key.clone())
            })
            .collect();
        for key in missing {
            self.remove(origin, &key);
        }
    }

    pub fn invalidate_streams(&mut self, origin: &Origin) {
        for item in self.items.values_mut() {
            let old_facets = item.facets();
            let mut changed = false;
            for ((owner, _), source) in &mut item.sources {
                if owner == origin {
                    let count = source.representations.len();
                    source.representations.retain(|repr| !is_stream(repr));
                    changed |= count != source.representations.len();
                }
            }
            if changed {
                let probe_id =
                    (item.invalidate_inputs(old_facets) && item.is_ready()).then_some(item.id);
                self.dirty_probes.extend(probe_id);
                if item.is_ready() {
                    self.dirty_enrich_ids.insert(item.id);
                }
                self.lookup_full_rebuild = true;
                self.source_revision += 1;
                self.output_revision += 1;
                self.lookup_revision += 1;
                self.revision += 1;
            }
        }
    }

    pub(crate) fn cache_items(&self, probed: &BTreeMap<u64, u64>) -> Vec<CachedItem> {
        let mut items: Vec<_> = self.ready_items().collect();
        items.sort_unstable_by_key(|item| item.discovery_ordinal);
        items
            .into_iter()
            .take(MAX_ITEMS)
            .map(|item| {
                // Promoted reactive items have sole `core.local_fs` ownership; persist
                // them under canonical `ItemKey::file(P)` so restarts never duplicate.
                let persisted_key = if item.key.as_str().starts_with("reactive:") {
                    item.primary_path()
                        .map(|path| ItemKey::file(Path::new(path)))
                        .unwrap_or_else(|| item.key.clone())
                } else {
                    item.key.clone()
                };
                CachedItem {
                    key: persisted_key,
                    sources: item
                        .sources
                        .iter()
                        .map(|((origin, _), source)| {
                            let mut source = source.clone();
                            source.representations.retain(|repr| !is_stream(repr));
                            (origin.clone(), source)
                        })
                        .collect(),
                    primary: item
                        .primary_identity
                        .as_ref()
                        .and_then(|file| Some((file.raw_path.clone(), file.stamp.clone()?))),
                    probe: (probed.get(&item.id) == Some(&item.primary_rev))
                        .then(|| (item.probe_facets.clone(), item.probe_reprs.clone())),
                }
            })
            .collect()
    }

    pub(crate) fn restore_item(&mut self, cached: CachedItem) -> Option<(u64, u64)> {
        let mut id = None;
        for (origin, source) in cached.sources {
            let contribution = (origin, source.item_key.clone());
            id = Some(self.upsert_key(contribution, source, cached.key.clone()));
        }
        let id = id?;
        let item = self.item(id)?;
        let file = item.primary_identity.as_ref()?;
        let (path, stamp) = cached.primary?;
        if path != file.raw_path || Some(&stamp) != file.stamp.as_ref() {
            return None;
        }
        let (facets, reprs) = cached.probe?;
        self.probe(id, facets, reprs);
        Some((id, self.item(id)?.primary_rev))
    }

    pub fn probe(
        &mut self,
        id: u64,
        facets: BTreeMap<String, FacetValue>,
        reprs: Vec<Representation>,
    ) {
        if let Some(item) = self.item_mut(id) {
            if item.probe_facets != facets || item.probe_reprs != reprs {
                let reprs_changed = item.probe_reprs != reprs;
                let source_url_changed =
                    item.probe_facets.get("std.source_url") != facets.get("std.source_url");
                let old_facets = item.facets();
                item.probe_facets = facets;
                item.probe_reprs = reprs;
                item.bump_output(old_facets);
                let item_key = item.key.clone();
                let is_ready = item.is_ready();
                self.output_revision += 1;
                if is_ready {
                    self.dirty_enrich_ids.insert(id);
                }
                if reprs_changed || source_url_changed {
                    self.dirty_lookup_keys.insert(item_key);
                    self.lookup_revision += 1;
                }
                self.revision += 1;
            }
        }
    }

    pub fn add_fetched(&mut self, origin: &Origin, key: &ItemKey, repr: Representation) {
        let contribution = (origin.clone(), key.clone());
        let Some(global) = self.contributions.get(&contribution).cloned() else {
            return;
        };
        let item = self.items.get_mut(&global).expect("indexed item");
        let old_facets = item.facets();
        let source = item
            .sources
            .iter_mut()
            .find_map(|(key, source)| (*key == contribution).then_some(source))
            .expect("indexed contribution");
        if !source.representations.contains(&repr) {
            source.representations.insert(0, repr);
            let is_ready = item.is_ready();
            let item_id = item.id;
            if item.invalidate_inputs(old_facets) && is_ready {
                self.dirty_probes.push_back(item_id);
            }
            if is_ready {
                self.dirty_enrich_ids.insert(item_id);
            }
            self.dirty_lookup_keys.insert(global);
            self.source_revision += 1;
            self.output_revision += 1;
            self.lookup_revision += 1;
            self.revision += 1;
        }
    }

    fn item_mut(&mut self, id: u64) -> Option<&mut Item> {
        self.items
            .get_mut(self.ids.get(&id)?)
            .filter(|item| !item.sources.is_empty())
    }

    pub fn begin(&mut self, id: u64, enricher: &Enricher, fence: Fence) -> bool {
        let Some(item) = self.item_mut(id) else {
            return false;
        };
        if item
            .enrichment
            .get(enricher)
            .is_some_and(|old| old.fence.as_ref().is_some_and(|old| old.gen == fence.gen))
        {
            return false;
        }
        let input = item
            .representations()
            .get(fence.repr_index)
            .map(|(_, _, repr)| (*repr).clone());
        let output = item
            .enrichment
            .entry(enricher.clone())
            .or_insert_with(|| Enrichment {
                fence: None,
                input: None,
                state: EnricherItemState::Pending,
                attributes: BTreeMap::new(),
                scores: BTreeMap::new(),
                representations: Vec::new(),
            });
        output.fence = Some(fence);
        output.input = input;
        output.state = EnricherItemState::Pending;
        self.revision += 1;
        true
    }

    pub fn settle(&mut self, enricher: &Enricher, output: EnrichItemOutput) -> bool {
        let Some(item) = self.item_mut(output.item_id) else {
            return false;
        };
        let Some(pending) = item.enrichment.get(enricher) else {
            return false;
        };
        let Some(fence) = &pending.fence else {
            return false;
        };
        if pending.state != EnricherItemState::Pending
            || fence.request_id != output.request_id
            || fence.gen != output.gen
        {
            return false;
        }
        let repr = item
            .representations()
            .get(fence.repr_index)
            .map(|owned| owned.2);
        let repr = if repr == pending.input.as_ref() {
            repr
        } else if let Some(input) = &pending.input {
            item.representations()
                .into_iter()
                .find_map(|(_, _, repr)| (repr == input).then_some(repr))
        } else {
            return false;
        };
        if pending.input.is_some() && repr.is_none() {
            return false;
        }
        if let (Some(stamp @ ContentStamp::File { .. }), Some(repr)) = (&fence.stamp, repr) {
            let current = match &repr.access {
                RepresentationAccess::FilePath { path } => {
                    crate::core_builtin::file_stamp(Path::new(path)).ok()
                }
                _ => None,
            };
            if current.as_ref() != Some(stamp) {
                let old_facets = item.facets();
                let is_ready = item.is_ready();
                let item_id = item.id;
                let item_key = item.key.clone();
                let probe_id = (item.invalidate_inputs(old_facets) && is_ready).then_some(item_id);
                self.dirty_probes.extend(probe_id);
                if is_ready {
                    self.dirty_enrich_ids.insert(item_id);
                }
                self.dirty_lookup_keys.insert(item_key);
                self.source_revision += 1;
                self.output_revision += 1;
                self.lookup_revision += 1;
                self.revision += 1;
                return false;
            }
        }
        let next_state = output.state.unwrap_or(EnricherItemState::Done);
        let entry = item.enrichment.get_mut(enricher).expect("checked fence");
        let (next_attrs, next_scores, next_reprs) = if next_state == EnricherItemState::Done {
            (
                output.attributes,
                output
                    .scores
                    .into_iter()
                    .filter(|(_, score)| score.is_finite())
                    .collect(),
                output.representations,
            )
        } else if next_state != EnricherItemState::Pending {
            (BTreeMap::new(), BTreeMap::new(), Vec::new())
        } else {
            (
                entry.attributes.clone(),
                entry.scores.clone(),
                entry.representations.clone(),
            )
        };
        let outputs_changed = entry.attributes != next_attrs
            || entry.scores != next_scores
            || entry.representations != next_reprs;
        let state_changed = entry.state != next_state;
        let lookup_changed = entry.representations != next_reprs
            || entry.attributes.get("std.source_url") != next_attrs.get("std.source_url");
        if outputs_changed {
            let old_facets = item.facets();
            let entry = item.enrichment.get_mut(enricher).expect("checked fence");
            entry.state = next_state;
            entry.attributes = next_attrs;
            entry.scores = next_scores;
            entry.representations = next_reprs;
            item.bump_output(old_facets);
            let item_key = item.key.clone();
            self.output_revision += 1;
            if lookup_changed {
                self.dirty_lookup_keys.insert(item_key);
                self.lookup_revision += 1;
            }
        } else {
            entry.state = next_state;
            if state_changed {
                self.output_revision += 1;
            }
        }
        self.revision += 1;
        true
    }

    pub fn withdraw(&mut self, enricher: &Enricher) {
        for item in self.items.values_mut() {
            if item.enrichment.contains_key(enricher) {
                let old_facets = item.facets();
                let removed = item.enrichment.remove(enricher).expect("checked enricher");
                let had_outputs = !removed.attributes.is_empty()
                    || !removed.scores.is_empty()
                    || !removed.representations.is_empty();
                let had_lookup = !removed.representations.is_empty()
                    || removed.attributes.contains_key("std.source_url");
                if had_outputs {
                    item.bump_output(old_facets);
                    self.output_revision += 1;
                    if had_lookup {
                        self.lookup_full_rebuild = true;
                        self.lookup_revision += 1;
                    }
                }
                self.revision += 1;
            }
        }
    }

    pub fn point(
        &self,
        item: &Item,
        layout: &LayoutPointOutput,
        highlight: Option<&str>,
    ) -> ProjectionPoint {
        let face = item.face();
        let path = item.primary_path().unwrap_or_default().to_owned();
        let source = &item.sources.first().expect("live item").1;
        let face_path = if source.status == PointStatus::Generating {
            item.preview_file.clone().or_else(|| {
                face.and_then(file_path)
                    .filter(|face| *face != path)
                    .map(str::to_owned)
            })
        } else {
            face.and_then(file_path)
                .filter(|face| *face != path)
                .map(str::to_owned)
        };
        let facets = item.facets();
        let streamed = item.stream().is_some() && path.is_empty();
        let url = facets.get("std.source_url");
        let web = (url.is_some() || streamed).then(|| WebMedia {
            source_url: url.map_or_else(String::new, FacetValue::as_display_string),
            streamed,
            links_to: facets
                .get("std.links_to")
                .map(FacetValue::as_display_string),
        });
        let (width, height, duration_seconds) = item.dimensions(&facets, face);
        let caps = item
            .sources
            .iter()
            .map(|(_, source)| source)
            .flat_map(|source| &source.caps)
            .filter_map(|cap| self.cap_index.get(cap).copied())
            .collect::<BTreeSet<_>>();
        let reactive = self.reactive.get(&item.id);
        let face_label = if source.status != PointStatus::Ready {
            source
                .face_label
                .clone()
                .or_else(|| reactive.and_then(|r| r.error_detail.clone()))
        } else {
            (face.is_none()
                && (item.primary_path().is_none()
                    || !matches!(source.primary_kind.as_str(), "image" | "video")))
            .then(|| {
                source
                    .face_label
                    .clone()
                    .unwrap_or_else(|| source.primary_kind.clone())
            })
        };
        let progress = reactive
            .filter(|_| source.status != PointStatus::Ready)
            .and_then(|r| r.progress);
        let position_provisional =
            reactive.is_some_and(|r| r.provisional_position && !r.pin_position);
        ProjectionPoint {
            image_id: item.id as usize,
            point_key: Some(item.key.to_string()),
            path,
            face_path,
            position: layout.position,
            metric_position: layout.metric_position,
            group: layout.group.clone(),
            width,
            height,
            media_type: source.primary_kind.clone(),
            duration_seconds,
            coordinate_labels: layout.coordinate_labels.clone(),
            web,
            score: highlight.and_then(|channel| item.score(channel)),
            score_detail: None,
            status: source.status,
            semantic_target_eligible: layout.semantic_target_eligible,
            mutable_position: layout.mutable_position,
            media_rev: item.media_rev,
            primary_rev: item.primary_rev,
            caps: caps.into_iter().collect(),
            face_label,
            progress,
            position_provisional,
        }
    }

    // -----------------------------------------------------------------------
    // Reactive session placeholder overlay, promotion & local-file removal
    // -----------------------------------------------------------------------

    /// Counts active (non-`Ready`) reactive placeholders across the session and
    /// optionally for a specific plugin.
    pub fn active_placeholder_counts(&self, plugin_id: &str) -> (usize, usize) {
        let mut session_count = 0usize;
        let mut plugin_count = 0usize;
        for (&id, state) in &self.reactive {
            if state.status != PointStatus::Ready && self.item(id).is_some() {
                session_count += 1;
                if state.plugin_id == plugin_id {
                    plugin_count += 1;
                }
            }
        }
        (plugin_count, session_count)
    }

    /// Upserts a batch of reactive session points/placeholders using the catalog's
    /// monotonic clock.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_reactive_points(
        &mut self,
        plugin_id: &str,
        plugin_alias: &str,
        plugin_data_dir: Option<&Path>,
        local_origin: &Origin,
        extra_extensions: &BTreeSet<String>,
        current_coord_revision: u64,
        requested_coord_revision: Option<u64>,
        points: &[ReactivePointUpsert],
    ) -> std::result::Result<ReactiveUpsertOutcome, ReactiveCatalogError> {
        let now = self.next_timestamp();
        self.upsert_reactive_points_at(
            plugin_id,
            plugin_alias,
            plugin_data_dir,
            local_origin,
            extra_extensions,
            current_coord_revision,
            requested_coord_revision,
            points,
            now,
        )
    }

    /// Upserts a batch of reactive session points/placeholders at explicit timestamp `now`.
    ///
    /// Enforces batch/plugin/session caps on active non-`Ready` placeholders while
    /// keeping promoted `Ready` items uncapped. Promotes `Ready` items in place with
    /// sole `core.local_fs` ownership and strict recency guards on Subcase B2 absorption.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_reactive_points_at(
        &mut self,
        plugin_id: &str,
        plugin_alias: &str,
        plugin_data_dir: Option<&Path>,
        local_origin: &Origin,
        extra_extensions: &BTreeSet<String>,
        current_coord_revision: u64,
        requested_coord_revision: Option<u64>,
        points: &[ReactivePointUpsert],
        now: Instant,
    ) -> std::result::Result<ReactiveUpsertOutcome, ReactiveCatalogError> {
        self.upsert_reactive_points_with_origin_resolver(
            plugin_id,
            plugin_alias,
            plugin_data_dir,
            &|_| local_origin.clone(),
            extra_extensions,
            current_coord_revision,
            requested_coord_revision,
            points,
            now,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_reactive_points_with_origin_resolver<F>(
        &mut self,
        plugin_id: &str,
        plugin_alias: &str,
        plugin_data_dir: Option<&Path>,
        resolve_local_origin: &F,
        extra_extensions: &BTreeSet<String>,
        current_coord_revision: u64,
        requested_coord_revision: Option<u64>,
        points: &[ReactivePointUpsert],
        now: Instant,
    ) -> std::result::Result<ReactiveUpsertOutcome, ReactiveCatalogError>
    where
        F: Fn(&Path) -> Origin,
    {
        if points.len() > MAX_REACTIVE_BATCH {
            return Err(ReactiveCatalogError::CapExceeded(format!(
                "batch size {} exceeds maximum {}",
                points.len(),
                MAX_REACTIVE_BATCH
            )));
        }

        let placement_matches = requested_coord_revision == Some(current_coord_revision);
        // Atomic pre-validation pass: validate every entry before mutating catalog state.
        self.prevalidate_reactive_batch(
            plugin_id,
            plugin_data_dir,
            extra_extensions,
            placement_matches,
            points,
            now,
        )?;

        let mut outcome = ReactiveUpsertOutcome::default();
        for point in points {
            let key = reactive_item_key(plugin_id, &point.local_id)?;
            let existing_id = self.by_key(&key).map(|item| item.id);

            if point.status == PointStatus::Ready {
                let receipt = self.upsert_reactive_ready_point(
                    plugin_id,
                    plugin_alias,
                    resolve_local_origin,
                    extra_extensions,
                    current_coord_revision,
                    placement_matches,
                    &key,
                    existing_id,
                    point,
                    now,
                    &mut outcome,
                )?;
                outcome.accepted.push(receipt);
            } else {
                let receipt = self.upsert_reactive_placeholder(
                    plugin_id,
                    plugin_alias,
                    plugin_data_dir,
                    current_coord_revision,
                    placement_matches,
                    &key,
                    existing_id,
                    point,
                    now,
                )?;
                outcome.accepted.push(receipt);
            }
        }
        Ok(outcome)
    }

    fn prevalidate_reactive_batch(
        &self,
        plugin_id: &str,
        plugin_data_dir: Option<&Path>,
        extra_extensions: &BTreeSet<String>,
        placement_matches: bool,
        points: &[ReactivePointUpsert],
        now: Instant,
    ) -> std::result::Result<(), ReactiveCatalogError> {
        let (mut sim_plugin_active, mut sim_session_active) =
            self.active_placeholder_counts(plugin_id);
        let mut batch_new_placeholders: BTreeSet<ItemKey> = BTreeSet::new();
        let mut batch_promoted_ready: BTreeMap<ItemKey, PathBuf> = BTreeMap::new();
        let mut batch_claimed_files: BTreeMap<PathBuf, ItemKey> = BTreeMap::new();

        for point in points {
            validate_reactive_point_geometry(point)?;
            let key = reactive_item_key(plugin_id, &point.local_id)?;
            let existing_id = self.by_key(&key).map(|item| item.id);
            let already_exists = existing_id.is_some()
                || batch_new_placeholders.contains(&key)
                || batch_promoted_ready.contains_key(&key);
            let already_ready = batch_promoted_ready.contains_key(&key)
                || existing_id.is_some_and(|id| self.is_ready(id));

            if point.status == PointStatus::Ready {
                let raw_file = point
                    .local_file
                    .as_deref()
                    .or_else(|| point.local_files.first().map(String::as_str))
                    .ok_or_else(|| {
                        ReactiveCatalogError::InvalidParams(
                            "Ready reactive upsert requires local_file".into(),
                        )
                    })?;
                let canonical_p =
                    validate_promoted_local_file(raw_file, &self.roots, extra_extensions)?;

                if let Some(&alias_owner) = self.file_aliases.get(&canonical_p) {
                    if Some(alias_owner) != existing_id {
                        return Err(ReactiveCatalogError::Conflict(format!(
                            "file {} is already bound to another item",
                            canonical_p.display()
                        )));
                    }
                }
                if let Some(&exp_owner) = self.expected_file_index.get(&canonical_p) {
                    if Some(exp_owner) != existing_id {
                        return Err(ReactiveCatalogError::Conflict(format!(
                            "file {} is reserved by another placeholder",
                            canonical_p.display()
                        )));
                    }
                }
                if let Some(batch_owner) = batch_claimed_files.get(&canonical_p) {
                    if batch_owner != &key {
                        return Err(ReactiveCatalogError::Conflict(format!(
                            "file {} is claimed by multiple points in the same batch",
                            canonical_p.display()
                        )));
                    }
                }

                if already_ready {
                    let matches_existing = match batch_promoted_ready.get(&key) {
                        Some(prev_p) => prev_p == &canonical_p,
                        None => {
                            existing_id.is_some()
                                && self.file_aliases.get(&canonical_p).copied() == existing_id
                        }
                    };
                    if !matches_existing {
                        return Err(ReactiveCatalogError::Conflict(format!(
                            "reactive point '{}' is already Ready with a different local_file",
                            point.local_id
                        )));
                    }
                    continue;
                }

                let file_key = ItemKey::file(&canonical_p);
                let placeholder_created_at = existing_id
                    .and_then(|id| {
                        self.reactive
                            .get(&id)
                            .map(|r| r.created_at)
                            .or_else(|| self.item(id).map(|item| item.created_at))
                    })
                    .or_else(|| batch_new_placeholders.contains(&key).then_some(now));
                if let Some(existing_file_item) = self.by_key(&file_key) {
                    let is_local_fs = existing_file_item
                        .sources
                        .first()
                        .is_some_and(|((o, _), _)| o.plugin_id == crate::core_builtin::LOCAL_FS);
                    let strictly_newer = placeholder_created_at
                        .is_some_and(|ph_created| existing_file_item.created_at > ph_created);
                    if !is_local_fs || !strictly_newer {
                        return Err(ReactiveCatalogError::Conflict(format!(
                            "cannot absorb pre-existing local file {}",
                            canonical_p.display()
                        )));
                    }
                } else if build_local_source_item(&self.roots, &canonical_p, extra_extensions)
                    .is_none()
                {
                    return Err(ReactiveCatalogError::InvalidParams(format!(
                        "unsupported or unreadable local media file {}",
                        canonical_p.display()
                    )));
                }

                if batch_new_placeholders.remove(&key) {
                    sim_plugin_active = sim_plugin_active.saturating_sub(1);
                    sim_session_active = sim_session_active.saturating_sub(1);
                } else if let Some(id) = existing_id {
                    if !self.is_ready(id) {
                        sim_session_active = sim_session_active.saturating_sub(1);
                        if self
                            .reactive
                            .get(&id)
                            .is_some_and(|s| s.plugin_id == plugin_id)
                        {
                            sim_plugin_active = sim_plugin_active.saturating_sub(1);
                        }
                    }
                }
                batch_claimed_files.insert(canonical_p.clone(), key.clone());
                batch_promoted_ready.insert(key, canonical_p);
            } else {
                if already_ready {
                    return Err(ReactiveCatalogError::Conflict(format!(
                        "reactive point '{}' is already promoted to Ready",
                        point.local_id
                    )));
                }
                if !already_exists {
                    if !placement_matches {
                        return Err(ReactiveCatalogError::StaleCoordRevision(
                            "new reactive placeholder requires matching coord_revision".into(),
                        ));
                    }
                    if point.position_cube.is_none() {
                        return Err(ReactiveCatalogError::InvalidParams(
                            "new reactive placeholder requires position_cube".into(),
                        ));
                    }
                    if sim_plugin_active >= MAX_ACTIVE_PLACEHOLDERS_PER_PLUGIN {
                        return Err(ReactiveCatalogError::CapExceeded(format!(
                            "plugin active non-Ready placeholder limit ({MAX_ACTIVE_PLACEHOLDERS_PER_PLUGIN}) reached"
                        )));
                    }
                    if sim_session_active >= MAX_ACTIVE_PLACEHOLDERS_PER_SESSION {
                        return Err(ReactiveCatalogError::CapExceeded(format!(
                            "session active non-Ready placeholder limit ({MAX_ACTIVE_PLACEHOLDERS_PER_SESSION}) reached"
                        )));
                    }
                    sim_plugin_active += 1;
                    sim_session_active += 1;
                    batch_new_placeholders.insert(key.clone());
                }

                if let Some(raw) = &point.preview_file {
                    if point.status == PointStatus::Generating {
                        let _ = validate_preview_file(raw, plugin_data_dir, &self.roots)?;
                    }
                }

                if let Some(raw) = &point.local_file {
                    let exp = validate_expected_path_under_roots(raw, &self.roots)?;
                    if self
                        .file_aliases
                        .get(&exp)
                        .is_some_and(|&owner| Some(owner) != existing_id)
                        || self
                            .expected_file_index
                            .get(&exp)
                            .is_some_and(|&owner| Some(owner) != existing_id)
                        || batch_claimed_files
                            .get(&exp)
                            .is_some_and(|owner| owner != &key)
                    {
                        return Err(ReactiveCatalogError::Conflict(format!(
                            "expected file {} is already claimed by another item",
                            exp.display()
                        )));
                    }
                    if matches!(point.status, PointStatus::Queued | PointStatus::Generating) {
                        batch_claimed_files.insert(exp, key.clone());
                    }
                }

                if let (Some(dir_raw), Some(prefix)) = (&point.output_dir, &point.expected_prefix) {
                    if !prefix.is_empty() {
                        if prefix.contains('/') || prefix.contains('\\') || prefix.contains("..") {
                            return Err(ReactiveCatalogError::InvalidParams(
                                "expected_prefix must be a plain filename prefix".into(),
                            ));
                        }
                        if approved_dir_under_roots(Path::new(dir_raw), &self.roots).is_none() {
                            return Err(ReactiveCatalogError::PermissionDenied(
                                "output_dir must be inside an approved local root".into(),
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert_reactive_placeholder(
        &mut self,
        plugin_id: &str,
        plugin_alias: &str,
        plugin_data_dir: Option<&Path>,
        current_coord_revision: u64,
        placement_matches: bool,
        key: &ItemKey,
        existing_id: Option<u64>,
        point: &ReactivePointUpsert,
        now: Instant,
    ) -> std::result::Result<UpsertedPointReceipt, ReactiveCatalogError> {
        // Already-promoted Ready items cannot be downgraded back to non-Ready placeholders.
        if let Some(id) = existing_id {
            if self.is_ready(id) {
                return Err(ReactiveCatalogError::Conflict(format!(
                    "reactive point '{}' is already promoted to Ready",
                    point.local_id
                )));
            }
        } else {
            // New placeholder creation strictly requires matching coord_revision and valid position.
            if !placement_matches {
                return Err(ReactiveCatalogError::StaleCoordRevision(
                    "new reactive placeholder requires matching coord_revision".into(),
                ));
            }
            if point.position_cube.is_none() {
                return Err(ReactiveCatalogError::InvalidParams(
                    "new reactive placeholder requires position_cube".into(),
                ));
            }
            let (plugin_active, session_active) = self.active_placeholder_counts(plugin_id);
            if plugin_active >= MAX_ACTIVE_PLACEHOLDERS_PER_PLUGIN {
                return Err(ReactiveCatalogError::CapExceeded(format!(
                    "plugin active non-Ready placeholder limit ({MAX_ACTIVE_PLACEHOLDERS_PER_PLUGIN}) reached"
                )));
            }
            if session_active >= MAX_ACTIVE_PLACEHOLDERS_PER_SESSION {
                return Err(ReactiveCatalogError::CapExceeded(format!(
                    "session active non-Ready placeholder limit ({MAX_ACTIVE_PLACEHOLDERS_PER_SESSION}) reached"
                )));
            }
        }

        let validated_preview = match &point.preview_file {
            Some(raw) if point.status == PointStatus::Generating => {
                Some(validate_preview_file(raw, plugin_data_dir, &self.roots)?)
            }
            _ => None,
        };

        let expected_file = match &point.local_file {
            Some(raw) => Some(validate_expected_path_under_roots(raw, &self.roots)?),
            None => None,
        };
        if let Some(exp) = &expected_file {
            if self
                .file_aliases
                .get(exp)
                .is_some_and(|&owner| Some(owner) != existing_id)
                || self
                    .expected_file_index
                    .get(exp)
                    .is_some_and(|&owner| Some(owner) != existing_id)
            {
                return Err(ReactiveCatalogError::Conflict(format!(
                    "expected file {} is already claimed by another item",
                    exp.display()
                )));
            }
        }

        let expected_prefix = match (&point.output_dir, &point.expected_prefix) {
            (Some(dir_raw), Some(prefix)) if !prefix.is_empty() => {
                if prefix.contains('/') || prefix.contains('\\') || prefix.contains("..") {
                    return Err(ReactiveCatalogError::InvalidParams(
                        "expected_prefix must be a plain filename prefix".into(),
                    ));
                }
                let canon_dir = approved_dir_under_roots(Path::new(dir_raw), &self.roots)
                    .ok_or_else(|| {
                        ReactiveCatalogError::PermissionDenied(
                            "output_dir must be inside an approved local root".into(),
                        )
                    })?;
                Some((canon_dir, prefix.clone()))
            }
            _ => None,
        };

        let origin = reactive_origin(plugin_id);
        let contribution = (origin.clone(), key.clone());
        let qualified_facets: BTreeMap<String, FacetValue> = point
            .facets
            .iter()
            .map(|(k, v)| (qualify(plugin_alias, k), v.clone()))
            .collect();
        let preview_str = validated_preview
            .as_ref()
            .and_then(|p| p.to_str())
            .map(str::to_owned);

        let is_new = existing_id.is_none();
        let id = if let Some(id) = existing_id {
            id
        } else {
            let source = SourceItem {
                item_key: key.clone(),
                primary_kind: "image".into(),
                status: point.status,
                local_file: None,
                face_label: point
                    .face_label
                    .clone()
                    .or_else(|| point.error_detail.clone()),
                representations: Vec::new(),
                facets: BTreeMap::new(),
                caps: vec![format!("reactive:{plugin_id}")],
            };
            self.contributions.insert(contribution.clone(), key.clone());
            let item = self.items.entry(key.clone()).or_insert_with(|| {
                let id = self.identities.resolve(key);
                self.ids.insert(id, key.clone());
                self.next_discovery_ordinal += 1;
                Item {
                    id,
                    key: key.clone(),
                    item_rev: 0,
                    media_rev: 0,
                    primary_rev: 0,
                    primary_identity: None,
                    face_identity: None,
                    discovery_ordinal: self.next_discovery_ordinal,
                    created_at: now,
                    facet_rev: 0,
                    facet_revisions: BTreeMap::new(),
                    sources: Vec::new(),
                    enrichment: BTreeMap::new(),
                    probe_facets: BTreeMap::new(),
                    probe_reprs: Vec::new(),
                    reactive_facets: BTreeMap::new(),
                    preview_file: None,
                }
            });
            if item.sources.is_empty() {
                self.live_count += 1;
                item.created_at = now;
            }
            item.sources.clear();
            item.sources.push((contribution, source));
            item.reactive_facets = qualified_facets.clone();
            item.preview_file = preview_str.clone();
            item.item_rev += 1;
            item.media_rev += 1;
            let id = item.id;
            self.dirty_lookup_keys.insert(key.clone());
            self.source_revision += 1;
            self.output_revision += 1;
            self.lookup_revision += 1;
            self.revision += 1;
            id
        };

        let created_at = self.reactive.get(&id).map(|r| r.created_at).unwrap_or(now);

        if !is_new {
            let item = self.items.get_mut(key).expect("existing placeholder");
            let old_status = item.status();
            let old_preview = item.preview_file.clone();
            let old_facets = item.facets();
            let mut lookup_changed = false;

            if let Some((_, source)) = item.sources.first_mut() {
                source.status = point.status;
                if let Some(label) = &point.face_label {
                    source.face_label = Some(label.clone());
                } else if point.status == PointStatus::Failed && point.error_detail.is_some() {
                    source.face_label = point.error_detail.clone();
                }
            }
            if !qualified_facets.is_empty() {
                item.reactive_facets.extend(qualified_facets.clone());
            }
            if point.status == PointStatus::Generating {
                if preview_str.is_some() {
                    item.preview_file = preview_str.clone();
                }
            } else {
                item.preview_file = None;
            }

            let preview_changed = item.preview_file != old_preview
                || (item.preview_file.is_some() && point.preview_file.is_some());
            if preview_changed || old_status != point.status {
                item.media_rev += 1;
                if preview_changed {
                    lookup_changed = true;
                }
            }
            if item.facets() != old_facets {
                item.bump_output(old_facets);
            }
            self.output_revision += 1;
            self.revision += 1;
            if lookup_changed {
                self.dirty_lookup_keys.insert(key.clone());
                self.lookup_revision += 1;
            }
        }

        // Refresh expected_file_index and expected_prefixes cleanly (no leaks on Failed/update).
        self.cleanup_expected_indices(id);
        let active_expected_file =
            if matches!(point.status, PointStatus::Queued | PointStatus::Generating) {
                if let Some(exp) = expected_file {
                    self.expected_file_index.insert(exp.clone(), id);
                    Some(exp)
                } else {
                    None
                }
            } else {
                None
            };
        let active_expected_prefix =
            if matches!(point.status, PointStatus::Queued | PointStatus::Generating) {
                if let Some((dir, prefix)) = expected_prefix {
                    self.expected_prefixes.insert(
                        id,
                        ExpectedPrefixWatch {
                            output_dir: dir.clone(),
                            prefix: prefix.clone(),
                            created_at,
                            plugin_id: plugin_id.to_owned(),
                        },
                    );
                    Some((dir, prefix))
                } else {
                    None
                }
            } else {
                None
            };

        let prev = self.reactive.get(&id).cloned();
        let effective_pin_position =
            point.pin_position || prev.as_ref().is_some_and(|p| p.pin_position);
        let next_state = ReactiveItemState {
            plugin_id: plugin_id.to_owned(),
            local_id: point.local_id.clone(),
            status: point.status,
            placement_coord_revision: if placement_matches && point.position_cube.is_some() {
                Some(current_coord_revision)
            } else {
                prev.as_ref().and_then(|p| p.placement_coord_revision)
            },
            position_cube: if placement_matches && point.position_cube.is_some() {
                point.position_cube
            } else {
                prev.as_ref().and_then(|p| p.position_cube)
            },
            group: if placement_matches && point.group.is_some() {
                point.group.clone()
            } else {
                prev.as_ref().and_then(|p| p.group.clone())
            },
            coordinate_labels: if placement_matches && point.coordinate_labels.is_some() {
                point.coordinate_labels.clone()
            } else {
                prev.as_ref().and_then(|p| p.coordinate_labels.clone())
            },
            face_label: point
                .face_label
                .clone()
                .or_else(|| prev.as_ref().and_then(|p| p.face_label.clone())),
            progress: point.progress.or_else(|| {
                (point.status == PointStatus::Generating)
                    .then(|| prev.as_ref().and_then(|p| p.progress))
                    .flatten()
            }),
            preview_file: if point.status == PointStatus::Generating {
                validated_preview.or_else(|| prev.as_ref().and_then(|p| p.preview_file.clone()))
            } else {
                None
            },
            expected_file: active_expected_file,
            expected_prefix: active_expected_prefix,
            promoted_file: None,
            pin_position: effective_pin_position,
            provisional_position: !effective_pin_position,
            error_detail: point.error_detail.clone(),
            facets: {
                let mut merged = prev.map(|p| p.facets).unwrap_or_default();
                merged.extend(qualified_facets);
                merged
            },
            created_at,
        };
        self.reactive.insert(id, next_state);

        let media_rev = self.item(id).map_or(0, |item| item.media_rev);
        Ok(UpsertedPointReceipt {
            local_id: point.local_id.clone(),
            point_key: key.to_string(),
            image_id: id,
            status: point.status,
            media_rev,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert_reactive_ready_point<F>(
        &mut self,
        plugin_id: &str,
        plugin_alias: &str,
        resolve_local_origin: &F,
        extra_extensions: &BTreeSet<String>,
        current_coord_revision: u64,
        placement_matches: bool,
        key: &ItemKey,
        existing_id: Option<u64>,
        point: &ReactivePointUpsert,
        now: Instant,
        outcome: &mut ReactiveUpsertOutcome,
    ) -> std::result::Result<UpsertedPointReceipt, ReactiveCatalogError>
    where
        F: Fn(&Path) -> Origin,
    {
        let raw_file = point
            .local_file
            .as_deref()
            .or_else(|| point.local_files.first().map(String::as_str))
            .ok_or_else(|| {
                ReactiveCatalogError::InvalidParams(
                    "Ready reactive upsert requires local_file".into(),
                )
            })?;
        let canonical_p = validate_promoted_local_file(raw_file, &self.roots, extra_extensions)?;

        // Ownership guard: never allow cross-item alias/expected theft.
        if let Some(&alias_owner) = self.file_aliases.get(&canonical_p) {
            if Some(alias_owner) != existing_id {
                return Err(ReactiveCatalogError::Conflict(format!(
                    "file {} is already bound to another item",
                    canonical_p.display()
                )));
            }
        }
        if let Some(&exp_owner) = self.expected_file_index.get(&canonical_p) {
            if Some(exp_owner) != existing_id {
                return Err(ReactiveCatalogError::Conflict(format!(
                    "file {} is reserved by another placeholder",
                    canonical_p.display()
                )));
            }
        }

        let qualified_facets: BTreeMap<String, FacetValue> = point
            .facets
            .iter()
            .map(|(k, v)| (qualify(plugin_alias, k), v.clone()))
            .collect();

        // Already-Ready guard: idempotent on same canonical file, Conflict on a different file!
        if let Some(id) = existing_id {
            if self.is_ready(id) {
                if self.file_aliases.get(&canonical_p).copied() != Some(id) {
                    return Err(ReactiveCatalogError::Conflict(format!(
                        "reactive point '{}' is already Ready with a different local_file",
                        point.local_id
                    )));
                }
                if let Some(item) = self.items.get_mut(key) {
                    if !qualified_facets.is_empty() {
                        let old_facets = item.facets();
                        item.reactive_facets.extend(qualified_facets.clone());
                        item.bump_output(old_facets);
                        self.output_revision += 1;
                        self.revision += 1;
                    }
                }
                if let Some(state) = self.reactive.get_mut(&id) {
                    state.facets.extend(qualified_facets);
                    if point.pin_position {
                        state.pin_position = true;
                        state.provisional_position = false;
                    }
                }
                let media_rev = self.item(id).map_or(0, |item| item.media_rev);
                return Ok(UpsertedPointReceipt {
                    local_id: point.local_id.clone(),
                    point_key: key.to_string(),
                    image_id: id,
                    status: PointStatus::Ready,
                    media_rev,
                });
            }
        }

        // Check Subcase B2b: did `fs_watch` already ingest `ItemKey::file(&canonical_p)`?
        let file_key = ItemKey::file(&canonical_p);
        let placeholder_created_at = existing_id.and_then(|id| {
            self.reactive
                .get(&id)
                .map(|r| r.created_at)
                .or_else(|| self.item(id).map(|item| item.created_at))
        });

        let mut absorbed_source: Option<(Contribution, SourceItem)> = None;
        let mut absorbed_probe: Option<(BTreeMap<String, FacetValue>, Vec<Representation>)> = None;

        if let Some(existing_file_item) = self.by_key(&file_key) {
            let is_local_fs = existing_file_item
                .sources
                .first()
                .is_some_and(|((o, _), _)| o.plugin_id == crate::core_builtin::LOCAL_FS);
            // STRICT recency guard: pre-existing local files (created <= placeholder)
            // can NEVER be absorbed or hijacked!
            let strictly_newer = placeholder_created_at
                .is_some_and(|ph_created| existing_file_item.created_at > ph_created);
            if !is_local_fs || !strictly_newer {
                return Err(ReactiveCatalogError::Conflict(format!(
                    "cannot absorb pre-existing local file {}",
                    canonical_p.display()
                )));
            }

            // Atomically absorb temp_id into placeholder_id (WITHOUT transferring enrichment!).
            let temp_item = self.items.remove(&file_key).expect("live file item");
            let temp_id = temp_item.id;
            self.ids.remove(&temp_id);
            self.identities.release(&file_key);
            self.live_count = self.live_count.saturating_sub(1);
            if temp_item.is_ready() {
                self.ready_count = self.ready_count.saturating_sub(1);
            }
            self.dirty_probes.retain(|&pid| pid != temp_id);
            self.dirty_enrich_ids.remove(&temp_id);
            for (contrib, _) in &temp_item.sources {
                self.contributions.remove(contrib);
            }
            absorbed_source = temp_item.sources.into_iter().next();
            if !temp_item.probe_facets.is_empty() || !temp_item.probe_reprs.is_empty() {
                absorbed_probe = Some((temp_item.probe_facets, temp_item.probe_reprs));
            }
            self.dirty_lookup_keys.insert(file_key.clone());
            outcome.absorbed_removals.push(file_key.clone());
        }

        let (local_contrib, local_source) = match absorbed_source {
            Some(pair) => pair,
            None => {
                let source = build_local_source_item(&self.roots, &canonical_p, extra_extensions)
                    .ok_or_else(|| {
                    ReactiveCatalogError::InvalidParams(format!(
                        "unsupported or unreadable local media file {}",
                        canonical_p.display()
                    ))
                })?;
                let local_origin = resolve_local_origin(&canonical_p);
                ((local_origin, file_key.clone()), source)
            }
        };

        // Ensure item exists under `key` (preserving existing placeholder `id` and `key`).
        let (id, was_ready) = if let Some(id) = existing_id {
            let was_ready = self.is_ready(id);
            // Strip the synthetic reactive contribution so `core.local_fs` is SOLE owner!
            let react_origin = reactive_origin(plugin_id);
            self.contributions.remove(&(react_origin, key.clone()));
            (id, was_ready)
        } else {
            let item = self.items.entry(key.clone()).or_insert_with(|| {
                let id = self.identities.resolve(key);
                self.ids.insert(id, key.clone());
                self.next_discovery_ordinal += 1;
                Item {
                    id,
                    key: key.clone(),
                    item_rev: 0,
                    media_rev: 0,
                    primary_rev: 0,
                    primary_identity: None,
                    face_identity: None,
                    discovery_ordinal: self.next_discovery_ordinal,
                    created_at: now,
                    facet_rev: 0,
                    facet_revisions: BTreeMap::new(),
                    sources: Vec::new(),
                    enrichment: BTreeMap::new(),
                    probe_facets: BTreeMap::new(),
                    probe_reprs: Vec::new(),
                    reactive_facets: BTreeMap::new(),
                    preview_file: None,
                }
            });
            if item.sources.is_empty() {
                self.live_count += 1;
                item.created_at = now;
                item.reactive_facets.clear();
            }
            (item.id, false)
        };

        self.cleanup_expected_indices(id);
        for cap in &local_source.caps {
            if !self.cap_index.contains_key(cap) {
                if let Ok(index) = u16::try_from(self.cap_table.len()) {
                    self.cap_table.push(cap.clone());
                    self.cap_index.insert(cap.clone(), index);
                }
            }
        }

        self.contributions
            .insert(local_contrib.clone(), key.clone());
        self.file_aliases.insert(canonical_p.clone(), id);

        let item = self.items.get_mut(key).expect("promoted item");
        let old_facets = item.facets();
        let prev_media_rev = item.media_rev;
        item.sources.clear();
        item.sources.push((local_contrib, local_source));
        item.preview_file = None;
        if existing_id.is_none() {
            item.reactive_facets = qualified_facets.clone();
        } else {
            item.reactive_facets.extend(qualified_facets.clone());
        }
        let needs_probe = item.invalidate_inputs(old_facets);
        if let Some((pf, pr)) = absorbed_probe {
            let facets_before_probe = item.facets();
            item.probe_facets = pf;
            item.probe_reprs = pr;
            item.bump_output(facets_before_probe);
        } else if needs_probe {
            self.dirty_probes.push_back(id);
        }
        if item.media_rev == prev_media_rev {
            item.media_rev += 1;
        }
        let media_rev = item.media_rev;

        if !was_ready {
            self.ready_count += 1;
        }
        self.dirty_enrich_ids.insert(id);
        self.dirty_lookup_keys.insert(key.clone());
        self.source_revision += 1;
        self.output_revision += 1;
        self.lookup_revision += 1;
        self.revision += 1;

        let prev = self.reactive.get(&id).cloned();
        let effective_pin_position =
            point.pin_position || prev.as_ref().is_some_and(|p| p.pin_position);
        let next_state = ReactiveItemState {
            plugin_id: plugin_id.to_owned(),
            local_id: point.local_id.clone(),
            status: PointStatus::Ready,
            placement_coord_revision: if placement_matches && point.position_cube.is_some() {
                Some(current_coord_revision)
            } else {
                prev.as_ref().and_then(|p| p.placement_coord_revision)
            },
            position_cube: if placement_matches && point.position_cube.is_some() {
                point.position_cube
            } else {
                prev.as_ref().and_then(|p| p.position_cube)
            },
            group: if placement_matches && point.group.is_some() {
                point.group.clone()
            } else {
                prev.as_ref().and_then(|p| p.group.clone())
            },
            coordinate_labels: if placement_matches && point.coordinate_labels.is_some() {
                point.coordinate_labels.clone()
            } else {
                prev.as_ref().and_then(|p| p.coordinate_labels.clone())
            },
            face_label: None,
            progress: None,
            preview_file: None,
            expected_file: None,
            expected_prefix: None,
            promoted_file: Some(canonical_p),
            pin_position: effective_pin_position,
            provisional_position: !effective_pin_position
                && (prev.as_ref().is_some_and(|p| {
                    p.position_cube.is_some()
                        && p.placement_coord_revision == Some(current_coord_revision)
                }) || (placement_matches && point.position_cube.is_some())),
            error_detail: None,
            facets: {
                let mut merged = prev.map(|p| p.facets).unwrap_or_default();
                merged.extend(qualified_facets);
                merged
            },
            created_at: placeholder_created_at.unwrap_or(now),
        };
        self.reactive.insert(id, next_state);
        outcome.promoted_ids.push(id);

        Ok(UpsertedPointReceipt {
            local_id: point.local_id.clone(),
            point_key: key.to_string(),
            image_id: id,
            status: PointStatus::Ready,
            media_rev,
        })
    }

    fn match_expected_prefix(&self, canonical_p: &Path, now: Instant) -> Option<u64> {
        let file_name = canonical_p.file_name()?.to_str()?;
        self.expected_prefixes
            .iter()
            .filter(|(&id, watch)| {
                // STRICT recency guard: only absorb arrivals strictly newer than placeholder creation!
                now > watch.created_at
                    && canonical_p.starts_with(&watch.output_dir)
                    && file_name.starts_with(&watch.prefix)
                    && self.item(id).is_some_and(|item| !item.is_ready())
            })
            .min_by_key(|(&id, watch)| (watch.created_at, id))
            .map(|(&id, _)| id)
    }

    fn promote_from_watcher(
        &mut self,
        placeholder_id: u64,
        local_origin: &Origin,
        local_source: SourceItem,
        canonical_p: PathBuf,
        _now: Instant,
    ) -> Option<u64> {
        let placeholder_key = self.ids.get(&placeholder_id)?.clone();
        let state = self.reactive.get(&placeholder_id)?.clone();
        if state.status == PointStatus::Ready || self.by_key(&placeholder_key).is_none() {
            return None;
        }

        // Strip synthetic reactive origin so `core.local_fs` becomes sole owner.
        let react_origin = reactive_origin(&state.plugin_id);
        self.contributions
            .remove(&(react_origin, placeholder_key.clone()));
        self.cleanup_expected_indices(placeholder_id);

        let local_contrib = (local_origin.clone(), local_source.item_key.clone());
        for cap in &local_source.caps {
            if !self.cap_index.contains_key(cap) {
                if let Ok(index) = u16::try_from(self.cap_table.len()) {
                    self.cap_table.push(cap.clone());
                    self.cap_index.insert(cap.clone(), index);
                }
            }
        }
        self.contributions
            .insert(local_contrib.clone(), placeholder_key.clone());
        self.file_aliases
            .insert(canonical_p.clone(), placeholder_id);

        let item = self.items.get_mut(&placeholder_key)?;
        let was_ready = item.is_ready();
        let old_facets = item.facets();
        let prev_media_rev = item.media_rev;
        item.sources.clear();
        item.sources.push((local_contrib, local_source));
        item.preview_file = None;
        if item.invalidate_inputs(old_facets) {
            self.dirty_probes.push_back(placeholder_id);
        }
        if item.media_rev == prev_media_rev {
            item.media_rev += 1;
        }

        if !was_ready {
            self.ready_count += 1;
        }
        self.dirty_enrich_ids.insert(placeholder_id);
        self.dirty_lookup_keys.insert(placeholder_key);
        self.source_revision += 1;
        self.output_revision += 1;
        self.lookup_revision += 1;
        self.revision += 1;

        if let Some(entry) = self.reactive.get_mut(&placeholder_id) {
            entry.status = PointStatus::Ready;
            entry.promoted_file = Some(canonical_p);
            entry.preview_file = None;
            entry.expected_file = None;
            entry.expected_prefix = None;
            entry.progress = None;
            entry.error_detail = None;
        }

        Some(placeholder_id)
    }

    /// Removes reactive placeholders owned by `plugin_id`.
    ///
    /// Already-promoted `Ready` items owned by `core.local_fs` are NEVER deleted
    /// by a plugin remove request (only optional reactive overlay state is cleared).
    pub fn remove_reactive_points(&mut self, plugin_id: &str, local_ids: &[String]) -> Vec<String> {
        let mut removed = Vec::new();
        for local_id in local_ids {
            let Ok(key) = reactive_item_key(plugin_id, local_id) else {
                continue;
            };
            let Some(id) = self.by_key(&key).map(|item| item.id) else {
                continue;
            };
            if self.is_ready(id) {
                // Promoted Ready item belongs solely to `core.local_fs`; never delete real files!
                if let Some(state) = self.reactive.get_mut(&id) {
                    state.provisional_position = false;
                    state.pin_position = false;
                }
                continue;
            }
            let react_origin = reactive_origin(plugin_id);
            self.contributions.remove(&(react_origin, key.clone()));
            self.cleanup_reactive_indices(id);
            self.reactive.remove(&id);
            self.dirty_probes.retain(|&pid| pid != id);
            self.dirty_enrich_ids.remove(&id);
            // Physically erase unpromoted placeholder tombstones to prevent multi-hour leaks.
            if let Some(item) = self.items.remove(&key) {
                if !item.sources.is_empty() {
                    self.live_count = self.live_count.saturating_sub(1);
                }
            }
            self.ids.remove(&id);
            self.identities.release(&key);
            self.dirty_lookup_keys.insert(key);
            self.source_revision += 1;
            self.output_revision += 1;
            self.lookup_revision += 1;
            self.revision += 1;
            removed.push(local_id.clone());
        }
        removed
    }

    /// Removes a deleted local file (checking `file_aliases` and `ItemKey::file`).
    pub fn remove_local_file(&mut self, canonical_path: &Path) -> Vec<ItemKey> {
        let target_key = self
            .file_aliases
            .get(canonical_path)
            .and_then(|id| self.ids.get(id).cloned())
            .unwrap_or_else(|| ItemKey::file(canonical_path));
        let contribs: Vec<Contribution> = self
            .by_key(&target_key)
            .map(|item| {
                item.sources
                    .iter()
                    .filter(|((origin, _), _)| origin.plugin_id == crate::core_builtin::LOCAL_FS)
                    .map(|(contrib, _)| contrib.clone())
                    .collect()
            })
            .unwrap_or_default();
        if contribs.is_empty() {
            return Vec::new();
        }
        for (origin, local_key) in contribs {
            self.remove(&origin, &local_key);
        }
        if self.by_key(&target_key).is_none() {
            vec![target_key]
        } else {
            Vec::new()
        }
    }

    /// Removes all local files under a deleted or moved-out directory prefix.
    pub fn remove_local_prefix(&mut self, canonical_dir: &Path) -> Vec<ItemKey> {
        let matching: Vec<(ItemKey, Vec<Contribution>)> = self
            .items()
            .filter_map(|item| {
                let matches = item.primary_path().is_some_and(|p| {
                    let path = Path::new(p);
                    path == canonical_dir || path.starts_with(canonical_dir)
                });
                if !matches {
                    return None;
                }
                let contribs: Vec<Contribution> = item
                    .sources
                    .iter()
                    .filter(|((origin, _), _)| origin.plugin_id == crate::core_builtin::LOCAL_FS)
                    .map(|(c, _)| c.clone())
                    .collect();
                (!contribs.is_empty()).then(|| (item.key.clone(), contribs))
            })
            .collect();
        let mut removed = Vec::new();
        for (key, contribs) in matching {
            for (origin, local_key) in contribs {
                self.remove(&origin, &local_key);
            }
            if self.by_key(&key).is_none() {
                removed.push(key);
            }
        }
        removed
    }

    /// Clears provisional placement metadata once `layout.project` computes a real
    /// coordinate for a promoted `Ready` (`!pin_position`) item, removing the
    /// overlay entry so `Catalog::reactive` stays bounded (facets and file aliases
    /// remain preserved on `Item::reactive_facets` and `Catalog::file_aliases`).
    pub fn clear_provisional_after_layout(&mut self, id: u64) {
        let should_remove = self
            .reactive
            .get(&id)
            .is_some_and(|state| state.status == PointStatus::Ready && !state.pin_position);
        if should_remove {
            self.reactive.remove(&id);
        }
    }

    /// Handles a session `coord_revision` bump: prunes stale `Unexplored`
    /// placeholders and clears stale provisional coordinates on in-flight items.
    pub fn on_coord_revision_change(&mut self, new_coord_revision: u64) -> Vec<ItemKey> {
        let unexplored_to_remove: Vec<(String, String)> = self
            .reactive
            .values()
            .filter(|state| {
                state.status == PointStatus::Unexplored
                    && state.placement_coord_revision != Some(new_coord_revision)
            })
            .map(|state| (state.plugin_id.clone(), state.local_id.clone()))
            .collect();

        let mut removed_keys = Vec::new();
        for (plugin_id, local_id) in unexplored_to_remove {
            if let Ok(key) = reactive_item_key(&plugin_id, &local_id) {
                if !self
                    .remove_reactive_points(&plugin_id, &[local_id])
                    .is_empty()
                {
                    removed_keys.push(key);
                }
            }
        }

        for state in self.reactive.values_mut() {
            if state.placement_coord_revision != Some(new_coord_revision) {
                state.placement_coord_revision = None;
                state.position_cube = None;
                state.group = None;
                state.coordinate_labels = None;
                state.provisional_position = false;
            }
        }
        removed_keys
    }

    /// Transitions all in-flight `Queued`/`Generating` placeholders owned by a
    /// crashed or disabled plugin to `PointStatus::Failed` (releasing expected-file
    /// locks and `ResidentPage` protection).
    pub fn fail_plugin_placeholders(&mut self, plugin_id: &str, reason: &str) -> Vec<u64> {
        let targets: Vec<u64> = self
            .reactive
            .iter()
            .filter_map(|(&id, state)| {
                (state.plugin_id == plugin_id
                    && matches!(state.status, PointStatus::Queued | PointStatus::Generating))
                .then_some(id)
            })
            .collect();
        for &id in &targets {
            self.cleanup_expected_indices(id);
            if let Some(state) = self.reactive.get_mut(&id) {
                state.status = PointStatus::Failed;
                state.progress = None;
                state.preview_file = None;
                state.expected_file = None;
                state.expected_prefix = None;
                state.error_detail = Some(reason.to_owned());
                state.face_label = Some(reason.to_owned());
            }
            if let Some(key) = self.ids.get(&id).cloned() {
                if let Some(item) = self.items.get_mut(&key) {
                    if let Some((_, source)) = item.sources.first_mut() {
                        source.status = PointStatus::Failed;
                        source.face_label = Some(reason.to_owned());
                    }
                    item.preview_file = None;
                    item.media_rev += 1;
                }
                self.dirty_lookup_keys.insert(key);
            }
        }
        if !targets.is_empty() {
            self.output_revision += 1;
            self.lookup_revision += 1;
            self.revision += 1;
        }
        targets
    }

    fn cleanup_expected_indices(&mut self, id: u64) {
        self.expected_file_index.retain(|_, owner| *owner != id);
        self.expected_prefixes.remove(&id);
    }

    fn cleanup_reactive_indices(&mut self, id: u64) {
        self.file_aliases.retain(|_, owner| *owner != id);
        self.cleanup_expected_indices(id);
    }
}

fn validate_reactive_point_geometry(
    point: &ReactivePointUpsert,
) -> std::result::Result<(), ReactiveCatalogError> {
    validate_reactive_local_id(&point.local_id)?;
    let bytes =
        json_size(point).map_err(|err| ReactiveCatalogError::InvalidParams(err.to_string()))?;
    if bytes > MAX_REACTIVE_METADATA_BYTES {
        return Err(ReactiveCatalogError::CapExceeded(format!(
            "reactive point metadata ({bytes} bytes) exceeds limit ({MAX_REACTIVE_METADATA_BYTES})"
        )));
    }
    if let Some(pos) = point.position_cube {
        if !pos.iter().all(|c| c.is_finite()) {
            return Err(ReactiveCatalogError::InvalidParams(
                "position_cube must contain only finite coordinates".into(),
            ));
        }
    }
    if let Some(group) = &point.group {
        if !group.offset.iter().all(|c| c.is_finite()) {
            return Err(ReactiveCatalogError::InvalidParams(
                "group.offset must contain only finite coordinates".into(),
            ));
        }
        if group.index.iter().any(|&rank| rank > MAX_GROUP_SLOT_RANK) {
            return Err(ReactiveCatalogError::InvalidParams(format!(
                "group.index exceeds maximum slot rank ({MAX_GROUP_SLOT_RANK})"
            )));
        }
    }
    if let Some(progress) = point.progress {
        if !progress.is_finite() || !(0.0..=1.0).contains(&progress) {
            return Err(ReactiveCatalogError::InvalidParams(
                "progress must be finite and within 0.0..=1.0".into(),
            ));
        }
    }
    Ok(())
}

fn approved_dir_under_roots(path: &Path, roots: &[PathBuf]) -> Option<PathBuf> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return None;
    }
    let canonical = path.canonicalize().ok()?;
    roots
        .iter()
        .any(|root| canonical.starts_with(root))
        .then_some(canonical)
}

fn validate_expected_path_under_roots(
    raw: &str,
    roots: &[PathBuf],
) -> std::result::Result<PathBuf, ReactiveCatalogError> {
    let path = Path::new(raw);
    if !path.is_absolute()
        || path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(ReactiveCatalogError::InvalidParams(
            "expected local_file must be an absolute path without `..`".into(),
        ));
    }
    if std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(ReactiveCatalogError::PermissionDenied(
            "expected local_file must not be a symlink".into(),
        ));
    }
    if let Ok(canon) = path.canonicalize() {
        if roots.iter().any(|root| canon.starts_with(root)) {
            return Ok(canon);
        }
    }
    // Pre-declared file may not exist on disk yet: canonicalize its parent directory.
    let parent = path.parent().ok_or_else(|| {
        ReactiveCatalogError::InvalidParams("expected local_file has no parent directory".into())
    })?;
    let name = path.file_name().ok_or_else(|| {
        ReactiveCatalogError::InvalidParams("expected local_file has no filename".into())
    })?;
    let canon_parent = approved_dir_under_roots(parent, roots).ok_or_else(|| {
        ReactiveCatalogError::PermissionDenied(
            "expected local_file parent must lie inside an approved local root".into(),
        )
    })?;
    Ok(canon_parent.join(name))
}

fn validate_preview_file(
    raw: &str,
    plugin_data_dir: Option<&Path>,
    roots: &[PathBuf],
) -> std::result::Result<PathBuf, ReactiveCatalogError> {
    let path = Path::new(raw);
    let sym = std::fs::symlink_metadata(path).map_err(|err| {
        ReactiveCatalogError::InvalidParams(format!("preview_file unreadable: {err}"))
    })?;
    if sym.file_type().is_symlink() || !sym.is_file() {
        return Err(ReactiveCatalogError::PermissionDenied(
            "preview_file must be a regular non-symlink file".into(),
        ));
    }
    let canonical = path.canonicalize().map_err(|err| {
        ReactiveCatalogError::InvalidParams(format!("preview_file canonicalize failed: {err}"))
    })?;
    let under_root = roots.iter().any(|root| canonical.starts_with(root));
    let under_data = plugin_data_dir
        .and_then(|dir| dir.canonicalize().ok())
        .is_some_and(|dir| canonical.starts_with(dir));
    if !under_root && !under_data {
        return Err(ReactiveCatalogError::PermissionDenied(
            "preview_file must lie inside plugin data_dir or an approved local root".into(),
        ));
    }
    let is_image_preview = canonical
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .and_then(|ext| crate::core_builtin::mime_for_extension(&ext))
        .is_some_and(|mime| mime.starts_with("image/"));
    if !is_image_preview {
        return Err(ReactiveCatalogError::InvalidParams(
            "preview_file must have an image media extension".into(),
        ));
    }
    let file = crate::transport::open_approved(&canonical).map_err(|err| {
        ReactiveCatalogError::PermissionDenied(format!("preview_file open failed: {err}"))
    })?;
    let meta = file.metadata().map_err(|err| {
        ReactiveCatalogError::InvalidParams(format!("preview_file metadata failed: {err}"))
    })?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_PREVIEW_BYTES {
        return Err(ReactiveCatalogError::InvalidParams(
            "preview_file must be a non-empty file within size limits".into(),
        ));
    }
    Ok(canonical)
}

fn validate_promoted_local_file(
    raw: &str,
    roots: &[PathBuf],
    extra_extensions: &BTreeSet<String>,
) -> std::result::Result<PathBuf, ReactiveCatalogError> {
    let path = Path::new(raw);
    let sym = std::fs::symlink_metadata(path).map_err(|err| {
        ReactiveCatalogError::InvalidParams(format!("promoted local_file unreadable: {err}"))
    })?;
    if sym.file_type().is_symlink() || !sym.is_file() {
        return Err(ReactiveCatalogError::PermissionDenied(
            "promoted local_file must be a regular non-symlink file".into(),
        ));
    }
    let canonical = approved_path(path, roots).ok_or_else(|| {
        ReactiveCatalogError::PermissionDenied(
            "promoted local_file must lie inside an approved local root".into(),
        )
    })?;
    if !crate::fs_watch::is_supported_media_path(&canonical, extra_extensions) {
        return Err(ReactiveCatalogError::InvalidParams(
            "promoted local_file has an unsupported media extension".into(),
        ));
    }
    let file = crate::transport::open_approved(&canonical).map_err(|err| {
        ReactiveCatalogError::PermissionDenied(format!("promoted local_file open failed: {err}"))
    })?;
    let meta = file.metadata().map_err(|err| {
        ReactiveCatalogError::InvalidParams(format!("promoted local_file metadata failed: {err}"))
    })?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(ReactiveCatalogError::InvalidParams(
            "promoted local_file must be a non-empty regular file".into(),
        ));
    }
    Ok(canonical)
}

fn build_local_source_item(
    roots: &[PathBuf],
    canonical_file: &Path,
    extra_extensions: &BTreeSet<String>,
) -> Option<SourceItem> {
    let matching_root = roots
        .iter()
        .filter(|root| canonical_file.starts_with(root))
        .max_by_key(|root| root.as_os_str().len());
    if let Some(root) = matching_root {
        if let Some(item) =
            crate::fs_watch::source_item_in_root(root, canonical_file, extra_extensions)
        {
            return Some(item);
        }
    }
    crate::core_builtin::source_item(canonical_file, extra_extensions)
}

fn json_size(value: &impl Serialize) -> serde_json::Result<usize> {
    #[derive(Default)]
    struct Size(usize);

    impl Write for Size {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut size = Size::default();
    serde_json::to_writer(&mut size, value)?;
    Ok(size.0)
}

fn is_stream(repr: &Representation) -> bool {
    matches!(repr.access, RepresentationAccess::PluginStream { .. })
}

fn file_path(repr: &Representation) -> Option<&str> {
    match &repr.access {
        RepresentationAccess::FilePath { path } if !path.is_empty() => Some(path),
        _ => None,
    }
}

impl Item {
    /// Authoritative lifecycle status of this item (`sources[0].status`).
    pub fn status(&self) -> PointStatus {
        self.sources
            .first()
            .map_or(PointStatus::Ready, |(_, source)| source.status)
    }

    /// Returns `true` when this item is a settled [`PointStatus::Ready`] media item.
    pub fn is_ready(&self) -> bool {
        self.status() == PointStatus::Ready
    }

    fn dimensions(
        &self,
        facets: &BTreeMap<String, FacetValue>,
        face: Option<&Representation>,
    ) -> (Option<u32>, Option<u32>, Option<f32>) {
        let primary = self.primary();
        let dimension = |key| match facets.get(key) {
            Some(FacetValue::Int(size)) => u32::try_from(*size).ok(),
            _ => None,
        };
        let duration = ["std.duration_s", "std.duration_seconds"]
            .into_iter()
            .find_map(|key| {
                let seconds = match facets.get(key)? {
                    FacetValue::Float(value) => *value as f32,
                    FacetValue::Int(value) => *value as f32,
                    _ => return None,
                };
                (seconds.is_finite() && seconds >= 0.0).then_some(seconds)
            });
        (
            primary
                .and_then(|r| r.width)
                .or_else(|| dimension("std.width"))
                .or_else(|| face.and_then(|r| r.width)),
            primary
                .and_then(|r| r.height)
                .or_else(|| dimension("std.height"))
                .or_else(|| face.and_then(|r| r.height)),
            primary.and_then(|r| r.duration_seconds).or(duration),
        )
    }

    pub(crate) fn inspection_record(&self) -> CatalogRecord {
        let attributes = self.facets();
        let (width, height, duration_seconds) = self.dimensions(&attributes, self.face());
        CatalogRecord {
            item_id: self.id,
            item_key: self.key.clone(),
            path: self.primary_path().unwrap_or_default().to_owned(),
            media_type: self.sources[0].1.primary_kind.clone(),
            width,
            height,
            duration_seconds,
            origins: self
                .origins()
                .map(|(origin, key)| CatalogOrigin {
                    plugin_id: origin.plugin_id.clone(),
                    local_key: key.clone(),
                })
                .collect(),
            attributes,
            enricher_states: self
                .enrichment
                .iter()
                .map(|(enricher, output)| {
                    (
                        format!("{}::{}", enricher.alias, enricher.id),
                        output.state.clone(),
                    )
                })
                .collect(),
            scores: self.scores().collect(),
        }
    }

    pub fn origins(&self) -> impl Iterator<Item = (&Origin, &ItemKey)> {
        self.sources.iter().map(|((origin, key), _)| (origin, key))
    }

    pub fn capabilities(&self) -> BTreeSet<&String> {
        self.sources
            .iter()
            .map(|(_, source)| source)
            .flat_map(|source| &source.caps)
            .collect()
    }

    fn invalidate_inputs(&mut self, old_facets: BTreeMap<String, FacetValue>) -> bool {
        let previous = self.primary_rev;
        self.item_rev += 1;
        if self.sources.is_empty() {
            self.enrichment.clear();
        } else {
            for output in self.enrichment.values_mut() {
                output.fence = None;
            }
        }
        self.bump_output(old_facets);
        self.primary_rev != previous
    }

    fn bump_output(&mut self, old_facets: BTreeMap<String, FacetValue>) {
        let primary = self
            .primary_file()
            .map(|(_, repr, path)| (path, repr.stamp.as_ref()))
            .or_else(|| self.source_local_path().map(|path| (path, None)))
            .map(|(path, stamp)| {
                FileIdentity::resolve(path, stamp, self.primary_identity.as_ref())
            });
        if FileIdentity::changed(self.primary_identity.as_ref(), primary.as_ref()) {
            self.primary_rev += 1;
            self.probe_facets.clear();
            self.probe_reprs.clear();
        }
        self.primary_identity = primary;

        let new_facets = self.facets();
        if new_facets != old_facets {
            self.facet_rev += 1;
            for key in new_facets.keys().chain(old_facets.keys()) {
                if new_facets.get(key) != old_facets.get(key) {
                    self.facet_revisions.insert(key.clone(), self.facet_rev);
                }
            }
        }
        let face = self.face().and_then(|repr| {
            let path = file_path(repr)?;
            let stamp = repr.stamp.as_ref();
            Some(
                self.primary_identity
                    .as_ref()
                    .filter(|primary| {
                        primary.raw_path == path && primary.raw_stamp.as_ref() == stamp
                    })
                    .map_or_else(
                        || FileIdentity::resolve(path, stamp, self.face_identity.as_ref()),
                        Clone::clone,
                    ),
            )
        });
        let face = face.or_else(|| {
            let kind = self.sources.first()?.1.primary_kind.as_str();
            matches!(kind, "image" | "video")
                .then(|| self.primary_identity.clone())
                .flatten()
        });
        if FileIdentity::changed(self.face_identity.as_ref(), face.as_ref()) {
            self.media_rev += 1;
        }
        self.face_identity = face;
    }

    fn ordered_enrichment(&self) -> Vec<(&Enricher, &Enrichment)> {
        let mut values: Vec<_> = self.enrichment.iter().collect();
        values.sort_by(|(a, _), (b, _)| {
            b.priority
                .cmp(&a.priority)
                .then(a.alias.cmp(&b.alias))
                .then(a.id.cmp(&b.id))
        });
        values
    }

    /// Ownership is carried alongside each representation for media RPC routing.
    pub fn representations(&self) -> Vec<(Option<&Origin>, Option<&ItemKey>, &Representation)> {
        self.sources
            .iter()
            .flat_map(|((origin, key), source)| {
                source
                    .representations
                    .iter()
                    .map(move |repr| (Some(origin), Some(key), repr))
            })
            .chain(self.probe_reprs.iter().map(|repr| (None, None, repr)))
            .chain(
                self.ordered_enrichment()
                    .into_iter()
                    .flat_map(|(_, state)| {
                        state.representations.iter().map(|repr| (None, None, repr))
                    }),
            )
            .collect()
    }

    fn representation_values(&self) -> Vec<Representation> {
        self.representations()
            .into_iter()
            .map(|(_, _, repr)| repr.clone())
            .collect()
    }

    pub fn select(&self, selectors: &[AcceptSelector], excluded: &Enricher) -> SelectorMatch {
        let source_count = self
            .sources
            .iter()
            .map(|(_, source)| source)
            .map(|source| source.representations.len())
            .sum::<usize>()
            + self.probe_reprs.len();
        let mut start = source_count;
        let excluded_range = self
            .ordered_enrichment()
            .into_iter()
            .find_map(|(owner, state)| {
                let end = start + state.representations.len();
                let range = start..end;
                start = end;
                (owner == excluded).then_some(range)
            })
            .unwrap_or(0..0);
        let (indices, representations): (Vec<_>, Vec<_>) = self
            .representation_values()
            .into_iter()
            .enumerate()
            .filter(|(index, _)| !excluded_range.contains(index))
            .unzip();
        match match_representations(selectors, &representations) {
            SelectorMatch::Direct(index) => SelectorMatch::Direct(indices[index]),
            SelectorMatch::NeedsFetch(index) => SelectorMatch::NeedsFetch(indices[index]),
            SelectorMatch::None => SelectorMatch::None,
        }
    }

    fn owned_primary(&self) -> Option<(&Origin, &Representation)> {
        let mut primary = self
            .sources
            .iter()
            .flat_map(|((origin, _), source)| {
                source
                    .representations
                    .iter()
                    .map(move |repr| (origin, repr))
            })
            .filter(|(_, repr)| repr.role == RepresentationRole::Primary);
        let first = primary.next()?;
        if file_path(first.1).is_some() {
            Some(first)
        } else {
            primary
                .find(|(_, repr)| file_path(repr).is_some())
                .or(Some(first))
        }
    }

    fn primary(&self) -> Option<&Representation> {
        self.owned_primary().map(|(_, repr)| repr)
    }

    pub(crate) fn primary_file(&self) -> Option<(&Origin, &Representation, &str)> {
        let (owner, repr) = self.owned_primary()?;
        Some((owner, repr, file_path(repr)?))
    }

    pub fn primary_path(&self) -> Option<&str> {
        self.primary_file()
            .map(|(_, _, path)| path)
            .or_else(|| self.source_local_path())
    }

    fn source_local_path(&self) -> Option<&str> {
        self.sources
            .iter()
            .map(|(_, source)| source)
            .find_map(|source| source.local_file.as_deref())
    }

    fn face(&self) -> Option<&Representation> {
        let representations = self.representations();
        [RepresentationRole::Thumbnail, RepresentationRole::Poster]
            .into_iter()
            .find_map(|role| {
                representations.iter().find_map(|(_, _, repr)| {
                    (repr.role == role
                        && repr.mime.starts_with("image/")
                        && file_path(repr).is_some())
                    .then_some(*repr)
                })
            })
            .or_else(|| {
                self.primary().filter(|repr| {
                    file_path(repr).is_some()
                        && (repr.mime.starts_with("image/") || repr.mime.starts_with("video/"))
                })
            })
    }

    pub fn stream(&self) -> Option<(&Origin, &ItemKey, &str)> {
        self.representations()
            .into_iter()
            .find_map(|(origin, key, repr)| {
                if let RepresentationAccess::PluginStream { handle } = &repr.access {
                    Some((origin?, key?, handle.as_str()))
                } else {
                    None
                }
            })
    }

    pub fn facets(&self) -> BTreeMap<String, FacetValue> {
        self.facets_without(None)
    }

    pub fn facets_without(&self, excluded: Option<&Enricher>) -> BTreeMap<String, FacetValue> {
        let mut facets = self.probe_facets.clone();
        for (key, value) in &self.reactive_facets {
            facets.insert(key.clone(), value.clone());
        }
        for (enricher, output) in self.ordered_enrichment().into_iter().rev() {
            if excluded == Some(enricher) {
                continue;
            }
            facets.extend(
                output
                    .attributes
                    .iter()
                    .map(|(key, value)| (qualify(&enricher.alias, key), value.clone())),
            );
        }
        for ((origin, _), source) in self.sources.iter().rev() {
            facets.extend(
                source
                    .facets
                    .iter()
                    .map(|(key, value)| (qualify(&origin.alias, key), value.clone())),
            );
        }
        facets
    }

    pub fn scores(&self) -> impl Iterator<Item = (String, f32)> + '_ {
        self.enrichment.iter().flat_map(|(enricher, result)| {
            result
                .scores
                .iter()
                .map(move |(name, score)| (format!("score:{}:{name}", enricher.alias), *score))
        })
    }

    pub fn score(&self, channel: &str) -> Option<f32> {
        self.scores()
            .find_map(|(name, value)| (name == channel).then_some(value))
    }

    pub fn score_unavailable(&self, channel: &str) -> String {
        let alias = channel.split(':').nth(1).unwrap_or_default();
        let status = self
            .enrichment
            .iter()
            .find(|(enricher, _)| enricher.alias == alias)
            .map(|(_, result)| &result.state);
        match status {
            Some(EnricherItemState::NotApplicable { reason }) => {
                format!("Not applicable: {reason}")
            }
            Some(EnricherItemState::Failed { reason }) => format!("Failed: {reason}"),
            Some(EnricherItemState::Done) => "No score".into(),
            Some(EnricherItemState::Pending) | None => "Score pending".into(),
        }
    }

    pub fn enrich_input(&self, fence: &Fence, enricher: &Enricher) -> Option<EnrichBatchItem> {
        let repr = self.representations().get(fence.repr_index)?.2.clone();
        Some(EnrichBatchItem {
            item_id: self.id,
            item_key: self.key.clone(),
            item_rev: self.item_rev,
            gen: fence.gen.clone(),
            repr,
            facets: self.facets_without(Some(enricher)),
        })
    }

    pub fn has_generation(&self, enricher: &Enricher, gen: &str) -> bool {
        self.enrichment
            .get(enricher)
            .is_some_and(|state| state.fence.as_ref().is_some_and(|fence| fence.gen == gen))
    }

    /// A restored frame needs to know which items the current worker has
    /// processed without hashing every input again on each tick.
    pub fn worker_state(&self, enricher: &Enricher, worker_gen: u64) -> Option<&EnricherItemState> {
        let output = self.enrichment.get(enricher)?;
        (output.fence.as_ref()?.worker_gen == worker_gen).then_some(&output.state)
    }

    pub fn facet_revision(&self, key: &str) -> u64 {
        self.facet_revisions.get(key).copied().unwrap_or_default()
    }

    pub fn output_state(&self, enricher: &Enricher) -> Option<&EnricherItemState> {
        self.enrichment.get(enricher).map(|output| &output.state)
    }
}

pub fn qualify(alias: &str, key: &str) -> String {
    if key.starts_with("std.") || key.starts_with(&format!("{alias}.")) {
        key.to_owned()
    } else {
        format!("{alias}.{key}")
    }
}

pub fn generation(
    worker_gen: u64,
    config_rev: u64,
    controls: &ControlValues,
    upstream: &impl Serialize,
    item_rev: u64,
) -> String {
    let bytes = serde_json::to_vec(&(worker_gen, config_rev, controls, upstream, item_rev))
        .expect("serializable generation inputs");
    hex::encode(Sha256::digest(bytes))
}

pub fn columns(
    items: &[&Item],
    schemas: &BTreeMap<String, FacetSchema>,
) -> (Vec<FacetColumn>, Attachments) {
    layout_columns(items, schemas, None, false)
}

pub(crate) fn layout_columns(
    items: &[&Item],
    schemas: &BTreeMap<String, FacetSchema>,
    inputs: Option<&[String]>,
    precise_timestamps: bool,
) -> (Vec<FacetColumn>, Attachments) {
    let needs_media_kind =
        inputs.is_some_and(|inputs| inputs.iter().any(|key| key == "std.media_type"));
    let rows: Vec<_> = items
        .iter()
        .map(|item| {
            let mut row = item.facets();
            if let Some((_, source)) = item.sources.first().filter(|_| needs_media_kind) {
                row.insert(
                    "std.media_type".into(),
                    FacetValue::Text(source.primary_kind.clone()),
                );
            }
            row.extend(
                item.scores()
                    .map(|(key, score)| (key, FacetValue::Float(score.into()))),
            );
            row
        })
        .collect();
    let mut result = Vec::new();
    let mut attachments = Vec::new();
    let keys: BTreeSet<_> = rows
        .iter()
        .flat_map(|row| row.keys())
        .chain(schemas.keys())
        .filter(|key| inputs.is_none_or(|inputs| inputs.contains(key)))
        .collect();
    for key in keys {
        let schema = schemas.get(key);
        let display_name = schema.map_or_else(|| key.clone(), |schema| schema.display_name.clone());
        let values: Vec<_> = rows.iter().map(|row| row.get(key)).collect();
        let timestamp = key == "std.created_at";
        let numeric = timestamp
            || schema.is_some_and(|schema| schema.kind == FacetValueKind::Numeric)
            || (schema.is_none()
                && values
                    .iter()
                    .flatten()
                    .all(|value| matches!(value, FacetValue::Float(_) | FacetValue::Int(_))));
        let attachment_id = attachments.len() as u32;
        let len = values.len();
        if timestamp && precise_timestamps {
            let data = values
                .into_iter()
                .flat_map(|value| {
                    match value {
                        Some(FacetValue::Int(value)) => *value as f64,
                        Some(FacetValue::Float(value)) if value.is_finite() => *value,
                        _ => f64::NAN,
                    }
                    .to_le_bytes()
                })
                .collect();
            attachments.push((attachment_id, data));
            result.push(FacetColumn::NumericF64 {
                key: key.clone(),
                display_name,
                attachment_id,
                len,
            });
        } else if numeric {
            let data = values
                .into_iter()
                .flat_map(|value| {
                    match value {
                        Some(FacetValue::Int(value)) => *value as f32,
                        Some(FacetValue::Float(value)) if (*value as f32).is_finite() => {
                            *value as f32
                        }
                        _ => f32::NAN,
                    }
                    .to_le_bytes()
                })
                .collect();
            attachments.push((attachment_id, data));
            result.push(FacetColumn::NumericF32 {
                key: key.clone(),
                display_name,
                attachment_id,
                len,
            });
        } else {
            let mut codebook = BTreeMap::new();
            let mut dict = Vec::new();
            let null_code = u32::MAX;
            let is_list = values
                .iter()
                .any(|value| matches!(value, Some(FacetValue::List(_))));
            let codes: Vec<_> = values
                .into_iter()
                .map(|value| {
                    value.map_or(null_code, |value| {
                        let label = value.as_display_string();
                        *codebook.entry(label.clone()).or_insert_with(|| {
                            dict.push(label);
                            dict.len() as u32 - 1
                        })
                    })
                })
                .collect();
            if len <= 32 {
                result.push(FacetColumn::CategoricalInline {
                    key: key.clone(),
                    display_name,
                    dict,
                    codes,
                    null_code,
                    is_list,
                });
            } else {
                attachments.push((
                    attachment_id,
                    codes.into_iter().flat_map(u32::to_le_bytes).collect(),
                ));
                result.push(FacetColumn::Categorical {
                    key: key.clone(),
                    display_name,
                    dict,
                    codes_attachment_id: attachment_id,
                    null_code,
                    len,
                    is_list,
                });
            }
        }
    }
    (result, attachments)
}

#[derive(Debug, Default)]
pub struct ScoreBindings {
    pub highlight: Option<String>,
    pub filters: BTreeMap<String, ScoreFilter>,
    pub place: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum ScoreFilter {
    Threshold(f32),
    Top(usize),
}

impl ScoreBindings {
    pub(crate) fn uses_prefix(&self, prefix: &str) -> bool {
        self.highlight
            .iter()
            .chain(self.place.iter())
            .chain(self.filters.keys())
            .any(|channel| channel.starts_with(prefix))
    }

    pub fn filter(&self, items: &[&Item]) -> BTreeMap<u64, String> {
        let mut failures = BTreeMap::new();
        for item in items {
            if let Some(channel) = self
                .filters
                .keys()
                .find(|channel| item.score(channel).is_none())
            {
                failures.insert(item.id, item.score_unavailable(channel));
            }
        }
        for (channel, filter) in &self.filters {
            match filter {
                ScoreFilter::Threshold(min) => {
                    for item in items
                        .iter()
                        .filter(|item| item.score(channel).is_some_and(|score| score < *min))
                    {
                        failures
                            .entry(item.id)
                            .or_insert_with(|| "Below score threshold".into());
                    }
                }
                ScoreFilter::Top(k) => {
                    let mut scored: Vec<_> = items
                        .iter()
                        .filter_map(|item| Some((item.score(channel)?, item.id)))
                        .collect();
                    scored.sort_by(|(score_a, id_a), (score_b, id_b)| {
                        score_b.total_cmp(score_a).then(id_a.cmp(id_b))
                    });
                    for (_, id) in scored.into_iter().skip(*k) {
                        failures
                            .entry(id)
                            .or_insert_with(|| "Outside top scores".into());
                    }
                }
            }
        }
        failures
    }

    pub fn axis_channel(&self, policy: ScoreAxisPolicy) -> Option<String> {
        (policy == ScoreAxisPolicy::Axis)
            .then(|| self.place.clone())
            .flatten()
    }

    pub fn place(&self, item: &Item, point: &mut LayoutPointOutput, policy: ScoreAxisPolicy) {
        if policy == ScoreAxisPolicy::ZOverride {
            if let Some(score) = self
                .place
                .as_deref()
                .and_then(|channel| item.score(channel))
            {
                point.position[2] = score;
                point.mutable_position = true;
            }
        }
    }
}

/// Compact 3D block dimensions `(columns, rows, layers)` holding `count` docked
/// items so large unmapped sets form a near-cubic block rather than a 1D line.
pub fn dock_block_dims(count: usize) -> [usize; 3] {
    if count <= 1 {
        return [1, 1, 1];
    }
    let columns = (count as f64).cbrt().ceil().max(1.0) as usize;
    let remaining = count.div_ceil(columns);
    let rows = (remaining as f64).sqrt().ceil().max(1.0) as usize;
    let layers = remaining.div_ceil(rows);
    [columns.min(count), rows.min(remaining), layers.max(1)]
}

/// Centered cube-unit offset of `slot` within a compact dock block of `dims`.
pub fn dock_cell_offset(slot: usize, dims: [usize; 3]) -> [f32; 3] {
    let [columns, rows, layers] = dims;
    let per_layer = columns.saturating_mul(rows).max(1);
    let layer = slot / per_layer;
    let in_layer = slot % per_layer;
    let row = in_layer / columns.max(1);
    let col = in_layer % columns.max(1);
    [
        col as f32 - (columns.saturating_sub(1) as f32) * 0.5,
        row as f32 - (rows.saturating_sub(1) as f32) * 0.5,
        layer as f32 - (layers.saturating_sub(1) as f32) * 0.5,
    ]
}

pub fn dock_point(id: u64, reason: &str, index: u32) -> LayoutPointOutput {
    LayoutPointOutput {
        item_id: id,
        position: [index as f32, -2.0, 0.0],
        metric_position: None,
        group: Some(spatial_api::PointGroup {
            key: format!("__unmapped:{reason}"),
            index: [index, 0, 0],
            offset: [0.0; 3],
        }),
        coordinate_labels: [Some(reason.to_owned()), None, None],
        semantic_target_eligible: false,
        mutable_position: false,
    }
}

#[cfg(test)]
mod inspection_tests {
    use super::*;

    #[test]
    fn byte_budget_splits_the_page_and_the_cursor_preserves_deferred_records() {
        let mut catalog = Catalog::default();
        let origin = Origin {
            order: 0,
            plugin_id: "fixture".into(),
            alias: "fixture".into(),
        };
        for key in ["fixture:c", "fixture:a", "fixture:b"] {
            catalog.upsert(
                &origin,
                SourceItem {
                    item_key: ItemKey::parse(key).unwrap(),
                    primary_kind: "image".into(),
                    status: spatial_api::PointStatus::Ready,
                    local_file: None,
                    face_label: None,
                    representations: Vec::new(),
                    facets: BTreeMap::from([(
                        "std.label".into(),
                        FacetValue::Text("\"é".repeat(120)),
                    )]),
                    caps: Vec::new(),
                },
            );
        }
        let budget = 1024;
        let first = catalog
            .inspection_page_from("test", catalog.items(), 10, budget)
            .unwrap();
        assert!(json_size(&serde_json::to_value(&first).unwrap()).unwrap() <= budget);
        assert_eq!(first.items.len(), 1);
        assert_eq!(first.items[0].item_key.as_str(), "fixture:a");
        assert_eq!(first.total, 3);
        assert_eq!(first.next_cursor.as_deref(), Some("fixture:a"));
        let rest = catalog
            .inspection_page(
                "test",
                &CatalogSnapshotParams {
                    after: first.next_cursor,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            rest.items
                .iter()
                .map(|item| item.item_key.as_str())
                .collect::<Vec<_>>(),
            ["fixture:b", "fixture:c"]
        );
        assert_eq!(rest.next_cursor, None);
        let oversize = catalog
            .inspection_page_from("test", catalog.items(), 10, 1)
            .unwrap();
        assert_eq!(oversize.items.len(), 1);
        assert_eq!(oversize.next_cursor.as_deref(), Some("fixture:a"));
    }

    #[test]
    fn dock_block_packs_large_unmapped_groups_into_compact_cube() {
        let count = 6_865;
        let dims = dock_block_dims(count);
        assert!(
            dims.iter().all(|&side| side <= 20),
            "dock block must be compact across all 3 axes, got {dims:?}"
        );
        assert!(dims[0] * dims[1] * dims[2] >= count);
        let mut cells = BTreeSet::new();
        for slot in 0..count {
            let offset = dock_cell_offset(slot, dims);
            for coord in offset {
                assert!(
                    coord.abs() <= 10.0,
                    "offset {offset:?} exceeded cube radius"
                );
            }
            let cell = offset.map(|coord| (coord + 0.5).floor() as i32);
            assert!(
                cells.insert(cell),
                "duplicate dock cell {cell:?} at slot {slot}"
            );
        }
        assert_eq!(cells.len(), count);
    }
}

#[cfg(test)]
mod reactive_tests {
    use super::*;

    fn local_origin() -> Origin {
        Origin {
            order: 0,
            plugin_id: crate::core_builtin::LOCAL_FS.into(),
            alias: "local".into(),
        }
    }

    fn write_test_png(path: &Path) -> PathBuf {
        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let ihdr = [0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0];
        out.extend_from_slice(&(ihdr.len() as u32).to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&ihdr);
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&[
            0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
        ]);
        std::fs::write(path, out).unwrap();
        path.canonicalize().unwrap()
    }

    fn placeholder(local_id: &str, status: PointStatus) -> ReactivePointUpsert {
        ReactivePointUpsert {
            local_id: local_id.into(),
            status,
            position_cube: Some([1.0, 2.0, 3.0]),
            group: None,
            coordinate_labels: Some([Some("X".into()), None, None]),
            face_label: Some("Queued".into()),
            progress: None,
            preview_file: None,
            local_file: None,
            local_files: Vec::new(),
            expected_prefix: None,
            output_dir: None,
            facets: BTreeMap::new(),
            pin_position: false,
            error_detail: None,
        }
    }

    #[test]
    fn placeholder_upsert_ready_count_filtering_and_incremental_dirty_tracking() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut catalog = Catalog::default();
        catalog.add_root(root.clone());
        let local = local_origin();
        let exts = BTreeSet::new();

        // Add one normal Ready local file first.
        let existing_file = write_test_png(&root.join("existing.png"));
        let existing_item =
            crate::fs_watch::source_item_in_root(&root, &existing_file, &exts).unwrap();
        let existing_id = catalog.upsert(&local, existing_item);
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog.ready_count(), 1);
        assert!(catalog.take_dirty_enrich_ids().contains(&existing_id));
        assert!(matches!(catalog.take_dirty_lookup(), LookupPatch::Keys(_)));
        catalog.dirty_probes.clear();

        // Upsert a Queued reactive placeholder: len becomes 2, ready_count STAYS 1!
        let ph = placeholder("job-1", PointStatus::Queued);
        let res = catalog
            .upsert_reactive_points(
                "plugin:live",
                "live",
                Some(&root),
                &local,
                &exts,
                1,
                Some(1),
                &[ph],
            )
            .unwrap();
        assert_eq!(res.accepted.len(), 1);
        let ph_id = res.accepted[0].image_id;
        let ph_key = ItemKey::parse(&res.accepted[0].point_key).unwrap();
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog.ready_count(), 1);
        assert_eq!(catalog.ready_items().count(), 1);
        assert_eq!(catalog.ordered_ready_items().len(), 1);
        assert!(!catalog.is_ready(ph_id));
        // Non-Ready placeholders MUST NOT enter dirty_probes or dirty_enrich_ids!
        assert!(catalog.dirty_probes.is_empty());
        assert!(catalog.take_dirty_enrich_ids().is_empty());

        // Drain lookup dirty from initial insert; pure progress update must NOT bump lookup_revision!
        let _ = catalog.take_dirty_lookup();
        let lookup_before = catalog.lookup_revision;
        let mut prog = placeholder("job-1", PointStatus::Generating);
        prog.progress = Some(0.45);
        prog.face_label = Some("Generating 45%".into());
        catalog
            .upsert_reactive_points(
                "plugin:live",
                "live",
                Some(&root),
                &local,
                &exts,
                1,
                None,
                &[prog],
            )
            .unwrap();
        assert_eq!(catalog.lookup_revision, lookup_before);
        assert_eq!(catalog.take_dirty_lookup(), LookupPatch::None);

        // Generating preview exposes face_path + progress + face_label while keeping path empty.
        let preview = write_test_png(&root.join("preview.png"));
        let mut with_preview = placeholder("job-1", PointStatus::Generating);
        with_preview.progress = Some(0.8);
        with_preview.face_label = Some("Step 8/10".into());
        with_preview.preview_file = Some(preview.to_string_lossy().into_owned());
        let prev_res = catalog
            .upsert_reactive_points(
                "plugin:live",
                "live",
                Some(&root),
                &local,
                &exts,
                1,
                None,
                &[with_preview],
            )
            .unwrap();
        assert!(prev_res.accepted[0].media_rev > res.accepted[0].media_rev);
        let item = catalog.by_key(&ph_key).unwrap();
        let layout_out = LayoutPointOutput {
            item_id: ph_id,
            position: [1.0, 2.0, 3.0],
            metric_position: None,
            group: None,
            coordinate_labels: [Some("X".into()), None, None],
            semantic_target_eligible: false,
            mutable_position: true,
        };
        let point = catalog.point(item, &layout_out, None);
        assert_eq!(point.status, PointStatus::Generating);
        assert!(point.path.is_empty());
        assert_eq!(point.face_path.as_deref(), preview.to_str());
        assert_eq!(point.face_label.as_deref(), Some("Step 8/10"));
        assert_eq!(point.progress, Some(0.8));
        assert!(point.position_provisional);
    }

    #[test]
    fn active_placeholder_caps_enforced_while_promoted_ready_items_are_uncapped() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut catalog = Catalog::default();
        catalog.add_root(root.clone());
        let local = local_origin();
        let exts = BTreeSet::new();

        // Batch > MAX_REACTIVE_BATCH (64) is rejected.
        let big_batch: Vec<_> = (0..=MAX_REACTIVE_BATCH)
            .map(|i| placeholder(&format!("b-{i}"), PointStatus::Queued))
            .collect();
        let batch_err = catalog
            .upsert_reactive_points("plugin:a", "a", None, &local, &exts, 1, Some(1), &big_batch)
            .unwrap_err();
        assert!(matches!(batch_err, ReactiveCatalogError::CapExceeded(_)));

        // Plugin A inserts MAX_ACTIVE_PLACEHOLDERS_PER_PLUGIN (128) active placeholders.
        for i in 0..MAX_ACTIVE_PLACEHOLDERS_PER_PLUGIN {
            catalog
                .upsert_reactive_points(
                    "plugin:a",
                    "a",
                    None,
                    &local,
                    &exts,
                    1,
                    Some(1),
                    &[placeholder(&format!("a-{i}"), PointStatus::Queued)],
                )
                .unwrap();
        }
        // 129th active non-Ready placeholder for plugin A MUST be rejected!
        let plugin_cap_err = catalog
            .upsert_reactive_points(
                "plugin:a",
                "a",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[placeholder("a-overflow", PointStatus::Queued)],
            )
            .unwrap_err();
        assert!(matches!(
            plugin_cap_err,
            ReactiveCatalogError::CapExceeded(_)
        ));

        // Plugin B fills another 128 -> session hits 256 cap.
        for i in 0..MAX_ACTIVE_PLACEHOLDERS_PER_PLUGIN {
            catalog
                .upsert_reactive_points(
                    "plugin:b",
                    "b",
                    None,
                    &local,
                    &exts,
                    1,
                    Some(1),
                    &[placeholder(&format!("b-{i}"), PointStatus::Queued)],
                )
                .unwrap();
        }
        // Plugin C cannot add a 257th active non-Ready placeholder!
        let session_cap_err = catalog
            .upsert_reactive_points(
                "plugin:c",
                "c",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[placeholder("c-overflow", PointStatus::Queued)],
            )
            .unwrap_err();
        assert!(matches!(
            session_cap_err,
            ReactiveCatalogError::CapExceeded(_)
        ));

        // Promote 150 items (> 128 per-plugin cap!) directly to Ready: MUST remain uncapped!
        for i in 0..150 {
            let file = write_test_png(&root.join(format!("ready_{i}.png")));
            let mut ready = placeholder(&format!("ready-{i}"), PointStatus::Ready);
            ready.local_file = Some(file.to_string_lossy().into_owned());
            catalog
                .upsert_reactive_points("plugin:c", "c", None, &local, &exts, 1, Some(1), &[ready])
                .unwrap();
        }
        assert_eq!(catalog.ready_count(), 150);
    }

    #[test]
    fn subcase_b2_prefix_absorption_requires_strictly_newer_arrival() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut catalog = Catalog::default();
        catalog.add_root(root.clone());
        let local = local_origin();
        let exts = BTreeSet::new();

        let t0 = Instant::now();
        let t_placeholder = t0 + Duration::from_secs(10);

        let mut ph = placeholder("gen-prefix", PointStatus::Generating);
        ph.output_dir = Some(root.to_string_lossy().into_owned());
        ph.expected_prefix = Some("batch_".into());
        let res = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[ph],
                t_placeholder,
            )
            .unwrap();
        let ph_id = res.accepted[0].image_id;

        // 1. Arrival OLDER than placeholder creation -> MUST NOT absorb!
        let old_file = write_test_png(&root.join("batch_old.png"));
        let old_src = crate::fs_watch::source_item_in_root(&root, &old_file, &exts).unwrap();
        let old_id = catalog.upsert_at(&local, old_src, t_placeholder - Duration::from_secs(1));
        assert_ne!(old_id, ph_id);
        assert!(!catalog.is_ready(ph_id));

        // 2. Arrival with EQUAL timestamp -> MUST NOT absorb (must be strictly newer)!
        let eq_file = write_test_png(&root.join("batch_eq.png"));
        let eq_src = crate::fs_watch::source_item_in_root(&root, &eq_file, &exts).unwrap();
        let eq_id = catalog.upsert_at(&local, eq_src, t_placeholder);
        assert_ne!(eq_id, ph_id);
        assert!(!catalog.is_ready(ph_id));

        // 3. Explicit Ready hijack of old_file MUST be rejected (pre-existing local file!).
        let mut hijack = placeholder("gen-prefix", PointStatus::Ready);
        hijack.local_file = Some(old_file.to_string_lossy().into_owned());
        let err = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                None,
                &[hijack],
                t_placeholder + Duration::from_secs(2),
            )
            .unwrap_err();
        assert!(matches!(err, ReactiveCatalogError::Conflict(_)));

        // 4. Arrival STRICTLY NEWER than placeholder creation -> absorbed in-place!
        let new_file = write_test_png(&root.join("batch_0001.png"));
        let new_src = crate::fs_watch::source_item_in_root(&root, &new_file, &exts).unwrap();
        let absorbed_id =
            catalog.upsert_at(&local, new_src, t_placeholder + Duration::from_millis(50));
        assert_eq!(absorbed_id, ph_id);
        assert!(catalog.is_ready(ph_id));
        assert_eq!(catalog.file_aliases().get(&new_file), Some(&ph_id));
    }

    #[test]
    fn ready_promotion_gives_sole_local_fs_ownership_and_clean_warm_cache_persistence() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut catalog = Catalog::default();
        catalog.add_root(root.clone());
        let local = local_origin();
        let exts = BTreeSet::new();

        // Create Generating placeholder with preview, then promote via Order A (plugin first).
        let preview = write_test_png(&root.join("preview.png"));
        let final_file = write_test_png(&root.join("final.png"));

        let mut gen = placeholder("job-promote", PointStatus::Generating);
        gen.preview_file = Some(preview.to_string_lossy().into_owned());
        gen.facets
            .insert("prompt".into(), FacetValue::Text("aurora".into()));
        let r1 = catalog
            .upsert_reactive_points(
                "plugin:live",
                "live",
                Some(&root),
                &local,
                &exts,
                1,
                Some(1),
                &[gen],
            )
            .unwrap();
        let ph_id = r1.accepted[0].image_id;
        let ph_key = ItemKey::parse(&r1.accepted[0].point_key).unwrap();

        // Promote to Ready (even across a layout switch where coord_revision changed to 2!).
        let mut ready = placeholder("job-promote", PointStatus::Ready);
        ready.local_file = Some(final_file.to_string_lossy().into_owned());
        let r2 = catalog
            .upsert_reactive_points(
                "plugin:live",
                "live",
                Some(&root),
                &local,
                &exts,
                2,
                Some(1),
                &[ready],
            )
            .unwrap();
        assert_eq!(r2.accepted[0].image_id, ph_id);
        assert_eq!(r2.accepted[0].point_key, ph_key.as_str());
        assert!(r2.accepted[0].media_rev > r1.accepted[0].media_rev);
        assert_eq!(catalog.ready_count(), 1);

        // Verify SOLE `core.local_fs` ownership and cleared preview_file.
        let item = catalog.item(ph_id).unwrap();
        let origins: Vec<&str> = item.origins().map(|(o, _)| o.plugin_id.as_str()).collect();
        assert_eq!(origins, vec![crate::core_builtin::LOCAL_FS]);
        assert_eq!(item.primary_path(), final_file.to_str());
        assert!(item.preview_file.is_none());
        assert_eq!(
            item.facets().get("live.prompt"),
            Some(&FacetValue::Text("aurora".into()))
        );

        // Subsequent watcher upsert for `final_file` resolves via file_aliases with ZERO duplicate!
        let watched_src = crate::fs_watch::source_item_in_root(&root, &final_file, &exts).unwrap();
        let watched_id = catalog.upsert(&local, watched_src);
        assert_eq!(watched_id, ph_id);
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog.ready_count(), 1);

        // WarmCache persists canonical ItemKey::file(final_file) (and omits non-Ready placeholders).
        let extra_ph = placeholder("still-queued", PointStatus::Queued);
        catalog
            .upsert_reactive_points(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                2,
                Some(2),
                &[extra_ph],
            )
            .unwrap();
        let cached = catalog.cache_items(&BTreeMap::new());
        assert_eq!(cached.len(), 1);
        assert_eq!(cached[0].key, ItemKey::file(&final_file));

        // Plugin remove_reactive_points MUST NOT delete promoted Ready local file!
        let removed_by_plugin =
            catalog.remove_reactive_points("plugin:live", &["job-promote".into()]);
        assert!(removed_by_plugin.is_empty());
        assert!(catalog.item(ph_id).is_some());

        // Deleting the file via reconcile leaves ZERO zombie item!
        catalog.reconcile(&local, &BTreeSet::new());
        assert!(catalog.item(ph_id).is_none());
        assert_eq!(catalog.ready_count(), 0);
        assert!(catalog.file_aliases().is_empty());
    }

    #[test]
    fn subcase_b1_expected_file_and_b2b_watcher_first_absorption_preserve_id_and_drop_temp_enrichment(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut catalog = Catalog::default();
        catalog.add_root(root.clone());
        let local = local_origin();
        let exts = BTreeSet::new();
        let t0 = Instant::now();

        // Subcase B1: pre-declared expected_file_index hit before plugin calls Ready.
        let expected_path = root.join("predicted.png");
        let mut ph_b1 = placeholder("job-b1", PointStatus::Generating);
        ph_b1.local_file = Some(expected_path.to_string_lossy().into_owned());
        let r_b1 = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[ph_b1],
                t0,
            )
            .unwrap();
        let b1_id = r_b1.accepted[0].image_id;
        let b1_key = r_b1.accepted[0].point_key.clone();

        let written_b1 = write_test_png(&expected_path);
        let watched_b1 = crate::fs_watch::source_item_in_root(&root, &written_b1, &exts).unwrap();
        let watcher_id = catalog.upsert_at(&local, watched_b1, t0 + Duration::from_millis(10));
        assert_eq!(watcher_id, b1_id);
        assert!(catalog.is_ready(b1_id));

        // Plugin's subsequent Ready call is idempotent and returns identical key & id.
        let mut ready_b1 = placeholder("job-b1", PointStatus::Ready);
        ready_b1.local_file = Some(written_b1.to_string_lossy().into_owned());
        let r_b1_done = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                None,
                &[ready_b1],
                t0 + Duration::from_millis(20),
            )
            .unwrap();
        assert_eq!(r_b1_done.accepted[0].image_id, b1_id);
        assert_eq!(r_b1_done.accepted[0].point_key, b1_key);

        // Subcase B2b: filename unknown ahead of time; watcher creates temp_id strictly AFTER placeholder.
        let ph_b2 = placeholder("job-b2b", PointStatus::Generating);
        let r_b2 = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[ph_b2],
                t0 + Duration::from_secs(1),
            )
            .unwrap();
        let b2_id = r_b2.accepted[0].image_id;

        let unknown_file = write_test_png(&root.join("surprise.png"));
        let unknown_src =
            crate::fs_watch::source_item_in_root(&root, &unknown_file, &exts).unwrap();
        let temp_id = catalog.upsert_at(&local, unknown_src, t0 + Duration::from_secs(2));
        assert_ne!(temp_id, b2_id);

        // Enrich temp_id before absorption; enrichment MUST NOT transfer to b2_id!
        let enricher = Enricher {
            alias: "embeddings".into(),
            id: "embeddings".into(),
            priority: 0,
        };
        let fence = Fence {
            request_id: 1,
            worker_gen: 1,
            gen: "g1".into(),
            repr_index: 0,
            stamp: None,
        };
        assert!(catalog.begin(temp_id, &enricher, fence));
        assert!(catalog.settle(
            &enricher,
            EnrichItemOutput {
                item_id: temp_id,
                request_id: 1,
                gen: "g1".into(),
                attributes: BTreeMap::new(),
                scores: BTreeMap::new(),
                representations: Vec::new(),
                state: Some(EnricherItemState::Done),
                background_pending: false,
            },
        ));
        assert_eq!(
            catalog.item(temp_id).unwrap().output_state(&enricher),
            Some(&EnricherItemState::Done)
        );

        let mut ready_b2 = placeholder("job-b2b", PointStatus::Ready);
        ready_b2.local_file = Some(unknown_file.to_string_lossy().into_owned());
        let promoted = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                None,
                &[ready_b2],
                t0 + Duration::from_secs(3),
            )
            .unwrap();
        assert_eq!(promoted.accepted[0].image_id, b2_id);
        assert_eq!(
            promoted.absorbed_removals,
            vec![ItemKey::file(&unknown_file)]
        );
        assert!(catalog.item(temp_id).is_none());
        assert!(catalog.is_ready(b2_id));
        // Enrichment did NOT transfer from temp_id -> b2_id must enrich cleanly under its own ID!
        assert_eq!(catalog.item(b2_id).unwrap().output_state(&enricher), None);
        assert_eq!(catalog.ready_count(), 2);
    }

    #[test]
    fn resubmitting_ready_point_with_different_file_returns_conflict_without_corrupting_state() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut catalog = Catalog::default();
        catalog.add_root(root.clone());
        let local = local_origin();
        let exts = BTreeSet::new();

        let f1 = write_test_png(&root.join("first.png"));
        let f2 = write_test_png(&root.join("second.png"));

        let mut ready1 = placeholder("job-immutable", PointStatus::Ready);
        ready1.local_file = Some(f1.to_string_lossy().into_owned());
        let res = catalog
            .upsert_reactive_points(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[ready1],
            )
            .unwrap();
        let id = res.accepted[0].image_id;
        let rev_before = catalog.revision;

        // Re-submitting the SAME Ready local_id with a DIFFERENT local_file MUST return Conflict!
        let mut ready2 = placeholder("job-immutable", PointStatus::Ready);
        ready2.local_file = Some(f2.to_string_lossy().into_owned());
        let err = catalog
            .upsert_reactive_points(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[ready2],
            )
            .unwrap_err();
        assert!(matches!(err, ReactiveCatalogError::Conflict(_)));
        assert_eq!(catalog.revision, rev_before);
        assert_eq!(catalog.file_aliases().get(&f1), Some(&id));
        assert!(!catalog.file_aliases().contains_key(&f2));
        assert_eq!(catalog.item(id).unwrap().primary_path(), f1.to_str());
    }

    #[test]
    fn atomic_batch_prevalidation_clear_provisional_probe_bump_and_reactive_edge_cases() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut catalog = Catalog::default();
        catalog.add_root(root.clone());
        let local = local_origin();
        let exts = BTreeSet::new();
        let t0 = Instant::now();

        // 1. Atomic batch pre-validation (#12): second bad point aborts entire batch with zero mutations.
        let p_good = placeholder("batch-good", PointStatus::Queued);
        let mut p_bad = placeholder("batch-bad", PointStatus::Queued);
        p_bad.position_cube = Some([f32::NAN, 0.0, 0.0]);
        assert!(catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[p_good.clone(), p_bad],
                t0,
            )
            .is_err());
        assert_eq!(catalog.len(), 0);
        assert_eq!(catalog.revision, 0);

        // Duplicate claimed file within a single batch is also rejected atomically.
        let shared = write_test_png(&root.join("shared.png"));
        let mut dup1 = placeholder("dup-1", PointStatus::Ready);
        dup1.local_file = Some(shared.to_string_lossy().into_owned());
        let mut dup2 = placeholder("dup-2", PointStatus::Ready);
        dup2.local_file = Some(shared.to_string_lossy().into_owned());
        assert!(matches!(
            catalog.upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[dup1, dup2],
                t0,
            ),
            Err(ReactiveCatalogError::Conflict(_))
        ));
        assert_eq!(catalog.len(), 0);

        // 2. Preview file rejects non-image extensions like .mp4 (#13c).
        let mp4 = root.join("clip.mp4");
        std::fs::write(&mp4, b"0000ftypisom").unwrap();
        let mut bad_preview = placeholder("bad-prev", PointStatus::Generating);
        bad_preview.preview_file = Some(mp4.to_string_lossy().into_owned());
        assert!(matches!(
            catalog.upsert_reactive_points_at(
                "plugin:live",
                "live",
                Some(&root),
                &local,
                &exts,
                1,
                Some(1),
                &[bad_preview],
                t0,
            ),
            Err(ReactiveCatalogError::InvalidParams(_))
        ));

        // 3. Symlink expected_file is rejected (#13d).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link_path = root.join("linked_expected.png");
            symlink(&shared, &link_path).unwrap();
            let mut sym_ph = placeholder("sym-ph", PointStatus::Generating);
            sym_ph.local_file = Some(link_path.to_string_lossy().into_owned());
            assert!(matches!(
                catalog.upsert_reactive_points_at(
                    "plugin:live",
                    "live",
                    None,
                    &local,
                    &exts,
                    1,
                    Some(1),
                    &[sym_ph],
                    t0,
                ),
                Err(ReactiveCatalogError::PermissionDenied(_))
            ));
        }

        // 4. active_placeholder_ids excludes Failed/Unexplored (#11) & pin_position keeps provisional_position=false (#13a).
        let mut pinned = placeholder("pinned-job", PointStatus::Generating);
        pinned.pin_position = true;
        let unexplored = placeholder("unexp-job", PointStatus::Unexplored);
        let r = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[pinned, unexplored],
                t0 + Duration::from_secs(1),
            )
            .unwrap();
        let pinned_id = r.accepted[0].image_id;
        let unexp_id = r.accepted[1].image_id;
        assert_eq!(
            catalog.active_placeholder_ids(10),
            BTreeSet::from([pinned_id])
        );

        // Follow-up update with pin_position=false preserves pin_position=true and provisional_position=false.
        let mut follow = placeholder("pinned-job", PointStatus::Generating);
        follow.pin_position = false;
        follow.progress = Some(0.5);
        catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[follow],
                t0 + Duration::from_secs(2),
            )
            .unwrap();
        let st = catalog.reactive_state(pinned_id).unwrap();
        assert!(st.pin_position);
        assert!(!st.provisional_position);

        // Failing placeholders releases ResidentPage protection immediately.
        let failed = catalog.fail_plugin_placeholders("plugin:live", "crashed");
        assert_eq!(failed, vec![pinned_id]);
        assert!(catalog.active_placeholder_ids(10).is_empty());
        assert!(!catalog.active_placeholder_ids(10).contains(&unexp_id));

        // 5. Subcase B2b probe absorption bumps facet_rev (#10), releases file_key identity (#18),
        //    and clear_provisional_after_layout drops reactive overlay while keeping facets/aliases (#9).
        let mut b2b_ph = placeholder("b2b-probe", PointStatus::Generating);
        b2b_ph
            .facets
            .insert("style".into(), FacetValue::Text("painterly".into()));
        let b2b_r = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[b2b_ph],
                t0 + Duration::from_secs(3),
            )
            .unwrap();
        let b2b_id = b2b_r.accepted[0].image_id;

        let b2b_file = write_test_png(&root.join("b2b_probed.png"));
        let b2b_src = crate::fs_watch::source_item_in_root(&root, &b2b_file, &exts).unwrap();
        let temp_id = catalog.upsert_at(&local, b2b_src, t0 + Duration::from_secs(4));
        let mut probe_facets = BTreeMap::new();
        probe_facets.insert("std.width".into(), FacetValue::Int(512));
        catalog.probe(temp_id, probe_facets, Vec::new());

        let mut b2b_ready = placeholder("b2b-probe", PointStatus::Ready);
        b2b_ready.local_file = Some(b2b_file.to_string_lossy().into_owned());
        catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                None,
                &[b2b_ready],
                t0 + Duration::from_secs(5),
            )
            .unwrap();
        let item = catalog.item(b2b_id).unwrap();
        assert_eq!(item.facets().get("std.width"), Some(&FacetValue::Int(512)));
        assert!(
            item.facet_revision("std.width") > 0,
            "absorbed probe facets must bump facet_revisions"
        );
        assert!(
            !catalog
                .identities
                .snapshot()
                .contains_key(&ItemKey::file(&b2b_file)),
            "absorbed temp file key must be released from identities pool"
        );

        catalog.clear_provisional_after_layout(b2b_id);
        assert!(catalog.reactive_state(b2b_id).is_none());
        assert_eq!(
            catalog.item(b2b_id).unwrap().facets().get("live.style"),
            Some(&FacetValue::Text("painterly".into()))
        );
        assert_eq!(catalog.file_aliases().get(&b2b_file), Some(&b2b_id));

        // 6. Tombstone resurrection as Ready clears stale reactive_facets (#13b).
        let mut doom = placeholder("resurrect-me", PointStatus::Generating);
        doom.facets
            .insert("stale".into(), FacetValue::Text("old".into()));
        catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[doom],
                t0 + Duration::from_secs(6),
            )
            .unwrap();
        catalog.remove_reactive_points("plugin:live", &["resurrect-me".into()]);
        let fresh_file = write_test_png(&root.join("fresh.png"));
        let mut reborn = placeholder("resurrect-me", PointStatus::Ready);
        reborn.local_file = Some(fresh_file.to_string_lossy().into_owned());
        let reborn_r = catalog
            .upsert_reactive_points_at(
                "plugin:live",
                "live",
                None,
                &local,
                &exts,
                1,
                Some(1),
                &[reborn],
                t0 + Duration::from_secs(7),
            )
            .unwrap();
        let reborn_item = catalog.item(reborn_r.accepted[0].image_id).unwrap();
        assert!(!reborn_item.facets().contains_key("live.stale"));

        // 7. Non-reactive source with alias "reactive" is remapped to "source-reactive" (#18).
        let tricky_origin = Origin {
            order: 99,
            plugin_id: "thirdparty:tricky".into(),
            alias: "reactive".into(),
        };
        let tricky_id = catalog.upsert(
            &tricky_origin,
            SourceItem {
                item_key: ItemKey::parse("reactive:abc:1").unwrap(),
                primary_kind: "image".into(),
                status: PointStatus::Ready,
                local_file: None,
                face_label: None,
                representations: Vec::new(),
                facets: BTreeMap::new(),
                caps: Vec::new(),
            },
        );
        assert!(catalog
            .item(tricky_id)
            .unwrap()
            .key
            .as_str()
            .starts_with("source-reactive:"));
    }
}
