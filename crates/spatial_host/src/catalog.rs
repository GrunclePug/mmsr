//! Stable item identities, per-origin contributions, and fenced enrichment.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{self, Write};
use std::ops::Bound::{Excluded, Unbounded};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spatial_api::{ControlValue, ControlValues, ProjectionPoint, WebMedia};
use spatial_plugin_protocol::content::{match_representations, SelectorMatch};
use spatial_plugin_protocol::{
    AcceptSelector, CatalogOrigin, CatalogRecord, CatalogSnapshot, CatalogSnapshotParams,
    ContentStamp, EnrichBatchItem, EnrichItemOutput, EnricherItemState, FacetColumn, FacetSchema,
    FacetValue, FacetValueKind, ItemKey, LayoutPointOutput, Representation, RepresentationAccess,
    RepresentationRole, ScoreAxisPolicy, SourceItem, MAX_CATALOG_SNAPSHOT_ITEMS, MAX_FRAME_BYTES,
};

use crate::warm_cache::{CachedItem, MAX_ITEMS};

const CATALOG_PAGE_BYTES: usize = 8 * 1024 * 1024;
// Reserve space for the JSON-RPC response envelope.
const CATALOG_FRAME_BYTES: usize = MAX_FRAME_BYTES - 1024;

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
    pub facet_rev: u64,
    facet_revisions: BTreeMap<String, u64>,
    sources: Vec<(Contribution, SourceItem)>,
    enrichment: BTreeMap<Enricher, Enrichment>,
    probe_facets: BTreeMap<String, FacetValue>,
    probe_reprs: Vec<Representation>,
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
    origin_order: BTreeMap<usize, usize>,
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
                    let old_facets = item.facets();
                    item.sources.sort_by(compare);
                    if item.invalidate_inputs(old_facets) {
                        self.dirty_probes.push_back(item.id);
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

    pub fn upsert(&mut self, origin: &Origin, mut source: SourceItem) -> u64 {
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
        let key = local_file.map_or_else(
            || {
                let prefix = local_key.as_str().split(':').next().unwrap_or_default();
                if origin.plugin_id == crate::core_builtin::LOCAL_FS
                    || (prefix == origin.alias && prefix != "file" && prefix != "url")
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
                let namespace = if origin.alias == "file" {
                    "source-file"
                } else {
                    &origin.alias
                };
                ItemKey::parse(format!("{namespace}:{local_key}")).expect("nonempty key")
            },
            |path| ItemKey::file(&path),
        );
        self.upsert_key(contribution, source, key)
    }

    fn upsert_key(&mut self, contribution: Contribution, source: SourceItem, key: ItemKey) -> u64 {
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
                key,
                item_rev: 0,
                media_rev: 0,
                primary_rev: 0,
                primary_identity: None,
                face_identity: None,
                discovery_ordinal: self.next_discovery_ordinal,
                facet_rev: 0,
                facet_revisions: BTreeMap::new(),
                sources: Vec::new(),
                enrichment: BTreeMap::new(),
                probe_facets: BTreeMap::new(),
                probe_reprs: Vec::new(),
            }
        });
        let existing = item
            .sources
            .iter()
            .position(|(key, _)| *key == contribution);
        if existing.is_none_or(|index| item.sources[index].1 != source) {
            if item.sources.is_empty() {
                self.live_count += 1;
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
            if item.invalidate_inputs(old_facets) {
                self.dirty_probes.push_back(item.id);
            }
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
            let old_facets = item.facets();
            item.sources
                .retain(|((owner, local), _)| owner != origin || key != local);
            if item.sources.is_empty() {
                self.live_count -= 1;
            }
            if item.invalidate_inputs(old_facets) {
                self.dirty_probes.push_back(item.id);
            }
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
                let probe_id = item.invalidate_inputs(old_facets).then_some(item.id);
                self.dirty_probes.extend(probe_id);
                self.source_revision += 1;
                self.output_revision += 1;
                self.lookup_revision += 1;
                self.revision += 1;
            }
        }
    }

    pub(crate) fn cache_items(&self, probed: &BTreeMap<u64, u64>) -> Vec<CachedItem> {
        let mut items: Vec<_> = self.items().collect();
        items.sort_unstable_by_key(|item| item.discovery_ordinal);
        items
            .into_iter()
            .take(MAX_ITEMS)
            .map(|item| CachedItem {
                key: item.key.clone(),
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
                self.output_revision += 1;
                if reprs_changed || source_url_changed {
                    self.lookup_revision += 1;
                }
                self.revision += 1;
            }
        }
    }

    pub fn add_fetched(&mut self, origin: &Origin, key: &ItemKey, repr: Representation) {
        let contribution = (origin.clone(), key.clone());
        let Some(global) = self.contributions.get(&contribution) else {
            return;
        };
        let item = self.items.get_mut(global).expect("indexed item");
        let old_facets = item.facets();
        let source = item
            .sources
            .iter_mut()
            .find_map(|(key, source)| (*key == contribution).then_some(source))
            .expect("indexed contribution");
        if !source.representations.contains(&repr) {
            source.representations.insert(0, repr);
            if item.invalidate_inputs(old_facets) {
                self.dirty_probes.push_back(item.id);
            }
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
                let probe_id = item.invalidate_inputs(old_facets).then_some(item.id);
                self.dirty_probes.extend(probe_id);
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
            self.output_revision += 1;
            if lookup_changed {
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
        let face_path = face
            .and_then(file_path)
            .filter(|face| *face != path)
            .map(str::to_owned);
        let source = &item.sources.first().expect("live item").1;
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
        ProjectionPoint {
            image_id: item.id as usize,
            point_key: Some(item.key.to_string()),
            path,
            face_path,
            position: layout.position,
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
            mutable_position: layout.mutable_position,
            media_rev: item.media_rev,
            primary_rev: item.primary_rev,
            caps: caps.into_iter().collect(),
            face_label: (face.is_none()
                && (item.primary_path().is_none()
                    || !matches!(source.primary_kind.as_str(), "image" | "video")))
            .then(|| {
                source
                    .face_label
                    .clone()
                    .unwrap_or_else(|| source.primary_kind.clone())
            }),
            progress: None,
            position_provisional: false,
        }
    }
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
        group: Some(spatial_api::PointGroup {
            key: format!("__unmapped:{reason}"),
            index: [index, 0, 0],
            offset: [0.0; 3],
        }),
        coordinate_labels: [Some(reason.to_owned()), None, None],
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
