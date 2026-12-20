//! Daemon-backed parts of a projection: mixed vectors, fitted layouts, and
//! axes between examples.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use spatial_plugin_protocol::LayoutProjectParams;
use spatial_sdk::api::ControlValue;
use spatial_sdk::{CancelToken, Result};

use crate::client::{describe, is_retryable, Scope};
use crate::exemplar::{centroid_direction, ExampleIndex, ExemplarAxis};
use crate::layout::{AxisCalibration, Cohort, Fitted, PCA_BOOTSTRAP};
use crate::manifold::{FitFailure, Manifold, ManifoldKey, Progress, Requested};
use crate::modality::{self, KindCounts, ModalityAligner};
use crate::panel::{Axis, Backend, Controls, Note, FITTING};
use crate::spaces::SpaceMix;
use crate::store::{lock_cancellable, MediaKind, SearchPath, Space, Vector};
use crate::Runtime;

/// How long a projection waits for a layout to be fitted. Small catalogs and
/// layouts that the daemon remembers arrive sooner, so they appear without a
/// detour through PCA. It is also how often a running fit updates the panel.
const FIT_WAIT: Duration = Duration::from_secs(3);
/// The same, when an earlier layout can be shown meanwhile.
const REFIT_WAIT: Duration = Duration::from_millis(250);
const FIT_POLL: Duration = Duration::from_millis(20);
/// What the requests of one projection can take together, of the 25 seconds
/// that the host gives it.
pub(crate) const PROJECTION_BUDGET: Duration = Duration::from_secs(20);
// The most that one request can take of it.
const SPACES_TIMEOUT: Duration = Duration::from_secs(5);
const VECTORS_TIMEOUT: Duration = Duration::from_secs(12);
const EXEMPLAR_TIMEOUT: Duration = Duration::from_secs(10);
const CACHED_EXEMPLARS: usize = 16;
const CACHED_VIEWS: usize = 64;

/// Items with a stored file, and the enrichment request that embedded them.
pub(crate) type SearchPaths = BTreeMap<u64, (SearchPath, u64)>;

/// Asks what the daemon offers. Without an answer, the last one still holds.
pub(crate) fn read_backend(
    runtime: &Runtime,
    cancel: &CancelToken,
    paths: &SearchPaths,
) -> Result<Backend> {
    let daemon = &runtime.daemon;
    let mixes = |offer: &crate::client::Offer| {
        offer
            .capabilities
            .is_some_and(|offered| offered.list_spaces && offered.weighted_mix)
    };
    let mut listing_error = None;
    if mixes(&daemon.offer()) && !paths.is_empty() {
        let scope = Scope {
            cancel,
            superseded: None,
        };
        let roots: BTreeSet<_> = paths
            .values()
            .filter_map(|(path, _)| path.root.clone())
            .collect();
        if let Err(error) = daemon.refresh_spaces(&scope, &roots, SPACES_TIMEOUT) {
            cancel.check()?;
            let is_unknown = daemon.offer().spaces.is_empty();
            listing_error = is_unknown.then(|| describe(&error));
        }
    }
    let offer = daemon.offer();
    let spaces = if mixes(&offer) {
        offer.spaces.clone()
    } else {
        Vec::new()
    };
    Ok(Backend {
        // The panel's first answer becomes the stored layout choice, so an
        // unknown daemon must not turn the default into PCA.
        fits_manifolds: offer
            .capabilities
            .is_none_or(|offered| offered.manifold_project),
        fits_manifolds_2d: offer
            .capabilities
            .is_some_and(|offered| offered.manifold_2d),
        // Daemons learned both in the same release.
        takes_instructions: offer
            .capabilities
            .is_some_and(|offered| offered.weighted_mix),
        has_choice: spaces.len() > 1 || spaces.iter().any(|space| !offer.embeds_in(&space.id)),
        spaces,
        listing_error,
    })
}

pub(crate) struct ExampleItem {
    id: u64,
    path: SearchPath,
    vector: Arc<Vector>,
}

/// The items at both ends of one axis.
pub(crate) struct Example {
    negative: Vec<ExampleItem>,
    positive: Vec<ExampleItem>,
}

impl Example {
    fn items(&self) -> impl Iterator<Item = &ExampleItem> {
        self.negative.iter().chain(&self.positive)
    }
}

/// The examples of each axis, or why they cannot be used.
pub(crate) struct Examples(pub [Option<std::result::Result<Example, String>>; 3]);

impl Examples {
    /// Looks the examples up among all known items, so that hiding one with a
    /// filter does not change its axis. Items in `view` win over others with
    /// the same file name.
    pub fn find(runtime: &Runtime, axes: &[Axis], view: &[u64]) -> Self {
        let is_example = |axis: &Axis| matches!(axis, Axis::Exemplar { .. });
        if !axes.iter().any(is_example) {
            return Self([None, None, None]);
        }
        let store = runtime.store.lock().unwrap();
        let index = ExampleIndex::new(store.items.iter().filter_map(|(id, item)| {
            item.vector.as_ref()?;
            Some((*id, item.search_path.as_ref()?.path.as_str()))
        }));
        let view: BTreeSet<_> = view.iter().copied().collect();
        let find = |text: &str| -> std::result::Result<Vec<_>, String> {
            let ids = index.resolve(text, |id| view.contains(&id))?;
            Ok(ids
                .into_iter()
                .filter_map(|id| {
                    let item = &store.items[&id];
                    Some(ExampleItem {
                        id,
                        path: item.search_path.clone()?,
                        vector: item.vector.clone()?,
                    })
                })
                .collect())
        };
        Self(std::array::from_fn(|axis| {
            let Some(Axis::Exemplar { negative, positive }) = axes.get(axis) else {
                return None;
            };
            if negative.is_empty() && positive.is_empty() {
                return None;
            }
            Some(find(negative).and_then(|negative| {
                let positive = find(positive)?;
                if negative.is_empty() || positive.is_empty() {
                    return Err("Add at least one item to each side".into());
                }
                Ok(Example { negative, positive })
            }))
        }))
    }

    pub fn items(&self) -> impl Iterator<Item = &ExampleItem> {
        self.0.iter().flatten().flatten().flat_map(Example::items)
    }

    /// Takes over the mixed vectors. An item without one keeps a vector that
    /// its axis then rejects.
    pub fn replace_vectors(&mut self, vectors: &MixedVectors) {
        for example in self.0.iter_mut().flatten().flatten() {
            for item in example.negative.iter_mut().chain(&mut example.positive) {
                if let Ok(vector) = &vectors[&item.id] {
                    item.vector = Arc::clone(vector);
                }
            }
        }
    }
}

pub(crate) type MixedVectors = BTreeMap<u64, std::result::Result<Arc<Vector>, String>>;

/// Gives every item, example, and excluded item its vector in `mix`, or the reason it has none.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_vectors(
    runtime: &Runtime,
    scope: &Scope<'_>,
    mix: &SpaceMix,
    groups: &BTreeMap<Space, Cohort>,
    paths: &SearchPaths,
    examples: &Examples,
    extra: &[(u64, SearchPath, Arc<Vector>)],
    deadline: Instant,
) -> Result<MixedVectors> {
    let items = groups
        .values()
        .flatten()
        .filter_map(|(id, vector)| Some((*id, (&paths.get(id)?.0, vector))));
    let examples = examples
        .items()
        .map(|item| (item.id, (&item.path, &item.vector)));
    let extra = extra.iter().map(|(id, path, vector)| (*id, (path, vector)));
    let wanted: BTreeMap<_, _> = items.chain(examples).chain(extra).collect();
    let revision = paths.values().map(|(_, request)| *request).max();
    let mut stored = HashMap::new();
    for space in mix.part_ids() {
        let missing: Vec<_> = wanted
            .values()
            .filter(|(_, vector)| vector.space.id != space)
            .map(|(path, _)| *path)
            .collect();
        if !missing.is_empty() {
            let vectors = runtime.daemon.stored_vectors(
                scope,
                space,
                &missing,
                revision.unwrap_or_default(),
                mix,
                VECTORS_TIMEOUT.min(deadline.saturating_duration_since(Instant::now())),
            )?;
            stored.insert(space, vectors);
        }
    }
    let mut blends = lock_cancellable(&runtime.blends, || scope.check())?;
    let mut mixed = BTreeMap::new();
    for (index, (id, (path, vector))) in wanted.into_iter().enumerate() {
        if index % 256 == 0 {
            scope.check()?;
        }
        let blended = blends.blend(mix, &path.path, |space| {
            if vector.space.id == space {
                Some(Arc::clone(vector))
            } else {
                stored.get(space)?.get(&path.path).cloned()
            }
        });
        mixed.insert(id, blended);
    }
    Ok(mixed)
}

/// The last projection of each recent session.
#[derive(Default)]
pub(crate) struct Views(VecDeque<(u64, u64)>);

impl Views {
    /// Whether the session asks for the same view again, as the host does while
    /// the readout of a running fit moves. Vectors arrive after the items are
    /// listed, so the number of `embedded` ones is part of the view.
    fn is_repeated(&mut self, params: &LayoutProjectParams, embedded: usize) -> bool {
        let mut hash = DefaultHasher::new();
        embedded.hash(&mut hash);
        (
            &params.catalog_id,
            params.catalog_complete,
            params.enrichment_settled,
            &params.item_ids,
        )
            .hash(&mut hash);
        for (id, value) in &params.control_values {
            if !id.starts_with(FITTING) {
                (id, format!("{value:?}")).hash(&mut hash);
            }
        }
        let view = (params.session, hash.finish());
        let known = self.0.iter().position(|(id, _)| *id == params.session);
        let last = known.and_then(|index| self.0.remove(index));
        if self.0.len() == CACHED_VIEWS {
            self.0.pop_front();
        }
        self.0.push_back(view);
        last == Some(view)
    }
}

/// An axis and why it is missing or less precise than it could be.
type Solution = (Option<Arc<ExemplarAxis>>, Option<String>);

struct Solved {
    basis: u64,
    balance_media: bool,
    negative: Vec<Arc<Vector>>,
    positive: Vec<Arc<Vector>>,
    solution: Solution,
}

/// Recent axes between examples, solved once per basis so that they hold still
/// while items arrive.
#[derive(Default)]
pub(crate) struct SolvedExemplars(VecDeque<Solved>);

impl SolvedExemplars {
    fn position(&self, basis: u64, balance_media: bool, example: &Example) -> Option<usize> {
        let is_same = |vectors: &[Arc<Vector>], items: &[ExampleItem]| {
            vectors.len() == items.len()
                && vectors
                    .iter()
                    .zip(items)
                    .all(|(vector, item)| Arc::ptr_eq(vector, &item.vector))
        };
        self.0.iter().position(|solved| {
            solved.basis == basis
                && solved.balance_media == balance_media
                && is_same(&solved.negative, &example.negative)
                && is_same(&solved.positive, &example.positive)
        })
    }
}

/// The cohort of one projection and the space it is in.
pub(crate) struct Fitter<'a> {
    pub runtime: &'a Runtime,
    pub scope: &'a Scope<'a>,
    pub params: &'a LayoutProjectParams,
    pub mix: &'a SpaceMix,
    /// Raw (unaligned) cohort vectors for the selected space.
    pub cohort: &'a Cohort,
    pub kinds: &'a BTreeMap<u64, MediaKind>,
    pub paths: &'a SearchPaths,
    pub deadline: Instant,
    /// Whether every listed item's enrichment had settled.
    pub loaded: bool,
}

impl Fitter<'_> {
    fn path(&self, id: u64) -> Option<&str> {
        Some(self.paths.get(&id)?.0.path.as_str())
    }

    fn kind(&self, id: u64) -> MediaKind {
        self.kinds.get(&id).copied().unwrap_or(MediaKind::Image)
    }

    /// Returns the fitted layout of this catalog, starting and briefly awaiting
    /// a fit when one is due.
    pub fn manifold(&self, controls: &Controls, mut refit: bool) -> Result<Progress> {
        let Some(method) = controls.active_manifold_method() else {
            return Ok(Progress::default());
        };
        let count = self.cohort.len();
        if count < controls.sampler.min_items() {
            return Ok(Progress::default());
        }
        let catalog_complete = self.params.catalog_complete;
        let can_fit = catalog_complete || refit || count >= PCA_BOOTSTRAP;
        let params = controls.manifold_params();
        let daemon_aligns = self
            .runtime
            .daemon
            .offer()
            .capabilities
            .is_some_and(|offered| offered.modality_alignment);
        let align_modalities = controls.balance_media && daemon_aligns;
        let key = ManifoldKey {
            catalog: self.params.catalog_id.clone(),
            space: self.mix.space().id.clone(),
            method,
            params: params.to_string(),
            align_modalities,
        };
        let requested = Requested {
            count,
            catalog_complete,
            loaded: self.loaded,
            kind_counts: if align_modalities {
                modality::kind_counts(self.cohort, self.kinds)
            } else {
                KindCounts::new()
            },
        };
        let asked = Instant::now();
        let read_seconds = |fit: u64| {
            let readout = self.params.control_values.get(&format!("{FITTING}{fit}"));
            readout.and_then(ControlValue::as_number)
        };
        let is_repeated = lock_cancellable(&self.runtime.layout, || self.scope.check())?
            .views
            .is_repeated(self.params, count)
            && self.params.activated.is_none();
        loop {
            let mut layout = lock_cancellable(&self.runtime.layout, || self.scope.check())?;
            let progress = layout.manifolds.advance(
                &key,
                self.params.session,
                &requested,
                can_fit,
                refit,
                |id, cancel, reply| {
                    let daemon = Arc::clone(&self.runtime.daemon);
                    let mix = self.mix.clone();
                    let params = params.clone();
                    let ids: Vec<_> = self.cohort.iter().map(|(id, _)| *id).collect();
                    let cohort: Vec<_> = self
                        .cohort
                        .iter()
                        .filter_map(|(id, vector)| {
                            Some((
                                self.path(*id)?.to_owned(),
                                Arc::clone(vector),
                                self.kind(*id),
                            ))
                        })
                        .collect();
                    let fit = move || {
                        let scope = Scope {
                            cancel: &cancel,
                            superseded: None,
                        };
                        let paths: Vec<_> =
                            cohort.iter().map(|(path, _, _)| path.as_str()).collect();
                        let manifold = daemon
                            .project_manifold(
                                &scope,
                                &paths,
                                &mix,
                                method,
                                &params,
                                refit,
                                align_modalities,
                            )
                            .and_then(|fitted| {
                                let mut fit = Manifold::new(
                                    id,
                                    &cohort,
                                    fitted.paths,
                                    fitted.coords,
                                    align_modalities,
                                )?;
                                if ids.len() == fit.len()
                                    && ids.len() <= crate::manifold::TARGET_COHORT_LIMIT
                                {
                                    fit.cohort_digest = Some(crate::manifold::cohort_digest(
                                        ids.into_iter().zip(&cohort).map(
                                            |(id, (path, vector, kind))| {
                                                (id, Some(path.as_str()), vector.as_ref(), *kind)
                                            },
                                        ),
                                    ));
                                }
                                Ok(fit)
                            })
                            .map_err(|error| FitFailure {
                                is_passing: is_retryable(&error),
                                message: describe(&error),
                            });
                        let _ = reply.send(manifold);
                    };
                    // Without a thread, the dropped sender reports the failure.
                    let _ = thread::Builder::new()
                        .name("media-index-layout".into())
                        .spawn(fit);
                },
            );
            drop(layout);
            let Some(fitting) = progress.fitting else {
                return Ok(progress);
            };
            // A new view shows the earlier layout, or PCA, once the fit has
            // proved to be slow. Asking again for the same view waits for news.
            let is_over = match (is_repeated, &progress.fit) {
                (true, _) => asked.elapsed() >= FIT_WAIT,
                (false, Some(_)) => fitting.elapsed >= REFIT_WAIT,
                (false, None) => fitting.elapsed >= FIT_WAIT,
            };
            let is_over = is_over || Instant::now() >= self.deadline;
            // The host only asks again once the readout has moved.
            if is_over && read_seconds(fitting.id) != Some(fitting.seconds()) {
                return Ok(progress);
            }
            refit = false;
            thread::sleep(FIT_POLL);
            self.scope.check()?;
        }
    }

    pub fn manifold_note(&self, controls: &Controls, progress: &Progress) -> Option<Note> {
        let count = self.cohort.len();
        let min_items = controls.sampler.min_items();
        let value = match (&progress.fit, &progress.failure) {
            (Some(_), Some(failure)) => format!("Keeping the last layout: {failure}"),
            (Some(fit), None) => format!("Fitted on {} items", fit.len()),
            (None, Some(failure)) => format!("Showing PCA: {failure}"),
            (None, None) if count < min_items && self.params.catalog_complete => {
                format!("Showing PCA: a layout needs at least {min_items} items")
            }
            (None, None) => return None,
        };
        Some(Note {
            id: "layout_note",
            label: controls.sampler.label(),
            value,
        })
    }

    /// Positions of the whole cohort in a fitted layout.
    pub fn place(&self, manifold: &Manifold) -> Result<BTreeMap<u64, [f64; 3]>> {
        let items: Vec<_> = self
            .cohort
            .iter()
            .map(|(id, vector)| (self.path(*id).unwrap_or_default(), vector, self.kind(*id)))
            .collect();
        let positions = manifold.place(&items, || self.scope.check())?;
        Ok(self
            .cohort
            .iter()
            .map(|(id, _)| *id)
            .zip(positions)
            .collect())
    }

    pub fn exemplar_axis(
        &self,
        example: &Example,
        fit: Option<&Fitted>,
        balance_media: bool,
    ) -> Result<Solution> {
        if let Some(item) = example
            .items()
            .find(|item| item.vector.space != *self.mix.space())
        {
            let reason = format!("{} has no embedding in this space", item.path.path);
            return Ok((None, Some(reason)));
        }
        let Some(fit) = fit else {
            let aligner = balance_media
                .then(|| ModalityAligner::fit(self.cohort, self.kinds))
                .flatten();
            let cohort = aligner.as_ref().map_or_else(
                || self.cohort.clone(),
                |a| a.apply_cohort(self.cohort, self.kinds),
            );
            return Ok(self.centroid_axis(example, &cohort, aligner.as_ref()));
        };
        let has_mixed = modality::has_mixed_modalities(&fit.cohort, &fit.kinds);
        let effective_balance = balance_media && has_mixed;
        let asks_again = self.params.activated.as_deref().is_some_and(|id| {
            matches!(id, "refit" | "refit_pca" | "text_instruction") || id.starts_with("text_axis_")
        });
        {
            let layout = lock_cancellable(&self.runtime.layout, || self.scope.check())?;
            if let Some(index) = layout
                .exemplars
                .position(fit.id, effective_balance, example)
            {
                let (axis, note) = &layout.exemplars.0[index].solution;
                if note.is_none() || !asks_again {
                    return Ok((axis.clone(), note.clone()));
                }
            }
        }
        let solution = match self.solve_axis(example, fit, effective_balance) {
            Ok(Some(axis)) => (Some(Arc::new(axis)), None),
            Ok(None) => self.centroid_axis(example, &fit.cohort, fit.aligner.as_deref()),
            Err(error) => {
                self.scope.check()?;
                let (axis, note) = self.centroid_axis(example, &fit.cohort, fit.aligner.as_deref());
                let reason = format!("Using the difference of means: {}", describe(&error));
                (axis, note.or(Some(reason)))
            }
        };
        let vectors = |items: &[ExampleItem]| -> Vec<_> {
            items.iter().map(|item| Arc::clone(&item.vector)).collect()
        };
        let mut layout = lock_cancellable(&self.runtime.layout, || self.scope.check())?;
        let solved = &mut layout.exemplars;
        if let Some(index) = solved.position(fit.id, effective_balance, example) {
            solved.0.remove(index);
        } else if solved.0.len() == CACHED_EXEMPLARS {
            solved.0.pop_front();
        }
        solved.0.push_back(Solved {
            basis: fit.id,
            balance_media: effective_balance,
            negative: vectors(&example.negative),
            positive: vectors(&example.positive),
            solution: solution.clone(),
        });
        Ok(solution)
    }

    /// Asks the daemon for the direction that best separates the examples
    /// against the variation of the fitted cohort.
    fn solve_axis(
        &self,
        example: &Example,
        fit: &Fitted,
        align_modalities: bool,
    ) -> Result<Option<ExemplarAxis>> {
        let offer = self.runtime.daemon.offer();
        let Some(offered) = offer.capabilities else {
            return Ok(None);
        };
        if !offered.exemplar_axis {
            return Ok(None);
        }
        // When modality balancing is active on a mixed cohort, a daemon without
        // `modality_alignment` would solve on raw vectors and mismatch the
        // aligned layout space; fall back to local centroid_axis instead.
        if align_modalities && !offered.modality_alignment {
            return Ok(None);
        }
        let fitted: Vec<String> = {
            let store = self.runtime.store.lock().unwrap();
            fit.cohort
                .iter()
                .filter_map(|(id, _)| Some(store.items.get(id)?.search_path.as_ref()?.path.clone()))
                .collect()
        };
        let paths: BTreeSet<&str> = fitted
            .iter()
            .map(String::as_str)
            .chain(example.items().map(|item| item.path.path.as_str()))
            .collect();
        let names = |items: &'_ [ExampleItem]| -> Vec<String> {
            items.iter().map(|item| item.path.path.clone()).collect()
        };
        let reply = self.runtime.daemon.exemplar_axis(
            self.scope,
            &names(&example.negative),
            &names(&example.positive),
            &paths,
            self.mix,
            EXEMPLAR_TIMEOUT.min(self.deadline.saturating_duration_since(Instant::now())),
            align_modalities,
        )?;
        Ok(reply.map(|reply| ExemplarAxis {
            direction: reply.direction,
            mean: reply.mean_projection,
            extent: reply.scale_p98,
        }))
    }

    fn centroid_axis(
        &self,
        example: &Example,
        cohort: &Cohort,
        aligner: Option<&ModalityAligner>,
    ) -> Solution {
        let store_kinds: BTreeMap<u64, MediaKind> = if aligner.is_some() {
            let store = self.runtime.store.lock().unwrap();
            example
                .items()
                .filter_map(|item| Some((item.id, store.items.get(&item.id)?.kind)))
                .collect()
        } else {
            BTreeMap::new()
        };
        let vectors = |items: &[ExampleItem]| -> Vec<_> {
            items
                .iter()
                .map(|item| match aligner {
                    Some(aligner) => {
                        let kind = store_kinds
                            .get(&item.id)
                            .copied()
                            .unwrap_or_else(|| self.kind(item.id));
                        aligner.apply_vector(&item.vector, kind)
                    }
                    None => Arc::clone(&item.vector),
                })
                .collect()
        };
        let direction =
            centroid_direction(&vectors(&example.negative), &vectors(&example.positive));
        let Some(direction) = direction else {
            return (None, Some("Both sides have the same embedding".into()));
        };
        let mut axis = ExemplarAxis {
            direction,
            mean: 0.0,
            extent: 0.0,
        };
        let raw: Vec<_> = cohort.iter().map(|(_, vector)| axis.raw(vector)).collect();
        let AxisCalibration { mean, extent } = AxisCalibration::centered(&raw);
        axis.mean = mean;
        axis.extent = extent;
        (Some(Arc::new(axis)), None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use spatial_sdk::api::ControlValues;

    #[test]
    fn a_projection_without_time_left_does_not_wait_for_a_fit() {
        let config = crate::Config {
            socket_path: None,
            daemon_command: String::new(),
            device: "cpu".into(),
            gpu_contention: "wait".into(),
            auto_index: "off".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let runtime = Runtime::new(
            (config, spatial_sdk::api::TextCommitMode::BlurOrIdle),
            Arc::default(),
        );
        let space = Space {
            id: "visual".into(),
            dim: 2,
        };
        let vector = Arc::new(Vector::normalized(space.clone(), vec![1.0, 0.0], None).unwrap());
        let cohort: Vec<_> = (1..=8).map(|id| (id, Arc::clone(&vector))).collect();
        let params = serde_json::from_value(json!({
            "layout_id": "embeddings", "catalog_id": "folder", "catalog_complete": true,
            "item_ids": [1, 2, 3, 4, 5, 6, 7, 8], "offset": 0, "limit": 100
        }))
        .unwrap();
        let backend = Backend {
            fits_manifolds: true,
            ..Backend::default()
        };
        let controls = Controls::read(&ControlValues::new(), None, &backend);
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let kinds = BTreeMap::new();
        let fitter = Fitter {
            runtime: &runtime,
            scope: &scope,
            params: &params,
            mix: &SpaceMix::single(&space),
            cohort: &cohort,
            kinds: &kinds,
            paths: &SearchPaths::new(),
            deadline: Instant::now(),
            loaded: true,
        };
        let key = ManifoldKey {
            catalog: "folder".into(),
            space: "visual".into(),
            method: "tsne_3d",
            params: controls.manifold_params().to_string(),
            align_modalities: false,
        };
        let requested = Requested {
            count: 8,
            catalog_complete: true,
            loaded: true,
            kind_counts: KindCounts::new(),
        };
        let mut unanswered = None;
        runtime.layout.lock().unwrap().manifolds.advance(
            &key,
            0,
            &requested,
            true,
            false,
            |_, _, reply| unanswered = Some(reply),
        );
        let started = Instant::now();
        let progress = fitter.manifold(&controls, false).unwrap();
        assert_eq!(progress.fitting.map(|fitting| fitting.id), Some(1));
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}
