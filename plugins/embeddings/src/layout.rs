use std::collections::{hash_map::DefaultHasher, BTreeMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use spatial_pca::{quantile_type7, LayoutSpaceId, LinearConstraint, PcaFrame};
use spatial_plugin_protocol::{
    EnricherItemState, LayoutPointOutput, LayoutProjectParams, LayoutProjectResult, LayoutScore,
    LayoutScores, LayoutUnprojectParams, LayoutUnprojectResult, NeighborMetric, NullspacePrior,
    RpcError, ScoreAxisPolicy, UnprojectAxisPole, UnprojectEmbeddingResult, UnprojectNeighbor,
    MAX_UNPROJECT_K,
};
use spatial_sdk::api::{ControlValue, ControlValues, PanelLayoutHint, ProjectionPoint, StatLine};
use spatial_sdk::{rpc_failure, AttachmentMap, CancelToken, LayoutHandler, PluginContext, Result};

use crate::exemplar::{orthogonalize_direction, summarize, ExampleIndex, ExemplarAxis};
#[cfg(unix)]
use crate::fitting::{self, Examples, Fitter};
use crate::grid;
#[cfg(unix)]
use crate::manifold::Manifolds;
use crate::manifold::{world_coordinates, Manifold};
use crate::modality::{self, KindCounts, ModalityAligner, ModalityCalibration};
use crate::panel::{
    suppress_legacy_controls, Axis, Backend, Controls, GridOrder, Note, SearchMode,
};
use crate::spaces::{retain_recent_mixes, SpaceMix};
use crate::store::{
    distinct_space, lock_cancellable, similarity, MediaKind, Progress, Space, Vector, Waited,
};
use crate::{Embeddings, Runtime};

#[cfg(unix)]
#[path = "target.rs"]
pub(crate) mod target;
const CUBE_EXTENT: f64 = 12.0;
pub(crate) const PCA_BOOTSTRAP: usize = 64;
/// A basis is refitted once its cohort has grown by this factor, so a catalog
/// that streams in costs a logarithmic number of fits.
const STREAMING_REFIT_GROWTH: f64 = 4.0;
/// Embeddings keep arriving after the host has listed a catalog, and nothing
/// marks the last one. A lower factor then keeps at least two thirds of the
/// cohort in the basis, while single additions to all but the smallest catalogs
/// move nothing.
const COMPLETE_REFIT_GROWTH: f64 = 1.5;
/// Share of a text axis cohort that lands inside the cube.
const CALIBRATION_QUANTILE: f64 = 0.98;
const CALIBRATION_QUANTILE_MIN_COHORT: usize = 16;
/// Keeps the calibrated cohort within this many cube half-widths. Only near
/// duplicates with a few strays reach it.
const CALIBRATION_MAX_REACH: f64 = 8.0;
/// Spreads at or below the rounding error of an `f32` cosine carry no signal.
const CALIBRATION_FLOOR: f64 = 1e-6;
/// A placed query marker stands over this many of its best matches when its
/// own position cannot be read.
const MARKER_MATCHES: usize = 8;
/// How long a projection waits for media-index to read its text before it
/// asks the host to come back. Loading a model can take far longer than the
/// host gives a projection.
pub(crate) const TEXT_WAIT: Duration = Duration::from_secs(3);
/// How soon the host asks again for a projection that waits for media-index.
const TEXT_RETRY_MS: u64 = 500;
/// The same while there is no media-index, for which nothing waits.
const TEXT_START_RETRY_MS: u64 = 1_000;
const CACHED_BASES: usize = 8;
const CACHED_FRAMES: usize = 4;
const KNN_WEIGHT_EPS: f64 = 0.25;
const CELL_OCCUPIED_RADIUS_CUBE: f32 = 0.75;
const LOCAL_KNN_PRIOR_RADIUS_FACTOR: f32 = 2.5;
const LINEAR_RIDGE: f64 = 1e-4;

pub(crate) type Cohort = Vec<(u64, Arc<Vector>)>;

#[derive(Default)]
pub(crate) struct LayoutState {
    next_basis: u64,
    fits: VecDeque<Baseline>,
    frames: VecDeque<CachedEmbeddingFrame>,
    sessions: VecDeque<(u64, SessionControls)>,
    #[cfg(unix)]
    pub manifolds: Manifolds,
    #[cfg(unix)]
    pub exemplars: crate::fitting::SolvedExemplars,
    #[cfg(unix)]
    pub views: crate::fitting::Views,
}

impl LayoutState {
    pub(crate) fn copy_sessions_from(&mut self, other: &Self) {
        self.sessions = other.sessions.clone();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SessionAxisSnapshot {
    pub dimensions: usize,
    pub place: bool,
    pub axes: [Axis; 3],
    pub view_item_ids: Vec<u64>,
}

#[derive(Clone, Default)]
struct SessionControls {
    scale: Option<SessionScaleState>,
    suppressed_legacy_controls: BTreeMap<String, String>,
    last_axes: Option<SessionAxisSnapshot>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SessionScaleMode {
    AutoNonGrid,
    DefaultGrid,
    Manual,
}

#[derive(Clone, Copy)]
struct SessionScaleState {
    mode: SessionScaleMode,
    even_grid: bool,
    baseline_incoming_scale: Option<f64>,
    last_emitted_scale: Option<f64>,
}

impl SessionScaleState {
    // The host can send either the value saved before toggling the grid
    // or the slider value from the last panel.
    fn is_replay(self, incoming: Option<f64>) -> bool {
        incoming.is_none_or(|scale| {
            [self.baseline_incoming_scale, self.last_emitted_scale]
                .into_iter()
                .flatten()
                .any(|v| (v - scale).abs() <= 1e-6)
        })
    }
}

impl SessionControls {
    fn apply_scale(
        &mut self,
        params: &LayoutProjectParams,
        controls: &mut Controls,
        unit_positions: &[[f64; 3]],
    ) {
        use SessionScaleMode::*;
        let even_grid = controls.even_grid;
        let incoming = params
            .control_values
            .get("scale")
            .and_then(|v| v.as_number());
        let previous = self.scale.filter(|state| state.even_grid == even_grid);
        let (mode, baseline) = match params.activated.as_deref() {
            Some("scale") => (Manual, None),
            Some("even_grid") => (if even_grid { DefaultGrid } else { AutoNonGrid }, incoming),
            _ => match previous {
                None if !even_grid && incoming.is_none() => (AutoNonGrid, None),
                Some(state) if state.is_replay(incoming) => {
                    (state.mode, state.baseline_incoming_scale)
                }
                _ => (Manual, None),
            },
        };
        controls.scale = match mode {
            AutoNonGrid => grid::recommended_non_grid_scale(unit_positions),
            DefaultGrid => 1.0,
            Manual => controls.scale,
        };
        self.scale = Some(SessionScaleState {
            mode,
            even_grid,
            baseline_incoming_scale: baseline,
            last_emitted_scale: Some(controls.scale),
        });
    }
}

/// Whether a larger cohort has left a fit behind.
pub(crate) fn is_outgrown(
    fitted: usize,
    fitted_complete: bool,
    count: usize,
    catalog_complete: bool,
) -> bool {
    let growth = count as f64 / fitted as f64;
    count > fitted
        && ((catalog_complete && !fitted_complete)
            || growth >= STREAMING_REFIT_GROWTH
            || (catalog_complete && growth >= COMPLETE_REFIT_GROWTH))
}

struct Baseline {
    catalog: String,
    space: Space,
    balance_media: bool,
    primary: bool,
    fitted_complete: bool,
    /// Whether every listed item's enrichment had settled when the basis was fitted.
    fitted_loaded: bool,
    fit: Arc<Fitted>,
}

impl Baseline {
    /// Whether a larger cohort has left this basis behind. Only growth counts,
    /// so filtered views of one catalog cannot refit it in turns. That includes
    /// a manual fit on a filtered view once the filter is cleared.
    ///
    /// Embeddings keep arriving after the host has listed a catalog, so a
    /// basis fitted before they all did is fitted again once they have. Text
    /// axes calibrate on the fitted cohort, and would keep a partial mean.
    fn is_outgrown(
        &self,
        count: usize,
        current_counts: &KindCounts,
        catalog_complete: bool,
        loaded: bool,
    ) -> bool {
        let fitted = self.fit.cohort.len();
        // Without an axis every point sits at the origin.
        let is_flat = self.fit.frame.rank == 0;
        let modality_outgrown = self.balance_media
            && modality::is_modality_outgrown(
                &self.fit.kind_counts,
                self.fitted_complete,
                current_counts,
                catalog_complete,
            );
        is_outgrown(fitted, self.fitted_complete, count, catalog_complete)
            || modality_outgrown
            || (count > fitted && (is_flat || (loaded && !self.fitted_loaded)))
    }
}

pub(crate) struct Fitted {
    pub id: u64,
    #[cfg(unix)]
    pca_digest: Option<[u8; 32]>,
    frame: Arc<PcaFrame>,
    /// Cohort in layout space (aligned via `aligner` when `balance_media` is true).
    pub cohort: Cohort,
    /// Media kind of every item in `cohort`, preserved even when filters hide items.
    pub kinds: BTreeMap<u64, MediaKind>,
    /// Counts per media kind across `cohort`.
    pub kind_counts: KindCounts,
    /// Frozen cross-modal vector alignment computed at fit time.
    pub aligner: Option<Arc<ModalityAligner>>,
}

/// Centers and scales the raw values of one axis. An `extent` of zero leaves
/// the spread alone.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct AxisCalibration {
    pub mean: f64,
    pub extent: f64,
}

impl AxisCalibration {
    /// Scales by the widest value without moving the origin.
    fn widest(values: &[f64]) -> Self {
        Self {
            mean: 0.0,
            extent: values.iter().map(|value| value.abs()).fold(0.0, f64::max),
        }
    }

    /// Centers on the mean, which removes the bias one prompt has over another
    /// across a whole catalog, and scales by a quantile that a lone outlier
    /// cannot set.
    pub fn centered(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let deviations: Vec<_> = values.iter().map(|value| (value - mean).abs()).collect();
        let widest = deviations.iter().copied().fold(0.0, f64::max);
        let extent = (values.len() >= CALIBRATION_QUANTILE_MIN_COHORT)
            .then(|| quantile_type7(&deviations, CALIBRATION_QUANTILE))
            .flatten()
            .filter(|&extent| extent > CALIBRATION_FLOOR)
            .map_or(widest, |extent| extent.max(widest / CALIBRATION_MAX_REACH));
        Self {
            mean,
            extent: if extent > CALIBRATION_FLOOR {
                extent
            } else {
                0.0
            },
        }
    }

    /// The coordinate that one `extent` away from the mean maps to.
    fn half_width(self, scale: f64) -> f64 {
        if self.extent > 0.0 {
            CUBE_EXTENT * scale
        } else {
            scale
        }
    }

    fn gain(self, scale: f64) -> f64 {
        if self.extent > 0.0 {
            CUBE_EXTENT * scale / self.extent
        } else {
            scale
        }
    }

    pub(crate) fn apply(self, raw: f64, scale: f64) -> f64 {
        self.gain(scale) * (raw - self.mean)
    }
}

#[derive(Clone)]
struct CachedEmbeddingFrame {
    #[cfg(unix)]
    pca_digest: Option<[u8; 32]>,
    #[cfg(unix)]
    aligner: Option<Arc<ModalityAligner>>,
    #[cfg(unix)]
    sampler: String,
    #[cfg(unix)]
    target_catalog: Arc<target::PinnedCatalog>,
    #[cfg(unix)]
    owned: Arc<Vec<(u64, Arc<Vector>, MediaKind)>>,
    #[cfg(unix)]
    image_calibration: [AxisCalibration; 3],
    #[cfg(unix)]
    /// The daemon scored single-pole axes by a metric no vector inverts.
    nonlinear_native: bool,
    #[cfg(unix)]
    native_search_active: bool,
    session: u64,
    frame_id: String,
    projection_seq: u64,
    space: Space,
    /// The spaces that a text vector has to be lifted into.
    #[cfg(unix)]
    mix: Option<SpaceMix>,
    /// The fitted layout that placed the items, which no axis explains.
    manifold: Option<Arc<Manifold>>,
    /// World axis to fitted coordinate, in the same order as the blank cards.
    manifold_slots: [Option<u8>; 3],
    /// Half-extents and cell step when `Even grid` remapped coordinates.
    even_grid_bounds: Option<([f64; 3], f64)>,
    grid_order: GridOrder,
    projection_mode: String,
    controls_scale: f64,
    cohort_mean: Vec<f64>,
    axis_specs: [AxisInverseSpec; 3],
    axis_labels: [Option<String>; 3],
    axis_descriptions: [String; 3],
    axis_poles: Vec<AxisPoleSpec>,
    approximate_axes: bool,
    uses_cube_extent_hull: bool,
    items: Vec<ProjectedEmbeddingItem>,
    /// The reply to the projection, with every point instead of the first slice.
    reply: Arc<LayoutProjectResult>,
}

#[derive(Clone)]
struct ProjectedEmbeddingItem {
    item_id: u64,
    position_cube: [f32; 3],
    continuous_position_cube: [f32; 3],
    /// Vector in layout space (aligned when `balance_media` is active), used
    /// for layout inversion, kNN priors, and reprojection error.
    layout_vector: Arc<Vector>,
    /// Raw stored embedding vector, returned for `include_neighbor_embeddings`.
    raw_vector: Arc<Vector>,
}

#[derive(Clone)]
struct AxisPoleSpec {
    axis: u8,
    negative: String,
    positive: String,
    norm_divisor: f64,
}

#[derive(Clone)]
enum AxisInverseSpec {
    Pc {
        index: usize,
        vector: Vec<f64>,
        mean_dot: f64,
        factor: f64,
    },
    /// `coord = factor * (vector · v - mean_bias)`
    TextLinear {
        vector: Vec<f64>,
        mean_bias: f64,
        factor: f64,
    },
    /// `coord = gain * (sign * similarity(vector · v) - mean)`
    NativeSinglePole {
        /// Embedded on demand by the daemon when `vector` is missing.
        #[cfg(unix)]
        prompt: String,
        sign: f64,
        vector: Option<Arc<Vector>>,
        calibration: AxisCalibration,
        scale: f64,
    },
    /// `coord = gain * (similarity(vector · v) - mean)`
    SearchPlace {
        /// Embedded on demand by the daemon when `vector` is missing.
        #[cfg(unix)]
        prompt: String,
        vector: Option<Arc<Vector>>,
        calibration: AxisCalibration,
        scale: f64,
    },
    Unset,
}

/// The linear form `coord = factor * (normal · v - offset)` of an axis.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
struct LinearAxis {
    normal: Vec<f64>,
    offset: f64,
    factor: f64,
}

impl AxisInverseSpec {
    fn linear(&self) -> Option<LinearAxis> {
        let similarity_axis = |vector: &Vector, sign: f64, calibration: &AxisCalibration, scale| {
            // sign * (cos + 1) / 2 - mean = sign / 2 * (cos - (2 * sign * mean - 1))
            LinearAxis {
                normal: vector.to_f64(),
                offset: 2.0 * sign * calibration.mean - 1.0,
                factor: 0.5 * sign * calibration.gain(scale),
            }
        };
        match self {
            Self::Pc {
                vector,
                mean_dot: offset,
                factor,
                ..
            }
            | Self::TextLinear {
                vector,
                mean_bias: offset,
                factor,
            } => Some(LinearAxis {
                normal: vector.clone(),
                offset: *offset,
                factor: *factor,
            }),
            Self::NativeSinglePole {
                sign,
                vector: Some(vector),
                calibration,
                scale,
                ..
            } => Some(similarity_axis(vector, *sign, calibration, *scale)),
            Self::SearchPlace {
                vector: Some(vector),
                calibration,
                scale,
                ..
            } => Some(similarity_axis(vector, 1.0, calibration, *scale)),
            Self::NativeSinglePole { vector: None, .. }
            | Self::SearchPlace { vector: None, .. }
            | Self::Unset => None,
        }
        .filter(|axis| axis.factor.abs() > 1e-12 && dot_f64(&axis.normal, &axis.normal) > 1e-12)
    }

    fn constraint(&self, coord: f64) -> Option<(Vec<f64>, f64)> {
        self.linear()
            .map(|axis| (axis.normal, axis.offset + coord / axis.factor))
    }

    fn forward_coord(&self, unit_v: &[f64]) -> Option<f64> {
        self.linear()
            .map(|axis| axis.factor * (dot_f64(&axis.normal, unit_v) - axis.offset))
    }

    fn max_abs_coord(&self) -> Option<f64> {
        self.linear().map(|axis| {
            let norm = dot_f64(&axis.normal, &axis.normal).sqrt();
            axis.factor.abs() * (norm + axis.offset.abs())
        })
    }

    #[cfg(unix)]
    fn missing_prompt(&self) -> Option<&str> {
        match self {
            Self::NativeSinglePole {
                prompt,
                vector: None,
                ..
            }
            | Self::SearchPlace {
                prompt,
                vector: None,
                ..
            } if !prompt.is_empty() => Some(prompt.as_str()),
            _ => None,
        }
    }

    #[cfg(unix)]
    fn fill_prompt_vector(&mut self, prompt_key: &str, vec: &Arc<Vector>) {
        match self {
            Self::NativeSinglePole { prompt, vector, .. }
            | Self::SearchPlace { prompt, vector, .. }
                if vector.is_none() && prompt == prompt_key =>
            {
                *vector = Some(Arc::clone(vec));
            }
            _ => {}
        }
    }
}

impl LayoutHandler for Embeddings {
    fn project(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: LayoutProjectParams,
        _attachments: AttachmentMap,
    ) -> Result<LayoutProjectResult> {
        anyhow::ensure!(params.layout_id == "embeddings", "Unknown layout");
        let runtime = self.runtime();
        let mut result = project(&runtime, ctx, cancel, params)?;
        #[cfg(unix)]
        let absence = runtime
            .daemon
            .absence()
            .map(|absence| absence.explanation());
        #[cfg(not(unix))]
        let absence = Some(crate::enricher::UNIX_ONLY.to_owned());
        if let Some(message) = absence {
            result
                .sections
                .insert(0, crate::panel::absence_section(&message));
        }
        Ok(result)
    }

    fn unproject(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: LayoutUnprojectParams,
    ) -> Result<LayoutUnprojectResult> {
        if params.layout_id != "embeddings" {
            return Err(rpc_failure(
                RpcError::INVALID_PARAMS,
                format!("unknown embeddings layout '{}'", params.layout_id),
            ));
        }
        unproject(&self.runtime(), ctx, cancel, params)
    }
}

fn project(
    runtime: &Runtime,
    ctx: &PluginContext,
    cancel: &CancelToken,
    mut params: LayoutProjectParams,
) -> Result<LayoutProjectResult> {
    let mut session = {
        let layout = lock_cancellable(&runtime.layout, || cancel.check())?;
        if let Some(reply) = layout.continued_reply(&params) {
            return Ok(reply);
        }
        layout.session_controls(params.session)
    };
    crate::panel::suppress_legacy_controls(
        &mut params.control_values,
        params.activated.as_deref(),
        &mut session.suppressed_legacy_controls,
    );
    let request = runtime.layout_request.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(unix)]
    let deadline = Instant::now() + fitting::PROJECTION_BUDGET;
    let mut unmapped = BTreeMap::new();
    let mut groups = BTreeMap::<Space, Cohort>::new();
    let mut kinds = BTreeMap::<u64, MediaKind>::new();
    // Listed items whose embedding has yet to arrive. Items the enricher has
    // not been sent count, though some of them it will never accept: only the
    // host can say, with `enrichment_settled`.
    let mut waiting = 0;
    #[cfg(unix)]
    let mut search_paths = BTreeMap::new();
    #[cfg(unix)]
    let image_space = runtime.daemon.offer().image_space();
    #[cfg(unix)]
    let mut owned = Vec::new();
    {
        let store = runtime.store.lock().unwrap();
        for id in &params.item_ids {
            let item = store.items.get(id);
            if let Some((item, vector)) = item.and_then(|item| Some((item, item.vector.as_ref()?)))
            {
                kinds.insert(*id, item.kind);
                #[cfg(unix)]
                if image_space.as_ref() == Some(&vector.space) && !vector.is_zero() {
                    owned.push((*id, vector.clone(), item.kind));
                }
                #[cfg(unix)]
                if let Some(path) = &item.search_path {
                    search_paths.insert(*id, (path.clone(), item.request_id));
                }
                groups
                    .entry(vector.space.clone())
                    .or_default()
                    .push((*id, Arc::clone(vector)));
            } else {
                if item.is_none_or(|item| item.state == EnricherItemState::Pending) {
                    waiting += 1;
                }
                #[cfg(unix)]
                let absent = "Waiting for an embedding";
                #[cfg(not(unix))]
                let absent = crate::enricher::UNIX_ONLY;
                unmapped.insert(*id, item.map_or(absent, |item| item.reason()).to_owned());
            }
        }
    }
    #[cfg(unix)]
    owned.sort_unstable_by_key(|v| v.0);
    for group in groups.values_mut() {
        group.sort_unstable_by_key(|(id, _)| *id);
    }

    #[cfg(unix)]
    let backend = fitting::read_backend(runtime, cancel, &search_paths)?;
    #[cfg(not(unix))]
    let backend = crate::panel::Backend::default();
    let axis_apply_mode = *runtime.axis_apply_mode.lock().unwrap();
    let mut provisional = Controls::read(&params.control_values, None, &backend);
    provisional.axis_apply_mode = axis_apply_mode;
    let mix = provisional.mix.as_ref();
    let mut notes = Vec::new();
    #[cfg(unix)]
    let text_space = runtime.daemon.offer().text_space;
    #[cfg(not(unix))]
    let text_space: Option<String> = None;
    let reads_text = mix.is_none_or(|mix| {
        text_space
            .as_deref()
            .is_some_and(|space| mix.contains(space))
    });
    let search_query = if reads_text {
        provisional.query.clone()
    } else {
        String::new()
    };
    let place = provisional.search_mode == SearchMode::Place && !search_query.is_empty();
    provisional.place = place;
    let mut prompts = provisional.text_axis_prompts();
    if !reads_text {
        if !provisional.query.is_empty() || prompts.iter().any(|prompts| !prompts.is_empty()) {
            notes.push(Note {
                id: "text_note",
                label: "Text",
                value: unreadable_text(mix, text_space.as_deref()),
            });
        }
        prompts = Default::default();
    }
    let [single_poles, dual_poles] = prompts;
    let mut texts = single_poles.clone();
    texts.extend(dual_poles.iter().cloned());
    if !search_query.is_empty() {
        texts.push(search_query.clone());
    }
    let query_token = runtime
        .layout_query
        .lock()
        .unwrap()
        .begin(params.session, request, &texts);
    let checked_failure = |error: anyhow::Error| {
        cancel.check()?;
        query_token.check()?;
        Ok(text_failure(&provisional, format!("{error:#}")))
    };
    #[cfg(unix)]
    let scope = crate::client::Scope {
        cancel,
        superseded: Some(&query_token),
    };
    struct ExcludedItem {
        #[cfg(unix)]
        id: u64,
        kind: MediaKind,
        #[cfg(unix)]
        path: Option<crate::store::SearchPath>,
        vector: Arc<Vector>,
    }
    let mut exclusions: [Option<std::result::Result<Vec<ExcludedItem>, String>>; 3] =
        Default::default();
    if provisional.active_axes().iter().any(|axis| {
        matches!(
            axis,
            Axis::Text {
                negative,
                positive,
                exclude,
            } if !exclude.is_empty() && (!negative.is_empty() || !positive.is_empty())
        )
    }) {
        let store = runtime.store.lock().unwrap();
        let index = ExampleIndex::from_optional(store.items.iter().filter_map(|(id, item)| {
            item.vector.as_ref()?;
            #[cfg(unix)]
            let path = item.search_path.as_ref().map(|p| p.path.as_str());
            #[cfg(not(unix))]
            let path = None;
            Some((*id, path))
        }));
        let view: std::collections::BTreeSet<_> = params.item_ids.iter().copied().collect();
        for (axis_idx, axis) in provisional.active_axes().iter().enumerate() {
            let Axis::Text {
                negative,
                positive,
                exclude,
            } = axis
            else {
                continue;
            };
            if exclude.is_empty() || (negative.is_empty() && positive.is_empty()) {
                continue;
            }
            exclusions[axis_idx] =
                Some(index.resolve(exclude, |id| view.contains(&id)).map(|ids| {
                    ids.into_iter()
                        .filter_map(|id| {
                            let item = store.items.get(&id)?;
                            Some(ExcludedItem {
                                #[cfg(unix)]
                                id,
                                kind: item.kind,
                                #[cfg(unix)]
                                path: item.search_path.clone(),
                                vector: item.vector.clone()?,
                            })
                        })
                        .collect()
                }));
        }
    }
    #[cfg(unix)]
    let mut examples = Examples::find(runtime, provisional.active_axes(), &params.item_ids);
    #[cfg(unix)]
    if let Some(mix) = mix {
        // A fit belongs to a catalog in one space, and so does its frame.
        params.catalog_id.push('\u{1f}');
        params.catalog_id.push_str(&mix.space().id);
        let extra_exclusions: Vec<_> = exclusions
            .iter()
            .flatten()
            .flatten()
            .flat_map(|items| items.iter())
            .filter_map(|item| Some((item.id, item.path.clone()?, Arc::clone(&item.vector))))
            .collect();
        let vectors = match fitting::mix_vectors(
            runtime,
            &scope,
            mix,
            &groups,
            &search_paths,
            &examples,
            &extra_exclusions,
            deadline,
        ) {
            Ok(vectors) => vectors,
            Err(error) => {
                cancel.check()?;
                query_token.check()?;
                return Ok(failure(
                    &provisional,
                    "Embedding space",
                    format!("{error:#}"),
                ));
            }
        };
        groups.clear();
        for id in search_paths.keys() {
            match &vectors[id] {
                Ok(vector) => groups
                    .entry(mix.space().clone())
                    .or_default()
                    .push((*id, Arc::clone(vector))),
                Err(reason) => {
                    unmapped.insert(*id, reason.clone());
                }
            }
        }
        examples.replace_vectors(&vectors);
        for axis_items in exclusions.iter_mut().flatten().flatten() {
            for item in axis_items {
                if let Some(Ok(vector)) = vectors.get(&item.id) {
                    item.vector = Arc::clone(vector);
                }
            }
        }
    }
    // One wait for media-index covers every text request of the projection.
    let text_until = Instant::now() + TEXT_WAIT;
    let checked_waiting = |progress: &Progress| {
        cancel.check()?;
        query_token.check()?;
        let mut result = text_failure(&provisional, progress.to_string());
        result.retry_after_ms = Some(text_retry_ms(progress));
        Ok(result)
    };
    let mut text_error = None;
    let mut retry_after = None;
    #[cfg(unix)]
    let native_poles = if provisional.instruction.is_empty() {
        match NativePoles::load(
            runtime,
            ctx,
            &scope,
            &groups,
            mix,
            &search_paths,
            &single_poles,
            text_until,
        ) {
            Ok(Waited::Ready(scores)) => scores,
            // The files that the last scores missed take their own cosines.
            Ok(Waited::Older(scores, progress)) => {
                text_error = Some(progress.to_string());
                retry_after = Some(text_retry_ms(&progress));
                scores
            }
            Ok(Waited::Pending(progress)) => return checked_waiting(&progress),
            Err(error) => return checked_failure(error),
        }
    } else {
        // The daemon scores prompts without an instruction. With one, its
        // scores are the cosines that the axis computes by itself.
        None
    };
    #[cfg(not(unix))]
    let native_poles: Option<NativePoles> = None;
    if let Some(poles) = &native_poles {
        texts = dual_poles.clone();
        // The placed query marker reads the prompt's vector on cosine axes.
        if (place && poles.cosine) || poles.falls_back_to_cosine() {
            texts.extend(single_poles.iter().cloned());
        }
        if !search_query.is_empty() {
            texts.push(search_query.clone());
        }
    }
    let mut batches = vec![(texts, "")];
    if !provisional.instruction.is_empty() {
        // An instruction describes the axes, not the search.
        let query = batches[0]
            .0
            .split_off(single_poles.len() + dual_poles.len());
        batches[0].1 = &provisional.instruction;
        batches.push((query, ""));
    }
    let mut embeddings = BTreeMap::new();
    let mut query_embedding: Option<Arc<Vector>> = None;
    let last = batches.len() - 1;
    let needs_text = !single_poles.is_empty() || !dual_poles.is_empty() || place;
    for (index, (texts, instruction)) in batches.into_iter().enumerate() {
        if texts.is_empty() {
            continue;
        }
        let vectors = text_embeddings(
            runtime,
            ctx,
            cancel,
            &query_token,
            &texts,
            instruction,
            text_until,
        );
        match vectors {
            Ok(Waited::Ready(vectors) | Waited::Older(vectors, _)) => {
                let mut vectors: Vec<_> = texts
                    .into_iter()
                    .zip(vectors)
                    .map(|(text, vector)| {
                        let vector = match mix {
                            Some(mix) => mix.lift(&vector).map(Arc::new),
                            None => Some(vector),
                        };
                        (text, vector)
                    })
                    .collect();
                // The search comes last. It can repeat an axis prompt, whose
                // vector an instruction makes a different one.
                if index == last && !search_query.is_empty() {
                    query_embedding = vectors.pop().and_then(|(_, vector)| vector);
                }
                embeddings.extend(
                    vectors
                        .into_iter()
                        .filter_map(|(text, vector)| Some((text, vector?))),
                );
            }
            Ok(Waited::Pending(progress)) if needs_text => return checked_waiting(&progress),
            // Only a highlighting search needs the vector, so the layout can
            // come now and the search once the vector is read.
            Ok(Waited::Pending(progress)) => {
                cancel.check()?;
                query_token.check()?;
                text_error = Some(progress.to_string());
                retry_after = Some(text_retry_ms(&progress));
            }
            Err(error) if needs_text => return checked_failure(error),
            Err(error) => {
                cancel.check()?;
                query_token.check()?;
                text_error = Some(format!("{error:#}"));
            }
        }
    }
    let refit = matches!(params.activated.as_deref(), Some("refit" | "refit_pca"));
    let loaded = params.catalog_complete && (params.enrichment_settled || waiting == 0);
    let preferred_space = native_poles.as_ref().map(|poles| &poles.space).or_else(|| {
        (provisional.search_mode != SearchMode::Highlight)
            .then_some(query_embedding.as_ref())
            .flatten()
            .or_else(|| {
                single_poles
                    .iter()
                    .chain(&dual_poles)
                    .find_map(|text| embeddings.get(text))
            })
            .map(|vector| &vector.space)
            .or(mix.map(SpaceMix::space))
    });
    // A mixed projection needs a frozen basis for its linear axes.
    let wants_full_manifold = provisional.active_manifold_method().is_some()
        && provisional.active_axes().iter().all(Axis::is_blank);
    let select = |preferred_space: Option<&Space>, is_spare: bool| {
        let check = || {
            cancel.check()?;
            query_token.check()
        };
        let mut layout = lock_cancellable(&runtime.layout, check)?;
        // Refit acts on the layout that was asked for, not on a spare stand-in.
        let refit = refit && !wants_full_manifold;
        layout.select(
            &params,
            &groups,
            &kinds,
            preferred_space,
            provisional.balance_media,
            refit,
            is_spare,
            loaded,
            check,
        )
    };
    #[cfg_attr(not(unix), allow(unused_mut))]
    let (selected_space, mut fit) = select(preferred_space, wants_full_manifold)?;
    let read_controls = |fit: &Option<Arc<Fitted>>| {
        let frame = fit.as_ref().map(|fit| fit.frame.as_ref());
        let mut controls = Controls::read(&params.control_values, frame, &backend);
        controls.axis_apply_mode = axis_apply_mode;
        controls.place = place;
        controls
    };
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut controls = read_controls(&fit);
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut manifold: Option<Arc<Manifold>> = None;
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut placements: BTreeMap<u64, [f64; 3]> = BTreeMap::new();
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut exemplars: [Option<Arc<ExemplarAxis>>; 3] = Default::default();
    #[cfg(unix)]
    if let Some((space, cohort)) = selected_space
        .as_ref()
        .and_then(|space| Some((space, groups.get(space)?)))
    {
        let single;
        let mix = match mix {
            Some(mix) => mix,
            None => {
                single = SpaceMix::single(space);
                &single
            }
        };
        let fitter = Fitter {
            runtime,
            scope: &scope,
            params: &params,
            mix,
            cohort,
            kinds: &kinds,
            paths: &search_paths,
            deadline,
            loaded,
        };
        if controls.active_manifold_method().is_some() {
            let progress = fitter.manifold(&controls, refit)?;
            if progress.fit.is_none() && wants_full_manifold {
                fit = select(Some(space), false)?.1;
                controls = read_controls(&fit);
            }
            notes.extend(fitter.manifold_note(&controls, &progress));
            controls.fitting = progress.fitting;
            manifold = progress.fit;
        }
        if let Some(manifold) = &manifold {
            placements = fitter.place(manifold)?;
            controls.shows_manifold = true;
        }
        for (axis, example) in examples.0.iter().enumerate() {
            let Some(example) = example else { continue };
            let (solved, note) = match example {
                Ok(example) => {
                    fitter.exemplar_axis(example, fit.as_deref(), controls.balance_media)?
                }
                Err(error) => (None, Some(error.clone())),
            };
            exemplars[axis] = solved;
            controls.axis_notes[axis] = note;
        }
    }
    let frame = fit.as_ref().map(|fit| fit.frame.as_ref());
    let manifold_only = manifold.is_some() && wants_full_manifold;
    let basis = fit.as_deref().filter(|_| !manifold_only);
    let mut result = LayoutProjectResult {
        projection_seq: params.projection_seq,
        score_axis: ScoreAxisPolicy::ZOverride,
        layout_hint: PanelLayoutHint::Wide,
        error: controls.error.clone(),
        retry_after_ms: retry_after,
        ..LayoutProjectResult::default()
    };
    if let Some(manifold) = &manifold {
        result
            .frame_id
            .push_str(&format!("-fitted-{}", manifold.id));
    }
    controls.notes = notes;
    if let Some(error) = text_error {
        result.stats.push(StatLine {
            label: "Text embeddings".into(),
            value: error,
        });
    }
    let lookup = |text: &str| {
        embeddings
            .get(text)
            .map(Arc::as_ref)
            .filter(|vector| Some(&vector.space) == selected_space.as_ref())
    };
    if !groups.is_empty()
        && single_poles
            .iter()
            .filter(|_| {
                native_poles
                    .as_ref()
                    .is_none_or(NativePoles::falls_back_to_cosine)
            })
            .chain(&dual_poles)
            .any(|text| lookup(text).is_none())
    {
        return checked_failure(anyhow::anyhow!(
            "Text embeddings disagree with the selected embedding space"
        ));
    }
    let query_embedding =
        query_embedding.filter(|vector| Some(&vector.space) == selected_space.as_ref());
    let query = query_embedding.as_deref();
    // Placement reads a score as a visual distance, so a filename match must
    // not outrank a closer image. Highlight and Filter want those matches.
    #[cfg(unix)]
    let native_mode = if place {
        crate::client::NativeMode::Semantic
    } else {
        crate::client::NativeMode::Hybrid
    };
    #[cfg(unix)]
    let native = if !search_query.is_empty() && !search_paths.is_empty() {
        let paths: Vec<_> = search_paths
            .values()
            .map(|(path, _)| path.clone())
            .collect();
        let revision = search_paths
            .values()
            .map(|(_, rev)| *rev)
            .max()
            .unwrap_or_default();
        match runtime.daemon.search(
            ctx,
            &scope,
            &search_query,
            paths,
            revision,
            native_mode,
            text_until,
        ) {
            // Placement is all about the scores, so the scene holds still
            // until they come.
            Ok(Waited::Pending(progress)) if place => return checked_waiting(&progress),
            // The other modes rank by the cosine scores meanwhile.
            Ok(Waited::Pending(progress)) => {
                scope.check()?;
                result.retry_after_ms = Some(text_retry_ms(&progress));
                result.stats.push(StatLine {
                    label: "Native search".into(),
                    value: progress.to_string(),
                });
                None
            }
            Ok(Waited::Ready(native) | Waited::Older(native, _)) => {
                if let Some(warning) = &native.warning {
                    result.stats.push(StatLine {
                        label: "Native search".into(),
                        value: warning.clone(),
                    });
                }
                native.is_available().then_some(native)
            }
            Err(error) => {
                scope.check()?;
                result.stats.push(StatLine {
                    label: "Native search".into(),
                    value: error.to_string(),
                });
                None
            }
        }
    } else {
        None
    };
    let search_available = query.is_some();
    #[cfg(unix)]
    let search_available = search_available || native.is_some();
    let matches = rank_matches(
        groups.values().flatten(),
        controls.threshold,
        controls.top_k,
        |id, vector| {
            let cosine = || {
                query.and_then(|query| {
                    vector.cosine(query).map(|cosine| LayoutScore {
                        score: similarity(cosine),
                        detail: None,
                    })
                })
            };
            #[cfg(unix)]
            if let Some(native) = &native {
                if let Some((path, _)) = search_paths.get(&id) {
                    if let Some(hit) = native.hits.get(&path.path).filter(|hit| {
                        hit.space_id.as_ref().is_none_or(|space| match mix {
                            Some(mix) => mix.contains(space),
                            None => space == &vector.space.id,
                        }) && hit.sha256.as_ref().is_none_or(|sha| {
                            vector.sha256.as_ref().is_none_or(|digest| digest == sha)
                        })
                    }) {
                        return Some(LayoutScore {
                            score: hit.score,
                            detail: Some(hit.detail()),
                        });
                    }
                    // Root hits are unit-ranked and capped. Omitted root paths
                    // are non-matches, even when the reply fills its hit limit.
                    if native.covers(path) {
                        return None;
                    }
                }
                // Use the daemon's semantic weight for standalone cosine scores
                // whenever its hits participate in the same ranking.
                return cosine().map(|mut score| {
                    score.score *= native_mode.semantic_weight();
                    score
                });
            }
            #[cfg(not(unix))]
            let _ = id;
            cosine()
        },
        || {
            cancel.check()?;
            query_token.check()
        },
    )?;
    let placed_search = place && search_available;
    let filter = controls.search_mode == SearchMode::Filter && search_available;
    let scores: BTreeMap<_, _> = matches.iter().cloned().collect();
    if filter {
        result.excluded_ids.extend(
            params
                .item_ids
                .iter()
                .copied()
                .filter(|id| !scores.contains_key(id)),
        );
        unmapped.retain(|id, _| scores.contains_key(id));
    }

    let raw_cohort = selected_space
        .as_ref()
        .and_then(|space| groups.remove(space))
        .unwrap_or_default();
    controls.has_mixed_media = modality::has_mixed_modalities(&raw_cohort, &kinds);
    let active_aligner = if manifold_only {
        manifold.as_ref().and_then(|manifold| manifold.aligner())
    } else {
        fit.as_ref().and_then(|fit| fit.aligner.as_ref())
    };
    let fallback_aligner =
        (controls.balance_media && active_aligner.is_none() && !manifold_only && fit.is_none())
            .then(|| ModalityAligner::fit(&raw_cohort, &kinds))
            .flatten()
            .map(Arc::new);
    let active_aligner = active_aligner
        .or(fallback_aligner.as_ref())
        .filter(|_| controls.balance_media);
    let effective_aligner = active_aligner.map(Arc::as_ref);
    let cohort: Cohort = match effective_aligner {
        Some(aligner) => aligner.apply_cohort(&raw_cohort, &kinds),
        None => raw_cohort.clone(),
    };
    let mut orthogonal_axes: [Option<OrthogonalAxis>; 3] = Default::default();
    if let Some(space) = selected_space.as_ref() {
        for (axis_idx, exclusion) in exclusions.iter().enumerate() {
            if axis_idx >= controls.active_axes().len() {
                continue;
            }
            let Some(exclusion) = exclusion else {
                continue;
            };
            let Axis::Text {
                negative, positive, ..
            } = &controls.axes[axis_idx]
            else {
                continue;
            };
            match exclusion {
                Ok(items) => {
                    let mut raw = vec![0.0_f64; space.dim];
                    let mut has_pole = false;
                    let mut space_mismatch = false;
                    if let Some(pos_vec) = lookup(positive) {
                        if pos_vec.space == *space {
                            for (dst, &v) in raw.iter_mut().zip(&pos_vec.values) {
                                *dst += f64::from(v);
                            }
                            has_pole = true;
                        } else {
                            space_mismatch = true;
                        }
                    }
                    if let Some(neg_vec) = lookup(negative) {
                        if neg_vec.space == *space {
                            for (dst, &v) in raw.iter_mut().zip(&neg_vec.values) {
                                *dst -= f64::from(v);
                            }
                            has_pole = true;
                        } else {
                            space_mismatch = true;
                        }
                    }
                    if space_mismatch {
                        controls.axis_notes[axis_idx] = Some(
                            "Text axis uses another embedding space than the current layout."
                                .into(),
                        );
                    }
                    if !has_pole {
                        continue;
                    }
                    let aligned_vecs: Vec<Arc<Vector>> = items
                        .iter()
                        .filter(|item| item.vector.space == *space)
                        .map(|item| match effective_aligner {
                            Some(aligner) => aligner.apply_vector(&item.vector, item.kind),
                            None => Arc::clone(&item.vector),
                        })
                        .collect();
                    if aligned_vecs.is_empty() {
                        if !items.is_empty() {
                            controls.axis_notes[axis_idx] =
                                Some("Excluded items belong to another embedding space.".into());
                        }
                        continue;
                    }
                    let slices: Vec<&[f32]> =
                        aligned_vecs.iter().map(|v| v.values.as_slice()).collect();
                    match orthogonalize_direction(&raw, &slices) {
                        Some(direction) => {
                            orthogonal_axes[axis_idx] = Some(OrthogonalAxis {
                                space: space.clone(),
                                direction,
                            });
                        }
                        None => {
                            controls.axis_notes[axis_idx] =
                                Some("Excluded items cancel out this axis.".into());
                        }
                    }
                }
                Err(error) => {
                    controls.axis_notes[axis_idx] = Some(error.clone());
                }
            }
        }
    }
    for (space, items) in groups {
        unmapped.extend(
            items
                .into_iter()
                .filter(|(id, _)| !filter || scores.contains_key(id))
                .map(|(id, _)| (id, distinct_space(&space))),
        );
    }
    let axes = ProjectionAxes::new(
        &controls,
        frame,
        &lookup,
        placed_search,
        native_poles.as_ref().map(|poles| ScoredPoles {
            prompts: &single_poles,
            cosine: poles.cosine,
        }),
        &exemplars,
        &orthogonal_axes,
    );
    if let Some(poles) = &native_poles {
        result.frame_id.push_str("-native");
        if poles.missing_rows > 0 {
            result.stats.push(StatLine {
                label: if poles.cosine {
                    "Cosine fallback"
                } else {
                    "No axis score"
                }
                .into(),
                value: format!("{} / {} items", poles.missing_rows, cohort.len()),
            });
        }
    }
    if let Some(frame) = frame.filter(|_| controls.uses_pca()) {
        if let Some(stat) = pca_diagnostic(frame, &cohort)? {
            result.stats.push(stat);
        }
    }
    let is_fitted = frame.is_some() || manifold.is_some();
    let can_project = is_fitted || controls.has_custom_poles() || placed_search;
    let selected = if !can_project {
        let reason = if params.catalog_complete && cohort.len() == 1 {
            "PCA requires at least 2 vectors in the same embedding space"
        } else {
            "Waiting for the PCA basis"
        };
        unmapped.extend(
            cohort
                .iter()
                .filter(|(id, _)| !filter || scores.contains_key(id))
                .map(|(id, _)| (*id, reason.to_owned())),
        );
        Vec::new()
    } else if filter || placed_search {
        if placed_search {
            unmapped.extend(
                cohort
                    .iter()
                    .filter(|(id, _)| !scores.contains_key(id))
                    .map(|(id, _)| (*id, "Outside search matches".to_owned())),
            );
        }
        matches
            .iter()
            .filter_map(|(id, _)| cohort.binary_search_by_key(id, |(id, _)| *id).ok())
            .collect()
    } else {
        (0..cohort.len()).collect::<Vec<_>>()
    };

    let displayed_query = query.filter(|_| placed_search);
    let mut labels = axes.labels.clone();
    let mut poles = axes.poles.clone();
    if placed_search {
        labels[2] = Some(format!("Similarity to «{}»", controls.query));
        poles[2] = None;
    }

    let limit = params.limit;
    let total = selected.len() + usize::from(displayed_query.is_some());
    let skip_items = params
        .offset
        .saturating_sub(usize::from(displayed_query.is_some()));

    #[cfg(unix)]
    let native_search_active = native.is_some();
    #[cfg(not(unix))]
    let native_search_active = false;

    let native_rows = native_poles.as_ref().map(|poles| &poles.rows);
    let mut calibration =
        if !controls.has_custom_poles() && (!controls.shows_manifold || !controls.uses_pca()) {
            [const {
                ModalityCalibration {
                    global: AxisCalibration {
                        mean: 0.0,
                        extent: 0.0,
                    },
                    per_kind: BTreeMap::new(),
                }
            }; 3]
        } else {
            // Points keep their place within a frame, so a fitted frame calibrates
            // on its own cohort (with its frozen media kinds) and only moves them
            // when it is refitted.
            let fitted = fit.as_ref().map_or(&cohort, |fit| &fit.cohort);
            let fitted_kinds = fit.as_ref().map_or(&kinds, |fit| &fit.kinds);
            axes.calibrate(
                fitted,
                &cohort,
                native_rows,
                fitted_kinds,
                &kinds,
                controls.balance_media,
                || {
                    cancel.check()?;
                    query_token.check()
                },
            )?
        };
    if fit.is_some() && axes.has_poles() {
        // Daemon scores and solutions can change under an unchanged basis.
        let mut hash = DefaultHasher::new();
        for axis in exemplars.iter().flatten() {
            for value in &axis.direction {
                value.to_bits().hash(&mut hash);
            }
        }
        for orth in orthogonal_axes.iter().flatten() {
            orth.space.id.hash(&mut hash);
            for value in &orth.direction {
                value.to_bits().hash(&mut hash);
            }
        }
        for axis in &calibration {
            axis.global.mean.to_bits().hash(&mut hash);
            axis.global.extent.to_bits().hash(&mut hash);
            for (kind, cal) in &axis.per_kind {
                kind.hash(&mut hash);
                cal.mean.to_bits().hash(&mut hash);
                cal.extent.to_bits().hash(&mut hash);
            }
        }
        result
            .frame_id
            .push_str(&format!("-{:016x}", hash.finish()));
    }
    let placed_scores: Vec<_> = selected
        .iter()
        .filter(|_| placed_search)
        .map(|&index| f64::from(scores[&cohort[index].0].score))
        .collect();
    if placed_search {
        // The placed matches share the axis, so they set its range. A short
        // list drawn from a large catalog would all sit past its tail.
        calibration[2] =
            ModalityCalibration::from_global(AxisCalibration::centered(&placed_scores));
    }
    let slots = controls.manifold_slots();
    let mut unit_positions = Vec::with_capacity(selected.len());
    for &index in &selected {
        cancel.check()?;
        query_token.check()?;
        let (id, vector) = &cohort[index];
        let row = native_rows.and_then(|rows| rows.get(id)).map(Vec::as_slice);
        let kind = kinds.get(id).copied().unwrap_or(MediaKind::Image);
        let mut position = axes.unit_position(vector, kind, &calibration, row)?;
        if let Some(mp) = placements.get(id) {
            apply_manifold(&mut position, *mp, slots);
        }
        if placed_search {
            position[2] = calibration[2]
                .global
                .apply(f64::from(scores[id].score), 1.0);
        }
        unit_positions.push(position);
    }
    session.apply_scale(&params, &mut controls, &unit_positions);
    result
        .frame_id
        .insert_str(0, &frame_id(&params, basis, &controls));

    let even_grid_result = if controls.even_grid {
        let raw_positions: Vec<_> = selected
            .iter()
            .zip(&unit_positions)
            .map(|(&index, &position)| (cohort[index].0, position))
            .collect();
        let mut grid = grid::project_even_grid(&raw_positions, controls.scale, controls.dimensions);
        if controls.grid_order == GridOrder::TightNeighbors && controls.dimensions > 1 {
            let constrained = std::array::from_fn(|i| {
                (placed_search && i == 2)
                    || controls
                        .active_axes()
                        .get(i)
                        .is_some_and(|axis| !axis.is_blank() && !matches!(axis, Axis::Pc(_)))
            });
            let vectors: Vec<_> = selected.iter().map(|&i| cohort[i].1.as_ref()).collect();
            if let Some(stats) = grid::refine::refine(&mut grid, &vectors, constrained, || {
                cancel.check()?;
                query_token.check()
            })? {
                let label = "Order optimizes embedding similarity";
                let value = format!(
                    "mean cosine distance {:.4} → {:.4}{}",
                    stats.before,
                    stats.after,
                    if stats.capped { " (budget cap)" } else { "" }
                );
                // The compact stat strip truncates long values. Keep the complete
                // numbers next to the projection controls as well.
                controls.notes.push(Note {
                    id: "grid_order_stats",
                    label,
                    value: value.clone(),
                });
                result.stats.push(StatLine {
                    label: label.into(),
                    value,
                });
            }
        }
        Some(grid)
    } else {
        None
    };
    let scaled = |position: [f64; 3]| position.map(|v| v * controls.scale);

    if let Some(query) = displayed_query.filter(|_| params.offset == 0 && limit > 0) {
        let position = if let Some(grid_res) = &even_grid_result {
            let top = grid_res.cells.len().min(MARKER_MATCHES);
            let mean = |axis: usize| {
                (0..top).map(|i| grid_res.position(i)[axis]).sum::<f64>() / top.max(1) as f64
            };
            [mean(0), mean(1), grid_res.half_extents[2] + grid_res.step]
        } else {
            let placed = mix.and_then(|mix| mix.place_lifted(query));
            let mut position = axes.unit_position(
                placed.as_ref().unwrap_or(query),
                MediaKind::Image,
                &calibration,
                None,
            )?;
            if let Some(manifold) = &manifold {
                apply_manifold(&mut position, manifold.project(&query.values), slots);
            }
            let mut position = scaled(position);
            // Prompts sit much closer to each other than to media, which would put
            // the marker far outside an axis calibrated on media.
            let edge = CUBE_EXTENT * controls.scale;
            let best = &unit_positions[..unit_positions.len().min(MARKER_MATCHES)];
            for (axis, (coordinate, source)) in position.iter_mut().zip(axes.source).enumerate() {
                match source {
                    // The query has no score of that kind against an axis prompt,
                    // so it stands over its best matches.
                    ProjectionAxis::Text {
                        native: Some(NativePole { cosine: false, .. }),
                        ..
                    } => {
                        let sum: f64 = best.iter().map(|position| position[axis]).sum();
                        *coordinate = sum / best.len().max(1) as f64 * controls.scale;
                    }
                    ProjectionAxis::Text { .. } | ProjectionAxis::Exemplar(_) => {
                        *coordinate = coordinate.clamp(-edge, edge);
                    }
                    ProjectionAxis::Pc(_) | ProjectionAxis::Unset => {}
                }
            }
            // The query matches itself best, so no match may stand above it.
            position[2] = placed_scores
                .iter()
                .map(|&score| calibration[2].global.apply(score, controls.scale))
                .fold(edge, f64::max);
            position
        };
        result.synthetic_points.push(marker(position, &labels));
    }
    let take_items = limit.saturating_sub(result.synthetic_points.len());
    let mutable_position = placed_search || !is_fitted || controls.even_grid;

    let cache = params.offset == 0 && can_project && selected_space.is_some();
    let mut points = Vec::with_capacity(if cache {
        selected.len()
    } else {
        take_items.min(selected.len())
    });
    let mut projected_items = Vec::with_capacity(if cache { selected.len() } else { 0 });
    let range = if cache {
        0..selected.len()
    } else {
        skip_items..skip_items.saturating_add(take_items).min(selected.len())
    };
    for i in range {
        let index = selected[i];
        let (id, layout_vector) = &cohort[index];
        let unit = unit_positions[i];
        let continuous = scaled(unit);
        let display = even_grid_result
            .as_ref()
            .map_or(continuous, |grid| grid.position(i));
        let position = display.map(|coord| coord as f32);
        if cache {
            projected_items.push(ProjectedEmbeddingItem {
                item_id: *id,
                position_cube: position,
                continuous_position_cube: continuous.map(|coord| coord as f32),
                layout_vector: Arc::clone(layout_vector),
                raw_vector: Arc::clone(&raw_cohort[index].1),
            });
        }
        points.push(LayoutPointOutput {
            item_id: *id,
            position,
            metric_position: controls.even_grid.then(|| unit.map(|coord| coord as f32)),
            group: None,
            coordinate_labels: coordinate_labels(continuous, &labels),
            mutable_position,
            #[cfg(unix)]
            semantic_target_eligible: can_project && target::eligible(&owned, *id),
            #[cfg(not(unix))]
            semantic_target_eligible: false,
        });
    }
    let cached_frame = if cache {
        let space = selected_space.clone().expect("checked selected_space");
        // No axis looks an instructed prompt up by its text again.
        let mut embeddings = embeddings.clone();
        embeddings.extend(
            query_embedding
                .clone()
                .map(|vector| (search_query.clone(), vector)),
        );
        let global_cal = [
            calibration[0].global,
            calibration[1].global,
            calibration[2].global,
        ];
        let any_split_cal = calibration.iter().any(ModalityCalibration::is_split);
        let mut frame = build_cached_embedding_frame(
            params.session,
            result.frame_id.clone(),
            params.projection_seq,
            space,
            &controls,
            fit.as_ref().map(|fit| Arc::clone(&fit.frame)),
            &axes,
            global_cal,
            &embeddings,
            placed_search,
            native_search_active,
            &labels,
            &poles,
            projected_items,
        );
        #[cfg(unix)]
        {
            frame.pca_digest = fit.as_ref().and_then(|fit| fit.pca_digest);
            frame.aligner = active_aligner.cloned();
            frame.owned = Arc::new(owned);
            frame.target_catalog = Arc::new(target::PinnedCatalog {
                manifold_project: backend.fits_manifolds,
                manifold_2d: backend.fits_manifolds_2d,
                catalog: params.catalog_id.clone(),
                paths: search_paths
                    .into_iter()
                    .map(|(id, (path, _))| (id, path.path))
                    .collect(),
                align_modalities: controls.balance_media
                    && runtime
                        .daemon
                        .offer()
                        .capabilities
                        .is_some_and(|c| c.modality_alignment),
            });
            frame.cache_native_geometry(&calibration, native_poles.as_ref());
        }
        frame.manifold = manifold.clone();
        if let Some(grid_res) = &even_grid_result {
            frame.even_grid_bounds = Some((grid_res.half_extents, grid_res.step));
            frame.approximate_axes = true;
        }
        if any_split_cal {
            frame.approximate_axes = true;
        }
        Some(frame)
    } else {
        None
    };

    let shown = (points.len() + result.synthetic_points.len()).min(limit);
    result.summary = format!("{}  {shown} pts", controls.label());
    result.stats.push(StatLine {
        label: "shown".into(),
        value: format!("{shown} / {total}"),
    });
    let best_hit = matches
        .iter()
        .find_map(|(_, score)| score.detail.as_deref());
    result.sections = controls.sections(frame, matches.len(), best_hit);
    if !search_query.is_empty() {
        result.scores = Some(LayoutScores {
            label: format!("Similarity to «{}»", controls.query),
            values: scores,
            places: placed_search,
            filters: filter,
        });
    }
    result.axis_labels = labels;
    result.axis_pole_labels = poles.iter().any(Option::is_some).then_some(poles);
    result.unmapped_reasons = unmapped;
    let mut layout = lock_cancellable(&runtime.layout, || {
        cancel.check()?;
        query_token.check()
    })?;
    if params.offset == 0 {
        session.last_axes = Some(SessionAxisSnapshot {
            dimensions: controls.dimensions,
            place: controls.place,
            axes: controls.axes.clone(),
            view_item_ids: params.item_ids.clone(),
        });
        layout.remember_controls(params.session, session);
    }
    let Some(mut cached_frame) = cached_frame else {
        result.points = points;
        return Ok(result);
    };
    let first_slice = points[..points.len().min(take_items)].to_vec();
    cached_frame.reply = Arc::new(LayoutProjectResult {
        points,
        ..result.clone()
    });
    layout.insert_frame(cached_frame);
    result.points = first_slice;
    Ok(result)
}

#[cfg(unix)]
impl CachedEmbeddingFrame {
    fn cache_native_geometry(
        &mut self,
        calibration: &[ModalityCalibration; 3],
        native: Option<&NativePoles>,
    ) {
        // Only images can be seeds. Keep global calibration for generic
        // unprojection, and the displayed image gain for a pinned target.
        self.image_calibration = calibration.each_ref().map(|c| c.for_kind(MediaKind::Image));
        self.nonlinear_native = native.is_some_and(|native| !native.cosine);
    }
}

struct NativePoles {
    space: Space,
    rows: BTreeMap<u64, Vec<f32>>,
    missing_rows: usize,
    /// Whether the rows are cosines, on the scale of a vector's own cosine
    /// with the prompt. MaxSim rows are not.
    cosine: bool,
}

impl NativePoles {
    /// A file without a cosine row takes its own cosine with the prompt.
    fn falls_back_to_cosine(&self) -> bool {
        self.cosine && self.missing_rows > 0
    }
}

#[cfg(unix)]
impl NativePoles {
    #[allow(clippy::too_many_arguments)]
    fn load(
        runtime: &Runtime,
        ctx: &PluginContext,
        scope: &crate::client::Scope<'_>,
        groups: &BTreeMap<Space, Cohort>,
        mix: Option<&SpaceMix>,
        paths: &fitting::SearchPaths,
        prompts: &[String],
        until: Instant,
    ) -> Result<Waited<Option<Self>>> {
        use anyhow::{bail, ensure};

        if prompts.is_empty() || groups.is_empty() {
            return Ok(Waited::Ready(None));
        }
        let inputs: Vec<_> = paths.values().map(|(path, _)| path).collect();
        let revision = paths
            .values()
            .map(|(_, request)| *request)
            .max()
            .unwrap_or(0);
        let (response, pending) = match runtime
            .daemon
            .score_texts(ctx, scope, prompts, &inputs, revision, until)?
        {
            Waited::Ready(Some(response)) => (response, None),
            Waited::Older(Some(response), progress) => (response, Some(progress)),
            Waited::Ready(None) | Waited::Older(None, _) => return Ok(Waited::Ready(None)),
            Waited::Pending(progress) => return Ok(Waited::Pending(progress)),
        };
        let space = match mix {
            Some(mix) if mix.contains(&response.layout_space_id) => mix.space().clone(),
            _ => Space {
                id: response.layout_space_id.clone(),
                dim: response.dim,
            },
        };
        let cohort = match (groups.get(&space), &pending) {
            (Some(cohort), _) => cohort,
            // Older scores may be from before the catalog changed its space.
            (None, Some(progress)) => return Ok(Waited::Pending(progress.clone())),
            (None, None) => {
                bail!("media-index text scores disagree with the catalog embedding space")
            }
        };
        let mut rows = BTreeMap::new();
        for (id, _) in cohort {
            scope.check()?;
            let Some((path, _)) = paths.get(id) else {
                continue;
            };
            if response.errors.contains_key(&path.path) {
                continue;
            }
            let Some(row) = response.scores.get(&path.path) else {
                continue;
            };
            ensure!(
                row.len() == prompts.len() && row.iter().all(|score| (0.0..=1.0).contains(score)),
                "Invalid media-index text scores for {}",
                path.path
            );
            rows.insert(*id, row.clone());
        }
        let poles = Some(Self {
            space,
            missing_rows: cohort.len() - rows.len(),
            cosine: response.scoring_mode == "cosine",
            rows,
        });
        Ok(match pending {
            Some(progress) => Waited::Older(poles, progress),
            None => Waited::Ready(poles),
        })
    }
}

fn unreadable_text(mix: Option<&SpaceMix>, text_space: Option<&str>) -> String {
    let selected = mix.map_or_else(String::new, |mix| {
        mix.part_ids().collect::<Vec<_>>().join(" and ")
    });
    match text_space {
        Some(space) => {
            format!("No text encoder for {selected}. Add {space} to the mix to use text.")
        }
        None => format!("No text encoder for {selected}."),
    }
}

fn text_failure(controls: &Controls, error: String) -> LayoutProjectResult {
    failure(controls, "Text embeddings", error)
}

/// When the host asks again for a layout that waits for media-index. It asks
/// at most 240 times, which must outlast the text jobs: only then does the
/// layout end with the error that says what to do.
fn text_retry_ms(progress: &Progress) -> u64 {
    if progress.is_absent {
        TEXT_START_RETRY_MS
    } else {
        TEXT_RETRY_MS
    }
}

fn failure(controls: &Controls, label: &str, error: String) -> LayoutProjectResult {
    LayoutProjectResult {
        error: Some(error.clone()),
        stats: vec![StatLine {
            label: label.into(),
            value: error,
        }],
        sections: controls.sections(None, 0, None),
        layout_hint: PanelLayoutHint::Wide,
        score_axis: ScoreAxisPolicy::ZOverride,
        ..Default::default()
    }
}

fn pca_diagnostic(frame: &PcaFrame, cohort: &Cohort) -> Result<Option<StatLine>> {
    if cohort.is_empty() {
        return Ok(None);
    }
    let vectors: Vec<_> = cohort
        .iter()
        .map(|(_, vector)| vector.values.as_slice())
        .collect();
    let residual = frame.residual_energy_f32(&vectors)?;
    Ok(frame.refit_recommended(residual).then(|| StatLine {
        label: "PCA".into(),
        value: "refit recommended".into(),
    }))
}

fn text_embeddings(
    runtime: &Runtime,
    ctx: &PluginContext,
    cancel: &CancelToken,
    query: &CancelToken,
    texts: &[String],
    instruction: &str,
    until: Instant,
) -> Result<Waited<Vec<Arc<Vector>>>> {
    #[cfg(unix)]
    {
        runtime.daemon.layout_text(
            ctx,
            &crate::client::Scope {
                cancel,
                superseded: Some(query),
            },
            texts,
            instruction,
            until,
        )
    }
    #[cfg(not(unix))]
    {
        let _ = (runtime, ctx, cancel, query, texts, instruction, until);
        anyhow::bail!(crate::enricher::UNIX_ONLY);
    }
}

type SelectedFrame = (Option<Space>, Option<Arc<Fitted>>);

impl LayoutState {
    /// Picks the space to show and its basis, fitting one when it is due. A
    /// basis that `is_spare` is only fitted to settle the space of a catalog.
    /// The catalog is `loaded` once every listed item has its embedding.
    #[allow(clippy::too_many_arguments)]
    fn select(
        &mut self,
        params: &LayoutProjectParams,
        groups: &BTreeMap<Space, Cohort>,
        kinds: &BTreeMap<u64, MediaKind>,
        preferred_space: Option<&Space>,
        balance_media: bool,
        refit: bool,
        is_spare: bool,
        loaded: bool,
        check: impl Fn() -> Result<()>,
    ) -> Result<SelectedFrame> {
        let catalog = &params.catalog_id;
        let preferred_space = preferred_space
            .filter(|space| groups.get(space).is_some_and(|items| !items.is_empty()));
        let largest = groups
            .iter()
            .max_by(|(space, cohort), (other, other_cohort)| {
                cohort
                    .len()
                    .cmp(&other_cohort.len())
                    .then_with(|| other.cmp(space))
            })
            .map(|(space, _)| space);
        let cached_primary = self.fits.iter().find(|basis| {
            basis.catalog == *catalog
                && basis.balance_media == balance_media
                && basis.primary
                && (!params.catalog_complete
                    || groups.is_empty()
                    || groups.contains_key(&basis.space))
        });
        let primary = if refit && preferred_space.is_none() {
            largest.or_else(|| cached_primary.map(|basis| &basis.space))
        } else {
            cached_primary.map(|basis| &basis.space).or(largest)
        };
        let Some(space) = preferred_space.or(primary).cloned() else {
            return Ok((None, None));
        };
        let is_primary = Some(&space) == primary;
        let index = self.fits.iter().position(|basis| {
            basis.catalog == *catalog
                && basis.space == space
                && basis.balance_media == balance_media
        });
        let cohort = groups.get(&space);
        let is_settled = preferred_space.is_some() || cached_primary.is_some();
        let can_fit = cohort.is_some_and(|items| {
            !(is_spare && is_settled)
                && items.len() >= 2
                && (params.catalog_complete
                    || items.len() >= PCA_BOOTSTRAP
                    || (refit && index.is_some()))
        });
        let outgrown = match (index, cohort) {
            (Some(index), Some(cohort)) => {
                let current_counts = if balance_media {
                    modality::kind_counts(cohort, kinds)
                } else {
                    KindCounts::new()
                };
                self.fits[index].is_outgrown(
                    cohort.len(),
                    &current_counts,
                    params.catalog_complete,
                    loaded,
                )
            }
            _ => false,
        };
        if can_fit && (index.is_none() || refit || outgrown) {
            check()?;
            self.next_basis += 1;
            let fit = Arc::new(Fitted::fit(
                self.next_basis,
                &space,
                cohort.unwrap(),
                kinds,
                balance_media,
            )?);
            check()?;
            if let Some(index) = index {
                self.fits.remove(index);
            } else if self.fits.len() == CACHED_BASES {
                self.fits.pop_front();
            }
            if is_primary {
                for basis in self.fits.iter_mut().filter(|basis| {
                    basis.catalog == *catalog && basis.balance_media == balance_media
                }) {
                    basis.primary = false;
                }
            }
            self.fits.push_back(Baseline {
                catalog: catalog.clone(),
                space: space.clone(),
                balance_media,
                primary: is_primary,
                fitted_complete: params.catalog_complete,
                fitted_loaded: loaded,
                fit: Arc::clone(&fit),
            });
            retain_recent_mixes(&mut self.fits, |basis| {
                (basis.catalog.as_str(), basis.space.id.as_str())
            });
            return Ok((Some(space), Some(fit)));
        }

        let fit = index.map(|index| {
            let mut basis = self.fits.remove(index).expect("cached PCA basis");
            if is_primary {
                for other in self.fits.iter_mut().filter(|other| {
                    other.catalog == *catalog && other.balance_media == balance_media
                }) {
                    other.primary = false;
                }
                basis.primary = true;
            }
            let fit = Arc::clone(&basis.fit);
            self.fits.push_back(basis);
            fit
        });
        Ok((Some(space), fit))
    }
}

impl Fitted {
    fn fit(
        id: u64,
        space: &Space,
        raw_items: &Cohort,
        kinds: &BTreeMap<u64, MediaKind>,
        balance_media: bool,
    ) -> Result<Self> {
        let fitted_kinds: BTreeMap<u64, MediaKind> = raw_items
            .iter()
            .map(|(item_id, _)| {
                (
                    *item_id,
                    kinds.get(item_id).copied().unwrap_or(MediaKind::Image),
                )
            })
            .collect();
        let kind_counts = modality::kind_counts(raw_items, &fitted_kinds);
        let aligner = balance_media
            .then(|| ModalityAligner::fit(raw_items, &fitted_kinds))
            .flatten()
            .map(Arc::new);
        let cohort = aligner.as_ref().map_or_else(
            || raw_items.clone(),
            |aligner| aligner.apply_cohort(raw_items, &fitted_kinds),
        );
        let vectors: Vec<_> = cohort
            .iter()
            .map(|(_, vector)| vector.values.as_slice())
            .collect();
        let frame = PcaFrame::fit_f32(
            LayoutSpaceId {
                model_id: space.id.clone(),
                dim: space.dim,
            },
            &vectors,
        )?;
        Ok(Self {
            id,
            // PCA uses the vectors directly and never looks items up by path.
            #[cfg(unix)]
            pca_digest: (raw_items.len() <= crate::manifold::TARGET_COHORT_LIMIT).then(|| {
                crate::manifold::cohort_digest(
                    raw_items
                        .iter()
                        .map(|(id, v)| (*id, None, v.as_ref(), fitted_kinds[id])),
                )
            }),
            frame: Arc::new(frame),
            cohort,
            kinds: fitted_kinds,
            kind_counts,
            aligner,
        })
    }
}

impl LayoutState {
    #[cfg(test)]
    pub(crate) fn set_session_axes_for_test(
        &mut self,
        session: u64,
        snapshot: SessionAxisSnapshot,
    ) {
        let mut controls = self.session_controls(session);
        controls.last_axes = Some(snapshot);
        self.remember_controls(session, controls);
    }

    pub(crate) fn resolve_session_axes(
        &self,
        session: Option<u64>,
        control_values: &ControlValues,
    ) -> Option<SessionAxisSnapshot> {
        let session_controls = match session {
            Some(session) => self
                .sessions
                .iter()
                .find(|(id, _)| *id == session)
                .map(|(_, controls)| controls),
            None => self.sessions.front().map(|(_, controls)| controls),
        };
        if !control_values.is_empty() {
            let mut values = control_values.clone();
            let mut suppressed = session_controls
                .map(|controls| controls.suppressed_legacy_controls.clone())
                .unwrap_or_default();
            suppress_legacy_controls(&mut values, None, &mut suppressed);
            let controls = Controls::read(&values, None, &Backend::default());
            return Some(SessionAxisSnapshot {
                dimensions: controls.dimensions,
                place: controls.place,
                axes: controls.axes,
                view_item_ids: session_controls
                    .and_then(|controls| controls.last_axes.as_ref())
                    .map(|axes| axes.view_item_ids.clone())
                    .unwrap_or_default(),
            });
        }
        session_controls.and_then(|controls| controls.last_axes.clone())
    }

    /// Updates cached `last_axes` optimistically after an action emits a patch so
    /// back-to-back calls without host-forwarded `control_values` compose cleanly.
    pub(crate) fn apply_optimistic_patch(&mut self, session: Option<u64>, values: &ControlValues) {
        let entry = match session {
            Some(session) => self.sessions.iter_mut().find(|(id, _)| *id == session),
            None => self.sessions.front_mut(),
        };
        let Some((_, controls)) = entry else {
            return;
        };
        let Some(axes) = controls.last_axes.as_mut() else {
            return;
        };
        for (idx, letter) in ['x', 'y', 'z'].into_iter().enumerate() {
            let text_for = |part: &str| {
                values
                    .get(&format!("text_axis_{letter}_{part}"))
                    .map(ControlValue::as_text)
                    .map(|text| text.trim().to_owned())
            };
            match &mut axes.axes[idx] {
                Axis::Text {
                    negative,
                    positive,
                    exclude,
                } => {
                    if let Some(v) = text_for("exclude") {
                        *exclude = v;
                    }
                    if let Some(v) = text_for("pos") {
                        *positive = v;
                    }
                    if let Some(v) = text_for("neg") {
                        *negative = v;
                    }
                }
                Axis::Exemplar { negative, positive } => {
                    if let Some(v) = text_for("pos") {
                        *positive = v;
                    }
                    if let Some(v) = text_for("neg") {
                        *negative = v;
                    }
                }
                Axis::Pc(_) => {}
            }
        }
    }

    fn session_controls(&self, session: u64) -> SessionControls {
        self.sessions
            .iter()
            .find(|(id, _)| *id == session)
            .map(|(_, controls)| controls.clone())
            .unwrap_or_default()
    }

    fn remember_controls(&mut self, session: u64, controls: SessionControls) {
        self.sessions.retain(|(id, _)| *id != session);
        self.sessions.push_front((session, controls));
        self.sessions.truncate(16);
    }

    fn insert_frame(&mut self, frame: CachedEmbeddingFrame) {
        if let Some(pos) = self.frames.iter().position(|existing| {
            existing.session == frame.session
                && existing.frame_id == frame.frame_id
                && (frame.projection_seq == 0 || existing.projection_seq == frame.projection_seq)
        }) {
            self.frames.remove(pos);
        } else if self.frames.len() >= CACHED_FRAMES {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
    }

    /// Replies to a later slice from the projection its first slice computed.
    /// Vectors, daemon scores and the shared basis can all have changed since.
    fn continued_reply(&self, params: &LayoutProjectParams) -> Option<LayoutProjectResult> {
        if params.offset == 0 || params.projection_seq == 0 {
            return None;
        }
        let frame = self.frames.iter().rev().find(|frame| {
            frame.session == params.session && frame.projection_seq == params.projection_seq
        })?;
        if frame.grid_order != GridOrder::effective(&params.control_values)
            || frame.even_grid_bounds.is_some()
                != crate::panel::flag(&params.control_values, "even_grid", true)
        {
            return None;
        }
        let LayoutProjectResult {
            points,
            synthetic_points,
            ..
        } = frame.reply.as_ref();
        let start = (params.offset - synthetic_points.len().min(params.offset)).min(points.len());
        let end = start.saturating_add(params.limit).min(points.len());
        Some(LayoutProjectResult {
            points: points[start..end].to_vec(),
            synthetic_points: Vec::new(),
            ..frame.reply.as_ref().clone()
        })
    }

    fn lookup_frame(
        &mut self,
        session: u64,
        frame_id: &str,
        projection_seq: u64,
    ) -> Result<CachedEmbeddingFrame> {
        if projection_seq != 0 {
            if let Some(pos) = self.frames.iter().rposition(|f| {
                f.session == session
                    && f.frame_id == frame_id
                    && (f.projection_seq == projection_seq || f.projection_seq == 0)
            }) {
                let frame = self.frames.remove(pos).expect("matched frame");
                self.frames.push_back(frame.clone());
                return Ok(frame);
            }
            if self
                .frames
                .iter()
                .any(|f| f.session == session && f.frame_id == frame_id)
            {
                return Err(rpc_failure(
                    RpcError::STALE_COORD_REVISION,
                    format!("stale projection_seq {projection_seq} for frame {frame_id}"),
                ));
            }
            return Err(rpc_failure(
                RpcError::FRAME_NOT_CACHED,
                format!("embeddings frame '{frame_id}' is not cached"),
            ));
        }

        if let Some(pos) = self
            .frames
            .iter()
            .rposition(|f| f.session == session && f.frame_id == frame_id)
        {
            let frame = self.frames.remove(pos).expect("matched frame");
            self.frames.push_back(frame.clone());
            return Ok(frame);
        }

        Err(rpc_failure(
            RpcError::FRAME_NOT_CACHED,
            format!("embeddings frame '{frame_id}' is not cached"),
        ))
    }

    #[cfg(unix)]
    fn cache_resolved_prompts(
        &mut self,
        session: u64,
        frame_id: &str,
        projection_seq: u64,
        resolved: &[(String, Arc<Vector>)],
    ) {
        if let Some(frame) = self.frames.iter_mut().rev().find(|f| {
            f.session == session
                && f.frame_id == frame_id
                && (projection_seq == 0 || f.projection_seq == projection_seq)
        }) {
            for (prompt, vec) in resolved {
                for spec in &mut frame.axis_specs {
                    spec.fill_prompt_vector(prompt, vec);
                }
            }
        }
    }
}

fn frame_id(params: &LayoutProjectParams, fit: Option<&Fitted>, controls: &Controls) -> String {
    let mut hash = DefaultHasher::new();
    params.catalog_id.hash(&mut hash);
    controls.dimensions.hash(&mut hash);
    controls.manifold_slots().hash(&mut hash);
    controls.active_manifold_method().hash(&mut hash);
    if controls.active_manifold_method().is_some() {
        controls.manifold_params().to_string().hash(&mut hash);
    }
    controls.instruction.hash(&mut hash);
    let pcs = controls.components(fit.map_or(0, |fit| fit.frame.explained_variance_ratio.len()));
    for (index, axis) in controls.axes[..controls.dimensions].iter().enumerate() {
        if axis.is_blank() || matches!(axis, Axis::Pc(_)) {
            pcs[index].hash(&mut hash);
        } else {
            axis.hash(&mut hash);
        }
    }
    controls.even_grid.hash(&mut hash);
    controls.grid_order.hash(&mut hash);
    controls.balance_media.hash(&mut hash);
    controls.scale.to_bits().hash(&mut hash);
    // Highlight mode colors points without moving coordinates (and legacy callers
    // with `projection_seq == 0` expect Place mode to keep the base frame_id while
    // updating the cached frame in place). Sequenced projections (`projection_seq > 0`)
    // fold active Filter/Place search state into `frame_id` so coordinate-altering
    // search changes are strictly fenced for `layout.unproject`.
    if params.projection_seq > 0
        && controls.search_mode != SearchMode::Highlight
        && !controls.query.is_empty()
    {
        let search_mode_tag: u8 = match controls.search_mode {
            SearchMode::Highlight => 0,
            SearchMode::Filter => 1,
            SearchMode::Place => 2,
        };
        search_mode_tag.hash(&mut hash);
        controls.query.hash(&mut hash);
        controls.threshold.to_bits().hash(&mut hash);
        controls.top_k.hash(&mut hash);
    }
    if let Some(fit) = fit {
        fit.frame.layout_space_id.model_id.hash(&mut hash);
        fit.frame.scale.to_bits().hash(&mut hash);
        for value in fit
            .frame
            .mean
            .iter()
            .chain(fit.frame.components.iter().flatten())
        {
            value.to_bits().hash(&mut hash);
        }
    }
    format!(
        "embeddings-{}-{:016x}",
        fit.map_or(0, |fit| fit.id),
        hash.finish()
    )
}

fn apply_manifold(position: &mut [f64; 3], coords: [f64; 3], slots: [Option<u8>; 3]) {
    for (value, coord) in position.iter_mut().zip(world_coordinates(coords, slots)) {
        if let Some(coord) = coord {
            *value = coord;
        }
    }
}

struct OrthogonalAxis {
    space: Space,
    direction: Vec<f64>,
}

struct ProjectionAxes<'a> {
    frame: Option<&'a PcaFrame>,
    source: [ProjectionAxis<'a>; 3],
    labels: [Option<String>; 3],
    poles: [Option<[String; 2]>; 3],
}

#[derive(Clone, Copy)]
enum ProjectionAxis<'a> {
    Pc(usize),
    Text {
        negative: Option<&'a Vector>,
        positive: Option<&'a Vector>,
        native: Option<NativePole>,
        orthogonal: Option<&'a OrthogonalAxis>,
    },
    Exemplar(&'a ExemplarAxis),
    Unset,
}

/// The single-pole prompts the daemon scored, and whether it scored them by
/// cosine.
#[derive(Clone, Copy)]
struct ScoredPoles<'a> {
    prompts: &'a [String],
    cosine: bool,
}

/// A text axis read from the daemon's row for one prompt.
#[derive(Clone, Copy)]
struct NativePole {
    index: usize,
    sign: f32,
    /// A file without a cosine row can take its own cosine with the prompt.
    /// Any other score sits on a scale that cosine does not share.
    cosine: bool,
}

impl<'a> ProjectionAxes<'a> {
    fn new(
        controls: &Controls,
        frame: Option<&'a PcaFrame>,
        lookup: &impl Fn(&str) -> Option<&'a Vector>,
        place: bool,
        scored_poles: Option<ScoredPoles<'_>>,
        exemplars: &'a [Option<Arc<ExemplarAxis>>; 3],
        orthogonal_axes: &'a [Option<OrthogonalAxis>; 3],
    ) -> Self {
        let mut labels = [None, None, None];
        let mut poles = [None, None, None];
        let slots = controls.manifold_slots();
        let components =
            controls.components(frame.map_or(0, |frame| frame.explained_variance_ratio.len()));
        let source = std::array::from_fn(|index| {
            if index >= controls.dimensions || (place && index == 2) {
                return ProjectionAxis::Unset;
            }
            if let Some(coord) = slots[index] {
                if slots.iter().any(Option::is_none) {
                    labels[index] = Some(format!("{} {}", controls.sampler.label(), coord + 1));
                }
                return ProjectionAxis::Unset;
            }
            if let Some(pc) = components[index] {
                let ratio = frame.unwrap().explained_variance_ratio[pc];
                labels[index] = Some(format!("PC{} ({:.1}%)", pc + 1, ratio * 100.0));
                return ProjectionAxis::Pc(pc);
            }
            match &controls.axes[index] {
                Axis::Text {
                    negative, positive, ..
                } if !negative.is_empty() || !positive.is_empty() => {
                    let orthogonal = orthogonal_axes[index].as_ref();
                    let native = if orthogonal.is_some() {
                        None
                    } else {
                        match (negative.is_empty(), positive.is_empty()) {
                            (false, true) => Some((negative, -1.0)),
                            (true, false) => Some((positive, 1.0)),
                            _ => None,
                        }
                        .and_then(|(text, sign)| {
                            let scored = scored_poles?;
                            Some(NativePole {
                                index: scored.prompts.iter().position(|pole| pole == text)?,
                                sign,
                                cosine: scored.cosine,
                            })
                        })
                    };
                    let [negative_vector, positive_vector] = [lookup(negative), lookup(positive)];
                    if orthogonal.is_none()
                        && native.is_none()
                        && negative_vector.is_none()
                        && positive_vector.is_none()
                    {
                        return ProjectionAxis::Unset;
                    }
                    labels[index] = Some(match (negative.is_empty(), positive.is_empty()) {
                        (false, false) => format!("{negative} ↔ {positive}"),
                        (true, false) => positive.clone(),
                        (false, true) => format!("not {negative}"),
                        (true, true) => unreachable!(),
                    });
                    poles[index] = Some([negative.clone(), positive.clone()]);
                    ProjectionAxis::Text {
                        negative: negative_vector,
                        positive: positive_vector,
                        native,
                        orthogonal,
                    }
                }
                Axis::Exemplar { negative, positive } => match &exemplars[index] {
                    Some(axis) => {
                        let ends = [summarize(negative), summarize(positive)];
                        labels[index] = Some(format!("{} ↔ {}", ends[0], ends[1]));
                        poles[index] = Some(ends);
                        ProjectionAxis::Exemplar(axis)
                    }
                    None => ProjectionAxis::Unset,
                },
                Axis::Pc(_) | Axis::Text { .. } => ProjectionAxis::Unset,
            }
        });
        Self {
            frame,
            source,
            labels,
            poles,
        }
    }

    fn has_poles(&self) -> bool {
        self.source.iter().any(|source| {
            matches!(
                source,
                ProjectionAxis::Text { .. } | ProjectionAxis::Exemplar(_)
            )
        })
    }

    /// Reads each axis before calibration. An unset axis, or a text axis that
    /// cannot score this vector, has no value.
    fn raw(&self, vector: &Vector, native_row: Option<&[f32]>) -> Result<[Option<f64>; 3]> {
        let mut components = [0.0; 3];
        if let Some(frame) = self.frame.filter(|_| {
            self.source
                .iter()
                .any(|source| matches!(source, ProjectionAxis::Pc(_)))
        }) {
            let values = vector.to_f64();
            let indices = self.source.map(|source| match source {
                ProjectionAxis::Pc(index) => index,
                _ => 0,
            });
            components = frame.transform_selected_axes(&values, indices)?;
        }
        Ok(std::array::from_fn(|axis| match self.source[axis] {
            ProjectionAxis::Pc(_) => Some(components[axis]),
            ProjectionAxis::Text {
                negative,
                positive,
                native,
                orthogonal,
            } => {
                if let Some(orth) = orthogonal {
                    if vector.space != orth.space || vector.values.len() != orth.direction.len() {
                        return Some(0.0);
                    }
                    return Some(
                        orth.direction
                            .iter()
                            .zip(&vector.values)
                            .map(|(dir, &value)| dir * f64::from(value))
                            .sum(),
                    );
                }
                match native {
                    Some(pole) => native_row
                        .map(|row| row[pole.index])
                        .or_else(|| {
                            let prompt = positive.or(negative).filter(|_| pole.cosine)?;
                            vector.cosine(prompt).map(similarity)
                        })
                        .map(|score| f64::from(pole.sign * score)),
                    None => {
                        let score = |text: Option<&Vector>| {
                            text.and_then(|text| vector.cosine(text)).unwrap_or(0.0)
                        };
                        Some(f64::from(score(positive)) - f64::from(score(negative)))
                    }
                }
            }
            ProjectionAxis::Exemplar(axis) => Some(axis.raw(vector)),
            ProjectionAxis::Unset => None,
        }))
    }

    fn unit_position(
        &self,
        vector: &Vector,
        kind: MediaKind,
        calibration: &[ModalityCalibration; 3],
        native_row: Option<&[f32]>,
    ) -> Result<[f64; 3]> {
        let raw = self.raw(vector, native_row)?;
        Ok(std::array::from_fn(|axis| {
            raw[axis].map_or(0.0, |raw| calibration[axis].for_kind(kind).apply(raw, 1.0))
        }))
    }

    /// Calibrates each axis on `fitted`. An axis scored by the daemon uses
    /// `listed` instead when a filter hides at least half of `fitted`, because
    /// only listed items have daemon scores.
    #[allow(clippy::too_many_arguments)]
    fn calibrate(
        &self,
        fitted: &Cohort,
        listed: &Cohort,
        native_rows: Option<&BTreeMap<u64, Vec<f32>>>,
        fitted_kinds: &BTreeMap<u64, MediaKind>,
        listed_kinds: &BTreeMap<u64, MediaKind>,
        balance_media: bool,
        check: impl Fn() -> Result<()>,
    ) -> Result<[ModalityCalibration; 3]> {
        let collect = |cohort: &Cohort,
                       cohort_kinds: &BTreeMap<u64, MediaKind>|
         -> Result<[Vec<(MediaKind, f64)>; 3]> {
            let mut values = [const { Vec::new() }; 3];
            for (id, vector) in cohort {
                check()?;
                let kind = cohort_kinds.get(id).copied().unwrap_or(MediaKind::Image);
                let row = native_rows.and_then(|rows| rows.get(id)).map(Vec::as_slice);
                for (values, raw) in values.iter_mut().zip(self.raw(vector, row)?) {
                    if let Some(raw) = raw {
                        values.push((kind, raw));
                    }
                }
            }
            Ok(values)
        };
        let is_native = |axis: usize| {
            matches!(
                self.source[axis],
                ProjectionAxis::Text {
                    native: Some(_),
                    ..
                }
            )
        };
        let mut values = collect(fitted, fitted_kinds)?;
        let is_sparse = native_rows.is_some_and(|rows| {
            let scored = fitted.iter().filter(|(id, _)| rows.contains_key(id));
            scored.count() * 2 <= fitted.len()
        });
        if is_sparse && (0..3).any(is_native) {
            for (axis, listed) in collect(listed, listed_kinds)?.into_iter().enumerate() {
                if is_native(axis) {
                    values[axis] = listed;
                }
            }
        }
        Ok(std::array::from_fn(|axis| match self.source[axis] {
            // The fitted mean already centers a component.
            ProjectionAxis::Pc(_) => {
                let raw: Vec<f64> = values[axis].iter().map(|&(_, v)| v).collect();
                ModalityCalibration::from_global(AxisCalibration::widest(&raw))
            }
            // Cosine text axes already read aligned vectors, so per-modality
            // scalar calibration applies only to daemon-scored native poles.
            ProjectionAxis::Text { native, .. } => {
                if balance_media && native.is_some() {
                    ModalityCalibration::centered(&values[axis])
                } else {
                    let raw: Vec<f64> = values[axis].iter().map(|&(_, v)| v).collect();
                    ModalityCalibration::from_global(AxisCalibration::centered(&raw))
                }
            }
            ProjectionAxis::Exemplar(axis) => ModalityCalibration::from_global(AxisCalibration {
                mean: axis.mean,
                extent: axis.extent,
            }),
            ProjectionAxis::Unset => ModalityCalibration::default(),
        }))
    }
}

fn rank_matches<'a>(
    items: impl IntoIterator<Item = &'a (u64, Arc<Vector>)>,
    threshold: f32,
    top_k: usize,
    score: impl Fn(u64, &Vector) -> Option<LayoutScore>,
    check: impl Fn() -> Result<()>,
) -> Result<Vec<(u64, LayoutScore)>> {
    let mut matches = Vec::new();
    for (index, (id, vector)) in items.into_iter().enumerate() {
        if index % 64 == 0 {
            check()?;
        }
        if let Some(score) = score(*id, vector).filter(|score| score.score >= threshold) {
            matches.push((*id, score));
        }
    }
    matches
        .sort_unstable_by(|(ia, a), (ib, b)| b.score.total_cmp(&a.score).then_with(|| ia.cmp(ib)));
    matches.truncate(top_k);
    check()?;
    Ok(matches)
}

fn coordinate_labels(position: [f64; 3], labels: &[Option<String>; 3]) -> [Option<String>; 3] {
    std::array::from_fn(|axis| {
        labels[axis].as_ref().map(|_| {
            let value = position[axis];
            format!("{:.2}", if value.abs() < 0.005 { 0.0 } else { value })
        })
    })
}

fn marker(position: [f64; 3], labels: &[Option<String>; 3]) -> ProjectionPoint {
    ProjectionPoint {
        image_id: 0,
        point_key: Some("__embeddings_query".into()),
        path: String::new(),
        position: position.map(|coordinate| coordinate as f32),
        metric_position: None,
        group: None,
        width: None,
        height: None,
        media_type: "query".into(),
        duration_seconds: None,
        coordinate_labels: coordinate_labels(position, labels),
        web: None,
        score: Some(1.0),
        status: Default::default(),
        semantic_target_eligible: false,
        mutable_position: true,
        media_rev: 0,
        primary_rev: 0,
        caps: Vec::new(),
        face_path: None,
        face_label: None,
        score_detail: None,
        progress: None,
        position_provisional: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cached_embedding_frame(
    session: u64,
    frame_id: String,
    projection_seq: u64,
    space: Space,
    controls: &Controls,
    pca_frame: Option<Arc<PcaFrame>>,
    axes: &ProjectionAxes<'_>,
    calibration: [AxisCalibration; 3],
    embeddings: &BTreeMap<String, Arc<Vector>>,
    placed_search: bool,
    native_search_active: bool,
    labels: &[Option<String>; 3],
    poles: &[Option<[String; 2]>; 3],
    items: Vec<ProjectedEmbeddingItem>,
) -> CachedEmbeddingFrame {
    let dim = space.dim;
    let lookup_arc = |text: &str| embeddings.get(text).filter(|v| v.space == space).cloned();

    let is_manifold = controls.shows_manifold;
    let mut approximate_axes = is_manifold || (placed_search && native_search_active);
    let mut uses_cube_extent_hull = is_manifold || pca_frame.is_some() || placed_search;
    let mut axis_poles = Vec::new();

    let axis_specs = std::array::from_fn(|axis| {
        if placed_search && axis == 2 {
            return AxisInverseSpec::SearchPlace {
                #[cfg(unix)]
                prompt: controls.query.clone(),
                vector: lookup_arc(&controls.query),
                calibration: calibration[2],
                scale: controls.scale,
            };
        }

        match axes.source[axis] {
            ProjectionAxis::Pc(pc) => {
                if let Some(pca) = &pca_frame {
                    if let Some(vector) = pca.component_vector(pc) {
                        let mean_dot = dot_f64(&vector, &pca.mean);
                        let factor = pca.scale * calibration[axis].gain(controls.scale);
                        return AxisInverseSpec::Pc {
                            index: pc,
                            vector,
                            mean_dot,
                            factor,
                        };
                    }
                }
                AxisInverseSpec::Unset
            }
            ProjectionAxis::Text {
                negative,
                positive,
                native,
                orthogonal,
            } => {
                let (neg_text, pos_text) = poles[axis]
                    .as_ref()
                    .map(|p| (p[0].clone(), p[1].clone()))
                    .unwrap_or_default();
                uses_cube_extent_hull |= calibration[axis].extent > 0.0;
                let norm_divisor = calibration[axis].half_width(controls.scale);
                if let Some(orth) = orthogonal.filter(|orth| orth.space == space) {
                    axis_poles.push(AxisPoleSpec {
                        axis: axis as u8,
                        negative: neg_text,
                        positive: pos_text,
                        norm_divisor,
                    });
                    AxisInverseSpec::TextLinear {
                        vector: orth.direction.clone(),
                        mean_bias: calibration[axis].mean,
                        factor: calibration[axis].gain(controls.scale),
                    }
                } else if let Some(NativePole { sign, .. }) = native {
                    approximate_axes = true;
                    let sign_f64 = f64::from(sign);
                    let prompt = if sign > 0.0 {
                        pos_text.clone()
                    } else {
                        neg_text.clone()
                    };
                    let vector = lookup_arc(&prompt);
                    axis_poles.push(AxisPoleSpec {
                        axis: axis as u8,
                        negative: neg_text,
                        positive: pos_text,
                        norm_divisor,
                    });
                    AxisInverseSpec::NativeSinglePole {
                        #[cfg(unix)]
                        prompt,
                        sign: sign_f64,
                        vector,
                        calibration: calibration[axis],
                        scale: controls.scale,
                    }
                } else {
                    let mut w = vec![0.0; dim];
                    if let Some(pos_vec) = positive {
                        for (dst, &v) in w.iter_mut().zip(&pos_vec.values) {
                            *dst += f64::from(v);
                        }
                    }
                    if let Some(neg_vec) = negative {
                        for (dst, &v) in w.iter_mut().zip(&neg_vec.values) {
                            *dst -= f64::from(v);
                        }
                    }
                    axis_poles.push(AxisPoleSpec {
                        axis: axis as u8,
                        negative: neg_text,
                        positive: pos_text,
                        norm_divisor,
                    });
                    AxisInverseSpec::TextLinear {
                        vector: w,
                        mean_bias: calibration[axis].mean,
                        factor: calibration[axis].gain(controls.scale),
                    }
                }
            }
            ProjectionAxis::Exemplar(exemplar) => {
                let [negative, positive] = poles[axis].clone().unwrap_or_default();
                uses_cube_extent_hull |= calibration[axis].extent > 0.0;
                axis_poles.push(AxisPoleSpec {
                    axis: axis as u8,
                    negative,
                    positive,
                    norm_divisor: calibration[axis].half_width(controls.scale),
                });
                AxisInverseSpec::TextLinear {
                    vector: exemplar.direction.clone(),
                    mean_bias: calibration[axis].mean,
                    factor: calibration[axis].gain(controls.scale),
                }
            }
            ProjectionAxis::Unset => AxisInverseSpec::Unset,
        }
    });

    let cohort_mean = if let Some(pca) = &pca_frame {
        pca.mean.clone()
    } else if !items.is_empty() {
        let mut mean = vec![0.0; dim];
        for item in &items {
            for (dst, &v) in mean.iter_mut().zip(&item.layout_vector.values) {
                *dst += f64::from(v);
            }
        }
        let inv = 1.0 / items.len() as f64;
        for v in &mut mean {
            *v *= inv;
        }
        mean
    } else {
        vec![0.0; dim]
    };

    let projection_mode = if placed_search {
        "search_place"
    } else if controls.has_custom_poles() {
        "text"
    } else {
        controls
            .active_manifold_method()
            .filter(|_| is_manifold)
            .unwrap_or("pca")
    }
    .to_owned();

    let axis_descriptions =
        std::array::from_fn(|axis| labels[axis].clone().unwrap_or_else(|| "Unset".to_owned()));

    CachedEmbeddingFrame {
        #[cfg(unix)]
        pca_digest: None,
        #[cfg(unix)]
        aligner: None,
        #[cfg(unix)]
        sampler: if !controls.shows_manifold && controls.blank_axes().next().is_some() {
            crate::panel::Sampler::Pca.label()
        } else {
            controls.sampler.label()
        }
        .into(),
        #[cfg(unix)]
        target_catalog: Default::default(),
        #[cfg(unix)]
        owned: Arc::default(),
        #[cfg(unix)]
        image_calibration: calibration,
        #[cfg(unix)]
        nonlinear_native: Default::default(),
        #[cfg(unix)]
        native_search_active,
        session,
        frame_id,
        projection_seq,
        space,
        #[cfg(unix)]
        mix: controls.mix.clone(),
        manifold: None,
        manifold_slots: controls.manifold_slots(),
        even_grid_bounds: None,
        grid_order: controls.grid_order,
        projection_mode,
        controls_scale: controls.scale,
        cohort_mean,
        axis_specs,
        axis_labels: labels.clone(),
        axis_descriptions,
        axis_poles,
        approximate_axes,
        uses_cube_extent_hull,
        items,
        reply: Arc::default(),
    }
}

fn unproject(
    runtime: &Runtime,
    ctx: &PluginContext,
    cancel: &CancelToken,
    params: LayoutUnprojectParams,
) -> Result<LayoutUnprojectResult> {
    if !params.position_cube.iter().all(|v| v.is_finite()) {
        return Err(rpc_failure(
            RpcError::INVALID_PARAMS,
            "position_cube must contain only finite floats",
        ));
    }
    cancel.check()?;

    let frame = {
        let mut layout = lock_cancellable(&runtime.layout, || cancel.check())?;
        layout.lookup_frame(params.session, &params.frame_id, params.projection_seq)?
    };
    #[cfg(unix)]
    let frame = resolve_missing_prompts(runtime, ctx, cancel, &params, frame)?;
    #[cfg(not(unix))]
    let _ = ctx;

    unproject_cached_frame(&frame, &params, cancel)
}

/// Lazily fetches missing native single-pole / search-place text embeddings
/// from the daemon and caches them on the stored frame.
#[cfg(unix)]
fn resolve_missing_prompts(
    runtime: &Runtime,
    ctx: &PluginContext,
    cancel: &CancelToken,
    params: &LayoutUnprojectParams,
    mut frame: CachedEmbeddingFrame,
) -> Result<CachedEmbeddingFrame> {
    let mut missing_prompts: Vec<String> = Vec::new();
    for spec in &frame.axis_specs {
        if let Some(prompt) = spec.missing_prompt() {
            if !missing_prompts.iter().any(|p| p == prompt) {
                missing_prompts.push(prompt.to_owned());
            }
        }
    }
    if !missing_prompts.is_empty() {
        let scope = crate::client::Scope {
            cancel,
            superseded: None,
        };
        let wait = crate::client::TEXT_LONG_WAIT;
        match runtime.daemon.text(ctx, &scope, &missing_prompts, wait) {
            Ok(vectors) => {
                let resolved: Vec<(String, Arc<Vector>)> = missing_prompts
                    .into_iter()
                    .zip(vectors)
                    .filter_map(|(prompt, vector)| {
                        let vector = match &frame.mix {
                            Some(mix) => Arc::new(mix.lift(&vector)?),
                            None => vector,
                        };
                        (vector.space == frame.space).then_some((prompt, vector))
                    })
                    .collect();
                if !resolved.is_empty() {
                    for (prompt, vec) in &resolved {
                        for spec in &mut frame.axis_specs {
                            spec.fill_prompt_vector(prompt, vec);
                        }
                    }
                    if let Ok(mut layout) = runtime.layout.lock() {
                        layout.cache_resolved_prompts(
                            params.session,
                            &params.frame_id,
                            params.projection_seq,
                            &resolved,
                        );
                    }
                }
            }
            Err(_) => {
                cancel.check()?;
                // Leave missing axis constraints unset gracefully when the daemon
                // is unavailable or still loading its model.
            }
        }
    }
    Ok(frame)
}

fn unproject_cached_frame(
    frame: &CachedEmbeddingFrame,
    params: &LayoutUnprojectParams,
    cancel: &CancelToken,
) -> Result<LayoutUnprojectResult> {
    let dim = frame.space.dim;
    let query_pos = params.position_cube;
    let k = params.k.min(MAX_UNPROJECT_K) as usize;

    // 1. Scan 3D cube distances across the full cached cohort once (for cell occupancy,
    //    LocalKnn nullspace prior, degenerate fallback, and Cube3d/Hybrid kNN).
    let mut dists_3d: Vec<(f32, usize)> = Vec::with_capacity(frame.items.len());
    let mut cell_item_count = 0usize;
    for (idx, item) in frame.items.iter().enumerate() {
        if idx % 4096 == 0 {
            cancel.check()?;
        }
        let d = dist3(item.position_cube, query_pos);
        if d < CELL_OCCUPIED_RADIUS_CUBE {
            cell_item_count += 1;
        }
        dists_3d.push((d, idx));
    }
    dists_3d.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| frame.items[a.1].item_id.cmp(&frame.items[b.1].item_id))
    });

    // Manifold coordinates constrain the prior through their neighborhood.
    // The remaining linear constraints are solved separately below.
    let grid_active = frame.even_grid_bounds.is_some();
    let prior_radius = (LOCAL_KNN_PRIOR_RADIUS_FACTOR * frame.controls_scale as f32).max(0.5);
    let prior_k = k.max(8);
    let is_near = dists_3d
        .first()
        .is_some_and(|&(d, _)| d.is_finite() && d <= prior_radius);
    let (nullspace_prior_used, prior) = if let Some((_, step)) = frame.even_grid_bounds {
        let eps = (0.03 * step).max(1e-4);
        let centroid = weighted_knn_centroid_eps(&frame.items, &dists_3d, prior_k, dim, eps);
        (NullspacePrior::LocalKnn, centroid)
    } else if frame.manifold.is_some() && frame.manifold_slots.iter().any(Option::is_none) {
        let mut distances: Vec<_> = frame
            .items
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let squared: f64 = frame
                    .manifold_slots
                    .iter()
                    .enumerate()
                    .filter(|(_, slot)| slot.is_some())
                    .map(|(axis, _)| {
                        (f64::from(item.position_cube[axis]) - f64::from(query_pos[axis])).powi(2)
                    })
                    .sum();
                (squared.sqrt().min(f64::from(f32::MAX)) as f32, idx)
            })
            .collect();
        distances.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| frame.items[a.1].item_id.cmp(&frame.items[b.1].item_id))
        });
        let centroid = weighted_knn_centroid(&frame.items, &distances, prior_k, dim);
        (NullspacePrior::LocalKnn, centroid)
    } else if frame.manifold.is_some()
        || (params.nullspace_prior == NullspacePrior::LocalKnn && is_near)
    {
        let centroid = weighted_knn_centroid(&frame.items, &dists_3d, prior_k, dim);
        (NullspacePrior::LocalKnn, centroid)
    } else {
        (NullspacePrior::CohortMean, frame.cohort_mean.clone())
    };

    // 3. Solve linear constraints with exact sphere-constrained unit-vector projection.
    let mut built: Vec<(Vec<f64>, f64)> = Vec::with_capacity(3);
    let mut fixed_axes = [false; 3];
    if let Some((half_extents, _)) = frame.even_grid_bounds {
        fixed_axes = half_extents.map(|extent| extent == 0.0);
    } else {
        for (axis, (spec, &coord)) in frame.axis_specs.iter().zip(&query_pos).enumerate() {
            if let Some(pair) = spec.constraint(f64::from(coord)) {
                built.push(pair);
            } else {
                fixed_axes[axis] =
                    frame.manifold_slots[axis].is_none() && matches!(spec, AxisInverseSpec::Unset);
            }
        }
    }
    let constraints: Vec<LinearConstraint<'_>> = built
        .iter()
        .map(|(normal, target)| LinearConstraint {
            normal: normal.as_slice(),
            target: *target,
        })
        .collect();
    let inv = PcaFrame::solve_linear_constraints(&prior, &constraints, LINEAR_RIDGE);

    // 4. Handle degenerate zero-norm fallback via normalized weighted kNN embedding sum.
    let mut fallback_used = false;
    let target_unit: Option<Vec<f32>> = match inv.unit {
        Some(unit) if unit.iter().all(|v| v.is_finite()) => Some(unit),
        _ => {
            if !dists_3d.is_empty() && dim > 0 {
                let centroid = weighted_knn_centroid(&frame.items, &dists_3d, prior_k, dim);
                let normalized = normalize_f64_to_f32(&centroid);
                if normalized.is_some() {
                    fallback_used = true;
                }
                normalized
            } else {
                None
            }
        }
    };

    // 5. A dropped axis always reprojects to zero, even without a target vector.
    // Grid interpolation already measures all three coordinates when available.
    let fixed_error_sq: f64 = (0..3)
        .filter(|&axis| fixed_axes[axis])
        .map(|axis| f64::from(query_pos[axis]).powi(2))
        .sum();
    let reprojection_error_sq = match &target_unit {
        Some(unit) if grid_active => {
            let max_cos = frame
                .items
                .iter()
                .filter_map(|item| item.layout_vector.cosine_slice(unit))
                .fold(f32::NEG_INFINITY, f32::max);
            let placed = if max_cos >= 0.999 {
                let mut sum = [0.0_f64; 3];
                let mut count = 0usize;
                for item in &frame.items {
                    if item
                        .layout_vector
                        .cosine_slice(unit)
                        .is_some_and(|cos| cos >= max_cos - 1e-4)
                    {
                        for (dst, &coord) in sum.iter_mut().zip(&item.position_cube) {
                            *dst += f64::from(coord);
                        }
                        count += 1;
                    }
                }
                (count > 0).then(|| sum.map(|s| s / count as f64))
            } else {
                crate::manifold::barycentric_with_temperature(
                    unit,
                    frame.items.iter().map(|item| {
                        (
                            item.layout_vector.values.as_slice(),
                            item.position_cube.map(f64::from),
                        )
                    }),
                    0.025,
                )
            };
            match placed {
                Some(reproj) => reproj
                    .iter()
                    .zip(&query_pos)
                    .map(|(&r, &c)| {
                        let d = r - f64::from(c);
                        if d.is_finite() {
                            d * d
                        } else {
                            0.0
                        }
                    })
                    .sum(),
                None => fixed_error_sq,
            }
        }
        Some(unit) => {
            let unit_f64: Vec<f64> = unit.iter().map(|&v| f64::from(v)).collect();
            let placed = frame.manifold.as_ref().map_or([None; 3], |manifold| {
                world_coordinates(manifold.project(unit), frame.manifold_slots)
            });
            let mut sq_err = fixed_error_sq;
            for (axis, (spec, &coord)) in frame.axis_specs.iter().zip(&query_pos).enumerate() {
                let forward = spec
                    .forward_coord(&unit_f64)
                    .or_else(|| placed[axis].map(|coord| coord * frame.controls_scale));
                if let Some(reproj) = forward {
                    let diff = reproj - f64::from(coord);
                    if diff.is_finite() {
                        sq_err += diff * diff;
                    }
                }
            }
            sq_err
        }
        None => fixed_error_sq,
    };

    let reprojection_error_cube = reprojection_error_sq.sqrt().min(f64::from(f32::MAX)) as f32;

    // 6. Compute hull bounds, feasibility, and confidence.
    let off_fixed_axis =
        (0..3).any(|axis| fixed_axes[axis] && query_pos[axis].abs() > CELL_OCCUPIED_RADIUS_CUBE);
    let outside_active_bounds = if let Some((half_extents, step)) = frame.even_grid_bounds {
        let margin = 1.15 * step;
        (0..3).any(|axis| {
            !fixed_axes[axis] && f64::from(query_pos[axis]).abs() > half_extents[axis] + margin
        })
    } else {
        let active_pos_norm = if frame.uses_cube_extent_hull && frame.projection_mode != "pca" {
            // Axes scaled on their own fill a box, corners included.
            (0..3)
                .filter(|&axis| !fixed_axes[axis])
                .map(|axis| f64::from(query_pos[axis]).abs())
                .fold(0.0, f64::max)
        } else {
            // Count each distinct PC at most once when the same component is
            // selected on multiple axes, keeping the largest magnitude for it.
            let mut seen_pcs: Vec<(usize, f64)> = Vec::with_capacity(3);
            let mut other_sq = 0.0_f64;
            for (axis, (spec, &coord)) in frame.axis_specs.iter().zip(&query_pos).enumerate() {
                if fixed_axes[axis] {
                    continue;
                }
                let mag = f64::from(coord).abs();
                if let AxisInverseSpec::Pc { index, .. } = *spec {
                    if let Some((_, best)) = seen_pcs.iter_mut().find(|(pc, _)| *pc == index) {
                        *best = best.max(mag);
                    } else {
                        seen_pcs.push((index, mag));
                    }
                } else {
                    other_sq += mag * mag;
                }
            }
            let pc_sq: f64 = seen_pcs.iter().map(|(_, mag)| mag * mag).sum();
            (pc_sq + other_sq).sqrt()
        };
        let hull_limit = if frame.uses_cube_extent_hull {
            frame.controls_scale.abs() * CUBE_EXTENT * 1.15
        } else {
            let max_sq: f64 = frame
                .axis_specs
                .iter()
                .filter_map(AxisInverseSpec::max_abs_coord)
                .map(|m| m * m)
                .sum();
            if max_sq > 0.0 {
                max_sq.sqrt() * 1.15
            } else {
                frame.controls_scale.abs() * 1.15
            }
        };
        active_pos_norm > hull_limit
    };

    let out_of_hull = off_fixed_axis || inv.infeasible_on_sphere || outside_active_bounds;
    let err_scale = if let Some((_, step)) = frame.even_grid_bounds {
        (step as f32 * 2.5)
            .max(frame.controls_scale as f32 * 2.0)
            .max(0.5)
    } else {
        (frame.controls_scale as f32 * 2.0).max(0.5)
    };
    let mut confidence = (-reprojection_error_cube / err_scale).exp();
    if out_of_hull {
        confidence *= 0.5;
    }
    if frame.approximate_axes {
        confidence *= 0.85;
    }
    if fallback_used {
        confidence *= 0.5;
    }
    if !confidence.is_finite() {
        confidence = 0.0;
    }
    confidence = confidence.clamp(0.0, 1.0);

    // 7. Build structured `axis_poles`.
    let axis_poles: Vec<UnprojectAxisPole> = frame
        .axis_poles
        .iter()
        .map(|pole| {
            let axis = pole.axis as usize;
            let coord = f64::from(query_pos[axis]);
            let divisor = if let Some((half_extents, step)) = frame.even_grid_bounds {
                if half_extents[axis] > 1e-6 {
                    half_extents[axis]
                } else {
                    step.max(1e-6)
                }
            } else {
                pole.norm_divisor
            };
            let norm = if divisor.abs() > 1e-12 {
                (coord / divisor).clamp(-2.0, 2.0) as f32
            } else {
                0.0
            };
            UnprojectAxisPole {
                axis: pole.axis,
                negative: pole.negative.clone(),
                positive: pole.positive.clone(),
                coord_norm: if norm.is_finite() { norm } else { 0.0 },
            }
        })
        .collect();

    // 8. Select and weight kNN neighbors according to `params.neighbor_metric`.
    let neighbors = select_embedding_neighbors(
        &frame.items,
        &dists_3d,
        target_unit.as_deref(),
        k,
        params.neighbor_metric,
        params.include_neighbor_embeddings,
        cancel,
    )?;

    let raw_norm = if inv.raw_norm.is_finite() {
        inv.raw_norm.clamp(0.0, f64::from(f32::MAX)) as f32
    } else if inv.raw_norm.is_infinite() && inv.raw_norm.is_sign_positive() {
        f32::MAX
    } else {
        0.0
    };
    let embedding_result = UnprojectEmbeddingResult {
        model_id: frame.space.id.clone(),
        dim,
        projection_mode: frame.projection_mode.clone(),
        nullspace_prior_used,
        target_vector: params.include_embedding.then_some(target_unit).flatten(),
        raw_norm,
        reprojection_error_cube: if reprojection_error_cube.is_finite() {
            reprojection_error_cube
        } else {
            0.0
        },
        confidence,
        out_of_hull,
        fallback_used,
        approximate_axes: frame.approximate_axes,
        axis_descriptions: frame.axis_descriptions.clone(),
        axis_poles,
    };

    let label_pos = if let Some((_, step)) = frame.even_grid_bounds {
        weighted_continuous_position(&frame.items, &dists_3d, prior_k, (0.03 * step).max(1e-4))
            .unwrap_or_else(|| query_pos.map(f64::from))
    } else {
        query_pos.map(f64::from)
    };
    Ok(LayoutUnprojectResult {
        frame_id: frame.frame_id.clone(),
        coord_revision: params.coord_revision,
        layout_id: params.layout_id.clone(),
        dimensions: None,
        embedding: Some(embedding_result),
        neighbors,
        suggested_group: None,
        coordinate_labels: coordinate_labels(label_pos, &frame.axis_labels),
        in_bounds: !out_of_hull,
        cell_occupied: cell_item_count > 0,
        cell_item_count,
    })
}

fn select_embedding_neighbors(
    items: &[ProjectedEmbeddingItem],
    dists_3d: &[(f32, usize)],
    target_unit: Option<&[f32]>,
    k: usize,
    metric: NeighborMetric,
    include_embeddings: bool,
    cancel: &CancelToken,
) -> Result<Vec<UnprojectNeighbor>> {
    if k == 0 || items.is_empty() {
        return Ok(Vec::new());
    }

    let make_neighbor = |item: &ProjectedEmbeddingItem,
                         dist_3d: f32,
                         cos: Option<f32>,
                         weight: f32|
     -> UnprojectNeighbor {
        let embedding = include_embeddings
            .then(|| {
                item.raw_vector
                    .values
                    .iter()
                    .all(|v| v.is_finite())
                    .then(|| item.raw_vector.values.clone())
            })
            .flatten();
        UnprojectNeighbor {
            item_id: item.item_id,
            item_key: String::new(),
            local_file: None,
            position_cube: item.position_cube,
            distance_cube: dist_3d,
            cosine_similarity: cos.filter(|v| v.is_finite()),
            weight: if weight.is_finite() { weight } else { 0.0 },
            matched_axes: None,
            embedding,
            facets: BTreeMap::new(),
        }
    };

    match (metric, target_unit) {
        (NeighborMetric::EmbeddingCosine, Some(target)) => {
            let mut scored: Vec<(f32, f32, usize)> = Vec::with_capacity(items.len());
            for (pos, &(d, idx)) in dists_3d.iter().enumerate() {
                if pos % 4096 == 0 {
                    cancel.check()?;
                }
                let cos = items[idx]
                    .layout_vector
                    .cosine_slice(target)
                    .unwrap_or(-1.0);
                scored.push((cos, d, idx));
            }
            scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| items[a.2].item_id.cmp(&items[b.2].item_id))
            });
            scored.truncate(k);
            let max_cos = scored
                .iter()
                .map(|(cos, _, _)| f64::from(*cos))
                .fold(f64::NEG_INFINITY, f64::max);
            let exp_weights: Vec<f64> = scored
                .iter()
                .map(|(cos, _, _)| ((f64::from(*cos) - max_cos) / 0.1).exp())
                .collect();
            let sum: f64 = exp_weights.iter().sum();
            let fallback_weight = 1.0 / scored.len() as f32;
            Ok(scored
                .into_iter()
                .zip(exp_weights)
                .map(|((cos, d, idx), w)| {
                    let norm_w = if sum > 0.0 && sum.is_finite() {
                        (w / sum) as f32
                    } else {
                        fallback_weight
                    };
                    make_neighbor(&items[idx], d, Some(cos), norm_w)
                })
                .collect())
        }
        (NeighborMetric::Hybrid, Some(target)) => {
            let pool = (4 * k).max(32).min(dists_3d.len());
            let mut scored: Vec<(f64, f32, f32, usize)> = Vec::with_capacity(pool);
            for &(d, idx) in dists_3d.iter().take(pool) {
                let cos = items[idx].layout_vector.cosine_slice(target).unwrap_or(0.0);
                let s = 0.5 / (1.0 + f64::from(d.max(0.0))) + 0.5 * ((f64::from(cos) + 1.0) * 0.5);
                scored.push((s, d, cos, idx));
            }
            scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| items[a.3].item_id.cmp(&items[b.3].item_id))
            });
            scored.truncate(k);
            let sum: f64 = scored.iter().map(|(s, _, _, _)| s.max(1e-6)).sum();
            let fallback_weight = 1.0 / scored.len() as f32;
            Ok(scored
                .into_iter()
                .map(|(s, d, cos, idx)| {
                    let norm_w = if sum > 0.0 && sum.is_finite() {
                        (s.max(1e-6) / sum) as f32
                    } else {
                        fallback_weight
                    };
                    make_neighbor(&items[idx], d, Some(cos), norm_w)
                })
                .collect())
        }
        _ => {
            let top = &dists_3d[..k.min(dists_3d.len())];
            let raw_weights: Vec<f64> = top
                .iter()
                .map(|&(d, _)| {
                    let denom = f64::from(d) + KNN_WEIGHT_EPS;
                    1.0 / (denom * denom)
                })
                .collect();
            let sum: f64 = raw_weights.iter().sum();
            let fallback_weight = 1.0 / top.len() as f32;
            Ok(top
                .iter()
                .zip(raw_weights)
                .map(|(&(d, idx), w)| {
                    let item = &items[idx];
                    let cos = target_unit.and_then(|t| item.layout_vector.cosine_slice(t));
                    let norm_w = if sum > 0.0 && sum.is_finite() {
                        (w / sum) as f32
                    } else {
                        fallback_weight
                    };
                    make_neighbor(item, d, cos, norm_w)
                })
                .collect())
        }
    }
}

fn weighted_knn_centroid(
    items: &[ProjectedEmbeddingItem],
    dists: &[(f32, usize)],
    k: usize,
    dim: usize,
) -> Vec<f64> {
    weighted_knn_centroid_eps(items, dists, k, dim, KNN_WEIGHT_EPS)
}

fn weighted_knn_centroid_eps(
    items: &[ProjectedEmbeddingItem],
    dists: &[(f32, usize)],
    k: usize,
    dim: usize,
    eps: f64,
) -> Vec<f64> {
    let take = k.min(dists.len());
    if take == 0 || dim == 0 {
        return vec![0.0; dim];
    }
    let mut acc = vec![0.0_f64; dim];
    let mut w_sum = 0.0_f64;
    for &(d, idx) in &dists[..take] {
        let denom = f64::from(d) + eps;
        let w = 1.0 / (denom * denom);
        w_sum += w;
        for (dst, &v) in acc.iter_mut().zip(&items[idx].layout_vector.values) {
            *dst += w * f64::from(v);
        }
    }
    if w_sum > 0.0 {
        for v in &mut acc {
            *v /= w_sum;
        }
    }
    acc
}

fn weighted_continuous_position(
    items: &[ProjectedEmbeddingItem],
    dists: &[(f32, usize)],
    k: usize,
    eps: f64,
) -> Option<[f64; 3]> {
    let take = k.min(dists.len());
    if take == 0 {
        return None;
    }
    let mut acc = [0.0_f64; 3];
    let mut w_sum = 0.0_f64;
    for &(d, idx) in &dists[..take] {
        let denom = f64::from(d) + eps;
        let w = 1.0 / (denom * denom);
        w_sum += w;
        for (dst, &v) in acc.iter_mut().zip(&items[idx].continuous_position_cube) {
            *dst += w * f64::from(v);
        }
    }
    (w_sum > 0.0).then(|| acc.map(|v| v / w_sum))
}

fn normalize_f64_to_f32(v: &[f64]) -> Option<Vec<f32>> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    let out: Vec<f32> = v.iter().map(|&x| (x / norm) as f32).collect();
    out.iter().all(|x| x.is_finite()).then_some(out)
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    let dz = f64::from(a[2]) - f64::from(b[2]);
    (dx * dx + dy * dy + dz * dz)
        .sqrt()
        .min(f64::from(f32::MAX)) as f32
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::panel::Backend;

    const NO_EXEMPLARS: [Option<Arc<ExemplarAxis>>; 3] = [const { None }; 3];
    const NO_ORTHOGONAL: [Option<OrthogonalAxis>; 3] = [const { None }; 3];
    const UNCALIBRATED: [AxisCalibration; 3] = [AxisCalibration {
        mean: 0.0,
        extent: 0.0,
    }; 3];
    fn uncalibrated_modal() -> [ModalityCalibration; 3] {
        UNCALIBRATED.map(ModalityCalibration::from_global)
    }

    fn catalog(id: &str, complete: bool) -> LayoutProjectParams {
        serde_json::from_value(serde_json::json!({
            "layout_id": "embeddings", "catalog_id": id, "catalog_complete": complete,
            "item_ids": [], "offset": 0, "limit": 100
        }))
        .unwrap()
    }

    fn group(name: &str, count: usize) -> (Space, Cohort) {
        let space = Space {
            id: name.into(),
            dim: 2,
        };
        let items = (0..count)
            .map(|i| {
                let angle = i as f32 * 0.1;
                let vector =
                    Vector::normalized(space.clone(), vec![angle.cos(), angle.sin()], None)
                        .unwrap();
                (i as u64, Arc::new(vector))
            })
            .collect();
        (space, items)
    }

    fn projected_item(
        item_id: u64,
        position_cube: [f32; 3],
        vector: Arc<Vector>,
    ) -> ProjectedEmbeddingItem {
        ProjectedEmbeddingItem {
            item_id,
            position_cube,
            continuous_position_cube: position_cube,
            layout_vector: Arc::clone(&vector),
            raw_vector: vector,
        }
    }

    #[test]
    fn pca_diagnostic_recommends_refit_for_growing_residual() {
        let (space, cohort) = group("visual", 2);
        let no_kinds = BTreeMap::new();
        let fit = Fitted::fit(1, &space, &cohort, &no_kinds, true).unwrap();
        assert!(pca_diagnostic(&fit.frame, &cohort).unwrap().is_none());
        let shifted: Cohort = [[0.0, 1.0], [0.0, -1.0]]
            .into_iter()
            .enumerate()
            .map(|(index, values)| {
                (
                    index as u64,
                    Arc::new(Vector::normalized(space.clone(), values.to_vec(), None).unwrap()),
                )
            })
            .collect();
        let diagnostic = pca_diagnostic(&fit.frame, &shifted).unwrap().unwrap();
        assert_eq!(diagnostic.label, "PCA");
        assert_eq!(diagnostic.value, "refit recommended");
    }

    #[test]
    fn pca_bootstraps_at_64_or_when_a_small_catalog_settles() {
        let mut state = LayoutState::default();
        let mut params = catalog("paths", false);
        let mut groups = BTreeMap::from([group("visual", 63)]);
        let no_kinds = BTreeMap::new();
        assert!(state
            .select(
                &params,
                &groups,
                &no_kinds,
                None,
                true,
                false,
                false,
                params.catalog_complete,
                || Ok(())
            )
            .unwrap()
            .1
            .is_none());

        groups.extend([group("visual", 64)]);
        let frozen = state
            .select(
                &params,
                &groups,
                &no_kinds,
                None,
                true,
                false,
                false,
                params.catalog_complete,
                || Ok(()),
            )
            .unwrap()
            .1
            .unwrap();
        groups.extend([group("visual", 80)]);
        let grown = state
            .select(
                &params,
                &groups,
                &no_kinds,
                None,
                true,
                false,
                false,
                params.catalog_complete,
                || Ok(()),
            )
            .unwrap()
            .1
            .unwrap();
        assert!(Arc::ptr_eq(&grown, &frozen));
        assert_eq!(frozen.cohort.len(), 64);

        params = catalog("small", true);
        groups = BTreeMap::from([group("visual", 1)]);
        assert!(state
            .select(
                &params,
                &groups,
                &no_kinds,
                None,
                true,
                false,
                false,
                params.catalog_complete,
                || Ok(())
            )
            .unwrap()
            .1
            .is_none());
        groups.extend([group("visual", 3)]);
        let small = state
            .select(
                &params,
                &groups,
                &no_kinds,
                None,
                true,
                false,
                false,
                params.catalog_complete,
                || Ok(()),
            )
            .unwrap()
            .1
            .unwrap();
        assert_eq!(small.cohort.len(), 3);
    }

    fn select_fit(
        state: &mut LayoutState,
        params: &LayoutProjectParams,
        cohort: &[(u64, Arc<Vector>)],
        refit: bool,
    ) -> Arc<Fitted> {
        let groups = BTreeMap::from([(cohort[0].1.space.clone(), cohort.to_vec())]);
        let no_kinds = BTreeMap::new();
        state
            .select(
                params,
                &groups,
                &no_kinds,
                None,
                true,
                refit,
                false,
                params.catalog_complete,
                || Ok(()),
            )
            .unwrap()
            .1
            .unwrap()
    }

    /// Two folders listed in order, each varying along its own pair of axes.
    fn folder_ordered(count: usize) -> Cohort {
        let space = Space {
            id: "folders".into(),
            dim: 4,
        };
        (0..count)
            .map(|index| {
                let angle = index as f32 * 0.37;
                let mut values = vec![0.0; 4];
                let first = if index < 64 { 0 } else { 2 };
                values[first] = angle.cos();
                values[first + 1] = 0.5 * angle.sin();
                let vector = Vector::normalized(space.clone(), values, None).unwrap();
                (index as u64, Arc::new(vector))
            })
            .collect()
    }

    #[test]
    fn streaming_basis_refits_at_growth_milestones_and_on_completion() {
        let mut state = LayoutState::default();
        let cohort = folder_ordered(1600);
        let streaming = catalog("folders", false);
        let complete = catalog("folders", true);
        let mut fitted = |params: &LayoutProjectParams, count: usize| {
            let fit = select_fit(&mut state, params, &cohort[..count], false);
            (fit.id, fit.cohort.len())
        };
        assert_eq!(fitted(&streaming, 64), (1, 64));
        assert_eq!(fitted(&streaming, 255), (1, 64));
        assert_eq!(fitted(&streaming, 256), (2, 256));
        assert_eq!(fitted(&streaming, 1023), (2, 256));
        // An unchanged cohort gives completion nothing to add.
        assert_eq!(fitted(&complete, 256), (2, 256));
        assert_eq!(fitted(&complete, 1023), (3, 1023));
        // A complete catalog keeps its basis while similar items come and go.
        assert_eq!(fitted(&complete, 1023), (3, 1023));
        assert_eq!(fitted(&complete, 1200), (3, 1023));
        assert_eq!(fitted(&complete, 10), (3, 1023));
        assert_eq!(fitted(&streaming, 1200), (3, 1023));
        assert_eq!(fitted(&complete, 1534), (3, 1023));
        // Embeddings that arrive after the listing still reach the basis.
        assert_eq!(fitted(&complete, 1535), (4, 1535));
        let manual = select_fit(&mut state, &complete, &cohort, true);
        assert_eq!((manual.id, manual.cohort.len()), (5, 1600));
    }

    #[test]
    fn complete_catalog_refits_when_late_embeddings_leave_the_fitted_subspace() {
        // Listing ended long before the second folder was embedded, so the
        // first fit already counts as one on a complete catalog.
        let mut state = LayoutState::default();
        let cohort = folder_ordered(160);
        let complete = catalog("folders", true);
        let first = select_fit(&mut state, &complete, &cohort[..64], false);
        assert_eq!(
            select_fit(&mut state, &complete, &cohort[..65], false).id,
            first.id
        );
        assert!(pca_diagnostic(&first.frame, &cohort).unwrap().is_some());

        let refitted = select_fit(&mut state, &complete, &cohort, false);
        assert_eq!(refitted.cohort.len(), 160);
        assert!(pca_diagnostic(&refitted.frame, &cohort).unwrap().is_none());
        for (_, vector) in &cohort[64..] {
            let position = refitted.frame.transform_3d(&vector.to_f64()).unwrap();
            assert!(position.iter().any(|coordinate| coordinate.abs() > 1.0));
        }
    }

    #[test]
    fn duplicates_do_not_hold_a_complete_catalog_at_the_origin() {
        let mut state = LayoutState::default();
        let complete = catalog("folders", true);
        let mut cohort = folder_ordered(80);
        for index in 1..64 {
            cohort[index].1 = Arc::clone(&cohort[0].1);
        }
        let flat = select_fit(&mut state, &complete, &cohort[..64], false);
        assert_eq!(flat.frame.rank, 0);
        let spread = select_fit(&mut state, &complete, &cohort[..65], false);
        assert_eq!(spread.frame.rank, 1);
    }

    #[test]
    fn sparse_daemon_scores_only_recalibrate_their_own_axis() {
        let (cohort, embeddings) = biased_cohort();
        let mut params = catalog("sparse", true);
        for (id, value) in [
            ("mode", "text_axes"),
            ("text_axis_x_neg", "near"),
            ("text_axis_x_pos", "far"),
            ("text_axis_y_pos", "warm"),
        ] {
            params.control_values.insert(
                id.into(),
                spatial_sdk::api::ControlValue::Text(value.into()),
            );
        }
        let controls = Controls::read(&params.control_values, None, &Backend::default());
        let single_poles = ["warm".to_owned()];
        let fitted = cohort[..100].to_vec();
        let listed = cohort[90..].to_vec();
        let rows: BTreeMap<_, _> = listed
            .iter()
            .map(|(id, _)| (*id, vec![0.5 + 0.001 * *id as f32]))
            .collect();
        // The prompt is only embedded when a listed item lacks a daemon score.
        // Cosines for hidden items are then available, on another scale.
        for prompt_is_embedded in [false, true] {
            let lookup = |text: &str| {
                embeddings
                    .get(text)
                    .filter(|_| text != "warm" || prompt_is_embedded)
                    .map(Arc::as_ref)
            };
            let axes = ProjectionAxes::new(
                &controls,
                None,
                &lookup,
                false,
                Some(ScoredPoles {
                    prompts: &single_poles,
                    cosine: true,
                }),
                &NO_EXEMPLARS,
                &NO_ORTHOGONAL,
            );
            let no_kinds = BTreeMap::new();
            let calibrate = |fitted, listed, rows| {
                axes.calibrate(fitted, listed, rows, &no_kinds, &no_kinds, true, || Ok(()))
                    .unwrap()
            };
            let mixed = calibrate(&fitted, &listed, Some(&rows));
            assert_eq!(mixed[0], calibrate(&fitted, &fitted, None)[0]);
            assert_eq!(mixed[1], calibrate(&listed, &listed, Some(&rows))[1]);
            assert!(mixed[1].global.extent > 0.0);
        }
    }

    #[test]
    fn filtered_views_of_one_catalog_do_not_settle_or_alternate_its_basis() {
        let mut state = LayoutState::default();
        let cohort = folder_ordered(160);
        let complete = catalog("folders", true);
        let bootstrap = select_fit(&mut state, &catalog("folders", false), &cohort[..64], false);
        // A filter that leaves as many items, none of them fitted.
        let filtered = select_fit(&mut state, &complete, &cohort[64..128], false);
        assert_eq!(filtered.id, bootstrap.id);
        // A larger one refits, which does not make that fit final.
        let filtered = select_fit(&mut state, &complete, &cohort[64..144], false);
        assert_eq!(filtered.cohort.len(), 80);
        let whole = select_fit(&mut state, &complete, &cohort, false);
        assert_eq!(whole.cohort.len(), 160);
        for view in [&cohort[..64], &cohort[64..], &cohort[..]] {
            assert_eq!(select_fit(&mut state, &complete, view, false).id, whole.id);
        }
    }

    #[test]
    fn calibration_removes_bias_and_ignores_a_lone_outlier() {
        // Ninety-nine raw values around a bias of 0.3, and one far above them.
        let mut raw: Vec<f64> = (0..99).map(|i| 0.3 + 0.001 * f64::from(i - 49)).collect();
        raw.push(0.9);
        let calibration = AxisCalibration::centered(&raw);
        let coords: Vec<_> = raw.iter().map(|&raw| calibration.apply(raw, 1.0)).collect();
        assert!(coords.iter().sum::<f64>().abs() < 1e-9);
        // The raw values are sorted, so their ends give the spread.
        assert!(coords[98] - coords[0] > CUBE_EXTENT);
        assert!(coords[99] > CUBE_EXTENT);

        // Small cohorts use the widest value, so nothing leaves the cube.
        let small = AxisCalibration::centered(&raw[90..]);
        assert!((small.apply(0.9, 1.0) - CUBE_EXTENT).abs() < 1e-9);
        // A quantile of zero falls back to the widest value too.
        let mut sparse = vec![0.5; 298];
        sparse.extend([0.3, 0.7]);
        let sparse = AxisCalibration::centered(&sparse);
        assert!((sparse.apply(0.7, 1.0) - CUBE_EXTENT).abs() < 1e-9);
        // A stray among near duplicates stays in view.
        let mut duplicates = vec![0.5; 999];
        duplicates.push(0.7);
        let stray = AxisCalibration::centered(&duplicates).apply(0.7, 1.0);
        assert!((stray - CALIBRATION_MAX_REACH * CUBE_EXTENT).abs() < 1e-9);
        // Rounding noise is not a spread.
        let flat: Vec<_> = (0..32).map(|i| 0.5 + 1e-8 * f64::from(i % 2)).collect();
        assert_eq!(AxisCalibration::centered(&flat).extent, 0.0);
        assert_eq!(AxisCalibration::centered(&[]), AxisCalibration::default());
    }

    /// Media that all lean toward `far` and away from `near` by a small, varying
    /// amount, as images do against any pair of prompts.
    fn biased_cohort() -> (Cohort, BTreeMap<String, Arc<Vector>>) {
        let space = Space {
            id: "biased".into(),
            dim: 8,
        };
        let unit =
            |values: Vec<f32>| Arc::new(Vector::normalized(space.clone(), values, None).unwrap());
        let cohort = (0..200u64)
            .map(|id| {
                let wave = |rate: f32| (id as f32 * rate).sin();
                (
                    id + 1,
                    unit(vec![
                        0.10 + 0.03 * wave(0.7),
                        0.30 + 0.03 * wave(1.3),
                        0.15 + 0.02 * wave(1.9),
                        0.20 + 0.04 * wave(2.3),
                        0.6 + 0.2 * wave(0.31),
                        0.5 * wave(0.17),
                        0.4 * wave(0.23),
                        0.3,
                    ]),
                )
            })
            .collect();
        let embeddings = BTreeMap::from([
            (
                "near".into(),
                unit(vec![1.0, 0.2, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0]),
            ),
            (
                "far".into(),
                unit(vec![0.1, 1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0]),
            ),
            (
                "warm".into(),
                unit(vec![0.0, 0.0, 1.0, 0.1, 0.0, 0.1, 0.0, 0.0]),
            ),
            (
                "query".into(),
                unit(vec![0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.1, 0.0]),
            ),
        ]);
        (cohort, embeddings)
    }

    #[test]
    fn calibrated_text_axes_fill_the_cube_and_unproject_exactly() {
        let (cohort, embeddings) = biased_cohort();
        let lookup = |text: &str| embeddings.get(text).map(Arc::as_ref);
        let mut params = catalog("calibrated", true);
        params.session = 1;
        params.projection_seq = 1;
        for (id, value) in [
            ("mode", "text_axes"),
            ("text_axis_x_neg", "near"),
            ("text_axis_x_pos", "far"),
            ("text_axis_y_neg", "warm"),
            ("search_mode", "place"),
            ("query", "query"),
        ] {
            params.control_values.insert(
                id.into(),
                spatial_sdk::api::ControlValue::Text(value.into()),
            );
        }
        params
            .control_values
            .insert("scale".into(), spatial_sdk::api::ControlValue::Number(1.5));
        let edge = 1.5 * CUBE_EXTENT;
        let controls = Controls::read(&params.control_values, None, &Backend::default());
        let no_kinds = BTreeMap::new();
        let fit = Fitted::fit(1, &cohort[0].1.space, &cohort, &no_kinds, true).unwrap();
        let single_poles = ["warm".to_owned()];
        // Scores as a daemon would send them, which take precedence over cosines.
        let scores = |text: &str| -> BTreeMap<u64, f32> {
            cohort
                .iter()
                .map(|(id, v)| (*id, similarity(v.cosine(&embeddings[text]).unwrap())))
                .collect()
        };
        let rows: BTreeMap<u64, Vec<f32>> = scores("warm")
            .into_iter()
            .map(|(id, score)| (id, vec![score]))
            .collect();
        let similarities = scores("query");

        let axes = ProjectionAxes::new(
            &controls,
            Some(&fit.frame),
            &lookup,
            true,
            Some(ScoredPoles {
                prompts: &single_poles,
                cosine: true,
            }),
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let mut calibration = axes
            .calibrate(
                &fit.cohort,
                &cohort,
                Some(&rows),
                &no_kinds,
                &no_kinds,
                true,
                || Ok(()),
            )
            .unwrap();
        calibration[2] = ModalityCalibration::from_global(AxisCalibration::centered(
            &similarities
                .values()
                .map(|&score| f64::from(score))
                .collect::<Vec<_>>(),
        ));
        let position = |id: u64, vector: &Vector| {
            let mut position = axes
                .unit_position(
                    vector,
                    MediaKind::Image,
                    &calibration,
                    rows.get(&id).map(Vec::as_slice),
                )
                .unwrap()
                .map(|coord| coord * controls.scale);
            position[2] = calibration[2]
                .global
                .apply(f64::from(similarities[&id]), controls.scale);
            position
        };

        for axis in 0..3 {
            let coords: Vec<f64> = cohort
                .iter()
                .map(|(id, v)| position(*id, v)[axis])
                .collect();
            let inside = coords.iter().filter(|c| c.abs() <= edge).count();
            assert!((190..200).contains(&inside), "axis {axis}: {inside}");
            assert!(coords.iter().sum::<f64>().abs() < 1e-6, "axis {axis}");
            let spread = coords.iter().map(|c| c * c).sum::<f64>() / coords.len() as f64;
            assert!(spread.sqrt() > 0.3 * edge, "axis {axis}: {spread}");
        }
        // The raw difference favors one pole for every item.
        assert!(cohort.iter().all(|(_, vector)| {
            vector.cosine(&embeddings["far"]) > vector.cosine(&embeddings["near"])
        }));

        let items = cohort
            .iter()
            .map(|(id, vector)| {
                projected_item(
                    *id,
                    position(*id, vector).map(|coord| coord as f32),
                    Arc::clone(vector),
                )
            })
            .collect();
        let global_cal = [
            calibration[0].global,
            calibration[1].global,
            calibration[2].global,
        ];
        let frame = build_cached_embedding_frame(
            1,
            "frame".into(),
            1,
            cohort[0].1.space.clone(),
            &controls,
            Some(Arc::clone(&fit.frame)),
            &axes,
            global_cal,
            &embeddings,
            true,
            true,
            &axes.labels,
            &axes.poles,
            items,
        );
        assert!(matches!(
            frame.axis_specs,
            [
                AxisInverseSpec::TextLinear { .. },
                AxisInverseSpec::NativeSinglePole { .. },
                AxisInverseSpec::SearchPlace { .. }
            ]
        ));
        for item in &frame.items {
            let unit = item.raw_vector.to_f64();
            for (spec, coord) in frame.axis_specs.iter().zip(item.position_cube) {
                let forward = spec.forward_coord(&unit).unwrap();
                assert!((forward - f64::from(coord)).abs() < 1e-3);
                let (normal, target) = spec.constraint(f64::from(coord)).unwrap();
                assert!((dot_f64(&normal, &unit) - target).abs() < 1e-5);
            }
            for prior in [NullspacePrior::CohortMean, NullspacePrior::LocalKnn] {
                let request = make_unproject_params(
                    "frame",
                    item.position_cube,
                    prior,
                    NeighborMetric::Cube3d,
                    4,
                );
                let result =
                    unproject_cached_frame(&frame, &request, &CancelToken::default()).unwrap();
                let embedding = result.embedding.unwrap();
                let error = embedding.reprojection_error_cube;
                assert!(error < 1e-3, "item {}: {error}", item.item_id);
                // Items in the cube are in the hull, corners included.
                let widest = item
                    .position_cube
                    .map(f32::abs)
                    .into_iter()
                    .fold(0.0, f32::max);
                assert_eq!(embedding.out_of_hull, f64::from(widest) > 1.15 * edge);
                let normalized = embedding.axis_poles[0].coord_norm;
                assert!((normalized - item.position_cube[0] / edge as f32).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn catalogs_choose_their_own_space_and_evict_the_least_recent_basis() {
        let mut state = LayoutState::default();
        let visual = BTreeMap::from([group("visual", 3)]);
        let audio = BTreeMap::from([group("audio", 4)]);
        let separate = |state: &mut LayoutState, id: &str, groups: &BTreeMap<Space, Cohort>| {
            let no_kinds = BTreeMap::new();
            state
                .select(
                    &catalog(id, true),
                    groups,
                    &no_kinds,
                    None,
                    true,
                    false,
                    false,
                    true,
                    || Ok(()),
                )
                .unwrap()
        };
        let (image_space, image_fit) = separate(&mut state, "images", &visual);
        let (audio_space, audio_fit) = separate(&mut state, "audio", &audio);
        assert_eq!(image_space.unwrap().id, "visual");
        assert_eq!(audio_space.unwrap().id, "audio");
        let image_fit = image_fit.unwrap();
        let audio_fit = audio_fit.unwrap();
        let params = catalog("audio", true);
        let controls = Controls::read(&params.control_values, None, &Backend::default());
        assert_ne!(
            frame_id(&params, Some(&image_fit), &controls),
            frame_id(&params, Some(&audio_fit), &controls)
        );
        for i in 2..CACHED_BASES {
            separate(&mut state, &i.to_string(), &visual);
        }
        assert!(Arc::ptr_eq(
            &separate(&mut state, "images", &visual).1.unwrap(),
            &image_fit
        ));
        separate(&mut state, "ninth", &visual);
        assert_eq!(state.fits.len(), CACHED_BASES);
        assert!(state.fits.iter().all(|basis| basis.catalog != "audio"));
        let new_fit = separate(&mut state, "audio", &audio).1.unwrap();
        assert_ne!(
            frame_id(&params, Some(&new_fit), &controls),
            frame_id(&params, Some(&audio_fit), &controls)
        );
    }

    #[test]
    fn ranks_10k_text_matches_at_1152_dimensions() {
        const DIM: usize = 1152;
        const COUNT: usize = 10_000;
        let space = Space {
            id: "mock".into(),
            dim: DIM,
        };
        let query_values: Vec<f32> = (0..DIM).map(|column| (column % 7 + 1) as f32).collect();
        let query = Vector::normalized(space.clone(), query_values.clone(), None).unwrap();
        let cohort: Cohort = (0..COUNT)
            .map(|index| {
                let values = if index == 123 {
                    query_values.clone()
                } else {
                    (0..DIM)
                        .map(|column| ((index * 101 + column * 13) % 31) as f32 - 15.0)
                        .collect()
                };
                (
                    index as u64,
                    Arc::new(Vector::normalized(space.clone(), values, None).unwrap()),
                )
            })
            .collect();
        let start = Instant::now();
        let matches = rank_matches(
            &cohort,
            0.0,
            COUNT,
            |_, vector| {
                vector.cosine(&query).map(|cosine| LayoutScore {
                    score: similarity(cosine),
                    detail: None,
                })
            },
            || Ok(()),
        )
        .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(matches.len(), COUNT);
        assert_eq!(matches[0].0, 123);
        assert!((matches[0].1.score - 1.0).abs() < 1e-6);
        assert!(matches
            .windows(2)
            .all(|pair| pair[0].1.score >= pair[1].1.score));
        println!(
            "10,000 × 1,152 cosine scores and ranking: {:.3} ms",
            elapsed.as_secs_f64() * 1000.0
        );
        assert!(elapsed < Duration::from_secs(1));
    }

    fn make_unproject_params(
        frame_id: &str,
        position_cube: [f32; 3],
        prior: NullspacePrior,
        metric: NeighborMetric,
        k: u32,
    ) -> LayoutUnprojectParams {
        LayoutUnprojectParams {
            session: 1,
            layout_id: "embeddings".into(),
            frame_id: frame_id.into(),
            projection_seq: 1,
            coord_revision: 1,
            position_cube,
            hint: None,
            k,
            neighbor_metric: metric,
            nullspace_prior: prior,
            include_embedding: true,
            include_neighbor_embeddings: false,
        }
    }

    pub(super) fn make_8d_cohort() -> (Space, Cohort, Arc<Fitted>) {
        let space = Space {
            id: "siglip-test".into(),
            dim: 8,
        };
        let mut cohort = Vec::new();
        for i in 0..24u64 {
            let a = (i as f32) * 0.27;
            let b = (i as f32) * 0.43;
            let raw = vec![
                a.cos(),
                a.sin(),
                b.cos() * 0.7,
                b.sin() * 0.5,
                if i < 12 { 0.8 } else { -0.8 },
                if i % 2 == 0 { 0.3 } else { -0.3 },
                0.15 * (i as f32 / 24.0),
                0.25,
            ];
            let vec = Vector::normalized(space.clone(), raw, None).unwrap();
            cohort.push((i + 1, Arc::new(vec)));
        }
        let no_kinds = BTreeMap::new();
        let fit = Arc::new(Fitted::fit(1, &space, &cohort, &no_kinds, true).unwrap());
        (space, cohort, fit)
    }

    #[test]
    fn auto_scale_accepts_only_replayed_values_from_the_same_session() {
        use SessionScaleMode::*;
        let mut state = LayoutState::default();
        let mut params = catalog("auto", true);
        let mut project =
            |session: u64, grid: bool, scale: Option<f64>, activated: Option<&str>| {
                params.session = session;
                params.activated = activated.map(str::to_owned);
                params.control_values =
                    serde_json::from_value(serde_json::json!({"even_grid":grid})).unwrap();
                if let Some(scale) = scale {
                    params.control_values.insert(
                        "scale".into(),
                        spatial_sdk::api::ControlValue::Number(scale),
                    );
                }
                let mut controls =
                    Controls::read(&params.control_values, None, &Backend::default());
                let mut current = state.session_controls(session);
                current.apply_scale(&params, &mut controls, &[]);
                let mode = current.scale.unwrap().mode;
                state.remember_controls(session, current);
                mode
            };
        for session in 1..=32 {
            assert_eq!(project(session, false, None, None), AutoNonGrid);
        }
        assert_eq!(project(1, false, Some(1.0), None), Manual);
        assert_eq!(project(32, false, Some(1.0000001), None), AutoNonGrid);
        assert_eq!(project(32, false, Some(2.6), None), Manual);
        assert_eq!(project(32, true, Some(2.6), Some("even_grid")), DefaultGrid);
        assert_eq!(project(32, true, Some(2.6000001), None), DefaultGrid);
        assert_eq!(project(32, true, Some(2.7), None), Manual);
        assert_eq!(project(32, false, None, None), AutoNonGrid);
        assert_eq!(project(32, true, None, None), Manual);
        assert_eq!(state.sessions.len(), 16);
    }

    #[test]
    fn frame_id_includes_scale_search_mode_and_query() {
        let (_space, _cohort, fit) = make_8d_cohort();
        let mut p_base = catalog("cat-1", true);
        p_base.projection_seq = 1;
        let c_base = Controls::read(
            &p_base.control_values,
            Some(fit.frame.as_ref()),
            &Backend::default(),
        );
        let id_base = frame_id(&p_base, Some(&fit), &c_base);

        // Changing scale MUST change frame_id.
        p_base
            .control_values
            .insert("scale".into(), spatial_sdk::api::ControlValue::Number(2.0));
        let c_scale = Controls::read(
            &p_base.control_values,
            Some(fit.frame.as_ref()),
            &Backend::default(),
        );
        let id_scale = frame_id(&p_base, Some(&fit), &c_scale);
        assert_ne!(id_base, id_scale);

        // Highlight mode preserves frame_id (colors only, coordinates unchanged).
        let mut p_highlight = catalog("cat-1", true);
        p_highlight.projection_seq = 1;
        p_highlight.control_values.insert(
            "query".into(),
            spatial_sdk::api::ControlValue::Text("sunset".into()),
        );
        let c_highlight = Controls::read(
            &p_highlight.control_values,
            Some(fit.frame.as_ref()),
            &Backend::default(),
        );
        assert_eq!(id_base, frame_id(&p_highlight, Some(&fit), &c_highlight));

        // Sequenced Place / Filter mode with non-empty query MUST change frame_id.
        let mut p_place = catalog("cat-1", true);
        p_place.projection_seq = 1;
        p_place.control_values.insert(
            "search_mode".into(),
            spatial_sdk::api::ControlValue::Text("place".into()),
        );
        p_place.control_values.insert(
            "query".into(),
            spatial_sdk::api::ControlValue::Text("sunset".into()),
        );
        let c_place = Controls::read(
            &p_place.control_values,
            Some(fit.frame.as_ref()),
            &Backend::default(),
        );
        let id_place = frame_id(&p_place, Some(&fit), &c_place);
        assert_ne!(id_base, id_place);

        p_place.control_values.insert(
            "query".into(),
            spatial_sdk::api::ControlValue::Text("forest".into()),
        );
        let c_place2 = Controls::read(
            &p_place.control_values,
            Some(fit.frame.as_ref()),
            &Backend::default(),
        );
        assert_ne!(id_place, frame_id(&p_place, Some(&fit), &c_place2));
    }

    #[test]
    fn unproject_pca_round_trip_and_cache_error_codes() {
        let (space, cohort, fit) = make_8d_cohort();
        let mut params = catalog("pca-cat", true);
        params.session = 3;
        params.projection_seq = 5;
        params
            .control_values
            .insert("scale".into(), spatial_sdk::api::ControlValue::Number(1.5));
        let controls = Controls::read(
            &params.control_values,
            Some(fit.frame.as_ref()),
            &Backend::default(),
        );
        let fid = frame_id(&params, Some(&fit), &controls);
        let empty_lookup = |_t: &str| -> Option<&Vector> { None };
        let axes = ProjectionAxes::new(
            &controls,
            Some(fit.frame.as_ref()),
            &empty_lookup,
            false,
            None,
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let extent = uncalibrated_modal();
        let mut projected = Vec::new();
        for (id, vec) in &cohort {
            let pos = axes
                .unit_position(vec, MediaKind::Image, &extent, None)
                .unwrap()
                .map(|v| (v * controls.scale) as f32);
            projected.push(projected_item(*id, pos, Arc::clone(vec)));
        }
        let cached = build_cached_embedding_frame(
            3,
            fid.clone(),
            5,
            space,
            &controls,
            Some(Arc::clone(&fit.frame)),
            &axes,
            UNCALIBRATED,
            &BTreeMap::new(),
            false,
            false,
            &axes.labels,
            &axes.poles,
            projected.clone(),
        );

        let mut state = LayoutState::default();
        // Missing frame -> FRAME_NOT_CACHED (-32015).
        let miss = state.lookup_frame(3, &fid, 5).err().unwrap();
        assert_eq!(
            miss.downcast_ref::<spatial_sdk::RpcFailure>()
                .map(|e| e.code),
            Some(RpcError::FRAME_NOT_CACHED)
        );
        state.insert_frame(cached);
        // Stale projection_seq -> STALE_COORD_REVISION (-32010).
        let stale = state.lookup_frame(3, &fid, 99).err().unwrap();
        assert_eq!(
            stale
                .downcast_ref::<spatial_sdk::RpcFailure>()
                .map(|e| e.code),
            Some(RpcError::STALE_COORD_REVISION)
        );

        let frame = state.lookup_frame(3, &fid, 5).unwrap();
        let query_pos = projected[4].position_cube;
        let mut req = make_unproject_params(
            &fid,
            query_pos,
            NullspacePrior::CohortMean,
            NeighborMetric::Cube3d,
            6,
        );
        req.session = 3;
        req.projection_seq = 5;
        req.include_neighbor_embeddings = true;
        let res = unproject_cached_frame(&frame, &req, &CancelToken::default()).unwrap();
        let emb = res.embedding.as_ref().unwrap();
        assert_eq!(emb.projection_mode, "pca");
        assert_eq!(emb.nullspace_prior_used, NullspacePrior::CohortMean);
        assert!(!emb.out_of_hull);
        assert!(res.in_bounds);
        assert!(res.cell_occupied);
        // Exact sphere-constrained projection achieves near-zero reprojection error!
        assert!(
            emb.reprojection_error_cube < 1e-3,
            "reprojection error too large: {}",
            emb.reprojection_error_cube
        );
        let tv = emb.target_vector.as_ref().unwrap();
        let norm = tv.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert_eq!(res.neighbors.len(), 6);
        assert!(res.neighbors.iter().all(|n| n.embedding.is_some()));
        let w_sum: f32 = res.neighbors.iter().map(|n| n.weight).sum();
        assert!((w_sum - 1.0).abs() < 1e-4);
    }

    #[test]
    fn unproject_text_dual_pole_and_single_pole_active_even_without_pca_fit() {
        let space = Space {
            id: "text-space".into(),
            dim: 6,
        };
        let e_bright = Arc::new(
            Vector::normalized(space.clone(), vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0], None).unwrap(),
        );
        let e_dark = Arc::new(
            Vector::normalized(space.clone(), vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0], None).unwrap(),
        );
        let e_warm = Arc::new(
            Vector::normalized(space.clone(), vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0], None).unwrap(),
        );
        let e_sharp = Arc::new(
            Vector::normalized(space.clone(), vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0], None).unwrap(),
        );

        let embeddings = BTreeMap::from([
            ("bright".to_owned(), Arc::clone(&e_bright)),
            ("dark".to_owned(), Arc::clone(&e_dark)),
            ("warm".to_owned(), Arc::clone(&e_warm)),
            ("sharp".to_owned(), Arc::clone(&e_sharp)),
        ]);
        let lookup = |text: &str| embeddings.get(text).map(Arc::as_ref);

        let mut params = catalog("text-only", false);
        params.control_values.insert(
            "mode".into(),
            spatial_sdk::api::ControlValue::Text("text_axes".into()),
        );
        params.control_values.insert(
            "text_axis_x_neg".into(),
            spatial_sdk::api::ControlValue::Text("dark".into()),
        );
        params.control_values.insert(
            "text_axis_x_pos".into(),
            spatial_sdk::api::ControlValue::Text("bright".into()),
        );
        params.control_values.insert(
            "text_axis_y_pos".into(),
            spatial_sdk::api::ControlValue::Text("warm".into()),
        );
        params.control_values.insert(
            "text_axis_z_pos".into(),
            spatial_sdk::api::ControlValue::Text("sharp".into()),
        );
        let controls = Controls::read(&params.control_values, None, &Backend::default());

        // Case A: fit.is_none() (`extent = [0.0; 3]`), non-native dual-pole X + single-pole Y/Z!
        let axes = ProjectionAxes::new(
            &controls,
            None,
            &lookup,
            false,
            None,
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let sample = Arc::new(
            Vector::normalized(space.clone(), vec![0.5, 0.1, 0.4, 0.3, 0.5, 0.45], None).unwrap(),
        );
        let sample_pos = axes
            .unit_position(&sample, MediaKind::Image, &uncalibrated_modal(), None)
            .unwrap()
            .map(|v| v as f32);
        let frame = build_cached_embedding_frame(
            1,
            "text-fit-none".into(),
            1,
            space.clone(),
            &controls,
            None, // fit.is_none()!
            &axes,
            UNCALIBRATED,
            &embeddings,
            false,
            false,
            &axes.labels,
            &axes.poles,
            vec![projected_item(10, sample_pos, Arc::clone(&sample))],
        );
        let res = unproject_cached_frame(
            &frame,
            &make_unproject_params(
                "text-fit-none",
                sample_pos,
                NullspacePrior::CohortMean,
                NeighborMetric::Cube3d,
                4,
            ),
            &CancelToken::default(),
        )
        .unwrap();
        let emb = res.embedding.as_ref().unwrap();
        assert_eq!(emb.projection_mode, "text");
        assert!(!emb.approximate_axes);
        assert!(
            emb.reprojection_error_cube < 1e-3,
            "fit.is_none() text axes must remain active and invert accurately, got err={}",
            emb.reprojection_error_cube
        );
        assert_eq!(emb.axis_poles.len(), 3);
        assert_eq!(emb.axis_poles[0].negative, "dark");
        assert_eq!(emb.axis_poles[0].positive, "bright");
        assert!((emb.axis_poles[0].coord_norm - sample_pos[0]).abs() < 1e-5);

        // Case B: Native single-pole formula `(e^T v + 1) / 2` on Y and Z (`approximate_axes = true`).
        let single_poles = vec!["warm".to_owned(), "sharp".to_owned()];
        let native_axes = ProjectionAxes::new(
            &controls,
            None,
            &lookup,
            false,
            Some(ScoredPoles {
                prompts: &single_poles,
                cosine: true,
            }),
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let calibration = [AxisCalibration {
            mean: 0.6,
            extent: 0.1,
        }; 3];
        let native_pos = native_axes
            .unit_position(
                &sample,
                MediaKind::Image,
                &calibration.map(ModalityCalibration::from_global),
                None,
            )
            .unwrap()
            .map(|v| v as f32);
        let native_frame = build_cached_embedding_frame(
            1,
            "text-native".into(),
            1,
            space,
            &controls,
            None,
            &native_axes,
            calibration,
            &embeddings,
            false,
            false,
            &native_axes.labels,
            &native_axes.poles,
            vec![projected_item(10, native_pos, sample)],
        );
        let native_res = unproject_cached_frame(
            &native_frame,
            &make_unproject_params(
                "text-native",
                native_pos,
                NullspacePrior::CohortMean,
                NeighborMetric::Cube3d,
                4,
            ),
            &CancelToken::default(),
        )
        .unwrap();
        let native_emb = native_res.embedding.as_ref().unwrap();
        assert!(native_emb.approximate_axes);
        assert!(
            native_emb.reprojection_error_cube < 1e-3,
            "native single-pole cosine inversion should match forward formula, got err={}",
            native_emb.reprojection_error_cube
        );
    }

    #[test]
    fn unproject_local_knn_prior_preserves_orthogonal_cluster_over_cohort_mean() {
        let space = Space {
            id: "cluster-space".into(),
            dim: 6,
        };
        // Two orthogonal nullspace clusters along dims 3..6 while sharing PC1..3 plane!
        let mut cohort = Vec::new();
        for i in 0..8u64 {
            let x = (i as f32 - 3.5) * 0.1;
            let raw = vec![0.6 + x, 0.2, 0.1, 0.75, 0.0, 0.0];
            cohort.push((
                i + 1,
                Arc::new(Vector::normalized(space.clone(), raw, None).unwrap()),
            ));
        }
        for i in 0..8u64 {
            let x = (i as f32 - 3.5) * 0.1;
            let raw = vec![-0.6 + x, -0.2, -0.1, 0.0, 0.75, 0.0];
            cohort.push((
                i + 100,
                Arc::new(Vector::normalized(space.clone(), raw, None).unwrap()),
            ));
        }
        // Build explicit text-linear axes on dims 0, 1, 2 so dims 3..6 are pure nullspace!
        let e0 = Arc::new(
            Vector::normalized(space.clone(), vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0], None).unwrap(),
        );
        let e1 = Arc::new(
            Vector::normalized(space.clone(), vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0], None).unwrap(),
        );
        let e2 = Arc::new(
            Vector::normalized(space.clone(), vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0], None).unwrap(),
        );
        let embeddings = BTreeMap::from([
            ("a0".to_owned(), e0),
            ("a1".to_owned(), e1),
            ("a2".to_owned(), e2),
        ]);
        let lookup = |t: &str| embeddings.get(t).map(Arc::as_ref);
        let mut params = catalog("clusters", true);
        params.control_values.insert(
            "mode".into(),
            spatial_sdk::api::ControlValue::Text("text_axes".into()),
        );
        params.control_values.insert(
            "text_axis_x_pos".into(),
            spatial_sdk::api::ControlValue::Text("a0".into()),
        );
        params.control_values.insert(
            "text_axis_y_pos".into(),
            spatial_sdk::api::ControlValue::Text("a1".into()),
        );
        params.control_values.insert(
            "text_axis_z_pos".into(),
            spatial_sdk::api::ControlValue::Text("a2".into()),
        );
        let controls = Controls::read(&params.control_values, None, &Backend::default());
        let axes = ProjectionAxes::new(
            &controls,
            None,
            &lookup,
            false,
            None,
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let projected: Vec<ProjectedEmbeddingItem> = cohort
            .iter()
            .map(|(id, vec)| {
                projected_item(
                    *id,
                    axes.unit_position(vec, MediaKind::Image, &uncalibrated_modal(), None)
                        .unwrap()
                        .map(|v| v as f32),
                    Arc::clone(vec),
                )
            })
            .collect();
        let frame = build_cached_embedding_frame(
            1,
            "clusters".into(),
            1,
            space,
            &controls,
            None,
            &axes,
            UNCALIBRATED,
            &embeddings,
            false,
            false,
            &axes.labels,
            &axes.poles,
            projected.clone(),
        );

        let cluster_a_pos = projected[3].position_cube;
        let cluster_a_vec = &projected[3].raw_vector;

        let local_res = unproject_cached_frame(
            &frame,
            &make_unproject_params(
                "clusters",
                cluster_a_pos,
                NullspacePrior::LocalKnn,
                NeighborMetric::Cube3d,
                4,
            ),
            &CancelToken::default(),
        )
        .unwrap();
        let mean_res = unproject_cached_frame(
            &frame,
            &make_unproject_params(
                "clusters",
                cluster_a_pos,
                NullspacePrior::CohortMean,
                NeighborMetric::Cube3d,
                4,
            ),
            &CancelToken::default(),
        )
        .unwrap();

        let local_emb = local_res.embedding.as_ref().unwrap();
        let mean_emb = mean_res.embedding.as_ref().unwrap();
        assert_eq!(local_emb.nullspace_prior_used, NullspacePrior::LocalKnn);
        assert_eq!(mean_emb.nullspace_prior_used, NullspacePrior::CohortMean);
        assert!(local_emb.reprojection_error_cube < 1e-3);
        assert!(mean_emb.reprojection_error_cube < 1e-3);

        let cos_local = cluster_a_vec
            .cosine_slice(local_emb.target_vector.as_ref().unwrap())
            .unwrap();
        let cos_mean = cluster_a_vec
            .cosine_slice(mean_emb.target_vector.as_ref().unwrap())
            .unwrap();
        assert!(
            cos_local > cos_mean + 0.05,
            "LocalKnn prior ({cos_local}) must stay closer to local nullspace cluster than CohortMean ({cos_mean})"
        );
    }

    #[test]
    fn unproject_flags_out_of_hull_infeasibility_and_weights_all_knn_metrics() {
        let (space, cohort, fit) = make_8d_cohort();
        let params = catalog("hull", true);
        let controls = Controls::read(
            &params.control_values,
            Some(fit.frame.as_ref()),
            &Backend::default(),
        );
        let empty_lookup = |_t: &str| -> Option<&Vector> { None };
        let axes = ProjectionAxes::new(
            &controls,
            Some(fit.frame.as_ref()),
            &empty_lookup,
            false,
            None,
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let projected: Vec<ProjectedEmbeddingItem> = cohort
            .iter()
            .map(|(id, vec)| {
                projected_item(
                    *id,
                    axes.unit_position(vec, MediaKind::Image, &uncalibrated_modal(), None)
                        .unwrap()
                        .map(|v| v as f32),
                    Arc::clone(vec),
                )
            })
            .collect();
        let frame = build_cached_embedding_frame(
            1,
            "hull".into(),
            1,
            space,
            &controls,
            Some(Arc::clone(&fit.frame)),
            &axes,
            UNCALIBRATED,
            &BTreeMap::new(),
            false,
            false,
            &axes.labels,
            &axes.poles,
            projected.clone(),
        );

        // Far outside sphere & hull -> infeasible_on_sphere + out_of_hull == true!
        let far = unproject_cached_frame(
            &frame,
            &make_unproject_params(
                "hull",
                [80.0, 80.0, 80.0],
                NullspacePrior::LocalKnn, // automatically falls back to CohortMean when far!
                NeighborMetric::Cube3d,
                100, // clamped to <= 64 (and cohort len 24)
            ),
            &CancelToken::default(),
        )
        .unwrap();
        let far_emb = far.embedding.as_ref().unwrap();
        assert!(far_emb.out_of_hull);
        assert!(!far.in_bounds);
        assert_eq!(far_emb.nullspace_prior_used, NullspacePrior::CohortMean);
        assert!(far_emb.confidence < 0.5);
        let tv = far_emb.target_vector.as_ref().unwrap();
        assert!(tv.iter().all(|v| v.is_finite()));
        assert!((tv.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs() < 1e-5);
        assert!(far.neighbors.len() <= MAX_UNPROJECT_K as usize);

        // All three kNN metrics produce normalized weights summing to 1.0 and honor include_embedding=false.
        for metric in [
            NeighborMetric::Cube3d,
            NeighborMetric::EmbeddingCosine,
            NeighborMetric::Hybrid,
        ] {
            let mut req = make_unproject_params(
                "hull",
                projected[0].position_cube,
                NullspacePrior::CohortMean,
                metric,
                5,
            );
            req.include_embedding = false;
            let res = unproject_cached_frame(&frame, &req, &CancelToken::default()).unwrap();
            assert!(res.embedding.as_ref().unwrap().target_vector.is_none());
            assert_eq!(res.neighbors.len(), 5);
            assert!(res.neighbors.iter().all(|n| n.embedding.is_none()));
            let sum: f32 = res.neighbors.iter().map(|n| n.weight).sum();
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "metric {metric:?} weight sum={sum}"
            );
        }
    }

    #[test]
    fn unproject_text_dual_pole_hull_and_extreme_f64_numerical_robustness() {
        // 1. Antipodal dual-pole text axis without PCA fit: valid coord up to 2.0 * scale
        //    must NOT be falsely flagged out_of_hull (#15b).
        let space = Space {
            id: "antipodal".into(),
            dim: 4,
        };
        let e_pos =
            Arc::new(Vector::normalized(space.clone(), vec![1.0, 0.0, 0.0, 0.0], None).unwrap());
        let e_neg =
            Arc::new(Vector::normalized(space.clone(), vec![-1.0, 0.0, 0.0, 0.0], None).unwrap());
        let embeddings = BTreeMap::from([
            ("pos".to_owned(), Arc::clone(&e_pos)),
            ("neg".to_owned(), Arc::clone(&e_neg)),
        ]);
        let lookup = |t: &str| embeddings.get(t).map(Arc::as_ref);
        let mut params = catalog("dual-hull", false);
        params.control_values.insert(
            "mode".into(),
            spatial_sdk::api::ControlValue::Text("text_axes".into()),
        );
        params.control_values.insert(
            "text_axis_x_neg".into(),
            spatial_sdk::api::ControlValue::Text("neg".into()),
        );
        params.control_values.insert(
            "text_axis_x_pos".into(),
            spatial_sdk::api::ControlValue::Text("pos".into()),
        );
        let controls = Controls::read(&params.control_values, None, &Backend::default());
        let axes = ProjectionAxes::new(
            &controls,
            None,
            &lookup,
            false,
            None,
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let sample = Arc::new(
            Vector::normalized(space.clone(), vec![0.9, 0.43589, 0.0, 0.0], None).unwrap(),
        );
        let sample_pos = axes
            .unit_position(&sample, MediaKind::Image, &uncalibrated_modal(), None)
            .unwrap()
            .map(|v| v as f32);
        // (e_pos - e_neg) . sample = 2.0 * 0.9 = 1.8 * scale!
        let expected_x = (1.8 * controls.scale) as f32;
        assert!((sample_pos[0] - expected_x).abs() < 1e-3);

        let text_frame = build_cached_embedding_frame(
            1,
            "dual-hull".into(),
            1,
            space,
            &controls,
            None,
            &axes,
            UNCALIBRATED,
            &embeddings,
            false,
            false,
            &axes.labels,
            &axes.poles,
            vec![projected_item(1, sample_pos, sample)],
        );
        let valid_res = unproject_cached_frame(
            &text_frame,
            &make_unproject_params(
                "dual-hull",
                sample_pos,
                NullspacePrior::CohortMean,
                NeighborMetric::Cube3d,
                4,
            ),
            &CancelToken::default(),
        )
        .unwrap();
        let valid_emb = valid_res.embedding.as_ref().unwrap();
        assert!(
            !valid_emb.out_of_hull,
            "valid dual-pole coord 1.8*scale must stay inside hull"
        );
        assert!(valid_emb.reprojection_error_cube < 1e-3);

        // Infeasible coord 2.5 * scale MUST be flagged out_of_hull!
        let bad_res = unproject_cached_frame(
            &text_frame,
            &make_unproject_params(
                "dual-hull",
                [(2.5 * controls.scale) as f32, 0.0, 0.0],
                NullspacePrior::CohortMean,
                NeighborMetric::Cube3d,
                4,
            ),
            &CancelToken::default(),
        )
        .unwrap();
        assert!(bad_res.embedding.as_ref().unwrap().out_of_hull);

        // 2. Huge query_pos / small scale where (query_pos / scale) as f32 overflows:
        //    must fall back to f64 solver, keep distance_cube finite, and normalize weights even when k > cohort.len().
        let (pca_space, cohort, fit) = make_8d_cohort();
        let mut pca_params = catalog("extreme", true);
        pca_params
            .control_values
            .insert("scale".into(), spatial_sdk::api::ControlValue::Number(0.05));
        let pca_controls = Controls::read(
            &pca_params.control_values,
            Some(fit.frame.as_ref()),
            &Backend::default(),
        );
        let empty = |_t: &str| -> Option<&Vector> { None };
        let pca_axes = ProjectionAxes::new(
            &pca_controls,
            Some(fit.frame.as_ref()),
            &empty,
            false,
            None,
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let projected: Vec<ProjectedEmbeddingItem> = cohort
            .iter()
            .take(3)
            .map(|(id, vec)| {
                projected_item(
                    *id,
                    pca_axes
                        .unit_position(vec, MediaKind::Image, &uncalibrated_modal(), None)
                        .unwrap()
                        .map(|v| (v * pca_controls.scale) as f32),
                    Arc::clone(vec),
                )
            })
            .collect();
        let pca_frame = build_cached_embedding_frame(
            1,
            "extreme".into(),
            1,
            pca_space,
            &pca_controls,
            Some(Arc::clone(&fit.frame)),
            &pca_axes,
            UNCALIBRATED,
            &BTreeMap::new(),
            false,
            false,
            &pca_axes.labels,
            &pca_axes.poles,
            projected,
        );
        for metric in [
            NeighborMetric::Cube3d,
            NeighborMetric::EmbeddingCosine,
            NeighborMetric::Hybrid,
        ] {
            let res = unproject_cached_frame(
                &pca_frame,
                &make_unproject_params(
                    "extreme",
                    [f32::MAX * 0.5, 0.0, 0.0],
                    NullspacePrior::CohortMean,
                    metric,
                    32, // > cohort.len() == 3
                ),
                &CancelToken::default(),
            )
            .unwrap();
            let emb = res.embedding.as_ref().unwrap();
            assert!(emb.out_of_hull);
            assert!(
                emb.raw_norm.is_finite(),
                "metric {metric:?} raw_norm must remain finite under extreme query_pos, got {}",
                emb.raw_norm
            );
            assert!(emb.reprojection_error_cube.is_finite());
            if let Some(tv) = &emb.target_vector {
                assert!(tv.iter().all(|v| v.is_finite()));
            }
            assert_eq!(res.neighbors.len(), 3);
            assert!(res.neighbors.iter().all(|n| n.distance_cube.is_finite()));
            let w_sum: f32 = res.neighbors.iter().map(|n| n.weight).sum();
            assert!(
                (w_sum - 1.0).abs() < 1e-4,
                "metric {metric:?} weights with k > len must sum to 1.0, got {w_sum}"
            );
            let encoded = serde_json::to_string(&res).expect("result must serialize cleanly");
            let decoded: LayoutUnprojectResult =
                serde_json::from_str(&encoded).expect("result must deserialize cleanly");
            assert!(decoded.embedding.as_ref().unwrap().raw_norm.is_finite());
        }

        // Also verify extreme coords on PCA ([f32::MAX, f32::MAX, f32::MAX] -> raw_norm ≈ 1.41 * f32::MAX)
        // and text axes with small scale (scale = 0.1 -> raw_norm = 5.0 * f32::MAX) genuinely exceed
        // f32::MAX in f64 and clamp raw_norm to f32::MAX rather than overflowing to f32::INFINITY.
        let extreme_pca_res = unproject_cached_frame(
            &pca_frame,
            &make_unproject_params(
                "extreme",
                [f32::MAX, f32::MAX, f32::MAX],
                NullspacePrior::CohortMean,
                NeighborMetric::Cube3d,
                4,
            ),
            &CancelToken::default(),
        )
        .unwrap();
        let extreme_pca_emb = extreme_pca_res.embedding.as_ref().unwrap();
        assert!(extreme_pca_emb.out_of_hull);
        assert_eq!(extreme_pca_emb.raw_norm, f32::MAX);
        assert!(extreme_pca_emb.reprojection_error_cube.is_finite());
        let encoded_pca =
            serde_json::to_string(&extreme_pca_res).expect("pca result must serialize cleanly");
        let decoded_pca: LayoutUnprojectResult =
            serde_json::from_str(&encoded_pca).expect("pca result must deserialize cleanly");
        assert_eq!(decoded_pca.embedding.as_ref().unwrap().raw_norm, f32::MAX);

        let mut small_text_params = catalog("dual-hull-small", false);
        small_text_params.control_values.insert(
            "mode".into(),
            spatial_sdk::api::ControlValue::Text("text_axes".into()),
        );
        small_text_params
            .control_values
            .insert("scale".into(), spatial_sdk::api::ControlValue::Number(0.1));
        small_text_params.control_values.insert(
            "text_axis_x_neg".into(),
            spatial_sdk::api::ControlValue::Text("neg".into()),
        );
        small_text_params.control_values.insert(
            "text_axis_x_pos".into(),
            spatial_sdk::api::ControlValue::Text("pos".into()),
        );
        let small_text_controls =
            Controls::read(&small_text_params.control_values, None, &Backend::default());
        let small_text_axes = ProjectionAxes::new(
            &small_text_controls,
            None,
            &lookup,
            false,
            None,
            &NO_EXEMPLARS,
            &NO_ORTHOGONAL,
        );
        let small_scale_text_frame = build_cached_embedding_frame(
            2,
            "dual-hull-small".into(),
            1,
            text_frame.space.clone(),
            &small_text_controls,
            None,
            &small_text_axes,
            UNCALIBRATED,
            &embeddings,
            false,
            false,
            &small_text_axes.labels,
            &small_text_axes.poles,
            text_frame.items.clone(),
        );
        let extreme_text_res = unproject_cached_frame(
            &small_scale_text_frame,
            &make_unproject_params(
                "dual-hull-small",
                [f32::MAX, 0.0, 0.0],
                NullspacePrior::CohortMean,
                NeighborMetric::Cube3d,
                4,
            ),
            &CancelToken::default(),
        )
        .unwrap();
        let extreme_text_emb = extreme_text_res.embedding.as_ref().unwrap();
        assert!(extreme_text_emb.out_of_hull);
        assert_eq!(extreme_text_emb.raw_norm, f32::MAX);
        assert!(extreme_text_emb.reprojection_error_cube.is_finite());
        let encoded_text =
            serde_json::to_string(&extreme_text_res).expect("text result must serialize cleanly");
        let decoded_text: LayoutUnprojectResult =
            serde_json::from_str(&encoded_text).expect("text result must deserialize cleanly");
        assert_eq!(decoded_text.embedding.as_ref().unwrap().raw_norm, f32::MAX);
    }

    #[test]
    fn orthogonal_text_axis_exclusion_zeros_false_positive_and_unprojects_exactly() {
        let space = Space {
            id: "visual".into(),
            dim: 4,
        };
        let vec4 = |vals: [f32; 4]| {
            Arc::new(Vector::normalized(space.clone(), vals.to_vec(), None).unwrap())
        };
        let target_prompt = vec4([1.0, 0.0, 0.0, 0.0]);
        let false_positive = vec4([0.6, 0.8, 0.0, 0.0]);
        let genuine_match = vec4([0.9, 0.0, 0.435_89, 0.0]);
        let combined = vec4([0.8, 0.4, 0.447_213_6, 0.0]);
        let unrelated = vec4([0.0, 0.0, 0.0, 1.0]);

        let mut params = catalog("orth-excl", true);
        params.control_values.insert(
            "sampler".into(),
            spatial_sdk::api::ControlValue::Text("pca".into()),
        );
        params.control_values.insert(
            "text_axis_x_pos".into(),
            spatial_sdk::api::ControlValue::Text("forest".into()),
        );
        params.control_values.insert(
            "text_axis_x_exclude".into(),
            spatial_sdk::api::ControlValue::Text("1".into()),
        );
        let controls = Controls::read(&params.control_values, None, &Backend::default());
        // Single-pole axis with exclusion routes to cosine prompts (not native daemon scores).
        let [native_prompts, cosine_prompts] = controls.text_axis_prompts();
        assert!(native_prompts.is_empty());
        assert_eq!(cosine_prompts, vec!["forest"]);

        // Panel displays clearable Exclude field only when non-empty.
        let sections = controls.sections(None, 0, None);
        let serialized = serde_json::to_string(&sections).unwrap();
        assert!(serialized.contains("text_axis_x_exclude"));

        let mut embeddings = BTreeMap::new();
        embeddings.insert("forest".into(), Arc::clone(&target_prompt));
        let lookup = |text: &str| embeddings.get(text).map(Arc::as_ref);
        let dir =
            orthogonalize_direction(&target_prompt.to_f64(), &[false_positive.values.as_slice()])
                .unwrap();
        let orthogonal_axes = [
            Some(OrthogonalAxis {
                space: space.clone(),
                direction: dir,
            }),
            None,
            None,
        ];
        let axes = ProjectionAxes::new(
            &controls,
            None,
            &lookup,
            false,
            None,
            &NO_EXEMPLARS,
            &orthogonal_axes,
        );

        let raw_fp = axes.raw(&false_positive, None).unwrap()[0].unwrap();
        let raw_match = axes.raw(&genuine_match, None).unwrap()[0].unwrap();
        let raw_both = axes.raw(&combined, None).unwrap()[0].unwrap();
        let raw_unrel = axes.raw(&unrelated, None).unwrap()[0].unwrap();
        assert!(raw_fp.abs() < 1e-6, "excluded item is neutral: {raw_fp}");
        assert!(raw_match > raw_both && raw_both > raw_fp + 0.25);
        assert!(raw_unrel.abs() < 1e-6);

        // A vector from a different embedding space scores 0 instead of zipping across spaces.
        let other_space = Space {
            id: "other-space".into(),
            dim: 4,
        };
        let foreign = Vector::normalized(other_space, vec![1.0, 0.0, 0.0, 0.0], None).unwrap();
        assert_eq!(axes.raw(&foreign, None).unwrap()[0], Some(0.0));

        let cohort: Cohort = vec![
            (1, Arc::clone(&false_positive)),
            (2, Arc::clone(&genuine_match)),
            (3, Arc::clone(&combined)),
            (4, Arc::clone(&unrelated)),
        ];
        let kinds = BTreeMap::new();
        let cal = axes
            .calibrate(&cohort, &cohort, None, &kinds, &kinds, false, || Ok(()))
            .unwrap();
        let global_cal = [cal[0].global, cal[1].global, cal[2].global];
        let items: Vec<_> = cohort
            .iter()
            .map(|(id, v)| {
                let pos = axes.unit_position(v, MediaKind::Image, &cal, None).unwrap();
                let pos_f32 = [pos[0] as f32, pos[1] as f32, pos[2] as f32];
                ProjectedEmbeddingItem {
                    item_id: *id,
                    position_cube: pos_f32,
                    continuous_position_cube: pos_f32,
                    layout_vector: Arc::clone(v),
                    raw_vector: Arc::clone(v),
                }
            })
            .collect();
        let frame = build_cached_embedding_frame(
            1,
            "orth-excl".into(),
            1,
            space,
            &controls,
            None,
            &axes,
            global_cal,
            &embeddings,
            false,
            false,
            &axes.labels,
            &axes.poles,
            items.clone(),
        );
        // Unprojecting every item's cube coordinate round-trips exactly through TextLinear.
        for item in &items {
            let res = unproject_cached_frame(
                &frame,
                &make_unproject_params(
                    "orth-excl",
                    item.position_cube,
                    NullspacePrior::CohortMean,
                    NeighborMetric::Cube3d,
                    4,
                ),
                &CancelToken::default(),
            )
            .unwrap();
            let err = res.embedding.as_ref().unwrap().reprojection_error_cube;
            assert!(err < 1e-5, "reprojection error too large: {err}");
        }
    }
}
