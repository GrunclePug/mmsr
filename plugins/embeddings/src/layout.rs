use std::collections::{hash_map::DefaultHasher, BTreeMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use spatial_pca::{LayoutSpaceId, PcaFrame};
use spatial_plugin_protocol::{
    LayoutPointOutput, LayoutProjectParams, LayoutProjectResult, LayoutScore, LayoutScores,
    ScoreAxisPolicy,
};
use spatial_sdk::api::{PanelLayoutHint, ProjectionPoint, StatLine};
use spatial_sdk::{AttachmentMap, CancelToken, LayoutHandler, PluginContext, Result};

use crate::panel::{Axis, Controls, Mode, SearchMode};
use crate::store::{distinct_space, lock_cancellable, similarity, Space, Vector};
use crate::{Embeddings, Runtime};

const CUBE_EXTENT: f64 = 12.0;
const PCA_BOOTSTRAP: usize = 64;
const CACHED_BASES: usize = 8;

type Cohort = Vec<(u64, Arc<Vector>)>;

#[derive(Default)]
pub(crate) struct LayoutState {
    next_basis: u64,
    fits: VecDeque<Baseline>,
}

struct Baseline {
    catalog: String,
    space: Space,
    primary: bool,
    fit: Arc<Fitted>,
}

struct Fitted {
    id: u64,
    frame: PcaFrame,
    cohort: Vec<Arc<Vector>>,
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
        project(&self.runtime(), ctx, cancel, params)
    }
}

fn project(
    runtime: &Runtime,
    ctx: &PluginContext,
    cancel: &CancelToken,
    params: LayoutProjectParams,
) -> Result<LayoutProjectResult> {
    let request = runtime.layout_request.fetch_add(1, Ordering::Relaxed) + 1;
    let mut unmapped = BTreeMap::new();
    let mut groups = BTreeMap::<Space, Cohort>::new();
    #[cfg(unix)]
    let mut search_paths = BTreeMap::new();
    {
        let store = runtime.store.lock().unwrap();
        for id in &params.item_ids {
            let item = store.items.get(id);
            if let Some((item, vector)) = item.and_then(|item| Some((item, item.vector.as_ref()?)))
            {
                #[cfg(unix)]
                if let Some(path) = &item.search_path {
                    search_paths.insert(*id, (path.clone(), item.request_id));
                }
                #[cfg(not(unix))]
                let _ = item;
                groups
                    .entry(vector.space.clone())
                    .or_default()
                    .push((*id, Arc::clone(vector)));
            } else {
                #[cfg(unix)]
                let absent = "Waiting for an embedding";
                #[cfg(not(unix))]
                let absent = crate::enricher::UNIX_ONLY;
                unmapped.insert(*id, item.map_or(absent, |item| item.reason()).to_owned());
            }
        }
    }
    for group in groups.values_mut() {
        group.sort_unstable_by_key(|(id, _)| *id);
    }

    let provisional = Controls::read(&params.control_values, None);
    let place = provisional.search_mode == SearchMode::Place && !provisional.query.is_empty();
    let [single_poles, dual_poles] = provisional.text_axis_prompts(&params.control_values, place);
    let mut texts = single_poles.clone();
    texts.extend(dual_poles.iter().cloned());
    if !provisional.query.is_empty() {
        texts.push(provisional.query.clone());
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
    let native_poles = {
        let scope = crate::client::Scope {
            cancel,
            superseded: Some(&query_token),
        };
        match NativePoles::load(
            runtime,
            ctx,
            &scope,
            &groups,
            &search_paths,
            &single_poles,
            place,
        ) {
            Ok(scores) => scores,
            Err(error) => return checked_failure(error),
        }
    };
    #[cfg(not(unix))]
    let native_poles: Option<NativePoles> = None;
    if let Some(poles) = &native_poles {
        texts = dual_poles.clone();
        if place || poles.missing_rows > 0 {
            texts.extend(single_poles.iter().cloned());
        }
        if !provisional.query.is_empty() {
            texts.push(provisional.query.clone());
        }
    }
    let mut embeddings = BTreeMap::new();
    let mut text_error = None;
    if !texts.is_empty() {
        match text_embeddings(runtime, ctx, cancel, &query_token, &texts) {
            Ok(vectors) => embeddings.extend(texts.into_iter().zip(vectors)),
            Err(error) if !single_poles.is_empty() || !dual_poles.is_empty() || place => {
                return checked_failure(error);
            }
            Err(error) => {
                cancel.check()?;
                query_token.check()?;
                text_error = Some(format!("{error:#}"));
            }
        }
    }
    let refit = matches!(params.activated.as_deref(), Some("refit" | "refit_pca"));
    let preferred_space = native_poles.as_ref().map(|poles| &poles.space).or_else(|| {
        (provisional.search_mode != SearchMode::Highlight)
            .then(|| embeddings.get(&provisional.query))
            .flatten()
            .or_else(|| {
                single_poles
                    .iter()
                    .chain(&dual_poles)
                    .find_map(|text| embeddings.get(text))
            })
            .map(|vector| &vector.space)
    });
    let (selected_space, fit) = {
        let mut layout = lock_cancellable(&runtime.layout, || {
            cancel.check()?;
            query_token.check()
        })?;
        layout.select(&params, &groups, preferred_space, refit, || {
            cancel.check()?;
            query_token.check()
        })?
    };
    let frame = fit.as_ref().map(|fit| &fit.frame);
    let controls = Controls::read(&params.control_values, frame);
    let mut result = LayoutProjectResult {
        frame_id: frame_id(&params, fit.as_deref(), &controls),
        score_axis: ScoreAxisPolicy::ZOverride,
        layout_hint: PanelLayoutHint::Wide,
        error: controls.error.clone(),
        ..LayoutProjectResult::default()
    };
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
                    .is_none_or(|poles| poles.missing_rows > 0)
            })
            .chain(&dual_poles)
            .any(|text| lookup(text).is_none())
    {
        return checked_failure(anyhow::anyhow!(
            "Text embeddings disagree with the selected embedding space"
        ));
    }
    let query = lookup(&controls.query);
    #[cfg(unix)]
    let native = if !controls.query.is_empty() && !search_paths.is_empty() {
        let paths: Vec<_> = search_paths
            .values()
            .map(|(path, _)| path.clone())
            .collect();
        let revision = search_paths
            .values()
            .map(|(_, rev)| *rev)
            .max()
            .unwrap_or_default();
        let scope = crate::client::Scope {
            cancel,
            superseded: Some(&query_token),
        };
        match runtime
            .daemon
            .search(ctx, &scope, &controls.query, &paths, revision)
        {
            Ok(native) => {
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
                        hit.space_id
                            .as_ref()
                            .is_none_or(|space| space == &vector.space.id)
                            && hit.sha256.as_ref().is_none_or(|sha| {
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
                // Use the root hybrid semantic weight for standalone cosine
                // scores whenever daemon hits participate in the same ranking.
                return cosine().map(|mut score| {
                    score.score *= crate::client::HYBRID_SEMANTIC_WEIGHT;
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

    let cohort = selected_space
        .as_ref()
        .and_then(|space| groups.remove(space))
        .unwrap_or_default();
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
        native_poles.as_ref().map(|_| single_poles.as_slice()),
    );
    if let Some(poles) = &native_poles {
        result.frame_id.push_str("-native");
        if poles.missing_rows > 0 {
            result.stats.push(StatLine {
                label: "Cosine fallback".into(),
                value: format!("{} / {} items", poles.missing_rows, cohort.len()),
            });
        }
    }
    if let Some(frame) = frame {
        if let Some(stat) = pca_diagnostic(frame, &cohort)? {
            result.stats.push(stat);
        }
    }
    let can_project = frame.is_some() || controls.mode == Mode::Text || placed_search;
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

    let extent = if let Some(fit) = &fit {
        if controls.mode == Mode::Pca {
            [0.0; 3]
        } else {
            axes.fit_extents(&fit.cohort, cancel)?
        }
    } else {
        [0.0; 3]
    };
    let displayed_query = query.filter(|_| placed_search);
    let mut labels = axes.labels.clone();
    let mut poles = axes.poles.clone();
    if placed_search {
        labels[2] = Some(format!("Similarity to «{}»", controls.query));
        poles[2] = None;
    }

    let limit = params.limit;
    if let Some(query) = displayed_query.filter(|_| params.offset == 0 && limit > 0) {
        let mut position = axes.position(query, extent, None)?;
        position[2] = CUBE_EXTENT * controls.scale;
        result.synthetic_points.push(marker(position, &labels));
    }

    let total = selected.len() + usize::from(displayed_query.is_some());
    let mut points = Vec::new();
    for index in selected
        .into_iter()
        .skip(
            params
                .offset
                .saturating_sub(usize::from(displayed_query.is_some())),
        )
        .take(limit.saturating_sub(result.synthetic_points.len()))
    {
        cancel.check()?;
        query_token.check()?;
        let (id, vector) = &cohort[index];
        let native_row = native_poles
            .as_ref()
            .and_then(|poles| poles.rows.get(id).map(Vec::as_slice));
        let mut position = axes.position(vector, extent, native_row)?;
        if placed_search {
            position[2] = CUBE_EXTENT * controls.scale * (2.0 * f64::from(scores[id].score) - 1.0);
        }
        points.push(LayoutPointOutput {
            item_id: *id,
            position: position.map(|coord| coord as f32),
            group: None,
            coordinate_labels: coordinate_labels(position, &labels),
            mutable_position: placed_search || frame.is_none(),
        });
    }

    let shown = points.len() + result.synthetic_points.len();
    result.summary = format!("{}  {shown} pts", controls.label());
    result.stats.push(StatLine {
        label: "shown".into(),
        value: format!("{shown} / {total}"),
    });
    let best_hit = matches
        .iter()
        .find_map(|(_, score)| score.detail.as_deref());
    result.sections = controls.sections(frame, matches.len(), best_hit);
    if !controls.query.is_empty() {
        result.scores = Some(LayoutScores {
            label: format!("Similarity to «{}»", controls.query),
            values: scores,
            places: placed_search,
            filters: filter,
        });
    }
    result.points = points;
    result.axis_labels = labels;
    result.axis_pole_labels = poles.iter().any(Option::is_some).then_some(poles);
    result.unmapped_reasons = unmapped;
    Ok(result)
}

struct NativePoles {
    space: Space,
    rows: BTreeMap<u64, Vec<f32>>,
    missing_rows: usize,
}

#[cfg(unix)]
impl NativePoles {
    fn load(
        runtime: &Runtime,
        ctx: &PluginContext,
        scope: &crate::client::Scope<'_>,
        groups: &BTreeMap<Space, Cohort>,
        paths: &BTreeMap<u64, (crate::store::SearchPath, u64)>,
        prompts: &[String],
        place: bool,
    ) -> Result<Option<Self>> {
        use anyhow::{ensure, Context};

        if prompts.is_empty() || paths.is_empty() {
            return Ok(None);
        }
        let inputs: Vec<_> = paths.values().map(|(path, _)| path).collect();
        let revision = paths
            .values()
            .map(|(_, request)| *request)
            .max()
            .unwrap_or(0);
        let Some(response) = runtime
            .daemon
            .score_texts(ctx, scope, prompts, &inputs, revision)?
        else {
            return Ok(None);
        };
        if place && response.scoring_mode != "cosine" {
            return Ok(None);
        }
        let space = Space {
            id: response.layout_space_id.clone(),
            dim: response.dim,
        };
        let cohort = groups
            .get(&space)
            .context("media-index text scores disagree with the catalog embedding space")?;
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
        Ok(Some(Self {
            space,
            missing_rows: cohort.len() - rows.len(),
            rows,
        }))
    }
}

fn text_failure(controls: &Controls, error: String) -> LayoutProjectResult {
    LayoutProjectResult {
        error: Some(error.clone()),
        stats: vec![StatLine {
            label: "Text embeddings".into(),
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
) -> Result<Vec<Arc<Vector>>> {
    #[cfg(unix)]
    {
        runtime.daemon.text(
            ctx,
            &crate::client::Scope {
                cancel,
                superseded: Some(query),
            },
            texts,
        )
    }
    #[cfg(not(unix))]
    {
        let _ = (runtime, ctx, cancel, query, texts);
        anyhow::bail!(crate::enricher::UNIX_ONLY);
    }
}

type SelectedFrame = (Option<Space>, Option<Arc<Fitted>>);

impl LayoutState {
    fn select(
        &mut self,
        params: &LayoutProjectParams,
        groups: &BTreeMap<Space, Cohort>,
        preferred_space: Option<&Space>,
        refit: bool,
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
        let index = self
            .fits
            .iter()
            .position(|basis| basis.catalog == *catalog && basis.space == space);
        let cohort = groups.get(&space);
        let can_fit = cohort.is_some_and(|items| {
            items.len() >= 2
                && (params.catalog_complete
                    || items.len() >= PCA_BOOTSTRAP
                    || (refit && index.is_some()))
        });
        if can_fit && (index.is_none() || refit) {
            check()?;
            self.next_basis += 1;
            let fit = Arc::new(Fitted::fit(self.next_basis, &space, cohort.unwrap())?);
            check()?;
            if let Some(index) = index {
                self.fits.remove(index);
            } else if self.fits.len() == CACHED_BASES {
                self.fits.pop_front();
            }
            if is_primary {
                for basis in self
                    .fits
                    .iter_mut()
                    .filter(|basis| basis.catalog == *catalog)
                {
                    basis.primary = false;
                }
            }
            self.fits.push_back(Baseline {
                catalog: catalog.clone(),
                space: space.clone(),
                primary: is_primary,
                fit: Arc::clone(&fit),
            });
            return Ok((Some(space), Some(fit)));
        }

        let fit = index.map(|index| {
            let mut basis = self.fits.remove(index).expect("cached PCA basis");
            if is_primary {
                for other in self
                    .fits
                    .iter_mut()
                    .filter(|other| other.catalog == *catalog)
                {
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
    fn fit(id: u64, space: &Space, items: &Cohort) -> Result<Self> {
        let vectors: Vec<_> = items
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
        let cohort = items.iter().map(|(_, vector)| Arc::clone(vector)).collect();
        Ok(Self { id, frame, cohort })
    }
}

fn frame_id(params: &LayoutProjectParams, fit: Option<&Fitted>, controls: &Controls) -> String {
    let mut hash = DefaultHasher::new();
    params.catalog_id.hash(&mut hash);
    controls.mode.hash(&mut hash);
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
    controls
        .projection_values(&params.control_values)
        .hash(&mut hash);
    format!(
        "embeddings-{}-{:016x}",
        fit.map_or(0, |fit| fit.id),
        hash.finish()
    )
}

struct ProjectionAxes<'a> {
    mode: Mode,
    frame: Option<&'a PcaFrame>,
    source: [ProjectionAxis<'a>; 3],
    labels: [Option<String>; 3],
    poles: [Option<[String; 2]>; 3],
    scale: f64,
}

#[derive(Clone, Copy)]
enum ProjectionAxis<'a> {
    Pc(usize),
    Text {
        negative: Option<&'a Vector>,
        positive: Option<&'a Vector>,
        native: Option<(usize, f32)>,
    },
    Unset,
}

impl<'a> ProjectionAxes<'a> {
    fn new(
        controls: &Controls,
        frame: Option<&'a PcaFrame>,
        lookup: &impl Fn(&str) -> Option<&'a Vector>,
        place: bool,
        single_poles: Option<&[String]>,
    ) -> Self {
        let mut labels = [None, None, None];
        let mut poles = [None, None, None];
        let source = std::array::from_fn(|index| {
            if place && index == 2 {
                return ProjectionAxis::Unset;
            }
            match &controls.axes[index] {
                Axis::Pc(Some(pc)) => {
                    let ratio = frame.unwrap().explained_variance_ratio[*pc];
                    labels[index] = Some(format!("PC{} ({:.1}%)", pc + 1, ratio * 100.0));
                    ProjectionAxis::Pc(*pc)
                }
                Axis::Text { negative, positive }
                    if !negative.is_empty() || !positive.is_empty() =>
                {
                    labels[index] = Some(match (negative.is_empty(), positive.is_empty()) {
                        (false, false) => format!("{negative} ↔ {positive}"),
                        (true, false) => positive.clone(),
                        (false, true) => format!("not {negative}"),
                        (true, true) => unreachable!(),
                    });
                    poles[index] = Some([negative.clone(), positive.clone()]);
                    let native = match (negative.is_empty(), positive.is_empty()) {
                        (false, true) => Some((negative, -1.0)),
                        (true, false) => Some((positive, 1.0)),
                        _ => None,
                    }
                    .and_then(|(text, sign)| {
                        let index = single_poles?.iter().position(|pole| pole == text)?;
                        Some((index, sign))
                    });
                    ProjectionAxis::Text {
                        negative: lookup(negative),
                        positive: lookup(positive),
                        native,
                    }
                }
                _ => ProjectionAxis::Unset,
            }
        });
        Self {
            mode: controls.mode,
            frame,
            source,
            labels,
            poles,
            scale: controls.scale,
        }
    }

    fn raw(&self, vector: &Vector, native_row: Option<&[f32]>) -> Result<[f64; 3]> {
        let mut position = [0.0; 3];
        if let Some(frame) = self.frame.filter(|_| {
            self.source
                .iter()
                .any(|source| matches!(source, ProjectionAxis::Pc(_)))
        }) {
            let values = vector
                .values
                .iter()
                .map(|&value| f64::from(value))
                .collect::<Vec<_>>();
            position = if self.mode == Mode::Pca {
                frame.transform_3d(&values)?
            } else {
                let indices = self.source.map(|source| match source {
                    ProjectionAxis::Pc(index) => index,
                    _ => 0,
                });
                frame.transform_selected_axes(&values, indices)?
            };
        }
        for (coordinate, source) in position.iter_mut().zip(self.source) {
            match source {
                ProjectionAxis::Pc(_) => {}
                ProjectionAxis::Text {
                    negative,
                    positive,
                    native,
                } => {
                    let score = |text: Option<&Vector>| {
                        text.and_then(|text| vector.cosine(text)).unwrap_or(0.0)
                    };
                    *coordinate = f64::from(match native {
                        Some((index, sign)) => native_row.map_or_else(
                            || {
                                let pole = positive.or(negative);
                                sign * pole
                                    .and_then(|pole| vector.cosine(pole))
                                    .map_or(0.0, similarity)
                            },
                            |row| sign * row[index],
                        ),
                        None => score(positive) - score(negative),
                    });
                }
                ProjectionAxis::Unset => *coordinate = 0.0,
            }
        }
        Ok(position)
    }

    fn position(
        &self,
        vector: &Vector,
        extent: [f64; 3],
        native_row: Option<&[f32]>,
    ) -> Result<[f64; 3]> {
        let mut position = self.raw(vector, native_row)?;
        for ((coordinate, mut extent), source) in position.iter_mut().zip(extent).zip(self.source) {
            if matches!(
                source,
                ProjectionAxis::Text {
                    native: Some(_),
                    ..
                }
            ) {
                extent = 1.0;
            }
            if extent > 0.0 {
                *coordinate = CUBE_EXTENT * (*coordinate / extent);
            }
            *coordinate *= self.scale;
        }
        Ok(position)
    }

    fn fit_extents(&self, cohort: &[Arc<Vector>], cancel: &CancelToken) -> Result<[f64; 3]> {
        let mut extent = [0.0_f64; 3];
        for vector in cohort {
            cancel.check()?;
            let raw = self.raw(vector, None)?;
            for (extent, coordinate) in extent.iter_mut().zip(raw) {
                *extent = extent.max(coordinate.abs());
            }
        }
        Ok(extent)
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
        group: None,
        width: None,
        height: None,
        media_type: "query".into(),
        duration_seconds: None,
        coordinate_labels: coordinate_labels(position, labels),
        web: None,
        score: Some(1.0),
        status: Default::default(),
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

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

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

    #[test]
    fn pca_diagnostic_recommends_refit_for_growing_residual() {
        let (space, cohort) = group("visual", 2);
        let fit = Fitted::fit(1, &space, &cohort).unwrap();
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
        assert!(state
            .select(&params, &groups, None, false, || Ok(()))
            .unwrap()
            .1
            .is_none());

        groups.extend([group("visual", 64)]);
        let frozen = state
            .select(&params, &groups, None, false, || Ok(()))
            .unwrap()
            .1
            .unwrap();
        groups.extend([group("visual", 80)]);
        let grown = state
            .select(&params, &groups, None, false, || Ok(()))
            .unwrap()
            .1
            .unwrap();
        assert!(Arc::ptr_eq(&grown, &frozen));
        assert_eq!(frozen.cohort.len(), 64);

        params = catalog("small", true);
        groups = BTreeMap::from([group("visual", 1)]);
        assert!(state
            .select(&params, &groups, None, false, || Ok(()))
            .unwrap()
            .1
            .is_none());
        groups.extend([group("visual", 3)]);
        let small = state
            .select(&params, &groups, None, false, || Ok(()))
            .unwrap()
            .1
            .unwrap();
        assert_eq!(small.cohort.len(), 3);
    }

    #[test]
    fn catalogs_choose_their_own_space_and_evict_the_least_recent_basis() {
        let mut state = LayoutState::default();
        let visual = BTreeMap::from([group("visual", 3)]);
        let audio = BTreeMap::from([group("audio", 4)]);
        let separate = |state: &mut LayoutState, id: &str, groups: &BTreeMap<Space, Cohort>| {
            state
                .select(&catalog(id, true), groups, None, false, || Ok(()))
                .unwrap()
        };
        let (image_space, image_fit) = separate(&mut state, "images", &visual);
        let (audio_space, audio_fit) = separate(&mut state, "audio", &audio);
        assert_eq!(image_space.unwrap().id, "visual");
        assert_eq!(audio_space.unwrap().id, "audio");
        let image_fit = image_fit.unwrap();
        let audio_fit = audio_fit.unwrap();
        let params = catalog("audio", true);
        let controls = Controls::read(&params.control_values, None);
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
}
