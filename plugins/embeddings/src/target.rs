//! Modal frames are immutable. Only compact descriptions leave this process.
use super::*;
use crate::client::{Row, Scope};
use anyhow::{ensure, Context};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use spatial_sdk::{api::*, SemanticTargetHandler};
use std::{
    collections::BTreeSet,
    f64::consts::{FRAC_PI_2, PI},
    sync::Mutex,
};

type Owned = (u64, Arc<Vector>, MediaKind);
pub(super) fn eligible(items: &[Owned], id: u64) -> bool {
    items
        .binary_search_by_key(&id, |i| i.0)
        .is_ok_and(|index| items[index].2 == MediaKind::Image && !items[index].1.is_zero())
}

#[derive(Serialize, Deserialize, Clone)]
struct ContinuousFrame {
    axes: TargetAxes,
    // Resolved prompt vectors (positive minus negative for dual poles)
    // and their calibration. Nonlinear slots have no Jacobian row.
    rows: [Option<LinearAxis>; 3],
    nonlinear: [bool; 3],
    neighbors: Vec<TargetNeighbor>,
}

type V = DVector<f64>;
fn unit(v: &Vector) -> V {
    V::from_vec(v.to_f64()).normalize()
}

impl ContinuousFrame {
    fn active(&self) -> Vec<usize> {
        (0..3)
            .filter(|&i| self.rows[i].is_some())
            .chain((0..3).filter(|&i| self.rows[i].is_none() && self.nonlinear[i]))
            .collect()
    }

    fn inverse(&self, s: &V, neighbors: &[V]) -> Result<(DMatrix<f64>, bool)> {
        let axes = self.active();
        let (m, k, d) = (axes.len(), self.rows.iter().flatten().count(), s.len());
        let mut b = DMatrix::zeros(d, m);
        if m == 0 {
            return Ok((b, true));
        }
        let mut j = DMatrix::zeros(k, d);
        for (i, &axis) in axes.iter().take(k).enumerate() {
            let row = self.rows[axis].as_ref().unwrap();
            let n = V::from_column_slice(&row.normal) * row.factor;
            j.row_mut(i).copy_from(&(&n - s * s.dot(&n)).transpose());
        }
        let mut deficient = false;
        if k > 0 {
            // Thin U and Vᵀ, including for a wide 3 × D Jacobian.
            let svd = j.clone().svd(true, true);
            let tau = 1e-12_f64.max(1e-8 * svd.singular_values.max());
            deficient = svd.singular_values.iter().filter(|&&x| x > tau).count() < k;
            let a = svd.pseudo_inverse(tau).map_err(anyhow::Error::msg)?;
            b.columns_mut(0, k).copy_from(&a);
        }
        let mut gram = DMatrix::zeros(m, m);
        let mut residual = DMatrix::zeros(d, m);
        for (p, e) in self.neighbors.iter().zip(neighbors).take(64) {
            let z = s.dot(e).clamp(-1., 1.);
            let angle = z.acos();
            if angle < 1e-6 || PI - angle < 1e-6 {
                continue;
            }
            let x = V::from_iterator(m, axes.iter().map(|&i| p.position[i]));
            let y = (e - s * z) * (angle / (1. - z * z).sqrt());
            let w = 1. / ((1. + x.norm_squared()) * (1. + angle * angle));
            gram += (&x * x.transpose()) * w;
            residual += ((y - &b * &x) * x.transpose()) * w;
        }
        let rho = 1e-10_f64.max(1e-4 * gram.trace() / m as f64);
        gram += DMatrix::identity(m, m) * rho;
        // Project only m accumulated residual columns. Never form P or T.
        let radial = s.transpose() * &residual;
        let constrained = &j * &residual;
        residual -= s * radial;
        residual -= b.columns(0, k) * constrained;
        let correction = gram
            .cholesky()
            .context("Invalid local geometry")?
            .solve(&residual.transpose());
        b += correction.transpose();
        Ok((b, deficient))
    }
}
fn combine(seed: &V, r: V, force: f64, mean: f64) -> (V, V, f64) {
    let length = r.norm();
    if length < 1e-8 || force <= 0. || mean <= 0. {
        return (seed.clone(), V::zeros(seed.len()), 0.);
    }
    let net = r / length;
    let angle = (force.min(5.) * mean * length.min(1.)).min(FRAC_PI_2);
    (
        (seed * angle.cos() + &net * angle.sin()).normalize(),
        net,
        angle,
    )
}

#[derive(Serialize, Deserialize)]
struct Snapshot {
    frames: Vec<Arc<ContinuousFrame>>,
    aligner: Option<Arc<ModalityAligner>>,
    owned: Arc<Vec<Owned>>,
    seed: u64,
}
type TangentCache = BTreeMap<(u64, u64, [u64; 3]), (V, Option<String>)>;
struct ScoredRevisionState {
    q: V,
    net: V,
    floor: Option<f64>,
}
struct TargetSession {
    revisions: BTreeMap<u64, Arc<ScoredRevisionState>>,
    snapshot: Snapshot,
    pca: Option<Arc<ContinuousFrame>>,
    seed: V,
    local: Vec<V>,
    mean: f64,
    owned: Cohort,
    tangents: TangentCache,
    solves: usize,
    candidates: VecDeque<(String, Arc<Vector>)>,
    q: V,
    net: V,
    state: TargetStateSummary,
}
fn align(aligner: Option<&ModalityAligner>, v: &Arc<Vector>, kind: MediaKind) -> Arc<Vector> {
    aligner.map_or_else(|| v.clone(), |a| a.apply_vector(v, kind))
}

// Avoid allocating a D-dimensional temporary per catalog item on every
// slider tick. Account for rounding of stored normalized f32 coordinates.
fn projection(axis: &V, vector: &Vector) -> f64 {
    let (dot, squared) =
        axis.iter()
            .zip(&vector.values)
            .fold((0., 0.), |(dot, squared), (x, &v)| {
                let y = f64::from(v);
                (dot + x * y, squared + y * y)
            });
    dot / squared.sqrt()
}

fn distinct(owned: &Cohort, seed: u64) -> Cohort {
    let mut seen = BTreeSet::new();
    let mut result = vec![];
    for (id, v) in owned
        .iter()
        .filter(|(id, _)| *id == seed)
        .chain(owned.iter().filter(|(id, _)| *id != seed))
    {
        let mut hash = DefaultHasher::new();
        for &x in &v.values {
            if x == 0. { 0 } else { x.to_bits() }.hash(&mut hash);
        }
        if seen.insert(hash.finish()) {
            result.push((*id, v.clone()));
        }
    }
    result
}
impl Snapshot {
    fn pin(
        mut frame: CachedEmbeddingFrame,
        seed: u64,
        switch: bool,
        mut text: impl FnMut(&[String]) -> Result<Vec<Arc<Vector>>>,
    ) -> Result<Self> {
        ensure!(
            eligible(&frame.owned, seed),
            "Select a catalog image with an active image embedding"
        );
        let origin = frame
            .items
            .iter()
            .find(|p| p.item_id == seed)
            .context("Seed outside projection")?
            .continuous_position_cube;
        let mut axes = TargetAxes {
            sampler: frame.sampler,
            titles: frame.axis_descriptions,
            ..Default::default()
        };
        let mut nonlinear = frame
            .manifold_slots
            .map(|slot| slot.is_some() && frame.manifold.is_some());
        let mut rows: [Option<LinearAxis>; 3] = Default::default();
        let mut positions = BTreeMap::new();
        if switch {
            frame.aligner = None;
            axes = TargetAxes {
                sampler: "PCA".into(),
                titles: std::array::from_fn(|i| format!("PC {}", i + 1)),
                ..Default::default()
            };
            nonlinear = [false; 3];
            let space = &frame.owned[0].1.space;
            let vectors: Vec<_> = frame.owned.iter().map(|v| v.1.values.as_slice()).collect();
            let pca = PcaFrame::fit_f32(
                LayoutSpaceId {
                    model_id: space.id.clone(),
                    dim: space.dim,
                },
                &vectors,
            )?;
            rows = std::array::from_fn(|i| {
                pca.component_vector(i).map(|normal| LinearAxis {
                    normal,
                    offset: 0.,
                    factor: pca.scale,
                })
            });
            let coords = pca.project_3d_f32(&vectors)?;
            let center = coords[frame.owned.binary_search_by_key(&seed, |v| v.0).unwrap()];
            for (item, p) in frame.owned.iter().zip(coords) {
                positions.insert(item.0, std::array::from_fn(|i| p[i] - center[i]));
            }
        } else {
            for pole in frame.axis_poles {
                *axes.pole_mut(pole.axis as usize * 2) = pole.negative;
                *axes.pole_mut(pole.axis as usize * 2 + 1) = pole.positive;
            }
            for (i, spec) in frame.axis_specs.iter_mut().enumerate() {
                match spec {
                    AxisInverseSpec::NativeSinglePole { calibration, .. } => {
                        *calibration = frame.image_calibration[i];
                        // Rows missing from the daemon used the cosine fallback.
                        if frame.nonlinear_native.contains(&seed) {
                            nonlinear[i] = true;
                            *spec = AxisInverseSpec::Unset;
                        }
                    }
                    AxisInverseSpec::SearchPlace { prompt, .. } if frame.native_search_active => {
                        axes.z_pos = prompt.clone();
                        nonlinear[i] = true;
                        *spec = AxisInverseSpec::Unset;
                    }
                    _ => {}
                }
            }
            let missing: Vec<_> = frame
                .axis_specs
                .iter()
                .filter_map(|a| a.missing_prompt().map(str::to_owned))
                .collect();
            if !missing.is_empty() {
                for (prompt, v) in missing.iter().zip(text(&missing)?) {
                    ensure!(v.space == frame.space, "Prompt uses a different space");
                    for spec in &mut frame.axis_specs {
                        spec.fill_prompt_vector(prompt, &v)
                    }
                }
            }
            for (i, spec) in frame.axis_specs.iter().enumerate() {
                ensure!(spec.missing_prompt().is_none(), "Missing prompt embedding");
                if let AxisInverseSpec::SearchPlace { prompt, .. } = spec {
                    axes.z_pos = prompt.clone()
                }
                rows[i] = spec.linear();
            }
            for p in frame.items {
                positions.insert(
                    p.item_id,
                    std::array::from_fn(|i| {
                        f64::from(p.continuous_position_cube[i]) - f64::from(origin[i])
                    }),
                );
            }
        }
        let mut neighbors: Vec<_> = positions
            .into_iter()
            .filter(|(id, _)| *id != seed)
            .map(|(id, position)| TargetNeighbor {
                key: id.to_string(),
                position,
            })
            .collect();
        let distance = |p: &TargetNeighbor| dot_f64(&p.position, &p.position);
        neighbors.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
        Ok(Self {
            frames: vec![Arc::new(ContinuousFrame {
                axes,
                rows,
                nonlinear,
                neighbors,
            })],
            aligner: frame.aligner,
            owned: frame.owned,
            seed,
        })
    }
}

impl TargetSession {
    fn new(mut snapshot: Snapshot) -> Result<Self> {
        let aligned = snapshot
            .owned
            .iter()
            .map(|(id, v, k)| (*id, align(snapshot.aligner.as_deref(), v, *k)))
            .collect();
        let owned = distinct(&aligned, snapshot.seed);
        let seed = unit(&owned.first().context("Missing seed")?.1);
        let mut angles: Vec<_> = owned
            .iter()
            .skip(1)
            .map(|(_, v)| projection(&seed, v).clamp(-1., 1.).acos())
            .filter(|&a| a >= 1e-6 && PI - a >= 1e-6)
            .collect();
        angles.sort_by(f64::total_cmp);
        angles.truncate(16);
        let mean = angles.iter().sum::<f64>() / angles.len().max(1) as f64;
        let lookup: BTreeMap<_, _> = owned.iter().map(|(id, v)| (id.to_string(), v)).collect();
        let mut local = vec![];
        Arc::make_mut(&mut snapshot.frames[0])
            .neighbors
            .retain(|n| {
                if local.len() >= 64 {
                    return false;
                }
                let Some(v) = lookup.get(&n.key) else {
                    return false;
                };
                let e = unit(v);
                let a = seed.dot(&e).clamp(-1., 1.).acos();
                if a < 1e-6 || PI - a < 1e-6 {
                    return false;
                }
                local.push(e);
                true
            });
        let recipe = TargetRecipe {
            frames: snapshot.frames.iter().map(|f| f.axes.clone()).collect(),
            force: 1.,
            ..Default::default()
        };
        let mut session = Self {
            revisions: Default::default(),
            pca: None,
            snapshot,
            q: seed.clone(),
            net: V::zeros(seed.len()),
            seed,
            local,
            mean,
            owned,
            tangents: Default::default(),
            solves: 0,
            candidates: Default::default(),
            state: TargetStateSummary {
                recipe,
                ..Default::default()
            },
        };
        session.state.match_floor = session.floor();
        session.remember(&[]);
        Ok(session)
    }
    fn remember(&mut self, leased: &[u64]) {
        self.revisions.insert(
            self.state.target_revision,
            Arc::new(ScoredRevisionState {
                q: self.q.clone(),
                net: self.net.clone(),
                floor: self.state.match_floor,
            }),
        );
        let cutoff = self
            .revisions
            .keys()
            .rev()
            .nth(7)
            .copied()
            .unwrap_or_default();
        self.revisions
            .retain(|rev, _| *rev >= cutoff || leased.contains(rev));
    }
    fn floor(&self) -> Option<f64> {
        let mut scores: Vec<_> = self
            .owned
            .iter()
            .skip(1)
            .map(|(_, v)| projection(&self.q, v).clamp(-1., 1.))
            .collect();
        (scores.len() >= 16).then(|| *scores.select_nth_unstable_by(15, |a, b| b.total_cmp(a)).1)
    }
    fn info(&self, id: String) -> TargetSessionInfo {
        let frame = self.snapshot.frames.last().unwrap();
        TargetSessionInfo {
            target_id: id,
            frame_revision: self.snapshot.frames.len() as u64,
            target_revision: self.state.target_revision,
            axes: frame.axes.clone(),
            mean_neighbor_angle: self.mean,
            space_label: self.owned[0].1.space.id.clone(),
            switch_to_image_space: None,
            neighbors: frame.neighbors.clone(),
            recipe: self.state.recipe.clone(),
        }
    }
    fn update(
        &mut self,
        mut axes: TargetAxes,
        mut text: impl FnMut(&[String]) -> Result<Vec<Arc<Vector>>>,
    ) -> Result<()> {
        ensure!(
            self.snapshot.frames.len() < 64,
            "Reopen the target to edit more frames"
        );
        let base = if axes.sampler == self.snapshot.frames[0].axes.sampler {
            &self.snapshot.frames[0]
        } else {
            ensure!(axes.sampler == "PCA", "Choose PCA or the pinned sampler");
            if self.pca.is_none() {
                let mut frame = (*self.snapshot.frames[0]).clone();
                let space = &self.owned[0].1.space;
                let items: Vec<_> = self
                    .owned
                    .iter()
                    .map(|(_, v)| v.values.as_slice())
                    .collect();
                let pca = PcaFrame::fit_f32(
                    LayoutSpaceId {
                        model_id: space.id.clone(),
                        dim: space.dim,
                    },
                    &items,
                )?;
                frame.nonlinear = [false; 3];
                frame.axes = TargetAxes {
                    sampler: "PCA".into(),
                    titles: std::array::from_fn(|i| format!("PC {}", i + 1)),
                    ..Default::default()
                };
                for i in 0..3 {
                    frame.rows[i] = pca.component_vector(i).map(|normal| LinearAxis {
                        normal,
                        offset: 0.,
                        factor: pca.scale,
                    });
                    let normal = frame.rows[i]
                        .as_ref()
                        .map(|row| V::from_column_slice(&row.normal) * row.factor);
                    for (p, e) in frame.neighbors.iter_mut().zip(&self.local) {
                        p.position[i] = normal.as_ref().map_or(0., |n| n.dot(&(e - &self.seed)));
                    }
                }
                self.pca = Some(Arc::new(frame));
            }
            self.pca.as_ref().unwrap()
        };
        let mut frame = (**base).clone();
        axes.titles = frame.axes.titles.clone();
        let mut prompts = BTreeSet::new();
        for (i, pole) in axes.poles().into_iter().enumerate() {
            ensure!(pole.len() <= 1024, "Pole too long");
            if !pole.trim().is_empty()
                && axes.poles()[i / 2 * 2..i / 2 * 2 + 2]
                    != frame.axes.poles()[i / 2 * 2..i / 2 * 2 + 2]
            {
                prompts.insert(pole.to_owned());
            }
        }
        let prompts: Vec<_> = prompts.into_iter().collect();
        let vectors = if prompts.is_empty() {
            vec![]
        } else {
            text(&prompts)?
        };
        ensure!(
            vectors.len() == prompts.len()
                && vectors.iter().all(|v| v.space == self.owned[0].1.space),
            "Text unavailable in this image space"
        );
        let vectors: BTreeMap<_, _> = prompts.into_iter().zip(vectors).collect();
        for i in 0..3 {
            let [neg, pos] = [axes.poles()[2 * i], axes.poles()[2 * i + 1]];
            if [neg, pos] == frame.axes.poles()[2 * i..2 * i + 2] {
                continue;
            }
            let mut normal = V::zeros(self.seed.len());
            if let Some(v) = vectors.get(pos) {
                normal += unit(v)
            }
            if let Some(v) = vectors.get(neg) {
                normal -= unit(v)
            }
            let values: Vec<_> = self
                .owned
                .iter()
                .map(|(_, v)| projection(&normal, v))
                .collect();
            let calibration = AxisCalibration::centered(&values);
            let gain = calibration.gain(1.);
            frame.nonlinear[i] = false;
            frame.rows[i] = (normal.norm() * gain > 1e-12).then(|| LinearAxis {
                normal: normal.as_slice().to_vec(),
                offset: calibration.mean,
                factor: gain,
            });
            normal *= gain;
            for (p, e) in frame.neighbors.iter_mut().zip(&self.local) {
                p.position[i] = normal.dot(&(e - &self.seed));
            }
            axes.titles[i] = format!("{neg} → {pos}");
        }
        frame.axes = axes.clone();
        self.snapshot.frames.push(Arc::new(frame));
        self.state.recipe.frames.push(axes);
        Ok(())
    }

    fn set(&mut self, mut req: TargetSet) -> Result<TargetStateSummary> {
        ensure!(
            req.force.is_finite() && req.directions.len() <= 64,
            "Invalid force or direction count"
        );
        req.force = req.force.clamp(0., 5.);
        let mut ids = BTreeSet::new();
        for d in &mut req.directions {
            ensure!(
                ids.insert(d.id)
                    && d.weight.is_finite()
                    && d.direction_xyz
                        .iter()
                        .all(|x| x.is_finite() && x.abs() <= 1e10)
                    && d.frame_revision > 0
                    && d.frame_revision <= self.snapshot.frames.len() as u64,
                "Invalid direction or frame"
            );
            d.weight = d.weight.clamp(0., 1.);
        }
        if req.revision == self.state.target_revision {
            ensure!(
                req.directions == self.state.recipe.directions
                    && req.force == self.state.recipe.force,
                "Conflicting target revision"
            );
            return Ok(self.state.clone());
        }
        ensure!(
            req.revision > self.state.target_revision,
            "Stale target revision"
        );
        let mut r = V::zeros(self.seed.len());
        let mut statuses = vec![];
        let mut used = BTreeSet::new();
        for spec in &req.directions {
            let frame = &self.snapshot.frames[spec.frame_revision as usize - 1];
            let active = frame.active();
            let mut d =
                V::from_iterator(active.len(), active.iter().map(|&i| spec.direction_xyz[i]));
            if d.norm() > 0. {
                d.normalize_mut();
            }
            let mut xyz = [0; 3];
            for (&i, &x) in active.iter().zip(d.iter()) {
                if x != 0. {
                    xyz[i] = x.to_bits();
                }
            }
            let key = (spec.id, spec.frame_revision, xyz);
            used.insert(key);
            if let std::collections::btree_map::Entry::Vacant(entry) = self.tangents.entry(key) {
                let (t, warning) = if d.norm() == 0. {
                    (
                        V::zeros(self.seed.len()),
                        Some("No active direction".into()),
                    )
                } else {
                    self.solves += 1;
                    let (b, deficient) = frame.inverse(&self.seed, &self.local)?;
                    let u = b * &d;
                    let t = &u - &self.seed * self.seed.dot(&u);
                    if t.norm() < 1e-10 {
                        (V::zeros(t.len()), Some("Degenerate direction".into()))
                    } else {
                        let outside = !frame.neighbors.iter().any(|n| {
                            active
                                .iter()
                                .zip(d.iter())
                                .map(|(&i, x)| n.position[i] * x)
                                .sum::<f64>()
                                > 0.
                        });
                        (
                            t.normalize(),
                            if deficient {
                                Some("Dependent axes".into())
                            } else if outside {
                                Some("Outside neighborhood".into())
                            } else {
                                None
                            },
                        )
                    }
                };
                entry.insert((t, warning));
            }
            let (t, warning) = &self.tangents[&key];
            r += t * spec.weight;
            statuses.push(DirectionStatus {
                id: spec.id,
                warning: warning.clone(),
            });
        }
        self.tangents.retain(|key, _| used.contains(key));
        let angle;
        (self.q, self.net, angle) = combine(&self.seed, r, req.force, self.mean);
        self.state = TargetStateSummary {
            target_revision: req.revision,
            effective_angle_rad: angle,
            effective_force: if self.mean > 0. {
                angle / self.mean
            } else {
                0.
            },
            match_floor: self.floor(),
            statuses,
            recipe: TargetRecipe {
                frames: self.state.recipe.frames.clone(),
                directions: req.directions,
                force: req.force,
                revision: req.revision,
            },
        };
        self.remember(&req.leased_revisions);
        Ok(self.state.clone())
    }
    fn score(
        &mut self,
        req: TargetScore,
        mut infer: impl FnMut(&[String]) -> Result<crate::client::Rows>,
    ) -> Result<Vec<CandidateScore>> {
        let revision = self
            .revisions
            .get(&req.target_revision)
            .context("Stale target revision")?;
        let mut scores = vec![];
        for batch in req.candidates.chunks(8) {
            let mut missing = BTreeMap::new();
            // Touch batch hits first so inserting misses cannot evict a later hit.
            for input in batch {
                if let Some(i) = self
                    .candidates
                    .iter()
                    .position(|(id, _)| id == &input.digest)
                {
                    let hit = self.candidates.remove(i).unwrap();
                    self.candidates.push_back(hit);
                }
            }
            for input in batch {
                if !self.candidates.iter().any(|(id, _)| id == &input.digest) {
                    missing
                        .entry(input.digest.clone())
                        .or_insert(input.staged_path.clone());
                }
            }
            let mut rows = if missing.is_empty() {
                BTreeMap::new()
            } else {
                infer(&missing.values().cloned().collect::<Vec<_>>())?
            };
            // No daemon connection or bulk permit is held during catalog comparisons.
            for input in batch {
                let raw = if let Some(i) = self
                    .candidates
                    .iter()
                    .position(|(id, _)| id == &input.digest)
                {
                    self.candidates.remove(i).unwrap().1
                } else {
                    let path = missing.get(&input.digest).context("Missing staged image")?;
                    let Some(Row::Ready(v)) = rows.remove(path) else {
                        anyhow::bail!("Image encoder returned no vector")
                    };
                    ensure!(
                        v.space == self.owned[0].1.space && !v.is_zero(),
                        "Image encoder changed space"
                    );
                    v
                };
                self.candidates
                    .push_back((input.digest.clone(), raw.clone()));
                if self.candidates.len() > 500 {
                    self.candidates.pop_front();
                }
                let duplicate = self
                    .snapshot
                    .owned
                    .iter()
                    .filter_map(|(id, v, _)| {
                        let cosine = f64::from(raw.cosine(v)?);
                        (cosine >= 0.995).then_some((cosine, id))
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                let e = unit(&align(
                    self.snapshot.aligner.as_deref(),
                    &raw,
                    MediaKind::Image,
                ));
                let score = e.dot(&revision.q).clamp(-1., 1.);
                let seed_match = e.dot(&self.seed).clamp(-1., 1.);
                scores.push(CandidateScore {
                    target: TargetRunRef {
                        target_id: req.target_id.clone(),
                        revision: req.target_revision,
                    },
                    digest: input.digest.clone(),
                    match_score: score,
                    seed_match,
                    delta: score - seed_match,
                    movement: e.dot(&revision.net),
                    target_drift: score.acos(),
                    match_floor: revision.floor,
                    near_duplicate_cosine: duplicate.map(|x| x.0),
                    duplicate_key: duplicate.map(|x| x.1.to_string()),
                });
            }
        }
        Ok(scores)
    }
}

#[derive(Default)]
pub(crate) struct Targets(Mutex<BTreeMap<String, Arc<Mutex<TargetSession>>>>);
impl Targets {
    fn get(&self, id: &str) -> Result<Arc<Mutex<TargetSession>>> {
        self.0
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .context("Unknown target handle")
    }
}
#[path = "target_snapshot.rs"]
mod snapshot;
pub(crate) use snapshot::sweep;
pub use snapshot::TargetOwner;

impl SemanticTargetHandler for Embeddings {
    fn target_open(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        p: TargetOpenParams,
    ) -> Result<TargetSessionInfo> {
        let runtime = self.runtime();
        let scope = Scope {
            cancel,
            superseded: None,
        };
        let text = |prompts: &[String]| runtime.daemon.text(ctx, &scope, prompts, "");
        let path = snapshot::path(ctx.data_dir(), &p.target_id);
        let replay = p.replay.is_some();
        let target = if let Some(recipe) = p.replay {
            let mut snapshot = Snapshot::load(&path)?;
            ensure!(snapshot.seed == p.item_id, "Wrong seed");
            // A worker may have persisted a new frame just before losing the
            // reply. Only the prefix acknowledged by the host is committed.
            snapshot.frames.truncate(recipe.frames.len());
            ensure!(
                !snapshot.frames.is_empty()
                    && snapshot.frames.iter().map(|f| &f.axes).eq(&recipe.frames),
                "Mismatched frame history"
            );
            let expected = snapshot.frames[0].neighbors.len();
            let mut session = TargetSession::new(snapshot)?;
            ensure!(session.local.len() == expected, "Invalid neighborhood");
            let leased_revisions: Vec<_> = p.leased.iter().map(|r| r.revision).collect();
            for r in p.leased.into_iter().chain([recipe]) {
                ensure!(
                    !r.frames.is_empty()
                        && session.state.recipe.frames.starts_with(&r.frames)
                        && r.directions
                            .iter()
                            .all(|d| d.frame_revision <= r.frames.len() as u64),
                    "Invalid replay recipe"
                );
                session.set(TargetSet {
                    revision: r.revision,
                    directions: r.directions,
                    force: r.force,
                    leased_revisions: leased_revisions.clone(),
                    ..Default::default()
                })?;
            }
            session
        } else {
            let frame = lock_cancellable(&runtime.layout, || cancel.check())?.lookup_frame(
                p.session,
                &p.frame_id,
                p.projection_seq,
            )?;
            let image = runtime
                .daemon
                .offer()
                .image_space()
                .context("Image encoder unavailable")?;
            let switch = frame.space != image || frame.mix.is_some();
            if switch && p.request.space.is_none() {
                return Ok(TargetSessionInfo {
                    switch_to_image_space: Some(image.id),
                    space_label: frame.space.id,
                    ..Default::default()
                });
            }
            ensure!(
                p.request.space.is_none_or(|s| s == image.id),
                "Image encoder changed"
            );
            TargetSession::new(Snapshot::pin(frame, p.item_id, switch, text)?)?
        };
        cancel.check()?;
        let info = target.info(p.target_id.clone());
        let mut sessions = runtime.targets.0.lock().unwrap();
        ensure!(
            sessions.contains_key(&p.target_id) || sessions.len() < 8,
            "Close another target before starting a new one"
        );
        if !replay {
            target.snapshot.save(&path)?;
        }
        sessions.insert(p.target_id, Arc::new(Mutex::new(target)));
        Ok(info)
    }
    fn target_update_axes(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        p: TargetUpdateAxes,
    ) -> Result<TargetSessionInfo> {
        let runtime = self.runtime();
        let handle = runtime.targets.get(&p.target_id)?;
        let mut session = lock_cancellable(&handle, || cancel.check())?;
        ensure!(
            session.snapshot.frames.len() as u64 == p.frame_revision,
            "Stale frame revision"
        );
        session.update(p.axes, |prompts| {
            runtime.daemon.text(
                ctx,
                &Scope {
                    cancel,
                    superseded: None,
                },
                prompts,
                "",
            )
        })?;
        let sessions = runtime.targets.0.lock().unwrap();
        ensure!(
            sessions
                .get(&p.target_id)
                .is_some_and(|current| Arc::ptr_eq(&handle, current)),
            "Target closed"
        );
        if let Err(error) = session
            .snapshot
            .save(&snapshot::path(ctx.data_dir(), &p.target_id))
        {
            session.snapshot.frames.pop();
            session.state.recipe.frames.pop();
            return Err(error);
        }
        Ok(session.info(p.target_id))
    }
    fn target_set(
        &self,
        _: &PluginContext,
        cancel: &CancelToken,
        p: TargetSet,
    ) -> Result<TargetStateSummary> {
        let handle = self.runtime().targets.get(&p.target_id)?;
        let mut session = lock_cancellable(&handle, || cancel.check())?;
        session.set(p)
    }
    fn target_score(
        &self,
        _: &PluginContext,
        cancel: &CancelToken,
        p: TargetScore,
    ) -> Result<Vec<CandidateScore>> {
        let runtime = self.runtime();
        let handle = runtime.targets.get(&p.target_id)?;
        let mut session = lock_cancellable(&handle, || cancel.check())?;
        session.score(p, |paths| {
            cancel.check()?;
            runtime.daemon.with_bulk(
                &Scope {
                    cancel,
                    superseded: None,
                },
                |wire| wire.embed_paths(paths, &BTreeMap::new(), &runtime.config.device),
            )
        })
    }
    fn target_close(&self, ctx: &PluginContext, _: &CancelToken, p: TargetClose) -> Result<()> {
        self.runtime()
            .targets
            .0
            .lock()
            .unwrap()
            .remove(&p.target_id);
        let path = snapshot::path(ctx.data_dir(), &p.target_id);
        if path.try_exists()? {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn fixture(d: usize) -> TargetSession {
        let space = Space {
            id: "test".into(),
            dim: d,
        };
        let mut neighbors = vec![];
        let mut owned = vec![];
        for id in 0..=64 {
            let a = id as f64 * 0.71;
            let mut v = vec![0.; d];
            v[0] = 1.;
            if id > 0 {
                v[1] = (0.09 * a.cos()) as f32;
                v[2] = (0.08 * a.sin()) as f32;
                v[3] = (0.06 * (2. * a).sin()) as f32;
                neighbors.push(TargetNeighbor {
                    key: id.to_string(),
                    position: [2. * v[1] as f64, 3. * v[2] as f64, v[3] as f64],
                });
            }
            owned.push((
                id,
                Arc::new(Vector::normalized(space.clone(), v, None).unwrap()),
                MediaKind::Image,
            ));
        }
        let row = |i: usize, gain: f64| {
            let mut row = vec![0.; d];
            row[i] = gain;
            Some(LinearAxis {
                normal: row,
                offset: 0.,
                factor: 1.,
            })
        };
        TargetSession::new(Snapshot {
            seed: 0,
            owned: Arc::new(owned),
            aligner: None,
            frames: vec![Arc::new(ContinuousFrame {
                axes: TargetAxes {
                    sampler: "UMAP".into(),
                    ..Default::default()
                },
                rows: [row(1, 2.), row(2, 3.), None],
                nonlinear: [false, false, true],
                neighbors,
            })],
        })
        .unwrap()
    }
    fn request(revision: u64) -> TargetSet {
        TargetSet {
            revision,
            force: 1.,
            directions: vec![TargetDirectionSpec {
                id: 1,
                frame_revision: 1,
                direction_xyz: [1., 1., 1.],
                weight: 1.,
            }],
            ..Default::default()
        }
    }
    #[test]
    fn inverse_2048_mixed_preserves_linear_constraints_and_recovers_log_map() {
        let mut t = fixture(2048);
        let start = Instant::now();
        let (b, deficient) = t.snapshot.frames[0].inverse(&t.seed, &t.local).unwrap();
        eprintln!(
            "2048D / 64 neighbors / 3 axes inverse: {:?}",
            start.elapsed()
        );
        assert!(!deficient);
        assert_eq!(b.shape(), (2048, 3));
        assert_eq!(t.local.len(), 64);
        for j in 0..3 {
            assert!((2. * b[(1, j)] - f64::from(j == 0)).abs() < 1e-10);
            assert!((3. * b[(2, j)] - f64::from(j == 1)).abs() < 1e-10);
        }
        assert!((b[(3, 2)] - 1.).abs() < 0.02);
        t.set(request(1)).unwrap();
        assert!(t.seed.dot(&t.net).abs() < 1e-10);
        assert!((t.net.norm() - 1.).abs() < 1e-10);
        assert!((t.q.norm() - 1.).abs() < 1e-10);
        assert!(t.state.match_floor.is_some());
    }
    #[test]
    fn pure_manifold_and_singular_axes_remain_tangent() {
        let mut session = fixture(8);
        let mut frame = (*session.snapshot.frames[0]).clone();
        frame.rows = Default::default();
        frame.nonlinear = [true; 3];
        session.snapshot.frames.push(Arc::new(frame.clone()));
        let mut set = request(1);
        set.directions[0].frame_revision = 2;
        session.set(set).unwrap();
        assert!(session.seed.dot(&session.net).abs() < 1e-10);
        assert!((session.net.norm() - 1.).abs() < 1e-10);
        frame.rows[0] = session.snapshot.frames[0].rows[0].clone();
        frame.rows[1] = frame.rows[0].clone();
        session.snapshot.frames.push(Arc::new(frame));
        let mut set = request(2);
        set.directions[0].frame_revision = 3;
        let result = session.set(set).unwrap();
        assert_eq!(
            result.statuses[0].warning.as_deref(),
            Some("Dependent axes")
        );
        assert!(session.seed.dot(&session.net).abs() < 1e-10);
        let mut zero = request(3);
        zero.directions[0].direction_xyz = [0.; 3];
        assert_eq!(session.set(zero).unwrap().effective_angle_rad, 0.);
        assert_eq!(session.seed, session.q);
    }
    #[test]
    fn additive_force_is_monotone_bounded_and_cancels() {
        let s = V::from_vec(vec![1., 0., 0.]);
        let x = V::from_vec(vec![0., 1., 0.]);
        let y = V::from_vec(vec![0., 0., 1.]);
        let mut last = 0.;
        for i in 1..=5 {
            let (q, _, theta) = combine(&s, &x * 0.5, i as f64, 0.4);
            assert!(theta > last && (q.norm() - 1.).abs() < 1e-10);
            last = theta;
        }
        assert_eq!(combine(&s, &x + &y, 1., 0.5).2, 0.5);
        assert_eq!(combine(&s, x.clone(), 5., 1.).2, FRAC_PI_2);
        assert_eq!(combine(&s, &x + (-&x), 5., 1.), (s, V::zeros(3), 0.));
    }
    #[test]
    fn target_revisions_pin_frames_cache_directions_and_replay() {
        let mut t = fixture(8);
        let a = t.set(request(1)).unwrap();
        let net = t.net.clone();
        assert_eq!(t.set(request(1)).unwrap(), a);
        let mut axes = t.snapshot.frames[0].axes.clone();
        axes.x_pos = "pole".into();
        let vector = t.owned[1].1.clone();
        t.update(axes, |_| Ok(vec![vector.clone()])).unwrap();
        assert_ne!(t.snapshot.frames[0].axes, t.snapshot.frames[1].axes);
        t.update(
            TargetAxes {
                sampler: "PCA".into(),
                ..Default::default()
            },
            |_| panic!(),
        )
        .unwrap();
        assert!(!t.snapshot.frames[2].nonlinear[2]);
        assert!(t.snapshot.frames[0].nonlinear[2]);
        let mut edit = request(2);
        edit.force = 2.;
        edit.directions[0].weight = 0.5;
        t.set(edit).unwrap();
        assert_eq!(t.solves, 1);
        assert_eq!(t.net, net);
        assert!(t.set(request(1)).is_err());
        let bytes = postcard::to_stdvec(&t.snapshot).unwrap();
        let mut replay = TargetSession::new(postcard::from_bytes(&bytes).unwrap()).unwrap();
        replay.set(request(1)).unwrap();
        assert_eq!(t.q, replay.q);
    }
    #[test]
    fn leased_revision_survives_edits_then_expires() {
        let mut t = fixture(8);
        t.set(request(1)).unwrap();
        let candidate = t.owned[1].1.clone();
        let score = TargetScore {
            target_id: "t".into(),
            target_revision: 1,
            candidates: vec![ScoreCandidateInput {
                digest: "image".into(),
                staged_path: "p".into(),
            }],
        };
        let original = t
            .score(score.clone(), |_| {
                Ok(BTreeMap::from([(
                    "p".into(),
                    Row::Ready(candidate.clone()),
                )]))
            })
            .unwrap();
        for rev in 2..20 {
            let mut edit = request(rev);
            edit.force = 0.;
            edit.leased_revisions = vec![1];
            t.set(edit).unwrap();
        }
        assert_eq!(t.revisions.len(), 9);
        assert_eq!(original, t.score(score.clone(), |_| panic!()).unwrap());
        t.set(request(20)).unwrap();
        assert_eq!(t.revisions.len(), 8);
        assert!(t.score(score, |_| panic!()).is_err());
    }
    #[test]
    fn pca_toggle_roundtrips_original_poles_without_inference() {
        let mut t = fixture(8);
        let base = TargetAxes {
            sampler: "UMAP".into(),
            x_neg: "dog".into(),
            x_pos: "cat".into(),
            titles: ["dog → cat".into(), String::new(), String::new()],
            ..Default::default()
        };
        Arc::make_mut(&mut t.snapshot.frames[0]).axes = base.clone();
        t.state.recipe.frames[0] = base.clone();
        t.update(
            TargetAxes {
                sampler: "PCA".into(),
                ..Default::default()
            },
            |_| panic!(),
        )
        .unwrap();
        assert_eq!(t.snapshot.frames[1].axes.titles, ["PC 1", "PC 2", "PC 3"]);
        t.update(base.clone(), |_| panic!()).unwrap();
        assert_eq!(t.snapshot.frames[2].axes, base);
        assert_eq!(t.snapshot.frames[0].rows, t.snapshot.frames[2].rows);
    }
    #[test]
    fn scores_are_fenced_batched_and_bounded() {
        let mut t = fixture(8);
        t.set(request(2)).unwrap();
        let candidate = t.owned[0].1.clone();
        let request = |target_revision, n| TargetScore {
            target_id: "t".into(),
            target_revision,
            candidates: (0..n)
                .map(|i| ScoreCandidateInput {
                    digest: i.to_string(),
                    staged_path: format!("{i}.png"),
                })
                .collect(),
        };
        assert!(t.score(request(1, 1), |_| panic!()).is_err());
        let mut batches = 0;
        let scores = t
            .score(request(2, 505), |paths| {
                assert!(paths.len() <= 8);
                batches += 1;
                Ok(paths
                    .iter()
                    .map(|p| (p.clone(), Row::Ready(candidate.clone())))
                    .collect())
            })
            .unwrap();
        assert_eq!(batches, 64);
        assert_eq!(t.candidates.len(), 500);
        assert!(scores.iter().all(
            |s| s.near_duplicate_cosine == Some(1.) && s.duplicate_key.as_deref() == Some("0")
        ));
        let mut hit = request(2, 1);
        hit.candidates[0].digest = "504".into();
        assert_eq!(t.score(hit, |_| panic!()).unwrap()[0], scores[504]);
    }
    #[test]
    fn pinned_frame_survives_more_than_four_live_refits() {
        let (space, cohort, fit) = super::super::tests::make_8d_cohort();
        let controls = Controls::read(&Default::default(), Some(&fit.frame), &Default::default());
        let blank = |_: &str| None;
        let exemplars = Default::default();
        let orthogonal = Default::default();
        let axes = ProjectionAxes::new(
            &controls,
            Some(&fit.frame),
            &blank,
            false,
            None,
            &exemplars,
            &orthogonal,
        );
        let projected = cohort
            .iter()
            .map(|(id, v)| {
                let p = fit
                    .frame
                    .transform_3d(&v.to_f64())
                    .unwrap()
                    .map(|x| x as f32);
                ProjectedEmbeddingItem {
                    item_id: *id,
                    position_cube: [0.; 3],
                    continuous_position_cube: p,
                    layout_vector: v.clone(),
                    raw_vector: v.clone(),
                }
            })
            .collect();
        let mut frame = build_cached_embedding_frame(
            1,
            "pinned".into(),
            1,
            space,
            &controls,
            Some(fit.frame.clone()),
            &axes,
            Default::default(),
            &Default::default(),
            false,
            false,
            &axes.labels,
            &axes.poles,
            projected,
        );
        frame.owned = Arc::new(
            cohort
                .iter()
                .map(|(id, v)| (*id, v.clone(), MediaKind::Image))
                .collect(),
        );
        let mut layout = LayoutState::default();
        layout.insert_frame(frame.clone());
        let mut session = TargetSession::new(
            Snapshot::pin(
                layout.lookup_frame(1, "pinned", 1).unwrap(),
                1,
                false,
                |_| panic!(),
            )
            .unwrap(),
        )
        .unwrap();
        for i in 0..6 {
            frame.frame_id = i.to_string();
            layout.insert_frame(frame.clone());
        }
        assert!(layout.lookup_frame(1, "pinned", 1).is_err());
        session.set(request(1)).unwrap();
        let scores = session
            .score(
                TargetScore {
                    target_id: "t".into(),
                    target_revision: 1,
                    candidates: vec![ScoreCandidateInput {
                        digest: "a".into(),
                        staged_path: "a.png".into(),
                    }],
                },
                |_| {
                    Ok(BTreeMap::from([(
                        "a.png".into(),
                        Row::Ready(cohort[0].1.clone()),
                    )]))
                },
            )
            .unwrap();
        assert_eq!(scores.len(), 1);
        assert!(session.snapshot.frames[0]
            .neighbors
            .iter()
            .any(|n| n.position != [0.; 3]));
    }
    #[test]
    fn native_gain_matches_displayed_finite_difference_and_nonlinear_uses_neighbors() {
        let space = Space {
            id: "image".into(),
            dim: 4,
        };
        let vector = |x: f32| {
            Arc::new(
                Vector::normalized(space.clone(), vec![(1. - x * x).sqrt(), x, 0., 0.], None)
                    .unwrap(),
            )
        };
        let pole = vector(1.);
        let prompts = vec!["pole".to_string()];
        let embeddings = BTreeMap::from([("pole".into(), pole)]);
        let lookup = |s: &str| embeddings.get(s).map(Arc::as_ref);
        let mut controls = Controls::read(&Default::default(), None, &Default::default());
        controls.scale = 1.;
        controls.axes[0] = Axis::Text {
            negative: "pole".into(),
            positive: String::new(),
            exclude: String::new(),
        };
        controls.axes[1] = Axis::Text {
            positive: "pole".into(),
            negative: String::new(),
            exclude: String::new(),
        };
        let examples = Default::default();
        let orthogonal = Default::default();
        let axes = ProjectionAxes::new(
            &controls,
            None,
            &lookup,
            false,
            Some(&prompts),
            &examples,
            &orthogonal,
        );
        let calibration = std::array::from_fn(|_| ModalityCalibration {
            global: AxisCalibration {
                mean: 0.5,
                extent: 0.4,
            },
            per_kind: BTreeMap::from([(
                MediaKind::Image,
                AxisCalibration {
                    mean: 0.5,
                    extent: 0.1,
                },
            )]),
        });
        let live = |x: f32| {
            axes.unit_position(
                &vector(x),
                MediaKind::Image,
                &calibration,
                Some(&[similarity(x)]),
            )
            .unwrap()
        };
        let mut frame = build_cached_embedding_frame(
            1,
            "native".into(),
            1,
            space.clone(),
            &controls,
            None,
            &axes,
            calibration.each_ref().map(|c| c.global),
            &embeddings,
            false,
            false,
            &axes.labels,
            &axes.poles,
            [0., 0.125]
                .into_iter()
                .enumerate()
                .map(|(id, x)| ProjectedEmbeddingItem {
                    item_id: id as u64,
                    position_cube: [0.; 3],
                    continuous_position_cube: live(x).map(|v| v as f32),
                    layout_vector: vector(x),
                    raw_vector: vector(x),
                })
                .collect(),
        );
        let native = |cosine| {
            Some(NativePoles {
                space: space.clone(),
                rows: BTreeMap::from([(0, vec![0.5])]),
                missing_rows: 1,
                cosine,
            })
        };
        frame.cache_native_geometry(&calibration, native(true));
        frame.owned = Arc::new(vec![
            (0, vector(0.), MediaKind::Image),
            (1, vector(0.125), MediaKind::Image),
        ]);
        let pin = |frame| {
            TargetSession::new(Snapshot::pin(frame, 0, false, |_| panic!()).unwrap()).unwrap()
        };
        let linear = pin(frame.clone());
        let h = 1. / 1024.;
        for i in 0..2 {
            let derivative = (live(h)[i] - live(-h)[i]) / (2. * f64::from(h));
            assert_eq!(derivative, [-60., 60.][i]);
            let row = linear.snapshot.frames[0].rows[i].as_ref().unwrap();
            assert!((row.normal[1] * row.factor - derivative).abs() < 1e-9);
        }
        frame.cache_native_geometry(&calibration, native(false));
        let nonlinear = pin(frame);
        let f = &nonlinear.snapshot.frames[0];
        assert!(f.rows[..2].iter().all(Option::is_none));
        assert_eq!(f.active(), vec![0, 1]);
        let (b, _) = f.inverse(&nonlinear.seed, &nonlinear.local).unwrap();
        assert!(b.norm() > 0.);
    }
    #[test]
    fn eligibility_excludes_markers_missing_and_video() {
        let t = fixture(8);
        let mut owned = (*t.snapshot.owned).clone();
        owned[1].2 = MediaKind::Video;
        assert!(eligible(&owned, 0));
        assert!(!eligible(&owned, 1));
        assert!(!eligible(&owned, 100));
        assert!(!marker([0.; 3], &Default::default()).semantic_target_eligible);
    }
}
