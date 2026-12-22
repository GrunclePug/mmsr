//! Frozen sampler inputs, keyed bases, and asynchronous target fits.
use super::*;
use crate::client::{Daemon, ManifoldReply};
use crate::manifold::{barycentric, cohort_digest, ManifoldKey};
use std::sync::atomic::AtomicU64;

#[derive(Clone, Default, Serialize, Deserialize)]
pub(crate) struct PinnedCatalog {
    pub catalog: String,
    pub paths: BTreeMap<u64, String>,
    pub align_modalities: bool,
    pub manifold_project: bool,
    pub manifold_2d: bool,
}

#[derive(Default, Serialize, Deserialize)]
pub(super) struct FrozenCohort {
    pub catalog: PinnedCatalog,
    pub ids: Vec<u64>,
    pub digest: [u8; 32],
}

pub(super) fn bounded_ids<'a>(
    vectors: impl ExactSizeIterator<Item = (u64, &'a Arc<Vector>)>,
    seed: &V,
    id: u64,
    neighbors: &[TargetNeighbor],
) -> Vec<u64> {
    if vectors.len() <= TARGET_COHORT_LIMIT {
        return vectors.map(|(id, _)| id).collect();
    }
    let required: BTreeSet<_> = neighbors
        .iter()
        .map(|n| n.key.parse::<u64>().unwrap())
        .chain([id])
        .collect();
    let mut remaining: Vec<_> = vectors
        .filter(|(id, _)| !required.contains(id))
        .map(|(id, v)| (projection(seed, v).clamp(-1., 1.).acos(), id))
        .collect();
    let take = TARGET_COHORT_LIMIT - required.len();
    remaining.select_nth_unstable_by(take, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut ids: Vec<_> = required
        .into_iter()
        .chain(remaining[..take].iter().map(|p| p.1))
        .collect();
    ids.sort_unstable();
    ids
}

pub(super) fn base_key(axes: &TargetAxes) -> BaseKey {
    let mask = axes
        .poles()
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .fold(0, |m, (i, p)| {
            if p.iter().all(|s| s.trim().is_empty()) {
                m | (1 << i)
            } else {
                m
            }
        });
    (axes.sampler.clone(), mask)
}

fn sampler(value: &str) -> Result<Sampler> {
    Sampler::ALL
        .into_iter()
        .find(|s| s.label() == value)
        .context("Unknown target sampler")
}

fn blanks(mask: u8) -> impl Iterator<Item = usize> {
    (0..3).filter(move |i| mask & (1 << i) != 0)
}

impl Snapshot {
    pub(super) fn item(&self, id: u64) -> &Owned {
        &self.owned[self.owned.binary_search_by_key(&id, |v| v.0).unwrap()]
    }

    pub(super) fn pca_digest(&self) -> [u8; 32] {
        cohort_digest(self.cohort.ids.iter().map(|&id| {
            let (_, v, k) = self.item(id);
            (id, None, v.as_ref(), *k)
        }))
    }

    pub(super) fn digest(&self) -> [u8; 32] {
        cohort_digest(self.cohort.ids.iter().map(|&id| {
            let (_, v, k) = self.item(id);
            (
                id,
                self.cohort.catalog.paths.get(&id).map(String::as_str),
                v.as_ref(),
                *k,
            )
        }))
    }

    pub(super) fn freeze(&mut self, aligned: &Cohort, seed: &V) -> Result<()> {
        let ids = bounded_ids(
            aligned.iter().map(|(id, v)| (*id, v)),
            seed,
            self.seed,
            &self.frames[0].neighbors,
        );
        let cohort = Arc::get_mut(&mut self.cohort).context("Shared uninitialized cohort")?;
        cohort
            .catalog
            .paths
            .retain(|id, _| ids.binary_search(id).is_ok());
        cohort.ids = ids;
        let digest = self.digest();
        Arc::get_mut(&mut self.cohort).unwrap().digest = digest;
        Ok(())
    }

    fn empty_base(&self, key: &BaseKey) -> ContinuousFrame {
        let mut neighbors = self.frames[0].neighbors.clone();
        for n in &mut neighbors {
            n.position = [0.; 3];
        }
        ContinuousFrame {
            base_key: Some(key.clone()),
            axes: TargetAxes {
                sampler: key.0.clone(),
                ..Default::default()
            },
            rows: Default::default(),
            nonlinear: [false; 3],
            neighbors,
        }
    }

    // Fully specified axes need no fitted components, even without a daemon.
    pub(super) fn cache_prompt_bases(&mut self) {
        for sampler in Sampler::ALL {
            let key = (sampler.label().to_owned(), 0);
            if !self.bases.contains_key(&key) {
                self.bases
                    .insert(key.clone(), Arc::new(self.empty_base(&key)));
            }
        }
    }

    fn manifold_key(&self, sampler: Sampler, mask: u8, supports_2d: bool) -> ManifoldKey {
        ManifoldKey {
            catalog: self.cohort.catalog.catalog.clone(),
            space: self.owned[0].1.space.id.clone(),
            method: sampler
                .method(mask.count_ones() as usize, supports_2d)
                .unwrap(),
            params: sampler.target_params(self.cohort.ids.len()).to_string(),
            align_modalities: self.cohort.catalog.align_modalities,
        }
    }

    fn manifold_base(
        &self,
        key: &BaseKey,
        mut position: impl FnMut(u64) -> Result<[f64; 3]>,
    ) -> Result<ContinuousFrame> {
        let mut frame = self.empty_base(key);
        let origin = position(self.seed)?;
        for (component, slot) in blanks(key.1).enumerate() {
            frame.nonlinear[slot] = true;
            frame.axes.titles[slot] = format!("{} {}", key.0, component + 1);
        }
        for neighbor in &mut frame.neighbors {
            let coords = position(neighbor.key.parse()?)?;
            for (component, slot) in blanks(key.1).enumerate() {
                let offset = coords[component] - origin[component];
                ensure!(offset.abs() <= 1e30, "Invalid manifold coordinates");
                neighbor.position[slot] = offset;
            }
        }
        Ok(frame)
    }

    fn resolve_reply(&self, key: &BaseKey, reply: ManifoldReply) -> Result<ContinuousFrame> {
        let paths = &self.cohort.catalog.paths;
        let mut returned: BTreeMap<_, _> = reply.paths.into_iter().zip(reply.coords).collect();
        // Only indexed, pinned paths count as anchors. Keep id order for cosine ties.
        // Prefer the seed when more than one catalog item shares a file.
        let seed_path = paths.get(&self.seed).context("No pinned seed path")?;
        let anchors: BTreeMap<_, _> = std::iter::once((&self.seed, seed_path))
            .chain(paths.iter().filter(|(id, _)| **id != self.seed))
            .filter_map(|(&id, path)| {
                let coords = returned.remove(path)?.map(f64::from);
                let (_, v, k) = self.item(id);
                Some((id, (align(self.aligner.as_deref(), v, *k), coords)))
            })
            .collect();
        ensure!(anchors.contains_key(&self.seed), "The seed is not indexed");
        ensure!(
            anchors.len() >= sampler(&key.0)?.min_items(),
            "Only {} fitted anchors remain",
            anchors.len()
        );
        self.manifold_base(key, |id| {
            if let Some((_, coords)) = anchors.get(&id) {
                return Ok(*coords);
            }
            let (_, v, k) = self.item(id);
            let v = align(self.aligner.as_deref(), v, *k);
            barycentric(
                &v.values,
                anchors.values().map(|(v, p)| (v.values.as_slice(), *p)),
            )
            .context("No fitted anchors")
        })
    }

    pub(super) fn pca_base(&self, key: &BaseKey, seed: &V, local: &[V]) -> Result<ContinuousFrame> {
        let mut frame = self.empty_base(key);
        let space = &self.owned[0].1.space;
        let items: Vec<_> = self
            .cohort
            .ids
            .iter()
            .map(|&id| {
                let (_, v, k) = self.item(id);
                align(self.aligner.as_deref(), v, *k)
            })
            .collect();
        let vectors: Vec<_> = items.iter().map(|v| v.values.as_slice()).collect();
        let pca = PcaFrame::fit_f32(
            LayoutSpaceId {
                model_id: space.id.clone(),
                dim: space.dim,
            },
            &vectors,
        )?;
        for (component, i) in blanks(key.1).enumerate() {
            frame.axes.titles[i] = format!("PC {}", component + 1);
            if let Some(normal) = pca.component_vector(component) {
                let row = V::from_column_slice(&normal) * pca.scale;
                frame.rows[i] = Some(LinearAxis {
                    normal,
                    offset: 0.,
                    factor: pca.scale,
                });
                for (p, e) in frame.neighbors.iter_mut().zip(local) {
                    p.position[i] = row.dot(&(e - seed));
                }
            }
        }
        Ok(frame)
    }

    fn manifold_fit(
        &self,
        daemon: &Daemon,
        cancel: &CancelToken,
        key: &BaseKey,
        supports_2d: bool,
    ) -> Result<ContinuousFrame> {
        let sampler = sampler(&key.0)?;
        let method = self.manifold_key(sampler, key.1, supports_2d);
        let paths: Vec<_> = self
            .cohort
            .catalog
            .paths
            .values()
            .map(String::as_str)
            .collect();
        let params = sampler.target_params(self.cohort.ids.len());
        // Protocol v2 fixes the random seed and rejects a random_state parameter.
        let reply = daemon.project_manifold(
            &Scope {
                cancel,
                superseded: None,
            },
            &paths,
            &SpaceMix::single(&self.owned[0].1.space),
            method.method,
            &params,
            false,
            method.align_modalities,
        )?;
        self.resolve_reply(key, reply)
    }
}

pub(super) struct PendingFit {
    progress: FitProgress,
    started: Instant,
    cancel: CancelToken,
    // A worker may finish before the viewer has accepted a new frame.
    result: Option<Result<ContinuousFrame>>,
}

impl Drop for PendingFit {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

impl PendingFit {
    pub(super) fn progress(&self) -> FitProgress {
        FitProgress {
            elapsed_ms: self.started.elapsed().as_millis() as u64,
            ..self.progress.clone()
        }
    }
}

impl TargetSession {
    fn state_for(&self, sampler: Sampler, mask: u8) -> SamplerState {
        let cohort = &self.snapshot.cohort;
        if self
            .snapshot
            .bases
            .contains_key(&(sampler.label().into(), mask))
        {
            return SamplerState::Ready;
        }
        if sampler == Sampler::Pca {
            return SamplerState::NeedsFit;
        }
        let min = sampler.min_items();
        let reason = if cohort.ids.len() < min {
            format!("Needs at least {min} images")
        } else if !self.capabilities.manifold_project {
            "This daemon cannot fit layouts".into()
        } else if !cohort.catalog.paths.contains_key(&self.snapshot.seed) {
            "No pinned path for the seed".into()
        } else if cohort.catalog.paths.len() < min {
            format!("Needs at least {min} indexed paths")
        } else {
            return SamplerState::NeedsFit;
        };
        SamplerState::Unavailable { reason }
    }

    pub(super) fn samplers(&self, fit: Option<&FitProgress>) -> Vec<SamplerOption> {
        let mask = base_key(&self.snapshot.frames.last().unwrap().axes).1;
        Sampler::ALL
            .into_iter()
            .map(|s| {
                let value = s.label().to_owned();
                let state = match fit.filter(|f| f.sampler == value) {
                    Some(f) => SamplerState::Fitting {
                        fit_id: f.fit_id.clone(),
                        elapsed_ms: f.elapsed_ms,
                    },
                    None => self.state_for(s, mask),
                };
                SamplerOption {
                    label: value.clone(),
                    value,
                    state,
                }
            })
            .collect()
    }

    pub(super) fn reuse_catalog(&mut self, layouts: &Manifolds) -> Result<()> {
        let snapshot = &mut self.snapshot;
        let cohort = &snapshot.cohort;
        if cohort.catalog.paths.len() != cohort.ids.len() {
            return Ok(());
        }
        for sampler in Sampler::ALL.into_iter().filter(|s| *s != Sampler::Pca) {
            for mask in 1..=7 {
                let key = (sampler.label().to_owned(), mask);
                if snapshot.bases.contains_key(&key) {
                    continue;
                }
                let method = snapshot.manifold_key(sampler, mask, self.capabilities.manifold_2d);
                if let Some(fit) = layouts.exact(&method, cohort.ids.len(), cohort.digest) {
                    let frame = snapshot.manifold_base(&key, |id| {
                        fit.fitted(&cohort.catalog.paths[&id], &snapshot.item(id).1)
                            .context("Catalog fit changed")
                    })?;
                    snapshot.bases.insert(key, Arc::new(frame));
                }
            }
        }
        Ok(())
    }

    pub(super) fn ready_base(&mut self, key: &BaseKey) -> Result<Option<Arc<ContinuousFrame>>> {
        let sampler = sampler(&key.0)?;
        if key.1 == 0 {
            self.snapshot.cache_prompt_bases();
        }
        if let SamplerState::Unavailable { reason } = self.state_for(sampler, key.1) {
            anyhow::bail!("{reason}");
        }
        Ok(self.snapshot.bases.get(key).cloned())
    }
}

type FitResult = Result<(Arc<ContinuousFrame>, Result<ContinuousFrame>)>;

impl TargetSession {
    pub(super) fn supersede(&mut self, revision: u64, axes: &TargetAxes) -> Result<bool> {
        ensure!(
            self.snapshot.frames.len() as u64 == revision,
            "Stale frame revision"
        );
        ensure!(
            axes.poles().iter().all(|pole| pole.len() <= 1024),
            "Pole too long"
        );
        self.completed = None;
        let accepted = &self.snapshot.frames.last().unwrap().axes;
        Ok(self.pending.take().is_some()
            && axes.sampler == accepted.sampler
            && axes.poles() == accepted.poles())
    }

    pub(super) fn sync_cancelled(&mut self, handle: &TargetHandle) {
        if handle
            .fit_cancelled
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            self.pending = None;
            self.completed = None;
        }
    }

    /// Fits a basis for `axes` in the background, unless `base` is one, and
    /// reads the vectors of their poles.
    pub(super) fn start_fit(
        &mut self,
        handle: &Arc<TargetHandle>,
        runtime: &Runtime,
        ctx: &PluginContext,
        axes: TargetAxes,
        base: Option<Arc<ContinuousFrame>>,
    ) -> Result<()> {
        static NEXT_FIT: AtomicU64 = AtomicU64::new(1);
        let progress = FitProgress {
            fit_id: format!(
                "{}-{}",
                std::process::id(),
                NEXT_FIT.fetch_add(1, Ordering::Relaxed)
            ),
            sampler: axes.sampler.clone(),
            expected_frame_revision: self.snapshot.frames.len() as u64 + 1,
            elapsed_ms: 0,
        };
        let cancel = CancelToken::default();
        handle
            .fit_cancelled
            .store(false, std::sync::atomic::Ordering::Release);
        *handle.fit_cancel.lock().unwrap() = Some(cancel.clone());
        let pending = PendingFit {
            progress: progress.clone(),
            started: Instant::now(),
            cancel: cancel.clone(),
            result: None,
        };
        let snapshot = self.snapshot.clone();
        let (seed, local, owned) = (self.seed.clone(), self.local.clone(), self.owned.clone());
        let supports_2d = self.capabilities.manifold_2d;
        let daemon = runtime.daemon.clone();
        let handle = Arc::downgrade(handle);
        let ctx = ctx.detached();
        std::thread::Builder::new()
            .name("target-fit".into())
            .spawn(move || {
                let key = base_key(&axes);
                let result = match base {
                    Some(base) => Ok(base),
                    None if key.0 == Sampler::Pca.label() => {
                        snapshot.pca_base(&key, &seed, &local).map(Arc::new)
                    }
                    None => snapshot
                        .manifold_fit(&daemon, &cancel, &key, supports_2d)
                        .map(Arc::new),
                }
                .map(|base| {
                    let frame = Self::resolve(&base, axes, &owned, &seed, &local, |prompts| {
                        daemon.text_in_background(
                            &ctx,
                            &Scope {
                                cancel: &cancel,
                                superseded: None,
                            },
                            prompts,
                        )
                    });
                    (base, frame)
                });
                if let Some(handle) = handle.upgrade() {
                    let mut session = handle.session.lock().unwrap();
                    session.sync_cancelled(&handle);
                    session.complete(&progress, result);
                }
            })?;
        self.pending = Some(pending);
        Ok(())
    }

    fn complete(&mut self, progress: &FitProgress, result: FitResult) {
        let pending = self
            .pending
            .as_mut()
            .filter(|p| p.progress.fit_id == progress.fit_id);
        let frame = result.and_then(|(basis, frame)| {
            let key = basis.base_key.clone().unwrap();
            if pending.is_some()
                && self.snapshot.frames.len() as u64 + 1 == progress.expected_frame_revision
            {
                self.snapshot.bases.insert(key, basis);
            } else {
                // A late result can warm the cache but cannot replace a newer basis.
                self.snapshot.bases.entry(key).or_insert(basis);
            }
            frame
        });
        if let Some(pending) = pending {
            pending.result = Some(frame);
        }
    }

    pub(super) fn poll(
        &mut self,
        req: TargetFit,
        path: &std::path::Path,
    ) -> Result<TargetSessionInfo> {
        if req.fit_id.is_empty() {
            self.pending = None;
            self.completed = None;
        } else if let Some(pending) = &mut self.pending {
            ensure!(pending.progress.fit_id == req.fit_id, "Stale target fit");
            if let Some(frame) = pending.result.take() {
                let expected = pending.progress.expected_frame_revision;
                self.pending = None;
                let result = frame.and_then(|frame| {
                    ensure!(
                        self.snapshot.frames.len() as u64 + 1 == expected,
                        "Stale frame revision"
                    );
                    self.install(frame, Some(path))
                });
                // A retry after a lost poll response must not install a second frame.
                self.completed =
                    Some((req.fit_id, result.as_ref().err().map(|e| format!("{e:#}"))));
                result?;
            }
        } else {
            let (_, error) = self
                .completed
                .as_ref()
                .filter(|(id, _)| *id == req.fit_id)
                .context("Stale target fit")?;
            if let Some(message) = error {
                anyhow::bail!("{message}");
            }
        }
        Ok(self.info(req.target_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::target::tests::fixture;

    fn indexed() -> TargetSession {
        let mut snapshot = fixture(8).snapshot;
        snapshot.bases.clear();
        let paths = (0..=64).map(|id| (id, format!("p{id}"))).collect();
        snapshot.cohort = Arc::new(FrozenCohort {
            catalog: PinnedCatalog {
                manifold_project: true,
                paths,
                ..Default::default()
            },
            ..Default::default()
        });
        TargetSession::new(snapshot).unwrap()
    }

    #[test]
    fn bounded_cohort_keeps_every_distant_layout_neighbor_and_breaks_ties_by_id() {
        let mut snapshot = indexed().snapshot;
        let seed = snapshot.owned[0].1.clone();
        let owned = Arc::make_mut(&mut snapshot.owned);
        for id in 65..=4300 {
            owned.push((id, seed.clone(), MediaKind::Image));
        }
        snapshot.bases.clear();
        snapshot.cohort = Arc::new(FrozenCohort {
            catalog: PinnedCatalog {
                paths: (0..=4300).map(|id| (id, format!("p{id}"))).collect(),
                ..Default::default()
            },
            ..Default::default()
        });
        let s = TargetSession::new(snapshot).unwrap();
        assert_eq!(s.local.len(), 64);
        assert_eq!(s.snapshot.cohort.ids, (0..4096).collect::<Vec<_>>());
        assert_eq!(s.snapshot.cohort.catalog.paths.len(), 4096);
        assert!(!s.snapshot.bases.contains_key(&("UMAP".into(), 4)));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bounded");
        s.snapshot.save(&path).unwrap();
        let replay = TargetSession::new(Snapshot::load(&path).unwrap()).unwrap();
        assert_eq!(replay.snapshot.frames[0].axes, s.snapshot.frames[0].axes);
        assert!(!replay.snapshot.bases.contains_key(&("UMAP".into(), 4)));
        assert!(s.snapshot.frames[0].neighbors.iter().all(|n| s
            .snapshot
            .cohort
            .ids
            .binary_search(&n.key.parse().unwrap())
            .is_ok()));
        let digest = s.snapshot.digest();
        let mut changed = s.snapshot.clone();
        let owned = Arc::make_mut(&mut changed.owned);
        owned[1].1 = seed;
        assert_ne!(digest, changed.digest());
    }

    fn pending_umap() -> (TargetSession, FitProgress) {
        let mut s = indexed();
        let pca = s
            .snapshot
            .pca_base(&("PCA".into(), 7), &s.seed, &s.local)
            .unwrap();
        s.snapshot.frames[0] = Arc::new(pca);
        s.snapshot
            .bases
            .insert(("PCA".into(), 7), s.snapshot.frames[0].clone());
        s.state.recipe.frames[0] = s.snapshot.frames[0].axes.clone();
        let progress = FitProgress {
            fit_id: "umap".into(),
            sampler: "UMAP".into(),
            expected_frame_revision: 2,
            elapsed_ms: 0,
        };
        s.pending = Some(PendingFit {
            progress: progress.clone(),
            started: Instant::now(),
            cancel: CancelToken::default(),
            result: None,
        });
        (s, progress)
    }

    fn finish_umap(s: &mut TargetSession, progress: &FitProgress) {
        let basis = s
            .snapshot
            .manifold_base(&("UMAP".into(), 7), |id| Ok([id as f64; 3]))
            .unwrap();
        s.complete(progress, Ok((Arc::new(basis.clone()), Ok(basis))));
    }

    #[test]
    fn completed_fit_can_be_superseded_before_poll_without_advancing_the_accepted_revision() {
        let (mut s, progress) = pending_umap();
        let accepted = s.info("t".into());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("target");
        s.snapshot.save(&path).unwrap();
        finish_umap(&mut s, &progress);
        assert_eq!(s.info("t".into()).frame_revision, accepted.frame_revision);
        assert_eq!(Snapshot::load(&path).unwrap().frames.len(), 1);
        assert!(s
            .supersede(accepted.frame_revision + 1, &accepted.axes)
            .is_err());
        assert!(s
            .supersede(accepted.frame_revision, &accepted.axes)
            .unwrap());
        assert_eq!(s.info("t".into()).axes, accepted.axes);
        assert!(s.pending.is_none());
        assert_eq!(s.state_for(Sampler::Umap, 7), SamplerState::Ready);
        assert!(s
            .poll(
                TargetFit {
                    fit_id: progress.fit_id,
                    ..Default::default()
                },
                &path
            )
            .is_err());
    }

    #[test]
    fn empty_fit_id_cancels_running_and_completed_fits_without_installing() {
        for completed in [false, true] {
            let (mut s, progress) = pending_umap();
            let token = s.pending.as_ref().unwrap().cancel.clone();
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("target");
            if completed {
                finish_umap(&mut s, &progress);
            }
            let info = s.poll(TargetFit::default(), &path).unwrap();
            assert!(token.is_cancelled());
            assert!(info.fit.is_none());
            assert_eq!(info.frame_revision, 1);
            assert_eq!(info.axes.sampler, "PCA");
            assert!(!path.exists());
            assert!(s
                .poll(
                    TargetFit {
                        fit_id: progress.fit_id,
                        ..Default::default()
                    },
                    &path
                )
                .is_err());
            assert!(s.poll(TargetFit::default(), &path).unwrap().fit.is_none());
        }
    }

    #[test]
    fn only_matching_poll_installs_a_completed_frame_once() {
        let (mut s, progress) = pending_umap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("target");
        finish_umap(&mut s, &progress);
        assert!(s
            .poll(
                TargetFit {
                    fit_id: "other".into(),
                    ..Default::default()
                },
                &path
            )
            .is_err());
        assert_eq!(s.snapshot.frames.len(), 1);
        let request = TargetFit {
            fit_id: progress.fit_id,
            ..Default::default()
        };
        let accepted = s.poll(request.clone(), &path).unwrap();
        assert!(accepted.fit.is_none());
        assert_eq!(accepted.frame_revision, 2);
        assert_eq!(accepted.axes.sampler, "UMAP");
        assert_eq!(Snapshot::load(&path).unwrap().frames.len(), 2);
        assert_eq!(s.poll(request, &path).unwrap().frame_revision, 2);
    }

    #[test]
    fn cold_pca_needs_fit_even_without_a_manifold_daemon() {
        let mut s = fixture(8);
        assert_eq!(s.state_for(Sampler::Pca, 5), SamplerState::NeedsFit);
        assert!(s.ready_base(&("PCA".into(), 5)).unwrap().is_none());
    }

    #[test]
    fn stale_success_caches_without_installing_even_at_the_requested_revision() {
        let mut s = indexed();
        let progress = FitProgress {
            fit_id: "old".into(),
            sampler: "PaCMAP".into(),
            expected_frame_revision: 2,
            elapsed_ms: 0,
        };
        let pending = |progress| PendingFit {
            progress,
            started: Instant::now(),
            cancel: CancelToken::default(),
            result: None,
        };
        s.pending = Some(pending(progress.clone()));
        let token = s.pending.as_ref().unwrap().cancel.clone();
        let accepted = s.snapshot.frames[0].axes.clone();
        assert!(s.supersede(1, &accepted).unwrap());
        assert!(token.is_cancelled());
        let newer = FitProgress {
            fit_id: "new".into(),
            sampler: "t-SNE".into(),
            ..progress.clone()
        };
        s.pending = Some(pending(newer.clone()));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("target");
        let basis = s.snapshot.empty_base(&("PaCMAP".into(), 4));
        s.complete(&progress, Ok((Arc::new(basis.clone()), Ok(basis))));
        assert_eq!(s.snapshot.frames.len(), 1);
        assert_eq!(s.state_for(Sampler::Pacmap, 4), SamplerState::Ready);
        assert_eq!(s.pending.as_ref().unwrap().progress.fit_id, "new");
        let frame = (*s.snapshot.frames[0]).clone();
        s.install(frame, None).unwrap();
        let basis = s.snapshot.empty_base(&("t-SNE".into(), 4));
        s.complete(&newer, Ok((Arc::new(basis.clone()), Ok(basis))));
        assert_eq!(s.snapshot.frames.len(), 2);
        assert_eq!(s.snapshot.frames[1].axes, accepted);
        assert_eq!(s.state_for(Sampler::Tsne, 4), SamplerState::Ready);
        assert!(s
            .poll(
                TargetFit {
                    fit_id: "new".into(),
                    ..Default::default()
                },
                &path
            )
            .unwrap_err()
            .to_string()
            .contains("Stale"));
    }

    #[test]
    fn omitted_neighbors_use_frozen_anchors_and_components_fill_blank_slots_in_order() {
        let s = indexed();
        let reply = |ids: std::ops::Range<u64>| ManifoldReply {
            paths: ids.clone().map(|i| format!("p{i}")).collect(),
            coords: ids
                .map(|i| [i as f32 + 1., 2. * i as f32, 3. * i as f32])
                .collect(),
        };
        let key = ("t-SNE".into(), 5);
        let frame = s.snapshot.resolve_reply(&key, reply(0..5)).unwrap();
        assert_eq!(frame.nonlinear, [true, false, true]);
        assert_eq!(frame.neighbors[0].position, [1., 0., 2.]);
        let omitted = frame.neighbors.last().unwrap();
        assert!(omitted.position[0] > 0. && omitted.position[0] < 4.);
        assert_eq!(omitted.position[1], 0.);
        assert!((omitted.position[2] - 2. * omitted.position[0]).abs() < 1e-10);
        assert!(s.snapshot.resolve_reply(&key, reply(1..6)).is_err());
        assert!(s.snapshot.resolve_reply(&key, reply(0..3)).is_err());
        assert_eq!(
            s.snapshot.manifold_key(Sampler::Tsne, 5, true).method,
            "tsne_2d"
        );
        assert_eq!(
            s.snapshot.manifold_key(Sampler::Tsne, 5, false).method,
            "tsne_3d"
        );
        let frame = s
            .snapshot
            .resolve_reply(&("UMAP".into(), 2), reply(0..5))
            .unwrap();
        assert_eq!(frame.neighbors[0].position, [0., 1., 0.]);
    }

    #[test]
    fn sampler_availability_parameters_and_no_blank_slots() {
        let mut s = indexed();
        assert_eq!(Sampler::Tsne.target_params(4)["perplexity"], 1.0);
        assert_eq!(Sampler::Umap.target_params(4)["n_neighbors"], 3);
        assert_eq!(Sampler::Pacmap.target_params(8)["n_neighbors"], 7);
        assert_eq!(s.state_for(Sampler::Tsne, 4), SamplerState::NeedsFit);
        s.capabilities = Capabilities::default();
        assert!(matches!(
            s.state_for(Sampler::Tsne, 4),
            SamplerState::Unavailable { .. }
        ));
        Arc::get_mut(&mut s.snapshot.cohort)
            .unwrap()
            .ids
            .truncate(7);
        assert_eq!(
            s.state_for(Sampler::Pacmap, 7),
            SamplerState::Unavailable {
                reason: "Needs at least 8 images".into()
            }
        );
        let axes = TargetAxes {
            sampler: "PaCMAP".into(),
            x_pos: "x".into(),
            y_neg: "y".into(),
            z_pos: "z".into(),
            ..Default::default()
        };
        let v = s.owned[1].1.clone();
        s.update(axes, |texts| Ok(vec![v.clone(); texts.len()]))
            .unwrap();
        assert_eq!(s.snapshot.frames[1].axes.sampler, "PaCMAP");
        assert!(s
            .samplers(None)
            .iter()
            .all(|s| s.state == SamplerState::Ready));
    }
}
