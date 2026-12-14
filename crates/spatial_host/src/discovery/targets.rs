//! The last owner of a target (modal or job) releases its worker handle.
use super::*;
use std::sync::atomic::AtomicBool;
const TIMEOUT: Duration = Duration::from_secs(25);

#[derive(Default)]
pub(crate) struct CatalogInfo {
    pub provider: String,
    pub frame_id: String,
    pub session: u64,
    pub projection_seq: u64,
    pub item_id: u64,
    pub files: Vec<PathBuf>,
    pub fingerprints: Fingerprints,
}
/// Host-held file lock under `<provider.data>/targets/<sha256(id)>.owner` so a
/// restarted semantic-target worker can distinguish active snapshots from orphans
/// without coupling the host to any specific provider crate.
struct TargetOwner {
    path: PathBuf,
    lock: Option<File>,
}
impl TargetOwner {
    fn new(data: &Path, id: &str) -> Result<Self> {
        let path = data.join("targets").join(digest(id.as_bytes()));
        fs::create_dir_all(path.parent().unwrap())?;
        let lock = File::create_new(path.with_extension("owner"))?;
        lock.try_lock()?;
        Ok(Self {
            path,
            lock: Some(lock),
        })
    }
}
impl Drop for TargetOwner {
    fn drop(&mut self) {
        // Release the lock handle first so Windows can remove the `.owner` file.
        drop(self.lock.take());
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_file(self.path.with_extension("owner"));
    }
}

pub(super) struct Handle {
    supervisor: Supervisor,
    provider: String,
    open: TargetOpenParams,
    state: Mutex<State>,
    /// Set once the modal is gone. Only running jobs still use the target.
    closed: AtomicBool,
    _owner: TargetOwner,
}
struct State {
    generation: (u64, u64),
    recipe: TargetRecipe,
    leases: BTreeMap<u64, std::sync::Weak<TargetRecipe>>,
}
impl State {
    /// Takes the provider's frame history when it is newer. A fit leaves the
    /// frame unchanged until its result is installed, and picking the
    /// accepted sampler again only cancels that fit.
    fn accept(&mut self, target_id: &str, info: &TargetSessionInfo) -> Result<()> {
        let accepted = self.recipe.frames.len() as u64;
        ensure!(
            info.target_id == target_id
                && info.target_revision == self.recipe.revision
                && info.frame_revision >= accepted
                && info.recipe.frames.len() as u64 == info.frame_revision,
            "Mismatched frame"
        );
        if info.frame_revision > accepted {
            ensure!(
                info.recipe.frames.starts_with(&self.recipe.frames),
                "Mismatched frame history"
            );
            self.recipe = info.recipe.clone();
        }
        Ok(())
    }
    fn leased(&mut self) -> Vec<Arc<TargetRecipe>> {
        self.leases.retain(|_, v| v.strong_count() > 0);
        self.leases
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect()
    }
}
impl Drop for Handle {
    fn drop(&mut self) {
        let close = TargetClose {
            session_id: self.open.request.session_id.clone(),
            target_id: self.open.target_id.clone(),
        };
        self.tell(TARGET_CLOSE, &close);
    }
}
fn provider(supervisor: &Supervisor, id: &str) -> Result<Provider> {
    let deadline = Instant::now() + Duration::from_secs(4);
    loop {
        if let Some(p) = supervisor.discovery_providers()?.remove(id) {
            ensure!(p.semantic, "Semantic target provider unavailable");
            return Ok(p);
        }
        // A restarted worker is absent between hello and configure. Wait
        // only for a known, enabled provider that can actually come back.
        ensure!(
            Instant::now() < deadline
                && supervisor.plugins()?.iter().any(|p| p.id.to_string() == id
                    && p.enabled
                    && matches!(
                        p.status,
                        PluginStatus::Starting | PluginStatus::Crashed | PluginStatus::Running
                    )),
            "Semantic target provider unavailable"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}
impl Handle {
    /// Sends a call nobody waits for. It must not take the state, which a
    /// scoring call can hold for long.
    fn tell(&self, method: &str, params: &impl Serialize) {
        if let Ok(call) = self
            .supervisor
            .call(&self.provider, method, params, TIMEOUT)
        {
            std::thread::spawn(move || {
                let _ = call.wait::<serde_json::Value>(TIMEOUT);
            });
        }
    }
    /// An empty fit id cancels a pending fit and leaves everything that jobs
    /// score with untouched.
    fn cancel_fit(&self) {
        self.tell(
            TARGET_FIT,
            &TargetFit {
                session_id: self.open.request.session_id.clone(),
                target_id: self.open.target_id.clone(),
                fit_id: String::new(),
            },
        );
    }
    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.cancel_fit();
    }
    fn restore(&self, state: &mut State, crawl: Option<&crawl::Crawl>) -> Result<()> {
        let mut open = self.open.clone();
        open.leased = state
            .leased()
            .into_iter()
            .filter(|r| r.revision != state.recipe.revision)
            .map(|r| (*r).clone())
            .collect();
        open.replay = Some(state.recipe.clone());
        let generation = provider(&self.supervisor, &self.provider)?.generation;
        let call = match crawl {
            Some(crawl) => crawl
                .admit(|| {
                    self.supervisor
                        .call(&self.provider, TARGET_OPEN, &open, TIMEOUT)
                })
                .ok_or_else(|| anyhow::anyhow!("Discovery cancelled"))??,
            None => self
                .supervisor
                .call(&self.provider, TARGET_OPEN, &open, TIMEOUT)?,
        };
        let info: TargetSessionInfo = call.wait(TIMEOUT)?;
        ensure!(
            info.target_id == open.target_id
                && info.target_revision == state.recipe.revision
                && info.frame_revision == state.recipe.frames.len() as u64,
            "Failed to restore target"
        );
        state.generation = generation;
        Ok(())
    }
    fn ready(&self) -> Result<std::sync::MutexGuard<'_, State>> {
        self.ready_for(None)
    }
    fn ready_for(&self, crawl: Option<&crawl::Crawl>) -> Result<std::sync::MutexGuard<'_, State>> {
        let mut state = self.state.lock().unwrap();
        if state.generation != provider(&self.supervisor, &self.provider)?.generation {
            self.restore(&mut state, crawl)?;
        }
        Ok(state)
    }
    fn call<T: DeserializeOwned>(
        &self,
        state: &mut State,
        method: &str,
        params: &impl Serialize,
        crawl: Option<&crawl::Crawl>,
        stop: Option<&dyn Fn() -> bool>,
    ) -> Result<T> {
        let send = || -> Result<T> {
            let mut call = match crawl {
                Some(crawl) => crawl
                    .admit(|| {
                        self.supervisor
                            .call(&self.provider, method, params, TIMEOUT)
                    })
                    .ok_or_else(|| anyhow::anyhow!("Discovery cancelled"))??,
                None => self
                    .supervisor
                    .call(&self.provider, method, params, TIMEOUT)?,
            };
            let Some(stop) = stop else {
                return call.wait(TIMEOUT);
            };
            loop {
                ensure!(!stop(), "Discovery cancelled or timed out");
                if let Some(reply) = call.try_result() {
                    return Ok(reply?);
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        };
        match send() {
            Err(e)
                if !stop.is_some_and(|s| s())
                    && (e.to_string().contains("Unknown target handle")
                        || provider(&self.supervisor, &self.provider)
                            .is_ok_and(|p| p.generation != state.generation)) =>
            {
                self.restore(state, crawl)?;
                send()
            }
            result => result,
        }
    }
}
pub(super) struct Lease {
    handle: Arc<Handle>,
    target: TargetRunRef,
    accepted: Arc<TargetRecipe>,
}
impl Lease {
    pub fn score(
        &self,
        candidates: Vec<ScoreCandidateInput>,
        crawl: &crawl::Crawl,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<CandidateScore>> {
        ensure!(candidates.len() <= 8, "Oversized scoring batch");
        ensure!(!stop(), "Discovery cancelled or timed out");
        let mut state = self.handle.ready_for(Some(crawl))?;

        let request = TargetScore {
            target_id: self.target.target_id.clone(),
            target_revision: self.accepted.revision,
            candidates,
        };
        let scores: Vec<CandidateScore> =
            self.handle
                .call(&mut state, TARGET_SCORE, &request, Some(crawl), Some(stop))?;
        ensure!(
            scores.len() == request.candidates.len()
                && scores
                    .iter()
                    .zip(&request.candidates)
                    .all(|(score, input)| score.target == self.target
                        && score.digest == input.digest
                        && score.match_score.is_finite()),
            "Mismatched target scores"
        );
        Ok(scores)
    }
    pub fn check_available(&self, crawl: Option<&crawl::Crawl>) -> Result<()> {
        drop(self.handle.ready_for(crawl)?);
        Ok(())
    }
}
impl Discovery {
    fn handle(&self, session: &str, id: &str) -> Result<Arc<Handle>> {
        self.targets
            .lock()
            .unwrap()
            .get(session)
            .and_then(|targets| targets.get(id))
            .cloned()
            .context("Unknown target")
    }
    pub(super) fn lease(&self, session: &str, target: &TargetRunRef) -> Result<Lease> {
        let handle = self.handle(session, &target.target_id)?;
        let mut state = handle.ready()?;
        ensure!(
            state.recipe.revision == target.revision,
            "Stale target revision"
        );
        let accepted = state
            .leases
            .get(&target.revision)
            .and_then(std::sync::Weak::upgrade)
            .unwrap_or_else(|| Arc::new(state.recipe.clone()));
        state
            .leases
            .insert(target.revision, Arc::downgrade(&accepted));
        drop(state);
        Ok(Lease {
            handle,
            accepted,
            target: target.clone(),
        })
    }
    pub fn target_open(
        &self,
        sessions: &Sessions,
        request: TargetOpen,
    ) -> Result<TargetSessionInfo> {
        let ctx =
            sessions.discovery_catalog(&request.session_id, Some(request.point_key.clone()))?;
        let provider = provider(&self.supervisor, &ctx.provider)?;
        let open = TargetOpenParams {
            request,
            target_id: crate::generate_token()?,
            session: ctx.session,
            item_id: ctx.item_id,
            frame_id: ctx.frame_id,
            projection_seq: ctx.projection_seq,
            replay: None,
            leased: vec![],
        };
        let owner = TargetOwner::new(&provider.data, &open.target_id)?;
        let info: TargetSessionInfo = self
            .supervisor
            .call(&ctx.provider, TARGET_OPEN, &open, TIMEOUT)?
            .wait(TIMEOUT)?;
        if info.switch_to_image_space.is_some() {
            return Ok(info);
        }
        ensure!(info.target_id == open.target_id, "Mismatched target");
        let handle = Handle {
            supervisor: self.supervisor.clone(),
            provider: ctx.provider,
            _owner: owner,
            open,
            state: Mutex::new(State {
                generation: provider.generation,
                recipe: info.recipe.clone(),
                leases: Default::default(),
            }),
            closed: AtomicBool::new(false),
        };
        // Cleanup removes this session's entire map under the same lock.
        // On expiry the unregistered handle drops and closes the worker target.
        let mut registry = self.targets.lock().unwrap();
        let session = &handle.open.request.session_id;
        registry
            .get_mut(session)
            .ok_or_else(|| crate::session::SessionExpired(session.clone()))?
            .insert(info.target_id.clone(), Arc::new(handle));
        Ok(info)
    }
    pub fn target_update_axes(
        &self,
        sessions: &Sessions,
        p: TargetUpdateAxes,
    ) -> Result<TargetSessionInfo> {
        sessions.discovery_context(&p.session_id)?;
        let handle = self.handle(&p.session_id, &p.target_id)?;
        let mut state = handle.ready()?;
        let info: TargetSessionInfo =
            handle.call(&mut state, TARGET_UPDATE_AXES, &p, None, None)?;
        // This edit may have started a fit after the modal was closed.
        if handle.closed.load(Ordering::Acquire) {
            handle.cancel_fit();
        }
        state.accept(&p.target_id, &info)?;
        Ok(info)
    }
    /// Polls a running fit. Its frame arrives with the reply that has no fit.
    pub fn target_fit(&self, sessions: &Sessions, p: TargetFit) -> Result<TargetSessionInfo> {
        sessions.discovery_context(&p.session_id)?;
        let handle = self.handle(&p.session_id, &p.target_id)?;
        if p.fit_id.is_empty() {
            // An empty fit id cancels a pending fit without waiting on the
            // target state lock held across scoring encoder I/O.
            let direct: Result<TargetSessionInfo> = (|| {
                let info: TargetSessionInfo = self
                    .supervisor
                    .call(&handle.provider, TARGET_FIT, &p, TIMEOUT)?
                    .wait(TIMEOUT)?;
                ensure!(info.target_id == p.target_id, "Mismatched target");
                Ok(info)
            })();
            match direct {
                Ok(info) => return Ok(info),
                Err(error) if !error.to_string().contains("Unknown target handle") => {
                    return Err(error);
                }
                Err(_) => {}
            }
        }
        let mut state = handle.ready()?;
        let info: TargetSessionInfo = handle.call(&mut state, TARGET_FIT, &p, None, None)?;
        state.accept(&p.target_id, &info)?;
        Ok(info)
    }
    pub fn target_set(&self, sessions: &Sessions, mut p: TargetSet) -> Result<TargetStateSummary> {
        sessions.discovery_context(&p.session_id)?;
        let handle = self.handle(&p.session_id, &p.target_id)?;
        let mut state = handle.ready()?;
        ensure!(p.revision >= state.recipe.revision, "Stale target revision");
        p.leased_revisions = state.leased().iter().map(|r| r.revision).collect();
        let result: TargetStateSummary = handle.call(&mut state, TARGET_SET, &p, None, None)?;
        ensure!(
            result.target_revision == p.revision && result.recipe.revision == p.revision,
            "Mismatched revision"
        );
        state.recipe = result.recipe.clone();
        Ok(result)
    }
    pub fn target_close(&self, sessions: &Sessions, p: TargetClose) -> Result<()> {
        sessions.discovery_context(&p.session_id)?;
        let handle = self
            .targets
            .lock()
            .unwrap()
            .get_mut(&p.session_id)
            .and_then(|targets| targets.remove(&p.target_id))
            .context("Unknown target")?;
        // Without a running job the last owner closes the whole target.
        if Arc::strong_count(&handle) > 1 {
            handle.close();
        }
        Ok(())
    }
    pub(crate) fn open_session(&self, id: &str) {
        self.targets
            .lock()
            .unwrap()
            .entry(id.to_owned())
            .or_default();
    }
    pub(crate) fn close_session(&self, id: &str) {
        let _closed = self.targets.lock().unwrap().remove(id);
    }
}

#[test]
fn discovery_target_frames_advance_only_with_a_new_revision() {
    let axes = |sampler: &str| TargetAxes {
        sampler: sampler.into(),
        ..Default::default()
    };
    let recipe = |samplers: &[&str]| TargetRecipe {
        frames: samplers.iter().map(|sampler| axes(sampler)).collect(),
        revision: 3,
        ..Default::default()
    };
    let info = |samplers: &[&str]| TargetSessionInfo {
        target_id: "t".into(),
        frame_revision: samplers.len() as u64,
        target_revision: 3,
        recipe: recipe(samplers),
        ..Default::default()
    };
    let mut state = State {
        generation: (1, 0),
        recipe: recipe(&["PCA"]),
        leases: Default::default(),
    };
    let mut fitting = info(&["PCA"]);
    fitting.fit = Some(FitProgress {
        fit_id: "fit".into(),
        sampler: "UMAP".into(),
        expected_frame_revision: 2,
        elapsed_ms: 5,
    });
    // Started, then cancelled by picking the accepted sampler again.
    for unchanged in [fitting, info(&["PCA"])] {
        state.accept("t", &unchanged).unwrap();
        assert_eq!(state.recipe, recipe(&["PCA"]));
    }
    state.accept("t", &info(&["PCA", "UMAP"])).unwrap();
    assert_eq!(state.recipe, recipe(&["PCA", "UMAP"]));
    assert!(state.accept("other", &info(&["PCA", "UMAP"])).is_err());
    assert!(state.accept("t", &info(&["PCA"])).is_err());
    assert!(state.accept("t", &info(&["x", "y", "z"])).is_err());
    let mut stale = info(&["PCA", "UMAP"]);
    stale.target_revision = 2;
    assert!(state.accept("t", &stale).is_err());
    assert_eq!(state.recipe, recipe(&["PCA", "UMAP"]));
}
