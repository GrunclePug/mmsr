//! The last owner of a target (modal or job) releases its worker handle.
use super::*;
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
    _owner: TargetOwner,
}
struct State {
    generation: (u64, u64),
    recipe: TargetRecipe,
    leases: BTreeMap<u64, std::sync::Weak<TargetRecipe>>,
}
impl State {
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
        if let Ok(call) = self
            .supervisor
            .call(&self.provider, TARGET_CLOSE, &close, TIMEOUT)
        {
            std::thread::spawn(move || {
                let _ = call.wait::<()>(TIMEOUT);
            });
        }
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
    fn restore(&self, state: &mut State) -> Result<()> {
        let mut open = self.open.clone();
        open.leased = state
            .leased()
            .into_iter()
            .filter(|r| r.revision != state.recipe.revision)
            .map(|r| (*r).clone())
            .collect();
        open.replay = Some(state.recipe.clone());
        let generation = provider(&self.supervisor, &self.provider)?.generation;
        let info: TargetSessionInfo = self
            .supervisor
            .call(&self.provider, TARGET_OPEN, &open, TIMEOUT)?
            .wait(TIMEOUT)?;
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
        let mut state = self.state.lock().unwrap();
        if state.generation != provider(&self.supervisor, &self.provider)?.generation {
            self.restore(&mut state)?;
        }
        Ok(state)
    }
    fn call<T: DeserializeOwned>(
        &self,
        state: &mut State,
        method: &str,
        params: &impl Serialize,
        job: Option<(&Permit, Instant)>,
    ) -> Result<T> {
        let send = || -> Result<T> {
            let mut call = self
                .supervisor
                .call(&self.provider, method, params, TIMEOUT)?;
            let Some((permit, deadline)) = job else {
                return call.wait(TIMEOUT);
            };
            loop {
                ensure!(
                    !permit.cancelled() && Instant::now() < deadline,
                    "Discovery cancelled or timed out"
                );
                if let Some(reply) = call.try_result() {
                    return Ok(reply?);
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        };
        match send() {
            Err(e)
                if e.to_string().contains("Unknown target handle")
                    || provider(&self.supervisor, &self.provider)
                        .is_ok_and(|p| p.generation != state.generation) =>
            {
                self.restore(state)?;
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
        permit: &Permit,
        deadline: Instant,
    ) -> Result<Vec<CandidateScore>> {
        ensure!(candidates.len() <= 8, "Oversized scoring batch");
        let mut state = self.handle.ready()?;

        let request = TargetScore {
            target_id: self.target.target_id.clone(),
            target_revision: self.accepted.revision,
            candidates,
        };
        let scores: Vec<CandidateScore> =
            self.handle
                .call(&mut state, TARGET_SCORE, &request, Some((permit, deadline)))?;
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
    pub fn check_available(&self) -> Result<()> {
        drop(self.handle.ready()?);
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
        let info: TargetSessionInfo = handle.call(&mut state, TARGET_UPDATE_AXES, &p, None)?;
        ensure!(
            info.target_id == p.target_id
                && Some(info.frame_revision) == p.frame_revision.checked_add(1)
                && info.target_revision == state.recipe.revision,
            "Mismatched frame"
        );
        state.recipe = info.recipe.clone();
        Ok(info)
    }
    pub fn target_set(&self, sessions: &Sessions, mut p: TargetSet) -> Result<TargetStateSummary> {
        sessions.discovery_context(&p.session_id)?;
        let handle = self.handle(&p.session_id, &p.target_id)?;
        let mut state = handle.ready()?;
        ensure!(p.revision >= state.recipe.revision, "Stale target revision");
        p.leased_revisions = state.leased().iter().map(|r| r.revision).collect();
        let result: TargetStateSummary = handle.call(&mut state, TARGET_SET, &p, None)?;
        ensure!(
            result.target_revision == p.revision && result.recipe.revision == p.revision,
            "Mismatched revision"
        );
        state.recipe = result.recipe.clone();
        Ok(result)
    }
    pub fn target_close(&self, sessions: &Sessions, p: TargetClose) -> Result<()> {
        sessions.discovery_context(&p.session_id)?;
        self.handle(&p.session_id, &p.target_id)?;
        if let Some(targets) = self.targets.lock().unwrap().get_mut(&p.session_id) {
            targets.remove(&p.target_id);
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
