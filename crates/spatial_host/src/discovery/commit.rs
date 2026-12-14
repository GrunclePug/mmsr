//! A batch commit approves its picks one by one, then holds everything else
//! as one logical discard that can be undone until its deadline. A journal
//! record per request makes every step resumable after a crash.
use super::*;
use staging::ReviewIndex;

const MIN_GRACE_MS: u64 = DEFAULT_COMMIT_GRACE_MS;
/// Journal records kept in full. Finished ones beyond this are compacted to
/// their outcome, which is kept for good.
const MAX_RECORDS: usize = 64;
const MAX_DIGESTS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum CommitPhase {
    Approving,
    Held,
    Finalized,
}
/// What a request asks for, independent of list order and of the viewer
/// session that sent it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Payload {
    destination_id: String,
    approve: BTreeSet<String>,
    reject: BTreeSet<String>,
    grace_ms: u64,
}
impl Payload {
    fn new(req: &CommitSelection) -> Result<Self> {
        ensure!(
            req.approve.len().saturating_add(req.reject.len()) <= MAX_DIGESTS,
            "Too many images in one commit"
        );
        let payload = Self {
            destination_id: req.destination_id.clone(),
            approve: req.approve.iter().cloned().collect(),
            reject: req.reject.iter().cloned().collect(),
            grace_ms: req.grace_ms.max(MIN_GRACE_MS),
        };
        ensure!(
            payload.approve.len() == req.approve.len()
                && payload.reject.len() == req.reject.len()
                && payload.approve.is_disjoint(&payload.reject),
            "An image may appear only once in a commit"
        );
        Ok(payload)
    }
    fn sha256(&self) -> Result<String> {
        Ok(digest(&serde_json::to_vec(self)?))
    }
}
/// Where a request is journaled below `dir`.
fn journal(dir: &Path, request_id: &str) -> PathBuf {
    dir.join(format!("{}.json", digest(request_id.as_bytes())))
}
/// What stays of a finished request, so its id is never free again.
#[derive(Serialize, Deserialize)]
struct Completed {
    request_id: String,
    payload_sha256: String,
    result: CommitResult,
}
impl Completed {
    fn path(root: &Path, request_id: &str) -> PathBuf {
        journal(&root.join("commits/completed"), request_id)
    }
    fn load(root: &Path, request_id: &str) -> Result<Option<Self>> {
        let path = Self::path(root, request_id);
        if !path.try_exists()? {
            return Ok(None);
        }
        let completed: Self = load(&path)?;
        ensure!(completed.request_id == request_id, "Invalid commit journal");
        Ok(Some(completed))
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Record {
    seq: u64,
    request_id: String,
    session_id: String,
    payload: Payload,
    phase: CommitPhase,
    saved: Vec<ReviewDecision>,
    failed: Vec<CommitFailure>,
    skipped: Vec<CommitSkipped>,
    discarded: Vec<String>,
    undo_token: Option<String>,
    /// Missing while a hold is journaled but its window has not started.
    server_deadline_ms: Option<u64>,
    /// Digests an undo put back, so a repeated undo gets the same answer.
    #[serde(default)]
    restored: Vec<String>,
}
impl Record {
    fn path(&self, root: &Path) -> PathBuf {
        journal(&root.join("commits"), &self.request_id)
    }
    fn remaining_ms(&self, now: u64) -> u64 {
        // A clock stepped backwards must not extend the window.
        self.server_deadline_ms
            .map_or(u64::MAX, |deadline| deadline.saturating_sub(now))
            .min(self.payload.grace_ms)
    }
    fn result(&self, now: u64) -> CommitResult {
        let held = self.phase == CommitPhase::Held;
        CommitResult {
            saved: self.saved.clone(),
            failed: self.failed.clone(),
            skipped: self.skipped.clone(),
            discarded: self.discarded.clone(),
            undo_token: self.undo_token.clone().filter(|_| held),
            remaining_ms: held.then(|| self.remaining_ms(now)),
            server_deadline_ms: self.server_deadline_ms,
        }
    }
    fn unresolved(&self) -> Vec<String> {
        let resolved: BTreeSet<&str> = self
            .saved
            .iter()
            .map(|decision| &decision.digest)
            .chain(self.skipped.iter().map(|skip| &skip.digest))
            .chain(
                self.failed
                    .iter()
                    .filter(|failure| !failure.retryable)
                    .map(|failure| &failure.digest),
            )
            .map(String::as_str)
            .collect();
        self.payload
            .approve
            .iter()
            .filter(|id| !resolved.contains(id.as_str()))
            .cloned()
            .collect()
    }
}
/// The one discard that can still be undone. Its images stay in the pending
/// map, and so in every cap and duplicate check, but no page lists them.
pub(super) struct Hold {
    request_id: String,
    pub digests: BTreeSet<String>,
}
impl From<&Record> for Hold {
    fn from(record: &Record) -> Self {
        Self {
            request_id: record.request_id.clone(),
            digests: record.discarded.iter().cloned().collect(),
        }
    }
}
pub(super) type Records = BTreeMap<String, Record>;

pub(super) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

impl ReviewIndex {
    /// Reads the journal once every pending image and rejection is known.
    pub(super) fn recover_commits(&mut self, root: &Path) -> Result<()> {
        let dir = root.join("commits");
        if !dir.try_exists()? {
            return Ok(());
        }
        for entry in dir.read_dir()? {
            let path = entry?.path();
            if path.extension().is_none_or(|extension| extension != "json") {
                continue;
            }
            let record: Record = load(&path)?;
            ensure!(record.path(root) == path, "Invalid commit journal");
            self.commits.insert(record.request_id.clone(), record);
        }
        let mut records: Vec<_> = self.commits.values().cloned().collect();
        records.sort_by_key(|record| record.seq);
        for record in records {
            // A crash can interrupt the cleanup of a final discard. A later
            // hold proves that the ones before it are final.
            if record.phase != CommitPhase::Approving {
                self.finalize(root)?;
                self.hold = Some(Hold::from(&record));
            }
        }
        if self
            .hold()
            .is_some_and(|r| r.phase == CommitPhase::Finalized)
        {
            self.finalize(root)?;
        }
        Ok(())
    }
    fn hold(&self) -> Option<&Record> {
        self.commits.get(&self.hold.as_ref()?.request_id)
    }
    /// Journals `record`, then makes it current. A failed write may still
    /// have reached the disk, so the next decision reads it back first.
    fn record(&mut self, root: &Path, record: Record) -> Result<()> {
        if let Err(error) = save(&record.path(root), &record) {
            self.unsettled.insert(record.request_id);
            return Err(error);
        }
        self.commits.insert(record.request_id.clone(), record);
        if let Err(error) = self.compact(root) {
            eprintln!("Discovery journal cleanup failed: {error}");
        }
        Ok(())
    }
    /// Adopts whatever the disk holds of records whose last write failed.
    /// Returns whether there were any.
    pub(super) fn settle(&mut self, root: &Path) -> Result<bool> {
        if self.unsettled.is_empty() {
            return Ok(false);
        }
        let dir = root.join("commits");
        if dir.try_exists()? {
            sync_dir(&dir)?;
        }
        for id in self.unsettled.clone() {
            let path = journal(&dir, &id);
            if path.try_exists()? {
                let record: Record = load(&path)?;
                let holds = self.hold.as_ref().is_some_and(|hold| hold.request_id == id);
                if holds || record.phase == CommitPhase::Held {
                    self.hold = (!record.discarded.is_empty()).then(|| Hold::from(&record));
                }
                self.commits.insert(id.clone(), record);
            } else {
                self.commits.remove(&id);
            }
            self.unsettled.remove(&id);
        }
        Ok(true)
    }
    /// Starts the undo window of the hold.
    fn arm(&mut self, root: &Path, now: u64) -> Result<()> {
        let Some(mut record) = self.hold().cloned() else {
            return Ok(());
        };
        record.server_deadline_ms = Some(now.saturating_add(record.payload.grace_ms));
        self.record(root, record)
    }
    /// Reduces the oldest finished records to their outcome. A request that
    /// can still be resumed or undone always stays in full.
    fn compact(&mut self, root: &Path) -> Result<()> {
        while self.commits.len() > MAX_RECORDS {
            let newest = self.commits.values().map(|r| r.seq).max();
            let held = self.hold.as_ref().map(|hold| &hold.request_id);
            let Some(oldest) = self
                .commits
                .values()
                .filter(|r| {
                    r.phase == CommitPhase::Finalized
                        && Some(&r.request_id) != held
                        && Some(r.seq) != newest
                })
                .min_by_key(|r| r.seq)
                .map(|r| r.request_id.clone())
            else {
                break;
            };
            let record = &self.commits[&oldest];
            let completed_path = Completed::path(root, &oldest);
            let created_completed_dir = completed_path
                .parent()
                .is_some_and(|dir| !dir.try_exists().unwrap_or(true));
            save(
                &completed_path,
                &Completed {
                    request_id: oldest.clone(),
                    payload_sha256: record.payload.sha256()?,
                    result: record.result(0),
                },
            )?;
            if created_completed_dir {
                sync_dir(&root.join("commits"))?;
            }
            fs::remove_file(record.path(root))?;
            self.commits.remove(&oldest);
        }
        Ok(())
    }
    /// Makes the held discard final. The journal decides first, so a crash
    /// during the cleanup can only resume it.
    fn finalize(&mut self, root: &Path) -> Result<()> {
        let Some(mut record) = self.hold().cloned() else {
            return Ok(());
        };
        if record.phase != CommitPhase::Finalized {
            record.phase = CommitPhase::Finalized;
            self.record(root, record.clone())?;
        }
        let items: Vec<_> = record
            .discarded
            .iter()
            .filter_map(|id| self.pending.get(id).cloned())
            .collect();
        self.append_rejections(
            root,
            items.iter().map(|item| staging::Rejection {
                request: RejectRequest {
                    session_id: record.session_id.clone(),
                    digest: item.digest.clone(),
                    request_id: record.request_id.clone(),
                },
                source_url: item.source_url.clone(),
            }),
        )?;
        self.remove(root, &items)?;
        self.hold = None;
        Ok(())
    }
}

impl Discovery {
    /// Finalizes the hold and drops what was derived from its images.
    fn finalize(&self, index: &mut ReviewIndex) -> Result<()> {
        let digests = index.hold.as_ref().map(|hold| hold.digests.clone());
        index.finalize(&self.root)?;
        self.forget_thumbnails(digests.iter().flatten());
        self.count(index);
        Ok(())
    }
    /// Locks the review index for a read and brings it up to date, with the
    /// clock as read under the lock. While the journal cannot be written the
    /// last known state stays readable.
    pub(super) fn view(&self) -> Result<MutexGuard<'_, ReviewIndex>> {
        let mut index = self.review_index.lock().unwrap();
        index.available()?;
        match index.settle(&self.root) {
            Ok(changed) => {
                if changed {
                    self.count(&index);
                }
                self.expire_at(&mut index, now_ms());
            }
            Err(error) => eprintln!("Discovery journal unreadable: {error}"),
        }
        Ok(index)
    }
    /// Locks the review index for a decision, which needs memory to agree
    /// with the journal.
    pub(super) fn decide(&self) -> Result<MutexGuard<'_, ReviewIndex>> {
        let index = self.view()?;
        ensure!(index.unsettled.is_empty(), "Commit journal unavailable");
        Ok(index)
    }
    /// Starts the window of a hold that has none yet, or finalizes a hold
    /// whose window has closed. A failed cleanup keeps the images hidden and
    /// is tried again by the next caller.
    fn expire_at(&self, index: &mut ReviewIndex, now: u64) {
        let Some(record) = index.hold() else {
            return;
        };
        let result = if record.phase == CommitPhase::Held && record.server_deadline_ms.is_none() {
            index.arm(&self.root, now)
        } else if record.phase == CommitPhase::Finalized || record.remaining_ms(now) == 0 {
            self.finalize(index)
        } else {
            Ok(())
        };
        if let Err(error) = result {
            eprintln!("Discovery discard update failed: {error}");
        }
        if let Some(record) = index
            .hold()
            .filter(|r| r.phase == CommitPhase::Held && r.server_deadline_ms.is_some())
        {
            if let Some(token) = record.undo_token.clone() {
                self.spawn_hold_watcher(token, record.remaining_ms(now));
            }
        }
    }
    pub(super) fn held(&self) -> Option<HeldDiscard> {
        let index = self.view().ok()?;
        let record = index.hold().filter(|r| r.phase == CommitPhase::Held)?;
        Some(HeldDiscard {
            undo_token: record.undo_token.clone()?,
            saved: record.saved.len() as u32,
            destination_id: record.payload.destination_id.clone(),
            discarded: record.discarded.len() as u32,
            remaining_ms: record.remaining_ms(now_ms()),
        })
    }
    fn spawn_hold_watcher(&self, watched: String, initial_remaining_ms: u64) {
        let service = self.self_weak.clone();
        if service.strong_count() == 0 {
            return;
        }
        {
            let mut active = self.watched_hold.lock().unwrap();
            if active.as_deref() == Some(watched.as_str()) {
                return;
            }
            *active = Some(watched.clone());
        }
        std::thread::spawn(move || {
            let mut wait_ms = initial_remaining_ms.clamp(20, 1_000);
            loop {
                std::thread::sleep(Duration::from_millis(wait_ms));
                let Some(service) = service.upgrade() else {
                    return;
                };
                // A failure here is tried again with the next tick.
                let next = service.view().map(|index| {
                    index
                        .hold()
                        .filter(|r| r.phase == CommitPhase::Held)
                        .and_then(|r| {
                            r.undo_token
                                .clone()
                                .map(|token| (token, r.remaining_ms(now_ms())))
                        })
                });
                match next {
                    Ok(Some((token, remaining))) if token == watched => {
                        wait_ms = remaining.clamp(20, 1_000);
                    }
                    Ok(_) => {
                        let mut active = service.watched_hold.lock().unwrap();
                        if active.as_deref() == Some(watched.as_str()) {
                            *active = None;
                        }
                        return;
                    }
                    Err(_) => {
                        wait_ms = 250;
                    }
                }
            }
        });
    }
    /// Watches the current hold until it ends, without keeping the service
    /// alive.
    pub(crate) fn watch_hold(self: &Arc<Self>) {
        let hold = {
            let index = self.review_index.lock().unwrap();
            index
                .hold()
                .filter(|r| r.phase == CommitPhase::Held && r.server_deadline_ms.is_some())
                .and_then(|r| {
                    r.undo_token
                        .clone()
                        .map(|token| (token, r.remaining_ms(now_ms())))
                })
        };
        if let Some((watched, remaining)) = hold {
            self.spawn_hold_watcher(watched, remaining);
        }
    }

    pub fn commit(
        self: &Arc<Self>,
        sessions: &Sessions,
        req: CommitSelection,
    ) -> Result<CommitResult> {
        let ctx = sessions.discovery_context(&req.session_id)?;
        let root = PathBuf::from(&req.destination_id);
        let admit = || {
            ensure!(
                req.approve.is_empty() || ctx.roots.contains(&root),
                "Unknown destination"
            );
            Ok(())
        };
        let result = self.commit_with(&req, admit, |id| {
            self.approve_one(sessions, &req.session_id, id, &root, &req.request_id)
        })?;
        if result.undo_token.is_some() {
            self.watch_hold();
        }
        Ok(result)
    }
    /// Only a new request has to pass `admit`. A known one gets its answer,
    /// or resumes, whatever changed around it since.
    fn commit_with(
        &self,
        req: &CommitSelection,
        admit: impl FnOnce() -> Result<()>,
        approve: impl Fn(&str) -> Result<approval::Approved>,
    ) -> Result<CommitResult> {
        ensure!(!req.request_id.is_empty(), "Missing request id");
        let payload = Payload::new(req)?;
        let reused = || {
            Refusal::new(
                409,
                "This request id was already used for a different commit",
            )
        };
        let _committing = self.committing.lock().unwrap();
        let mut record = {
            let mut index = self.decide()?;
            // The newest record is the last one that may hold a discard, so a
            // resumed request moves to the end.
            let seq = index.commits.values().map(|r| r.seq).max().unwrap_or(0) + 1;
            let record = match index.commits.get(&req.request_id) {
                Some(record) if record.payload != payload => return Err(reused().into()),
                Some(record) if record.phase != CommitPhase::Approving => {
                    return Ok(record.result(now_ms()))
                }
                Some(record) => Record {
                    seq,
                    session_id: req.session_id.clone(),
                    ..record.clone()
                },
                None => {
                    if let Some(completed) = Completed::load(&self.root, &req.request_id)? {
                        if completed.payload_sha256 != payload.sha256()? {
                            return Err(reused().into());
                        }
                        return Ok(completed.result);
                    }
                    admit()?;
                    Record {
                        seq,
                        request_id: req.request_id.clone(),
                        session_id: req.session_id.clone(),
                        payload,
                        phase: CommitPhase::Approving,
                        saved: vec![],
                        failed: vec![],
                        skipped: vec![],
                        discarded: vec![],
                        undo_token: None,
                        server_deadline_ms: None,
                        restored: vec![],
                    }
                }
            };
            // Starting a commit is what ends the previous undo window.
            self.finalize(&mut index)?;
            index.record(&self.root, record.clone())?;
            record
        };
        for id in record.unresolved() {
            let outcome = approve(&id);
            record.failed.retain(|failure| failure.digest != id);
            match outcome {
                Ok(approved) if approved.fresh => record.saved.push(approved.decision),
                Ok(approved) => record.skipped.push(CommitSkipped {
                    digest: id,
                    reason: CommitSkipReason::AlreadySaved {
                        path: approved.decision.path,
                    },
                }),
                Err(error) => record.failed.push(CommitFailure {
                    digest: id,
                    retryable: !error.is::<approval::Terminal>(),
                    error: error.to_string(),
                }),
            }
            self.review_index
                .lock()
                .unwrap()
                .record(&self.root, record.clone())?;
        }
        if record.failed.is_empty() {
            self.hold(&mut record)?;
        }
        Ok(record.result(now_ms()))
    }
    /// Discards the whole reject list in one journal write. The undo window
    /// starts only once that write is durable, so none of it is lost to a
    /// slow disk or a crash.
    fn hold(&self, record: &mut Record) -> Result<()> {
        let mut index = self.decide()?;
        for id in &record.payload.reject {
            let reason = if !valid_digest(id) {
                CommitSkipReason::Missing
            } else if self.intent(id).try_exists()? {
                CommitSkipReason::Conflict {
                    reason: "Approval in progress".into(),
                }
            } else if let Some(decision) = self.saved_decision(id)? {
                CommitSkipReason::AlreadySaved {
                    path: decision.path,
                }
            } else if !index.is_visible(id) {
                CommitSkipReason::Missing
            } else {
                record.discarded.push(id.clone());
                continue;
            };
            record.skipped.push(CommitSkipped {
                digest: id.clone(),
                reason,
            });
        }
        if record.discarded.is_empty() {
            record.phase = CommitPhase::Finalized;
            return index.record(&self.root, record.clone());
        }
        record.phase = CommitPhase::Held;
        record.undo_token = Some(crate::generate_token()?);
        index.record(&self.root, record.clone())?;
        index.hold = Some(Hold::from(&*record));
        self.count(&index);
        self.expire_at(&mut index, now_ms());
        record.clone_from(index.hold().expect("current hold"));
        Ok(())
    }
    pub fn undo(&self, sessions: &Sessions, req: UndoDiscardRequest) -> Result<UndoResult> {
        sessions.discovery_context(&req.session_id)?;
        self.undo_token(&req.undo_token)
    }
    /// The review index lock decides between an undo and the deadline.
    fn undo_token(&self, token: &str) -> Result<UndoResult> {
        self.undo_held(&mut *self.decide()?, token)
    }
    fn undo_held(&self, index: &mut ReviewIndex, token: &str) -> Result<UndoResult> {
        let Some(mut record) = index
            .commits
            .values()
            .find(|record| record.undo_token.as_deref() == Some(token))
            .cloned()
        else {
            return Ok(UndoResult {
                restored: vec![],
                expired: true,
            });
        };
        if record.phase == CommitPhase::Held {
            record.phase = CommitPhase::Finalized;
            record.restored = std::mem::take(&mut record.discarded);
            index.record(&self.root, record.clone())?;
            index.hold = None;
            self.count(index);
        }
        Ok(UndoResult {
            expired: record.restored.is_empty(),
            restored: record
                .restored
                .into_iter()
                .filter(|id| index.is_visible(id))
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use staging::tests::{png, service, staged};

    impl Discovery {
        /// Commits with any destination allowed.
        fn commit_any(
            &self,
            req: &CommitSelection,
            approve: impl Fn(&str) -> Result<approval::Approved>,
        ) -> Result<CommitResult> {
            self.commit_with(req, || Ok(()), approve)
        }
        /// Undoes as if the clock showed `now`.
        fn undo_at(&self, token: &str, now: u64) -> Result<UndoResult> {
            let mut index = self.review_index.lock().unwrap();
            self.expire_at(&mut index, now);
            self.undo_held(&mut index, token)
        }
    }
    fn request(id: &str, approve: &[String], reject: &[String]) -> CommitSelection {
        CommitSelection {
            session_id: "session".into(),
            request_id: id.into(),
            destination_id: "out".into(),
            approve: approve.to_vec(),
            reject: reject.to_vec(),
            grace_ms: 0,
        }
    }
    /// Approves into `out` without a catalog session.
    fn approve<'a>(
        service: &'a Discovery,
        out: &'a Path,
        request_id: &'a str,
    ) -> impl Fn(&str) -> Result<approval::Approved> + 'a {
        move |id| service.approve_into(out, id, request_id)
    }
    fn never(_: &str) -> Result<approval::Approved> {
        panic!("nothing to approve")
    }
    fn visible(service: &Discovery) -> Vec<String> {
        let index = service.review_index.lock().unwrap();
        index.visible().map(|item| item.digest.clone()).collect()
    }
    fn sorted(ids: &[String]) -> Vec<String> {
        ids.iter()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
    fn fixture(sizes: &[u32]) -> (tempfile::TempDir, PathBuf, Arc<Discovery>, Vec<String>) {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        fs::create_dir(&out).unwrap();
        let service = service(&tmp.path().join("state"));
        let ids = staged(&service, sizes);
        (tmp, out, service, ids)
    }
    fn rejections(service: &Discovery) -> usize {
        fs::read_to_string(service.root.join("rejected.jsonl")).map_or(0, |log| log.lines().count())
    }
    fn files(service: &Discovery, id: &str) -> bool {
        let image = service.pending(id, "png").exists();
        assert_eq!(image, service.pending(id, "json").exists());
        image
    }

    #[test]
    fn discovery_commit_refuses_repeated_digests() {
        let (_tmp, _, service, ids) = fixture(&[10, 11]);
        let twice = [ids[0].clone(), ids[0].clone()];
        for (approve, reject) in [
            (&ids[..1], &ids[..]),
            (&twice[..], &ids[1..]),
            (&ids[1..], &twice[..]),
        ] {
            let error = service
                .commit_any(&request("r", approve, reject), never)
                .unwrap_err();
            assert!(error.downcast_ref::<Refusal>().is_none(), "{error}");
        }
        assert_eq!(visible(&service), sorted(&ids));
        assert!(!service.root.join("commits").exists());
    }

    #[test]
    fn discovery_failed_approval_discards_nothing_and_resumes() {
        let (_tmp, out, service, ids) = fixture(&[10, 11, 12, 13]);
        let req = request("r", &ids[..2], &ids[2..]);
        let calls = Mutex::new(vec![]);
        let flaky = |fail: bool| {
            let (service, out, ids, calls) = (&service, &out, &ids, &calls);
            move |id: &str| {
                calls.lock().unwrap().push(id.to_owned());
                // The slow part must not eat into the undo window.
                std::thread::sleep(Duration::from_millis(60));
                ensure!(!fail || id != ids[1], "No space left on device");
                approve(service, out, "r")(id)
            }
        };
        let failed = service.commit_any(&req, flaky(true)).unwrap();
        assert_eq!(failed.saved.len(), 1);
        assert_eq!(failed.failed.len(), 1);
        assert!(failed.failed[0].retryable && failed.failed[0].digest == ids[1]);
        assert!(failed.discarded.is_empty() && failed.undo_token.is_none());
        assert_eq!(failed.server_deadline_ms, None);
        assert_eq!(rejections(&service), 0);
        assert_eq!(visible(&service).len(), 3);
        // Another payload under this id is refused, list order is not.
        let other = request("r", &ids[..1], &ids[2..]);
        let error = service.commit_any(&other, never).unwrap_err();
        assert_eq!(error.downcast_ref::<Refusal>().unwrap().status, 409);

        calls.lock().unwrap().clear();
        let mut again = req.clone();
        again.reject.reverse();
        again.session_id = "reconnected".into();
        let before = now_ms();
        let done = service.commit_any(&again, flaky(false)).unwrap();
        assert_eq!(*calls.lock().unwrap(), [ids[1].clone()]);
        assert_eq!((done.saved.len(), done.failed.len()), (2, 0));
        assert_eq!(done.discarded, sorted(&ids[2..]));
        assert!(done.server_deadline_ms.unwrap() >= before + MIN_GRACE_MS + 60);
        assert!((59_000..=60_000).contains(&done.remaining_ms.unwrap()));
        assert!(visible(&service).is_empty() && service.pending_count() == 0);
        for (id, size) in ids.iter().zip([10, 11]) {
            assert_eq!(fs::read(out.join(format!("{id}.png"))).unwrap(), png(size));
        }
        let replay = service.commit_any(&req, never).unwrap();
        assert_eq!(replay.undo_token, done.undo_token);
        assert_eq!(
            (replay.saved, replay.discarded),
            (done.saved, done.discarded)
        );
        let held = service.held().unwrap();
        assert_eq!((held.saved, held.discarded), (2, 2));
        assert_eq!(held.destination_id, "out");
    }

    #[test]
    fn discovery_commit_classifies_every_digest() {
        let (_tmp, out, service, ids) = fixture(&[10, 11, 12, 13, 14]);
        let gone = "0".repeat(64);
        // One image was saved before, and one approval never finished.
        approve(&service, &out, "earlier")(&ids[0]).unwrap();
        approve(&service, &out, "earlier")(&ids[4]).unwrap();
        let stuck = service.intent(&ids[1]);
        save(&stuck, &serde_json::json!({})).unwrap();
        let lost = request("lost", std::slice::from_ref(&gone), &ids[2..3]);
        let result = service
            .commit_any(&lost, approve(&service, &out, "lost"))
            .unwrap();
        assert_eq!(result.failed.len(), 1);
        assert_eq!(result.failed[0].error, "No longer staged");
        assert!(!result.failed[0].retryable && result.discarded.is_empty());
        // A terminal failure is not tried again.
        assert_eq!(service.commit_any(&lost, never).unwrap().failed.len(), 1);

        let elsewhere = out.join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        let reject = [
            ids[1].clone(),
            ids[2].clone(),
            ids[4].clone(),
            gone.clone(),
            "junk".into(),
        ];
        let result = service
            .commit_any(
                &request("mixed", &[ids[0].clone(), ids[3].clone()], &reject),
                approve(&service, &elsewhere, "mixed"),
            )
            .unwrap();
        assert!(result.failed.is_empty());
        assert_eq!(result.saved.len(), 1);
        assert_eq!(result.discarded, [ids[2].clone()]);
        let reason = |id: &str| {
            let skip = result.skipped.iter().find(|skip| skip.digest == id);
            skip.unwrap().reason.clone()
        };
        let saved = |id: &str| CommitSkipReason::AlreadySaved {
            path: Some(out.join(format!("{id}.png")).to_string_lossy().into_owned()),
        };
        assert_eq!(reason(&ids[0]), saved(&ids[0]));
        assert_eq!(reason(&ids[4]), saved(&ids[4]));
        assert!(!elsewhere.join(format!("{}.png", ids[0])).exists());
        assert_eq!(
            reason(&ids[1]),
            CommitSkipReason::Conflict {
                reason: "Approval in progress".into()
            }
        );
        assert_eq!(reason(&gone), CommitSkipReason::Missing);
        assert_eq!(reason("junk"), CommitSkipReason::Missing);
        assert!(files(&service, &ids[1]));
    }

    #[test]
    fn discovery_held_images_keep_their_slots_and_cannot_be_staged_again() {
        let (_tmp, out, service, ids) = fixture(&[10, 11]);
        let result = service.commit_any(&request("r", &[], &ids), never).unwrap();
        assert_eq!(result.discarded.len(), 2);
        assert!(ids.iter().all(|id| files(&service, id)));
        assert_eq!(rejections(&service), 0);
        assert!(!service
            .stage(&png(10), "https://example.org/new", "test", || false)
            .unwrap());
        assert!(service.seen("https://example.org/11.png#again"));
        {
            let index = service.review_index.lock().unwrap();
            assert!(index.capacity_for(1022, 0).unwrap());
            assert!(!index.capacity_for(1023, 0).unwrap());
            let held: u64 = ids.iter().map(|id| index.pending[id].bytes).sum();
            assert!(index.capacity_for(0, (4 << 30) - held).unwrap());
            assert!(!index.capacity_for(0, (4 << 30) - held + 1).unwrap());
        }
        // Single decisions and reads see them as decided.
        let error = service.open_original(&ids[0]).unwrap_err();
        assert_eq!(error.downcast_ref::<Refusal>().unwrap().status, 410);
        assert!(approve(&service, &out, "single")(&ids[0]).is_err());
        assert!(!service.intent(&ids[0]).exists());
        let now = result.server_deadline_ms.unwrap();
        service.expire_at(&mut service.review_index.lock().unwrap(), now - 1);
        assert!(service.held().is_some());
        service.expire_at(&mut service.review_index.lock().unwrap(), now);
        assert!(service.held().is_none());
        assert!(ids.iter().all(|id| !files(&service, id)));
        assert_eq!(rejections(&service), 2);
        let index = service.review_index.lock().unwrap();
        assert!(index.capacity_for(1024, 4 << 30).unwrap());
        drop(index);
        assert!(!service
            .stage(&png(10), "https://example.org/new", "test", || false)
            .unwrap());
        let finished = service.commit_any(&request("r", &[], &ids), never).unwrap();
        assert_eq!(finished.discarded.len(), 2);
        assert_eq!((finished.undo_token, finished.remaining_ms), (None, None));
    }

    #[test]
    fn discovery_undo_restores_and_the_next_commit_ends_the_window() {
        let (_tmp, _, service, ids) = fixture(&[10, 11, 12]);
        let first = service
            .commit_any(&request("a", &[], &ids[..2]), never)
            .unwrap();
        let token = first.undo_token.unwrap();
        for _ in 0..2 {
            let undo = service.undo_at(&token, now_ms()).unwrap();
            assert_eq!(undo.restored, sorted(&ids[..2]));
            assert!(!undo.expired);
        }
        assert_eq!(visible(&service), sorted(&ids));
        assert_eq!((service.pending_count(), rejections(&service)), (3, 0));
        // The undone request is finished and does not discard again.
        let replay = service
            .commit_any(&request("a", &[], &ids[..2]), never)
            .unwrap();
        assert!(replay.discarded.is_empty() && service.held().is_none());

        let second = service
            .commit_any(&request("b", &[], &ids[..1]), never)
            .unwrap();
        service
            .commit_any(&request("c", &[], &ids[1..2]), never)
            .unwrap();
        assert!(!files(&service, &ids[0]) && files(&service, &ids[1]));
        for token in [second.undo_token.as_deref().unwrap(), "", "unknown"] {
            assert_eq!(
                service.undo_at(token, now_ms()).unwrap(),
                UndoResult {
                    restored: vec![],
                    expired: true
                }
            );
        }
    }

    #[test]
    fn discovery_undo_and_expiry_never_both_win() {
        let (_tmp, _, service, _) = fixture(&[]);
        for size in 10..40 {
            let ids = staged(&service, &[size]);
            let held = service
                .commit_any(&request(&size.to_string(), &[], &ids), never)
                .unwrap();
            let token = held.undo_token.unwrap();
            let deadline = held.server_deadline_ms.unwrap();
            let before = rejections(&service);
            let undo = std::thread::scope(|scope| {
                scope.spawn(|| {
                    service.expire_at(&mut service.review_index.lock().unwrap(), deadline)
                });
                service.undo_at(&token, deadline - 1).unwrap()
            });
            assert_eq!(undo.expired, undo.restored.is_empty());
            assert_eq!(files(&service, &ids[0]), !undo.expired);
            assert_eq!(visible(&service).contains(&ids[0]), !undo.expired);
            assert_eq!(
                rejections(&service) - before,
                usize::from(undo.expired),
                "{undo:?}"
            );
        }
    }

    /// Opens the same state twice, as a restart after a crash does.
    #[test]
    fn discovery_commit_journal_recovers_at_every_phase() {
        let (tmp, out, first, ids) = fixture(&[10, 11, 12, 13, 14]);
        let state = tmp.path().join("state");
        let req = request("r", &ids[..2], &ids[2..4]);
        let crashed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            first.commit_any(&req, |id| {
                assert!(id != sorted(&ids[..2])[1], "crash between approvals");
                approve(&first, &out, "r")(id)
            })
        }));
        assert!(crashed.is_err());
        drop(first);
        let second = service(&state);
        assert!(second.held().is_none());
        assert_eq!((visible(&second).len(), rejections(&second)), (4, 0));
        let done = second
            .commit_any(&req, approve(&second, &out, "r"))
            .unwrap();
        assert_eq!((done.saved.len(), done.discarded.len()), (2, 2));
        drop(second);

        // A hold with time left is armed again, and still undoable.
        let third = service(&state);
        let held = third.held().unwrap();
        assert_eq!(Some(&held.undo_token), done.undo_token.as_ref());
        assert_eq!((held.saved, held.discarded), (2, 2));
        assert!(held.remaining_ms > 50_000);
        assert_eq!(visible(&third), [ids[4].clone()]);
        assert_eq!(third.pending_count(), 1);
        assert!(!third
            .stage(&png(12), "https://example.org/new", "test", || false)
            .unwrap());
        drop(third);

        // One whose deadline passed while the host was down is final, also
        // when the crash came in the middle of its cleanup.
        let path = first_record(&state);
        let mut record: Record = load(&path).unwrap();
        for phase in [CommitPhase::Held, CommitPhase::Finalized] {
            record.phase = phase;
            record.server_deadline_ms = Some(now_ms() - 1);
            save(&path, &record).unwrap();
            let copy = tmp.path().join(format!("{phase:?}"));
            copy_dir(&state, &copy);
            let fourth = service(&copy);
            assert!(fourth.held().is_none());
            assert!(ids[2..4].iter().all(|id| !files(&fourth, id)));
            assert_eq!(rejections(&fourth), 2);
            assert_eq!(visible(&fourth), [ids[4].clone()]);
            let undo = fourth.undo_at(&held.undo_token, now_ms()).unwrap();
            assert!(undo.expired && undo.restored.is_empty());
        }
    }
    fn first_record(state: &Path) -> PathBuf {
        journal(&state.join("discovery/commits"), "r")
    }
    fn copy_dir(from: &Path, to: &Path) {
        for entry in walkdir::WalkDir::new(from).into_iter().flatten() {
            let target = to.join(entry.path().strip_prefix(from).unwrap());
            if entry.file_type().is_dir() {
                fs::create_dir_all(target).unwrap();
            } else if entry.file_type().is_file() {
                fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    #[test]
    fn discovery_resumed_commit_keeps_its_hold_over_later_records() {
        let (tmp, out, first, ids) = fixture(&[10, 11, 12]);
        let req = request("old", &ids[..1], &ids[1..2]);
        let failed = first
            .commit_any(&req, |_| anyhow::bail!("Disk full"))
            .unwrap();
        assert!(failed.failed[0].retryable);
        first
            .commit_any(&request("new", &[], &ids[2..]), never)
            .unwrap();
        let resumed = first
            .commit_any(&req, approve(&first, &out, "old"))
            .unwrap();
        assert_eq!(resumed.discarded, ids[1..2]);
        drop(first);
        let second = service(&tmp.path().join("state"));
        assert_eq!(second.held().map(|h| h.undo_token), resumed.undo_token);
        assert!(files(&second, &ids[1]) && !files(&second, &ids[2]));
    }

    #[test]
    fn discovery_commit_journal_is_bounded() {
        let (_tmp, _, service, ids) = fixture(&[10]);
        service
            .commit_any(&request("held", &[], &ids), never)
            .unwrap();
        for n in 0..MAX_RECORDS + 5 {
            service
                .commit_any(&request(&n.to_string(), &[], &[]), never)
                .unwrap();
        }
        let files = service.root.join("commits").read_dir().unwrap();
        let files = files
            .flatten()
            .filter(|entry| entry.path().is_file())
            .count();
        assert_eq!(files, MAX_RECORDS);
        let index = service.review_index.lock().unwrap();
        assert_eq!(index.commits.len(), MAX_RECORDS);
        assert!(index.commits.contains_key(&(MAX_RECORDS + 4).to_string()));
    }

    fn status(error: &anyhow::Error) -> Option<u16> {
        error
            .downcast_ref::<Refusal>()
            .map(|refusal| refusal.status)
    }

    #[test]
    fn discovery_request_ids_stay_taken_after_the_journal_is_compacted() {
        let (tmp, _, first, ids) = fixture(&[10, 11, 12]);
        // One request that can still be resumed is older than all others.
        let stuck = request("stuck", &ids[2..], &[]);
        first
            .commit_any(&stuck, |_| anyhow::bail!("Disk full"))
            .unwrap();
        let req = request("1", &[], &ids[..1]);
        let held = first.commit_any(&req, never).unwrap();
        for n in 0..MAX_RECORDS + 1 {
            first
                .commit_any(&request(&format!("filler {n}"), &[], &[]), never)
                .unwrap();
        }
        let second = service(&tmp.path().join("state"));
        for service in [&first, &second] {
            {
                let index = service.review_index.lock().unwrap();
                assert_eq!(index.commits.len(), MAX_RECORDS);
                assert!(!index.commits.contains_key("1"));
                assert_eq!(index.commits["stuck"].phase, CommitPhase::Approving);
            }
            let changed = request("1", &[], &ids[1..2]);
            let error = service.commit_any(&changed, never).unwrap_err();
            assert_eq!(status(&error), Some(409));
            let replay = service.commit_any(&req, never).unwrap();
            assert_eq!(
                replay,
                CommitResult {
                    undo_token: None,
                    remaining_ms: None,
                    ..held.clone()
                }
            );
            assert!(files(service, &ids[1]));
        }
        assert_eq!(
            first
                .commit_any(&stuck, |_| anyhow::bail!("Still full"))
                .unwrap()
                .failed
                .len(),
            1
        );
    }

    #[test]
    fn discovery_unfinished_records_are_never_compacted() {
        let (tmp, _, first, ids) = fixture(&[10]);
        let request = |n: usize| request(&n.to_string(), &ids, &[]);
        let full = |_: &str| -> Result<approval::Approved> { anyhow::bail!("Disk full") };
        for n in 0..MAX_RECORDS + 6 {
            first.commit_any(&request(n), full).unwrap();
        }
        let second = service(&tmp.path().join("state"));
        let index = second.review_index.lock().unwrap();
        assert_eq!(index.commits.len(), MAX_RECORDS + 6);
        assert!(index
            .commits
            .values()
            .all(|record| record.phase == CommitPhase::Approving));
    }

    #[test]
    fn discovery_known_requests_are_answered_before_the_destination_is_checked() {
        let (_tmp, out, service, ids) = fixture(&[10, 11, 12]);
        let gone = || anyhow::bail!("Unknown destination");
        let req = request("r", &ids[..1], &ids[1..2]);
        // A new request needs its destination, and leaves no trace without.
        let error = service.commit_with(&req, gone, never).unwrap_err();
        assert!(error.to_string().contains("Unknown destination"));
        assert!(!service.root.join("commits").exists());
        let done = service
            .commit_any(&req, approve(&service, &out, "r"))
            .unwrap();
        let replay = service.commit_with(&req, gone, never).unwrap();
        assert_eq!(
            (replay.saved, replay.undo_token),
            (done.saved, done.undo_token.clone())
        );
        let mut changed = req;
        changed.destination_id = "elsewhere".into();
        let error = service.commit_with(&changed, gone, never).unwrap_err();
        assert_eq!(status(&error), Some(409));
        // A refused new request does not end the undo window either.
        let next = request("next", &ids[2..], &[]);
        assert!(service.commit_with(&next, gone, never).is_err());
        assert_eq!(service.held().map(|held| held.undo_token), done.undo_token);
    }

    #[test]
    fn discovery_unarmed_hold_recovers_with_its_full_window() {
        let (tmp, _, first, ids) = fixture(&[10]);
        let mut req = request("r", &[], &ids);
        req.grace_ms = 90_000;
        let done = first.commit_any(&req, never).unwrap();
        drop(first);
        let state = tmp.path().join("state");
        let path = first_record(&state);
        let mut record: Record = load(&path).unwrap();
        assert_eq!(record.server_deadline_ms, done.server_deadline_ms);
        // The crash came right after the discard was journaled.
        record.server_deadline_ms = None;
        assert_eq!(record.remaining_ms(now_ms()), 90_000);
        save(&path, &record).unwrap();
        let before = now_ms();
        let second = service(&state);
        let armed = load::<Record>(&path).unwrap().server_deadline_ms.unwrap();
        assert!(armed >= before + 90_000);
        let held = second.held().unwrap();
        assert!(held.remaining_ms > 80_000);
        assert!(files(&second, &ids[0]) && visible(&second).is_empty());
        let undo = second.undo_token(&held.undo_token).unwrap();
        assert_eq!(undo.restored, ids);
    }

    #[test]
    fn discovery_undo_reads_the_clock_after_it_got_the_lock() {
        let (_tmp, _, service, ids) = fixture(&[10]);
        let held = service.commit_any(&request("r", &[], &ids), never).unwrap();
        let token = held.undo_token.unwrap();
        let mut index = service.review_index.lock().unwrap();
        index.commits.get_mut("r").unwrap().server_deadline_ms = Some(now_ms() + 150);
        std::thread::scope(|scope| {
            let undo = scope.spawn(|| service.undo_token(&token).unwrap());
            std::thread::sleep(Duration::from_millis(400));
            drop(index);
            assert!(undo.join().unwrap().expired);
        });
        assert!(!files(&service, &ids[0]));
    }

    /// A directory that can be searched and written but not opened lets a
    /// rename through and then fails its sync, except for root.
    #[cfg(unix)]
    fn break_sync(dir: &Path, broken: bool) {
        use std::os::unix::fs::PermissionsExt;
        let mode = if broken { 0o300 } else { 0o700 };
        fs::set_permissions(dir, fs::Permissions::from_mode(mode)).unwrap();
    }
    #[cfg(unix)]
    fn root_user() -> bool {
        // SAFETY: geteuid has no preconditions.
        unsafe { libc::geteuid() == 0 }
    }

    #[cfg(unix)]
    #[test]
    fn discovery_undo_is_refused_while_an_expiry_is_ambiguous() {
        if root_user() {
            return;
        }
        let (_tmp, _, service, ids) = fixture(&[10, 11]);
        let held = service
            .commit_any(&request("r", &[], &ids[..1]), never)
            .unwrap();
        let token = held.undo_token.unwrap();
        {
            let mut index = service.review_index.lock().unwrap();
            index.commits.get_mut("r").unwrap().server_deadline_ms = Some(now_ms() - 1);
        }
        let commits = service.root.join("commits");
        break_sync(&commits, true);
        for _ in 0..2 {
            assert!(service.undo_token(&token).is_err());
            // The queue stays readable and keeps the discard hidden.
            let index = service.view().unwrap();
            assert_eq!(index.visible().count(), 1);
        }
        break_sync(&commits, false);
        assert!(service.undo_token(&token).unwrap().expired);
        assert!(!files(&service, &ids[0]));
        assert_eq!(visible(&service), ids[1..]);
    }

    #[cfg(unix)]
    #[test]
    fn discovery_ambiguous_journal_writes_are_settled_from_disk() {
        if root_user() {
            return;
        }
        let (tmp, _, service, ids) = fixture(&[10, 11]);
        let commits = service.root.join("commits");
        fs::create_dir(&commits).unwrap();
        let broken = |broken| break_sync(&commits, broken);
        let on_disk = || -> Record { load(&first_record(&tmp.path().join("state"))).unwrap() };
        let agree = |phase: CommitPhase| {
            let index = service.decide().unwrap();
            let (memory, disk) = (&index.commits["r"], on_disk());
            assert_eq!((memory.phase, disk.phase), (phase, phase));
            assert_eq!(memory.server_deadline_ms, disk.server_deadline_ms);
            assert_eq!(memory.discarded, disk.discarded);
        };
        let req = request("r", &[], &ids[..1]);

        // The discard reached the disk although its write failed.
        let mut record = {
            broken(true);
            assert!(service.commit_any(&req, never).is_err());
            // Nothing is decided while the journal cannot be read back.
            let reject = RejectRequest {
                session_id: "s".into(),
                digest: ids[1].clone(),
                request_id: "single".into(),
            };
            assert!(service.reject_one(reject).is_err());
            assert!(service.commit_any(&req, never).is_err());
            broken(false);
            agree(CommitPhase::Approving);
            on_disk()
        };
        record.phase = CommitPhase::Held;
        record.discarded = ids[..1].to_vec();
        record.undo_token = Some("token".into());
        broken(true);
        {
            let mut index = service.review_index.lock().unwrap();
            assert!(index.record(&service.root, record).is_err());
            assert_eq!(index.commits["r"].phase, CommitPhase::Approving);
        }
        broken(false);
        agree(CommitPhase::Held);
        assert_eq!(visible(&service), ids[1..]);
        assert_eq!(service.pending_count(), 1);
        let replay = service.commit_any(&req, never).unwrap();
        assert_eq!(replay.undo_token.as_deref(), Some("token"));

        // So did an undo.
        broken(true);
        {
            let mut index = service.review_index.lock().unwrap();
            assert!(service.undo_held(&mut index, "token").is_err());
        }
        broken(false);
        agree(CommitPhase::Finalized);
        assert_eq!(visible(&service), sorted(&ids));
        assert_eq!(service.pending_count(), 2);
        assert!(service.held().is_none());
        let undo = service.undo_token("token").unwrap();
        assert_eq!(undo.restored, ids[..1]);
        assert_eq!(rejections(&service), 0);
    }

    #[cfg(unix)]
    #[test]
    fn discovery_reconciled_first_hold_is_watched() {
        if root_user() {
            return;
        }
        let (_tmp, _, service, ids) = fixture(&[10]);
        let rejection = request("r", &[], &ids);
        let mut record = {
            let mut approval = rejection.clone();
            approval.approve = ids.clone();
            approval.reject.clear();
            service
                .commit_any(&approval, |_| anyhow::bail!("stop in Approving"))
                .unwrap();
            service.review_index.lock().unwrap().commits["r"].clone()
        };
        let commits = service.root.join("commits");
        record.payload = Payload::new(&rejection).unwrap();
        record.payload.grace_ms = 50;
        record.phase = CommitPhase::Held;
        record.discarded = ids.clone();
        record.undo_token = Some("token".into());
        break_sync(&commits, true);
        assert!(service
            .review_index
            .lock()
            .unwrap()
            .record(&service.root, record)
            .is_err());
        break_sync(&commits, false);
        assert!(service.held().is_some());
        let deadline = Instant::now() + Duration::from_secs(3);
        while files_exist(&service, &ids[0]) {
            assert!(
                Instant::now() < deadline,
                "reconciled hold never expired via background watcher"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(rejections(&service), 1);
    }

    #[test]
    fn discovery_background_expiry_finalizes_without_a_request() {
        let (_tmp, _, service, ids) = fixture(&[10]);
        service.commit_any(&request("r", &[], &ids), never).unwrap();
        {
            let mut index = service.review_index.lock().unwrap();
            index.commits.get_mut("r").unwrap().server_deadline_ms = Some(now_ms() + 300);
        }
        service.watch_hold();
        let end = Instant::now() + Duration::from_secs(10);
        while files_exist(&service, &ids[0]) {
            assert!(Instant::now() < end);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(rejections(&service), 1);
    }
    fn files_exist(service: &Discovery, id: &str) -> bool {
        service.pending(id, "json").exists()
    }
}
