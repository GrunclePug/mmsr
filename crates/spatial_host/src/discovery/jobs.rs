use super::*;
#[derive(Clone)]
pub(super) struct Plan {
    pub run: DiscoveryRun,
    pub revision: u64,
    pub pools: Vec<(String, SourceEntry, Provider)>,
}
#[derive(Default)]
pub(super) struct Runs {
    previews: std::collections::VecDeque<(String, Plan)>,
    finished: std::collections::VecDeque<(String, String)>,
    jobs: BTreeMap<(String, String), DiscoveryJob>,
}
impl Runs {
    fn finish(&mut self, key: (String, String), job: DiscoveryJob) {
        self.finished.push_back(key.clone());
        self.jobs.insert(key, job);
        if self.finished.len() > 32 {
            self.jobs.remove(&self.finished.pop_front().unwrap());
        }
    }
    pub fn remember(&mut self, id: String, p: Plan) {
        if self.previews.len() >= 64 {
            self.previews.pop_front();
        }
        self.previews.push_back((id, p))
    }
    pub fn jobs(&self, id: &str) -> Vec<DiscoveryJob> {
        self.jobs
            .iter()
            .filter(|((s, _), _)| s == id)
            .map(|(_, job)| job.clone())
            .collect()
    }
}
struct Budget {
    deadline: Instant,
    remaining: CrawlBudget,
}
impl Budget {
    fn next(&self) -> Result<CrawlBudget> {
        let millis = self
            .deadline
            .saturating_duration_since(Instant::now())
            .as_millis() as u64;
        ensure!(millis > 0, "Discovery timed out");
        Ok(CrawlBudget {
            millis,
            ..self.remaining
        })
    }
    fn debit(&mut self, job: &mut DiscoveryJob, usage: CrawlUsage) -> Result<()> {
        let r = &mut self.remaining;
        ensure!(
            usage.pages <= r.pages && usage.candidates <= r.candidates && usage.bytes <= r.bytes,
            "Crawler exceeded budget"
        );
        r.pages -= usage.pages;
        r.candidates -= usage.candidates;
        r.bytes -= usage.bytes;
        job.usage.pages += usage.pages;
        job.usage.candidates += usage.candidates;
        job.usage.bytes += usage.bytes;
        Ok(())
    }
}
impl Discovery {
    pub fn start(
        self: &Arc<Self>,
        sessions: &Sessions,
        req: StartDiscovery,
    ) -> Result<DiscoveryJob> {
        let ctx = sessions.discovery_context(&req.session_id)?;
        ensure!(!req.request_id.is_empty(), "Missing request id");
        let key = (req.session_id.clone(), req.request_id);
        let mut runs = self.runs.lock().unwrap();
        if let Some(job) = runs.jobs.get(&key) {
            return Ok(job.clone());
        }
        let plan = runs
            .previews
            .iter()
            .find(|(id, p)| id == &req.preview_id && p.run.session_id == req.session_id)
            .context("Preview again")?
            .1
            .clone();
        ensure!(
            !plan.pools.is_empty() && plan.revision == self.revision()?,
            "Preview again"
        );
        let providers = self.providers()?;
        for (_, entry, provider) in &plan.pools {
            ensure!(
                providers.get(&entry.plugin_id) == Some(provider),
                "Crawler changed. Preview again."
            );
            if entry.entry_id.starts_with("catalog:") {
                ensure!(
                    ctx.sources.iter().enumerate().any(|(i, e)| entry.entry_id
                        == format!("catalog:{i}:{}", digest(&serde_json::to_vec(e).unwrap()))),
                    "Catalog changed. Preview again."
                );
            }
        }
        let task_id = format!("discovery:{}", self.supervisor.id());
        let permit = self
            .scheduler
            .try_permit(ctx.session, &task_id, "Discover images", Lane::Source, 0)
            .context("Discovery is busy")?;
        let job = DiscoveryJob {
            task_id,
            usage: Default::default(),
            staged: 0,
            skipped: 0,
            message: "Starting".into(),
            finished: false,
            error: None,
        };
        runs.jobs.insert(key.clone(), job.clone());
        let service = self.clone();
        let mut progress = job.clone();
        std::thread::spawn(move || {
            let update = |j: &DiscoveryJob| {
                service
                    .scheduler
                    .progress(ctx.session, &j.task_id, j.usage.candidates.into(), 500);
                service
                    .runs
                    .lock()
                    .unwrap()
                    .jobs
                    .insert(key.clone(), j.clone());
            };
            let result = service.execute(plan, &permit, &mut progress, update);
            progress.finished = true;
            if let Err(e) = result {
                progress.error = Some(e.to_string());
                service
                    .scheduler
                    .failed(ctx.session, &progress.task_id, e.to_string())
            } else {
                service.scheduler.finished(ctx.session, &progress.task_id)
            }
            service.runs.lock().unwrap().finish(key, progress);
        });
        Ok(job)
    }
    fn check_run(
        &self,
        permit: &Permit,
        budget: &Budget,
        entry: &SourceEntry,
        provider: &Provider,
    ) -> Result<()> {
        ensure!(!permit.cancelled(), "Cancelled");
        budget.next()?;
        ensure!(
            self.providers()?.get(&entry.plugin_id) == Some(provider),
            "Crawler changed. Preview again."
        );
        Ok(())
    }
    fn execute(
        &self,
        plan: Plan,
        permit: &Permit,
        job: &mut DiscoveryJob,
        update: impl Fn(&DiscoveryJob),
    ) -> Result<()> {
        let mut budget = Budget {
            deadline: Instant::now() + Duration::from_millis(CrawlBudget::default().millis),
            remaining: Default::default(),
        };
        for (label, entry, provider) in plan.pools {
            let mut cursor = None;
            while budget.remaining.pages > 0
                && budget.remaining.candidates > 0
                && budget.remaining.bytes > 0
            {
                if let Err(e) = self.review_index.lock().unwrap().capacity(1) {
                    job.message = e.to_string();
                    return Ok(());
                }
                let page = self.rpc::<CrawlerEnumerateResult>(
                    &entry.plugin_id,
                    &provider,
                    CRAWLER_ENUMERATE,
                    &CrawlerEnumerateParams {
                        pool: entry.clone(),
                        query: plan.run.query.clone(),
                        cursor,
                        limit: budget.remaining.candidates,
                        budget: budget.next()?,
                        preview_only: false,
                    },
                    budget.deadline,
                    Some(permit),
                );
                let page = match page.and_then(|mut page| {
                    ensure!(
                        page.candidates.len() <= budget.remaining.candidates as usize
                            && page.usage.bytes <= MAX_PAGE_BYTES,
                        "Invalid crawler page"
                    );
                    // Already reviewed URLs cost page bandwidth, but do not
                    // consume the run's allowance for new image candidates.
                    let count = page.candidates.len() as u32;
                    page.candidates
                        .retain(|candidate| !self.seen(&candidate.url));
                    let known = count - page.candidates.len() as u32;
                    job.skipped += known;
                    if known > 0 && job.message == "Starting" {
                        job.message = "Already reviewed or pending".into();
                    }
                    budget.debit(
                        job,
                        CrawlUsage {
                            pages: page.usage.pages.max(1),
                            candidates: page.usage.candidates.max(count) - known,
                            bytes: page.usage.bytes,
                        },
                    )?;
                    Ok(page)
                }) {
                    Ok(page) => page,
                    Err(e) => {
                        self.check_run(permit, &budget, &entry, &provider)?;
                        budget.debit(
                            job,
                            CrawlUsage {
                                pages: 1,
                                ..Default::default()
                            },
                        )?;
                        job.skipped += 1;
                        job.message = format!("Pool {label} skipped: {e}");
                        update(job);
                        break;
                    }
                };
                update(job);
                for candidate in page.candidates {
                    if budget.remaining.bytes == 0 {
                        break;
                    }
                    if let Err(error) = self.review_index.lock().unwrap().capacity(1) {
                        job.message = error.to_string();
                        return Ok(());
                    }
                    if self.seen(&candidate.url) {
                        job.skipped += 1;
                        job.message = "Already reviewed or pending".into();
                        continue;
                    }
                    let result = (|| -> Result<bool> {
                        let transfer = staging::Transfer::new(&provider.data)?;
                        let reply: CrawlerFetchResult = self.rpc(
                            &entry.plugin_id,
                            &provider,
                            CRAWLER_FETCH,
                            &CrawlerFetchParams {
                                transfer_id: transfer.id(),
                                pool: entry.clone(),
                                candidate: candidate.clone(),
                                variant: FetchVariant::Original,
                                budget: budget.next()?,
                            },
                            budget.deadline,
                            Some(permit),
                        )?;
                        match reply {
                            CrawlerFetchResult::Skipped { usage, reason } => {
                                budget.debit(job, usage)?;
                                anyhow::bail!("{reason}")
                            }
                            CrawlerFetchResult::Fetched {
                                artifact,
                                mut usage,
                            } => {
                                let bytes = transfer.read(&artifact)?;
                                usage.bytes = usage.bytes.max(bytes.len() as u64);
                                budget.debit(job, usage)?;
                                self.stage(&bytes, &candidate.url, &entry.plugin_id, || {
                                    permit.cancelled() || Instant::now() >= budget.deadline
                                })
                            }
                        }
                    })();
                    match result {
                        Ok(true) => {
                            job.staged += 1;
                            if job.message == "Starting" {
                                job.message.clear();
                            }
                        }
                        Ok(false) => {
                            job.skipped += 1;
                            job.message = "Already reviewed or pending".into();
                        }
                        Err(error) => {
                            self.check_run(permit, &budget, &entry, &provider)?;
                            job.skipped += 1;
                            job.message = error.to_string();
                        }
                    }
                    ensure!(!permit.cancelled(), "Cancelled");
                    ensure!(Instant::now() < budget.deadline, "Discovery timed out");
                    update(job);
                }
                self.check_run(permit, &budget, &entry, &provider)?;
                update(job);
                cursor = page.next_cursor;
                if cursor.is_none() {
                    break;
                }
            }
        }
        Ok(())
    }
}

#[test]
fn discovery_job_history_evicts_only_oldest_terminal_jobs() {
    let mut runs = Runs::default();
    let mut job = DiscoveryJob {
        task_id: "t".into(),
        usage: Default::default(),
        staged: 0,
        skipped: 0,
        message: String::new(),
        finished: false,
        error: None,
    };
    runs.jobs.insert(("s".into(), "live".into()), job.clone());
    job.finished = true;
    for i in 0..80 {
        runs.finish(("s".into(), i.to_string()), job.clone());
    }
    assert_eq!(runs.jobs.len(), 33);
    assert!(!runs.jobs.contains_key(&("s".into(), "47".into())));
    assert!(runs.jobs.contains_key(&("s".into(), "live".into())));
}
