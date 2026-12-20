use super::*;
use crawl::{Crawl, Fetch, Resolved};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};

/// Pools listed at once and images fetched at once.
const POOLS: usize = 4;
const FETCHES: usize = 6;
/// Candidates asked for per listing, small enough for every pool to hold a
/// reservation at once. Longer pages continue for free.
const LISTING: u32 = 100;
const BATCH: usize = 8;
/// How long a partial scoring batch waits for more images.
const LINGER: Duration = Duration::from_millis(250);
const KNOWN: &str = "Already reviewed or pending";

#[derive(Clone)]
pub(super) struct Plan {
    pub run: DiscoveryRun,
    pub filters: DiscoveryFilters,
    pub revision: u64,
    pub pools: Vec<(String, SourceEntry, Provider)>,
}
#[derive(Default)]
pub(super) struct Runs {
    previews: std::collections::VecDeque<(String, Plan)>,
    finished: std::collections::VecDeque<(String, String)>,
    jobs: BTreeMap<(String, String), Job>,
}
enum Job {
    Running(Arc<Crawl>),
    Finished(DiscoveryJob),
}
impl Job {
    fn progress(&self) -> DiscoveryJob {
        match self {
            Self::Running(crawl) => crawl.snapshot(false),
            Self::Finished(job) => job.clone(),
        }
    }
}
impl Runs {
    fn finish(&mut self, key: (String, String), job: DiscoveryJob) {
        self.finished.push_back(key.clone());
        self.jobs.insert(key, Job::Finished(job));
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
            .map(|(_, job)| job.progress())
            .collect()
    }
}
struct Download {
    pool: usize,
    image: staging::Prepared,
}
/// What every worker of one run shares.
struct Run<'a> {
    crawl: &'a Crawl,
    plan: &'a Plan,
    catalog: &'a CatalogHashes,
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
        let plan = {
            let runs = self.runs.lock().unwrap();
            if let Some(job) = runs.jobs.get(&key) {
                return Ok(job.progress());
            }
            runs.previews
                .iter()
                .find(|(id, p)| id == &req.preview_id && p.run.session_id == req.session_id)
                .context("Preview again")?
                .1
                .clone()
        };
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
        // Acquire target lease and catalog files OUTSIDE `self.runs` so a
        // second ranked start waiting on a scorer cannot block Cancel.
        let target = plan
            .run
            .target
            .as_ref()
            .map(|target| self.lease(&req.session_id, target))
            .transpose()?;
        let files = sessions.discovery_catalog(&req.session_id, None)?;
        let (crawl, job, permit) = {
            let mut runs = self.runs.lock().unwrap();
            if let Some(job) = runs.jobs.get(&key) {
                return Ok(job.progress());
            }
            ensure!(plan.revision == self.revision()?, "Preview again");
            let task_id = format!("discovery:{}", self.supervisor.id());
            let permit = self
                .scheduler
                .try_permit(ctx.session, &task_id, "Discover images", Lane::Source, 0)
                .context("Discovery is busy")?;
            let crawl = Arc::new(Crawl::new(
                task_id,
                CrawlBudget::default(),
                permit.cancellation(),
                plan.pools
                    .iter()
                    .map(|(_, entry, _)| entry.entry_id.clone()),
            ));
            let job = crawl.snapshot(false);
            runs.jobs.insert(key.clone(), Job::Running(crawl.clone()));
            (crawl, job, permit)
        };
        let service = self.clone();
        std::thread::spawn(move || {
            let _permit = permit;
            if let Err(error) = service.execute(ctx.session, &crawl, &plan, target.as_ref(), files)
            {
                crawl.fail(&error);
            }
            drop(target);
            let job = {
                // Nobody may see the run between its final state and the end
                // of its registration.
                let mut runs = service.runs.lock().unwrap();
                let job = crawl.finish();
                runs.finish(key, job.clone());
                job
            };
            match &job.error {
                Some(error) => service
                    .scheduler
                    .failed(ctx.session, &job.task_id, error.clone()),
                None => service.scheduler.finished(ctx.session, &job.task_id),
            }
        });
        Ok(job)
    }
    /// Stops a search of this session. Once this returns true nothing more is
    /// sent or staged and the search ends as cancelled. It returns false when
    /// the search had already ended, and nothing for an unknown task.
    pub fn cancel(&self, session: &str, task: &str) -> Option<bool> {
        let crawl = {
            let runs = self.runs.lock().unwrap();
            runs.jobs
                .iter()
                .filter(|((owner, _), _)| owner == session)
                .find_map(|(_, job)| match job {
                    Job::Running(crawl) => (crawl.task_id == task).then(|| Ok(crawl.clone())),
                    Job::Finished(job) => (job.task_id == task).then_some(Err(job.cancelled)),
                })?
        };
        // The wait for a publisher must not hold up progress requests.
        Some(crawl.map_or_else(|cancelled| cancelled, |crawl| crawl.cancel()))
    }
    fn execute(
        &self,
        session: u64,
        crawl: &Crawl,
        plan: &Plan,
        target: Option<&targets::Lease>,
        files: CatalogInfo,
    ) -> Result<()> {
        let catalog = prepare_catalog(crawl, files, Duration::from_secs(2))?;
        let run = Run {
            crawl,
            plan,
            catalog: &catalog,
        };
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..POOLS.min(plan.pools.len()) {
                scope.spawn(|| loop {
                    let pool = next.fetch_add(1, Ordering::Relaxed);
                    if pool >= plan.pools.len() {
                        return;
                    }
                    let end = self.list(&run, pool, session).unwrap_or_else(|end| end);
                    crawl.listed(pool, end);
                });
            }
            let scoring = target.map(|target| {
                let (tx, rx) = sync_channel(BATCH);
                let run = &run;
                scope.spawn(move || self.score(run, target, &rx));
                tx
            });
            for _ in 0..FETCHES {
                let (run, scoring) = (&run, scoring.clone());
                scope.spawn(move || {
                    while let Some(fetch) = crawl.next(|count, bytes| {
                        self.review_index.lock().unwrap().capacity_for(count, bytes)
                    }) {
                        self.fetch(run, fetch, scoring.as_ref());
                    }
                });
            }
        });
        Ok(())
    }
    /// Lists one pool page by page. Both variants carry why it ended.
    fn list(&self, run: &Run, pool: usize, session: u64) -> Result<PoolEnd, PoolEnd> {
        let crawl = run.crawl;
        let (label, entry, provider) = &run.plan.pools[pool];
        let skipped = |error: anyhow::Error| {
            if let Some(end) = crawl.stopped() {
                return end;
            }
            crawl.pool(pool, |progress| progress.skipped += 1);
            crawl.say(format!("Pool {label} skipped: {error}"));
            PoolEnd::Error(error.to_string())
        };
        let mut cursor: Option<String> = None;
        // The cursor points into a page that was already paid for.
        let mut continuation = false;
        // That page is gone and must be paid for again, as the same page.
        let mut reread = false;
        loop {
            if crawl.is_cut(pool) {
                return Ok(PoolEnd::Done);
            }
            let room = self.review_index.lock().unwrap().capacity_for(1, 1);
            match room {
                Ok(true) => {}
                Ok(false) => {
                    crawl.fill();
                    return Err(PoolEnd::QueueFull);
                }
                Err(error) => {
                    crawl.fail(&error);
                    return Err(PoolEnd::Error(error.to_string()));
                }
            }
            let reservation = crawl.reserve(CrawlUsage {
                pages: u32::from(!continuation),
                candidates: LISTING,
                bytes: if continuation { 0 } else { MAX_PAGE_BYTES },
            })?;
            let grant = reservation.grant;
            if !continuation && !reread {
                crawl.pool(pool, |progress| progress.page += 1);
            }
            let reply = self.request::<CrawlerEnumerateResult>(
                &entry.plugin_id,
                provider,
                CRAWLER_ENUMERATE,
                &CrawlerEnumerateParams {
                    pool: entry.clone(),
                    query: run.plan.run.query.clone(),
                    cursor: cursor.clone(),
                    limit: grant.candidates,
                    budget: reservation.budget(),
                    preview_only: false,
                },
                crawl.deadline(),
                Some(crawl),
            );
            let page = match reply {
                Ok(mut page) => {
                    let count = page.candidates.len() as u32;
                    let malformed = page.next_is_continuation && page.next_cursor.is_none();
                    let stuck = continuation
                        && page.next_cursor.is_some()
                        && (page.next_cursor == cursor
                            || (page.next_is_continuation && count == 0));
                    if malformed || stuck {
                        // Malformed or stuck continuation: consume the full
                        // reservation rather than refunding it.
                        drop(reservation);
                        self.scheduler.progress(
                            session,
                            &crawl.task_id,
                            crawl.usage().candidates.into(),
                            CrawlBudget::default().candidates.into(),
                        );
                        let message = if malformed {
                            "Crawler returned a malformed continuation"
                        } else {
                            "Crawler repeated a page"
                        };
                        return Err(skipped(anyhow::anyhow!(message)));
                    }
                    let result = reservation.settle(CrawlUsage {
                        pages: page.usage.pages.max(grant.pages),
                        candidates: page.usage.candidates.max(count),
                        bytes: page.usage.bytes,
                    });
                    self.scheduler.progress(
                        session,
                        &crawl.task_id,
                        crawl.usage().candidates.into(),
                        CrawlBudget::default().candidates.into(),
                    );
                    result.map_err(skipped)?;
                    page.candidates.retain(|c| !self.seen(&c.url));
                    crawl.claim(&mut page.candidates);
                    let known = count - page.candidates.len() as u32;
                    crawl.pool(pool, |progress| {
                        progress.pages_total = page.pages_total;
                        progress.enumerated += count;
                        progress.skipped += known;
                    });
                    if known > 0 {
                        crawl.mention(KNOWN);
                    }
                    page
                }
                Err(error) => {
                    reservation
                        .settle(error.listing_cost(grant))
                        .expect("within the reservation");
                    self.check_provider(run, pool)?;
                    return Err(skipped(error.into_inner()));
                }
            };
            self.check_provider(run, pool)?;
            reread = continuation && !page.next_is_continuation && page.candidates.is_empty();
            for candidate in page.candidates {
                if !crawl.push(Fetch { pool, candidate }) {
                    break;
                }
            }
            cursor = page.next_cursor;
            continuation = page.next_is_continuation;
            if cursor.is_none() {
                return Ok(PoolEnd::Done);
            }
        }
    }
    /// Ends the pool when its provider restarted or went away.
    fn check_provider(&self, run: &Run, pool: usize) -> Result<(), PoolEnd> {
        let (_, entry, provider) = &run.plan.pools[pool];
        self.current(&entry.plugin_id, provider).map_err(|error| {
            run.crawl.fail_pool(pool, &error);
            PoolEnd::Error(error.to_string())
        })
    }
    fn fetch(&self, run: &Run, fetch: Fetch, scoring: Option<&SyncSender<Download>>) {
        let Fetch { pool, candidate } = fetch;
        match self.download(run, pool, &candidate) {
            Ok(image) => {
                let download = Download { pool, image };
                match scoring {
                    Some(queue) => {
                        run.crawl.downloaded(download.image.item.bytes);
                        // The scorer empties the queue until every sender is
                        // gone.
                        queue.send(download).expect("running scorer");
                    }
                    None => self.deliver(run, download, 0),
                }
            }
            Err(outcome) => run.crawl.resolve(pool, 0, outcome),
        }
    }
    fn download(
        &self,
        run: &Run,
        pool: usize,
        candidate: &CrawlCandidate,
    ) -> Result<staging::Prepared, Resolved> {
        let crawl = run.crawl;
        let (_, entry, provider) = &run.plan.pools[pool];
        let skip = |error: anyhow::Error| match crawl.stopped() {
            Some(end) => Resolved::Dropped(end),
            None => Resolved::Skipped(error.to_string()),
        };
        if self.seen(&candidate.url) {
            return Err(Resolved::Skipped(KNOWN.into()));
        }
        let transfer = staging::Transfer::new(&provider.data).map_err(skip)?;
        let reservation = crawl
            .reserve(CrawlUsage {
                bytes: MAX_ORIGINAL_BYTES,
                ..Default::default()
            })
            .map_err(Resolved::Dropped)?;
        let grant = reservation.grant;
        let reply = self.request::<CrawlerFetchResult>(
            &entry.plugin_id,
            provider,
            CRAWLER_FETCH,
            &CrawlerFetchParams {
                transfer_id: transfer.id(),
                pool: entry.clone(),
                candidate: candidate.clone(),
                variant: FetchVariant::Original,
                budget: reservation.budget(),
            },
            crawl.deadline(),
            Some(crawl),
        );
        let bytes = match reply {
            Ok(CrawlerFetchResult::Skipped { usage, reason }) => {
                reservation.settle(usage).map_err(skip)?;
                return Err(skip(anyhow::anyhow!(reason)));
            }
            Ok(CrawlerFetchResult::Fetched {
                artifact,
                mut usage,
            }) => {
                let bytes = transfer.read(&artifact);
                if let Ok(bytes) = &bytes {
                    usage.bytes = usage.bytes.max(bytes.len() as u64);
                }
                reservation.settle(usage).map_err(skip)?;
                bytes.map_err(skip)?
            }
            Err(error) => {
                if matches!(error, CallError::Unsent(_)) {
                    reservation
                        .settle(CrawlUsage::default())
                        .expect("within the reservation");
                } else {
                    drop(reservation);
                }
                self.check_provider(run, pool).map_err(Resolved::Dropped)?;
                if grant.bytes < MAX_ORIGINAL_BYTES && crawl.stopped().is_none() {
                    // The download may have failed only for lack of budget.
                    return Err(Resolved::Dropped(PoolEnd::Budget));
                }
                return Err(skip(error.into_inner()));
            }
        };
        crawl.pool(pool, |progress| progress.fetched += 1);
        let image = self
            .prepare(
                &bytes,
                &candidate.url,
                &entry.plugin_id,
                run.catalog,
                || crawl.stopped().is_some(),
            )
            .map_err(skip)?;
        let image = image.ok_or_else(|| Resolved::Skipped(KNOWN.into()))?;
        if let Some(reason) = below_minimum(run.plan.filters, &image.item) {
            return Err(Resolved::Skipped(reason));
        }
        Ok(image)
    }
    /// Stages a downloaded image, unless the run was cancelled meanwhile.
    fn deliver(&self, run: &Run, download: Download, counted: u64) {
        let Download { pool, image } = download;
        let outcome = run
            .crawl
            .admit(|| self.publish(image, run.catalog, || false));
        let outcome = match outcome {
            None => Resolved::Dropped(PoolEnd::Cancelled),
            Some(Ok(staging::PublishOutcome::Staged)) => Resolved::Staged,
            Some(Ok(staging::PublishOutcome::Duplicate)) => Resolved::Skipped(KNOWN.into()),
            Some(Ok(staging::PublishOutcome::QueueFull)) => Resolved::QueueFull,
            Some(Err(error)) => {
                run.crawl.fail(&error);
                Resolved::Dropped(PoolEnd::Error(error.to_string()))
            }
        };
        run.crawl.resolve(pool, counted, outcome);
    }
    /// Scores and stages downloads in batches until every fetch is done.
    fn score(&self, run: &Run, target: &targets::Lease, downloads: &Receiver<Download>) {
        while let Ok(first) = downloads.recv() {
            let until = Instant::now() + LINGER;
            let mut batch = vec![first];
            while batch.len() < BATCH {
                let wait = until.saturating_duration_since(Instant::now());
                match downloads.recv_timeout(wait) {
                    Ok(download) => batch.push(download),
                    Err(_) => break,
                }
            }
            self.score_batch(run, target, batch);
        }
    }
    fn score_batch(&self, run: &Run, target: &targets::Lease, downloads: Vec<Download>) {
        let crawl = run.crawl;
        let stop = || crawl.stopped().is_some();
        let mut batch: BTreeMap<String, Download> = BTreeMap::new();
        for download in downloads {
            let item = &download.image.item;
            if batch.contains_key(&item.digest) {
                crawl.resolve(download.pool, item.bytes, Resolved::Skipped(KNOWN.into()));
            } else {
                batch.insert(item.digest.clone(), download);
            }
        }
        let inputs: Vec<_> = batch
            .iter()
            .map(|(digest, download)| ScoreCandidateInput {
                digest: digest.clone(),
                staged_path: download.image.file.path().to_string_lossy().into_owned(),
            })
            .collect();
        let mut scores = BTreeMap::new();
        let mut failures = BTreeMap::new();
        let mut keep = |scored: Vec<CandidateScore>| {
            scores.extend(
                scored
                    .into_iter()
                    .map(|score| (score.digest.clone(), score)),
            );
        };
        match target.score(inputs.clone(), crawl, &stop) {
            Ok(scored) => keep(scored),
            Err(error) if inputs.len() == 1 => {
                failures.insert(inputs[0].digest.clone(), error);
            }
            // A failed encoder batch can contain healthy images. Retry them
            // one by one while the target can still answer.
            Err(_) => {
                for input in inputs {
                    if stop() || target.check_available(Some(crawl)).is_err() {
                        break;
                    }
                    let digest = input.digest.clone();
                    match target.score(vec![input], crawl, &stop) {
                        Ok(scored) => keep(scored),
                        Err(error) => {
                            failures.insert(digest, error);
                        }
                    }
                }
            }
        }
        if !stop() {
            if let Err(error) = target.check_available(Some(crawl)) {
                crawl.fail(&error);
            }
        }
        // Images that were never judged, because the run ended or the target
        // went away, are staged unscored rather than lost.
        let judged = !stop();
        for (digest, mut download) in batch {
            let bytes = download.image.item.bytes;
            download.image.item.score = scores.remove(&digest);
            match failures.remove(&digest).filter(|_| judged) {
                Some(error) => crawl.resolve(
                    download.pool,
                    bytes,
                    Resolved::Skipped(format!("Scoring skipped: {error}")),
                ),
                None => self.deliver(run, download, bytes),
            }
        }
    }
}
/// Checks `item` against the run's authoritative shared quality filters.
fn below_minimum(filters: DiscoveryFilters, item: &ReviewItem) -> Option<String> {
    let video = spatial_api::review_item_is_video(item);
    filters
        .below_minimum(video, item.width, item.height)
        .then(|| format!("{} × {} below pool minimum", item.width, item.height))
}

fn prepare_catalog(crawl: &Crawl, info: CatalogInfo, limit: Duration) -> Result<CatalogHashes> {
    let catalog = info.fingerprints.compare(
        info.files,
        limit,
        || crawl.cancelled(),
        |k, n| crawl.say(format!("Comparing catalog images ({k}/{n})…")),
    )?;
    crawl.begin(if catalog.partial {
        "Partial catalog comparison"
    } else {
        ""
    });
    Ok(catalog)
}

#[test]
fn discovery_catalog_comparison_is_bounded_before_crawl_deadline() {
    let info = CatalogInfo {
        files: vec!["missing".into(); 100_000],
        ..Default::default()
    };
    let crawl = Crawl::new(
        "t".into(),
        CrawlBudget::default(),
        Arc::default(),
        ["pool".into()],
    );
    let start = Instant::now();
    let catalog = prepare_catalog(&crawl, info, Duration::from_millis(20)).unwrap();
    assert!(catalog.partial);
    assert!(start.elapsed() < Duration::from_secs(2));
    // The comparison took none of the crawl's own time.
    assert!(crawl.deadline() >= start + Duration::from_millis(CrawlBudget::default().millis + 15));
    let job = crawl.snapshot(false);
    assert_eq!(job.message, "Partial catalog comparison");
    assert!(job.elapsed_ms < 1_000 && job.budget == CrawlBudget::default());
}

#[test]
fn discovery_short_side_floor_follows_each_media_type() {
    let item = |width: u32, height: u32, video: bool| ReviewItem {
        digest: format!("{width}x{height}"),
        source_url: "https://example.org/a".into(),
        plugin_id: "test".into(),
        width,
        height,
        format: if video { "mp4" } else { "jpg" }.into(),
        bytes: 1,
        staged_seq: 0,
        score: None,
        dhash: None,
        perceptual_duplicate: false,
        media_type: if video { "video" } else { "image" }.into(),
    };
    let filters = |config: &[(&str, f64)]| {
        let map: ControlValues = config
            .iter()
            .map(|(key, value)| ((*key).into(), spatial_api::ControlValue::Number(*value)))
            .collect();
        DiscoveryFilters::from_config(&map)
    };
    let floors = filters(&[
        ("min_short_side", 1000.),
        ("min_video_short_side", 480.),
        ("min_megapixels", 0.),
    ]);
    assert_eq!(below_minimum(floors, &item(1000, 1000, false)), None);
    assert!(below_minimum(floors, &item(1000, 800, false))
        .is_some_and(|reason| reason.contains("below pool minimum")));
    assert_eq!(below_minimum(floors, &item(1280, 720, true)), None);
    assert!(below_minimum(floors, &item(640, 360, true))
        .is_some_and(|reason| reason.contains("below pool minimum")));
    // Missing floors use canonical DiscoveryFilters defaults (1024 px, 480p, 1.5 MP).
    let bare = filters(&[]);
    assert!(below_minimum(bare, &item(640, 360, true)).is_some());
    assert_eq!(below_minimum(bare, &item(1280, 720, true)), None);
    assert!(below_minimum(bare, &item(1024, 1024, false)).is_some());
    assert_eq!(below_minimum(bare, &item(1600, 1024, false)), None);
    assert!(below_minimum(bare, &item(1000, 1000, false)).is_some());
    // Zero turns the floor off for that media type.
    let off = filters(&[
        ("min_short_side", 0.),
        ("min_video_short_side", 0.),
        ("min_megapixels", 0.),
    ]);
    assert_eq!(below_minimum(off, &item(1, 1, false)), None);
    assert_eq!(below_minimum(off, &item(1, 1, true)), None);
    // Minimum megapixels applies to images only, preserving exact precision.
    let mp = filters(&[
        ("min_short_side", 0.),
        ("min_video_short_side", 0.),
        ("min_megapixels", 2.0),
    ]);
    assert!(below_minimum(mp, &item(1200, 1200, false)).is_some());
    assert_eq!(below_minimum(mp, &item(2000, 1200, false)), None);
    assert_eq!(below_minimum(mp, &item(640, 360, true)), None);
}

#[test]
fn discovery_job_history_evicts_only_oldest_terminal_jobs() {
    let mut runs = Runs::default();
    let crawl = Arc::new(Crawl::new(
        "t".into(),
        CrawlBudget::default(),
        Arc::default(),
        [],
    ));
    runs.jobs
        .insert(("s".into(), "live".into()), Job::Running(crawl.clone()));
    for i in 0..80 {
        runs.finish(("s".into(), i.to_string()), crawl.finish());
    }
    assert_eq!(runs.jobs.len(), 33);
    assert!(!runs.jobs.contains_key(&("s".into(), "47".into())));
    assert!(runs.jobs.contains_key(&("s".into(), "live".into())));
}
