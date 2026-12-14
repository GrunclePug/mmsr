//! One running search: the budget every provider call reserves from before it
//! is sent, the shared fetch queue, and the progress derived from both.
use super::*;
use std::{
    collections::{HashSet, VecDeque},
    sync::{atomic::AtomicBool, Condvar},
};

/// Candidates waiting for a fetch, over all pools.
const QUEUE: usize = 16;
const WAIT: Duration = Duration::from_millis(50);
const STARTING: &str = "Starting";

pub(super) struct Fetch {
    pub pool: usize,
    pub candidate: CrawlCandidate,
}
#[derive(Default)]
struct Pool {
    /// `terminal` is derived: see [`Crawl::snapshot`].
    progress: PoolProgress,
    unresolved: usize,
    /// Why listing ended. What it queued until then is still fetched.
    listed: Option<PoolEnd>,
    /// Why not even queued candidates can be fetched any more.
    cut: Option<PoolEnd>,
}
impl Pool {
    fn end(&self) -> Option<&PoolEnd> {
        self.cut.as_ref().or(self.listed.as_ref())
    }
}
#[derive(Default)]
struct State {
    started: Option<Instant>,
    message: String,
    spent: CrawlUsage,
    reserved: CrawlUsage,
    /// Reservations whose unused part may still come back.
    open: usize,
    /// Canonical addresses some pool has taken in this run.
    claimed: HashSet<String>,
    queue: VecDeque<Fetch>,
    /// Fetches not yet staged or skipped, and the size of those downloaded.
    unstaged: (usize, u64),
    pools: Vec<Pool>,
    queue_full: bool,
    /// Ends the whole run.
    failed: Option<String>,
    /// Ends the run in error only when no pool got further.
    pool_failure: Option<String>,
}
pub(super) struct Crawl {
    pub task_id: String,
    budget: CrawlBudget,
    /// Set by the scheduler, also when the session closes.
    halted: Arc<AtomicBool>,
    cancelled: AtomicBool,
    /// Held by whoever stages an image, sends a provider call or takes the
    /// final state, and by a cancel before it answers. Once the run is over
    /// this says whether it was cancelled.
    boundary: Mutex<Option<bool>>,
    state: Mutex<State>,
    changed: Condvar,
}

/// Budget set aside for one provider call. Dropping it unsettled charges all
/// of it, because the call may have used all of it.
pub(super) struct Reservation<'a> {
    crawl: &'a Crawl,
    pub grant: CrawlUsage,
}
impl Reservation<'_> {
    pub fn budget(&self) -> CrawlBudget {
        CrawlBudget {
            pages: self.grant.pages,
            candidates: self.grant.candidates,
            bytes: self.grant.bytes,
            millis: (self.crawl.remaining().as_millis() as u64).max(1),
        }
    }
    /// Charges what the call used and returns the rest.
    pub fn settle(mut self, used: CrawlUsage) -> Result<()> {
        ensure!(
            used.pages <= self.grant.pages
                && used.candidates <= self.grant.candidates
                && used.bytes <= self.grant.bytes,
            "Crawler exceeded budget"
        );
        let mut state = self.crawl.state.lock().unwrap();
        subtract(&mut state.reserved, self.grant);
        self.grant = used;
        add(&mut state.reserved, used);
        Ok(())
    }
}
impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        let mut state = self.crawl.state.lock().unwrap();
        subtract(&mut state.reserved, self.grant);
        add(&mut state.spent, self.grant);
        state.open -= 1;
        self.crawl.changed.notify_all();
    }
}
fn add(total: &mut CrawlUsage, usage: CrawlUsage) {
    total.pages += usage.pages;
    total.candidates += usage.candidates;
    total.bytes += usage.bytes;
}
fn subtract(total: &mut CrawlUsage, usage: CrawlUsage) {
    total.pages -= usage.pages;
    total.candidates -= usage.candidates;
    total.bytes -= usage.bytes;
}

impl Crawl {
    pub fn new(
        task_id: String,
        budget: CrawlBudget,
        halted: Arc<AtomicBool>,
        pools: impl IntoIterator<Item = String>,
    ) -> Self {
        let pools: Vec<_> = pools
            .into_iter()
            .map(|entry_id| Pool {
                progress: PoolProgress {
                    entry_id,
                    ..Default::default()
                },
                ..Default::default()
            })
            .collect();
        Self {
            task_id,
            budget,
            halted,
            cancelled: AtomicBool::new(false),
            boundary: Mutex::default(),
            state: Mutex::new(State {
                message: STARTING.into(),
                pools,
                ..Default::default()
            }),
            changed: Condvar::new(),
        }
    }
    /// Starts the clock. Work before this does not count against the budget.
    pub fn begin(&self, message: &str) {
        let mut state = self.state.lock().unwrap();
        state.started = Some(Instant::now());
        state.message = if message.is_empty() {
            STARTING
        } else {
            message
        }
        .into();
    }
    fn elapsed(&self, state: &State) -> Duration {
        state
            .started
            .map_or(Duration::ZERO, |start| start.elapsed())
    }
    fn time_left(&self, state: &State) -> Duration {
        Duration::from_millis(self.budget.millis).saturating_sub(self.elapsed(state))
    }
    pub fn remaining(&self) -> Duration {
        self.time_left(&self.state.lock().unwrap())
    }
    pub fn deadline(&self) -> Instant {
        Instant::now() + self.remaining()
    }
    /// Stops the run. Once this returns true nothing more is sent or staged
    /// and the run ends as cancelled. It returns false when the run had
    /// already ended otherwise.
    pub fn cancel(&self) -> bool {
        // Whoever waits for the boundary sees the flag as soon as they get
        // it, so at most the one already holding it finishes first.
        self.cancelled.store(true, Ordering::Release);
        let ended = *self.boundary.lock().unwrap();
        self.changed.notify_all();
        ended.unwrap_or(true)
    }
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || self.halted.load(Ordering::Acquire)
    }
    /// Runs `act` unless the run was cancelled. No cancel is answered while
    /// it runs.
    pub fn admit<T>(&self, act: impl FnOnce() -> T) -> Option<T> {
        let _boundary = self.boundary.lock().unwrap();
        (!self.cancelled()).then(act)
    }
    /// Why no further call may be sent, if that is so.
    fn refusal(&self, state: &State) -> Option<PoolEnd> {
        if self.cancelled() {
            Some(PoolEnd::Cancelled)
        } else if let Some(error) = &state.failed {
            Some(PoolEnd::Error(error.clone()))
        } else if state.queue_full {
            Some(PoolEnd::QueueFull)
        } else if self.time_left(state).is_zero() {
            Some(PoolEnd::Budget)
        } else {
            None
        }
    }
    pub fn stopped(&self) -> Option<PoolEnd> {
        self.refusal(&self.state.lock().unwrap())
    }
    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed.wait_timeout(state, WAIT).unwrap().0
    }
    /// Sets aside `want` before a call is sent. While other calls may still
    /// return what they do not use this waits for the full amount; after that
    /// it grants whatever is left. Pages are never shrunk.
    pub fn reserve(&self, want: CrawlUsage) -> Result<Reservation<'_>, PoolEnd> {
        let mut state = self.state.lock().unwrap();
        loop {
            if let Some(end) = self.refusal(&state) {
                return Err(end);
            }
            let used = |of: fn(&CrawlUsage) -> u64| of(&state.spent) + of(&state.reserved);
            let pages = self.budget.pages as u64 - used(|u| u.pages.into());
            let candidates = self.budget.candidates as u64 - used(|u| u.candidates.into());
            let bytes = self.budget.bytes - used(|u| u.bytes);
            let enough = pages >= want.pages.into()
                && candidates >= want.candidates.into()
                && bytes >= want.bytes;
            if enough || state.open == 0 {
                let grant = CrawlUsage {
                    pages: want.pages,
                    candidates: candidates.min(want.candidates.into()) as u32,
                    bytes: bytes.min(want.bytes),
                };
                if pages < want.pages.into()
                    || (want.candidates > 0 && grant.candidates == 0)
                    || (want.bytes > 0 && grant.bytes == 0)
                {
                    return Err(PoolEnd::Budget);
                }
                add(&mut state.reserved, grant);
                state.open += 1;
                return Ok(Reservation { crawl: self, grant });
            }
            state = self.wait(state);
        }
    }
    pub fn usage(&self) -> CrawlUsage {
        let state = self.state.lock().unwrap();
        let mut usage = state.spent;
        add(&mut usage, state.reserved);
        usage
    }
    /// Keeps the candidates no pool of this run has taken yet.
    pub fn claim(&self, candidates: &mut Vec<CrawlCandidate>) {
        let mut state = self.state.lock().unwrap();
        candidates.retain(|c| state.claimed.insert(staging::canonical(&c.url)));
    }
    pub fn pool(&self, pool: usize, change: impl FnOnce(&mut PoolProgress)) {
        change(&mut self.state.lock().unwrap().pools[pool].progress);
    }
    pub fn say(&self, message: impl Into<String>) {
        self.state.lock().unwrap().message = message.into();
    }
    /// A remark that must not hide a more specific message.
    pub fn mention(&self, message: &str) {
        let mut state = self.state.lock().unwrap();
        if state.message == STARTING {
            state.message = message.into();
        }
    }
    /// Ends the run because the review queue takes no more images.
    pub fn fill(&self) {
        self.state.lock().unwrap().queue_full = true;
        self.changed.notify_all();
    }
    pub fn fail(&self, error: &anyhow::Error) {
        let mut state = self.state.lock().unwrap();
        state.failed.get_or_insert_with(|| error.to_string());
        self.changed.notify_all();
    }
    /// Ends a pool because its provider is gone.
    pub fn fail_pool(&self, pool: usize, error: &anyhow::Error) {
        let mut state = self.state.lock().unwrap();
        state.pool_failure.get_or_insert_with(|| error.to_string());
        cut(&mut state, pool, PoolEnd::Error(error.to_string()));
    }
    /// Records why no more of a pool is listed. Its queued candidates are
    /// still fetched while the budget allows.
    pub fn listed(&self, pool: usize, reason: PoolEnd) {
        self.state.lock().unwrap().pools[pool].listed = Some(reason);
        self.changed.notify_all();
    }
    pub fn is_cut(&self, pool: usize) -> bool {
        self.state.lock().unwrap().pools[pool].cut.is_some()
    }
    /// Queues a candidate, waiting while the queue is full. Returns false
    /// once the pool can make no progress.
    pub fn push(&self, fetch: Fetch) -> bool {
        let mut state = self.state.lock().unwrap();
        loop {
            if self.refusal(&state).is_some() || state.pools[fetch.pool].cut.is_some() {
                return false;
            }
            if state.queue.len() < QUEUE {
                state.pools[fetch.pool].unresolved += 1;
                state.queue.push_back(fetch);
                self.changed.notify_all();
                return true;
            }
            state = self.wait(state);
        }
    }
    /// The next candidate to fetch, once `room` says the review queue can
    /// take it along with every fetch still undecided.
    pub fn next(&self, room: impl Fn(usize, u64) -> Result<bool>) -> Option<Fetch> {
        let mut state = self.state.lock().unwrap();
        loop {
            if let Some(reason) = self.refusal(&state) {
                for fetch in std::mem::take(&mut state.queue) {
                    cut(&mut state, fetch.pool, reason.clone());
                    state.pools[fetch.pool].unresolved -= 1;
                }
                self.changed.notify_all();
                return None;
            }
            while let Some(fetch) = state
                .queue
                .front()
                .map(|fetch| fetch.pool)
                .filter(|pool| state.pools[*pool].cut.is_some())
                .and_then(|_| state.queue.pop_front())
            {
                state.pools[fetch.pool].unresolved -= 1;
                self.changed.notify_all();
            }
            if state.queue.is_empty() {
                if state.pools.iter().all(|pool| pool.listed.is_some()) {
                    return None;
                }
            } else {
                let (count, bytes) = state.unstaged;
                match room(count + 1, bytes.saturating_add(1)) {
                    Ok(true) => {
                        state.unstaged.0 += 1;
                        self.changed.notify_all();
                        return state.queue.pop_front();
                    }
                    // One of the undecided fetches may still be skipped.
                    Ok(false) if count > 0 => {}
                    Ok(false) => {
                        state.queue_full = true;
                        continue;
                    }
                    Err(error) => {
                        state.failed.get_or_insert_with(|| error.to_string());
                        continue;
                    }
                }
            }
            state = self.wait(state);
        }
    }
    pub fn downloaded(&self, bytes: u64) {
        self.state.lock().unwrap().unstaged.1 += bytes;
    }
    /// Closes a fetch taken from [`Crawl::next`].
    pub fn resolve(&self, pool: usize, downloaded: u64, outcome: Resolved) {
        let mut state = self.state.lock().unwrap();
        state.unstaged.0 -= 1;
        state.unstaged.1 -= downloaded;
        state.pools[pool].unresolved -= 1;
        match outcome {
            Resolved::Staged => {
                state.pools[pool].progress.staged += 1;
                if state.message == STARTING {
                    state.message.clear();
                }
            }
            Resolved::Skipped(reason) => {
                state.pools[pool].progress.skipped += 1;
                state.message = reason;
            }
            Resolved::QueueFull => {
                state.queue_full = true;
                cut(&mut state, pool, PoolEnd::QueueFull);
            }
            Resolved::Dropped(reason) => cut(&mut state, pool, reason),
        }
        self.changed.notify_all();
    }
    pub fn snapshot(&self, finished: bool) -> DiscoveryJob {
        let cancelled = self.cancelled();
        let usage = self.usage();
        let state = self.state.lock().unwrap();
        let pools: Vec<_> = state
            .pools
            .iter()
            .map(|pool| PoolProgress {
                terminal: pool.end().filter(|_| pool.unresolved == 0).cloned(),
                ..pool.progress.clone()
            })
            .collect();
        let total = |of: fn(&PoolProgress) -> u32| pools.iter().map(of).sum();
        let error = state
            .failed
            .as_ref()
            .or(state.pool_failure.as_ref().filter(|_| {
                state
                    .pools
                    .iter()
                    .all(|pool| matches!(pool.end(), Some(PoolEnd::Error(_))))
            }))
            .filter(|_| finished && !cancelled)
            .cloned();
        let message = if finished && cancelled {
            "Cancelled".into()
        } else if state.queue_full {
            staging::QUEUE_FULL.into()
        } else if finished && state.started.is_some() && self.time_left(&state).is_zero() {
            "Search time used up".into()
        } else if finished && state.message == STARTING {
            String::new()
        } else {
            state.message.clone()
        };
        DiscoveryJob {
            task_id: self.task_id.clone(),
            usage,
            budget: self.budget,
            elapsed_ms: (self.elapsed(&state).as_millis() as u64).min(self.budget.millis),
            staged: total(|pool| pool.staged),
            skipped: total(|pool| pool.skipped),
            message,
            finished,
            cancelled,
            error,
            pools,
        }
    }
    /// The final state. A cancel that arrives later finds nothing to stop.
    pub fn finish(&self) -> DiscoveryJob {
        let mut ended = self.boundary.lock().unwrap();
        let job = self.snapshot(true);
        *ended = Some(job.cancelled);
        job
    }
}
pub(super) enum Resolved {
    Staged,
    Skipped(String),
    QueueFull,
    /// Not decided: the run or the pool stopped first.
    Dropped(PoolEnd),
}
fn cut(state: &mut State, pool: usize, reason: PoolEnd) {
    state.pools[pool].cut.get_or_insert(reason);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn crawl(budget: CrawlBudget, pools: usize) -> Crawl {
        let crawl = Crawl::new(
            "job".into(),
            budget,
            Arc::default(),
            (0..pools).map(|n| n.to_string()),
        );
        crawl.begin("");
        crawl
    }
    fn usage(pages: u32, candidates: u32, bytes: u64) -> CrawlUsage {
        CrawlUsage {
            pages,
            candidates,
            bytes,
        }
    }
    fn candidate(url: &str) -> CrawlCandidate {
        CrawlCandidate {
            url: url.into(),
            preview_url: None,
            provider_data: Default::default(),
        }
    }
    fn room(_: usize, _: u64) -> Result<bool> {
        Ok(true)
    }

    #[test]
    fn discovery_reservations_charge_use_or_everything() {
        let crawl = crawl(
            CrawlBudget {
                pages: 2,
                candidates: 10,
                bytes: 100,
                millis: 60_000,
            },
            1,
        );
        let first = crawl.reserve(usage(1, 6, 40)).unwrap();
        assert_eq!(crawl.usage(), usage(1, 6, 40));
        assert_eq!(first.budget().bytes, 40);
        first.settle(usage(1, 2, 10)).unwrap();
        assert_eq!(crawl.usage(), usage(1, 2, 10));
        // A continuation is free except for its candidates.
        let free = crawl.reserve(usage(0, 3, 0)).unwrap();
        assert_eq!(free.grant, usage(0, 3, 0));
        free.settle(usage(0, 3, 0)).unwrap();
        // A lost reply keeps the whole reservation.
        drop(crawl.reserve(usage(0, 0, 50)).unwrap());
        assert_eq!(crawl.usage(), usage(1, 5, 60));
        // So does a provider that claims more than it was given.
        assert!(crawl
            .reserve(usage(0, 0, 10))
            .unwrap()
            .settle(usage(0, 0, 11))
            .is_err());
        assert_eq!(crawl.usage(), usage(1, 5, 70));
        // With nothing in flight the rest is granted, then refused.
        let rest = crawl.reserve(usage(1, 100, 100)).unwrap();
        assert_eq!(rest.grant, usage(1, 5, 30));
        drop(rest);
        for want in [usage(1, 0, 0), usage(0, 1, 0), usage(0, 0, 1)] {
            assert_eq!(crawl.reserve(want).err(), Some(PoolEnd::Budget));
        }
        assert_eq!(crawl.usage(), usage(2, 10, 100));
    }

    /// Random calls from many threads, a third of them lost or lying.
    #[test]
    fn discovery_budget_is_never_exceeded_under_contention_and_lost_replies() {
        let budget = CrawlBudget {
            pages: 40,
            candidates: 300,
            bytes: 5_000,
            millis: 60_000,
        };
        for seed in 1..=8u64 {
            let crawl = crawl(budget, 1);
            let real = Mutex::new(CrawlUsage::default());
            std::thread::scope(|scope| {
                for worker in 0..10u64 {
                    let (crawl, real) = (&crawl, &real);
                    scope.spawn(move || {
                        let mut random = (seed * 1_000 + worker) | 1;
                        let mut below = |n: u64| {
                            random ^= random << 13;
                            random ^= random >> 7;
                            random ^= random << 17;
                            random % n
                        };
                        for _ in 0..60 {
                            let want = if worker < 4 {
                                let fresh = below(2);
                                usage(fresh as u32, 20, fresh * 100)
                            } else {
                                usage(0, 0, 400)
                            };
                            let Ok(call) = crawl.reserve(want) else {
                                continue;
                            };
                            let grant = call.grant;
                            let used = usage(
                                grant.pages,
                                below(u64::from(grant.candidates) + 1) as u32,
                                below(grant.bytes + 1),
                            );
                            add(&mut real.lock().unwrap(), used);
                            let shown = crawl.usage();
                            assert!(
                                shown.pages <= budget.pages
                                    && shown.candidates <= budget.candidates
                                    && shown.bytes <= budget.bytes,
                                "{shown:?}"
                            );
                            match below(3) {
                                0 => drop(call),
                                1 => {
                                    let mut lie = used;
                                    lie.bytes = grant.bytes + 1;
                                    assert!(call.settle(lie).is_err());
                                }
                                _ => call.settle(used).unwrap(),
                            }
                        }
                    });
                }
            });
            let (real, shown) = (*real.lock().unwrap(), crawl.usage());
            assert!(real.pages <= shown.pages && real.candidates <= shown.candidates);
            assert!(real.bytes <= shown.bytes && shown.bytes <= budget.bytes);
            assert_eq!(crawl.state.lock().unwrap().reserved, usage(0, 0, 0));
        }
    }

    #[test]
    fn discovery_reservation_waits_for_refunds_before_shrinking() {
        let crawl = crawl(
            CrawlBudget {
                bytes: 100,
                ..Default::default()
            },
            1,
        );
        let first = crawl.reserve(usage(0, 0, 80)).unwrap();
        std::thread::scope(|scope| {
            let second = scope.spawn(|| crawl.reserve(usage(0, 0, 80)).unwrap().grant);
            std::thread::sleep(Duration::from_millis(80));
            assert!(!second.is_finished());
            first.settle(usage(0, 0, 5)).unwrap();
            assert_eq!(second.join().unwrap(), usage(0, 0, 80));
        });
    }

    #[test]
    fn discovery_claims_one_canonical_url_across_pools() {
        let crawl = crawl(CrawlBudget::default(), 2);
        let mut first = vec![
            candidate("https://example.org/a"),
            candidate("https://EXAMPLE.org:443/a#view"),
            candidate("https://example.org/b"),
        ];
        crawl.claim(&mut first);
        assert_eq!(first.len(), 2);
        let mut second = vec![
            candidate("https://example.org/b#again"),
            candidate("https://example.org/c"),
        ];
        crawl.claim(&mut second);
        assert_eq!(second.len(), 1);
        assert!(second[0].url.ends_with("/c"));
    }

    #[test]
    fn discovery_pool_is_terminal_only_after_its_fetches() {
        let crawl = crawl(CrawlBudget::default(), 2);
        let push = |pool| {
            crawl.push(Fetch {
                pool,
                candidate: candidate("https://example.org"),
            })
        };
        assert!(push(0) && push(0) && push(1));
        let down = anyhow::anyhow!("down");
        crawl.fail_pool(1, &down);
        assert!(!push(1));
        crawl.listed(0, PoolEnd::Done);
        crawl.listed(1, PoolEnd::Done);
        let fetch = crawl.next(room).unwrap();
        assert_eq!(crawl.snapshot(false).pools[0].terminal, None);
        crawl.resolve(fetch.pool, 0, Resolved::Staged);
        let fetch = crawl.next(room).unwrap();
        assert_eq!(fetch.pool, 0);
        crawl.resolve(0, 0, Resolved::Dropped(PoolEnd::Budget));
        // The failed pool's queued image is not fetched.
        assert!(crawl.next(room).is_none());
        let job = crawl.finish();
        assert_eq!(job.pools[0].terminal, Some(PoolEnd::Budget));
        assert_eq!(job.pools[1].terminal, Some(PoolEnd::Error("down".into())));
        assert_eq!((job.staged, job.error), (1, None));
    }

    /// Listing can run out of pages or fail while queued images can still be
    /// fetched.
    #[test]
    fn discovery_ended_listing_still_drains_its_queue() {
        for end in [PoolEnd::Budget, PoolEnd::Error("page 2 failed".into())] {
            let crawl = crawl(
                CrawlBudget {
                    pages: 1,
                    ..Default::default()
                },
                1,
            );
            crawl
                .reserve(usage(1, 100, 10))
                .unwrap()
                .settle(usage(1, 3, 10))
                .unwrap();
            for n in 0..3 {
                assert!(crawl.push(Fetch {
                    pool: 0,
                    candidate: candidate(&n.to_string()),
                }));
            }
            assert_eq!(
                crawl.reserve(usage(1, 100, 10)).err(),
                Some(PoolEnd::Budget)
            );
            crawl.listed(0, end.clone());
            for _ in 0..3 {
                let fetch = crawl.next(room).unwrap();
                assert_eq!(crawl.snapshot(false).pools[0].terminal, None);
                drop(crawl.reserve(usage(0, 0, 5)).unwrap());
                crawl.resolve(fetch.pool, 0, Resolved::Staged);
            }
            assert!(crawl.next(room).is_none());
            let job = crawl.finish();
            assert_eq!((job.staged, job.error), (3, None));
            assert_eq!(job.pools[0].terminal, Some(end));
        }
    }

    #[test]
    fn discovery_full_queue_waits_for_undecided_fetches() {
        let crawl = crawl(CrawlBudget::default(), 1);
        for n in 0..3 {
            assert!(crawl.push(Fetch {
                pool: 0,
                candidate: candidate(&n.to_string()),
            }));
        }
        crawl.listed(0, PoolEnd::Done);
        let one = |count: usize, _: u64| Ok(count <= 1);
        crawl.next(one).unwrap();
        std::thread::scope(|scope| {
            let next = scope.spawn(|| crawl.next(one).is_some());
            std::thread::sleep(Duration::from_millis(80));
            assert!(!next.is_finished());
            crawl.resolve(0, 0, Resolved::Skipped("small".into()));
            assert!(next.join().unwrap());
        });
        crawl.resolve(0, 0, Resolved::Staged);
        assert!(crawl.next(|_, _| Ok(false)).is_none());
        let job = crawl.finish();
        assert_eq!(job.pools[0].terminal, Some(PoolEnd::QueueFull));
        assert_eq!((job.staged, job.skipped, job.error), (1, 1, None));
        assert!(job.message.contains("Review queue full"));
    }

    #[test]
    fn discovery_cancel_waits_for_the_publisher_and_blocks_the_next() {
        let crawl = crawl(CrawlBudget::default(), 1);
        let staged = AtomicUsize::new(0);
        let acknowledged = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (entered, inside) = std::sync::mpsc::channel();
            let (release, released) = std::sync::mpsc::channel::<()>();
            let (crawl, staged, acknowledged) = (&crawl, &staged, &acknowledged);
            scope.spawn(move || {
                crawl.admit(|| {
                    entered.send(()).unwrap();
                    released.recv().unwrap();
                    assert!(!acknowledged.load(Ordering::SeqCst));
                    staged.fetch_add(1, Ordering::SeqCst);
                })
            });
            inside.recv().unwrap();
            for _ in 0..4 {
                scope.spawn(|| crawl.admit(|| staged.fetch_add(1, Ordering::SeqCst)));
            }
            let cancel = scope.spawn(|| {
                crawl.cancel();
                let before = staged.load(Ordering::SeqCst);
                acknowledged.store(true, Ordering::SeqCst);
                before
            });
            while !crawl.cancelled() {
                std::thread::yield_now();
            }
            assert!(!cancel.is_finished());
            release.send(()).unwrap();
            assert_eq!(cancel.join().unwrap(), 1);
        });
        assert!(crawl.admit(|| ()).is_none());
        assert_eq!(staged.load(Ordering::SeqCst), 1);
        assert_eq!(
            crawl.reserve(usage(1, 1, 1)).err(),
            Some(PoolEnd::Cancelled)
        );
        let job = crawl.finish();
        assert!(job.finished && job.cancelled && job.error.is_none());
    }

    /// The answer to a cancel and the final state agree, whoever comes first.
    #[test]
    fn discovery_cancel_answers_agree_with_the_final_state() {
        for round in 0..400 {
            let crawl = crawl(CrawlBudget::default(), 1);
            crawl.fail(&anyhow::anyhow!("broken"));
            let start = std::sync::Barrier::new(2);
            let (stopped, job) = std::thread::scope(|scope| {
                let cancel = scope.spawn(|| {
                    start.wait();
                    crawl.cancel()
                });
                start.wait();
                if round % 2 == 0 {
                    std::thread::yield_now();
                }
                let job = crawl.finish();
                (cancel.join().unwrap(), job)
            });
            assert_eq!(stopped, job.cancelled);
            assert_eq!(job.error.is_none(), job.cancelled);
        }
        let ended = crawl(CrawlBudget::default(), 1);
        assert!(!ended.finish().cancelled);
        assert!(!ended.cancel());
        let stopped = crawl(CrawlBudget::default(), 1);
        assert!(stopped.cancel());
        assert!(stopped.finish().cancelled);
        assert!(stopped.cancel());
    }

    #[test]
    fn discovery_cancelled_run_sends_no_reserved_call() {
        let crawl = crawl(CrawlBudget::default(), 1);
        let call = crawl.reserve(usage(1, 100, 10)).unwrap();
        assert!(crawl.cancel());
        let mut sent = false;
        let result = dispatch(Some(&crawl), || {
            sent = true;
            Ok(())
        });
        assert!(!sent && matches!(result, Err(CallError::Unsent(_))));
        call.settle(CrawlUsage::default()).unwrap();
        assert_eq!(crawl.usage(), CrawlUsage::default());
    }
}
