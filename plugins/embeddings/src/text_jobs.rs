//! Text inference for projections, which can take longer than a projection
//! may wait: a daemon that has unloaded its model loads it again first, and a
//! large index takes a while to score. Jobs run one at a time on a connection
//! of their own until they finish. A projection that stops waiting leaves it running, and a later
//! one collects the answer instead of asking the daemon again.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use spatial_sdk::PluginContext;

use super::{Daemon, Scope, TextScoreKey, POLL};
use crate::store::Progress;

/// A failed job is the answer for this long, then a projection asks again.
const FAILURE_TTL: Duration = Duration::from_secs(3);
const FAILURES: usize = 8;

#[derive(Clone, PartialEq, Eq)]
pub(super) enum TextJob {
    Scores(TextScoreKey),
    Embed {
        instruction: String,
        texts: Vec<String>,
    },
}

/// What waiting for a job came to.
pub(super) enum JobOutcome {
    /// A job finished, which may have been the one waited for.
    Finished,
    Failed(String),
    Pending(Progress),
}

/// One job runs at a time, as the daemon runs one model. A newer request
/// replaces the queued one, so a burst of requests costs at most two jobs.
#[derive(Default)]
pub(super) struct TextJobs {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    running: Option<Running>,
    queued: Option<TextJob>,
    failed: VecDeque<(TextJob, String, Instant)>,
    /// Jobs finished so far.
    finished: u64,
}

struct Running {
    job: TextJob,
    started: Instant,
    retrying: Option<String>,
}

impl Running {
    fn new(job: TextJob) -> Self {
        Self {
            job,
            started: Instant::now(),
            retrying: None,
        }
    }
}

impl State {
    fn progress(&self) -> Progress {
        self.running
            .as_ref()
            .map(|running| Progress {
                elapsed: running.started.elapsed(),
                retrying: running.retrying.clone(),
            })
            .unwrap_or_default()
    }
}

impl TextJobs {
    /// The number of jobs finished so far. Read it before looking for an
    /// answer, and pass it to [`Self::wait`].
    pub fn finished(&self) -> u64 {
        self.state.lock().unwrap().finished
    }

    /// Waits until `until` for `job`, which starts unless it is running or
    /// queued. Returns early once any job has finished after `seen`.
    pub fn wait(
        &self,
        daemon: &Arc<Daemon>,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        job: &TextJob,
        seen: u64,
        until: Instant,
    ) -> Result<JobOutcome> {
        let mut state = self.state.lock().unwrap();
        loop {
            scope.check()?;
            if state.finished != seen {
                return Ok(JobOutcome::Finished);
            }
            let now = Instant::now();
            state
                .failed
                .retain(|(_, _, failed)| now.duration_since(*failed) < FAILURE_TTL);
            if let Some((_, error, _)) = state.failed.iter().find(|(failed, ..)| failed == job) {
                return Ok(JobOutcome::Failed(error.clone()));
            }
            match &state.running {
                Some(running) if running.job == *job => {}
                Some(_) => {
                    if state.queued.as_ref() != Some(job) {
                        state.queued = Some(job.clone());
                    }
                }
                None => {
                    state.running = Some(Running::new(job.clone()));
                    let (daemon, ctx) = (Arc::clone(daemon), ctx.detached());
                    let spawned = thread::Builder::new()
                        .name("media-index-text".into())
                        .spawn(move || daemon.text_jobs.run(&daemon, &ctx));
                    if let Err(error) = spawned {
                        state.running = None;
                        return Err(error.into());
                    }
                }
            }
            if now >= until {
                return Ok(JobOutcome::Pending(state.progress()));
            }
            state = self
                .changed
                .wait_timeout(state, POLL.min(until - now))
                .unwrap()
                .0;
        }
    }

    /// How long the running job has taken so far.
    pub fn progress(&self) -> Progress {
        self.state.lock().unwrap().progress()
    }

    /// Notes the error of an attempt that the running job retries.
    pub fn retrying(&self, error: String) {
        if let Some(running) = self.state.lock().unwrap().running.as_mut() {
            running.retrying = Some(error);
        }
    }

    /// Runs the running job, then each queued one.
    fn run(&self, daemon: &Daemon, ctx: &PluginContext) {
        loop {
            let Some(job) = self
                .state
                .lock()
                .unwrap()
                .running
                .as_ref()
                .map(|running| running.job.clone())
            else {
                return;
            };
            // Waiters would wait for a job that panicked for ever.
            let result = catch_unwind(AssertUnwindSafe(|| daemon.run_text_job(ctx, &job)))
                .unwrap_or_else(|_| Err("media-index text inference panicked".into()));
            let mut state = self.state.lock().unwrap();
            state.finished += 1;
            if let Err(error) = result {
                if state.failed.len() == FAILURES {
                    state.failed.pop_front();
                }
                state.failed.push_back((job, error, Instant::now()));
            }
            state.running = state.queued.take().map(Running::new);
            let more = state.running.is_some();
            drop(state);
            self.changed.notify_all();
            if !more {
                return;
            }
        }
    }
}
