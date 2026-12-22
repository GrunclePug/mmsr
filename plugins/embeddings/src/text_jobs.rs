//! Text inference, which can take longer than a request may wait: a daemon
//! that has unloaded its model loads it again first, one that is starting
//! does not answer yet, and a large index takes a while to score. Jobs run one
//! at a time on a connection of their own until they finish, so no request
//! holds up the others meanwhile. A request that stops waiting leaves its job
//! running, and a later one collects the answer instead of asking the daemon
//! again.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use spatial_sdk::{CancelToken, PluginContext};

use super::{is_retryable, is_timeout, Daemon, NativeSearchKey, Scope, TextScoreKey, POLL};
use crate::store::Progress;

/// How long a job may take, model load included.
pub(super) const JOB_LIMIT: Duration = Duration::from_secs(10 * 60);
/// How long a job waits for a daemon that is not there to start.
const START_LIMIT: Duration = Duration::from_secs(2 * 60);
/// A failed job is the answer for this long once a request has read it, then
/// a request asks the daemon again.
const FAILURE_TTL: Duration = Duration::from_secs(3);
/// How long a failure waits to be read. The host asks for enrichments again
/// after 30 s at most.
const UNREAD_FAILURE_TTL: Duration = Duration::from_secs(60);
const FAILURES: usize = 8;

#[derive(Clone, PartialEq, Eq)]
pub(super) enum TextJob {
    Scores(TextScoreKey),
    Embed {
        instruction: String,
        texts: Vec<String>,
    },
    Search(NativeSearchKey),
}

impl TextJob {
    /// Whether to run the job again after `error`. A layout can rank without
    /// a native search, so one that the daemon answers with an error, or
    /// drops, is not repeated.
    pub fn retries(&self, error: &anyhow::Error) -> bool {
        match self {
            Self::Scores(_) | Self::Embed { .. } => is_retryable(error),
            Self::Search(_) => is_timeout(error),
        }
    }
}

/// Why a job failed for good.
pub(super) struct JobError {
    pub message: String,
    /// There is no daemon to ask, so every other job fails with this one.
    pub is_absent: bool,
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
pub(super) struct TextJobs {
    state: Mutex<State>,
    changed: Condvar,
    pub job_limit: Duration,
    pub start_limit: Duration,
}

impl Default for TextJobs {
    fn default() -> Self {
        Self {
            state: Mutex::default(),
            changed: Condvar::default(),
            job_limit: JOB_LIMIT,
            start_limit: START_LIMIT,
        }
    }
}

#[derive(Default)]
struct State {
    running: Option<Running>,
    queued: Option<TextJob>,
    failed: VecDeque<Failure>,
    /// Jobs finished so far.
    finished: u64,
    /// The job of each request that is waiting right now.
    waiting: Vec<TextJob>,
}

struct Failure {
    job: TextJob,
    error: JobError,
    at: Instant,
    read: Option<Instant>,
}

impl Failure {
    fn is_current(&self, now: Instant) -> bool {
        match self.read {
            Some(read) => now.duration_since(read) < FAILURE_TTL,
            None => now.duration_since(self.at) < UNREAD_FAILURE_TTL,
        }
    }
}

struct Running {
    job: TextJob,
    started: Instant,
    retrying: Option<String>,
    /// The daemon is not there yet.
    is_absent: bool,
    /// A request stopped waiting and will come back for the answer.
    is_kept: bool,
    cancel: CancelToken,
}

impl Running {
    fn new(job: TextJob) -> Self {
        Self {
            job,
            started: Instant::now(),
            retrying: None,
            is_absent: false,
            is_kept: false,
            cancel: CancelToken::default(),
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
                is_absent: running.is_absent,
            })
            .unwrap_or_default()
    }

    /// The failure that answers `job`.
    fn failure(&mut self, job: &TextJob, now: Instant) -> Option<String> {
        self.failed.retain(|failure| failure.is_current(now));
        let failure = self
            .failed
            .iter_mut()
            .find(|failure| failure.error.is_absent || failure.job == *job)?;
        failure.read.get_or_insert(now);
        Some(failure.error.message.clone())
    }
}

impl TextJobs {
    /// The number of jobs finished so far. Read it before looking for an
    /// answer, and pass it to [`Self::wait`].
    pub fn finished(&self) -> u64 {
        self.state.lock().unwrap().finished
    }

    /// Waits until `until` for `job`, which starts unless it is running or
    /// queued. Returns early once any job has finished after `seen`, and
    /// while there is no daemon to wait for.
    pub fn wait(
        &self,
        daemon: &Arc<Daemon>,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        job: &TextJob,
        seen: u64,
        until: Instant,
    ) -> Result<JobOutcome> {
        self.state.lock().unwrap().waiting.push(job.clone());
        let outcome = self.wait_registered(daemon, ctx, scope, job, seen, until);
        let mut state = self.state.lock().unwrap();
        if let Some(index) = state.waiting.iter().position(|waiting| waiting == job) {
            state.waiting.swap_remove(index);
        }
        let is_shared = state.waiting.contains(job);
        if let Some(running) = state.running.as_mut().filter(|running| running.job == *job) {
            let is_superseded = scope.superseded.is_some_and(CancelToken::is_cancelled);
            if matches!(outcome, Ok(JobOutcome::Pending(_))) {
                running.is_kept = true;
            } else if outcome.is_err() && is_superseded && !is_shared && !running.is_kept {
                // Nobody wants the answer any more, and the newer query must
                // not wait for it.
                running.cancel.cancel();
            }
        }
        outcome
    }

    fn wait_registered(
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
            if let Some(error) = state.failure(job, now) {
                return Ok(JobOutcome::Failed(error));
            }
            match &state.running {
                Some(running) if running.job == *job && !running.cancel.is_cancelled() => {}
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
            let is_absent = state
                .running
                .as_ref()
                .is_some_and(|running| running.is_absent);
            if now >= until || is_absent {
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
    pub fn retrying(&self, error: String, is_absent: bool) {
        if let Some(running) = self.state.lock().unwrap().running.as_mut() {
            running.retrying = Some(error);
            running.is_absent = is_absent;
        }
    }

    /// Notes that a daemon is there.
    pub fn connected(&self) {
        let mut state = self.state.lock().unwrap();
        state.failed.retain(|failure| !failure.error.is_absent);
        if let Some(running) = state.running.as_mut().filter(|running| running.is_absent) {
            running.is_absent = false;
            running.retrying = None;
        }
    }

    /// Runs the running job, then each queued one.
    fn run(&self, daemon: &Daemon, ctx: &PluginContext) {
        loop {
            let Some((job, cancel)) = self
                .state
                .lock()
                .unwrap()
                .running
                .as_ref()
                .map(|running| (running.job.clone(), running.cancel.clone()))
            else {
                return;
            };
            // Waiters would wait for a job that panicked for ever.
            let result = catch_unwind(AssertUnwindSafe(|| daemon.run_text_job(ctx, &cancel, &job)))
                .unwrap_or_else(|_| {
                    Err(JobError {
                        message: "media-index text inference panicked".into(),
                        is_absent: false,
                    })
                });
            let mut state = self.state.lock().unwrap();
            state.finished += 1;
            // A cancelled job says nothing about the next one like it.
            if let Some(error) = result.err().filter(|_| !cancel.is_cancelled()) {
                if error.is_absent {
                    state.queued = None;
                }
                if state.failed.len() == FAILURES {
                    state.failed.pop_front();
                }
                state.failed.push_back(Failure {
                    job,
                    error,
                    at: Instant::now(),
                    read: None,
                });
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
