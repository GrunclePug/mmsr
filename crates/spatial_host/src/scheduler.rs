use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use spatial_api::{TaskControlAction, TaskEntry, TaskProgressDetail, TaskState, TaskSummary};

use crate::wake::Wake;

const GPU_QUIET: Duration = Duration::from_secs(2);
const REQUEST_TTL: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Interactive,
    // Source calls can stay open while discovery and layout need to advance.
    Scan,
    Source,
    Layout,
    Cpu,
    MediaProbe,
    Gpu,
}

impl Lane {
    fn name(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::Scan | Self::Source | Self::Layout => "foreground",
            Self::Cpu | Self::MediaProbe => "cpu",
            Self::Gpu => "gpu",
        }
    }

    fn cpu(self) -> bool {
        matches!(self, Self::Cpu | Self::MediaProbe)
    }
}

#[derive(Clone)]
pub(crate) struct Scheduler {
    inner: Arc<Mutex<State>>,
    cpu_workers: usize,
}

#[derive(Default)]
struct State {
    tasks: BTreeMap<(u64, String), Task>,
    viewers: BTreeMap<u64, Viewer>,
    summaries: BTreeMap<u64, TaskSummary>,
    wakes: BTreeMap<u64, Wake>,
    next_order: u64,
    lend_epoch: u64,
}

struct Viewer {
    backlog: u32,
    quiet_since: Option<Instant>,
    lend: bool,
}

struct Task {
    entry: TaskEntry,
    lane: Lane,
    order: u64,
    pending: Option<Request>,
    running: Vec<Active>,
    paused: bool,
    cancelled: bool,
    run_now: bool,
    bypass_idle: bool,
    visible: bool,
    retired: bool,
}

struct Request {
    since: Instant,
    seen: Instant,
    distance: u32,
}

struct Active {
    lane: Lane,
    slots: usize,
    cancelled: Arc<AtomicBool>,
}

pub(crate) struct Permit {
    scheduler: Scheduler,
    key: (u64, String),
    cancelled: Arc<AtomicBool>,
}

impl Permit {
    pub(crate) fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub(crate) fn cancellation(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let wakes: Vec<Wake> = {
            let mut state = self.scheduler.inner.lock().unwrap();
            if let Some(task) = state.tasks.get_mut(&self.key) {
                task.running
                    .retain(|active| !Arc::ptr_eq(&self.cancelled, &active.cancelled));
                if (task.retired || task.lane == Lane::Interactive)
                    && task.running.is_empty()
                    && !task.paused
                    && !task.cancelled
                    && !task.run_now
                {
                    state.tasks.remove(&self.key);
                }
            }
            state.wakes.values().cloned().collect()
        };
        for wake in wakes {
            wake.wake();
        }
    }
}

impl Default for Scheduler {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        Self::new(cores.saturating_sub((cores / 8).max(2)).max(1))
    }
}

impl Scheduler {
    pub(crate) fn new(cpu_workers: usize) -> Self {
        Self {
            inner: Arc::default(),
            cpu_workers,
        }
    }

    pub(crate) fn cpu_workers(&self) -> usize {
        self.cpu_workers
    }

    fn cpu_limit_and_backlog(&self, state: &State) -> (usize, bool) {
        let backlog = state.viewers.values().any(|viewer| viewer.backlog != 0);
        let limit = if backlog {
            (self.cpu_workers / 4).max(1)
        } else {
            self.cpu_workers
        };
        (limit, backlog)
    }

    pub(crate) fn effective_cpu_workers(&self) -> usize {
        let state = self.inner.lock().unwrap();
        self.cpu_limit_and_backlog(&state).0
    }

    pub(crate) fn media_probe_limit(&self) -> usize {
        let state = self.inner.lock().unwrap();
        let (limit, backlog) = self.cpu_limit_and_backlog(&state);
        media_limit_for(limit, backlog)
    }

    pub(crate) fn register_wake(&self, session: u64, wake: Wake) {
        self.inner.lock().unwrap().wakes.insert(session, wake);
    }

    pub(crate) fn attach(&self, session: u64) {
        self.viewer_load(session, 0, false, false, Instant::now());
    }

    pub(crate) fn viewer_load(
        &self,
        session: u64,
        backlog: u32,
        moving: bool,
        lend: bool,
        now: Instant,
    ) {
        let wakes: Vec<Wake> = {
            let mut state = self.inner.lock().unwrap();
            let was_lent = state.viewers.values().any(|viewer| viewer.lend);
            let had_backlog = state.viewers.values().any(|viewer| viewer.backlog != 0);
            let viewer = state.viewers.entry(session).or_insert(Viewer {
                backlog: 0,
                quiet_since: None,
                lend: false,
            });
            let was_decoding = viewer.backlog != 0;
            viewer.backlog = backlog;
            viewer.lend = lend;
            if was_decoding || backlog > 0 || moving {
                viewer.quiet_since = Some(now);
            } else {
                viewer.quiet_since.get_or_insert(now);
            }
            let now_lent = state.viewers.values().any(|viewer| viewer.lend);
            let has_backlog = state.viewers.values().any(|viewer| viewer.backlog != 0);
            if !was_lent && now_lent {
                state.lend_epoch = state.lend_epoch.saturating_add(1);
            }
            if was_lent != now_lent || had_backlog != has_backlog {
                state.wakes.values().cloned().collect()
            } else {
                Vec::new()
            }
        };
        for wake in wakes {
            wake.wake();
        }
    }

    pub(crate) fn lend_epoch(&self) -> u64 {
        self.inner.lock().unwrap().lend_epoch
    }

    pub(crate) fn gpu_lending(&self) -> (bool, u64) {
        let state = self.inner.lock().unwrap();
        let lent = state.viewers.values().any(|viewer| viewer.lend);
        (lent, if lent { state.lend_epoch } else { 0 })
    }

    pub(crate) fn detach(&self, session: u64) {
        let wakes: Vec<Wake> = {
            let mut state = self.inner.lock().unwrap();
            state.viewers.remove(&session);
            state.wakes.values().cloned().collect()
        };
        for wake in wakes {
            wake.wake();
        }
    }

    pub(crate) fn remove_session(&self, session: u64) {
        let wakes: Vec<Wake> = {
            let mut state = self.inner.lock().unwrap();
            state.viewers.remove(&session);
            state.summaries.remove(&session);
            state.wakes.remove(&session);
            state.tasks.retain(|(owner, _), task| {
                if *owner != session {
                    return true;
                }
                for active in &task.running {
                    active.cancelled.store(true, Ordering::Release);
                }
                task.pending = None;
                task.visible = false;
                task.retired = true;
                task.paused = false;
                task.cancelled = false;
                task.run_now = false;
                task.bypass_idle = false;
                // In-process calls can outlive their session and still use the resource.
                !task.running.is_empty()
            });
            state.wakes.values().cloned().collect()
        };
        for wake in wakes {
            wake.wake();
        }
    }

    pub(crate) fn parallel_media(&self) -> bool {
        self.cpu_workers > 1
            && self
                .inner
                .lock()
                .unwrap()
                .viewers
                .values()
                .all(|viewer| viewer.backlog == 0)
    }

    pub(crate) fn set_bypass_idle(
        &self,
        session: u64,
        id: &str,
        label: &str,
        lane: Lane,
        bypass_idle: bool,
    ) {
        let mut state = self.inner.lock().unwrap();
        let task = state.task_quiet((session, id.into()), label, lane);
        task.bypass_idle = bypass_idle;
    }

    pub(crate) fn may_prepare(&self, session: u64, id: &str, label: &str, lane: Lane) -> bool {
        let mut state = self.inner.lock().unwrap();
        let key = (session, id.into());
        let task = state.task(key.clone(), label, lane);
        if task.paused || task.cancelled {
            return false;
        }
        if let Some(reason) = self.wait_reason(&state, &key, lane, Instant::now()) {
            let task = state.tasks.get_mut(&key).unwrap();
            task.entry.state = TaskState::Waiting;
            task.entry.reason = Some(reason.into());
            // CPU contenders must register even while occupied to retain their age.
            let now = Instant::now();
            let request = task.pending.get_or_insert(Request {
                since: now,
                seen: now,
                distance: u32::MAX,
            });
            request.seen = now;
            return false;
        }
        true
    }

    pub(crate) fn try_permit(
        &self,
        session: u64,
        id: &str,
        label: &str,
        lane: Lane,
        distance: u32,
    ) -> Option<Permit> {
        self.try_permits(session, id, label, lane, distance, 1)
            .map(|(permit, _)| permit)
    }

    /// Requests up to `max_slots` concurrent CPU slots under one permit so
    /// multi-threaded worker pools stay accurately accounted against the
    /// scheduler's CPU limit. Non-CPU lanes always grant 1 slot.
    pub(crate) fn try_permits(
        &self,
        session: u64,
        id: &str,
        label: &str,
        lane: Lane,
        distance: u32,
        max_slots: usize,
    ) -> Option<(Permit, usize)> {
        let now = Instant::now();
        let key = (session, id.to_owned());
        let mut state = self.inner.lock().unwrap();
        let task = state.task(key.clone(), label, lane);
        if lane != Lane::Interactive && (task.paused || task.cancelled) {
            return None;
        }
        if lane != Lane::Interactive {
            if task
                .pending
                .as_ref()
                .is_some_and(|request| now.duration_since(request.seen) >= REQUEST_TTL)
            {
                task.pending = None;
            }
            let request = task.pending.get_or_insert(Request {
                since: now,
                seen: now,
                distance,
            });
            request.seen = now;
            request.distance = distance;

            if let Some(reason) = self.wait_reason(&state, &key, lane, now) {
                if lane == Lane::Cpu && id == "core:probe" {
                    for media in state
                        .tasks
                        .values()
                        .flat_map(|task| &task.running)
                        .filter(|active| active.lane == Lane::MediaProbe)
                    {
                        media.cancelled.store(true, Ordering::Release);
                    }
                }
                let task = state.tasks.get_mut(&key).unwrap();
                task.entry.state = TaskState::Waiting;
                task.entry.reason = Some(reason.into());
                return None;
            }
            let oldest = state
                .tasks
                .iter()
                .filter(|(key, task)| {
                    same_pool(lane, task.lane)
                        && self.wait_reason(&state, key, task.lane, now).is_none()
                        && task
                            .pending
                            .as_ref()
                            .is_some_and(|request| now.duration_since(request.seen) < REQUEST_TTL)
                        && !task.paused
                        && !task.cancelled
                })
                .min_by_key(|(_, task)| {
                    let request = task.pending.as_ref().unwrap();
                    let distance = if now.duration_since(request.since) >= REQUEST_TTL {
                        0
                    } else {
                        request.distance
                    };
                    (!task.run_now, distance, request.since)
                });
            if oldest.is_some_and(|(first, _)| first != &key) {
                return None;
            }
        }
        let slots = if lane == Lane::Cpu && max_slots > 1 {
            let (limit, _) = self.cpu_limit_and_backlog(&state);
            let cpu: usize = state
                .tasks
                .values()
                .flat_map(|task| &task.running)
                .filter(|active| active.lane.cpu())
                .map(|active| active.slots)
                .sum();
            limit.saturating_sub(cpu).min(max_slots).max(1)
        } else {
            1
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let task = state.tasks.get_mut(&key).unwrap();
        task.pending = None;
        task.run_now = false;
        task.entry.state = TaskState::Queued;
        task.entry.reason = None;
        task.running.push(Active {
            lane,
            slots,
            cancelled: Arc::clone(&cancelled),
        });
        Some((
            Permit {
                scheduler: self.clone(),
                key,
                cancelled,
            },
            slots,
        ))
    }

    fn wait_reason(
        &self,
        state: &State,
        key: &(u64, String),
        lane: Lane,
        now: Instant,
    ) -> Option<&'static str> {
        let active = || state.tasks.values().flat_map(|task| &task.running);
        let (limit, backlog) = self.cpu_limit_and_backlog(state);
        if lane == Lane::Gpu {
            let lent = state.viewers.values().any(|viewer| viewer.lend);
            let idle = state.viewers.values().all(|viewer| {
                viewer.quiet_since.is_some_and(|since| {
                    viewer.backlog == 0 && now.saturating_duration_since(since) >= GPU_QUIET
                })
            });
            if !(idle || lent || state.tasks[key].run_now || state.tasks[key].bypass_idle) {
                return Some("Viewer busy");
            }
        }
        if lane.cpu() {
            let cpu: usize = active()
                .filter(|active| active.lane.cpu())
                .map(|active| active.slots)
                .sum();
            if lane == Lane::MediaProbe {
                let active_media = active()
                    .filter(|active| active.lane == Lane::MediaProbe)
                    .count();
                let media_limit = media_limit_for(limit, backlog);
                if active_media >= media_limit || (limit > 1 && cpu >= limit - 1) {
                    return Some("CPU busy");
                }
            }
            if cpu >= limit {
                return Some(if backlog { "Viewer busy" } else { "CPU busy" });
            }
        } else if active().any(|active| active.lane == lane) {
            return Some("Resource busy");
        }
        None
    }

    pub(crate) fn waiting(&self, session: u64, id: &str, label: &str, lane: Lane, reason: &str) {
        let mut state = self.inner.lock().unwrap();
        let task = state.task((session, id.into()), label, lane);
        task.pending = None;
        task.entry.state = if reason == "Idle" {
            TaskState::Paused
        } else {
            TaskState::Waiting
        };
        task.entry.reason = Some(reason.into());
    }

    pub(crate) fn progress(&self, session: u64, id: &str, done: u64, total: u64) {
        if let Some(task) = self
            .inner
            .lock()
            .unwrap()
            .tasks
            .get_mut(&(session, id.into()))
        {
            task.entry.done = done;
            task.entry.total = total;
        }
    }

    pub(crate) fn telemetry(
        &self,
        session: u64,
        id: &str,
        eta_seconds: Option<u64>,
        details: Option<Vec<TaskProgressDetail>>,
    ) {
        let wake = {
            let mut state = self.inner.lock().unwrap();
            let Some(task) = state.tasks.get_mut(&(session, id.into())) else {
                return;
            };
            let next_details = details.unwrap_or_else(|| task.entry.details.clone());
            if task.entry.eta_seconds == eta_seconds && task.entry.details == next_details {
                return;
            }
            task.entry.eta_seconds = eta_seconds;
            task.entry.details = next_details;
            state.wakes.get(&session).cloned()
        };
        if let Some(wake) = wake {
            wake.wake();
        }
    }

    pub(crate) fn finished(&self, session: u64, id: &str) {
        if let Some(task) = self
            .inner
            .lock()
            .unwrap()
            .tasks
            .get_mut(&(session, id.into()))
        {
            task.pending = None;
            task.entry.eta_seconds = None;
            task.entry.details.clear();
            if task.entry.state != TaskState::Failed {
                task.visible = false;
            }
        }
    }

    pub(crate) fn failed(&self, session: u64, id: &str, reason: String) {
        if let Some(task) = self
            .inner
            .lock()
            .unwrap()
            .tasks
            .get_mut(&(session, id.into()))
        {
            task.pending = None;
            task.entry.state = TaskState::Failed;
            task.entry.reason = Some(reason);
        }
    }

    pub(crate) fn stopped(&self, session: u64, id: &str) -> bool {
        self.inner
            .lock()
            .unwrap()
            .tasks
            .get(&(session, id.into()))
            .is_some_and(|task| task.cancelled)
    }

    pub(crate) fn run_requested(&self, session: u64, id: &str) -> bool {
        self.inner
            .lock()
            .unwrap()
            .tasks
            .get(&(session, id.into()))
            .is_some_and(|task| task.run_now)
    }

    /// Earliest time-based scheduler wakeup for `session`: either GPU quiet
    /// expiry or the `REQUEST_TTL` expiry of an older contender blocking a
    /// runnable task in `session`.
    pub(crate) fn next_deadline(&self, session: u64, now: Instant) -> Option<Instant> {
        let state = self.inner.lock().unwrap();
        let mut earliest: Option<Instant> = None;
        let mut consider = |due: Instant| {
            if due > now {
                earliest = Some(earliest.map_or(due, |current| current.min(due)));
            }
        };
        let gpu_waiting = state.tasks.iter().any(|((owner, _), task)| {
            *owner == session
                && task.lane == Lane::Gpu
                && task.visible
                && !task.paused
                && !task.cancelled
                && task.running.is_empty()
                && task.entry.reason.as_deref() == Some("Viewer busy")
        });
        if gpu_waiting && !state.viewers.values().any(|viewer| viewer.backlog != 0) {
            if let Some(quiet_at) = state
                .viewers
                .values()
                .filter_map(|viewer| viewer.quiet_since.map(|since| since + GPU_QUIET))
                .max()
            {
                consider(quiet_at);
            }
        }
        // If any runnable task in `session` was deferred behind an older fresh
        // contender in the same pool, wake when that contender's TTL ages out.
        for (key, task) in &state.tasks {
            if key.0 != session
                || task.paused
                || task.cancelled
                || task.pending.is_none()
                || self.wait_reason(&state, key, task.lane, now).is_some()
            {
                continue;
            }
            for (other_key, other) in &state.tasks {
                if other_key == key
                    || other.paused
                    || other.cancelled
                    || !same_pool(task.lane, other.lane)
                {
                    continue;
                }
                if let Some(req) = &other.pending {
                    let expires = req.seen + REQUEST_TTL;
                    if expires > now {
                        consider(expires);
                    }
                }
            }
        }
        earliest
    }

    pub(crate) fn control(&self, session: u64, id: &str, action: TaskControlAction) -> bool {
        let wake = {
            let mut state = self.inner.lock().unwrap();
            let Some(task) = state.tasks.get_mut(&(session, id.into())) else {
                return false;
            };
            if task.lane == Lane::Interactive {
                return false;
            }
            match action {
                TaskControlAction::Pause => task.paused = true,
                TaskControlAction::Cancel => {
                    task.cancelled = true;
                    for active in &task.running {
                        active.cancelled.store(true, Ordering::Release);
                    }
                }
                TaskControlAction::Resume | TaskControlAction::RunNow => {
                    task.paused = false;
                    task.cancelled = false;
                    task.run_now = action == TaskControlAction::RunNow;
                    task.entry.state = TaskState::Queued;
                    task.entry.reason = None;
                }
            }
            state.wakes.get(&session).cloned()
        };
        if let Some(wake) = wake {
            wake.wake();
        }
        true
    }

    pub(crate) fn summary(&self, session: u64) -> TaskSummary {
        let mut state = self.inner.lock().unwrap();
        let mut next = TaskSummary::default();
        let rows = std::iter::once(session)
            .chain((session != 0).then_some(0))
            .flat_map(|session| {
                state
                    .tasks
                    .range((session, String::new())..)
                    .take_while(move |((owner, _), _)| *owner == session)
            });
        let mut ordered = Vec::new();
        for (_, task) in rows {
            if !task.visible {
                continue;
            }
            let mut entry = task.entry.clone();
            if task.cancelled || task.paused {
                entry.state = TaskState::Paused;
                entry.eta_seconds = None;
                entry.reason = Some(
                    if task.cancelled {
                        "Cancelled"
                    } else {
                        "Paused"
                    }
                    .into(),
                );
            } else if !task.running.is_empty() {
                entry.state = TaskState::Running;
                entry.reason = None;
            }
            match entry.state {
                TaskState::Running => next.running += 1,
                TaskState::Queued | TaskState::Waiting => next.queued += 1,
                TaskState::Paused => next.paused += 1,
                TaskState::Failed => {}
            }
            next.done = next.done.saturating_add(entry.done);
            next.total = next.total.saturating_add(entry.total);
            ordered.push((task.order, entry));
        }
        // Keep rows in insertion order so brief slice transitions between
        // Running, Queued, Waiting, and Paused never shuffle rows under the pointer.
        ordered.sort_by(|(left_order, left), (right_order, right)| {
            left_order
                .cmp(right_order)
                .then_with(|| left.id.cmp(&right.id))
        });
        if ordered.len() > 16 {
            // When trimming beyond 16 entries, keep running tasks visible while
            // preserving insertion order among the kept rows.
            let mut running = Vec::new();
            let mut rest = Vec::new();
            for item in ordered {
                if item.1.state == TaskState::Running {
                    running.push(item);
                } else {
                    rest.push(item);
                }
            }
            let keep_rest = 16usize.saturating_sub(running.len());
            running.truncate(16);
            rest.truncate(keep_rest);
            ordered = running;
            ordered.extend(rest);
            ordered.sort_by(|(left_order, left), (right_order, right)| {
                left_order
                    .cmp(right_order)
                    .then_with(|| left.id.cmp(&right.id))
            });
        }
        next.tasks = ordered.into_iter().map(|(_, entry)| entry).collect();
        let previous = state.summaries.entry(session).or_default();
        next.rev = previous.rev;
        if *previous != next {
            next.rev += 1;
            previous.clone_from(&next);
        }
        next
    }
}

fn same_pool(a: Lane, b: Lane) -> bool {
    a == b || (a.cpu() && b.cpu())
}

fn media_limit_for(cpu_limit: usize, backlog: bool) -> usize {
    if backlog || cpu_limit <= 2 {
        1
    } else {
        (cpu_limit / 2).clamp(1, 16)
    }
}

impl State {
    fn task(&mut self, key: (u64, String), label: &str, lane: Lane) -> &mut Task {
        self.task_with_visibility(key, label, lane, true)
    }

    fn task_quiet(&mut self, key: (u64, String), label: &str, lane: Lane) -> &mut Task {
        self.task_with_visibility(key, label, lane, false)
    }

    fn task_with_visibility(
        &mut self,
        key: (u64, String),
        label: &str,
        lane: Lane,
        make_visible: bool,
    ) -> &mut Task {
        let id = key.1.clone();
        let next_order = &mut self.next_order;
        let task = self.tasks.entry(key).or_insert_with(|| {
            let order = *next_order;
            *next_order = next_order.saturating_add(1);
            Task {
                entry: TaskEntry {
                    id,
                    label: label.into(),
                    lane: lane.name().into(),
                    can_pause: lane != Lane::Interactive,
                    can_cancel: lane != Lane::Interactive,
                    ..Default::default()
                },
                lane,
                order,
                pending: None,
                running: Vec::new(),
                paused: false,
                cancelled: false,
                run_now: false,
                bypass_idle: false,
                visible: make_visible,
                retired: false,
            }
        });
        if make_visible && !task.visible {
            task.order = *next_order;
            *next_order = next_order.saturating_add(1);
        }
        task.lane = lane;
        if make_visible {
            task.visible = true;
        }
        task
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_admission_requires_quiet_viewers_or_an_explicit_override() {
        let scheduler = Scheduler::new(2);
        let now = Instant::now();
        let start = || scheduler.try_permit(1, "plugin:enricher", "Index media", Lane::Gpu, 0);

        scheduler.viewer_load(1, 1, false, false, now - Duration::from_secs(3));
        scheduler.viewer_load(2, 0, false, false, now - Duration::from_secs(3));
        assert!(start().is_none());
        assert_eq!(
            scheduler.summary(1).tasks[0].reason.as_deref(),
            Some("Viewer busy")
        );
        scheduler.viewer_load(1, 0, false, false, now);
        assert!(
            start().is_none(),
            "clearing the backlog starts the quiet interval"
        );
        scheduler.viewer_load(2, 0, false, true, now);
        let lent = start().unwrap();
        assert!(scheduler
            .try_permit(2, "other:enricher", "Index media", Lane::Gpu, 0)
            .is_none());
        drop(lent);
        scheduler.viewer_load(2, 0, false, false, now);
        assert!(scheduler.control(1, "plugin:enricher", TaskControlAction::RunNow));
        drop(start().unwrap());
        assert!(start().is_none(), "Run now admits a single slice");
        scheduler.detach(1);
        scheduler.viewer_load(2, 0, true, false, now);
        assert!(start().is_none());
        scheduler.viewer_load(2, 0, true, false, now - GPU_QUIET);
        assert!(start().is_none(), "the older waiting GPU job has priority");
        drop(
            scheduler
                .try_permit(2, "other:enricher", "Index media", Lane::Gpu, 0)
                .unwrap(),
        );
        assert!(start().is_some());
    }

    #[test]
    fn cpu_throttling_preserves_foreground_and_preempts_a_slow_media_probe() {
        let scheduler = Scheduler::new(2);
        let media = scheduler
            .try_permit(1, "core:probe", "File info", Lane::MediaProbe, 0)
            .unwrap();
        let image = scheduler
            .try_permit(2, "core:probe", "File info", Lane::Cpu, 0)
            .unwrap();
        assert!(!media.cancelled());
        assert!(scheduler
            .try_permit(3, "worker:enricher", "Work", Lane::Cpu, 500)
            .is_none());
        drop(image);

        scheduler.viewer_load(3, 4, false, false, Instant::now());
        assert!(scheduler
            .try_permit(2, "core:probe", "File info", Lane::Cpu, 0)
            .is_none());
        assert!(media.cancelled());
        assert!(scheduler
            .try_permit(3, "core:scan", "Scan", Lane::Scan, 0)
            .is_some());
        assert!(scheduler
            .try_permit(3, "core:action", "Action", Lane::Interactive, 0)
            .is_some());
        drop(media);
        let image = scheduler
            .try_permit(2, "core:probe", "File info", Lane::Cpu, 0)
            .unwrap();
        assert!(scheduler
            .try_permit(2, "other:enricher", "Work", Lane::Cpu, 0)
            .is_none());
        drop(image);
    }

    #[test]
    fn older_jobs_age_past_viewport_priority_and_queue_revisions_are_visible_only() {
        let scheduler = Scheduler::new(1);
        let permit = |id, distance| scheduler.try_permit(1, id, "Work", Lane::Cpu, distance);
        let running = permit("running", 0).unwrap();
        assert!(permit("far", 500).is_none());
        assert!(permit("near", 1).is_none());
        let before = scheduler.summary(1);
        assert_eq!(before.tasks[0].id, "running");
        assert_eq!(before, scheduler.summary(1));
        drop(running);
        assert!(permit("far", 500).is_none());
        let near = permit("near", 1).unwrap();
        {
            let mut guard = scheduler.inner.lock().unwrap();
            guard
                .tasks
                .get_mut(&(1, "far".into()))
                .unwrap()
                .pending
                .as_mut()
                .unwrap()
                .since -= REQUEST_TTL;
        }
        assert!(permit("new", 1).is_none());
        drop(near);
        assert!(permit("new", 1).is_none());
        let far = permit("far", 500).unwrap();
        assert!(scheduler.control(1, "far", TaskControlAction::Pause));
        assert!(!far.cancelled());
        assert!(permit("far", 500).is_none());
        assert!(scheduler.control(1, "far", TaskControlAction::Cancel));
        assert!(far.cancelled());
        drop(far);
        assert!(scheduler.control(1, "far", TaskControlAction::Resume));
        assert!(scheduler.summary(1).rev > before.rev);
        for i in 0..20 {
            scheduler.waiting(1, &format!("worker-{i}"), "Work", Lane::Gpu, "Viewer busy");
        }
        assert_eq!(scheduler.summary(1).tasks.len(), 16);
    }

    #[test]
    fn task_order_stays_stable_across_slice_and_pause_transitions() {
        let scheduler = Scheduler::new(2);
        let now = Instant::now();
        assert_eq!(scheduler.gpu_lending(), (false, 0));
        scheduler.viewer_load(1, 0, false, true, now);
        assert_eq!(scheduler.gpu_lending(), (true, 1));
        scheduler.viewer_load(1, 0, false, true, now);
        assert_eq!(scheduler.gpu_lending(), (true, 1));

        let p1 = scheduler
            .try_permit(1, "alpha", "Alpha", Lane::Cpu, 0)
            .unwrap();
        let p2 = scheduler
            .try_permit(1, "beta", "Beta", Lane::Cpu, 0)
            .unwrap();
        assert!(scheduler
            .try_permit(1, "gamma", "Gamma", Lane::Cpu, 0)
            .is_none());
        let ids = |s: &Scheduler| -> Vec<String> {
            s.summary(1).tasks.into_iter().map(|t| t.id).collect()
        };
        assert_eq!(ids(&scheduler), vec!["alpha", "beta", "gamma"]);

        // Dropping alpha's permit flips it from Running to Queued while beta stays Running;
        // gamma taking the permit flips it from Waiting to Running. Order must not jump.
        drop(p1);
        assert_eq!(ids(&scheduler), vec!["alpha", "beta", "gamma"]);
        let p3 = scheduler
            .try_permit(1, "gamma", "Gamma", Lane::Cpu, 0)
            .unwrap();
        assert_eq!(ids(&scheduler), vec!["alpha", "beta", "gamma"]);

        // Pausing alpha keeps it under the user's cursor rather than sinking it to the bottom.
        assert!(scheduler.control(1, "alpha", TaskControlAction::Pause));
        assert_eq!(ids(&scheduler), vec!["alpha", "beta", "gamma"]);
        drop((p2, p3));

        // Toggling off then back on increments lend_epoch so blocked roots wake again.
        scheduler.viewer_load(1, 0, false, false, now);
        assert_eq!(scheduler.gpu_lending(), (false, 0));
        assert_eq!(scheduler.lend_epoch(), 1);
        scheduler.viewer_load(2, 0, false, true, now);
        assert_eq!(scheduler.gpu_lending(), (true, 2));

        // A late running task stays visible even behind 18 older waiting tasks.
        for i in 0..18 {
            scheduler.waiting(1, &format!("idle-{i}"), "Idle", Lane::Gpu, "Waiting");
        }
        let late = scheduler
            .try_permit(1, "late-runner", "Late", Lane::Cpu, 0)
            .unwrap();
        let summary_ids = ids(&scheduler);
        assert_eq!(summary_ids.len(), 16);
        assert_eq!(summary_ids.last().map(String::as_str), Some("late-runner"));
        drop(late);
    }

    #[test]
    fn multi_slot_cpu_permits_account_against_capacity_and_expose_ttl_deadline() {
        let scheduler = Scheduler::new(4);
        let (probe, slots) = scheduler
            .try_permits(1, "core:probe", "Reading file info", Lane::Cpu, 0, 3)
            .unwrap();
        assert_eq!(slots, 3);
        let enricher = scheduler
            .try_permit(1, "worker:enricher", "Enrich", Lane::Cpu, 0)
            .unwrap();
        // All 4 CPU slots are now occupied (3 probe + 1 enricher).
        assert!(scheduler
            .try_permit(1, "other:enricher", "Other", Lane::Cpu, 500)
            .is_none());
        drop(probe);
        // After probe drops its 3 slots, a closer multi-slot request receives up to 3.
        let (probe2, slots2) = scheduler
            .try_permits(1, "core:probe", "Reading file info", Lane::Cpu, 0, 10)
            .unwrap();
        assert_eq!(slots2, 3);
        drop((probe2, enricher));

        // A runnable task blocked behind a fresher contender exposes a TTL wakeup deadline.
        let holder = scheduler
            .try_permit(1, "holder", "Holder", Lane::Gpu, 0)
            .unwrap();
        assert!(scheduler
            .try_permit(1, "older", "Older", Lane::Gpu, 10)
            .is_none());
        assert!(scheduler
            .try_permit(2, "newer", "Newer", Lane::Gpu, 20)
            .is_none());
        drop(holder);
        // Session 2's newer task is blocked behind session 1's older pending request.
        assert!(scheduler
            .try_permit(2, "newer", "Newer", Lane::Gpu, 20)
            .is_none());
        let deadline = scheduler.next_deadline(2, Instant::now());
        assert!(deadline.is_some());
    }
}
