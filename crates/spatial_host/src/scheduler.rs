use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use spatial_api::{
    ResourceSummary, TaskControlAction, TaskEntry, TaskProgressDetail, TaskState, TaskSummary,
};
use spatial_plugin_protocol::{
    LeaseState, ResolvedResourceProfile, ResourceAcquireParams, ResourceBudgetSnapshot,
    ResourceDemand, ResourcePauseResult, ResourceQueryParams, ResourceQueryResult,
    ResourceReclaimResult, ResourceReleaseParams, ResourceReleaseResult, ResourceRenewParams,
    ResourceRenewResult, ResourceUpdateParams, RpcId,
};

pub use crate::resources::HOST_SCHEDULER_ACTIVITY_ID;
use crate::resources::{
    bytes_to_mib_ceil, AcquireCaller, AcquireOutcome, BrokerAction, ImplicitPermitUsage,
    ResourceProbe, ResourceRpcError, ResourceTable, ViewerResourceState, DEFAULT_VIEWER_BUDGET_MIB,
    VIEWER_RECONNECT_GRACE,
};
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
pub struct Scheduler {
    inner: Arc<Mutex<State>>,
    cpu_workers: usize,
}

struct State {
    tasks: BTreeMap<(u64, String), Task>,
    viewers: BTreeMap<u64, Viewer>,
    summaries: BTreeMap<u64, TaskSummary>,
    wakes: BTreeMap<u64, Wake>,
    broker_wake: Option<Wake>,
    resources: ResourceTable,
    next_order: u64,
    lend_epoch: u64,
}

impl State {
    fn viewers_block_background_gpu(&self, now: Instant) -> bool {
        let mut busy = false;
        for viewer in self
            .viewers
            .values()
            .filter(|viewer| viewer.detached_at.is_none())
        {
            if viewer.lend {
                return false;
            }
            busy |= viewer.backlog != 0
                || viewer
                    .quiet_since
                    .is_none_or(|since| now.saturating_duration_since(since) < GPU_QUIET);
        }
        busy
    }

    fn new(cpu_workers: usize, probe: ResourceProbe) -> Self {
        Self {
            tasks: BTreeMap::new(),
            viewers: BTreeMap::new(),
            summaries: BTreeMap::new(),
            wakes: BTreeMap::new(),
            broker_wake: None,
            resources: ResourceTable::new(cpu_workers, probe),
            next_order: 0,
            lend_epoch: 0,
        }
    }
}

struct Viewer {
    backlog: u32,
    quiet_since: Option<Instant>,
    lend: bool,
    reported_budget_mib: Option<u32>,
    accounted_vram_mib: u32,
    committed_vram_mib: Option<u32>,
    unyielded_budget_mib: u32,
    yielded: bool,
    detached_at: Option<Instant>,
}

impl Default for Viewer {
    fn default() -> Self {
        Self {
            backlog: 0,
            quiet_since: None,
            lend: false,
            reported_budget_mib: None,
            accounted_vram_mib: DEFAULT_VIEWER_BUDGET_MIB,
            committed_vram_mib: None,
            unyielded_budget_mib: DEFAULT_VIEWER_BUDGET_MIB,
            yielded: false,
            detached_at: None,
        }
    }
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
    plugin_id: Option<String>,
    preempted_for: Option<String>,
    synthetic_lease_id: Option<String>,
    implicit_profile: Option<ResolvedResourceProfile>,
    /// What the user has to do before this task can get anywhere.
    blocked: Option<String>,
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
        let now = Instant::now();
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.scheduler.inner.lock().unwrap();
            if let Some(task) = state.tasks.get_mut(&self.key) {
                task.running
                    .retain(|active| !Arc::ptr_eq(&self.cancelled, &active.cancelled));
                if (task.retired || task.lane == Lane::Interactive)
                    && task.running.is_empty()
                    && !task.paused
                    && !task.cancelled
                    && !task.run_now
                    && task.synthetic_lease_id.is_none()
                {
                    state.tasks.remove(&self.key);
                }
            }
            self.scheduler.sync_implicit_permits(&mut state);
            state.resources.expire_and_tick(now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }
}

impl Default for Scheduler {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        Self::new(cores.saturating_sub((cores / 8).max(2)).max(1))
    }
}

impl Scheduler {
    /// Creates a deterministic, probe-free scheduler suitable for tests and default host setup.
    pub(crate) fn new(cpu_workers: usize) -> Self {
        Self::with_resources(cpu_workers, ResourceProbe::probe_free())
    }

    /// Creates a resource-aware scheduler backed by `probe` (override, injectable backend, or
    /// off-lock system probe). Honors `probe.config().cpu_limit` when configured.
    pub fn with_resources(cpu_workers: usize, probe: ResourceProbe) -> Self {
        let effective_workers = probe.config().cpu_limit.unwrap_or(cpu_workers).max(1);
        Self {
            inner: Arc::new(Mutex::new(State::new(effective_workers, probe))),
            cpu_workers: effective_workers,
        }
    }

    pub(crate) fn cpu_workers(&self) -> usize {
        self.cpu_workers
    }

    fn cpu_limit_and_backlog(&self, state: &State) -> (usize, bool) {
        let backlog = state
            .viewers
            .values()
            .any(|viewer| viewer.detached_at.is_none() && viewer.backlog != 0);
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

    /// Registers the coalesced supervisor broker wakeup called off-lock whenever new
    /// [`BrokerAction`] items are queued.
    pub(crate) fn register_broker_wake(&self, wake: Wake) {
        let has_actions = {
            let mut state = self.inner.lock().unwrap();
            state.broker_wake = Some(wake.clone());
            state.resources.has_pending_actions()
        };
        if has_actions {
            wake.wake();
        }
    }

    /// Public callback registration wrapper around [`Self::register_broker_wake`].
    pub fn register_broker_notify(&self, notify: impl Fn() + Send + Sync + 'static) {
        self.register_broker_wake(Wake::new(notify));
    }

    pub(crate) fn attach(&self, session: u64) {
        let now = Instant::now();
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            let viewer = state.viewers.entry(session).or_default();
            viewer.detached_at = None;
            viewer.backlog = 0;
            viewer.lend = false;
            viewer.quiet_since = Some(now);
            self.sync_resources_viewers(&mut state, now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub(crate) fn viewer_load(
        &self,
        session: u64,
        backlog: u32,
        moving: bool,
        lend: bool,
        now: Instant,
    ) {
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            let was_lent = state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.lend);
            let had_backlog = state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.backlog != 0);
            let viewer = state.viewers.entry(session).or_default();
            viewer.detached_at = None;
            let was_decoding = viewer.backlog != 0;
            viewer.backlog = backlog;
            viewer.lend = lend;
            if was_decoding || backlog > 0 || moving {
                viewer.quiet_since = Some(now);
            } else {
                viewer.quiet_since.get_or_insert(now);
            }
            let now_lent = state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.lend);
            let has_backlog = state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.backlog != 0);
            if !was_lent && now_lent {
                state.lend_epoch = state.lend_epoch.saturating_add(1);
            }
            self.sync_resources_viewers(&mut state, now);
            sync_leases_to_tasks(&mut state);
            let wakes = if was_lent != now_lent || had_backlog != has_backlog {
                state.wakes.values().cloned().collect()
            } else {
                Vec::new()
            };
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                wakes,
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    /// Updates high-water viewer VRAM accounting from `POST /viewport` telemetry.
    ///
    /// Growth is accounted immediately; shrinkage only drops `accounted_vram_mib` once
    /// `yielded == true` or `committed_vram_mib <= budget_mib`, preventing premature
    /// GPU admission before texture eviction drains.
    pub fn update_viewer_committed_vram(
        &self,
        session: u64,
        effective_budget_bytes: u64,
        committed_vram_bytes: Option<u64>,
        yielded: bool,
        now: Instant,
    ) {
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            let host_yield_active = state.resources.is_host_yield_active();
            let viewer = state.viewers.entry(session).or_default();
            viewer.detached_at = None;
            let decreased = apply_viewer_vram_update(
                viewer,
                effective_budget_bytes,
                committed_vram_bytes,
                yielded,
                host_yield_active,
            );
            self.sync_resources_viewers(&mut state, now);
            sync_leases_to_tasks(&mut state);
            let wakes = if decreased {
                state.wakes.values().cloned().collect()
            } else {
                Vec::new()
            };
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                wakes,
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    /// Atomically updates viewer load, lending state, and high-water VRAM accounting in one lock.
    #[allow(clippy::too_many_arguments)]
    pub fn viewer_load_with_vram(
        &self,
        session: u64,
        backlog: u32,
        moving: bool,
        lend: bool,
        effective_budget_bytes: u64,
        committed_vram_bytes: Option<u64>,
        yielded: bool,
        now: Instant,
    ) {
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            let was_lent = state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.lend);
            let had_backlog = state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.backlog != 0);
            let host_yield_active = state.resources.is_host_yield_active();
            let viewer = state.viewers.entry(session).or_default();
            viewer.detached_at = None;
            let was_decoding = viewer.backlog != 0;
            viewer.backlog = backlog;
            viewer.lend = lend;
            if was_decoding || backlog > 0 || moving {
                viewer.quiet_since = Some(now);
            } else {
                viewer.quiet_since.get_or_insert(now);
            }
            let vram_decreased = apply_viewer_vram_update(
                viewer,
                effective_budget_bytes,
                committed_vram_bytes,
                yielded,
                host_yield_active,
            );
            let now_lent = state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.lend);
            let has_backlog = state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.backlog != 0);
            if !was_lent && now_lent {
                state.lend_epoch = state.lend_epoch.saturating_add(1);
            }
            self.sync_resources_viewers(&mut state, now);
            sync_leases_to_tasks(&mut state);
            let wakes = if was_lent != now_lent || had_backlog != has_backlog || vram_decreased {
                state.wakes.values().cloned().collect()
            } else {
                Vec::new()
            };
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                wakes,
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub(crate) fn lend_epoch(&self) -> u64 {
        self.inner.lock().unwrap().lend_epoch
    }

    pub(crate) fn viewers_block_background_gpu(&self, now: Instant) -> bool {
        self.inner.lock().unwrap().viewers_block_background_gpu(now)
    }

    pub(crate) fn gpu_lending(&self) -> (bool, u64) {
        let state = self.inner.lock().unwrap();
        let lent = state
            .viewers
            .values()
            .any(|viewer| viewer.detached_at.is_none() && viewer.lend);
        (lent, if lent { state.lend_epoch } else { 0 })
    }

    pub(crate) fn detach(&self, session: u64) {
        let now = Instant::now();
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            if let Some(viewer) = state.viewers.get_mut(&session) {
                viewer.detached_at = Some(now);
                viewer.backlog = 0;
                viewer.lend = false;
            }
            self.sync_resources_viewers(&mut state, now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub(crate) fn remove_session(&self, session: u64) {
        let now = Instant::now();
        let (broker_wake, has_actions, wakes) = {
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
            state.resources.remove_session_waiters(session, now);
            self.sync_implicit_permits(&mut state);
            self.sync_resources_viewers(&mut state, now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub(crate) fn parallel_media(&self) -> bool {
        self.cpu_workers > 1
            && self
                .inner
                .lock()
                .unwrap()
                .viewers
                .values()
                .filter(|viewer| viewer.detached_at.is_none())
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

    /// Associates a resolved static or advisory resource profile with a task so implicit
    /// permits participate in VRAM-aware admission and HUD telemetry.
    pub fn set_task_resource_profile(
        &self,
        session: u64,
        id: &str,
        plugin_id: Option<String>,
        profile: ResolvedResourceProfile,
    ) {
        let mut state = self.inner.lock().unwrap();
        if let Some(task) = state.tasks.get_mut(&(session, id.to_owned())) {
            task.plugin_id = plugin_id.or(task.plugin_id.take());
            task.implicit_profile = Some(profile);
        }
    }

    pub(crate) fn may_prepare(&self, session: u64, id: &str, label: &str, lane: Lane) -> bool {
        let mut state = self.inner.lock().unwrap();
        let key = (session, id.into());
        let task = state.task(key.clone(), label, lane);
        if task.paused || task.cancelled {
            return false;
        }
        if let Some(owner) = task
            .preempted_for
            .clone()
            .or_else(|| state.resources.preempted_owner_for_task(&key.1))
        {
            let task = state.tasks.get_mut(&key).unwrap();
            task.preempted_for = Some(owner.clone());
            task.entry.state = TaskState::Paused;
            task.entry.paused_for = Some(owner.clone());
            task.entry.reason = Some(format!("Paused for {owner}"));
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
            let existing_preempted = task.preempted_for.clone();
            if let Some(owner) =
                existing_preempted.or_else(|| state.resources.preempted_owner_for_task(&key.1))
            {
                let task = state.tasks.get_mut(&key).unwrap();
                task.preempted_for = Some(owner.clone());
                task.entry.state = TaskState::Paused;
                task.entry.paused_for = Some(owner.clone());
                task.entry.reason = Some(format!("Paused for {owner}"));
                return None;
            }
            let task = state.tasks.get_mut(&key).unwrap();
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
                        && task.preempted_for.is_none()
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
            let cpu = used_cpu_slots(&state);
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
        self.sync_implicit_permits(&mut state);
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
            let task = &state.tasks[key];
            if task.preempted_for.is_some()
                || state.resources.preempted_owner_for_task(&key.1).is_some()
            {
                return Some("Paused by scheduler");
            }
            let subsumed = state
                .resources
                .has_active_lease_for_task(&key.1, task.plugin_id.as_deref());
            if !task.run_now
                && !task.bypass_idle
                && !subsumed
                && state.viewers_block_background_gpu(now)
            {
                return Some("Viewer busy");
            }
            if subsumed {
                return None;
            }
            if let Some(profile) = task.implicit_profile {
                let demand = profile.to_demand();
                if !state.resources.can_admit_implicit_gpu(&key.1, &demand) {
                    return Some("Resource busy");
                }
                return None;
            }
            if active().any(|active| active.lane == Lane::Gpu) {
                return Some("Resource busy");
            }
            let conservative_demand = ResourceDemand {
                gpu_exclusive: true,
                ..Default::default()
            };
            if !state
                .resources
                .can_admit_implicit_gpu(&key.1, &conservative_demand)
            {
                return Some("Resource busy");
            }
            return None;
        }
        if lane.cpu() {
            let cpu = used_cpu_slots(state);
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

    /// Sets or clears why a task can't progress until the user does something.
    /// It stands in for the state of every retry in between, and such a task
    /// counts as neither running nor queued.
    pub(crate) fn set_blocked(&self, session: u64, id: &str, reason: Option<String>) {
        if let Some(task) = self
            .inner
            .lock()
            .unwrap()
            .tasks
            .get_mut(&(session, id.into()))
        {
            task.blocked = reason;
        }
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
            task.blocked = None;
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
                && task.preempted_for.is_none()
                && task.running.is_empty()
                && task.entry.reason.as_deref() == Some("Viewer busy")
        });
        if gpu_waiting
            && !state
                .viewers
                .values()
                .any(|viewer| viewer.detached_at.is_none() && viewer.backlog != 0)
        {
            if let Some(quiet_at) = state
                .viewers
                .values()
                .filter(|viewer| viewer.detached_at.is_none())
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
                || task.preempted_for.is_some()
                || task.pending.is_none()
                || self.wait_reason(&state, key, task.lane, now).is_some()
            {
                continue;
            }
            for (other_key, other) in &state.tasks {
                if other_key == key
                    || other.paused
                    || other.cancelled
                    || other.preempted_for.is_some()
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
        let now = Instant::now();
        let (accepted, broker_wake, has_actions, wake) = {
            let mut state = self.inner.lock().unwrap();
            let Some(task) = state.tasks.get_mut(&(session, id.into())) else {
                return false;
            };
            if task.lane == Lane::Interactive || task.synthetic_lease_id.is_some() {
                return false;
            }
            match action {
                TaskControlAction::Pause => {
                    task.paused = true;
                    let tid = id.to_owned();
                    state.resources.user_pause_task(&tid, false, now);
                }
                TaskControlAction::Cancel => {
                    task.cancelled = true;
                    for active in &task.running {
                        active.cancelled.store(true, Ordering::Release);
                    }
                    let tid = id.to_owned();
                    state.resources.user_pause_task(&tid, true, now);
                }
                TaskControlAction::Resume => {
                    if !task.paused && !task.cancelled && task.preempted_for.is_some() {
                        // Manual Resume is disabled while only preempted by another plugin.
                        return false;
                    }
                    task.paused = false;
                    task.cancelled = false;
                    task.run_now = false;
                    if task.preempted_for.is_none() {
                        task.entry.state = TaskState::Queued;
                        task.entry.reason = None;
                    }
                    let tid = id.to_owned();
                    state.resources.user_resume_task(&tid, false, now);
                }
                TaskControlAction::RunNow => {
                    task.paused = false;
                    task.cancelled = false;
                    task.run_now = true;
                    if task.preempted_for.is_none() {
                        task.entry.state = TaskState::Queued;
                        task.entry.reason = None;
                    }
                    let tid = id.to_owned();
                    state.resources.user_resume_task(&tid, true, now);
                }
            }
            sync_leases_to_tasks(&mut state);
            (
                true,
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.get(&session).cloned(),
            )
        };
        if accepted {
            let wakes = wake.into_iter().collect();
            fire_wakes(broker_wake, wakes, has_actions);
        }
        accepted
    }

    pub(crate) fn summary(&self, session: u64) -> TaskSummary {
        let mut state = self.inner.lock().unwrap();
        sync_leases_to_tasks(&mut state);
        let lease_views = state.resources.lease_views();
        let mut next = TaskSummary {
            resources: state.resources.resource_summary(),
            ..TaskSummary::default()
        };
        let session_visible_ids: BTreeSet<String> = if session != 0 {
            state
                .tasks
                .range((session, String::new())..)
                .take_while(|((owner, _), _)| *owner == session)
                .filter(|(_, task)| task.visible)
                .map(|((_, id), _)| id.clone())
                .collect()
        } else {
            BTreeSet::new()
        };
        let rows = std::iter::once(session)
            .chain((session != 0).then_some(0))
            .flat_map(|owner_session| {
                state
                    .tasks
                    .range((owner_session, String::new())..)
                    .take_while(move |((owner, _), _)| *owner == owner_session)
            });
        let mut ordered = Vec::new();
        for ((owner_session, _), task) in rows {
            if !task.visible {
                continue;
            }
            // Suppress duplicate session-0 synthesized row if the current session already displays that task_id.
            if *owner_session == 0
                && session != 0
                && task.synthetic_lease_id.is_some()
                && session_visible_ids.contains(&task.entry.id)
            {
                continue;
            }
            let mut entry = task.entry.clone();
            let bound_lease = lease_views.iter().find(|view| {
                task.synthetic_lease_id
                    .as_deref()
                    .is_some_and(|lid| lid == view.lease_id)
                    || (view.task_id.as_deref() == Some(entry.id.as_str())
                        && view.session.is_none_or(|s| s == *owner_session))
            });
            if let Some(view) = bound_lease {
                let vram = if view.demand.uses_local_gpu() {
                    match view.state {
                        LeaseState::Paused => view.retained_vram_mib,
                        _ => view.demand.vram_mib,
                    }
                } else {
                    0
                };
                let ram = match view.state {
                    LeaseState::Paused => view.retained_ram_mib,
                    _ => view.demand.ram_mib,
                };
                entry.vram_mib = (vram > 0).then_some(vram);
                entry.ram_mib = (ram > 0).then_some(ram);
                entry.gpu_exclusive = view.demand.uses_local_gpu() && view.demand.gpu_exclusive;
                entry.priority = Some(view.priority.as_str().to_owned());
            } else if let Some(profile) = task.implicit_profile {
                entry.vram_mib = (profile.vram_mib > 0).then_some(profile.vram_mib);
                entry.ram_mib = (profile.ram_mib > 0).then_some(profile.ram_mib);
                entry.gpu_exclusive = profile.gpu_exclusive;
                entry.priority = Some(profile.priority.as_str().to_owned());
            }

            if task.cancelled || task.paused {
                entry.state = TaskState::Paused;
                entry.eta_seconds = None;
                entry.paused_for = None;
                entry.reason = Some(
                    if task.cancelled {
                        "Cancelled"
                    } else {
                        "Paused"
                    }
                    .into(),
                );
            } else if let Some(owner) = &task.preempted_for {
                entry.state = TaskState::Paused;
                entry.eta_seconds = None;
                entry.paused_for = Some(owner.clone());
                entry.reason = Some(format!("Paused for {owner}"));
            } else if let Some(reason) = &task.blocked {
                entry.state = TaskState::Waiting;
                entry.eta_seconds = None;
                entry.paused_for = None;
                entry.reason = Some(reason.clone());
            } else if !task.running.is_empty()
                || bound_lease.is_some_and(|view| view.state == LeaseState::Active)
            {
                entry.state = TaskState::Running;
                entry.paused_for = None;
                entry.reason = None;
            }
            match entry.state {
                TaskState::Running => next.running += 1,
                TaskState::Waiting if task.blocked.is_some() => {}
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

    // -----------------------------------------------------------------------
    // Public Resource-Aware Scheduler API (Supervisor / HTTP / Integration)
    // -----------------------------------------------------------------------

    pub fn acquire_resource(
        &self,
        caller: AcquireCaller,
        params: ResourceAcquireParams,
        now: Instant,
    ) -> Result<AcquireOutcome, ResourceRpcError> {
        let (result, broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            self.sync_implicit_permits(&mut state);
            self.sync_resources_viewers_without_drain(&mut state, now);
            let res = state.resources.acquire(caller, params, now);
            sync_leases_to_tasks(&mut state);
            (
                res,
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
        result
    }

    pub fn update_resource(
        &self,
        caller: AcquireCaller,
        params: ResourceUpdateParams,
        now: Instant,
    ) -> Result<AcquireOutcome, ResourceRpcError> {
        let (result, broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            self.sync_implicit_permits(&mut state);
            self.sync_resources_viewers_without_drain(&mut state, now);
            let res = state.resources.update(caller, params, now);
            sync_leases_to_tasks(&mut state);
            (
                res,
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
        result
    }

    pub fn renew_resource(
        &self,
        plugin_id: &str,
        worker_gen: u64,
        params: ResourceRenewParams,
        now: Instant,
    ) -> ResourceRenewResult {
        let mut state = self.inner.lock().unwrap();
        state.resources.renew(plugin_id, worker_gen, params, now)
    }

    pub fn release_resource(
        &self,
        plugin_id: &str,
        worker_gen: u64,
        params: ResourceReleaseParams,
        now: Instant,
    ) -> ResourceReleaseResult {
        let alias = plugin_id.rsplit(':').next().unwrap_or(plugin_id);
        self.release_resource_with_caps(plugin_id, alias, worker_gen, false, params, now)
    }

    pub fn release_resource_with_caps(
        &self,
        plugin_id: &str,
        alias: &str,
        worker_gen: u64,
        can_reclaim: bool,
        params: ResourceReleaseParams,
        now: Instant,
    ) -> ResourceReleaseResult {
        let (result, broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            let res =
                state
                    .resources
                    .release(plugin_id, alias, worker_gen, can_reclaim, params, now);
            sync_leases_to_tasks(&mut state);
            (
                res,
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
        result
    }

    pub fn query_resources(
        &self,
        caller_plugin_id: Option<&str>,
        params: ResourceQueryParams,
        now: Instant,
    ) -> Result<ResourceQueryResult, ResourceRpcError> {
        let mut state = self.inner.lock().unwrap();
        self.sync_implicit_permits(&mut state);
        self.sync_resources_viewers_without_drain(&mut state, now);
        state.resources.query(caller_plugin_id, params, now)
    }

    pub fn drain_broker_actions(&self) -> Vec<BrokerAction> {
        self.inner.lock().unwrap().resources.drain_broker_actions()
    }

    pub fn complete_reclaim(
        &self,
        plugin_id: &str,
        worker_gen: u64,
        gpu_index: u16,
        result: ResourceReclaimResult,
        now: Instant,
    ) {
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            state
                .resources
                .complete_reclaim(plugin_id, worker_gen, gpu_index, result, now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub fn complete_pause(
        &self,
        plugin_id: &str,
        worker_gen: u64,
        seq: u64,
        result: ResourcePauseResult,
        now: Instant,
    ) {
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            state
                .resources
                .complete_pause(plugin_id, worker_gen, seq, result, now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub fn fail_pause(&self, plugin_id: &str, worker_gen: u64, seq: u64, reason: String) {
        let (broker_wake, has_actions) = {
            let mut state = self.inner.lock().unwrap();
            state
                .resources
                .fail_pause(plugin_id, worker_gen, seq, reason);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
            )
        };
        fire_wakes(broker_wake, Vec::new(), has_actions);
    }

    pub fn on_host_yield_ack(&self, seq: u64, now: Instant) {
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            state.resources.on_host_yield_ack(seq, now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub fn expire_leases(&self, now: Instant) {
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            // Purge detached viewer entries past VIEWER_RECONNECT_GRACE before syncing.
            state.viewers.retain(|_, v| {
                v.detached_at
                    .is_none_or(|dt| now.saturating_duration_since(dt) < VIEWER_RECONNECT_GRACE)
            });
            self.sync_implicit_permits(&mut state);
            self.sync_resources_viewers_without_drain(&mut state, now);
            state.resources.expire_and_tick(now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub fn evict_plugin_resources(&self, plugin_id: &str, worker_gen: u64, now: Instant) {
        let (broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            state.resources.evict_plugin(plugin_id, worker_gen, now);
            sync_leases_to_tasks(&mut state);
            (
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
    }

    pub fn cancel_waiter(
        &self,
        plugin_id: &str,
        worker_gen: u64,
        rpc_id: &RpcId,
        now: Instant,
    ) -> bool {
        let (cancelled, broker_wake, has_actions, wakes) = {
            let mut state = self.inner.lock().unwrap();
            let cancelled = state
                .resources
                .cancel_waiter(plugin_id, worker_gen, rpc_id, now);
            if cancelled {
                sync_leases_to_tasks(&mut state);
            }
            (
                cancelled,
                state.broker_wake.clone(),
                state.resources.has_pending_actions(),
                state.wakes.values().cloned().collect::<Vec<_>>(),
            )
        };
        fire_wakes(broker_wake, wakes, has_actions);
        cancelled
    }

    pub fn resources_snapshot(&self, gpu_index: u16) -> ResourceBudgetSnapshot {
        let mut state = self.inner.lock().unwrap();
        self.sync_implicit_permits(&mut state);
        state.resources.snapshot(gpu_index, None)
    }

    pub fn resource_summary(&self) -> Option<ResourceSummary> {
        let mut state = self.inner.lock().unwrap();
        self.sync_implicit_permits(&mut state);
        state.resources.resource_summary()
    }

    // -----------------------------------------------------------------------
    // Internal synchronization between Scheduler state and ResourceTable
    // -----------------------------------------------------------------------

    fn build_viewer_resource_map(
        &self,
        state: &State,
        now: Instant,
    ) -> BTreeMap<u64, ViewerResourceState> {
        let (limit, _) = self.cpu_limit_and_backlog(state);
        let _ = limit;
        state
            .viewers
            .iter()
            .map(|(&session, viewer)| {
                let connected = viewer.detached_at.is_none();
                let quiet = connected
                    && viewer.quiet_since.is_some_and(|since| {
                        viewer.backlog == 0 && now.saturating_duration_since(since) >= GPU_QUIET
                    });
                (
                    session,
                    ViewerResourceState {
                        accounted_vram_mib: viewer.accounted_vram_mib,
                        committed_vram_mib: viewer.committed_vram_mib,
                        unyielded_budget_mib: viewer.unyielded_budget_mib,
                        lend: connected && viewer.lend,
                        quiet,
                        connected,
                        detached_at: viewer.detached_at,
                    },
                )
            })
            .collect()
    }

    fn sync_resources_viewers(&self, state: &mut State, now: Instant) {
        let (limit, _) = self.cpu_limit_and_backlog(state);
        state.resources.set_effective_cpu_limit(limit);
        let map = self.build_viewer_resource_map(state, now);
        state.resources.sync_viewers(map, now);
    }

    fn sync_resources_viewers_without_drain(&self, state: &mut State, now: Instant) {
        let (limit, _) = self.cpu_limit_and_backlog(state);
        state.resources.set_effective_cpu_limit(limit);
        let map = self.build_viewer_resource_map(state, now);
        state.resources.set_viewers(map);
    }

    fn sync_implicit_permits(&self, state: &mut State) {
        let (limit, _) = self.cpu_limit_and_backlog(state);
        state.resources.set_effective_cpu_limit(limit);
        let mut permits = Vec::new();
        for ((_, task_id), task) in &state.tasks {
            if task.running.is_empty() {
                continue;
            }
            let cpu_slots: usize = task
                .running
                .iter()
                .filter(|active| active.lane.cpu())
                .map(|active| active.slots)
                .sum();
            let has_gpu = task.running.iter().any(|active| active.lane == Lane::Gpu);
            if !has_gpu && cpu_slots == 0 {
                continue;
            }
            let (gpu_index, vram_mib, ram_mib, gpu_exclusive) = if has_gpu {
                match task.implicit_profile {
                    Some(profile) => (
                        profile.gpu_index,
                        profile.vram_mib,
                        profile.ram_mib,
                        profile.gpu_exclusive,
                    ),
                    None => (0, 0, 0, true),
                }
            } else {
                (0, 0, task.implicit_profile.map_or(0, |p| p.ram_mib), false)
            };
            permits.push(ImplicitPermitUsage {
                task_id: task_id.clone(),
                plugin_id: task.plugin_id.clone(),
                gpu_index,
                vram_mib,
                ram_mib,
                cpu_slots: u16::try_from(cpu_slots).unwrap_or(u16::MAX),
                gpu_exclusive,
            });
        }
        state.resources.set_implicit_permits(permits);
    }
}

fn used_cpu_slots(state: &State) -> usize {
    let implicit_cpu: usize = state
        .tasks
        .iter()
        .filter(|((_, task_id), task)| {
            !state
                .resources
                .has_active_lease_for_task(task_id, task.plugin_id.as_deref())
        })
        .flat_map(|(_, task)| &task.running)
        .filter(|active| active.lane.cpu())
        .map(|active| active.slots)
        .sum();
    implicit_cpu.saturating_add(state.resources.active_explicit_cpu_slots())
}

fn apply_viewer_vram_update(
    viewer: &mut Viewer,
    effective_budget_bytes: u64,
    committed_vram_bytes: Option<u64>,
    yielded: bool,
    host_yield_active: bool,
) -> bool {
    let budget_mib = bytes_to_mib_ceil(effective_budget_bytes);
    let committed_mib = committed_vram_bytes.map(bytes_to_mib_ceil);
    let prev_accounted = viewer.accounted_vram_mib;

    let next_accounted = if viewer.reported_budget_mib.is_none() || budget_mib >= prev_accounted {
        committed_mib.map_or(budget_mib, |c| budget_mib.max(c))
    } else if yielded || committed_mib.is_some_and(|c| c <= budget_mib) {
        committed_mib.map_or(budget_mib, |c| budget_mib.max(c))
    } else {
        // Viewer lowered budget ceiling before texture eviction finished: keep high-water reservation.
        prev_accounted.max(committed_mib.unwrap_or(prev_accounted))
    };

    viewer.accounted_vram_mib = next_accounted;
    viewer.reported_budget_mib = Some(budget_mib);
    viewer.committed_vram_mib = committed_mib;
    viewer.yielded = yielded;
    if (!yielded && !host_yield_active) || budget_mib > viewer.unyielded_budget_mib {
        viewer.unyielded_budget_mib = budget_mib;
    }
    next_accounted < prev_accounted
}

fn sync_leases_to_tasks(state: &mut State) {
    let views = state.resources.lease_views();
    let live_ids: BTreeSet<&str> = views.iter().map(|v| v.lease_id.as_str()).collect();

    // Remove synthesized task rows whose leases were released/evicted.
    state.tasks.retain(|_, task| {
        task.synthetic_lease_id
            .as_deref()
            .is_none_or(|lid| live_ids.contains(lid))
    });

    // Clear stale preemption markers; live ones are re-applied below.
    for task in state.tasks.values_mut() {
        task.preempted_for = None;
    }

    let mut bound_lease_ids: BTreeSet<&str> = BTreeSet::new();
    for view in &views {
        let mut bound_existing = false;
        if let Some(tid) = &view.task_id {
            for ((owner, task_id), task) in &mut state.tasks {
                if task.synthetic_lease_id.is_some() {
                    continue;
                }
                if task_id == tid && view.session.is_none_or(|s| s == *owner) {
                    bound_existing = true;
                    bound_lease_ids.insert(view.lease_id.as_str());
                    task.plugin_id = Some(view.plugin_id.clone());
                    if matches!(view.state, LeaseState::Pausing | LeaseState::Paused)
                        && !view.user_paused
                    {
                        task.preempted_for = view
                            .preempted_by
                            .clone()
                            .or_else(|| Some("scheduler".to_owned()));
                    }
                }
            }
        }

        let should_synthesize = !bound_existing
            && (view.demand.vram_mib > 0 || view.demand.ram_mib > 0 || view.label.is_some());
        if should_synthesize {
            let synth_session = view.session.unwrap_or(0);
            // Always key synthesized lease rows by `<alias>:lease:<lease_id>` so they never
            // collide with or overwrite real scheduler tasks.
            let synth_id = format!("{}:lease:{}", view.alias, view.lease_id);
            let label = view.label.clone().unwrap_or_else(|| view.alias.clone());
            let lane = if view.demand.uses_local_gpu() {
                Lane::Gpu
            } else {
                Lane::Cpu
            };
            let task = state.task((synth_session, synth_id), &label, lane);
            task.entry.label = label;
            task.entry.can_pause = false;
            task.entry.can_cancel = false;
            task.plugin_id = Some(view.plugin_id.clone());
            task.synthetic_lease_id = Some(view.lease_id.clone());
            if matches!(view.state, LeaseState::Pausing | LeaseState::Paused) && !view.user_paused {
                task.preempted_for = view
                    .preempted_by
                    .clone()
                    .or_else(|| Some("scheduler".to_owned()));
            }
        }
    }

    // Prune any previously synthesized row whose lease has since bound to a real task.
    if !bound_lease_ids.is_empty() {
        state.tasks.retain(|_, task| {
            task.synthetic_lease_id
                .as_deref()
                .is_none_or(|lid| !bound_lease_ids.contains(lid))
        });
    }
}

fn fire_wakes(broker_wake: Option<Wake>, session_wakes: Vec<Wake>, has_broker_actions: bool) {
    if has_broker_actions {
        if let Some(wake) = broker_wake {
            wake.wake();
        }
    }
    for wake in session_wakes {
        wake.wake();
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
                plugin_id: None,
                preempted_for: None,
                synthetic_lease_id: None,
                implicit_profile: None,
                blocked: None,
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
    use crate::resources::{ResourceConfig, RESUME_COOLDOWN};
    use spatial_plugin_protocol::{
        ResourceAcquireStatus, ResourceDevice, ResourcePauseResult, ResourcePriority,
        ViewerYieldPolicy,
    };

    fn test_caller(plugin_id: &str, alias: &str, rpc_id: u64) -> AcquireCaller {
        AcquireCaller {
            plugin_id: plugin_id.to_owned(),
            alias: alias.to_owned(),
            worker_gen: 1,
            rpc_id: RpcId::Number(rpc_id),
            can_gpu: true,
            can_pause: true,
            can_reclaim: true,
        }
    }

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

    #[test]
    fn high_water_viewer_vram_never_drops_before_eviction_and_survives_brief_detach() {
        let now = Instant::now();
        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(24576),
            gpu_headroom_mib: Some(2048),
            ram_mib: Some(65536),
            ..Default::default()
        });
        let scheduler = Scheduler::with_resources(8, probe);

        // Attach immediately accounts conservative 6144 MiB default before first /viewport.
        scheduler.attach(1);
        assert_eq!(scheduler.resource_summary().unwrap().viewer_vram_mib, 6144);

        // Frame 1 shrinks budget ceiling to 256 MiB while 6144 MiB is still committed & yielded=false:
        // high-water accounting MUST stay at 6144 MiB!
        scheduler.update_viewer_committed_vram(
            1,
            256 * 1024 * 1024,
            Some(6144 * 1024 * 1024),
            false,
            now,
        );
        assert_eq!(scheduler.resource_summary().unwrap().viewer_vram_mib, 6144);

        // Frame 2 finishes eviction (yielded = true, committed = 256 MiB) -> drops cleanly to 256 MiB.
        scheduler.update_viewer_committed_vram(
            1,
            256 * 1024 * 1024,
            Some(256 * 1024 * 1024),
            true,
            now,
        );
        assert_eq!(scheduler.resource_summary().unwrap().viewer_vram_mib, 256);

        // Restore unyielded 4096 MiB budget, then transiently detach:
        // VRAM stays preserved during VIEWER_RECONNECT_GRACE and clears after expiry.
        scheduler.update_viewer_committed_vram(
            1,
            4096 * 1024 * 1024,
            Some(4096 * 1024 * 1024),
            false,
            now,
        );
        assert_eq!(scheduler.resource_summary().unwrap().viewer_vram_mib, 4096);
        scheduler.detach(1);
        assert_eq!(scheduler.resource_summary().unwrap().viewer_vram_mib, 4096);
        scheduler.expire_leases(now + VIEWER_RECONNECT_GRACE + Duration::from_secs(1));
        assert_eq!(scheduler.resource_summary().unwrap().viewer_vram_mib, 0);
    }

    #[test]
    fn scheduler_task_preemption_user_pause_separation_and_synthesized_rows() {
        let now = Instant::now();
        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(12288),
            gpu_headroom_mib: Some(2048),
            ram_mib: Some(32768),
            ..Default::default()
        });
        let scheduler = Scheduler::with_resources(4, probe);
        // Existing enricher task on session 1 acquires explicit lease bound to `embeddings:embeddings`.
        let permit = scheduler
            .try_permit(1, "embeddings:embeddings", "Embedding media", Lane::Gpu, 0)
            .unwrap();
        let AcquireOutcome::Immediate(bg) = scheduler
            .acquire_resource(
                test_caller("builtin:embeddings", "embeddings", 1),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 2048,
                        ram_mib: 1024,
                        cpu_slots: 1,
                        gpu_exclusive: false,
                        gpu_index: 0,
                        device: ResourceDevice::LocalGpu,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    label: Some("Embedding media".into()),
                    task_id: Some("embeddings:embeddings".into()),
                    session: Some(1),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!("expected immediate grant");
        };
        assert_eq!(bg.status, ResourceAcquireStatus::Granted);
        drop(permit);

        // Active runner needs 9216 MiB (2048 + 9216 > 10240 usable) -> preempts embeddings.
        assert_eq!(
            scheduler
                .acquire_resource(
                    test_caller("builtin:runner", "runner", 1),
                    ResourceAcquireParams {
                        demand: ResourceDemand {
                            vram_mib: 9216,
                            ..Default::default()
                        },
                        priority: ResourcePriority::Active,
                        yieldable: false,
                        label: Some("Running workflow".into()),
                        wait_timeout_ms: 15_000,
                        viewer_yield: ViewerYieldPolicy::Never,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        let pause_seq = scheduler
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SendPause { params, .. } => Some(params.seq),
                _ => None,
            })
            .expect("pause sent");
        scheduler.complete_pause(
            "builtin:embeddings",
            1,
            pause_seq,
            ResourcePauseResult {
                paused: true,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                message: None,
            },
            now + Duration::from_millis(50),
        );
        let runner_lease = scheduler
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire { result, .. } => result.lease_id,
                _ => None,
            })
            .expect("runner granted");

        // Summary shows embeddings preempted ("Paused for Running workflow"), manual Resume blocked,
        // and synthesized runner row has can_pause = false, can_cancel = false.
        let sum = scheduler.summary(1);
        let emb_row = sum
            .tasks
            .iter()
            .find(|t| t.id == "embeddings:embeddings")
            .expect("embeddings row");
        assert_eq!(emb_row.state, TaskState::Paused);
        assert_eq!(emb_row.paused_for.as_deref(), Some("Running workflow"));
        assert_eq!(
            emb_row.reason.as_deref(),
            Some("Paused for Running workflow")
        );
        assert!(
            !scheduler.control(1, "embeddings:embeddings", TaskControlAction::Resume),
            "manual Resume must be ignored while only preempted"
        );
        assert!(
            !scheduler.may_prepare(1, "embeddings:embeddings", "Embedding media", Lane::Gpu),
            "preempted enricher must not start new batches"
        );

        let runner_row = sum
            .tasks
            .iter()
            .find(|t| t.label == "Running workflow")
            .expect("synthesized runner row");
        assert!(!runner_row.can_pause);
        assert!(!runner_row.can_cancel);
        assert_eq!(runner_row.vram_mib, Some(9216));

        // User explicitly pauses embeddings while preempted -> releasing runner must NOT auto-resume it!
        assert!(scheduler.control(1, "embeddings:embeddings", TaskControlAction::Pause));
        scheduler.release_resource(
            "builtin:runner",
            1,
            ResourceReleaseParams {
                lease_id: Some(runner_lease),
                ..Default::default()
            },
            now + Duration::from_millis(200),
        );
        scheduler.drain_broker_actions();
        scheduler.expire_leases(
            now + Duration::from_millis(200) + RESUME_COOLDOWN + Duration::from_secs(1),
        );
        assert!(
            !scheduler
                .drain_broker_actions()
                .iter()
                .any(|a| matches!(a, BrokerAction::SendResume { .. })),
            "user-paused task must stay paused even after preemptor finishes"
        );
        // Synthesized runner row was cleaned up on release.
        assert!(scheduler
            .summary(1)
            .tasks
            .iter()
            .all(|t| t.label != "Running workflow"));
    }

    #[test]
    fn cancel_waiter_is_scoped_and_disconnect_evicts_all_plugin_resources() {
        let now = Instant::now();
        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(12288),
            gpu_headroom_mib: Some(2048),
            ..Default::default()
        });
        let scheduler = Scheduler::with_resources(4, probe);
        // Plugin A takes 8 GiB.
        let AcquireOutcome::Immediate(_) = scheduler
            .acquire_resource(
                test_caller("builtin:a", "a", 1),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 8192,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Active,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        // Plugin B queues with rpc_id = 1.
        assert_eq!(
            scheduler
                .acquire_resource(
                    test_caller("builtin:b", "b", 1),
                    ResourceAcquireParams {
                        demand: ResourceDemand {
                            vram_mib: 8192,
                            ..Default::default()
                        },
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 15_000,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        // Plugin C sending cancel for rpc_id = 1 MUST NOT cancel Plugin B's waiter!
        assert!(!scheduler.cancel_waiter("builtin:c", 1, &RpcId::Number(1), now));
        assert!(scheduler.cancel_waiter("builtin:b", 1, &RpcId::Number(1), now));
        let actions = scheduler.drain_broker_actions();
        assert!(actions.iter().any(|a| matches!(
            a,
            BrokerAction::ReplyAcquire { plugin_id, result, .. }
            if plugin_id == "builtin:b" && result.status == ResourceAcquireStatus::Cancelled
        )));

        // Evicting Plugin A cleans up its lease and synthesized row immediately.
        scheduler.evict_plugin_resources("builtin:a", 1, now);
        assert_eq!(scheduler.resource_summary().unwrap().plugins_vram_mib, 0);
    }

    #[test]
    fn frame1_eviction_drain_preserves_unyielded_budget_and_query_does_not_drain_waiters() {
        let now = Instant::now();
        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(24576),
            gpu_headroom_mib: Some(2048),
            ..Default::default()
        });
        let scheduler = Scheduler::with_resources(4, probe);
        scheduler.attach(1);
        scheduler.viewer_load_with_vram(
            1,
            0,
            false,
            true,
            6144 * 1024 * 1024,
            Some(6144 * 1024 * 1024),
            false,
            now,
        );
        scheduler.drain_broker_actions();

        // Heavy waiter (18 GiB) triggers SetHostYield (evict_to_mib = 4096 MiB).
        assert_eq!(
            scheduler
                .acquire_resource(
                    test_caller("builtin:heavy", "heavy", 1),
                    ResourceAcquireParams {
                        demand: ResourceDemand {
                            vram_mib: 18432,
                            ..Default::default()
                        },
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 15_000,
                        viewer_yield: ViewerYieldPolicy::IfNeeded,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        assert!(scheduler
            .drain_broker_actions()
            .iter()
            .any(|a| matches!(a, BrokerAction::SetHostYield { .. })));

        // Frame 1 of eviction drain: viewer lowered budget to 4096 MiB while committed is still
        // 6144 MiB and yielded == false. `unyielded_budget_mib` MUST stay 6144 MiB!
        scheduler.update_viewer_committed_vram(
            1,
            4096 * 1024 * 1024,
            Some(6144 * 1024 * 1024),
            false,
            now + Duration::from_millis(16),
        );
        assert_eq!(
            scheduler.inner.lock().unwrap().viewers[&1].unyielded_budget_mib,
            6144
        );
        // Frame 2: viewer finishes evicting (`yielded == true`, committed == 4096 MiB) -> grants heavy!
        scheduler.update_viewer_committed_vram(
            1,
            4096 * 1024 * 1024,
            Some(4096 * 1024 * 1024),
            true,
            now + Duration::from_millis(32),
        );
        assert!(scheduler.drain_broker_actions().iter().any(|a| matches!(
            a,
            BrokerAction::ReplyAcquire { result, .. }
            if result.status == ResourceAcquireStatus::Granted && result.viewer_yielded
        )));
        // Host yield MUST remain active because unyielded_budget_mib is still 6144 MiB!
        assert!(scheduler
            .inner
            .lock()
            .unwrap()
            .resources
            .is_host_yield_active());

        // Dry-run query_resources must NEVER drain waiters or emit BrokerActions!
        let _ = scheduler
            .query_resources(
                Some("builtin:other"),
                ResourceQueryParams {
                    demand: ResourceDemand {
                        vram_mib: 1024,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Active,
                },
                now + Duration::from_millis(40),
            )
            .unwrap();
        assert!(scheduler.drain_broker_actions().is_empty());
    }

    #[test]
    fn synthesized_row_uses_lease_key_prunes_on_real_task_and_explicit_cpu_slots_count() {
        let now = Instant::now();
        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(16384),
            gpu_headroom_mib: Some(1024),
            ..Default::default()
        });
        let scheduler = Scheduler::with_resources(2, probe);

        // Acquire a lease referencing `emb:embeddings` BEFORE the real task registers, with
        // can_reclaim = false and 2 CPU slots (filling the 2-worker CPU pool!).
        let mut caller = test_caller("builtin:emb", "emb", 1);
        caller.can_reclaim = false;
        let AcquireOutcome::Immediate(granted) = scheduler
            .acquire_resource(
                caller,
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 2048,
                        cpu_slots: 2,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Active,
                    label: Some("Embeddings".into()),
                    task_id: Some("emb:embeddings".into()),
                    session: Some(1),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let lid = granted.lease_id.unwrap();

        // Synthesized row uses `<alias>:lease:<lease_id>`, NOT `emb:embeddings`.
        let summary_before = scheduler.summary(1);
        assert!(summary_before
            .tasks
            .iter()
            .any(|t| t.id == format!("emb:lease:{lid}") && !t.can_pause && !t.can_cancel));

        // Explicit 2 CPU slots fill the 2-worker CPU pool so a new implicit CPU permit waits.
        assert!(scheduler
            .try_permit(1, "core:probe", "Probe", Lane::Cpu, 0)
            .is_none());

        // Real task `emb:embeddings` registers -> synthesized row is pruned without colliding!
        scheduler.waiting(1, "emb:embeddings", "Embeddings", Lane::Gpu, "Running");
        let summary_after = scheduler.summary(1);
        assert!(summary_after
            .tasks
            .iter()
            .any(|t| t.id == "emb:embeddings" && t.can_pause && t.can_cancel));
        assert!(summary_after
            .tasks
            .iter()
            .all(|t| t.id != format!("emb:lease:{lid}")));

        // release_resource must respect lease.can_reclaim == false (not force true!).
        scheduler.release_resource(
            "builtin:emb",
            1,
            ResourceReleaseParams {
                lease_id: Some(lid),
                retained_vram_mib: 2048,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now + Duration::from_millis(10),
        );
        let cache = scheduler
            .inner
            .lock()
            .unwrap()
            .resources
            .idle_caches()
            .get(&("builtin:emb".to_owned(), 0))
            .cloned()
            .expect("idle cache recorded");
        assert!(!cache.reclaimable);
        // Once explicit CPU lease released, implicit CPU permit is admitted!
        assert!(scheduler
            .try_permit(1, "core:probe", "Probe", Lane::Cpu, 0)
            .is_some());
    }

    #[test]
    fn attach_on_small_gpu_with_zero_plugins_never_emits_host_yield_and_accepts_lower_budget() {
        let now = Instant::now();
        // 6 GiB GPU with 614 MiB headroom; Viewer::default() starts at 6144 MiB.
        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(6144),
            gpu_headroom_mib: Some(614),
            ..Default::default()
        });
        let scheduler = Scheduler::with_resources(4, probe);
        scheduler.attach(1);
        assert!(
            !scheduler
                .inner
                .lock()
                .unwrap()
                .resources
                .is_host_yield_active(),
            "attach on 6 GiB GPU with zero plugins must not enter host_yield"
        );
        assert!(scheduler.drain_broker_actions().is_empty());

        // Viewer reports its actual configured 2 GiB budget (yielded == false):
        // `unyielded_budget_mib` must lower cleanly from 6144 to 2048!
        scheduler.update_viewer_committed_vram(
            1,
            2048 * 1024 * 1024,
            Some(1024 * 1024 * 1024),
            false,
            now + Duration::from_millis(16),
        );
        assert_eq!(
            scheduler.inner.lock().unwrap().viewers[&1].unyielded_budget_mib,
            2048
        );
        assert!(scheduler.drain_broker_actions().is_empty());
    }
}
