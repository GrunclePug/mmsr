//! Data-oriented persistent worker pool for local file metadata probing.
//!
//! All pending image probes live in one contiguous work column ([`ProbeColumn`]),
//! rebuilt only when new items arrive or camera ordering changes. Persistent
//! worker threads (lazily spawned up to the CPU slots granted by the scheduler)
//! pop fixed-size slices atomically until the column is drained, publish
//! completed chunks in bulk, and wake the session worker immediately without
//! polling timers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use spatial_plugin_protocol::{FacetValue, Representation, RepresentationAccess};

use crate::catalog::approved_path;
use crate::core_builtin;
use crate::scheduler::Permit;
use crate::wake::Wake;

/// Items claimed per atomic cursor advance by each image probe worker.
pub(crate) const IMAGE_PROBE_CHUNK: usize = 16;

pub(crate) type ProbeOutput = (BTreeMap<String, FacetValue>, Vec<Representation>);

pub(crate) struct ProbeTask {
    pub id: u64,
    pub primary_rev: u64,
    pub roots_gen: u64,
    pub repr: Representation,
    pub roots: Arc<Vec<PathBuf>>,
}

pub(crate) struct ProbeResult {
    pub id: u64,
    pub primary_rev: u64,
    pub roots_gen: u64,
    pub output: Option<ProbeOutput>,
}

struct ProbeColumn {
    tasks: Vec<ProbeTask>,
    cursor: AtomicUsize,
    cancelled: AtomicBool,
    permit_cancel: Arc<AtomicBool>,
}

impl ProbeColumn {
    fn has_remaining(&self) -> bool {
        !self.cancelled.load(Ordering::Acquire)
            && !self.permit_cancel.load(Ordering::Acquire)
            && self.cursor.load(Ordering::Acquire) < self.tasks.len()
    }
}

struct PoolState {
    column: Option<Arc<ProbeColumn>>,
    target_workers: usize,
    shutdown: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    condvar: Condvar,
    results: Mutex<Vec<ProbeResult>>,
    in_flight_chunks: AtomicUsize,
    cache: PathBuf,
    session_cancelled: Arc<AtomicBool>,
    wake: Wake,
}

pub(crate) struct ImageProbePool {
    shared: Arc<PoolShared>,
    max_workers: usize,
    workers: Vec<thread::JoinHandle<()>>,
    permit: Option<Permit>,
    granted_slots: usize,
    active_ids: Vec<u64>,
}

impl ImageProbePool {
    pub(crate) fn new(
        cache: PathBuf,
        max_workers: usize,
        session_cancelled: Arc<AtomicBool>,
        wake: Wake,
    ) -> Self {
        let max_workers = max_workers.clamp(1, 64);
        Self {
            shared: Arc::new(PoolShared {
                state: Mutex::new(PoolState {
                    column: None,
                    target_workers: 0,
                    shutdown: false,
                }),
                condvar: Condvar::new(),
                results: Mutex::new(Vec::new()),
                in_flight_chunks: AtomicUsize::new(0),
                cache,
                session_cancelled,
                wake,
            }),
            max_workers,
            workers: Vec::new(),
            permit: None,
            granted_slots: 0,
            active_ids: Vec::new(),
        }
    }

    fn ensure_workers(&mut self, needed: usize) {
        let target = needed.clamp(1, self.max_workers);
        while self.workers.len() < target {
            let index = self.workers.len();
            let shared = Arc::clone(&self.shared);
            let handle = thread::Builder::new()
                .name(format!("spatial-probe-{index}"))
                .spawn(move || worker_loop(index, shared))
                .expect("spawn probe worker");
            self.workers.push(handle);
        }
    }

    pub(crate) fn set_target_workers(&self, target: usize) {
        let ceiling = self.granted_slots.min(self.max_workers).max(1);
        let target = target.clamp(1, ceiling);
        let mut state = self.shared.state.lock().unwrap();
        if state.target_workers != target {
            let grew = target > state.target_workers;
            state.target_workers = target;
            if grew {
                self.shared.condvar.notify_all();
            }
        }
    }

    pub(crate) fn has_live_permit(&self) -> bool {
        self.permit
            .as_ref()
            .is_some_and(|permit| !permit.cancelled())
    }

    pub(crate) fn granted_slots(&self) -> usize {
        if self.has_live_permit() {
            self.granted_slots
        } else {
            0
        }
    }

    pub(crate) fn permit_cancelled(&self) -> bool {
        self.permit.as_ref().is_some_and(Permit::cancelled)
    }

    pub(crate) fn take_permit(&mut self) -> Option<Permit> {
        self.granted_slots = 0;
        self.permit.take()
    }

    /// Replaces the current work column in one atomic swap. Workers still
    /// running on an older column stop after their current item and pick up the
    /// new column immediately.
    pub(crate) fn install_column(
        &mut self,
        tasks: Vec<ProbeTask>,
        permit: Option<(Permit, usize)>,
    ) {
        if let Some((permit, slots)) = permit {
            self.permit = Some(permit);
            self.granted_slots = slots.clamp(1, self.max_workers);
        }
        let permit_cancel = self
            .permit
            .as_ref()
            .map(Permit::cancellation)
            .unwrap_or_default();
        self.active_ids = tasks.iter().map(|task| task.id).collect();
        if tasks.is_empty() {
            self.cancel_column();
            return;
        }
        let target = tasks
            .len()
            .div_ceil(IMAGE_PROBE_CHUNK)
            .min(self.granted_slots.max(1))
            .clamp(1, self.max_workers);
        self.ensure_workers(target);
        let column = Arc::new(ProbeColumn {
            tasks,
            cursor: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            permit_cancel,
        });
        let mut state = self.shared.state.lock().unwrap();
        state.target_workers = target;
        if let Some(previous) = state.column.replace(column) {
            previous.cancelled.store(true, Ordering::Release);
        }
        self.shared.condvar.notify_all();
    }

    pub(crate) fn cancel_column(&mut self) {
        self.active_ids.clear();
        let mut state = self.shared.state.lock().unwrap();
        if let Some(previous) = state.column.take() {
            previous.cancelled.store(true, Ordering::Release);
        }
    }

    /// Drains all completed probe outputs in one O(1) buffer swap.
    pub(crate) fn drain(&self) -> Vec<ProbeResult> {
        let mut guard = self.shared.results.lock().unwrap();
        if guard.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut *guard)
        }
    }

    /// Whether workers still have unpopped tasks, active chunks, or unread results.
    pub(crate) fn is_busy(&self) -> bool {
        {
            let state = self.shared.state.lock().unwrap();
            if state
                .column
                .as_ref()
                .is_some_and(|column| column.has_remaining())
            {
                return true;
            }
            // Workers increment `in_flight_chunks` before releasing `state`, so
            // checking it under the same lock rules out missing a chunk claim.
            if self.shared.in_flight_chunks.load(Ordering::Acquire) > 0 {
                return true;
            }
        }
        !self.shared.results.lock().unwrap().is_empty()
    }

    #[cfg(test)]
    pub(crate) fn active_column_ids(&self) -> &[u64] {
        &self.active_ids
    }
}

impl Drop for ImageProbePool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap();
            state.shutdown = true;
            if let Some(column) = state.column.take() {
                column.cancelled.store(true, Ordering::Release);
            }
            self.shared.condvar.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn worker_loop(worker_index: usize, shared: Arc<PoolShared>) {
    let mut local = Vec::with_capacity(IMAGE_PROBE_CHUNK);
    loop {
        let column = {
            let mut state = shared.state.lock().unwrap();
            loop {
                if state.shutdown || shared.session_cancelled.load(Ordering::Acquire) {
                    return;
                }
                if worker_index < state.target_workers {
                    if let Some(column) = state
                        .column
                        .as_ref()
                        .filter(|column| column.has_remaining())
                    {
                        shared.in_flight_chunks.fetch_add(1, Ordering::AcqRel);
                        break Arc::clone(column);
                    }
                }
                state = shared.condvar.wait(state).unwrap();
            }
        };

        let start = column.cursor.fetch_add(IMAGE_PROBE_CHUNK, Ordering::AcqRel);
        if start < column.tasks.len() {
            let end = (start + IMAGE_PROBE_CHUNK).min(column.tasks.len());
            let cancelled = || {
                shared.session_cancelled.load(Ordering::Acquire)
                    || column.cancelled.load(Ordering::Acquire)
                    || column.permit_cancel.load(Ordering::Acquire)
            };
            local.clear();
            for task in &column.tasks[start..end] {
                if cancelled() {
                    break;
                }
                let output = match &task.repr.access {
                    RepresentationAccess::FilePath { path }
                        if approved_path(Path::new(path), &task.roots).is_some() =>
                    {
                        Some(core_builtin::probe_file_cancellable(
                            &task.repr,
                            &shared.cache,
                            cancelled,
                        ))
                    }
                    _ => None,
                };
                if cancelled() {
                    break;
                }
                local.push(ProbeResult {
                    id: task.id,
                    primary_rev: task.primary_rev,
                    roots_gen: task.roots_gen,
                    output,
                });
            }
            if !local.is_empty() {
                shared.results.lock().unwrap().append(&mut local);
            }
        }
        let remaining_in_flight = shared.in_flight_chunks.fetch_sub(1, Ordering::AcqRel) - 1;
        // Wake when we produced results OR when the very last worker finishes
        // draining a column so the session releases its permit immediately.
        if remaining_in_flight == 0 || !shared.results.lock().unwrap().is_empty() {
            shared.wake.wake();
        }
    }
}
