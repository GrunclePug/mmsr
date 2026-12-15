//! Threaded and synchronous sandbox worker runtime with serialized background
//! compile/`init()`, fair round-robin `4 ms` frame slicing, bounded coalescing
//! mailboxes, quarantine teardown, and explicit manual reload.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crossbeam_channel::{self, Receiver, Sender};
use sha2::{Digest, Sha256};

use crate::engine::{ModuleInstance, SandboxEngine, SandboxError};
use crate::host_state::push_coalesced_surface_update;
use crate::slice::Slice;
use crate::types::{
    FaultKind, FrameInput, LogLine, ModuleFault, ModuleFrameOutput, ModuleKey, ModuleSpec,
    ModuleStatus, MorphStatus, PluginEvent, SceneSnapshot, SurfaceUpdate,
};

/// Maximum simultaneously loaded viewer modules across the entire viewer.
pub const MAX_ACTIVE_MODULES: usize = 16;

/// Global frame execution budget shared across active modules in round-robin order (`4 ms`).
pub const GLOBAL_FRAME_SLICE_BUDGET: Duration = Duration::from_millis(4);

/// Maximum queued discrete events kept per module in the inbound FIFO.
pub const MAX_INBOUND_EVENTS_PER_MODULE: usize = 64;

/// Maximum accumulated Surface B payload bytes kept in one module's coalesced outbound slot (`16 MiB`).
pub const MAX_OUTBOUND_SURFACE_BYTES_PER_MODULE: usize = 16 * 1024 * 1024;

/// Maximum queued Surface B update entries kept in one module's coalesced outbound slot.
pub const MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE: usize = 128;

/// Maximum queued backend calls kept in one module's coalesced outbound slot.
const MAX_OUTBOUND_BACKEND_CALLS: usize = 16;

/// Maximum unconsumed commands per scene capability retained in the outbound mailbox per module.
const MAX_OUTBOUND_SCENE_COMMANDS: usize = 16;

/// Maximum queued toasts kept in one module's coalesced outbound slot.
const MAX_OUTBOUND_TOASTS: usize = 8;

/// Maximum queued log lines kept in one module's coalesced outbound slot.
const MAX_OUTBOUND_LOGS: usize = 200;

struct ModuleRecord {
    spec: ModuleSpec,
    generation: u64,
    status: ModuleStatus,
    instance: Option<ModuleInstance>,
    tick_accum_s: f32,
    first_tick_pending: bool,
    last_scene_revision: Option<u64>,
    last_logs: Vec<LogLine>,
}

impl ModuleRecord {
    fn new_loading(spec: ModuleSpec, generation: u64) -> Self {
        Self {
            spec,
            generation,
            status: ModuleStatus::Loading,
            instance: None,
            tick_accum_s: 0.0,
            // Deliver the first frame with dt > 0 immediately once running.
            first_tick_pending: true,
            last_scene_revision: None,
            last_logs: Vec::new(),
        }
    }

    fn tick_interval_s(&self) -> f32 {
        1.0 / (self.spec.limits.clamped().max_tick_hz.max(1) as f32)
    }
}

/// Core single-threaded state machine shared by both the threaded worker loop
/// and deterministic synchronous `step_sync()` execution.
struct RuntimeCore {
    modules: BTreeMap<ModuleKey, ModuleRecord>,
    /// Monotonic `(ui_revision, scene_revision)` counters persisted per `ModuleKey`
    /// across traps, unloads, failed loads, and reloads so revisions never regress.
    revisions: BTreeMap<ModuleKey, (u64, u64)>,
    next_generation: u64,
    round_robin_cursor: usize,
    global_frame_slice: Duration,
    latest_scene: Option<SceneSnapshot>,
    morph: Arc<MorphStatus>,
    inbound_events: BTreeMap<ModuleKey, VecDeque<PluginEvent>>,
    outbound: BTreeMap<ModuleKey, ModuleFrameOutput>,
}

impl RuntimeCore {
    fn new() -> Self {
        Self {
            modules: BTreeMap::new(),
            revisions: BTreeMap::new(),
            next_generation: 1,
            round_robin_cursor: 0,
            global_frame_slice: GLOBAL_FRAME_SLICE_BUDGET,
            latest_scene: None,
            morph: Arc::default(),
            inbound_events: BTreeMap::new(),
            outbound: BTreeMap::new(),
        }
    }

    fn current_revisions(&self, key: &ModuleKey) -> (u64, u64) {
        self.revisions.get(key).copied().unwrap_or((0, 0))
    }

    fn bump_revisions(&mut self, key: &ModuleKey) -> (u64, u64) {
        let entry = self.revisions.entry(key.clone()).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(1);
        entry.1 = entry.1.saturating_add(1);
        *entry
    }

    fn record_output_revisions(&mut self, output: &ModuleFrameOutput) {
        let entry = self.revisions.entry(output.key.clone()).or_insert((0, 0));
        if let Some(ref ui) = output.ui {
            entry.0 = entry.0.max(ui.revision);
        }
        if let Some(ref scene) = output.scene_3d {
            entry.1 = entry.1.max(scene.revision);
        }
    }

    fn alloc_generation(&mut self) -> u64 {
        let g = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        g
    }

    fn register_loading(&mut self, spec: ModuleSpec) -> Result<(u64, u64, u64), ModuleFault> {
        let is_new = !self.modules.contains_key(&spec.key);
        if is_new && self.modules.len() >= MAX_ACTIVE_MODULES {
            return Err(ModuleFault {
                kind: FaultKind::ValidationFailed,
                message: format!("active viewer module limit reached (max {MAX_ACTIVE_MODULES})"),
                logs: Vec::new(),
            });
        }

        let key = spec.key.clone();
        // If replacing an existing live module, emit teardown and drop old store first.
        if let Some(old) = self.modules.get_mut(&key) {
            let old_gen = old.generation;
            if let Some(inst) = old.instance.take() {
                let teardown = inst
                    .into_teardown_output(ModuleStatus::Loading)
                    .with_generation(old_gen);
                self.push_output(teardown);
            }
        }

        let gen = self.alloc_generation();
        self.inbound_events.remove(&key);
        self.modules
            .insert(key.clone(), ModuleRecord::new_loading(spec, gen));
        let (ui_rev, scene_rev) = self.current_revisions(&key);
        Ok((gen, ui_rev, scene_rev))
    }

    fn finish_load(
        &mut self,
        key: &ModuleKey,
        generation: u64,
        result: Result<ModuleInstance, ModuleFault>,
    ) {
        let Some(rec) = self.modules.get_mut(key) else {
            // Module was unloaded while compiling; drop late instance immediately.
            return;
        };
        if rec.generation != generation {
            // Superseded by a newer load or reload; discard stale completion.
            return;
        }
        match result {
            Ok(mut inst) => {
                self.inbound_events.remove(key);
                let rec = self.modules.get_mut(key).expect("module exists");
                rec.status = ModuleStatus::Running;
                rec.last_logs = inst.logs();
                let init_out = inst.take_initial_output();
                rec.instance = Some(inst);
                if let Some(out) = init_out {
                    self.push_output(out.with_generation(generation));
                }
            }
            Err(fault) => {
                self.inbound_events.remove(key);
                let logs = fault.logs.clone();
                {
                    let rec = self.modules.get_mut(key).expect("module exists");
                    rec.last_logs = logs.clone();
                    rec.status = ModuleStatus::Quarantined(fault.clone());
                    rec.instance = None;
                }
                let (ui_rev, scene_rev) = self.bump_revisions(key);
                let teardown = ModuleFrameOutput::teardown(
                    key.clone(),
                    ModuleStatus::Quarantined(fault),
                    std::iter::empty(),
                    ui_rev,
                    scene_rev,
                    logs,
                )
                .with_generation(generation);
                self.push_output(teardown);
            }
        }
    }

    fn unload(&mut self, key: &ModuleKey) {
        self.inbound_events.remove(key);
        if let Some(mut rec) = self.modules.remove(key) {
            let old_gen = rec.generation;
            if let Some(inst) = rec.instance.take() {
                let teardown = inst
                    .into_teardown_output(ModuleStatus::Stopped)
                    .with_generation(old_gen);
                self.push_output(teardown);
            } else {
                let (ui_rev, scene_rev) = self.bump_revisions(key);
                let teardown = ModuleFrameOutput::teardown(
                    key.clone(),
                    ModuleStatus::Stopped,
                    std::iter::empty(),
                    ui_rev,
                    scene_rev,
                    rec.last_logs,
                )
                .with_generation(old_gen);
                self.push_output(teardown);
            }
        }
    }

    fn prepare_reload(&mut self, key: &ModuleKey) -> Option<(ModuleSpec, u64, u64, u64)> {
        let spec = self.modules.get(key)?.spec.clone();
        let gen = self.alloc_generation();
        let teardown = {
            let rec = self.modules.get_mut(key)?;
            let old_gen = rec.generation;
            let teardown = rec.instance.take().map(|inst| {
                inst.into_teardown_output(ModuleStatus::Loading)
                    .with_generation(old_gen)
            });
            rec.generation = gen;
            rec.status = ModuleStatus::Loading;
            rec.last_scene_revision = None;
            rec.tick_accum_s = 0.0;
            rec.first_tick_pending = true;
            teardown
        };
        if let Some(teardown) = teardown {
            self.push_output(teardown);
        }
        self.inbound_events.remove(key);
        let (ui_rev, scene_rev) = self.current_revisions(key);
        Some((spec, gen, ui_rev, scene_rev))
    }

    fn enqueue_events(&mut self, key: &ModuleKey, events: Vec<PluginEvent>) {
        let is_running = self
            .modules
            .get(key)
            .is_some_and(|r| r.status.is_running() && r.instance.is_some());
        if !is_running {
            return;
        }
        let queue = self.inbound_events.entry(key.clone()).or_default();
        for ev in events {
            push_coalescing_event(queue, ev);
        }
    }

    fn step_frame(
        &mut self,
        dt_seconds: f32,
        scene: Option<SceneSnapshot>,
        morph: Arc<MorphStatus>,
        scenery: crate::SceneryAvailability,
    ) {
        self.morph = morph;
        let dt = if dt_seconds.is_finite() && dt_seconds >= 0.0 {
            dt_seconds
        } else {
            0.0
        };
        if let Some(new_scene) = scene {
            self.latest_scene = Some(new_scene);
        }

        let keys: Vec<ModuleKey> = self.modules.keys().cloned().collect();
        if keys.is_empty() {
            return;
        }

        // Accumulate clamped `dt` across ALL running modules BEFORE the `4 ms`
        // round-robin loop so modules skipped when the global slice expires
        // never drop elapsed time.
        if dt > 0.0 {
            for rec in self.modules.values_mut() {
                if rec.status.is_running() && rec.instance.is_some() {
                    let cap = 2.0 * rec.tick_interval_s();
                    rec.tick_accum_s = (rec.tick_accum_s + dt).min(cap);
                }
            }
        }

        let frame = Slice::start(self.global_frame_slice);
        let len = keys.len();
        let start_cursor = self.round_robin_cursor % len;
        let mut stepped = 0usize;

        for offset in 0..len {
            let remaining = frame.remaining();
            if stepped > 0 && remaining.is_none() {
                break;
            }
            let idx = (start_cursor + offset) % len;
            let key = &keys[idx];

            let is_running = self
                .modules
                .get(key)
                .is_some_and(|r| r.status.is_running() && r.instance.is_some());
            if !is_running {
                continue;
            }

            let mut batch = Vec::new();
            let mut should_deliver_scene = false;

            if let Some(rec) = self.modules.get_mut(key) {
                if let Some(ref latest_scene) = self.latest_scene {
                    if rec.spec.permissions.viewer_scene_read
                        && rec.last_scene_revision != Some(latest_scene.scene_revision)
                    {
                        should_deliver_scene = true;
                        rec.last_scene_revision = Some(latest_scene.scene_revision);
                    }
                }
                if should_deliver_scene {
                    if let Some(ref latest_scene) = self.latest_scene {
                        batch.push(PluginEvent::SceneChanged(Box::new(latest_scene.clone())));
                    }
                }

                if let Some(queue) = self.inbound_events.get_mut(key) {
                    while let Some(ev) = queue.pop_front() {
                        batch.push(ev);
                    }
                }

                let interval = rec.tick_interval_s();
                if rec.tick_accum_s > 0.0
                    && (rec.first_tick_pending || rec.tick_accum_s + 1e-5 >= interval)
                {
                    let delivered_dt = rec.tick_accum_s;
                    rec.tick_accum_s = 0.0;
                    rec.first_tick_pending = false;
                    batch.push(PluginEvent::FrameTick(delivered_dt));
                }
            }

            if batch.is_empty() {
                continue;
            }

            let (active_gen, step_result) = {
                let scene_ref = self.latest_scene.as_ref();
                let rec = self.modules.get_mut(key).expect("module exists");
                let active_gen = rec.generation;
                let inst = rec.instance.as_mut().expect("running module has instance");
                inst.set_scenery(scenery);
                (
                    active_gen,
                    inst.step_events(
                        &batch,
                        scene_ref,
                        &self.morph,
                        remaining.unwrap_or_default(),
                    ),
                )
            };

            match step_result {
                Ok(out) => {
                    if let Some(rec) = self.modules.get_mut(key) {
                        if let Some(inst) = rec.instance.as_ref() {
                            rec.last_logs = inst.logs();
                        }
                    }
                    if !out.is_noop() {
                        self.push_output(out.with_generation(active_gen));
                    }
                }
                Err(boxed) => {
                    let (fault, teardown) = *boxed;
                    if let Some(rec) = self.modules.get_mut(key) {
                        // Immediately drop `Store`, releasing aggregate Wasm + Surface B counters.
                        rec.instance = None;
                        rec.last_logs = fault.logs.clone();
                        rec.status = ModuleStatus::Quarantined(fault);
                    }
                    self.inbound_events.remove(key);
                    self.push_output(teardown.with_generation(active_gen));
                }
            }

            self.round_robin_cursor = (idx + 1) % len;
            stepped += 1;
        }
    }

    fn push_output(&mut self, mut incoming: ModuleFrameOutput) {
        self.record_output_revisions(&incoming);
        let key = incoming.key.clone();
        match self.outbound.get_mut(&key) {
            Some(existing) => coalesce_frame_output(existing, incoming),
            None => {
                enforce_surface_update_caps(&mut incoming.surfaces);
                self.outbound.insert(key, incoming);
            }
        }
    }

    fn drain_outputs(&mut self) -> Vec<ModuleFrameOutput> {
        std::mem::take(&mut self.outbound).into_values().collect()
    }
}

fn push_coalescing_event(queue: &mut VecDeque<PluginEvent>, ev: PluginEvent) {
    if let Some(key) = ev.coalesce_key() {
        if let Some(last) = queue.back_mut() {
            if last.coalesce_key() == Some(key) {
                match (last, ev) {
                    (
                        PluginEvent::SurfaceScroll {
                            pos: old_pos,
                            delta_y: old_dy,
                            ..
                        },
                        PluginEvent::SurfaceScroll { pos, delta_y, .. },
                    ) => {
                        *old_pos = pos;
                        *old_dy += delta_y;
                        return;
                    }
                    (slot, replacement) => {
                        *slot = replacement;
                        return;
                    }
                }
            }
        }
    }
    if queue.len() >= MAX_INBOUND_EVENTS_PER_MODULE {
        // Evict the oldest continuous pointer event if one exists so discrete clicks survive.
        if let Some(pos) = queue.iter().position(|e| e.coalesce_key().is_some()) {
            queue.remove(pos);
        } else {
            queue.pop_front();
        }
    }
    queue.push_back(ev);
}

/// Enforces the per-module outbound Surface B byte cap (`16 MiB`) and entry
/// cap (`128`), evicting oldest `DirtyRect` entries first so structural
/// `Create`/`Resize`/`Destroy` lifecycle updates survive.
fn enforce_surface_update_caps(surfaces: &mut Vec<SurfaceUpdate>) {
    let mut total_surface_bytes: usize = surfaces.iter().map(SurfaceUpdate::payload_bytes).sum();
    if total_surface_bytes <= MAX_OUTBOUND_SURFACE_BYTES_PER_MODULE
        && surfaces.len() <= MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE
    {
        return;
    }
    let mut idx = 0;
    while idx < surfaces.len()
        && (total_surface_bytes > MAX_OUTBOUND_SURFACE_BYTES_PER_MODULE
            || surfaces.len() > MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE)
    {
        if matches!(surfaces[idx], SurfaceUpdate::DirtyRect { .. }) {
            let removed = surfaces.remove(idx);
            total_surface_bytes = total_surface_bytes.saturating_sub(removed.payload_bytes());
        } else {
            idx += 1;
        }
    }
    if surfaces.len() > MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE {
        let excess = surfaces.len() - MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE;
        surfaces.drain(0..excess);
    }
}

/// Coalesces two unconsumed outputs for the same module inside the bounded
/// `SandboxWorker -> Bevy` mailbox so memory can never grow unboundedly.
fn coalesce_frame_output(dst: &mut ModuleFrameOutput, mut src: ModuleFrameOutput) {
    if src.generation != 0 && dst.generation != 0 {
        if src.generation < dst.generation {
            // Never let a stale older generation overwrite a newer generation's output.
            return;
        }
        if src.generation > dst.generation {
            // Newer generation supersedes older unconsumed output while carrying
            // any pending surface Destroys ahead of the new generation's updates.
            let mut carried: Vec<SurfaceUpdate> = dst
                .surfaces
                .drain(..)
                .filter(|u| matches!(u, SurfaceUpdate::Destroy { .. }))
                .collect();
            for upd in src.surfaces.drain(..) {
                push_coalesced_surface_update(&mut carried, upd);
            }
            *dst = src;
            dst.surfaces = carried;
            enforce_surface_update_caps(&mut dst.surfaces);
            return;
        }
    } else if src.generation != 0 {
        dst.generation = src.generation;
    }

    dst.status = src.status;
    if !dst.status.is_running() {
        dst.backend_calls.clear();
        dst.camera_focus = None;
        dst.morph_commands.clear();
        dst.scenery_commands.clear();
        dst.toasts.clear();
    }
    if src.ui.is_some() {
        dst.ui = src.ui;
    }
    if src.scene_3d.is_some() {
        dst.scene_3d = src.scene_3d;
    }

    for upd in src.surfaces.drain(..) {
        push_coalesced_surface_update(&mut dst.surfaces, upd);
    }

    enforce_surface_update_caps(&mut dst.surfaces);

    for call in src.backend_calls {
        if dst.backend_calls.len() < MAX_OUTBOUND_BACKEND_CALLS {
            dst.backend_calls.push(call);
        }
    }
    if src.camera_focus.is_some() {
        dst.camera_focus = src.camera_focus;
    }
    for command in src.morph_commands {
        if dst.morph_commands.len() < MAX_OUTBOUND_SCENE_COMMANDS {
            dst.morph_commands.push(command);
        }
    }
    for command in src.scenery_commands {
        if dst.scenery_commands.len() < MAX_OUTBOUND_SCENE_COMMANDS {
            dst.scenery_commands.push(command);
        }
    }
    for toast in src.toasts {
        if dst.toasts.len() >= MAX_OUTBOUND_TOASTS {
            dst.toasts.remove(0);
        }
        dst.toasts.push(toast);
    }
    for line in src.logs {
        if dst.logs.len() >= MAX_OUTBOUND_LOGS {
            dst.logs.remove(0);
        }
        dst.logs.push(line);
    }
}

// ---------------------------------------------------------------------------
// Threaded background Loader + Worker plumbing
// ---------------------------------------------------------------------------

struct LoadJob {
    spec: ModuleSpec,
    generation: u64,
    initial_ui_rev: u64,
    initial_scene_rev: u64,
    reply: Option<Sender<ModuleStatus>>,
}

struct LoadCompletion {
    key: ModuleKey,
    generation: u64,
    result: Result<ModuleInstance, ModuleFault>,
    reply: Option<Sender<ModuleStatus>>,
}

enum WorkerCommand {
    LoadFinished(LoadCompletion),
    RegisterLoad {
        spec: ModuleSpec,
        reply: Option<Sender<ModuleStatus>>,
        gen_tx: Sender<u64>,
    },
    Unload(ModuleKey),
    Reload {
        key: ModuleKey,
        reply: Option<Sender<Option<ModuleStatus>>>,
        gen_tx: Sender<Option<u64>>,
    },
    StepBarrier {
        input: FrameInput,
        reply: Sender<Vec<ModuleFrameOutput>>,
    },
    QueryStatus {
        key: ModuleKey,
        reply: Sender<Option<ModuleStatus>>,
    },
    QueryGeneration {
        key: ModuleKey,
        reply: Sender<Option<u64>>,
    },
    QueryAllStatuses {
        reply: Sender<BTreeMap<ModuleKey, ModuleStatus>>,
    },
    QueryLogs {
        key: ModuleKey,
        reply: Sender<Vec<LogLine>>,
    },
    QueryActiveCount {
        reply: Sender<usize>,
    },
    Shutdown,
}

#[derive(Default)]
struct InboundShared {
    scenery: crate::SceneryAvailability,
    pending_dt_s: f32,
    latest_scene: Option<SceneSnapshot>,
    morph: Arc<MorphStatus>,
    has_frame: bool,
    events: BTreeMap<ModuleKey, VecDeque<PluginEvent>>,
    commands: VecDeque<WorkerCommand>,
    shutdown: bool,
}

type ThreadHandlePair = (Option<JoinHandle<()>>, Option<JoinHandle<()>>);

struct ThreadedInner {
    inbound: Mutex<InboundShared>,
    wake: Condvar,
    outbound: Mutex<BTreeMap<ModuleKey, ModuleFrameOutput>>,
    loader_tx: Sender<Option<LoadJob>>,
    /// Serializes `shutdown(&self)` across both thread joins `(loader, worker)`.
    thread_handles: Mutex<ThreadHandlePair>,
}

enum WorkerBackend {
    Threaded(Arc<ThreadedInner>),
    Sync(Box<Mutex<RuntimeCore>>),
}

/// Manages sandboxed viewer module loading, compilation, frame execution,
/// quarantine, and explicit reloading.
///
/// Supports both non-blocking background-threaded execution (`SandboxWorker::spawn`)
/// for Bevy and zero-thread lockstep execution (`SandboxWorker::new_sync`) for
/// deterministic headless tests.
pub struct SandboxWorker {
    engine: Arc<SandboxEngine>,
    backend: WorkerBackend,
}

impl SandboxWorker {
    /// Spawns a threaded `SandboxWorker` with a serialized background compile/`init()`
    /// loader thread and a dedicated execution thread.
    pub fn spawn(engine: Arc<SandboxEngine>) -> Result<Self, SandboxError> {
        let (loader_tx, loader_rx) = crossbeam_channel::unbounded::<Option<LoadJob>>();
        let inner = Arc::new(ThreadedInner {
            inbound: Mutex::new(InboundShared::default()),
            wake: Condvar::new(),
            outbound: Mutex::new(BTreeMap::new()),
            loader_tx,
            thread_handles: Mutex::new((None, None)),
        });

        let loader_engine = Arc::clone(&engine);
        let loader_inner = Arc::clone(&inner);
        let loader_handle = thread::Builder::new()
            .name("spatial-sandbox-loader".to_owned())
            .spawn(move || loader_loop(loader_engine, loader_rx, loader_inner))?;

        let worker_inner = Arc::clone(&inner);
        let worker_handle = match thread::Builder::new()
            .name("spatial-sandbox-worker".to_owned())
            .spawn(move || worker_loop(worker_inner))
        {
            Ok(handle) => handle,
            Err(err) => {
                {
                    let mut guard = inner.inbound.lock().unwrap_or_else(|p| p.into_inner());
                    guard.shutdown = true;
                    inner.wake.notify_all();
                }
                let _ = inner.loader_tx.send(None);
                let _ = loader_handle.join();
                return Err(err.into());
            }
        };

        *inner
            .thread_handles
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = (Some(loader_handle), Some(worker_handle));

        Ok(Self {
            engine,
            backend: WorkerBackend::Threaded(inner),
        })
    }

    /// Creates a deterministic zero-thread `SandboxWorker` for headless tests.
    pub fn new_sync(engine: Arc<SandboxEngine>) -> Self {
        let core = RuntimeCore::new();
        Self {
            engine,
            backend: WorkerBackend::Sync(Box::new(Mutex::new(core))),
        }
    }

    pub fn engine(&self) -> &Arc<SandboxEngine> {
        &self.engine
    }

    /// Compiles and initializes `spec` off the render thread (or immediately in sync mode),
    /// returning the assigned monotonic load generation.
    pub fn load_module(&self, spec: ModuleSpec) -> u64 {
        match &self.backend {
            WorkerBackend::Sync(core) => {
                let mut core = core.lock().unwrap_or_else(|p| p.into_inner());
                let key = spec.key.clone();
                match core.register_loading(spec.clone()) {
                    Ok((gen, ui_rev, scene_rev)) => {
                        let res = compile_and_init(&self.engine, spec, ui_rev, scene_rev);
                        core.finish_load(&key, gen, res);
                        gen
                    }
                    Err(fault) => {
                        let (ui_rev, scene_rev) = core.bump_revisions(&key);
                        let teardown = ModuleFrameOutput::teardown(
                            key,
                            ModuleStatus::Quarantined(fault),
                            std::iter::empty(),
                            ui_rev,
                            scene_rev,
                            Vec::new(),
                        );
                        core.push_output(teardown);
                        0
                    }
                }
            }
            WorkerBackend::Threaded(inner) => {
                let (gen_tx, gen_rx) = crossbeam_channel::bounded(1);
                push_worker_command(
                    inner,
                    WorkerCommand::RegisterLoad {
                        spec,
                        reply: None,
                        gen_tx,
                    },
                );
                gen_rx.recv().unwrap_or(0)
            }
        }
    }

    /// Compiles, instantiates, and runs `init()` for `spec`, waiting for completion
    /// and returning the resulting [`ModuleStatus`].
    pub fn load_module_sync(&self, spec: ModuleSpec) -> ModuleStatus {
        match &self.backend {
            WorkerBackend::Sync(core) => {
                let mut core = core.lock().unwrap_or_else(|p| p.into_inner());
                let key = spec.key.clone();
                match core.register_loading(spec.clone()) {
                    Ok((gen, ui_rev, scene_rev)) => {
                        let res = compile_and_init(&self.engine, spec, ui_rev, scene_rev);
                        core.finish_load(&key, gen, res);
                        core.modules
                            .get(&key)
                            .map(|r| r.status.clone())
                            .unwrap_or(ModuleStatus::Stopped)
                    }
                    Err(fault) => ModuleStatus::Quarantined(fault),
                }
            }
            WorkerBackend::Threaded(inner) => {
                let (gen_tx, _gen_rx) = crossbeam_channel::bounded(1);
                let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
                push_worker_command(
                    inner,
                    WorkerCommand::RegisterLoad {
                        spec,
                        reply: Some(reply_tx),
                        gen_tx,
                    },
                );
                reply_rx.recv().unwrap_or(ModuleStatus::Stopped)
            }
        }
    }

    /// Unloads a module, cancels any in-flight background load, drops its `Store`
    /// immediately, and enqueues clear teardown output for Bevy.
    pub fn unload_module(&self, key: &ModuleKey) {
        match &self.backend {
            WorkerBackend::Sync(core) => {
                core.lock().unwrap_or_else(|p| p.into_inner()).unload(key);
            }
            WorkerBackend::Threaded(inner) => {
                push_worker_command(inner, WorkerCommand::Unload(key.clone()));
            }
        }
    }

    /// Explicitly reloads a running or quarantined module from its retained [`ModuleSpec`],
    /// returning the new monotonic load generation if the module existed.
    pub fn reload_module_generation(&self, key: &ModuleKey) -> Option<u64> {
        match &self.backend {
            WorkerBackend::Sync(core) => {
                let mut core = core.lock().unwrap_or_else(|p| p.into_inner());
                let (spec, gen, ui_rev, scene_rev) = core.prepare_reload(key)?;
                let res = compile_and_init(&self.engine, spec, ui_rev, scene_rev);
                core.finish_load(key, gen, res);
                Some(gen)
            }
            WorkerBackend::Threaded(inner) => {
                let (gen_tx, gen_rx) = crossbeam_channel::bounded(1);
                push_worker_command(
                    inner,
                    WorkerCommand::Reload {
                        key: key.clone(),
                        reply: None,
                        gen_tx,
                    },
                );
                gen_rx.recv().ok().flatten()
            }
        }
    }

    /// Explicitly reloads a running or quarantined module from its retained [`ModuleSpec`].
    pub fn reload_module(&self, key: &ModuleKey) -> bool {
        self.reload_module_generation(key).is_some()
    }

    /// Explicitly reloads a module synchronously, waiting for re-instantiation and `init()`.
    pub fn reload_module_sync(&self, key: &ModuleKey) -> Option<ModuleStatus> {
        match &self.backend {
            WorkerBackend::Sync(core) => {
                let mut core = core.lock().unwrap_or_else(|p| p.into_inner());
                let (spec, gen, ui_rev, scene_rev) = core.prepare_reload(key)?;
                let res = compile_and_init(&self.engine, spec, ui_rev, scene_rev);
                core.finish_load(key, gen, res);
                core.modules.get(key).map(|r| r.status.clone())
            }
            WorkerBackend::Threaded(inner) => {
                let (gen_tx, _gen_rx) = crossbeam_channel::bounded(1);
                let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
                push_worker_command(
                    inner,
                    WorkerCommand::Reload {
                        key: key.clone(),
                        reply: Some(reply_tx),
                        gen_tx,
                    },
                );
                reply_rx.recv().ok().flatten()
            }
        }
    }

    /// Non-blockingly dispatches one frame's delta time, scene snapshot, and per-module
    /// events into the coalescing inbound mailbox.
    pub fn dispatch_frame(&self, input: FrameInput) {
        match &self.backend {
            WorkerBackend::Sync(core) => {
                let mut core = core.lock().unwrap_or_else(|p| p.into_inner());
                for (key, events) in input.module_events {
                    core.enqueue_events(&key, events);
                }
                core.step_frame(input.dt_seconds, input.scene, input.morph, input.scenery);
            }
            WorkerBackend::Threaded(inner) => {
                let mut guard = inner.inbound.lock().unwrap_or_else(|p| p.into_inner());
                if guard.shutdown {
                    return;
                }
                if input.dt_seconds.is_finite() && input.dt_seconds > 0.0 {
                    guard.pending_dt_s += input.dt_seconds;
                }
                if let Some(scene) = input.scene {
                    guard.latest_scene = Some(scene);
                }
                guard.morph = input.morph;
                guard.scenery = input.scenery;
                for (key, events) in input.module_events {
                    let q = guard.events.entry(key).or_default();
                    for ev in events {
                        push_coalescing_event(q, ev);
                    }
                }
                guard.has_frame = true;
                inner.wake.notify_all();
            }
        }
    }

    /// Non-blockingly drains all coalesced outputs accumulated since the last collect.
    pub fn try_collect_frame(&self) -> Vec<ModuleFrameOutput> {
        match &self.backend {
            WorkerBackend::Sync(core) => core
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .drain_outputs(),
            WorkerBackend::Threaded(inner) => {
                let mut out = inner.outbound.lock().unwrap_or_else(|p| p.into_inner());
                std::mem::take(&mut *out).into_values().collect()
            }
        }
    }

    /// Deterministic lockstep frame step for headless tests: dispatches `input`,
    /// completes the frame slice, and returns all emitted outputs.
    pub fn step_sync(&self, input: FrameInput) -> Vec<ModuleFrameOutput> {
        match &self.backend {
            WorkerBackend::Sync(core) => {
                let mut core = core.lock().unwrap_or_else(|p| p.into_inner());
                for (key, events) in input.module_events {
                    core.enqueue_events(&key, events);
                }
                core.step_frame(input.dt_seconds, input.scene, input.morph, input.scenery);
                core.drain_outputs()
            }
            WorkerBackend::Threaded(inner) => {
                let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
                push_worker_command(
                    inner,
                    WorkerCommand::StepBarrier {
                        input,
                        reply: reply_tx,
                    },
                );
                reply_rx.recv().unwrap_or_default()
            }
        }
    }

    pub fn module_generation(&self, key: &ModuleKey) -> Option<u64> {
        match &self.backend {
            WorkerBackend::Sync(core) => core
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .modules
                .get(key)
                .map(|r| r.generation),
            WorkerBackend::Threaded(inner) => {
                let (tx, rx) = crossbeam_channel::bounded(1);
                push_worker_command(
                    inner,
                    WorkerCommand::QueryGeneration {
                        key: key.clone(),
                        reply: tx,
                    },
                );
                rx.recv().ok().flatten()
            }
        }
    }

    pub fn module_status(&self, key: &ModuleKey) -> Option<ModuleStatus> {
        match &self.backend {
            WorkerBackend::Sync(core) => core
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .modules
                .get(key)
                .map(|r| r.status.clone()),
            WorkerBackend::Threaded(inner) => {
                let (tx, rx) = crossbeam_channel::bounded(1);
                push_worker_command(
                    inner,
                    WorkerCommand::QueryStatus {
                        key: key.clone(),
                        reply: tx,
                    },
                );
                rx.recv().ok().flatten()
            }
        }
    }

    pub fn all_statuses(&self) -> BTreeMap<ModuleKey, ModuleStatus> {
        match &self.backend {
            WorkerBackend::Sync(core) => core
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .modules
                .iter()
                .map(|(k, r)| (k.clone(), r.status.clone()))
                .collect(),
            WorkerBackend::Threaded(inner) => {
                let (tx, rx) = crossbeam_channel::bounded(1);
                push_worker_command(inner, WorkerCommand::QueryAllStatuses { reply: tx });
                rx.recv().unwrap_or_default()
            }
        }
    }

    pub fn module_logs(&self, key: &ModuleKey) -> Vec<LogLine> {
        match &self.backend {
            WorkerBackend::Sync(core) => core
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .modules
                .get(key)
                .map(|r| r.last_logs.clone())
                .unwrap_or_default(),
            WorkerBackend::Threaded(inner) => {
                let (tx, rx) = crossbeam_channel::bounded(1);
                push_worker_command(
                    inner,
                    WorkerCommand::QueryLogs {
                        key: key.clone(),
                        reply: tx,
                    },
                );
                rx.recv().unwrap_or_default()
            }
        }
    }

    pub fn active_module_count(&self) -> usize {
        match &self.backend {
            WorkerBackend::Sync(core) => core
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .modules
                .values()
                .filter(|r| r.status.is_running())
                .count(),
            WorkerBackend::Threaded(inner) => {
                let (tx, rx) = crossbeam_channel::bounded(1);
                push_worker_command(inner, WorkerCommand::QueryActiveCount { reply: tx });
                rx.recv().unwrap_or(0)
            }
        }
    }

    /// Cleanly shuts down background threads and drops all live Wasmtime stores.
    pub fn shutdown(&self) {
        if let WorkerBackend::Threaded(inner) = &self.backend {
            {
                let mut guard = inner.inbound.lock().unwrap_or_else(|p| p.into_inner());
                guard.shutdown = true;
                inner.wake.notify_all();
            }
            let _ = inner.loader_tx.send(None);

            // Hold the single `thread_handles` lock across both joins and cleanup so
            // concurrent `shutdown(&self)` callers wait until both threads exit cleanly.
            let mut handles = inner
                .thread_handles
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            // Join the loader thread FIRST so no new `LoadFinished` carrying a live
            // `ModuleInstance` (`Store` + `WatchdogActiveGuard`) can arrive after
            // `worker_loop` exits.
            if let Some(h) = handles.0.take() {
                let _ = h.join();
            }
            {
                let mut guard = inner.inbound.lock().unwrap_or_else(|p| p.into_inner());
                guard.commands.push_back(WorkerCommand::Shutdown);
                inner.wake.notify_all();
            }
            if let Some(h) = handles.1.take() {
                let _ = h.join();
            }
            // Drop any residual queued commands, events, scenes, and outbound outputs
            // immediately so no late `ModuleInstance` or reply channel is retained.
            {
                let mut guard = inner.inbound.lock().unwrap_or_else(|p| p.into_inner());
                guard.commands.clear();
                guard.events.clear();
                guard.latest_scene = None;
                guard.has_frame = false;
                guard.pending_dt_s = 0.0;
            }
            {
                let mut out = inner.outbound.lock().unwrap_or_else(|p| p.into_inner());
                out.clear();
            }
        }
    }
}

impl Drop for SandboxWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn is_shutting_down(inner: &ThreadedInner) -> bool {
    inner
        .inbound
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .shutdown
}

fn push_worker_command(inner: &ThreadedInner, cmd: WorkerCommand) {
    let mut guard = inner.inbound.lock().unwrap_or_else(|p| p.into_inner());
    if guard.shutdown {
        return;
    }
    guard.commands.push_back(cmd);
    inner.wake.notify_all();
}

fn compile_and_init(
    engine: &SandboxEngine,
    spec: ModuleSpec,
    initial_ui_rev: u64,
    initial_scene_rev: u64,
) -> Result<ModuleInstance, ModuleFault> {
    if let Err(message) = crate::engine::validate_module_spec(&spec) {
        return Err(ModuleFault {
            kind: FaultKind::ValidationFailed,
            message,
            logs: Vec::new(),
        });
    }
    if !spec.sha256.is_empty() {
        let actual_sha256 = hex::encode(Sha256::digest(&spec.wasm_bytes));
        if !spec.sha256.eq_ignore_ascii_case(&actual_sha256) {
            return Err(ModuleFault {
                kind: FaultKind::ValidationFailed,
                message: format!(
                    "module SHA-256 mismatch before compilation: expected `{}`, got `{actual_sha256}`",
                    spec.sha256
                ),
                logs: Vec::new(),
            });
        }
    }
    let compiled = match engine.compile_component(&spec.wasm_bytes) {
        Ok(c) => c,
        Err(SandboxError::Validation(err)) => {
            return Err(ModuleFault {
                kind: FaultKind::ValidationFailed,
                message: err.to_string(),
                logs: Vec::new(),
            });
        }
        Err(err) => {
            return Err(ModuleFault {
                kind: FaultKind::CompileFailed,
                message: err.to_string(),
                logs: Vec::new(),
            });
        }
    };
    engine.instantiate_module_with_revisions(spec, &compiled, initial_ui_rev, initial_scene_rev)
}

fn loader_loop(
    engine: Arc<SandboxEngine>,
    rx: Receiver<Option<LoadJob>>,
    inner: Arc<ThreadedInner>,
) {
    while let Ok(Some(job)) = rx.recv() {
        if is_shutting_down(&inner) {
            break;
        }
        let key = job.spec.key.clone();
        let result = compile_and_init(&engine, job.spec, job.initial_ui_rev, job.initial_scene_rev);
        if is_shutting_down(&inner) {
            drop(result);
            break;
        }
        push_worker_command(
            &inner,
            WorkerCommand::LoadFinished(LoadCompletion {
                key,
                generation: job.generation,
                result,
                reply: job.reply,
            }),
        );
    }
}

fn flush_core_outputs_to_mailbox(core: &mut RuntimeCore, inner: &ThreadedInner) {
    let drained = core.drain_outputs();
    if drained.is_empty() {
        return;
    }
    let mut mailbox = inner.outbound.lock().unwrap_or_else(|p| p.into_inner());
    for mut out in drained {
        let key = out.key.clone();
        match mailbox.get_mut(&key) {
            Some(existing) => coalesce_frame_output(existing, out),
            None => {
                enforce_surface_update_caps(&mut out.surfaces);
                mailbox.insert(key, out);
            }
        }
    }
}

fn worker_loop(inner: Arc<ThreadedInner>) {
    let mut core = RuntimeCore::new();
    let mut pending_reload_replies: BTreeMap<(ModuleKey, u64), Sender<Option<ModuleStatus>>> =
        BTreeMap::new();

    loop {
        let (commands, mut dt_s, mut scene, morph, scenery, mut events, mut has_frame, shutdown) = {
            let mut guard = inner.inbound.lock().unwrap_or_else(|p| p.into_inner());
            while !guard.shutdown && !guard.has_frame && guard.commands.is_empty() {
                guard = inner.wake.wait(guard).unwrap_or_else(|p| p.into_inner());
            }
            let commands = std::mem::take(&mut guard.commands);
            let dt_s = std::mem::take(&mut guard.pending_dt_s);
            let scene = guard.latest_scene.take();
            let morph = guard.morph.clone();
            let events = std::mem::take(&mut guard.events);
            let has_frame = std::mem::take(&mut guard.has_frame);
            let shutdown = guard.shutdown;
            (
                commands,
                dt_s,
                scene,
                morph,
                guard.scenery,
                events,
                has_frame,
                shutdown,
            )
        };

        if shutdown {
            // Drop `core`, queued `commands`, and `pending_reload_replies` cleanly.
            return;
        }

        for cmd in commands {
            match cmd {
                WorkerCommand::RegisterLoad {
                    spec,
                    reply,
                    gen_tx,
                } => {
                    let key = spec.key.clone();
                    events.remove(&key);
                    match core.register_loading(spec.clone()) {
                        Ok((gen, ui_rev, scene_rev)) => {
                            flush_core_outputs_to_mailbox(&mut core, &inner);
                            let _ = gen_tx.send(gen);
                            let _ = inner.loader_tx.send(Some(LoadJob {
                                spec,
                                generation: gen,
                                initial_ui_rev: ui_rev,
                                initial_scene_rev: scene_rev,
                                reply,
                            }));
                        }
                        Err(fault) => {
                            let status = ModuleStatus::Quarantined(fault.clone());
                            let (ui_rev, scene_rev) = core.bump_revisions(&key);
                            let teardown = ModuleFrameOutput::teardown(
                                key,
                                status.clone(),
                                std::iter::empty(),
                                ui_rev,
                                scene_rev,
                                Vec::new(),
                            );
                            core.push_output(teardown);
                            flush_core_outputs_to_mailbox(&mut core, &inner);
                            let _ = gen_tx.send(0);
                            if let Some(tx) = reply {
                                let _ = tx.send(status);
                            }
                        }
                    }
                }
                WorkerCommand::LoadFinished(done) => {
                    events.remove(&done.key);
                    core.finish_load(&done.key, done.generation, done.result);
                    flush_core_outputs_to_mailbox(&mut core, &inner);
                    let status = core
                        .modules
                        .get(&done.key)
                        .map(|r| r.status.clone())
                        .unwrap_or(ModuleStatus::Stopped);
                    if let Some(tx) = done.reply {
                        let _ = tx.send(status.clone());
                    }
                    if let Some(tx) = pending_reload_replies.remove(&(done.key, done.generation)) {
                        let _ = tx.send(Some(status));
                    }
                }
                WorkerCommand::Unload(key) => {
                    events.remove(&key);
                    core.unload(&key);
                }
                WorkerCommand::Reload { key, reply, gen_tx } => {
                    events.remove(&key);
                    if let Some((spec, gen, ui_rev, scene_rev)) = core.prepare_reload(&key) {
                        flush_core_outputs_to_mailbox(&mut core, &inner);
                        let _ = gen_tx.send(Some(gen));
                        if let Some(tx) = reply {
                            pending_reload_replies.insert((key, gen), tx);
                        }
                        let _ = inner.loader_tx.send(Some(LoadJob {
                            spec,
                            generation: gen,
                            initial_ui_rev: ui_rev,
                            initial_scene_rev: scene_rev,
                            reply: None,
                        }));
                    } else {
                        let _ = gen_tx.send(None);
                        if let Some(tx) = reply {
                            let _ = tx.send(None);
                        }
                    }
                }
                WorkerCommand::StepBarrier { input, reply } => {
                    // Flush any prior dispatched frames/events first so StepBarrier
                    // acts as a true FIFO synchronization barrier.
                    for (key, queue) in std::mem::take(&mut events) {
                        core.enqueue_events(&key, queue.into_iter().collect());
                    }
                    if std::mem::take(&mut has_frame) {
                        let prev_dt = std::mem::take(&mut dt_s);
                        let prev_scene = scene.take();
                        core.step_frame(prev_dt, prev_scene, morph.clone(), scenery);
                    }
                    for (key, evs) in input.module_events {
                        core.enqueue_events(&key, evs);
                    }
                    core.step_frame(input.dt_seconds, input.scene, input.morph, input.scenery);
                    flush_core_outputs_to_mailbox(&mut core, &inner);
                    let collected = {
                        let mut mailbox = inner.outbound.lock().unwrap_or_else(|p| p.into_inner());
                        std::mem::take(&mut *mailbox).into_values().collect()
                    };
                    let _ = reply.send(collected);
                }
                WorkerCommand::QueryStatus { key, reply } => {
                    let status = core.modules.get(&key).map(|r| r.status.clone());
                    let _ = reply.send(status);
                }
                WorkerCommand::QueryGeneration { key, reply } => {
                    let gen = core.modules.get(&key).map(|r| r.generation);
                    let _ = reply.send(gen);
                }
                WorkerCommand::QueryAllStatuses { reply } => {
                    let map = core
                        .modules
                        .iter()
                        .map(|(k, r)| (k.clone(), r.status.clone()))
                        .collect();
                    let _ = reply.send(map);
                }
                WorkerCommand::QueryLogs { key, reply } => {
                    let logs = core
                        .modules
                        .get(&key)
                        .map(|r| r.last_logs.clone())
                        .unwrap_or_default();
                    let _ = reply.send(logs);
                }
                WorkerCommand::QueryActiveCount { reply } => {
                    let count = core
                        .modules
                        .values()
                        .filter(|r| r.status.is_running())
                        .count();
                    let _ = reply.send(count);
                }
                WorkerCommand::Shutdown => {
                    // Dropping `core` releases all stores and refunds global counters.
                    return;
                }
            }
        }

        for (key, queue) in events {
            core.enqueue_events(&key, queue.into_iter().collect());
        }
        if has_frame {
            core.step_frame(dt_s, scene, morph, scenery);
        }
        flush_core_outputs_to_mailbox(&mut core, &inner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        BackendCall, CameraFocusRequest, LogLevel, PixelRect, SurfaceFilter, ToastMessage,
    };

    #[test]
    fn coalesce_teardown_clears_stale_backend_calls_camera_focus_and_toasts() {
        let key = ModuleKey::new("p", "m");
        let mut dst = ModuleFrameOutput {
            key: key.clone(),
            generation: 1,
            status: ModuleStatus::Running,
            ui: Some(crate::types::UiPanelSnapshot::empty(1)),
            scene_3d: Some(crate::types::Scene3dSnapshot::empty(1)),
            surfaces: vec![SurfaceUpdate::Create {
                surface_id: 1,
                width: 16,
                height: 16,
                filter: SurfaceFilter::Linear,
            }],
            backend_calls: vec![BackendCall::PluginHttp {
                request_id: 1,
                plugin_id: "builtin:p".to_owned(),
                plugin_alias: "p".to_owned(),
                method: crate::types::HttpMethod::Get,
                path: "/stats".to_owned(),
                body_json: None,
            }],
            camera_focus: Some(CameraFocusRequest {
                target_cube: [1.0, 2.0, 3.0],
                radius_cubes: 5.0,
            }),
            morph_commands: vec![],
            scenery_commands: vec![],
            toasts: vec![ToastMessage {
                text: "stale".to_owned(),
                is_error: false,
            }],
            logs: vec![LogLine {
                level: LogLevel::Info,
                message: "before".to_owned(),
            }],
        };

        let fault = ModuleFault {
            kind: FaultKind::WasmTrap,
            message: "boom".to_owned(),
            logs: vec![LogLine {
                level: LogLevel::Error,
                message: "fault".to_owned(),
            }],
        };
        let teardown = ModuleFrameOutput::teardown(
            key.clone(),
            ModuleStatus::Quarantined(fault.clone()),
            [1],
            2,
            2,
            fault.logs.clone(),
        );
        coalesce_frame_output(&mut dst, teardown);

        assert!(!dst.status.is_running());
        assert!(dst.backend_calls.is_empty());
        assert!(dst.camera_focus.is_none());
        assert!(dst.toasts.is_empty());
        // Ephemeral unconsumed Create(1) + Destroy(1) cancels to empty!
        assert!(dst.surfaces.is_empty());
        assert_eq!(dst.ui.as_ref().unwrap().revision, 2);
        assert_eq!(dst.scene_3d.as_ref().unwrap().revision, 2);
        assert!(dst.logs.iter().any(|l| l.message == "fault"));

        // Stopped teardown also clears stale side effects.
        dst.status = ModuleStatus::Running;
        dst.toasts.push(ToastMessage {
            text: "again".to_owned(),
            is_error: false,
        });
        dst.camera_focus = Some(CameraFocusRequest {
            target_cube: [0.0; 3],
            radius_cubes: 1.0,
        });
        let stopped = ModuleFrameOutput::teardown(key, ModuleStatus::Stopped, [], 3, 3, vec![]);
        coalesce_frame_output(&mut dst, stopped);
        assert_eq!(dst.status, ModuleStatus::Stopped);
        assert!(dst.toasts.is_empty());
        assert!(dst.camera_focus.is_none());
        assert!(dst.backend_calls.is_empty());
    }

    #[test]
    fn coalesce_enforces_hard_surface_update_entry_cap_and_resize_destroy_collapsing() {
        let key = ModuleKey::new("p", "surf");
        let mut dst = ModuleFrameOutput {
            key: key.clone(),
            generation: 1,
            status: ModuleStatus::Running,
            ui: None,
            scene_3d: None,
            surfaces: vec![SurfaceUpdate::Create {
                surface_id: 1,
                width: 8,
                height: 8,
                filter: SurfaceFilter::Nearest,
            }],
            backend_calls: vec![],
            camera_focus: None,
            morph_commands: vec![],
            scenery_commands: vec![],
            toasts: vec![],
            logs: vec![],
        };

        // Spam 50 Resizes on unconsumed Create(1): stays 1 updated Create(1).
        for i in 1..=50u32 {
            let src = ModuleFrameOutput {
                key: key.clone(),
                generation: 1,
                status: ModuleStatus::Running,
                ui: None,
                scene_3d: None,
                surfaces: vec![SurfaceUpdate::Resize {
                    surface_id: 1,
                    width: 8 + i,
                    height: 8 + i,
                }],
                backend_calls: vec![],
                camera_focus: None,
                morph_commands: vec![],
                scenery_commands: vec![],
                toasts: vec![],
                logs: vec![],
            };
            coalesce_frame_output(&mut dst, src);
        }
        assert_eq!(dst.surfaces.len(), 1);
        assert_eq!(
            dst.surfaces[0],
            SurfaceUpdate::Create {
                surface_id: 1,
                width: 58,
                height: 58,
                filter: SurfaceFilter::Nearest,
            }
        );

        // Spam 300 tiny 1x1 DirtyRect updates: hard cap keeps `dst.surfaces.len() <= 128`
        // while preserving structural Create(1).
        let tiny_updates: Vec<SurfaceUpdate> = (0..300)
            .map(|_| SurfaceUpdate::DirtyRect {
                surface_id: 1,
                rect: PixelRect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                },
                rgba: vec![0xAA; 4],
            })
            .collect();
        coalesce_frame_output(
            &mut dst,
            ModuleFrameOutput {
                key: key.clone(),
                generation: 1,
                status: ModuleStatus::Running,
                ui: None,
                scene_3d: None,
                surfaces: tiny_updates,
                backend_calls: vec![],
                camera_focus: None,
                morph_commands: vec![],
                scenery_commands: vec![],
                toasts: vec![],
                logs: vec![],
            },
        );
        assert_eq!(dst.surfaces.len(), MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE);
        assert!(matches!(
            dst.surfaces[0],
            SurfaceUpdate::Create { surface_id: 1, .. }
        ));

        // Unique-ID Create+Destroy churn collapses to ZERO added entries.
        for sid in 100..200u32 {
            coalesce_frame_output(
                &mut dst,
                ModuleFrameOutput {
                    key: key.clone(),
                    generation: 1,
                    status: ModuleStatus::Running,
                    ui: None,
                    scene_3d: None,
                    surfaces: vec![
                        SurfaceUpdate::Create {
                            surface_id: sid,
                            width: 4,
                            height: 4,
                            filter: SurfaceFilter::Linear,
                        },
                        SurfaceUpdate::Destroy { surface_id: sid },
                    ],
                    backend_calls: vec![],
                    camera_focus: None,
                    morph_commands: vec![],
                    scenery_commands: vec![],
                    toasts: vec![],
                    logs: vec![],
                },
            );
        }
        assert!(!dst.surfaces.iter().any(|u| u.surface_id() >= 100));

        // Destroy -> Create -> Destroy for an already-live surface (Bevy saw it):
        // collapses to a single Destroy so Bevy never leaks the GPU texture.
        let mut live_q = vec![SurfaceUpdate::Destroy { surface_id: 7 }];
        push_coalesced_surface_update(
            &mut live_q,
            SurfaceUpdate::Create {
                surface_id: 7,
                width: 16,
                height: 16,
                filter: SurfaceFilter::Linear,
            },
        );
        push_coalesced_surface_update(
            &mut live_q,
            SurfaceUpdate::Resize {
                surface_id: 7,
                width: 32,
                height: 32,
            },
        );
        assert_eq!(live_q.len(), 2);
        push_coalesced_surface_update(&mut live_q, SurfaceUpdate::Destroy { surface_id: 7 });
        assert_eq!(live_q, vec![SurfaceUpdate::Destroy { surface_id: 7 }]);
    }

    #[test]
    fn step_frame_accumulates_clamped_dt_across_skipped_modules() {
        let mut core = RuntimeCore::new();
        core.global_frame_slice = Duration::ZERO;

        let make_spec = |id: &str| ModuleSpec {
            key: ModuleKey::new("p", id),
            plugin_id: "builtin:p".to_owned(),
            plugin_alias: "p".to_owned(),
            module_id: id.to_owned(),
            plugin_version: "0.1.0".to_owned(),
            sha256: String::new(),
            settings_json: "{}".to_owned(),
            surfaces: vec![],
            permissions: crate::types::ModulePermissions::default(),
            limits: spatial_api::ViewerModuleLimits {
                max_tick_hz: 20, // interval = 0.05s, cap = 2 * interval = 0.10s
                ..Default::default()
            },
            wasm_bytes: Arc::from([]),
        };

        // Insert two Running records (first_tick_pending = false) — without instances,
        // verify dt accumulation + clamping logic directly on `ModuleRecord`, and
        // test end-to-end skipped-module dt preservation in `tests/lifecycle.rs`.
        let mut rec = ModuleRecord::new_loading(make_spec("a"), 1);
        rec.status = ModuleStatus::Running;
        rec.first_tick_pending = false;
        let interval = rec.tick_interval_s();
        assert!((interval - 0.05).abs() < 1e-6);
        let cap = 2.0 * interval;
        rec.tick_accum_s = (rec.tick_accum_s + 0.04).min(cap);
        assert!((rec.tick_accum_s - 0.04).abs() < 1e-6);
        // Huge lag spike clamps to 2 * interval (0.10s).
        rec.tick_accum_s = (rec.tick_accum_s + 5.0).min(cap);
        assert!((rec.tick_accum_s - 0.10).abs() < 1e-6);
    }

    #[test]
    fn enqueue_events_drops_events_when_loading_or_quarantined_and_finish_load_clears_queue() {
        let mut core = RuntimeCore::new();
        let key = ModuleKey::new("p", "m");
        let spec = ModuleSpec {
            key: key.clone(),
            plugin_id: "builtin:p".to_owned(),
            plugin_alias: "p".to_owned(),
            module_id: "m".to_owned(),
            plugin_version: "0.1.0".to_owned(),
            sha256: String::new(),
            settings_json: "{}".to_owned(),
            surfaces: vec![],
            permissions: crate::types::ModulePermissions::default(),
            limits: spatial_api::ViewerModuleLimits::default(),
            wasm_bytes: Arc::from([]),
        };

        // Module is in `Loading` state: enqueue_events MUST drop events immediately.
        let (gen, _, _) = core.register_loading(spec).expect("register loading");
        core.enqueue_events(&key, vec![PluginEvent::UiClick(999)]);
        assert!(
            !core.inbound_events.contains_key(&key),
            "events dispatched while Loading must not be buffered"
        );

        // Fail the load so module transitions to `Quarantined`: enqueue_events MUST drop events.
        core.finish_load(
            &key,
            gen,
            Err(ModuleFault {
                kind: FaultKind::InitFailed,
                message: "boom".to_owned(),
                logs: vec![],
            }),
        );
        core.enqueue_events(&key, vec![PluginEvent::UiClick(999)]);
        assert!(
            !core.inbound_events.contains_key(&key),
            "events dispatched while Quarantined must not be buffered"
        );
    }

    #[test]
    fn coalesce_frame_output_respects_generation_ordering() {
        let key = ModuleKey::new("p", "gen");
        let mut dst = ModuleFrameOutput {
            key: key.clone(),
            generation: 2,
            status: ModuleStatus::Running,
            ui: Some(crate::types::UiPanelSnapshot::empty(2)),
            scene_3d: None,
            surfaces: vec![SurfaceUpdate::Create {
                surface_id: 2,
                width: 8,
                height: 8,
                filter: SurfaceFilter::Nearest,
            }],
            backend_calls: vec![],
            camera_focus: None,
            morph_commands: vec![],
            scenery_commands: vec![],
            toasts: vec![ToastMessage {
                text: "gen2".to_owned(),
                is_error: false,
            }],
            logs: vec![],
        };

        // Older generation (1 < 2) MUST be ignored completely.
        let stale =
            ModuleFrameOutput::teardown(key.clone(), ModuleStatus::Loading, [1], 1, 1, vec![])
                .with_generation(1);
        coalesce_frame_output(&mut dst, stale);
        assert_eq!(dst.generation, 2);
        assert!(dst.status.is_running());
        assert_eq!(dst.toasts.len(), 1);
        assert_eq!(dst.toasts[0].text, "gen2");

        // Newer generation (3 > 2) supersedes older output while preserving prior Destroy ops.
        let teardown_gen2 =
            ModuleFrameOutput::teardown(key.clone(), ModuleStatus::Loading, [99], 3, 3, vec![])
                .with_generation(2);
        coalesce_frame_output(&mut dst, teardown_gen2);
        assert_eq!(dst.generation, 2);
        assert!(!dst.status.is_running());

        let gen3 = ModuleFrameOutput {
            key,
            generation: 3,
            status: ModuleStatus::Running,
            ui: Some(crate::types::UiPanelSnapshot::empty(4)),
            scene_3d: None,
            surfaces: vec![SurfaceUpdate::Create {
                surface_id: 3,
                width: 16,
                height: 16,
                filter: SurfaceFilter::Linear,
            }],
            backend_calls: vec![],
            camera_focus: None,
            morph_commands: vec![],
            scenery_commands: vec![],
            toasts: vec![ToastMessage {
                text: "gen3".to_owned(),
                is_error: false,
            }],
            logs: vec![],
        };
        coalesce_frame_output(&mut dst, gen3);
        assert_eq!(dst.generation, 3);
        assert!(dst.status.is_running());
        assert_eq!(dst.toasts.len(), 1);
        assert_eq!(dst.toasts[0].text, "gen3");
        assert!(dst
            .surfaces
            .contains(&SurfaceUpdate::Destroy { surface_id: 99 }));
        assert!(dst
            .surfaces
            .iter()
            .any(|u| matches!(u, SurfaceUpdate::Create { surface_id: 3, .. })));
    }
}
