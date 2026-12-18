//! Wasmtime 36 LTS sandbox engine, compiled component LRU cache, zero-WASI
//! linker with proportional-fuel host imports, and live module instantiation.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Result};
use thiserror::Error;
use wasmtime::component::{Component, Linker};
use wasmtime::{Config, Engine, OptLevel, Store, StoreContextMut, Trap, UpdateDeadline};

use crate::host_state::{HostState, MAX_LOG_LINE_CHARS};
use crate::limits::GlobalResourceTracker;
use crate::types::{
    estimate_scene_prim_bytes, estimate_ui_node_bytes, FaultKind, ModuleFault, ModuleFrameOutput,
    ModuleKey, ModuleSpec, ModuleStatus, MorphCommand, MorphStatus, PluginEvent, SceneSnapshot,
};
use crate::validate::{
    is_valid_route_prefix, sanitize_text, validate_component_bytes, ValidatedComponentMeta,
    ValidationError,
};
use crate::watchdog::{EpochWatchdog, WatchdogActiveGuard};
use crate::wit;
use crate::wit::spatial::viewer::{
    scene as wit_scene, surface as wit_surface, types as wit_types, ui as wit_ui,
};
use crate::wit_morph_access::spatial::viewer::morph as wit_morph;
use crate::wit_scenery_access::spatial::viewer::scenery as wit_scenery;

/// Maximum Wasm call stack size per store (`512 KiB`).
pub const MAX_WASM_STACK_BYTES: usize = 512 * 1024;

/// Running time `Linker::instantiate` + `init()` may take (`250 ms`).
pub const INIT_EPOCH_MS: u64 = 250;

/// Running time one per-module frame slice may take (`4 ms`).
pub const FRAME_EPOCH_MS: u64 = 4;

/// How often the watchdog has running guests checked.
const EPOCH: Duration = Duration::from_millis(1);

fn epochs_in(budget: Duration) -> u64 {
    budget.as_millis().clamp(1, u128::from(INIT_EPOCH_MS)) as u64
}

/// Tight Wasmtime `hostcall_fuel` ceiling when `viewer_pixel_buffer` is NOT granted (`256 KiB`).
pub const HOSTCALL_FUEL_STANDARD_BYTES: usize = 256 * 1024;

/// Tight Wasmtime `hostcall_fuel` ceiling when `viewer_pixel_buffer` IS granted (`4 MiB + 64 KiB`).
pub const HOSTCALL_FUEL_PIXEL_BYTES: usize = 4 * 1024 * 1024 + 64 * 1024;

/// Tight cap on simultaneously-live Component Model resource handles per store.
pub const MAX_COMPONENT_HANDLES: usize = 256;

/// Maximum compiled component cache footprint (`64 MiB`).
pub const MAX_COMPILED_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Maximum compiled components retained in the LRU cache.
pub const MAX_COMPILED_CACHE_ENTRIES: usize = 32;

/// Errors returned while constructing the sandbox engine or compiling components.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("failed to initialize Wasmtime engine: {0}")]
    EngineInit(String),
    #[error("failed to spawn epoch watchdog thread: {0}")]
    WatchdogSpawn(#[from] std::io::Error),
    #[error("component validation failed: {0}")]
    Validation(#[from] ValidationError),
    #[error("component compilation failed: {0}")]
    Compile(String),
    #[error("compiled component footprint ({bytes} bytes) exceeds {max_bytes} byte cache ceiling")]
    CompiledArtifactTooLarge { bytes: usize, max_bytes: usize },
}

/// Verified and Cranelift-compiled component held strictly in memory (zero disk cache, zero `unsafe`).
#[derive(Clone)]
pub struct CompiledComponent {
    pub meta: ValidatedComponentMeta,
    pub compiled_bytes: usize,
    pub(crate) component: Component,
}

impl std::fmt::Debug for CompiledComponent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledComponent")
            .field("sha256", &self.meta.sha256)
            .field("byte_len", &self.meta.byte_len)
            .field("compiled_bytes", &self.compiled_bytes)
            .finish()
    }
}

/// Bounded in-memory LRU cache of compiled components keyed by lowercase SHA-256 digest.
#[derive(Debug)]
pub struct CompiledComponentCache {
    max_bytes: usize,
    max_entries: usize,
    total_bytes: usize,
    entries: HashMap<String, Arc<CompiledComponent>>,
    lru: VecDeque<String>,
}

impl Default for CompiledComponentCache {
    fn default() -> Self {
        Self::new(MAX_COMPILED_CACHE_BYTES, MAX_COMPILED_CACHE_ENTRIES)
    }
}

impl CompiledComponentCache {
    pub fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            max_bytes,
            max_entries: max_entries.max(1),
            total_bytes: 0,
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&mut self, sha256: &str) -> Option<Arc<CompiledComponent>> {
        let found = self.entries.get(sha256).cloned()?;
        self.touch(sha256);
        Some(found)
    }

    pub fn insert(&mut self, compiled: Arc<CompiledComponent>) -> Result<(), SandboxError> {
        if compiled.compiled_bytes > self.max_bytes {
            return Err(SandboxError::CompiledArtifactTooLarge {
                bytes: compiled.compiled_bytes,
                max_bytes: self.max_bytes,
            });
        }
        let key = compiled.meta.sha256.clone();
        if let Some(existing) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(existing.compiled_bytes);
            self.lru.retain(|k| k != &key);
        }
        while (self.total_bytes.saturating_add(compiled.compiled_bytes) > self.max_bytes
            || self.entries.len() >= self.max_entries)
            && !self.lru.is_empty()
        {
            if let Some(oldest) = self.lru.pop_front() {
                if let Some(evicted) = self.entries.remove(&oldest) {
                    self.total_bytes = self.total_bytes.saturating_sub(evicted.compiled_bytes);
                }
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(compiled.compiled_bytes);
        self.entries.insert(key.clone(), compiled);
        self.lru.push_back(key);
        Ok(())
    }

    fn touch(&mut self, sha256: &str) {
        self.lru.retain(|k| k != sha256);
        self.lru.push_back(sha256.to_owned());
    }
}

/// Shared hardened Wasmtime 36 LTS engine, zero-WASI linker, epoch watchdog,
/// global resource tracker, and bounded compiled component cache.
pub struct SandboxEngine {
    engine: Engine,
    linker: Arc<Linker<HostState>>,
    watchdog: Arc<EpochWatchdog>,
    resources: Arc<GlobalResourceTracker>,
    cache: Mutex<CompiledComponentCache>,
}

impl SandboxEngine {
    /// Builds the production Wasmtime 36 LTS sandbox engine with default hard ceilings.
    pub fn new() -> Result<Self, SandboxError> {
        Self::with_global_caps(
            crate::limits::GLOBAL_MEMORY_CAP_BYTES,
            crate::limits::GLOBAL_SURFACE_B_CAP_BYTES,
        )
    }

    /// Builds a hardened engine with custom global Wasm memory and Surface B caps
    /// (always clamped to at most the production ceilings).
    pub fn with_global_caps(
        global_memory_cap_bytes: usize,
        global_surface_cap_bytes: usize,
    ) -> Result<Self, SandboxError> {
        let cfg = build_hardened_config();
        let engine =
            Engine::new(&cfg).map_err(|err| SandboxError::EngineInit(format!("{err:#}")))?;
        let linker = build_zero_wasi_linker(&engine)
            .map_err(|err| SandboxError::EngineInit(format!("{err:#}")))?;
        let watchdog = Arc::new(EpochWatchdog::spawn(engine.clone())?);
        let resources = Arc::new(GlobalResourceTracker::new(
            global_memory_cap_bytes,
            global_surface_cap_bytes,
        ));
        Ok(Self {
            engine,
            linker: Arc::new(linker),
            watchdog,
            resources,
            cache: Mutex::new(CompiledComponentCache::default()),
        })
    }

    /// Shared global Wasm memory + Surface B accounting tracker.
    pub fn resources(&self) -> &Arc<GlobalResourceTracker> {
        &self.resources
    }

    /// Background `EpochWatchdog` driving `Engine::increment_epoch()`.
    pub fn watchdog(&self) -> &Arc<EpochWatchdog> {
        &self.watchdog
    }

    /// Runs the streaming `wasmparser` compile-time DoS pre-gate, checks the
    /// bounded in-memory LRU cache, and compiles with Cranelift (`OptLevel::SpeedAndSize`,
    /// single-threaded, zero `unsafe`).
    pub fn compile_component(&self, bytes: &[u8]) -> Result<Arc<CompiledComponent>, SandboxError> {
        let meta = validate_component_bytes(bytes)?;
        {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(hit) = cache.get(&meta.sha256) {
                return Ok(hit);
            }
        }

        let component = Component::from_binary(&self.engine, bytes)
            .map_err(|err| SandboxError::Compile(format!("{err:#}")))?;
        let compiled_bytes = component
            .serialize()
            .map(|buf| buf.len())
            .unwrap_or_else(|_| meta.byte_len.saturating_mul(6));
        if compiled_bytes > MAX_COMPILED_CACHE_BYTES {
            return Err(SandboxError::CompiledArtifactTooLarge {
                bytes: compiled_bytes,
                max_bytes: MAX_COMPILED_CACHE_BYTES,
            });
        }

        let compiled = Arc::new(CompiledComponent {
            meta,
            compiled_bytes,
            component,
        });
        {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.insert(Arc::clone(&compiled))?;
        }
        Ok(compiled)
    }

    /// Instantiates a validated component and invokes its `init()` export under
    /// shared fuel + epoch + aggregate memory limits.
    ///
    /// On any failure, the `Store` is dropped immediately before returning
    /// `Err(ModuleFault)` so all aggregate Wasm and Surface B counters are
    /// refunded cleanly.
    pub fn instantiate_module(
        &self,
        spec: ModuleSpec,
        compiled: &CompiledComponent,
    ) -> Result<ModuleInstance, ModuleFault> {
        self.instantiate_module_with_revisions(spec, compiled, 0, 0)
    }

    /// Instantiates a validated component seeded with prior monotonic UI and
    /// 3D scene revisions so reloads never regress revisions downward.
    pub fn instantiate_module_with_revisions(
        &self,
        spec: ModuleSpec,
        compiled: &CompiledComponent,
        initial_ui_rev: u64,
        initial_scene_rev: u64,
    ) -> Result<ModuleInstance, ModuleFault> {
        if let Err(msg) = validate_module_spec(&spec) {
            return Err(ModuleFault {
                kind: FaultKind::ValidationFailed,
                message: msg,
                logs: Vec::new(),
            });
        }
        if !spec.sha256.is_empty() && !spec.sha256.eq_ignore_ascii_case(&compiled.meta.sha256) {
            return Err(ModuleFault {
                kind: FaultKind::ValidationFailed,
                message: format!(
                    "module SHA-256 mismatch: expected `{}`, got `{}`",
                    spec.sha256, compiled.meta.sha256
                ),
                logs: Vec::new(),
            });
        }

        let limits = spec.limits.clamped();
        let init_info = spec.to_wit_init_info();
        let hostcall_fuel = if spec.permissions.viewer_pixel_buffer {
            HOSTCALL_FUEL_PIXEL_BYTES
        } else {
            HOSTCALL_FUEL_STANDARD_BYTES
        };

        let host_state =
            HostState::new_with_revisions(spec, &self.resources, initial_ui_rev, initial_scene_rev);
        let mut store = Store::new(&self.engine, host_state);
        store.limiter(|state| &mut state.limiter);
        store.set_hostcall_fuel(hostcall_fuel);
        store.set_max_component_handles(MAX_COMPONENT_HANDLES);
        store.epoch_deadline_callback(|mut ctx| {
            let Some(remaining) = ctx.data().slice().remaining() else {
                ctx.data_mut()
                    .record_fault(FaultKind::EpochTimeout, "epoch deadline exceeded");
                return Err(anyhow!("epoch deadline exceeded"));
            };
            Ok(UpdateDeadline::Continue(epochs_in(remaining)))
        });

        // Keep EpochWatchdog awake across instantiation + init + runtime lifetime.
        let watchdog_guard = self.watchdog.acquire_active();

        // Arm BOTH fuel AND epoch deadline BEFORE `Linker::instantiate` so any
        // instantiation-time work is strictly bounded.
        if let Err(err) = store.set_fuel(limits.max_init_fuel) {
            return Err(ModuleFault {
                kind: FaultKind::InstantiateFailed,
                message: format!("failed to arm init fuel: {err}"),
                logs: store.data().logs_snapshot(),
            });
        }
        store.set_epoch_deadline(INIT_EPOCH_MS);
        store
            .data_mut()
            .begin_init_slice(Duration::from_millis(INIT_EPOCH_MS));

        let plugin = match wit::Plugin::instantiate(&mut store, &compiled.component, &self.linker) {
            Ok(plugin) => plugin,
            Err(err) => {
                let fault = classify_error(&mut store, err, FaultKind::InstantiateFailed);
                drop(store);
                drop(watchdog_guard);
                return Err(fault);
            }
        };

        match plugin.call_init(&mut store, &init_info) {
            Ok(Ok(())) => {}
            Ok(Err(guest_msg)) => {
                let sanitized = sanitize_text(&guest_msg, MAX_LOG_LINE_CHARS);
                let fault = ModuleFault {
                    kind: FaultKind::InitFailed,
                    message: format!("plugin init returned error: {sanitized}"),
                    logs: store.data().logs_snapshot(),
                };
                drop(store);
                drop(watchdog_guard);
                return Err(fault);
            }
            Err(err) => {
                let fault = classify_error(&mut store, err, FaultKind::InitFailed);
                drop(store);
                drop(watchdog_guard);
                return Err(fault);
            }
        }

        let initial_output = match store.data_mut().commit_frame() {
            Ok(out) => out,
            Err(fault) => {
                drop(store);
                drop(watchdog_guard);
                return Err(fault);
            }
        };

        Ok(ModuleInstance {
            store,
            plugin,
            _watchdog_guard: watchdog_guard,
            _watchdog: Arc::clone(&self.watchdog),
            initial_output: Some(initial_output),
        })
    }
}

/// Live instantiated sandboxed viewer module.
///
/// Dropping `ModuleInstance` immediately drops the Wasmtime `Store`, releasing
/// all aggregate Wasm linear memory, table bytes, Surface B byte leases, and
/// decrementing the `EpochWatchdog` active count.
pub struct ModuleInstance {
    store: Store<HostState>,
    plugin: wit::Plugin,
    // Declared before `_watchdog` so `WatchdogActiveGuard` decrements `active_count`
    // before the `Arc<EpochWatchdog>` reference is released, while keeping the
    // watchdog thread alive even if `SandboxEngine` is dropped early.
    _watchdog_guard: WatchdogActiveGuard,
    _watchdog: Arc<EpochWatchdog>,
    initial_output: Option<ModuleFrameOutput>,
}

impl ModuleInstance {
    pub(crate) fn set_scenery(&mut self, status: crate::SceneryAvailability) {
        self.store.data_mut().scenery = status;
    }

    pub fn key(&self) -> &ModuleKey {
        self.store.data().key()
    }

    pub fn spec(&self) -> &ModuleSpec {
        &self.store.data().spec
    }

    pub fn logs(&self) -> Vec<crate::types::LogLine> {
        self.store.data().logs_snapshot()
    }

    pub fn wasm_bytes_used(&self) -> usize {
        self.store.data().limiter.module_used_bytes()
    }

    pub fn surface_bytes_used(&self) -> usize {
        self.store.data().surface_lease.module_used_bytes()
    }

    /// Takes the validated output emitted during `init()`, if any.
    pub fn take_initial_output(&mut self) -> Option<ModuleFrameOutput> {
        self.initial_output.take()
    }

    /// Steps one frame slice for this module.
    ///
    /// Arms Wasm fuel **once** for the entire frame slice (never resetting per
    /// event) and enforces the `4 ms` epoch deadline. On any trap,
    /// OOM, fuel/epoch exhaustion, hostcall cap, or single-commit ABI failure,
    /// returns `Err((fault, teardown_output))` — the caller must immediately
    /// drop this `ModuleInstance` to quarantine and reclaim all memory.
    pub fn step_events(
        &mut self,
        events: &[PluginEvent],
        scene_for_sampling: Option<&SceneSnapshot>,
        morph: &Arc<MorphStatus>,
        budget: Duration,
    ) -> Result<ModuleFrameOutput, Box<(ModuleFault, ModuleFrameOutput)>> {
        let budget = budget.clamp(EPOCH, Duration::from_millis(FRAME_EPOCH_MS));
        let frame_fuel = self.store.data().limits.max_fuel_per_frame;

        if let Err(err) = self.store.set_fuel(frame_fuel) {
            let fault = ModuleFault {
                kind: FaultKind::OutOfFuel,
                message: format!("failed to arm frame fuel: {err}"),
                logs: self.store.data().logs_snapshot(),
            };
            let teardown = self.build_teardown_output(&fault);
            return Err(Box::new((fault, teardown)));
        }
        // The host's own setup comes before the guest's slice starts.
        if let Some(scene) = scene_for_sampling {
            self.store.data_mut().update_scene_samples(scene);
        }
        self.store.data_mut().update_morph_status(morph);

        self.store.set_epoch_deadline(epochs_in(budget));
        self.store.data_mut().begin_frame_slice(budget);

        for event in events {
            let Some(wit_event) = self.store.data_mut().prepare_event(event) else {
                continue;
            };
            let call_res = self.plugin.call_on_event(&mut self.store, &wit_event);
            self.store.data_mut().disarm_click_gesture();
            if let Err(err) = call_res {
                let fault = classify_error(&mut self.store, err, FaultKind::WasmTrap);
                let teardown = self.build_teardown_output(&fault);
                return Err(Box::new((fault, teardown)));
            }
        }

        match self.store.data_mut().commit_frame() {
            Ok(out) => Ok(out),
            Err(fault) => {
                let teardown = self.build_teardown_output(&fault);
                Err(Box::new((fault, teardown)))
            }
        }
    }

    /// Builds a clear teardown output and drops the underlying `Store` cleanly.
    pub fn into_teardown_output(self, status: ModuleStatus) -> ModuleFrameOutput {
        let data = self.store.data();
        ModuleFrameOutput::teardown(
            data.key().clone(),
            status,
            data.teardown_surface_ids(),
            data.ui_revision().saturating_add(1),
            data.scene_revision_out().saturating_add(1),
            data.logs_snapshot(),
        )
    }

    fn build_teardown_output(&self, fault: &ModuleFault) -> ModuleFrameOutput {
        let data = self.store.data();
        ModuleFrameOutput::teardown(
            data.key().clone(),
            ModuleStatus::Quarantined(fault.clone()),
            data.teardown_surface_ids(),
            data.ui_revision().saturating_add(1),
            data.scene_revision_out().saturating_add(1),
            fault.logs.clone(),
        )
    }
}

/// Validates `ModuleSpec` capability invariants before compilation or instantiation.
pub(crate) fn validate_module_spec(spec: &ModuleSpec) -> Result<(), String> {
    if spec.key.as_str().is_empty() {
        return Err("module key must not be empty".to_owned());
    }
    for &surface in &spec.surfaces {
        if !spec.permissions.allows_surface(surface) {
            return Err(format!(
                "declared surface {surface:?} lacks matching permission"
            ));
        }
    }
    for action_id in &spec.permissions.viewer_dispatch_actions {
        if action_id.is_empty() || action_id == "*" || action_id.contains("::") {
            return Err(
                "wildcard `*`, empty, and namespace-qualified (`::`) action IDs are forbidden in viewer_dispatch_actions"
                    .to_owned(),
            );
        }
    }
    for route in &spec.permissions.viewer_plugin_http {
        if route.methods.is_empty() || !is_valid_route_prefix(&route.prefix) {
            return Err(format!(
                "invalid viewer_plugin_http allowlist route `{}`",
                route.prefix
            ));
        }
    }
    Ok(())
}

/// Constructs the hardened Wasmtime 36 LTS [`Config`] matching [`crate::sandbox_wasm_features`].
pub(crate) fn build_hardened_config() -> Config {
    let mut cfg = Config::new();
    cfg.cranelift_opt_level(OptLevel::SpeedAndSize);
    cfg.cranelift_nan_canonicalization(false);
    // Single-threaded compilation is enforced at compile time (`wasmtime` is built
    // without the `parallel-compilation` feature) and serialized on one loader thread.
    cfg.consume_fuel(true);
    cfg.epoch_interruption(true);
    cfg.wasm_component_model(true);
    cfg.wasm_simd(true);
    cfg.wasm_bulk_memory(true);
    cfg.wasm_multi_value(true);
    // Explicitly disable proposals outside `sandbox_wasm_features()` (Note: `threads`,
    // `gc`, `async`, and `component-model-async` are additionally disabled at Cargo compile time).
    cfg.wasm_shared_everything_threads(false);
    cfg.wasm_multi_memory(false);
    cfg.wasm_memory64(false);
    cfg.wasm_tail_call(false);
    cfg.wasm_relaxed_simd(false);
    cfg.wasm_extended_const(false);
    cfg.wasm_exceptions(false);
    cfg.wasm_stack_switching(false);
    cfg.wasm_custom_page_sizes(false);
    cfg.wasm_wide_arithmetic(false);
    cfg.wasm_component_model_error_context(false);
    cfg.wasm_component_model_gc(false);
    // Tight virtual-memory & stack isolation.
    cfg.memory_may_move(false);
    cfg.memory_reservation(64 * 1024 * 1024);
    cfg.memory_reservation_for_growth(0);
    cfg.memory_guard_size(64 * 1024);
    cfg.max_wasm_stack(MAX_WASM_STACK_BYTES);
    cfg
}

/// Deducts proportional Wasm fuel from `Store` and enforces the deadline + call caps.
fn meter_host_call(
    caller: &mut StoreContextMut<'_, HostState>,
    lifted_bytes: usize,
    item_count: usize,
    is_pixel_upload: bool,
) -> Result<()> {
    let cost = caller
        .data_mut()
        .account_host_call(lifted_bytes, item_count, is_pixel_upload)
        .map_err(|(_kind, msg)| anyhow!(msg))?;
    deduct_store_fuel(caller, cost)
}

fn deduct_store_fuel(caller: &mut StoreContextMut<'_, HostState>, cost: u64) -> Result<()> {
    let remaining = caller.get_fuel().unwrap_or(0);
    if remaining < cost {
        let _ = caller.set_fuel(0);
        caller.data_mut().record_fault(
            FaultKind::OutOfFuel,
            format!("Wasm fuel exhausted during host import (remaining {remaining} < cost {cost})"),
        );
        return Err(anyhow!("out of fuel during host import"));
    }
    caller.set_fuel(remaining - cost)?;
    Ok(())
}

/// Binds ONLY `spatial:viewer/*@1.0.0` host imports (zero WASI) with direct
/// `StoreContextMut` proportional fuel deduction on every single import.
fn build_zero_wasi_linker(engine: &Engine) -> Result<Linker<HostState>> {
    let mut linker: Linker<HostState> = Linker::new(engine);

    // Ensure type-only interface instance exists if imported explicitly.
    let _ = linker.instance("spatial:viewer/types@1.0.0")?;

    // 1. spatial:viewer/ui@1.0.0
    {
        let mut ui = linker.instance("spatial:viewer/ui@1.0.0")?;
        ui.func_wrap(
            "set-panel",
            |mut caller: StoreContextMut<'_, HostState>,
             (spec,): (wit_ui::PanelSpec,)|
             -> Result<(Result<(), String>,)> {
                meter_host_call(&mut caller, spec.title.len() + 32, 1, false)?;
                Ok((caller.data_mut().ui_set_panel(spec),))
            },
        )?;
        ui.func_wrap(
            "upsert-node",
            |mut caller: StoreContextMut<'_, HostState>,
             (node,): (wit_ui::UiNode,)|
             -> Result<(Result<(), String>,)> {
                let (bytes, items) = estimate_ui_node_bytes(&node);
                meter_host_call(&mut caller, bytes, items, false)?;
                Ok((caller.data_mut().ui_upsert_node(node),))
            },
        )?;
        ui.func_wrap(
            "remove-node",
            |mut caller: StoreContextMut<'_, HostState>, (id,): (u32,)| -> Result<()> {
                meter_host_call(&mut caller, 4, 1, false)?;
                caller.data_mut().ui_remove_node(id);
                Ok(())
            },
        )?;
        ui.func_wrap(
            "clear",
            |mut caller: StoreContextMut<'_, HostState>, (): ()| -> Result<()> {
                meter_host_call(&mut caller, 0, 1, false)?;
                caller.data_mut().ui_clear();
                Ok(())
            },
        )?;
    }

    // 2. spatial:viewer/scene@1.0.0
    {
        let mut scene = linker.instance("spatial:viewer/scene@1.0.0")?;
        scene.func_wrap(
            "upsert-prim",
            |mut caller: StoreContextMut<'_, HostState>,
             (id, transform, prim, visible): (
                u32,
                wit_scene::PrimTransform,
                wit_scene::ScenePrimitive,
                bool,
            )|
             -> Result<(Result<(), String>,)> {
                let (bytes, items) = estimate_scene_prim_bytes(&prim);
                meter_host_call(&mut caller, bytes + 48, items, false)?;
                Ok((caller
                    .data_mut()
                    .scene_upsert_prim(id, transform, prim, visible),))
            },
        )?;
        scene.func_wrap(
            "remove-prim",
            |mut caller: StoreContextMut<'_, HostState>, (id,): (u32,)| -> Result<()> {
                meter_host_call(&mut caller, 4, 1, false)?;
                caller.data_mut().scene_remove_prim(id);
                Ok(())
            },
        )?;
        scene.func_wrap(
            "clear-prims",
            |mut caller: StoreContextMut<'_, HostState>, (): ()| -> Result<()> {
                meter_host_call(&mut caller, 0, 1, false)?;
                caller.data_mut().scene_clear_prims();
                Ok(())
            },
        )?;
    }

    // 3. spatial:viewer/surface@1.0.0
    {
        let mut surface = linker.instance("spatial:viewer/surface@1.0.0")?;
        surface.func_wrap(
            "create-surface",
            |mut caller: StoreContextMut<'_, HostState>,
             (id, width, height, filter): (u32, u32, u32, wit_types::SurfaceFilter)|
             -> Result<(Result<(), String>,)> {
                meter_host_call(&mut caller, 16, 1, false)?;
                Ok((caller.data_mut().surface_create(id, width, height, filter),))
            },
        )?;
        surface.func_wrap(
            "resize-surface",
            |mut caller: StoreContextMut<'_, HostState>,
             (id, width, height): (u32, u32, u32)|
             -> Result<(Result<(), String>,)> {
                meter_host_call(&mut caller, 12, 1, false)?;
                Ok((caller.data_mut().surface_resize(id, width, height),))
            },
        )?;
        surface.func_wrap(
            "update-surface",
            |mut caller: StoreContextMut<'_, HostState>,
             (id, rect, rgba): (u32, wit_surface::PixelRect, Vec<u8>)|
             -> Result<(Result<(), String>,)> {
                meter_host_call(&mut caller, rgba.len(), 1, true)?;
                Ok((caller.data_mut().surface_update(id, rect, rgba),))
            },
        )?;
        surface.func_wrap(
            "destroy-surface",
            |mut caller: StoreContextMut<'_, HostState>, (id,): (u32,)| -> Result<()> {
                meter_host_call(&mut caller, 4, 1, false)?;
                caller.data_mut().surface_destroy(id);
                Ok(())
            },
        )?;
    }

    // 4. spatial:viewer/host@1.0.0
    {
        let mut host = linker.instance("spatial:viewer/host@1.0.0")?;
        host.func_wrap(
            "log",
            |mut caller: StoreContextMut<'_, HostState>,
             (level, msg): (wit_types::LogLevel, String)|
             -> Result<()> {
                meter_host_call(&mut caller, msg.len(), 1, false)?;
                caller.data_mut().host_log(level, msg);
                Ok(())
            },
        )?;
        host.func_wrap(
            "toast",
            |mut caller: StoreContextMut<'_, HostState>,
             (msg, is_error): (String, bool)|
             -> Result<()> {
                meter_host_call(&mut caller, msg.len(), 1, false)?;
                caller.data_mut().host_toast(msg, is_error);
                Ok(())
            },
        )?;
        type SampledPointTuple = (String, wit_types::Vec3, Option<f32>);
        host.func_wrap(
            "sample-point-positions",
            |mut caller: StoreContextMut<'_, HostState>,
             (max_points,): (u32,)|
             -> Result<(Result<Vec<SampledPointTuple>, String>,)> {
                meter_host_call(&mut caller, 4, 1, false)?;
                let res = caller.data().host_sample_point_positions(max_points);
                if let Ok(ref pts) = res {
                    let output_cost = (pts.len() as u64).saturating_mul(16);
                    deduct_store_fuel(&mut caller, output_cost)?;
                }
                Ok((res,))
            },
        )?;
        host.func_wrap(
            "dispatch-action",
            |mut caller: StoreContextMut<'_, HostState>,
             (action_id, point_keys, value_json): (String, Vec<String>, Option<String>)|
             -> Result<(Result<u64, String>,)> {
                let bytes = action_id.len()
                    + point_keys.iter().map(String::len).sum::<usize>()
                    + value_json.as_ref().map_or(0, String::len);
                meter_host_call(&mut caller, bytes, 1 + point_keys.len(), false)?;
                Ok((caller
                    .data_mut()
                    .host_dispatch_action(action_id, point_keys, value_json),))
            },
        )?;
        host.func_wrap(
            "request-plugin-http",
            |mut caller: StoreContextMut<'_, HostState>,
             (method, path, body_json): (wit_types::HttpMethod, String, Option<String>)|
             -> Result<(Result<u64, String>,)> {
                let bytes = path.len() + body_json.as_ref().map_or(0, String::len);
                meter_host_call(&mut caller, bytes, 1, false)?;
                Ok((caller
                    .data_mut()
                    .host_request_plugin_http(method, path, body_json),))
            },
        )?;
        host.func_wrap(
            "request-camera-focus",
            |mut caller: StoreContextMut<'_, HostState>,
             (target_cube, radius_cubes): (wit_types::Vec3, f32)|
             -> Result<(Result<(), String>,)> {
                meter_host_call(&mut caller, 16, 1, false)?;
                Ok((caller
                    .data_mut()
                    .host_request_camera_focus(target_cube, radius_cubes),))
            },
        )?;
    }

    // 5. spatial:viewer/morph@1.0.0
    {
        type CommandResult = Result<(Result<(), String>,)>;

        let mut morph = linker.instance("spatial:viewer/morph@1.0.0")?;
        morph.func_wrap(
            "get-status",
            |mut caller: StoreContextMut<'_, HostState>,
             (): ()|
             -> Result<(Result<wit_morph::Status, String>,)> {
                meter_host_call(&mut caller, 0, 1, false)?;
                Ok((caller.data().morph_get_status(),))
            },
        )?;
        morph.func_wrap(
            "draw-preview",
            |mut caller: StoreContextMut<'_, HostState>, (surface_id,): (u32,)| -> CommandResult {
                let bytes = caller.data().surface_bytes(surface_id);
                meter_host_call(&mut caller, bytes, 1, true)?;
                Ok((caller.data_mut().morph_draw_preview(surface_id),))
            },
        )?;
        morph.func_wrap(
            "start",
            |mut caller: StoreContextMut<'_, HostState>,
             (framing,): (wit_morph::Framing,)|
             -> CommandResult {
                meter_host_call(&mut caller, 4, 1, false)?;
                let command = MorphCommand::Start(framing.into());
                Ok((caller.data_mut().morph_request(command),))
            },
        )?;
        for (name, command) in [
            ("choose-target", MorphCommand::ChooseTarget),
            ("use-selection", MorphCommand::UseSelection),
            ("stop", MorphCommand::Stop),
            ("restore", MorphCommand::Restore),
        ] {
            morph.func_wrap(
                name,
                move |mut caller: StoreContextMut<'_, HostState>, (): ()| -> CommandResult {
                    meter_host_call(&mut caller, 0, 1, false)?;
                    Ok((caller.data_mut().morph_request(command),))
                },
            )?;
        }
    }

    // 6. spatial:viewer/scenery@1.0.0
    {
        let mut scenery = linker.instance("spatial:viewer/scenery@1.0.0")?;
        scenery.func_wrap(
            "get-status",
            |mut caller: StoreContextMut<'_, HostState>,
             (): ()|
             -> Result<(Result<wit_scenery::Status, String>,)> {
                meter_host_call(&mut caller, 0, 1, false)?;
                Ok((caller.data().scenery_status(),))
            },
        )?;
        scenery.func_wrap(
            "request",
            |mut caller: StoreContextMut<'_, HostState>,
             (action,): (wit_scenery::Command,)|
             -> Result<(Result<(), String>,)> {
                meter_host_call(&mut caller, 4, 1, false)?;
                Ok((caller.data_mut().scenery_request(action),))
            },
        )?;
    }
    Ok(linker)
}

/// Classifies a Wasmtime execution or instantiation error into a deterministic [`ModuleFault`].
fn classify_error(
    store: &mut Store<HostState>,
    err: anyhow::Error,
    fallback: FaultKind,
) -> ModuleFault {
    let logs = store.data().logs_snapshot();
    if let Some((kind, message)) = store.data_mut().take_recorded_fault() {
        return ModuleFault {
            kind,
            message,
            logs,
        };
    }
    if store.data().limiter.limit_exceeded() {
        return ModuleFault {
            kind: FaultKind::MemoryLimitExceeded,
            message: err.to_string(),
            logs,
        };
    }
    if let Some(trap) = err.downcast_ref::<Trap>() {
        let kind = match trap {
            Trap::OutOfFuel => FaultKind::OutOfFuel,
            Trap::Interrupt => FaultKind::EpochTimeout,
            Trap::StackOverflow => FaultKind::StackOverflow,
            _ => FaultKind::WasmTrap,
        };
        return ModuleFault {
            kind,
            message: err.to_string(),
            logs,
        };
    }
    let msg = format!("{err:#}");
    let kind = if msg.contains("fuel allocated for hostcalls has been exhausted") {
        FaultKind::HostCallLimitExceeded
    } else if msg.contains("out of fuel") {
        FaultKind::OutOfFuel
    } else if msg.contains("epoch deadline") || msg.contains("interrupt") {
        FaultKind::EpochTimeout
    } else if (msg.contains("memory") || msg.contains("table"))
        && (msg.contains("limit") || msg.contains("maximum"))
        || (msg.contains("instance") && msg.contains("limit"))
    {
        FaultKind::MemoryLimitExceeded
    } else {
        fallback
    };
    ModuleFault {
        kind,
        message: msg,
        logs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::sandbox_wasm_features;
    use wasmparser::WasmFeatures;

    #[test]
    fn hardened_config_disables_forbidden_proposals_and_matches_wasm_features() {
        let cfg = build_hardened_config();
        let dbg = format!("{cfg:?}");

        for forbidden in [
            "wasm_threads: false",
            "wasm_shared_everything_threads: false",
            "wasm_multi_memory: false",
            "wasm_memory64: false",
            "wasm_tail_call: false",
            "wasm_relaxed_simd: false",
            "wasm_exceptions: false",
            "wasm_legacy_exceptions: false",
            "wasm_gc: false",
            "wasm_gc_types: false",
            "wasm_function_references: false",
            "wasm_cm_async: false",
            "wasm_extended_const: false",
        ] {
            assert!(
                dbg.contains(forbidden),
                "expected `{forbidden}` in hardened Config Debug output:\n{dbg}"
            );
        }

        // Exact bit-for-bit parity between `build_hardened_config()` and `sandbox_wasm_features()`.
        // Note: Wasmtime is compiled WITHOUT the `parallel-compilation` Cargo feature (Rayon is
        // compiled out and `Config::parallel_compilation(bool)` does not exist; compilation is
        // always single-threaded even though Wasmtime's private `parallel_compilation` debug field
        // defaults to `!cfg!(miri)`).
        let expected = sandbox_wasm_features();
        for (name, flag) in WasmFeatures::all().iter_names() {
            let needle = format!("wasm_{}: {}", name.to_lowercase(), expected.contains(flag));
            assert!(
                dbg.contains(&needle),
                "feature parity mismatch for `{needle}` in Config Debug output:\n{dbg}"
            );
        }
    }

    #[test]
    fn compiled_artifact_too_large_formats_actual_max_bytes() {
        let err = SandboxError::CompiledArtifactTooLarge {
            bytes: 2_048,
            max_bytes: 1_024,
        };
        let msg = err.to_string();
        assert!(msg.contains("2048"), "msg: {msg}");
        assert!(msg.contains("1024"), "msg: {msg}");
        assert!(
            !msg.contains("64 MiB"),
            "msg should not hardcode 64 MiB: {msg}"
        );
    }
}
