//! Off-lock hardware GPU/RAM probe, resource lease accounting, and 3-stage contention broker.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{c_int, c_uint, c_void};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use spatial_api::ResourceSummary;
use spatial_plugin_protocol::{
    ActiveLeaseSummary, GpuVramSource, LeaseState, PluginActivityNotice, ResourceAcquireParams,
    ResourceAcquireResult, ResourceAcquireStatus, ResourceBudgetSnapshot, ResourceDemand,
    ResourceDevice, ResourcePauseParams, ResourcePauseResult, ResourcePriority,
    ResourceQueryParams, ResourceQueryResult, ResourceReclaimParams, ResourceReclaimResult,
    ResourceReleaseParams, ResourceReleaseResult, ResourceRenewParams, ResourceRenewResult,
    ResourceResumeParams, ResourceUpdateParams, RetainedCacheSummary, RpcError, RpcId,
    ViewerYieldPolicy, DEFAULT_RESOURCE_PAUSE_DEADLINE_MS, MAX_GPU_INDEX, MAX_RESOURCE_TTL_MS,
    MAX_RESOURCE_WAIT_TIMEOUT_MS, MIN_RESOURCE_TTL_MS,
};

/// Reserved activity key for host-coordinated viewer GPU yield notices.
pub const HOST_SCHEDULER_ACTIVITY_ID: &str = "host:scheduler";

/// Conservative viewer texture budget assumed on attach before the first `/viewport` report.
pub const DEFAULT_VIEWER_BUDGET_MIB: u32 = 6_144;
/// Preferred floor for minimal viewer yield when feasible.
pub const MIN_VIEWER_YIELD_MIB: u32 = 256;

/// Per-plugin and global hard limits on active leases and pending waiters.
pub const MAX_LEASES_PER_PLUGIN: usize = 16;
pub const MAX_GLOBAL_LEASES: usize = 256;
pub const MAX_WAITERS_PER_PLUGIN: usize = 8;
pub const MAX_GLOBAL_WAITERS: usize = 128;

/// Maximum UTF-8 byte lengths for caller-supplied lease metadata.
pub const MAX_LABEL_BYTES: usize = 128;
pub const MAX_TASK_ID_BYTES: usize = 128;

/// Host timeout for `plugin.resource_pause` before resetting an unresponsive victim.
pub const PAUSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(8);
/// Host timeout for `plugin.resource_reclaim` before clearing in-flight state.
pub const RECLAIM_TIMEOUT: Duration = Duration::from_secs(8);
/// Cooldown after a reclaim timeout before retrying the same idle cache.
pub const RECLAIM_TIMEOUT_COOLDOWN: Duration = Duration::from_secs(5);
/// Anti-thrash delay before automatically resuming lower-priority paused leases.
pub const RESUME_COOLDOWN: Duration = Duration::from_millis(1_500);
/// Grace period preserving a detached viewer's VRAM accounting across transient reconnects.
pub const VIEWER_RECONNECT_GRACE: Duration = Duration::from_secs(3);
/// Window during which `$/cancelRequest` matching a lease's `origin_rpc_id` releases a race-granted lease.
pub const ORIGIN_CANCEL_WINDOW: Duration = Duration::from_secs(5);

/// Strict bounds for `Interactive` priority leases to prevent starvation.
pub const MAX_INTERACTIVE_TTL_MS: u64 = 15_000;
pub const MAX_INTERACTIVE_LIFETIME_MS: u64 = 30_000;
pub const MAX_INTERACTIVE_CPU_SLOTS: u16 = 2;

/// Driver fragmentation margin applied in the physical VRAM invariant (since OS/display
/// memory is already excluded from live driver free VRAM).
pub const LIVE_FRAGMENTATION_HEADROOM_MIB: u32 = 512;

const PROBE_REFRESH_INTERVAL: Duration = Duration::from_millis(500);
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(2);
const NVIDIA_SMI_MAX_STDOUT: u64 = 64 * 1024;
const MIB: u64 = 1024 * 1024;

/// Host resource configuration overrides from CLI flags or environment variables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResourceConfig {
    /// Overrides total GPU 0 VRAM in MiB and disables live free-VRAM probing for determinism.
    /// `Some(0)` disables local GPU admission entirely.
    pub gpu_vram_mib: Option<u32>,
    /// Overrides GPU safety headroom in MiB.
    pub gpu_headroom_mib: Option<u32>,
    /// Overrides total host system RAM ceiling in MiB.
    pub ram_mib: Option<u32>,
    /// Overrides system RAM safety headroom in MiB.
    pub ram_headroom_mib: Option<u32>,
    /// Overrides the scheduler's CPU worker limit.
    pub cpu_limit: Option<usize>,
}

/// Alias exported for host binary configuration plumbing.
pub type HostConfig = ResourceConfig;

impl ResourceConfig {
    /// Reads resource overrides from `SPATIAL_*` environment variables.
    pub fn from_env() -> Self {
        Self::from_env_lookup(|key| std::env::var(key).ok())
    }

    /// Reads resource overrides using a custom environment lookup (testable).
    pub fn from_env_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> Self {
        let parse_u32 = |val: Option<String>| val.and_then(|s| s.trim().parse::<u32>().ok());
        let parse_usize = |val: Option<String>| {
            val.and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
        };
        Self {
            gpu_vram_mib: parse_u32(lookup("SPATIAL_GPU_VRAM_MIB")),
            gpu_headroom_mib: parse_u32(lookup("SPATIAL_GPU_HEADROOM_MIB")),
            ram_mib: parse_u32(lookup("SPATIAL_RAM_MIB"))
                .or_else(|| parse_u32(lookup("SPATIAL_RAM_LIMIT_MIB"))),
            ram_headroom_mib: parse_u32(lookup("SPATIAL_RAM_HEADROOM_MIB")),
            cpu_limit: parse_usize(lookup("SPATIAL_CPU_LIMIT")),
        }
    }

    /// Returns true if any override field is set.
    pub fn has_overrides(&self) -> bool {
        self.gpu_vram_mib.is_some()
            || self.gpu_headroom_mib.is_some()
            || self.ram_mib.is_some()
            || self.ram_headroom_mib.is_some()
            || self.cpu_limit.is_some()
    }

    /// Computes effective GPU safety headroom for a GPU with `total_mib` VRAM.
    pub fn effective_gpu_headroom_mib(&self, total_mib: Option<u32>) -> u32 {
        if let Some(explicit) = self.gpu_headroom_mib {
            return total_mib.map_or(explicit, |total| explicit.min(total));
        }
        let Some(total) = total_mib else {
            return 0;
        };
        if total == 0 {
            0
        } else if total <= 2048 {
            total / 4
        } else {
            (total / 10).clamp(512, 2048)
        }
    }

    /// Computes effective system RAM safety headroom for a host with `total_mib` RAM.
    pub fn effective_ram_headroom_mib(&self, total_mib: Option<u32>) -> u32 {
        if let Some(explicit) = self.ram_headroom_mib {
            return total_mib.map_or(explicit, |total| explicit.min(total));
        }
        let Some(total) = total_mib else {
            return 0;
        };
        if total == 0 {
            0
        } else if total <= 4096 {
            total / 4
        } else {
            (total / 10).clamp(1024, 4096)
        }
    }
}

/// GPU memory capacity and optional live free reading for a single device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMemoryReading {
    pub total_mib: u32,
    pub free_mib: Option<u32>,
    pub source: GpuVramSource,
}

/// Immutable point-in-time snapshot produced by the off-lock hardware probe.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HardwareSnapshot {
    pub gpus: BTreeMap<u16, GpuMemoryReading>,
    pub ram_total_mib: Option<u32>,
    pub ram_available_mib: Option<u32>,
    pub probed_at: Option<Instant>,
}

/// Injectable hardware probe backend for OS discovery and deterministic tests.
pub trait HardwareProbeBackend: Send + Sync + 'static {
    fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading>;

    /// Probes all local GPUs in a single pass. Default implementation iterates
    /// sequentially from GPU 0 until the first absent index.
    fn probe_all_gpus(&self) -> BTreeMap<u16, GpuMemoryReading> {
        let mut gpus = BTreeMap::new();
        for idx in 0..=MAX_GPU_INDEX {
            if let Some(reading) = self.probe_gpu(idx) {
                gpus.insert(idx, reading);
            } else {
                break;
            }
        }
        gpus
    }

    fn probe_ram(&self) -> (Option<u32>, Option<u32>);
}

struct ProbeControl {
    active_interest: bool,
    refresh_requested: bool,
    shutdown: bool,
}

struct ProbeShared {
    config: ResourceConfig,
    configured: bool,
    backend: Option<Arc<dyn HardwareProbeBackend>>,
    snapshot: RwLock<Arc<HardwareSnapshot>>,
    control: Mutex<ProbeControl>,
    wake: Condvar,
}

struct ResourceProbeOwner {
    shared: Arc<ProbeShared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for ResourceProbeOwner {
    fn drop(&mut self) {
        {
            let mut ctrl = self.shared.control.lock().unwrap();
            ctrl.shutdown = true;
            self.shared.wake.notify_all();
        }
        if let Some(handle) = self.worker.lock().unwrap().take() {
            let _ = handle.join();
        }
    }
}

/// Off-lock hardware probe publishing immutable [`HardwareSnapshot`] readings.
///
/// [`ResourceProbe::probe_free`] performs zero FFI/subprocess calls and spawns no
/// background threads so `Scheduler::default()` stays deterministic in tests.
#[derive(Clone)]
pub struct ResourceProbe {
    owner: Arc<ResourceProbeOwner>,
}

impl ResourceProbe {
    /// Deterministic, probe-free handle with `Unknown` GPU and no background thread.
    pub fn probe_free() -> Self {
        Self {
            owner: Arc::new(ResourceProbeOwner {
                shared: Arc::new(ProbeShared {
                    config: ResourceConfig::default(),
                    configured: false,
                    backend: None,
                    snapshot: RwLock::new(Arc::new(HardwareSnapshot::default())),
                    control: Mutex::new(ProbeControl {
                        active_interest: false,
                        refresh_requested: false,
                        shutdown: true,
                    }),
                    wake: Condvar::new(),
                }),
                worker: Mutex::new(None),
            }),
        }
    }

    /// Deterministic override handle (no FFI, no subprocesses, no background thread).
    pub fn with_override(config: ResourceConfig) -> Self {
        let snap = sample_snapshot(&config, None);
        Self {
            owner: Arc::new(ResourceProbeOwner {
                shared: Arc::new(ProbeShared {
                    config,
                    configured: true,
                    backend: None,
                    snapshot: RwLock::new(Arc::new(snap)),
                    control: Mutex::new(ProbeControl {
                        active_interest: false,
                        refresh_requested: false,
                        shutdown: true,
                    }),
                    wake: Condvar::new(),
                }),
                worker: Mutex::new(None),
            }),
        }
    }

    /// Probe backed by an injectable test backend (sampled synchronously on creation
    /// and on explicit [`Self::refresh_now`], with no background thread).
    pub fn with_backend(config: ResourceConfig, backend: Arc<dyn HardwareProbeBackend>) -> Self {
        let snap = sample_snapshot(&config, Some(backend.as_ref()));
        Self {
            owner: Arc::new(ResourceProbeOwner {
                shared: Arc::new(ProbeShared {
                    config,
                    configured: true,
                    backend: Some(backend),
                    snapshot: RwLock::new(Arc::new(snap)),
                    control: Mutex::new(ProbeControl {
                        active_interest: false,
                        refresh_requested: false,
                        shutdown: true,
                    }),
                    wake: Condvar::new(),
                }),
                worker: Mutex::new(None),
            }),
        }
    }

    /// Production 5-tier OS hardware probe with an off-lock background refresher thread.
    pub fn system(config: ResourceConfig) -> Self {
        let backend: Arc<dyn HardwareProbeBackend> = Arc::new(SystemHardwareProbe::default());
        Self::spawn_live_probe(config, backend)
    }

    #[cfg(test)]
    pub(crate) fn with_live_backend(
        config: ResourceConfig,
        backend: Arc<dyn HardwareProbeBackend>,
    ) -> Self {
        Self::spawn_live_probe(config, backend)
    }

    fn spawn_live_probe(config: ResourceConfig, backend: Arc<dyn HardwareProbeBackend>) -> Self {
        let initial = sample_snapshot(&config, Some(backend.as_ref()));
        let needs_live_poll = config.gpu_vram_mib.is_none();
        let shared = Arc::new(ProbeShared {
            config,
            configured: true,
            backend: Some(backend),
            snapshot: RwLock::new(Arc::new(initial)),
            control: Mutex::new(ProbeControl {
                active_interest: false,
                refresh_requested: false,
                shutdown: !needs_live_poll,
            }),
            wake: Condvar::new(),
        });
        let mut worker = None;
        if needs_live_poll {
            let worker_shared = Arc::clone(&shared);
            if let Ok(handle) = thread::Builder::new()
                .name("spatial-resource-probe".into())
                .spawn(move || loop {
                    let should_sample = {
                        let mut ctrl = worker_shared.control.lock().unwrap();
                        if ctrl.shutdown {
                            return;
                        }
                        if ctrl.refresh_requested {
                            ctrl.refresh_requested = false;
                            true
                        } else if ctrl.active_interest {
                            let (next, _) = worker_shared
                                .wake
                                .wait_timeout(ctrl, PROBE_REFRESH_INTERVAL)
                                .unwrap();
                            ctrl = next;
                            if ctrl.shutdown {
                                return;
                            }
                            ctrl.refresh_requested = false;
                            ctrl.active_interest
                        } else {
                            let next = worker_shared.wake.wait(ctrl).unwrap();
                            ctrl = next;
                            if ctrl.shutdown {
                                return;
                            }
                            if ctrl.refresh_requested {
                                ctrl.refresh_requested = false;
                                true
                            } else {
                                ctrl.active_interest
                            }
                        }
                    };
                    if should_sample {
                        let next_snap = sample_snapshot(
                            &worker_shared.config,
                            worker_shared.backend.as_deref(),
                        );
                        *worker_shared.snapshot.write().unwrap() = Arc::new(next_snap);
                    }
                })
            {
                worker = Some(handle);
            }
        }
        Self {
            owner: Arc::new(ResourceProbeOwner {
                shared,
                worker: Mutex::new(worker),
            }),
        }
    }

    /// True if configured via override, backend, or system probe (false for [`Self::probe_free`]).
    pub fn is_configured(&self) -> bool {
        self.owner.shared.configured
    }

    pub fn config(&self) -> &ResourceConfig {
        &self.owner.shared.config
    }

    /// O(1) lock-light read of the latest published hardware snapshot (never blocks on I/O).
    pub fn snapshot(&self) -> Arc<HardwareSnapshot> {
        Arc::clone(&self.owner.shared.snapshot.read().unwrap())
    }

    /// Updates whether the background refresher should periodically sample live VRAM.
    pub fn set_active_interest(&self, active: bool) {
        let mut ctrl = self.owner.shared.control.lock().unwrap();
        if ctrl.shutdown {
            return;
        }
        if ctrl.active_interest != active {
            ctrl.active_interest = active;
            if active {
                ctrl.refresh_requested = true;
            }
            self.owner.shared.wake.notify_all();
        }
    }

    /// Requests an asynchronous refresh from the background thread (non-blocking).
    pub fn request_refresh(&self) {
        let mut ctrl = self.owner.shared.control.lock().unwrap();
        if ctrl.shutdown {
            return;
        }
        ctrl.refresh_requested = true;
        self.owner.shared.wake.notify_all();
    }

    /// Synchronously refreshes the snapshot from the configured backend (used in tests).
    pub fn refresh_now(&self) {
        let next = sample_snapshot(
            &self.owner.shared.config,
            self.owner.shared.backend.as_deref(),
        );
        *self.owner.shared.snapshot.write().unwrap() = Arc::new(next);
    }
}

fn sample_snapshot(
    config: &ResourceConfig,
    backend: Option<&dyn HardwareProbeBackend>,
) -> HardwareSnapshot {
    let mut gpus = BTreeMap::new();
    if let Some(vram_mib) = config.gpu_vram_mib {
        gpus.insert(
            0,
            GpuMemoryReading {
                total_mib: vram_mib,
                free_mib: None,
                source: GpuVramSource::Override,
            },
        );
    } else if let Some(backend) = backend {
        gpus = backend.probe_all_gpus();
    }

    let (detected_ram_total, detected_ram_avail) = backend
        .map(HardwareProbeBackend::probe_ram)
        .unwrap_or((None, None));
    let ram_total_mib = config.ram_mib.or(detected_ram_total);
    let ram_available_mib = match (config.ram_mib, detected_ram_avail) {
        (Some(_), _) => None,
        (None, avail) => avail,
    };

    HardwareSnapshot {
        gpus,
        ram_total_mib,
        ram_available_mib,
        probed_at: Some(Instant::now()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SystemGpuTier {
    Nvml,
    NvidiaSmi,
    Sysfs,
    MacosUnified,
    None,
}

/// 5-tier OS hardware probe (NVML -> bounded `nvidia-smi` -> Linux sysfs -> macOS unified -> Unknown).
/// Sticks to the first working tier after discovery so non-NVIDIA hosts never re-spawn `nvidia-smi`.
#[derive(Default)]
struct SystemHardwareProbe {
    active_tier: Mutex<Option<SystemGpuTier>>,
}

impl SystemHardwareProbe {
    fn probe_tier_all(tier: SystemGpuTier) -> BTreeMap<u16, GpuMemoryReading> {
        match tier {
            SystemGpuTier::Nvml => probe_nvml_all(),
            SystemGpuTier::NvidiaSmi => probe_nvidia_smi_all(),
            SystemGpuTier::Sysfs => probe_sysfs_gpus(),
            SystemGpuTier::MacosUnified => probe_macos_unified_all(),
            SystemGpuTier::None => BTreeMap::new(),
        }
    }
}

impl HardwareProbeBackend for SystemHardwareProbe {
    fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading> {
        self.probe_all_gpus().remove(&gpu_index)
    }

    fn probe_all_gpus(&self) -> BTreeMap<u16, GpuMemoryReading> {
        let cached = *self.active_tier.lock().unwrap();
        if let Some(tier) = cached {
            return Self::probe_tier_all(tier);
        }
        let tiers = [
            SystemGpuTier::Nvml,
            SystemGpuTier::NvidiaSmi,
            SystemGpuTier::Sysfs,
            SystemGpuTier::MacosUnified,
        ];
        for tier in tiers {
            let readings = Self::probe_tier_all(tier);
            if !readings.is_empty() {
                *self.active_tier.lock().unwrap() = Some(tier);
                return readings;
            }
        }
        *self.active_tier.lock().unwrap() = Some(SystemGpuTier::None);
        BTreeMap::new()
    }

    fn probe_ram(&self) -> (Option<u32>, Option<u32>) {
        probe_system_ram()
    }
}

// ---------------------------------------------------------------------------
// Tier 2: OnceLock 4-symbol libnvidia-ml / nvml.dll probe (never unloaded)
// ---------------------------------------------------------------------------

#[repr(C)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

struct NvmlApi {
    init_v2: unsafe extern "C" fn() -> c_int,
    device_get_handle_by_index_v2: unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int,
    device_get_memory_info: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
    #[allow(dead_code)]
    shutdown: unsafe extern "C" fn() -> c_int,
}

// Function pointers loaded from a process-lifetime dynamic library are thread-safe.
unsafe impl Send for NvmlApi {}
unsafe impl Sync for NvmlApi {}

#[cfg(all(unix, not(target_os = "macos")))]
fn load_nvml_api() -> Option<NvmlApi> {
    unsafe {
        let handle = libc::dlopen(
            c"libnvidia-ml.so.1".as_ptr(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL,
        );
        if handle.is_null() {
            return None;
        }
        let init_sym = libc::dlsym(handle, c"nvmlInit_v2".as_ptr());
        let handle_sym = libc::dlsym(handle, c"nvmlDeviceGetHandleByIndex_v2".as_ptr());
        let mem_sym = libc::dlsym(handle, c"nvmlDeviceGetMemoryInfo".as_ptr());
        let shutdown_sym = libc::dlsym(handle, c"nvmlShutdown".as_ptr());
        if init_sym.is_null() || handle_sym.is_null() || mem_sym.is_null() || shutdown_sym.is_null()
        {
            // Keep library resident rather than unloading driver state underneath live threads.
            return None;
        }
        let api = NvmlApi {
            init_v2: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(init_sym),
            device_get_handle_by_index_v2: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int,
            >(handle_sym),
            device_get_memory_info: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
            >(mem_sym),
            shutdown: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(
                shutdown_sym,
            ),
        };
        if (api.init_v2)() != 0 {
            return None;
        }
        Some(api)
    }
}

#[cfg(windows)]
fn load_nvml_api() -> Option<NvmlApi> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };

    let wide: Vec<u16> = "nvml.dll\0".encode_utf16().collect();
    unsafe {
        let module = LoadLibraryExW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        );
        if module.is_null() {
            return None;
        }
        let init_sym = GetProcAddress(module, c"nvmlInit_v2".as_ptr().cast())?;
        let handle_sym = GetProcAddress(module, c"nvmlDeviceGetHandleByIndex_v2".as_ptr().cast())?;
        let mem_sym = GetProcAddress(module, c"nvmlDeviceGetMemoryInfo".as_ptr().cast())?;
        let shutdown_sym = GetProcAddress(module, c"nvmlShutdown".as_ptr().cast())?;
        let api = NvmlApi {
            init_v2: std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "C" fn() -> c_int,
            >(init_sym),
            device_get_handle_by_index_v2: std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int,
            >(handle_sym),
            device_get_memory_info: std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
            >(mem_sym),
            shutdown: std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "C" fn() -> c_int,
            >(shutdown_sym),
        };
        if (api.init_v2)() != 0 {
            return None;
        }
        Some(api)
    }
}

#[cfg(target_os = "macos")]
fn load_nvml_api() -> Option<NvmlApi> {
    None
}

fn probe_nvml_all() -> BTreeMap<u16, GpuMemoryReading> {
    static NVML: OnceLock<Option<NvmlApi>> = OnceLock::new();
    let Some(api) = NVML.get_or_init(load_nvml_api).as_ref() else {
        return BTreeMap::new();
    };
    let mut gpus = BTreeMap::new();
    for gpu_index in 0..=MAX_GPU_INDEX {
        let mut device: *mut c_void = std::ptr::null_mut();
        let mut memory = NvmlMemory {
            total: 0,
            free: 0,
            used: 0,
        };
        let ok = unsafe {
            (api.device_get_handle_by_index_v2)(c_uint::from(gpu_index), &mut device) == 0
                && !device.is_null()
                && (api.device_get_memory_info)(device, &mut memory) == 0
        };
        if !ok {
            break;
        }
        let total_mib = bytes_to_mib_floor(memory.total);
        let free_mib = bytes_to_mib_floor(memory.free).min(total_mib);
        gpus.insert(
            gpu_index,
            GpuMemoryReading {
                total_mib,
                free_mib: Some(free_mib),
                source: GpuVramSource::Nvml,
            },
        );
    }
    gpus
}

// ---------------------------------------------------------------------------
// Tier 3: Bounded child-kill nvidia-smi fallback
// ---------------------------------------------------------------------------

#[cfg(any(target_os = "linux", windows))]
static NVIDIA_SMI_NOT_FOUND: AtomicBool = AtomicBool::new(false);

#[cfg(any(target_os = "linux", windows))]
fn probe_nvidia_smi_all() -> BTreeMap<u16, GpuMemoryReading> {
    if NVIDIA_SMI_NOT_FOUND.load(Ordering::Relaxed) {
        return BTreeMap::new();
    }
    let mut child = match Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) => {
            if err.kind() == std::io::ErrorKind::NotFound {
                NVIDIA_SMI_NOT_FOUND.store(true, Ordering::Relaxed);
            }
            return BTreeMap::new();
        }
    };
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return BTreeMap::new();
    };
    let reader = match thread::Builder::new()
        .name("spatial-nvidia-smi-read".into())
        .spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout.take(NVIDIA_SMI_MAX_STDOUT).read_to_end(&mut buf);
            buf
        }) {
        Ok(handle) => handle,
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return BTreeMap::new();
        }
    };

    let deadline = Instant::now() + NVIDIA_SMI_TIMEOUT;
    let exited_ok = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return BTreeMap::new();
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return BTreeMap::new();
            }
        }
    };
    let Ok(bytes) = reader.join() else {
        return BTreeMap::new();
    };
    if !exited_ok {
        return BTreeMap::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    parse_nvidia_smi_csv_all(&text)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn probe_nvidia_smi_all() -> BTreeMap<u16, GpuMemoryReading> {
    BTreeMap::new()
}

/// Parses all GPU rows from `nvidia-smi --query-gpu=index,memory.total,memory.free --format=csv,noheader,nounits`.
pub(crate) fn parse_nvidia_smi_csv_all(csv: &str) -> BTreeMap<u16, GpuMemoryReading> {
    let mut gpus = BTreeMap::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut cols = trimmed.split(',').map(str::trim);
        let Some(idx) = cols.next().and_then(|v| v.parse::<u16>().ok()) else {
            continue;
        };
        if idx > MAX_GPU_INDEX {
            continue;
        }
        let Some(total_mib) = cols.next().and_then(|v| v.parse::<u32>().ok()) else {
            continue;
        };
        let free_mib = cols.next().and_then(|v| v.parse::<u32>().ok());
        gpus.insert(
            idx,
            GpuMemoryReading {
                total_mib,
                free_mib: free_mib.map(|f| f.min(total_mib)),
                source: GpuVramSource::NvidiaSmi,
            },
        );
    }
    gpus
}

/// Parses a single GPU row from `nvidia-smi --query-gpu=index,memory.total,memory.free --format=csv,noheader,nounits`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn parse_nvidia_smi_csv(csv: &str, gpu_index: u16) -> Option<GpuMemoryReading> {
    parse_nvidia_smi_csv_all(csv).remove(&gpu_index)
}

// ---------------------------------------------------------------------------
// Tier 4: Linux sysfs /sys/class/drm/card[0-9]*/device/mem_info_vram_*
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn probe_sysfs_gpus() -> BTreeMap<u16, GpuMemoryReading> {
    read_sysfs_gpus_in(Path::new("/sys/class/drm"))
}

#[cfg(not(target_os = "linux"))]
fn probe_sysfs_gpus() -> BTreeMap<u16, GpuMemoryReading> {
    BTreeMap::new()
}

/// Reads all discrete GPUs from a DRM sysfs root directory (strictly `card<digits>`).
pub(crate) fn read_sysfs_gpus_in(drm_root: &Path) -> BTreeMap<u16, GpuMemoryReading> {
    let Ok(entries) = std::fs::read_dir(drm_root) else {
        return BTreeMap::new();
    };
    let mut cards: Vec<(u32, u32, Option<u32>)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(digits) = name_str.strip_prefix("card") else {
            continue;
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(card_num) = digits.parse::<u32>() else {
            continue;
        };
        let device_dir = entry.path().join("device");
        let total_bytes = read_u64_file(&device_dir.join("mem_info_vram_total"))
            .or_else(|| read_u64_file(&device_dir.join("lmem_total_bytes")));
        let Some(total_bytes) = total_bytes.filter(|&b| b > 0) else {
            continue;
        };
        let used_bytes = read_u64_file(&device_dir.join("mem_info_vram_used"))
            .or_else(|| read_u64_file(&device_dir.join("lmem_used_bytes")));
        let total_mib = bytes_to_mib_floor(total_bytes);
        if total_mib == 0 {
            continue;
        }
        let free_mib = used_bytes
            .map(|used| bytes_to_mib_floor(total_bytes.saturating_sub(used)).min(total_mib));
        cards.push((total_mib, card_num, free_mib));
    }
    // Prefer discrete GPUs ordered by largest VRAM descending, then card number ascending.
    cards.sort_by_key(|&(total_mib, card_num, _)| (Reverse(total_mib), card_num));
    let mut gpus = BTreeMap::new();
    for (idx, (total_mib, _, free_mib)) in cards.into_iter().enumerate() {
        let Ok(gpu_index) = u16::try_from(idx) else {
            break;
        };
        if gpu_index > MAX_GPU_INDEX {
            break;
        }
        gpus.insert(
            gpu_index,
            GpuMemoryReading {
                total_mib,
                free_mib,
                source: GpuVramSource::Sysfs,
            },
        );
    }
    gpus
}

/// Reads a single discrete GPU VRAM entry from a DRM sysfs root directory.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn read_sysfs_gpu_in(drm_root: &Path, gpu_index: u16) -> Option<GpuMemoryReading> {
    read_sysfs_gpus_in(drm_root).remove(&gpu_index)
}

fn read_u64_file(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

// ---------------------------------------------------------------------------
// Tier 5: macOS sysctlbyname("hw.memsize") unified memory
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
fn read_macos_memsize_bytes() -> Option<u64> {
    let mut mem_bytes: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut mem_bytes as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && mem_bytes > 0).then_some(mem_bytes)
}

#[cfg(target_os = "macos")]
fn probe_macos_unified_all() -> BTreeMap<u16, GpuMemoryReading> {
    let mut gpus = BTreeMap::new();
    if let Some(mem_bytes) = read_macos_memsize_bytes() {
        let total_mib = u32::try_from((mem_bytes / MIB).saturating_mul(2) / 3).unwrap_or(u32::MAX);
        gpus.insert(
            0,
            GpuMemoryReading {
                total_mib,
                free_mib: None,
                source: GpuVramSource::UnifiedMemory,
            },
        );
    }
    gpus
}

#[cfg(not(target_os = "macos"))]
fn probe_macos_unified_all() -> BTreeMap<u16, GpuMemoryReading> {
    BTreeMap::new()
}

// ---------------------------------------------------------------------------
// System RAM detection
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn probe_system_ram() -> (Option<u32>, Option<u32>) {
    let Ok(contents) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    parse_proc_meminfo(&contents)
}

#[cfg(windows)]
fn probe_system_ram() -> (Option<u32>, Option<u32>) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return (None, None);
    }
    let total_mib = bytes_to_mib_floor(status.ullTotalPhys);
    let avail_mib = bytes_to_mib_floor(status.ullAvailPhys).min(total_mib);
    (Some(total_mib), Some(avail_mib))
}

#[cfg(target_os = "macos")]
fn probe_system_ram() -> (Option<u32>, Option<u32>) {
    let Some(mem_bytes) = read_macos_memsize_bytes() else {
        return (None, None);
    };
    (Some(bytes_to_mib_floor(mem_bytes)), None)
}

#[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
fn probe_system_ram() -> (Option<u32>, Option<u32>) {
    (None, None)
}

/// Parses Linux `/proc/meminfo` `MemTotal` and `MemAvailable` into MiB.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_proc_meminfo(contents: &str) -> (Option<u32>, Option<u32>) {
    let mut total_mib = None;
    let mut avail_mib = None;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kib) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                total_mib = Some(u32::try_from(kib / 1024).unwrap_or(u32::MAX));
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kib) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                avail_mib = Some(u32::try_from(kib / 1024).unwrap_or(u32::MAX));
            }
        }
    }
    (total_mib, avail_mib)
}

fn bytes_to_mib_floor(bytes: u64) -> u32 {
    u32::try_from(bytes / MIB).unwrap_or(u32::MAX)
}

pub(crate) fn bytes_to_mib_ceil(bytes: u64) -> u32 {
    u32::try_from(bytes.div_ceil(MIB)).unwrap_or(u32::MAX)
}

// ---------------------------------------------------------------------------
// Broker actions, RPC errors, and caller descriptors
// ---------------------------------------------------------------------------

/// JSON-RPC level validation or permission rejection from [`ResourceTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceRpcError {
    pub code: i64,
    pub message: String,
}

impl ResourceRpcError {
    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self {
            code: RpcError::INVALID_PARAMS,
            message: message.into(),
        }
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self {
            code: RpcError::INVALID_REQUEST,
            message: message.into(),
        }
    }

    pub fn permission_denied(message: impl Into<String>) -> Self {
        Self {
            code: RpcError::PERMISSION_DENIED,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for ResourceRpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RPC error {}: {}", self.code, self.message)
    }
}

impl std::error::Error for ResourceRpcError {}

/// Authenticated plugin caller context for `host.resource_acquire` / `host.resource_update`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcquireCaller {
    pub plugin_id: String,
    pub alias: String,
    pub worker_gen: u64,
    pub rpc_id: RpcId,
    pub can_gpu: bool,
    pub can_pause: bool,
    pub can_reclaim: bool,
}

/// Immediate outcome of `acquire_resource` or `update_resource`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcquireOutcome {
    /// Resolved immediately without waiting (granted, busy, exceeds_capacity, deadlock_avoided).
    Immediate(Box<ResourceAcquireResult>),
    /// Queued as a pending waiter; final reply will be emitted via [`BrokerAction::ReplyAcquire`].
    Pending,
}

impl AcquireOutcome {
    pub fn immediate(result: ResourceAcquireResult) -> Self {
        Self::Immediate(Box::new(result))
    }

    pub fn into_immediate(self) -> Option<ResourceAcquireResult> {
        match self {
            Self::Immediate(result) => Some(*result),
            Self::Pending => None,
        }
    }
}

/// Side-effect actions emitted by [`ResourceTable`] to be executed off-lock by the host supervisor.
#[derive(Debug, Clone, PartialEq)]
pub enum BrokerAction {
    ReplyAcquire {
        plugin_id: String,
        worker_gen: u64,
        rpc_id: RpcId,
        result: ResourceAcquireResult,
    },
    SendReclaim {
        plugin_id: String,
        worker_gen: u64,
        params: ResourceReclaimParams,
        timeout: Duration,
    },
    SendPause {
        plugin_id: String,
        worker_gen: u64,
        params: ResourcePauseParams,
        timeout: Duration,
    },
    SendResume {
        plugin_id: String,
        worker_gen: u64,
        params: ResourceResumeParams,
    },
    ResetPlugin {
        plugin_id: String,
        worker_gen: u64,
        reason: String,
    },
    SetHostYield {
        notice: PluginActivityNotice,
    },
    ClearHostYield,
}

/// Viewer VRAM and activity state synchronized from `Scheduler` into [`ResourceTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewerResourceState {
    pub accounted_vram_mib: u32,
    pub committed_vram_mib: Option<u32>,
    pub unyielded_budget_mib: u32,
    pub lend: bool,
    pub quiet: bool,
    pub connected: bool,
    pub detached_at: Option<Instant>,
}

impl Default for ViewerResourceState {
    fn default() -> Self {
        Self {
            accounted_vram_mib: DEFAULT_VIEWER_BUDGET_MIB,
            committed_vram_mib: None,
            unyielded_budget_mib: DEFAULT_VIEWER_BUDGET_MIB,
            lend: false,
            quiet: false,
            connected: true,
            detached_at: None,
        }
    }
}

/// Summary of an active implicit scheduler permit (for non-leased enricher/CPU work).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImplicitPermitUsage {
    pub task_id: String,
    pub plugin_id: Option<String>,
    pub gpu_index: u16,
    pub vram_mib: u32,
    pub ram_mib: u32,
    pub cpu_slots: u16,
    pub gpu_exclusive: bool,
}

/// View of a lease bound to a scheduler task for HUD enrichment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskLeaseView {
    pub lease_id: String,
    pub plugin_id: String,
    pub alias: String,
    pub label: Option<String>,
    pub task_id: Option<String>,
    pub session: Option<u64>,
    pub state: LeaseState,
    pub demand: ResourceDemand,
    pub retained_vram_mib: u32,
    pub retained_ram_mib: u32,
    pub priority: ResourcePriority,
    pub yieldable: bool,
    pub preempted_by: Option<String>,
    pub user_paused: bool,
}

/// Idle cached memory retained by a plugin after releasing an active lease.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdleCacheEntry {
    pub plugin_id: String,
    pub alias: String,
    pub worker_gen: u64,
    pub gpu_index: u16,
    pub retained_vram_mib: u32,
    pub retained_ram_mib: u32,
    pub reclaimable: bool,
    pub reclaim_in_flight: bool,
    pub reclaim_deadline: Option<Instant>,
    pub last_reclaim_urgent: bool,
    pub next_reclaim_at: Option<Instant>,
    pub next_urgent_reclaim_at: Option<Instant>,
    pub updated_at: Instant,
}

#[derive(Debug, Clone)]
struct LeaseRecord {
    lease_id: String,
    plugin_id: String,
    alias: String,
    worker_gen: u64,
    can_reclaim: bool,
    origin_rpc_id: Option<RpcId>,
    origin_cancel_until: Instant,
    demand: ResourceDemand,
    delta_phys_mib: u32,
    priority: ResourcePriority,
    resume_priority: ResourcePriority,
    yieldable: bool,
    label: Option<String>,
    task_id: Option<String>,
    session: Option<u64>,
    state: LeaseState,
    retained_vram_mib: u32,
    retained_ram_mib: u32,
    acquired_at: Instant,
    ttl: Duration,
    expires_at: Instant,
    max_expires_at: Option<Instant>,
    viewer_yielded: bool,
    pause_seq: Option<u64>,
    pause_deadline: Option<Instant>,
    pause_reset_emitted: bool,
    preempted_by: Option<String>,
    user_paused: bool,
    resume_due: Option<Instant>,
}

impl LeaseRecord {
    fn to_task_view(&self) -> TaskLeaseView {
        TaskLeaseView {
            lease_id: self.lease_id.clone(),
            plugin_id: self.plugin_id.clone(),
            alias: self.alias.clone(),
            label: self.label.clone(),
            task_id: self.task_id.clone(),
            session: self.session,
            state: self.state,
            demand: self.demand.clone(),
            retained_vram_mib: self.retained_vram_mib,
            retained_ram_mib: self.retained_ram_mib,
            priority: self.priority,
            yieldable: self.yieldable,
            preempted_by: self.preempted_by.clone(),
            user_paused: self.user_paused,
        }
    }
}

#[derive(Debug, Clone)]
struct WaiterRecord {
    arrival_seq: u64,
    caller: AcquireCaller,
    update_lease_id: Option<String>,
    demand: ResourceDemand,
    priority: ResourcePriority,
    yieldable: bool,
    label: Option<String>,
    task_id: Option<String>,
    session: Option<u64>,
    ttl: Duration,
    viewer_yield: ViewerYieldPolicy,
    deadline: Instant,
    reclaimed_plugins: BTreeMap<String, String>,
    preempted_plugins: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HostYieldState {
    seq: u64,
    evict_to_mib: u32,
    owner: String,
    acked: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct AdmissionFailure {
    gpu_conflict: bool,
    ram_conflict: bool,
    cpu_conflict: bool,
    viewer_busy: bool,
    excl_conflict: bool,
    vram_deficit_mib: u64,
    ram_deficit_mib: u64,
}

impl AdmissionFailure {
    fn is_ok(self) -> bool {
        !self.gpu_conflict
            && !self.ram_conflict
            && !self.cpu_conflict
            && !self.viewer_busy
            && !self.excl_conflict
    }
}

/// Core lease, idle-cache, viewer-VRAM, and 3-stage contention state machine.
pub struct ResourceTable {
    probe: ResourceProbe,
    cpu_workers: usize,
    effective_cpu_limit: usize,
    leases: BTreeMap<String, LeaseRecord>,
    idle_caches: BTreeMap<(String, u16), IdleCacheEntry>,
    waiters: VecDeque<WaiterRecord>,
    projected_used_mib: BTreeMap<u16, u64>,
    plugin_control_seq: BTreeMap<String, u64>,
    host_yield: Option<HostYieldState>,
    next_host_yield_seq: u64,
    next_lease_num: u64,
    next_wait_seq: u64,
    viewers: BTreeMap<u64, ViewerResourceState>,
    implicit_permits: Vec<ImplicitPermitUsage>,
    pending_actions: VecDeque<BrokerAction>,
}

impl ResourceTable {
    pub fn new(cpu_workers: usize, probe: ResourceProbe) -> Self {
        let cpu_workers = probe.config().cpu_limit.unwrap_or(cpu_workers).max(1);
        Self {
            probe,
            cpu_workers,
            effective_cpu_limit: cpu_workers,
            leases: BTreeMap::new(),
            idle_caches: BTreeMap::new(),
            waiters: VecDeque::new(),
            projected_used_mib: BTreeMap::new(),
            plugin_control_seq: BTreeMap::new(),
            host_yield: None,
            next_host_yield_seq: 0,
            next_lease_num: 0,
            next_wait_seq: 0,
            viewers: BTreeMap::new(),
            implicit_permits: Vec::new(),
            pending_actions: VecDeque::new(),
        }
    }

    pub fn probe(&self) -> &ResourceProbe {
        &self.probe
    }

    pub fn cpu_workers(&self) -> usize {
        self.cpu_workers
    }

    pub fn set_effective_cpu_limit(&mut self, limit: usize) {
        self.effective_cpu_limit = limit.max(1).min(self.cpu_workers);
    }

    fn replace_viewers(&mut self, viewers: BTreeMap<u64, ViewerResourceState>) {
        let prev_committed = self.viewer_committed_vram_mib(0);
        self.viewers = viewers;
        let next_committed = self.viewer_committed_vram_mib(0);
        let freed = prev_committed.saturating_sub(next_committed);
        if freed > 0 && self.projected_used_mib.contains_key(&0) {
            self.decrement_projected(0, freed);
        }
    }

    /// Updates viewer VRAM/activity state WITHOUT draining waiters or reconciling host yields.
    pub fn set_viewers(&mut self, viewers: BTreeMap<u64, ViewerResourceState>) {
        self.replace_viewers(viewers);
    }

    /// Updates viewer VRAM/activity state and re-runs waiter admission and host yield reconciliation.
    pub fn sync_viewers(&mut self, viewers: BTreeMap<u64, ViewerResourceState>, now: Instant) {
        self.replace_viewers(viewers);
        self.drain_waiters(now);
        self.reconcile_host_yield(now);
        self.update_probe_interest();
    }

    /// Returns true while a `"host:scheduler"` viewer GPU yield is currently active.
    pub fn is_host_yield_active(&self) -> bool {
        self.host_yield.is_some()
    }

    /// Returns total CPU slots currently held by active/pausing explicit leases (excluding implicit permits).
    pub fn active_explicit_cpu_slots(&self) -> usize {
        self.leases
            .values()
            .filter(|l| matches!(l.state, LeaseState::Active | LeaseState::Pausing))
            .fold(0usize, |acc, l| {
                acc.saturating_add(usize::from(l.demand.cpu_slots))
            })
    }

    pub fn set_implicit_permits(&mut self, permits: Vec<ImplicitPermitUsage>) {
        self.implicit_permits = permits;
    }

    pub fn drain_broker_actions(&mut self) -> Vec<BrokerAction> {
        self.pending_actions.drain(..).collect()
    }

    pub fn has_pending_actions(&self) -> bool {
        !self.pending_actions.is_empty()
    }

    pub fn lease_views(&self) -> Vec<TaskLeaseView> {
        self.leases
            .values()
            .map(LeaseRecord::to_task_view)
            .collect()
    }

    pub fn idle_caches(&self) -> &BTreeMap<(String, u16), IdleCacheEntry> {
        &self.idle_caches
    }

    /// True when an active explicit lease already covers `task_id` (or `plugin_id`) so
    /// an implicit scheduler permit should not double-charge resources.
    pub fn has_active_lease_for_task(&self, task_id: &str, plugin_id: Option<&str>) -> bool {
        self.leases.values().any(|lease| {
            lease.state == LeaseState::Active
                && (lease.task_id.as_deref() == Some(task_id)
                    || plugin_id.is_some_and(|pid| lease.plugin_id == pid))
        })
    }

    /// Returns the preemptor owner label if any lease bound to `task_id` is currently
    /// `Pausing` or `Paused` due to scheduler preemption.
    pub fn preempted_owner_for_task(&self, task_id: &str) -> Option<String> {
        self.leases.values().find_map(|lease| {
            (lease.task_id.as_deref() == Some(task_id)
                && matches!(lease.state, LeaseState::Pausing | LeaseState::Paused)
                && !lease.user_paused)
                .then(|| lease.preempted_by.clone())
                .flatten()
        })
    }

    /// Checks whether an implicit GPU permit with `demand` fits under current accounting.
    pub fn can_admit_implicit_gpu(&self, task_id: &str, demand: &ResourceDemand) -> bool {
        if !demand.uses_local_gpu() {
            return true;
        }
        if self.has_active_lease_for_task(task_id, None) {
            return true;
        }
        let snap = self.probe.snapshot();
        let gpu = demand.gpu_index;
        let total = self.total_vram_mib(&snap, gpu);
        if total == Some(0) {
            return false;
        }
        let active_gpu_other = self.active_local_gpu_leases(gpu, None, Some(task_id));
        if demand.gpu_exclusive && active_gpu_other.count > 0 {
            return false;
        }
        if active_gpu_other.any_exclusive {
            return false;
        }
        match total {
            None => {
                active_gpu_other.count == 0
                    && self.paused_retained_vram_mib(gpu, None) == 0
                    && self.idle_cache_vram_mib(gpu, None) == 0
            }
            Some(total_mib) => {
                let headroom = u64::from(self.gpu_headroom_mib(&snap, gpu));
                let viewer = self.viewer_accounted_vram_mib(gpu);
                let reserved = self.reserved_vram_mib(gpu, None, None, Some(task_id));
                headroom
                    .saturating_add(viewer)
                    .saturating_add(reserved)
                    .saturating_add(u64::from(demand.vram_mib))
                    <= u64::from(total_mib)
            }
        }
    }

    /// Handles a user `Pause` or `Cancel` from the Tasks HUD on a task bound to yieldable leases.
    pub fn user_pause_task(&mut self, task_id: &str, cancel: bool, now: Instant) {
        let mut by_plugin: BTreeMap<(String, u64), Vec<String>> = BTreeMap::new();
        let mut cancel_updates = Vec::new();
        for lease in self.leases.values_mut() {
            if lease.task_id.as_deref() != Some(task_id) {
                continue;
            }
            lease.user_paused = true;
            lease.resume_due = None;
            cancel_updates.push(lease.lease_id.clone());
            if lease.state == LeaseState::Active && lease.yieldable {
                by_plugin
                    .entry((lease.plugin_id.clone(), lease.worker_gen))
                    .or_default()
                    .push(lease.lease_id.clone());
            }
        }
        for lid in &cancel_updates {
            self.cancel_pending_updates_for_lease_with_reason(
                lid,
                if cancel {
                    "Lease cancelled by user while update was waiting"
                } else {
                    "Lease paused by user while update was waiting"
                },
            );
        }
        for ((plugin_id, worker_gen), lease_ids) in by_plugin {
            let seq = self.next_plugin_seq(&plugin_id);
            for lid in &lease_ids {
                if let Some(lease) = self.leases.get_mut(lid) {
                    lease.state = LeaseState::Pausing;
                    lease.pause_seq = Some(seq);
                    lease.pause_deadline = Some(now + PAUSE_DRAIN_TIMEOUT);
                    lease.pause_reset_emitted = false;
                }
            }
            let reason = if cancel {
                "Cancelled by user".to_owned()
            } else {
                "Paused by user".to_owned()
            };
            self.pending_actions.push_back(BrokerAction::SendPause {
                plugin_id,
                worker_gen,
                params: ResourcePauseParams {
                    seq,
                    lease_ids,
                    reason,
                    preempted_by: "user".to_owned(),
                    target_vram_mib: 0,
                    deadline_ms: DEFAULT_RESOURCE_PAUSE_DEADLINE_MS,
                },
                timeout: PAUSE_DRAIN_TIMEOUT,
            });
        }
    }

    /// Clears user pause/cancel on leases bound to `task_id` and optionally elevates resume
    /// priority to `Active` with `0 ms` cooldown on `RunNow`.
    pub fn user_resume_task(&mut self, task_id: &str, run_now: bool, now: Instant) -> bool {
        let mut changed = false;
        let mut unpaused_ids = Vec::new();
        for lease in self.leases.values_mut() {
            if lease.task_id.as_deref() != Some(task_id) {
                continue;
            }
            if lease.user_paused {
                lease.user_paused = false;
                changed = true;
                if lease.state == LeaseState::Paused {
                    unpaused_ids.push(lease.lease_id.clone());
                }
            }
            if run_now {
                if lease.resume_priority < ResourcePriority::Active {
                    lease.resume_priority = ResourcePriority::Active;
                }
                if lease.state == LeaseState::Paused {
                    lease.resume_due = Some(now);
                }
                changed = true;
            } else if lease.state == LeaseState::Paused && lease.preempted_by.is_none() {
                lease.resume_due = Some(now);
                changed = true;
            }
        }
        if changed {
            if !unpaused_ids.is_empty() {
                self.reconcile_unneeded_paused_leases(&unpaused_ids, now);
                for lid in &unpaused_ids {
                    let Some(lease) = self.leases.get(lid) else {
                        continue;
                    };
                    if lease.state != LeaseState::Paused
                        || lease.user_paused
                        || lease.resume_due.is_some()
                    {
                        continue;
                    }
                    let preemptor_still_active =
                        lease.preempted_by.as_deref().is_some_and(|owner| {
                            self.leases.values().any(|other| {
                                other.lease_id != lease.lease_id
                                    && matches!(
                                        other.state,
                                        LeaseState::Active | LeaseState::Pausing
                                    )
                                    && other.label.as_deref().unwrap_or(other.alias.as_str())
                                        == owner
                                    && demands_share_dimension(&other.demand, &lease.demand)
                            }) || self.waiters.iter().any(|w| {
                                w.label.as_deref().unwrap_or(w.caller.alias.as_str()) == owner
                                    && demands_share_dimension(&w.demand, &lease.demand)
                            })
                        });
                    if !preemptor_still_active {
                        if let Some(entry) = self.leases.get_mut(lid) {
                            entry.preempted_by = None;
                            entry.resume_due = Some(now);
                        }
                    }
                }
            }
            self.try_resume_paused_leases(now);
            self.reconcile_host_yield(now);
        }
        changed
    }

    /// Validates and attempts to acquire a dynamic resource lease.
    pub fn acquire(
        &mut self,
        caller: AcquireCaller,
        params: ResourceAcquireParams,
        now: Instant,
    ) -> Result<AcquireOutcome, ResourceRpcError> {
        self.validate_common_demand(&caller, &params.demand, params.viewer_yield)?;
        if params.yieldable && !caller.can_pause {
            return Err(ResourceRpcError::invalid_params(
                "yieldable lease requires resource_pause capability",
            ));
        }
        let label = sanitize_label(params.label)?;
        let task_id = validate_task_id(&caller.alias, params.task_id)?;

        // Check duplicate in-flight RPC ID from the same worker generation.
        if self.waiters.iter().any(|w| {
            w.caller.plugin_id == caller.plugin_id
                && w.caller.worker_gen == caller.worker_gen
                && w.caller.rpc_id == caller.rpc_id
        }) {
            return Err(ResourceRpcError::invalid_request(
                "duplicate in-flight resource request id",
            ));
        }

        // Enforce per-plugin and global lease caps (including pending non-update waiters).
        let plugin_leases = self.plugin_lease_and_waiter_count(&caller.plugin_id);
        let global_leases = self.global_lease_and_waiter_count();
        if plugin_leases >= MAX_LEASES_PER_PLUGIN || global_leases >= MAX_GLOBAL_LEASES {
            return Err(ResourceRpcError::invalid_request(
                "active resource lease limit reached",
            ));
        }

        let wait_timeout_ms = params.wait_timeout_ms.min(MAX_RESOURCE_WAIT_TIMEOUT_MS);
        let ttl = clamp_ttl(params.priority, params.ttl_ms);
        let snap = self.probe.snapshot();

        // Step 1: Pre-flight achievability check (no spurious pauses!).
        if let Some(reason) = self.check_achievable(
            &snap,
            &caller.plugin_id,
            None,
            &params.demand,
            params.priority,
            params.viewer_yield,
        ) {
            return Ok(AcquireOutcome::immediate(self.failed_result(
                ResourceAcquireStatus::ExceedsCapacity,
                &caller.plugin_id,
                params.demand.gpu_index,
                Some(reason),
            )));
        }

        // Fast-path immediate admission (only if no older/higher-priority waiter blocks the same dimensions,
        // and `viewer_yield == Always` does not require waiting for connected viewers to shrink first).
        let needs_forced_viewer_yield = params.viewer_yield == ViewerYieldPolicy::Always
            && params.demand.uses_local_gpu()
            && params.demand.gpu_index == 0
            && self
                .viewers
                .values()
                .any(|v| v.connected && v.accounted_vram_mib > MIN_VIEWER_YIELD_MIB);
        let can_bypass_waiters = !needs_forced_viewer_yield
            && !self.blocked_by_existing_waiters(&params.demand, params.priority, None);
        if can_bypass_waiters {
            let check = self.evaluate_admission(
                &snap,
                &caller.plugin_id,
                None,
                &params.demand,
                params.priority,
                task_id.as_deref(),
            );
            if check.is_ok() {
                let viewer_yielded = self.needs_viewer_yield_for_request(
                    &snap,
                    &caller.plugin_id,
                    None,
                    &params.demand,
                    params.viewer_yield,
                    task_id.as_deref(),
                );
                let result = self.grant_new_lease(
                    &snap,
                    caller,
                    params.demand,
                    params.priority,
                    params.yieldable,
                    label,
                    task_id,
                    params.session,
                    ttl,
                    viewer_yielded,
                    Vec::new(),
                    Vec::new(),
                    now,
                );
                self.reconcile_host_yield(now);
                self.update_probe_interest();
                return Ok(AcquireOutcome::immediate(result));
            }
        }

        if wait_timeout_ms == 0 {
            let reason = self.busy_reason(
                &snap,
                &caller.plugin_id,
                None,
                &params.demand,
                params.priority,
            );
            return Ok(AcquireOutcome::immediate(self.failed_result(
                ResourceAcquireStatus::Busy,
                &caller.plugin_id,
                params.demand.gpu_index,
                Some(reason),
            )));
        }

        // Enforce per-plugin and global waiter caps.
        let plugin_waiters = self
            .waiters
            .iter()
            .filter(|w| w.caller.plugin_id == caller.plugin_id)
            .count();
        if plugin_waiters >= MAX_WAITERS_PER_PLUGIN || self.waiters.len() >= MAX_GLOBAL_WAITERS {
            return Err(ResourceRpcError::invalid_request(
                "pending resource waiter limit reached",
            ));
        }

        // Wait-for cycle detection for AB-BA hold-and-wait deadlocks.
        if self.would_create_deadlock_cycle(
            &caller.plugin_id,
            &params.demand,
            params.priority,
            None,
        ) {
            return Ok(AcquireOutcome::immediate(self.failed_result(
                ResourceAcquireStatus::DeadlockAvoided,
                &caller.plugin_id,
                params.demand.gpu_index,
                Some("Would deadlock with peer resource lease holder".to_owned()),
            )));
        }

        self.next_wait_seq = self.next_wait_seq.saturating_add(1);
        let waiter = WaiterRecord {
            arrival_seq: self.next_wait_seq,
            caller,
            update_lease_id: None,
            demand: params.demand,
            priority: params.priority,
            yieldable: params.yieldable,
            label,
            task_id,
            session: params.session,
            ttl,
            viewer_yield: params.viewer_yield,
            deadline: now + Duration::from_millis(wait_timeout_ms),
            reclaimed_plugins: BTreeMap::new(),
            preempted_plugins: BTreeMap::new(),
        };
        self.waiters.push_back(waiter);
        self.drain_waiters(now);
        self.reconcile_host_yield(now);
        self.update_probe_interest();
        Ok(AcquireOutcome::Pending)
    }

    /// Validates and updates an existing active lease (shrinking immediately; growing with
    /// atomic rollback on failure and frozen `gpu_index`).
    pub fn update(
        &mut self,
        caller: AcquireCaller,
        params: ResourceUpdateParams,
        now: Instant,
    ) -> Result<AcquireOutcome, ResourceRpcError> {
        self.validate_common_demand(&caller, &params.demand, params.viewer_yield)?;
        let new_label = sanitize_label(params.label)?;

        let existing = self.leases.get(&params.lease_id).ok_or_else(|| {
            ResourceRpcError::permission_denied("unknown or unowned resource lease")
        })?;
        if existing.plugin_id != caller.plugin_id || existing.worker_gen != caller.worker_gen {
            return Err(ResourceRpcError::permission_denied(
                "unknown or unowned resource lease",
            ));
        }
        if existing.demand.gpu_index != params.demand.gpu_index
            || existing.demand.device != params.demand.device
        {
            return Err(ResourceRpcError::invalid_params(
                "cannot change gpu_index or device on resource_update",
            ));
        }
        if self
            .waiters
            .iter()
            .any(|w| w.update_lease_id.as_deref() == Some(params.lease_id.as_str()))
        {
            return Err(ResourceRpcError::invalid_request(
                "another resource_update is already pending for this lease",
            ));
        }
        if self.waiters.iter().any(|w| {
            w.caller.plugin_id == caller.plugin_id
                && w.caller.worker_gen == caller.worker_gen
                && w.caller.rpc_id == caller.rpc_id
        }) {
            return Err(ResourceRpcError::invalid_request(
                "duplicate in-flight resource request id",
            ));
        }
        if existing.state != LeaseState::Active {
            return Ok(AcquireOutcome::immediate(self.failed_result(
                ResourceAcquireStatus::Busy,
                &caller.plugin_id,
                params.demand.gpu_index,
                Some("Lease is currently paused".to_owned()),
            )));
        }

        let old_demand = existing.demand.clone();
        let priority = existing.priority;
        let yieldable = existing.yieldable;
        let task_id = existing.task_id.clone();
        let session = existing.session;
        let ttl = clamp_ttl(priority, params.ttl_ms);
        let wait_timeout_ms = params.wait_timeout_ms.min(MAX_RESOURCE_WAIT_TIMEOUT_MS);

        let is_shrink_or_equal = params.demand.vram_mib <= old_demand.vram_mib
            && params.demand.ram_mib <= old_demand.ram_mib
            && params.demand.cpu_slots <= old_demand.cpu_slots
            && (!params.demand.gpu_exclusive || old_demand.gpu_exclusive);

        let snap = self.probe.snapshot();
        if is_shrink_or_equal {
            let result = self.apply_lease_update(
                &snap,
                &caller.plugin_id,
                &params.lease_id,
                params.demand,
                new_label,
                ttl,
                false,
                Vec::new(),
                Vec::new(),
                now,
            );
            self.reconcile_host_yield(now);
            self.drain_waiters(now);
            self.arm_paused_resumes(now);
            self.try_resume_paused_leases(now);
            self.reconcile_host_yield(now);
            self.update_probe_interest();
            return Ok(AcquireOutcome::immediate(result));
        }

        // Grow path: Step 1 achievability check excluding this lease's old reservation.
        if let Some(reason) = self.check_achievable(
            &snap,
            &caller.plugin_id,
            Some(&params.lease_id),
            &params.demand,
            priority,
            params.viewer_yield,
        ) {
            return Ok(AcquireOutcome::immediate(self.failed_result(
                ResourceAcquireStatus::ExceedsCapacity,
                &caller.plugin_id,
                params.demand.gpu_index,
                Some(reason),
            )));
        }

        let needs_forced_viewer_yield = params.viewer_yield == ViewerYieldPolicy::Always
            && params.demand.uses_local_gpu()
            && params.demand.gpu_index == 0
            && self
                .viewers
                .values()
                .any(|v| v.connected && v.accounted_vram_mib > MIN_VIEWER_YIELD_MIB);
        let can_bypass = !needs_forced_viewer_yield
            && !self.blocked_by_existing_waiters(&params.demand, priority, Some(&params.lease_id));
        if can_bypass {
            let check = self.evaluate_admission(
                &snap,
                &caller.plugin_id,
                Some(&params.lease_id),
                &params.demand,
                priority,
                task_id.as_deref(),
            );
            if check.is_ok() {
                let viewer_yielded = self.needs_viewer_yield_for_request(
                    &snap,
                    &caller.plugin_id,
                    Some(&params.lease_id),
                    &params.demand,
                    params.viewer_yield,
                    task_id.as_deref(),
                );
                let result = self.apply_lease_update(
                    &snap,
                    &caller.plugin_id,
                    &params.lease_id,
                    params.demand,
                    new_label,
                    ttl,
                    viewer_yielded,
                    Vec::new(),
                    Vec::new(),
                    now,
                );
                self.reconcile_host_yield(now);
                self.update_probe_interest();
                return Ok(AcquireOutcome::immediate(result));
            }
        }

        if wait_timeout_ms == 0 {
            let reason = self.busy_reason(
                &snap,
                &caller.plugin_id,
                Some(&params.lease_id),
                &params.demand,
                priority,
            );
            return Ok(AcquireOutcome::immediate(self.failed_result(
                ResourceAcquireStatus::Busy,
                &caller.plugin_id,
                params.demand.gpu_index,
                Some(reason),
            )));
        }

        let plugin_waiters = self
            .waiters
            .iter()
            .filter(|w| w.caller.plugin_id == caller.plugin_id)
            .count();
        if plugin_waiters >= MAX_WAITERS_PER_PLUGIN || self.waiters.len() >= MAX_GLOBAL_WAITERS {
            return Err(ResourceRpcError::invalid_request(
                "pending resource waiter limit reached",
            ));
        }

        if self.would_create_deadlock_cycle(
            &caller.plugin_id,
            &params.demand,
            priority,
            Some(&params.lease_id),
        ) {
            return Ok(AcquireOutcome::immediate(self.failed_result(
                ResourceAcquireStatus::DeadlockAvoided,
                &caller.plugin_id,
                params.demand.gpu_index,
                Some("Would deadlock with peer resource lease holder".to_owned()),
            )));
        }

        self.next_wait_seq = self.next_wait_seq.saturating_add(1);
        self.waiters.push_back(WaiterRecord {
            arrival_seq: self.next_wait_seq,
            caller,
            update_lease_id: Some(params.lease_id),
            demand: params.demand,
            priority,
            yieldable,
            label: new_label,
            task_id,
            session,
            ttl,
            viewer_yield: params.viewer_yield,
            deadline: now + Duration::from_millis(wait_timeout_ms),
            reclaimed_plugins: BTreeMap::new(),
            preempted_plugins: BTreeMap::new(),
        });
        self.drain_waiters(now);
        self.reconcile_host_yield(now);
        self.update_probe_interest();
        Ok(AcquireOutcome::Pending)
    }

    /// Renews an active or paused lease owned by `(plugin_id, worker_gen)`.
    pub fn renew(
        &mut self,
        plugin_id: &str,
        worker_gen: u64,
        params: ResourceRenewParams,
        now: Instant,
    ) -> ResourceRenewResult {
        let Some(lease) = self.leases.get_mut(&params.lease_id) else {
            return ResourceRenewResult {
                ok: false,
                expires_in_ms: 0,
                state: LeaseState::Expired,
            };
        };
        if lease.plugin_id != plugin_id || lease.worker_gen != worker_gen {
            return ResourceRenewResult {
                ok: false,
                expires_in_ms: 0,
                state: LeaseState::Expired,
            };
        }
        lease.origin_rpc_id = None;
        let ttl = clamp_ttl(lease.priority, params.ttl_ms);
        lease.ttl = ttl;
        if lease.state == LeaseState::Active {
            let mut next_exp = now + ttl;
            if let Some(max_exp) = lease.max_expires_at {
                if now >= max_exp {
                    return ResourceRenewResult {
                        ok: false,
                        expires_in_ms: 0,
                        state: LeaseState::Expired,
                    };
                }
                next_exp = next_exp.min(max_exp);
            }
            lease.expires_at = next_exp;
            let remaining = next_exp.saturating_duration_since(now).as_millis() as u64;
            ResourceRenewResult {
                ok: true,
                expires_in_ms: remaining,
                state: LeaseState::Active,
            }
        } else {
            // Host-paused leases have TTL suspended; renew acknowledges current state cleanly.
            ResourceRenewResult {
                ok: true,
                expires_in_ms: ttl.as_millis() as u64,
                state: lease.state,
            }
        }
    }

    /// Releases a lease (idempotently) or directly updates/clears an idle cache entry when
    /// `params.lease_id` is `None`.
    pub fn release(
        &mut self,
        plugin_id: &str,
        alias: &str,
        worker_gen: u64,
        can_reclaim: bool,
        params: ResourceReleaseParams,
        now: Instant,
    ) -> ResourceReleaseResult {
        if let Some(lease_id) = params.lease_id {
            let owned = self
                .leases
                .get(&lease_id)
                .is_some_and(|l| l.plugin_id == plugin_id && l.worker_gen == worker_gen);
            if !owned {
                return ResourceReleaseResult { released: false };
            }
            let lease = self.leases.remove(&lease_id).unwrap();
            self.cancel_pending_updates_for_lease(&lease_id);
            let gpu = lease.demand.gpu_index;
            if lease.demand.uses_local_gpu() {
                let prev_vram = match lease.state {
                    LeaseState::Paused => lease.retained_vram_mib,
                    _ => lease.demand.vram_mib,
                };
                let retained = params.retained_vram_mib;
                let freed = prev_vram.saturating_sub(retained);
                self.decrement_projected(gpu, u64::from(freed.min(lease.delta_phys_mib)));
                if !self.has_active_or_pausing_local_gpu_leases(gpu) {
                    self.projected_used_mib.remove(&gpu);
                }
            }
            let retain_vram = if lease.demand.device == ResourceDevice::LocalGpu {
                params.retained_vram_mib
            } else {
                0
            };
            let retain_ram = params.retained_ram_mib;
            if retain_vram > 0 || retain_ram > 0 {
                let entry = self
                    .idle_caches
                    .entry((plugin_id.to_owned(), gpu))
                    .or_insert_with(|| IdleCacheEntry {
                        plugin_id: plugin_id.to_owned(),
                        alias: lease.alias.clone(),
                        worker_gen,
                        gpu_index: gpu,
                        retained_vram_mib: 0,
                        retained_ram_mib: 0,
                        reclaimable: lease.can_reclaim || can_reclaim,
                        reclaim_in_flight: false,
                        reclaim_deadline: None,
                        last_reclaim_urgent: false,
                        next_reclaim_at: None,
                        next_urgent_reclaim_at: None,
                        updated_at: now,
                    });
                entry.alias = lease.alias;
                entry.worker_gen = worker_gen;
                entry.retained_vram_mib = entry.retained_vram_mib.max(retain_vram);
                entry.retained_ram_mib = entry.retained_ram_mib.max(retain_ram);
                entry.reclaimable = lease.can_reclaim || can_reclaim;
                entry.reclaim_in_flight = false;
                entry.reclaim_deadline = None;
                entry.last_reclaim_urgent = false;
                entry.next_reclaim_at = None;
                entry.next_urgent_reclaim_at = None;
                entry.updated_at = now;
            }
            self.reconcile_host_yield(now);
            self.drain_waiters(now);
            self.arm_paused_resumes(now);
            self.try_resume_paused_leases(now);
            self.reconcile_host_yield(now);
            self.update_probe_interest();
            return ResourceReleaseResult { released: true };
        }

        // `lease_id == None`: direct idle-cache update/clear.
        if params.gpu_index > MAX_GPU_INDEX {
            return ResourceReleaseResult { released: false };
        }
        let key = (plugin_id.to_owned(), params.gpu_index);
        if params.retained_vram_mib == 0 && params.retained_ram_mib == 0 {
            let Some(removed) = self.idle_caches.remove(&key) else {
                return ResourceReleaseResult { released: false };
            };
            self.decrement_projected(params.gpu_index, u64::from(removed.retained_vram_mib));
            self.reconcile_host_yield(now);
            self.drain_waiters(now);
            self.arm_paused_resumes(now);
            self.try_resume_paused_leases(now);
            self.reconcile_host_yield(now);
            self.update_probe_interest();
            return ResourceReleaseResult { released: true };
        }
        let entry = self
            .idle_caches
            .entry(key)
            .or_insert_with(|| IdleCacheEntry {
                plugin_id: plugin_id.to_owned(),
                alias: alias.to_owned(),
                worker_gen,
                gpu_index: params.gpu_index,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                reclaimable: can_reclaim,
                reclaim_in_flight: false,
                reclaim_deadline: None,
                last_reclaim_urgent: false,
                next_reclaim_at: None,
                next_urgent_reclaim_at: None,
                updated_at: now,
            });
        let freed = entry
            .retained_vram_mib
            .saturating_sub(params.retained_vram_mib);
        entry.worker_gen = worker_gen;
        entry.retained_vram_mib = params.retained_vram_mib;
        entry.retained_ram_mib = params.retained_ram_mib;
        entry.reclaimable = can_reclaim;
        entry.reclaim_in_flight = false;
        entry.reclaim_deadline = None;
        entry.updated_at = now;
        if freed > 0 {
            self.decrement_projected(params.gpu_index, u64::from(freed));
        }
        self.reconcile_host_yield(now);
        self.drain_waiters(now);
        self.arm_paused_resumes(now);
        self.try_resume_paused_leases(now);
        self.reconcile_host_yield(now);
        self.update_probe_interest();
        ResourceReleaseResult { released: true }
    }

    /// Dry-run admission query and live capacity snapshot.
    pub fn query(
        &self,
        caller_plugin_id: Option<&str>,
        params: ResourceQueryParams,
        now: Instant,
    ) -> Result<ResourceQueryResult, ResourceRpcError> {
        if params.demand.gpu_index > MAX_GPU_INDEX {
            return Err(ResourceRpcError::invalid_params("gpu_index must be < 64"));
        }
        if params.demand.already_resident_vram_mib > params.demand.vram_mib {
            return Err(ResourceRpcError::invalid_params(
                "already_resident_vram_mib cannot exceed vram_mib",
            ));
        }
        let snap = self.probe.snapshot();
        let budget = self.snapshot_with(&snap, params.demand.gpu_index, caller_plugin_id);
        let caller_key = caller_plugin_id.unwrap_or("");
        if params.demand.is_zero() {
            return Ok(ResourceQueryResult {
                snapshot: budget,
                admit_now: true,
                admit_with_reclaim: true,
                admit_with_preemption: true,
                admit_with_viewer_yield: true,
                would_reclaim: Vec::new(),
                would_preempt: Vec::new(),
                reason: None,
            });
        }

        let check_now = self.evaluate_admission(
            &snap,
            caller_key,
            None,
            &params.demand,
            params.priority,
            None,
        );
        if check_now.is_ok() {
            return Ok(ResourceQueryResult {
                snapshot: budget,
                admit_now: true,
                admit_with_reclaim: true,
                admit_with_preemption: true,
                admit_with_viewer_yield: true,
                would_reclaim: Vec::new(),
                would_preempt: Vec::new(),
                reason: None,
            });
        }

        // Simulate Stage 1 (idle cache reclaim), Stage 2 (lower-priority yieldable pause),
        // and Stage 3 (viewer yield) without mutating state.
        let gpu = params.demand.gpu_index;
        let urgent = params.priority >= ResourcePriority::Active;
        let reclaim_candidates =
            self.select_reclaim_candidates(caller_key, &params.demand, check_now, urgent, now);
        let would_reclaim: Vec<String> = reclaim_candidates
            .iter()
            .map(|c| redact_peer_plugin_id(&c.plugin_id, &c.alias, caller_plugin_id))
            .collect();
        let reclaimed_vram: u64 = reclaim_candidates
            .iter()
            .filter(|c| c.gpu_index == gpu)
            .map(|c| u64::from(c.retained_vram_mib))
            .sum();
        let reclaimed_ram: u64 = reclaim_candidates
            .iter()
            .map(|c| u64::from(c.retained_ram_mib))
            .sum();

        let admit_with_reclaim = self.hypothetical_fits(
            &snap,
            caller_key,
            &params.demand,
            params.priority,
            reclaimed_vram,
            reclaimed_ram,
            0,
            false,
            0,
        );

        let pause_victims = if admit_with_reclaim {
            Vec::new()
        } else {
            self.select_pause_victims(caller_key, &params.demand, params.priority, check_now)
        };
        let would_preempt: Vec<String> = pause_victims
            .iter()
            .map(|v| redact_peer_plugin_id(&v.plugin_id, &v.alias, caller_plugin_id))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let paused_vram: u64 = pause_victims
            .iter()
            .filter(|v| v.demand.uses_local_gpu() && v.demand.gpu_index == gpu)
            .map(|v| u64::from(v.demand.vram_mib))
            .sum();
        let paused_ram: u64 = pause_victims
            .iter()
            .map(|v| u64::from(v.demand.ram_mib))
            .sum();
        let paused_cpu: u64 = pause_victims
            .iter()
            .map(|v| u64::from(v.demand.cpu_slots))
            .sum();
        let cleared_all_active_gpu = !pause_victims.is_empty()
            && self
                .leases
                .values()
                .filter(|l| {
                    matches!(l.state, LeaseState::Active | LeaseState::Pausing)
                        && l.demand.uses_local_gpu()
                        && l.demand.gpu_index == gpu
                })
                .all(|l| pause_victims.iter().any(|v| v.lease_id == l.lease_id));

        let admit_with_preemption = admit_with_reclaim
            || self.hypothetical_fits(
                &snap,
                caller_key,
                &params.demand,
                params.priority,
                reclaimed_vram.saturating_add(paused_vram),
                reclaimed_ram.saturating_add(paused_ram),
                paused_cpu,
                cleared_all_active_gpu,
                0,
            );

        let viewer_reclaimable = if gpu == 0 {
            self.viewer_accounted_vram_mib(0)
        } else {
            0
        };
        let admit_with_viewer_yield = admit_with_preemption
            || self.hypothetical_fits(
                &snap,
                caller_key,
                &params.demand,
                params.priority,
                reclaimed_vram.saturating_add(paused_vram),
                reclaimed_ram.saturating_add(paused_ram),
                paused_cpu,
                cleared_all_active_gpu,
                viewer_reclaimable,
            );

        let reason = if admit_with_viewer_yield {
            Some(self.busy_reason(&snap, caller_key, None, &params.demand, params.priority))
        } else {
            self.check_achievable(
                &snap,
                caller_key,
                None,
                &params.demand,
                params.priority,
                ViewerYieldPolicy::IfNeeded,
            )
            .or_else(|| {
                Some(self.busy_reason(&snap, caller_key, None, &params.demand, params.priority))
            })
        };

        Ok(ResourceQueryResult {
            snapshot: budget,
            admit_now: false,
            admit_with_reclaim,
            admit_with_preemption,
            admit_with_viewer_yield,
            would_reclaim,
            would_preempt,
            reason,
        })
    }

    /// Handles `plugin.resource_reclaim` completion for an idle cache victim.
    pub fn complete_reclaim(
        &mut self,
        plugin_id: &str,
        worker_gen: u64,
        gpu_index: u16,
        result: ResourceReclaimResult,
        now: Instant,
    ) {
        let key = (plugin_id.to_owned(), gpu_index);
        let Some(entry) = self.idle_caches.get_mut(&key) else {
            return;
        };
        if entry.worker_gen != worker_gen {
            return;
        }
        let prev_vram = entry.retained_vram_mib;
        let prev_ram = entry.retained_ram_mib;
        let alias = entry.alias.clone();
        let was_urgent = entry.last_reclaim_urgent;
        entry.reclaim_in_flight = false;
        entry.reclaim_deadline = None;
        entry.retained_vram_mib = result.retained_vram_mib;
        entry.retained_ram_mib = result.retained_ram_mib;
        entry.updated_at = now;
        if let Some(retry_ms) = result.retry_after_ms {
            let due = now + Duration::from_millis(retry_ms);
            entry.next_reclaim_at = Some(due);
            if was_urgent {
                entry.next_urgent_reclaim_at = Some(due);
            }
        } else {
            entry.next_reclaim_at = None;
            entry.next_urgent_reclaim_at = None;
        }
        let remove_entry = entry.retained_vram_mib == 0 && entry.retained_ram_mib == 0;
        let released_vram = prev_vram
            .saturating_sub(result.retained_vram_mib)
            .max(result.released_vram_mib);
        let released_ram = prev_ram.saturating_sub(result.retained_ram_mib);
        if released_vram > 0 || released_ram > 0 {
            for waiter in &mut self.waiters {
                let gpu_match = released_vram > 0
                    && waiter.demand.uses_local_gpu()
                    && waiter.demand.gpu_index == gpu_index;
                let ram_match = released_ram > 0 && waiter.demand.ram_mib > 0;
                if gpu_match || ram_match {
                    waiter
                        .reclaimed_plugins
                        .insert(plugin_id.to_owned(), alias.clone());
                }
            }
            if released_vram > 0 {
                self.decrement_projected(gpu_index, u64::from(released_vram));
            }
        }
        if remove_entry {
            self.idle_caches.remove(&key);
        }
        self.drain_waiters(now);
        self.try_resume_paused_leases(now);
        self.reconcile_host_yield(now);
        self.update_probe_interest();
    }

    /// Handles `plugin.resource_pause` completion for a yieldable victim.
    pub fn complete_pause(
        &mut self,
        plugin_id: &str,
        worker_gen: u64,
        seq: u64,
        result: ResourcePauseResult,
        now: Instant,
    ) {
        let matching_ids: Vec<String> = self
            .leases
            .values()
            .filter(|l| {
                l.plugin_id == plugin_id
                    && l.worker_gen == worker_gen
                    && l.state == LeaseState::Pausing
                    && l.pause_seq == Some(seq)
            })
            .map(|l| l.lease_id.clone())
            .collect();
        if matching_ids.is_empty() {
            return;
        }

        if result.paused {
            let mut remaining_ret_vram = result.retained_vram_mib;
            let mut remaining_ret_ram = result.retained_ram_mib;
            let mut freed_by_gpu: BTreeMap<u16, u64> = BTreeMap::new();
            let mut paused_demands: Vec<ResourceDemand> = Vec::new();
            let mut paused_alias: Option<String> = None;
            for lid in &matching_ids {
                self.cancel_pending_updates_for_lease_with_reason(
                    lid,
                    "Lease paused while update was waiting",
                );
                if let Some(lease) = self.leases.get_mut(lid) {
                    if paused_alias.is_none() {
                        paused_alias = Some(lease.alias.clone());
                    }
                    paused_demands.push(lease.demand.clone());
                    let ret_vram = remaining_ret_vram.min(lease.demand.vram_mib);
                    remaining_ret_vram = remaining_ret_vram.saturating_sub(ret_vram);
                    let ret_ram = remaining_ret_ram.min(lease.demand.ram_mib);
                    remaining_ret_ram = remaining_ret_ram.saturating_sub(ret_ram);
                    let freed_vram = lease.demand.vram_mib.saturating_sub(ret_vram);
                    if lease.demand.uses_local_gpu() && freed_vram > 0 {
                        let dec = freed_vram.min(lease.delta_phys_mib);
                        lease.delta_phys_mib = lease.delta_phys_mib.saturating_sub(dec);
                        *freed_by_gpu.entry(lease.demand.gpu_index).or_default() += u64::from(dec);
                    }
                    lease.state = LeaseState::Paused;
                    lease.retained_vram_mib = ret_vram;
                    lease.retained_ram_mib = ret_ram;
                    lease.pause_deadline = None;
                    lease.pause_reset_emitted = false;
                }
            }
            for (gpu, freed) in freed_by_gpu {
                self.decrement_projected(gpu, freed);
                if !self.has_active_or_pausing_local_gpu_leases(gpu) {
                    self.projected_used_mib.remove(&gpu);
                }
            }
            let alias = paused_alias.unwrap_or_else(|| plugin_id.to_owned());
            for waiter in &mut self.waiters {
                if paused_demands
                    .iter()
                    .any(|paused_demand| demands_share_dimension(&waiter.demand, paused_demand))
                {
                    waiter
                        .preempted_plugins
                        .insert(plugin_id.to_owned(), alias.clone());
                }
            }
            self.drain_waiters(now);
            // If the triggering waiter already died/cancelled before pause completed,
            // resume immediately when no conflict remains.
            self.reconcile_unneeded_paused_leases(&matching_ids, now);
            self.reconcile_host_yield(now);
            self.update_probe_interest();
        } else {
            // Victim declined preemption (`{ paused: false }`): keep FULL VRAM reserved so
            // we never double-allocate, mark non-yieldable to prevent pause loops, and retry waiters.
            for lid in &matching_ids {
                if let Some(lease) = self.leases.get_mut(lid) {
                    lease.state = LeaseState::Active;
                    lease.yieldable = false;
                    lease.pause_deadline = None;
                    lease.pause_reset_emitted = false;
                    lease.preempted_by = None;
                    lease.resume_due = None;
                }
            }
            self.drain_waiters(now);
            self.reconcile_host_yield(now);
            self.update_probe_interest();
        }
    }

    /// Escalates a transport/RPC failure on `plugin.resource_pause` to immediate worker reset.
    pub fn fail_pause(&mut self, plugin_id: &str, worker_gen: u64, seq: u64, reason: String) {
        let mut emit_reset = false;
        for lease in self.leases.values_mut() {
            if lease.plugin_id == plugin_id
                && lease.worker_gen == worker_gen
                && lease.state == LeaseState::Pausing
                && lease.pause_seq == Some(seq)
                && !lease.pause_reset_emitted
            {
                lease.pause_reset_emitted = true;
                emit_reset = true;
            }
        }
        if emit_reset {
            self.pending_actions.push_back(BrokerAction::ResetPlugin {
                plugin_id: plugin_id.to_owned(),
                worker_gen,
                reason,
            });
        }
    }

    /// Notification that all connected viewers acknowledged `"host:scheduler"` yield `seq`.
    pub fn on_host_yield_ack(&mut self, seq: u64, now: Instant) {
        if let Some(host_yield) = &mut self.host_yield {
            if host_yield.seq == seq {
                host_yield.acked = true;
            }
        }
        self.drain_waiters(now);
        self.reconcile_host_yield(now);
    }

    /// Cancels a pending waiter (or race-granted lease within `ORIGIN_CANCEL_WINDOW`)
    /// strictly scoped by `(plugin_id, worker_gen, rpc_id)`.
    pub fn cancel_waiter(
        &mut self,
        plugin_id: &str,
        worker_gen: u64,
        rpc_id: &RpcId,
        now: Instant,
    ) -> bool {
        if let Some(pos) = self.waiters.iter().position(|w| {
            w.caller.plugin_id == plugin_id
                && w.caller.worker_gen == worker_gen
                && &w.caller.rpc_id == rpc_id
        }) {
            let waiter = self.waiters.remove(pos).unwrap();
            let result = self.failed_result(
                ResourceAcquireStatus::Cancelled,
                &waiter.caller.plugin_id,
                waiter.demand.gpu_index,
                Some("Resource request cancelled".to_owned()),
            );
            self.pending_actions.push_back(BrokerAction::ReplyAcquire {
                plugin_id: waiter.caller.plugin_id,
                worker_gen: waiter.caller.worker_gen,
                rpc_id: waiter.caller.rpc_id,
                result,
            });
            self.drain_waiters(now);
            self.arm_paused_resumes_immediately_if_uncontested(now);
            self.reconcile_host_yield(now);
            self.update_probe_interest();
            return true;
        }

        // Race-free cancel-vs-grant: if a cancel arrives right after grant, release the lease.
        let race_lease_id = self.leases.values().find_map(|l| {
            (l.plugin_id == plugin_id
                && l.worker_gen == worker_gen
                && l.origin_rpc_id.as_ref() == Some(rpc_id)
                && now <= l.origin_cancel_until)
                .then(|| l.lease_id.clone())
        });
        if let Some(lease_id) = race_lease_id {
            let _ = self.release(
                plugin_id,
                "",
                worker_gen,
                false,
                ResourceReleaseParams {
                    lease_id: Some(lease_id),
                    retained_vram_mib: 0,
                    retained_ram_mib: 0,
                    gpu_index: 0,
                },
                now,
            );
            return true;
        }
        false
    }

    /// Purges all leases, waiters, and idle caches owned by `(plugin_id, worker_gen)` on
    /// crash, restart, disable, or uninstall.
    pub fn evict_plugin(&mut self, plugin_id: &str, worker_gen: u64, now: Instant) {
        let mut freed_by_gpu: BTreeMap<u16, u64> = BTreeMap::new();
        self.leases.retain(|_, lease| {
            if lease.plugin_id == plugin_id && lease.worker_gen == worker_gen {
                if lease.demand.uses_local_gpu() {
                    *freed_by_gpu.entry(lease.demand.gpu_index).or_default() +=
                        u64::from(lease.delta_phys_mib);
                }
                false
            } else {
                true
            }
        });
        self.idle_caches.retain(|_, entry| {
            if entry.plugin_id == plugin_id && entry.worker_gen == worker_gen {
                if entry.retained_vram_mib > 0 {
                    *freed_by_gpu.entry(entry.gpu_index).or_default() +=
                        u64::from(entry.retained_vram_mib);
                }
                false
            } else {
                true
            }
        });
        self.waiters
            .retain(|w| !(w.caller.plugin_id == plugin_id && w.caller.worker_gen == worker_gen));
        for (gpu, freed) in freed_by_gpu {
            self.decrement_projected(gpu, freed);
            if !self.has_active_or_pausing_local_gpu_leases(gpu) {
                self.projected_used_mib.remove(&gpu);
            }
        }
        self.drain_waiters(now);
        self.arm_paused_resumes(now);
        self.try_resume_paused_leases(now);
        self.reconcile_host_yield(now);
        self.update_probe_interest();
    }

    /// Cancels pending waiters scoped to `session` without prematurely dropping active
    /// leases whose GPU kernels may still be executing.
    pub fn remove_session_waiters(&mut self, session: u64, now: Instant) {
        let mut cancelled = Vec::new();
        self.waiters.retain(|w| {
            if w.session == Some(session) {
                cancelled.push(w.clone());
                false
            } else {
                true
            }
        });
        for waiter in cancelled {
            let result = self.failed_result(
                ResourceAcquireStatus::Cancelled,
                &waiter.caller.plugin_id,
                waiter.demand.gpu_index,
                Some("Session closed".to_owned()),
            );
            self.pending_actions.push_back(BrokerAction::ReplyAcquire {
                plugin_id: waiter.caller.plugin_id,
                worker_gen: waiter.caller.worker_gen,
                rpc_id: waiter.caller.rpc_id,
                result,
            });
        }
        // Detach HUD session scope on active leases so they stay accounted until released/expired.
        for lease in self.leases.values_mut() {
            if lease.session == Some(session) {
                lease.session = None;
            }
        }
        self.drain_waiters(now);
        self.arm_paused_resumes(now);
        self.reconcile_host_yield(now);
        self.update_probe_interest();
    }

    /// Periodic sweep for pause timeouts, reclaim timeouts, active TTL expiry, waiter
    /// deadlines, reconnect grace expiry, and post-cooldown paused-lease resumes.
    pub fn expire_and_tick(&mut self, now: Instant) {
        let mut changed = false;

        // 1. Escalate Pausing leases past PAUSE_DRAIN_TIMEOUT (8 s) -> ResetPlugin.
        let mut timed_out_plugins: BTreeMap<(String, u64), ()> = BTreeMap::new();
        for lease in self.leases.values_mut() {
            if lease.state == LeaseState::Pausing
                && !lease.pause_reset_emitted
                && lease.pause_deadline.is_some_and(|d| now >= d)
            {
                lease.pause_reset_emitted = true;
                timed_out_plugins.insert((lease.plugin_id.clone(), lease.worker_gen), ());
            }
        }
        for (plugin_id, worker_gen) in timed_out_plugins.into_keys() {
            self.pending_actions.push_back(BrokerAction::ResetPlugin {
                plugin_id,
                worker_gen,
                reason: "Plugin failed to pause GPU resources within deadline".to_owned(),
            });
        }

        // 2. Clear timed-out in-flight idle-cache reclaims with cooldown.
        for entry in self.idle_caches.values_mut() {
            if entry.reclaim_in_flight && entry.reclaim_deadline.is_some_and(|d| now >= d) {
                entry.reclaim_in_flight = false;
                entry.reclaim_deadline = None;
                let due = now + RECLAIM_TIMEOUT_COOLDOWN;
                entry.next_reclaim_at = Some(due);
                if entry.last_reclaim_urgent {
                    entry.next_urgent_reclaim_at = Some(due);
                }
                changed = true;
            }
        }

        // 3. Reap expired ACTIVE leases (Paused/Pausing leases have TTL suspended!).
        let expired_ids: Vec<String> = self
            .leases
            .values()
            .filter(|l| {
                l.state == LeaseState::Active
                    && (now >= l.expires_at || l.max_expires_at.is_some_and(|max| now >= max))
            })
            .map(|l| l.lease_id.clone())
            .collect();
        for lid in expired_ids {
            if let Some(lease) = self.leases.remove(&lid) {
                self.cancel_pending_updates_for_lease(&lid);
                if lease.demand.uses_local_gpu() {
                    let gpu = lease.demand.gpu_index;
                    self.decrement_projected(gpu, u64::from(lease.delta_phys_mib));
                    if !self.has_active_or_pausing_local_gpu_leases(gpu) {
                        self.projected_used_mib.remove(&gpu);
                    }
                }
                changed = true;
            }
        }

        // 4. Expire timed-out waiters.
        let mut timed_out_waiters = Vec::new();
        self.waiters.retain(|w| {
            if now >= w.deadline {
                timed_out_waiters.push(w.clone());
                false
            } else {
                true
            }
        });
        for waiter in timed_out_waiters {
            let snap = self.probe.snapshot();
            let reason = self.busy_reason(
                &snap,
                &waiter.caller.plugin_id,
                waiter.update_lease_id.as_deref(),
                &waiter.demand,
                waiter.priority,
            );
            let result = self.failed_result(
                ResourceAcquireStatus::TimedOut,
                &waiter.caller.plugin_id,
                waiter.demand.gpu_index,
                Some(reason),
            );
            self.pending_actions.push_back(BrokerAction::ReplyAcquire {
                plugin_id: waiter.caller.plugin_id,
                worker_gen: waiter.caller.worker_gen,
                rpc_id: waiter.caller.rpc_id,
                result,
            });
            changed = true;
        }

        // 5. Reap disconnected viewers whose reconnect grace window elapsed.
        let before_viewers = self.viewers.len();
        let prev_viewer_committed = self.viewer_committed_vram_mib(0);
        self.viewers.retain(|_, v| {
            v.connected
                || v.detached_at
                    .is_none_or(|dt| now.saturating_duration_since(dt) < VIEWER_RECONNECT_GRACE)
        });
        if self.viewers.len() != before_viewers {
            let next_viewer_committed = self.viewer_committed_vram_mib(0);
            let freed = prev_viewer_committed.saturating_sub(next_viewer_committed);
            if freed > 0 && self.projected_used_mib.contains_key(&0) {
                self.decrement_projected(0, freed);
            }
            changed = true;
        }

        // 6. Check if any idle-cache cooldown expired while waiters are queued.
        let cooldown_elapsed = !self.waiters.is_empty()
            && self.idle_caches.values().any(|c| {
                c.next_reclaim_at.is_some_and(|due| now >= due)
                    || c.next_urgent_reclaim_at.is_some_and(|due| now >= due)
            });
        if cooldown_elapsed {
            for entry in self.idle_caches.values_mut() {
                if entry.next_reclaim_at.is_some_and(|due| now >= due) {
                    entry.next_reclaim_at = None;
                }
                if entry.next_urgent_reclaim_at.is_some_and(|due| now >= due) {
                    entry.next_urgent_reclaim_at = None;
                }
            }
            changed = true;
        }

        if changed || !self.waiters.is_empty() {
            self.drain_waiters(now);
        }
        if changed {
            self.arm_paused_resumes(now);
        }
        self.try_resume_paused_leases(now);
        self.reconcile_host_yield(now);
        self.update_probe_interest();
    }

    /// Deterministic accounting-only summary for `TaskSummary::resources` (zero 500 ms probe churn!).
    pub fn resource_summary(&self) -> Option<ResourceSummary> {
        let snap = self.probe.snapshot();
        let gpu_reading = snap.gpus.get(&0);
        if !self.probe.is_configured()
            && gpu_reading.is_none()
            && snap.ram_total_mib.is_none()
            && self.leases.is_empty()
            && self.idle_caches.is_empty()
        {
            return None;
        }
        let gpu_vram_total_mib = gpu_reading.map(|r| r.total_mib);
        let gpu_vram_source = gpu_reading
            .map_or(GpuVramSource::Unknown, |r| r.source)
            .as_str()
            .to_owned();
        let gpu_headroom_mib = self.gpu_headroom_mib(&snap, 0);
        let viewer_vram_mib = u32::try_from(self.viewer_accounted_vram_mib(0)).unwrap_or(u32::MAX);
        let plugins_vram_u64 = self.reserved_vram_mib(0, None, None, None);
        let plugins_vram_mib = u32::try_from(plugins_vram_u64).unwrap_or(u32::MAX);
        let available_vram_mib = gpu_vram_total_mib.map_or(0, |total| {
            let avail = u64::from(total)
                .saturating_sub(u64::from(gpu_headroom_mib))
                .saturating_sub(u64::from(viewer_vram_mib))
                .saturating_sub(plugins_vram_u64);
            u32::try_from(avail).unwrap_or(u32::MAX)
        });
        let parallel_gpu_tasks = self.active_local_gpu_leases(0, None, None).count as u32;
        let plugins_ram_mib = u32::try_from(self.reserved_ram_mib(None, None)).unwrap_or(u32::MAX);

        Some(ResourceSummary {
            gpu_vram_total_mib,
            gpu_vram_source,
            gpu_headroom_mib,
            viewer_vram_mib,
            plugins_vram_mib,
            available_vram_mib,
            parallel_gpu_tasks,
            ram_total_mib: snap.ram_total_mib,
            plugins_ram_mib,
        })
    }

    /// Full point-in-time snapshot for `GET /resources` (`caller_plugin_id == None`) or
    /// plugin-facing `host.resource_query` / `host.resource_acquire` (with peer redaction).
    pub fn snapshot(
        &self,
        gpu_index: u16,
        caller_plugin_id: Option<&str>,
    ) -> ResourceBudgetSnapshot {
        let snap = self.probe.snapshot();
        self.snapshot_with(&snap, gpu_index, caller_plugin_id)
    }

    fn snapshot_with(
        &self,
        snap: &HardwareSnapshot,
        gpu_index: u16,
        caller_plugin_id: Option<&str>,
    ) -> ResourceBudgetSnapshot {
        let gpu_reading = snap.gpus.get(&gpu_index);
        let gpu_vram_total_mib = gpu_reading.map(|r| r.total_mib);
        let gpu_vram_source = gpu_reading.map_or(GpuVramSource::Unknown, |r| r.source);
        let driver_free_vram_mib = if gpu_vram_source == GpuVramSource::Override {
            None
        } else {
            gpu_reading.and_then(|r| r.free_mib)
        };
        let gpu_headroom_mib = self.gpu_headroom_mib(snap, gpu_index);
        let viewer_vram_u64 = self.viewer_accounted_vram_mib(gpu_index);
        let viewer_vram_mib = u32::try_from(viewer_vram_u64).unwrap_or(u32::MAX);
        let reserved_vram_u64 = self.reserved_vram_mib(gpu_index, None, None, None);
        let reserved_vram_mib = u32::try_from(reserved_vram_u64).unwrap_or(u32::MAX);
        let accounting_avail = gpu_vram_total_mib.map_or(0, |total| {
            u64::from(total)
                .saturating_sub(u64::from(gpu_headroom_mib))
                .saturating_sub(viewer_vram_u64)
                .saturating_sub(reserved_vram_u64)
        });
        let available_vram_u64 = match (gpu_vram_total_mib, driver_free_vram_mib) {
            (Some(total), Some(free)) if gpu_vram_source != GpuVramSource::Override => {
                let u_driver = u64::from(total).saturating_sub(u64::from(free));
                let used = u_driver.max(
                    self.projected_used_mib
                        .get(&gpu_index)
                        .copied()
                        .unwrap_or(0),
                );
                let v_growth = self.viewer_growth_vram_mib(gpu_index);
                let h_live = u64::from(gpu_headroom_mib.min(LIVE_FRAGMENTATION_HEADROOM_MIB));
                let phys_avail = u64::from(total)
                    .saturating_sub(used)
                    .saturating_sub(v_growth)
                    .saturating_sub(h_live);
                accounting_avail.min(phys_avail)
            }
            _ => accounting_avail,
        };

        let ram_total_mib = snap.ram_total_mib;
        let ram_headroom_mib = self
            .probe
            .config()
            .effective_ram_headroom_mib(ram_total_mib);
        let reserved_ram_u64 = self.reserved_ram_mib(None, None);
        let reserved_ram_mib = u32::try_from(reserved_ram_u64).unwrap_or(u32::MAX);
        let available_ram_mib = ram_total_mib.map(|total| {
            let avail = u64::from(total)
                .saturating_sub(u64::from(ram_headroom_mib))
                .saturating_sub(reserved_ram_u64);
            u32::try_from(avail).unwrap_or(u32::MAX)
        });
        let reserved_cpu_u64 = self.active_cpu_slots(None);
        let reserved_cpu_slots = u16::try_from(reserved_cpu_u64).unwrap_or(u16::MAX);
        let cpu_limit = u16::try_from(self.effective_cpu_limit).unwrap_or(u16::MAX);

        let active_leases = self
            .leases
            .values()
            .map(|lease| {
                let owned_by_caller =
                    caller_plugin_id.is_none_or(|caller| caller == lease.plugin_id);
                ActiveLeaseSummary {
                    lease_id: owned_by_caller.then(|| lease.lease_id.clone()),
                    plugin_id: redact_peer_plugin_id(
                        &lease.plugin_id,
                        &lease.alias,
                        caller_plugin_id,
                    ),
                    alias: lease.alias.clone(),
                    label: lease.label.clone(),
                    priority: lease.priority,
                    state: lease.state,
                    vram_mib: if lease.demand.uses_local_gpu() {
                        lease.demand.vram_mib
                    } else {
                        0
                    },
                    retained_vram_mib: lease.retained_vram_mib,
                    ram_mib: lease.demand.ram_mib,
                    cpu_slots: lease.demand.cpu_slots,
                    gpu_exclusive: lease.demand.uses_local_gpu() && lease.demand.gpu_exclusive,
                    gpu_index: lease.demand.gpu_index,
                    yieldable: lease.yieldable,
                }
            })
            .collect();

        let retained_caches = self
            .idle_caches
            .values()
            .filter(|c| c.retained_vram_mib > 0 || c.retained_ram_mib > 0)
            .map(|c| RetainedCacheSummary {
                plugin_id: redact_peer_plugin_id(&c.plugin_id, &c.alias, caller_plugin_id),
                alias: c.alias.clone(),
                gpu_index: c.gpu_index,
                retained_vram_mib: c.retained_vram_mib,
                retained_ram_mib: c.retained_ram_mib,
                reclaimable: c.reclaimable,
            })
            .collect();

        ResourceBudgetSnapshot {
            gpu_vram_total_mib,
            gpu_vram_source,
            driver_free_vram_mib,
            gpu_headroom_mib,
            viewer_vram_mib,
            reserved_vram_mib,
            available_vram_mib: u32::try_from(available_vram_u64).unwrap_or(u32::MAX),
            ram_total_mib,
            ram_headroom_mib,
            reserved_ram_mib,
            available_ram_mib,
            cpu_limit,
            reserved_cpu_slots,
            active_leases,
            retained_caches,
        }
    }

    // -----------------------------------------------------------------------
    // Internal accounting & admission predicates
    // -----------------------------------------------------------------------

    fn validate_common_demand(
        &self,
        caller: &AcquireCaller,
        demand: &ResourceDemand,
        viewer_yield: ViewerYieldPolicy,
    ) -> Result<(), ResourceRpcError> {
        if demand.is_zero() {
            return Err(ResourceRpcError::invalid_params(
                "resource demand must request at least one resource",
            ));
        }
        if demand.gpu_index > MAX_GPU_INDEX {
            return Err(ResourceRpcError::invalid_params("gpu_index must be < 64"));
        }
        if demand.already_resident_vram_mib > demand.vram_mib {
            return Err(ResourceRpcError::invalid_params(
                "already_resident_vram_mib cannot exceed vram_mib",
            ));
        }
        if demand.uses_local_gpu() && !caller.can_gpu {
            return Err(ResourceRpcError::permission_denied(
                "access denied: gpu permission required",
            ));
        }
        if viewer_yield == ViewerYieldPolicy::Always && !caller.can_gpu {
            return Err(ResourceRpcError::permission_denied(
                "access denied: gpu permission required for viewer_yield = always",
            ));
        }
        Ok(())
    }

    fn total_vram_mib(&self, snap: &HardwareSnapshot, gpu_index: u16) -> Option<u32> {
        snap.gpus.get(&gpu_index).map(|r| r.total_mib)
    }

    fn gpu_headroom_mib(&self, snap: &HardwareSnapshot, gpu_index: u16) -> u32 {
        self.probe
            .config()
            .effective_gpu_headroom_mib(self.total_vram_mib(snap, gpu_index))
    }

    fn viewer_accounted_vram_mib(&self, gpu_index: u16) -> u64 {
        if gpu_index != 0 {
            return 0;
        }
        self.viewers.values().fold(0u64, |acc, v| {
            acc.saturating_add(u64::from(v.accounted_vram_mib))
        })
    }

    fn viewer_committed_vram_mib(&self, gpu_index: u16) -> u64 {
        if gpu_index != 0 {
            return 0;
        }
        self.viewers.values().fold(0u64, |acc, v| {
            let committed = v.committed_vram_mib.unwrap_or(v.accounted_vram_mib);
            acc.saturating_add(u64::from(committed))
        })
    }

    fn viewer_unyielded_vram_mib(&self, gpu_index: u16) -> u64 {
        if gpu_index != 0 {
            return 0;
        }
        self.viewers
            .values()
            .filter(|v| v.connected)
            .fold(0u64, |acc, v| {
                acc.saturating_add(u64::from(v.unyielded_budget_mib))
            })
    }

    fn viewer_growth_vram_mib(&self, gpu_index: u16) -> u64 {
        if gpu_index != 0 {
            return 0;
        }
        self.viewers.values().fold(0u64, |acc, v| {
            let committed = v.committed_vram_mib.unwrap_or(v.accounted_vram_mib);
            acc.saturating_add(u64::from(v.accounted_vram_mib.saturating_sub(committed)))
        })
    }

    fn own_idle_cache_vram_mib(&self, plugin_id: &str, gpu_index: u16) -> u64 {
        self.idle_caches
            .get(&(plugin_id.to_owned(), gpu_index))
            .map_or(0, |c| u64::from(c.retained_vram_mib))
    }

    fn own_idle_cache_ram_mib(&self, plugin_id: &str) -> u64 {
        self.idle_caches
            .values()
            .filter(|c| c.plugin_id == plugin_id)
            .fold(0u64, |acc, c| {
                acc.saturating_add(u64::from(c.retained_ram_mib))
            })
    }

    fn active_local_gpu_leases(
        &self,
        gpu_index: u16,
        exclude_lease_id: Option<&str>,
        exclude_implicit_task_id: Option<&str>,
    ) -> ActiveGpuCount {
        let mut count = 0usize;
        let mut any_exclusive = false;
        for lease in self.leases.values() {
            if exclude_lease_id == Some(lease.lease_id.as_str()) {
                continue;
            }
            if matches!(lease.state, LeaseState::Active | LeaseState::Pausing)
                && lease.demand.uses_local_gpu()
                && lease.demand.gpu_index == gpu_index
            {
                count += 1;
                any_exclusive |= lease.demand.gpu_exclusive;
            }
        }
        for permit in &self.implicit_permits {
            if exclude_implicit_task_id == Some(permit.task_id.as_str()) {
                continue;
            }
            if permit.gpu_index == gpu_index
                && (permit.vram_mib > 0 || permit.gpu_exclusive)
                && !self.has_active_lease_for_task(&permit.task_id, permit.plugin_id.as_deref())
            {
                count += 1;
                any_exclusive |= permit.gpu_exclusive;
            }
        }
        ActiveGpuCount {
            count,
            any_exclusive,
        }
    }

    fn has_active_or_pausing_local_gpu_leases(&self, gpu_index: u16) -> bool {
        self.leases.values().any(|l| {
            matches!(l.state, LeaseState::Active | LeaseState::Pausing)
                && l.demand.uses_local_gpu()
                && l.demand.gpu_index == gpu_index
        })
    }

    fn paused_retained_vram_mib(&self, gpu_index: u16, exclude_plugin: Option<&str>) -> u64 {
        self.leases
            .values()
            .filter(|l| {
                l.state == LeaseState::Paused
                    && l.demand.uses_local_gpu()
                    && l.demand.gpu_index == gpu_index
                    && exclude_plugin.is_none_or(|p| l.plugin_id != p)
            })
            .fold(0u64, |acc, l| {
                acc.saturating_add(u64::from(l.retained_vram_mib))
            })
    }

    fn idle_cache_vram_mib(&self, gpu_index: u16, exclude_plugin: Option<&str>) -> u64 {
        self.idle_caches
            .values()
            .filter(|c| c.gpu_index == gpu_index && exclude_plugin.is_none_or(|p| c.plugin_id != p))
            .fold(0u64, |acc, c| {
                acc.saturating_add(u64::from(c.retained_vram_mib))
            })
    }

    fn reserved_vram_mib(
        &self,
        gpu_index: u16,
        exclude_lease_id: Option<&str>,
        exclude_idle_plugin: Option<&str>,
        exclude_implicit_task_id: Option<&str>,
    ) -> u64 {
        let mut total = 0u64;
        for lease in self.leases.values() {
            if exclude_lease_id == Some(lease.lease_id.as_str()) {
                continue;
            }
            if !lease.demand.uses_local_gpu() || lease.demand.gpu_index != gpu_index {
                continue;
            }
            match lease.state {
                LeaseState::Active | LeaseState::Pausing => {
                    total = total.saturating_add(u64::from(lease.demand.vram_mib));
                }
                LeaseState::Paused => {
                    total = total.saturating_add(u64::from(lease.retained_vram_mib));
                }
                LeaseState::Faulted | LeaseState::Expired => {
                    total = total.saturating_add(u64::from(lease.demand.vram_mib));
                }
            }
        }
        for cache in self.idle_caches.values() {
            if cache.gpu_index != gpu_index {
                continue;
            }
            if exclude_idle_plugin == Some(cache.plugin_id.as_str()) {
                continue;
            }
            total = total.saturating_add(u64::from(cache.retained_vram_mib));
        }
        for permit in &self.implicit_permits {
            if exclude_implicit_task_id == Some(permit.task_id.as_str()) {
                continue;
            }
            if permit.gpu_index == gpu_index
                && permit.vram_mib > 0
                && !self.has_active_lease_for_task(&permit.task_id, permit.plugin_id.as_deref())
            {
                total = total.saturating_add(u64::from(permit.vram_mib));
            }
        }
        total
    }

    fn reserved_ram_mib(
        &self,
        exclude_lease_id: Option<&str>,
        exclude_idle_plugin: Option<&str>,
    ) -> u64 {
        let mut total = 0u64;
        for lease in self.leases.values() {
            if exclude_lease_id == Some(lease.lease_id.as_str()) {
                continue;
            }
            match lease.state {
                LeaseState::Active | LeaseState::Pausing | LeaseState::Faulted => {
                    total = total.saturating_add(u64::from(lease.demand.ram_mib));
                }
                LeaseState::Paused => {
                    total = total.saturating_add(u64::from(lease.retained_ram_mib));
                }
                LeaseState::Expired => {}
            }
        }
        for cache in self.idle_caches.values() {
            if exclude_idle_plugin == Some(cache.plugin_id.as_str()) {
                continue;
            }
            total = total.saturating_add(u64::from(cache.retained_ram_mib));
        }
        for permit in &self.implicit_permits {
            if permit.ram_mib > 0
                && !self.has_active_lease_for_task(&permit.task_id, permit.plugin_id.as_deref())
            {
                total = total.saturating_add(u64::from(permit.ram_mib));
            }
        }
        total
    }

    fn active_cpu_slots(&self, exclude_lease_id: Option<&str>) -> u64 {
        let lease_slots = self
            .leases
            .values()
            .filter(|l| {
                exclude_lease_id != Some(l.lease_id.as_str())
                    && matches!(l.state, LeaseState::Active | LeaseState::Pausing)
            })
            .fold(0u64, |acc, l| {
                acc.saturating_add(u64::from(l.demand.cpu_slots))
            });
        let permit_slots = self
            .implicit_permits
            .iter()
            .filter(|p| {
                p.cpu_slots > 0
                    && !self.has_active_lease_for_task(&p.task_id, p.plugin_id.as_deref())
            })
            .fold(0u64, |acc, p| acc.saturating_add(u64::from(p.cpu_slots)));
        lease_slots.saturating_add(permit_slots)
    }

    fn active_interactive_cpu_slots(&self, exclude_lease_id: Option<&str>) -> u64 {
        self.leases
            .values()
            .filter(|l| {
                exclude_lease_id != Some(l.lease_id.as_str())
                    && l.priority == ResourcePriority::Interactive
                    && matches!(l.state, LeaseState::Active | LeaseState::Pausing)
            })
            .fold(0u64, |acc, l| {
                acc.saturating_add(u64::from(l.demand.cpu_slots))
            })
    }

    fn caller_held_vram_mib(
        &self,
        plugin_id: &str,
        gpu_index: u16,
        exclude_lease_id: Option<&str>,
    ) -> u64 {
        self.leases
            .values()
            .filter(|l| {
                l.plugin_id == plugin_id
                    && exclude_lease_id != Some(l.lease_id.as_str())
                    && l.demand.uses_local_gpu()
                    && l.demand.gpu_index == gpu_index
            })
            .fold(0u64, |acc, l| {
                let used = match l.state {
                    LeaseState::Paused => l.retained_vram_mib,
                    _ => l.demand.vram_mib,
                };
                acc.saturating_add(u64::from(used))
            })
    }

    fn caller_held_ram_mib(&self, plugin_id: &str, exclude_lease_id: Option<&str>) -> u64 {
        self.leases
            .values()
            .filter(|l| l.plugin_id == plugin_id && exclude_lease_id != Some(l.lease_id.as_str()))
            .fold(0u64, |acc, l| {
                let used = match l.state {
                    LeaseState::Paused => l.retained_ram_mib,
                    _ => l.demand.ram_mib,
                };
                acc.saturating_add(u64::from(used))
            })
    }

    fn caller_held_cpu_slots(&self, plugin_id: &str, exclude_lease_id: Option<&str>) -> u64 {
        self.leases
            .values()
            .filter(|l| {
                l.plugin_id == plugin_id
                    && exclude_lease_id != Some(l.lease_id.as_str())
                    && matches!(l.state, LeaseState::Active | LeaseState::Pausing)
            })
            .fold(0u64, |acc, l| {
                acc.saturating_add(u64::from(l.demand.cpu_slots))
            })
    }

    fn plugin_lease_and_waiter_count(&self, plugin_id: &str) -> usize {
        let active_leases = self
            .leases
            .values()
            .filter(|l| l.plugin_id == plugin_id)
            .count();
        let pending_acquires = self
            .waiters
            .iter()
            .filter(|w| w.update_lease_id.is_none() && w.caller.plugin_id == plugin_id)
            .count();
        active_leases.saturating_add(pending_acquires)
    }

    fn global_lease_and_waiter_count(&self) -> usize {
        let pending_acquires = self
            .waiters
            .iter()
            .filter(|w| w.update_lease_id.is_none())
            .count();
        self.leases.len().saturating_add(pending_acquires)
    }

    fn active_lease_vram_mib(&self, gpu_index: u16) -> u64 {
        let mut total = 0u64;
        for lease in self.leases.values() {
            if !lease.demand.uses_local_gpu() || lease.demand.gpu_index != gpu_index {
                continue;
            }
            match lease.state {
                LeaseState::Active
                | LeaseState::Pausing
                | LeaseState::Faulted
                | LeaseState::Expired => {
                    total = total.saturating_add(u64::from(lease.demand.vram_mib));
                }
                LeaseState::Paused => {
                    total = total.saturating_add(u64::from(lease.retained_vram_mib));
                }
            }
        }
        for permit in &self.implicit_permits {
            if permit.gpu_index == gpu_index
                && permit.vram_mib > 0
                && !self.has_active_lease_for_task(&permit.task_id, permit.plugin_id.as_deref())
            {
                total = total.saturating_add(u64::from(permit.vram_mib));
            }
        }
        total
    }

    fn delta_phys_mib(
        &self,
        plugin_id: &str,
        update_lease_id: Option<&str>,
        demand: &ResourceDemand,
    ) -> u64 {
        if !demand.uses_local_gpu() {
            return 0;
        }
        let own_idle = self.own_idle_cache_vram_mib(plugin_id, demand.gpu_index);
        if let Some(lease) = update_lease_id.and_then(|lid| self.leases.get(lid)) {
            if lease.state == LeaseState::Paused {
                let resident = u64::from(lease.retained_vram_mib).max(own_idle);
                return u64::from(demand.vram_mib).saturating_sub(resident);
            }
            let resident = u64::from(demand.already_resident_vram_mib)
                .max(own_idle)
                .max(u64::from(lease.demand.vram_mib));
            return u64::from(demand.vram_mib).saturating_sub(resident);
        }
        let resident = u64::from(demand.already_resident_vram_mib).max(own_idle);
        u64::from(demand.vram_mib).saturating_sub(resident)
    }

    /// Step 1 achievability check: compares against total usable capacity minus caller's own
    /// other held leases, allowing same-priority queuing while rejecting impossible demands.
    fn check_achievable(
        &self,
        snap: &HardwareSnapshot,
        plugin_id: &str,
        update_lease_id: Option<&str>,
        demand: &ResourceDemand,
        priority: ResourcePriority,
        viewer_yield: ViewerYieldPolicy,
    ) -> Option<String> {
        // CPU achievability
        if demand.cpu_slots > 0 {
            let max_cpu = if priority == ResourcePriority::Interactive {
                (self.cpu_workers as u64).max(u64::from(MAX_INTERACTIVE_CPU_SLOTS))
            } else {
                self.cpu_workers as u64
            };
            let caller_cpu = self.caller_held_cpu_slots(plugin_id, update_lease_id);
            if caller_cpu.saturating_add(u64::from(demand.cpu_slots)) > max_cpu {
                return Some(format!(
                    "Requested {} CPU slot(s) exceeds host CPU capacity ({max_cpu})",
                    demand.cpu_slots
                ));
            }
        }

        // RAM achievability
        if demand.ram_mib > 0 {
            if let Some(total_ram) = snap.ram_total_mib {
                if total_ram == 0 {
                    return Some("Host RAM admission is disabled (0 MiB)".to_owned());
                }
                let headroom = u64::from(
                    self.probe
                        .config()
                        .effective_ram_headroom_mib(Some(total_ram)),
                );
                let caller_ram = self.caller_held_ram_mib(plugin_id, update_lease_id);
                let own_idle_ram = self.own_idle_cache_ram_mib(plugin_id);
                let needed_ram = u64::from(demand.ram_mib).max(own_idle_ram);
                if headroom
                    .saturating_add(caller_ram)
                    .saturating_add(needed_ram)
                    > u64::from(total_ram)
                {
                    return Some(format!(
                        "Requested {} MiB RAM exceeds usable host RAM ({} MiB total, {} MiB headroom)",
                        demand.ram_mib, total_ram, headroom
                    ));
                }
            }
        }

        // Local GPU achievability
        if !demand.uses_local_gpu() {
            return None;
        }
        let gpu = demand.gpu_index;
        // Self-exclusivity check: caller cannot hold another active lease on `gpu` while
        // requesting exclusive (or vice versa).
        let caller_other_gpu = self.leases.values().any(|l| {
            l.plugin_id == plugin_id
                && update_lease_id != Some(l.lease_id.as_str())
                && matches!(l.state, LeaseState::Active | LeaseState::Pausing)
                && l.demand.uses_local_gpu()
                && l.demand.gpu_index == gpu
                && (demand.gpu_exclusive || l.demand.gpu_exclusive)
        });
        if caller_other_gpu {
            return Some("Caller already holds a conflicting GPU lease on this device".to_owned());
        }

        let Some(total_mib) = self.total_vram_mib(snap, gpu) else {
            // Unknown VRAM mode: reject only if caller already holds another active GPU lease on `gpu`.
            let caller_holds_any = self.leases.values().any(|l| {
                l.plugin_id == plugin_id
                    && update_lease_id != Some(l.lease_id.as_str())
                    && matches!(l.state, LeaseState::Active | LeaseState::Pausing)
                    && l.demand.uses_local_gpu()
                    && l.demand.gpu_index == gpu
            });
            if caller_holds_any {
                return Some(
                    "Caller already holds an active GPU lease in serial unknown-VRAM mode"
                        .to_owned(),
                );
            }
            return None;
        };

        if total_mib == 0 {
            return Some("Local GPU admission is disabled (0 MiB VRAM)".to_owned());
        }

        let headroom = u64::from(self.gpu_headroom_mib(snap, gpu));
        let min_viewer = if viewer_yield == ViewerYieldPolicy::Never {
            self.viewer_accounted_vram_mib(gpu)
        } else {
            0
        };
        let caller_vram = self.caller_held_vram_mib(plugin_id, gpu, update_lease_id);
        let own_idle = self.own_idle_cache_vram_mib(plugin_id, gpu);
        let req_accounting = u64::from(demand.vram_mib).max(own_idle);

        if headroom
            .saturating_add(min_viewer)
            .saturating_add(caller_vram)
            .saturating_add(req_accounting)
            > u64::from(total_mib)
        {
            return Some(format!(
                "Requested {} MiB VRAM exceeds maximum achievable GPU budget ({} MiB total, {} MiB headroom)",
                demand.vram_mib, total_mib, headroom
            ));
        }

        // Physical achievability when live free VRAM is reported (non-Override).
        if let Some(reading) = snap.gpus.get(&gpu) {
            if reading.source != GpuVramSource::Override {
                if let Some(free_mib) = reading.free_mib {
                    let u_driver = u64::from(total_mib).saturating_sub(u64::from(free_mib));
                    let other_reserved = self
                        .reserved_vram_mib(gpu, update_lease_id, Some(plugin_id), None)
                        .saturating_sub(caller_vram);
                    let yieldable_viewer_committed = if viewer_yield == ViewerYieldPolicy::Never {
                        0
                    } else {
                        self.viewer_committed_vram_mib(gpu)
                    };
                    let min_phys = u_driver
                        .saturating_sub(other_reserved)
                        .saturating_sub(yieldable_viewer_committed);
                    let delta_phys = self.delta_phys_mib(plugin_id, update_lease_id, demand);
                    let h_live = u64::from(
                        self.gpu_headroom_mib(snap, gpu)
                            .min(LIVE_FRAGMENTATION_HEADROOM_MIB),
                    );
                    if min_phys.saturating_add(delta_phys).saturating_add(h_live)
                        > u64::from(total_mib)
                    {
                        return Some(format!(
                            "Requested {} MiB incremental VRAM exceeds live free GPU memory ({} MiB free)",
                            delta_phys, free_mib
                        ));
                    }
                }
            }
        }
        None
    }

    /// Evaluates the split Accounting + Physical + Exclusivity + RAM + CPU + Background gate predicates.
    fn evaluate_admission(
        &self,
        snap: &HardwareSnapshot,
        plugin_id: &str,
        update_lease_id: Option<&str>,
        demand: &ResourceDemand,
        priority: ResourcePriority,
        task_id: Option<&str>,
    ) -> AdmissionFailure {
        let mut fail = AdmissionFailure::default();

        // 1 & 2. Local GPU checks
        if demand.uses_local_gpu() {
            let gpu = demand.gpu_index;
            let active_gpu = self.active_local_gpu_leases(gpu, update_lease_id, task_id);
            if (demand.gpu_exclusive && active_gpu.count > 0) || active_gpu.any_exclusive {
                fail.excl_conflict = true;
                fail.gpu_conflict = true;
            }

            // Background viewer quiet/lend gate
            if priority == ResourcePriority::Background {
                let connected_viewers: Vec<&ViewerResourceState> =
                    self.viewers.values().filter(|v| v.connected).collect();
                if !connected_viewers.is_empty() {
                    let any_lend = connected_viewers.iter().any(|v| v.lend);
                    let all_quiet = connected_viewers.iter().all(|v| v.quiet);
                    if !any_lend && !all_quiet {
                        fail.viewer_busy = true;
                    }
                }
            }

            match self.total_vram_mib(snap, gpu) {
                None => {
                    // Conservative unknown-VRAM serial mode: at most 1 GPU occupant.
                    if active_gpu.count > 0
                        || self.paused_retained_vram_mib(gpu, Some(plugin_id)) > 0
                        || self.idle_cache_vram_mib(gpu, Some(plugin_id)) > 0
                    {
                        fail.gpu_conflict = true;
                        fail.vram_deficit_mib =
                            fail.vram_deficit_mib.max(u64::from(demand.vram_mib.max(1)));
                    }
                }
                Some(0) => {
                    fail.gpu_conflict = true;
                    fail.vram_deficit_mib = u64::from(demand.vram_mib.max(1));
                }
                Some(total_mib) => {
                    // Accounting invariant (self-subsumes own IdleCacheEntry on `gpu`):
                    // headroom + V_accounted + R_other + max(req.vram, own_idle_cache) <= T
                    let headroom = u64::from(self.gpu_headroom_mib(snap, gpu));
                    let v_accounted = self.viewer_accounted_vram_mib(gpu);
                    let r_other =
                        self.reserved_vram_mib(gpu, update_lease_id, Some(plugin_id), task_id);
                    let own_idle = self.own_idle_cache_vram_mib(plugin_id, gpu);
                    let req_term = u64::from(demand.vram_mib).max(own_idle);
                    let accounting_used = headroom
                        .saturating_add(v_accounted)
                        .saturating_add(r_other)
                        .saturating_add(req_term);
                    if accounting_used > u64::from(total_mib) {
                        fail.gpu_conflict = true;
                        fail.vram_deficit_mib = fail
                            .vram_deficit_mib
                            .max(accounting_used.saturating_sub(u64::from(total_mib)));
                    }

                    // Physical invariant (when non-override and live free VRAM is reported):
                    // max(T - F, projected_used_mib) + V_growth + delta_phys + min(512, headroom) <= T
                    if let Some(reading) = snap.gpus.get(&gpu) {
                        if reading.source != GpuVramSource::Override {
                            if let Some(free_mib) = reading.free_mib {
                                let u_driver =
                                    u64::from(total_mib).saturating_sub(u64::from(free_mib));
                                let high_water = u_driver
                                    .max(self.projected_used_mib.get(&gpu).copied().unwrap_or(0));
                                let v_growth = self.viewer_growth_vram_mib(gpu);
                                let delta_phys =
                                    self.delta_phys_mib(plugin_id, update_lease_id, demand);
                                let h_live = u64::from(
                                    self.gpu_headroom_mib(snap, gpu)
                                        .min(LIVE_FRAGMENTATION_HEADROOM_MIB),
                                );
                                let phys_used = high_water
                                    .saturating_add(v_growth)
                                    .saturating_add(delta_phys)
                                    .saturating_add(h_live);
                                if phys_used > u64::from(total_mib) {
                                    fail.gpu_conflict = true;
                                    fail.vram_deficit_mib = fail
                                        .vram_deficit_mib
                                        .max(phys_used.saturating_sub(u64::from(total_mib)));
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. System RAM check
        if demand.ram_mib > 0 {
            if let Some(total_ram) = snap.ram_total_mib {
                let headroom = u64::from(
                    self.probe
                        .config()
                        .effective_ram_headroom_mib(Some(total_ram)),
                );
                let r_other = self.reserved_ram_mib(update_lease_id, Some(plugin_id));
                let own_idle = self.own_idle_cache_ram_mib(plugin_id);
                let req_term = u64::from(demand.ram_mib).max(own_idle);
                let ram_used = headroom.saturating_add(r_other).saturating_add(req_term);
                if ram_used > u64::from(total_ram) {
                    fail.ram_conflict = true;
                    fail.ram_deficit_mib = ram_used.saturating_sub(u64::from(total_ram));
                }
            }
        }

        // 4. CPU slot check
        if demand.cpu_slots > 0 {
            let active_cpu = self.active_cpu_slots(update_lease_id);
            let req_cpu = u64::from(demand.cpu_slots);
            let limit = self.effective_cpu_limit as u64;
            if priority == ResourcePriority::Interactive {
                let active_inter = self.active_interactive_cpu_slots(update_lease_id);
                let burst_cap = u64::from(MAX_INTERACTIVE_CPU_SLOTS);
                let fits_normal = active_cpu.saturating_add(req_cpu) <= limit;
                let fits_burst = active_inter.saturating_add(req_cpu) <= burst_cap;
                if !fits_normal && !fits_burst {
                    fail.cpu_conflict = true;
                }
            } else if active_cpu.saturating_add(req_cpu) > limit {
                fail.cpu_conflict = true;
            }
        }

        fail
    }

    #[allow(clippy::too_many_arguments)]
    fn hypothetical_fits(
        &self,
        snap: &HardwareSnapshot,
        plugin_id: &str,
        demand: &ResourceDemand,
        priority: ResourcePriority,
        freed_vram: u64,
        freed_ram: u64,
        freed_cpu: u64,
        cleared_all_active_gpu: bool,
        freed_viewer_vram: u64,
    ) -> bool {
        if demand.uses_local_gpu() {
            let gpu = demand.gpu_index;
            let active_gpu = self.active_local_gpu_leases(gpu, None, None);
            if !cleared_all_active_gpu
                && ((demand.gpu_exclusive && active_gpu.count > 0) || active_gpu.any_exclusive)
            {
                return false;
            }
            match self.total_vram_mib(snap, gpu) {
                None => {
                    if !cleared_all_active_gpu && active_gpu.count > 0 {
                        return false;
                    }
                    let rem_retained = self
                        .paused_retained_vram_mib(gpu, Some(plugin_id))
                        .saturating_add(self.idle_cache_vram_mib(gpu, Some(plugin_id)))
                        .saturating_sub(freed_vram);
                    if rem_retained > 0 {
                        return false;
                    }
                }
                Some(0) => return false,
                Some(total_mib) => {
                    let headroom = u64::from(self.gpu_headroom_mib(snap, gpu));
                    let viewer = self
                        .viewer_accounted_vram_mib(gpu)
                        .saturating_sub(freed_viewer_vram);
                    let reserved = self
                        .reserved_vram_mib(gpu, None, Some(plugin_id), None)
                        .saturating_sub(freed_vram);
                    let own_idle = self.own_idle_cache_vram_mib(plugin_id, gpu);
                    let req_term = u64::from(demand.vram_mib).max(own_idle);
                    if headroom
                        .saturating_add(viewer)
                        .saturating_add(reserved)
                        .saturating_add(req_term)
                        > u64::from(total_mib)
                    {
                        return false;
                    }
                }
            }
        }
        if demand.ram_mib > 0 {
            if let Some(total_ram) = snap.ram_total_mib {
                let headroom = u64::from(
                    self.probe
                        .config()
                        .effective_ram_headroom_mib(Some(total_ram)),
                );
                let reserved = self
                    .reserved_ram_mib(None, Some(plugin_id))
                    .saturating_sub(freed_ram);
                let own_idle = self.own_idle_cache_ram_mib(plugin_id);
                if headroom
                    .saturating_add(reserved)
                    .saturating_add(u64::from(demand.ram_mib).max(own_idle))
                    > u64::from(total_ram)
                {
                    return false;
                }
            }
        }
        if demand.cpu_slots > 0 && priority != ResourcePriority::Interactive {
            let active_cpu = self.active_cpu_slots(None).saturating_sub(freed_cpu);
            if active_cpu.saturating_add(u64::from(demand.cpu_slots))
                > self.effective_cpu_limit as u64
            {
                return false;
            }
        }
        true
    }

    fn blocked_by_existing_waiters(
        &self,
        demand: &ResourceDemand,
        priority: ResourcePriority,
        update_lease_id: Option<&str>,
    ) -> bool {
        self.waiters.iter().any(|w| {
            w.priority >= priority
                && update_lease_id.is_none_or(|id| w.update_lease_id.as_deref() != Some(id))
                && demands_share_dimension(&w.demand, demand)
        })
    }

    /// Detects AB-BA hold-and-wait deadlock cycles when a plugin that already holds a lease
    /// tries to wait for additional resources held by another waiting plugin.
    fn would_create_deadlock_cycle(
        &self,
        caller_plugin: &str,
        demand: &ResourceDemand,
        priority: ResourcePriority,
        update_lease_id: Option<&str>,
    ) -> bool {
        let caller_holds_any = self.leases.values().any(|l| {
            l.plugin_id == caller_plugin
                && matches!(l.state, LeaseState::Active | LeaseState::Pausing)
        });
        if !caller_holds_any {
            return false;
        }

        // Build directed wait-for edges: plugin U -> plugin V if U waits on non-preemptable lease held by V.
        let mut edges: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for w in &self.waiters {
            self.collect_wait_edges(
                &w.caller.plugin_id,
                &w.demand,
                w.priority,
                w.update_lease_id.as_deref(),
                &mut edges,
            );
        }
        self.collect_wait_edges(caller_plugin, demand, priority, update_lease_id, &mut edges);

        // DFS from `caller_plugin` looking for a path back to `caller_plugin`.
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut stack: Vec<&str> = edges
            .get(caller_plugin)
            .into_iter()
            .flat_map(|targets| targets.iter().copied())
            .collect();
        while let Some(node) = stack.pop() {
            if node == caller_plugin {
                return true;
            }
            if visited.insert(node) {
                if let Some(nexts) = edges.get(node) {
                    for &next in nexts {
                        stack.push(next);
                    }
                }
            }
        }
        false
    }

    fn collect_wait_edges<'a>(
        &'a self,
        waiter_plugin: &'a str,
        demand: &ResourceDemand,
        priority: ResourcePriority,
        exclude_lease_id: Option<&str>,
        edges: &mut BTreeMap<&'a str, BTreeSet<&'a str>>,
    ) {
        for lease in self.leases.values() {
            if lease.plugin_id == waiter_plugin || exclude_lease_id == Some(lease.lease_id.as_str())
            {
                continue;
            }
            if !matches!(lease.state, LeaseState::Active | LeaseState::Pausing) {
                continue;
            }
            // A strictly lower-priority yieldable lease will be preempted rather than waited on.
            if lease.yieldable && lease.priority < priority {
                continue;
            }
            if demands_share_dimension(demand, &lease.demand) {
                edges
                    .entry(waiter_plugin)
                    .or_default()
                    .insert(lease.plugin_id.as_str());
            }
        }
    }

    // -----------------------------------------------------------------------
    // Waiter draining & 3-stage contention engine
    // -----------------------------------------------------------------------

    fn drain_waiters(&mut self, now: Instant) {
        if self.waiters.is_empty() {
            return;
        }
        let snap = self.probe.snapshot();
        // Order by highest priority first, then strict FIFO (`arrival_seq`).
        let mut order: Vec<usize> = (0..self.waiters.len()).collect();
        order.sort_by_key(|&idx| {
            let w = &self.waiters[idx];
            (Reverse(w.priority), w.arrival_seq)
        });

        let mut blocked_gpus: BTreeSet<u16> = BTreeSet::new();
        let mut blocked_ram = false;
        let mut blocked_cpu = false;
        let mut resolved_seqs: BTreeSet<u64> = BTreeSet::new();
        let mut contention_targets: Vec<(WaiterRecord, AdmissionFailure)> = Vec::new();

        for idx in order {
            let w = &self.waiters[idx];
            let dim_blocked = (w.demand.uses_local_gpu()
                && blocked_gpus.contains(&w.demand.gpu_index))
                || (w.demand.ram_mib > 0 && blocked_ram)
                || (w.demand.cpu_slots > 0
                    && w.priority != ResourcePriority::Interactive
                    && blocked_cpu);

            if dim_blocked {
                if w.demand.uses_local_gpu() {
                    blocked_gpus.insert(w.demand.gpu_index);
                }
                if w.demand.ram_mib > 0 {
                    blocked_ram = true;
                }
                if w.demand.cpu_slots > 0 && w.priority != ResourcePriority::Interactive {
                    blocked_cpu = true;
                }
                continue;
            }

            let check = self.evaluate_admission(
                &snap,
                &w.caller.plugin_id,
                w.update_lease_id.as_deref(),
                &w.demand,
                w.priority,
                w.task_id.as_deref(),
            );
            let forced_yield_pending = w.viewer_yield == ViewerYieldPolicy::Always
                && w.demand.uses_local_gpu()
                && w.demand.gpu_index == 0
                && self
                    .viewers
                    .values()
                    .any(|v| v.connected && v.accounted_vram_mib > MIN_VIEWER_YIELD_MIB)
                && !self
                    .host_yield
                    .as_ref()
                    .is_some_and(|h| h.acked && h.evict_to_mib <= MIN_VIEWER_YIELD_MIB);
            if check.is_ok() && !forced_yield_pending {
                let waiter = self.waiters[idx].clone();
                resolved_seqs.insert(waiter.arrival_seq);
                let viewer_yielded = self.needs_viewer_yield_for_request(
                    &snap,
                    &waiter.caller.plugin_id,
                    waiter.update_lease_id.as_deref(),
                    &waiter.demand,
                    waiter.viewer_yield,
                    waiter.task_id.as_deref(),
                );
                let reclaimed: Vec<String> = waiter
                    .reclaimed_plugins
                    .into_iter()
                    .map(|(pid, alias)| {
                        redact_peer_plugin_id(&pid, &alias, Some(&waiter.caller.plugin_id))
                    })
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                let preempted: Vec<String> = waiter
                    .preempted_plugins
                    .into_iter()
                    .map(|(pid, alias)| {
                        redact_peer_plugin_id(&pid, &alias, Some(&waiter.caller.plugin_id))
                    })
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                let result = if let Some(lease_id) = waiter.update_lease_id {
                    self.apply_lease_update(
                        &snap,
                        &waiter.caller.plugin_id,
                        &lease_id,
                        waiter.demand,
                        waiter.label,
                        waiter.ttl,
                        viewer_yielded,
                        reclaimed,
                        preempted,
                        now,
                    )
                } else {
                    let plugin_leases = self
                        .leases
                        .values()
                        .filter(|l| l.plugin_id == waiter.caller.plugin_id)
                        .count();
                    if plugin_leases >= MAX_LEASES_PER_PLUGIN
                        || self.leases.len() >= MAX_GLOBAL_LEASES
                    {
                        self.failed_result(
                            ResourceAcquireStatus::Busy,
                            &waiter.caller.plugin_id,
                            waiter.demand.gpu_index,
                            Some("Active resource lease limit reached".to_owned()),
                        )
                    } else {
                        self.grant_new_lease(
                            &snap,
                            waiter.caller.clone(),
                            waiter.demand,
                            waiter.priority,
                            waiter.yieldable,
                            waiter.label,
                            waiter.task_id,
                            waiter.session,
                            waiter.ttl,
                            viewer_yielded,
                            reclaimed,
                            preempted,
                            now,
                        )
                    }
                };
                self.pending_actions.push_back(BrokerAction::ReplyAcquire {
                    plugin_id: waiter.caller.plugin_id,
                    worker_gen: waiter.caller.worker_gen,
                    rpc_id: waiter.caller.rpc_id,
                    result,
                });
            } else {
                if w.demand.uses_local_gpu()
                    && (check.gpu_conflict || check.viewer_busy || forced_yield_pending)
                {
                    blocked_gpus.insert(w.demand.gpu_index);
                }
                if w.demand.ram_mib > 0 && check.ram_conflict {
                    blocked_ram = true;
                }
                if w.demand.cpu_slots > 0
                    && w.priority != ResourcePriority::Interactive
                    && check.cpu_conflict
                {
                    blocked_cpu = true;
                }
                contention_targets.push((w.clone(), check));
            }
        }

        // Remove granted/resolved waiters before running contention so waiter mutations
        // (such as cancelling pending updates for pausing victims) never shift indices.
        if !resolved_seqs.is_empty() {
            self.waiters
                .retain(|w| !resolved_seqs.contains(&w.arrival_seq));
        }

        // Run ordered 3-stage contention for blocked head-of-line waiters still present.
        for (waiter, check) in contention_targets {
            if !self
                .waiters
                .iter()
                .any(|w| w.arrival_seq == waiter.arrival_seq)
            {
                continue;
            }
            self.resolve_contention(&waiter, check, now);
        }
    }

    /// 3-stage ordered contention:
    /// 1. `plugin.resource_reclaim` on peer `IdleCacheEntry` (any priority, respecting `retry_after_ms`)
    /// 2. `plugin.resource_pause` on strictly lower-priority `yieldable` victims (minimal prefix)
    /// 3. Minimal `"host:scheduler"` viewer yield (reconciled by `reconcile_host_yield`).
    fn resolve_contention(&mut self, waiter: &WaiterRecord, check: AdmissionFailure, now: Instant) {
        if check.is_ok() {
            return;
        }
        let owner_label = waiter
            .label
            .clone()
            .unwrap_or_else(|| waiter.caller.alias.clone());
        let urgent = waiter.priority >= ResourcePriority::Active;

        // Stage 1: Reclaim peer IdleCacheEntry (ANY priority!).
        if check.gpu_conflict || check.ram_conflict {
            let gpu = waiter.demand.gpu_index;
            let any_reclaim_in_flight = self.idle_caches.values().any(|c| {
                c.reclaim_in_flight
                    && c.plugin_id != waiter.caller.plugin_id
                    && ((check.gpu_conflict && c.gpu_index == gpu && c.retained_vram_mib > 0)
                        || (check.ram_conflict && c.retained_ram_mib > 0))
            });
            if any_reclaim_in_flight {
                return;
            }
            let candidates = self.select_reclaim_candidates(
                &waiter.caller.plugin_id,
                &waiter.demand,
                check,
                urgent,
                now,
            );
            if !candidates.is_empty() {
                for cand in candidates {
                    let key = (cand.plugin_id.clone(), cand.gpu_index);
                    if let Some(entry) = self.idle_caches.get_mut(&key) {
                        entry.reclaim_in_flight = true;
                        entry.reclaim_deadline = Some(now + RECLAIM_TIMEOUT);
                        entry.last_reclaim_urgent = urgent;
                    }
                    self.pending_actions.push_back(BrokerAction::SendReclaim {
                        plugin_id: cand.plugin_id,
                        worker_gen: cand.worker_gen,
                        params: ResourceReclaimParams {
                            gpu_index: cand.gpu_index,
                            reason: format!("Reclaiming idle GPU cache for {owner_label}"),
                            requested_by: owner_label.clone(),
                            target_vram_mib: 0,
                            urgent,
                            deadline_ms: DEFAULT_RESOURCE_PAUSE_DEADLINE_MS,
                        },
                        timeout: RECLAIM_TIMEOUT,
                    });
                }
                return;
            }
        }

        // Stage 2: Pause strictly lower-priority yieldable victims (minimal prefix).
        let any_pausing = self.leases.values().any(|l| {
            l.state == LeaseState::Pausing
                && l.plugin_id != waiter.caller.plugin_id
                && demands_share_dimension(&waiter.demand, &l.demand)
        });
        if any_pausing {
            return;
        }
        let victims = self.select_pause_victims(
            &waiter.caller.plugin_id,
            &waiter.demand,
            waiter.priority,
            check,
        );
        if !victims.is_empty() {
            let mut grouped: BTreeMap<(String, u64), Vec<String>> = BTreeMap::new();
            for v in victims {
                grouped
                    .entry((v.plugin_id, v.worker_gen))
                    .or_default()
                    .push(v.lease_id);
            }
            for ((plugin_id, worker_gen), lease_ids) in grouped {
                let seq = self.next_plugin_seq(&plugin_id);
                for lid in &lease_ids {
                    self.cancel_pending_updates_for_lease_with_reason(
                        lid,
                        "Lease paused for higher-priority request while update was waiting",
                    );
                    if let Some(lease) = self.leases.get_mut(lid) {
                        lease.state = LeaseState::Pausing;
                        lease.pause_seq = Some(seq);
                        lease.pause_deadline = Some(now + PAUSE_DRAIN_TIMEOUT);
                        lease.pause_reset_emitted = false;
                        lease.preempted_by = Some(owner_label.clone());
                        lease.resume_due = None;
                    }
                }
                self.pending_actions.push_back(BrokerAction::SendPause {
                    plugin_id,
                    worker_gen,
                    params: ResourcePauseParams {
                        seq,
                        lease_ids,
                        reason: format!("Paused for {owner_label}"),
                        preempted_by: owner_label.clone(),
                        target_vram_mib: 0,
                        deadline_ms: DEFAULT_RESOURCE_PAUSE_DEADLINE_MS,
                    },
                    timeout: PAUSE_DRAIN_TIMEOUT,
                });
            }
        }
        // Stage 3 (minimal `"host:scheduler"` viewer yield) runs in `reconcile_host_yield(now)`
        // right after `drain_waiters(now)` if no Stage 1/2 actions are in flight and VRAM is still short.
    }

    fn select_reclaim_candidates(
        &self,
        requester_plugin: &str,
        demand: &ResourceDemand,
        check: AdmissionFailure,
        urgent: bool,
        now: Instant,
    ) -> Vec<IdleCacheEntry> {
        let gpu = demand.gpu_index;
        let mut eligible: Vec<IdleCacheEntry> = self
            .idle_caches
            .values()
            .filter(|c| {
                let cooldown_ok = if urgent {
                    c.next_urgent_reclaim_at.is_none_or(|due| now >= due)
                } else {
                    c.next_reclaim_at.is_none_or(|due| now >= due)
                };
                c.plugin_id != requester_plugin
                    && c.reclaimable
                    && !c.reclaim_in_flight
                    && cooldown_ok
                    && ((check.gpu_conflict && c.gpu_index == gpu && c.retained_vram_mib > 0)
                        || (check.ram_conflict && c.retained_ram_mib > 0))
            })
            .cloned()
            .collect();
        eligible.sort_by(|a, b| {
            a.updated_at
                .cmp(&b.updated_at)
                .then_with(|| b.retained_vram_mib.cmp(&a.retained_vram_mib))
                .then_with(|| a.plugin_id.cmp(&b.plugin_id))
        });

        let need_all = demand.gpu_exclusive || check.vram_deficit_mib == 0 && check.gpu_conflict;
        let mut selected = Vec::new();
        let mut covered_vram = 0u64;
        let mut covered_ram = 0u64;
        for entry in eligible {
            selected.push(entry.clone());
            if entry.gpu_index == gpu {
                covered_vram = covered_vram.saturating_add(u64::from(entry.retained_vram_mib));
            }
            covered_ram = covered_ram.saturating_add(u64::from(entry.retained_ram_mib));
            if !need_all
                && (!check.gpu_conflict || covered_vram >= check.vram_deficit_mib)
                && (!check.ram_conflict || covered_ram >= check.ram_deficit_mib)
            {
                break;
            }
        }
        selected
    }

    fn select_pause_victims(
        &self,
        requester_plugin: &str,
        demand: &ResourceDemand,
        priority: ResourcePriority,
        check: AdmissionFailure,
    ) -> Vec<LeaseRecord> {
        let gpu = demand.gpu_index;
        let mut eligible: Vec<LeaseRecord> = self
            .leases
            .values()
            .filter(|l| {
                l.state == LeaseState::Active
                    && l.yieldable
                    && l.priority < priority
                    && l.plugin_id != requester_plugin
                    && ((check.gpu_conflict
                        && l.demand.uses_local_gpu()
                        && l.demand.gpu_index == gpu)
                        || (check.ram_conflict && l.demand.ram_mib > 0)
                        || (check.cpu_conflict && l.demand.cpu_slots > 0))
            })
            .cloned()
            .collect();
        // Lowest priority first, youngest first.
        eligible.sort_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| b.acquired_at.cmp(&a.acquired_at))
                .then_with(|| b.lease_id.cmp(&a.lease_id))
        });

        let snap = self.probe.snapshot();
        let need_all_gpu = check.gpu_conflict
            && (demand.gpu_exclusive
                || check.excl_conflict
                || self.total_vram_mib(&snap, gpu).is_none());
        let mut selected = Vec::new();
        let mut freed_vram = 0u64;
        let mut freed_ram = 0u64;
        let mut freed_cpu = 0u64;
        let cpu_deficit = if check.cpu_conflict {
            self.active_cpu_slots(None)
                .saturating_add(u64::from(demand.cpu_slots))
                .saturating_sub(self.effective_cpu_limit as u64)
        } else {
            0
        };
        for victim in eligible {
            selected.push(victim.clone());
            if victim.demand.uses_local_gpu() && victim.demand.gpu_index == gpu {
                freed_vram = freed_vram.saturating_add(u64::from(victim.demand.vram_mib));
            }
            freed_ram = freed_ram.saturating_add(u64::from(victim.demand.ram_mib));
            freed_cpu = freed_cpu.saturating_add(u64::from(victim.demand.cpu_slots));
            if !need_all_gpu
                && (!check.gpu_conflict || freed_vram >= check.vram_deficit_mib)
                && (!check.ram_conflict || freed_ram >= check.ram_deficit_mib)
                && (!check.cpu_conflict || freed_cpu >= cpu_deficit)
            {
                break;
            }
        }
        selected
    }

    // -----------------------------------------------------------------------
    // Minimal `"host:scheduler"` viewer yield reconciliation (Stage 3)
    // -----------------------------------------------------------------------

    fn needs_viewer_yield_for_request(
        &self,
        snap: &HardwareSnapshot,
        plugin_id: &str,
        update_lease_id: Option<&str>,
        demand: &ResourceDemand,
        viewer_yield: ViewerYieldPolicy,
        task_id: Option<&str>,
    ) -> bool {
        if !demand.uses_local_gpu() || demand.gpu_index != 0 {
            return false;
        }
        if !self.viewers.values().any(|v| v.connected) {
            return false;
        }
        if viewer_yield == ViewerYieldPolicy::Always && self.host_yield.is_some() {
            return true;
        }
        let Some(total_mib) = self.total_vram_mib(snap, 0) else {
            return self.host_yield.is_some();
        };
        let headroom = u64::from(self.gpu_headroom_mib(snap, 0));
        let unyielded = self.viewer_unyielded_vram_mib(0);
        let r_other = self.reserved_vram_mib(0, update_lease_id, Some(plugin_id), task_id);
        let own_idle = self.own_idle_cache_vram_mib(plugin_id, 0);
        let effective_req = u64::from(demand.vram_mib).max(own_idle);
        if headroom
            .saturating_add(unyielded)
            .saturating_add(r_other)
            .saturating_add(effective_req)
            > u64::from(total_mib)
        {
            return true;
        }
        if let Some(reading) = snap.gpus.get(&0) {
            if reading.source != GpuVramSource::Override {
                if let Some(free_mib) = reading.free_mib {
                    let u_driver = u64::from(total_mib).saturating_sub(u64::from(free_mib));
                    let high_water =
                        u_driver.max(self.projected_used_mib.get(&0).copied().unwrap_or(0));
                    let connected_committed: u64 = self
                        .viewers
                        .values()
                        .filter(|v| v.connected)
                        .fold(0u64, |acc, v| {
                            let c = v.committed_vram_mib.unwrap_or(v.accounted_vram_mib);
                            acc.saturating_add(u64::from(c))
                        });
                    let growth_if_unyielded = unyielded.saturating_sub(connected_committed);
                    let delta_phys = self.delta_phys_mib(plugin_id, update_lease_id, demand);
                    let h_live = u64::from(
                        self.gpu_headroom_mib(snap, 0)
                            .min(LIVE_FRAGMENTATION_HEADROOM_MIB),
                    );
                    if high_water
                        .saturating_add(growth_if_unyielded)
                        .saturating_add(delta_phys)
                        .saturating_add(h_live)
                        > u64::from(total_mib)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn reconcile_host_yield(&mut self, now: Instant) {
        let connected_viewers: Vec<ViewerResourceState> = self
            .viewers
            .values()
            .filter(|v| v.connected)
            .copied()
            .collect();
        if connected_viewers.is_empty() {
            if self.host_yield.take().is_some() {
                self.pending_actions.push_back(BrokerAction::ClearHostYield);
            }
            return;
        }

        let snap = self.probe.snapshot();
        let total_opt = self.total_vram_mib(&snap, 0);
        let headroom = u64::from(self.gpu_headroom_mib(&snap, 0));
        let unyielded_viewers = self.viewer_unyielded_vram_mib(0);
        let current_viewers = self.viewer_accounted_vram_mib(0);
        // Active viewer-yield need must come from active/pausing leases and implicit permits,
        // NOT idle caches (so viewers are never trapped yielded on idle caches).
        let active_leases_vram = self.active_lease_vram_mib(0);
        let idle_vram = self.idle_cache_vram_mib(0, None);

        // Do not start a new viewer yield while Stage 1 reclaim or Stage 2 pause is still draining on GPU 0.
        let stage1_or_2_in_flight = self
            .idle_caches
            .values()
            .any(|c| c.gpu_index == 0 && c.reclaim_in_flight)
            || self.leases.values().any(|l| {
                l.state == LeaseState::Pausing
                    && l.demand.uses_local_gpu()
                    && l.demand.gpu_index == 0
            });

        // `(Some(total_viewer_budget_mib) | None for unknown-VRAM, owner_label, force_always)`
        let mut desired: Option<(Option<u64>, String, bool)> = None;
        let mut tighten = |cand_budget: Option<u64>, owner: String, force_always: bool| {
            desired = match desired.take() {
                None => Some((cand_budget, owner, force_always)),
                Some((prev_budget, prev_owner, prev_always)) => {
                    let combined_always = prev_always || force_always;
                    match (prev_budget, cand_budget) {
                        (Some(pb), Some(cb)) if cb < pb => Some((Some(cb), owner, combined_always)),
                        (Some(pb), Some(_)) => Some((Some(pb), prev_owner, combined_always)),
                        (None, Some(cb)) => Some((Some(cb), owner, combined_always)),
                        (Some(pb), None) => Some((Some(pb), prev_owner, combined_always)),
                        (None, None) => Some((None, prev_owner, combined_always)),
                    }
                }
            };
        };

        let active_owner = || {
            self.leases
                .values()
                .find(|l| {
                    matches!(l.state, LeaseState::Active | LeaseState::Pausing)
                        && l.demand.uses_local_gpu()
                        && l.demand.gpu_index == 0
                        && l.viewer_yielded
                })
                .or_else(|| {
                    self.leases.values().find(|l| {
                        matches!(l.state, LeaseState::Active | LeaseState::Pausing)
                            && l.demand.uses_local_gpu()
                            && l.demand.gpu_index == 0
                    })
                })
                .or_else(|| {
                    self.leases.values().find(|l| {
                        l.state == LeaseState::Paused
                            && l.demand.uses_local_gpu()
                            && l.demand.gpu_index == 0
                            && l.retained_vram_mib > 0
                    })
                })
                .map(|l| l.label.clone().unwrap_or_else(|| l.alias.clone()))
                .unwrap_or_else(|| "GPU task".to_owned())
        };

        // Keep host yield active while current active GPU 0 leases cannot coexist with unyielded viewers.
        match total_opt {
            Some(total_mib) if total_mib > 0 => {
                if active_leases_vram > 0
                    && headroom
                        .saturating_add(unyielded_viewers)
                        .saturating_add(active_leases_vram)
                        > u64::from(total_mib)
                {
                    let budget = u64::from(total_mib)
                        .saturating_sub(headroom)
                        .saturating_sub(active_leases_vram);
                    tighten(Some(budget), active_owner(), false);
                }
                // Also preserve yield when an active GPU 0 lease cannot physically coexist with
                // unyielded viewers due to live external VRAM usage.
                if self.has_active_or_pausing_local_gpu_leases(0) {
                    if let Some(reading) = snap.gpus.get(&0) {
                        if reading.source != GpuVramSource::Override {
                            if let Some(free_mib) = reading.free_mib {
                                let u_driver =
                                    u64::from(total_mib).saturating_sub(u64::from(free_mib));
                                let high_water = u_driver
                                    .max(self.projected_used_mib.get(&0).copied().unwrap_or(0));
                                let connected_committed: u64 =
                                    connected_viewers.iter().fold(0u64, |acc, v| {
                                        let c =
                                            v.committed_vram_mib.unwrap_or(v.accounted_vram_mib);
                                        acc.saturating_add(u64::from(c))
                                    });
                                let growth_if_unyielded =
                                    unyielded_viewers.saturating_sub(connected_committed);
                                let h_live = u64::from(
                                    self.gpu_headroom_mib(&snap, 0)
                                        .min(LIVE_FRAGMENTATION_HEADROOM_MIB),
                                );
                                let phys_if_unyielded = high_water
                                    .saturating_add(growth_if_unyielded)
                                    .saturating_add(h_live);
                                if phys_if_unyielded > u64::from(total_mib) {
                                    let excess =
                                        phys_if_unyielded.saturating_sub(u64::from(total_mib));
                                    let phys_budget = unyielded_viewers.saturating_sub(excess);
                                    tighten(Some(phys_budget), active_owner(), false);
                                }
                            }
                        }
                    }
                }
            }
            None => {
                // Unknown-VRAM mode: preserve yield while ANY active/pausing GPU 0 lease was granted
                // with `viewer_yielded == true`.
                if let Some(active) = self.leases.values().find(|l| {
                    matches!(l.state, LeaseState::Active | LeaseState::Pausing)
                        && l.demand.uses_local_gpu()
                        && l.demand.gpu_index == 0
                        && l.viewer_yielded
                }) {
                    let owner = active.label.clone().unwrap_or_else(|| active.alias.clone());
                    tighten(None, owner, true);
                }
            }
            _ => {}
        }

        // Check waiting GPU 0 requests whose viewer_yield policy allows viewer eviction, gated on
        // the waiter actually being admittable once the viewer yields.
        if !stage1_or_2_in_flight {
            let any_lending = connected_viewers.iter().any(|v| v.lend);
            let non_lending_vram: u64 = connected_viewers
                .iter()
                .filter(|v| !v.lend)
                .fold(0u64, |acc, v| {
                    acc.saturating_add(u64::from(v.accounted_vram_mib))
                });
            let yield_pool_committed: u64 = connected_viewers
                .iter()
                .filter(|v| !any_lending || v.lend)
                .fold(0u64, |acc, v| {
                    acc.saturating_add(u64::from(
                        v.committed_vram_mib.unwrap_or(v.accounted_vram_mib),
                    ))
                });
            let yield_pool_growth: u64 = connected_viewers
                .iter()
                .filter(|v| !any_lending || v.lend)
                .fold(0u64, |acc, v| {
                    let c = v.committed_vram_mib.unwrap_or(v.accounted_vram_mib);
                    acc.saturating_add(u64::from(v.accounted_vram_mib.saturating_sub(c)))
                });
            let v_growth = self.viewer_growth_vram_mib(0);
            let proj = self.projected_used_mib.get(&0).copied().unwrap_or(0);
            let h_live = u64::from(
                self.gpu_headroom_mib(&snap, 0)
                    .min(LIVE_FRAGMENTATION_HEADROOM_MIB),
            );

            for w in &self.waiters {
                if !w.demand.uses_local_gpu()
                    || w.demand.gpu_index != 0
                    || w.viewer_yield == ViewerYieldPolicy::Never
                {
                    continue;
                }
                let check = self.evaluate_admission(
                    &snap,
                    &w.caller.plugin_id,
                    w.update_lease_id.as_deref(),
                    &w.demand,
                    w.priority,
                    w.task_id.as_deref(),
                );
                // Never crush the viewer if another non-VRAM constraint still blocks admission.
                if check.excl_conflict
                    || check.ram_conflict
                    || check.cpu_conflict
                    || check.viewer_busy
                {
                    continue;
                }
                let owner = w.label.clone().unwrap_or_else(|| w.caller.alias.clone());
                let Some(total_mib) = total_opt else {
                    // Unknown-VRAM serial mode: only yield for `ViewerYieldPolicy::Always` when
                    // no peer GPU occupant blocks admission.
                    if !check.gpu_conflict && w.viewer_yield == ViewerYieldPolicy::Always {
                        tighten(None, owner, true);
                    }
                    continue;
                };
                if total_mib == 0 {
                    continue;
                }
                let own_idle = self.own_idle_cache_vram_mib(&w.caller.plugin_id, 0);
                let r_other = self.reserved_vram_mib(
                    0,
                    w.update_lease_id.as_deref(),
                    Some(&w.caller.plugin_id),
                    w.task_id.as_deref(),
                );
                let need = r_other.saturating_add(u64::from(w.demand.vram_mib).max(own_idle));
                // Gate on accounting achievability: never crush lending viewer(s) to 0 if
                // peer reservations + immovable non-lending viewers alone exceed usable VRAM.
                let immovable_viewer_vram = if any_lending { non_lending_vram } else { 0 };
                if headroom
                    .saturating_add(immovable_viewer_vram)
                    .saturating_add(need)
                    > u64::from(total_mib)
                {
                    continue;
                }
                let acct_budget = u64::from(total_mib)
                    .saturating_sub(headroom)
                    .saturating_sub(need);
                let acct_needs_yield = headroom
                    .saturating_add(current_viewers)
                    .saturating_add(need)
                    > u64::from(total_mib);

                // Check physical invariant for live free VRAM (handles external app contention).
                let mut phys_needs_yield = false;
                let mut phys_budget: Option<u64> = None;
                if let Some(reading) = snap.gpus.get(&0) {
                    if reading.source != GpuVramSource::Override {
                        if let Some(free_mib) = reading.free_mib {
                            let u_driver = u64::from(total_mib).saturating_sub(u64::from(free_mib));
                            let high_water = u_driver.max(proj);
                            let delta_phys = self.delta_phys_mib(
                                &w.caller.plugin_id,
                                w.update_lease_id.as_deref(),
                                &w.demand,
                            );
                            let phys_used = high_water
                                .saturating_add(v_growth)
                                .saturating_add(delta_phys)
                                .saturating_add(h_live);
                            if phys_used > u64::from(total_mib) {
                                let best_high_water =
                                    high_water.saturating_sub(yield_pool_committed);
                                let best_growth = v_growth.saturating_sub(yield_pool_growth);
                                // Gate on physical achievability after yielding viewers.
                                if best_high_water
                                    .saturating_add(best_growth)
                                    .saturating_add(delta_phys)
                                    .saturating_add(h_live)
                                    > u64::from(total_mib)
                                {
                                    continue;
                                }
                                let phys_deficit = phys_used.saturating_sub(u64::from(total_mib));
                                phys_needs_yield = true;
                                phys_budget = Some(current_viewers.saturating_sub(phys_deficit));
                            }
                        }
                    }
                }

                let eff_budget = phys_budget.map_or(acct_budget, |pb| acct_budget.min(pb));
                if w.viewer_yield == ViewerYieldPolicy::Always {
                    tighten(Some(eff_budget), owner, true);
                } else if acct_needs_yield || phys_needs_yield {
                    tighten(Some(eff_budget), owner, false);
                }
            }
        }

        let Some((total_budget_opt, owner, force_always)) = desired else {
            let had_yield = self.host_yield.take().is_some();
            if had_yield {
                self.pending_actions.push_back(BrokerAction::ClearHostYield);
                // If idle caches alone would exceed VRAM when viewers restore, reclaim idle caches
                // rather than trapping viewers yielded.
                if !stage1_or_2_in_flight && idle_vram > 0 {
                    if let Some(total_mib) = total_opt {
                        let restore_used = headroom
                            .saturating_add(unyielded_viewers)
                            .saturating_add(active_leases_vram)
                            .saturating_add(idle_vram);
                        if restore_used > u64::from(total_mib) {
                            let deficit = restore_used.saturating_sub(u64::from(total_mib));
                            let dummy_demand = ResourceDemand {
                                vram_mib: u32::try_from(deficit).unwrap_or(u32::MAX),
                                gpu_index: 0,
                                device: ResourceDevice::LocalGpu,
                                ..Default::default()
                            };
                            let fail = AdmissionFailure {
                                gpu_conflict: true,
                                vram_deficit_mib: deficit,
                                ..Default::default()
                            };
                            let candidates =
                                self.select_reclaim_candidates("", &dummy_demand, fail, false, now);
                            for cand in candidates {
                                let key = (cand.plugin_id.clone(), cand.gpu_index);
                                if let Some(entry) = self.idle_caches.get_mut(&key) {
                                    entry.reclaim_in_flight = true;
                                    entry.reclaim_deadline = Some(now + RECLAIM_TIMEOUT);
                                    entry.last_reclaim_urgent = false;
                                }
                                self.pending_actions.push_back(BrokerAction::SendReclaim {
                                    plugin_id: cand.plugin_id,
                                    worker_gen: cand.worker_gen,
                                    params: ResourceReclaimParams {
                                        gpu_index: cand.gpu_index,
                                        reason: "Reclaiming idle GPU cache for viewer restoration"
                                            .to_owned(),
                                        requested_by: "viewer".to_owned(),
                                        target_vram_mib: 0,
                                        urgent: false,
                                        deadline_ms: DEFAULT_RESOURCE_PAUSE_DEADLINE_MS,
                                    },
                                    timeout: RECLAIM_TIMEOUT,
                                });
                            }
                        }
                    }
                }
            }
            return;
        };

        let mut target_mib = match total_budget_opt {
            Some(total_viewer_budget) => {
                // Split cap strictly across *lending* viewers only!
                let non_lending_vram = connected_viewers
                    .iter()
                    .filter(|v| !v.lend)
                    .fold(0u64, |acc, v| {
                        acc.saturating_add(u64::from(v.accounted_vram_mib))
                    });
                let lending_count = connected_viewers.iter().filter(|v| v.lend).count() as u64;
                if let Some(per_lending) = total_viewer_budget
                    .saturating_sub(non_lending_vram)
                    .checked_div(lending_count)
                {
                    u32::try_from(per_lending).unwrap_or(u32::MAX)
                } else {
                    // No viewer is lending yet: divide total budget across connected viewers so
                    // the HUD shows the exact cap and prompts `[Y] to lend`.
                    let count = connected_viewers.len() as u64;
                    u32::try_from(total_viewer_budget.checked_div(count).unwrap_or(0)).unwrap_or(0)
                }
            }
            None => MIN_VIEWER_YIELD_MIB,
        };
        if force_always {
            target_mib = target_mib.min(MIN_VIEWER_YIELD_MIB);
        }

        let unchanged = self
            .host_yield
            .as_ref()
            .is_some_and(|h| h.evict_to_mib == target_mib && h.owner == owner);
        if unchanged {
            return;
        }
        self.next_host_yield_seq = self.next_host_yield_seq.saturating_add(1);
        let seq = self.next_host_yield_seq;
        self.host_yield = Some(HostYieldState {
            seq,
            evict_to_mib: target_mib,
            owner: owner.clone(),
            acked: false,
        });
        self.pending_actions.push_back(BrokerAction::SetHostYield {
            notice: PluginActivityNotice {
                busy_local_gpu: true,
                local_gpu_shared: true,
                evict_to_mib: Some(target_mib),
                yield_request: Some(seq),
                active_jobs: 0,
                message: Some(format!("{owner} needs GPU memory")),
                ..Default::default()
            },
        });
    }

    // -----------------------------------------------------------------------
    // Lease grant/update/resume helpers
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn grant_new_lease(
        &mut self,
        snap: &HardwareSnapshot,
        caller: AcquireCaller,
        demand: ResourceDemand,
        priority: ResourcePriority,
        yieldable: bool,
        label: Option<String>,
        task_id: Option<String>,
        session: Option<u64>,
        ttl: Duration,
        viewer_yielded: bool,
        reclaimed: Vec<String>,
        preempted: Vec<String>,
        now: Instant,
    ) -> ResourceAcquireResult {
        self.next_lease_num = self.next_lease_num.saturating_add(1);
        let lease_id = format!("rlease-{:08x}", self.next_lease_num);
        let delta_phys = self.delta_phys_mib(&caller.plugin_id, None, &demand);
        self.subsume_own_idle_cache(
            &caller.plugin_id,
            demand.uses_local_gpu().then_some(demand.gpu_index),
            if demand.uses_local_gpu() {
                demand.vram_mib
            } else {
                0
            },
            demand.ram_mib,
        );
        if demand.uses_local_gpu() {
            self.bump_projected(snap, demand.gpu_index, delta_phys);
        }

        let parallel_with: Vec<String> = if demand.uses_local_gpu() {
            self.leases
                .values()
                .filter(|l| {
                    l.state == LeaseState::Active
                        && l.demand.uses_local_gpu()
                        && l.demand.gpu_index == demand.gpu_index
                        && l.plugin_id != caller.plugin_id
                })
                .map(|l| redact_peer_plugin_id(&l.plugin_id, &l.alias, Some(&caller.plugin_id)))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        } else {
            Vec::new()
        };

        let max_expires_at = (priority == ResourcePriority::Interactive)
            .then(|| now + Duration::from_millis(MAX_INTERACTIVE_LIFETIME_MS));
        let mut expires_at = now + ttl;
        if let Some(max_exp) = max_expires_at {
            expires_at = expires_at.min(max_exp);
        }
        let expires_in_ms = expires_at.saturating_duration_since(now).as_millis() as u64;
        let gpu_index = demand.gpu_index;
        let plugin_id = caller.plugin_id.clone();

        self.leases.insert(
            lease_id.clone(),
            LeaseRecord {
                lease_id: lease_id.clone(),
                plugin_id: caller.plugin_id,
                alias: caller.alias,
                worker_gen: caller.worker_gen,
                can_reclaim: caller.can_reclaim,
                origin_rpc_id: Some(caller.rpc_id),
                origin_cancel_until: now + ORIGIN_CANCEL_WINDOW,
                demand: demand.clone(),
                delta_phys_mib: u32::try_from(delta_phys).unwrap_or(u32::MAX),
                priority,
                resume_priority: priority,
                yieldable,
                label,
                task_id,
                session,
                state: LeaseState::Active,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                acquired_at: now,
                ttl,
                expires_at,
                max_expires_at,
                viewer_yielded,
                pause_seq: None,
                pause_deadline: None,
                pause_reset_emitted: false,
                preempted_by: None,
                user_paused: false,
                resume_due: None,
            },
        );

        let snapshot = self.snapshot_with(snap, gpu_index, Some(&plugin_id));
        // Clear any armed resume cooldown on paused leases that conflict with this new lease
        // so cooldown restarts cleanly after this lease releases.
        for lease in self.leases.values_mut() {
            if lease.state == LeaseState::Paused
                && lease.lease_id != lease_id
                && demands_share_dimension(&lease.demand, &demand)
            {
                lease.resume_due = None;
            }
        }
        ResourceAcquireResult {
            status: ResourceAcquireStatus::Granted,
            lease_id: Some(lease_id),
            expires_in_ms: Some(expires_in_ms),
            granted: Some(demand),
            parallel_with,
            preempted,
            reclaimed,
            viewer_yielded,
            snapshot,
            reason: None,
        }
    }

    fn subsume_own_idle_cache(
        &mut self,
        plugin_id: &str,
        local_gpu: Option<u16>,
        vram_subsumed: u32,
        ram_subsumed: u32,
    ) {
        if let Some(gpu_index) = local_gpu {
            if vram_subsumed > 0 {
                if let Some(entry) = self.idle_caches.get_mut(&(plugin_id.to_owned(), gpu_index)) {
                    entry.retained_vram_mib = entry.retained_vram_mib.saturating_sub(vram_subsumed);
                }
            }
        }
        if ram_subsumed > 0 {
            let mut rem_ram = ram_subsumed;
            // Prefer subtracting RAM from the matching GPU entry first, then ascending gpu_index.
            let mut keys: Vec<(String, u16)> = self
                .idle_caches
                .keys()
                .filter(|(pid, _)| pid == plugin_id)
                .cloned()
                .collect();
            if let Some(preferred_gpu) = local_gpu {
                keys.sort_by_key(|(_, idx)| (*idx != preferred_gpu, *idx));
            }
            for key in keys {
                if rem_ram == 0 {
                    break;
                }
                if let Some(entry) = self.idle_caches.get_mut(&key) {
                    let take = rem_ram.min(entry.retained_ram_mib);
                    entry.retained_ram_mib = entry.retained_ram_mib.saturating_sub(take);
                    rem_ram = rem_ram.saturating_sub(take);
                }
            }
        }
        self.idle_caches.retain(|(pid, _), entry| {
            pid != plugin_id || entry.retained_vram_mib > 0 || entry.retained_ram_mib > 0
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_lease_update(
        &mut self,
        snap: &HardwareSnapshot,
        caller_plugin_id: &str,
        lease_id: &str,
        new_demand: ResourceDemand,
        new_label: Option<String>,
        ttl: Duration,
        viewer_yielded: bool,
        reclaimed: Vec<String>,
        preempted: Vec<String>,
        now: Instant,
    ) -> ResourceAcquireResult {
        let Some(existing) = self.leases.get(lease_id) else {
            return self.failed_result(
                ResourceAcquireStatus::Cancelled,
                caller_plugin_id,
                new_demand.gpu_index,
                Some("Lease no longer exists".to_owned()),
            );
        };
        if existing.state != LeaseState::Active {
            return self.failed_result(
                ResourceAcquireStatus::Busy,
                &existing.plugin_id.clone(),
                new_demand.gpu_index,
                Some("Lease is currently paused".to_owned()),
            );
        }
        let (
            plugin_id,
            old_uses_local_gpu,
            old_vram,
            old_ram,
            old_delta_phys,
            gpu_index,
            priority,
            max_expires_at,
        ) = (
            existing.plugin_id.clone(),
            existing.demand.uses_local_gpu(),
            existing.demand.vram_mib,
            existing.demand.ram_mib,
            existing.delta_phys_mib,
            existing.demand.gpu_index,
            existing.priority,
            existing.max_expires_at,
        );
        let new_delta_phys = if new_demand.uses_local_gpu() {
            if new_demand.vram_mib >= old_vram {
                let extra = self.delta_phys_mib(&plugin_id, Some(lease_id), &new_demand);
                // Keep post-update total `(new_demand + remaining_idle) == max(new_demand, own_idle)`
                // consistent with `evaluate_admission`.
                self.subsume_own_idle_cache(
                    &plugin_id,
                    Some(gpu_index),
                    if new_demand.vram_mib > old_vram {
                        new_demand.vram_mib
                    } else {
                        0
                    },
                    if new_demand.ram_mib > old_ram {
                        new_demand.ram_mib
                    } else {
                        0
                    },
                );
                self.bump_projected(snap, gpu_index, extra);
                u64::from(old_delta_phys).saturating_add(extra)
            } else {
                if new_demand.ram_mib > old_ram {
                    self.subsume_own_idle_cache(&plugin_id, Some(gpu_index), 0, new_demand.ram_mib);
                }
                let freed = u64::from(old_vram.saturating_sub(new_demand.vram_mib))
                    .min(u64::from(old_delta_phys));
                self.decrement_projected(gpu_index, freed);
                u64::from(old_delta_phys).saturating_sub(freed)
            }
        } else {
            if new_demand.ram_mib > old_ram {
                self.subsume_own_idle_cache(&plugin_id, None, 0, new_demand.ram_mib);
            }
            if old_uses_local_gpu && old_delta_phys > 0 {
                self.decrement_projected(gpu_index, u64::from(old_delta_phys));
            }
            0
        };

        let mut expires_at = now + ttl;
        if let Some(max_exp) = max_expires_at {
            expires_at = expires_at.min(max_exp);
        }
        let expires_in_ms = expires_at.saturating_duration_since(now).as_millis() as u64;
        let _ = priority;

        if let Some(lease) = self.leases.get_mut(lease_id) {
            lease.origin_rpc_id = None;
            lease.demand = new_demand.clone();
            lease.delta_phys_mib = u32::try_from(new_delta_phys).unwrap_or(u32::MAX);
            if new_label.is_some() {
                lease.label = new_label;
            }
            lease.ttl = ttl;
            lease.expires_at = expires_at;
            lease.viewer_yielded |= viewer_yielded;
        }
        if old_uses_local_gpu
            && !new_demand.uses_local_gpu()
            && !self.has_active_or_pausing_local_gpu_leases(gpu_index)
        {
            self.projected_used_mib.remove(&gpu_index);
        }

        let parallel_with: Vec<String> = if new_demand.uses_local_gpu() {
            self.leases
                .values()
                .filter(|l| {
                    l.lease_id != lease_id
                        && l.state == LeaseState::Active
                        && l.demand.uses_local_gpu()
                        && l.demand.gpu_index == gpu_index
                        && l.plugin_id != plugin_id
                })
                .map(|l| redact_peer_plugin_id(&l.plugin_id, &l.alias, Some(&plugin_id)))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        } else {
            Vec::new()
        };

        let snapshot = self.snapshot_with(snap, gpu_index, Some(&plugin_id));
        // Clear any armed resume cooldown on paused leases that conflict with this updated lease
        // so cooldown restarts cleanly after this lease releases.
        for lease in self.leases.values_mut() {
            if lease.state == LeaseState::Paused
                && lease.lease_id != lease_id
                && demands_share_dimension(&lease.demand, &new_demand)
            {
                lease.resume_due = None;
            }
        }
        ResourceAcquireResult {
            status: ResourceAcquireStatus::Granted,
            lease_id: Some(lease_id.to_owned()),
            expires_in_ms: Some(expires_in_ms),
            granted: Some(new_demand),
            parallel_with,
            preempted,
            reclaimed,
            viewer_yielded,
            snapshot,
            reason: None,
        }
    }

    fn arm_paused_resumes(&mut self, now: Instant) {
        let due = now + RESUME_COOLDOWN;
        for lease in self.leases.values_mut() {
            if lease.state == LeaseState::Paused && !lease.user_paused && lease.resume_due.is_none()
            {
                lease.resume_due = Some(due);
            }
        }
    }

    fn arm_paused_resumes_immediately_if_uncontested(&mut self, now: Instant) {
        let ids: Vec<String> = self
            .leases
            .values()
            .filter(|l| l.state == LeaseState::Paused && !l.user_paused)
            .map(|l| l.lease_id.clone())
            .collect();
        self.reconcile_unneeded_paused_leases(&ids, now);
    }

    fn reconcile_unneeded_paused_leases(&mut self, lease_ids: &[String], now: Instant) {
        let snap = self.probe.snapshot();
        for lid in lease_ids {
            let Some(lease) = self.leases.get(lid).cloned() else {
                continue;
            };
            if lease.state != LeaseState::Paused || lease.user_paused {
                continue;
            }
            let higher_waiter = self.waiters.iter().any(|w| {
                w.priority > lease.priority && demands_share_dimension(&w.demand, &lease.demand)
            });
            if higher_waiter {
                continue;
            }
            let check = self.evaluate_admission(
                &snap,
                &lease.plugin_id,
                Some(&lease.lease_id),
                &lease.demand,
                lease.resume_priority,
                lease.task_id.as_deref(),
            );
            if check.is_ok() {
                if let Some(entry) = self.leases.get_mut(lid) {
                    entry.resume_due = Some(now);
                }
            }
        }
        self.try_resume_paused_leases(now);
    }

    fn try_resume_paused_leases(&mut self, now: Instant) {
        let mut ready: Vec<String> = self
            .leases
            .values()
            .filter(|l| {
                l.state == LeaseState::Paused
                    && !l.user_paused
                    && l.resume_due.is_some_and(|due| now >= due)
            })
            .map(|l| l.lease_id.clone())
            .collect();
        if ready.is_empty() {
            return;
        }
        ready.sort_by_key(|lid| {
            let l = &self.leases[lid];
            (
                Reverse(l.resume_priority),
                l.acquired_at,
                l.lease_id.clone(),
            )
        });

        let snap = self.probe.snapshot();
        let mut resumed_by_plugin: BTreeMap<(String, u64), Vec<String>> = BTreeMap::new();

        for lid in ready {
            let Some(lease) = self.leases.get(&lid).cloned() else {
                continue;
            };
            if lease.max_expires_at.is_some_and(|max_exp| now >= max_exp) {
                if let Some(removed) = self.leases.remove(&lid) {
                    self.cancel_pending_updates_for_lease(&lid);
                    if removed.demand.uses_local_gpu() {
                        let gpu = removed.demand.gpu_index;
                        self.decrement_projected(gpu, u64::from(removed.delta_phys_mib));
                        if !self.has_active_or_pausing_local_gpu_leases(gpu) {
                            self.projected_used_mib.remove(&gpu);
                        }
                    }
                }
                continue;
            }
            // Never resume while a higher-priority waiter on a conflicting dimension is queued.
            if self.waiters.iter().any(|w| {
                w.priority > lease.resume_priority
                    && demands_share_dimension(&w.demand, &lease.demand)
            }) {
                continue;
            }
            let check = self.evaluate_admission(
                &snap,
                &lease.plugin_id,
                Some(&lease.lease_id),
                &lease.demand,
                lease.resume_priority,
                lease.task_id.as_deref(),
            );
            if check.is_ok() {
                let extra_phys =
                    self.delta_phys_mib(&lease.plugin_id, Some(&lease.lease_id), &lease.demand);
                self.subsume_own_idle_cache(
                    &lease.plugin_id,
                    lease
                        .demand
                        .uses_local_gpu()
                        .then_some(lease.demand.gpu_index),
                    if lease.demand.uses_local_gpu() {
                        lease.demand.vram_mib
                    } else {
                        0
                    },
                    lease.demand.ram_mib,
                );
                if lease.demand.uses_local_gpu() && extra_phys > 0 {
                    self.bump_projected(&snap, lease.demand.gpu_index, extra_phys);
                }
                if let Some(entry) = self.leases.get_mut(&lid) {
                    entry.state = LeaseState::Active;
                    entry.delta_phys_mib = entry
                        .delta_phys_mib
                        .saturating_add(u32::try_from(extra_phys).unwrap_or(u32::MAX));
                    entry.retained_vram_mib = 0;
                    entry.retained_ram_mib = 0;
                    entry.preempted_by = None;
                    entry.resume_due = None;
                    entry.resume_priority = entry.priority;
                    let mut next_exp = now + entry.ttl;
                    if let Some(max_exp) = entry.max_expires_at {
                        next_exp = next_exp.min(max_exp);
                    }
                    entry.expires_at = next_exp;
                    resumed_by_plugin
                        .entry((entry.plugin_id.clone(), entry.worker_gen))
                        .or_default()
                        .push(entry.lease_id.clone());
                }
            } else if check.gpu_conflict || check.ram_conflict {
                // Stage 1 reclaim for a paused lease (including Background) blocked by a peer's IdleCacheEntry.
                let gpu = lease.demand.gpu_index;
                let any_in_flight = self.idle_caches.values().any(|c| {
                    c.reclaim_in_flight
                        && c.plugin_id != lease.plugin_id
                        && ((check.gpu_conflict && c.gpu_index == gpu && c.retained_vram_mib > 0)
                            || (check.ram_conflict && c.retained_ram_mib > 0))
                });
                if !any_in_flight {
                    let urgent = lease.resume_priority >= ResourcePriority::Active;
                    let candidates = self.select_reclaim_candidates(
                        &lease.plugin_id,
                        &lease.demand,
                        check,
                        urgent,
                        now,
                    );
                    let owner_label = lease.label.clone().unwrap_or_else(|| lease.alias.clone());
                    for cand in candidates {
                        let key = (cand.plugin_id.clone(), cand.gpu_index);
                        if let Some(entry) = self.idle_caches.get_mut(&key) {
                            entry.reclaim_in_flight = true;
                            entry.reclaim_deadline = Some(now + RECLAIM_TIMEOUT);
                            entry.last_reclaim_urgent = urgent;
                        }
                        self.pending_actions.push_back(BrokerAction::SendReclaim {
                            plugin_id: cand.plugin_id,
                            worker_gen: cand.worker_gen,
                            params: ResourceReclaimParams {
                                gpu_index: cand.gpu_index,
                                reason: format!(
                                    "Reclaiming idle GPU cache to resume {owner_label}"
                                ),
                                requested_by: owner_label.clone(),
                                target_vram_mib: 0,
                                urgent,
                                deadline_ms: DEFAULT_RESOURCE_PAUSE_DEADLINE_MS,
                            },
                            timeout: RECLAIM_TIMEOUT,
                        });
                    }
                }
            }
        }

        for ((plugin_id, worker_gen), lease_ids) in resumed_by_plugin {
            let seq = self.next_plugin_seq(&plugin_id);
            self.pending_actions.push_back(BrokerAction::SendResume {
                plugin_id,
                worker_gen,
                params: ResourceResumeParams {
                    seq,
                    lease_ids,
                    reason: "GPU capacity available".to_owned(),
                },
            });
        }
    }

    fn cancel_pending_updates_for_lease(&mut self, lease_id: &str) {
        self.cancel_pending_updates_for_lease_with_reason(
            lease_id,
            "Lease released while update was waiting",
        );
    }

    fn cancel_pending_updates_for_lease_with_reason(&mut self, lease_id: &str, reason: &str) {
        let mut cancelled = Vec::new();
        self.waiters.retain(|w| {
            if w.update_lease_id.as_deref() == Some(lease_id) {
                cancelled.push(w.clone());
                false
            } else {
                true
            }
        });
        for waiter in cancelled {
            let result = self.failed_result(
                ResourceAcquireStatus::Cancelled,
                &waiter.caller.plugin_id,
                waiter.demand.gpu_index,
                Some(reason.to_owned()),
            );
            self.pending_actions.push_back(BrokerAction::ReplyAcquire {
                plugin_id: waiter.caller.plugin_id,
                worker_gen: waiter.caller.worker_gen,
                rpc_id: waiter.caller.rpc_id,
                result,
            });
        }
    }

    fn bump_projected(&mut self, snap: &HardwareSnapshot, gpu_index: u16, delta_phys: u64) {
        let Some(reading) = snap.gpus.get(&gpu_index) else {
            return;
        };
        if reading.source == GpuVramSource::Override {
            return;
        }
        let Some(free_mib) = reading.free_mib else {
            return;
        };
        let u_driver = u64::from(reading.total_mib).saturating_sub(u64::from(free_mib));
        let entry = self.projected_used_mib.entry(gpu_index).or_insert(0);
        *entry = (*entry)
            .max(u_driver)
            .saturating_add(delta_phys)
            .min(u64::from(reading.total_mib));
    }

    fn decrement_projected(&mut self, gpu_index: u16, freed: u64) {
        if let Some(entry) = self.projected_used_mib.get_mut(&gpu_index) {
            *entry = entry.saturating_sub(freed);
        }
    }

    fn next_plugin_seq(&mut self, plugin_id: &str) -> u64 {
        let entry = self
            .plugin_control_seq
            .entry(plugin_id.to_owned())
            .or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    fn update_probe_interest(&self) {
        let active = self.leases.values().any(|l| l.demand.uses_local_gpu())
            || self.waiters.iter().any(|w| w.demand.uses_local_gpu())
            || !self.idle_caches.is_empty();
        self.probe.set_active_interest(active);
    }

    fn failed_result(
        &self,
        status: ResourceAcquireStatus,
        caller_plugin: &str,
        gpu_index: u16,
        reason: Option<String>,
    ) -> ResourceAcquireResult {
        ResourceAcquireResult {
            status,
            lease_id: None,
            expires_in_ms: None,
            granted: None,
            parallel_with: Vec::new(),
            preempted: Vec::new(),
            reclaimed: Vec::new(),
            viewer_yielded: false,
            snapshot: self.snapshot(gpu_index, Some(caller_plugin)),
            reason,
        }
    }

    fn busy_reason(
        &self,
        snap: &HardwareSnapshot,
        plugin_id: &str,
        update_lease_id: Option<&str>,
        demand: &ResourceDemand,
        priority: ResourcePriority,
    ) -> String {
        let check =
            self.evaluate_admission(snap, plugin_id, update_lease_id, demand, priority, None);
        if check.viewer_busy {
            "Viewer busy".to_owned()
        } else if check.excl_conflict {
            "GPU is exclusively reserved".to_owned()
        } else if check.gpu_conflict {
            let any_non_lending = self.viewers.values().any(|v| v.connected && !v.lend);
            if any_non_lending && demand.gpu_index == 0 {
                "Waiting for viewer VRAM (press Y to lend)".to_owned()
            } else {
                "GPU VRAM currently occupied".to_owned()
            }
        } else if check.ram_conflict {
            "Host RAM currently occupied".to_owned()
        } else if check.cpu_conflict {
            "CPU slots currently occupied".to_owned()
        } else {
            "Waiting behind queued resource request".to_owned()
        }
    }
}

#[derive(Clone, Copy)]
struct ActiveGpuCount {
    count: usize,
    any_exclusive: bool,
}

fn clamp_ttl(priority: ResourcePriority, ttl_ms: u64) -> Duration {
    let max_ms = if priority == ResourcePriority::Interactive {
        MAX_INTERACTIVE_TTL_MS
    } else {
        MAX_RESOURCE_TTL_MS
    };
    Duration::from_millis(ttl_ms.clamp(MIN_RESOURCE_TTL_MS, max_ms))
}

fn demands_share_dimension(a: &ResourceDemand, b: &ResourceDemand) -> bool {
    (a.uses_local_gpu() && b.uses_local_gpu() && a.gpu_index == b.gpu_index)
        || (a.ram_mib > 0 && b.ram_mib > 0)
        || (a.cpu_slots > 0 && b.cpu_slots > 0)
}

fn sanitize_label(label: Option<String>) -> Result<Option<String>, ResourceRpcError> {
    let Some(raw) = label else {
        return Ok(None);
    };
    let cleaned: String = raw.chars().filter(|ch| !ch.is_control()).collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() <= MAX_LABEL_BYTES {
        return Ok(Some(trimmed.to_owned()));
    }
    let mut end = MAX_LABEL_BYTES;
    while !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    Ok(Some(trimmed[..end].to_owned()))
}

fn validate_task_id(
    alias: &str,
    task_id: Option<String>,
) -> Result<Option<String>, ResourceRpcError> {
    let Some(task_id) = task_id else {
        return Ok(None);
    };
    if task_id.is_empty() || task_id.len() > MAX_TASK_ID_BYTES {
        return Err(ResourceRpcError::invalid_params(
            "task_id must be 1..=128 bytes",
        ));
    }
    if task_id.chars().any(char::is_control) {
        return Err(ResourceRpcError::invalid_params(
            "task_id must not contain control characters",
        ));
    }
    let expected_prefix = format!("{alias}:");
    if alias.is_empty() || task_id.starts_with("core:") || !task_id.starts_with(&expected_prefix) {
        return Err(ResourceRpcError::invalid_params(format!(
            "task_id must be scoped with caller prefix '{expected_prefix}'"
        )));
    }
    Ok(Some(task_id))
}

fn redact_peer_plugin_id(plugin_id: &str, alias: &str, caller_plugin_id: Option<&str>) -> String {
    if caller_plugin_id.is_none_or(|caller| caller == plugin_id) {
        plugin_id.to_owned()
    } else if plugin_id.starts_with("path:") {
        format!("path:<{alias}>")
    } else {
        plugin_id.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        gpu: Mutex<Option<GpuMemoryReading>>,
        ram: Mutex<(Option<u32>, Option<u32>)>,
    }

    impl MockBackend {
        fn new(total_vram: u32, free_vram: u32, ram_total: u32) -> Arc<Self> {
            Arc::new(Self {
                gpu: Mutex::new(Some(GpuMemoryReading {
                    total_mib: total_vram,
                    free_mib: Some(free_vram),
                    source: GpuVramSource::Nvml,
                })),
                ram: Mutex::new((Some(ram_total), Some(ram_total))),
            })
        }

        fn set_free_vram(&self, free_vram: u32) {
            if let Some(gpu) = self.gpu.lock().unwrap().as_mut() {
                gpu.free_mib = Some(free_vram);
            }
        }
    }

    impl HardwareProbeBackend for MockBackend {
        fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading> {
            (gpu_index == 0)
                .then(|| *self.gpu.lock().unwrap())
                .flatten()
        }

        fn probe_ram(&self) -> (Option<u32>, Option<u32>) {
            *self.ram.lock().unwrap()
        }
    }

    fn caller(plugin_id: &str, alias: &str, rpc_id: u64) -> AcquireCaller {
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

    fn gpu_demand(vram_mib: u32) -> ResourceDemand {
        ResourceDemand {
            vram_mib,
            already_resident_vram_mib: 0,
            ram_mib: 0,
            cpu_slots: 0,
            gpu_exclusive: false,
            gpu_index: 0,
            device: ResourceDevice::LocalGpu,
        }
    }

    fn override_table(total_vram: u32, headroom: u32, ram_mib: u32) -> ResourceTable {
        let probe = ResourceProbe::with_override(ResourceConfig {
            gpu_vram_mib: Some(total_vram),
            gpu_headroom_mib: Some(headroom),
            ram_mib: Some(ram_mib),
            ram_headroom_mib: Some(1024),
            cpu_limit: Some(8),
        });
        ResourceTable::new(8, probe)
    }

    #[test]
    fn parses_nvidia_smi_csv_proc_meminfo_and_sysfs_cards() {
        let csv = "0, 24576, 20100\n1, 16384, 15000\n";
        let g0 = parse_nvidia_smi_csv(csv, 0).unwrap();
        assert_eq!(g0.total_mib, 24576);
        assert_eq!(g0.free_mib, Some(20100));
        assert_eq!(g0.source, GpuVramSource::NvidiaSmi);
        let g1 = parse_nvidia_smi_csv(csv, 1).unwrap();
        assert_eq!(g1.total_mib, 16384);
        assert!(parse_nvidia_smi_csv(csv, 2).is_none());

        let meminfo = "MemTotal:       65536000 kB\nMemFree:        10000000 kB\nMemAvailable:   32768000 kB\n";
        assert_eq!(parse_proc_meminfo(meminfo), (Some(64000), Some(32000)));

        let dir = tempfile::tempdir().unwrap();
        // Connector directory should be ignored.
        std::fs::create_dir_all(dir.path().join("card0-DP-1/device")).unwrap();
        std::fs::write(
            dir.path().join("card0-DP-1/device/mem_info_vram_total"),
            format!("{}", 99 * 1024 * MIB),
        )
        .unwrap();
        // Card 0: 8 GiB, 2 GiB used.
        std::fs::create_dir_all(dir.path().join("card0/device")).unwrap();
        std::fs::write(
            dir.path().join("card0/device/mem_info_vram_total"),
            format!("{}", 8192 * MIB),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("card0/device/mem_info_vram_used"),
            format!("{}", 2048 * MIB),
        )
        .unwrap();
        // Card 1: 16 GiB, 4 GiB used -> should sort first as discrete GPU 0.
        std::fs::create_dir_all(dir.path().join("card1/device")).unwrap();
        std::fs::write(
            dir.path().join("card1/device/mem_info_vram_total"),
            format!("{}", 16384 * MIB),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("card1/device/mem_info_vram_used"),
            format!("{}", 4096 * MIB),
        )
        .unwrap();

        let top = read_sysfs_gpu_in(dir.path(), 0).unwrap();
        assert_eq!(top.total_mib, 16384);
        assert_eq!(top.free_mib, Some(12288));
        assert_eq!(top.source, GpuVramSource::Sysfs);
        let second = read_sysfs_gpu_in(dir.path(), 1).unwrap();
        assert_eq!(second.total_mib, 8192);
        assert_eq!(second.free_mib, Some(6144));
    }

    #[test]
    fn parallel_coexistence_when_vram_fits_and_exclusive_blocks() {
        let now = Instant::now();
        let mut table = override_table(24576, 2048, 65536);
        // 6 GiB viewer -> 16 GiB usable.
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    unyielded_budget_mib: 6144,
                    quiet: true,
                    ..Default::default()
                },
            )]),
            now,
        );

        let r1 = table
            .acquire(
                caller("builtin:embeddings", "embeddings", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(2048),
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let AcquireOutcome::Immediate(res1) = r1 else {
            panic!("expected immediate grant");
        };
        assert_eq!(res1.status, ResourceAcquireStatus::Granted);

        let r2 = table
            .acquire(
                caller("builtin:runner", "runner", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(6144),
                    priority: ResourcePriority::Active,
                    yieldable: false,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let AcquireOutcome::Immediate(res2) = r2 else {
            panic!("expected parallel grant");
        };
        assert_eq!(res2.status, ResourceAcquireStatus::Granted);
        assert_eq!(res2.parallel_with, vec!["builtin:embeddings"]);
        assert_eq!(table.resource_summary().unwrap().parallel_gpu_tasks, 2);

        // Exclusive request cannot run alongside active leases even with 8 GiB free.
        let r3 = table
            .acquire(
                caller("builtin:exclusive", "excl", 1),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 2048,
                        gpu_exclusive: true,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 0,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let AcquireOutcome::Immediate(res3) = r3 else {
            panic!("expected immediate busy");
        };
        assert_eq!(res3.status, ResourceAcquireStatus::Busy);
    }

    #[test]
    fn tight_vram_runs_three_stage_contention_in_strict_order() {
        let now = Instant::now();
        // 24 GiB GPU, 2 GiB headroom, 6 GiB lending viewer -> 16 GiB usable initially.
        let mut table = override_table(24576, 2048, 65536);
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    committed_vram_mib: Some(6144),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now,
        );

        // Plugin C acquires 4 GiB and releases keeping 4 GiB idle cache.
        let AcquireOutcome::Immediate(c_grant) = table
            .acquire(
                caller("builtin:cache_holder", "cache", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(4096),
                    priority: ResourcePriority::Active,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!("expected grant");
        };
        table.release(
            "builtin:cache_holder",
            "cache",
            1,
            true,
            ResourceReleaseParams {
                lease_id: c_grant.lease_id,
                retained_vram_mib: 4096,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now,
        );

        // Plugin B holds 4 GiB active Background yieldable lease.
        let AcquireOutcome::Immediate(_) = table
            .acquire(
                caller("builtin:embeddings", "embeddings", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(4096),
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!("expected grant");
        };
        table.drain_broker_actions();

        // Plugin A requests 18 GiB (Active) -> needs reclaim (4 GiB) -> pause (4 GiB) -> viewer yield (to 4 GiB).
        let outcome = table
            .acquire(
                caller("builtin:heavy", "heavy", 7),
                ResourceAcquireParams {
                    demand: gpu_demand(18432),
                    priority: ResourcePriority::Active,
                    label: Some("Heavy job".into()),
                    wait_timeout_ms: 15_000,
                    viewer_yield: ViewerYieldPolicy::IfNeeded,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        assert_eq!(outcome, AcquireOutcome::Pending);

        // Stage 1 ONLY: SendReclaim on cache_holder (no Pause or HostYield yet!).
        let actions = table.drain_broker_actions();
        assert_eq!(
            actions.len(),
            1,
            "expected only Stage 1 reclaim: {actions:?}"
        );
        assert!(matches!(
            &actions[0],
            BrokerAction::SendReclaim { plugin_id, params, .. }
            if plugin_id == "builtin:cache_holder" && params.urgent
        ));

        // Complete Stage 1 reclaim -> should now trigger Stage 2 SendPause on embeddings!
        table.complete_reclaim(
            "builtin:cache_holder",
            1,
            0,
            ResourceReclaimResult {
                released_vram_mib: 4096,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                retry_after_ms: None,
                message: None,
            },
            now + Duration::from_millis(50),
        );
        let actions = table.drain_broker_actions();
        assert_eq!(actions.len(), 1, "expected only Stage 2 pause: {actions:?}");
        let pause_seq = match &actions[0] {
            BrokerAction::SendPause {
                plugin_id, params, ..
            } => {
                assert_eq!(plugin_id, "builtin:embeddings");
                params.seq
            }
            other => panic!("expected SendPause, got {other:?}"),
        };

        // Complete Stage 2 pause -> still 2 GiB short of 18 GiB with 6 GiB viewer -> Stage 3 minimal SetHostYield!
        table.complete_pause(
            "builtin:embeddings",
            1,
            pause_seq,
            ResourcePauseResult {
                paused: true,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                message: None,
            },
            now + Duration::from_millis(100),
        );
        let actions = table.drain_broker_actions();
        assert_eq!(
            actions.len(),
            1,
            "expected Stage 3 SetHostYield: {actions:?}"
        );
        let expected_cap = 24576 - 2048 - 18432; // 4096 MiB minimal cap!
        let yield_seq = match &actions[0] {
            BrokerAction::SetHostYield { notice } => {
                assert_eq!(notice.evict_to_mib, Some(expected_cap));
                assert_eq!(notice.active_jobs, 0);
                notice.yield_request.unwrap()
            }
            other => panic!("expected SetHostYield, got {other:?}"),
        };

        // Viewer finishes evicting to 4096 MiB -> sync_viewers grants Heavy job!
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: expected_cap,
                    committed_vram_mib: Some(expected_cap),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now + Duration::from_millis(200),
        );
        table.on_host_yield_ack(yield_seq, now + Duration::from_millis(200));
        let actions = table.drain_broker_actions();
        let heavy_lease = actions
            .iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire {
                    plugin_id, result, ..
                } if plugin_id == "builtin:heavy" => {
                    assert_eq!(result.status, ResourceAcquireStatus::Granted);
                    assert!(result.viewer_yielded);
                    assert!(result
                        .reclaimed
                        .contains(&"builtin:cache_holder".to_owned()));
                    assert!(result.preempted.contains(&"builtin:embeddings".to_owned()));
                    result.lease_id.clone()
                }
                _ => None,
            })
            .expect("heavy job granted");

        // Releasing heavy job clears host yield immediately, and resumes embeddings after RESUME_COOLDOWN.
        let release_time = now + Duration::from_millis(500);
        table.release(
            "builtin:heavy",
            "heavy",
            1,
            true,
            ResourceReleaseParams {
                lease_id: Some(heavy_lease),
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            release_time,
        );
        let actions = table.drain_broker_actions();
        assert!(actions.contains(&BrokerAction::ClearHostYield));
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, BrokerAction::SendResume { .. })),
            "must wait RESUME_COOLDOWN before resuming"
        );

        // Before cooldown expires: still paused.
        table.expire_and_tick(release_time + Duration::from_millis(1_000));
        assert!(table.drain_broker_actions().is_empty());

        // After RESUME_COOLDOWN: SendResume emitted with monotonic seq > pause_seq!
        table.expire_and_tick(release_time + RESUME_COOLDOWN + Duration::from_millis(1));
        let actions = table.drain_broker_actions();
        assert!(actions.iter().any(|a| matches!(
            a,
            BrokerAction::SendResume { plugin_id, params, .. }
            if plugin_id == "builtin:embeddings" && params.seq > pause_seq
        )));
    }

    #[test]
    fn own_idle_cache_self_subsumes_without_double_counting() {
        let now = Instant::now();
        // 16 GiB GPU, 1 GiB headroom -> 15 GiB usable (no viewer).
        let mut table = override_table(16384, 1024, 32768);
        let AcquireOutcome::Immediate(first) = table
            .acquire(
                caller("builtin:gen", "gen", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(12288),
                    priority: ResourcePriority::Active,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!("expected grant");
        };
        // Release retaining 10 GiB warm checkpoint.
        table.release(
            "builtin:gen",
            "gen",
            1,
            true,
            ResourceReleaseParams {
                lease_id: first.lease_id,
                retained_vram_mib: 10240,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now,
        );
        // Without self-subsumption, 10240 + 12288 = 22528 > 15360 would fail ExceedsCapacity!
        let AcquireOutcome::Immediate(second) = table
            .acquire(
                caller("builtin:gen", "gen", 2),
                ResourceAcquireParams {
                    demand: gpu_demand(12288),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 0,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!("expected self-subsuming immediate grant");
        };
        assert_eq!(second.status, ResourceAcquireStatus::Granted);
        assert!(table.idle_caches().is_empty());
    }

    #[test]
    fn ab_ba_hold_and_wait_deadlock_rejected_immediately() {
        let now = Instant::now();
        // 22 GiB total, 2 GiB headroom -> 20 GiB usable.
        let mut table = override_table(22528, 2048, 32768);

        // Plugin A acquires 10 GiB; Plugin B acquires 10 GiB (parallel, 0 left).
        let AcquireOutcome::Immediate(a1) = table
            .acquire(
                caller("builtin:a", "a", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    priority: ResourcePriority::Active,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(a1.status, ResourceAcquireStatus::Granted);

        let AcquireOutcome::Immediate(b1) = table
            .acquire(
                caller("builtin:b", "b", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    priority: ResourcePriority::Active,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(b1.status, ResourceAcquireStatus::Granted);

        // Plugin A waits for a second 10 GiB lease -> A waits on B (no cycle yet).
        assert_eq!(
            table
                .acquire(
                    caller("builtin:a", "a", 2),
                    ResourceAcquireParams {
                        demand: gpu_demand(10240),
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 60_000,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );

        // Plugin B waits for a second 10 GiB lease -> cycle A -> B -> A detected immediately!
        let b2 = table
            .acquire(
                caller("builtin:b", "b", 2),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 60_000,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let AcquireOutcome::Immediate(res) = b2 else {
            panic!("expected immediate DeadlockAvoided");
        };
        assert_eq!(res.status, ResourceAcquireStatus::DeadlockAvoided);
    }

    #[test]
    fn paused_false_keeps_vram_reserved_and_timeout_emits_reset() {
        let now = Instant::now();
        let mut table = override_table(16384, 2048, 32768); // 14336 MiB usable.
        let AcquireOutcome::Immediate(_) = table
            .acquire(
                caller("builtin:stubborn", "stubborn", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        table.drain_broker_actions();

        assert_eq!(
            table
                .acquire(
                    caller("builtin:active", "active", 1),
                    ResourceAcquireParams {
                        demand: gpu_demand(10240),
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 15_000,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        let actions = table.drain_broker_actions();
        let seq = match &actions[0] {
            BrokerAction::SendPause { params, .. } => params.seq,
            other => panic!("expected SendPause, got {other:?}"),
        };

        // Victim returns `{ paused: false }` -> must retain 8192 MiB and NOT grant active!
        table.complete_pause(
            "builtin:stubborn",
            1,
            seq,
            ResourcePauseResult {
                paused: false,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                message: Some("busy".into()),
            },
            now + Duration::from_millis(50),
        );
        let actions = table.drain_broker_actions();
        assert!(
            actions.is_empty(),
            "must not grant or re-pause: {actions:?}"
        );
        assert_eq!(table.resource_summary().unwrap().plugins_vram_mib, 8192);

        // Now test 8 s pause timeout on a second yieldable plugin -> emits ResetPlugin.
        let mut table2 = override_table(16384, 2048, 32768);
        table2
            .acquire(
                caller("builtin:wedged", "wedged", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        table2
            .acquire(
                caller("builtin:active", "active", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 15_000,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        table2.drain_broker_actions();
        table2.expire_and_tick(now + PAUSE_DRAIN_TIMEOUT);
        let actions = table2.drain_broker_actions();
        assert!(actions.iter().any(|a| matches!(
            a,
            BrokerAction::ResetPlugin { plugin_id, .. } if plugin_id == "builtin:wedged"
        )));
    }

    #[test]
    fn retry_after_ms_cooldown_prevents_reclaim_spin_loops() {
        let now = Instant::now();
        let mut table = override_table(16384, 2048, 32768);
        let AcquireOutcome::Immediate(g) = table
            .acquire(
                caller("builtin:holder", "holder", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    priority: ResourcePriority::Active,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        table.release(
            "builtin:holder",
            "holder",
            1,
            true,
            ResourceReleaseParams {
                lease_id: g.lease_id,
                retained_vram_mib: 10240,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now,
        );
        table.drain_broker_actions();

        assert_eq!(
            table
                .acquire(
                    caller("builtin:bg", "bg", 1),
                    ResourceAcquireParams {
                        demand: gpu_demand(6144),
                        priority: ResourcePriority::Background,
                        wait_timeout_ms: 15_000,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        assert_eq!(table.drain_broker_actions().len(), 1);

        // Holder declines with retry_after_ms = 5000.
        table.complete_reclaim(
            "builtin:holder",
            1,
            0,
            ResourceReclaimResult {
                released_vram_mib: 0,
                retained_vram_mib: 10240,
                retained_ram_mib: 0,
                retry_after_ms: Some(5000),
                message: None,
            },
            now + Duration::from_millis(100),
        );
        assert!(table.drain_broker_actions().is_empty());

        // Ticking before cooldown elapses does NOT resend reclaim.
        table.expire_and_tick(now + Duration::from_secs(3));
        assert!(table.drain_broker_actions().is_empty());

        // Ticking after cooldown elapses retries reclaim cleanly.
        table.expire_and_tick(now + Duration::from_secs(6));
        let actions = table.drain_broker_actions();
        assert!(actions
            .iter()
            .any(|a| matches!(a, BrokerAction::SendReclaim { plugin_id, .. } if plugin_id == "builtin:holder")));
    }

    #[test]
    fn physical_projected_used_prevents_unmaterialized_parallel_oom_and_allows_warm_weights() {
        let now = Instant::now();
        // 24 GiB GPU, 2 GiB headroom, 4 GiB viewer + 6 GiB external app + 512 MiB OS -> F = 13824.
        let backend = MockBackend::new(24576, 13824, 65536);
        let probe = ResourceProbe::with_backend(
            ResourceConfig {
                gpu_headroom_mib: Some(2048),
                ..Default::default()
            },
            Arc::clone(&backend) as Arc<dyn HardwareProbeBackend>,
        );
        let mut table = ResourceTable::new(8, probe);
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 4096,
                    committed_vram_mib: Some(4096),
                    unyielded_budget_mib: 4096,
                    quiet: true,
                    ..Default::default()
                },
            )]),
            now,
        );

        // Job 1 (8192 MiB) fits: U_driver=10752, 10752 + 8192 + 512 = 19456 <= 24576.
        let AcquireOutcome::Immediate(j1) = table
            .acquire(
                caller("builtin:j1", "j1", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 0,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(j1.status, ResourceAcquireStatus::Granted);

        // Job 2 (8192 MiB) arrives before Job 1 allocates (F is still 13824!)
        // High-water projected_used = 18944 -> 18944 + 8192 + 512 = 27648 > 24576 -> blocked!
        let AcquireOutcome::Immediate(j2) = table
            .acquire(
                caller("builtin:j2", "j2", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 0,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(j2.status, ResourceAcquireStatus::Busy);

        // Warm weights (`already_resident_vram_mib`) avoid double-counting against F!
        backend.set_free_vram(13312); // RTX-like warm scenario on 32 GiB
        let backend32 = MockBackend::new(32768, 13312, 65536);
        let mut table32 = ResourceTable::new(
            8,
            ResourceProbe::with_backend(
                ResourceConfig {
                    gpu_headroom_mib: Some(2048),
                    ..Default::default()
                },
                backend32,
            ),
        );
        table32.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    committed_vram_mib: Some(6144),
                    unyielded_budget_mib: 6144,
                    quiet: true,
                    ..Default::default()
                },
            )]),
            now,
        );
        let AcquireOutcome::Immediate(warm) = table32
            .acquire(
                caller("builtin:warm", "warm", 1),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 12288,
                        already_resident_vram_mib: 9216,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 0,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(warm.status, ResourceAcquireStatus::Granted);
    }

    #[test]
    fn remote_gpu_bypasses_local_vram_and_disabled_gpu_rejects_local() {
        let now = Instant::now();
        let mut table = override_table(0, 0, 32768);

        // Local GPU request (even vram_mib=0, gpu_exclusive=true) is rejected when total_vram == Some(0).
        let local = table
            .acquire(
                caller("builtin:local", "local", 1),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 0,
                        gpu_exclusive: true,
                        device: ResourceDevice::LocalGpu,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 0,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let AcquireOutcome::Immediate(local_res) = local else {
            panic!();
        };
        assert_eq!(local_res.status, ResourceAcquireStatus::ExceedsCapacity);

        // Remote GPU request without permissions.gpu succeeds and skips local VRAM accounting!
        let mut remote_caller = caller("builtin:remote", "remote", 1);
        remote_caller.can_gpu = false;
        let remote = table
            .acquire(
                remote_caller,
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 24576,
                        ram_mib: 512,
                        cpu_slots: 1,
                        gpu_exclusive: true,
                        gpu_index: 0,
                        device: ResourceDevice::RemoteGpu,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 0,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let AcquireOutcome::Immediate(remote_res) = remote else {
            panic!();
        };
        assert_eq!(remote_res.status, ResourceAcquireStatus::Granted);
        assert_eq!(table.resource_summary().unwrap().plugins_vram_mib, 0);
        assert_eq!(table.resource_summary().unwrap().plugins_ram_mib, 512);
    }

    #[test]
    fn validation_enforces_zero_demand_task_scope_gpu_index_freeze_and_eviction() {
        let now = Instant::now();
        let mut table = override_table(16384, 1024, 32768);

        // Zero demand rejected.
        assert_eq!(
            table
                .acquire(
                    caller("builtin:p", "p", 1),
                    ResourceAcquireParams::default(),
                    now,
                )
                .unwrap_err()
                .code,
            RpcError::INVALID_PARAMS
        );

        // Foreign task_id rejected.
        assert_eq!(
            table
                .acquire(
                    caller("builtin:p", "p", 2),
                    ResourceAcquireParams {
                        demand: gpu_demand(1024),
                        task_id: Some("embeddings:embeddings".into()),
                        ..Default::default()
                    },
                    now,
                )
                .unwrap_err()
                .code,
            RpcError::INVALID_PARAMS
        );

        // Valid lease + frozen gpu_index on update.
        let AcquireOutcome::Immediate(granted) = table
            .acquire(
                caller("builtin:p", "p", 3),
                ResourceAcquireParams {
                    demand: gpu_demand(2048),
                    task_id: Some("p:job".into()),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let lid = granted.lease_id.unwrap();
        assert_eq!(
            table
                .update(
                    caller("builtin:p", "p", 4),
                    ResourceUpdateParams {
                        lease_id: lid.clone(),
                        demand: ResourceDemand {
                            vram_mib: 2048,
                            gpu_index: 1,
                            ..Default::default()
                        },
                        label: None,
                        wait_timeout_ms: 0,
                        ttl_ms: 60_000,
                        viewer_yield: ViewerYieldPolicy::IfNeeded,
                    },
                    now,
                )
                .unwrap_err()
                .code,
            RpcError::INVALID_PARAMS
        );

        // Disconnect eviction clears leases, waiters, and idle caches cleanly.
        table.evict_plugin("builtin:p", 1, now);
        assert!(table.lease_views().is_empty());
        assert_eq!(table.resource_summary().unwrap().plugins_vram_mib, 0);
    }

    #[test]
    fn live_resource_probe_drops_and_joins_worker_without_leaking() {
        use std::sync::atomic::AtomicUsize;

        struct CountingBackend {
            calls: AtomicUsize,
        }
        impl HardwareProbeBackend for CountingBackend {
            fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading> {
                if gpu_index == 0 {
                    let n = self.calls.fetch_add(1, Ordering::SeqCst) as u32;
                    Some(GpuMemoryReading {
                        total_mib: 16384,
                        free_mib: Some(12000u32.saturating_sub(n)),
                        source: GpuVramSource::Nvml,
                    })
                } else {
                    None
                }
            }
            fn probe_ram(&self) -> (Option<u32>, Option<u32>) {
                (Some(32768), Some(16384))
            }
        }

        let backend = Arc::new(CountingBackend {
            calls: AtomicUsize::new(0),
        });
        let probe = ResourceProbe::with_live_backend(
            ResourceConfig::default(),
            Arc::clone(&backend) as Arc<dyn HardwareProbeBackend>,
        );
        probe.set_active_interest(true);
        probe.request_refresh();
        let deadline = Instant::now() + Duration::from_secs(2);
        while backend.calls.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(backend.calls.load(Ordering::SeqCst) >= 2);
        // Dropping the last ResourceProbe handle must wake and join the worker thread
        // cleanly without self-joining or leaking the backend Arc.
        drop(probe);
        assert_eq!(Arc::strong_count(&backend), 1);
    }

    #[test]
    fn lower_priority_acquire_cannot_bypass_queued_higher_priority_waiter() {
        let now = Instant::now();
        // 16 GiB GPU, 1 GiB headroom -> 15 GiB usable.
        let mut table = override_table(16384, 1024, 32768);
        // Peer holds 10 GiB non-yieldable Active lease (5 GiB remains free).
        let AcquireOutcome::Immediate(first) = table
            .acquire(
                caller("builtin:holder", "holder", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    priority: ResourcePriority::Active,
                    yieldable: false,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(first.status, ResourceAcquireStatus::Granted);

        // Higher-priority Interactive waiter queues for 8 GiB (blocked by holder).
        let queued = table
            .acquire(
                caller("builtin:urgent", "urgent", 2),
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    priority: ResourcePriority::Interactive,
                    wait_timeout_ms: 10_000,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        assert_eq!(queued, AcquireOutcome::Pending);

        // New Background acquire for 2 GiB (which would fit in the remaining 5 GiB)
        // MUST NOT bypass the queued Interactive waiter!
        let AcquireOutcome::Immediate(bg) = table
            .acquire(
                caller("builtin:bg", "bg", 3),
                ResourceAcquireParams {
                    demand: gpu_demand(2048),
                    priority: ResourcePriority::Background,
                    wait_timeout_ms: 0,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!("wait_timeout_ms=0 must resolve immediately as Busy");
        };
        assert_eq!(bg.status, ResourceAcquireStatus::Busy);
    }

    #[test]
    fn reconcile_host_yield_gates_peer_blocked_preserves_unknown_vram_and_ignores_idle_caches() {
        let now = Instant::now();
        // Part A: Peer-blocked waiter must NOT crush viewer to 0 MiB.
        let mut table = override_table(24576, 2048, 65536);
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    committed_vram_mib: Some(6144),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now,
        );
        // Non-yieldable peer holds 16 GiB (with 2 GiB headroom + 6 GiB viewer = 24 GiB).
        let AcquireOutcome::Immediate(peer) = table
            .acquire(
                caller("builtin:peer", "peer", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(16384),
                    priority: ResourcePriority::Active,
                    yieldable: false,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(peer.status, ResourceAcquireStatus::Granted);
        table.drain_broker_actions();

        // Waiter wants 10 GiB (2 GiB headroom + 16 GiB peer + 10 GiB waiter = 28 GiB > 24 GiB!).
        // Even crushing viewer to 0 MiB cannot admit this waiter -> must emit NO SetHostYield!
        let queued = table
            .acquire(
                caller("builtin:waiter", "waiter", 2),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 10_000,
                    viewer_yield: ViewerYieldPolicy::IfNeeded,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        assert_eq!(queued, AcquireOutcome::Pending);
        assert!(
            !table
                .drain_broker_actions()
                .iter()
                .any(|a| matches!(a, BrokerAction::SetHostYield { .. })),
            "peer-blocked waiter must not crush viewer"
        );

        // Part B: Releasing an active lease with large retained idle cache must clear host yield
        // (never trapping viewer yielded on idle caches) and reclaim the idle cache if needed.
        table.evict_plugin("builtin:waiter", 1, now);
        table.evict_plugin("builtin:peer", 1, now);
        table.drain_broker_actions();
        // Acquire 18 GiB (needs viewer yield to 4 GiB).
        let q = table
            .acquire(
                caller("builtin:heavy", "heavy", 3),
                ResourceAcquireParams {
                    demand: gpu_demand(18432),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 10_000,
                    viewer_yield: ViewerYieldPolicy::IfNeeded,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        assert_eq!(q, AcquireOutcome::Pending);
        let actions = table.drain_broker_actions();
        assert!(actions
            .iter()
            .any(|a| matches!(a, BrokerAction::SetHostYield { .. })));
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 4096,
                    committed_vram_mib: Some(4096),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now + Duration::from_millis(20),
        );
        let heavy_lid = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire { result, .. } => result.lease_id,
                _ => None,
            })
            .expect("heavy granted");
        assert!(table.is_host_yield_active());
        // Release heavy lease while retaining 18 GiB idle cache!
        table.release(
            "builtin:heavy",
            "heavy",
            1,
            true,
            ResourceReleaseParams {
                lease_id: Some(heavy_lid),
                retained_vram_mib: 18432,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now + Duration::from_millis(50),
        );
        let actions = table.drain_broker_actions();
        assert!(
            actions.contains(&BrokerAction::ClearHostYield),
            "viewer must not stay trapped yielded on idle cache: {actions:?}"
        );
        assert!(
            actions
                .iter()
                .any(|a| matches!(a, BrokerAction::SendReclaim { plugin_id, .. } if plugin_id == "builtin:heavy")),
            "idle cache blocking viewer restoration should be reclaimed: {actions:?}"
        );

        // Part C: Unknown-VRAM mode preserves SetHostYield while active viewer_yielded lease exists.
        let mut unknown = ResourceTable::new(4, ResourceProbe::probe_free());
        unknown.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    committed_vram_mib: Some(6144),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now,
        );
        let pending = unknown
            .acquire(
                caller("builtin:unk", "unk", 10),
                ResourceAcquireParams {
                    demand: gpu_demand(4096),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 10_000,
                    viewer_yield: ViewerYieldPolicy::Always,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        assert_eq!(pending, AcquireOutcome::Pending);
        let yield_seq = unknown
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SetHostYield { notice } => notice.yield_request,
                _ => None,
            })
            .expect("SetHostYield in unknown VRAM mode");
        unknown.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: MIN_VIEWER_YIELD_MIB,
                    committed_vram_mib: Some(MIN_VIEWER_YIELD_MIB),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now + Duration::from_millis(20),
        );
        unknown.on_host_yield_ack(yield_seq, now + Duration::from_millis(20));
        let actions = unknown.drain_broker_actions();
        let unk_lid = actions
            .iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire { result, .. } => {
                    assert!(result.viewer_yielded);
                    result.lease_id.clone()
                }
                _ => None,
            })
            .expect("unknown VRAM lease granted");
        assert!(
            !actions.contains(&BrokerAction::ClearHostYield),
            "must preserve SetHostYield in unknown VRAM mode while active lease holds viewer_yielded"
        );
        assert!(unknown.is_host_yield_active());
        unknown.release(
            "builtin:unk",
            "unk",
            1,
            false,
            ResourceReleaseParams {
                lease_id: Some(unk_lid),
                ..Default::default()
            },
            now + Duration::from_millis(40),
        );
        assert!(unknown
            .drain_broker_actions()
            .contains(&BrokerAction::ClearHostYield));
    }

    #[test]
    fn reconcile_host_yield_handles_physical_deficit_from_external_app() {
        struct LiveBackend {
            free_mib: Mutex<u32>,
        }
        impl HardwareProbeBackend for LiveBackend {
            fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading> {
                (gpu_index == 0).then(|| GpuMemoryReading {
                    total_mib: 24576,
                    free_mib: Some(*self.free_mib.lock().unwrap()),
                    source: GpuVramSource::Nvml,
                })
            }
            fn probe_ram(&self) -> (Option<u32>, Option<u32>) {
                (Some(65536), Some(49152))
            }
        }

        let now = Instant::now();
        // External app uses 10000 MiB + lending viewer commits 6144 MiB -> u_driver = 16144, free = 8432.
        let backend = Arc::new(LiveBackend {
            free_mib: Mutex::new(8432),
        });
        let probe = ResourceProbe::with_backend(
            ResourceConfig {
                gpu_headroom_mib: Some(2048),
                ..Default::default()
            },
            Arc::clone(&backend) as Arc<dyn HardwareProbeBackend>,
        );
        let mut table = ResourceTable::new(4, probe.clone());
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    committed_vram_mib: Some(6144),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now,
        );

        // Request 10000 MiB: accounting fits (2048 + 6144 + 10000 = 18192 <= 24576),
        // but physical fails (16144 + 0 + 10000 + 512 = 26656 > 24576 by 2080 MiB)!
        let outcome = table
            .acquire(
                caller("builtin:gen", "gen", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(10000),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 10_000,
                    viewer_yield: ViewerYieldPolicy::IfNeeded,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        assert_eq!(outcome, AcquireOutcome::Pending);
        let actions = table.drain_broker_actions();
        let cap = actions
            .iter()
            .find_map(|a| match a {
                BrokerAction::SetHostYield { notice } => notice.evict_to_mib,
                _ => None,
            })
            .expect("physical deficit must emit minimal SetHostYield");
        assert_eq!(cap, 6144 - 2080);

        // Viewer evicts down to 4064 MiB -> driver free rises by 2080 MiB to 10512 MiB!
        *backend.free_mib.lock().unwrap() = 8432 + 2080;
        probe.refresh_now();
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: cap,
                    committed_vram_mib: Some(cap),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now + Duration::from_millis(50),
        );
        let actions = table.drain_broker_actions();
        assert!(actions.iter().any(|a| matches!(
            a,
            BrokerAction::ReplyAcquire { result, .. }
            if result.status == ResourceAcquireStatus::Granted && result.viewer_yielded
        )));
        assert!(
            table.is_host_yield_active(),
            "host yield must stay active while active lease physically needs it"
        );
    }

    #[test]
    fn pending_update_cancelled_on_pause_without_panicking() {
        let now = Instant::now();
        let mut table = override_table(16384, 1024, 32768);
        // Background yieldable lease holds 4 GiB.
        let AcquireOutcome::Immediate(bg) = table
            .acquire(
                caller("builtin:bg", "bg", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(4096),
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let bg_lid = bg.lease_id.unwrap();
        // Peer holds 10 GiB non-yieldable Active lease.
        let AcquireOutcome::Immediate(peer) = table
            .acquire(
                caller("builtin:peer", "peer", 2),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    priority: ResourcePriority::Active,
                    yieldable: false,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let peer_lid = peer.lease_id.unwrap();

        // Background lease queues an update to grow from 4 GiB -> 8 GiB (blocked by peer).
        let upd = table
            .update(
                caller("builtin:bg", "bg", 3),
                ResourceUpdateParams {
                    lease_id: bg_lid.clone(),
                    demand: gpu_demand(8192),
                    label: None,
                    wait_timeout_ms: 10_000,
                    ttl_ms: 60_000,
                    viewer_yield: ViewerYieldPolicy::Never,
                },
                now,
            )
            .unwrap();
        assert_eq!(upd, AcquireOutcome::Pending);
        table.drain_broker_actions();

        // Interactive waiter wants 5 GiB -> triggers Stage 2 Pause on `bg`!
        let _ = table
            .acquire(
                caller("builtin:urgent", "urgent", 4),
                ResourceAcquireParams {
                    demand: gpu_demand(5120),
                    priority: ResourcePriority::Interactive,
                    wait_timeout_ms: 10_000,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let actions = table.drain_broker_actions();
        assert!(
            actions.iter().any(|a| matches!(
                a,
                BrokerAction::ReplyAcquire {
                    plugin_id,
                    rpc_id: RpcId::Number(3),
                    result,
                    ..
                } if plugin_id == "builtin:bg" && result.status == ResourceAcquireStatus::Cancelled
            )),
            "pending resource_update must be cancelled on Pausing transition: {actions:?}"
        );
        assert!(actions.iter().any(|a| matches!(
            a,
            BrokerAction::SendPause { plugin_id, .. } if plugin_id == "builtin:bg"
        )));

        // Releasing peer must not panic on any stale update waiter.
        table.release(
            "builtin:peer",
            "peer",
            1,
            false,
            ResourceReleaseParams {
                lease_id: Some(peer_lid),
                ..Default::default()
            },
            now + Duration::from_millis(10),
        );
    }

    #[test]
    fn physical_projected_used_and_idle_cache_partial_subsumption_stay_leak_free() {
        struct LiveBackend {
            free_mib: Mutex<u32>,
        }
        impl HardwareProbeBackend for LiveBackend {
            fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading> {
                (gpu_index == 0).then(|| GpuMemoryReading {
                    total_mib: 16384,
                    free_mib: Some(*self.free_mib.lock().unwrap()),
                    source: GpuVramSource::Nvml,
                })
            }
            fn probe_ram(&self) -> (Option<u32>, Option<u32>) {
                (Some(32768), Some(24576))
            }
        }

        let now = Instant::now();
        let backend = Arc::new(LiveBackend {
            free_mib: Mutex::new(16384),
        });
        let probe = ResourceProbe::with_backend(
            ResourceConfig {
                gpu_headroom_mib: Some(512),
                ram_headroom_mib: Some(1024),
                ..Default::default()
            },
            Arc::clone(&backend) as Arc<dyn HardwareProbeBackend>,
        );
        let mut table = ResourceTable::new(4, probe.clone());

        // 1. Partial idle-cache self-subsumption keeps excess VRAM and RAM (and RAM-only acquire subsumes RAM).
        let AcquireOutcome::Immediate(first) = table
            .acquire(
                caller("builtin:cache", "cache", 1),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 4096,
                        ram_mib: 2048,
                        device: ResourceDevice::LocalGpu,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        table.release(
            "builtin:cache",
            "cache",
            1,
            true,
            ResourceReleaseParams {
                lease_id: first.lease_id,
                retained_vram_mib: 4096,
                retained_ram_mib: 2048,
                gpu_index: 0,
            },
            now,
        );
        // Acquire smaller 2048 MiB VRAM + 512 MiB RAM -> 2048 VRAM + 1536 RAM must remain in idle_caches!
        let AcquireOutcome::Immediate(second) = table
            .acquire(
                caller("builtin:cache", "cache", 2),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 2048,
                        ram_mib: 512,
                        device: ResourceDevice::LocalGpu,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let entry = table
            .idle_caches()
            .get(&("builtin:cache".to_owned(), 0))
            .expect("excess idle cache must remain");
        assert_eq!(entry.retained_vram_mib, 2048);
        assert_eq!(entry.retained_ram_mib, 1536);

        // RAM-only acquire of 1024 MiB subsumes 1024 MiB RAM -> 512 MiB RAM still remains.
        let AcquireOutcome::Immediate(ram_only) = table
            .acquire(
                caller("builtin:cache", "cache", 3),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        ram_mib: 1024,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let entry = table
            .idle_caches()
            .get(&("builtin:cache".to_owned(), 0))
            .expect("remaining VRAM + RAM must persist");
        assert_eq!(entry.retained_vram_mib, 2048);
        assert_eq!(entry.retained_ram_mib, 512);

        // Clean up `builtin:cache` via evict_plugin -> projected_used_mib must clear cleanly.
        let _ = (second, ram_only);
        table.evict_plugin("builtin:cache", 1, now);
        assert!(table.projected_used_mib.is_empty());

        // 2. Paused lease resume enforces physical invariant (delta_phys uses retained_vram_mib=0)
        //    and releasing a Paused lease does not double-decrement projected_used_mib.
        let AcquireOutcome::Immediate(bg) = table
            .acquire(
                caller("builtin:bg", "bg", 10),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 6144,
                        already_resident_vram_mib: 6144,
                        device: ResourceDevice::LocalGpu,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let bg_lid = bg.lease_id.unwrap();
        // Force pause via user_pause_task and complete_pause with retained_vram_mib = 0.
        table.user_pause_task("bg:t", false, now);
        // Trigger real preemption via Active 12 GiB acquire.
        let _ = table
            .acquire(
                caller("builtin:hi", "hi", 11),
                ResourceAcquireParams {
                    demand: gpu_demand(12288),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 10_000,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let pause_seq = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SendPause { params, .. } => Some(params.seq),
                _ => None,
            })
            .expect("SendPause");
        table.complete_pause(
            "builtin:bg",
            1,
            pause_seq,
            ResourcePauseResult {
                paused: true,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                message: None,
            },
            now,
        );
        let hi_lid = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire { result, .. } => result.lease_id,
                _ => None,
            })
            .expect("hi granted");
        table.release(
            "builtin:hi",
            "hi",
            1,
            false,
            ResourceReleaseParams {
                lease_id: Some(hi_lid),
                ..Default::default()
            },
            now + Duration::from_millis(10),
        );
        table.drain_broker_actions();

        // External app now holds 12 GiB -> only 4 GiB live free -> paused 6 GiB lease must NOT resume!
        *backend.free_mib.lock().unwrap() = 4096;
        probe.refresh_now();
        table.expire_and_tick(now + RESUME_COOLDOWN + Duration::from_secs(1));
        assert!(
            !table
                .drain_broker_actions()
                .iter()
                .any(|a| matches!(a, BrokerAction::SendResume { .. })),
            "paused lease with retained_vram=0 must obey physical free VRAM on resume"
        );

        // 3. GPU-to-0 update decrements projected_used_mib cleanly.
        *backend.free_mib.lock().unwrap() = 16384;
        probe.refresh_now();
        let AcquireOutcome::Immediate(shrinker) = table
            .acquire(
                caller("builtin:sh", "sh", 20),
                ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 4096,
                        ram_mib: 1024,
                        device: ResourceDevice::LocalGpu,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let sh_lid = shrinker.lease_id.unwrap();
        assert_eq!(table.projected_used_mib.get(&0).copied(), Some(4096));
        let _ = table
            .update(
                caller("builtin:sh", "sh", 21),
                ResourceUpdateParams {
                    lease_id: sh_lid,
                    demand: ResourceDemand {
                        vram_mib: 0,
                        ram_mib: 1024,
                        device: ResourceDevice::LocalGpu,
                        ..Default::default()
                    },
                    label: None,
                    wait_timeout_ms: 0,
                    ttl_ms: 60_000,
                    viewer_yield: ViewerYieldPolicy::Never,
                },
                now,
            )
            .unwrap();
        assert!(
            !table.projected_used_mib.contains_key(&0),
            "shrinking local GPU demand to 0 must clear projected_used_mib"
        );
        // Releasing paused bg lease must stay non-negative and clean.
        table.release(
            "builtin:bg",
            "bg",
            1,
            false,
            ResourceReleaseParams {
                lease_id: Some(bg_lid),
                ..Default::default()
            },
            now,
        );
    }

    #[test]
    fn urgent_reclaim_bypasses_background_cooldown_once_and_redacts_path_ids() {
        let now = Instant::now();
        let mut table = override_table(16384, 1024, 32768);
        // `path:/secret/local-plugin` leaves 12 GiB idle cache.
        let path_id = "path:/secret/local-plugin";
        let AcquireOutcome::Immediate(first) = table
            .acquire(
                caller(path_id, "local_alias", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(12288),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        table.release(
            path_id,
            "local_alias",
            1,
            true,
            ResourceReleaseParams {
                lease_id: first.lease_id,
                retained_vram_mib: 12288,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now,
        );

        // Background waiter triggers non-urgent reclaim; victim declines with 10 s cooldown.
        let _ = table
            .acquire(
                caller("builtin:bg", "bg", 2),
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    priority: ResourcePriority::Background,
                    wait_timeout_ms: 30_000,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let actions = table.drain_broker_actions();
        assert!(actions.iter().any(|a| matches!(
            a,
            BrokerAction::SendReclaim { params, .. } if !params.urgent
        )));
        table.complete_reclaim(
            path_id,
            1,
            0,
            ResourceReclaimResult {
                released_vram_mib: 0,
                retained_vram_mib: 12288,
                retained_ram_mib: 0,
                retry_after_ms: Some(10_000),
                message: None,
            },
            now + Duration::from_millis(10),
        );
        assert!(table.drain_broker_actions().is_empty());

        // Urgent Active waiter MUST bypass the non-urgent Background cooldown ONCE!
        let _ = table
            .acquire(
                caller("builtin:urgent", "urgent", 3),
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    priority: ResourcePriority::Active,
                    wait_timeout_ms: 30_000,
                    ..Default::default()
                },
                now + Duration::from_millis(20),
            )
            .unwrap();
        let actions = table.drain_broker_actions();
        assert!(
            actions.iter().any(|a| matches!(
                a,
                BrokerAction::SendReclaim { params, .. } if params.urgent
            )),
            "urgent request must bypass non-urgent cooldown once: {actions:?}"
        );
        // If victim declines urgent reclaim with retry_after_ms too, urgent must NOT spin-loop!
        table.complete_reclaim(
            path_id,
            1,
            0,
            ResourceReclaimResult {
                released_vram_mib: 0,
                retained_vram_mib: 12288,
                retained_ram_mib: 0,
                retry_after_ms: Some(5_000),
                message: None,
            },
            now + Duration::from_millis(30),
        );
        assert!(table.drain_broker_actions().is_empty());

        // After urgent cooldown expires, victim releases cache -> `reclaimed` redacts `path:` ID to alias!
        table.expire_and_tick(now + Duration::from_millis(5_050));
        assert!(table
            .drain_broker_actions()
            .iter()
            .any(|a| matches!(a, BrokerAction::SendReclaim { params, .. } if params.urgent)));
        table.complete_reclaim(
            path_id,
            1,
            0,
            ResourceReclaimResult {
                released_vram_mib: 12288,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                retry_after_ms: None,
                message: None,
            },
            now + Duration::from_millis(5_060),
        );
        let actions = table.drain_broker_actions();
        assert!(actions.iter().any(|a| matches!(
            a,
            BrokerAction::ReplyAcquire { plugin_id, result, .. }
            if plugin_id == "builtin:urgent"
                && result.status == ResourceAcquireStatus::Granted
                && result.reclaimed == vec!["path:<local_alias>".to_owned()]
        )));
    }

    #[test]
    fn queued_waiters_count_toward_lease_caps_and_multi_gpu_probe_discovers_all_gpus() {
        struct DualGpuBackend;
        impl HardwareProbeBackend for DualGpuBackend {
            fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading> {
                match gpu_index {
                    0 => Some(GpuMemoryReading {
                        total_mib: 24576,
                        free_mib: Some(20000),
                        source: GpuVramSource::Nvml,
                    }),
                    1 => Some(GpuMemoryReading {
                        total_mib: 12288,
                        free_mib: Some(10000),
                        source: GpuVramSource::Nvml,
                    }),
                    _ => None,
                }
            }
            fn probe_ram(&self) -> (Option<u32>, Option<u32>) {
                (Some(65536), Some(49152))
            }
        }

        let probe =
            ResourceProbe::with_backend(ResourceConfig::default(), Arc::new(DualGpuBackend));
        let snap = probe.snapshot();
        assert_eq!(snap.gpus.len(), 2);
        assert_eq!(snap.gpus[&0].total_mib, 24576);
        assert_eq!(snap.gpus[&1].total_mib, 12288);

        // Lease cap counts active leases + pending non-update waiters.
        let now = Instant::now();
        let mut table = override_table(16384, 1024, 32768);
        for i in 0..MAX_LEASES_PER_PLUGIN - 1 {
            let outcome = table
                .acquire(
                    caller("builtin:cap", "cap", i as u64 + 1),
                    ResourceAcquireParams {
                        demand: ResourceDemand {
                            ram_mib: 128,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    now,
                )
                .unwrap();
            assert!(matches!(outcome, AcquireOutcome::Immediate(_)));
        }
        // Hold GPU via peer so `builtin:cap`'s 16th acquire becomes a pending waiter.
        let _ = table
            .acquire(
                caller("builtin:peer", "peer", 100),
                ResourceAcquireParams {
                    demand: gpu_demand(12288),
                    priority: ResourcePriority::Active,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        let pending = table
            .acquire(
                caller("builtin:cap", "cap", 200),
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    wait_timeout_ms: 10_000,
                    ..Default::default()
                },
                now,
            )
            .unwrap();
        assert_eq!(pending, AcquireOutcome::Pending);
        // 17th acquire from `builtin:cap` must be rejected by MAX_LEASES_PER_PLUGIN!
        assert_eq!(
            table
                .acquire(
                    caller("builtin:cap", "cap", 201),
                    ResourceAcquireParams {
                        demand: ResourceDemand {
                            ram_mib: 128,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    now,
                )
                .unwrap_err()
                .code,
            RpcError::INVALID_REQUEST
        );
    }

    #[test]
    fn small_gpu_with_zero_plugins_never_traps_viewer_in_host_yield() {
        let now = Instant::now();
        // 6 GiB GPU with 614 MiB headroom; attached viewer defaults to 6144 MiB budget.
        let mut table = override_table(6144, 614, 32768);
        table.sync_viewers(BTreeMap::from([(1, ViewerResourceState::default())]), now);
        assert!(
            !table.is_host_yield_active(),
            "zero plugin leases must never emit SetHostYield on <= 6.5 GiB GPU"
        );
        assert!(table.drain_broker_actions().is_empty());

        // Two viewers on 8 GiB GPU with zero plugin leases must also never emit SetHostYield.
        let mut dual = override_table(8192, 819, 32768);
        dual.sync_viewers(
            BTreeMap::from([
                (1, ViewerResourceState::default()),
                (2, ViewerResourceState::default()),
            ]),
            now,
        );
        assert!(!dual.is_host_yield_active());
        assert!(dual.drain_broker_actions().is_empty());
    }

    #[test]
    fn viewer_yield_always_blocks_younger_gpu_waiters_and_waits_for_min_yield_cap() {
        let now = Instant::now();
        // 24 GiB GPU, 2 GiB headroom. Lending viewer at 6 GiB.
        let mut table = override_table(24576, 2048, 65536);
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    committed_vram_mib: Some(6144),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now,
        );

        // 1. First establish and ack a shallower IfNeeded yield (evict_to_mib = 4096 MiB).
        assert_eq!(
            table
                .acquire(
                    caller("builtin:shallow", "shallow", 1),
                    ResourceAcquireParams {
                        demand: gpu_demand(18432),
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 10_000,
                        viewer_yield: ViewerYieldPolicy::IfNeeded,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        let shallow_seq = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SetHostYield { notice } => {
                    assert_eq!(notice.evict_to_mib, Some(4096));
                    notice.yield_request
                }
                _ => None,
            })
            .expect("shallow SetHostYield");
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 4096,
                    committed_vram_mib: Some(4096),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now + Duration::from_millis(10),
        );
        table.on_host_yield_ack(shallow_seq, now + Duration::from_millis(10));
        let shallow_lid = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire { result, .. } => result.lease_id,
                _ => None,
            })
            .expect("shallow granted");
        // Release shallow lease -> keep shallower yield artificially replaced: re-acquire 16 GiB?
        // Actually release and re-acquire 18 GiB so host_yield is active & acked at 4096 MiB, OR
        // shrink shallow to 12 GiB while viewer still sits at 4096 MiB and acked=true!
        let _ = table
            .update(
                caller("builtin:shallow", "shallow", 2),
                ResourceUpdateParams {
                    lease_id: shallow_lid.clone(),
                    demand: gpu_demand(17408), // still needs yield (2048 + 6144 + 17408 > 24576), keeps acked=true if same cap? Wait: cap rises to 5120 -> let's keep shallow at 18432? No, 18432 leaves 0 MiB!
                    label: None,
                    wait_timeout_ms: 0,
                    ttl_ms: 60_000,
                    viewer_yield: ViewerYieldPolicy::IfNeeded,
                },
                now + Duration::from_millis(15),
            )
            .unwrap();
        // Ack the 5120 MiB yield so host_yield.acked == true with evict_to_mib = 5120 > MIN_VIEWER_YIELD_MIB.
        if let Some(seq2) = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SetHostYield { notice } => notice.yield_request,
                _ => None,
            })
        {
            table.on_host_yield_ack(seq2, now + Duration::from_millis(16));
            table.drain_broker_actions();
        }

        // Now an `Always` Active waiter requests 1024 MiB (fits alongside shallow 17408 + 4096 viewer!),
        // so `check.is_ok() == true`, yet MUST NOT be granted early at 4096 MiB — must tighten to 256 MiB!
        assert_eq!(
            table
                .acquire(
                    caller("builtin:always", "always", 3),
                    ResourceAcquireParams {
                        demand: gpu_demand(1024),
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 10_000,
                        viewer_yield: ViewerYieldPolicy::Always,
                        ..Default::default()
                    },
                    now + Duration::from_millis(20),
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        let actions = table.drain_broker_actions();
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, BrokerAction::ReplyAcquire { .. })),
            "Always waiter must NOT grant early on shallower acked yield: {actions:?}"
        );
        let deep_seq = actions
            .iter()
            .find_map(|a| match a {
                BrokerAction::SetHostYield { notice } => {
                    assert_eq!(notice.evict_to_mib, Some(MIN_VIEWER_YIELD_MIB));
                    notice.yield_request
                }
                _ => None,
            })
            .expect("Always waiter must tighten SetHostYield to MIN_VIEWER_YIELD_MIB");

        // 2. While `always` is pending on forced_yield_pending, a younger Background GPU 0 waiter
        //    MUST NOT bypass it in `drain_waiters`!
        assert_eq!(
            table
                .acquire(
                    caller("builtin:younger", "younger", 4),
                    ResourceAcquireParams {
                        demand: gpu_demand(512),
                        priority: ResourcePriority::Background,
                        wait_timeout_ms: 10_000,
                        viewer_yield: ViewerYieldPolicy::Never,
                        ..Default::default()
                    },
                    now + Duration::from_millis(25),
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        assert!(
            !table
                .drain_broker_actions()
                .iter()
                .any(|a| matches!(a, BrokerAction::ReplyAcquire { plugin_id, .. } if plugin_id == "builtin:younger")),
            "younger GPU 0 waiter must not bypass forced_yield_pending Always waiter"
        );

        // Ack deep yield (256 MiB) -> grants `always` first!
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: MIN_VIEWER_YIELD_MIB,
                    committed_vram_mib: Some(MIN_VIEWER_YIELD_MIB),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now + Duration::from_millis(30),
        );
        table.on_host_yield_ack(deep_seq, now + Duration::from_millis(30));
        let actions = table.drain_broker_actions();
        assert!(actions.iter().any(|a| matches!(
            a,
            BrokerAction::ReplyAcquire { plugin_id, result, .. }
            if plugin_id == "builtin:always"
                && result.status == ResourceAcquireStatus::Granted
                && result.viewer_yielded
        )));
    }

    #[test]
    fn live_probe_viewer_yield_handles_unreported_committed_and_parallel_peer_projection() {
        struct LiveBackend {
            free_mib: Mutex<u32>,
        }
        impl HardwareProbeBackend for LiveBackend {
            fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading> {
                (gpu_index == 0).then(|| GpuMemoryReading {
                    total_mib: 16384,
                    free_mib: Some(*self.free_mib.lock().unwrap()),
                    source: GpuVramSource::Nvml,
                })
            }
            fn probe_ram(&self) -> (Option<u32>, Option<u32>) {
                (Some(65536), Some(49152))
            }
        }

        let now = Instant::now();
        // Part A: Viewer has `committed_vram_mib: None` (default 6144 MiB) on 16 GiB live GPU
        // where viewer textures consume 6144 MiB (free = 10240 MiB).
        let backend = Arc::new(LiveBackend {
            free_mib: Mutex::new(10240),
        });
        let probe = ResourceProbe::with_backend(
            ResourceConfig {
                gpu_headroom_mib: Some(1024),
                ..Default::default()
            },
            Arc::clone(&backend) as Arc<dyn HardwareProbeBackend>,
        );
        let mut table = ResourceTable::new(4, probe.clone());
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    committed_vram_mib: None,
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now,
        );

        // Plugin A acquires 4 GiB -> `projected_used_mib[0] = 6144 + 4096 = 10240`.
        let AcquireOutcome::Immediate(a) = table
            .acquire(
                caller("builtin:a", "a", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(4096),
                    priority: ResourcePriority::Active,
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(a.status, ResourceAcquireStatus::Granted);
        assert_eq!(table.projected_used_mib.get(&0).copied(), Some(10240));

        // Plugin B requests 8 GiB parallel with Plugin A (accounting: 1024 + 4096 + 8192 = 13312 <= 16384;
        // physical: 10240 + 8192 + 512 = 18944 > 16384 -> fits once viewer yields from 6144 to 3072!).
        assert_eq!(
            table
                .acquire(
                    caller("builtin:b", "b", 2),
                    ResourceAcquireParams {
                        demand: gpu_demand(8192),
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 10_000,
                        viewer_yield: ViewerYieldPolicy::IfNeeded,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        let cap = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SetHostYield { notice } => notice.evict_to_mib,
                _ => None,
            })
            .expect("must emit SetHostYield even with committed=None and active peer projection");
        assert!(cap > 0 && cap <= 3072, "unexpected cap {cap}");

        // Viewer evicts down to `cap`: `sync_viewers` must decrement `projected_used_mib[0]`
        // by viewer's freed VRAM so Plugin B admits immediately while Plugin A is still running!
        let freed = 6144 - cap;
        *backend.free_mib.lock().unwrap() = 10240 + freed;
        probe.refresh_now();
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: cap,
                    committed_vram_mib: Some(cap),
                    unyielded_budget_mib: 6144,
                    lend: true,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now + Duration::from_millis(50),
        );
        assert!(table.drain_broker_actions().iter().any(|a| matches!(
            a,
            BrokerAction::ReplyAcquire { plugin_id, result, .. }
            if plugin_id == "builtin:b" && result.status == ResourceAcquireStatus::Granted
        )));
    }

    #[test]
    fn user_resume_after_preemptor_exits_and_resume_subsumes_own_idle_cache_and_non_lending_gate() {
        let now = Instant::now();
        // Part A: user_resume_task resumes immediately when user-paused while preempted and
        // preemptor already finished, while staying paused if preemptor is still active.
        let mut table = override_table(16384, 1024, 32768);
        let AcquireOutcome::Immediate(bg) = table
            .acquire(
                caller("builtin:emb", "emb", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(4096),
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    task_id: Some("emb:embeddings".into()),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let _bg_lid = bg.lease_id.unwrap();
        // Preempt `emb` with 14 GiB Active job.
        assert_eq!(
            table
                .acquire(
                    caller("builtin:hi", "hi", 2),
                    ResourceAcquireParams {
                        demand: gpu_demand(14336),
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 10_000,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        let pseq = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SendPause { params, .. } => Some(params.seq),
                _ => None,
            })
            .expect("SendPause");
        table.complete_pause(
            "builtin:emb",
            1,
            pseq,
            ResourcePauseResult {
                paused: true,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                message: None,
            },
            now,
        );
        let hi_lid = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire { result, .. } => result.lease_id,
                _ => None,
            })
            .expect("hi granted");

        // User pauses `emb` while preempted -> then `hi` finishes!
        table.user_pause_task("emb:embeddings", false, now + Duration::from_millis(10));
        table.release(
            "builtin:hi",
            "hi",
            1,
            false,
            ResourceReleaseParams {
                lease_id: Some(hi_lid),
                ..Default::default()
            },
            now + Duration::from_millis(20),
        );
        table.drain_broker_actions();

        // Also seed an own IdleCacheEntry for `builtin:emb` on GPU 0 (Should #3!) so resume must
        // subsume it instead of double-counting!
        table.release(
            "builtin:emb",
            "emb",
            1,
            true,
            ResourceReleaseParams {
                lease_id: None,
                retained_vram_mib: 4096,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now + Duration::from_millis(25),
        );
        table.drain_broker_actions();

        // User clicks Resume (run_now = false): must resume immediately since preemptor is gone
        // AND subsume own 4096 MiB idle cache cleanly!
        assert!(table.user_resume_task("emb:embeddings", false, now + Duration::from_millis(30)));
        assert!(
            table
                .drain_broker_actions()
                .iter()
                .any(|a| matches!(a, BrokerAction::SendResume { plugin_id, .. } if plugin_id == "builtin:emb")),
            "user_resume_task must resume once preemptor has exited"
        );
        assert!(
            !table
                .idle_caches()
                .contains_key(&("builtin:emb".to_owned(), 0)),
            "try_resume_paused_leases must subsume own idle cache on resume"
        );

        // Part B: Non-lending viewer prevents crushing a lending viewer to 0 MiB (Should #4).
        let mut table2 = override_table(16384, 1024, 32768);
        table2.sync_viewers(
            BTreeMap::from([
                (
                    1,
                    ViewerResourceState {
                        accounted_vram_mib: 6144,
                        committed_vram_mib: Some(6144),
                        unyielded_budget_mib: 6144,
                        lend: false, // non-lending!
                        quiet: true,
                        connected: true,
                        detached_at: None,
                    },
                ),
                (
                    2,
                    ViewerResourceState {
                        accounted_vram_mib: 6144,
                        committed_vram_mib: Some(6144),
                        unyielded_budget_mib: 6144,
                        lend: true, // lending!
                        quiet: true,
                        connected: true,
                        detached_at: None,
                    },
                ),
            ]),
            now,
        );
        // Waiter wants 10240 MiB: headroom (1024) + non_lending (6144) + 10240 = 17408 > 16384!
        // Crushing lending viewer 2 to 0 MiB still cannot admit waiter -> must emit NO SetHostYield!
        assert_eq!(
            table2
                .acquire(
                    caller("builtin:big", "big", 10),
                    ResourceAcquireParams {
                        demand: gpu_demand(10240),
                        priority: ResourcePriority::Active,
                        wait_timeout_ms: 10_000,
                        viewer_yield: ViewerYieldPolicy::IfNeeded,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        assert!(
            !table2
                .drain_broker_actions()
                .iter()
                .any(|a| matches!(a, BrokerAction::SetHostYield { .. })),
            "must not crush lending viewer to 0 when non-lending viewer blocks admission"
        );

        // Part C: Grow update subsumes full new_demand from own idle cache (Nit 2a).
        let mut table3 = override_table(16384, 1024, 32768);
        let AcquireOutcome::Immediate(first) = table3
            .acquire(
                caller("builtin:grow", "grow", 20),
                ResourceAcquireParams {
                    demand: gpu_demand(2048),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let lid = first.lease_id.unwrap();
        table3.release(
            "builtin:grow",
            "grow",
            1,
            true,
            ResourceReleaseParams {
                lease_id: None,
                retained_vram_mib: 4096,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now,
        );
        let AcquireOutcome::Immediate(grown) = table3
            .update(
                caller("builtin:grow", "grow", 21),
                ResourceUpdateParams {
                    lease_id: lid,
                    demand: gpu_demand(4096),
                    label: None,
                    wait_timeout_ms: 0,
                    ttl_ms: 60_000,
                    viewer_yield: ViewerYieldPolicy::Never,
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        assert_eq!(grown.status, ResourceAcquireStatus::Granted);
        // Post-update total must be max(4096, 4096) = 4096, NOT 4096 + 2048 = 6144!
        assert_eq!(table3.resource_summary().unwrap().plugins_vram_mib, 4096);
    }

    #[test]
    fn viewer_reconnect_grace_reap_decrements_projected_used_mib() {
        struct LiveBackend {
            free_mib: Mutex<u32>,
        }
        impl HardwareProbeBackend for LiveBackend {
            fn probe_gpu(&self, gpu_index: u16) -> Option<GpuMemoryReading> {
                (gpu_index == 0).then(|| GpuMemoryReading {
                    total_mib: 16384,
                    free_mib: Some(*self.free_mib.lock().unwrap()),
                    source: GpuVramSource::Nvml,
                })
            }
            fn probe_ram(&self) -> (Option<u32>, Option<u32>) {
                (Some(32768), Some(24576))
            }
        }

        let now = Instant::now();
        // Live-probed (non-override) 16 GiB GPU with 6 GiB viewer + 4 GiB Plugin A active.
        let backend = Arc::new(LiveBackend {
            free_mib: Mutex::new(10240),
        });
        let probe = ResourceProbe::with_backend(
            ResourceConfig {
                gpu_headroom_mib: Some(1024),
                ..Default::default()
            },
            Arc::clone(&backend) as Arc<dyn HardwareProbeBackend>,
        );
        let mut table = ResourceTable::new(8, probe.clone());
        table.sync_viewers(
            BTreeMap::from([(
                1,
                ViewerResourceState {
                    accounted_vram_mib: 6144,
                    committed_vram_mib: Some(6144),
                    unyielded_budget_mib: 6144,
                    lend: false,
                    quiet: true,
                    connected: true,
                    detached_at: None,
                },
            )]),
            now,
        );
        // Plugin A acquires 4 GiB -> projected_used_mib[0] = 6144 + 4096 = 10240.
        let AcquireOutcome::Immediate(a) = table
            .acquire(
                caller("builtin:a", "a", 1),
                ResourceAcquireParams {
                    demand: gpu_demand(4096),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!("plugin A should be granted");
        };
        assert_eq!(a.status, ResourceAcquireStatus::Granted);
        assert_eq!(table.projected_used_mib.get(&0).copied(), Some(10240));

        // Viewer disconnects (enters reconnect grace window with committed VRAM still held).
        table.set_viewers(BTreeMap::from([(
            1,
            ViewerResourceState {
                accounted_vram_mib: 6144,
                committed_vram_mib: Some(6144),
                unyielded_budget_mib: 6144,
                lend: false,
                quiet: true,
                connected: false,
                detached_at: Some(now),
            },
        )]));
        // Live probe now sees the disconnected viewer's VRAM freed by the OS (only Plugin A's 4 GiB).
        *backend.free_mib.lock().unwrap() = 12288;
        probe.refresh_now();

        // Grace window expires: expire_and_tick reaps the disconnected viewer and must decrement
        // projected_used_mib[0] by 6144 (from 10240 down to 4096) so Plugin B (10 GiB) can admit!
        table.expire_and_tick(now + VIEWER_RECONNECT_GRACE + Duration::from_secs(1));
        assert_eq!(table.projected_used_mib.get(&0).copied(), Some(4096));

        let AcquireOutcome::Immediate(b) = table
            .acquire(
                caller("builtin:b", "b", 2),
                ResourceAcquireParams {
                    demand: gpu_demand(10240),
                    ..Default::default()
                },
                now + VIEWER_RECONNECT_GRACE + Duration::from_secs(2),
            )
            .unwrap()
        else {
            panic!("plugin B must admit once reaped viewer decremented projected_used_mib[0]");
        };
        assert_eq!(b.status, ResourceAcquireStatus::Granted);
    }

    #[test]
    fn user_resume_arms_reclaim_and_next_tick_when_preemptor_exited_with_idle_cache_or_busy_viewer()
    {
        let now = Instant::now();

        // Part A: Preemptor exits leaving a reclaimable peer IdleCacheEntry while victim was user-paused.
        let mut table = override_table(10240, 1024, 32768);
        let mut emb_caller = caller("builtin:emb", "emb", 1);
        emb_caller.can_pause = true;
        let AcquireOutcome::Immediate(emb_res) = table
            .acquire(
                emb_caller,
                ResourceAcquireParams {
                    demand: gpu_demand(6144),
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    task_id: Some("emb:embeddings".into()),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let emb_lid = emb_res.lease_id.unwrap();
        // High-priority preemptor requests 6144 MiB -> pauses `emb`.
        assert_eq!(
            table
                .acquire(
                    caller("builtin:hi", "hi", 2),
                    ResourceAcquireParams {
                        demand: gpu_demand(6144),
                        priority: ResourcePriority::Active,
                        label: Some("Captioning".into()),
                        wait_timeout_ms: 10_000,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        let pause_seq = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SendPause { params, .. } => Some(params.seq),
                _ => None,
            })
            .expect("pause emitted");
        table.complete_pause(
            "builtin:emb",
            1,
            pause_seq,
            ResourcePauseResult {
                paused: true,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                message: None,
            },
            now + Duration::from_millis(5),
        );
        let hi_lid = table
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire { result, .. } => result.lease_id,
                _ => None,
            })
            .expect("hi granted");

        // User pauses `emb` while preempted -> `hi` releases WITH 6144 MiB retained idle cache!
        table.user_pause_task("emb:embeddings", false, now + Duration::from_millis(10));
        table.release(
            "builtin:hi",
            "hi",
            1,
            true,
            ResourceReleaseParams {
                lease_id: Some(hi_lid),
                retained_vram_mib: 6144,
                retained_ram_mib: 0,
                gpu_index: 0,
            },
            now + Duration::from_millis(20),
        );
        table.drain_broker_actions();

        // User clicks Resume (`run_now = false`): preemptor is gone, only its reclaimable idle cache
        // remains -> must clear stale `preempted_by`, arm `resume_due`, and emit Stage 1 SendReclaim!
        assert!(table.user_resume_task("emb:embeddings", false, now + Duration::from_millis(30)));
        assert_eq!(table.leases[&emb_lid].preempted_by, None);
        assert!(table.leases[&emb_lid].resume_due.is_some());
        let reclaim_emitted = table.drain_broker_actions().iter().any(|a| {
            matches!(
                a,
                BrokerAction::SendReclaim { plugin_id, .. } if plugin_id == "builtin:hi"
            )
        });
        assert!(
            reclaim_emitted,
            "user_resume_task must trigger Stage 1 reclaim when preemptor exited leaving idle cache"
        );
        // Once idle cache is reclaimed, `emb` resumes immediately!
        table.complete_reclaim(
            "builtin:hi",
            1,
            0,
            ResourceReclaimResult {
                released_vram_mib: 6144,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                retry_after_ms: None,
                message: None,
            },
            now + Duration::from_millis(40),
        );
        assert!(
            table
                .drain_broker_actions()
                .iter()
                .any(|a| matches!(a, BrokerAction::SendResume { plugin_id, .. } if plugin_id == "builtin:emb")),
            "paused lease must resume once peer idle cache reclaim finishes"
        );

        // Part B: Preemptor exits cleanly, then viewer is transiently busy (`quiet: false`) when
        // user clicks Resume (`run_now = false`) -> must arm `resume_due` and resume on next tick
        // once the viewer goes quiet!
        let mut table2 = override_table(16384, 1024, 32768);
        let mut emb2 = caller("builtin:emb", "emb", 10);
        emb2.can_pause = true;
        let AcquireOutcome::Immediate(emb2_res) = table2
            .acquire(
                emb2,
                ResourceAcquireParams {
                    demand: gpu_demand(8192),
                    priority: ResourcePriority::Background,
                    yieldable: true,
                    task_id: Some("emb:embeddings".into()),
                    ..Default::default()
                },
                now,
            )
            .unwrap()
        else {
            panic!();
        };
        let emb2_lid = emb2_res.lease_id.unwrap();
        assert_eq!(
            table2
                .acquire(
                    caller("builtin:hi", "hi", 11),
                    ResourceAcquireParams {
                        demand: gpu_demand(8192),
                        priority: ResourcePriority::Active,
                        label: Some("Captioning".into()),
                        wait_timeout_ms: 10_000,
                        ..Default::default()
                    },
                    now,
                )
                .unwrap(),
            AcquireOutcome::Pending
        );
        let seq2 = table2
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::SendPause { params, .. } => Some(params.seq),
                _ => None,
            })
            .expect("pause emitted");
        table2.complete_pause(
            "builtin:emb",
            1,
            seq2,
            ResourcePauseResult {
                paused: true,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                message: None,
            },
            now + Duration::from_millis(5),
        );
        let hi2_lid = table2
            .drain_broker_actions()
            .into_iter()
            .find_map(|a| match a {
                BrokerAction::ReplyAcquire { result, .. } => result.lease_id,
                _ => None,
            })
            .expect("hi2 granted");

        table2.user_pause_task("emb:embeddings", false, now + Duration::from_millis(10));
        table2.release(
            "builtin:hi",
            "hi",
            1,
            false,
            ResourceReleaseParams {
                lease_id: Some(hi2_lid),
                ..Default::default()
            },
            now + Duration::from_millis(20),
        );
        // Viewer is transiently busy (`quiet: false`), blocking Background resume right now.
        table2.set_viewers(BTreeMap::from([(
            1,
            ViewerResourceState {
                accounted_vram_mib: 2048,
                committed_vram_mib: Some(2048),
                unyielded_budget_mib: 2048,
                lend: false,
                quiet: false,
                connected: true,
                detached_at: None,
            },
        )]));
        table2.drain_broker_actions();

        assert!(table2.user_resume_task("emb:embeddings", false, now + Duration::from_millis(30)));
        assert_eq!(table2.leases[&emb2_lid].preempted_by, None);
        assert!(
            table2.leases[&emb2_lid].resume_due.is_some(),
            "must arm resume_due when blocked only by transient viewer_busy after preemptor exited"
        );
        // Once viewer goes quiet, the very next tick resumes `emb`!
        table2.set_viewers(BTreeMap::from([(
            1,
            ViewerResourceState {
                accounted_vram_mib: 2048,
                committed_vram_mib: Some(2048),
                unyielded_budget_mib: 2048,
                lend: false,
                quiet: true,
                connected: true,
                detached_at: None,
            },
        )]));
        table2.expire_and_tick(now + Duration::from_millis(40));
        assert!(
            table2
                .drain_broker_actions()
                .iter()
                .any(|a| matches!(a, BrokerAction::SendResume { plugin_id, .. } if plugin_id == "builtin:emb")),
            "background lease must resume on next tick once transient viewer_busy clears"
        );
    }
}
