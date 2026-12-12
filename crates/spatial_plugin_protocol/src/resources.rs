//! Static resource profiles and dynamic GPU/RAM/CPU lease protocol types.

use serde::{Deserialize, Serialize};

pub const DEFAULT_RESOURCE_WAIT_TIMEOUT_MS: u64 = 15_000;
pub const MAX_RESOURCE_WAIT_TIMEOUT_MS: u64 = 300_000;
pub const DEFAULT_RESOURCE_UPDATE_WAIT_TIMEOUT_MS: u64 = 5_000;
pub const DEFAULT_RESOURCE_TTL_MS: u64 = 60_000;
pub const MIN_RESOURCE_TTL_MS: u64 = 5_000;
pub const MAX_RESOURCE_TTL_MS: u64 = 600_000;
pub const DEFAULT_RESOURCE_PAUSE_DEADLINE_MS: u64 = 5_000;
pub const MAX_GPU_INDEX: u16 = 63;

/// Scheduling priority class for resource admission and cooperative preemption.
/// Higher variants may preempt strictly lower `yieldable` variants.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ResourcePriority {
    /// Opportunistic background work (e.g., bulk indexing, offline analysis).
    #[default]
    Background = 0,
    /// Foreground compute (e.g., on-demand workflows, reactive dwell jobs, HUD RunNow).
    Active = 1,
    /// Latency-critical interactive requests (e.g., search query encoding, explicit user trigger).
    Interactive = 2,
}

impl ResourcePriority {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Background => "background",
            Self::Active => "active",
            Self::Interactive => "interactive",
        }
    }
}

/// Whether GPU demand targets a local GPU managed by the host or a remote device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceDevice {
    #[default]
    LocalGpu,
    RemoteGpu,
}

impl ResourceDevice {
    pub fn is_local_gpu(&self) -> bool {
        matches!(self, Self::LocalGpu)
    }
}

/// Explicit per-job resource demand for dynamic leases and advisory telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceDemand {
    pub vram_mib: u32,
    /// Portion of `vram_mib` already resident in GPU memory for this caller
    /// (prevents double-counting warm model weights against live driver free VRAM).
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub already_resident_vram_mib: u32,
    pub ram_mib: u32,
    pub cpu_slots: u16,
    pub gpu_exclusive: bool,
    pub gpu_index: u16,
    #[serde(skip_serializing_if = "ResourceDevice::is_local_gpu")]
    pub device: ResourceDevice,
}

impl ResourceDemand {
    /// True when this demand requires local GPU permission and VRAM accounting.
    pub fn uses_local_gpu(&self) -> bool {
        self.device == ResourceDevice::LocalGpu && (self.vram_mib > 0 || self.gpu_exclusive)
    }

    /// True when no compute or memory resource is requested.
    pub fn is_zero(&self) -> bool {
        self.vram_mib == 0 && self.ram_mib == 0 && self.cpu_slots == 0 && !self.gpu_exclusive
    }
}

/// Static or default resource profile declared in `spatial-plugin.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceProfile {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_mib: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_mib: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_slots: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_exclusive: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yieldable: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<ResourcePriority>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_index: Option<u16>,
}

impl ResourceProfile {
    pub fn is_default(&self) -> bool {
        self.vram_mib.is_none()
            && self.ram_mib.is_none()
            && self.cpu_slots.is_none()
            && self.gpu_exclusive.is_none()
            && self.yieldable.is_none()
            && self.priority.is_none()
            && self.gpu_index.is_none()
    }

    pub fn uses_gpu(&self) -> bool {
        self.vram_mib.is_some_and(|mib| mib > 0) || self.gpu_exclusive == Some(true)
    }

    /// Overlays `override_profile` on top of `self`.
    pub fn merge(&self, override_profile: &Self) -> Self {
        Self {
            vram_mib: override_profile.vram_mib.or(self.vram_mib),
            ram_mib: override_profile.ram_mib.or(self.ram_mib),
            cpu_slots: override_profile.cpu_slots.or(self.cpu_slots),
            gpu_exclusive: override_profile.gpu_exclusive.or(self.gpu_exclusive),
            yieldable: override_profile.yieldable.or(self.yieldable),
            priority: override_profile.priority.or(self.priority),
            gpu_index: override_profile.gpu_index.or(self.gpu_index),
        }
    }

    /// Resolves defaults for an entry whose legacy lane is either GPU (`default_lane_gpu = true`)
    /// or CPU (`default_lane_gpu = false`).
    pub fn resolve(&self, default_lane_gpu: bool) -> ResolvedResourceProfile {
        let has_vram = self.vram_mib.is_some();
        let gpu_exclusive = self.gpu_exclusive.unwrap_or(default_lane_gpu && !has_vram);
        ResolvedResourceProfile {
            vram_mib: self.vram_mib.unwrap_or(0),
            ram_mib: self.ram_mib.unwrap_or(0),
            cpu_slots: self
                .cpu_slots
                .unwrap_or(if default_lane_gpu { 0 } else { 1 }),
            gpu_exclusive,
            yieldable: self.yieldable.unwrap_or(false),
            priority: self.priority.unwrap_or(ResourcePriority::Background),
            gpu_index: self.gpu_index.unwrap_or(0),
        }
    }
}

/// Fully resolved static resource profile with all defaults filled in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedResourceProfile {
    pub vram_mib: u32,
    pub ram_mib: u32,
    pub cpu_slots: u16,
    pub gpu_exclusive: bool,
    pub yieldable: bool,
    pub priority: ResourcePriority,
    pub gpu_index: u16,
}

impl ResolvedResourceProfile {
    pub fn to_demand(self) -> ResourceDemand {
        ResourceDemand {
            vram_mib: self.vram_mib,
            already_resident_vram_mib: 0,
            ram_mib: self.ram_mib,
            cpu_slots: self.cpu_slots,
            gpu_exclusive: self.gpu_exclusive,
            gpu_index: self.gpu_index,
            device: ResourceDevice::LocalGpu,
        }
    }
}

/// Whether a GPU lease request may ask connected viewers to shrink texture caches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewerYieldPolicy {
    Never,
    #[default]
    IfNeeded,
    Always,
}

/// Probe backend that reported GPU VRAM capacity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVramSource {
    Override,
    Nvml,
    NvidiaSmi,
    Sysfs,
    UnifiedMemory,
    #[default]
    Unknown,
}

impl GpuVramSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Override => "override",
            Self::Nvml => "nvml",
            Self::NvidiaSmi => "nvidia_smi",
            Self::Sysfs => "sysfs",
            Self::UnifiedMemory => "unified_memory",
            Self::Unknown => "unknown",
        }
    }
}

/// Lifecycle state of an explicit resource lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseState {
    Active,
    Pausing,
    Paused,
    Faulted,
    Expired,
}

/// Snapshot summary of one active or paused lease.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveLeaseSummary {
    /// Omitted for leases owned by other plugins when returned to a plugin caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    pub plugin_id: String,
    pub alias: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub priority: ResourcePriority,
    pub state: LeaseState,
    pub vram_mib: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub retained_vram_mib: u32,
    pub ram_mib: u32,
    pub cpu_slots: u16,
    pub gpu_exclusive: bool,
    #[serde(default)]
    pub gpu_index: u16,
    pub yieldable: bool,
}

/// Summary of idle cached memory retained by a plugin after releasing an active lease.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedCacheSummary {
    pub plugin_id: String,
    pub alias: String,
    #[serde(default)]
    pub gpu_index: u16,
    pub retained_vram_mib: u32,
    #[serde(default)]
    pub retained_ram_mib: u32,
    #[serde(default)]
    pub reclaimable: bool,
}

/// Point-in-time host GPU/RAM/CPU capacity and lease snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceBudgetSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_vram_total_mib: Option<u32>,
    pub gpu_vram_source: GpuVramSource,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_free_vram_mib: Option<u32>,
    pub gpu_headroom_mib: u32,
    pub viewer_vram_mib: u32,
    pub reserved_vram_mib: u32,
    pub available_vram_mib: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_total_mib: Option<u32>,
    pub ram_headroom_mib: u32,
    pub reserved_ram_mib: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_ram_mib: Option<u32>,
    pub cpu_limit: u16,
    pub reserved_cpu_slots: u16,
    pub active_leases: Vec<ActiveLeaseSummary>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub retained_caches: Vec<RetainedCacheSummary>,
}

/// Plugin -> Host `host.resource_acquire` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceAcquireParams {
    pub demand: ResourceDemand,
    pub priority: ResourcePriority,
    pub yieldable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Numeric session id used by enricher/layout handlers that receive `session: u64`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session: Option<u64>,
    pub wait_timeout_ms: u64,
    pub ttl_ms: u64,
    pub viewer_yield: ViewerYieldPolicy,
}

impl Default for ResourceAcquireParams {
    fn default() -> Self {
        Self {
            demand: ResourceDemand::default(),
            priority: ResourcePriority::Background,
            yieldable: false,
            label: None,
            task_id: None,
            session_id: None,
            session: None,
            wait_timeout_ms: DEFAULT_RESOURCE_WAIT_TIMEOUT_MS,
            ttl_ms: DEFAULT_RESOURCE_TTL_MS,
            viewer_yield: ViewerYieldPolicy::IfNeeded,
        }
    }
}

/// Outcome status of `host.resource_acquire` and `host.resource_update`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceAcquireStatus {
    Granted,
    Busy,
    TimedOut,
    ExceedsCapacity,
    Cancelled,
    DeadlockAvoided,
}

/// Result returned by `host.resource_acquire` and `host.resource_update`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceAcquireResult {
    pub status: ResourceAcquireStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_in_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granted: Option<ResourceDemand>,
    #[serde(default)]
    pub parallel_with: Vec<String>,
    #[serde(default)]
    pub preempted: Vec<String>,
    #[serde(default)]
    pub reclaimed: Vec<String>,
    #[serde(default)]
    pub viewer_yielded: bool,
    pub snapshot: ResourceBudgetSnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Plugin -> Host `host.resource_update` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceUpdateParams {
    pub lease_id: String,
    pub demand: ResourceDemand,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default = "default_update_wait_timeout_ms")]
    pub wait_timeout_ms: u64,
    #[serde(default = "default_ttl_ms")]
    pub ttl_ms: u64,
    #[serde(default)]
    pub viewer_yield: ViewerYieldPolicy,
}

pub type ResourceUpdateResult = ResourceAcquireResult;

/// Plugin -> Host `host.resource_renew` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceRenewParams {
    pub lease_id: String,
    #[serde(default = "default_ttl_ms")]
    pub ttl_ms: u64,
}

/// Result returned by `host.resource_renew`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceRenewResult {
    pub ok: bool,
    #[serde(default)]
    pub expires_in_ms: u64,
    pub state: LeaseState,
}

/// Plugin -> Host `host.resource_release` request parameters.
///
/// When `lease_id` is `None`, updates or clears the caller's idle retained cache
/// accounting on `gpu_index` without touching active leases.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceReleaseParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    pub retained_vram_mib: u32,
    pub retained_ram_mib: u32,
    pub gpu_index: u16,
}

/// Result returned by `host.resource_release`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceReleaseResult {
    pub released: bool,
}

/// Plugin -> Host `host.resource_query` request parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceQueryParams {
    pub demand: ResourceDemand,
    pub priority: ResourcePriority,
}

/// Result returned by `host.resource_query` and `GET /resources`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceQueryResult {
    pub snapshot: ResourceBudgetSnapshot,
    pub admit_now: bool,
    pub admit_with_reclaim: bool,
    pub admit_with_preemption: bool,
    pub admit_with_viewer_yield: bool,
    pub would_reclaim: Vec<String>,
    pub would_preempt: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Host -> Plugin `plugin.resource_pause` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourcePauseParams {
    #[serde(default)]
    pub seq: u64,
    #[serde(default)]
    pub lease_ids: Vec<String>,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub preempted_by: String,
    #[serde(default)]
    pub target_vram_mib: u32,
    #[serde(default = "default_pause_deadline_ms")]
    pub deadline_ms: u64,
}

/// Result returned by `plugin.resource_pause`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourcePauseResult {
    pub paused: bool,
    pub retained_vram_mib: u32,
    pub retained_ram_mib: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Host -> Plugin `plugin.resource_resume` notification parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceResumeParams {
    pub seq: u64,
    pub lease_ids: Vec<String>,
    pub reason: String,
}

/// Host -> Plugin `plugin.resource_reclaim` request parameters (cap `"resource_reclaim"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceReclaimParams {
    #[serde(default)]
    pub gpu_index: u16,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub requested_by: String,
    #[serde(default)]
    pub target_vram_mib: u32,
    #[serde(default)]
    pub urgent: bool,
    #[serde(default = "default_pause_deadline_ms")]
    pub deadline_ms: u64,
}

/// Result returned by `plugin.resource_reclaim`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceReclaimResult {
    pub released_vram_mib: u32,
    pub retained_vram_mib: u32,
    pub retained_ram_mib: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

fn default_update_wait_timeout_ms() -> u64 {
    DEFAULT_RESOURCE_UPDATE_WAIT_TIMEOUT_MS
}

fn default_ttl_ms() -> u64 {
    DEFAULT_RESOURCE_TTL_MS
}

fn default_pause_deadline_ms() -> u64 {
    DEFAULT_RESOURCE_PAUSE_DEADLINE_MS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_priority_ordering_and_wire_names() {
        assert!(ResourcePriority::Background < ResourcePriority::Active);
        assert!(ResourcePriority::Active < ResourcePriority::Interactive);
        assert_eq!(
            serde_json::to_value(ResourcePriority::Interactive).unwrap(),
            serde_json::json!("interactive")
        );
        assert_eq!(ResourcePriority::Active.as_str(), "active");
    }

    #[test]
    fn resource_profile_merges_and_resolves_legacy_gpu_conservatively() {
        let base = ResourceProfile {
            ram_mib: Some(1024),
            priority: Some(ResourcePriority::Background),
            ..Default::default()
        };
        let entry = ResourceProfile {
            vram_mib: Some(2048),
            yieldable: Some(true),
            ..Default::default()
        };
        let merged = base.merge(&entry);
        let resolved = merged.resolve(true);
        assert_eq!(resolved.vram_mib, 2048);
        assert_eq!(resolved.ram_mib, 1024);
        assert!(!resolved.gpu_exclusive);
        assert!(resolved.yieldable);

        // Legacy GPU enricher with no vram_mib resolves conservatively to gpu_exclusive = true.
        let legacy_gpu = ResourceProfile::default().resolve(true);
        assert!(legacy_gpu.gpu_exclusive);
        assert_eq!(legacy_gpu.vram_mib, 0);
        assert!(!legacy_gpu.yieldable);
    }

    #[test]
    fn resource_demand_remote_gpu_skips_local_gpu_flag() {
        let local = ResourceDemand {
            vram_mib: 4096,
            device: ResourceDevice::LocalGpu,
            ..Default::default()
        };
        assert!(local.uses_local_gpu());
        assert!(!local.is_zero());

        let remote = ResourceDemand {
            vram_mib: 4096,
            device: ResourceDevice::RemoteGpu,
            ..Default::default()
        };
        assert!(!remote.uses_local_gpu());
        assert!(!remote.is_zero());
    }

    #[test]
    fn resource_rpc_payloads_round_trip() {
        let acquire = ResourceAcquireParams {
            demand: ResourceDemand {
                vram_mib: 8192,
                already_resident_vram_mib: 2048,
                ram_mib: 2048,
                cpu_slots: 1,
                gpu_exclusive: false,
                gpu_index: 0,
                device: ResourceDevice::LocalGpu,
            },
            priority: ResourcePriority::Active,
            yieldable: false,
            label: Some("Running job".into()),
            task_id: Some("worker:job-1".into()),
            session_id: Some("s1".into()),
            session: Some(7),
            wait_timeout_ms: 15_000,
            ttl_ms: 60_000,
            viewer_yield: ViewerYieldPolicy::IfNeeded,
        };
        let encoded = serde_json::to_string(&acquire).unwrap();
        let decoded: ResourceAcquireParams = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, acquire);

        let release: ResourceReleaseParams =
            serde_json::from_str(r#"{"retained_vram_mib":4096,"gpu_index":0}"#).unwrap();
        assert!(release.lease_id.is_none());
        assert_eq!(release.retained_vram_mib, 4096);

        let reclaim: ResourceReclaimResult = serde_json::from_str(
            r#"{"released_vram_mib":0,"retained_vram_mib":4096,"retry_after_ms":5000}"#,
        )
        .unwrap();
        assert_eq!(reclaim.retry_after_ms, Some(5000));
    }
}
