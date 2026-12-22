//! Cancellable media-index connections and v2 binary vector framing.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::{fs::MetadataExt, net::UnixStream, process::CommandExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use spatial_plugin_protocol::{
    PluginActivityNotice, ResourceAcquireParams, ResourceDemand, ResourceDevice,
    ResourcePauseParams, ResourcePauseResult, ResourcePriority, ResourceQueryParams,
    ResourceReclaimParams, ResourceReclaimResult, ResourceResumeParams, TaskProgressDetail,
    ViewerYieldPolicy, DEFAULT_RESOURCE_PAUSE_DEADLINE_MS, DEFAULT_RESOURCE_TTL_MS,
};
use spatial_sdk::api::programs::{find_user_program, is_program};
use spatial_sdk::{CancelToken, PluginContext, ResourceAcquireError, ResourceLeaseGuard};

use crate::spaces::{SpaceMix, StoredSpace};
use crate::store::{lock_cancellable, Progress, SearchPath, Space, Vector, Waited};
use crate::Config;

#[path = "text_jobs.rs"]
mod text_jobs;
use text_jobs::{JobError, JobOutcome, TextJob, TextJobs};

const MAX_REQUEST: usize = 16 * 1024 * 1024;
const MAX_HEADER: usize = 256 * 1024 * 1024;
const POLL: Duration = Duration::from_millis(40);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// Far above any embedding model, and small enough to allocate and add up.
const MAX_DIM: usize = 1 << 20;
const ROOT_RPC_TIMEOUT: Duration = Duration::from_secs(25);
const INDEX_RPC_TIMEOUT: Duration = Duration::from_secs(90);
const CONTROL_RPC_TIMEOUT: Duration = Duration::from_secs(3);
const PAUSE_QUIET_TIMEOUT: Duration = Duration::from_secs(5);
const WATCHDOG_IDLE_TIMEOUT: Duration = Duration::from_secs(6);
const QUERY_TIMEOUT: Duration = Duration::from_secs(10);
/// How long a request waits for text when it has no way to be asked again,
/// which leaves it time to answer within the host's 25 s.
pub(crate) const TEXT_LONG_WAIT: Duration = Duration::from_secs(20);
const TEXT_JOB_FIRST_RETRY: Duration = Duration::from_millis(250);
const TEXT_JOB_LAST_RETRY: Duration = Duration::from_secs(5);
const TEXT_CACHE_CAPACITY: usize = 32;
/// A nonlinear layout of a large catalog can take minutes on a CPU.
const MANIFOLD_TIMEOUT: Duration = Duration::from_secs(60 * 60);
const SPACES_TTL: Duration = Duration::from_secs(30);
const EXEMPLAR_RIDGE_LAMBDA: f64 = 0.08;
const NATIVE_HIT_LIMIT: usize = 1000;
const NATIVE_CACHE_CAPACITY: usize = 4;
const TEXT_SCORE_CACHE_CAPACITY: usize = 4;
const NATIVE_ERROR_TTL: Duration = Duration::from_secs(3);
const EXPLICIT_PATH_LIMIT: usize = 128;
const HYBRID_SEMANTIC_WEIGHT: f32 = 0.85;
const MIB: u64 = 1024 * 1024;
const DAEMON_GPU_HEADROOM_MIB: u64 = 2048;
/// Host capability advertising the resource-aware lease scheduler.
pub(crate) const HOST_CAP_RESOURCE_SCHEDULER: &str = "resource_scheduler_v1";
const DEFAULT_EMBEDDINGS_VRAM_MIB: u32 = 2048;
const DEFAULT_EMBEDDINGS_RAM_MIB: u32 = 1024;

#[derive(Clone)]
pub(crate) struct Scope<'a> {
    pub cancel: &'a CancelToken,
    pub superseded: Option<&'a CancelToken>,
}

impl Scope<'_> {
    pub fn check(&self) -> Result<()> {
        self.cancel.check()?;
        if let Some(token) = self.superseded {
            token.check()?;
        }
        Ok(())
    }
}

/// Total discoverable files and bytes per modality for a root (from `estimate`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EstimateTotals {
    pub by_kind: BTreeMap<String, KindTotal>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct KindTotal {
    pub total_files: u64,
    pub total_bytes: u64,
}

/// Live ETA and per-category progress breakdown reported in `PluginActivityNotice`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RunTelemetry {
    pub eta_seconds: Option<u64>,
    pub details: Vec<TaskProgressDetail>,
}

impl RunTelemetry {
    pub(crate) fn merge<'a>(
        items: impl IntoIterator<Item = &'a RunTelemetry>,
    ) -> Option<RunTelemetry> {
        let mut eta_seconds: Option<u64> = None;
        let mut by_label: BTreeMap<(u8, String), TaskProgressDetail> = BTreeMap::new();
        let mut any = false;
        for item in items {
            any = true;
            if let Some(secs) = item.eta_seconds {
                eta_seconds = Some(eta_seconds.unwrap_or(0).saturating_add(secs));
            }
            for detail in &item.details {
                let key = (label_order(&detail.label), detail.label.clone());
                by_label
                    .entry(key)
                    .and_modify(|acc| {
                        acc.done_bytes = acc.done_bytes.saturating_add(detail.done_bytes);
                        acc.total_bytes = acc.total_bytes.saturating_add(detail.total_bytes);
                        acc.done_count = acc.done_count.saturating_add(detail.done_count);
                        acc.total_count = acc.total_count.saturating_add(detail.total_count);
                        if let Some(bps) = detail.bytes_per_sec.filter(|bps| *bps > 0) {
                            acc.bytes_per_sec =
                                Some(acc.bytes_per_sec.unwrap_or(0).saturating_add(bps));
                        }
                    })
                    .or_insert_with(|| detail.clone());
            }
        }
        if !any {
            return None;
        }
        let details: Vec<_> = by_label.into_values().collect();
        (eta_seconds.is_some() || !details.is_empty()).then_some(RunTelemetry {
            eta_seconds,
            details,
        })
    }

    pub(crate) fn without_eta(&self) -> Self {
        Self {
            eta_seconds: None,
            details: self.details.clone(),
        }
    }
}

fn kind_order(kind: &str) -> u8 {
    match kind {
        "image" => 0,
        "document" => 1,
        "code" => 2,
        "pdf" => 3,
        "audio" => 4,
        "video" => 5,
        _ => 6,
    }
}

fn kind_label(kind: &str) -> String {
    match kind {
        "image" => "Images".into(),
        "document" => "Docs".into(),
        "code" => "Code".into(),
        "pdf" => "PDFs".into(),
        "audio" => "Audio".into(),
        "video" => "Videos".into(),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => "Other".into(),
            }
        }
    }
}

fn label_order(label: &str) -> u8 {
    match label {
        "Images" => 0,
        "Docs" => 1,
        "Code" => 2,
        "PDFs" => 3,
        "Audio" => 4,
        "Videos" => 5,
        _ => 6,
    }
}

fn parse_eta_seconds(value: &Value) -> Option<u64> {
    let secs = value.as_f64()?;
    (secs.is_finite() && secs >= 0.0).then(|| secs.ceil() as u64)
}

fn parse_run_telemetry(
    job: &Value,
    totals: Option<&EstimateTotals>,
    include_eta: bool,
) -> Option<RunTelemetry> {
    if job["scanning"].as_bool().unwrap_or(false) {
        return None;
    }
    let eta_seconds = if include_eta {
        parse_eta_seconds(&job["eta_seconds"])
    } else {
        None
    };
    let by_kind = job["by_kind"].as_object();
    let mut kinds: BTreeSet<&str> = BTreeSet::new();
    if let Some(totals) = totals {
        for (kind, total) in &totals.by_kind {
            if total.total_files > 0 {
                kinds.insert(kind.as_str());
            }
        }
    }
    if let Some(map) = by_kind {
        for kind in map.keys() {
            kinds.insert(kind.as_str());
        }
    }
    let mut ordered: Vec<&str> = kinds.into_iter().collect();
    ordered.sort_by(|left, right| {
        kind_order(left)
            .cmp(&kind_order(right))
            .then(left.cmp(right))
    });

    let mut details = Vec::new();
    for kind in ordered {
        let run = by_kind.and_then(|map| map.get(kind));
        let run_total_files = run.and_then(|v| v["total_files"].as_u64()).unwrap_or(0);
        let run_done_files = run.and_then(|v| v["done_files"].as_u64()).unwrap_or(0);
        let run_total_bytes = run.and_then(|v| v["total_bytes"].as_u64()).unwrap_or(0);
        let run_done_bytes = run.and_then(|v| v["done_bytes"].as_u64()).unwrap_or(0);
        let bytes_per_sec = run
            .and_then(|v| v["bytes_per_sec"].as_f64())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.round() as u64)
            .filter(|v| *v > 0);
        let (done_count, total_count, done_bytes, total_bytes) =
            if let Some(root_total) = totals.and_then(|t| t.by_kind.get(kind)) {
                let total_count = root_total.total_files.max(run_total_files);
                let total_bytes = root_total.total_bytes.max(run_total_bytes);
                let already_files = total_count.saturating_sub(run_total_files);
                let already_bytes = total_bytes.saturating_sub(run_total_bytes);
                (
                    already_files
                        .saturating_add(run_done_files)
                        .min(total_count),
                    total_count,
                    already_bytes
                        .saturating_add(run_done_bytes)
                        .min(total_bytes),
                    total_bytes,
                )
            } else {
                (
                    run_done_files.min(run_total_files),
                    run_total_files,
                    run_done_bytes.min(run_total_bytes),
                    run_total_bytes,
                )
            };
        if total_count == 0 {
            continue;
        }
        details.push(TaskProgressDetail {
            label: kind_label(kind),
            done_bytes,
            total_bytes,
            bytes_per_sec,
            done_count,
            total_count,
        });
    }
    (eta_seconds.is_some() || !details.is_empty()).then_some(RunTelemetry {
        eta_seconds,
        details,
    })
}

fn parse_estimate_telemetry(value: &Value) -> (Option<EstimateTotals>, Option<RunTelemetry>) {
    let Some(counts) = value["counts"].as_object() else {
        return (None, None);
    };
    let total_bytes_by_kind = value["total_bytes_by_kind"].as_object();
    let pending_counts = value["pending_counts"].as_object();
    let pending_bytes_by_kind = value["pending_bytes_by_kind"].as_object();
    let pending_files = value["pending_files"].as_u64().unwrap_or(0);
    let eta_seconds = if pending_files > 0 {
        parse_eta_seconds(&value["estimated_seconds"])
    } else {
        None
    };

    let mut totals = EstimateTotals::default();
    let mut kinds: Vec<&str> = counts
        .iter()
        .filter_map(|(kind, count)| (count.as_u64().unwrap_or(0) > 0).then_some(kind.as_str()))
        .collect();
    kinds.sort_by(|left, right| {
        kind_order(left)
            .cmp(&kind_order(right))
            .then(left.cmp(right))
    });

    let mut details = Vec::new();
    for kind in kinds {
        let total_count = counts.get(kind).and_then(Value::as_u64).unwrap_or(0);
        if total_count == 0 {
            continue;
        }
        let total_bytes = total_bytes_by_kind
            .and_then(|map| map.get(kind))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let pending_count = pending_counts
            .and_then(|map| map.get(kind))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let pending_bytes = pending_bytes_by_kind
            .and_then(|map| map.get(kind))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        totals.by_kind.insert(
            kind.to_owned(),
            KindTotal {
                total_files: total_count,
                total_bytes,
            },
        );
        details.push(TaskProgressDetail {
            label: kind_label(kind),
            done_bytes: total_bytes.saturating_sub(pending_bytes),
            total_bytes,
            bytes_per_sec: None,
            done_count: total_count.saturating_sub(pending_count),
            total_count,
        });
    }
    let totals_opt = (!totals.by_kind.is_empty()).then_some(totals);
    let telemetry_opt = (eta_seconds.is_some() || !details.is_empty()).then_some(RunTelemetry {
        eta_seconds,
        details,
    });
    (totals_opt, telemetry_opt)
}

#[derive(Default)]
pub(crate) struct GpuGate(Mutex<GpuBurst>);

#[derive(Default)]
struct GpuBurst {
    request: Option<u64>,
    running: usize,
    borrowers: usize,
    background_borrowed: bool,
    scheduled_active: bool,
    last_notice: PluginActivityNotice,
    idle_notice: PluginActivityNotice,
}

struct GpuWork {
    gate: Arc<GpuGate>,
    ctx: PluginContext,
    borrowed: bool,
}

struct BorrowRollback<'a> {
    gate: &'a GpuGate,
    ctx: &'a PluginContext,
    armed: bool,
}

impl Drop for BorrowRollback<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.gate.release_background_borrow(self.ctx);
        }
    }
}

/// Temporary viewer billboard VRAM cap requested when borrowing the viewer's GPU.
const BORROW_EVICT_TO_MIB: u32 = 256;

impl GpuGate {
    fn report(
        self: &Arc<Self>,
        ctx: &PluginContext,
        jobs: usize,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
        borrowed: bool,
    ) -> Result<(GpuWork, Option<u64>)> {
        let mut burst = self.0.lock().unwrap();
        let notice = PluginActivityNotice {
            busy_local_gpu: true,
            local_gpu_shared: borrowed,
            evict_to_mib: borrowed.then_some(BORROW_EVICT_TO_MIB),
            active_jobs: u32::try_from(jobs).unwrap_or(u32::MAX),
            message: Some("Embedding media".into()),
            progress,
            eta_seconds: telemetry.and_then(|t| t.eta_seconds),
            details: telemetry.map(|t| t.details.clone()).unwrap_or_default(),
            ..Default::default()
        };
        if borrowed {
            if burst.request.is_none() {
                burst.request = Some(ctx.request_gpu_yield(notice.clone())?);
                burst.last_notice = notice;
            }
            burst.borrowers += 1;
        } else if burst.request.is_none() {
            ctx.send_activity(notice.clone())?;
            burst.last_notice = notice;
        }
        burst.running += 1;
        burst.idle_notice = PluginActivityNotice::default();
        Ok((
            GpuWork {
                gate: Arc::clone(self),
                ctx: ctx.clone(),
                borrowed,
            },
            burst.request,
        ))
    }

    fn begin(
        self: &Arc<Self>,
        scope: &Scope<'_>,
        ctx: &PluginContext,
        jobs: usize,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
        timeout: Duration,
    ) -> Result<GpuWork> {
        scope.check()?;
        let (work, request) = self.report(ctx, jobs, progress, telemetry, true)?;
        let request = request.expect("borrow request");
        wait_yield_ack(scope, ctx, request, timeout)?;
        Ok(work)
    }

    /// Acquires (or updates) a persistent viewer GPU borrow that spans multiple
    /// `enrich` calls while a continuous `wait=false` indexing job runs.
    pub(crate) fn begin_background_borrow(
        &self,
        scope: &Scope<'_>,
        ctx: &PluginContext,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
        timeout: Duration,
    ) -> Result<()> {
        scope.check()?;
        let notice = PluginActivityNotice {
            busy_local_gpu: true,
            local_gpu_shared: true,
            evict_to_mib: Some(BORROW_EVICT_TO_MIB),
            yield_request: None,
            active_jobs: 1,
            message: Some("Embedding media".into()),
            progress,
            eta_seconds: telemetry.and_then(|t| t.eta_seconds),
            details: telemetry.map(|t| t.details.clone()).unwrap_or_default(),
            resource_demand: None,
        };
        let (request, newly_acquired) = {
            let mut burst = self.0.lock().unwrap();
            let newly_acquired = !burst.background_borrowed;
            if newly_acquired {
                burst.background_borrowed = true;
                burst.running += 1;
                burst.borrowers += 1;
            }
            if burst.request.is_none() {
                match ctx.request_gpu_yield(notice.clone()) {
                    Ok(seq) => {
                        burst.request = Some(seq);
                        let mut tracked = notice;
                        tracked.yield_request = Some(seq);
                        burst.last_notice = tracked;
                    }
                    Err(error) => {
                        if newly_acquired {
                            burst.background_borrowed = false;
                            burst.running -= 1;
                            burst.borrowers -= 1;
                        }
                        return Err(error);
                    }
                }
            } else {
                let mut notice = notice;
                notice.yield_request = burst.request;
                if burst.last_notice != notice && ctx.send_activity(notice.clone()).is_ok() {
                    burst.last_notice = notice;
                }
            }
            burst.idle_notice = PluginActivityNotice::default();
            (
                burst.request.expect("background borrow request"),
                newly_acquired,
            )
        };
        let mut rollback = BorrowRollback {
            gate: self,
            ctx,
            armed: newly_acquired,
        };
        wait_yield_ack(scope, ctx, request, timeout)?;
        rollback.armed = false;
        Ok(())
    }

    pub(crate) fn report_scheduled_progress(
        &self,
        ctx: &PluginContext,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
    ) {
        let mut burst = self.0.lock().unwrap();
        burst.scheduled_active = true;
        let notice = PluginActivityNotice {
            busy_local_gpu: true,
            local_gpu_shared: false,
            evict_to_mib: None,
            yield_request: None,
            active_jobs: 1,
            message: Some("Embedding media".into()),
            progress,
            eta_seconds: telemetry.and_then(|t| t.eta_seconds),
            details: telemetry.map(|t| t.details.clone()).unwrap_or_default(),
            resource_demand: None,
        };
        if burst.last_notice != notice && ctx.send_activity(notice.clone()).is_ok() {
            burst.last_notice = notice;
        }
    }

    /// Clears `busy_local_gpu` previously published via [`Self::report_scheduled_progress`]
    /// when a scheduled lease pauses, releases, or completes.
    pub(crate) fn clear_scheduled_progress(&self, ctx: &PluginContext) {
        let mut burst = self.0.lock().unwrap();
        if !burst.scheduled_active {
            return;
        }
        burst.scheduled_active = false;
        if burst.request.is_none() {
            let notice = PluginActivityNotice {
                busy_local_gpu: burst.running != 0,
                ..Default::default()
            };
            let _ = ctx.send_activity(notice.clone());
            burst.last_notice = notice;
        }
    }

    pub(crate) fn update_background_borrow(
        &self,
        ctx: &PluginContext,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
    ) {
        let mut burst = self.0.lock().unwrap();
        if !burst.background_borrowed {
            return;
        }
        let notice = PluginActivityNotice {
            busy_local_gpu: true,
            local_gpu_shared: true,
            evict_to_mib: Some(BORROW_EVICT_TO_MIB),
            yield_request: burst.request,
            active_jobs: 1,
            message: Some("Embedding media".into()),
            progress,
            eta_seconds: telemetry.and_then(|t| t.eta_seconds),
            details: telemetry.map(|t| t.details.clone()).unwrap_or_default(),
            resource_demand: None,
        };
        if burst.last_notice != notice && ctx.send_activity(notice.clone()).is_ok() {
            burst.last_notice = notice;
        }
    }

    pub(crate) fn release_background_borrow(&self, ctx: &PluginContext) {
        let mut burst = self.0.lock().unwrap();
        if !burst.background_borrowed {
            return;
        }
        burst.background_borrowed = false;
        burst.running -= 1;
        burst.borrowers -= 1;
        if burst.borrowers == 0 {
            burst.request = None;
        }
        if burst.request.is_none() {
            let notice = PluginActivityNotice {
                busy_local_gpu: burst.running != 0,
                ..Default::default()
            };
            let _ = ctx.send_activity(notice.clone());
            burst.last_notice = notice;
        }
    }

    fn idle_activity(
        &self,
        ctx: &PluginContext,
        reason: Option<&str>,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
    ) {
        let mut burst = self.0.lock().unwrap();
        let notice = PluginActivityNotice {
            message: reason.map(str::to_owned),
            progress,
            eta_seconds: if reason.is_some() {
                None
            } else {
                telemetry.and_then(|t| t.eta_seconds)
            },
            details: telemetry.map(|t| t.details.clone()).unwrap_or_default(),
            ..Default::default()
        };
        if burst.running == 0
            && notice != burst.idle_notice
            && ctx.send_activity(notice.clone()).is_ok()
        {
            burst.idle_notice = notice;
        }
    }
}

fn wait_yield_ack(
    scope: &Scope<'_>,
    ctx: &PluginContext,
    request: u64,
    timeout: Duration,
) -> Result<()> {
    let deadline = Instant::now() + timeout;
    while ctx.last_yield_ack() < request {
        scope.check()?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        thread::sleep(remaining.min(Duration::from_millis(10)));
    }
    scope.check()?;
    Ok(())
}

impl Drop for GpuWork {
    fn drop(&mut self) {
        let mut burst = self.gate.0.lock().unwrap();
        burst.running -= 1;
        if self.borrowed {
            burst.borrowers -= 1;
            if burst.borrowers == 0 {
                burst.request = None;
            }
        }
        if burst.request.is_none() && (self.borrowed || burst.running == 0) {
            let notice = PluginActivityNotice {
                busy_local_gpu: burst.running != 0,
                ..Default::default()
            };
            let _ = self.ctx.send_activity(notice.clone());
            burst.last_notice = notice;
        }
    }
}

#[derive(Default, Deserialize)]
struct GpuStatus {
    supports_gpu: bool,
    gpu_resident: bool,
    driver_vram_free_bytes: Option<u64>,
    peak_vram_mib: u64,
    #[serde(default)]
    resident_vram_mib: Option<u64>,
    active_leases: Vec<Value>,
}

impl GpuStatus {
    fn effective_peak_vram_mib(&self) -> u32 {
        let peak = u32::try_from(self.peak_vram_mib).unwrap_or(u32::MAX);
        if peak > 0 {
            peak
        } else {
            DEFAULT_EMBEDDINGS_VRAM_MIB
        }
    }

    /// Honestly reports GPU memory still retained in VRAM (`0` only when weights
    /// are confirmed not resident; otherwise `resident_vram_mib.unwrap_or(peak_vram_mib)`).
    fn honest_retained_vram_mib(&self, fallback_mib: u32) -> u32 {
        if !self.gpu_resident {
            return 0;
        }
        let raw = self.resident_vram_mib.unwrap_or(self.peak_vram_mib);
        let mib = u32::try_from(raw).unwrap_or(u32::MAX);
        if mib > 0 {
            mib
        } else {
            fallback_mib
        }
    }

    fn gpu_blocker(&self) -> Option<&'static str> {
        if !self.supports_gpu {
            return Some("media-index backend does not support GPU inference");
        }
        if !self.active_leases.is_empty() {
            return Some("media-index GPU is reserved by another client");
        }
        None
    }

    fn admits_auto(&self) -> bool {
        let model_mib = if self.gpu_resident {
            0
        } else {
            self.peak_vram_mib
        };
        self.gpu_blocker().is_none()
            && self.driver_vram_free_bytes.is_some_and(|free| {
                free >= model_mib
                    .saturating_add(DAEMON_GPU_HEADROOM_MIB)
                    .saturating_mul(MIB)
            })
    }
}

enum Inference<'a> {
    Interactive,
    Background {
        progress: Option<(u64, u64)>,
        telemetry: Option<&'a RunTelemetry>,
        lend_gpu: bool,
    },
}

fn gpu_contention<T>(result: &Result<T>) -> bool {
    result.as_ref().is_err_and(|error| {
        error.downcast_ref::<RemoteError>().is_some_and(|error| {
            matches!(
                error.code.as_str(),
                "gpu_yield_blocked" | "insufficient_vram" | "gpu_unavailable"
            )
        })
    })
}

fn estimated_remaining(stats: &Value) -> Option<usize> {
    let total = stats["total_estimated"]
        .as_u64()
        .filter(|total| *total > 0)
        .or_else(|| stats["total_files"].as_u64())?;
    let done = stats["indexed_files"]
        .as_u64()
        .or_else(|| stats["done_files"].as_u64())?;
    usize::try_from(total.saturating_sub(done)).ok()
}

pub(crate) enum RootPending {
    Paused,
    Running,
    Failed(String),
    Remaining(usize),
    Unknown,
}

pub(crate) struct RootCheck {
    pub pending: RootPending,
    pub telemetry: Option<RunTelemetry>,
    pub estimate_totals: Option<EstimateTotals>,
    pub run_remaining: Option<usize>,
    pub failed_paths: BTreeMap<String, String>,
    pub scanning: bool,
}

pub(crate) struct VectorPage {
    pub rows: Rows,
    pub cursor: Option<f64>,
    pub generation: Option<u64>,
    pub incremental: bool,
}

#[derive(Deserialize)]
pub(crate) struct BackgroundIndexStart {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub remaining: Option<usize>,
    #[serde(default)]
    pub request: Option<Value>,
}

#[derive(Default)]
struct WatchdogState {
    spawned: bool,
    shutdown: bool,
    closing: bool,
    active: bool,
    pausing: bool,
    in_calls: usize,
    idle_since: Option<Instant>,
    paused_by_watchdog: bool,
    ctx: Option<PluginContext>,
}

#[derive(Default)]
struct BorrowWatchdog {
    state: Mutex<WatchdogState>,
    wake: Condvar,
}

pub(crate) struct EnrichCallGuard {
    watchdog: Arc<BorrowWatchdog>,
}

impl Drop for EnrichCallGuard {
    fn drop(&mut self) {
        let mut state = self.watchdog.state.lock().unwrap();
        state.in_calls = state.in_calls.saturating_sub(1);
        if state.in_calls == 0 {
            state.idle_since = Some(Instant::now());
            self.watchdog.wake.notify_all();
        }
    }
}

const MAX_RELEASED_LEASE_HISTORY: usize = 64;

#[derive(Default)]
struct PauseGateState {
    paused: bool,
    in_flight_gpu_start: usize,
    paused_by_scheduler: bool,
    last_seq: u64,
    last_lease_vram_mib: u32,
    last_resident_vram_mib: u32,
    released_leases: VecDeque<String>,
}

/// Lock-free (with respect to `runtime.bulk` and `daemon.bulk`) cooperative
/// preemption gate parked on a `Condvar` and checked between embedding batches.
#[derive(Default)]
pub(crate) struct PauseGate {
    state: Mutex<PauseGateState>,
    changed: Condvar,
}

pub(crate) struct GpuStartGuard {
    gate: Arc<PauseGate>,
}

impl Drop for GpuStartGuard {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap();
        state.in_flight_gpu_start = state.in_flight_gpu_start.saturating_sub(1);
        if state.in_flight_gpu_start == 0 {
            self.gate.changed.notify_all();
        }
    }
}

enum PauseEnter {
    Stale,
    AlreadyReleased { fallback_vram_mib: u32 },
    Entered { fallback_vram_mib: u32 },
}

impl PauseGate {
    pub(crate) fn is_paused(&self) -> bool {
        self.state.lock().unwrap().paused
    }

    pub(crate) fn take_scheduler_paused(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        std::mem::take(&mut state.paused_by_scheduler)
    }

    pub(crate) fn record_lease_vram(&self, vram_mib: u32) {
        self.state.lock().unwrap().last_lease_vram_mib = vram_mib;
    }

    pub(crate) fn record_resident_vram(&self, vram_mib: u32) {
        self.state.lock().unwrap().last_resident_vram_mib = vram_mib;
    }

    pub(crate) fn last_resident_vram_mib(&self) -> u32 {
        self.state.lock().unwrap().last_resident_vram_mib
    }

    pub(crate) fn last_lease_vram_mib(&self) -> u32 {
        let vram = self.state.lock().unwrap().last_lease_vram_mib;
        if vram > 0 {
            vram
        } else {
            DEFAULT_EMBEDDINGS_VRAM_MIB
        }
    }

    /// Marks the start of a GPU RPC launch; rejects immediately if paused so
    /// `on_resource_pause` cannot race a new `index_folders` / `resume` call.
    pub(crate) fn begin_gpu_start(self: &Arc<Self>) -> Result<GpuStartGuard> {
        let mut state = self.state.lock().unwrap();
        if state.paused {
            return Err(GpuBlocked("Paused by resource scheduler".into()).into());
        }
        state.in_flight_gpu_start += 1;
        Ok(GpuStartGuard {
            gate: Arc::clone(self),
        })
    }

    /// Parks cleanly on the `Condvar` while paused up to `max_wait`, waking
    /// immediately on resume or cancellation. Returns `Ok(true)` if resumed.
    #[allow(dead_code)]
    pub(crate) fn wait_while_paused(&self, scope: &Scope<'_>, max_wait: Duration) -> Result<bool> {
        let deadline = Instant::now() + max_wait;
        let mut state = self.state.lock().unwrap();
        while state.paused {
            drop(state);
            scope.check()?;
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Ok(false);
            }
            let locked = self.state.lock().unwrap();
            if !locked.paused {
                return Ok(true);
            }
            let (next, _) = self.changed.wait_timeout(locked, rem.min(POLL)).unwrap();
            state = next;
        }
        Ok(true)
    }

    fn enter_pause(&self, seq: u64, lease_ids: &[String], wait_deadline: Instant) -> PauseEnter {
        let mut state = self.state.lock().unwrap();
        if seq > 0 && seq < state.last_seq {
            return PauseEnter::Stale;
        }
        state.last_seq = state.last_seq.max(seq);
        let fallback = if state.last_lease_vram_mib > 0 {
            state.last_lease_vram_mib
        } else {
            DEFAULT_EMBEDDINGS_VRAM_MIB
        };
        if !lease_ids.is_empty()
            && lease_ids
                .iter()
                .all(|id| state.released_leases.iter().any(|released| released == id))
        {
            return PauseEnter::AlreadyReleased {
                fallback_vram_mib: fallback,
            };
        }
        state.paused = true;
        state.paused_by_scheduler = true;
        self.changed.notify_all();
        while state.in_flight_gpu_start > 0 {
            let rem = wait_deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            let (next, _) = self.changed.wait_timeout(state, rem.min(POLL)).unwrap();
            state = next;
        }
        PauseEnter::Entered {
            fallback_vram_mib: fallback,
        }
    }

    fn leave_pause(&self, seq: u64) -> bool {
        let mut state = self.state.lock().unwrap();
        if seq > 0 && seq < state.last_seq {
            return false;
        }
        state.last_seq = state.last_seq.max(seq);
        state.paused = false;
        self.changed.notify_all();
        true
    }

    /// Reverts a failed pause (`paused == false`) so `PauseGate` does not stay wedged
    /// while the host keeps the lease active. Returns `true` only if `seq` was still current.
    fn abort_pause(&self, seq: u64) -> bool {
        let mut state = self.state.lock().unwrap();
        if state.last_seq == seq {
            state.paused = false;
            state.paused_by_scheduler = false;
            self.changed.notify_all();
            true
        } else {
            false
        }
    }

    /// Clears `paused` when the plugin explicitly releases its background lease (preserving
    /// monotonic `last_seq`), and records `lease_id` so an in-flight `plugin.resource_pause`
    /// targeting that already-released lease cannot re-wedge `PauseGate` afterwards.
    fn clear_on_lease_release(&self, lease_id: &str) {
        let mut state = self.state.lock().unwrap();
        if !lease_id.is_empty()
            && !state
                .released_leases
                .iter()
                .any(|released| released == lease_id)
        {
            if state.released_leases.len() >= MAX_RELEASED_LEASE_HISTORY {
                state.released_leases.pop_front();
            }
            state.released_leases.push_back(lease_id.to_owned());
        }
        if state.paused || state.paused_by_scheduler {
            state.paused = false;
            state.paused_by_scheduler = false;
            self.changed.notify_all();
        }
    }
}

enum SideControlOpen {
    Connected(Connection),
    DaemonAbsent,
    Failed(String),
}

pub(crate) struct Daemon {
    config: Config,
    pub gpu: Arc<GpuGate>,
    bulk: Mutex<Option<Connection>>,
    query: Mutex<QueryConnection>,
    startup: Mutex<Startup>,
    watchdog: Arc<BorrowWatchdog>,
    pause_gate: Arc<PauseGate>,
    resource_lease: Mutex<Option<ResourceLeaseGuard>>,
    /// What the last connected daemon offers. Outlives its connections.
    offer: Mutex<Offer>,
    text_jobs: TextJobs,
    /// The connection that text jobs run on, one at a time.
    text_connection: Mutex<Option<Connection>>,
}

/// Protocol v2 features beyond the base commands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Capabilities {
    pub manifold_project: bool,
    pub manifold_2d: bool,
    pub modality_alignment: bool,
    pub weighted_mix: bool,
    pub exemplar_axis: bool,
    pub list_spaces: bool,
}

impl Capabilities {
    fn read(names: &[String]) -> Self {
        let has = |name: &str| names.iter().any(|advertised| advertised == name);
        Self {
            manifold_project: has("manifold_project"),
            manifold_2d: has("manifold_2d"),
            modality_alignment: has("modality_alignment"),
            weighted_mix: has("weighted_mix"),
            exemplar_axis: has("exemplar_axis"),
            list_spaces: has("list_spaces"),
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct Offer {
    /// `None` until a daemon has answered.
    pub capabilities: Option<Capabilities>,
    /// The space that embedded text lands in.
    pub text_space: Option<String>,
    pub spaces: Vec<StoredSpace>,
    /// The daemon that answered.
    daemon: DaemonIdentity,
    /// When the spaces under these roots were last listed.
    listed: Option<(Instant, BTreeSet<String>)>,
}

impl Offer {
    pub fn image_space(&self) -> Option<Space> {
        let space = self.daemon.spaces.as_ref()?.get("image")?;
        Some(Space {
            id: space.space_id.clone(),
            dim: space.dimension,
        })
    }

    /// Whether the daemon embeds new files in `space`.
    pub fn embeds_in(&self, space: &str) -> bool {
        let spaces = self.daemon.spaces.iter().flat_map(BTreeMap::values);
        spaces.into_iter().any(|known| known.space_id == space)
    }
}

#[derive(Deserialize)]
struct RawManifoldReply {
    paths: Vec<String>,
    coords: Vec<Vec<f32>>,
}

pub(crate) struct ManifoldReply {
    pub paths: Vec<String>,
    pub coords: Vec<[f32; 3]>,
}

#[derive(Deserialize)]
pub(crate) struct ExemplarReply {
    pub direction: Vec<f64>,
    pub mean_projection: f64,
    pub scale_p98: f64,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let mut state = self.watchdog.state.lock().unwrap();
        state.shutdown = true;
        state.active = false;
        self.watchdog.wake.notify_all();
    }
}

#[derive(Default)]
struct QueryConnection {
    connection: Option<Connection>,
    /// Text vectors by instruction and text.
    cache: HashMap<(String, String), Arc<Vector>>,
    native: VecDeque<NativeSearchCache>,
    /// `None` where the daemon cannot score texts.
    text_scores: VecDeque<(TextScoreKey, Option<Arc<TextScores>>)>,
    /// Stored vectors by space and root. Files without a root share one entry.
    stored: BTreeMap<(String, Option<String>), StoredVectors>,
    /// The socket of the daemon that answered, which a projection checks
    /// before it reads a cached text answer without connecting.
    answered_by: Option<(u64, u64)>,
}

#[derive(Default)]
struct StoredVectors {
    rows: Rows,
    /// The files without a root that were asked for.
    files: BTreeSet<String>,
    cursor: Option<f64>,
    generation: Option<u64>,
    /// The enrichment revision of the last complete read.
    revision: Option<u64>,
}

impl QueryConnection {
    fn forget_text(&mut self) {
        self.cache.clear();
        self.native.clear();
        self.text_scores.clear();
    }

    fn refresh(&mut self, connection: &mut Connection) {
        if std::mem::take(&mut connection.fresh) {
            self.forget_text();
            self.stored.clear();
        }
        self.answered_by = connection.identity.socket;
    }
}

#[derive(Clone, PartialEq, Eq)]
struct TextScoreKey {
    prompts: Vec<String>,
    roots: BTreeSet<String>,
    explicit_paths: BTreeSet<String>,
    revision: u64,
}

/// How the daemon scores a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeMode {
    /// Blends filename and text matches with embedding similarity.
    Hybrid,
    /// Embedding similarity alone.
    Semantic,
}

impl NativeMode {
    fn name(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Semantic => "semantic",
        }
    }

    /// The weight the daemon gives a hit with no lexical match.
    pub fn semantic_weight(self) -> f32 {
        match self {
            Self::Hybrid => HYBRID_SEMANTIC_WEIGHT,
            Self::Semantic => 1.0,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct NativeSearchKey {
    text: String,
    mode: NativeMode,
    paths: Vec<SearchPath>,
    revision: u64,
}

struct NativeSearchCache {
    key: NativeSearchKey,
    result: Arc<NativeSearch>,
    /// When to ask again for what a partial result lacks.
    expires: Option<Instant>,
}

#[derive(Default)]
pub(crate) struct NativeSearch {
    pub hits: BTreeMap<String, SearchHit>,
    roots: BTreeSet<String>,
    pub warning: Option<String>,
}

impl NativeSearch {
    pub fn covers(&self, path: &SearchPath) -> bool {
        path.root
            .as_ref()
            .is_some_and(|root| self.roots.contains(root))
            || Path::new(&path.path)
                .ancestors()
                .filter_map(Path::to_str)
                .any(|ancestor| self.roots.contains(ancestor))
    }

    pub fn is_available(&self) -> bool {
        !self.roots.is_empty() || !self.hits.is_empty()
    }

    fn add(&mut self, hits: Vec<SearchHit>, semantic_weight: f32, preserve_lexical: bool) {
        for mut hit in hits {
            if hit.score.is_finite() && (0.0..=1.0).contains(&hit.score) {
                if !preserve_lexical || !hit.is_lexical_match() {
                    hit.score *= semantic_weight;
                }
                if self
                    .hits
                    .get(&hit.path)
                    .is_none_or(|previous| hit.score > previous.score)
                {
                    self.hits.insert(hit.path.clone(), hit);
                }
            }
        }
    }
}

#[derive(Deserialize)]
struct SearchResponse {
    mode: Option<String>,
    hits: Vec<SearchHit>,
}

#[derive(Deserialize)]
pub(crate) struct SearchHit {
    path: String,
    pub score: f32,
    #[serde(alias = "modality")]
    kind: String,
    pub space_id: Option<String>,
    pub sha256: Option<String>,
    page: Option<usize>,
    #[serde(rename = "box")]
    bounds: Option<[f32; 4]>,
    time_range: Option<[f32; 2]>,
    snippet: Option<String>,
}

impl SearchHit {
    fn is_lexical_match(&self) -> bool {
        // Explicit path search returns 1.0 for exact filename matches and wraps
        // partial lexical/filename hits in `<mark>...</mark>`, leaving semantic-only
        // hits (including plain preview snippets) unhighlighted.
        self.score >= 0.999
            || self
                .snippet
                .as_deref()
                .is_some_and(|snippet| snippet.contains("<mark>"))
    }

    pub fn detail(&self) -> String {
        let mut parts = vec![self.kind.clone()];
        if let Some(page) = self.page {
            parts.push(format!("page {page}"));
        }
        if let Some([start, end]) = self.time_range {
            parts.push(format!("{start:.1}–{end:.1} s"));
        }
        if let Some([x0, y0, x1, y1]) = self.bounds {
            parts.push(format!("region ({x0:.2}, {y0:.2})–({x1:.2}, {y1:.2})"));
        }
        if let Some(snippet) = &self.snippet {
            parts.push(
                snippet
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(100)
                    .collect(),
            );
        }
        parts.join(" · ")
    }
}

#[derive(Default)]
struct Startup {
    child: Option<Child>,
    message: Option<String>,
    /// Whether media-index ever answered here; `None` before the first try.
    /// One that did is installed, wherever that is, so it is waited for.
    answered: Option<bool>,
}

/// Why nothing answers at the socket, when waiting alone changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Absence {
    NotInstalled,
    NotRunning,
}

impl Absence {
    pub fn message(self) -> &'static str {
        match self {
            Self::NotInstalled => "media-index is not installed",
            Self::NotRunning => "media-index is installed but not running",
        }
    }

    /// The same for the panel, which names media-index already.
    pub fn explanation(self) -> String {
        let state = match self {
            Self::NotInstalled => "Not installed",
            Self::NotRunning => "Installed, but not running",
        };
        format!("{state}. Needed for features such as this layout and semantic search.")
    }
}

/// The absence behind an unanswered socket. None while the plugin can start
/// `daemon_command` itself, or when that names some other missing program,
/// which the failed start reports.
fn absence(daemon_command: &str, installed: impl Fn(&str) -> Option<PathBuf>) -> Option<Absence> {
    let program = shlex::split(daemon_command).and_then(|args| args.into_iter().next());
    if let Some(program) = &program {
        if installed(program).is_some() || !is_media_index(program) {
            return None;
        }
    }
    Some(match installed("media-index") {
        Some(_) => Absence::NotRunning,
        None => Absence::NotInstalled,
    })
}

fn is_media_index(program: &str) -> bool {
    Path::new(program)
        .file_name()
        .is_some_and(|name| name == "media-index")
}

/// Where `program` is, given as a path or as a name to look up.
fn installed(program: &str) -> Option<PathBuf> {
    let path = Path::new(program);
    if path.components().count() > 1 {
        is_program(path).then(|| path.to_owned())
    } else {
        find_user_program(program)
    }
}

#[derive(Debug)]
pub(crate) struct Unavailable {
    message: String,
    /// Nothing listens at the socket, but a daemon that starts there will.
    may_start: bool,
}

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Unavailable {}

/// media-index is not ready to read text. The work goes on, and asking again
/// collects the answer.
#[derive(Debug)]
pub(crate) struct TextPending(Progress);

impl std::fmt::Display for TextPending {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}. Try again in a moment.", self.0)
    }
}

impl std::error::Error for TextPending {}

#[derive(Debug)]
pub(crate) struct GpuBlocked(String);

impl std::fmt::Display for GpuBlocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuBlocked {}

impl Daemon {
    pub fn new(config: Config, gpu: Arc<GpuGate>) -> Self {
        Self {
            config,
            gpu,
            bulk: Mutex::default(),
            query: Mutex::default(),
            startup: Mutex::default(),
            watchdog: Arc::default(),
            pause_gate: Arc::default(),
            resource_lease: Mutex::default(),
            offer: Mutex::default(),
            text_jobs: TextJobs::default(),
            text_connection: Mutex::default(),
        }
    }

    pub fn offer(&self) -> Offer {
        self.offer.lock().unwrap().clone()
    }

    pub fn is_resource_paused(&self) -> bool {
        self.pause_gate.is_paused()
    }

    pub fn take_scheduler_paused(&self) -> bool {
        self.pause_gate.take_scheduler_paused()
    }

    pub fn begin_gpu_start(&self) -> Result<GpuStartGuard> {
        self.pause_gate.begin_gpu_start()
    }

    #[allow(dead_code)]
    pub fn wait_while_paused(&self, scope: &Scope<'_>, max_wait: Duration) -> Result<bool> {
        self.pause_gate.wait_while_paused(scope, max_wait)
    }

    pub fn has_active_resource_lease(&self) -> bool {
        self.resource_lease.lock().unwrap().is_some() && !self.pause_gate.is_paused()
    }

    pub fn release_background_resource_lease(&self, retained_vram_mib: u32) {
        let guard = self.resource_lease.lock().unwrap().take();
        if let Some(guard) = guard {
            self.pause_gate.clear_on_lease_release(guard.lease_id());
            let _ = guard.release_with_retained(retained_vram_mib, 0);
        }
    }

    /// Releases any active background resource lease using honest retained VRAM from
    /// `wire` (when connected and healthy) or the cached resident VRAM / side-control query.
    pub fn release_background_resource_lease_with_wire(
        &self,
        wire: Option<&mut Wire<'_, '_>>,
        ctx: Option<&PluginContext>,
    ) {
        let guard = self.resource_lease.lock().unwrap().take();
        if let Some(ctx) = ctx {
            self.gpu.clear_scheduled_progress(ctx);
        }
        let Some(guard) = guard else {
            return;
        };
        self.pause_gate.clear_on_lease_release(guard.lease_id());
        let retained = self.resolve_release_retained_vram(wire);
        let _ = guard.release_with_retained(retained, 0);
    }

    fn resolve_release_retained_vram(&self, wire: Option<&mut Wire<'_, '_>>) -> u32 {
        let fallback = self
            .pause_gate
            .last_resident_vram_mib()
            .max(self.pause_gate.last_lease_vram_mib());
        if let Some(wire) = wire.filter(|wire| !wire.is_desynced()) {
            match wire.gpu_status() {
                Ok(Some(status)) => {
                    let mib = status.honest_retained_vram_mib(fallback);
                    self.pause_gate.record_resident_vram(mib);
                    mib
                }
                Ok(None) => {
                    self.pause_gate.record_resident_vram(0);
                    0
                }
                Err(_) => fallback,
            }
        } else {
            self.query_side_retained_vram(Instant::now() + Duration::from_millis(500), fallback)
        }
    }

    fn query_side_retained_vram(&self, deadline: Instant, fallback_vram_mib: u32) -> u32 {
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        match self.open_side_control(&scope, deadline) {
            SideControlOpen::DaemonAbsent => {
                self.pause_gate.record_resident_vram(0);
                0
            }
            SideControlOpen::Failed(_) => fallback_vram_mib,
            SideControlOpen::Connected(mut connection) => {
                let mut wire = connection.wire(&scope);
                wire.deadline = deadline;
                match wire.gpu_status() {
                    Ok(Some(status)) => {
                        let mib = status.honest_retained_vram_mib(fallback_vram_mib);
                        self.pause_gate.record_resident_vram(mib);
                        mib
                    }
                    Ok(None) => {
                        self.pause_gate.record_resident_vram(0);
                        0
                    }
                    Err(_) => fallback_vram_mib,
                }
            }
        }
    }

    fn set_resource_lease_paused(&self, paused: bool) {
        if let Some(guard) = self.resource_lease.lock().unwrap().as_ref() {
            guard.set_paused(paused);
        }
    }

    /// Cooperative `plugin.resource_pause` handler: never locks `runtime.bulk` or `daemon.bulk`,
    /// drains in-flight GPU starts, pauses + attempts `unload` via a dedicated side control
    /// socket, and reports honest `retained_vram_mib`.
    #[allow(dead_code)]
    pub fn handle_resource_pause(
        &self,
        ctx: &PluginContext,
        params: ResourcePauseParams,
    ) -> Result<ResourcePauseResult> {
        let deadline_ms = if params.deadline_ms == 0 {
            DEFAULT_RESOURCE_PAUSE_DEADLINE_MS
        } else {
            params.deadline_ms.min(DEFAULT_RESOURCE_PAUSE_DEADLINE_MS)
        };
        let deadline = Instant::now() + Duration::from_millis(deadline_ms);
        let start_wait_deadline = deadline.min(Instant::now() + Duration::from_secs(2));
        let (fallback_vram_mib, already_released) =
            match self
                .pause_gate
                .enter_pause(params.seq, &params.lease_ids, start_wait_deadline)
            {
                PauseEnter::Stale => {
                    return Ok(ResourcePauseResult {
                        paused: self.pause_gate.is_paused(),
                        retained_vram_mib: self.pause_gate.last_lease_vram_mib(),
                        retained_ram_mib: 0,
                        message: Some("Ignored out-of-order resource pause".into()),
                    });
                }
                PauseEnter::AlreadyReleased { fallback_vram_mib } => (fallback_vram_mib, true),
                PauseEnter::Entered { fallback_vram_mib } => (fallback_vram_mib, false),
            };
        if already_released {
            // Every targeted lease was already released by this plugin: never leave `PauseGate`
            // wedged in `paused = true` (the host deleted the lease and will never send resume).
            // Only issue a best-effort side pause/unload when no newer lease is currently active.
            if self.has_active_resource_lease() {
                return Ok(ResourcePauseResult {
                    paused: false,
                    retained_vram_mib: fallback_vram_mib,
                    retained_ram_mib: 0,
                    message: Some("Targeted lease already released".into()),
                });
            }
            self.disarm_background_watchdog();
            self.gpu.clear_scheduled_progress(ctx);
            self.gpu.release_background_borrow(ctx);
            let (paused, retained_vram_mib, message) =
                self.side_pause_and_query(params.target_vram_mib, deadline, fallback_vram_mib);
            return Ok(ResourcePauseResult {
                paused,
                retained_vram_mib,
                retained_ram_mib: 0,
                message,
            });
        }
        self.set_resource_lease_paused(true);
        self.disarm_background_watchdog();
        self.gpu.clear_scheduled_progress(ctx);
        self.gpu.release_background_borrow(ctx);
        let (paused, retained_vram_mib, message) =
            self.side_pause_and_query(params.target_vram_mib, deadline, fallback_vram_mib);
        if !paused {
            // Host keeps lease active on `{ paused: false }`; clear PauseGate and re-enable
            // lease renewal only if no newer pause/resume superseded `params.seq`.
            if self.pause_gate.abort_pause(params.seq) {
                self.set_resource_lease_paused(false);
            }
        } else if let Some(guard) = self.resource_lease.lock().unwrap().as_ref() {
            guard.set_retained_on_release(retained_vram_mib, 0);
        }
        Ok(ResourcePauseResult {
            paused,
            retained_vram_mib,
            retained_ram_mib: 0,
            message,
        })
    }

    /// Cooperative `plugin.resource_resume` handler: ignores stale sequence numbers and wakes
    /// any batch parked on [`PauseGate`].
    #[allow(dead_code)]
    pub fn handle_resource_resume(&self, _ctx: &PluginContext, params: ResourceResumeParams) {
        if self.pause_gate.leave_pause(params.seq) {
            self.set_resource_lease_paused(false);
        }
    }

    /// Cooperative `plugin.resource_reclaim` handler for unloading idle cached model weights.
    #[allow(dead_code)]
    pub fn handle_resource_reclaim(
        &self,
        _ctx: &PluginContext,
        params: ResourceReclaimParams,
    ) -> Result<ResourceReclaimResult> {
        let fallback_vram_mib = self.pause_gate.last_lease_vram_mib();
        if self.has_active_resource_lease() {
            return Ok(ResourceReclaimResult {
                released_vram_mib: 0,
                retained_vram_mib: fallback_vram_mib,
                retained_ram_mib: 0,
                retry_after_ms: Some(5_000),
                message: Some("Embedding indexing job is active".into()),
            });
        }
        let deadline_ms = if params.deadline_ms == 0 {
            DEFAULT_RESOURCE_PAUSE_DEADLINE_MS
        } else {
            params.deadline_ms.min(DEFAULT_RESOURCE_PAUSE_DEADLINE_MS)
        };
        let deadline = Instant::now() + Duration::from_millis(deadline_ms);
        let (released_vram_mib, retained_vram_mib, message) =
            self.side_reclaim_and_query(params.target_vram_mib, deadline, fallback_vram_mib);
        Ok(ResourceReclaimResult {
            released_vram_mib,
            retained_vram_mib,
            retained_ram_mib: 0,
            retry_after_ms: None,
            message,
        })
    }

    fn open_side_control(&self, scope: &Scope<'_>, deadline: Instant) -> SideControlOpen {
        let Some(path) = self.config.socket_path.as_ref() else {
            return SideControlOpen::DaemonAbsent;
        };
        let socket = match UnixStream::connect(path) {
            Ok(socket) => socket,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                ) =>
            {
                return SideControlOpen::DaemonAbsent;
            }
            Err(err) => return SideControlOpen::Failed(err.to_string()),
        };
        match Connection::negotiate_until(socket, scope, deadline) {
            Ok(conn) => SideControlOpen::Connected(conn),
            Err(err) => SideControlOpen::Failed(format!("{err:#}")),
        }
    }

    fn side_pause_and_query(
        &self,
        target_vram_mib: u32,
        deadline: Instant,
        fallback_vram_mib: u32,
    ) -> (bool, u32, Option<String>) {
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut connection = match self.open_side_control(&scope, deadline) {
            SideControlOpen::Connected(conn) => conn,
            SideControlOpen::DaemonAbsent => {
                self.pause_gate.record_resident_vram(0);
                return (true, 0, Some("Embedding daemon is not running".into()));
            }
            SideControlOpen::Failed(err) => {
                return (
                    false,
                    fallback_vram_mib,
                    Some(format!("Failed to reach embedding daemon: {err}")),
                );
            }
        };
        let mut wire = connection.wire(&scope);
        wire.deadline = deadline;
        let (drained, mut framing_ok) = match wire.pause_and_wait_quiet_until(deadline) {
            Ok(drained) => (drained, true),
            Err(_) => (false, false),
        };
        if framing_ok && drained && target_vram_mib == 0 && Instant::now() < deadline {
            framing_ok = wire.try_unload_gpu_until(deadline);
        }
        wire.deadline = deadline;
        let retained_vram_mib = if framing_ok {
            match wire.gpu_status() {
                Ok(Some(status)) => status.honest_retained_vram_mib(fallback_vram_mib),
                Ok(None) => 0,
                Err(_) => fallback_vram_mib,
            }
        } else {
            fallback_vram_mib
        };
        self.pause_gate.record_resident_vram(retained_vram_mib);
        let message = if drained {
            Some("Paused indexing and drained active GPU batch".into())
        } else {
            Some("Requested pause; GPU batch drain exceeded deadline".into())
        };
        (drained, retained_vram_mib, message)
    }

    fn side_reclaim_and_query(
        &self,
        target_vram_mib: u32,
        deadline: Instant,
        fallback_vram_mib: u32,
    ) -> (u32, u32, Option<String>) {
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut connection = match self.open_side_control(&scope, deadline) {
            SideControlOpen::Connected(conn) => conn,
            SideControlOpen::DaemonAbsent => {
                self.pause_gate.record_resident_vram(0);
                return (0, 0, Some("Embedding daemon is not running".into()));
            }
            SideControlOpen::Failed(err) => {
                return (
                    0,
                    fallback_vram_mib,
                    Some(format!("Failed to reach embedding daemon: {err}")),
                );
            }
        };
        let mut wire = connection.wire(&scope);
        wire.deadline = deadline;
        let before = match wire.gpu_status() {
            Ok(Some(status)) => status.honest_retained_vram_mib(fallback_vram_mib),
            Ok(None) => {
                self.pause_gate.record_resident_vram(0);
                return (0, 0, None);
            }
            Err(_) => {
                return (
                    0,
                    fallback_vram_mib,
                    Some("Failed to query daemon GPU status".into()),
                );
            }
        };
        let mut framing_ok = true;
        if before > target_vram_mib && Instant::now() < deadline {
            framing_ok = wire.try_unload_gpu_until(deadline);
        }
        wire.deadline = deadline;
        let after = if framing_ok {
            match wire.gpu_status() {
                Ok(Some(status)) => status.honest_retained_vram_mib(fallback_vram_mib),
                Ok(None) => 0,
                Err(_) => before,
            }
        } else {
            before
        };
        self.pause_gate.record_resident_vram(after);
        let released = before.saturating_sub(after);
        let message = if released > 0 {
            Some(format!("Released {released} MiB idle GPU memory"))
        } else {
            Some("No idle GPU memory released".into())
        };
        (released, after, message)
    }

    pub fn enter_enrich(&self) -> EnrichCallGuard {
        let mut state = self.watchdog.state.lock().unwrap();
        // Wait for an in-flight watchdog pause/release to settle so a new
        // enrich call cannot race with the old background run's cleanup.
        while state.pausing {
            state = self.watchdog.wake.wait(state).unwrap();
        }
        state.in_calls += 1;
        state.idle_since = None;
        self.watchdog.wake.notify_all();
        EnrichCallGuard {
            watchdog: Arc::clone(&self.watchdog),
        }
    }

    pub fn is_closing(&self) -> bool {
        self.watchdog.state.lock().unwrap().closing
    }

    pub fn arm_background_watchdog(self: &Arc<Self>, ctx: &PluginContext) {
        let (spawn_needed, closing) = {
            let mut state = self.watchdog.state.lock().unwrap();
            if state.closing {
                (false, true)
            } else {
                state.active = true;
                state.paused_by_watchdog = false;
                state.ctx = Some(ctx.clone());
                self.watchdog.wake.notify_all();
                let spawn = if !state.spawned {
                    state.spawned = true;
                    true
                } else {
                    false
                };
                (spawn, false)
            }
        };
        if closing {
            self.pause_background_best_effort();
            self.release_background_resource_lease_with_wire(None, Some(ctx));
            self.gpu.release_background_borrow(ctx);
            return;
        }
        if spawn_needed {
            let weak: Weak<Daemon> = Arc::downgrade(self);
            let watchdog = Arc::clone(&self.watchdog);
            let _ = thread::Builder::new()
                .name("embeddings-borrow-watchdog".into())
                .spawn(move || {
                    let mut state = watchdog.state.lock().unwrap();
                    loop {
                        if state.shutdown {
                            return;
                        }
                        if !state.active || state.in_calls > 0 {
                            state = watchdog.wake.wait(state).unwrap();
                            continue;
                        }
                        if !state.closing {
                            let idle_since = state.idle_since.unwrap_or_else(Instant::now);
                            let remaining =
                                WATCHDOG_IDLE_TIMEOUT.saturating_sub(idle_since.elapsed());
                            if !remaining.is_zero() {
                                let (next, _) =
                                    watchdog.wake.wait_timeout(state, remaining).unwrap();
                                state = next;
                                continue;
                            }
                        }
                        state.pausing = true;
                        let ctx = state.ctx.clone();
                        drop(state);
                        if let Some(daemon) = weak.upgrade() {
                            daemon.pause_background_best_effort();
                            daemon.release_background_resource_lease_with_wire(None, ctx.as_ref());
                            if let Some(ctx) = ctx.as_ref() {
                                daemon.gpu.release_background_borrow(ctx);
                            }
                        } else {
                            let mut state = watchdog.state.lock().unwrap();
                            state.pausing = false;
                            state.active = false;
                            watchdog.wake.notify_all();
                            return;
                        }
                        state = watchdog.state.lock().unwrap();
                        state.pausing = false;
                        state.active = false;
                        state.paused_by_watchdog = true;
                        state.ctx = None;
                        watchdog.wake.notify_all();
                    }
                });
        }
    }

    pub fn disarm_background_watchdog(&self) {
        let mut state = self.watchdog.state.lock().unwrap();
        state.active = false;
        state.ctx = None;
        self.watchdog.wake.notify_all();
    }

    /// Closes this daemon to new background runs and stops any active
    /// background job once in-flight enrich calls drain (used on reconfigure).
    pub fn shutdown_background(&self, ctx: &PluginContext) {
        let pause_now = {
            let mut state = self.watchdog.state.lock().unwrap();
            state.closing = true;
            while state.pausing {
                state = self.watchdog.wake.wait(state).unwrap();
            }
            if state.in_calls == 0 {
                let active = state.active;
                state.active = false;
                state.ctx = None;
                self.watchdog.wake.notify_all();
                active
            } else {
                // An old enrich call is still running; wake the watchdog so it
                // pauses and releases immediately once `in_calls` hits 0.
                state.ctx = Some(ctx.clone());
                self.watchdog.wake.notify_all();
                false
            }
        };
        if pause_now {
            self.pause_background_best_effort();
            self.release_background_resource_lease_with_wire(None, Some(ctx));
            self.gpu.release_background_borrow(ctx);
        }
    }

    pub fn take_watchdog_paused(&self) -> bool {
        let mut state = self.watchdog.state.lock().unwrap();
        std::mem::take(&mut state.paused_by_watchdog)
    }

    pub fn pause_background_best_effort(&self) {
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        if let Ok(mut slot) = self.bulk.try_lock() {
            if let Ok(mut connection) = self.connection(&mut slot, &scope) {
                let result = connection.wire(&scope).pause_and_wait_quiet();
                if !connection.desynced
                    && (result.is_ok() || result.as_ref().is_err_and(can_reuse_connection))
                {
                    *slot = Some(connection);
                }
                return;
            }
        }
        let Some(path) = &self.config.socket_path else {
            return;
        };
        if let Ok(socket) = UnixStream::connect(path) {
            if let Ok(mut connection) = Connection::negotiate(socket, &scope) {
                let _ = connection.wire(&scope).pause_and_wait_quiet();
            }
        }
    }

    pub fn health(&self) -> Option<String> {
        self.startup.lock().unwrap().message.clone()
    }

    /// What keeps media-index from answering until the user does something.
    pub fn absence(&self) -> Option<Absence> {
        let socket = self.config.socket_path.as_deref()?;
        let answered = self.startup.lock().unwrap().answered;
        (answered == Some(false) || answered.is_none() && !socket.exists())
            .then(|| absence(&self.config.daemon_command, installed))
            .flatten()
    }

    pub fn probe(&self, scope: &Scope<'_>) -> Result<()> {
        self.with_bulk(scope, |_| Ok(()))
    }

    pub fn with_bulk<T>(
        &self,
        scope: &Scope<'_>,
        call: impl FnOnce(&mut Wire<'_, '_>) -> Result<T>,
    ) -> Result<T> {
        let mut slot = lock_cancellable(&self.bulk, || scope.check())?;
        let mut connection = self.connection(&mut slot, scope)?;
        let result = call(&mut connection.wire(scope));
        if !connection.desynced
            && (result.is_ok() || result.as_ref().is_err_and(can_reuse_connection))
        {
            *slot = Some(connection);
        }
        result
    }

    /// Look up an ordinary search prompt without opening a connection or
    /// running inference. A new connection invalidates the query cache.
    pub fn cached_query(&self, scope: &Scope<'_>, prompt: &str) -> Result<Option<Arc<Vector>>> {
        let query = lock_cancellable(&self.query, || scope.check())?;
        Ok(query
            .cache
            .get(&(String::new(), prompt.to_owned()))
            .cloned())
    }

    /// Reads the vectors of `texts` for a caller that shows no progress. It
    /// waits for `wait` at most, and then fails with [`TextPending`].
    pub fn text(
        self: &Arc<Self>,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        texts: &[String],
        wait: Duration,
    ) -> Result<Vec<Arc<Vector>>> {
        match self.layout_text(ctx, scope, texts, "", Instant::now() + wait)? {
            Waited::Ready(vectors) | Waited::Older(vectors, _) => Ok(vectors),
            Waited::Pending(progress) => Err(TextPending(progress).into()),
        }
    }

    /// Reads the vectors of `texts` in the background, for as long as the
    /// daemon takes to start and to load its model.
    pub fn text_in_background(
        self: &Arc<Self>,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        texts: &[String],
    ) -> Result<Vec<Arc<Vector>>> {
        loop {
            let until = Instant::now() + text_jobs::JOB_LIMIT;
            match self.layout_text(ctx, scope, texts, "", until)? {
                Waited::Ready(vectors) | Waited::Older(vectors, _) => return Ok(vectors),
                Waited::Pending(_) => thread::sleep(POLL),
            }
        }
    }

    /// Scores `texts` against the indexed files of `paths`, or `None` when
    /// the daemon cannot. Waits for the daemon until `until` only, as scoring
    /// may first load a model: see [`text_jobs`].
    pub fn score_texts(
        self: &Arc<Self>,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        texts: &[String],
        paths: &[&SearchPath],
        revision: u64,
        until: Instant,
    ) -> Result<Waited<Option<Arc<TextScores>>>> {
        let key = TextScoreKey {
            prompts: texts.to_vec(),
            roots: paths.iter().filter_map(|path| path.root.clone()).collect(),
            explicit_paths: paths
                .iter()
                .filter(|path| path.root.is_none())
                .map(|path| path.path.clone())
                .collect(),
            revision,
        };
        let job = TextJob::Scores(key.clone());
        let waited = self.await_text(ctx, scope, &job, until, |query| {
            query
                .text_scores
                .iter()
                .find_map(|(cached, scores)| (*cached == key).then(|| scores.clone()))
        })?;
        let Waited::Pending(progress) = waited else {
            return Ok(waited);
        };
        // While files are indexed, each batch asks for new scores, which can
        // come slower than the batches. The last scores of the same prompts
        // and roots place the files they cover until then.
        let query = match self.query.try_lock() {
            Ok(query) => query,
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(Waited::Pending(progress)),
        };
        let older = query.text_scores.iter().rev().find_map(|(cached, scores)| {
            scores
                .as_ref()
                .filter(|_| cached.prompts == key.prompts && cached.roots == key.roots)
                .map(Arc::clone)
        });
        Ok(match older {
            Some(scores) => Waited::Older(Some(scores), progress),
            None => Waited::Pending(progress),
        })
    }

    /// Reads the vectors of `texts`, waiting for the daemon until `until`
    /// only, as it may first load a model: see [`text_jobs`].
    pub fn layout_text(
        self: &Arc<Self>,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        texts: &[String],
        instruction: &str,
        until: Instant,
    ) -> Result<Waited<Vec<Arc<Vector>>>> {
        let key = |text: &String| (instruction.to_owned(), text.clone());
        loop {
            let missing = {
                let Some(mut query) = self.lock_query_until(scope, until)? else {
                    return Ok(Waited::Pending(self.text_jobs.progress()));
                };
                self.forget_replaced(&mut query);
                let mut missing: Vec<String> = Vec::new();
                for text in texts {
                    if !query.cache.contains_key(&key(text)) && !missing.contains(text) {
                        missing.push(text.clone());
                    }
                }
                if missing.is_empty() {
                    let vectors = texts
                        .iter()
                        .map(|text| Arc::clone(&query.cache[&key(text)]));
                    return Ok(Waited::Ready(vectors.collect()));
                }
                missing
            };
            let job = TextJob::Embed {
                instruction: instruction.to_owned(),
                texts: missing.clone(),
            };
            // Another job may have dropped some of the vectors from the cache.
            match self.await_text(ctx, scope, &job, until, |query| {
                missing
                    .iter()
                    .all(|text| query.cache.contains_key(&key(text)))
                    .then_some(())
            })? {
                Waited::Ready(()) | Waited::Older(..) => continue,
                Waited::Pending(progress) => return Ok(Waited::Pending(progress)),
            }
        }
    }

    /// Waits until `job` has left an answer that `answer` finds, or until
    /// `until`.
    fn await_text<T>(
        self: &Arc<Self>,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        job: &TextJob,
        until: Instant,
        answer: impl Fn(&QueryConnection) -> Option<T>,
    ) -> Result<Waited<T>> {
        loop {
            let seen = self.text_jobs.finished();
            {
                let Some(mut query) = self.lock_query_until(scope, until)? else {
                    return Ok(Waited::Pending(self.text_jobs.progress()));
                };
                self.forget_replaced(&mut query);
                if let Some(answer) = answer(&query) {
                    return Ok(Waited::Ready(answer));
                }
            }
            match self.text_jobs.wait(self, ctx, scope, job, seen, until)? {
                JobOutcome::Finished => {}
                JobOutcome::Failed(error) => bail!(error),
                JobOutcome::Pending(progress) => return Ok(Waited::Pending(progress)),
            }
        }
    }

    /// Locks the query connection, or gives up at `until` while another
    /// request holds it, as one may wait for the daemon to load a model.
    fn lock_query_until(
        &self,
        scope: &Scope<'_>,
        until: Instant,
    ) -> Result<Option<MutexGuard<'_, QueryConnection>>> {
        loop {
            scope.check()?;
            match self.query.try_lock() {
                Ok(query) => return Ok(Some(query)),
                Err(TryLockError::Poisoned(error)) => return Ok(Some(error.into_inner())),
                Err(TryLockError::WouldBlock) if Instant::now() >= until => return Ok(None),
                Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(10)),
            }
        }
    }

    /// Forgets the text answers of a daemon that another one has replaced
    /// at the socket. A daemon that is gone leaves them, to answer until one
    /// starts.
    fn forget_replaced(&self, query: &mut QueryConnection) {
        let Some(socket) = self.config.socket_path.as_deref().and_then(socket_identity) else {
            return;
        };
        if query
            .answered_by
            .is_some_and(|answered_by| answered_by != socket)
        {
            query.connection = None;
            query.answered_by = None;
            query.forget_text();
        }
    }

    /// Runs `job` on a connection of its own, retrying while the daemon is
    /// starting or busy, and keeps its answer for the requests that wait for
    /// it. The query lock is held only to store the answer, so that a request
    /// can stop waiting. A daemon that never gets ready fails the job in the
    /// end.
    fn run_text_job(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        job: &TextJob,
    ) -> std::result::Result<(), JobError> {
        let mut slot = self.text_connection.lock().unwrap();
        let scope = Scope {
            cancel,
            superseded: None,
        };
        let started = Instant::now();
        let deadline = started + self.text_jobs.job_limit;
        let mut absent_since = None;
        let mut pause = TEXT_JOB_FIRST_RETRY;
        loop {
            let result = self
                .connection(&mut slot, &scope)
                .and_then(|mut connection| {
                    absent_since = None;
                    // Answers from an earlier daemon go before this one's come. A
                    // new connection to the same daemon keeps them, as one opens
                    // each time a slow attempt times out.
                    {
                        let mut query = self.query.lock().unwrap();
                        if query.answered_by != connection.identity.socket {
                            query.forget_text();
                            query.answered_by = connection.identity.socket;
                        }
                    }
                    let socket = connection.identity.socket;
                    let result = self.text_job_attempt(
                        &mut connection.wire(&scope),
                        ctx,
                        job,
                        socket,
                        deadline,
                    );
                    if !connection.desynced
                        && (result.is_ok() || result.as_ref().is_err_and(can_reuse_connection))
                    {
                        *slot = Some(connection);
                    }
                    result
                });
            let Err(error) = result else {
                return Ok(());
            };
            let message = describe(&error);
            let unavailable = error
                .chain()
                .find_map(|cause| cause.downcast_ref::<Unavailable>());
            let fails = |message, is_absent| Err(JobError { message, is_absent });
            let now = Instant::now();
            match unavailable {
                Some(unavailable) if !unavailable.may_start => return fails(message, true),
                Some(_) => {
                    let since = *absent_since.get_or_insert(now);
                    let limit = self.text_jobs.start_limit;
                    if now + pause >= (since + limit).min(deadline) {
                        return fails(
                            format!(
                                "media-index did not start within {} s. Start it, or check the \
                                 daemon command and the socket path in the Embeddings settings. \
                                 ({message})",
                                limit.as_secs()
                            ),
                            true,
                        );
                    }
                }
                // A daemon that is loading a model, or reading a large index,
                // can be slow to answer anything.
                None if !job.retries(&error) => return fails(message, false),
                None if now + pause >= deadline => {
                    return fails(
                        format!(
                            "media-index was not ready after {} s: {message}. Check that it is \
                             not stuck, then try again.",
                            started.elapsed().as_secs()
                        ),
                        false,
                    );
                }
                None => {}
            }
            self.text_jobs
                .retrying(message.clone(), unavailable.is_some());
            let resume = now + pause;
            while Instant::now() < resume {
                if let Err(error) = scope.check() {
                    return fails(describe(&error), false);
                }
                // New settings can name another daemon, so this one must not
                // be started or asked again.
                if self.is_closing() {
                    return fails(message, unavailable.is_some());
                }
                thread::sleep(POLL);
            }
            pause = (pause * 2).min(TEXT_JOB_LAST_RETRY);
        }
    }

    fn text_job_attempt(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        job: &TextJob,
        socket: Option<(u64, u64)>,
        deadline: Instant,
    ) -> Result<()> {
        // Another request can meet the daemon that replaced this one before
        // this one's answer is here. It is not kept then, and those that wait
        // for it ask the new one.
        let still_answers = |query: &QueryConnection| query.answered_by == socket;
        match job {
            TextJob::Scores(key) => {
                let scores = self.score_texts_with_wire(wire, ctx, key, deadline)?;
                let mut query = self.query.lock().unwrap();
                if !still_answers(&query) {
                    return Ok(());
                }
                if query.text_scores.len() == TEXT_SCORE_CACHE_CAPACITY {
                    query.text_scores.pop_front();
                }
                query
                    .text_scores
                    .push_back((key.clone(), scores.map(Arc::new)));
            }
            TextJob::Embed { instruction, texts } => {
                let vectors = self.inference(wire, ctx, texts.len(), true, |wire, device| {
                    wire.with_timeout(deadline.saturating_duration_since(Instant::now()), |wire| {
                        wire.embed_text(texts, instruction, device)
                    })
                })?;
                let mut query = self.query.lock().unwrap();
                if !still_answers(&query) {
                    return Ok(());
                }
                if query.cache.len() + texts.len() > TEXT_CACHE_CAPACITY {
                    query.cache.clear();
                }
                let keys = texts.iter().map(|text| (instruction.clone(), text.clone()));
                query.cache.extend(keys.zip(vectors));
            }
            TextJob::Search(key) => {
                let mut native = NativeSearch::default();
                let remaining = deadline.saturating_duration_since(Instant::now());
                let result = wire.with_timeout(remaining, |wire| {
                    self.search_with_wire(wire, ctx, key, &mut native)
                });
                if let Err(error) = result {
                    if !native.is_available() {
                        return Err(error);
                    }
                    native.warning = Some(format!("{error:#}"));
                }
                let expires = native
                    .warning
                    .is_some()
                    .then(|| Instant::now() + NATIVE_ERROR_TTL);
                let mut query = self.query.lock().unwrap();
                if !still_answers(&query) {
                    return Ok(());
                }
                if query.native.len() == NATIVE_CACHE_CAPACITY {
                    query.native.pop_front();
                }
                query.native.push_back(NativeSearchCache {
                    key: key.clone(),
                    result: Arc::new(native),
                    expires,
                });
            }
        }
        Ok(())
    }

    fn score_texts_with_wire(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        key: &TextScoreKey,
        deadline: Instant,
    ) -> Result<Option<TextScores>> {
        let mut responses = None;
        let calls = (!key.roots.is_empty())
            .then(|| ("score_texts", "roots", key.roots.iter().collect::<Vec<_>>()))
            .into_iter()
            .chain(
                key.explicit_paths
                    .iter()
                    .collect::<Vec<_>>()
                    .chunks(64)
                    .map(|chunk| ("score_texts_paths", "paths", chunk.to_vec())),
            )
            .collect::<Vec<_>>();
        for (command, field, values) in calls {
            let result = self.inference(wire, ctx, key.prompts.len(), true, |wire, device| {
                wire.with_timeout(deadline.saturating_duration_since(Instant::now()), |wire| {
                    let mut request =
                        json!({"cmd": command, "texts": key.prompts, "pool": "mean", "device": device});
                    request[field] = json!(values);
                    let reply = wire.request(request)?;
                    reply.status()?;
                    reply.decode::<TextScores>()
                })
            });
            let response = match result {
                Ok(response) => response,
                Err(error)
                    if error.chain().any(|cause| {
                        cause
                            .downcast_ref::<RemoteError>()
                            .is_some_and(|error| error.code == "unknown_command")
                    }) =>
                {
                    return Ok(None)
                }
                Err(error) => return Err(error),
            };
            match &mut responses {
                Some(TextScores {
                    layout_space_id,
                    dim,
                    scoring_mode,
                    scores,
                    errors,
                }) => {
                    ensure!(
                        *layout_space_id == response.layout_space_id
                            && *dim == response.dim
                            && *scoring_mode == response.scoring_mode,
                        "media-index text scoring replies disagree"
                    );
                    scores.extend(response.scores);
                    errors.extend(response.errors);
                }
                slot @ None => *slot = Some(response),
            }
        }
        Ok(responses)
    }

    /// Runs `call` on the query connection and keeps the connection when its
    /// framing is intact. Waiting for another query counts toward `timeout`.
    fn with_query<T>(
        &self,
        scope: &Scope<'_>,
        timeout: Duration,
        call: impl FnOnce(&mut QueryConnection, &mut Wire<'_, '_>) -> Result<T>,
    ) -> Result<T> {
        let deadline = Instant::now() + timeout;
        let mut query = lock_cancellable(&self.query, || {
            scope.check()?;
            ensure!(Instant::now() < deadline, "media-index is busy");
            Ok(())
        })?;
        let mut connection = self.connection(&mut query.connection, scope)?;
        query.refresh(&mut connection);
        let remaining = deadline.saturating_duration_since(Instant::now());
        let result = connection
            .wire(scope)
            .with_timeout(remaining, |wire| call(&mut query, wire));
        if !connection.desynced
            && (result.is_ok() || result.as_ref().is_err_and(can_reuse_connection))
        {
            query.connection = Some(connection);
        }
        result
    }

    /// Refreshes the list of stored spaces in the daemon's offer.
    pub fn refresh_spaces(
        &self,
        scope: &Scope<'_>,
        roots: &BTreeSet<String>,
        timeout: Duration,
    ) -> Result<()> {
        #[derive(Deserialize)]
        struct Listing {
            spaces: Vec<StoredSpace>,
        }
        let is_fresh = self
            .offer()
            .listed
            .is_some_and(|(at, known)| at.elapsed() < SPACES_TTL && known == *roots);
        if is_fresh {
            return Ok(());
        }
        let result = self.with_query(scope, timeout, |_, wire| {
            if !wire.connection.capabilities.list_spaces {
                return Ok(());
            }
            let roots_filter = (!roots.is_empty()).then_some(roots);
            let header = wire.request(json!({"cmd": "list_spaces", "roots": roots_filter}))?;
            header.status()?;
            let mut spaces = header.decode::<Listing>()?.spaces;
            // A space re-indexed at another size lists once per dimension.
            spaces.retain(|space| !space.id.is_empty() && (1..=MAX_DIM).contains(&space.dim));
            spaces.sort_by(|a, b| a.id.cmp(&b.id).then(b.count.cmp(&a.count)));
            spaces.dedup_by(|next, kept| next.id == kept.id);
            let mut offer = self.offer.lock().unwrap();
            offer.spaces = spaces;
            offer.listed = Some((Instant::now(), roots.clone()));
            Ok(())
        });
        if result.is_err() && scope.check().is_ok() {
            // The last list serves meanwhile, so a daemon that does not answer
            // is asked again after the same pause.
            let mut offer = self.offer.lock().unwrap();
            if !offer.spaces.is_empty() {
                offer.listed = Some((Instant::now(), roots.clone()));
            }
        }
        result
    }

    /// Reads the stored vectors of `paths` in `space`, fetching only new files
    /// and, when `revision` moved, what changed since the last call. Spaces
    /// outside `keep` are dropped.
    pub fn stored_vectors(
        &self,
        scope: &Scope<'_>,
        space: &str,
        paths: &[&SearchPath],
        revision: u64,
        keep: &SpaceMix,
        timeout: Duration,
    ) -> Result<HashMap<String, Arc<Vector>>> {
        let mut groups = BTreeMap::<Option<&str>, Vec<&str>>::new();
        for path in paths {
            groups
                .entry(path.root.as_deref())
                .or_default()
                .push(&path.path);
        }
        self.with_query(scope, timeout, |query, wire| {
            query.stored.retain(|(id, _), _| keep.contains(id));
            let mut found = HashMap::with_capacity(paths.len());
            for (root, files) in groups {
                let key = (space.to_owned(), root.map(str::to_owned));
                let stored = query.stored.entry(key).or_default();
                if root.is_none() {
                    // Loose files are listed one by one, and the cursor only
                    // covers those that were listed before.
                    let new: Vec<_> = files
                        .iter()
                        .copied()
                        .filter(|file| !stored.files.contains(*file))
                        .collect();
                    if !new.is_empty() {
                        let page = wire.vectors_page(&new, Some(space), None)?;
                        if stored.files.is_empty() {
                            stored.cursor = page.cursor;
                            stored.generation = page.generation;
                            stored.revision = Some(revision);
                        } else if page.generation != stored.generation {
                            // Another generation can have dropped older files.
                            stored.revision = None;
                        }
                        stored.files.extend(new.into_iter().map(str::to_owned));
                        stored.rows.extend(page.rows);
                    }
                }
                let is_ready = |path: &&str| matches!(stored.rows.get(*path), Some(Row::Ready(_)));
                if stored.revision != Some(revision) || !files.iter().all(is_ready) {
                    let filter = match root {
                        Some(root) => vec![root],
                        None => stored.files.iter().map(String::as_str).collect(),
                    };
                    let mut page = wire.vectors_page(&filter, Some(space), stored.cursor)?;
                    if page.incremental
                        && stored.generation.is_some()
                        && page.generation != stored.generation
                    {
                        page = wire.vectors_page(&filter, Some(space), None)?;
                    }
                    if page.incremental {
                        stored.rows.extend(page.rows);
                        stored.cursor = page.cursor.or(stored.cursor);
                    } else {
                        stored.rows = page.rows;
                        stored.cursor = page.cursor;
                    }
                    stored.generation = page.generation.or(stored.generation);
                    stored.revision = Some(revision);
                }
                for path in files {
                    if let Some(Row::Ready(vector)) = stored.rows.get(path) {
                        found.insert(path.to_owned(), Arc::clone(vector));
                    }
                }
            }
            Ok(found)
        })
    }

    /// Fits a 2D or 3D layout. This can take minutes, so it uses a connection
    /// of its own. The daemon picks the device and keeps one layout per
    /// requested device, which is why contention does not change it here.
    #[allow(clippy::too_many_arguments)]
    pub fn project_manifold(
        &self,
        scope: &Scope<'_>,
        paths: &[&str],
        mix: &SpaceMix,
        method: &str,
        params: &Value,
        force_refit: bool,
        align_modalities: bool,
    ) -> Result<ManifoldReply> {
        let device = if self.config.device == "cpu" || self.is_resource_paused() {
            "cpu"
        } else {
            "auto"
        };
        let is_2d = method.ends_with("_2d");
        let expected_dims = if is_2d { 2 } else { 3 };
        let mut connection = self.connection(&mut None, scope)?;
        ensure!(
            connection.capabilities.manifold_project,
            "This daemon cannot fit layouts"
        );
        ensure!(
            !is_2d || connection.capabilities.manifold_2d,
            "This daemon cannot fit 2D layouts"
        );
        let mut request = json!({
            "cmd": "project_manifold", "paths": paths, "space_weights": mix.weights(),
            "method": method, "params": params, "device": device,
            "force_refit": force_refit
        });
        if connection.capabilities.modality_alignment {
            request["align_modalities"] = json!(align_modalities);
        }
        let raw: RawManifoldReply =
            connection
                .wire(scope)
                .with_timeout(MANIFOLD_TIMEOUT, |wire| {
                    let header = wire.request(request)?;
                    header.status()?;
                    header.decode()
                })?;
        ensure!(
            raw.paths.len() == raw.coords.len()
                && raw.coords.iter().all(|row| {
                    row.len() == expected_dims && row.iter().all(|value| value.is_finite())
                }),
            "Invalid media-index layout"
        );
        let coords = raw
            .coords
            .into_iter()
            .map(|row| {
                if expected_dims == 2 {
                    [row[0], row[1], 0.0]
                } else {
                    [row[0], row[1], row[2]]
                }
            })
            .collect();
        Ok(ManifoldReply {
            paths: raw.paths,
            coords,
        })
    }

    /// Solves for the direction that separates two sets of examples, or
    /// returns `None` when the daemon cannot.
    #[allow(clippy::too_many_arguments)]
    pub fn exemplar_axis(
        &self,
        scope: &Scope<'_>,
        negative: &[String],
        positive: &[String],
        paths: &BTreeSet<&str>,
        mix: &SpaceMix,
        timeout: Duration,
        align_modalities: bool,
    ) -> Result<Option<ExemplarReply>> {
        self.with_query(scope, timeout, |_, wire| {
            if !wire.connection.capabilities.exemplar_axis {
                return Ok(None);
            }
            let mut request = json!({
                "cmd": "exemplar_axis", "positive_paths": positive, "negative_paths": negative,
                "paths": paths, "space_weights": mix.weights(),
                "solver": "ridge", "ridge_lambda": EXEMPLAR_RIDGE_LAMBDA
            });
            if wire.connection.capabilities.modality_alignment {
                request["align_modalities"] = json!(align_modalities);
            }
            let header = wire.request(request)?;
            header.status()?;
            let reply: ExemplarReply = header.decode()?;
            ensure!(
                reply.direction.len() == mix.space().dim
                    && reply.direction.iter().all(|value| value.is_finite())
                    && reply.mean_projection.is_finite()
                    && reply.scale_p98.is_finite()
                    && reply.scale_p98 > 0.0,
                "Invalid media-index exemplar axis"
            );
            Ok(Some(reply))
        })
    }

    /// Searches the indexed files of `paths`, waiting for the daemon until
    /// `until` only, as it may first load a model: see [`text_jobs`].
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        self: &Arc<Self>,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        text: &str,
        paths: Vec<SearchPath>,
        revision: u64,
        mode: NativeMode,
        until: Instant,
    ) -> Result<Waited<Arc<NativeSearch>>> {
        let key = NativeSearchKey {
            text: text.to_owned(),
            mode,
            paths,
            revision,
        };
        let job = TextJob::Search(key.clone());
        self.await_text(ctx, scope, &job, until, |query| {
            let now = Instant::now();
            query
                .native
                .iter()
                .rev()
                .find(|cache| cache.key == key && cache.expires.is_none_or(|due| now < due))
                .map(|cache| Arc::clone(&cache.result))
        })
    }

    fn search_with_wire(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        key: &NativeSearchKey,
        result: &mut NativeSearch,
    ) -> Result<()> {
        let NativeSearchKey {
            text, mode, paths, ..
        } = key;
        let mode = *mode;
        let roots: BTreeSet<_> = paths
            .iter()
            .filter_map(|path| path.root.as_deref())
            .collect();
        if !roots.is_empty() && wire.connection.root_search {
            let roots: Vec<_> = roots.into_iter().collect();
            let response = self.inference(wire, ctx, 1, true, |wire, device| {
                wire.search_roots(text, &roots, mode, device)
            });
            if let Some(hits) = wire.search_response(response, false)?.flatten() {
                result.roots.extend(roots.into_iter().map(str::to_owned));
                result.add(hits, 1.0, false);
            }
        }
        // search_paths always blends in lexical matches. The caller's own cosine
        // scores cover explicit paths when it wants similarity alone.
        if mode == NativeMode::Semantic || !wire.is_v2() || !wire.connection.path_search {
            return Ok(());
        }
        let explicit: BTreeSet<_> = paths
            .iter()
            .filter(|path| path.root.is_none() && !result.covers(path))
            .map(|path| path.path.as_str())
            .collect();
        let explicit: Vec<_> = explicit.into_iter().take(EXPLICIT_PATH_LIMIT).collect();
        if explicit.is_empty() {
            return Ok(());
        }
        // Exact file paths are valid vector filters. Only persisted rows can use
        // search_paths, which would otherwise extract units again for ephemeral files.
        let indexed = wire.vectors_for(&explicit)?;
        let indexed: Vec<_> = explicit
            .into_iter()
            .filter(|path| matches!(indexed.get(*path), Some(Row::Ready(_))))
            .collect();
        for chunk in indexed.chunks(64) {
            let response = self.inference(wire, ctx, chunk.len(), true, |wire, device| {
                wire.search_paths(text, chunk, device)
            });
            let Some(hits) = wire.search_response(response, true)? else {
                break;
            };
            // Root hybrid search weights only semantic-only hits by 0.85 while leaving
            // exact (1.0) and `<mark>`-highlighted lexical hits unweighted.
            result.add(hits, HYBRID_SEMANTIC_WEIGHT, true);
        }
        Ok(())
    }

    pub fn inference<T>(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        jobs: usize,
        may_infer: bool,
        call: impl Fn(&mut Wire<'_, '_>, &str) -> Result<T>,
    ) -> Result<T> {
        if !may_infer {
            return call(wire, "cpu");
        }
        self.inference_with_policy(wire, ctx, jobs, Inference::Interactive, call)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn background_inference<T>(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        jobs: usize,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
        lend_gpu: bool,
        call: impl Fn(&mut Wire<'_, '_>, &str) -> Result<T>,
    ) -> Result<T> {
        self.inference_with_policy(
            wire,
            ctx,
            jobs,
            Inference::Background {
                progress,
                telemetry,
                lend_gpu,
            },
            call,
        )
    }

    pub fn index_progress(
        &self,
        ctx: &PluginContext,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
    ) {
        self.gpu.idle_activity(ctx, None, progress, telemetry);
    }

    fn compute_acquire_wait_timeout_ms(
        &self,
        ctx: &PluginContext,
        demand: &ResourceDemand,
        priority: ResourcePriority,
        lend_gpu: bool,
    ) -> u64 {
        let cap_ms = (self.config.yield_timeout.as_millis() as u64).min(5_000);
        let cap_ms = if cap_ms == 0 { 5_000 } else { cap_ms };
        if lend_gpu {
            return cap_ms;
        }
        if let Ok(query) = ctx.query_resources(ResourceQueryParams {
            demand: demand.clone(),
            priority,
        }) {
            if !query.admit_now && query.admit_with_reclaim {
                return cap_ms;
            }
        }
        0
    }

    fn acquire_background_resource_lease(
        &self,
        ctx: &PluginContext,
        session: u64,
        status: Option<&GpuStatus>,
        lend_gpu: bool,
    ) -> Result<bool> {
        if !ctx.host_supports(HOST_CAP_RESOURCE_SCHEDULER) {
            return Ok(false);
        }
        if self.pause_gate.is_paused() {
            return Err(GpuBlocked("Paused by resource scheduler".into()).into());
        }
        {
            let guard_slot = self.resource_lease.lock().unwrap();
            if let Some(guard) = guard_slot.as_ref() {
                guard.set_paused(false);
                return Ok(true);
            }
        }
        let vram_mib = status.map_or(
            DEFAULT_EMBEDDINGS_VRAM_MIB,
            GpuStatus::effective_peak_vram_mib,
        );
        let already_resident = status
            .map_or(0, |s| s.honest_retained_vram_mib(vram_mib))
            .min(vram_mib);
        self.pause_gate.record_lease_vram(vram_mib);
        self.pause_gate.record_resident_vram(already_resident);
        let task_id = (!ctx.alias().is_empty()).then(|| format!("{}:embeddings", ctx.alias()));
        let demand = ResourceDemand {
            vram_mib,
            already_resident_vram_mib: already_resident,
            ram_mib: DEFAULT_EMBEDDINGS_RAM_MIB,
            cpu_slots: 1,
            gpu_exclusive: false,
            gpu_index: 0,
            device: ResourceDevice::LocalGpu,
        };
        let wait_timeout_ms = self.compute_acquire_wait_timeout_ms(
            ctx,
            &demand,
            ResourcePriority::Background,
            lend_gpu,
        );
        let params = ResourceAcquireParams {
            demand,
            priority: ResourcePriority::Background,
            yieldable: true,
            label: Some("Embedding media".into()),
            task_id,
            session_id: None,
            session: (session != 0).then_some(session),
            wait_timeout_ms,
            ttl_ms: DEFAULT_RESOURCE_TTL_MS,
            viewer_yield: if lend_gpu {
                ViewerYieldPolicy::IfNeeded
            } else {
                ViewerYieldPolicy::Never
            },
        };
        match ctx.acquire_resource_guard(params) {
            Ok(guard) => {
                guard.set_retained_on_release(already_resident, 0);
                *self.resource_lease.lock().unwrap() = Some(guard);
                if self.pause_gate.is_paused() {
                    self.set_resource_lease_paused(true);
                    return Err(GpuBlocked("Paused by resource scheduler".into()).into());
                }
                Ok(true)
            }
            Err(error) => {
                if let Some(acquire_err) = error.downcast_ref::<ResourceAcquireError>() {
                    let reason = acquire_err
                        .reason
                        .clone()
                        .unwrap_or_else(|| "Waiting for GPU memory".into());
                    return Err(GpuBlocked(reason).into());
                }
                Err(error)
            }
        }
    }

    /// Acquires a persistent background GPU lease (on resource-scheduler hosts) or legacy
    /// viewer GPU borrow and verifies the daemon can run GPU inference for `wait=false` indexing.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_background_gpu(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        session: u64,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
        lend_gpu: bool,
    ) -> Result<()> {
        let explicit_gpu = self.config.device == "gpu";
        let status = wire.gpu_status()?;
        if let Some(status) = status.as_ref() {
            let vram = status.effective_peak_vram_mib();
            self.pause_gate.record_lease_vram(vram);
            self.pause_gate
                .record_resident_vram(status.honest_retained_vram_mib(vram));
        }
        if let Some(reason) = status.as_ref().and_then(GpuStatus::gpu_blocker) {
            self.release_background_resource_lease_with_wire(Some(wire), Some(ctx));
            self.gpu.release_background_borrow(ctx);
            self.gpu
                .idle_activity(ctx, Some(reason), progress, telemetry);
            return Err(GpuBlocked(reason.into()).into());
        }
        if ctx.host_supports(HOST_CAP_RESOURCE_SCHEDULER) {
            self.acquire_background_resource_lease(ctx, session, status.as_ref(), lend_gpu)?;
            let post_status = wire.gpu_status()?;
            if let Some(post) = post_status.as_ref() {
                self.pause_gate.record_resident_vram(
                    post.honest_retained_vram_mib(self.pause_gate.last_lease_vram_mib()),
                );
            }
            let admitted = match post_status.as_ref() {
                None => true,
                Some(status) if explicit_gpu => status.gpu_blocker().is_none(),
                Some(status) => status.admits_auto(),
            };
            if admitted {
                self.gpu.report_scheduled_progress(ctx, progress, telemetry);
                return Ok(());
            }
            let retained = post_status.as_ref().map_or(0, |s| {
                s.honest_retained_vram_mib(self.pause_gate.last_lease_vram_mib())
            });
            self.gpu.clear_scheduled_progress(ctx);
            self.release_background_resource_lease(retained);
            let reason = post_status
                .as_ref()
                .and_then(GpuStatus::gpu_blocker)
                .unwrap_or("Waiting for GPU memory");
            self.gpu
                .idle_activity(ctx, Some(reason), progress, telemetry);
            return Err(GpuBlocked(reason.into()).into());
        }
        self.gpu.begin_background_borrow(
            wire.scope,
            ctx,
            progress,
            telemetry,
            self.config.yield_timeout,
        )?;
        let mut rollback = BorrowRollback {
            gate: &self.gpu,
            ctx,
            armed: true,
        };
        let post_status = wire.gpu_status()?;
        let admitted = match post_status.as_ref() {
            None => true,
            Some(status) if explicit_gpu => status.gpu_blocker().is_none(),
            Some(status) => status.admits_auto(),
        };
        if admitted {
            rollback.armed = false;
            return Ok(());
        }
        drop(rollback);
        let reason = post_status
            .as_ref()
            .and_then(GpuStatus::gpu_blocker)
            .unwrap_or("Waiting for GPU memory (viewer yielded)");
        self.gpu
            .idle_activity(ctx, Some(reason), progress, telemetry);
        Err(GpuBlocked(reason.into()).into())
    }

    fn inference_with_policy<T>(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        jobs: usize,
        inference: Inference<'_>,
        call: impl Fn(&mut Wire<'_, '_>, &str) -> Result<T>,
    ) -> Result<T> {
        if self.config.device == "cpu" {
            return call(wire, "cpu");
        }
        let status = wire.gpu_status()?;
        let explicit_gpu = self.config.device == "gpu";
        if status.is_none() && !explicit_gpu {
            return call(wire, "auto");
        }
        let (progress, telemetry, viewer_lending) = match inference {
            Inference::Interactive => (None, None, false),
            Inference::Background {
                progress,
                telemetry,
                lend_gpu,
            } => (progress, telemetry, lend_gpu),
        };
        if ctx.host_supports(HOST_CAP_RESOURCE_SCHEDULER) {
            if matches!(inference, Inference::Background { .. }) && self.pause_gate.is_paused() {
                return Err(GpuBlocked("Paused by resource scheduler".into()).into());
            }
            let vram_mib = status.as_ref().map_or(
                DEFAULT_EMBEDDINGS_VRAM_MIB,
                GpuStatus::effective_peak_vram_mib,
            );
            let already_resident = status
                .as_ref()
                .map_or(0, |s| s.honest_retained_vram_mib(vram_mib))
                .min(vram_mib);
            self.pause_gate.record_lease_vram(vram_mib);
            self.pause_gate.record_resident_vram(already_resident);
            // Reuse active (non-paused) background lease when already held to prevent self-blocking.
            let temp_guard = if self.has_active_resource_lease() {
                None
            } else {
                let (priority, viewer_yield, label, allow_wait_lend) = match inference {
                    Inference::Interactive => (
                        ResourcePriority::Interactive,
                        ViewerYieldPolicy::Never,
                        "Embedding query",
                        false,
                    ),
                    Inference::Background { .. } => (
                        ResourcePriority::Background,
                        if viewer_lending {
                            ViewerYieldPolicy::IfNeeded
                        } else {
                            ViewerYieldPolicy::Never
                        },
                        "Embedding media",
                        viewer_lending,
                    ),
                };
                let demand = ResourceDemand {
                    vram_mib,
                    already_resident_vram_mib: already_resident,
                    ram_mib: DEFAULT_EMBEDDINGS_RAM_MIB,
                    cpu_slots: 1,
                    gpu_exclusive: false,
                    gpu_index: 0,
                    device: ResourceDevice::LocalGpu,
                };
                let wait_timeout_ms =
                    self.compute_acquire_wait_timeout_ms(ctx, &demand, priority, allow_wait_lend);
                match ctx.acquire_resource_guard(ResourceAcquireParams {
                    demand,
                    priority,
                    yieldable: false,
                    label: Some(label.into()),
                    task_id: None,
                    session_id: None,
                    session: None,
                    wait_timeout_ms,
                    ttl_ms: DEFAULT_RESOURCE_TTL_MS,
                    viewer_yield,
                }) {
                    Ok(guard) => {
                        guard.set_retained_on_release(already_resident, 0);
                        Some(guard)
                    }
                    Err(error) if error.downcast_ref::<ResourceAcquireError>().is_some() => {
                        if matches!(inference, Inference::Interactive)
                            || self.config.gpu_contention == "cpu"
                        {
                            return call(wire, "cpu");
                        }
                        let reason = error
                            .downcast_ref::<ResourceAcquireError>()
                            .and_then(|e| e.reason.clone())
                            .unwrap_or_else(|| "Waiting for GPU memory".into());
                        self.gpu
                            .idle_activity(ctx, Some(&reason), progress, telemetry);
                        return Err(GpuBlocked(reason).into());
                    }
                    Err(error) => return Err(error),
                }
            };
            let mut gpu_ok = status.as_ref().is_some_and(|status| {
                if explicit_gpu {
                    status.gpu_blocker().is_none()
                } else {
                    status.admits_auto()
                }
            });
            if !gpu_ok && temp_guard.is_some() {
                if let Ok(Some(post_status)) = wire.gpu_status() {
                    let post_retained = post_status.honest_retained_vram_mib(vram_mib);
                    self.pause_gate.record_resident_vram(post_retained);
                    if let Some(guard) = temp_guard.as_ref() {
                        guard.set_retained_on_release(post_retained, 0);
                    }
                    gpu_ok = if explicit_gpu {
                        post_status.gpu_blocker().is_none()
                    } else {
                        post_status.admits_auto()
                    };
                }
            }
            if gpu_ok {
                let _start_guard = if matches!(inference, Inference::Background { .. }) {
                    Some(self.pause_gate.begin_gpu_start()?)
                } else {
                    None
                };
                if let Some(guard) = temp_guard.as_ref() {
                    // Conservative pre-call retained VRAM in case GPU inference loads weights and errors.
                    guard.set_retained_on_release(already_resident.max(vram_mib), 0);
                }
                self.gpu.report_scheduled_progress(ctx, progress, telemetry);
                let result = call(wire, "gpu");
                if let Some(guard) = temp_guard.as_ref() {
                    let retained = match wire.gpu_status() {
                        Ok(Some(post)) => post.honest_retained_vram_mib(vram_mib),
                        Ok(None) => 0,
                        Err(_) => already_resident.max(vram_mib),
                    };
                    self.pause_gate.record_resident_vram(retained);
                    guard.set_retained_on_release(retained, 0);
                    self.gpu.clear_scheduled_progress(ctx);
                }
                if !gpu_contention(&result) {
                    return result;
                }
            }
            if temp_guard.is_some() {
                self.gpu.clear_scheduled_progress(ctx);
            }
            drop(temp_guard);
            if matches!(inference, Inference::Interactive) || self.config.gpu_contention == "cpu" {
                return call(wire, "cpu");
            }
            let reason = "Waiting for GPU memory";
            self.gpu
                .idle_activity(ctx, Some(reason), progress, telemetry);
            return Err(GpuBlocked(reason.into()).into());
        }
        if status.as_ref().is_some_and(|status| {
            if explicit_gpu {
                status.gpu_blocker().is_none()
            } else {
                status.admits_auto()
            }
        }) {
            let _work = self.gpu.report(ctx, jobs, progress, telemetry, false)?;
            let result = call(wire, "gpu");
            if !gpu_contention(&result) {
                return result;
            }
        }
        let borrow = viewer_lending || self.config.gpu_contention == "borrow_viewer";
        if borrow
            && status
                .as_ref()
                .is_some_and(|status| status.gpu_blocker().is_none())
        {
            let _work = self.gpu.begin(
                wire.scope,
                ctx,
                jobs,
                progress,
                telemetry,
                self.config.yield_timeout,
            )?;
            if wire
                .gpu_status()?
                .is_some_and(|status| status.admits_auto())
            {
                let result = call(wire, "gpu");
                if !gpu_contention(&result) {
                    return result;
                }
            }
        }
        if matches!(inference, Inference::Interactive) || self.config.gpu_contention == "cpu" {
            return call(wire, "cpu");
        }
        let reason = if viewer_lending {
            "Waiting for GPU memory (viewer yielded)"
        } else if borrow {
            "Waiting for GPU memory (press Y to lend)"
        } else {
            "Waiting for GPU memory"
        };
        self.gpu
            .idle_activity(ctx, Some(reason), progress, telemetry);
        Err(GpuBlocked(reason.into()).into())
    }

    fn connection(&self, slot: &mut Option<Connection>, scope: &Scope<'_>) -> Result<Connection> {
        let Some(path) = &self.config.socket_path else {
            return Err(Unavailable {
                message: "Set a media-index socket path or XDG_RUNTIME_DIR".into(),
                may_start: false,
            }
            .into());
        };
        let socket_id = socket_identity(path);
        if let Some(connection) = slot
            .take()
            .filter(|connection| connection.identity.socket == socket_id)
        {
            return Ok(connection);
        }
        let socket = match UnixStream::connect(path) {
            Ok(socket) => socket,
            Err(error) => {
                scope.check()?;
                let mut startup = self.startup.lock().unwrap();
                let mut may_start = matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                );
                let absence = if may_start && !*startup.answered.get_or_insert(false) {
                    absence(&self.config.daemon_command, installed)
                } else {
                    None
                };
                if let Some(absence) = absence {
                    startup.message = Some(absence.message().into());
                } else if !self.config.daemon_command.is_empty() && may_start {
                    if let Err(error) = startup.start(&self.config.daemon_command, path) {
                        startup.message = Some(format!(
                            "Could not start media-index: {error:#}. Check the daemon command in \
                             the Embeddings settings."
                        ));
                        may_start = false;
                    } else {
                        startup.message = Some("Waiting for media-index to start".into());
                    }
                } else {
                    startup.message = Some(format!(
                        "Waiting for media-index at {}: {error}",
                        path.display()
                    ));
                }
                return Err(Unavailable {
                    message: startup.message.clone().unwrap(),
                    may_start,
                }
                .into());
            }
        };
        let mut connection = Connection::negotiate(socket, scope)?;
        connection.identity.socket = socket_id;
        {
            let mut offer = self.offer.lock().unwrap();
            offer.capabilities = Some(connection.capabilities);
            offer.text_space = connection
                .identity
                .spaces
                .as_ref()
                .and_then(|spaces| spaces.get("text"))
                .map(|space| space.space_id.clone());
            // A layout is fitted on a connection of its own, which tells
            // nothing new about the same daemon.
            if offer.daemon != connection.identity {
                offer.daemon = connection.identity.clone();
                offer.listed = None;
            }
            if !connection.capabilities.list_spaces {
                offer.spaces.clear();
            }
        }
        let mut startup = self.startup.lock().unwrap();
        startup.message = None;
        startup.answered = Some(true);
        drop(startup);
        self.text_jobs.connected();
        Ok(connection)
    }
}

impl Startup {
    fn start(&mut self, command: &str, socket_path: &Path) -> Result<()> {
        if let Some(child) = &mut self.child {
            if child.try_wait()?.is_none() {
                return Ok(());
            }
        }
        self.child = Some(spawn_detached(&mut daemon_command(command, socket_path)?)?);
        Ok(())
    }
}

fn daemon_command(command: &str, socket_path: &Path) -> Result<Command> {
    let args = shlex::split(command).context("Invalid quoting in daemon command")?;
    let (program, args) = args.split_first().context("Daemon command is empty")?;
    let media_index = is_media_index(program);
    // The folder uv installs into is often missing from the host's PATH.
    let found = media_index.then(|| installed(program)).flatten();
    let mut command = Command::new(found.unwrap_or_else(|| program.into()));
    if media_index && args.is_empty() {
        command.arg("--socket").arg(socket_path).arg("daemon");
    } else {
        if media_index && args.first().is_some_and(|arg| arg == "daemon") {
            command.arg("--socket").arg(socket_path);
        }
        command.args(args.iter().map(|arg| {
            if arg == "{socket}" {
                socket_path.as_os_str()
            } else {
                arg.as_ref()
            }
        }));
    }
    command.env("MEDIA_INDEX_SOCKET", socket_path);
    Ok(command)
}

fn spawn_detached(command: &mut Command) -> io::Result<Child> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // setsid is async-signal-safe and isolates the daemon from worker group termination.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command.spawn()
}

struct Connection {
    socket: BufReader<UnixStream>,
    identity: DaemonIdentity,
    fresh: bool,
    root_search: bool,
    path_search: bool,
    incremental_vectors: bool,
    capabilities: Capabilities,
    desynced: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DaemonIdentity {
    socket: Option<(u64, u64)>,
    daemon_id: Option<String>,
    model_id: Option<String>,
    spaces: Option<BTreeMap<String, AdvertisedSpace>>,
}

fn socket_identity(path: &Path) -> Option<(u64, u64)> {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.dev(), metadata.ino()))
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
struct AdvertisedSpace {
    space_id: String,
    dimension: usize,
    dtype: String,
    #[serde(default)]
    shared_with: BTreeSet<String>,
    model_id: Option<String>,
}

impl Connection {
    fn negotiate(socket: UnixStream, scope: &Scope<'_>) -> Result<Self> {
        Self::negotiate_until(socket, scope, Instant::now() + QUERY_TIMEOUT)
    }

    fn negotiate_until(socket: UnixStream, scope: &Scope<'_>, deadline: Instant) -> Result<Self> {
        socket.set_read_timeout(Some(POLL))?;
        socket.set_write_timeout(Some(POLL))?;
        let mut connection = Self {
            socket: BufReader::new(socket),
            identity: DaemonIdentity::default(),
            fresh: true,
            root_search: true,
            path_search: true,
            incremental_vectors: true,
            capabilities: Capabilities::default(),
            desynced: false,
        };
        let mut wire = connection.wire(scope);
        let timeout = QUERY_TIMEOUT.min(deadline.saturating_duration_since(Instant::now()));
        let header = wire.with_timeout(timeout, |wire| {
            wire.request(json!({"cmd": "hello", "client": "spatial-renderer", "protocol_version": 2, "pool": "mean"}))
        })?;
        match header.status() {
            Ok(2) => {
                #[derive(Deserialize)]
                struct Hello {
                    embedding_spaces: BTreeMap<String, AdvertisedSpace>,
                    daemon_id: Option<String>,
                    model_id: Option<String>,
                    #[serde(default)]
                    capabilities: Vec<String>,
                }
                let hello: Hello = header.decode()?;
                for (modality, space) in &hello.embedding_spaces {
                    ensure!(
                        space.dtype == "float32"
                            && space.dimension > 0
                            && !space.space_id.is_empty(),
                        "Invalid media-index embedding space for {modality}"
                    );
                    for shared in &space.shared_with {
                        ensure!(hello.embedding_spaces.get(shared).is_some_and(|other|
                            other.space_id == space.space_id && other.dimension == space.dimension),
                            "media-index advertises incompatible shared space for {modality} and {shared}");
                    }
                }
                connection.capabilities = Capabilities::read(&hello.capabilities);
                connection.identity.daemon_id = hello.daemon_id;
                connection.identity.model_id = hello.model_id;
                connection.identity.spaces = Some(hello.embedding_spaces);
            }
            Err(error)
                if error
                    .downcast_ref::<RemoteError>()
                    .is_some_and(|error| error.code == "unknown_command") => {}
            Ok(version) => bail!("Unsupported media-index hello version {version}"),
            Err(error) => return Err(error),
        }
        Ok(connection)
    }

    fn wire<'a, 'b>(&'a mut self, scope: &'a Scope<'b>) -> Wire<'a, 'b> {
        Wire {
            connection: self,
            scope,
            deadline: Instant::now() + REQUEST_TIMEOUT,
        }
    }
}

#[derive(Clone, Copy)]
enum VectorSource {
    Index,
    Paths,
}

pub(crate) struct Wire<'a, 'b> {
    connection: &'a mut Connection,
    scope: &'a Scope<'b>,
    deadline: Instant,
}

impl Wire<'_, '_> {
    fn check(&self) -> Result<()> {
        self.scope.check()?;
        if Instant::now() >= self.deadline {
            return Err(
                io::Error::new(io::ErrorKind::TimedOut, "media-index request timed out").into(),
            );
        }
        Ok(())
    }

    pub fn is_desynced(&self) -> bool {
        self.connection.desynced
    }

    fn request(&mut self, request: Value) -> Result<Header> {
        if self.connection.desynced {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "media-index connection framing is desynchronized",
            )
            .into());
        }
        let mut bytes = serde_json::to_vec(&request)?;
        ensure!(
            bytes.len() < MAX_REQUEST,
            "media-index request exceeds 16 MiB"
        );
        bytes.push(b'\n');
        let mut pending = bytes.as_slice();
        let mut wrote_any = false;
        while !pending.is_empty() {
            if let Err(err) = self.check() {
                if wrote_any {
                    self.connection.desynced = true;
                }
                return Err(err);
            }
            match self.connection.socket.get_mut().write(pending) {
                Ok(0) => {
                    self.connection.desynced = true;
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "media-index socket closed during write",
                    )
                    .into());
                }
                Ok(count) => {
                    wrote_any = true;
                    pending = &pending[count..];
                }
                Err(error) if retry(&error) => {}
                Err(error) => {
                    self.connection.desynced = true;
                    return Err(error).context("write media-index request");
                }
            }
        }
        let mut line = Vec::new();
        loop {
            if let Err(err) = self.check() {
                self.connection.desynced = true;
                return Err(err);
            }
            let available = match self.connection.socket.fill_buf() {
                Ok([]) => {
                    self.connection.desynced = true;
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "media-index closed before sending a response",
                    )
                    .into());
                }
                Ok(bytes) => bytes,
                Err(error) if retry(&error) => continue,
                Err(error) => {
                    self.connection.desynced = true;
                    return Err(error).context("read media-index response");
                }
            };
            let newline = available.iter().position(|&byte| byte == b'\n');
            let count = newline.map_or(available.len(), |index| index + 1);
            if line.len() + count > MAX_HEADER + 1 {
                self.connection.desynced = true;
                bail!("media-index response header exceeds 256 MiB");
            }
            line.extend_from_slice(&available[..count]);
            self.connection.socket.consume(count);
            if newline.is_some() {
                break;
            }
        }
        Ok(Header(line))
    }

    fn read_binary_exact(&mut self, mut bytes: &mut [u8]) -> Result<()> {
        while !bytes.is_empty() {
            if let Err(err) = self.check() {
                self.connection.desynced = true;
                return Err(err);
            }
            match self.connection.socket.read(bytes) {
                Ok(0) => {
                    self.connection.desynced = true;
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "Truncated media-index binary payload",
                    )
                    .into());
                }
                Ok(count) => bytes = &mut bytes[count..],
                Err(error) if retry(&error) => {}
                Err(error) => {
                    self.connection.desynced = true;
                    return Err(error).context("read media-index binary payload");
                }
            }
        }
        Ok(())
    }

    pub fn identity(&self) -> &DaemonIdentity {
        &self.connection.identity
    }

    pub fn is_v2(&self) -> bool {
        self.connection.identity.spaces.is_some()
    }

    pub fn indexed_roots(&mut self) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Status {
            indexing: Indexing,
        }
        #[derive(Deserialize)]
        struct Indexing {
            #[serde(default)]
            roots: Vec<String>,
        }
        let header = self.request(json!({"cmd": "status"}))?;
        header.status()?;
        Ok(header.decode::<Status>()?.indexing.roots)
    }

    fn gpu_status(&mut self) -> Result<Option<GpuStatus>> {
        #[derive(Deserialize)]
        struct Status {
            gpu: Option<GpuStatus>,
        }
        let timeout = QUERY_TIMEOUT.min(self.deadline.saturating_duration_since(Instant::now()));
        let header = self.with_timeout(timeout, |wire| wire.request(json!({"cmd": "status"})))?;
        match header.status() {
            Ok(_) => Ok(header.decode::<Status>()?.gpu),
            Err(error)
                if error
                    .downcast_ref::<RemoteError>()
                    .is_some_and(|error| error.code == "unknown_command") =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    #[cfg(test)]
    pub fn pending_files(
        &mut self,
        root: &str,
        estimate: bool,
        follow_job: bool,
    ) -> Result<RootPending> {
        Ok(self
            .pending_files_with_telemetry(root, estimate, follow_job, None, None)?
            .pending)
    }

    pub fn pending_files_with_telemetry(
        &mut self,
        root: &str,
        estimate: bool,
        follow_job: bool,
        totals: Option<&EstimateTotals>,
        expected_request: Option<&Value>,
    ) -> Result<RootCheck> {
        let status = self.with_timeout(ROOT_RPC_TIMEOUT, |wire| {
            wire.request(json!({"cmd": "status"}))
        })?;
        status.status()?;
        let value: Value = status.decode()?;
        let indexing = &value["indexing"];
        let failed_paths: BTreeMap<String, String> = indexing["failed_paths"]
            .as_object()
            .map(|map| {
                let root_path = Path::new(root);
                map.iter()
                    .filter(|(path, _)| Path::new(path.as_str()).starts_with(root_path))
                    .filter_map(|(path, err)| {
                        err.as_str().map(|msg| (path.clone(), msg.to_owned()))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let requests = indexing["requests"].as_array().map(Vec::as_slice);
        let runs = indexing["runs"].as_array().map(Vec::as_slice);
        let job = expected_request
            .and_then(|req_id| {
                requests
                    .and_then(|entries| {
                        entries
                            .iter()
                            .rev()
                            .find(|job| job.get("request") == Some(req_id))
                    })
                    .or_else(|| {
                        runs.and_then(|entries| {
                            entries
                                .iter()
                                .rev()
                                .find(|job| job.get("request") == Some(req_id))
                        })
                    })
            })
            .or_else(|| {
                requests.and_then(|entries| {
                    entries
                        .iter()
                        .rev()
                        .find(|job| job["roots"] == json!([root]))
                })
            })
            .or_else(|| {
                runs.and_then(|entries| {
                    entries
                        .iter()
                        .rev()
                        .find(|job| job["roots"] == json!([root]))
                })
            });
        let scanning = job
            .and_then(|job| job["scanning"].as_bool())
            .unwrap_or(false);
        let job_remaining = |job: &Value| -> Option<usize> {
            if job["scanning"].as_bool().unwrap_or(false) {
                return None;
            }
            let total = job["total_files"].as_u64()?;
            let done = job["done_files"].as_u64()?;
            usize::try_from(total.saturating_sub(done)).ok()
        };
        if let Some(job) = job {
            match job["state"].as_str() {
                Some("paused") => {
                    return Ok(RootCheck {
                        pending: RootPending::Paused,
                        telemetry: parse_run_telemetry(job, totals, false),
                        estimate_totals: None,
                        run_remaining: job_remaining(job),
                        failed_paths,
                        scanning,
                    });
                }
                Some("waiting" | "running") => {
                    return Ok(RootCheck {
                        pending: RootPending::Running,
                        telemetry: parse_run_telemetry(job, totals, true),
                        estimate_totals: None,
                        run_remaining: job_remaining(job),
                        failed_paths,
                        scanning,
                    });
                }
                Some("failed") if follow_job => {
                    let reason = job["error"].as_str().unwrap_or("Daemon indexing failed");
                    return Ok(RootCheck {
                        pending: RootPending::Failed(reason.to_owned()),
                        telemetry: parse_run_telemetry(job, totals, false),
                        estimate_totals: None,
                        run_remaining: None,
                        failed_paths,
                        scanning,
                    });
                }
                _ => {}
            }
        }
        if indexing["state"] == "paused" {
            return Ok(RootCheck {
                pending: RootPending::Paused,
                telemetry: job.and_then(|job| parse_run_telemetry(job, totals, false)),
                estimate_totals: None,
                run_remaining: job.and_then(job_remaining),
                failed_paths,
                scanning,
            });
        }
        let job_telemetry = job.and_then(|job| parse_run_telemetry(job, totals, false));
        let fallback = || {
            if let Some(remaining) = job
                .filter(|job| matches!(job["state"].as_str(), Some("idle" | "completed" | "done")))
                .and_then(estimated_remaining)
            {
                return RootPending::Remaining(remaining);
            }
            let roots = indexing["roots"].as_array();
            let counts = roots
                .and_then(|roots| {
                    roots.iter().find(|entry| {
                        entry["root"].as_str().or_else(|| entry["path"].as_str()) == Some(root)
                    })
                })
                .or_else(|| {
                    let roots = roots?;
                    (roots.len() == 1 && roots[0].as_str() == Some(root)).then_some(indexing)
                });
            counts
                .and_then(estimated_remaining)
                .map_or(RootPending::Unknown, RootPending::Remaining)
        };
        if !estimate
            || !value["backend"]["default_layout_space_id"]
                .as_str()
                .is_some_and(|id| id.ends_with(":mean"))
        {
            return Ok(RootCheck {
                pending: fallback(),
                telemetry: job_telemetry,
                estimate_totals: None,
                run_remaining: None,
                failed_paths,
                scanning,
            });
        }
        let header = self.with_timeout(ROOT_RPC_TIMEOUT, |wire| {
            // Omitting excludes preserves the root's registered or inherited exclusions.
            wire.request(json!({"cmd": "estimate", "roots": [root]}))
        })?;
        match header.status() {
            Ok(_) => {
                let est: Value = header.decode()?;
                let pending_files = usize::try_from(
                    est["pending_files"]
                        .as_u64()
                        .context("Missing pending_files in estimate response")?,
                )
                .context("pending_files overflow")?;
                let (estimate_totals, est_telemetry) = parse_estimate_telemetry(&est);
                Ok(RootCheck {
                    pending: RootPending::Remaining(pending_files),
                    telemetry: est_telemetry.or(job_telemetry),
                    estimate_totals,
                    run_remaining: None,
                    failed_paths,
                    scanning: false,
                })
            }
            Err(error)
                if error
                    .downcast_ref::<RemoteError>()
                    .is_some_and(|error| error.code == "unknown_command") =>
            {
                Ok(RootCheck {
                    pending: fallback(),
                    telemetry: job_telemetry,
                    estimate_totals: None,
                    run_remaining: None,
                    failed_paths,
                    scanning,
                })
            }
            Err(error) => Err(error),
        }
    }

    pub fn index_folders(
        &mut self,
        root: &str,
        steps: usize,
        batch_size: usize,
        device: &str,
    ) -> Result<IndexStep> {
        let header = self.with_timeout(INDEX_RPC_TIMEOUT, |wire| {
            // Omitting excludes preserves the root's registered or inherited exclusions.
            wire.request(json!({
                "cmd": "index_folders",
                "roots": [root],
                "steps": steps.max(1),
                "batch_size": batch_size.max(1),
                "pool": "mean",
                "device": device
            }))
        })?;
        header.status()?;
        header.decode()
    }

    pub fn start_background_index(
        &mut self,
        root: &str,
        batch_size: usize,
        device: &str,
    ) -> Result<BackgroundIndexStart> {
        let header = self.with_timeout(ROOT_RPC_TIMEOUT, |wire| {
            // Continuous background run without a per-slice `steps` cap so the
            // daemon keeps its GPU pipeline saturated between vector polls.
            wire.request(json!({
                "cmd": "index_folders",
                "roots": [root],
                "batch_size": batch_size.max(1),
                "pool": "mean",
                "device": device,
                "wait": false
            }))
        })?;
        header.status()?;
        header.decode()
    }

    /// Sends `pause` using a fresh short-deadline uncancellable scope, then
    /// briefly waits until any in-flight GPU batch finishes draining so the
    /// viewer does not immediately reclaim VRAM on top of an active forward pass.
    pub fn pause_and_wait_quiet(&mut self) -> Result<()> {
        let _ = self.pause_and_wait_quiet_until(Instant::now() + PAUSE_QUIET_TIMEOUT)?;
        Ok(())
    }

    /// Sends `pause` and polls `status` until `active_gpu_rpcs == 0 && indexing.state != "running"`
    /// within `quiet_deadline`. Returns `Ok(true)` if quiet drain was confirmed.
    pub fn pause_and_wait_quiet_until(&mut self, quiet_deadline: Instant) -> Result<bool> {
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut control_wire = Wire {
            connection: self.connection,
            scope: &scope,
            deadline: quiet_deadline.min(Instant::now() + CONTROL_RPC_TIMEOUT),
        };
        let header = control_wire.request(json!({"cmd": "pause"}))?;
        header.status()?;
        let mut drained = false;
        while Instant::now() < quiet_deadline {
            control_wire.deadline = quiet_deadline.min(Instant::now() + CONTROL_RPC_TIMEOUT);
            let status_hdr = control_wire.request(json!({"cmd": "status"}))?;
            if status_hdr.status().is_err() {
                break;
            }
            let Ok(val) = status_hdr.decode::<Value>() else {
                break;
            };
            let active_gpu = val["gpu"]["active_gpu_rpcs"].as_u64().unwrap_or(0);
            let running = val["indexing"]["state"].as_str() == Some("running");
            if active_gpu == 0 && !running {
                drained = true;
                break;
            }
            let rem = quiet_deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            thread::sleep(rem.min(Duration::from_millis(80)));
        }
        Ok(drained)
    }

    /// Best-effort sends `{"cmd": "unload"}` to release resident model weights,
    /// gracefully ignoring `unknown_command` on daemons that do not implement it.
    /// Returns `true` if wire framing remained synchronized (a full reply line was read).
    pub fn try_unload_gpu_until(&mut self, deadline: Instant) -> bool {
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut control_wire = Wire {
            connection: self.connection,
            scope: &scope,
            deadline: deadline.min(Instant::now() + CONTROL_RPC_TIMEOUT),
        };
        match control_wire.request(json!({"cmd": "unload"})) {
            Ok(header) => {
                let _ = header.status();
                true
            }
            Err(_) => false,
        }
    }

    pub fn resume_indexing_background(&mut self) -> Result<BackgroundIndexStart> {
        let header = self.with_timeout(ROOT_RPC_TIMEOUT, |wire| {
            wire.request(json!({"cmd": "resume", "wait": false}))
        })?;
        header.status()?;
        header.decode()
    }

    /// Returns `None` when the daemon predates semantic searches, whether it
    /// rejects the mode or ignores it and blends the scores anyway.
    fn search_roots(
        &mut self,
        query: &str,
        roots: &[&str],
        mode: NativeMode,
        device: &str,
    ) -> Result<Option<Vec<SearchHit>>> {
        let response = self.search_hits(json!({
            "cmd": "search", "mode": mode.name(), "query": query, "roots": roots,
            "limit": NATIVE_HIT_LIMIT, "pool": "mean", "device": device
        }));
        if mode == NativeMode::Hybrid {
            return Ok(Some(response?.hits));
        }
        match response {
            Ok(response) => {
                Ok((response.mode.as_deref() == Some(mode.name())).then_some(response.hits))
            }
            Err(error)
                if error.downcast_ref::<RemoteError>().is_some_and(|error| {
                    matches!(
                        error.code.as_str(),
                        "invalid_search_mode" | "invalid_request"
                    )
                }) =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn search_paths(
        &mut self,
        query: &str,
        paths: &[&str],
        device: &str,
    ) -> Result<Vec<SearchHit>> {
        self.search_hits(json!({
            "cmd": "search_paths", "query": query, "paths": paths, "top_k": NATIVE_HIT_LIMIT,
            "persist": false, "pool": "mean", "device": device
        }))
        .map(|response| response.hits)
    }

    fn search_hits(&mut self, request: Value) -> Result<SearchResponse> {
        let header = self.request(request)?;
        header.status()?;
        header.decode()
    }

    fn search_response<T>(&mut self, response: Result<T>, path_search: bool) -> Result<Option<T>> {
        match response {
            Ok(response) => Ok(Some(response)),
            Err(error)
                if error
                    .downcast_ref::<RemoteError>()
                    .is_some_and(|error| error.code == "unknown_command") =>
            {
                if path_search {
                    self.connection.path_search = false;
                } else {
                    self.connection.root_search = false;
                }
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn with_timeout<T>(
        &mut self,
        timeout: Duration,
        call: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let original = std::mem::replace(&mut self.deadline, Instant::now() + timeout);
        let result = call(self);
        self.deadline = original;
        result
    }

    #[cfg(test)]
    pub fn vectors(&mut self, root: &str) -> Result<Rows> {
        Ok(self.vectors_since(&[root], None, None)?.rows)
    }

    /// Reads the indexed vectors under `roots` in `space`, or in the daemon's
    /// own layout space without one.
    pub fn vectors_since(
        &mut self,
        roots: &[&str],
        space: Option<&str>,
        since: Option<f64>,
    ) -> Result<VectorPage> {
        self.with_timeout(REQUEST_TIMEOUT, |wire| {
            wire.vectors_page(roots, space, since)
        })
    }

    /// Like [`Self::vectors_since`], within the caller's own deadline.
    fn vectors_page(
        &mut self,
        roots: &[&str],
        space: Option<&str>,
        since: Option<f64>,
    ) -> Result<VectorPage> {
        let since = since.filter(|_| self.connection.incremental_vectors);
        match self.vectors_for_since(roots, space, since) {
            Err(error)
                if since.is_some()
                    && error.downcast_ref::<RemoteError>().is_some_and(|remote| {
                        matches!(remote.code.as_str(), "invalid_request" | "unknown_command")
                    }) =>
            {
                self.connection.incremental_vectors = false;
                self.vectors_for_since(roots, space, None)
            }
            page => page,
        }
    }

    fn vectors_for(&mut self, roots: &[&str]) -> Result<Rows> {
        Ok(self.vectors_for_since(roots, None, None)?.rows)
    }

    fn vectors_for_since(
        &mut self,
        roots: &[&str],
        space: Option<&str>,
        since: Option<f64>,
    ) -> Result<VectorPage> {
        let mut request = json!({"cmd": "vectors", "roots": roots, "pool": "mean"});
        if let Some(space) = space {
            request["layout_space_id"] = json!(space);
        }
        if self.is_v2() {
            request["binary"] = json!(true);
        }
        if let Some(cursor) = since {
            request["since"] = json!(cursor);
        }
        let header = self.request(request)?;
        let (rows, cursor, generation) = self.read_rows_with_meta(header, VectorSource::Index)?;
        Ok(VectorPage {
            rows,
            cursor,
            generation,
            incremental: since.is_some(),
        })
    }

    pub fn embed_paths(
        &mut self,
        paths: &[String],
        known_digests: &BTreeMap<&str, &str>,
        device: &str,
    ) -> Result<Rows> {
        let request = if self.is_v2() {
            let mut request = json!({"cmd": "embed_paths", "paths": paths, "persist": false, "binary": true,
                   "pool": "mean", "device": device});
            if !known_digests.is_empty() {
                request["known_digests"] = json!(known_digests);
            }
            request
        } else {
            json!({"cmd": "embed_images", "paths": paths, "persist": false, "pool": "mean", "device": device})
        };
        self.with_timeout(REQUEST_TIMEOUT, |wire| {
            let header = wire.request(request)?;
            wire.read_rows(header, VectorSource::Paths)
        })
    }

    fn embed_text(
        &mut self,
        texts: &[String],
        instruction: &str,
        device: &str,
    ) -> Result<Vec<Arc<Vector>>> {
        let mut request =
            json!({"cmd": "embed_text", "texts": texts, "pool": "mean", "device": device});
        if !instruction.is_empty() {
            request["instruction"] = json!(instruction);
        }
        let header = self.request(request)?;
        header.status()?;
        let response: TextResponse = header.decode()?;
        ensure!(
            response.vectors.len() == texts.len(),
            "media-index returned the wrong number of text vectors"
        );
        let space = response.space(self.connection.identity.spaces.as_ref())?;
        response
            .vectors
            .into_iter()
            .map(|values| Vector::normalized(space.clone(), values, None).map(Arc::new))
            .collect()
    }

    fn read_rows(&mut self, header: Header, source: VectorSource) -> Result<Rows> {
        Ok(self.read_rows_with_meta(header, source)?.0)
    }

    fn read_rows_with_meta(
        &mut self,
        header: Header,
        source: VectorSource,
    ) -> Result<(Rows, Option<f64>, Option<u64>)> {
        match header.status()? {
            1 if !self.is_v2() => {
                let response: JsonRows = header.decode()?;
                let cursor = response.cursor;
                let generation = response.generation;
                let space = Space {
                    id: response.layout_space_id,
                    dim: response.dim,
                };
                let rows = response.vectors.into_iter().map(|(path, values)| {
                    let row = vector_row(space.clone(), values, None);
                    (path, row)
                });
                let errors = response
                    .errors
                    .into_iter()
                    .map(|(path, error)| (path, Row::Failed(error)));
                Ok((rows.chain(errors).collect(), cursor, generation))
            }
            2 if self.is_v2() => {
                let binary: BinaryHeader = header.decode()?;
                let cursor = binary.cursor;
                let generation = binary.generation;
                let rows = self.read_binary(binary, source)?;
                Ok((rows, cursor, generation))
            }
            version => bail!("Unexpected media-index vector response version {version}"),
        }
    }

    fn read_binary(&mut self, header: BinaryHeader, source: VectorSource) -> Result<Rows> {
        let mut streams = HashMap::new();
        let mut offset = 0usize;
        for (index, stream) in header.binary_streams.iter().enumerate() {
            ensure!(
                stream.dim > 0
                    && stream.count > 0
                    && stream.dtype == "float32"
                    && stream.endianness == "little",
                "Invalid media-index float32 stream"
            );
            ensure!(
                stream
                    .dim
                    .checked_mul(stream.count)
                    .and_then(|width| width.checked_mul(4))
                    == Some(stream.byte_length)
                    && stream.byte_offset == offset,
                "Invalid media-index stream offsets or sizes"
            );
            ensure!(
                streams.insert(stream.stream_id.as_str(), index).is_none(),
                "Duplicate media-index stream ID"
            );
            offset = offset
                .checked_add(stream.byte_length)
                .context("Binary payload length overflow")?;
        }
        ensure!(
            offset == header.total_binary_bytes,
            "Invalid media-index binary payload size"
        );

        let mut entries: Vec<BTreeMap<usize, BinaryItem>> =
            (0..streams.len()).map(|_| BTreeMap::new()).collect();
        let mut rows = BTreeMap::new();
        for item in header.items {
            self.scope.check()?;
            if item.status == "ok" {
                let id = item
                    .stream_id
                    .as_deref()
                    .context("Missing media-index stream ID")?;
                let index = *streams.get(id).context("Unknown media-index stream ID")?;
                let stream = &header.binary_streams[index];
                let vector = item
                    .vector_offset
                    .context("Missing media-index vector offset")?;
                ensure!(
                    vector < stream.count
                        && item.dim == Some(stream.dim)
                        && item.modality.as_deref() == Some(stream.modality.as_str())
                        && item.space_id.as_deref() == Some(stream.space_id.as_str()),
                    "media-index vector does not match its stream"
                );
                ensure!(
                    entries[index].insert(vector, item).is_none(),
                    "Duplicate media-index vector offset"
                );
            } else {
                let reason = item
                    .error
                    .unwrap_or_else(|| format!("media-index: {}", item.status));
                let row = match item.status.as_str() {
                    "unchanged" => Row::Unchanged {
                        space: Space {
                            id: item.space_id.context("Missing unchanged embedding space")?,
                            dim: item.dim.context("Missing unchanged embedding dimension")?,
                        },
                        sha256: item.sha256,
                    },
                    "missing" | "unsupported" | "incompatible_space" => Row::NotApplicable(reason),
                    _ => Row::Failed(reason),
                };
                ensure!(
                    rows.insert(item.path, row).is_none(),
                    "Duplicate media-index item path"
                );
            }
        }

        for (stream, entries) in header.binary_streams.into_iter().zip(entries) {
            ensure!(
                entries.len() == stream.count,
                "media-index stream contains unreferenced vectors"
            );
            let matches_space = match (source, &header.layout_space_id) {
                (VectorSource::Index, Some(layout)) => {
                    layout == &stream.space_id && header.dim == Some(stream.dim)
                }
                _ => self
                    .connection
                    .identity
                    .spaces
                    .as_ref()
                    .and_then(|spaces| spaces.get(&stream.modality))
                    .is_some_and(|space| {
                        space.space_id == stream.space_id && space.dimension == stream.dim
                    }),
            };
            ensure!(
                matches_space,
                "media-index stream disagrees with its embedding space"
            );
            let space = Space {
                id: stream.space_id,
                dim: stream.dim,
            };
            // Decode one vector at a time and retain only the decoded rows.
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(space.dim * 4)?;
            bytes.resize(space.dim * 4, 0);
            for (_, item) in entries {
                self.read_binary_exact(&mut bytes)?;
                let row = vector_row(space.clone(), decode_f32(&bytes), item.sha256);
                ensure!(
                    rows.insert(item.path, row).is_none(),
                    "Duplicate media-index item path"
                );
            }
        }
        Ok(rows)
    }
}

fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn retry(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
    )
}

struct Header(Vec<u8>);

impl Header {
    fn status(&self) -> Result<u32> {
        #[derive(Deserialize)]
        struct Envelope {
            protocol_version: u32,
            ok: bool,
            error: Option<RemoteError>,
        }
        let envelope: Envelope = self.decode()?;
        ensure!(
            matches!(envelope.protocol_version, 1 | 2),
            "Unsupported media-index protocol version {}",
            envelope.protocol_version
        );
        if !envelope.ok {
            return Err(envelope
                .error
                .ok_or_else(|| anyhow!("media-index response has no error details"))?
                .into());
        }
        Ok(envelope.protocol_version)
    }

    fn decode<T: DeserializeOwned>(&self) -> Result<T> {
        serde_json::from_slice(&self.0).context("decode media-index response")
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct RemoteError {
    pub code: String,
    message: String,
}

impl RemoteError {
    /// True when the daemon ran inference and hit a runtime GPU allocation OOM
    /// where retrying with a smaller batch size can recover (distinct from
    /// `insufficient_vram`, which is pre-flight admission before batching).
    pub fn is_cuda_oom(&self) -> bool {
        if self.code == "insufficient_vram" {
            return false;
        }
        let lower = self.message.to_ascii_lowercase();
        lower.contains("cuda out of memory")
            || lower.contains("out of memory")
            || lower.contains("outofmemoryerror")
            || lower.contains("cublas_status_alloc_failed")
    }

    pub fn is_retryable(&self) -> bool {
        self.is_cuda_oom()
            || matches!(
                self.code.as_str(),
                "timeout"
                    | "timed_out"
                    | "request_timeout"
                    | "deadline_exceeded"
                    | "shutting_down"
                    | "busy"
                    | "gpu_unavailable"
                    | "insufficient_vram"
                    | "gpu_yield_blocked"
            )
    }
}

/// The daemon's own words for an error, or the whole chain for any other.
pub(crate) fn describe(error: &anyhow::Error) -> String {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<RemoteError>())
        .map_or_else(|| format!("{error:#}"), |error| error.message.clone())
}

pub(crate) fn is_cuda_oom(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<RemoteError>()
            .is_some_and(RemoteError::is_cuda_oom)
    })
}

pub(crate) fn can_reuse_connection(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| cause.is::<RemoteError>() || cause.is::<GpuBlocked>())
}

/// Whether the daemon took too long to answer.
pub(crate) fn is_timeout(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.downcast_ref::<io::Error>().is_some_and(|error| {
            matches!(
                error.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            )
        })
    })
}

pub(crate) fn is_retryable(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.is::<Unavailable>()
            || cause.is::<TextPending>()
            || cause.is::<GpuBlocked>()
            || cause
                .downcast_ref::<RemoteError>()
                .is_some_and(RemoteError::is_retryable)
            || cause.downcast_ref::<io::Error>().is_some_and(|error| {
                matches!(
                    error.kind(),
                    io::ErrorKind::UnexpectedEof
                        | io::ErrorKind::BrokenPipe
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::WriteZero
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::WouldBlock
                )
            })
    })
}

impl std::fmt::Display for RemoteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "media-index {}: {}", self.code, self.message)
    }
}

impl std::error::Error for RemoteError {}

#[derive(Deserialize)]
pub(crate) struct IndexStep {
    pub state: String,
    #[serde(default)]
    pub indexed: usize,
    #[serde(default)]
    pub remaining: usize,
    #[serde(default)]
    pub errors: BTreeMap<String, String>,
}

#[derive(Deserialize)]
pub(crate) struct TextScores {
    pub layout_space_id: String,
    pub dim: usize,
    pub scoring_mode: String,
    pub scores: BTreeMap<String, Vec<f32>>,
    #[serde(default)]
    pub errors: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct TextResponse {
    layout_space_id: Option<String>,
    space_id: Option<String>,
    dim: usize,
    vectors: Vec<Vec<f32>>,
}

impl TextResponse {
    fn space(&self, spaces: Option<&BTreeMap<String, AdvertisedSpace>>) -> Result<Space> {
        let id = self
            .space_id
            .as_ref()
            .or(self.layout_space_id.as_ref())
            .filter(|id| !id.is_empty())
            .context("Missing media-index text embedding space")?;
        if let Some(spaces) = spaces {
            let advertised = spaces
                .get("text")
                .context("media-index did not advertise a text embedding space")?;
            ensure!(
                self.dim == advertised.dimension && id == &advertised.space_id,
                "media-index text embedding space disagrees with hello"
            );
        }
        Ok(Space {
            id: id.clone(),
            dim: self.dim,
        })
    }
}

#[derive(Deserialize)]
struct JsonRows {
    layout_space_id: String,
    dim: usize,
    vectors: BTreeMap<String, Vec<f32>>,
    #[serde(default)]
    errors: BTreeMap<String, String>,
    #[serde(default)]
    cursor: Option<f64>,
    #[serde(default)]
    generation: Option<u64>,
}

#[derive(Deserialize)]
struct BinaryHeader {
    layout_space_id: Option<String>,
    dim: Option<usize>,
    items: Vec<BinaryItem>,
    binary_streams: Vec<BinaryStream>,
    total_binary_bytes: usize,
    #[serde(default)]
    cursor: Option<f64>,
    #[serde(default)]
    generation: Option<u64>,
}

#[derive(Deserialize)]
struct BinaryItem {
    path: String,
    #[serde(default = "ok_status")]
    status: String,
    modality: Option<String>,
    space_id: Option<String>,
    dim: Option<usize>,
    sha256: Option<String>,
    stream_id: Option<String>,
    vector_offset: Option<usize>,
    error: Option<String>,
}

fn ok_status() -> String {
    "ok".into()
}

#[derive(Deserialize)]
struct BinaryStream {
    stream_id: String,
    space_id: String,
    modality: String,
    dtype: String,
    endianness: String,
    dim: usize,
    count: usize,
    byte_offset: usize,
    byte_length: usize,
}

pub(crate) type Rows = BTreeMap<String, Row>;

pub(crate) enum Row {
    Ready(Arc<Vector>),
    Unchanged {
        space: Space,
        sha256: Option<String>,
    },
    NotApplicable(String),
    Failed(String),
}

fn vector_row(space: Space, values: Vec<f32>, sha256: Option<String>) -> Row {
    match Vector::normalized(space, values, sha256) {
        Ok(vector) => Row::Ready(Arc::new(vector)),
        Err(error) => Row::Failed(error.to_string()),
    }
}

impl Daemon {
    pub fn start_in_background(self: &Arc<Self>) -> Result<()> {
        let daemon = Arc::clone(self);
        thread::Builder::new()
            .name("media-index-startup".into())
            .spawn(move || {
                let cancel = CancelToken::default();
                let scope = Scope {
                    cancel: &cancel,
                    superseded: None,
                };
                if let Err(error) = daemon.probe(&scope) {
                    daemon.startup.lock().unwrap().message = Some(error.to_string());
                }
            })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The context of a plugin whose host only configures it.
    fn context() -> PluginContext {
        use spatial_plugin_protocol::{content::methods::*, *};
        struct Grab(std::sync::mpsc::Sender<PluginContext>);
        impl spatial_sdk::PluginLifecycle for Grab {
            fn plugin_version(&self) -> &str {
                "test"
            }

            fn configure(&self, ctx: &PluginContext, _: PluginConfigureParams) -> Result<()> {
                Ok(self.0.send(ctx.detached())?)
            }
        }
        let (grabbed, contexts) = std::sync::mpsc::channel();
        let (mut host, peer) = UnixStream::pair().unwrap();
        let reader = peer.try_clone().unwrap();
        thread::spawn(move || {
            spatial_sdk::PluginServer::new(Grab(grabbed)).run_over_streams(reader, peer)
        });
        for (id, method, params) in [
            (
                1,
                PLUGIN_HELLO,
                json!({"protocol_version": PROTOCOL_VERSION, "host_version": "1",
                    "plugin_id": "builtin:embeddings", "alias": "embeddings", "data_dir": ""}),
            ),
            (
                2,
                PLUGIN_CONFIGURE,
                json!({"config_rev": 1, "settings": {}}),
            ),
        ] {
            let request = RpcMessage::Request(RpcRequest::new(id, method, params));
            write_json_rpc(&mut host, &request).unwrap();
        }
        contexts.recv().unwrap()
    }

    fn daemon_at(socket: &Path) -> Daemon {
        let config = Config {
            socket_path: Some(socket.to_owned()),
            daemon_command: String::new(),
            device: "cpu".into(),
            gpu_contention: "wait".into(),
            auto_index: "off".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        Daemon::new(config, Arc::default())
    }

    /// The error that waiting for text ends with.
    fn text_error(daemon: Daemon) -> String {
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let daemon = Arc::new(daemon);
        let text = daemon.text_in_background(&context(), &scope, &["east".into()]);
        text.unwrap_err().to_string()
    }

    #[test]
    fn text_from_a_daemon_that_never_starts_ends_in_an_error() {
        let folder = tempfile::tempdir().unwrap();
        let mut daemon = daemon_at(&folder.path().join("media.sock"));
        daemon.text_jobs.start_limit = Duration::from_millis(300);
        let error = text_error(daemon);
        assert!(error.contains("did not start within"), "{error}");
        assert!(error.contains("Embeddings settings"), "{error}");
    }

    #[test]
    fn replaced_settings_stop_the_wait_for_their_daemon() {
        let folder = tempfile::tempdir().unwrap();
        let daemon = daemon_at(&folder.path().join("media.sock"));
        daemon.shutdown_background(&context());
        let error = text_error(daemon);
        // Why nothing answers, not that the wait for it ran out.
        assert!(error.starts_with("media-index is"), "{error}");
    }

    #[test]
    fn text_from_a_daemon_that_never_answers_ends_in_an_error() {
        let folder = tempfile::tempdir().unwrap();
        let socket = folder.path().join("media.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        thread::spawn(move || {
            let mut requests = BufReader::new(listener.accept().unwrap().0);
            let hello = json!({"protocol_version": 1, "ok": false,
                "error": {"code": "unknown_command", "message": "hello"}});
            requests.read_line(&mut String::new()).unwrap();
            writeln!(requests.get_mut(), "{hello}").unwrap();
            // It reads the text and never answers.
            while requests.read_line(&mut String::new()).unwrap() > 0 {}
        });
        let mut daemon = daemon_at(&socket);
        daemon.text_jobs.job_limit = Duration::from_millis(300);
        let error = text_error(daemon);
        assert!(error.contains("was not ready after"), "{error}");
        assert!(error.contains("try again"), "{error}");
    }

    #[test]
    fn a_replaced_daemons_late_answer_is_asked_for_again() {
        let folder = tempfile::tempdir().unwrap();
        let socket = folder.path().join("media.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let daemon = Arc::new(daemon_at(&socket));
        let shared = Arc::clone(&daemon);
        thread::spawn(move || {
            let mut requests = BufReader::new(listener.accept().unwrap().0);
            let hello = json!({"protocol_version": 1, "ok": false,
                "error": {"code": "unknown_command", "message": "hello"}});
            requests.read_line(&mut String::new()).unwrap();
            writeln!(requests.get_mut(), "{hello}").unwrap();
            for vector in [[1.0, 0.0], [0.0, 1.0]] {
                requests.read_line(&mut String::new()).unwrap();
                if vector[0] == 1.0 {
                    // Another request meets the next daemon meanwhile.
                    shared.query.lock().unwrap().answered_by = Some((0, 0));
                }
                let text = json!({"protocol_version": 1, "ok": true, "vectors": [vector],
                    "dim": 2, "layout_space_id": "visual"});
                writeln!(requests.get_mut(), "{text}").unwrap();
            }
        });
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let text = daemon.text_in_background(&context(), &scope, &["east".into()]);
        assert_eq!(text.unwrap()[0].values[..], [0.0, 1.0]);
    }

    #[test]
    fn root_rpcs_leave_the_full_path_embedding_budget_intact() {
        let (mut peer, socket) = UnixStream::pair().unwrap();
        for fields in [
            json!({"indexing":{"state":"idle"},"backend":{"default_layout_space_id":"test:mean"}}),
            json!({"pending_files":1}),
            json!({"state":"idle","indexed":1,"remaining":0}),
            json!({"items":[],"binary_streams":[],"total_binary_bytes":0}),
            json!({"items":[],"binary_streams":[],"total_binary_bytes":0}),
        ] {
            let mut reply = fields;
            reply["protocol_version"] = json!(2);
            reply["ok"] = json!(true);
            writeln!(peer, "{reply}").unwrap();
        }
        let mut connection = Connection {
            socket: BufReader::new(socket),
            identity: DaemonIdentity {
                spaces: Some(BTreeMap::new()),
                ..Default::default()
            },
            fresh: false,
            root_search: true,
            path_search: true,
            incremental_vectors: true,
            capabilities: Capabilities::default(),
            desynced: false,
        };
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut wire = connection.wire(&scope);
        let bulk_deadline = wire.deadline;
        assert!(bulk_deadline > Instant::now() + Duration::from_secs(599));
        assert!(matches!(
            wire.pending_files("/root", true, false).unwrap(),
            RootPending::Remaining(1)
        ));
        assert_eq!(wire.index_folders("/root", 1, 1, "cpu").unwrap().indexed, 1);
        assert!(wire.vectors("/root").unwrap().is_empty());
        assert_eq!(wire.deadline, bulk_deadline);

        // Each batch gets its own full budget even after an earlier batch used it.
        wire.deadline = Instant::now();
        assert!(wire
            .embed_paths(&["/other.png".into()], &BTreeMap::new(), "cpu")
            .unwrap()
            .is_empty());
        let commands: Vec<Value> = BufReader::new(peer)
            .lines()
            .take(5)
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
            .collect();
        assert_eq!(
            commands
                .iter()
                .map(|cmd| cmd["cmd"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "status",
                "estimate",
                "index_folders",
                "vectors",
                "embed_paths"
            ]
        );
    }

    #[test]
    fn binary_rows_keep_valid_vectors_alongside_explicit_nulls() {
        let (mut sender, socket) = UnixStream::pair().unwrap();
        sender.write_all(&1.0f32.to_le_bytes()).unwrap();
        let mut connection = Connection {
            socket: BufReader::new(socket),
            identity: DaemonIdentity {
                spaces: Some(BTreeMap::from([(
                    "audio".to_owned(),
                    AdvertisedSpace {
                        space_id: "custom-audio".into(),
                        dimension: 1,
                        dtype: "float32".into(),
                        shared_with: BTreeSet::new(),
                        model_id: None,
                    },
                )])),
                ..Default::default()
            },
            fresh: false,
            root_search: true,
            path_search: true,
            incremental_vectors: true,
            capabilities: Capabilities::default(),
            desynced: false,
        };
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut wire = connection.wire(&scope);
        let header: BinaryHeader = serde_json::from_str(r#"{
            "items": [
                {"path":"/missing","status":"missing","modality":null,"space_id":null,"dim":null,
                 "stream_id":null,"vector_offset":null,"sha256":null,"error":"File missing"},
                {"path":"/unsupported","status":"unsupported","modality":null,"space_id":null,"dim":null,
                 "stream_id":null,"vector_offset":null,"sha256":null,"error":null},
                {"path":"/sound.wav","status":"ok","modality":"audio","space_id":"custom-audio","dim":1,
                 "stream_id":"s0","vector_offset":0,"sha256":null,"error":null}
            ],
            "binary_streams":[{"stream_id":"s0","modality":"audio","space_id":"custom-audio","dim":1,
                "dtype":"float32","endianness":"little","count":1,"byte_offset":0,"byte_length":4}],
            "total_binary_bytes":4
        }"#).unwrap();
        let rows = wire.read_binary(header, VectorSource::Paths).unwrap();
        assert!(
            matches!(&rows["/missing"], Row::NotApplicable(message) if message == "File missing")
        );
        assert!(matches!(&rows["/unsupported"], Row::NotApplicable(_)));
        assert!(
            matches!(&rows["/sound.wav"], Row::Ready(vector) if vector.space.id == "custom-audio")
        );

        sender.write_all(&1.0f32.to_le_bytes()).unwrap();
        sender.write_all(&1.0f32.to_le_bytes()).unwrap();
        let indexed = json!({
            "layout_space_id": "legacy", "dim": 1,
            "items": [
                {"path":"/code.rs","modality":"code","space_id":"legacy","dim":1,"stream_id":"code","vector_offset":0},
                {"path":"/sound.wav","modality":"audio","space_id":"legacy","dim":1,"stream_id":"audio","vector_offset":0}
            ],
            "binary_streams": ([("code", 0), ("audio", 4)].map(|(modality, offset)| json!({
                "stream_id": modality, "modality":modality,"space_id":"legacy","dim":1,
                "dtype":"float32","endianness":"little","count":1,"byte_offset":offset,"byte_length":4
            }))),
            "total_binary_bytes": 8
        });
        let rows = wire
            .read_binary(
                serde_json::from_value(indexed).unwrap(),
                VectorSource::Index,
            )
            .unwrap();
        assert!(matches!(&rows["/code.rs"], Row::Ready(vector) if vector.space.id == "legacy"));
        assert!(matches!(&rows["/sound.wav"], Row::Ready(vector) if vector.space.id == "legacy"));
    }

    #[test]
    fn text_space_matches_authoritative_id_as_well_as_dimension() {
        let spaces = BTreeMap::from([(
            "text".into(),
            AdvertisedSpace {
                space_id: "custom-text".into(),
                dimension: 2,
                dtype: "float32".into(),
                shared_with: BTreeSet::new(),
                model_id: None,
            },
        )]);
        let legacy: TextResponse = serde_json::from_value(json!({
            "layout_space_id": "legacy", "dim": 2, "vectors": [[1.0, 0.0]]
        }))
        .unwrap();
        assert_eq!(legacy.space(None).unwrap().id, "legacy");
        assert!(legacy.space(Some(&spaces)).is_err());
        let advertised: TextResponse = serde_json::from_value(json!({
            "space_id": "custom-text", "layout_space_id": "legacy", "dim": 2, "vectors": [[1.0, 0.0]]
        })).unwrap();
        assert_eq!(advertised.space(Some(&spaces)).unwrap().id, "custom-text");
    }

    #[test]
    fn float32_wire_bits_are_preserved() {
        let bits = [
            0x8000_0000u32,
            0x3e12_3456,
            0x0000_0001,
            0x7fc0_0001,
            0xff80_0000,
        ];
        let bytes: Vec<_> = bits.into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(
            decode_f32(&bytes)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            bits
        );
    }

    #[test]
    fn only_a_daemon_nothing_can_start_is_absent() {
        let having = |programs: &'static [&'static str]| {
            move |name: &str| programs.contains(&name).then(|| PathBuf::from(name))
        };
        let nothing = having(&[]);
        assert_eq!(absence("", nothing), Some(Absence::NotInstalled));
        assert_eq!(absence("media-index", nothing), Some(Absence::NotInstalled));
        let elsewhere = "/gone/media-index --backend example";
        assert_eq!(absence(elsewhere, nothing), Some(Absence::NotInstalled));
        // Another program's absence is the failed start's to report.
        assert_eq!(absence("'my launcher'", nothing), None);

        let installed = having(&["media-index"]);
        assert_eq!(absence("", installed), Some(Absence::NotRunning));
        assert_eq!(absence(elsewhere, installed), Some(Absence::NotRunning));
        assert_eq!(absence("media-index", installed), None);
        assert_eq!(absence("'my launcher'", having(&["my launcher"])), None);
    }

    #[test]
    fn passes_the_socket_to_a_daemon_without_shell_interpolation() {
        let socket = Path::new("/run/user/test socket");
        let standard = daemon_command("media-index daemon --backend example", socket).unwrap();
        let args: Vec<_> = standard.get_args().collect();
        assert_eq!(
            args,
            [
                "--socket",
                "/run/user/test socket",
                "daemon",
                "--backend",
                "example"
            ]
        );
        let custom = daemon_command("'my launcher' '{socket}' '$VALUE'", socket).unwrap();
        assert_eq!(custom.get_program(), "my launcher");
        assert_eq!(
            custom.get_args().collect::<Vec<_>>(),
            ["/run/user/test socket", "$VALUE"]
        );
    }

    #[test]
    fn daemon_gets_a_separate_process_group_and_session() {
        let mut child = spawn_detached(Command::new("sleep").arg("30")).unwrap();
        let pid = child.id() as libc::pid_t;
        // Keep cleanup independent of the assertions.
        let (pgid, sid, current_pgid, current_sid) = unsafe {
            (
                libc::getpgid(pid),
                libc::getsid(pid),
                libc::getpgrp(),
                libc::getsid(0),
            )
        };
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!((pgid, sid), (pid, pid));
        assert_ne!(pgid, current_pgid);
        assert_ne!(sid, current_sid);
    }

    #[test]
    fn explicit_path_search_preserves_lexical_scores_and_weights_semantic_only() {
        let mut native = NativeSearch::default();
        native.add(
            vec![SearchHit {
                path: "/root/top.png".into(),
                score: 0.85,
                kind: "image".into(),
                space_id: Some("visual".into()),
                sha256: None,
                page: None,
                bounds: None,
                time_range: None,
                snippet: None,
            }],
            1.0,
            false,
        );
        native.add(
            vec![
                SearchHit {
                    path: "/standalone/exact.png".into(),
                    score: 1.0,
                    kind: "image".into(),
                    space_id: Some("visual".into()),
                    sha256: None,
                    page: None,
                    bounds: None,
                    time_range: None,
                    snippet: Some("<mark>exact.png</mark>".into()),
                },
                SearchHit {
                    path: "/standalone/lexical.pdf".into(),
                    score: 0.78,
                    kind: "pdf".into(),
                    space_id: Some("visual".into()),
                    sha256: None,
                    page: Some(2),
                    bounds: None,
                    time_range: None,
                    snippet: Some("the <mark>east</mark> wing".into()),
                },
                SearchHit {
                    path: "/standalone/semantic_preview.pdf".into(),
                    score: 0.90,
                    kind: "pdf".into(),
                    space_id: Some("visual".into()),
                    sha256: None,
                    page: Some(1),
                    bounds: None,
                    time_range: None,
                    snippet: Some("plain unhighlighted preview".into()),
                },
            ],
            HYBRID_SEMANTIC_WEIGHT,
            true,
        );
        assert_eq!(native.hits["/standalone/exact.png"].score, 1.0);
        assert_eq!(native.hits["/root/top.png"].score, 0.85);
        assert_eq!(native.hits["/standalone/lexical.pdf"].score, 0.78);
        assert!(
            (native.hits["/standalone/semantic_preview.pdf"].score - 0.90 * HYBRID_SEMANTIC_WEIGHT)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn run_telemetry_merges_estimate_totals_and_keeps_completed_kinds_visible() {
        let est = json!({
            "counts": {"image": 8668, "video": 406, "document": 45, "pdf": 0, "audio": 0},
            "total_bytes_by_kind": {"image": 48_360_000_000u64, "video": 84_350_000_000u64, "document": 120_000u64},
            "pending_counts": {"image": 28, "video": 10},
            "pending_bytes_by_kind": {"image": 8_200_000u64, "video": 4_770_000_000u64},
            "pending_files": 38,
            "estimated_seconds": 120.4
        });
        let (totals, initial) = parse_estimate_telemetry(&est);
        let totals = totals.expect("estimate totals");
        let initial = initial.expect("initial telemetry");
        assert_eq!(initial.eta_seconds, Some(121));
        assert_eq!(initial.details.len(), 3);
        assert_eq!(initial.details[0].label, "Images");
        assert_eq!(initial.details[0].done_count, 8640);
        assert_eq!(initial.details[0].total_count, 8668);
        assert_eq!(initial.details[1].label, "Docs");
        assert_eq!(initial.details[1].done_count, 45);
        assert_eq!(initial.details[1].total_count, 45);
        assert_eq!(initial.details[2].label, "Videos");
        assert_eq!(initial.details[2].done_count, 396);
        assert_eq!(initial.details[2].total_count, 406);

        let job = json!({
            "scanning": false,
            "eta_seconds": 42.2,
            "by_kind": {
                "image": {
                    "total_files": 28,
                    "done_files": 28,
                    "total_bytes": 8_200_000u64,
                    "done_bytes": 8_200_000u64,
                    "bytes_per_sec": 120_000_000.0
                },
                "video": {
                    "total_files": 10,
                    "done_files": 4,
                    "total_bytes": 4_770_000_000u64,
                    "done_bytes": 2_000_000_000u64,
                    "bytes_per_sec": 95_000_000.0
                }
            }
        });
        let live = parse_run_telemetry(&job, Some(&totals), true).expect("live telemetry");
        assert_eq!(live.eta_seconds, Some(43));
        assert_eq!(live.details.len(), 3);
        // Images finished: cumulative 8668/8668 and full 48.36 GB retained.
        assert_eq!(live.details[0].label, "Images");
        assert_eq!(live.details[0].done_count, 8668);
        assert_eq!(live.details[0].total_count, 8668);
        assert_eq!(live.details[0].done_bytes, 48_360_000_000);
        assert_eq!(live.details[0].bytes_per_sec, Some(120_000_000));
        // Docs untouched in this run: still visible as completed (45/45).
        assert_eq!(live.details[1].label, "Docs");
        assert_eq!(live.details[1].done_count, 45);
        assert_eq!(live.details[1].total_count, 45);
        assert_eq!(live.details[1].bytes_per_sec, None);
        // Videos mid-run: 396 + 4 = 400 / 406.
        assert_eq!(live.details[2].label, "Videos");
        assert_eq!(live.details[2].done_count, 400);
        assert_eq!(live.details[2].total_count, 406);
        assert_eq!(live.details[2].bytes_per_sec, Some(95_000_000));

        // While scanning is true with empty by_kind, do not flash categories as 100% done.
        let scanning_job = json!({"scanning": true, "eta_seconds": null, "by_kind": {}});
        assert_eq!(
            parse_run_telemetry(&scanning_job, Some(&totals), true),
            None
        );
    }

    #[test]
    fn vectors_since_tracks_cursor_and_falls_back_on_invalid_request() {
        let (mut peer, socket) = UnixStream::pair().unwrap();
        let replies = [
            json!({
                "protocol_version": 2,
                "ok": true,
                "items": [],
                "binary_streams": [],
                "total_binary_bytes": 0,
                "cursor": 100.5,
                "generation": 7
            }),
            json!({
                "protocol_version": 2,
                "ok": false,
                "error": {"code": "invalid_request", "message": "unsupported since"}
            }),
            json!({
                "protocol_version": 2,
                "ok": true,
                "items": [],
                "binary_streams": [],
                "total_binary_bytes": 0
            }),
        ];
        for reply in replies {
            writeln!(peer, "{reply}").unwrap();
        }
        let mut connection = Connection {
            socket: BufReader::new(socket),
            identity: DaemonIdentity {
                spaces: Some(BTreeMap::new()),
                ..Default::default()
            },
            fresh: false,
            root_search: true,
            path_search: true,
            incremental_vectors: true,
            capabilities: Capabilities::default(),
            desynced: false,
        };
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut wire = connection.wire(&scope);
        let first = wire.vectors_since(&["/root"], None, None).unwrap();
        assert_eq!(first.cursor, Some(100.5));
        assert_eq!(first.generation, Some(7));
        assert!(!first.incremental);

        // Second call attempts `since`, receives `invalid_request`, and falls back to full.
        let fallback = wire.vectors_since(&["/root"], None, Some(100.5)).unwrap();
        assert!(!fallback.incremental);
        assert!(!wire.connection.incremental_vectors);
    }

    #[test]
    fn pause_gate_blocks_launches_honors_monotonic_seq_and_wakes_on_resume() {
        let gate = Arc::new(PauseGate::default());
        let start_guard = gate.begin_gpu_start().expect("unpaused launch succeeds");
        let gate_for_pause = Arc::clone(&gate);
        let pause_thread = thread::spawn(move || {
            gate_for_pause.enter_pause(2, &[], Instant::now() + Duration::from_secs(2))
        });
        thread::sleep(Duration::from_millis(30));
        assert!(gate.is_paused());
        assert!(
            gate.begin_gpu_start().is_err(),
            "new GPU starts must be blocked while paused"
        );
        drop(start_guard);
        assert!(matches!(
            pause_thread.join().unwrap(),
            PauseEnter::Entered { .. }
        ));
        assert!(gate.take_scheduler_paused());
        assert!(!gate.take_scheduler_paused());

        // Stale out-of-order resume (seq 1 < seq 2) is ignored.
        assert!(!gate.leave_pause(1));
        assert!(gate.is_paused());

        // Waiter parked on Condvar wakes immediately on monotonic resume (seq 3).
        let gate_for_wait = Arc::clone(&gate);
        let waiter = thread::spawn(move || {
            let cancel = CancelToken::default();
            let scope = Scope {
                cancel: &cancel,
                superseded: None,
            };
            gate_for_wait
                .wait_while_paused(&scope, Duration::from_secs(2))
                .unwrap()
        });
        thread::sleep(Duration::from_millis(20));
        assert!(gate.leave_pause(3));
        assert!(waiter.join().unwrap());
        assert!(!gate.is_paused());
    }

    #[test]
    fn honest_retained_vram_never_reports_zero_when_gpu_resident() {
        let unloaded = GpuStatus {
            supports_gpu: true,
            gpu_resident: false,
            driver_vram_free_bytes: Some(12_000 * MIB),
            peak_vram_mib: 2048,
            resident_vram_mib: Some(2048),
            active_leases: Vec::new(),
        };
        assert_eq!(unloaded.honest_retained_vram_mib(2048), 0);

        let resident_with_explicit = GpuStatus {
            gpu_resident: true,
            resident_vram_mib: Some(1536),
            ..unloaded
        };
        assert_eq!(resident_with_explicit.honest_retained_vram_mib(2048), 1536);

        let resident_without_field = GpuStatus {
            supports_gpu: true,
            gpu_resident: true,
            driver_vram_free_bytes: Some(8_000 * MIB),
            peak_vram_mib: 3072,
            resident_vram_mib: None,
            active_leases: Vec::new(),
        };
        assert_eq!(resident_without_field.honest_retained_vram_mib(2048), 3072);
    }

    #[test]
    fn side_control_socket_pauses_and_unloads_without_locking_bulk() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let socket_path = dir.path().join("media-index.sock");
        let listener = UnixListener::bind(&socket_path).unwrap();
        let commands = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&commands);
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut writer = stream.try_clone().unwrap();
            let mut reader = BufReader::new(stream);
            let mut unloaded = false;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let req: Value = serde_json::from_str(&line).unwrap();
                let cmd = req["cmd"].as_str().unwrap_or_default().to_owned();
                recorded.lock().unwrap().push(cmd.clone());
                let reply = match cmd.as_str() {
                    "hello" => json!({
                        "protocol_version": 2,
                        "ok": true,
                        "embedding_spaces": {}
                    }),
                    "pause" => json!({"protocol_version": 2, "ok": true}),
                    "unload" => {
                        unloaded = true;
                        json!({"protocol_version": 2, "ok": true})
                    }
                    "status" => json!({
                        "protocol_version": 2,
                        "ok": true,
                        "indexing": {"state": "paused"},
                        "gpu": {
                            "supports_gpu": true,
                            "gpu_resident": !unloaded,
                            "driver_vram_free_bytes": 16_384 * MIB,
                            "peak_vram_mib": 2048,
                            "active_gpu_rpcs": 0,
                            "active_leases": []
                        }
                    }),
                    _ => json!({
                        "protocol_version": 2,
                        "ok": false,
                        "error": {"code": "unknown_command", "message": "unknown"}
                    }),
                };
                writeln!(writer, "{reply}").unwrap();
            }
        });

        let config = Config {
            socket_path: Some(socket_path),
            daemon_command: String::new(),
            device: "auto".into(),
            gpu_contention: "wait".into(),
            auto_index: "idle".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let daemon = Daemon::new(config, Arc::default());
        // Hold `daemon.bulk` locked to prove side control pause NEVER deadlocks behind `bulk`!
        let _bulk_held = daemon.bulk.lock().unwrap();
        let (paused, retained, _) =
            daemon.side_pause_and_query(0, Instant::now() + Duration::from_secs(3), 2048);
        assert!(paused);
        assert_eq!(retained, 0);
        drop(_bulk_held);
        server.join().unwrap();
        let cmds = commands.lock().unwrap();
        assert!(cmds.iter().any(|c| c == "pause"));
        assert!(cmds.iter().any(|c| c == "unload"));
        assert!(cmds.iter().any(|c| c == "status"));
    }

    #[test]
    fn side_control_timeout_reports_failure_honestly_and_non_zero_reclaim_target_unloads() {
        use std::os::unix::net::UnixListener;

        // 1. Stalled daemon during `hello` negotiation must bound within deadline and return
        //    `(false, fallback_vram_mib)` on pause and `(0, fallback_vram_mib)` on reclaim
        //    (NEVER falsely claiming VRAM is free!).
        let dir = tempfile::tempdir().unwrap();
        let stall_sock = dir.path().join("stalled.sock");
        let stall_listener = UnixListener::bind(&stall_sock).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let stall_server = thread::spawn(move || {
            let mut held = Vec::new();
            for _ in 0..2 {
                if let Ok((stream, _)) = stall_listener.accept() {
                    held.push(stream);
                }
            }
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let stall_cfg = Config {
            socket_path: Some(stall_sock),
            daemon_command: String::new(),
            device: "auto".into(),
            gpu_contention: "wait".into(),
            auto_index: "idle".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let stall_daemon = Daemon::new(stall_cfg, Arc::default());
        let start = Instant::now();
        let (paused, retained, _) =
            stall_daemon.side_pause_and_query(0, Instant::now() + Duration::from_millis(200), 2048);
        assert!(!paused, "stalled hello must NOT report paused=true");
        assert_eq!(retained, 2048, "stalled hello must preserve fallback VRAM");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "side_pause_and_query must respect tight deadline"
        );

        let (released, retained, _) = stall_daemon.side_reclaim_and_query(
            0,
            Instant::now() + Duration::from_millis(200),
            2048,
        );
        assert_eq!(released, 0);
        assert_eq!(retained, 2048);
        let _ = done_tx.send(());
        stall_server.join().unwrap();

        // 2. Non-zero target_vram_mib < before triggers unload in side_reclaim_and_query (Nit 4).
        let reclaim_sock = dir.path().join("reclaim.sock");
        let reclaim_listener = UnixListener::bind(&reclaim_sock).unwrap();
        let reclaim_server = thread::spawn(move || {
            let (stream, _) = reclaim_listener.accept().unwrap();
            let mut writer = stream.try_clone().unwrap();
            let mut reader = BufReader::new(stream);
            let mut unloaded = false;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let req: Value = serde_json::from_str(&line).unwrap();
                let cmd = req["cmd"].as_str().unwrap_or_default();
                let reply = match cmd {
                    "hello" => json!({"protocol_version": 2, "ok": true, "embedding_spaces": {}}),
                    "unload" => {
                        unloaded = true;
                        json!({"protocol_version": 2, "ok": true})
                    }
                    "status" => json!({
                        "protocol_version": 2,
                        "ok": true,
                        "gpu": {
                            "supports_gpu": true,
                            "gpu_resident": !unloaded,
                            "driver_vram_free_bytes": 12_000 * MIB,
                            "peak_vram_mib": 2048,
                            "resident_vram_mib": if unloaded { 0 } else { 2048 },
                            "active_leases": []
                        }
                    }),
                    _ => json!({"protocol_version": 2, "ok": false}),
                };
                writeln!(writer, "{reply}").unwrap();
            }
        });
        let reclaim_cfg = Config {
            socket_path: Some(reclaim_sock),
            daemon_command: String::new(),
            device: "auto".into(),
            gpu_contention: "wait".into(),
            auto_index: "idle".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let reclaim_daemon = Daemon::new(reclaim_cfg, Arc::default());
        let (released, retained, _) = reclaim_daemon.side_reclaim_and_query(
            1024,
            Instant::now() + Duration::from_secs(3),
            2048,
        );
        assert_eq!(released, 2048);
        assert_eq!(retained, 0);
        reclaim_server.join().unwrap();

        // 3. abort_pause returns true only for current seq and clears PauseGate cleanly.
        let gate = Arc::new(PauseGate::default());
        let _ = gate.enter_pause(5, &[], Instant::now() + Duration::from_millis(50));
        assert!(gate.is_paused());
        assert!(!gate.abort_pause(4), "stale seq must not abort newer pause");
        assert!(gate.is_paused());
        assert!(gate.abort_pause(5));
        assert!(!gate.is_paused());
        assert!(!gate.take_scheduler_paused());

        // 4. clear_on_lease_release un-wedges PauseGate while preserving monotonic last_seq.
        let _ = gate.enter_pause(
            7,
            &["rlease-0".into()],
            Instant::now() + Duration::from_millis(50),
        );
        assert!(gate.is_paused());
        gate.clear_on_lease_release("rlease-0");
        assert!(!gate.is_paused());
        assert!(
            matches!(
                gate.enter_pause(
                    6,
                    &["rlease-0".into()],
                    Instant::now() + Duration::from_millis(50)
                ),
                PauseEnter::Stale
            ),
            "monotonic last_seq must remain intact after clear_on_lease_release"
        );
    }

    #[test]
    fn unload_timeout_desync_never_misreads_delayed_reply_as_zero_retained_vram() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("slow-unload.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut writer = stream.try_clone().unwrap();
            let mut reader = BufReader::new(stream);
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let req: Value = serde_json::from_str(&line).unwrap();
                let cmd = req["cmd"].as_str().unwrap_or_default();
                let reply = match cmd {
                    "hello" => json!({"protocol_version": 2, "ok": true, "embedding_spaces": {}}),
                    "pause" => json!({"protocol_version": 2, "ok": true}),
                    "status" => json!({
                        "protocol_version": 2,
                        "ok": true,
                        "indexing": {"state": "paused"},
                        "gpu": {
                            "supports_gpu": true,
                            "gpu_resident": true,
                            "driver_vram_free_bytes": 12_000 * MIB,
                            "peak_vram_mib": 2048,
                            "resident_vram_mib": 2048,
                            "active_gpu_rpcs": 0,
                            "active_leases": []
                        }
                    }),
                    "unload" => {
                        // Delay past the tight deadline, then send a reply with NO `gpu` field!
                        thread::sleep(Duration::from_millis(350));
                        json!({"protocol_version": 2, "ok": true})
                    }
                    _ => json!({"protocol_version": 2, "ok": false}),
                };
                if writeln!(writer, "{reply}").is_err() {
                    break;
                }
            }
        });

        let cfg = Config {
            socket_path: Some(sock),
            daemon_command: String::new(),
            device: "auto".into(),
            gpu_contention: "wait".into(),
            auto_index: "idle".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let daemon = Daemon::new(cfg, Arc::default());
        // Tight deadline expires during `unload`: side_reclaim_and_query must skip `gpu_status()`
        // and conservatively return `(0, 2048)` instead of reading the delayed `unload` reply as `0`!
        let (released, retained, _) =
            daemon.side_reclaim_and_query(0, Instant::now() + Duration::from_millis(180), 2048);
        assert_eq!(released, 0);
        assert_eq!(retained, 2048);
        server.join().unwrap();

        // When side control fails (socket absent vs unreachable fallback):
        let unreachable_cfg = Config {
            socket_path: Some(dir.path().join("missing.sock")),
            daemon_command: String::new(),
            device: "auto".into(),
            gpu_contention: "wait".into(),
            auto_index: "idle".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let absent_daemon = Daemon::new(unreachable_cfg, Arc::default());
        assert_eq!(
            absent_daemon
                .query_side_retained_vram(Instant::now() + Duration::from_millis(200), 2048),
            0,
            "absent daemon socket reports 0 retained VRAM"
        );
        // Pause gate reports paused cleanly while has_active_resource_lease is false.
        let _ = absent_daemon.pause_gate.enter_pause(
            2,
            &[],
            Instant::now() + Duration::from_millis(50),
        );
        assert!(absent_daemon.is_resource_paused());
        assert!(!absent_daemon.has_active_resource_lease());
    }

    #[test]
    fn release_before_pause_interleaving_never_wedges_pause_gate() {
        let gate = Arc::new(PauseGate::default());
        gate.record_lease_vram(2048);

        // Plugin takes lease `rlease-1` and starts releasing it before an in-flight
        // `plugin.resource_pause` for `rlease-1` arrives on the control thread.
        gate.clear_on_lease_release("rlease-1");
        let entered = gate.enter_pause(
            8,
            &["rlease-1".to_owned()],
            Instant::now() + Duration::from_millis(50),
        );
        assert!(
            matches!(
                entered,
                PauseEnter::AlreadyReleased {
                    fallback_vram_mib: 2048
                }
            ),
            "pause targeting an already-released lease must return AlreadyReleased"
        );
        assert!(
            !gate.is_paused(),
            "release-before-pause interleaving must NEVER leave PauseGate wedged paused"
        );
        assert!(
            !gate.take_scheduler_paused(),
            "already-released pause must not mark scheduler_paused"
        );
        // Monotonic seq still advanced to 8 so stale seq 7 is rejected.
        assert!(matches!(
            gate.enter_pause(
                7,
                &["rlease-2".to_owned()],
                Instant::now() + Duration::from_millis(50)
            ),
            PauseEnter::Stale
        ));
        // A freshly acquired lease `rlease-2` (not in released history) still pauses normally,
        // preserving acquire-vs-pause protection!
        assert!(matches!(
            gate.enter_pause(
                9,
                &["rlease-2".to_owned()],
                Instant::now() + Duration::from_millis(50)
            ),
            PauseEnter::Entered {
                fallback_vram_mib: 2048
            }
        ));
        assert!(gate.is_paused());
        assert!(gate.leave_pause(10));
        assert!(!gate.is_paused());
    }

    #[test]
    fn timed_out_pause_and_wait_quiet_marks_wire_desynced_and_preserves_fallback_vram() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("slow-pause.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            // Connection 1 (bulk): answers hello cleanly, delays `pause` past deadline then
            // writes `{"ok": true}` with NO `gpu` field so a desynced `gpu_status()` would
            // misread it as `Ok(None)` -> 0 MiB if not guarded.
            let mut held_streams = Vec::new();
            if let Ok((stream, _)) = listener.accept() {
                let mut writer = stream.try_clone().unwrap();
                let mut reader = BufReader::new(stream);
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    let req: Value = serde_json::from_str(&line).unwrap();
                    let cmd = req["cmd"].as_str().unwrap_or_default();
                    let reply = match cmd {
                        "hello" => {
                            json!({"protocol_version": 2, "ok": true, "embedding_spaces": {}})
                        }
                        "pause" => {
                            thread::sleep(Duration::from_millis(220));
                            json!({"protocol_version": 2, "ok": true})
                        }
                        _ => json!({"protocol_version": 2, "ok": false}),
                    };
                    if writeln!(writer, "{reply}").is_err() || cmd == "pause" {
                        break;
                    }
                }
                held_streams.push(writer);
            }
            // Connection 2 (side-control fallback): stalls on hello so fallback must stay conservative.
            if let Ok((stalled, _)) = listener.accept() {
                held_streams.push(stalled);
            }
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
            drop(held_streams);
        });

        let cfg = Config {
            socket_path: Some(sock.clone()),
            daemon_command: String::new(),
            device: "auto".into(),
            gpu_contention: "wait".into(),
            auto_index: "idle".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let daemon = Daemon::new(cfg, Arc::default());
        daemon.pause_gate.record_lease_vram(2048);
        daemon.pause_gate.record_resident_vram(2048);

        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        // Drive pause_and_wait_quiet_until through `with_bulk` and intentionally return `Ok`
        // to prove BOTH:
        //  1) `wire.is_desynced()` becomes true and `resolve_release_retained_vram` refuses to
        //     read the delayed `{"ok": true}` reply as 0 MiB (returns conservative 2048 MiB).
        //  2) `with_bulk` drops the desynchronized connection instead of caching it in `self.bulk`.
        let retained = daemon
            .with_bulk(&scope, |wire| {
                let err =
                    wire.pause_and_wait_quiet_until(Instant::now() + Duration::from_millis(80));
                assert!(err.is_err(), "delayed pause must time out");
                assert!(
                    wire.is_desynced(),
                    "timed-out pause_and_wait_quiet must mark wire desynchronized"
                );
                // Wait for the delayed `{"ok": true}` reply to arrive on the socket buffer!
                thread::sleep(Duration::from_millis(200));
                assert!(
                    wire.gpu_status().is_err(),
                    "desynced wire must refuse subsequent gpu_status reads"
                );
                Ok(daemon.resolve_release_retained_vram(Some(wire)))
            })
            .unwrap();
        assert_eq!(
            retained, 2048,
            "timed-out pause_and_wait_quiet must fall back to conservative 2048 MiB, never 0"
        );
        assert!(
            daemon.bulk.lock().unwrap().is_none(),
            "desynchronized connection must NOT be returned to self.bulk"
        );
        let _ = done_tx.send(());
        server.join().unwrap();
    }

    #[test]
    fn reading_stored_vectors_stays_within_its_timeout() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("slow.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let (finished, release) = std::sync::mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut writer = stream.try_clone().unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let hello = json!({
                "protocol_version": 2, "ok": true, "embedding_spaces": {},
                "capabilities": ["weighted_mix", "list_spaces"]
            });
            writeln!(writer, "{hello}").unwrap();
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.contains("vectors"), "{line}");
            // The reply never comes.
            let _ = release.recv_timeout(Duration::from_secs(20));
        });
        let config = Config {
            socket_path: Some(sock),
            daemon_command: String::new(),
            device: "cpu".into(),
            gpu_contention: "wait".into(),
            auto_index: "off".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let daemon = Daemon::new(config, Arc::default());
        let scope = Scope {
            cancel: &CancelToken::default(),
            superseded: None,
        };
        let mix = SpaceMix::single(&Space {
            id: "vision".into(),
            dim: 2,
        });
        let path = SearchPath {
            path: "/photos/a.png".into(),
            root: Some("/photos".into()),
        };
        let started = Instant::now();
        let timeout = Duration::from_millis(200);
        let result = daemon.stored_vectors(&scope, "vision", &[&path], 1, &mix, timeout);
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(10));
        drop(finished);
        server.join().unwrap();
    }

    #[test]
    fn stored_vectors_follow_the_generations_of_the_index() {
        use std::os::unix::net::UnixListener;

        const BUSY: &str = "busy";
        /// A reply to `vectors`: its files, cursor and generation.
        type Page = (&'static [&'static str], Option<f64>, u64);
        let pages: [std::result::Result<Page, &str>; 8] = [
            Ok((&["/a.png"], Some(100.0), 1)),
            // Another generation brings a new file, and the read that tells
            // what else changed fails once.
            Ok((&["/b.png"], Some(20.0), 2)),
            Err(BUSY),
            Ok((&[], Some(20.0), 2)),
            Ok((&["/b.png"], Some(20.0), 2)),
            // An emptied index has no cursor, and starts over below the last.
            Ok((&[], None, 3)),
            Ok((&[], None, 3)),
            Ok((&["/a.png"], Some(5.0), 3)),
        ];
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("index.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut writer = stream.try_clone().unwrap();
            let mut lines = BufReader::new(stream).lines();
            lines.next().unwrap().unwrap();
            let hello = json!({"protocol_version": 2, "ok": true, "embedding_spaces": {}});
            writeln!(writer, "{hello}").unwrap();
            let mut asked = Vec::new();
            for (page, line) in pages.into_iter().zip(lines) {
                let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
                asked.push(request["since"].as_f64());
                let (files, cursor, generation) = match page {
                    Ok(page) => page,
                    Err(code) => {
                        let error = json!({"code": code, "message": "Try again"});
                        let reply = json!({"protocol_version": 2, "ok": false, "error": error});
                        writeln!(writer, "{reply}").unwrap();
                        continue;
                    }
                };
                let items: Vec<_> = files
                    .iter()
                    .enumerate()
                    .map(|(offset, path)| {
                        json!({
                            "path": path, "status": "ok", "modality": "image",
                            "space_id": "vision", "dim": 1, "stream_id": "s0",
                            "vector_offset": offset
                        })
                    })
                    .collect();
                let bytes = 4 * files.len();
                let stream = json!({
                    "stream_id": "s0", "modality": "image", "space_id": "vision", "dim": 1,
                    "count": files.len(), "dtype": "float32", "endianness": "little",
                    "byte_offset": 0, "byte_length": bytes
                });
                let streams = if files.is_empty() {
                    vec![]
                } else {
                    vec![stream]
                };
                let header = json!({
                    "protocol_version": 2, "ok": true, "layout_space_id": "vision", "dim": 1,
                    "cursor": cursor, "generation": generation, "items": items,
                    "binary_streams": streams, "total_binary_bytes": bytes
                });
                writeln!(writer, "{header}").unwrap();
                writer
                    .write_all(&1.0f32.to_le_bytes().repeat(files.len()))
                    .unwrap();
            }
            asked
        });
        let config = Config {
            socket_path: Some(sock),
            daemon_command: String::new(),
            device: "cpu".into(),
            gpu_contention: "wait".into(),
            auto_index: "off".into(),
            roots: Vec::new(),
            batch_time: Duration::from_secs(2),
            yield_timeout: Duration::from_secs(5),
        };
        let daemon = Daemon::new(config, Arc::default());
        let scope = Scope {
            cancel: &CancelToken::default(),
            superseded: None,
        };
        let mix = SpaceMix::single(&Space {
            id: "vision".into(),
            dim: 1,
        });
        let files = ["/a.png", "/b.png"].map(|path| SearchPath {
            path: path.into(),
            root: None,
        });
        let read = |count: usize, revision: u64| {
            let paths: Vec<_> = files[..count].iter().collect();
            let timeout = Duration::from_secs(5);
            let found = daemon.stored_vectors(&scope, "vision", &paths, revision, &mix, timeout);
            let mut found: Vec<_> = found.ok()?.into_keys().collect();
            found.sort();
            Some(found)
        };
        assert_eq!(read(1, 1).unwrap(), ["/a.png"]);
        assert_eq!(read(2, 1), None);
        assert_eq!(read(2, 1).unwrap(), ["/b.png"]);
        assert_eq!(read(2, 2), Some(vec![]));
        assert_eq!(read(2, 3).unwrap(), ["/a.png"]);
        let asked = server.join().unwrap();
        let (old, new) = (Some(100.0), Some(20.0));
        assert_eq!(asked, [None, None, old, old, None, new, None, None]);
    }
}
