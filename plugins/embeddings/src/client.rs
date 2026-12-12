//! Cancellable media-index connections and v2 binary vector framing.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::{fs::MetadataExt, net::UnixStream, process::CommandExt};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use spatial_plugin_protocol::{PluginActivityNotice, TaskProgressDetail};
use spatial_sdk::{CancelToken, PluginContext};

use crate::store::{lock_cancellable, SearchPath, Space, Vector};
use crate::Config;

const MAX_REQUEST: usize = 16 * 1024 * 1024;
const MAX_HEADER: usize = 256 * 1024 * 1024;
const POLL: Duration = Duration::from_millis(40);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
const ROOT_RPC_TIMEOUT: Duration = Duration::from_secs(25);
const INDEX_RPC_TIMEOUT: Duration = Duration::from_secs(90);
const CONTROL_RPC_TIMEOUT: Duration = Duration::from_secs(3);
const PAUSE_QUIET_TIMEOUT: Duration = Duration::from_secs(5);
const WATCHDOG_IDLE_TIMEOUT: Duration = Duration::from_secs(6);
const QUERY_TIMEOUT: Duration = Duration::from_secs(10);
const TEXT_TIMEOUT: Duration = Duration::from_secs(30);
const TEXT_CACHE_CAPACITY: usize = 32;
const NATIVE_HIT_LIMIT: usize = 1000;
const NATIVE_CACHE_CAPACITY: usize = 4;
const TEXT_SCORE_CACHE_CAPACITY: usize = 4;
const NATIVE_ERROR_TTL: Duration = Duration::from_secs(3);
const EXPLICIT_PATH_LIMIT: usize = 128;
pub(crate) const HYBRID_SEMANTIC_WEIGHT: f32 = 0.85;
const MIB: u64 = 1024 * 1024;
const DAEMON_GPU_HEADROOM_MIB: u64 = 2048;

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
    active_leases: Vec<Value>,
}

impl GpuStatus {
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

pub(crate) struct Daemon {
    config: Config,
    pub gpu: Arc<GpuGate>,
    bulk: Mutex<Option<Connection>>,
    query: Mutex<QueryConnection>,
    startup: Mutex<Startup>,
    watchdog: Arc<BorrowWatchdog>,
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
    cache: HashMap<String, Arc<Vector>>,
    native: VecDeque<NativeSearchCache>,
    text_scores: VecDeque<(TextScoreKey, Arc<TextScores>)>,
}

impl QueryConnection {
    fn refresh(&mut self, connection: &mut Connection) {
        if std::mem::take(&mut connection.fresh) {
            self.cache.clear();
            self.native.retain(|cache| cache.expires.is_some());
            self.text_scores.clear();
        }
    }
}

#[derive(PartialEq, Eq)]
struct TextScoreKey {
    prompts: Vec<String>,
    roots: BTreeSet<String>,
    explicit_paths: BTreeSet<String>,
    revision: u64,
}

struct NativeSearchCache {
    text: String,
    paths: Vec<SearchPath>,
    revision: u64,
    result: std::result::Result<Arc<NativeSearch>, String>,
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
}

#[derive(Debug)]
pub(crate) struct Unavailable(String);

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unavailable {}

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
        }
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
                if result.is_ok() || result.as_ref().is_err_and(can_reuse_connection) {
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
        if result.is_ok() || result.as_ref().is_err_and(can_reuse_connection) {
            *slot = Some(connection);
        }
        result
    }

    pub fn text(
        &self,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        texts: &[String],
    ) -> Result<Vec<Arc<Vector>>> {
        let mut query = lock_cancellable(&self.query, || scope.check())?;
        let mut connection = match self.connection(&mut query.connection, scope) {
            Ok(connection) => connection,
            Err(error) => {
                scope.check()?;
                return texts
                    .iter()
                    .map(|text| query.cache.get(text).cloned())
                    .collect::<Option<Vec<_>>>()
                    .ok_or(error);
            }
        };
        query.refresh(&mut connection);
        let mut missing: Vec<String> = Vec::new();
        for text in texts {
            if !query.cache.contains_key(text) && !missing.contains(text) {
                missing.push(text.clone());
            }
        }
        let result = if missing.is_empty() {
            Ok(Vec::new())
        } else {
            let mut wire = connection.wire(scope);
            self.inference(&mut wire, ctx, missing.len(), true, |wire, device| {
                wire.with_timeout(TEXT_TIMEOUT, |wire| wire.embed_text(&missing, device))
            })
        };
        if result.is_ok() || result.as_ref().is_err_and(can_reuse_connection) {
            query.connection = Some(connection);
        }
        let new = result?;
        scope.check()?;
        let fresh: HashMap<_, _> = missing.into_iter().zip(new).collect();
        let output = texts
            .iter()
            .map(|text| Arc::clone(fresh.get(text).unwrap_or_else(|| &query.cache[text])))
            .collect();
        if query.cache.len() + fresh.len() > TEXT_CACHE_CAPACITY {
            query.cache.clear();
        }
        query.cache.extend(fresh);
        Ok(output)
    }

    pub fn score_texts(
        &self,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        texts: &[String],
        paths: &[&SearchPath],
        revision: u64,
    ) -> Result<Option<Arc<TextScores>>> {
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
        let mut query = lock_cancellable(&self.query, || scope.check())?;
        let mut connection = self.connection(&mut query.connection, scope)?;
        query.refresh(&mut connection);
        if let Some(scores) = query
            .text_scores
            .iter()
            .find_map(|(cached_key, scores)| (cached_key == &key).then(|| Arc::clone(scores)))
        {
            query.connection = Some(connection);
            scope.check()?;
            return Ok(Some(scores));
        }
        let result = self.score_texts_with_wire(&mut connection.wire(scope), ctx, &key);
        if result.is_ok() || result.as_ref().is_err_and(can_reuse_connection) {
            query.connection = Some(connection);
        }
        let Some(scores) = result? else {
            return Ok(None);
        };
        scope.check()?;
        let scores = Arc::new(scores);
        if query.text_scores.len() == TEXT_SCORE_CACHE_CAPACITY {
            query.text_scores.pop_front();
        }
        query.text_scores.push_back((key, Arc::clone(&scores)));
        Ok(Some(scores))
    }

    fn score_texts_with_wire(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        key: &TextScoreKey,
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
                wire.with_timeout(TEXT_TIMEOUT, |wire| {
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

    pub fn search(
        &self,
        ctx: &PluginContext,
        scope: &Scope<'_>,
        text: &str,
        paths: &[SearchPath],
        revision: u64,
    ) -> Result<Arc<NativeSearch>> {
        let mut query = lock_cancellable(&self.query, || scope.check())?;
        let now = Instant::now();
        query
            .native
            .retain(|cache| cache.expires.is_none_or(|due| now < due));
        if let Some(cache) = query
            .native
            .iter()
            .find(|cache| cache.text == text && cache.revision == revision && cache.paths == paths)
        {
            return cache.result.clone().map_err(anyhow::Error::msg);
        }
        let mut native = NativeSearch::default();
        let attempt = match self.connection(&mut query.connection, scope) {
            Ok(mut connection) => {
                query.refresh(&mut connection);
                let result = connection.wire(scope).with_timeout(QUERY_TIMEOUT, |wire| {
                    self.search_with_wire(wire, ctx, text, paths, &mut native)
                });
                if result.is_ok() || result.as_ref().is_err_and(can_reuse_connection) {
                    query.connection = Some(connection);
                }
                result
            }
            Err(error) => Err(error),
        };
        scope.check()?;
        let expires = attempt.is_err().then(|| Instant::now() + NATIVE_ERROR_TTL);
        let result = match attempt {
            Ok(()) => Ok(Arc::new(native)),
            Err(error) if native.is_available() => {
                native.warning = Some(format!("{error:#}"));
                Ok(Arc::new(native))
            }
            Err(error) => Err(format!("{error:#}")),
        };
        if query.native.len() == NATIVE_CACHE_CAPACITY {
            query.native.pop_front();
        }
        query.native.push_back(NativeSearchCache {
            text: text.to_owned(),
            paths: paths.to_vec(),
            revision,
            result: result.clone(),
            expires,
        });
        result.map_err(anyhow::Error::msg)
    }

    fn search_with_wire(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        text: &str,
        paths: &[SearchPath],
        result: &mut NativeSearch,
    ) -> Result<()> {
        let roots: BTreeSet<_> = paths
            .iter()
            .filter_map(|path| path.root.as_deref())
            .collect();
        if !roots.is_empty() && wire.connection.root_search {
            let roots: Vec<_> = roots.into_iter().collect();
            let response = self.inference(wire, ctx, 1, true, |wire, device| {
                wire.search_roots(text, &roots, device)
            });
            if let Some(hits) = wire.search_response(response, false)? {
                result.roots.extend(roots.into_iter().map(str::to_owned));
                result.add(hits, 1.0, false);
            }
        }
        if !wire.is_v2() || !wire.connection.path_search {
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

    /// Acquires a persistent background GPU borrow and verifies the daemon can
    /// run GPU inference for a continuous `wait=false` indexing job.
    pub fn prepare_background_gpu(
        &self,
        wire: &mut Wire<'_, '_>,
        ctx: &PluginContext,
        progress: Option<(u64, u64)>,
        telemetry: Option<&RunTelemetry>,
    ) -> Result<()> {
        let explicit_gpu = self.config.device == "gpu";
        let status = wire.gpu_status()?;
        if let Some(reason) = status.as_ref().and_then(GpuStatus::gpu_blocker) {
            self.gpu.release_background_borrow(ctx);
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
            return Err(
                Unavailable("Set a media-index socket path or XDG_RUNTIME_DIR".into()).into(),
            );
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
                if !self.config.daemon_command.is_empty()
                    && matches!(
                        error.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                    )
                {
                    if let Err(error) = startup.start(&self.config.daemon_command, path) {
                        startup.message = Some(format!("Could not start media-index: {error:#}"));
                    } else {
                        startup.message = Some("Waiting for media-index to start".into());
                    }
                } else {
                    startup.message = Some(format!(
                        "Waiting for media-index at {}: {error}",
                        path.display()
                    ));
                }
                return Err(Unavailable(startup.message.clone().unwrap()).into());
            }
        };
        let mut connection = Connection::negotiate(socket, scope)?;
        connection.identity.socket = socket_id;
        self.startup.lock().unwrap().message = None;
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
    let mut command = Command::new(program);
    let media_index = Path::new(program)
        .file_name()
        .is_some_and(|name| name == "media-index");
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
        socket.set_read_timeout(Some(POLL))?;
        socket.set_write_timeout(Some(POLL))?;
        let mut connection = Self {
            socket: BufReader::new(socket),
            identity: DaemonIdentity::default(),
            fresh: true,
            root_search: true,
            path_search: true,
            incremental_vectors: true,
        };
        let mut wire = connection.wire(scope);
        let header = wire.with_timeout(QUERY_TIMEOUT, |wire| {
            wire.request(json!({"cmd": "hello", "client": "spatial-renderer", "protocol_version": 2, "pool": "mean"}))
        })?;
        match header.status() {
            Ok(2) => {
                #[derive(Deserialize)]
                struct Hello {
                    embedding_spaces: BTreeMap<String, AdvertisedSpace>,
                    daemon_id: Option<String>,
                    model_id: Option<String>,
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

    fn request(&mut self, request: Value) -> Result<Header> {
        let mut bytes = serde_json::to_vec(&request)?;
        ensure!(
            bytes.len() < MAX_REQUEST,
            "media-index request exceeds 16 MiB"
        );
        bytes.push(b'\n');
        let mut pending = bytes.as_slice();
        while !pending.is_empty() {
            self.check()?;
            match self.connection.socket.get_mut().write(pending) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "media-index socket closed during write",
                    )
                    .into())
                }
                Ok(count) => pending = &pending[count..],
                Err(error) if retry(&error) => {}
                Err(error) => return Err(error).context("write media-index request"),
            }
        }
        let mut line = Vec::new();
        loop {
            self.check()?;
            let available = match self.connection.socket.fill_buf() {
                Ok([]) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "media-index closed before sending a response",
                    )
                    .into())
                }
                Ok(bytes) => bytes,
                Err(error) if retry(&error) => continue,
                Err(error) => return Err(error).context("read media-index response"),
            };
            let newline = available.iter().position(|&byte| byte == b'\n');
            let count = newline.map_or(available.len(), |index| index + 1);
            ensure!(
                line.len() + count <= MAX_HEADER + 1,
                "media-index response header exceeds 256 MiB"
            );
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
            self.check()?;
            match self.connection.socket.read(bytes) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "Truncated media-index binary payload",
                    )
                    .into())
                }
                Ok(count) => bytes = &mut bytes[count..],
                Err(error) if retry(&error) => {}
                Err(error) => return Err(error).context("read media-index binary payload"),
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
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut control_wire = Wire {
            connection: self.connection,
            scope: &scope,
            deadline: Instant::now() + CONTROL_RPC_TIMEOUT,
        };
        let header = control_wire.request(json!({"cmd": "pause"}))?;
        header.status()?;
        // Wait up to PAUSE_QUIET_TIMEOUT for an in-flight GPU batch to finish
        // draining; bounded so a wedged or dead daemon cannot trap the viewer
        // at the 256 MiB VRAM cap indefinitely.
        let quiet_deadline = Instant::now() + PAUSE_QUIET_TIMEOUT;
        while Instant::now() < quiet_deadline {
            control_wire.deadline = quiet_deadline.min(Instant::now() + CONTROL_RPC_TIMEOUT);
            let Ok(status_hdr) = control_wire.request(json!({"cmd": "status"})) else {
                break;
            };
            if status_hdr.status().is_err() {
                break;
            }
            let Ok(val) = status_hdr.decode::<Value>() else {
                break;
            };
            let active_gpu = val["gpu"]["active_gpu_rpcs"].as_u64().unwrap_or(0);
            let running = val["indexing"]["state"].as_str() == Some("running");
            if active_gpu == 0 && !running {
                break;
            }
            let rem = quiet_deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            thread::sleep(rem.min(Duration::from_millis(80)));
        }
        Ok(())
    }

    pub fn resume_indexing_background(&mut self) -> Result<BackgroundIndexStart> {
        let header = self.with_timeout(ROOT_RPC_TIMEOUT, |wire| {
            wire.request(json!({"cmd": "resume", "wait": false}))
        })?;
        header.status()?;
        header.decode()
    }

    fn search_roots(
        &mut self,
        query: &str,
        roots: &[&str],
        device: &str,
    ) -> Result<Vec<SearchHit>> {
        self.search_hits(json!({
            "cmd": "search", "mode": "hybrid", "query": query, "roots": roots,
            "limit": NATIVE_HIT_LIMIT, "pool": "mean", "device": device
        }))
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
    }

    fn search_hits(&mut self, request: Value) -> Result<Vec<SearchHit>> {
        #[derive(Deserialize)]
        struct Response {
            hits: Vec<SearchHit>,
        }
        let header = self.request(request)?;
        header.status()?;
        Ok(header.decode::<Response>()?.hits)
    }

    fn search_response(
        &mut self,
        response: Result<Vec<SearchHit>>,
        path_search: bool,
    ) -> Result<Option<Vec<SearchHit>>> {
        match response {
            Ok(hits) => Ok(Some(hits)),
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
        Ok(self.vectors_since(root, None)?.rows)
    }

    pub fn vectors_since(&mut self, root: &str, since: Option<f64>) -> Result<VectorPage> {
        let effective_since = since.filter(|_| self.connection.incremental_vectors);
        self.with_timeout(REQUEST_TIMEOUT, |wire| {
            match wire.vectors_for_since(&[root], effective_since) {
                Ok(page) => Ok(page),
                Err(error)
                    if effective_since.is_some()
                        && error.downcast_ref::<RemoteError>().is_some_and(|remote| {
                            matches!(remote.code.as_str(), "invalid_request" | "unknown_command")
                        }) =>
                {
                    wire.connection.incremental_vectors = false;
                    wire.vectors_for_since(&[root], None)
                }
                Err(error) => Err(error),
            }
        })
    }

    fn vectors_for(&mut self, roots: &[&str]) -> Result<Rows> {
        Ok(self.vectors_for_since(roots, None)?.rows)
    }

    fn vectors_for_since(&mut self, roots: &[&str], since: Option<f64>) -> Result<VectorPage> {
        let mut request = json!({"cmd": "vectors", "roots": roots, "pool": "mean"});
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

    fn embed_text(&mut self, texts: &[String], device: &str) -> Result<Vec<Arc<Vector>>> {
        let header = self.request(
            json!({"cmd": "embed_text", "texts": texts, "pool": "mean", "device": device}),
        )?;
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

pub(crate) fn is_retryable(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.is::<Unavailable>()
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
        };
        let cancel = CancelToken::default();
        let scope = Scope {
            cancel: &cancel,
            superseded: None,
        };
        let mut wire = connection.wire(&scope);
        let first = wire.vectors_since("/root", None).unwrap();
        assert_eq!(first.cursor, Some(100.5));
        assert_eq!(first.generation, Some(7));
        assert!(!first.incremental);

        // Second call attempts `since`, receives `invalid_request`, and falls back to full.
        let fallback = wire.vectors_since("/root", Some(100.5)).unwrap();
        assert!(!fallback.incremental);
        assert!(!wire.connection.incremental_vectors);
    }
}
