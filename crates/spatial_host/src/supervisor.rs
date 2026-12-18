//! Owns plugin lifecycles and routes framed RPC across process boundaries.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{anyhow, bail, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use spatial_api::{
    ActionJobState, ActionJobStatus, ControlPanel, ControlValues, PluginLogsResponse,
    PluginPreviewRequest, PluginPreviewResponse, PluginStatus, PluginsListResponse,
    CAPABILITY_REACTIVE_SESSIONS_V1, CAPABILITY_RESOURCE_SCHEDULER_V1,
};
use spatial_plugin_protocol::content::{methods::*, ActionUpdate};
use spatial_plugin_protocol::{
    valid_channel_name, CancelParams, CatalogSnapshotParams, ChannelEventParams,
    ChannelPublishParams, ChannelPublishResult, ContentStamp, EnsureLocalSourceParams, FrameKind,
    HostUnprojectParams, HttpMethod, MemoryReservation, PluginActivityNotice,
    PluginConfigPanelParams, PluginConfigureParams, PluginHealthResult, PluginHelloParams,
    PluginHelloResult, PluginsConfig, PluginsLockfile, ReactivePanelUpdateParams,
    ResourceAcquireParams, ResourcePauseResult, ResourceQueryParams, ResourceReclaimResult,
    ResourceReleaseParams, ResourceRenewParams, ResourceUpdateParams, RpcError, RpcId, RpcMessage,
    RpcNotification, RpcRequest, RpcResponse, SessionPointsRemoveParams, SessionPointsUpsertParams,
    SourceIngestParams, SourceItemsBatchParams, PLUGIN_CAPABILITY_CONFIG_PANEL,
    PLUGIN_CAPABILITY_RESOURCE_PAUSE, PLUGIN_CAPABILITY_RESOURCE_RECLAIM, PROTOCOL_VERSION,
};

use crate::catalog::{approved_path, Attachments};
use crate::registry::{MissedHealth, Registry};
use crate::resources::{
    AcquireCaller, AcquireOutcome, BrokerAction, HOST_SCHEDULER_ACTIVITY_ID,
    RECLAIM_TIMEOUT_COOLDOWN,
};
use crate::scheduler::Scheduler;
use crate::session::CatalogReader;
use crate::transport::{self, Event as TransportEvent, Packet, Process};
use crate::viewer_modules::ViewerModuleCache;
use crate::wake::Wake;

pub use crate::registry::{Plugin, PluginChange};
pub use crate::transport::tcp_authenticate;

const GRACE: Duration = Duration::from_secs(5);
const RESTART_DELAY: Duration = Duration::from_millis(250);
const HEALTH_INTERVAL: Duration = Duration::from_secs(15);
const CRASH_WINDOW: Duration = Duration::from_secs(60);
/// A worker that keeps starting slowly gets up to this many times the
/// configured startup timeout.
const MAX_STARTUP_GROWTH: u32 = 16;
/// A worker whose start-up runs out of the longest start-up time this many
/// times since it was last ready is not responding: it waits for the user to
/// restart, re-enable or update it.
const MAX_CAPPED_STARTS: u32 = 3;
/// A live worker that misses this many health checks in a row is shown as not
/// responding until it answers one.
const MAX_MISSED_CHECKS: u32 = 3;
/// A worker restarted this many times in a row because it did not answer the
/// cancellation of a timed-out or abandoned call, without answering a call in
/// between, is not responding: it waits for the user to restart, re-enable or
/// update it.
const MAX_HUNG_RESTARTS: u32 = 3;
const MAX_LOG_LINES: usize = 500;
const MAX_FILE_BYTES: usize = 16 * 1024 * 1024;
const MAX_QUEUED_CALLS: usize = 128;
const MAX_IN_FLIGHT: usize = 64;
const MAX_OUTBOUND_PACKETS: usize = 256;
const MAX_CHANNEL_PAYLOAD_BYTES: usize = 64 * 1024;
const CHANNEL_RATE_LIMIT_PER_SEC: usize = 64;
const CHANNEL_BOUNCE_LIMIT: usize = 16;
const CHANNEL_BOUNCE_WINDOW: Duration = Duration::from_millis(500);

/// How the supervisor runs plugin workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupervisorOptions {
    /// How long a new worker may take to connect, greet the host and apply
    /// its settings.
    pub startup_timeout: Duration,
}

impl Default for SupervisorOptions {
    fn default() -> Self {
        Self {
            startup_timeout: GRACE,
        }
    }
}

pub type SourceReadRoots = Arc<RwLock<BTreeMap<String, Vec<PathBuf>>>>;

#[derive(Debug, Clone)]
pub struct ReadGrant {
    pub item_id: u64,
    pub repr_index: usize,
    pub path: PathBuf,
    pub mime: String,
    pub stamp: Option<ContentStamp>,
    pub roots: Arc<Vec<PathBuf>>,
    pub source_roots: Option<(SourceReadRoots, String)>,
}

#[derive(Debug, Deserialize)]
struct ReadItemParams {
    item_id: u64,
    repr_index: usize,
    max_bytes: Option<usize>,
}

fn read_grant(grant: &ReadGrant, limit: Option<usize>) -> Result<Vec<u8>> {
    let mut file = {
        let source = grant
            .source_roots
            .as_ref()
            .and_then(|(roots, owner)| Some((roots.read().ok()?, owner)));
        let path = approved_path(&grant.path, &grant.roots)
            .or_else(|| {
                let (roots, owner) = source.as_ref()?;
                approved_path(&grant.path, roots.get(*owner)?)
            })
            .context("access denied")?;
        transport::open_approved(&path)?
    };
    let metadata = file.metadata()?;
    let limit = limit.unwrap_or(MAX_FILE_BYTES).min(MAX_FILE_BYTES);
    if !metadata.is_file() || metadata.len() > limit as u64 {
        bail!("access denied")
    }
    // Stamped from the open handle, so this is the file that is read.
    let opened = spatial_sdk::stamp_of(&file)?;
    if let Some(expected @ ContentStamp::File { .. }) = &grant.stamp {
        if opened != *expected {
            bail!("access denied")
        }
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    (&mut file).take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit || spatial_sdk::stamp_of(&file)? != opened {
        bail!("access denied");
    }
    Ok(bytes)
}

#[derive(Debug, Clone)]
pub enum Event {
    Activity {
        plugin_id: String,
        generation: u64,
        notice: PluginActivityNotice,
    },
    Source {
        plugin_id: String,
        generation: u64,
        batch: SourceItemsBatchParams,
        reservation: Option<Arc<MemoryReservation>>,
    },
    Restarted {
        plugin_id: String,
        generation: u64,
    },
}

#[derive(Debug, Clone)]
pub enum Failure {
    Crashed {
        attributed: bool,
        reason: String,
    },
    Unavailable(String),
    NotEnabled(String),
    Rejected(String),
    Protocol {
        code: i64,
        message: String,
    },
    MethodNotFound(String),
    /// The plugin's reply would exceed the frame size limit.
    ResponseTooLarge(String),
    TimedOut,
    Cancelled,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Crashed { reason, .. }
            | Self::Unavailable(reason)
            | Self::NotEnabled(reason)
            | Self::Rejected(reason)
            | Self::Protocol {
                message: reason, ..
            }
            | Self::MethodNotFound(reason)
            | Self::ResponseTooLarge(reason) => f.write_str(reason),
            Self::TimedOut => f.write_str("Plugin request timed out"),
            Self::Cancelled => f.write_str("Plugin request cancelled"),
        }
    }
}

impl std::error::Error for Failure {}

type CallResult = std::result::Result<Value, Failure>;

pub struct PendingCall {
    pub id: u64,
    plugin: String,
    rx: Receiver<CallResult>,
    tx: SyncSender<Command>,
    settled: bool,
    abandoned: Arc<std::sync::atomic::AtomicBool>,
}

impl PendingCall {
    #[cfg(test)]
    pub(crate) fn mock_settled() -> Self {
        let (tx, _cmd_rx) = mpsc::sync_channel(1);
        let (_res_tx, rx) = mpsc::channel();
        Self {
            id: 0,
            plugin: String::new(),
            rx,
            tx,
            settled: true,
            abandoned: Arc::default(),
        }
    }

    pub fn try_result<T: DeserializeOwned>(&mut self) -> Option<std::result::Result<T, Failure>> {
        let result = match self.rx.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                Err(Failure::Unavailable("Supervisor stopped".into()))
            }
        };
        self.settled = true;
        Some(result.and_then(decode))
    }

    pub fn wait<T: DeserializeOwned>(mut self, timeout: Duration) -> Result<T> {
        let result = self.rx.recv_timeout(timeout).map_err(|error| match error {
            RecvTimeoutError::Timeout => Failure::TimedOut,
            RecvTimeoutError::Disconnected => Failure::Unavailable("Supervisor stopped".into()),
        })?;
        self.settled = true;
        Ok(decode(result?)?)
    }
}

impl Drop for PendingCall {
    fn drop(&mut self) {
        if !self.settled {
            self.abandoned.store(true, Ordering::Release);
            let _ = self
                .tx
                .try_send(Command::Cancel(self.plugin.clone(), self.id));
        }
    }
}

fn decode<T: DeserializeOwned>(value: Value) -> std::result::Result<T, Failure> {
    serde_json::from_value(value).map_err(|error| Failure::Rejected(error.to_string()))
}

#[derive(Clone)]
pub struct Supervisor {
    handle: Arc<Handle>,
}

struct Handle {
    tx: SyncSender<Command>,
    ids: AtomicU64,
    plugins_rev: Arc<AtomicU64>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        let _ = self.tx.send(Command::Stop);
    }
}

enum Admin {
    List,
    Preview(PluginPreviewRequest, Option<PluginsLockfile>),
    Reconcile(PluginsLockfile, bool, BTreeSet<String>),
    Enable(String, bool, bool),
    Restart(String),
    Config(String, ControlValues),
    Logs(String),
    Apply(PluginChange),
}

/// Result of atomically validating live settings, publishing a lockfile, and
/// activating a [`PluginChange`] on the supervisor's admin thread.
pub enum PublishOutcome {
    Applied {
        plugins: PluginsListResponse,
        publication: crate::pkgmgr::lockfile::Publication,
    },
    ConfigChanged(PluginsConfig),
}

type CommitLock = Box<
    dyn FnOnce() -> Result<(crate::pkgmgr::lockfile::Publication, bool, BTreeSet<String>)> + Send,
>;

enum Command {
    Stop,
    Discovery(mpsc::Sender<crate::discovery::Providers>),
    Plugins(mpsc::Sender<Vec<Plugin>>),
    PluginsWithRev(mpsc::Sender<(u64, Vec<Plugin>)>),
    HttpRoute(HttpMethod, String, mpsc::Sender<Option<String>>),
    AttachCatalog(CatalogReader),
    AttachScheduler(Scheduler),
    AttachViewerCache(Arc<ViewerModuleCache>),
    DrainBroker,
    Bundled(mpsc::Sender<Vec<Plugin>>),
    Subscribe(u64, SyncSender<Event>, Wake),
    Unsubscribe(u64),
    Admin(Admin, mpsc::Sender<Result<Value>>),
    PublishChange(
        PluginChange,
        CommitLock,
        mpsc::Sender<Result<PublishOutcome>>,
    ),
    Call(String, Call),
    Notify(String, String, Value),
    HostRpcReady(String, u64, RpcResponse),
    ViewerPresence(u64, bool),
    YieldAck(u64, String, u64, u64),
    Cancel(String, u64),
    ListenSource(String, u64, u64),
    UnlistenSource(u64),
    ListenAction(String, ActionListener),
    UnlistenAction(String),
    ViewControls(String, Vec<String>),
    Credit(String, u64),
    Io(String, u64, TransportEvent),
    ReadReady(String, u64, u64, RpcId, String, Result<Vec<u8>>),
    CatalogReady(String, u64, RpcResponse),
}

pub(crate) struct ActionWatch {
    supervisor: Supervisor,
    job_id: String,
    wake: Receiver<()>,
    latest: Arc<Mutex<Option<ActionJobState>>>,
}

struct ActionListener {
    plugin_id: String,
    wake: SyncSender<()>,
    latest: Arc<Mutex<Option<ActionJobState>>>,
}

impl ActionWatch {
    pub(crate) fn recv(&self, deadline: Instant) -> Option<ActionJobState> {
        loop {
            self.wake
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .ok()?;
            if let Some(state) = self.latest.lock().expect("action update").take() {
                return Some(state);
            }
        }
    }
}

impl Drop for ActionWatch {
    fn drop(&mut self) {
        let _ = self
            .supervisor
            .send(Command::UnlistenAction(self.job_id.clone()));
    }
}

struct Call {
    id: u64,
    method: String,
    params: Value,
    attachments: Attachments,
    grants: Vec<ReadGrant>,
    timeout: Duration,
    reply: Reply,
    abandoned: Arc<std::sync::atomic::AtomicBool>,
}

enum Reply {
    User(mpsc::Sender<CallResult>, Option<Wake>),
    Hello,
    Configure,
    ConfigPanel { config_rev: u64 },
    Health,
    ResourceReclaim { worker_gen: u64, gpu_index: u16 },
    ResourcePause { worker_gen: u64, seq: u64 },
}

struct InFlight {
    reply: Reply,
    method: String,
    grants: Vec<ReadGrant>,
    deadline: Instant,
    cancelled: bool,
    abandoned: Arc<std::sync::atomic::AtomicBool>,
}

struct Worker {
    next_start: Instant,
    crashes: VecDeque<Instant>,
    /// The time the next start may take: the configured timeout, grown after
    /// each start that ran out of it.
    startup_timeout: Duration,
    /// Starts that ran out of the longest start-up time since the worker was
    /// last ready.
    capped_starts: u32,
    /// Restarts because the worker did not answer a cancellation, since it last
    /// answered a call.
    hung_restarts: u32,
    active: Option<Active>,
    waiting: VecDeque<Call>,
    logs: VecDeque<String>,
}

impl Worker {
    /// The worker kept hanging and is stopped until the user retries it.
    fn not_responding(&self) -> bool {
        self.capped_starts >= MAX_CAPPED_STARTS || self.hung_restarts >= MAX_HUNG_RESTARTS
    }

    fn not_responding_reason(&self) -> String {
        if self.hung_restarts >= MAX_HUNG_RESTARTS {
            return format!(
                "Not responding: did not answer a cancellation, {} times",
                self.hung_restarts
            );
        }
        format!(
            "Not responding: did not start within {:?}, {} times",
            self.startup_timeout, self.capped_starts
        )
    }

    /// The user restarted, re-enabled or updated the plugin: give a worker
    /// that stopped responding another go.
    fn retry(&mut self) {
        self.capped_starts = 0;
        self.hung_restarts = 0;
    }
}

struct Active {
    process: Process,
    writer: Option<SyncSender<Packet>>,
    outbound_packets: VecDeque<Packet>,
    capabilities: BTreeSet<String>,
    ready: bool,
    configured_rev: Option<u64>,
    in_flight_config_rev: Option<u64>,
    deadline: Instant,
    next_check: Instant,
    /// Health checks missed in a row since the worker last answered one.
    missed_checks: u32,
    /// The latest missed health checks, so that a late answer to one counts.
    /// The last `MAX_MISSED_CHECKS` are enough: a late answer to an older one
    /// comes after those, or the worker is still busy with it.
    missed_requests: VecDeque<u64>,
    in_flight: BTreeMap<u64, InFlight>,
    reads: usize,
    catalog_reads: usize,
}

struct SourceListener {
    plugin_id: String,
    session: u64,
    last_seq: Option<u64>,
    generation: Option<u64>,
    credits: u32,
    pending_credits: u32,
    queued: VecDeque<Event>,
}

struct YieldWait {
    request: u64,
    remaining: BTreeSet<u64>,
}

impl YieldWait {
    fn acknowledge(&mut self, viewer: u64, request: u64) {
        if request == self.request {
            self.remaining.remove(&viewer);
        }
    }
}

struct Actor {
    registry: Registry,
    startup_timeout: Duration,
    catalog: Option<CatalogReader>,
    scheduler: Option<Scheduler>,
    broker_wake: Option<Wake>,
    viewer_cache: Option<Arc<ViewerModuleCache>>,
    workers: BTreeMap<String, Worker>,
    listeners: BTreeMap<u64, (SyncSender<Event>, Wake)>,
    sources: BTreeMap<u64, SourceListener>,
    action_listeners: BTreeMap<String, ActionListener>,
    source_releases: BTreeSet<(String, u64, u64)>,
    activities: BTreeMap<String, PluginActivityNotice>,
    pending_activities: BTreeMap<(u64, String), PluginActivityNotice>,
    viewers: BTreeSet<u64>,
    yield_waits: BTreeMap<String, YieldWait>,
    channel_publish_windows: BTreeMap<String, VecDeque<Instant>>,
    channel_hop_windows: BTreeMap<(String, String), VecDeque<Instant>>,
    tx: SyncSender<Command>,
    next_id: u64,
    plugins_rev: Arc<AtomicU64>,
}

impl Supervisor {
    pub fn start(state_dir: &Path, bundled: Option<&Path>, paths: &[PathBuf]) -> Result<Self> {
        Self::start_with_options(state_dir, bundled, paths, SupervisorOptions::default())
    }

    pub fn start_with_options(
        state_dir: &Path,
        bundled: Option<&Path>,
        paths: &[PathBuf],
        options: SupervisorOptions,
    ) -> Result<Self> {
        let registry = Registry::load(state_dir, bundled, paths)?;
        let (tx, rx) = mpsc::sync_channel(256);
        let mut actor = Actor::new(registry, tx.clone(), options);
        let plugins_rev = actor.plugins_rev.clone();
        thread::Builder::new()
            .name("spatial-plugin-supervisor".into())
            .spawn(move || actor.run(&rx))?;
        Ok(Self {
            handle: Arc::new(Handle {
                tx,
                ids: AtomicU64::new(1),
                plugins_rev,
            }),
        })
    }

    pub fn id(&self) -> u64 {
        self.handle.ids.fetch_add(1, Ordering::Relaxed)
    }

    fn send(&self, command: Command) -> Result<()> {
        self.handle
            .tx
            .send(command)
            .map_err(|_| Failure::Unavailable("Supervisor stopped".into()).into())
    }

    pub(crate) fn plugins_rev(&self) -> u64 {
        self.handle.plugins_rev.load(Ordering::Acquire)
    }

    pub(crate) fn discovery_providers(&self) -> Result<crate::discovery::Providers> {
        let (tx, rx) = mpsc::channel();
        self.send(Command::Discovery(tx))?;
        rx.recv().context("Supervisor stopped")
    }
    pub fn plugins(&self) -> Result<Vec<Plugin>> {
        let (tx, rx) = mpsc::channel();
        self.send(Command::Plugins(tx))?;
        rx.recv().context("Supervisor stopped")
    }

    pub(crate) fn plugins_with_rev(&self) -> Result<(u64, Vec<Plugin>)> {
        let (tx, rx) = mpsc::channel();
        self.send(Command::PluginsWithRev(tx))?;
        rx.recv().context("Supervisor stopped")
    }

    pub(crate) fn http_route(&self, method: HttpMethod, path: &str) -> Result<Option<String>> {
        let (tx, rx) = mpsc::channel();
        self.send(Command::HttpRoute(method, path.to_owned(), tx))?;
        rx.recv().context("Supervisor stopped")
    }

    pub(crate) fn attach_catalog(&self, catalog: CatalogReader) -> Result<()> {
        self.send(Command::AttachCatalog(catalog))
    }

    pub(crate) fn attach_scheduler(&self, scheduler: Scheduler) -> Result<()> {
        self.send(Command::AttachScheduler(scheduler))
    }

    pub(crate) fn attach_viewer_cache(&self, cache: Arc<ViewerModuleCache>) -> Result<()> {
        self.send(Command::AttachViewerCache(cache))
    }

    pub(crate) fn notify(&self, plugin: &str, method: &str, params: &impl Serialize) -> Result<()> {
        self.send(Command::Notify(
            plugin.into(),
            method.into(),
            serde_json::to_value(params)?,
        ))
    }

    pub(crate) fn send_host_rpc_reply(
        &self,
        plugin_id: &str,
        worker_gen: u64,
        response: RpcResponse,
    ) {
        let _ = self.send(Command::HostRpcReady(
            plugin_id.into(),
            worker_gen,
            response,
        ));
    }

    /// The bundled copies of the `builtin:` plugins, including those an
    /// installed update currently runs in place of.
    pub fn bundled_plugins(&self) -> Result<Vec<Plugin>> {
        let (tx, rx) = mpsc::channel();
        self.send(Command::Bundled(tx))?;
        rx.recv().context("Supervisor stopped")
    }

    fn admin<T: DeserializeOwned>(&self, op: Admin) -> Result<T> {
        let (tx, rx) = mpsc::channel();
        self.send(Command::Admin(op, tx))?;
        Ok(serde_json::from_value(
            rx.recv().context("Supervisor stopped")??,
        )?)
    }

    pub fn list(&self) -> Result<PluginsListResponse> {
        self.admin(Admin::List)
    }
    pub fn preview(&self, request: PluginPreviewRequest) -> Result<PluginPreviewResponse> {
        self.admin(Admin::Preview(request, None))
    }
    pub(crate) fn preview_locked(
        &self,
        request: PluginPreviewRequest,
        lock: &PluginsLockfile,
    ) -> Result<PluginPreviewResponse> {
        self.admin(Admin::Preview(request, Some(lock.clone())))
    }

    pub(crate) fn reconcile(
        &self,
        lock: &PluginsLockfile,
        rollback_available: bool,
        rollback_ids: BTreeSet<String>,
    ) -> Result<()> {
        self.admin::<Value>(Admin::Reconcile(
            lock.clone(),
            rollback_available,
            rollback_ids,
        ))?;
        Ok(())
    }

    pub fn set_enabled(
        &self,
        id: &str,
        enabled: bool,
        cascade: bool,
    ) -> Result<PluginsListResponse> {
        self.admin(Admin::Enable(id.into(), enabled, cascade))
    }
    pub fn restart(&self, id: &str) -> Result<PluginsListResponse> {
        self.admin(Admin::Restart(id.into()))
    }
    pub fn configure(&self, id: &str, values: ControlValues) -> Result<PluginsListResponse> {
        self.admin(Admin::Config(id.into(), values))
    }
    pub fn logs(&self, id: &str) -> Result<PluginLogsResponse> {
        self.admin(Admin::Logs(id.into()))
    }
    /// Adds, replaces and removes installed plugins in one step; replaced and
    /// removed versions are told to shut down and stopped.
    pub fn apply(&self, change: PluginChange) -> Result<PluginsListResponse> {
        self.admin(Admin::Apply(change))
    }

    /// Runs `commit` and activates `change` only if every upserted plugin's
    /// live settings still match the probed snapshot carried in `change`.
    pub fn publish_change(
        &self,
        change: PluginChange,
        commit: impl FnOnce() -> Result<(crate::pkgmgr::lockfile::Publication, bool, BTreeSet<String>)>
            + Send
            + 'static,
    ) -> Result<PublishOutcome> {
        let (tx, rx) = mpsc::channel();
        self.send(Command::PublishChange(change, Box::new(commit), tx))?;
        rx.recv().context("Supervisor stopped")?
    }

    pub fn subscribe(&self, session: u64) -> Result<Receiver<Event>> {
        self.subscribe_with_wake(session, Wake::noop())
    }

    pub(crate) fn subscribe_with_wake(&self, session: u64, wake: Wake) -> Result<Receiver<Event>> {
        let (tx, rx) = mpsc::sync_channel(64);
        self.send(Command::Subscribe(session, tx, wake))?;
        Ok(rx)
    }

    pub fn unsubscribe(&self, session: u64) {
        let _ = self.send(Command::Unsubscribe(session));
    }

    pub(crate) fn watch_action(&self, plugin: &str, job_id: &str) -> Result<ActionWatch> {
        let (tx, wake) = mpsc::sync_channel(1);
        let latest = Arc::new(Mutex::new(None));
        self.send(Command::ListenAction(
            job_id.into(),
            ActionListener {
                plugin_id: plugin.into(),
                wake: tx,
                latest: latest.clone(),
            },
        ))?;
        Ok(ActionWatch {
            supervisor: self.clone(),
            job_id: job_id.into(),
            wake,
            latest,
        })
    }

    pub fn listen_source(&self, id: &str, ingest: u64, session: u64) -> Result<()> {
        self.send(Command::ListenSource(id.into(), ingest, session))
    }

    pub fn unlisten_source(&self, ingest: u64) {
        let _ = self.send(Command::UnlistenSource(ingest));
    }

    pub fn view_controls(&self, layout: &str, controls: Vec<String>) {
        let _ = self.send(Command::ViewControls(layout.to_owned(), controls));
    }

    pub fn credit(&self, id: &str, ingest: u64) {
        let _ = self.send(Command::Credit(id.into(), ingest));
    }

    pub fn viewer_presence(&self, session: u64, connected: bool) {
        let _ = self.send(Command::ViewerPresence(session, connected));
    }

    pub fn yield_ack(&self, session: u64, id: &str, generation: u64, request: u64) {
        let _ = self.send(Command::YieldAck(session, id.into(), generation, request));
    }

    pub fn call(
        &self,
        id: &str,
        method: &str,
        params: &impl Serialize,
        timeout: Duration,
    ) -> Result<PendingCall> {
        self.call_with(
            id,
            method,
            params,
            CallOptions {
                timeout,
                ..Default::default()
            },
        )
    }

    pub fn call_with(
        &self,
        plugin: &str,
        method: &str,
        params: &impl Serialize,
        options: CallOptions,
    ) -> Result<PendingCall> {
        self.call_with_wake(plugin, method, params, options, None)
    }

    pub(crate) fn call_with_wake(
        &self,
        plugin: &str,
        method: &str,
        params: &impl Serialize,
        options: CallOptions,
        wake: Option<Wake>,
    ) -> Result<PendingCall> {
        let id = self.id();
        let (tx, rx) = mpsc::channel();
        let abandoned = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let call = Call {
            id,
            method: method.into(),
            params: serde_json::to_value(params)?,
            attachments: options.attachments,
            grants: options.grants,
            timeout: options.timeout,
            reply: Reply::User(tx, wake),
            abandoned: abandoned.clone(),
        };
        self.send(Command::Call(plugin.into(), call))?;
        Ok(PendingCall {
            id,
            plugin: plugin.into(),
            rx,
            tx: self.handle.tx.clone(),
            settled: false,
            abandoned,
        })
    }
}

pub struct CallOptions {
    pub timeout: Duration,
    pub attachments: Attachments,
    pub grants: Vec<ReadGrant>,
}

impl Default for CallOptions {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(25),
            attachments: Vec::new(),
            grants: Vec::new(),
        }
    }
}

impl Actor {
    fn new(registry: Registry, tx: SyncSender<Command>, options: SupervisorOptions) -> Self {
        let mut actor = Self {
            startup_timeout: options.startup_timeout,
            workers: registry
                .plugins
                .keys()
                .map(|id| {
                    (
                        id.clone(),
                        Worker {
                            next_start: Instant::now(),
                            crashes: VecDeque::new(),
                            startup_timeout: options.startup_timeout,
                            capped_starts: 0,
                            hung_restarts: 0,
                            active: None,
                            waiting: VecDeque::new(),
                            logs: VecDeque::new(),
                        },
                    )
                })
                .collect(),
            registry,
            catalog: None,
            scheduler: None,
            broker_wake: None,
            viewer_cache: None,
            listeners: BTreeMap::new(),
            sources: BTreeMap::new(),
            action_listeners: BTreeMap::new(),
            source_releases: BTreeSet::new(),
            activities: BTreeMap::new(),
            pending_activities: BTreeMap::new(),
            viewers: BTreeSet::new(),
            yield_waits: BTreeMap::new(),
            channel_publish_windows: BTreeMap::new(),
            channel_hop_windows: BTreeMap::new(),
            tx,
            next_id: u64::MAX,
            plugins_rev: Arc::new(AtomicU64::new(1)),
        };
        actor.sync_all_viewer_modules();
        actor
    }

    fn sync_all_viewer_modules(&mut self) {
        let ids: Vec<String> = self.registry.plugins.keys().cloned().collect();
        for id in ids {
            self.sync_viewer_modules_for(&id);
        }
    }

    fn sync_viewer_modules_for(&mut self, id: &str) {
        let Some(plugin) = self.registry.plugins.get(id).cloned() else {
            self.registry.viewer_module_summaries.remove(id);
            return;
        };
        let has_worker = plugin.manifest.has_host_worker();
        if plugin.manifest.viewer_modules.is_empty() {
            self.registry.viewer_module_summaries.remove(id);
            if !has_worker {
                let entry = self.registry.plugins.get_mut(id).expect("known plugin");
                if !entry.enabled {
                    entry.status = PluginStatus::Disabled;
                    entry.message = None;
                } else {
                    entry.status = PluginStatus::Error;
                    entry.message =
                        Some("Plugin declares neither a host worker nor viewer modules".into());
                }
            }
            return;
        }
        if !plugin.enabled {
            self.registry.viewer_module_summaries.remove(id);
            if !has_worker {
                let entry = self.registry.plugins.get_mut(id).expect("known plugin");
                entry.status = PluginStatus::Disabled;
                entry.message = None;
            }
            return;
        }
        let report = crate::viewer_modules::validate_plugin_modules(&plugin);
        self.registry
            .viewer_module_summaries
            .insert(id.to_owned(), report.summaries);
        if !has_worker {
            let error = if !plugin.manifest.supports_current_platform() {
                Some("Plugin does not support this platform".to_owned())
            } else if let Some(dep_err) = self.registry.dependency_error(&plugin) {
                Some(dep_err)
            } else if !report.errors.is_empty() {
                Some(
                    report
                        .errors
                        .iter()
                        .map(|err| format!("{}: {}", err.module_id, err.message))
                        .collect::<Vec<_>>()
                        .join("; "),
                )
            } else {
                None
            };
            let entry = self.registry.plugins.get_mut(id).expect("known plugin");
            if let Some(reason) = error {
                entry.status = PluginStatus::Error;
                entry.message = Some(reason);
            } else {
                entry.status = PluginStatus::Running;
                entry.message = None;
            }
        }
    }

    fn run(&mut self, rx: &Receiver<Command>) {
        let mut next_tick = Instant::now();
        loop {
            let now = Instant::now();
            if now >= next_tick {
                self.tick(now);
                next_tick = now + Duration::from_millis(25);
            }
            match rx.recv_timeout(next_tick.saturating_duration_since(Instant::now())) {
                Ok(Command::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Ok(command) => self.command(command),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }

    fn release_source(&mut self, ingest: u64) {
        if let Some(source) = self.sources.remove(&ingest) {
            if let Some(generation) = source
                .generation
                .filter(|_| source.plugin_id == spatial_api::UrlCatalog::SOURCE_PLUGIN_ID)
            {
                self.source_releases
                    .insert((source.plugin_id, generation, ingest));
                self.flush_source_releases();
            }
        }
    }

    fn flush_source_releases(&mut self) {
        for (id, generation, ingest) in std::mem::take(&mut self.source_releases) {
            let still_running = self
                .registry
                .plugins
                .get(&id)
                .is_some_and(|plugin| plugin.worker_gen == generation)
                && self.active(&id).is_some();
            if still_running
                && self
                    .packet(
                        &id,
                        RpcMessage::Notification(RpcNotification::new(
                            "source.release",
                            json!({"ingest_id": ingest}),
                        )),
                        0,
                        Vec::new(),
                    )
                    .is_err()
            {
                self.source_releases.insert((id, generation, ingest));
            }
        }
    }

    fn remove_viewer(&mut self, session: u64) {
        self.viewers.remove(&session);
        for wait in self.yield_waits.values_mut() {
            wait.remaining.remove(&session);
        }
    }

    fn record_activity(&mut self, id: &str, notice: PluginActivityNotice) {
        if let Some(request) = notice
            .yield_request
            .filter(|_| notice.busy_local_gpu && notice.local_gpu_shared)
        {
            self.yield_waits.insert(
                id.into(),
                YieldWait {
                    request,
                    remaining: self.viewers.clone(),
                },
            );
        } else {
            self.yield_waits.remove(id);
        }
        if notice == PluginActivityNotice::default() {
            self.activities.remove(id);
        } else {
            self.activities.insert(id.into(), notice.clone());
        }
        for &session in self.listeners.keys() {
            self.pending_activities
                .insert((session, id.into()), notice.clone());
        }
        self.flush_activities();
    }

    fn bump_plugins_rev(&self) {
        self.plugins_rev.fetch_add(1, Ordering::Release);
        if let Some(cache) = &self.viewer_cache {
            cache.invalidate();
        }
        for (_, wake) in self.listeners.values() {
            wake.wake();
        }
    }

    fn flush_activities(&mut self) {
        self.pending_activities.retain(|(session, id), notice| {
            self.listeners.get(session).is_some_and(|(target, wake)| {
                match target.try_send(Event::Activity {
                    plugin_id: id.clone(),
                    generation: self
                        .registry
                        .plugins
                        .get(id)
                        .map_or(0, |plugin| plugin.worker_gen),
                    notice: notice.clone(),
                }) {
                    Ok(()) => {
                        wake.wake();
                        false
                    }
                    Err(mpsc::TrySendError::Full(_)) => true,
                    Err(mpsc::TrySendError::Disconnected(_)) => false,
                }
            })
        });
        let ready: Vec<_> = self
            .yield_waits
            .iter()
            .filter_map(|(id, wait)| {
                wait.remaining
                    .is_empty()
                    .then_some((id.clone(), wait.request))
            })
            .collect();
        let mut host_yield_acked = false;
        for (id, request) in ready {
            if id == HOST_SCHEDULER_ACTIVITY_ID {
                self.yield_waits.remove(&id);
                if let Some(scheduler) = self.scheduler.clone() {
                    scheduler.on_host_yield_ack(request, Instant::now());
                    host_yield_acked = true;
                }
            } else if self.send_yield_ack(&id, request) {
                self.yield_waits.remove(&id);
            }
        }
        if host_yield_acked {
            self.drain_broker_actions();
        }
    }

    fn send_yield_ack(&mut self, id: &str, seq: u64) -> bool {
        self.enqueue_packet(
            id,
            Packet {
                message: RpcMessage::Notification(RpcNotification::new(
                    "host.yield_ack",
                    json!({"seq": seq}),
                )),
                msg_id: 0,
                attachments: Vec::new(),
            },
        )
    }

    fn command(&mut self, command: Command) {
        match command {
            Command::Stop => unreachable!(),
            Command::Discovery(reply) => {
                let providers = self
                    .registry
                    .plugins
                    .iter()
                    .filter_map(|(id, p)| {
                        let active = self.workers.get(id)?.active.as_ref()?;
                        if !p.enabled
                            || !active.ready
                            || active.configured_rev != Some(p.config_rev)
                        {
                            return None;
                        }
                        Some((
                            id.clone(),
                            crate::discovery::Provider {
                                generation: (p.worker_gen, p.config_rev),
                                label: p.alias.to_string(),
                                data: p.data_dir.clone(),
                                crawler: active.capabilities.contains(
                                    spatial_plugin_protocol::PLUGIN_CAPABILITY_IMAGE_CRAWLER,
                                ),
                                semantic: active.capabilities.contains(
                                    spatial_plugin_protocol::PLUGIN_CAPABILITY_SEMANTIC_TARGET,
                                ),
                            },
                        ))
                    })
                    .collect();
                let _ = reply.send(providers);
            }
            Command::Plugins(reply) => {
                let _ = reply.send(self.registry.plugins.values().cloned().collect());
            }
            Command::PluginsWithRev(reply) => {
                let rev = self.plugins_rev.load(Ordering::Acquire);
                let _ = reply.send((rev, self.registry.plugins.values().cloned().collect()));
            }
            Command::HttpRoute(method, path, reply) => {
                let _ = reply.send(self.registry.http_route(method, &path));
            }
            Command::AttachCatalog(catalog) => self.catalog = Some(catalog),
            Command::AttachScheduler(scheduler) => {
                let tx = self.tx.clone();
                let wake = Wake::new(move || {
                    let _ = tx.try_send(Command::DrainBroker);
                });
                scheduler.register_broker_wake(wake.clone());
                self.scheduler = Some(scheduler);
                self.broker_wake = Some(wake);
                self.drain_broker_actions();
            }
            Command::AttachViewerCache(cache) => {
                cache.invalidate();
                self.viewer_cache = Some(cache);
            }
            Command::DrainBroker => {
                if let Some(wake) = &self.broker_wake {
                    wake.clear();
                }
                self.drain_broker_actions();
            }
            Command::Bundled(reply) => {
                let _ = reply.send(self.registry.bundled().cloned().collect());
            }
            Command::Subscribe(id, target, wake) => {
                self.listeners.insert(id, (target, wake));
                for (plugin_id, notice) in &self.activities {
                    self.pending_activities
                        .insert((id, plugin_id.clone()), notice.clone());
                }
                self.flush_activities();
            }
            Command::Unsubscribe(id) => {
                self.listeners.remove(&id);
                self.remove_viewer(id);
                self.pending_activities
                    .retain(|(session, _), _| *session != id);
                let ingests: Vec<_> = self
                    .sources
                    .iter()
                    .filter_map(|(&ingest, source)| (source.session == id).then_some(ingest))
                    .collect();
                for ingest in ingests {
                    self.release_source(ingest);
                }
                self.flush_activities();
            }
            Command::Admin(op, reply) => {
                let _ = reply.send(self.admin(op));
            }
            Command::PublishChange(change, commit, reply) => {
                let _ = reply.send(self.publish_change(change, commit));
            }
            Command::Call(id, call) => self.queue(&id, call),
            Command::Notify(id, method, params) => {
                if self.active(&id).is_some_and(|active| active.ready) {
                    let _ = self.enqueue_packet(
                        &id,
                        Packet {
                            message: RpcMessage::Notification(RpcNotification::new(method, params)),
                            msg_id: 0,
                            attachments: Vec::new(),
                        },
                    );
                }
            }
            Command::HostRpcReady(id, generation, response) => {
                if self
                    .registry
                    .plugins
                    .get(&id)
                    .is_some_and(|plugin| plugin.worker_gen == generation)
                {
                    let _ = self.enqueue_packet(
                        &id,
                        Packet {
                            message: RpcMessage::Response(response),
                            msg_id: 0,
                            attachments: Vec::new(),
                        },
                    );
                }
            }
            Command::ListenAction(job, listener) => {
                self.action_listeners.insert(job, listener);
            }
            Command::UnlistenAction(job) => {
                self.action_listeners.remove(&job);
            }
            Command::ViewerPresence(session, connected) => {
                if connected {
                    self.viewers.insert(session);
                } else {
                    self.remove_viewer(session);
                }
                self.flush_activities();
            }
            Command::YieldAck(session, id, generation, request) => {
                if id != HOST_SCHEDULER_ACTIVITY_ID
                    && self
                        .registry
                        .plugins
                        .get(&id)
                        .is_none_or(|plugin| plugin.worker_gen != generation)
                {
                    return;
                }
                if let Some(wait) = self.yield_waits.get_mut(&id) {
                    wait.acknowledge(session, request);
                    self.flush_activities();
                } else if id != HOST_SCHEDULER_ACTIVITY_ID
                    && self
                        .activities
                        .get(&id)
                        .is_some_and(|notice| notice.yield_request.is_none())
                {
                    let _ = self.send_yield_ack(&id, request);
                }
            }
            Command::Cancel(id, request) => self.cancel(&id, request, Instant::now()),
            Command::ListenSource(plugin_id, ingest, session) => {
                self.sources.insert(
                    ingest,
                    SourceListener {
                        plugin_id,
                        session,
                        last_seq: None,
                        generation: None,
                        credits: 0,
                        pending_credits: 0,
                        queued: VecDeque::new(),
                    },
                );
            }
            Command::UnlistenSource(ingest) => self.release_source(ingest),
            Command::ViewControls(layout, controls) => {
                self.registry.view_controls.insert(layout, controls);
            }
            Command::Credit(id, ingest) => {
                if let Some(source) = self
                    .sources
                    .get_mut(&ingest)
                    .filter(|source| source.plugin_id == id)
                {
                    source.pending_credits = source.pending_credits.saturating_add(1);
                    self.flush_credit(ingest);
                }
            }
            Command::Io(id, generation, event) => {
                if self
                    .registry
                    .plugins
                    .get(&id)
                    .is_some_and(|plugin| plugin.worker_gen == generation)
                {
                    self.io(&id, event);
                }
            }
            Command::CatalogReady(id, generation, response) => {
                if self
                    .registry
                    .plugins
                    .get(&id)
                    .is_some_and(|plugin| plugin.worker_gen == generation)
                {
                    if let Some(active) = self.active(&id) {
                        active.catalog_reads = active.catalog_reads.saturating_sub(1);
                        let _ = self.enqueue_packet(
                            &id,
                            Packet {
                                message: RpcMessage::Response(response),
                                msg_id: 0,
                                attachments: Vec::new(),
                            },
                        );
                    }
                }
            }
            Command::ReadReady(id, generation, call, request, mime, bytes) => {
                if self
                    .registry
                    .plugins
                    .get(&id)
                    .is_some_and(|plugin| plugin.worker_gen == generation)
                {
                    if let Some(active) = self.active(&id) {
                        active.reads = active.reads.saturating_sub(1);
                        let authorized = active.in_flight.get(&call).is_some_and(|entry| {
                            !entry.cancelled && !entry.abandoned.load(Ordering::Acquire)
                        });
                        self.read_response(&id, request, mime, bytes.ok().filter(|_| authorized));
                    }
                }
            }
        }
    }

    fn admin(&mut self, op: Admin) -> Result<Value> {
        match op {
            Admin::List => return Ok(serde_json::to_value(self.registry.list())?),
            Admin::Preview(request, lock) => {
                let preview = match lock {
                    Some(lock) => self.registry.preview_locked(request, &lock)?,
                    None => self.registry.preview(request)?,
                };
                return Ok(serde_json::to_value(preview)?);
            }
            Admin::Reconcile(lock, rollback_available, rollback_ids) => {
                let change =
                    self.registry
                        .installed_change(&lock, rollback_available, rollback_ids)?;
                self.apply(change)?;
            }
            Admin::Enable(id, enabled, cascade) => {
                for affected in self.registry.enabled(&id, enabled, cascade)? {
                    if enabled {
                        let worker = self.workers.get_mut(&affected).expect("known worker");
                        worker.crashes.clear();
                        worker.retry();
                    } else if self
                        .registry
                        .plugins
                        .get(&affected)
                        .is_some_and(|plugin| plugin.manifest.has_host_worker())
                    {
                        self.reset(&affected, "Plugin disabled", false);
                    }
                    self.sync_viewer_modules_for(&affected);
                }
            }
            Admin::Restart(id) => {
                let (enabled, has_worker) = self
                    .registry
                    .plugins
                    .get(&id)
                    .map(|plugin| (plugin.enabled, plugin.manifest.has_host_worker()))
                    .context("Unknown or non-removable plugin")?;
                if !enabled {
                    bail!("Enable the plugin before restarting it")
                }
                if has_worker {
                    self.workers.get_mut(&id).expect("known worker").retry();
                    self.reset(&id, "Plugin restarted", false);
                }
                self.sync_viewer_modules_for(&id);
            }
            Admin::Config(id, values) => {
                self.registry.set_config(&id, values)?;
                if self.active(&id).is_some_and(|active| active.ready) {
                    self.configure(&id);
                }
                self.sync_viewer_modules_for(&id);
            }
            Admin::Apply(change) => self.apply(change)?,
            Admin::Logs(id) => {
                let state = self.workers.get(&id).context("Unknown plugin")?;
                return Ok(serde_json::to_value(PluginLogsResponse {
                    plugin_id: id,
                    lines: state.logs.iter().cloned().collect(),
                })?);
            }
        }
        self.bump_plugins_rev();
        Ok(serde_json::to_value(self.registry.list())?)
    }

    fn publish_change(
        &mut self,
        mut change: PluginChange,
        commit: CommitLock,
    ) -> Result<PublishOutcome> {
        let _config_lock = crate::pkgmgr::lock::ConfigLock::acquire(self.registry.state_dir())?;
        let current = self.registry.read_live_config()?;
        if change
            .upserts
            .iter()
            .any(|plugin| current.settings_for(&plugin.id) != plugin.settings)
        {
            return Ok(PublishOutcome::ConfigChanged(current));
        }
        let (publication, rollback_available, rollback_ids) = commit()?;
        change.rollback_available = rollback_available;
        change.rollback_ids = rollback_ids;
        self.apply_with_config(change, current)?;
        Ok(PublishOutcome::Applied {
            plugins: self.registry.list(),
            publication,
        })
    }

    fn apply(&mut self, change: PluginChange) -> Result<()> {
        let _config_lock = crate::pkgmgr::lock::ConfigLock::acquire(self.registry.state_dir())?;
        let current = self.registry.read_live_config()?;
        self.apply_with_config(change, current)
    }

    fn apply_with_config(
        &mut self,
        mut change: PluginChange,
        current: PluginsConfig,
    ) -> Result<()> {
        self.registry.restore_bundled(&mut change);
        let leaving: Vec<String> = change
            .removes
            .iter()
            .cloned()
            .chain(
                change
                    .upserts
                    .iter()
                    .map(|plugin| plugin.id.to_string())
                    .filter(|id| self.registry.plugins.contains_key(id)),
            )
            .collect();
        for id in &leaving {
            if !self.registry.plugins.contains_key(id) {
                continue;
            }
            let notice = RpcNotification::new(PLUGIN_SHUTDOWN, json!({}));
            let _ = self.packet(id, RpcMessage::Notification(notice), 0, Vec::new());
            let reason = if change.removes.contains(id) {
                "Plugin uninstalled"
            } else {
                "Plugin updated"
            };
            self.reset(id, reason, false);
            if let Some(worker) = self.workers.get_mut(id) {
                worker.crashes.clear();
                worker.retry();
            }
        }
        self.registry.apply(&mut change, current)?;
        for id in &change.removes {
            self.workers.remove(id);
            self.activities.remove(id);
            self.channel_publish_windows.remove(id);
            if let Some(catalog) = &self.catalog {
                catalog.invalidate_plugin_approvals(id);
            }
        }
        for plugin in &change.upserts {
            self.workers
                .entry(plugin.id.to_string())
                .or_insert_with(|| Worker {
                    next_start: Instant::now(),
                    crashes: VecDeque::new(),
                    startup_timeout: self.startup_timeout,
                    capped_starts: 0,
                    hung_restarts: 0,
                    active: None,
                    waiting: VecDeque::new(),
                    logs: VecDeque::new(),
                });
        }
        self.sync_all_viewer_modules();
        self.bump_plugins_rev();
        Ok(())
    }

    fn active(&mut self, id: &str) -> Option<&mut Active> {
        self.workers.get_mut(id)?.active.as_mut()
    }

    fn log(&mut self, id: &str, mut line: String) {
        if line.len() > 4096 {
            let end = (4093..=4096)
                .rev()
                .find(|&index| line.is_char_boundary(index))
                .expect("UTF-8 boundary");
            line.truncate(end);
        }
        if let Some(worker) = self.workers.get_mut(id) {
            if worker.logs.len() >= MAX_LOG_LINES {
                worker.logs.pop_front();
            }
            worker.logs.push_back(line);
        }
    }

    fn tick(&mut self, now: Instant) {
        if let Some(wake) = &self.broker_wake {
            wake.clear();
        }
        if let Some(scheduler) = self.scheduler.clone() {
            scheduler.expire_leases(now);
        }
        self.drain_broker_actions();
        self.flush_activities();
        self.flush_source_releases();
        self.flush_sources();
        self.prune_channel_windows(now);
        let pending: Vec<_> = self
            .sources
            .iter()
            .filter(|(_, source)| source.pending_credits > 0)
            .map(|(&ingest, _)| ingest)
            .collect();
        for ingest in pending {
            self.flush_credit(ingest);
        }
        let ids: Vec<_> = self.workers.keys().cloned().collect();
        for id in ids {
            let plugin = &self.registry.plugins[&id];
            if !plugin.enabled || !plugin.manifest.has_host_worker() {
                continue;
            }
            if self.active(&id).is_none() {
                let worker = &self.workers[&id];
                if !worker.not_responding() && worker.next_start <= now {
                    self.start(&id);
                }
                continue;
            }
            self.flush_outbound_packets(&id);
            let active = self.active(&id).expect("active plugin");
            let exit = match active.process.exited() {
                Ok(Some(status)) => Some(format!("Plugin exited with {status}")),
                Err(error) => Some(error.to_string()),
                Ok(None) => None,
            };
            let slow = !active.ready && now >= active.deadline;
            if let Some(reason) = exit {
                self.reset(&id, &reason, true);
                continue;
            }
            if slow {
                self.restart_slow_start(&id);
                continue;
            }
            let mut pause_timeouts = Vec::new();
            let mut reclaim_timeouts = Vec::new();
            let mut health_timeouts = Vec::new();
            let mut expired = Vec::new();
            for (&req_id, call) in &active.in_flight {
                let due = now >= call.deadline
                    || (!call.cancelled && call.abandoned.load(Ordering::Acquire));
                if !due {
                    continue;
                }
                match &call.reply {
                    Reply::ResourcePause { worker_gen, seq } => {
                        pause_timeouts.push((req_id, *worker_gen, *seq));
                    }
                    Reply::ResourceReclaim {
                        worker_gen,
                        gpu_index,
                    } => {
                        reclaim_timeouts.push((req_id, *worker_gen, *gpu_index));
                    }
                    Reply::Health => health_timeouts.push(req_id),
                    _ => expired.push((req_id, call.cancelled)),
                }
            }
            for (req_id, worker_gen, seq) in pause_timeouts {
                if let Some(active) = self.active(&id) {
                    active.in_flight.remove(&req_id);
                }
                if let Some(scheduler) = self.scheduler.clone() {
                    scheduler.fail_pause(
                        &id,
                        worker_gen,
                        seq,
                        "Plugin failed to pause GPU resources within deadline".into(),
                    );
                }
                self.drain_broker_actions();
            }
            for (req_id, worker_gen, gpu_index) in reclaim_timeouts {
                self.forget_in_flight(&id, req_id);
                self.fail_reclaim(&id, worker_gen, gpu_index, "Plugin reclaim timed out");
            }
            // A missed health check means the worker is busy or slow, not that
            // it crashed: it keeps running and the crash-loop guard ignores it.
            for req_id in health_timeouts {
                self.forget_in_flight(&id, req_id);
                self.log(&id, "Plugin did not answer a health check in time".into());
                self.missed_health_check(&id, Some(req_id));
            }
            if self.active(&id).is_none() {
                continue;
            }
            // A live worker that ignores a cancellation is busy or hung, not
            // crashed: restart it to recover, but keep the crash-loop guard
            // and crash attribution out of it. The expired calls timed out.
            if expired.iter().any(|(_, cancelled)| *cancelled) {
                let active = self.active(&id).expect("active plugin");
                for (request, _) in expired {
                    if let Some(call) = active.in_flight.remove(&request) {
                        report(call.reply, Err(Failure::TimedOut));
                    }
                }
                self.restart_hung(&id);
                continue;
            }
            let active = self.active(&id).expect("active plugin");
            let check = active.ready && now >= active.next_check;
            if check {
                active.next_check = now + HEALTH_INTERVAL;
            }
            for (request, _) in expired {
                self.cancel(&id, request, now);
            }
            if check {
                self.internal(&id, PLUGIN_HEALTH, json!({}), Reply::Health);
            }
            self.pump(&id);
        }
        self.drain_broker_actions();
    }

    fn start(&mut self, id: &str) {
        let plugin = &self.registry.plugins[id];
        if !plugin.manifest.supports_current_platform() {
            self.set_error(id, "Plugin does not support this platform");
            return;
        }
        if let Some(reason) = self.registry.dependency_error(plugin) {
            self.set_error(id, &reason);
            return;
        }
        let origin = self.registry.origin(id);
        {
            let plugin = self.registry.plugins.get_mut(id).expect("known plugin");
            plugin.worker_gen += 1;
            plugin.status = PluginStatus::Starting;
            plugin.message = None;
            plugin.missed_health = None;
        }
        let generation = self.registry.plugins[id].worker_gen;
        self.bump_plugins_rev();
        let plugin = &self.registry.plugins[id];
        let tx = self.tx.clone();
        let key = id.to_owned();
        let emit =
            Arc::new(move |event| tx.send(Command::Io(key.clone(), generation, event)).is_ok());
        match transport::spawn(plugin, origin, emit) {
            Ok(process) => {
                let worker = self.workers.get_mut(id).expect("known worker");
                let now = Instant::now();
                worker.active = Some(Active {
                    process,
                    writer: None,
                    outbound_packets: VecDeque::new(),
                    capabilities: BTreeSet::new(),
                    ready: false,
                    configured_rev: None,
                    in_flight_config_rev: None,
                    deadline: now + worker.startup_timeout,
                    next_check: now + HEALTH_INTERVAL,
                    missed_checks: 0,
                    missed_requests: VecDeque::new(),
                    in_flight: BTreeMap::new(),
                    reads: 0,
                    catalog_reads: 0,
                });
            }
            Err(error) => self.reset(id, &error.to_string(), true),
        }
    }

    /// A worker still running when its startup time ran out may be slow rather
    /// than broken. It restarts with twice the time, up to a limit, and never
    /// counts towards the crash-loop guard, so a busy machine cannot disable
    /// it. Queued calls wait for the restart, as after a crash, until even the
    /// longest startup time has run out. Once that has happened
    /// `MAX_CAPPED_STARTS` times, the worker is stopped instead and the plugin
    /// shows as not responding until the user restarts, re-enables or updates
    /// it.
    fn restart_slow_start(&mut self, id: &str) {
        let configured = self.startup_timeout;
        let worker = self.workers.get_mut(id).expect("known worker");
        let spent = worker.startup_timeout;
        worker.startup_timeout = next_startup_timeout(spent, configured);
        if spent == worker.startup_timeout {
            worker.capped_starts += 1;
            for call in worker.waiting.drain(..) {
                report(
                    call.reply,
                    Err(Failure::Unavailable(format!(
                        "Plugin did not start within {spent:?}"
                    ))),
                );
            }
        }
        if worker.not_responding() {
            self.stop_not_responding(id, &format!("Plugin did not start within {spent:?}"));
            return;
        }
        let reason = format!(
            "Plugin did not start within {spent:?}; retrying with {:?}",
            worker.startup_timeout
        );
        self.reset(id, &reason, false);
    }

    fn set_error(&mut self, id: &str, reason: &str) {
        let plugin = self.registry.plugins.get_mut(id).expect("known plugin");
        plugin.status = PluginStatus::Error;
        plugin.message = Some(reason.into());
        plugin.missed_health = None;
        self.bump_plugins_rev();
        let worker = self.workers.get_mut(id).expect("known worker");
        worker.next_start = Instant::now() + Duration::from_secs(2);
        for call in worker.waiting.drain(..) {
            report(call.reply, Err(Failure::Unavailable(reason.into())));
        }
    }

    /// Counts a health check that the live worker did not answer in time, or
    /// that could not be sent because the worker stopped reading. After
    /// `MAX_MISSED_CHECKS` in a row the plugin shows as not responding, with
    /// the time of the latest miss, until the worker answers one. It keeps
    /// running, calls are still routed to it, and no crash is counted: the
    /// user can restart it.
    fn missed_health_check(&mut self, id: &str, request: Option<u64>) {
        let Some(active) = self.active(id) else {
            return;
        };
        active.missed_checks += 1;
        if let Some(request) = request {
            if active.missed_requests.len() >= MAX_MISSED_CHECKS as usize {
                active.missed_requests.pop_front();
            }
            active.missed_requests.push_back(request);
        }
        let checks = active.missed_checks;
        if checks < MAX_MISSED_CHECKS {
            return;
        }
        let missed = MissedHealth {
            checks,
            last: SystemTime::now(),
        };
        self.registry
            .plugins
            .get_mut(id)
            .expect("known plugin")
            .missed_health = Some(missed);
        self.bump_plugins_rev();
        self.log(id, missed.to_string());
    }

    /// The live worker answered a health check, in time or late.
    fn health_answered(&mut self, id: &str) {
        let Some(active) = self.active(id) else {
            return;
        };
        active.missed_checks = 0;
        active.missed_requests.clear();
        let plugin = self.registry.plugins.get_mut(id).expect("known plugin");
        if plugin.missed_health.take().is_some() {
            self.bump_plugins_rev();
            self.log(id, "Plugin is responding again".into());
        }
    }

    /// A live worker that did not answer the cancellation of a timed-out or
    /// abandoned call is busy or hung, not crashed: it restarts without counting towards the
    /// crash-loop guard. After `MAX_HUNG_RESTARTS` such restarts with no call
    /// answered in between, it is stopped instead and the plugin shows as not
    /// responding until the user restarts, re-enables or updates it.
    fn restart_hung(&mut self, id: &str) {
        let worker = self.workers.get_mut(id).expect("known worker");
        worker.hung_restarts += 1;
        if !worker.not_responding() {
            self.reset(
                id,
                "Plugin did not respond to cancellation; restarting",
                false,
            );
            return;
        }
        self.stop_not_responding(id, "Plugin did not respond to cancellation");
    }

    /// Stops a worker that kept hanging, without counting a crash, and shows
    /// the plugin as not responding until the user retries it.
    fn stop_not_responding(&mut self, id: &str, reason: &str) {
        let message = self.workers[id].not_responding_reason();
        self.reset(id, reason, false);
        self.log(id, message.clone());
        self.set_error(id, &message);
    }

    fn broadcast(&mut self, event: Event) {
        self.listeners
            .retain(|_, (target, wake)| match target.try_send(event.clone()) {
                Ok(()) => {
                    wake.wake();
                    true
                }
                Err(mpsc::TrySendError::Full(_)) => true,
                Err(mpsc::TrySendError::Disconnected(_)) => false,
            });
    }

    fn reset(&mut self, id: &str, reason: &str, crashed: bool) {
        self.action_listeners
            .retain(|_, listener| listener.plugin_id != id);
        self.log(id, reason.to_owned());
        self.sources.retain(|_, source| source.plugin_id != id);
        let plugin = self.registry.plugins.get_mut(id).expect("known plugin");
        let worker = self.workers.get_mut(id).expect("known worker");
        let active = worker.active.take();
        let attributed = crashed
            && active.as_ref().is_some_and(|active| {
                active
                    .in_flight
                    .values()
                    .filter(|call| {
                        call.method == ENRICH_BATCH
                            && !call.cancelled
                            && !call.abandoned.load(Ordering::Acquire)
                    })
                    .count()
                    == 1
            });
        if let Some(active) = active {
            for (_, call) in active.in_flight {
                let error = if crashed {
                    Failure::Crashed {
                        attributed: attributed
                            && call.method == ENRICH_BATCH
                            && !call.cancelled
                            && !call.abandoned.load(Ordering::Acquire),
                        reason: reason.into(),
                    }
                } else {
                    Failure::Unavailable(reason.into())
                };
                report(call.reply, Err(error));
            }
        }
        let now = Instant::now();
        let disabled = crashed && !attributed && record_crash(&mut worker.crashes, now);
        let generation = plugin.worker_gen;
        plugin.status = if crashed {
            PluginStatus::Crashed
        } else if plugin.enabled {
            PluginStatus::Starting
        } else {
            PluginStatus::Disabled
        };
        plugin.message = Some(reason.into());
        plugin.missed_health = None;
        worker.next_start = now + RESTART_DELAY;
        if disabled {
            let message = "Plugin disabled after five crashes in 60 seconds";
            let persistence = self.registry.enabled(id, false, true);
            if let Err(error) = &persistence {
                self.registry
                    .plugins
                    .get_mut(id)
                    .expect("known plugin")
                    .enabled = false;
                self.log(id, format!("Could not persist crash tombstone: {error}"));
            }
            if let Ok(affected) = persistence {
                for dependent in affected.into_iter().filter(|dependent| dependent != id) {
                    self.reset(
                        &dependent,
                        "Dependency disabled after repeated crashes",
                        false,
                    );
                }
            }
            self.set_error(id, message);
        } else if !plugin.enabled {
            for call in worker.waiting.drain(..) {
                report(call.reply, Err(Failure::Unavailable(reason.into())));
            }
        }
        if !self.registry.plugins[id].enabled {
            self.registry.dynamic_config_panels.remove(id);
        }
        self.bump_plugins_rev();
        if let Some(scheduler) = self.scheduler.clone() {
            scheduler.evict_plugin_resources(id, generation, now);
        }
        self.drain_broker_actions();
        self.broadcast(Event::Restarted {
            plugin_id: id.into(),
            generation,
        });
        self.record_activity(id, PluginActivityNotice::default());
    }

    fn queue(&mut self, id: &str, call: Call) {
        let Some(plugin) = self.registry.plugins.get(id) else {
            report(
                call.reply,
                Err(Failure::NotEnabled(format!(
                    "Plugin {id} is unknown or disabled"
                ))),
            );
            return;
        };
        if !plugin.enabled {
            report(
                call.reply,
                Err(Failure::NotEnabled(format!(
                    "Plugin {id} is unknown or disabled"
                ))),
            );
            return;
        }
        if !plugin.manifest.has_host_worker() {
            report(
                call.reply,
                Err(Failure::Unavailable(format!(
                    "Plugin {id} has no host worker"
                ))),
            );
            return;
        }
        let worker = self.workers.get_mut(id).expect("known worker");
        if worker.not_responding() {
            report(
                call.reply,
                Err(Failure::Unavailable(worker.not_responding_reason())),
            );
            return;
        }
        if worker.waiting.len() >= MAX_QUEUED_CALLS {
            report(
                call.reply,
                Err(Failure::Unavailable("Plugin IPC queue is full".into())),
            );
            return;
        }
        worker.waiting.push_back(call);
        self.pump(id);
    }

    fn pump(&mut self, id: &str) {
        self.flush_outbound_packets(id);
        loop {
            let worker = self.workers.get_mut(id).expect("known worker");
            let Some(active) = &worker.active else { return };
            if !active.ready || active.in_flight.len() >= MAX_IN_FLIGHT {
                return;
            }
            let enriching = active
                .in_flight
                .values()
                .any(|call| call.method == ENRICH_BATCH);
            let Some(index) = worker
                .waiting
                .iter()
                .position(|call| call.method != ENRICH_BATCH || !enriching)
            else {
                return;
            };
            let call = worker.waiting.remove(index).expect("queued call");
            if let Some(call) = self.send_call(id, call) {
                self.workers
                    .get_mut(id)
                    .expect("known worker")
                    .waiting
                    .insert(index, call);
                return;
            }
        }
    }

    fn internal(&mut self, id: &str, method: &str, params: Value, reply: Reply) {
        self.internal_with_timeout(id, method, params, GRACE, reply);
    }

    fn internal_with_timeout(
        &mut self,
        id: &str,
        method: &str,
        params: Value,
        timeout: Duration,
        reply: Reply,
    ) {
        let request = self.next_id;
        self.next_id -= 1;
        let waiting = self.send_call(
            id,
            Call {
                id: request,
                method: method.into(),
                params,
                attachments: Vec::new(),
                grants: Vec::new(),
                timeout,
                reply,
                abandoned: Default::default(),
            },
        );
        debug_assert!(waiting.is_none());
    }

    fn send_call(&mut self, id: &str, mut call: Call) -> Option<Call> {
        if call.abandoned.load(Ordering::Acquire) {
            return None;
        }
        let ingest = (call.method == SOURCE_INGEST)
            .then(|| serde_json::from_value::<SourceIngestParams>(call.params.clone()).ok())
            .flatten();
        if ingest
            .as_ref()
            .is_some_and(|params| !self.sources.contains_key(&params.ingest_id))
        {
            report(call.reply, Err(Failure::Cancelled));
            return None;
        }
        let packet = Packet {
            message: RpcMessage::Request(RpcRequest::new(call.id, &call.method, call.params)),
            msg_id: call.id,
            attachments: call.attachments,
        };
        let sent = match self.writer(id) {
            Some(writer) => writer.try_send(packet),
            None => Err(mpsc::TrySendError::Disconnected(packet)),
        };
        match sent {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(packet)) if matches!(call.reply, Reply::User(..)) => {
                let RpcMessage::Request(request) = packet.message else {
                    unreachable!()
                };
                call.params = request.params;
                call.attachments = packet.attachments;
                return Some(call);
            }
            // A worker too busy to read its queue is not broken: skip this
            // check and send the next one.
            Err(mpsc::TrySendError::Full(_)) if matches!(call.reply, Reply::Health) => {
                self.log(
                    id,
                    "Plugin IPC send queue is full; skipped a health check".into(),
                );
                self.missed_health_check(id, None);
                return None;
            }
            Err(_) => {
                let internal = !matches!(call.reply, Reply::User(..));
                report(
                    call.reply,
                    Err(Failure::Unavailable(
                        "Plugin IPC send queue is unavailable".into(),
                    )),
                );
                if internal {
                    self.reset(id, "Plugin IPC send queue is unavailable", true);
                }
                return None;
            }
        }
        if let Some(params) = ingest {
            if let Some(listener) = self.sources.get_mut(&params.ingest_id) {
                listener.credits = params.credit_window;
                listener.generation = Some(self.registry.plugins[id].worker_gen);
            }
        }
        if let Some(active) = self.active(id) {
            active.in_flight.insert(
                call.id,
                InFlight {
                    reply: call.reply,
                    method: call.method,
                    grants: call.grants,
                    deadline: Instant::now() + call.timeout,
                    cancelled: false,
                    abandoned: call.abandoned,
                },
            );
        }
        None
    }

    fn writer(&mut self, id: &str) -> Option<&SyncSender<Packet>> {
        self.active(id)?.writer.as_ref()
    }

    fn enqueue_packet(&mut self, id: &str, packet: Packet) -> bool {
        self.flush_outbound_packets(id);
        let Some(active) = self.active(id) else {
            return false;
        };
        if active.outbound_packets.is_empty() {
            if let Some(writer) = &active.writer {
                match writer.try_send(packet) {
                    Ok(()) => return true,
                    Err(mpsc::TrySendError::Full(packet)) => {
                        if active.outbound_packets.len() >= MAX_OUTBOUND_PACKETS {
                            return false;
                        }
                        active.outbound_packets.push_back(packet);
                        return true;
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => return false,
                }
            }
            return false;
        }
        if active.outbound_packets.len() >= MAX_OUTBOUND_PACKETS {
            return false;
        }
        active.outbound_packets.push_back(packet);
        true
    }

    fn flush_outbound_packets(&mut self, id: &str) {
        let Some(active) = self.active(id) else {
            return;
        };
        let Some(writer) = active.writer.as_ref() else {
            return;
        };
        while let Some(packet) = active.outbound_packets.pop_front() {
            match writer.try_send(packet) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(packet)) => {
                    active.outbound_packets.push_front(packet);
                    break;
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    active.outbound_packets.clear();
                    break;
                }
            }
        }
    }

    fn packet(
        &mut self,
        id: &str,
        message: RpcMessage,
        msg_id: u64,
        attachments: Attachments,
    ) -> Result<()> {
        self.writer(id)
            .context("Plugin IPC is disconnected")?
            .try_send(Packet {
                message,
                msg_id,
                attachments,
            })
            .map_err(|_| anyhow!("Plugin IPC is busy"))
    }

    /// Stops waiting for an in-flight request and asks the worker to cancel
    /// it, without waiting for the worker to confirm.
    fn forget_in_flight(&mut self, id: &str, request: u64) {
        if let Some(active) = self.active(id) {
            active.in_flight.remove(&request);
        }
        let params = CancelParams {
            request_id: RpcId::Number(request),
        };
        let _ = self.enqueue_packet(
            id,
            Packet {
                message: RpcMessage::Notification(RpcNotification::new(
                    CANCEL_REQUEST,
                    json!(params),
                )),
                msg_id: 0,
                attachments: Vec::new(),
            },
        );
    }

    fn cancel(&mut self, id: &str, request: u64, now: Instant) {
        let Some(worker) = self.workers.get_mut(id) else {
            return;
        };
        if let Some(index) = worker.waiting.iter().position(|call| call.id == request) {
            if let Some(call) = worker.waiting.remove(index) {
                report(call.reply, Err(Failure::Cancelled));
            }
            return;
        }
        let Some(call) = worker
            .active
            .as_mut()
            .and_then(|active| active.in_flight.get_mut(&request))
        else {
            return;
        };
        if call.cancelled {
            return;
        }
        call.cancelled = true;
        call.grants.clear();
        call.deadline = now + GRACE;
        let params = CancelParams {
            request_id: RpcId::Number(request),
        };
        let notification = RpcNotification::new(CANCEL_REQUEST, json!(params));
        let _ = self.packet(id, RpcMessage::Notification(notification), 0, Vec::new());
    }

    fn io(&mut self, id: &str, event: TransportEvent) {
        if let TransportEvent::Log(line) = event {
            self.log(id, line);
            return;
        }
        let Some(active) = self.active(id) else {
            return;
        };
        match event {
            TransportEvent::Connected(writer) => {
                active.writer = Some(writer);
                let plugin = &self.registry.plugins[id];
                let params = PluginHelloParams {
                    protocol_version: PROTOCOL_VERSION,
                    host_version: env!("CARGO_PKG_VERSION").into(),
                    plugin_id: id.into(),
                    alias: plugin.alias.to_string(),
                    data_dir: plugin.data_dir.to_string_lossy().into(),
                    token: None,
                    host_capabilities: vec![
                        CAPABILITY_RESOURCE_SCHEDULER_V1.into(),
                        spatial_api::CAPABILITY_SEMANTIC_DISCOVERY.into(),
                        CAPABILITY_REACTIVE_SESSIONS_V1.into(),
                    ],
                };
                let timeout = self.workers[id].startup_timeout;
                self.internal_with_timeout(id, PLUGIN_HELLO, json!(params), timeout, Reply::Hello);
            }
            TransportEvent::Frame(frame) if frame.kind == FrameKind::JsonRpc => {
                match frame.decode_json_rpc() {
                    Ok(message) => self.rpc(id, message, frame.reservation.map(Arc::new)),
                    Err(error) => self.log(id, error.to_string()),
                }
            }
            TransportEvent::Frame(_) => {}
            TransportEvent::Closed(reason) => self.reset(id, &reason, true),
            TransportEvent::Log(_) => unreachable!(),
        }
    }

    fn configure(&mut self, id: &str) {
        let plugin = &self.registry.plugins[id];
        let params = PluginConfigureParams {
            settings: plugin.settings.clone(),
            config_rev: plugin.config_rev,
        };
        let timeout = self.workers[id].startup_timeout;
        let active = self.active(id).expect("configuring worker");
        debug_assert!(active.in_flight_config_rev.is_none());
        active.in_flight_config_rev = Some(params.config_rev);
        active.ready = false;
        active.deadline = Instant::now() + timeout;
        active.missed_checks = 0;
        active.missed_requests.clear();
        let plugin = self.registry.plugins.get_mut(id).expect("known plugin");
        plugin.status = PluginStatus::Starting;
        plugin.missed_health = None;
        self.internal_with_timeout(
            id,
            PLUGIN_CONFIGURE,
            json!(params),
            timeout,
            Reply::Configure,
        );
    }

    fn rpc(&mut self, id: &str, message: RpcMessage, reservation: Option<Arc<MemoryReservation>>) {
        match message {
            RpcMessage::Response(response) if response.jsonrpc == "2.0" => {
                let Some(request) = response.id.as_u64() else {
                    return;
                };
                let Some(call) = self
                    .active(id)
                    .and_then(|active| active.in_flight.remove(&request))
                else {
                    // A late answer to a missed health check shows that the
                    // worker is responding again. A cancellation notice does
                    // not, and what a late answer reports is stale: the next
                    // check sets the status.
                    let late_health = self.active(id).is_some_and(|active| {
                        let position = active
                            .missed_requests
                            .iter()
                            .position(|&missed| missed == request);
                        position
                            .and_then(|index| active.missed_requests.remove(index))
                            .is_some()
                    });
                    let cancelled = response
                        .error
                        .as_ref()
                        .is_some_and(|error| error.code == RpcError::CANCELLED);
                    if late_health && !cancelled {
                        self.health_answered(id);
                    }
                    return;
                };
                if matches!(call.reply, Reply::User(..)) {
                    // A worker that answers a call, even a cancelled one, is
                    // not hung.
                    self.workers
                        .get_mut(id)
                        .expect("known worker")
                        .hung_restarts = 0;
                }
                let result = if call.cancelled {
                    Err(Failure::Cancelled)
                } else if let Some(error) = response.error {
                    Err(match error.code {
                        RpcError::CANCELLED => Failure::Cancelled,
                        RpcError::METHOD_NOT_FOUND => Failure::MethodNotFound(error.message),
                        RpcError::FRAME_TOO_LARGE => Failure::ResponseTooLarge(error.message),
                        RpcError::PERMISSION_DENIED
                        | RpcError::STALE_COORD_REVISION
                        | RpcError::UNPROJECT_UNSUPPORTED
                        | RpcError::INVALID_SOURCE_PATH
                        | RpcError::APPROVAL_REQUIRED
                        | RpcError::FRAME_NOT_CACHED => Failure::Protocol {
                            code: error.code,
                            message: error.message,
                        },
                        _ => Failure::Rejected(error.message),
                    })
                } else {
                    Ok(response.result.unwrap_or(Value::Null))
                };
                match call.reply {
                    Reply::Hello => match result.and_then(decode::<PluginHelloResult>) {
                        Ok(hello) if hello.protocol_version == PROTOCOL_VERSION => {
                            let crawler = hello.capabilities.iter().any(|capability| {
                                capability
                                    == spatial_plugin_protocol::PLUGIN_CAPABILITY_IMAGE_CRAWLER
                            });
                            let data = &self.registry.plugins[id].data_dir;
                            if let Err(error) = crate::discovery::mark_crawler(data, crawler) {
                                eprintln!("Cannot remember crawler capability of {id}: {error}");
                            }
                            if let Some(active) = self.active(id) {
                                active.capabilities = hello.capabilities.into_iter().collect();
                            }
                            self.configure(id);
                        }
                        _ => {
                            self.reset(id, "Plugin rejected protocol handshake", true);
                        }
                    },
                    Reply::Configure => {
                        let current = self.registry.plugins[id].config_rev;
                        let active = self.active(id).expect("configuring worker");
                        let revision = active.in_flight_config_rev.take().expect("sent revision");
                        if result.is_ok() {
                            active.configured_rev = Some(revision);
                        }
                        if revision != current {
                            self.configure(id);
                        } else if let Err(error) = result {
                            self.reset(id, &error.to_string(), true);
                        } else if active.configured_rev == Some(current) {
                            let wants_config_panel =
                                active.capabilities.contains(PLUGIN_CAPABILITY_CONFIG_PANEL);
                            active.ready = true;
                            let settings = {
                                let plugin =
                                    self.registry.plugins.get_mut(id).expect("known plugin");
                                plugin.status = PluginStatus::Running;
                                plugin.message = None;
                                plugin.settings.clone()
                            };
                            let configured = self.startup_timeout;
                            let worker = self.workers.get_mut(id).expect("known worker");
                            worker.startup_timeout = configured;
                            worker.capped_starts = 0;
                            self.bump_plugins_rev();
                            if wants_config_panel {
                                self.internal(
                                    id,
                                    PLUGIN_CONFIG_PANEL,
                                    json!(PluginConfigPanelParams { settings }),
                                    Reply::ConfigPanel {
                                        config_rev: current,
                                    },
                                );
                            }
                        }
                    }
                    Reply::ConfigPanel { config_rev } => {
                        if self
                            .registry
                            .plugins
                            .get(id)
                            .is_some_and(|plugin| plugin.config_rev == config_rev)
                        {
                            match result.and_then(decode::<ControlPanel>) {
                                Ok(panel) => {
                                    self.registry
                                        .dynamic_config_panels
                                        .insert(id.to_owned(), panel);
                                    self.bump_plugins_rev();
                                }
                                Err(error) => {
                                    self.log(id, format!("plugin.config_panel failed: {error}"));
                                }
                            }
                        }
                    }
                    Reply::ResourceReclaim {
                        worker_gen,
                        gpu_index,
                    } => {
                        match result.and_then(decode::<ResourceReclaimResult>) {
                            Ok(reclaim) => {
                                if let Some(scheduler) = self.scheduler.clone() {
                                    scheduler.complete_reclaim(
                                        id,
                                        worker_gen,
                                        gpu_index,
                                        reclaim,
                                        Instant::now(),
                                    );
                                }
                            }
                            Err(error) => {
                                self.fail_reclaim(id, worker_gen, gpu_index, &error.to_string());
                            }
                        }
                        self.drain_broker_actions();
                    }
                    Reply::ResourcePause { worker_gen, seq } => {
                        if let Some(scheduler) = self.scheduler.clone() {
                            match result.and_then(decode::<ResourcePauseResult>) {
                                Ok(paused) => {
                                    scheduler.complete_pause(
                                        id,
                                        worker_gen,
                                        seq,
                                        paused,
                                        Instant::now(),
                                    );
                                }
                                Err(error) => {
                                    scheduler.fail_pause(id, worker_gen, seq, error.to_string());
                                }
                            }
                        }
                        self.drain_broker_actions();
                    }
                    Reply::Health => {
                        if !matches!(result, Err(Failure::Cancelled)) {
                            self.health_answered(id);
                        }
                        match result.and_then(decode::<PluginHealthResult>) {
                            Ok(health) if self.active(id).is_some_and(|active| active.ready) => {
                                let plugin =
                                    self.registry.plugins.get_mut(id).expect("known plugin");
                                let status = if health.ok {
                                    PluginStatus::Running
                                } else {
                                    PluginStatus::Error
                                };
                                if plugin.status != status || plugin.message != health.message {
                                    plugin.status = status;
                                    plugin.message = health.message;
                                    self.bump_plugins_rev();
                                }
                            }
                            Ok(_) => {}
                            Err(error) => self.log(id, error.to_string()),
                        }
                    }
                    reply => report(reply, result),
                }
                self.pump(id);
            }
            RpcMessage::Notification(note) if note.jsonrpc == "2.0" => {
                self.notification(id, note, reservation)
            }
            RpcMessage::Request(request) if request.jsonrpc == "2.0" => {
                match request.method.as_str() {
                    "host.read_item" => self.read_item(id, request),
                    HOST_CATALOG_SNAPSHOT => self.catalog_snapshot(id, request),
                    HOST_RESOURCE_ACQUIRE => self.host_resource_acquire(id, request),
                    HOST_RESOURCE_UPDATE => self.host_resource_update(id, request),
                    HOST_RESOURCE_RENEW => self.host_resource_renew(id, request),
                    HOST_RESOURCE_RELEASE => self.host_resource_release(id, request),
                    HOST_RESOURCE_QUERY | "host.resource_snapshot" => {
                        self.host_resource_query(id, request)
                    }
                    HOST_UNPROJECT => self.host_unproject(id, request),
                    HOST_SESSION_POINTS_UPSERT => self.host_session_points_upsert(id, request),
                    HOST_SESSION_POINTS_REMOVE => self.host_session_points_remove(id, request),
                    HOST_ENSURE_LOCAL_SOURCE => self.host_ensure_local_source(id, request),
                    HOST_CHANNEL_PUBLISH => self.host_channel_publish(id, request),
                    CANCEL_REQUEST => {
                        let response = RpcResponse::ok(request.id.clone(), Value::Null);
                        self.handle_plugin_cancel(id, request.params);
                        let _ = self.enqueue_packet(
                            id,
                            Packet {
                                message: RpcMessage::Response(response),
                                msg_id: 0,
                                attachments: Vec::new(),
                            },
                        );
                    }
                    _ => {
                        let response = RpcResponse::err(
                            request.id,
                            RpcError::new(RpcError::METHOD_NOT_FOUND, "Unknown host RPC"),
                        );
                        let _ = self.enqueue_packet(
                            id,
                            Packet {
                                message: RpcMessage::Response(response),
                                msg_id: 0,
                                attachments: Vec::new(),
                            },
                        );
                    }
                }
            }
            _ => {}
        }
    }

    fn notification(
        &mut self,
        id: &str,
        note: RpcNotification,
        reservation: Option<Arc<MemoryReservation>>,
    ) {
        match note.method.as_str() {
            SOURCE_ITEMS => {
                let Ok(batch) = serde_json::from_value::<SourceItemsBatchParams>(note.params)
                else {
                    return;
                };
                let generation = self.registry.plugins[id].worker_gen;
                let Some(listener) = self.sources.get_mut(&batch.ingest_id) else {
                    return;
                };
                if listener.plugin_id != id
                    || listener.credits == 0
                    || listener.last_seq.is_some_and(|seq| seq >= batch.seq)
                {
                    return;
                }
                listener.credits -= 1;
                listener.last_seq = Some(batch.seq);
                listener.queued.push_back(Event::Source {
                    plugin_id: id.into(),
                    generation,
                    batch,
                    reservation,
                });
                self.flush_sources();
            }
            ACTION_UPDATE => {
                let Ok(update) = serde_json::from_value::<ActionUpdate>(note.params) else {
                    return;
                };
                let Some(listener) = self
                    .action_listeners
                    .get(&update.job_id)
                    .filter(|listener| listener.plugin_id == id)
                else {
                    return;
                };
                if update.state.status == ActionJobStatus::Unknown {
                    return;
                }
                let terminal = update.state.status != ActionJobStatus::Running;
                *listener.latest.lock().expect("action update") = Some(update.state);
                let _ = listener.wake.try_send(());
                if terminal {
                    self.action_listeners.remove(&update.job_id);
                }
            }
            PLUGIN_ACTIVITY => {
                if let Ok(mut notice) = serde_json::from_value::<PluginActivityNotice>(note.params)
                {
                    if !self
                        .registry
                        .plugins
                        .get(id)
                        .is_some_and(|plugin| plugin.manifest.permissions.gpu)
                    {
                        if let Some(demand) = &mut notice.resource_demand {
                            demand.vram_mib = 0;
                            demand.already_resident_vram_mib = 0;
                            demand.gpu_exclusive = false;
                        }
                    }
                    self.record_activity(id, notice);
                }
            }
            CANCEL_REQUEST => {
                self.handle_plugin_cancel(id, note.params);
            }
            HOST_REACTIVE_PANEL_UPDATE => {
                if let Ok(params) = serde_json::from_value::<ReactivePanelUpdateParams>(note.params)
                {
                    if let Some(catalog) = self.catalog.clone() {
                        catalog.reactive_panel_update(id.to_owned(), params);
                    }
                }
            }
            "plugin.log" => {
                if let (Some(level), Some(message)) = (
                    note.params["level"].as_str(),
                    note.params["message"].as_str(),
                ) {
                    self.log(id, format!("{level}: {message}"));
                }
            }
            _ => {}
        }
    }

    fn reply_host_rpc(&mut self, id: &str, response: RpcResponse) {
        let _ = self.enqueue_packet(
            id,
            Packet {
                message: RpcMessage::Response(response),
                msg_id: 0,
                attachments: Vec::new(),
            },
        );
    }

    fn drain_broker_actions(&mut self) {
        for _ in 0..16 {
            let Some(actions) = self
                .scheduler
                .as_ref()
                .map(Scheduler::drain_broker_actions)
                .filter(|actions| !actions.is_empty())
            else {
                break;
            };
            for action in actions {
                match action {
                    BrokerAction::ReplyAcquire {
                        plugin_id,
                        worker_gen,
                        rpc_id,
                        result,
                    } => {
                        if self
                            .registry
                            .plugins
                            .get(&plugin_id)
                            .is_some_and(|plugin| plugin.worker_gen == worker_gen)
                        {
                            self.reply_host_rpc(&plugin_id, RpcResponse::ok(rpc_id, json!(result)));
                        }
                    }
                    BrokerAction::SendReclaim {
                        plugin_id,
                        worker_gen,
                        params,
                        timeout,
                    } => {
                        let can_send = self
                            .registry
                            .plugins
                            .get(&plugin_id)
                            .is_some_and(|plugin| plugin.worker_gen == worker_gen)
                            && self.active(&plugin_id).is_some_and(|active| active.ready);
                        if can_send {
                            let gpu_index = params.gpu_index;
                            self.internal_with_timeout(
                                &plugin_id,
                                PLUGIN_RESOURCE_RECLAIM,
                                json!(params),
                                timeout,
                                Reply::ResourceReclaim {
                                    worker_gen,
                                    gpu_index,
                                },
                            );
                        } else {
                            self.fail_reclaim(
                                &plugin_id,
                                worker_gen,
                                params.gpu_index,
                                "Worker unavailable for reclaim",
                            );
                        }
                    }
                    BrokerAction::SendPause {
                        plugin_id,
                        worker_gen,
                        params,
                        timeout,
                    } => {
                        let can_send = self
                            .registry
                            .plugins
                            .get(&plugin_id)
                            .is_some_and(|plugin| plugin.worker_gen == worker_gen)
                            && self.active(&plugin_id).is_some();
                        if can_send {
                            let seq = params.seq;
                            self.internal_with_timeout(
                                &plugin_id,
                                PLUGIN_RESOURCE_PAUSE,
                                json!(params),
                                timeout,
                                Reply::ResourcePause { worker_gen, seq },
                            );
                        } else if let Some(scheduler) = self.scheduler.clone() {
                            scheduler.fail_pause(
                                &plugin_id,
                                worker_gen,
                                params.seq,
                                "Worker unavailable for pause".into(),
                            );
                        }
                    }
                    BrokerAction::SendResume {
                        plugin_id,
                        worker_gen,
                        params,
                    } => {
                        if self
                            .registry
                            .plugins
                            .get(&plugin_id)
                            .is_some_and(|plugin| plugin.worker_gen == worker_gen)
                            && self.active(&plugin_id).is_some()
                        {
                            let _ = self.enqueue_packet(
                                &plugin_id,
                                Packet {
                                    message: RpcMessage::Notification(RpcNotification::new(
                                        PLUGIN_RESOURCE_RESUME,
                                        json!(params),
                                    )),
                                    msg_id: 0,
                                    attachments: Vec::new(),
                                },
                            );
                        }
                    }
                    BrokerAction::ResetPlugin {
                        plugin_id,
                        worker_gen,
                        reason,
                    } => {
                        if self
                            .registry
                            .plugins
                            .get(&plugin_id)
                            .is_some_and(|plugin| plugin.worker_gen == worker_gen)
                            && self.active(&plugin_id).is_some()
                        {
                            self.reset(&plugin_id, &reason, true);
                        }
                    }
                    BrokerAction::SetHostYield { notice } => {
                        self.record_activity(HOST_SCHEDULER_ACTIVITY_ID, notice);
                    }
                    BrokerAction::ClearHostYield => {
                        self.record_activity(
                            HOST_SCHEDULER_ACTIVITY_ID,
                            PluginActivityNotice::default(),
                        );
                    }
                }
            }
        }
    }

    fn fail_reclaim(&mut self, plugin_id: &str, worker_gen: u64, gpu_index: u16, reason: &str) {
        let Some(scheduler) = self.scheduler.clone() else {
            return;
        };
        let snapshot = scheduler.resources_snapshot(gpu_index);
        let (retained_vram_mib, retained_ram_mib) = snapshot
            .retained_caches
            .iter()
            .find(|entry| entry.plugin_id == plugin_id && entry.gpu_index == gpu_index)
            .map_or((0, 0), |entry| {
                (entry.retained_vram_mib, entry.retained_ram_mib)
            });
        scheduler.complete_reclaim(
            plugin_id,
            worker_gen,
            gpu_index,
            ResourceReclaimResult {
                released_vram_mib: 0,
                retained_vram_mib,
                retained_ram_mib,
                retry_after_ms: Some(RECLAIM_TIMEOUT_COOLDOWN.as_millis() as u64),
                message: Some(reason.to_owned()),
            },
            Instant::now(),
        );
    }

    fn acquire_caller(&mut self, id: &str, rpc_id: RpcId) -> Option<AcquireCaller> {
        let plugin = self.registry.plugins.get(id)?;
        let alias = plugin.alias.to_string();
        let worker_gen = plugin.worker_gen;
        let can_gpu = plugin.manifest.permissions.gpu;
        let (can_pause, can_reclaim) = self.active(id).map_or((false, false), |active| {
            (
                active
                    .capabilities
                    .contains(PLUGIN_CAPABILITY_RESOURCE_PAUSE),
                active
                    .capabilities
                    .contains(PLUGIN_CAPABILITY_RESOURCE_RECLAIM),
            )
        });
        Some(AcquireCaller {
            plugin_id: id.to_owned(),
            alias,
            worker_gen,
            rpc_id,
            can_gpu,
            can_pause,
            can_reclaim,
        })
    }

    fn host_resource_acquire(&mut self, id: &str, request: RpcRequest) {
        let Some(scheduler) = self.scheduler.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INTERNAL_ERROR, "Resource scheduler unavailable"),
                ),
            );
            return;
        };
        let Ok(mut params) = serde_json::from_value::<ResourceAcquireParams>(request.params) else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid resource acquire parameters",
                    ),
                ),
            );
            return;
        };
        if params.session.is_none() {
            if let Some(session_id) = params.session_id.as_deref() {
                params.session = self
                    .catalog
                    .as_ref()
                    .and_then(|catalog| catalog.session_numeric_id(session_id));
            }
        }
        let Some(caller) = self.acquire_caller(id, request.id.clone()) else {
            return;
        };
        match scheduler.acquire_resource(caller, params, Instant::now()) {
            Ok(AcquireOutcome::Immediate(result)) => {
                self.reply_host_rpc(id, RpcResponse::ok(request.id, json!(result)));
            }
            Ok(AcquireOutcome::Pending) => {}
            Err(error) => {
                self.reply_host_rpc(
                    id,
                    RpcResponse::err(request.id, RpcError::new(error.code, error.message)),
                );
            }
        }
        self.drain_broker_actions();
    }

    fn host_resource_update(&mut self, id: &str, request: RpcRequest) {
        let Some(scheduler) = self.scheduler.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INTERNAL_ERROR, "Resource scheduler unavailable"),
                ),
            );
            return;
        };
        let Ok(params) = serde_json::from_value::<ResourceUpdateParams>(request.params) else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid resource update parameters",
                    ),
                ),
            );
            return;
        };
        let Some(caller) = self.acquire_caller(id, request.id.clone()) else {
            return;
        };
        match scheduler.update_resource(caller, params, Instant::now()) {
            Ok(AcquireOutcome::Immediate(result)) => {
                self.reply_host_rpc(id, RpcResponse::ok(request.id, json!(result)));
            }
            Ok(AcquireOutcome::Pending) => {}
            Err(error) => {
                self.reply_host_rpc(
                    id,
                    RpcResponse::err(request.id, RpcError::new(error.code, error.message)),
                );
            }
        }
        self.drain_broker_actions();
    }

    fn host_resource_renew(&mut self, id: &str, request: RpcRequest) {
        let Some(scheduler) = self.scheduler.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INTERNAL_ERROR, "Resource scheduler unavailable"),
                ),
            );
            return;
        };
        let Ok(params) = serde_json::from_value::<ResourceRenewParams>(request.params) else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid resource renew parameters",
                    ),
                ),
            );
            return;
        };
        let worker_gen = self.registry.plugins[id].worker_gen;
        let result = scheduler.renew_resource(id, worker_gen, params, Instant::now());
        self.reply_host_rpc(id, RpcResponse::ok(request.id, json!(result)));
    }

    fn host_resource_release(&mut self, id: &str, request: RpcRequest) {
        let Some(scheduler) = self.scheduler.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INTERNAL_ERROR, "Resource scheduler unavailable"),
                ),
            );
            return;
        };
        let params = if request.params.is_null() {
            Ok(ResourceReleaseParams::default())
        } else {
            serde_json::from_value::<ResourceReleaseParams>(request.params)
        };
        let Ok(params) = params else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid resource release parameters",
                    ),
                ),
            );
            return;
        };
        let plugin = &self.registry.plugins[id];
        let alias = plugin.alias.to_string();
        let worker_gen = plugin.worker_gen;
        let can_reclaim = self.active(id).is_some_and(|active| {
            active
                .capabilities
                .contains(PLUGIN_CAPABILITY_RESOURCE_RECLAIM)
        });
        let result = scheduler.release_resource_with_caps(
            id,
            &alias,
            worker_gen,
            can_reclaim,
            params,
            Instant::now(),
        );
        self.reply_host_rpc(id, RpcResponse::ok(request.id, json!(result)));
        self.drain_broker_actions();
    }

    fn host_resource_query(&mut self, id: &str, request: RpcRequest) {
        let Some(scheduler) = self.scheduler.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INTERNAL_ERROR, "Resource scheduler unavailable"),
                ),
            );
            return;
        };
        let params = if request.params.is_null() {
            Ok(ResourceQueryParams::default())
        } else {
            serde_json::from_value::<ResourceQueryParams>(request.params)
        };
        let Ok(params) = params else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid resource query parameters",
                    ),
                ),
            );
            return;
        };
        match scheduler.query_resources(Some(id), params, Instant::now()) {
            Ok(result) => self.reply_host_rpc(id, RpcResponse::ok(request.id, json!(result))),
            Err(error) => self.reply_host_rpc(
                id,
                RpcResponse::err(request.id, RpcError::new(error.code, error.message)),
            ),
        }
    }

    fn handle_plugin_cancel(&mut self, id: &str, params: Value) {
        let Ok(cancel) = serde_json::from_value::<CancelParams>(params) else {
            return;
        };
        let Some(worker_gen) = self
            .registry
            .plugins
            .get(id)
            .map(|plugin| plugin.worker_gen)
        else {
            return;
        };
        if let Some(scheduler) = self.scheduler.clone() {
            scheduler.cancel_waiter(id, worker_gen, &cancel.request_id, Instant::now());
            self.drain_broker_actions();
        }
        if let Some(catalog) = self.catalog.clone() {
            catalog.cancel_host_rpc(id.to_owned(), worker_gen, cancel.request_id);
        }
    }

    fn prune_channel_windows(&mut self, now: Instant) {
        self.channel_publish_windows.retain(|_, window| {
            while window
                .front()
                .is_some_and(|t| now.saturating_duration_since(*t) >= Duration::from_secs(1))
            {
                window.pop_front();
            }
            !window.is_empty()
        });
        self.channel_hop_windows.retain(|_, window| {
            while window
                .front()
                .is_some_and(|t| now.saturating_duration_since(*t) >= CHANNEL_BOUNCE_WINDOW)
            {
                window.pop_front();
            }
            !window.is_empty()
        });
    }

    fn host_channel_publish(&mut self, id: &str, request: RpcRequest) {
        let Ok(params) = serde_json::from_value::<ChannelPublishParams>(request.params) else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid channel publish parameters",
                    ),
                ),
            );
            return;
        };
        if !valid_channel_name(&params.channel)
            || params.session_id.is_empty()
            || params.session_id.len() > 128
        {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid channel name or session_id",
                    ),
                ),
            );
            return;
        }
        let payload_len = serde_json::to_vec(&params.payload).map_or(usize::MAX, |b| b.len());
        if payload_len > MAX_CHANNEL_PAYLOAD_BYTES {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Channel payload exceeds 64 KiB limit",
                    ),
                ),
            );
            return;
        }
        let now = Instant::now();
        if self.channel_hop_windows.len() > 256 || self.channel_publish_windows.len() > 256 {
            self.prune_channel_windows(now);
        }
        let pub_window = self
            .channel_publish_windows
            .entry(id.to_owned())
            .or_default();
        while pub_window
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) >= Duration::from_secs(1))
        {
            pub_window.pop_front();
        }
        if pub_window.len() >= CHANNEL_RATE_LIMIT_PER_SEC {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_REQUEST,
                        "Channel publish rate limit exceeded",
                    ),
                ),
            );
            return;
        }
        let hop_key = (params.session_id.clone(), params.channel.clone());
        let hop_window = self.channel_hop_windows.entry(hop_key).or_default();
        while hop_window
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) >= CHANNEL_BOUNCE_WINDOW)
        {
            hop_window.pop_front();
        }
        if hop_window.len() >= CHANNEL_BOUNCE_LIMIT {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_REQUEST,
                        "Channel publish cycle limit exceeded",
                    ),
                ),
            );
            return;
        }
        pub_window.push_back(now);
        hop_window.push_back(now);

        let targets: Vec<String> = self
            .registry
            .plugins
            .iter()
            .filter(|(target_id, plugin)| {
                target_id.as_str() != id
                    && plugin.enabled
                    && plugin.manifest.has_host_worker()
                    && plugin
                        .manifest
                        .subscribe_channels
                        .iter()
                        .any(|ch| ch == &params.channel)
            })
            .map(|(target_id, _)| target_id.clone())
            .collect();
        let event = ChannelEventParams {
            session_id: params.session_id,
            channel: params.channel,
            publisher_plugin_id: id.to_owned(),
            payload: params.payload,
        };
        let event_json = json!(event);
        let mut delivered = 0usize;
        for target in targets {
            if self.active(&target).is_some_and(|active| active.ready)
                && self.enqueue_packet(
                    &target,
                    Packet {
                        message: RpcMessage::Notification(RpcNotification::new(
                            PLUGIN_CHANNEL_EVENT,
                            event_json.clone(),
                        )),
                        msg_id: 0,
                        attachments: Vec::new(),
                    },
                )
            {
                delivered += 1;
            }
        }
        self.reply_host_rpc(
            id,
            RpcResponse::ok(request.id, json!(ChannelPublishResult { delivered })),
        );
    }

    fn host_unproject(&mut self, id: &str, request: RpcRequest) {
        let Ok(params) = serde_json::from_value::<HostUnprojectParams>(request.params) else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid host.unproject parameters",
                    ),
                ),
            );
            return;
        };
        let Some(catalog) = self.catalog.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INVALID_PARAMS, "Unknown or expired session"),
                ),
            );
            return;
        };
        let plugin = &self.registry.plugins[id];
        let routed = catalog.unproject(
            id.to_owned(),
            plugin.worker_gen,
            plugin.manifest.permissions.catalog_read,
            request.id.clone(),
            params,
        );
        if !routed {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INVALID_PARAMS, "Unknown or expired session"),
                ),
            );
        }
    }

    fn host_session_points_upsert(&mut self, id: &str, request: RpcRequest) {
        let plugin = &self.registry.plugins[id];
        if !(plugin.enabled && plugin.manifest.permissions.session_points) {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::PERMISSION_DENIED,
                        "Plugin lacks `session_points` permission",
                    ),
                ),
            );
            return;
        }
        let Ok(params) = serde_json::from_value::<SessionPointsUpsertParams>(request.params) else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid host.session_points_upsert parameters",
                    ),
                ),
            );
            return;
        };
        let Some(catalog) = self.catalog.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INVALID_PARAMS, "Unknown or expired session"),
                ),
            );
            return;
        };
        let routed = catalog.upsert_session_points(
            id.to_owned(),
            plugin.alias.to_string(),
            plugin.data_dir.clone(),
            plugin.worker_gen,
            request.id.clone(),
            params,
        );
        if !routed {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INVALID_PARAMS, "Unknown or expired session"),
                ),
            );
        }
    }

    fn host_session_points_remove(&mut self, id: &str, request: RpcRequest) {
        let plugin = &self.registry.plugins[id];
        if !(plugin.enabled && plugin.manifest.permissions.session_points) {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::PERMISSION_DENIED,
                        "Plugin lacks `session_points` permission",
                    ),
                ),
            );
            return;
        }
        let Ok(params) = serde_json::from_value::<SessionPointsRemoveParams>(request.params) else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid host.session_points_remove parameters",
                    ),
                ),
            );
            return;
        };
        let Some(catalog) = self.catalog.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INVALID_PARAMS, "Unknown or expired session"),
                ),
            );
            return;
        };
        let routed = catalog.remove_session_points(
            id.to_owned(),
            plugin.worker_gen,
            request.id.clone(),
            params,
        );
        if !routed {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INVALID_PARAMS, "Unknown or expired session"),
                ),
            );
        }
    }

    fn host_ensure_local_source(&mut self, id: &str, request: RpcRequest) {
        let plugin = &self.registry.plugins[id];
        if !(plugin.enabled && plugin.manifest.permissions.manage_local_sources) {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::PERMISSION_DENIED,
                        "Plugin lacks `manage_local_sources` permission",
                    ),
                ),
            );
            return;
        }
        let Ok(params) = serde_json::from_value::<EnsureLocalSourceParams>(request.params) else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid host.ensure_local_source parameters",
                    ),
                ),
            );
            return;
        };
        let Some(catalog) = self.catalog.clone() else {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INVALID_PARAMS, "Unknown or expired session"),
                ),
            );
            return;
        };
        let plugin_label = if plugin.manifest.name.trim().is_empty() {
            plugin.alias.to_string()
        } else {
            plugin.manifest.name.clone()
        };
        let os_trusted = plugin.manifest.os_trusted();
        let perms_digest = permissions_digest(&plugin.manifest.permissions);
        let routed = catalog.ensure_local_source(
            id.to_owned(),
            plugin_label,
            os_trusted,
            perms_digest,
            plugin.manifest.permissions.manage_local_sources,
            plugin.worker_gen,
            request.id.clone(),
            params,
        );
        if !routed {
            self.reply_host_rpc(
                id,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INVALID_PARAMS, "Unknown or expired session"),
                ),
            );
        }
    }

    fn flush_credit(&mut self, ingest: u64) {
        let source = &self.sources[&ingest];
        let credits = source.pending_credits;
        let id = source.plugin_id.clone();
        let note = RpcNotification::new(
            "source.credit",
            json!({"ingest_id": ingest, "credits": credits}),
        );
        if self
            .packet(&id, RpcMessage::Notification(note), 0, Vec::new())
            .is_ok()
        {
            let source = self.sources.get_mut(&ingest).expect("source listener");
            source.credits = source.credits.saturating_add(credits);
            source.pending_credits = 0;
        }
    }

    fn flush_sources(&mut self) {
        for source in self.sources.values_mut() {
            if let Some((target, wake)) = self.listeners.get(&source.session) {
                let mut sent = false;
                while let Some(event) = source.queued.pop_front() {
                    match target.try_send(event) {
                        Ok(()) => sent = true,
                        Err(mpsc::TrySendError::Full(event)) => {
                            source.queued.push_front(event);
                            break;
                        }
                        Err(mpsc::TrySendError::Disconnected(_)) => {
                            source.queued.clear();
                            break;
                        }
                    }
                }
                if sent {
                    wake.wake();
                }
            }
        }
    }

    fn catalog_snapshot(&mut self, id: &str, request: RpcRequest) {
        let reply = |this: &mut Self, response| {
            let _ = this.packet(id, RpcMessage::Response(response), 0, Vec::new());
        };
        let plugin = &self.registry.plugins[id];
        if !(plugin.enabled && plugin.manifest.permissions.catalog_read) {
            reply(
                self,
                RpcResponse::err(request.id, RpcError::new(-32001, "access denied")),
            );
            return;
        }
        let generation = plugin.worker_gen;
        let params = if request.params.is_null() {
            Ok(CatalogSnapshotParams::default())
        } else {
            serde_json::from_value::<CatalogSnapshotParams>(request.params)
        };
        let Ok(params) = params else {
            reply(
                self,
                RpcResponse::err(
                    request.id,
                    RpcError::new(
                        RpcError::INVALID_PARAMS,
                        "Invalid catalog snapshot parameters",
                    ),
                ),
            );
            return;
        };
        let Some(catalog) = self.catalog.clone() else {
            reply(self, RpcResponse::ok(request.id, Value::Null));
            return;
        };
        let Some(active) = self.active(id) else {
            return;
        };
        if active.catalog_reads >= 8 {
            reply(
                self,
                RpcResponse::err(
                    request.id,
                    RpcError::new(RpcError::INTERNAL_ERROR, "Too many catalog reads"),
                ),
            );
            return;
        }
        active.catalog_reads += 1;
        let tx = self.tx.clone();
        let plugin_id = id.to_owned();
        let request_id = request.id;
        let failure_id = request_id.clone();
        let started = thread::Builder::new()
            .name("spatial-catalog-read".into())
            .spawn(move || {
                let result = catalog
                    .snapshot(params)
                    .and_then(|snapshot| Ok(serde_json::to_value(snapshot)?));
                let response = match result {
                    Ok(snapshot) => RpcResponse::ok(request_id, snapshot),
                    Err(error) => RpcResponse::err(
                        request_id,
                        RpcError::new(RpcError::INTERNAL_ERROR, error.to_string()),
                    ),
                };
                let _ = tx.send(Command::CatalogReady(plugin_id, generation, response));
            });
        if started.is_err() {
            self.active(id).expect("active worker").catalog_reads -= 1;
            reply(
                self,
                RpcResponse::err(
                    failure_id,
                    RpcError::new(RpcError::INTERNAL_ERROR, "Cannot start catalog read"),
                ),
            );
        }
    }

    fn read_item(&mut self, id: &str, request: RpcRequest) {
        let params = serde_json::from_value::<ReadItemParams>(request.params);
        let authorization = params.ok().and_then(|params| {
            let active = self.active(id)?;
            if active.reads >= 2 || request.id.as_u64().is_none() {
                return None;
            }
            let (&call, grant) = active
                .in_flight
                .iter()
                .filter(|(_, call)| {
                    call.method == ENRICH_BATCH
                        && !call.cancelled
                        && !call.abandoned.load(Ordering::Acquire)
                })
                .find_map(|(id, call)| {
                    call.grants
                        .iter()
                        .find(|grant| {
                            grant.item_id == params.item_id && grant.repr_index == params.repr_index
                        })
                        .map(|grant| (id, grant))
                })?;
            active.reads += 1;
            Some((call, grant.clone(), params.max_bytes))
        });
        let Some((call, grant, limit)) = authorization else {
            self.read_response(id, request.id, String::new(), None);
            return;
        };
        let generation = self.registry.plugins[id].worker_gen;
        let tx = self.tx.clone();
        let id = id.to_owned();
        thread::spawn(move || {
            let bytes = read_grant(&grant, limit);
            let _ = tx.send(Command::ReadReady(
                id, generation, call, request.id, grant.mime, bytes,
            ));
        });
    }

    fn read_response(&mut self, id: &str, request: RpcId, mime: String, bytes: Option<Vec<u8>>) {
        if let (Some(msg_id), Some(bytes)) = (request.as_u64(), bytes) {
            let response = RpcResponse::ok(
                request,
                json!({"mime": mime, "size": bytes.len(), "attachment_id": 0}),
            );
            let _ = self.enqueue_packet(
                id,
                Packet {
                    message: RpcMessage::Response(response),
                    msg_id,
                    attachments: vec![(0, bytes)],
                },
            );
        } else {
            let response = RpcResponse::err(request, RpcError::new(-32001, "access denied"));
            self.reply_host_rpc(id, response);
        }
    }
}

fn permissions_digest(permissions: &spatial_plugin_protocol::PluginPermissions) -> String {
    let bytes = serde_json::to_vec(permissions).unwrap_or_default();
    hex::encode(Sha256::digest(bytes))
}

fn report(reply: Reply, result: CallResult) {
    if let Reply::User(reply, wake) = reply {
        let _ = reply.send(result);
        if let Some(wake) = wake {
            wake.wake();
        }
    }
}

fn next_startup_timeout(spent: Duration, configured: Duration) -> Duration {
    (spent * 2).min(configured * MAX_STARTUP_GROWTH)
}

fn record_crash(crashes: &mut VecDeque<Instant>, now: Instant) -> bool {
    while crashes
        .front()
        .is_some_and(|first| now.duration_since(*first) >= CRASH_WINDOW)
    {
        crashes.pop_front();
    }
    crashes.push_back(now);
    crashes.len() >= 5
}

/// Grant reads run on every platform; the rest of the tests drive a Unix
/// worker script.
#[cfg(test)]
mod grant_tests {
    use super::*;
    use std::fs;

    /// Puts another file with the same size and modification time at `path`.
    fn replace_keeping_size_and_mtime(path: &Path, contents: &[u8]) {
        let replacement = path.with_extension("replacement");
        fs::write(&replacement, contents).unwrap();
        let mtime = fs::metadata(path).unwrap().modified().unwrap();
        fs::File::options()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        fs::rename(&replacement, path).unwrap();
    }

    /// #57: a grant reads the file stamped when it was scanned, and not
    /// another file put in its place with the same size and mtime.
    #[test]
    fn a_grant_reads_the_scanned_file_and_not_one_put_in_its_place() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let path = root.join("photo.png");
        fs::write(&path, b"scanned").unwrap();
        let scanned = crate::core_builtin::file_stamp(&path).unwrap();
        let grant = ReadGrant {
            item_id: 1,
            repr_index: 0,
            path: path.clone(),
            mime: "image/png".into(),
            stamp: Some(scanned.clone()),
            roots: Arc::new(vec![root]),
            source_roots: None,
        };
        // The scan's stamp agrees with the one read_grant takes from the handle.
        assert_eq!(read_grant(&grant, None).unwrap(), b"scanned");

        replace_keeping_size_and_mtime(&path, b"swapped");
        let (
            ContentStamp::File { size, mtime_ns, .. },
            ContentStamp::File {
                size: new_size,
                mtime_ns: new_mtime_ns,
                ..
            },
        ) = (&scanned, crate::core_builtin::file_stamp(&path).unwrap())
        else {
            panic!("local files have file stamps")
        };
        assert_eq!((*size, *mtime_ns), (new_size, new_mtime_ns));
        let error = read_grant(&grant, None).unwrap_err();
        assert_eq!(error.to_string(), "access denied");
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn a_slow_start_doubles_the_startup_timeout_up_to_sixteen_times_the_configured_one() {
        let configured = Duration::from_secs(5);
        let mut timeout = configured;
        let mut seen = vec![];
        for _ in 0..6 {
            timeout = next_startup_timeout(timeout, configured);
            seen.push(timeout.as_secs());
        }
        assert_eq!(seen, [10, 20, 40, 80, 80, 80]);
    }

    const ID: &str = "builtin:fixture";

    fn actor() -> (tempfile::TempDir, Actor) {
        let scratch = tempfile::tempdir().unwrap();
        let plugin = scratch.path().join("fixture");
        let state = scratch.path().join("state");
        fs::create_dir(&plugin).unwrap();
        fs::write(
            plugin.join("spatial-plugin.toml"),
            r#"
            id = "fixture"
            version = "1.0.0"
            runtime = "rust"
            entry = "worker"
            host_api = "^1"
        "#,
        )
        .unwrap();
        let worker = plugin.join("worker");
        fs::write(&worker, "#!/bin/sh\nexec sleep 30\n").unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
        let registry = Registry::load(&state, Some(&plugin), &[]).unwrap();
        let (tx, _rx) = mpsc::sync_channel(8);
        let mut actor = Actor::new(registry, tx, SupervisorOptions::default());
        actor.start(ID);
        (scratch, actor)
    }

    fn writer(actor: &mut Actor, capacity: usize) -> Receiver<Packet> {
        let (tx, rx) = mpsc::sync_channel(capacity);
        actor.active(ID).unwrap().writer = Some(tx);
        rx
    }

    fn request(packet: Packet) -> RpcRequest {
        let RpcMessage::Request(request) = packet.message else {
            panic!("expected a request")
        };
        request
    }

    #[test]
    fn a_yield_wait_correlates_each_viewer_and_ignores_a_previous_request() {
        let mut wait = YieldWait {
            request: 11,
            remaining: BTreeSet::from([1, 2]),
        };
        wait.acknowledge(1, 10);
        assert_eq!(wait.remaining, BTreeSet::from([1, 2]));
        wait.acknowledge(1, 11);
        // A stream reattach for the same viewer does not acknowledge a second viewer.
        wait.acknowledge(1, 11);
        assert_eq!(wait.remaining, BTreeSet::from([2]));
        wait.acknowledge(2, 11);
        assert!(wait.remaining.is_empty());

        let mut next = YieldWait {
            request: 12,
            remaining: BTreeSet::from([1, 2]),
        };
        next.acknowledge(2, 11);
        next.acknowledge(2, 12);
        next.acknowledge(1, 12);
        assert!(next.remaining.is_empty());
    }

    fn user_call(reply: mpsc::Sender<CallResult>) -> Call {
        Call {
            id: 1,
            method: "test.queued".into(),
            params: Value::Null,
            attachments: Vec::new(),
            grants: Vec::new(),
            timeout: Duration::from_secs(1),
            reply: Reply::User(reply, None),
            abandoned: Default::default(),
        }
    }

    /// Starts the fixture worker if it is stopped, then lets its start-up
    /// time run out, `attempts` times.
    fn run_out_of_startup_time(actor: &mut Actor, attempts: usize) {
        for _ in 0..attempts {
            if actor.active(ID).is_none() {
                actor.tick(actor.workers[ID].next_start);
            }
            let deadline = actor.active(ID).expect("a started worker").deadline;
            actor.tick(deadline);
        }
    }

    #[test]
    fn a_worker_that_keeps_starting_slowly_is_retried_without_counting_crashes() {
        // The fixture worker stays alive and never greets the host.
        let (_scratch, mut actor) = actor();
        let (reply, replies) = mpsc::channel();
        actor
            .workers
            .get_mut(ID)
            .unwrap()
            .waiting
            .push_back(user_call(reply));
        let mut timeouts = vec![];
        for attempt in 1..=6 {
            let deadline = actor.active(ID).expect("a started worker").deadline;
            actor.tick(deadline);
            let worker = &actor.workers[ID];
            assert!(worker.active.is_none() && worker.crashes.is_empty());
            let plugin = &actor.registry.plugins[ID];
            assert!(plugin.enabled);
            assert_eq!(plugin.status, PluginStatus::Starting);
            timeouts.push(worker.startup_timeout.as_secs());
            // The queued call waits until even the longest startup time ran out.
            match replies.try_recv() {
                Err(_) => assert_ne!(attempt, 5),
                Ok(result) => {
                    assert_eq!(attempt, 5);
                    assert!(matches!(result, Err(Failure::Unavailable(_))));
                }
            }
            let restart = worker.next_start;
            actor.tick(restart);
        }
        assert_eq!(timeouts, [10, 20, 40, 80, 80, 80]);

        // The next start gets all of the grown time, and succeeding resets it.
        let packets = writer(&mut actor, 4);
        actor.configure(ID);
        let configure = request(packets.try_recv().unwrap());
        let call = &actor.active(ID).unwrap().in_flight[&configure.id.as_u64().unwrap()];
        assert!(call.deadline >= Instant::now() + Duration::from_secs(79));
        actor.rpc(
            ID,
            RpcMessage::Response(RpcResponse::ok(configure.id, Value::Null)),
            None,
        );
        assert!(actor.active(ID).unwrap().ready);
        assert_eq!(actor.workers[ID].startup_timeout, GRACE);
        assert_eq!(actor.workers[ID].capped_starts, 0);
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Running);
    }

    #[test]
    fn a_worker_that_never_finishes_starting_is_shown_as_not_responding_until_restarted() {
        // The fixture worker stays alive and never greets the host. Its
        // start-up time grows from 5 s to the 80 s cap in four attempts, and
        // three attempts at the cap then mark it as not responding.
        let (_scratch, mut actor) = actor();
        run_out_of_startup_time(&mut actor, 7);
        let plugin = &actor.registry.plugins[ID];
        assert!(plugin.enabled);
        assert_eq!(plugin.status, PluginStatus::Error);
        assert_eq!(
            plugin.message.as_deref(),
            Some("Not responding: did not start within 80s, 3 times")
        );
        let worker = &actor.workers[ID];
        assert!(worker.active.is_none() && worker.crashes.is_empty());
        assert_eq!(worker.logs.back(), plugin.message.as_ref());

        // It is not started again on its own, and calls fail straight away.
        actor.tick(Instant::now() + Duration::from_secs(3600));
        assert!(actor.workers[ID].active.is_none());
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Error);
        let (reply, replies) = mpsc::channel();
        actor.queue(ID, user_call(reply));
        assert!(matches!(
            replies.try_recv(),
            Ok(Err(Failure::Unavailable(reason))) if reason.starts_with("Not responding")
        ));
        assert!(actor.workers[ID].waiting.is_empty());

        // Restarting it starts it again, with the full grown start-up time.
        actor.admin(Admin::Restart(ID.into())).unwrap();
        actor.tick(actor.workers[ID].next_start);
        assert!(actor.active(ID).is_some());
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);
        assert_eq!(actor.workers[ID].startup_timeout, Duration::from_secs(80));

        // It gets three more attempts at the cap before it stops again, and
        // disabling and enabling it is another way to retry.
        run_out_of_startup_time(&mut actor, 2);
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);
        run_out_of_startup_time(&mut actor, 1);
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Error);
        actor.admin(Admin::Enable(ID.into(), false, false)).unwrap();
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Disabled);
        actor.admin(Admin::Enable(ID.into(), true, false)).unwrap();
        actor.tick(Instant::now() + Duration::from_secs(3600));
        assert!(actor.active(ID).is_some());
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);
    }

    #[test]
    fn updating_a_plugin_gives_a_worker_that_never_finishes_starting_three_more_attempts() {
        // Four attempts grow the start-up time to the 80 s cap, and two more
        // run out of it, one short of being marked as not responding.
        let (_scratch, mut actor) = actor();
        // Installs and updates publish the new lockfile, then apply the change.
        let update = |actor: &mut Actor| {
            let change = PluginChange {
                upserts: vec![actor.registry.plugins[ID].clone()],
                removes: Vec::new(),
                rollback_available: false,
                rollback_ids: BTreeSet::new(),
            };
            let state = actor.registry.state_dir().to_path_buf();
            let commit: CommitLock = Box::new(move || {
                let lock = crate::pkgmgr::lockfile::load_current(&state)?;
                let publication = crate::pkgmgr::lockfile::commit(&state, &lock)?;
                Ok((publication, false, BTreeSet::new()))
            });
            let outcome = actor.publish_change(change, commit).unwrap();
            assert!(matches!(outcome, PublishOutcome::Applied { .. }));
        };
        run_out_of_startup_time(&mut actor, 6);
        assert_eq!(actor.workers[ID].capped_starts, 2);
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);

        // After the update, it takes three more attempts at the cap, not one,
        // before it stops.
        update(&mut actor);
        assert_eq!(actor.workers[ID].capped_starts, 0);
        assert_eq!(actor.workers[ID].startup_timeout, Duration::from_secs(80));
        run_out_of_startup_time(&mut actor, 2);
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);
        run_out_of_startup_time(&mut actor, 1);
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Error);

        // Updating a plugin that already stopped starts it again.
        update(&mut actor);
        actor.tick(actor.workers[ID].next_start);
        assert!(actor.active(ID).is_some());
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);
    }

    #[test]
    fn latest_saved_config_is_confirmed_before_the_worker_becomes_ready() {
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 4);
        actor.configure(ID);
        let first = request(packets.try_recv().unwrap());
        let settings = ControlValues::from([(
            "mode".into(),
            spatial_api::ControlValue::Text("latest".into()),
        )]);
        actor
            .admin(Admin::Config(ID.into(), settings.clone()))
            .unwrap();

        assert!(!actor.active(ID).unwrap().ready);
        assert!(packets.try_recv().is_err());
        actor.rpc(
            ID,
            RpcMessage::Response(RpcResponse::ok(first.id, Value::Null)),
            None,
        );
        assert!(!actor.active(ID).unwrap().ready);
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);

        let latest = request(packets.try_recv().unwrap());
        assert_eq!(latest.method, PLUGIN_CONFIGURE);
        assert_eq!(
            latest.params["config_rev"],
            actor.registry.plugins[ID].config_rev
        );
        assert_eq!(latest.params["settings"], json!(settings));
        actor.rpc(
            ID,
            RpcMessage::Response(RpcResponse::ok(latest.id, Value::Null)),
            None,
        );
        assert!(actor.active(ID).unwrap().ready);
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Running);
    }

    #[test]
    fn source_credits_are_retried_without_crediting_an_unsent_packet() {
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 1);
        actor
            .packet(
                ID,
                RpcMessage::Notification(RpcNotification::new("test", Value::Null)),
                0,
                Vec::new(),
            )
            .unwrap();
        actor.command(Command::ListenSource(ID.into(), 1, 1));
        actor.command(Command::Credit(ID.into(), 1));
        actor.command(Command::Credit(ID.into(), 1));
        assert_eq!(actor.sources[&1].credits, 0);
        packets.try_recv().unwrap();

        actor.tick(Instant::now());
        let RpcMessage::Notification(note) = packets.try_recv().unwrap().message else {
            panic!("expected a credit notification");
        };
        assert_eq!(note.method, "source.credit");
        assert_eq!(note.params, json!({"ingest_id": 1, "credits": 2}));
        assert_eq!(actor.sources[&1].credits, 2);
        assert_eq!(actor.sources[&1].pending_credits, 0);
    }

    #[test]
    fn one_pump_sends_all_eligible_calls_that_fit_and_retains_the_rest() {
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 2);
        let (tx, _rx) = mpsc::channel();
        for (id, method) in [
            (1, ENRICH_BATCH),
            (2, ENRICH_BATCH),
            (3, PLUGIN_HEALTH),
            (4, PLUGIN_HEALTH),
        ] {
            actor.queue(
                ID,
                Call {
                    id,
                    method: method.into(),
                    params: Value::Null,
                    attachments: Vec::new(),
                    grants: Vec::new(),
                    timeout: GRACE,
                    reply: Reply::User(tx.clone(), None),
                    abandoned: Default::default(),
                },
            );
        }
        actor.active(ID).unwrap().ready = true;
        actor.pump(ID);
        assert_eq!(request(packets.try_recv().unwrap()).id, RpcId::Number(1));
        assert_eq!(request(packets.try_recv().unwrap()).id, RpcId::Number(3));
        assert_eq!(
            actor.workers[ID]
                .waiting
                .iter()
                .map(|call| call.id)
                .collect::<Vec<_>>(),
            [2, 4]
        );

        actor.pump(ID);
        assert_eq!(request(packets.try_recv().unwrap()).id, RpcId::Number(4));
        assert!(packets.try_recv().is_err());
        assert_eq!(actor.workers[ID].waiting[0].id, 2);
    }

    #[test]
    fn tick_prunes_expired_channel_publish_and_hop_windows() {
        let (_scratch, mut actor) = actor();
        let start = Instant::now();
        for i in 0..32 {
            actor
                .channel_publish_windows
                .entry(format!("plugin:{i}"))
                .or_default()
                .push_back(start);
            actor
                .channel_hop_windows
                .entry((format!("sess-{i}"), format!("chan.{i}")))
                .or_default()
                .push_back(start);
        }
        assert_eq!(actor.channel_publish_windows.len(), 32);
        assert_eq!(actor.channel_hop_windows.len(), 32);

        // Advance past both 1s publish window and 500ms hop window -> tick prunes all keys.
        actor.tick(start + Duration::from_secs(2));
        assert!(actor.channel_publish_windows.is_empty());
        assert!(actor.channel_hop_windows.is_empty());
    }

    fn ready(actor: &mut Actor) {
        actor.active(ID).unwrap().ready = true;
        actor.registry.plugins.get_mut(ID).unwrap().status = PluginStatus::Running;
    }

    fn assert_still_running(actor: &Actor, generation: u64) {
        let worker = &actor.workers[ID];
        assert!(worker.active.is_some(), "the worker was stopped");
        assert!(worker.crashes.is_empty(), "a crash was counted");
        let plugin = &actor.registry.plugins[ID];
        assert!(plugin.enabled);
        assert_eq!(plugin.status, PluginStatus::Running);
        assert_eq!(plugin.worker_gen, generation, "the worker was restarted");
    }

    #[test]
    fn a_live_worker_that_misses_health_checks_keeps_running_without_counting_crashes() {
        // The fixture worker stays alive and never answers.
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 64);
        ready(&mut actor);
        let generation = actor.registry.plugins[ID].worker_gen;
        // More misses than the five crashes that would disable the plugin.
        for _ in 0..6 {
            let check = actor.active(ID).unwrap().next_check;
            actor.tick(check);
            let health = request(packets.try_recv().expect("a health check"));
            assert_eq!(health.method, PLUGIN_HEALTH);
            let health = health.id.as_u64().unwrap();
            let deadline = actor.active(ID).unwrap().in_flight[&health].deadline;
            // The deadline is stamped from the real clock, behind `check`.
            let missed = deadline.max(check);
            actor.tick(missed);
            let RpcMessage::Notification(cancel) = packets.try_recv().unwrap().message else {
                panic!("expected a cancel notice")
            };
            assert_eq!(cancel.method, CANCEL_REQUEST);
            assert_eq!(cancel.params, json!({"request_id": health}));
            // Waiting out the cancellation does not turn the miss into a crash.
            actor.tick(missed + GRACE);
            assert_still_running(&actor, generation);
            assert!(!actor.active(ID).unwrap().in_flight.contains_key(&health));
            assert!(packets.try_recv().is_err());
            // A late answer is ignored.
            actor.rpc(
                ID,
                RpcMessage::Response(RpcResponse::ok(
                    RpcId::Number(health),
                    json!({"ok": false, "message": "late"}),
                )),
                None,
            );
            assert_still_running(&actor, generation);
        }
        let logs = &actor.workers[ID].logs;
        assert_eq!(
            logs.iter()
                .filter(|line| line.contains("did not answer a health check"))
                .count(),
            6,
            "{logs:?}"
        );
    }

    #[test]
    fn a_health_check_on_a_full_send_queue_is_skipped_without_counting_a_crash() {
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 1);
        ready(&mut actor);
        let generation = actor.registry.plugins[ID].worker_gen;
        actor
            .packet(
                ID,
                RpcMessage::Notification(RpcNotification::new("test.busy", Value::Null)),
                0,
                Vec::new(),
            )
            .unwrap();
        let check = actor.active(ID).unwrap().next_check;
        actor.tick(check);
        assert_still_running(&actor, generation);
        assert!(actor.active(ID).unwrap().in_flight.is_empty());

        // Once the worker drains its queue, the next check goes out.
        packets.try_recv().unwrap();
        let check = actor.active(ID).unwrap().next_check;
        actor.tick(check);
        assert_eq!(request(packets.try_recv().unwrap()).method, PLUGIN_HEALTH);
        assert_still_running(&actor, generation);
    }

    /// Sends a call that the fixture worker never answers, lets it time out
    /// and its cancellation go unanswered, asserts that the worker was
    /// stopped without counting a crash or disabling the plugin, and returns
    /// the supervisor's reply to the call.
    fn time_out_a_call_that_ignores_cancellation(
        actor: &mut Actor,
        packets: &Receiver<Packet>,
        id: u64,
    ) -> CallResult {
        let (reply, replies) = mpsc::channel();
        actor.queue(
            ID,
            Call {
                id,
                ..user_call(reply)
            },
        );
        let slow = request(packets.try_recv().expect("the slow call"));
        assert_eq!(slow.method, "test.queued");
        let slow = slow.id.as_u64().unwrap();
        let deadline = actor.active(ID).unwrap().in_flight[&slow].deadline;
        actor.tick(deadline);
        let RpcMessage::Notification(cancel) = packets.try_recv().unwrap().message else {
            panic!("expected a cancel notice")
        };
        assert_eq!(cancel.method, CANCEL_REQUEST);
        assert_eq!(cancel.params, json!({"request_id": slow}));
        actor.tick(deadline + GRACE);
        let worker = &actor.workers[ID];
        assert!(worker.active.is_none(), "the hung worker was not stopped");
        assert!(worker.crashes.is_empty(), "a crash was counted");
        assert!(
            actor.registry.plugins[ID].enabled,
            "the plugin was disabled"
        );
        replies.try_recv().expect("a reply to the slow call")
    }

    fn assert_restarting_after_unanswered_cancellation(actor: &Actor) {
        let plugin = &actor.registry.plugins[ID];
        assert_eq!(plugin.status, PluginStatus::Starting);
        assert_eq!(
            plugin.message.as_deref(),
            Some("Plugin did not respond to cancellation; restarting")
        );
    }

    /// Sends a call and answers it.
    fn answer_a_call(actor: &mut Actor, packets: &Receiver<Packet>) {
        let (reply, replies) = mpsc::channel();
        actor.queue(ID, user_call(reply));
        let call = request(packets.try_recv().expect("the call"));
        actor.rpc(
            ID,
            RpcMessage::Response(RpcResponse::ok(call.id, json!({}))),
            None,
        );
        assert!(matches!(replies.try_recv(), Ok(Ok(_))));
    }

    #[test]
    fn a_live_worker_that_ignores_cancellation_is_restarted_without_counting_crashes() {
        // The fixture worker stays alive and answers one call per start, but
        // not the next one, not even its cancellation.
        let (_scratch, mut actor) = actor();
        // More restarts than the five crashes that would disable the plugin,
        // and than the hung restarts in a row that would stop it.
        for cycle in 1..=6 {
            let packets = writer(&mut actor, 64);
            ready(&mut actor);
            let generation = actor.registry.plugins[ID].worker_gen;
            answer_a_call(&mut actor, &packets);
            let result = time_out_a_call_that_ignores_cancellation(&mut actor, &packets, cycle);
            assert_restarting_after_unanswered_cancellation(&actor);
            // The caller learns that its call timed out.
            assert!(matches!(result, Err(Failure::TimedOut)), "{result:?}");
            let restart = actor.workers[ID].next_start;
            actor.tick(restart);
            assert!(
                actor.active(ID).is_some(),
                "the worker was not started again"
            );
            assert!(actor.registry.plugins[ID].worker_gen > generation);
        }
    }

    #[test]
    fn a_restart_for_an_unanswered_cancellation_does_not_blame_another_call() {
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 64);
        ready(&mut actor);
        // A batch in flight that did nothing wrong.
        let (reply, replies) = mpsc::channel();
        actor.queue(
            ID,
            Call {
                id: 1,
                method: ENRICH_BATCH.into(),
                timeout: Duration::from_secs(60),
                ..user_call(reply)
            },
        );
        assert_eq!(request(packets.try_recv().unwrap()).method, ENRICH_BATCH);
        let result = time_out_a_call_that_ignores_cancellation(&mut actor, &packets, 2);
        assert_restarting_after_unanswered_cancellation(&actor);
        assert!(matches!(result, Err(Failure::TimedOut)), "{result:?}");
        let result = replies.try_recv().expect("a reply to the batch");
        assert!(matches!(result, Err(Failure::Unavailable(_))), "{result:?}");
    }

    /// Sends the next health check and lets it go unanswered. Returns its
    /// request id.
    fn miss_health_check(actor: &mut Actor, packets: &Receiver<Packet>) -> u64 {
        let check = actor.active(ID).unwrap().next_check;
        actor.tick(check);
        let health = request(packets.try_recv().expect("a health check"));
        assert_eq!(health.method, PLUGIN_HEALTH);
        let health = health.id.as_u64().unwrap();
        let deadline = actor.active(ID).unwrap().in_flight[&health].deadline;
        // The deadline is stamped from the real clock, behind `check`.
        actor.tick(deadline.max(check));
        let RpcMessage::Notification(cancel) = packets.try_recv().unwrap().message else {
            panic!("expected a cancel notice")
        };
        assert_eq!(cancel.method, CANCEL_REQUEST);
        health
    }

    fn answer_health(actor: &mut Actor, request: u64, result: Value) {
        actor.rpc(
            ID,
            RpcMessage::Response(RpcResponse::ok(RpcId::Number(request), result)),
            None,
        );
    }

    fn not_responding(actor: &Actor) -> bool {
        let summary = actor
            .registry
            .list()
            .plugins
            .into_iter()
            .find(|plugin| plugin.id == ID)
            .unwrap();
        let plugin = &actor.registry.plugins[ID];
        assert_eq!(summary.not_responding, plugin.missed_health.is_some());
        assert_eq!(summary.status_message, plugin.status_message());
        summary.not_responding
    }

    fn assert_not_responding(actor: &Actor, misses: u32) {
        assert!(
            not_responding(actor),
            "the plugin is not shown as not responding"
        );
        let message = actor.registry.plugins[ID]
            .status_message()
            .unwrap_or_default();
        let message = message.as_str();
        let expected = format!("Not responding: missed {misses} health checks in a row, last at ");
        assert!(
            message.starts_with(&expected) && message.ends_with(" UTC"),
            "{message}"
        );
        assert_eq!(
            actor.workers[ID].logs.back().map(String::as_str),
            Some(message)
        );
    }

    #[test]
    fn a_live_worker_that_never_answers_health_checks_shows_as_not_responding_until_restarted() {
        // The fixture worker stays alive and never answers.
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 64);
        ready(&mut actor);
        let generation = actor.registry.plugins[ID].worker_gen;
        for _ in 1..MAX_MISSED_CHECKS {
            miss_health_check(&mut actor, &packets);
        }
        assert!(!not_responding(&actor));
        assert_eq!(actor.registry.plugins[ID].message, None);

        miss_health_check(&mut actor, &packets);
        assert_still_running(&actor, generation);
        assert_not_responding(&actor, 3);
        // Each further miss updates the message.
        miss_health_check(&mut actor, &packets);
        assert_still_running(&actor, generation);
        assert_not_responding(&actor, 4);

        // Calls are still routed to it.
        let (reply, _replies) = mpsc::channel();
        actor.queue(ID, user_call(reply));
        assert_eq!(request(packets.try_recv().unwrap()).method, "test.queued");

        // Restarting it by hand starts a new worker without counting a crash.
        actor.admin(Admin::Restart(ID.into())).unwrap();
        assert!(!not_responding(&actor));
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);
        actor.tick(actor.workers[ID].next_start);
        assert!(actor.active(ID).is_some());
        assert!(actor.workers[ID].crashes.is_empty());
        assert_eq!(actor.registry.plugins[ID].worker_gen, generation + 1);
        assert!(!not_responding(&actor));
    }

    #[test]
    fn a_slow_worker_that_answers_a_missed_health_check_late_is_responding_again() {
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 64);
        ready(&mut actor);
        let generation = actor.registry.plugins[ID].worker_gen;

        // Misses broken by an answer in time never add up.
        for _ in 0..3 {
            for _ in 1..MAX_MISSED_CHECKS {
                miss_health_check(&mut actor, &packets);
            }
            let check = actor.active(ID).unwrap().next_check;
            actor.tick(check);
            let health = request(packets.try_recv().unwrap()).id.as_u64().unwrap();
            answer_health(&mut actor, health, json!({"ok": true}));
            assert!(!not_responding(&actor));
        }

        let missed: Vec<u64> = (0..MAX_MISSED_CHECKS)
            .map(|_| miss_health_check(&mut actor, &packets))
            .collect();
        assert_not_responding(&actor, 3);

        // Confirming the cancellation of a missed check is not an answer.
        actor.rpc(
            ID,
            RpcMessage::Response(RpcResponse::err(
                RpcId::Number(missed[2]),
                RpcError {
                    code: RpcError::CANCELLED,
                    message: "cancelled".into(),
                    data: None,
                },
            )),
            None,
        );
        assert_not_responding(&actor, 3);

        // A late answer to a missed check shows the worker is responding
        // again. What it reports is stale, so the next check sets the status.
        answer_health(
            &mut actor,
            missed[1],
            json!({"ok": false, "message": "late"}),
        );
        assert!(!not_responding(&actor));
        assert_still_running(&actor, generation);
        assert_eq!(actor.registry.plugins[ID].message, None);
        assert_eq!(
            actor.workers[ID].logs.back().map(String::as_str),
            Some("Plugin is responding again")
        );
        // It takes another full run of misses to show it again.
        for _ in 1..MAX_MISSED_CHECKS {
            miss_health_check(&mut actor, &packets);
        }
        assert!(!not_responding(&actor));
        miss_health_check(&mut actor, &packets);
        assert_not_responding(&actor, 3);

        // An answer in time clears it and applies what the worker reports.
        let check = actor.active(ID).unwrap().next_check;
        actor.tick(check);
        let health = request(packets.try_recv().unwrap()).id.as_u64().unwrap();
        answer_health(&mut actor, health, json!({"ok": true, "message": "Ready"}));
        assert!(!not_responding(&actor));
        assert_still_running(&actor, generation);
        assert_eq!(actor.registry.plugins[ID].message.as_deref(), Some("Ready"));
    }

    #[test]
    fn health_checks_skipped_on_a_full_send_queue_count_as_missed() {
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 1);
        ready(&mut actor);
        let generation = actor.registry.plugins[ID].worker_gen;
        actor
            .packet(
                ID,
                RpcMessage::Notification(RpcNotification::new("test.busy", Value::Null)),
                0,
                Vec::new(),
            )
            .unwrap();
        for _ in 0..MAX_MISSED_CHECKS {
            let check = actor.active(ID).unwrap().next_check;
            actor.tick(check);
        }
        assert_still_running(&actor, generation);
        assert_not_responding(&actor, 3);

        // Once the worker drains its queue and answers, it is responding.
        packets.try_recv().unwrap();
        let check = actor.active(ID).unwrap().next_check;
        actor.tick(check);
        let health = request(packets.try_recv().unwrap()).id.as_u64().unwrap();
        answer_health(&mut actor, health, json!({"ok": true}));
        assert!(!not_responding(&actor));
        assert_still_running(&actor, generation);
    }

    #[test]
    fn a_worker_that_keeps_ignoring_cancellation_is_shown_as_not_responding_until_restarted() {
        // The fixture worker stays alive and never answers, not even a
        // cancellation.
        let (_scratch, mut actor) = actor();
        for cycle in 1..MAX_HUNG_RESTARTS {
            let packets = writer(&mut actor, 64);
            ready(&mut actor);
            let result =
                time_out_a_call_that_ignores_cancellation(&mut actor, &packets, cycle.into());
            assert!(matches!(result, Err(Failure::TimedOut)), "{result:?}");
            assert_restarting_after_unanswered_cancellation(&actor);
            actor.tick(actor.workers[ID].next_start);
            assert!(actor.active(ID).is_some());
        }
        let packets = writer(&mut actor, 64);
        ready(&mut actor);
        let result = time_out_a_call_that_ignores_cancellation(&mut actor, &packets, 9);
        assert!(matches!(result, Err(Failure::TimedOut)), "{result:?}");
        let plugin = &actor.registry.plugins[ID];
        assert_eq!(plugin.status, PluginStatus::Error);
        assert_eq!(
            plugin.message.as_deref(),
            Some("Not responding: did not answer a cancellation, 3 times")
        );
        assert_eq!(actor.workers[ID].logs.back(), plugin.message.as_ref());

        // It is not started again on its own, and calls fail straight away.
        actor.tick(Instant::now() + Duration::from_secs(3600));
        assert!(actor.active(ID).is_none());
        let (reply, replies) = mpsc::channel();
        actor.queue(ID, user_call(reply));
        assert!(matches!(
            replies.try_recv(),
            Ok(Err(Failure::Unavailable(reason))) if reason.starts_with("Not responding")
        ));

        // Restarting it by hand starts it again, with no crash counted.
        actor.admin(Admin::Restart(ID.into())).unwrap();
        actor.tick(actor.workers[ID].next_start);
        assert!(actor.active(ID).is_some());
        assert!(actor.workers[ID].crashes.is_empty());
        assert_eq!(actor.registry.plugins[ID].status, PluginStatus::Starting);
        // The next hang restarts it again rather than stopping it.
        let packets = writer(&mut actor, 64);
        ready(&mut actor);
        time_out_a_call_that_ignores_cancellation(&mut actor, &packets, 10).unwrap_err();
        assert_restarting_after_unanswered_cancellation(&actor);
    }

    #[test]
    fn changing_settings_of_a_worker_that_is_not_responding_clears_the_missed_checks() {
        let (_scratch, mut actor) = actor();
        let packets = writer(&mut actor, 64);
        ready(&mut actor);
        actor.registry.plugins.get_mut(ID).unwrap().message = Some("Ready".into());
        for _ in 0..MAX_MISSED_CHECKS {
            miss_health_check(&mut actor, &packets);
        }
        assert_not_responding(&actor, 3);
        actor.configure(ID);
        assert!(!not_responding(&actor));
        let plugin = &actor.registry.plugins[ID];
        assert_eq!(plugin.status, PluginStatus::Starting);
        assert_eq!(plugin.status_message().as_deref(), Some("Ready"));
        // Once the worker confirms the settings, it takes a full run of misses
        // to show it again.
        let configure = request(packets.try_recv().unwrap());
        assert_eq!(configure.method, PLUGIN_CONFIGURE);
        actor.rpc(
            ID,
            RpcMessage::Response(RpcResponse::ok(configure.id, Value::Null)),
            None,
        );
        assert!(actor.active(ID).unwrap().ready);
        for _ in 1..MAX_MISSED_CHECKS {
            miss_health_check(&mut actor, &packets);
        }
        assert!(!not_responding(&actor));
    }
}
