//! Session stream state, coordinate epochs, and baseline/delta publication.

use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Cursor, Read};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use spatial_api::{
    CatalogStreamEvent, ControlValues, ProjectionRequest, SourceApprovalSubmit, SubmitRejection,
    TaskControlAction, TaskControlRequest, ViewportRequest, CAPABILITY_ACTIVITY_EVENTS,
    CAPABILITY_GPU_YIELD_ACK, CAPABILITY_PANEL_V2, CAPABILITY_SESSION_SETTLEMENT,
    CAPABILITY_TASK_QUEUE,
};
use spatial_plugin_protocol::content::methods::REACTIVE_TASK_CONTROL;
use spatial_plugin_protocol::{
    CatalogSnapshot, CatalogSnapshotParams, EnsureLocalSourceParams, HostUnprojectParams, ItemKey,
    PluginActivityNotice, ReactivePanelUpdateParams, ReactiveTaskControlParams,
    ReactiveTaskControlResult, RepresentationAccess, RpcError, RpcId, RpcResponse,
    SessionPointsRemoveParams, SessionPointsUpsertParams,
};

use crate::catalog::{Identities, LookupPatch};
use crate::composer::Rejection;
use crate::discovery::{ContextInfo, Discovery};
use crate::pipeline::{Pipeline, Scene};
use crate::reactive::{ApprovalCaller, ApprovalCheck, ApprovalResolution, SourceApprovalManager};
use crate::scheduler::{Lane, Scheduler};
use crate::supervisor::{Event, Supervisor};
use crate::wake::Wake;

pub const PROJECTION_DEADLINE: Duration = Duration::from_secs(25);
const ACTIVITY_INTERVAL: Duration = Duration::from_millis(100);
const FINITE_COMPLETION_MARGIN: Duration = Duration::from_millis(250);
const IDLE_TIMEOUT: Duration = Duration::from_secs(600);
const HEARTBEAT: Duration = Duration::from_secs(5);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_PENDING_SCENES: usize = 16;
const MAX_PENDING_NOTICES: usize = 128;
const MAX_DELTA_BYTES: usize = 512 * 1024;
const MAX_SESSIONS: usize = 64;

#[derive(Clone)]
pub struct Sessions {
    manager: Arc<Manager>,
}

struct Manager {
    discovery: Arc<Discovery>,
    supervisor: Supervisor,
    cache: PathBuf,
    approval_manager: Arc<Mutex<SourceApprovalManager>>,
    identities: Identities,
    scheduler: Scheduler,
    shutting_down: RwLock<bool>,
    sessions: Mutex<BTreeMap<String, SessionHandle>>,
}

#[derive(Clone)]
struct SessionHandle {
    tx: Sender<Command>,
    session: u64,
    finite: bool,
    lookup: Arc<RwLock<LookupIndex>>,
    worker: Arc<Mutex<Option<thread::JoinHandle<()>>>>,
}

/// A weak reference keeps the supervisor from owning its sessions.
#[derive(Clone)]
pub(crate) struct CatalogReader(Weak<Manager>);

impl CatalogReader {
    fn streaming_handle(&self, session_id: &str) -> Option<SessionHandle> {
        let manager = self.0.upgrade()?;
        let sessions = manager.sessions.lock().ok()?;
        sessions
            .get(session_id)
            .filter(|handle| !handle.finite)
            .cloned()
    }

    pub(crate) fn session_numeric_id(&self, session_id: &str) -> Option<u64> {
        self.streaming_handle(session_id)
            .map(|handle| handle.session)
    }

    pub(crate) fn unproject(
        &self,
        plugin_id: String,
        worker_gen: u64,
        can_catalog_read: bool,
        rpc_id: RpcId,
        params: HostUnprojectParams,
    ) -> bool {
        let Some(handle) = self.streaming_handle(&params.session_id) else {
            return false;
        };
        handle
            .tx
            .send(Command::HostUnproject {
                plugin_id,
                worker_gen,
                can_catalog_read,
                rpc_id,
                params,
            })
            .is_ok()
    }

    pub(crate) fn upsert_session_points(
        &self,
        plugin_id: String,
        plugin_alias: String,
        plugin_data_dir: PathBuf,
        worker_gen: u64,
        rpc_id: RpcId,
        params: SessionPointsUpsertParams,
    ) -> bool {
        let Some(handle) = self.streaming_handle(&params.session_id) else {
            return false;
        };
        handle
            .tx
            .send(Command::HostSessionPointsUpsert {
                plugin_id,
                plugin_alias,
                plugin_data_dir,
                worker_gen,
                rpc_id,
                params,
            })
            .is_ok()
    }

    pub(crate) fn remove_session_points(
        &self,
        plugin_id: String,
        worker_gen: u64,
        rpc_id: RpcId,
        params: SessionPointsRemoveParams,
    ) -> bool {
        let Some(handle) = self.streaming_handle(&params.session_id) else {
            return false;
        };
        handle
            .tx
            .send(Command::HostSessionPointsRemove {
                plugin_id,
                worker_gen,
                rpc_id,
                params,
            })
            .is_ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_local_source(
        &self,
        plugin_id: String,
        plugin_label: String,
        os_trusted: bool,
        permissions_digest: String,
        has_perm: bool,
        worker_gen: u64,
        rpc_id: RpcId,
        params: EnsureLocalSourceParams,
    ) -> bool {
        let Some(handle) = self.streaming_handle(&params.session_id) else {
            return false;
        };
        handle
            .tx
            .send(Command::HostEnsureLocalSource {
                plugin_id,
                plugin_label,
                os_trusted,
                permissions_digest,
                has_perm,
                worker_gen,
                rpc_id,
                params,
            })
            .is_ok()
    }

    pub(crate) fn reactive_panel_update(
        &self,
        plugin_id: String,
        params: ReactivePanelUpdateParams,
    ) {
        if let Some(handle) = self.streaming_handle(&params.session_id) {
            let _ = handle
                .tx
                .send(Command::HostReactivePanelUpdate { plugin_id, params });
        }
    }

    pub(crate) fn cancel_host_rpc(&self, plugin_id: String, worker_gen: u64, rpc_id: RpcId) {
        let Some(manager) = self.0.upgrade() else {
            return;
        };
        let txs: Vec<Sender<Command>> = manager
            .sessions
            .lock()
            .map(|sessions| {
                sessions
                    .values()
                    .filter(|handle| !handle.finite)
                    .map(|handle| handle.tx.clone())
                    .collect()
            })
            .unwrap_or_default();
        for tx in txs {
            let _ = tx.send(Command::CancelHostRpc {
                plugin_id: plugin_id.clone(),
                worker_gen,
                rpc_id: rpc_id.clone(),
            });
        }
    }

    pub(crate) fn invalidate_plugin_approvals(&self, plugin_id: &str) {
        if let Some(manager) = self.0.upgrade() {
            if let Ok(mut approvals) = manager.approval_manager.lock() {
                approvals.invalidate_plugin_approvals(plugin_id);
            }
        }
    }

    pub(crate) fn snapshot(
        &self,
        params: CatalogSnapshotParams,
    ) -> Result<Option<CatalogSnapshot>> {
        let Some(manager) = self.0.upgrade() else {
            return Ok(None);
        };
        let selected = {
            let sessions = manager
                .sessions
                .lock()
                .map_err(|_| anyhow!("Session registry unavailable"))?;
            match params.session_id.as_deref() {
                Some(id) => sessions
                    .get_key_value(id)
                    .filter(|(_, handle)| !handle.finite),
                None => sessions
                    .iter()
                    .filter(|(_, handle)| !handle.finite)
                    .max_by_key(|(_, handle)| handle.session),
            }
            .map(|(id, handle)| (id.clone(), handle.tx.clone()))
        };
        let Some((id, session)) = selected else {
            return Ok(None);
        };
        let (reply, response) = mpsc::channel();
        if session.send(Command::Inspect(params, reply)).is_err() {
            return Ok(None);
        }
        match wait_for_command(response, &id, COMMAND_TIMEOUT) {
            Ok(snapshot) => Ok(Some(snapshot)),
            Err(error) if error.is::<SessionExpired>() => Ok(None),
            Err(error) => Err(error),
        }
    }
}

enum Command {
    DiscoveryCatalog(
        Option<String>,
        Sender<Result<crate::discovery::CatalogInfo>>,
    ),
    DiscoveryContext(Sender<Result<ContextInfo>>),
    IndexDiscovery(
        PathBuf,
        PathBuf,
        crate::fs_watch::DirIdentity,
        crate::discovery::Publish,
        Sender<Result<()>>,
    ),
    Wake,
    Attach(ProjectionRequest, StreamTarget, Sender<Result<()>>),
    Submit(ProjectionRequest, Sender<Result<Option<Value>>>),
    Viewport(ViewportRequest, Sender<Result<()>>),
    SourceApproval(SourceApprovalSubmit, Sender<Result<()>>),
    Action(Value),
    Inspect(CatalogSnapshotParams, Sender<Result<CatalogSnapshot>>),
    HostUnproject {
        plugin_id: String,
        worker_gen: u64,
        can_catalog_read: bool,
        rpc_id: RpcId,
        params: HostUnprojectParams,
    },
    HostSessionPointsUpsert {
        plugin_id: String,
        plugin_alias: String,
        plugin_data_dir: PathBuf,
        worker_gen: u64,
        rpc_id: RpcId,
        params: SessionPointsUpsertParams,
    },
    HostSessionPointsRemove {
        plugin_id: String,
        worker_gen: u64,
        rpc_id: RpcId,
        params: SessionPointsRemoveParams,
    },
    HostEnsureLocalSource {
        plugin_id: String,
        plugin_label: String,
        os_trusted: bool,
        permissions_digest: String,
        has_perm: bool,
        worker_gen: u64,
        rpc_id: RpcId,
        params: EnsureLocalSourceParams,
    },
    HostReactivePanelUpdate {
        plugin_id: String,
        params: ReactivePanelUpdateParams,
    },
    CancelHostRpc {
        plugin_id: String,
        worker_gen: u64,
        rpc_id: RpcId,
    },
    Cancel(Sender<Result<()>>),
    Stop,
}

impl Manager {
    fn shutdown(&self) {
        *self.shutting_down.write().unwrap() = true;
        let handles: Vec<SessionHandle> = {
            let Ok(mut sessions) = self.sessions.lock() else {
                return;
            };
            std::mem::take(&mut *sessions).into_values().collect()
        };
        for session in &handles {
            let _ = session.tx.send(Command::Stop);
        }
        for session in handles {
            if let Some(worker) = session.worker.lock().unwrap().take() {
                // A worker can temporarily hold the final manager reference during cleanup.
                if worker.thread().id() != thread::current().id() {
                    let _ = worker.join();
                }
            }
        }
    }
}

impl Drop for Manager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaTarget {
    File(String),
    Stream {
        plugin_id: String,
        local_key: ItemKey,
        handle: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItemTarget {
    pub item_id: u64,
    pub session: u64,
    pub active_layout: String,
    pub origins: BTreeMap<String, (ItemKey, Option<u64>)>,
    pub caps: Vec<u16>,
    pub cap_table: Vec<String>,
}

#[derive(Default)]
struct LookupIndex {
    revision: Option<(u64, u64)>,
    session: u64,
    active_layout: String,
    plugin_controls: BTreeMap<String, ControlValues>,
    media: BTreeMap<ItemKey, MediaTarget>,
    paths: BTreeMap<String, ItemKey>,
    items: BTreeMap<ItemKey, ItemTarget>,
    cap_table: Vec<String>,
}

impl LookupIndex {
    fn build(pipeline: &Pipeline, revision: (u64, u64)) -> Self {
        let catalog = &pipeline.catalog;
        let mut index = Self {
            revision: Some(revision),
            session: pipeline.session_id(),
            active_layout: pipeline.active_layout(),
            plugin_controls: pipeline.action_plugin_controls(),
            cap_table: catalog.caps().to_vec(),
            ..Self::default()
        };
        let caps: BTreeMap<_, _> = catalog
            .caps()
            .iter()
            .enumerate()
            .filter_map(|(i, name)| Some((name, u16::try_from(i).ok()?)))
            .collect();
        for item in catalog.items() {
            let media = item
                .primary_path()
                .map(|path| MediaTarget::File(path.into()))
                .or_else(|| {
                    let (origin, local_key, handle) = item.stream()?;
                    Some(MediaTarget::Stream {
                        plugin_id: origin.plugin_id.clone(),
                        local_key: local_key.clone(),
                        handle: handle.into(),
                    })
                });
            if let Some(media) = media {
                index.media.insert(item.key.clone(), media);
            }
            index
                .paths
                .entry(item.key.as_str().into())
                .or_insert_with(|| item.key.clone());
            for (_, _, repr) in item.representations() {
                if let RepresentationAccess::FilePath { path } = &repr.access {
                    index
                        .paths
                        .entry(path.clone())
                        .or_insert_with(|| item.key.clone());
                }
            }
            if let Some(url) = item.facets().get("std.source_url") {
                index
                    .paths
                    .entry(url.as_display_string())
                    .or_insert_with(|| item.key.clone());
            }
            let mut origins = BTreeMap::new();
            for (origin, key) in item.origins() {
                origins
                    .entry(origin.plugin_id.clone())
                    .or_insert_with(|| (key.clone(), pipeline.ingest_for_origin(origin)));
            }
            index.items.insert(
                item.key.clone(),
                ItemTarget {
                    item_id: item.id,
                    session: 0,
                    active_layout: String::new(),
                    origins,
                    caps: item
                        .capabilities()
                        .iter()
                        .filter_map(|cap| caps.get(cap).copied())
                        .collect(),
                    cap_table: Vec::new(),
                },
            );
        }
        index
    }

    fn apply_keys(
        &mut self,
        pipeline: &Pipeline,
        keys: &std::collections::BTreeSet<ItemKey>,
        revision: (u64, u64),
    ) {
        let catalog = &pipeline.catalog;
        self.revision = Some(revision);
        self.session = pipeline.session_id();
        self.active_layout = pipeline.active_layout();
        self.plugin_controls = pipeline.action_plugin_controls();
        self.cap_table = catalog.caps().to_vec();
        let caps: BTreeMap<_, _> = catalog
            .caps()
            .iter()
            .enumerate()
            .filter_map(|(i, name)| Some((name, u16::try_from(i).ok()?)))
            .collect();
        self.paths.retain(|_, key| !keys.contains(key));
        for key in keys {
            self.media.remove(key);
            self.items.remove(key);
            let Some(item) = catalog.by_key(key) else {
                continue;
            };
            let media = item
                .primary_path()
                .map(|path| MediaTarget::File(path.into()))
                .or_else(|| {
                    let (origin, local_key, handle) = item.stream()?;
                    Some(MediaTarget::Stream {
                        plugin_id: origin.plugin_id.clone(),
                        local_key: local_key.clone(),
                        handle: handle.into(),
                    })
                });
            if let Some(media) = media {
                self.media.insert(item.key.clone(), media);
            }
            self.paths
                .entry(item.key.as_str().into())
                .or_insert_with(|| item.key.clone());
            for (_, _, repr) in item.representations() {
                if let RepresentationAccess::FilePath { path } = &repr.access {
                    self.paths
                        .entry(path.clone())
                        .or_insert_with(|| item.key.clone());
                }
            }
            if let Some(url) = item.facets().get("std.source_url") {
                self.paths
                    .entry(url.as_display_string())
                    .or_insert_with(|| item.key.clone());
            }
            let mut origins = BTreeMap::new();
            for (origin, origin_key) in item.origins() {
                origins
                    .entry(origin.plugin_id.clone())
                    .or_insert_with(|| (origin_key.clone(), pipeline.ingest_for_origin(origin)));
            }
            self.items.insert(
                item.key.clone(),
                ItemTarget {
                    item_id: item.id,
                    session: 0,
                    active_layout: String::new(),
                    origins,
                    caps: item
                        .capabilities()
                        .iter()
                        .filter_map(|cap| caps.get(cap).copied())
                        .collect(),
                    cap_table: Vec::new(),
                },
            );
        }
    }
}

#[derive(Debug)]
pub struct SessionExpired(pub String);

impl std::fmt::Display for SessionExpired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("session_expired")
    }
}
impl std::error::Error for SessionExpired {}

#[derive(Debug)]
pub struct SessionBusy(pub String);

impl std::fmt::Display for SessionBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Catalog session {} is busy", self.0)
    }
}
impl std::error::Error for SessionBusy {}

pub(crate) fn wait_for_command<T>(
    response: Receiver<Result<T>>,
    id: &str,
    timeout: Duration,
) -> Result<T> {
    match response.recv_timeout(timeout) {
        Ok(result) => result,
        Err(RecvTimeoutError::Timeout) => Err(SessionBusy(id.into()).into()),
        Err(RecvTimeoutError::Disconnected) => Err(SessionExpired(id.into()).into()),
    }
}

pub fn require_panel(request: &ProjectionRequest) -> Result<()> {
    if !request.has_capability(CAPABILITY_PANEL_V2) {
        bail!("The client must support panel_layout_v2");
    }
    Ok(())
}

impl Sessions {
    pub fn new(supervisor: Supervisor, cache: PathBuf) -> Self {
        Self::with_scheduler(supervisor, cache, Scheduler::default())
    }

    pub(crate) fn with_scheduler(
        supervisor: Supervisor,
        cache: PathBuf,
        scheduler: Scheduler,
    ) -> Self {
        let state_dir = cache
            .parent()
            .map(std::path::Path::to_path_buf)
            .unwrap_or_else(|| cache.clone());
        Self::with_scheduler_and_state_dir(supervisor, cache, state_dir, scheduler)
    }

    pub(crate) fn with_scheduler_and_state_dir(
        supervisor: Supervisor,
        cache: PathBuf,
        state_dir: PathBuf,
        scheduler: Scheduler,
    ) -> Self {
        let discovery = Discovery::new(&state_dir, supervisor.clone(), scheduler.clone());
        discovery.watch_hold();
        let mut approval_manager = SourceApprovalManager::new(state_dir, dirs::home_dir());
        approval_manager.load_persisted();
        Self {
            manager: Arc::new(Manager {
                discovery,
                supervisor,
                cache,
                approval_manager: Arc::new(Mutex::new(approval_manager)),
                identities: Identities::default(),
                scheduler,
                shutting_down: RwLock::new(false),
                sessions: Mutex::new(BTreeMap::new()),
            }),
        }
    }

    pub(crate) fn catalog_reader(&self) -> CatalogReader {
        CatalogReader(Arc::downgrade(&self.manager))
    }

    /// Stops and joins every active session worker so each pipeline flushes its
    /// warm catalog cache before the host exits.
    pub fn shutdown(&self) {
        self.manager.shutdown();
    }

    fn handle(&self, id: &str) -> Result<SessionHandle> {
        self.manager
            .sessions
            .lock()
            .map_err(|_| anyhow!("Session registry unavailable"))?
            .get(id)
            .cloned()
            .ok_or_else(|| SessionExpired(id.into()).into())
    }

    pub(crate) fn discovery(&self) -> &Arc<Discovery> {
        &self.manager.discovery
    }
    pub(crate) fn discovery_catalog(
        &self,
        id: &str,
        key: Option<String>,
    ) -> Result<crate::discovery::CatalogInfo> {
        let handle = self.handle(id)?;
        anyhow::ensure!(!handle.finite, "Discovery requires a live session");
        let (tx, rx) = mpsc::channel();
        handle
            .tx
            .send(Command::DiscoveryCatalog(key, tx))
            .map_err(|_| SessionExpired(id.into()))?;
        wait_for_command(rx, id, COMMAND_TIMEOUT)
    }
    pub(crate) fn discovery_context(&self, id: &str) -> Result<ContextInfo> {
        let handle = self.handle(id)?;
        anyhow::ensure!(!handle.finite, "Discovery requires a live session");
        let (tx, rx) = mpsc::channel();
        handle
            .tx
            .send(Command::DiscoveryContext(tx))
            .map_err(|_| SessionExpired(id.into()))?;
        wait_for_command(rx, id, COMMAND_TIMEOUT)
    }
    pub(crate) fn index_discovery(
        &self,
        id: &str,
        root: &std::path::Path,
        path: &std::path::Path,
        identity: crate::fs_watch::DirIdentity,
        publish: crate::discovery::Publish,
    ) -> Result<()> {
        let handle = self.handle(id)?;
        anyhow::ensure!(!handle.finite, "Discovery requires a live session");
        // Stop and source changes are serialized on this worker. Keep the
        // shutdown fence until it acknowledges the publish and live upsert.
        let shutdown = self.manager.shutting_down.read().unwrap();
        anyhow::ensure!(!*shutdown, "Spatial host is shutting down");
        let (tx, rx) = mpsc::channel();
        handle
            .tx
            .send(Command::IndexDiscovery(
                root.into(),
                path.into(),
                identity,
                publish,
                tx,
            ))
            .map_err(|_| SessionExpired(id.into()))?;
        rx.recv().map_err(|_| SessionExpired(id.into()))?
    }
    pub fn stream(&self, request: ProjectionRequest) -> Result<Stream> {
        require_panel(&request)?;
        let (tx, stream) = Stream::channel();
        if request.force_reload {
            if let Some(id) = &request.session_id {
                if let Err(error) = self.cancel(id) {
                    if !error.is::<SessionExpired>() {
                        return Err(error);
                    }
                }
            }
            self.start(request, Startup::Stream(tx))?;
        } else if let Some(id) = &request.session_id {
            let expiration = || SessionExpired(id.clone());
            let handle = self.handle(id)?;
            let (reply, response) = mpsc::channel();
            handle
                .tx
                .send(Command::Attach(request.clone(), tx, reply))
                .map_err(|_| expiration())?;
            wait_for_command(response, id, COMMAND_TIMEOUT)?;
        } else {
            self.start(request, Startup::Stream(tx))?;
        }
        Ok(stream)
    }

    pub fn cancel(&self, id: &str) -> Result<()> {
        let handle = self.handle(id)?;
        let (reply, response) = mpsc::channel();
        handle
            .tx
            .send(Command::Cancel(reply))
            .map_err(|_| SessionExpired(id.into()))?;
        wait_for_command(response, id, COMMAND_TIMEOUT)?;
        self.manager
            .sessions
            .lock()
            .map_err(|_| anyhow!("Session registry unavailable"))?
            .remove(id);
        Ok(())
    }

    fn start(&self, request: ProjectionRequest, startup: Startup) -> Result<SessionHandle> {
        let finite = matches!(startup, Startup::Finite { .. });
        let id = crate::token()?;
        let mut sessions = self
            .manager
            .sessions
            .lock()
            .map_err(|_| anyhow!("Session registry unavailable"))?;
        if *self.manager.shutting_down.read().unwrap() {
            bail!("Spatial host is shutting down");
        }
        if !finite && sessions.values().filter(|handle| !handle.finite).count() >= MAX_SESSIONS {
            bail!("All catalog sessions are in use");
        }
        let handle = self.start_handle(id.clone(), finite, request, startup)?;
        sessions.insert(id.clone(), handle.clone());
        drop(sessions);
        if !finite && self.discovery().has_intents() {
            let sessions = self.clone();
            thread::spawn(move || {
                if let Err(e) = sessions.discovery().recover(&sessions, &id) {
                    eprintln!("Discovery recovery: {e}")
                }
            });
        }
        Ok(handle)
    }

    fn start_handle(
        &self,
        id: String,
        finite: bool,
        request: ProjectionRequest,
        startup: Startup,
    ) -> Result<SessionHandle> {
        let (tx, rx) = mpsc::channel();
        let wake_tx = tx.clone();
        let wake = Wake::new(move || {
            let _ = wake_tx.send(Command::Wake);
        });
        let lookup = Arc::new(RwLock::new(LookupIndex::default()));
        let session = self.manager.supervisor.id();
        let worker = WorkerStart {
            discovery: self.manager.discovery.clone(),
            id: id.clone(),
            request,
            startup,
            supervisor: self.manager.supervisor.clone(),
            cache: self.manager.cache.clone(),
            approval_manager: Arc::clone(&self.manager.approval_manager),
            identities: self.manager.identities.clone(),
            scheduler: self.manager.scheduler.clone(),
            lookup: lookup.clone(),
            wake,
            session,
        };
        let manager = Arc::downgrade(&self.manager);
        let cleanup = id.clone();
        let worker = thread::Builder::new()
            .name(format!("spatial-session-{}", &id[..8]))
            .spawn(move || {
                if let Err(error) = worker.run(&rx) {
                    eprintln!("Catalog session {cleanup} stopped: {error:#}");
                }
                if let Some(manager) = manager.upgrade() {
                    if let Ok(mut sessions) = manager.sessions.lock() {
                        sessions.remove(&cleanup);
                    }
                }
            })?;
        Ok(SessionHandle {
            tx,
            session,
            finite,
            lookup,
            worker: Arc::new(Mutex::new(Some(worker))),
        })
    }

    pub fn projection(&self, request: ProjectionRequest) -> Result<Value> {
        require_panel(&request)?;
        if let Some(id) = &request.session_id {
            let expiration = || SessionExpired(id.clone());
            let handle = self.handle(id)?;
            let (reply, rx) = mpsc::channel();
            handle
                .tx
                .send(Command::Submit(request.clone(), reply))
                .map_err(|_| expiration())?;
            return Ok(wait_for_command(rx, id, COMMAND_TIMEOUT)?.unwrap_or_else(|| json!({})));
        }
        let deadline = Instant::now() + PROJECTION_DEADLINE;
        let (tx, rx) = mpsc::channel();
        let handle = self.start(request, Startup::Finite { tx, deadline })?;
        let mut last = None;
        while let Ok((scene, complete)) =
            rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            last = Some(scene);
            if complete {
                break;
            }
        }
        let _ = handle.tx.send(Command::Stop);
        last.context("Projection could not produce a baseline")
    }

    pub fn viewport(&self, viewport: ViewportRequest) -> Result<()> {
        let expiration = || SessionExpired(viewport.session_id.clone());
        let handle = self.handle(&viewport.session_id)?;
        let (reply, rx) = mpsc::channel();
        handle
            .tx
            .send(Command::Viewport(viewport.clone(), reply))
            .map_err(|_| expiration())?;
        wait_for_command(rx, &viewport.session_id, COMMAND_TIMEOUT)
    }

    pub fn source_approval(&self, submit: SourceApprovalSubmit) -> Result<()> {
        let session_id = submit.session_id.clone();
        let expiration = || SessionExpired(session_id.clone());
        let handle = self.handle(&session_id)?;
        let (reply, rx) = mpsc::channel();
        handle
            .tx
            .send(Command::SourceApproval(submit, reply))
            .map_err(|_| expiration())?;
        wait_for_command(rx, &session_id, COMMAND_TIMEOUT)
    }

    fn all(&self) -> Vec<(String, SessionHandle)> {
        self.manager
            .sessions
            .lock()
            .map(|sessions| {
                sessions
                    .iter()
                    .filter(|(_, handle)| !handle.finite)
                    .map(|(id, handle)| (id.clone(), handle.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn lookup<T: PartialEq>(
        &self,
        session: Option<&str>,
        query: impl Fn(&LookupIndex) -> Option<T>,
    ) -> Result<Option<T>> {
        let handles = match session {
            Some(id) => vec![(id.to_owned(), self.handle(id)?)],
            None => self.all(),
        };
        let mut found = None;
        for (_, handle) in handles {
            if let Some(value) = query(&handle.lookup.read().expect("catalog lookup")) {
                if found.as_ref().is_some_and(|previous| previous != &value) {
                    bail!("Catalog target belongs to multiple sessions");
                }
                found = Some(value);
            }
        }
        Ok(found)
    }

    pub fn media(
        &self,
        key: Option<String>,
        path: String,
        session: Option<&str>,
    ) -> Result<Option<MediaTarget>> {
        let key = match key {
            Some(key) => match ItemKey::parse(key) {
                Ok(key) => Some(key),
                Err(_) => return Ok(None),
            },
            None => None,
        };
        self.lookup(session, |index| {
            let key = key.as_ref().or_else(|| index.paths.get(&path))?;
            index.media.get(key).cloned()
        })
    }

    pub fn item(&self, key: &str, session: Option<&str>) -> Result<Option<ItemTarget>> {
        let Ok(key) = ItemKey::parse(key) else {
            return Ok(None);
        };
        self.lookup(session, |index| {
            let mut item = index.items.get(&key)?.clone();
            item.session = index.session;
            item.active_layout.clone_from(&index.active_layout);
            item.cap_table.clone_from(&index.cap_table);
            Some(item)
        })
    }

    pub fn plugin_controls(
        &self,
        plugin_id: &str,
        session: Option<&str>,
        numeric_session: Option<u64>,
    ) -> Result<ControlValues> {
        Ok(self
            .lookup(session, |index| {
                if numeric_session.is_some_and(|wanted| index.session != wanted) {
                    return None;
                }
                index.plugin_controls.get(plugin_id).cloned()
            })?
            .unwrap_or_default())
    }

    pub(crate) fn control_task(&self, request: TaskControlRequest) -> Result<()> {
        let handle = self.handle(&request.session_id)?;
        // A search stops before its cancel is acknowledged, and one that has
        // already ended must not be reported as stopped.
        let search = match request.action {
            TaskControlAction::Cancel => self
                .discovery()
                .cancel(&request.session_id, &request.task_id),
            _ => None,
        };
        anyhow::ensure!(search != Some(false), "Search already finished");
        if self
            .manager
            .scheduler
            .control(handle.session, &request.task_id, request.action)
            || search.is_some()
        {
            return Ok(());
        }
        if !request.task_id.contains(":lease:") {
            if let Some((alias, _)) = request.task_id.split_once(':') {
                if let Ok(plugins) = self.manager.supervisor.plugins() {
                    if let Some(plugin) = plugins.into_iter().find(|plugin| {
                        plugin.enabled
                            && plugin.manifest.reactive.is_some()
                            && plugin.alias.as_str() == alias
                    }) {
                        let reply: ReactiveTaskControlResult = self
                            .manager
                            .supervisor
                            .call(
                                &plugin.id.to_string(),
                                REACTIVE_TASK_CONTROL,
                                &ReactiveTaskControlParams {
                                    session_id: request.session_id,
                                    task_id: request.task_id.clone(),
                                    action: request.action,
                                },
                                Duration::from_secs(10),
                            )?
                            .wait(Duration::from_secs(10))?;
                        if reply.ok {
                            return Ok(());
                        }
                        bail!(
                            "{}",
                            reply.message.unwrap_or_else(|| format!(
                                "Task control rejected for {}",
                                request.task_id
                            ))
                        );
                    }
                }
            }
        }
        bail!("Unknown task {}", request.task_id)
    }

    pub(crate) fn follow_action(
        &self,
        watch: crate::supervisor::ActionWatch,
        session: Option<String>,
        job: String,
        action_id: String,
        point_key: Option<String>,
        deadline: Duration,
    ) {
        let sessions = self.clone();
        std::thread::spawn(move || {
            let deadline = Instant::now() + deadline;
            loop {
                let state = watch
                    .recv(deadline)
                    .unwrap_or_else(|| spatial_api::ActionJobState {
                        status: spatial_api::ActionJobStatus::Failed,
                        label: Some("Try again".into()),
                        detail: Some("The download worker stopped responding.".into()),
                        result_path: None,
                        progress: None,
                    });
                let terminal = state.status != spatial_api::ActionJobStatus::Running;
                sessions.action(
                    json!({
                        "kind": "action_state", "job_id": job, "action_id": action_id,
                        "point_key": point_key, "state": state,
                    }),
                    session.as_deref(),
                );
                if terminal {
                    break;
                }
            }
        });
    }

    pub fn action(&self, event: Value, session: Option<&str>) {
        if let Some(id) = session {
            if let Ok(handle) = self.handle(id) {
                let _ = handle.tx.send(Command::Action(event));
            }
        } else {
            for (_, handle) in self.all() {
                let _ = handle.tx.send(Command::Action(event.clone()));
            }
        }
    }
}

enum Startup {
    Stream(StreamTarget),
    Finite {
        tx: Sender<(Value, bool)>,
        deadline: Instant,
    },
}

struct WorkerStart {
    discovery: Arc<Discovery>,
    id: String,
    request: ProjectionRequest,
    startup: Startup,
    supervisor: Supervisor,
    cache: PathBuf,
    approval_manager: Arc<Mutex<SourceApprovalManager>>,
    identities: Identities,
    scheduler: Scheduler,
    lookup: Arc<RwLock<LookupIndex>>,
    wake: Wake,
    session: u64,
}

struct YieldCover {
    generation: u64,
    request: u64,
}

struct Worker {
    discovery_enabled: bool,
    discovery_sent: Option<(spatial_api::DiscoveryOffer, usize)>,
    discovery_rev: u64,
    discovery: Arc<Discovery>,
    pipeline: Pipeline,
    stream: StreamState,
    target: Option<StreamTarget>,
    last_contact: Instant,
    activities: BTreeMap<String, (u64, PluginActivityNotice)>,
    activity_seq: u64,
    published_activities: BTreeMap<String, (u64, PluginActivityNotice)>,
    activity_events: bool,
    task_events: bool,
    task_rev: Option<u64>,
    published_task_shape: Option<(u32, u32, u32, usize)>,
    last_activity: Option<Instant>,
    activity_pending: bool,
    publication_pending: bool,
    viewport_pose: Option<([f32; 3], [f32; 3])>,
    lookup: Arc<RwLock<LookupIndex>>,
    gpu_yield_ack: bool,
    publication: Publication,
    initial_complete: bool,
    source_notices: BTreeMap<(usize, &'static str), Value>,
    submit_replies: BTreeMap<u64, Result<Option<Value>, String>>,
    settlement: bool,
    covers: VecDeque<(u64, BTreeMap<String, YieldCover>)>,
    wake: Wake,
    approval_manager: Arc<Mutex<SourceApprovalManager>>,
    pending_approvals: BTreeMap<String, (String, u64, RpcId)>,
}

struct Publication {
    last: Instant,
    next_milestone: usize,
    rejection: Option<Rejection>,
}

impl Publication {
    fn new(now: Instant) -> Self {
        Self {
            last: now,
            next_milestone: 1,
            rejection: None,
        }
    }

    fn due(&self, now: Instant, count: usize, ingest_active: bool) -> bool {
        !ingest_active
            || count >= self.next_milestone
            || now.duration_since(self.last) >= Duration::from_secs(1)
    }

    fn record(&mut self, now: Instant, count: usize) {
        self.last = now;
        while count >= self.next_milestone {
            self.next_milestone = match self.next_milestone {
                1 => 64,
                64 => 256,
                milestone => milestone.saturating_mul(2),
            };
            if self.next_milestone == usize::MAX {
                break;
            }
        }
    }
}

impl WorkerStart {
    fn into_worker(self, now: Instant) -> (Worker, Startup, Wake) {
        let Self {
            id,
            discovery,
            request,
            startup,
            supervisor,
            cache,
            approval_manager,
            identities,
            scheduler,
            lookup,
            wake,
            session,
        } = self;
        let discovery_enabled = request.has_capability(spatial_api::CAPABILITY_SEMANTIC_DISCOVERY);
        let settlement = request.has_capability(CAPABILITY_SESSION_SETTLEMENT);
        let activity_events = request.has_capability(CAPABILITY_ACTIVITY_EVENTS);
        let gpu_yield_ack = request.has_capability(CAPABILITY_GPU_YIELD_ACK);
        let task_events = request.has_capability(CAPABILITY_TASK_QUEUE);
        scheduler.register_wake(session, wake.clone());
        let mut pipeline = Pipeline::with_scheduler_and_wake(
            supervisor,
            session,
            cache,
            request,
            identities,
            scheduler,
            wake.clone(),
        );
        pipeline.set_session_str_id(id.clone());
        discovery.open_session(&id);
        if matches!(startup, Startup::Stream(_)) {
            pipeline.enable_local_watcher();
        }
        let worker = Worker {
            discovery,
            discovery_enabled,
            discovery_sent: None,
            discovery_rev: 0,
            pipeline,
            stream: StreamState::new(id),
            target: None,
            last_contact: now,
            activities: BTreeMap::new(),
            activity_seq: 0,
            published_activities: BTreeMap::new(),
            activity_events,
            task_events,
            task_rev: None,
            published_task_shape: None,
            last_activity: None,
            activity_pending: false,
            publication_pending: false,
            viewport_pose: None,
            lookup,
            gpu_yield_ack,
            publication: Publication::new(now),
            initial_complete: false,
            source_notices: BTreeMap::new(),
            submit_replies: BTreeMap::new(),
            settlement,
            covers: VecDeque::new(),
            wake: wake.clone(),
            approval_manager,
            pending_approvals: BTreeMap::new(),
        };
        (worker, startup, wake)
    }

    fn run(self, rx: &Receiver<Command>) -> Result<()> {
        let events = self
            .supervisor
            .subscribe_with_wake(self.session, self.wake.clone())?;
        let now = Instant::now();
        let (mut worker, startup, wake) = self.into_worker(now);
        worker.refresh_lookup();
        let finite = match startup {
            Startup::Stream(target) => {
                worker.attach(target);
                worker.publish(true)?;
                None
            }
            Startup::Finite { tx, deadline } => {
                let _ = tx.send((worker.pipeline.cached_scene()?.projection_wire(), false));
                Some((tx, deadline))
            }
        };
        loop {
            // Clear before polling so any producer completing during this pass
            // re-arms the wake signal and delivers a wakeup without loss.
            wake.clear();
            let now = Instant::now();
            let mut drained_events = 0usize;
            for event in events.try_iter().take(256) {
                drained_events += 1;
                worker.event(event);
            }
            if drained_events == 256 {
                wake.wake();
            }
            worker.expire_approvals(now);
            worker.pipeline.tick(now);
            worker.refresh_lookup();
            if let Some((tx, deadline)) = &finite {
                let complete =
                    worker.pipeline.ready() || now + FINITE_COMPLETION_MARGIN >= *deadline;
                if tx
                    .send((worker.pipeline.cached_scene()?.projection_wire(), complete))
                    .is_err()
                    || complete
                {
                    return Ok(());
                }
            } else {
                if worker
                    .target
                    .as_ref()
                    .is_some_and(|target| !target.connected())
                {
                    worker.detach();
                }
                if worker.target.is_some() {
                    worker.publish(false)?;
                    worker.last_contact = now;
                } else if now.duration_since(worker.last_contact) >= IDLE_TIMEOUT {
                    return Ok(());
                }
            }
            let wait = worker
                .next_deadline(now, finite.as_ref().map(|(_, d)| *d))
                .map_or(IDLE_TIMEOUT, |due| {
                    due.saturating_duration_since(Instant::now())
                });
            match rx.recv_timeout(wait) {
                Ok(Command::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                Ok(Command::Cancel(reply)) => {
                    drop(worker);
                    let _ = reply.send(Ok(()));
                    return Ok(());
                }
                Ok(Command::Wake) => {}
                Ok(command) => worker.command(command),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            while let Ok(command) = rx.try_recv() {
                match command {
                    Command::Stop => return Ok(()),
                    Command::Cancel(reply) => {
                        drop(worker);
                        let _ = reply.send(Ok(()));
                        return Ok(());
                    }
                    Command::Wake => {}
                    command => worker.command(command),
                }
            }
        }
    }
}

impl Worker {
    fn attach(&mut self, target: StreamTarget) {
        target.set_wake(self.wake.clone());
        self.target = Some(target);
        self.pipeline.scheduler.attach(self.pipeline.session_id());
        self.pipeline
            .supervisor
            .viewer_presence(self.pipeline.session_id(), self.gpu_yield_ack);
    }

    fn detach(&mut self) {
        self.target = None;
        self.pipeline.scheduler.detach(self.pipeline.session_id());
        self.viewport_pose = None;
        self.pipeline
            .supervisor
            .viewer_presence(self.pipeline.session_id(), false);
    }

    fn next_deadline(&self, now: Instant, finite_deadline: Option<Instant>) -> Option<Instant> {
        let mut earliest = self.pipeline.next_deadline(now);
        let mut consider = |due: Instant| {
            earliest = Some(earliest.map_or(due, |current| current.min(due)));
        };
        if let Some(deadline) = finite_deadline {
            consider(
                deadline
                    .checked_sub(FINITE_COMPLETION_MARGIN)
                    .unwrap_or(now),
            );
        } else if self.target.is_none() {
            consider(self.last_contact + IDLE_TIMEOUT);
        } else {
            if self.discovery_enabled {
                consider(now + Duration::from_millis(500));
            }
            if self.publication_pending {
                consider(self.publication.last + Duration::from_secs(1));
            }
            if self.activity_pending {
                if let Some(last) = self.last_activity {
                    consider(last + ACTIVITY_INTERVAL);
                }
            }
        }
        if let Ok(approvals) = self.approval_manager.lock() {
            for pending in approvals.pending_for_session(&self.stream.id) {
                consider(pending.expires_at);
            }
        }
        earliest
    }

    fn expire_approvals(&mut self, now: Instant) {
        let expired = self
            .approval_manager
            .lock()
            .map(|mut approvals| approvals.expire_timeouts_for_session(&self.stream.id, now))
            .unwrap_or_default();
        for expired in expired {
            if let Some((plugin_id, worker_gen, rpc_id)) =
                self.pending_approvals.remove(&expired.request_id)
            {
                self.pipeline.supervisor.send_host_rpc_reply(
                    &plugin_id,
                    worker_gen,
                    RpcResponse::err(
                        rpc_id,
                        RpcError::new(
                            RpcError::APPROVAL_REQUIRED,
                            "Dynamic local source approval request timed out",
                        ),
                    ),
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_ensure_local_source(
        &mut self,
        plugin_id: &str,
        worker_gen: u64,
        rpc_id: RpcId,
        canonical_path: PathBuf,
        label: Option<String>,
        recursive: bool,
        watch: bool,
        persist: bool,
    ) {
        match self
            .pipeline
            .add_dynamic_local_source(canonical_path, label, recursive, watch)
        {
            Ok(result) => {
                if result.added {
                    let event = CatalogStreamEvent::SourcesUpdated {
                        session_id: self.stream.id.clone(),
                        sources: result.sources.clone(),
                        roots: self.pipeline.current_roots(),
                        added_entry_id: Some(result.entry_id.clone()),
                        persist,
                    };
                    self.send(json!(event));
                }
                self.pipeline.supervisor.send_host_rpc_reply(
                    plugin_id,
                    worker_gen,
                    RpcResponse::ok(rpc_id, json!(result)),
                );
            }
            Err(error) => {
                self.pipeline.supervisor.send_host_rpc_reply(
                    plugin_id,
                    worker_gen,
                    RpcResponse::err(
                        rpc_id,
                        RpcError::new(RpcError::INVALID_SOURCE_PATH, error.to_string()),
                    ),
                );
            }
        }
    }

    fn command(&mut self, command: Command) {
        if !matches!(command, Command::Inspect(..) | Command::Wake) {
            self.last_contact = Instant::now();
        }
        match command {
            Command::DiscoveryCatalog(key, reply) => {
                let _ = reply.send(self.pipeline.discovery_catalog(key));
            }
            Command::DiscoveryContext(reply) => {
                let roots = self.pipeline.discovery_roots();
                let _ = reply.send(Ok(ContextInfo {
                    roots,
                    sources: self.pipeline.current_sources(),
                    session: self.pipeline.session_id(),
                }));
            }
            Command::IndexDiscovery(root, path, identity, publish, reply) => {
                let _ = reply.send(
                    self.pipeline
                        .index_discovery(&root, &path, identity, publish),
                );
            }
            Command::Stop | Command::Cancel(_) | Command::Wake => unreachable!(),
            Command::Attach(request, target, reply) => {
                if !target.connected() {
                    return;
                }
                self.stream.resync(request.stream_epoch);
                self.pipeline.set_stream_epoch(self.stream.epoch);
                self.discovery_enabled =
                    request.has_capability(spatial_api::CAPABILITY_SEMANTIC_DISCOVERY);
                self.discovery_sent = None;
                self.settlement = request.has_capability(CAPABILITY_SESSION_SETTLEMENT);
                self.activity_events = request.has_capability(CAPABILITY_ACTIVITY_EVENTS);
                self.task_events = request.has_capability(CAPABILITY_TASK_QUEUE);
                self.task_rev = None;
                self.published_task_shape = None;
                self.last_activity = None;
                self.activity_pending = false;
                self.publication_pending = false;
                self.gpu_yield_ack = request.has_capability(CAPABILITY_GPU_YIELD_ACK);
                self.attach(target);
                self.source_notices.clear();
                self.covers.clear();
                self.published_activities.clear();
                let result = self.publish(true);
                let pending_events: Vec<Value> = self
                    .approval_manager
                    .lock()
                    .map(|approvals| {
                        approvals
                            .pending_for_session(&self.stream.id)
                            .into_iter()
                            .map(|pending| json!(pending.to_stream_event()))
                            .collect()
                    })
                    .unwrap_or_default();
                for event in pending_events {
                    self.send(event);
                }
                let _ = reply.send(result);
            }
            Command::Submit(request, reply) => {
                let result = if request.stream_epoch != self.stream.epoch {
                    Err(SessionExpired(self.stream.id.clone()).into())
                } else {
                    self.submit(request)
                };
                let _ = reply.send(result);
            }
            Command::Viewport(viewport, reply) => {
                let result = if viewport.stream_epoch != self.stream.epoch {
                    Err(SessionExpired(self.stream.id.clone()).into())
                } else {
                    let now = Instant::now();
                    self.stream.acknowledge_rejections(viewport.rejection_ack);
                    if self.target.is_some() {
                        let pose = (viewport.position_cube, viewport.forward);
                        let moved = self.viewport_pose.is_some_and(|previous| {
                            previous
                                .0
                                .into_iter()
                                .zip(pose.0)
                                .chain(previous.1.into_iter().zip(pose.1))
                                .any(|(a, b)| (a - b).abs() > 0.001)
                        });
                        let moving = viewport.active && (viewport.speed.abs() > 0.001 || moved);
                        // Apply viewer committed VRAM & lending telemetry BEFORE acknowledging yield
                        // so host-yield admission sees the viewer's updated VRAM budget atomically.
                        // Legacy clients omitting VRAM telemetry preserve the conservative default budget.
                        if viewport.effective_budget_bytes > 0
                            || viewport.committed_vram_bytes.is_some()
                            || viewport.yielded
                        {
                            self.pipeline.scheduler.viewer_load_with_vram(
                                self.pipeline.session_id(),
                                viewport.decode_backlog,
                                moving,
                                viewport.lend_gpu,
                                viewport.effective_budget_bytes,
                                viewport.committed_vram_bytes,
                                viewport.yielded,
                                now,
                            );
                        } else {
                            self.pipeline.scheduler.viewer_load(
                                self.pipeline.session_id(),
                                viewport.decode_backlog,
                                moving,
                                viewport.lend_gpu,
                                now,
                            );
                        }
                        self.acknowledge(viewport.yield_ack_seq);
                        if viewport.coord_revision == self.stream.coord_revision {
                            self.viewport_pose = Some(pose);
                            self.pipeline.viewport(
                                viewport.coord_revision,
                                viewport.position_cube,
                                viewport.nearest_point_key.as_deref(),
                                viewport.request_around_camera,
                            );
                            self.pipeline.evaluate_viewport_dwell(&viewport, now);
                        }
                    } else {
                        self.acknowledge(viewport.yield_ack_seq);
                    }
                    Ok(())
                };
                let _ = reply.send(result);
            }
            Command::SourceApproval(submit, reply) => {
                let request_id = submit.request_id.clone();
                let outcome = match self.approval_manager.lock() {
                    Ok(mut approvals) => approvals.resolve_approval(Instant::now(), &submit),
                    Err(_) => {
                        let _ = reply.send(Err(anyhow!("Source approval manager unavailable")));
                        return;
                    }
                };
                let result = match outcome {
                    Ok(ApprovalResolution::Approved {
                        canonical_path,
                        label,
                        recursive,
                        watch,
                        persist,
                        ..
                    }) => {
                        if let Some((plugin_id, worker_gen, rpc_id)) =
                            self.pending_approvals.remove(&request_id)
                        {
                            self.complete_ensure_local_source(
                                &plugin_id,
                                worker_gen,
                                rpc_id,
                                canonical_path,
                                label,
                                recursive,
                                watch,
                                persist,
                            );
                        }
                        Ok(())
                    }
                    Ok(ApprovalResolution::Denied { .. }) => {
                        if let Some((plugin_id, worker_gen, rpc_id)) =
                            self.pending_approvals.remove(&request_id)
                        {
                            self.pipeline.supervisor.send_host_rpc_reply(
                                &plugin_id,
                                worker_gen,
                                RpcResponse::err(
                                    rpc_id,
                                    RpcError::new(
                                        RpcError::PERMISSION_DENIED,
                                        "User denied dynamic local source approval",
                                    ),
                                ),
                            );
                        }
                        Ok(())
                    }
                    Ok(ApprovalResolution::TimedOut { .. }) => {
                        if let Some((plugin_id, worker_gen, rpc_id)) =
                            self.pending_approvals.remove(&request_id)
                        {
                            self.pipeline.supervisor.send_host_rpc_reply(
                                &plugin_id,
                                worker_gen,
                                RpcResponse::err(
                                    rpc_id,
                                    RpcError::new(
                                        RpcError::APPROVAL_REQUIRED,
                                        "Dynamic local source approval timed out",
                                    ),
                                ),
                            );
                        }
                        Ok(())
                    }
                    Ok(ApprovalResolution::RejectedIdentityChanged { reason, .. }) => {
                        if let Some((plugin_id, worker_gen, rpc_id)) =
                            self.pending_approvals.remove(&request_id)
                        {
                            self.pipeline.supervisor.send_host_rpc_reply(
                                &plugin_id,
                                worker_gen,
                                RpcResponse::err(
                                    rpc_id,
                                    RpcError::new(RpcError::INVALID_SOURCE_PATH, reason.clone()),
                                ),
                            );
                        }
                        Err(anyhow!(reason))
                    }
                    Err(error) => Err(anyhow!(error.message())),
                };
                let _ = reply.send(result);
            }
            Command::Action(event) => self.send(event),
            Command::Inspect(params, reply) => {
                let _ = reply.send(
                    self.pipeline
                        .catalog
                        .inspection_page(&self.stream.id, &params),
                );
            }
            Command::HostUnproject {
                plugin_id,
                worker_gen,
                can_catalog_read,
                rpc_id,
                params,
            } => {
                self.pipeline.handle_host_unproject(
                    plugin_id,
                    worker_gen,
                    can_catalog_read,
                    rpc_id,
                    params,
                );
            }
            Command::HostSessionPointsUpsert {
                plugin_id,
                plugin_alias,
                plugin_data_dir,
                worker_gen,
                rpc_id,
                params,
            } => {
                let response = match self.pipeline.upsert_session_points(
                    &plugin_id,
                    &plugin_alias,
                    &plugin_data_dir,
                    params,
                ) {
                    Ok(result) => RpcResponse::ok(rpc_id, json!(result)),
                    Err((code, message)) => RpcResponse::err(rpc_id, RpcError::new(code, message)),
                };
                self.pipeline
                    .supervisor
                    .send_host_rpc_reply(&plugin_id, worker_gen, response);
            }
            Command::HostSessionPointsRemove {
                plugin_id,
                worker_gen,
                rpc_id,
                params,
            } => {
                let result = self.pipeline.remove_session_points(&plugin_id, params);
                self.pipeline.supervisor.send_host_rpc_reply(
                    &plugin_id,
                    worker_gen,
                    RpcResponse::ok(rpc_id, json!(result)),
                );
            }
            Command::HostEnsureLocalSource {
                plugin_id,
                plugin_label,
                os_trusted,
                permissions_digest,
                has_perm,
                worker_gen,
                rpc_id,
                params,
            } => {
                let caller = ApprovalCaller {
                    session_id: &self.stream.id,
                    stream_epoch: self.stream.epoch,
                    plugin_id: &plugin_id,
                    plugin_label: &plugin_label,
                    os_trusted,
                    permissions_digest: &permissions_digest,
                    has_manage_local_sources_perm: has_perm,
                };
                let existing = self.pipeline.existing_local_roots();
                let check = match self.approval_manager.lock() {
                    Ok(mut approvals) => {
                        approvals.request_approval(Instant::now(), &caller, &params, &existing)
                    }
                    Err(_) => {
                        self.pipeline.supervisor.send_host_rpc_reply(
                            &plugin_id,
                            worker_gen,
                            RpcResponse::err(
                                rpc_id,
                                RpcError::new(
                                    RpcError::INTERNAL_ERROR,
                                    "Source approval manager unavailable",
                                ),
                            ),
                        );
                        return;
                    }
                };
                match check {
                    Ok(ApprovalCheck::AlreadyCovered { canonical_path }) => {
                        self.complete_ensure_local_source(
                            &plugin_id,
                            worker_gen,
                            rpc_id,
                            canonical_path,
                            params.label,
                            params.recursive,
                            params.watch,
                            false,
                        );
                    }
                    Ok(ApprovalCheck::PreApproved {
                        canonical_path,
                        recursive,
                        watch,
                        persist,
                    }) => {
                        self.complete_ensure_local_source(
                            &plugin_id,
                            worker_gen,
                            rpc_id,
                            canonical_path,
                            params.label,
                            recursive,
                            watch,
                            persist,
                        );
                    }
                    Ok(ApprovalCheck::NeedsPrompt(pending)) => {
                        if self.target.is_none() {
                            if let Ok(mut approvals) = self.approval_manager.lock() {
                                approvals.cancel_request(&pending.request_id);
                            }
                            self.pipeline.supervisor.send_host_rpc_reply(
                                &plugin_id,
                                worker_gen,
                                RpcResponse::err(
                                    rpc_id,
                                    RpcError::new(
                                        RpcError::APPROVAL_REQUIRED,
                                        "No attached viewer to confirm dynamic local source",
                                    ),
                                ),
                            );
                        } else {
                            let event = json!(pending.to_stream_event());
                            self.pending_approvals.insert(
                                pending.request_id.clone(),
                                (plugin_id, worker_gen, rpc_id),
                            );
                            self.send(event);
                        }
                    }
                    Err(error) => {
                        self.pipeline.supervisor.send_host_rpc_reply(
                            &plugin_id,
                            worker_gen,
                            RpcResponse::err(
                                rpc_id,
                                RpcError::new(error.rpc_code(), error.message()),
                            ),
                        );
                    }
                }
            }
            Command::HostReactivePanelUpdate { plugin_id, params } => {
                self.pipeline.apply_reactive_panel_state(
                    &plugin_id,
                    &params.reactive_id,
                    params.state,
                );
            }
            Command::CancelHostRpc {
                plugin_id,
                worker_gen,
                rpc_id,
            } => {
                self.pipeline
                    .cancel_host_rpc(&plugin_id, worker_gen, &rpc_id);
                let matching: Vec<String> = self
                    .pending_approvals
                    .iter()
                    .filter(|(_, (pid, wgen, rid))| {
                        pid == &plugin_id && *wgen == worker_gen && rid == &rpc_id
                    })
                    .map(|(req_id, _)| req_id.clone())
                    .collect();
                for req_id in matching {
                    self.pending_approvals.remove(&req_id);
                    if let Ok(mut approvals) = self.approval_manager.lock() {
                        approvals.cancel_request(&req_id);
                    }
                }
            }
        }
    }

    fn submit(&mut self, request: ProjectionRequest) -> Result<Option<Value>> {
        let _permit = self.pipeline.scheduler.try_permit(
            self.pipeline.session_id(),
            "core:submit",
            "Applying controls",
            Lane::Interactive,
            0,
        );
        let seq = request.submit_seq;
        if let Some(previous) = self.submit_replies.get(&seq) {
            return previous.clone().map_err(anyhow::Error::msg);
        }
        if self.settlement
            && self.pipeline.is_new_submit(seq)
            && self.stream.rejections.len() + self.pipeline.pending_submit_count()
                >= MAX_PENDING_NOTICES
        {
            return Err(SessionBusy(self.stream.id.clone()).into());
        }
        let result = self.pipeline.update_request(request).and_then(|rejection| {
            rejection
                .map(|rejection| self.rejection_wire(&rejection))
                .transpose()
        });
        if matches!(result, Ok(None)) {
            self.refresh_lookup();
        }
        // A timed-out caller retries the same sequence. Replay validation
        // failures after the pipeline has recorded that sequence.
        if seq != 0 && !matches!(result, Ok(None)) {
            self.submit_replies.insert(
                seq,
                result
                    .as_ref()
                    .map(Clone::clone)
                    .map_err(ToString::to_string),
            );
            if self.submit_replies.len() > MAX_PENDING_NOTICES {
                self.submit_replies.pop_first();
            }
        }
        result
    }

    fn rejection_wire(&self, rejection: &Rejection) -> Result<Value> {
        let scene = self.pipeline.cached_scene()?;
        let mut wire = scene.panel.wire();
        wire["clear_drafts"] = json!(rejection.clear_drafts);
        Ok(json!({"panel": wire}))
    }

    fn event(&mut self, event: Event) {
        match event {
            Event::Activity {
                plugin_id,
                generation,
                notice,
            } => {
                self.pipeline.plugin_activity(&plugin_id, &notice);
                if notice == PluginActivityNotice::default() {
                    self.activities.remove(&plugin_id);
                } else {
                    self.activities.insert(plugin_id, (generation, notice));
                }
            }
            Event::Source {
                plugin_id,
                generation,
                batch,
                reservation,
            } => {
                self.pipeline.source_batch(&plugin_id, generation, batch);
                drop(reservation);
            }
            Event::Restarted {
                plugin_id,
                generation,
            } => {
                let cancelled = self
                    .approval_manager
                    .lock()
                    .map(|mut approvals| {
                        approvals.cancel_plugin_for_session(&self.stream.id, &plugin_id)
                    })
                    .unwrap_or_default();
                for pending in cancelled {
                    self.pending_approvals.remove(&pending.request_id);
                }
                self.pipeline.restart(&plugin_id, generation);
            }
        }
    }

    fn send(&mut self, value: Value) {
        if let Some(target) = &self.target {
            if !target.send(value, &self.stream) {
                self.detach();
            }
        }
    }

    fn publish(&mut self, force_baseline: bool) -> Result<()> {
        let now = Instant::now();
        self.publish_source_notices(!force_baseline);
        let settled = self.pipeline.initial_load_settled();
        let completion_changed = !self.initial_complete && settled;
        let deferred = std::mem::take(&mut self.pipeline.deferred_rejections);
        let rejected = !deferred.is_empty();
        for rejection in deferred {
            self.stream.rejection_serial += 1;
            self.stream.rejections.push_back(SubmitRejection {
                serial: self.stream.rejection_serial,
                submit_seq: rejection.submit_seq,
                message: rejection.message,
                clear_drafts: rejection.clear_drafts,
            });
        }
        if !self.settlement {
            while self.stream.rejections.len() > MAX_PENDING_NOTICES {
                self.stream.rejections.pop_front();
            }
        }
        self.stream.rejections_dirty |= rejected;
        let count = self.pipeline.catalog.len();
        let previous = self.stream.previous.as_ref();
        let handoff_pending = previous.is_some_and(|scene| {
            self.pipeline
                .layout_handoff_pending(&scene.view_key.layout_id)
        });
        let submit_finished = previous
            .is_some_and(|scene| scene.submit_seq != self.pipeline.published_submit())
            || self.publication.rejection != self.pipeline.rejection;
        let reactive_dirty = self.pipeline.take_reactive_scene_dirty();
        if !handoff_pending
            && (force_baseline
                || completion_changed
                || submit_finished
                || reactive_dirty
                || self
                    .publication
                    .due(now, count, self.pipeline.ingest_active()))
        {
            let mut scene = self.pipeline.cached_scene()?;
            self.initial_complete |= settled;
            if scene.complete != self.initial_complete {
                Arc::make_mut(&mut scene).complete = self.initial_complete;
            }
            self.publication.record(now, count);
            self.publication.rejection = self.pipeline.rejection.clone();
            self.publication_pending = false;
            self.send_scenes(scene);
        } else {
            self.publication_pending = !handoff_pending && self.pipeline.ingest_active();
            if force_baseline || rejected {
                if let Some(scene) = previous.cloned() {
                    self.send_scenes(scene);
                }
            }
        }
        if force_baseline {
            self.publish_source_notices(true);
        }
        if self.discovery_enabled {
            let stamp = (
                crate::discovery::offer(
                    &self.pipeline.supervisor.discovery_providers()?,
                    &self.pipeline.active_layout(),
                ),
                self.discovery.pending_count(),
            );
            let changed = self.discovery_sent.as_ref() != Some(&stamp);
            if changed {
                self.discovery_rev += 1;
            }
            if force_baseline || changed {
                self.send(serde_json::to_value(CatalogStreamEvent::DiscoveryOffer {
                    session_id: self.stream.id.clone(),
                    stream_epoch: self.stream.epoch,
                    revision: self.discovery_rev,
                    offer: stamp.0.clone(),
                    pending_count: stamp.1,
                })?);
                self.discovery_sent = Some(stamp);
            }
        }
        self.publish_activity(now);
        Ok(())
    }

    fn send_scenes(&mut self, scene: Arc<Scene>) {
        let prev_rev = self.stream.coord_revision;
        let events = self.stream.publish(scene.clone());
        if self.stream.coord_revision != prev_rev {
            self.pipeline
                .on_coord_revision_change(self.stream.coord_revision);
        }
        self.pipeline
            .frame_published(&scene, self.stream.coord_revision);
        if !events.is_empty()
            && self
                .target
                .as_ref()
                .is_some_and(|target| !target.send_batch(events, &self.stream))
        {
            self.detach();
        }
    }

    fn refresh_lookup(&mut self) {
        let revision = (
            self.pipeline.catalog.lookup_revision,
            self.pipeline.lookup_revision(),
        );
        let active_layout = self.pipeline.active_layout();
        let plugin_controls = self.pipeline.action_plugin_controls();
        let (current_rev, meta_changed) = {
            let lookup = self.lookup.read().expect("catalog lookup");
            (
                lookup.revision,
                lookup.active_layout != active_layout || lookup.plugin_controls != plugin_controls,
            )
        };
        if current_rev == Some(revision) && !meta_changed {
            return;
        }
        let patch = self.pipeline.catalog.take_dirty_lookup();
        match (current_rev, patch) {
            (Some(prev_rev), LookupPatch::Keys(keys)) if prev_rev == revision => {
                let mut lookup = self.lookup.write().expect("catalog lookup");
                lookup.active_layout = active_layout;
                lookup.plugin_controls = plugin_controls;
                if !keys.is_empty() {
                    lookup.apply_keys(&self.pipeline, &keys, revision);
                }
            }
            (Some((_, prev_pipe_rev)), LookupPatch::Keys(keys)) if prev_pipe_rev == revision.1 => {
                let mut lookup = self.lookup.write().expect("catalog lookup");
                lookup.active_layout = active_layout;
                lookup.plugin_controls = plugin_controls;
                lookup.apply_keys(&self.pipeline, &keys, revision);
            }
            _ => {
                let lookup = LookupIndex::build(&self.pipeline, revision);
                *self.lookup.write().expect("catalog lookup") = lookup;
            }
        }
    }

    fn publish_source_notices(&mut self, include_progress: bool) {
        let mut latest = BTreeMap::new();
        let notices: Vec<_> = self
            .pipeline
            .source_notices
            .iter()
            .filter(|((_, kind), _)| include_progress || *kind != "progress")
            .filter_map(|(&key, value)| {
                latest.insert(key, value.clone());
                (self.source_notices.get(&key) != Some(value)).then(|| value.clone())
            })
            .collect();
        self.source_notices = latest;
        for notice in notices {
            self.send(notice);
        }
    }

    fn publish_activity(&mut self, now: Instant) {
        if !(self.activity_events || self.gpu_yield_ack || self.task_events) {
            return;
        }
        let summary = self
            .task_events
            .then(|| self.pipeline.scheduler.summary(self.pipeline.session_id()));
        let revision = summary.as_ref().map(|summary| summary.rev);
        let activities_changed = self.published_activities != self.activities;
        if !activities_changed && revision == self.task_rev {
            self.activity_pending = false;
            return;
        }
        let task_shape = summary.as_ref().map(|summary| {
            (
                summary.running,
                summary.queued,
                summary.paused,
                summary.tasks.len(),
            )
        });
        let urgent = activities_changed || task_shape != self.published_task_shape;
        if !urgent
            && self
                .last_activity
                .is_some_and(|last| now.duration_since(last) < ACTIVITY_INTERVAL)
        {
            self.activity_pending = true;
            return;
        }
        self.published_activities.clone_from(&self.activities);
        self.last_activity = Some(now);
        self.activity_pending = false;
        self.task_rev = revision;
        self.published_task_shape = task_shape;
        self.activity_seq = self.pipeline.supervisor.id();
        let seq = self.activity_seq;
        let plus: Vec<_> = self
            .activities
            .iter()
            .filter(|(_, (_, notice))| {
                notice.busy_local_gpu && notice.local_gpu_shared && notice.yield_request.is_some()
            })
            .collect();
        let active_jobs = self.activities.values().fold(0u32, |sum, (_, notice)| {
            sum.saturating_add(notice.active_jobs)
        });
        let evict_to_mib = plus
            .iter()
            .filter_map(|(_, (_, notice))| notice.evict_to_mib)
            .min();
        let message = self
            .activities
            .values()
            .find_map(|(_, notice)| notice.message.as_deref());
        if self.gpu_yield_ack {
            self.covers.push_back((
                seq,
                plus.iter()
                    .map(|(id, (generation, notice))| {
                        (
                            (*id).clone(),
                            YieldCover {
                                generation: *generation,
                                request: notice.yield_request.expect("explicit yield request"),
                            },
                        )
                    })
                    .collect(),
            ));
            if self.covers.len() > 128 {
                self.covers.pop_front();
            }
        }
        let mut event = json!({
            "kind": "activity", "session_id": self.stream.id, "stream_epoch": self.stream.epoch,
            "seq": seq, "busy_local_gpu": self.activities.values().any(|(_, notice)| notice.busy_local_gpu),
            "local_gpu_shared": !plus.is_empty(), "evict_to_mib": evict_to_mib,
            "active_jobs": active_jobs, "message": message,
        });
        if let Some(summary) = summary {
            event["tasks"] = json!(summary);
        }
        self.send(event);
    }

    fn acknowledge(&mut self, seq: u64) {
        if seq == 0 || seq > self.activity_seq {
            return;
        }
        let mut newest = BTreeMap::new();
        while self
            .covers
            .front()
            .is_some_and(|(covered, _)| *covered <= seq)
        {
            if let Some((_, requests)) = self.covers.pop_front() {
                newest.extend(requests);
            }
        }
        for (id, cover) in newest {
            self.pipeline.supervisor.yield_ack(
                self.pipeline.session_id(),
                &id,
                cover.generation,
                cover.request,
            );
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.discovery.close_session(&self.stream.id);
        if let Ok(mut approvals) = self.approval_manager.lock() {
            approvals.cancel_session(&self.stream.id);
        }
        for (_, (plugin_id, worker_gen, rpc_id)) in std::mem::take(&mut self.pending_approvals) {
            self.pipeline.supervisor.send_host_rpc_reply(
                &plugin_id,
                worker_gen,
                RpcResponse::err(rpc_id, RpcError::new(RpcError::CANCELLED, "Session closed")),
            );
        }
    }
}

impl Scene {
    fn projection_wire(&self) -> Value {
        json!({"panel": self.panel.wire(), "projection": self.page, "view_key": self.view_key})
    }
}

pub struct StreamState {
    pub id: String,
    pub epoch: u64,
    pub coord_revision: u64,
    started: bool,
    previous: Option<Arc<Scene>>,
    baseline: bool,
    rejections: VecDeque<SubmitRejection>,
    rejections_dirty: bool,
    rejection_serial: u64,
}

impl StreamState {
    pub fn new(id: String) -> Self {
        Self {
            id,
            epoch: 1,
            coord_revision: 1,
            previous: None,
            baseline: true,
            rejections: VecDeque::new(),
            rejections_dirty: false,
            rejection_serial: 0,
            started: false,
        }
    }

    fn acknowledge_rejections(&mut self, serial: u64) {
        if serial <= self.rejection_serial {
            while self
                .rejections
                .front()
                .is_some_and(|rejection| rejection.serial <= serial)
            {
                self.rejections.pop_front();
            }
        }
    }

    pub fn resync(&mut self, requested: u64) {
        self.epoch = self.epoch.saturating_add(1).max(requested);
        self.baseline = true;
    }

    pub fn publish(&mut self, scene: Arc<Scene>) -> Vec<Value> {
        if !self.baseline
            && !self.rejections_dirty
            && self
                .previous
                .as_ref()
                .is_some_and(|previous| Arc::ptr_eq(previous, &scene))
        {
            return Vec::new();
        }
        let coordinate_change = self
            .previous
            .as_ref()
            .is_some_and(|previous| previous.coordinate_frame != scene.coordinate_frame);
        if self.started && coordinate_change {
            self.coord_revision += 1;
        }
        let events = if self.baseline
            || coordinate_change
            || self
                .previous
                .as_ref()
                .is_none_or(|previous| previous.page.cap_table != scene.page.cap_table)
        {
            vec![self.snapshot(&scene)]
        } else {
            self.delta(self.previous.as_ref().expect("baseline"), &scene)
                .map_or_else(Vec::new, chunk_delta)
        };
        self.baseline = false;
        self.rejections_dirty = false;
        self.started = true;
        self.previous = Some(scene);
        events
    }

    fn snapshot(&self, scene: &Scene) -> Value {
        let mut value = json!({
            "kind": "snapshot", "session_id": self.id, "stream_epoch": self.epoch,
            "coord_revision": self.coord_revision, "applied_submit_seq": scene.submit_seq,
            "view_key": scene.view_key, "roots": scene.roots, "panel": scene.panel.wire(),
            "projection": scene.page, "complete": scene.complete,
        });
        if !self.rejections.is_empty() {
            value["submit_rejections"] = json!(self.rejections);
        }
        value
    }

    fn delta(&self, old: &Scene, new: &Scene) -> Option<Value> {
        let before: BTreeMap<_, _> = old
            .page
            .points
            .iter()
            .filter_map(|point| Some((point.point_key.as_deref()?, point)))
            .collect();
        let after: BTreeMap<_, _> = new
            .page
            .points
            .iter()
            .filter_map(|point| Some((point.point_key.as_deref()?, point)))
            .collect();
        let upserts: Vec<_> = after
            .iter()
            .filter_map(|(key, point)| {
                let old_point = before.get(key);
                (old_point != Some(point)).then(|| {
                    let mut point = (*point).clone();
                    if old.frame != new.frame
                        && new.view_key.layout_id != crate::core_builtin::GRID
                        && old_point.is_some_and(|old| old.position != point.position)
                    {
                        point.mutable_position = true;
                    }
                    point
                })
            })
            .collect();
        let removals: Vec<_> = before
            .keys()
            .filter(|key| !after.contains_key(*key))
            .collect();
        let panel_changed = old.panel != new.panel;
        let score_changed = old.page.score_label != new.page.score_label;
        let seq_changed = old.submit_seq != new.submit_seq;
        let completion_changed = old.complete != new.complete;
        let inferred_total = old.page.total.max(old.page.points.len()) - old.page.points.len()
            + new.page.points.len();
        let total_changed = old.page.total != new.page.total || inferred_total != new.page.total;
        if upserts.is_empty()
            && removals.is_empty()
            && !panel_changed
            && !score_changed
            && !seq_changed
            && !completion_changed
            && !total_changed
            && !self.rejections_dirty
        {
            return None;
        }
        let mut event = json!({
            "kind": "delta", "session_id": self.id, "stream_epoch": self.epoch,
            "coord_revision": self.coord_revision, "upserts": upserts, "removals": removals,
            "applied_submit_seq": new.submit_seq,
        });
        if self.rejections_dirty {
            event["submit_rejections"] = json!(self.rejections);
        }
        if completion_changed {
            event["complete"] = json!(new.complete);
        }
        event["total"] = json!(new.page.total);
        if panel_changed {
            event["panel"] = new.panel.wire();
        }
        if score_changed {
            event["score_label"] = json!(new.page.score_label);
        }
        Some(event)
    }
}

fn chunk_delta(mut event: Value) -> Vec<Value> {
    if serde_json::to_vec(&event).expect("delta").len() <= MAX_DELTA_BYTES {
        return vec![event];
    }
    let upserts = std::mem::take(event["upserts"].as_array_mut().expect("delta upserts"));
    let removals = std::mem::take(event["removals"].as_array_mut().expect("delta removals"));
    let extras = [
        "panel",
        "complete",
        "score_label",
        "submit_rejections",
        "applied_submit_seq",
    ]
    .map(|key| {
        (
            key,
            event.as_object_mut().expect("delta object").remove(key),
        )
    });
    let overhead = serde_json::to_vec(&event).expect("delta").len();
    let mut size = overhead;
    let mut chunks = Vec::new();
    for (key, values) in [("removals", removals), ("upserts", upserts)] {
        for value in values {
            let bytes = serde_json::to_vec(&value).expect("delta entry").len() + 1;
            if size != overhead && size + bytes > MAX_DELTA_BYTES {
                let mut empty = event.clone();
                empty["removals"] = json!([]);
                empty["upserts"] = json!([]);
                chunks.push(std::mem::replace(&mut event, empty));
                size = overhead;
            }
            event[key]
                .as_array_mut()
                .expect("delta entries")
                .push(value);
            size += bytes;
        }
    }
    let mut final_event = event.clone();
    for (key, value) in extras {
        if let Some(value) = value {
            final_event[key] = value;
        }
    }
    if size != overhead && serde_json::to_vec(&final_event).expect("delta").len() > MAX_DELTA_BYTES
    {
        chunks.push(event);
        final_event["removals"] = json!([]);
        final_event["upserts"] = json!([]);
    }
    chunks.push(final_event);
    chunks
}

#[derive(Default)]
struct StreamQueue {
    scenes: usize,
    events: VecDeque<(bool, VecDeque<Value>)>,
    closed: bool,
    wake: Option<Wake>,
}

struct StreamTarget(Arc<(Mutex<StreamQueue>, Condvar)>);

impl StreamTarget {
    fn set_wake(&self, wake: Wake) {
        let mut queue = self.0 .0.lock().unwrap();
        if queue.closed {
            drop(queue);
            wake.wake();
        } else {
            queue.wake = Some(wake);
        }
    }

    fn connected(&self) -> bool {
        !self.0 .0.lock().unwrap().closed
    }

    fn send(&self, value: Value, state: &StreamState) -> bool {
        self.send_batch(vec![value], state)
    }

    fn send_batch(&self, events: Vec<Value>, state: &StreamState) -> bool {
        let mut events = VecDeque::from(events);
        let value = events.front().expect("nonempty publication");
        let (queue, changed) = &*self.0;
        let mut queue = queue.lock().unwrap();
        if queue.closed {
            return false;
        }
        let kind = value["kind"].as_str();
        let scene = matches!(kind, Some("snapshot" | "delta"));
        if scene {
            if queue.scenes == MAX_PENDING_SCENES || (queue.scenes > 0 && kind == Some("snapshot"))
            {
                // A full snapshot can replace every pending delta independently
                // of which prefix of the stream the reader already consumed.
                let first_scene = queue
                    .events
                    .iter()
                    .position(|(is_scene, _)| *is_scene)
                    .expect("queued scene");
                queue.events.retain(|(is_scene, _)| !is_scene);
                if kind != Some("snapshot") {
                    events = VecDeque::from([
                        state.snapshot(state.previous.as_ref().expect("published scene"))
                    ]);
                }
                queue.events.insert(first_scene, (true, events));
                queue.scenes = 1;
                changed.notify_one();
                return true;
            }
            queue.scenes += 1;
        } else {
            if let Some(index) = queue.events.iter().position(|(is_scene, old)| {
                let old = old.front().expect("queued notice");
                !is_scene
                    && old["kind"] == value["kind"]
                    && match kind {
                        Some("activity") => true,
                        Some("action_state") => {
                            old["job_id"] == value["job_id"]
                                && old["state"]["status"] == value["state"]["status"]
                                && old["state"]["progress"].is_number()
                                    == value["state"]["progress"].is_number()
                        }
                        Some("progress") => old["source"] == value["source"],
                        _ => false,
                    }
            }) {
                queue.events.remove(index);
            }
            if queue.events.len() - queue.scenes >= MAX_PENDING_NOTICES {
                let index = queue
                    .events
                    .iter()
                    .position(|(is_scene, queued)| {
                        !is_scene
                            && !matches!(
                                queued.front().and_then(|v| v["kind"].as_str()),
                                Some(
                                    "sources_updated"
                                        | "source_approval_request"
                                        | "discovery_offer"
                                )
                            )
                    })
                    .or_else(|| queue.events.iter().position(|(is_scene, _)| !is_scene))
                    .unwrap();
                queue.events.remove(index);
            }
        }
        queue.events.push_back((scene, events));
        changed.notify_one();
        true
    }
}

impl Drop for StreamTarget {
    fn drop(&mut self) {
        close_stream(&self.0);
    }
}

pub struct Stream {
    queue: Arc<(Mutex<StreamQueue>, Condvar)>,
    cursor: Cursor<Vec<u8>>,
}

impl Stream {
    fn channel() -> (StreamTarget, Self) {
        let queue = Arc::new((Mutex::new(StreamQueue::default()), Condvar::new()));
        (
            StreamTarget(Arc::clone(&queue)),
            Self {
                queue,
                cursor: Cursor::default(),
            },
        )
    }
}

fn close_stream(shared: &(Mutex<StreamQueue>, Condvar)) {
    let wake = {
        let mut queue = shared.0.lock().unwrap();
        queue.closed = true;
        queue.wake.take()
    };
    shared.1.notify_one();
    if let Some(wake) = wake {
        wake.wake();
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        close_stream(&self.queue);
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let read = self.cursor.read(buf)?;
        if read != 0 {
            return Ok(read);
        }
        let (queue, changed) = &*self.queue;
        let (mut queue, _) = changed
            .wait_timeout_while(queue.lock().unwrap(), HEARTBEAT, |queue| {
                !queue.closed && queue.events.is_empty()
            })
            .unwrap();
        let closed = queue.closed;
        let value = match queue.events.front_mut() {
            Some((scene, values)) => {
                let value = values.pop_front().expect("queued event");
                if values.is_empty() {
                    let scene = *scene;
                    queue.events.pop_front();
                    queue.scenes -= usize::from(scene);
                }
                value
            }
            None if closed => return Ok(0),
            None => json!({"kind": "heartbeat"}),
        };
        drop(queue);
        self.cursor = Cursor::new(line(&value));
        self.cursor.read(buf)
    }
}

pub fn line(value: &Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec(value).expect("serializable event");
    bytes.push(b'\n');
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_shutdown_waits_for_publication_and_live_index() {
        let scratch = tempfile::tempdir().unwrap();
        // The session keeps its roots canonical, which on Windows is not
        // how the temporary directory is spelled.
        let root = scratch.path().canonicalize().unwrap().join("images");
        std::fs::create_dir(&root).unwrap();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let sessions = Sessions::new(supervisor, scratch.path().join("cache"));
        let (target, _stream) = Stream::channel();
        let request = ProjectionRequest::new(10).with_roots(vec![root.display().to_string()]);
        sessions.start(request, Startup::Stream(target)).unwrap();
        let id = sessions
            .manager
            .sessions
            .lock()
            .unwrap()
            .keys()
            .next()
            .unwrap()
            .clone();
        let identity = crate::fs_watch::dir_identity(&root).unwrap();
        let path = root.join("approved.png");
        let (publishing, entered) = mpsc::channel();
        let (resume, blocked) = mpsc::channel();
        thread::scope(|scope| {
            let destination = path.clone();
            let approve = scope.spawn(|| {
                sessions.index_discovery(
                    &id,
                    &root,
                    &path,
                    identity,
                    Box::new(move || {
                        publishing.send(()).unwrap();
                        blocked.recv_timeout(COMMAND_TIMEOUT).unwrap();
                        std::fs::write(destination, b"image")?;
                        Ok(())
                    }),
                )
            });
            entered.recv_timeout(COMMAND_TIMEOUT).unwrap();
            assert!(sessions.manager.shutting_down.try_write().is_err());
            let stop = scope.spawn(|| sessions.shutdown());
            resume.send(()).unwrap();
            approve.join().unwrap().unwrap();
            stop.join().unwrap();
        });
        assert!(path.is_file());
        assert!(sessions
            .index_discovery(&id, &root, &path, identity, Box::new(|| panic!()))
            .is_err());
    }

    #[test]
    fn inspecting_a_detached_worker_does_not_refresh_last_contact() {
        let scratch = tempfile::tempdir().unwrap();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let (target, _stream) = Stream::channel();
        let start = WorkerStart {
            discovery: Discovery::new(scratch.path(), supervisor.clone(), Scheduler::default()),
            id: "fixture".into(),
            request: ProjectionRequest::new(10),
            startup: Startup::Stream(target),
            session: supervisor.id(),
            supervisor,
            cache: scratch.path().join("cache"),
            approval_manager: Arc::new(Mutex::new(SourceApprovalManager::new(
                scratch.path().to_path_buf(),
                None,
            ))),
            identities: Identities::default(),
            scheduler: Scheduler::default(),
            lookup: Arc::default(),
            wake: Wake::noop(),
        };
        let previous_contact = Instant::now() - IDLE_TIMEOUT;
        let (mut worker, _, _) = start.into_worker(previous_contact);
        let (reply, response) = mpsc::channel();
        worker.command(Command::Inspect(CatalogSnapshotParams::default(), reply));
        assert_eq!(response.try_recv().unwrap().unwrap().session_id, "fixture");
        assert_eq!(worker.last_contact, previous_contact);
    }

    #[test]
    fn catalog_reader_skips_finite_sessions() {
        let scratch = tempfile::tempdir().unwrap();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let sessions = Sessions::new(supervisor, scratch.path().join("cache"));
        let (stream_tx, stream_rx) = mpsc::channel();
        let (finite_tx, finite_rx) = mpsc::channel();
        {
            let mut map = sessions.manager.sessions.lock().unwrap();
            map.insert(
                "stream".into(),
                SessionHandle {
                    tx: stream_tx,
                    session: 1,
                    finite: false,
                    lookup: Arc::default(),
                    worker: Arc::default(),
                },
            );
            map.insert(
                "finite".into(),
                SessionHandle {
                    tx: finite_tx,
                    session: 2,
                    finite: true,
                    lookup: Arc::default(),
                    worker: Arc::default(),
                },
            );
        }
        let responder = thread::spawn(move || {
            if let Ok(Command::Inspect(_, reply)) = stream_rx.recv() {
                let _ = reply.send(Ok(CatalogSnapshot {
                    session_id: "stream".into(),
                    total: 0,
                    next_cursor: None,
                    items: Vec::new(),
                }));
            }
        });
        let reader = CatalogReader(Arc::downgrade(&sessions.manager));
        assert!(reader
            .snapshot(CatalogSnapshotParams {
                session_id: Some("finite".into()),
                ..Default::default()
            })
            .unwrap()
            .is_none());
        let latest = reader
            .snapshot(CatalogSnapshotParams::default())
            .unwrap()
            .expect("streaming session selected");
        assert_eq!(latest.session_id, "stream");
        assert!(finite_rx.try_recv().is_err());
        responder.join().unwrap();
    }

    #[test]
    fn lookup_uses_shared_indexes_without_a_worker_and_rejects_conflicts() {
        let scratch = tempfile::tempdir().unwrap();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let sessions = Sessions::new(supervisor, scratch.path().join("cache"));
        let mut receivers = Vec::new();
        let key = ItemKey::parse("test:item").unwrap();
        let add = |id: &str, path: &str| {
            let (tx, rx) = mpsc::channel();
            let index = LookupIndex {
                media: BTreeMap::from([(key.clone(), MediaTarget::File(path.into()))]),
                paths: BTreeMap::from([("media".into(), key.clone())]),
                ..Default::default()
            };
            sessions.manager.sessions.lock().unwrap().insert(
                id.into(),
                SessionHandle {
                    tx,
                    session: 0,
                    finite: false,
                    lookup: Arc::new(RwLock::new(index)),
                    worker: Arc::default(),
                },
            );
            rx
        };
        receivers.push(add("one", "/one"));
        assert_eq!(
            sessions.media(None, "media".into(), Some("one")).unwrap(),
            Some(MediaTarget::File("/one".into()))
        );
        receivers.push(add("two", "/two"));
        let error = sessions.media(None, "media".into(), None).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Catalog target belongs to multiple sessions"
        );
        assert!(receivers.iter().all(|rx| rx.try_recv().is_err()));
    }

    #[test]
    fn a_retried_submit_replays_its_validation_failure() {
        let scratch = tempfile::tempdir().unwrap();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let sessions = Sessions::new(supervisor, scratch.path().join("cache"));
        let request =
            ProjectionRequest::new(10).with_client_capabilities(vec![CAPABILITY_PANEL_V2.into()]);
        let mut reader = io::BufReader::new(sessions.stream(request.clone()).unwrap());
        let mut line = String::new();
        io::BufRead::read_line(&mut reader, &mut line).unwrap();
        let initial: Value = serde_json::from_str(&line).unwrap();
        let id = initial["session_id"].as_str().unwrap();
        let request = request
            .with_session(id, 1)
            .with_submit_seq(1)
            .with_controls(Default::default(), Some("missing".into()));
        let (reply, receiver) = mpsc::channel();
        drop(receiver);
        sessions
            .handle(id)
            .unwrap()
            .tx
            .send(Command::Submit(request.clone(), reply))
            .unwrap();
        let failure = sessions.projection(request).unwrap_err().to_string();
        assert!(failure.contains("Unknown control missing"));
    }

    #[test]
    fn rejection_history_acknowledges_delivery_order_instead_of_submit_order() {
        let mut stream = StreamState::new("fixture".into());
        stream.rejection_serial = 2;
        stream.rejections = [(1, 3), (2, 1)]
            .into_iter()
            .map(|(serial, submit_seq)| SubmitRejection {
                serial,
                submit_seq,
                message: "Rejected".into(),
                clear_drafts: false,
            })
            .collect();
        stream.acknowledge_rejections(3);
        assert_eq!(stream.rejections.len(), 2);
        stream.acknowledge_rejections(1);
        assert_eq!(stream.rejections.front().unwrap().submit_seq, 1);
        stream.acknowledge_rejections(2);
        assert!(stream.rejections.is_empty());
    }

    #[test]
    fn slow_reader_gets_a_current_baseline_without_detaching() {
        let scratch = tempfile::tempdir().unwrap();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().into(),
            ProjectionRequest::new(10),
            Identities::default(),
        );
        let mut state = StreamState::new("slow".into());
        let (target, stream) = Stream::channel();
        let mut reader = io::BufReader::new(stream);
        let mut initial = String::new();
        assert!(target.send_batch(state.publish(pipeline.cached_scene().unwrap()), &state));
        io::BufRead::read_line(&mut reader, &mut initial).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&initial).unwrap()["kind"],
            "snapshot"
        );

        for seq in 1..=(MAX_PENDING_SCENES as u64 + 1) {
            let mut scene = pipeline.scene().unwrap();
            scene.submit_seq = seq;
            assert!(target.send_batch(state.publish(scene.into()), &state));
        }
        let mut coalesced = String::new();
        io::BufRead::read_line(&mut reader, &mut coalesced).unwrap();
        let event: Value = serde_json::from_str(&coalesced).unwrap();
        assert_eq!(event["kind"], "snapshot");
        assert_eq!(event["stream_epoch"], 1);
        assert_eq!(event["applied_submit_seq"], MAX_PENDING_SCENES + 1);
        assert!(target.connected());
        drop(reader);
        assert!(!target.send(json!({"kind": "heartbeat"}), &state));
    }

    #[test]
    fn a_changed_frame_is_chunked_into_deltas_at_the_same_coordinate_revision() {
        let scratch = tempfile::tempdir().unwrap();
        let supervisor = Supervisor::start(scratch.path(), None, &[]).unwrap();
        let pipeline = Pipeline::new(
            supervisor,
            1,
            scratch.path().into(),
            ProjectionRequest::new(600),
            Identities::default(),
        );
        let mut state = StreamState::new("chunked".into());
        let mut before = pipeline.scene().unwrap();
        before.frame = "layout:first".into();
        before.view_key.layout_id = "fixture::layout".into();
        before.complete = false;
        let fixture: spatial_api::ProjectionPoint = serde_json::from_value(json!({
            "image_id": 1, "point_key": "first", "path": "first.png", "position": [0.0, 0.0, 0.0],
            "media_type": "image", "coordinate_labels": [null, null, null],
        }))
        .unwrap();
        before.page.points.push(fixture.clone());
        before.page.total = 1;
        assert_eq!(
            state.publish(Arc::new(before.clone()))[0]["kind"],
            "snapshot"
        );
        let mut after = before;
        after.frame = "layout:second".into();
        after.complete = true;
        after.submit_seq = 4;
        after.page.points[0].position[0] = 12.0;
        after
            .page
            .points
            .extend((1..300).map(|i| spatial_api::ProjectionPoint {
                point_key: Some(format!("item-{i}")),
                path: "x".repeat(4000),
                ..fixture.clone()
            }));
        after.page.total = 300;
        let deltas = state.publish(after.into());
        assert!(deltas.len() > 1);
        assert!(deltas.iter().all(|event| {
            event["kind"] == "delta"
                && event["coord_revision"] == 1
                && line(event).len() <= MAX_DELTA_BYTES
        }));
        assert_eq!(
            deltas
                .iter()
                .map(|delta| delta["upserts"].as_array().unwrap().len())
                .sum::<usize>(),
            300
        );
        assert_eq!(deltas[0]["upserts"][0]["mutable_position"], true);
        assert!(deltas[..deltas.len() - 1]
            .iter()
            .all(|event| event.get("complete").is_none()
                && event.get("applied_submit_seq").is_none()));
        assert_eq!(deltas.last().unwrap()["complete"], true);
        assert_eq!(deltas.last().unwrap()["applied_submit_seq"], 4);
    }

    #[test]
    fn active_ingest_publishes_at_milestones_timeout_and_settlement() {
        let start = Instant::now();
        let mut publication = Publication::new(start);
        assert!(publication.due(start, 1, true));
        publication.record(start, 1);
        assert!(!publication.due(start + Duration::from_millis(999), 63, true));
        assert!(publication.due(start, 64, true));
        publication.record(start, 64);
        assert!(!publication.due(start, 160, true));
        assert!(publication.due(start + Duration::from_secs(1), 160, true));
        assert!(publication.due(start, 160, false));
        assert!(publication.due(start, 256, true));
    }

    #[test]
    fn closing_stream_wakes_attached_session_immediately() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let woke = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&woke);
        let wake = Wake::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        let (target, stream) = Stream::channel();
        target.set_wake(wake);
        assert_eq!(woke.load(Ordering::SeqCst), 0);
        drop(stream);
        assert_eq!(woke.load(Ordering::SeqCst), 1);
        assert!(!target.connected());
    }

    #[test]
    fn uninstall_revokes_persisted_allow_always_via_shared_approval_manager() {
        use spatial_api::{SourceApprovalDecision, SourceApprovalSubmit};
        use spatial_plugin_protocol::EnsureLocalSourceParams;

        let state_tmp = tempfile::tempdir().unwrap();
        // Windows keeps its temporary directory under AppData, which no
        // source may mount, so there the source lives beside the test binary.
        #[cfg(windows)]
        let out_tmp = {
            let exe = std::env::current_exe().unwrap();
            tempfile::tempdir_in(exe.parent().unwrap()).unwrap()
        };
        #[cfg(not(windows))]
        let out_tmp = tempfile::tempdir().unwrap();
        let plugin_id = "github.com/example/gen";
        let supervisor = Supervisor::start(state_tmp.path(), None, &[]).unwrap();
        let sessions = Sessions::with_scheduler_and_state_dir(
            supervisor.clone(),
            state_tmp.path().join("cache"),
            state_tmp.path().to_path_buf(),
            Scheduler::default(),
        );
        supervisor
            .attach_catalog(sessions.catalog_reader())
            .unwrap();

        let caller = ApprovalCaller {
            session_id: "sess-1",
            stream_epoch: 1,
            plugin_id,
            plugin_label: "Gen",
            os_trusted: true,
            permissions_digest: "digest-v1",
            has_manage_local_sources_perm: true,
        };
        let params = EnsureLocalSourceParams {
            session_id: "sess-1".into(),
            path: out_tmp.path().to_string_lossy().into_owned(),
            label: None,
            recursive: true,
            watch: true,
            persist: true,
        };
        let now = Instant::now();
        let req_id = {
            let mut mgr = sessions.manager.approval_manager.lock().unwrap();
            match mgr.request_approval(now, &caller, &params, &[]).unwrap() {
                ApprovalCheck::NeedsPrompt(pending) => pending.request_id,
                other => panic!("expected NeedsPrompt, got {other:?}"),
            }
        };
        {
            let mut mgr = sessions.manager.approval_manager.lock().unwrap();
            let res = mgr
                .resolve_approval(
                    now,
                    &SourceApprovalSubmit {
                        session_id: "sess-1".into(),
                        request_id: req_id,
                        decision: SourceApprovalDecision::AllowAlways,
                    },
                )
                .unwrap();
            assert!(matches!(res, ApprovalResolution::Approved { .. }));
        }
        // Before uninstall, a second session is PreApproved immediately.
        let caller2 = ApprovalCaller {
            session_id: "sess-2",
            ..caller
        };
        {
            let mut mgr = sessions.manager.approval_manager.lock().unwrap();
            assert!(matches!(
                mgr.request_approval(now, &caller2, &params, &[]).unwrap(),
                ApprovalCheck::PreApproved { .. }
            ));
        }

        // Uninstalling the plugin via Supervisor::apply revokes its persisted AllowAlways grant!
        supervisor
            .apply(crate::registry::PluginChange {
                upserts: Vec::new(),
                removes: vec![plugin_id.into()],
                rollback_available: false,
                rollback_ids: std::collections::BTreeSet::new(),
            })
            .unwrap();

        {
            let mut mgr = sessions.manager.approval_manager.lock().unwrap();
            assert!(matches!(
                mgr.request_approval(now, &caller2, &params, &[]).unwrap(),
                ApprovalCheck::NeedsPrompt(_)
            ));
        }
        // Verify on-disk persistence also dropped the revoked grant.
        let mut reloaded = SourceApprovalManager::new(state_tmp.path().to_path_buf(), None);
        reloaded.load_persisted();
        assert!(matches!(
            reloaded
                .request_approval(now, &caller2, &params, &[])
                .unwrap(),
            ApprovalCheck::NeedsPrompt(_)
        ));
    }
}
