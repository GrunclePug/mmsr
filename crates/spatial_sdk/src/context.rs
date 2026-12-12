use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context};
use crossbeam_channel::Sender;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::protocol::content::methods;
use crate::protocol::{
    CancelParams, CatalogSnapshot, CatalogSnapshotParams, ChannelPublishParams,
    ChannelPublishResult, EnsureLocalSourceParams, EnsureLocalSourceResult, HostUnprojectParams,
    LayoutUnprojectResult, MemoryBudget, MemoryReservation, PluginActivityNotice,
    PluginHelloParams, ReactivePanelUpdateParams, ResourceAcquireParams, ResourceAcquireResult,
    ResourceAcquireStatus, ResourceBudgetSnapshot, ResourceQueryParams, ResourceQueryResult,
    ResourceReleaseParams, ResourceReleaseResult, ResourceRenewParams, ResourceRenewResult,
    ResourceUpdateParams, ResourceUpdateResult, RpcError, RpcId, RpcMessage, RpcNotification,
    RpcRequest, RpcResponse, SessionPointsRemoveParams, SessionPointsRemoveResult,
    SessionPointsUpsertParams, SessionPointsUpsertResult, SourceItemsBatchParams, MAX_FRAME_BYTES,
    MAX_RESOURCE_WAIT_TIMEOUT_MS,
};
use crate::{rpc_failure, AttachmentMap, CancelToken, Result};

const CANCEL_POLL: Duration = Duration::from_millis(20);
const MAX_ABANDONED_ACQUIRES: usize = 256;
const RELEASE_TIMEOUT: Duration = Duration::from_secs(5);
const ENSURE_LOCAL_SOURCE_TIMEOUT: Duration = Duration::from_secs(75);
const MIN_RENEW_INTERVAL_MS: u64 = 1_000;

#[derive(Debug, Clone, Default)]
pub struct PluginIdentity {
    pub plugin_id: String,
    pub alias: String,
    pub plugin_dir: PathBuf,
    pub data_dir: PathBuf,
    pub host_capabilities: Vec<String>,
}

impl PluginIdentity {
    pub fn from_env() -> Self {
        Self {
            plugin_id: env::var("SPATIAL_PLUGIN_ID").unwrap_or_default(),
            alias: env::var("SPATIAL_PLUGIN_ALIAS").unwrap_or_default(),
            plugin_dir: env::var_os("SPATIAL_PLUGIN_DIR")
                .map(PathBuf::from)
                .unwrap_or_default(),
            data_dir: env::var_os("SPATIAL_DATA_DIR")
                .map(PathBuf::from)
                .unwrap_or_default(),
            host_capabilities: Vec::new(),
        }
    }

    pub(crate) fn apply_hello(&mut self, hello: &PluginHelloParams) -> Result<()> {
        ensure!(
            self.plugin_id.is_empty() || self.plugin_id == hello.plugin_id,
            "host plugin ID differs from launch identity"
        );
        ensure!(
            self.alias.is_empty() || self.alias == hello.alias,
            "host alias differs from launch identity"
        );
        self.plugin_id.clone_from(&hello.plugin_id);
        self.alias.clone_from(&hello.alias);
        if self.data_dir.as_os_str().is_empty() {
            self.data_dir = PathBuf::from(&hello.data_dir);
        }
        self.host_capabilities.clone_from(&hello.host_capabilities);
        Ok(())
    }
}

#[derive(Debug)]
pub struct ReadItemData {
    pub mime: String,
    pub bytes: Vec<u8>,
}

/// Typed error returned by [`PluginContext::acquire_resource_guard`] when the host
/// declines to grant a resource lease.
#[derive(Debug, Clone, thiserror::Error)]
#[error(
    "resource acquire failed ({status:?}): {}",
    reason.as_deref().unwrap_or("capacity unavailable")
)]
pub struct ResourceAcquireError {
    pub status: ResourceAcquireStatus,
    pub reason: Option<String>,
    pub snapshot: ResourceBudgetSnapshot,
}

type CallbackReply = (RpcResponse, AttachmentMap);

pub(crate) enum Outgoing {
    Message(Packet),
    Close,
}

pub(crate) struct Packet {
    pub payload: Vec<u8>,
    _reservation: MemoryReservation,
}

#[derive(Default)]
pub(crate) struct ConnectionState {
    pub closed: bool,
    pub active: HashMap<RpcId, CancelToken>,
    pub credits: HashMap<u64, u32>,
    pub ingest_requests: HashMap<u64, RpcId>,
    callbacks: HashMap<RpcId, (mpsc::Sender<CallbackReply>, bool)>,
    abandoned_acquires: HashSet<RpcId>,
    abandoned_order: VecDeque<RpcId>,
}

pub(crate) struct Connection {
    pub state: Mutex<ConnectionState>,
    pub changed: Condvar,
    pub config_rev: AtomicU64,
    pub yield_ack: AtomicU64,
    // Use a separate range from host-initiated requests for in-flight attachments.
    next_id: AtomicU64,
    budget: MemoryBudget,
    outgoing: Sender<Outgoing>,
    control: Sender<RpcMessage>,
}

impl Connection {
    pub fn new(outgoing: Sender<Outgoing>, control: Sender<RpcMessage>) -> Self {
        Self {
            state: Mutex::new(ConnectionState::default()),
            changed: Condvar::new(),
            config_rev: AtomicU64::new(0),
            yield_ack: AtomicU64::new(0),
            next_id: AtomicU64::new(1 << 63),
            budget: MemoryBudget::default_plugin(),
            outgoing,
            control,
        }
    }

    fn encode(&self, message: RpcMessage) -> Result<Packet> {
        let mut payload = BoundedPayload::default();
        if let Err(error) = serde_json::to_writer(&mut payload, &message) {
            if payload.overflowed {
                // A typed code lets the host ask again for less.
                return Err(rpc_failure(RpcError::FRAME_TOO_LARGE, OVERSIZED_FRAME));
            }
            return Err(error.into());
        }
        let reservation = self.budget.try_reserve(payload.bytes.capacity())?;
        Ok(Packet {
            payload: payload.bytes,
            _reservation: reservation,
        })
    }

    fn try_send(&self, packet: Packet) -> Result<()> {
        self.outgoing
            .try_send(Outgoing::Message(packet))
            .map_err(|error| anyhow::anyhow!("cannot queue plugin message: {error}"))
    }

    pub fn send(&self, message: RpcMessage) -> Result<()> {
        self.try_send(self.encode(message)?)
    }

    pub fn send_response(&self, message: RpcMessage) -> Result<()> {
        let packet = self.encode(message)?;
        self.outgoing
            .send(Outgoing::Message(packet))
            .context("plugin connection closed")
    }

    pub fn send_control(&self, message: RpcMessage) -> Result<()> {
        self.control
            .try_send(message)
            .map_err(|error| anyhow::anyhow!("cannot queue plugin control message: {error}"))
    }

    /// Sends on the priority control channel when space is available, falling back
    /// to a blocking send on the normal outbound channel so critical replies and
    /// cancel notifications are never dropped under backpressure.
    pub fn send_control_reliable(&self, message: RpcMessage) -> Result<()> {
        match self.control.try_send(message) {
            Ok(()) => Ok(()),
            Err(crossbeam_channel::TrySendError::Full(message)) => self.send_response(message),
            Err(crossbeam_channel::TrySendError::Disconnected(_)) => {
                Err(anyhow::anyhow!("plugin connection closed"))
            }
        }
    }

    pub fn reply_to_callback(self: &Arc<Self>, response: RpcResponse, attachments: AttachmentMap) {
        let late_acquire = {
            let mut state = self.state.lock().unwrap();
            if let Some((reply, is_acquire)) = state.callbacks.remove(&response.id) {
                match reply.send((response, attachments)) {
                    Ok(()) => None,
                    Err(mpsc::SendError((late_response, _))) => is_acquire.then_some(late_response),
                }
            } else if state.abandoned_acquires.remove(&response.id) {
                Some(response)
            } else {
                None
            }
        };
        if let Some(late_response) = late_acquire {
            self.release_late_granted_acquire(&late_response);
        }
    }

    fn release_late_granted_acquire(self: &Arc<Self>, response: &RpcResponse) {
        if response.error.is_some() {
            return;
        }
        let Some(result) = response.result.clone() else {
            return;
        };
        let Ok(acquire) = serde_json::from_value::<ResourceAcquireResult>(result) else {
            return;
        };
        if acquire.status != ResourceAcquireStatus::Granted {
            return;
        }
        let Some(lease_id) = acquire.lease_id else {
            return;
        };
        let gpu_index = acquire.granted.map_or(0, |d| d.gpu_index);
        let conn = Arc::clone(self);
        // Dispatch off the reader thread so a full outbound channel can never block the reader.
        let _ = thread::Builder::new()
            .name("plugin-late-release".into())
            .spawn(move || {
                let id = conn.next_id.fetch_add(1, Ordering::Relaxed);
                let params = ResourceReleaseParams {
                    lease_id: Some(lease_id),
                    retained_vram_mib: 0,
                    retained_ram_mib: 0,
                    gpu_index,
                };
                if let Ok(value) = serde_json::to_value(params) {
                    let _ = conn.send_response(RpcMessage::Request(RpcRequest::new(
                        id,
                        methods::HOST_RESOURCE_RELEASE,
                        value,
                    )));
                }
            });
    }

    pub fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        for cancel in state.active.values() {
            cancel.cancel();
        }
        state.callbacks.clear();
        state.abandoned_acquires.clear();
        state.abandoned_order.clear();
        self.changed.notify_all();
    }

    pub fn stop_writer(&self) {
        let _ = self.outgoing.send(Outgoing::Close);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallbackMode {
    Standard,
    Cancellable,
    CancellableAcquire,
    Uncancellable,
}

/// A reusable connection handle scoped to the current handler's cancellation token.
#[derive(Clone)]
pub struct PluginContext {
    connection: Arc<Connection>,
    identity: Arc<PluginIdentity>,
    cancel: CancelToken,
    ingest_id: Option<u64>,
}

impl PluginContext {
    pub(crate) fn new(
        connection: Arc<Connection>,
        identity: Arc<PluginIdentity>,
        cancel: CancelToken,
        ingest_id: Option<u64>,
    ) -> Self {
        Self {
            connection,
            identity,
            cancel,
            ingest_id,
        }
    }

    /// Returns a cloned context bound only to connection shutdown, detached from
    /// the current RPC handler's cancellation token (for background tasks and
    /// lease teardown).
    pub fn detached(&self) -> Self {
        Self {
            connection: Arc::clone(&self.connection),
            identity: Arc::clone(&self.identity),
            cancel: CancelToken::default(),
            ingest_id: None,
        }
    }

    pub(crate) fn with_cancel(&self, cancel: CancelToken) -> Self {
        Self {
            connection: Arc::clone(&self.connection),
            identity: Arc::clone(&self.identity),
            cancel,
            ingest_id: self.ingest_id,
        }
    }

    pub fn plugin_id(&self) -> &str {
        &self.identity.plugin_id
    }

    pub fn alias(&self) -> &str {
        &self.identity.alias
    }

    pub fn plugin_dir(&self) -> &Path {
        &self.identity.plugin_dir
    }

    pub fn data_dir(&self) -> &Path {
        &self.identity.data_dir
    }

    pub fn host_capabilities(&self) -> &[String] {
        &self.identity.host_capabilities
    }

    pub fn host_supports(&self, capability: &str) -> bool {
        self.identity
            .host_capabilities
            .iter()
            .any(|cap| cap == capability)
    }

    pub fn config_rev(&self) -> u64 {
        self.connection.config_rev.load(Ordering::Acquire)
    }

    pub(crate) fn update_config_rev(&self, rev: u64) {
        self.connection.config_rev.store(rev, Ordering::Release);
    }

    pub fn last_yield_ack(&self) -> u64 {
        self.connection.yield_ack.load(Ordering::Acquire)
    }

    pub fn cancel_token(&self) -> &CancelToken {
        &self.cancel
    }

    pub fn send_action_update(&self, update: crate::protocol::content::ActionUpdate) -> Result<()> {
        self.notify(methods::ACTION_UPDATE, update)
    }

    pub fn send_activity(&self, notice: PluginActivityNotice) -> Result<()> {
        self.notify(methods::PLUGIN_ACTIVITY, notice)
    }

    /// Publishes a shared GPU request and returns its connection-wide acknowledgement ID.
    pub fn request_gpu_yield(&self, mut notice: PluginActivityNotice) -> Result<u64> {
        let request = self.connection.next_id.fetch_add(1, Ordering::Relaxed);
        notice.yield_request = Some(request);
        self.send_activity(notice)?;
        Ok(request)
    }

    pub fn log(&self, level: &str, message: &str) -> Result<()> {
        self.notify("plugin.log", json!({ "level": level, "message": message }))
    }

    pub fn send_source_items(&self, batch: SourceItemsBatchParams) -> Result<()> {
        self.send_source_items_until(batch, None)
    }

    pub fn send_source_items_until(
        &self,
        batch: SourceItemsBatchParams,
        deadline: Option<Instant>,
    ) -> Result<()> {
        ensure!(
            self.ingest_id == Some(batch.ingest_id),
            "source batch does not belong to this ingest"
        );
        let ingest_id = batch.ingest_id;
        let packet = self
            .connection
            .encode(RpcMessage::Notification(RpcNotification::new(
                methods::SOURCE_ITEMS,
                serde_json::to_value(batch)?,
            )))?;
        let mut state = self.connection.state.lock().unwrap();
        loop {
            let wait = wait_interval(&self.cancel, deadline)?;
            ensure!(!state.closed, "plugin connection closed");
            let available = state
                .credits
                .get_mut(&ingest_id)
                .context("ingest has finished")?;
            if *available > 0 {
                self.connection.try_send(packet)?;
                *available -= 1;
                return Ok(());
            }
            state = self.connection.changed.wait_timeout(state, wait).unwrap().0;
        }
    }

    pub fn read_item(
        &self,
        item_id: u64,
        repr_index: usize,
        max_bytes: Option<usize>,
    ) -> Result<ReadItemData> {
        self.read_item_until(item_id, repr_index, max_bytes, None)
    }

    pub fn read_item_until(
        &self,
        item_id: u64,
        repr_index: usize,
        max_bytes: Option<usize>,
        deadline: Option<Instant>,
    ) -> Result<ReadItemData> {
        let (result, mut attachments) = self.callback(
            "host.read_item",
            json!({ "item_id": item_id, "repr_index": repr_index, "max_bytes": max_bytes }),
            deadline,
        )?;
        #[derive(Deserialize)]
        struct Metadata {
            mime: String,
            size: usize,
            attachment_id: u32,
        }
        let metadata: Metadata = serde_json::from_value(result.context("missing item metadata")?)?;
        ensure!(metadata.attachment_id == 0, "unexpected item attachment ID");
        let bytes = attachments.remove(0).context("missing item attachment")?;
        ensure!(
            bytes.len() == metadata.size,
            "item attachment size mismatch"
        );
        ensure!(
            max_bytes.is_none_or(|max| bytes.len() <= max),
            "item attachment exceeds requested maximum"
        );
        Ok(ReadItemData {
            mime: metadata.mime,
            bytes,
        })
    }

    /// Reads one page or keyed record from the requested session, or the latest live session.
    /// Use the returned session ID and cursor to continue reading the same session.
    /// A missing session returns `None`. The manifest must declare `catalog_read`.
    pub fn catalog_snapshot(
        &self,
        params: CatalogSnapshotParams,
    ) -> Result<Option<CatalogSnapshot>> {
        let (result, _) = self.callback(methods::HOST_CATALOG_SNAPSHOT, json!(params), None)?;
        Ok(serde_json::from_value(result.unwrap_or(Value::Null))?)
    }

    /// Requests a dynamic GPU/RAM/CPU resource lease from the host.
    /// Forwards `$/cancelRequest` if `self.cancel_token()` fires while waiting
    /// and automatically releases any late-granted lease racing with cancellation.
    pub fn acquire_resource(&self, params: ResourceAcquireParams) -> Result<ResourceAcquireResult> {
        let wait_ms = params
            .wait_timeout_ms
            .min(MAX_RESOURCE_WAIT_TIMEOUT_MS)
            .saturating_add(10_000)
            .max(30_000);
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        let (result, _) = self.callback_with_mode(
            methods::HOST_RESOURCE_ACQUIRE,
            serde_json::to_value(params)?,
            Some(deadline),
            CallbackMode::CancellableAcquire,
        )?;
        Ok(serde_json::from_value(
            result.context("missing resource_acquire result")?,
        )?)
    }

    /// Acquires a dynamic resource lease and wraps it in an RAII guard that
    /// renews every `ttl_ms / 3` and releases automatically on drop.
    pub fn acquire_resource_guard(
        &self,
        params: ResourceAcquireParams,
    ) -> Result<ResourceLeaseGuard> {
        let gpu_index = params.demand.gpu_index;
        let requested_ttl = params.ttl_ms;
        let result = self.acquire_resource(params)?;
        if result.status != ResourceAcquireStatus::Granted {
            return Err(ResourceAcquireError {
                status: result.status,
                reason: result.reason,
                snapshot: result.snapshot,
            }
            .into());
        }
        let lease_id = result
            .lease_id
            .clone()
            .context("host returned Granted without lease_id")?;
        let ttl_ms = result.expires_in_ms.unwrap_or(requested_ttl);
        Ok(ResourceLeaseGuard::new(
            self.detached(),
            lease_id,
            gpu_index,
            ttl_ms,
            result,
        ))
    }

    /// Updates an existing resource lease's demand (shrinking immediately or
    /// growing with atomic rollback on failure).
    pub fn update_resource(&self, params: ResourceUpdateParams) -> Result<ResourceUpdateResult> {
        let wait_ms = params
            .wait_timeout_ms
            .min(MAX_RESOURCE_WAIT_TIMEOUT_MS)
            .saturating_add(10_000)
            .max(30_000);
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        let (result, _) = self.callback_with_mode(
            methods::HOST_RESOURCE_UPDATE,
            serde_json::to_value(params)?,
            Some(deadline),
            CallbackMode::Cancellable,
        )?;
        Ok(serde_json::from_value(
            result.context("missing resource_update result")?,
        )?)
    }

    /// Renews an active lease's TTL reliably; honors this context's cancellation token.
    pub fn renew_resource(&self, params: ResourceRenewParams) -> Result<ResourceRenewResult> {
        let (result, _) = self.callback_with_mode(
            methods::HOST_RESOURCE_RENEW,
            serde_json::to_value(params)?,
            Some(Instant::now() + RELEASE_TIMEOUT),
            CallbackMode::Cancellable,
        )?;
        Ok(serde_json::from_value(
            result.context("missing resource_renew result")?,
        )?)
    }

    /// Releases a resource lease (or updates idle retained cache accounting when
    /// `lease_id == None`). Always uncancellable so teardown succeeds even after
    /// the enclosing RPC was cancelled.
    pub fn release_resource(&self, params: ResourceReleaseParams) -> Result<ResourceReleaseResult> {
        let (result, _) = self.callback_with_mode(
            methods::HOST_RESOURCE_RELEASE,
            serde_json::to_value(params)?,
            Some(Instant::now() + RELEASE_TIMEOUT),
            CallbackMode::Uncancellable,
        )?;
        Ok(serde_json::from_value(
            result.context("missing resource_release result")?,
        )?)
    }

    /// Inspects live host resource capacity and dry-run admission status.
    pub fn query_resources(&self, params: ResourceQueryParams) -> Result<ResourceQueryResult> {
        let (result, _) = self.callback_with_mode(
            methods::HOST_RESOURCE_QUERY,
            serde_json::to_value(params)?,
            Some(Instant::now() + Duration::from_secs(10)),
            CallbackMode::Standard,
        )?;
        Ok(serde_json::from_value(
            result.context("missing resource_query result")?,
        )?)
    }

    /// Queries the active session layout to invert a 3D cube coordinate back into
    /// semantic facet values, embeddings, and weighted neighbors.
    pub fn unproject(&self, params: HostUnprojectParams) -> Result<LayoutUnprojectResult> {
        let (result, _) = self.callback_with_mode(
            methods::HOST_UNPROJECT,
            serde_json::to_value(params)?,
            Some(Instant::now() + Duration::from_secs(15)),
            CallbackMode::Cancellable,
        )?;
        Ok(serde_json::from_value(
            result.context("missing host.unproject result")?,
        )?)
    }

    /// Inserts, updates, or promotes reactive placeholder points in a live session.
    pub fn upsert_session_points(
        &self,
        params: SessionPointsUpsertParams,
    ) -> Result<SessionPointsUpsertResult> {
        let (result, _) = self.callback_with_mode(
            methods::HOST_SESSION_POINTS_UPSERT,
            serde_json::to_value(params)?,
            Some(Instant::now() + Duration::from_secs(15)),
            CallbackMode::Standard,
        )?;
        Ok(serde_json::from_value(
            result.context("missing host.session_points_upsert result")?,
        )?)
    }

    /// Removes reactive placeholder points previously created by this plugin.
    pub fn remove_session_points(
        &self,
        params: SessionPointsRemoveParams,
    ) -> Result<SessionPointsRemoveResult> {
        let (result, _) = self.callback_with_mode(
            methods::HOST_SESSION_POINTS_REMOVE,
            serde_json::to_value(params)?,
            Some(Instant::now() + Duration::from_secs(15)),
            CallbackMode::Standard,
        )?;
        Ok(serde_json::from_value(
            result.context("missing host.session_points_remove result")?,
        )?)
    }

    /// Requests adding and recursively watching a local folder in the active session
    /// (subject to host path validation and optional user confirmation).
    pub fn ensure_local_source(
        &self,
        params: EnsureLocalSourceParams,
    ) -> Result<EnsureLocalSourceResult> {
        let (result, _) = self.callback_with_mode(
            methods::HOST_ENSURE_LOCAL_SOURCE,
            serde_json::to_value(params)?,
            Some(Instant::now() + ENSURE_LOCAL_SOURCE_TIMEOUT),
            CallbackMode::Cancellable,
        )?;
        Ok(serde_json::from_value(
            result.context("missing host.ensure_local_source result")?,
        )?)
    }

    /// Pushes updated reactive Schema v2 panel state and dwell-gate settings to the host.
    pub fn update_reactive_panel(&self, params: ReactivePanelUpdateParams) -> Result<()> {
        let message = RpcMessage::Notification(RpcNotification::new(
            methods::HOST_REACTIVE_PANEL_UPDATE,
            serde_json::to_value(params)?,
        ));
        self.connection.send_response(message)
    }

    /// Publishes a JSON payload to a plugin-namespaced metadata channel for the session.
    pub fn publish_channel(&self, params: ChannelPublishParams) -> Result<ChannelPublishResult> {
        let (result, _) = self.callback_with_mode(
            methods::HOST_CHANNEL_PUBLISH,
            serde_json::to_value(params)?,
            Some(Instant::now() + Duration::from_secs(15)),
            CallbackMode::Standard,
        )?;
        Ok(serde_json::from_value(
            result.context("missing host.channel_publish result")?,
        )?)
    }

    fn callback(
        &self,
        method: &str,
        params: Value,
        deadline: Option<Instant>,
    ) -> Result<(Option<Value>, AttachmentMap)> {
        self.callback_with_mode(method, params, deadline, CallbackMode::Standard)
    }

    fn callback_with_mode(
        &self,
        method: &str,
        params: Value,
        deadline: Option<Instant>,
        mode: CallbackMode,
    ) -> Result<(Option<Value>, AttachmentMap)> {
        if mode != CallbackMode::Uncancellable {
            self.cancel.check()?;
        }
        let id = self.connection.next_id.fetch_add(1, Ordering::Relaxed);
        let rpc_id = RpcId::Number(id);
        let (sender, receiver) = mpsc::channel();
        let is_acquire = mode == CallbackMode::CancellableAcquire;
        {
            let mut state = self.connection.state.lock().unwrap();
            ensure!(!state.closed, "plugin connection closed");
            state.callbacks.insert(rpc_id.clone(), (sender, is_acquire));
        }
        let request = RpcMessage::Request(RpcRequest::new(id, method, params));
        let send_res = match mode {
            CallbackMode::Standard => self.connection.send(request),
            CallbackMode::Cancellable
            | CallbackMode::CancellableAcquire
            | CallbackMode::Uncancellable => self.connection.send_response(request),
        };
        if let Err(error) = send_res {
            self.connection
                .state
                .lock()
                .unwrap()
                .callbacks
                .remove(&rpc_id);
            return Err(error);
        }

        let no_cancel = CancelToken::default();
        let active_cancel = if mode == CallbackMode::Uncancellable {
            &no_cancel
        } else {
            &self.cancel
        };

        let waited: Result<CallbackReply> = loop {
            match wait_interval(active_cancel, deadline) {
                Ok(interval) => match receiver.recv_timeout(interval) {
                    Ok(reply) => break Ok(reply),
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(error) => break Err(error).context("plugin connection closed"),
                },
                Err(error) => break Err(error),
            }
        };

        let (response, attachments) = match waited {
            Ok(reply) => {
                // Clean up in case reply raced before removal (normally already removed by reply_to_callback).
                self.connection
                    .state
                    .lock()
                    .unwrap()
                    .callbacks
                    .remove(&rpc_id);
                reply
            }
            Err(error) => {
                let removed = {
                    let mut state = self.connection.state.lock().unwrap();
                    let removed = state.callbacks.remove(&rpc_id).is_some();
                    if removed
                        && mode == CallbackMode::CancellableAcquire
                        && !state.closed
                        && state.abandoned_acquires.insert(rpc_id.clone())
                    {
                        state.abandoned_order.push_back(rpc_id.clone());
                        while state.abandoned_order.len() > MAX_ABANDONED_ACQUIRES {
                            if let Some(oldest) = state.abandoned_order.pop_front() {
                                state.abandoned_acquires.remove(&oldest);
                            }
                        }
                    }
                    removed
                };
                if removed
                    && matches!(
                        mode,
                        CallbackMode::Cancellable | CallbackMode::CancellableAcquire
                    )
                {
                    if let Ok(cancel_val) = serde_json::to_value(CancelParams {
                        request_id: rpc_id.clone(),
                    }) {
                        let _ =
                            self.connection
                                .send_control_reliable(RpcMessage::Notification(
                                    RpcNotification::new(methods::CANCEL_REQUEST, cancel_val),
                                ));
                    }
                } else if !removed && mode == CallbackMode::CancellableAcquire {
                    // `reply_to_callback` already removed our entry and pushed the reply;
                    // if a late Granted raced with our abort, release it immediately.
                    if let Ok((late_response, _)) = receiver.try_recv() {
                        self.connection.release_late_granted_acquire(&late_response);
                    }
                }
                return Err(error);
            }
        };

        if mode != CallbackMode::Uncancellable {
            if let Err(cancel_err) = self.cancel.check() {
                if mode == CallbackMode::CancellableAcquire {
                    self.connection.release_late_granted_acquire(&response);
                }
                return Err(cancel_err);
            }
        }
        if let Some(error) = response.error {
            return Err(rpc_failure(error.code, error.message));
        }
        Ok((response.result, attachments))
    }

    fn notify(&self, method: &str, params: impl Serialize) -> Result<()> {
        self.connection
            .send(RpcMessage::Notification(RpcNotification::new(
                method,
                serde_json::to_value(params)?,
            )))
    }
}

struct RenewalState {
    stopped: bool,
    paused: bool,
    ttl_ms: u64,
}

/// RAII handle for an active host resource lease.
///
/// Automatically renews every `ttl_ms / 3` on a `Condvar`-parked background
/// thread and releases the lease uncancellably on `Drop` (even if the owning
/// RPC handler was cancelled).
pub struct ResourceLeaseGuard {
    ctx: PluginContext,
    lease_id: String,
    gpu_index: u16,
    result: ResourceAcquireResult,
    retained_on_release: Mutex<(u32, u32)>,
    released: Arc<AtomicBool>,
    renewal: Arc<(Mutex<RenewalState>, Condvar)>,
    renew_cancel: CancelToken,
    renewer: Option<JoinHandle<()>>,
}

impl ResourceLeaseGuard {
    fn new(
        ctx: PluginContext,
        lease_id: String,
        gpu_index: u16,
        ttl_ms: u64,
        result: ResourceAcquireResult,
    ) -> Self {
        let released = Arc::new(AtomicBool::new(false));
        let renewal = Arc::new((
            Mutex::new(RenewalState {
                stopped: false,
                paused: false,
                ttl_ms,
            }),
            Condvar::new(),
        ));
        let renew_cancel = CancelToken::default();
        let thread_ctx = ctx.with_cancel(renew_cancel.clone());
        let thread_lease_id = lease_id.clone();
        let thread_released = Arc::clone(&released);
        let thread_renewal = Arc::clone(&renewal);
        let renewer = thread::Builder::new()
            .name("plugin-lease-renew".into())
            .spawn(move || {
                let (lock, cvar) = &*thread_renewal;
                let mut state = lock.lock().unwrap();
                loop {
                    if state.stopped || thread_released.load(Ordering::Acquire) {
                        break;
                    }
                    if state.paused {
                        state = cvar.wait(state).unwrap();
                        continue;
                    }
                    let ttl_ms = state.ttl_ms;
                    let interval = Duration::from_millis((ttl_ms / 3).max(MIN_RENEW_INTERVAL_MS));
                    let (next_state, wait_res) = cvar.wait_timeout(state, interval).unwrap();
                    state = next_state;
                    if state.stopped || thread_released.load(Ordering::Acquire) {
                        break;
                    }
                    if state.paused || !wait_res.timed_out() {
                        continue;
                    }
                    let renew_ttl = state.ttl_ms;
                    drop(state);
                    let reply = thread_ctx.renew_resource(ResourceRenewParams {
                        lease_id: thread_lease_id.clone(),
                        ttl_ms: renew_ttl,
                    });
                    state = lock.lock().unwrap();
                    match reply {
                        Ok(res) if res.ok => {
                            if res.expires_in_ms > 0 {
                                state.ttl_ms = res.expires_in_ms;
                            }
                        }
                        Ok(_) => {
                            // Host marked lease expired/invalid; stop renewing.
                            break;
                        }
                        Err(_) => {
                            if state.stopped || thread_ctx.connection.state.lock().unwrap().closed {
                                break;
                            }
                        }
                    }
                }
            })
            .ok();

        Self {
            ctx,
            lease_id,
            gpu_index,
            result,
            retained_on_release: Mutex::new((0, 0)),
            released,
            renewal,
            renew_cancel,
            renewer,
        }
    }

    pub fn lease_id(&self) -> &str {
        &self.lease_id
    }

    pub fn acquire_result(&self) -> &ResourceAcquireResult {
        &self.result
    }

    /// Pauses or resumes background TTL renewal (e.g. while host-paused).
    pub fn set_paused(&self, paused: bool) {
        let (lock, cvar) = &*self.renewal;
        let mut state = lock.lock().unwrap();
        state.paused = paused;
        cvar.notify_all();
    }

    /// Configures idle memory retained when this guard releases on drop.
    pub fn set_retained_on_release(&self, retained_vram_mib: u32, retained_ram_mib: u32) {
        *self.retained_on_release.lock().unwrap() = (retained_vram_mib, retained_ram_mib);
    }

    /// Updates this lease's demand on the host (`lease_id` is populated automatically).
    pub fn update(&mut self, mut params: ResourceUpdateParams) -> Result<ResourceUpdateResult> {
        params.lease_id.clone_from(&self.lease_id);
        let requested_ttl = params.ttl_ms;
        let requested_gpu = params.demand.gpu_index;
        let res = self.ctx.update_resource(params)?;
        if res.status == ResourceAcquireStatus::Granted {
            self.gpu_index = res.granted.as_ref().map_or(requested_gpu, |g| g.gpu_index);
            let new_ttl = res.expires_in_ms.unwrap_or(requested_ttl);
            let (lock, cvar) = &*self.renewal;
            lock.lock().unwrap().ttl_ms = new_ttl;
            cvar.notify_all();
            self.result = res.clone();
        }
        Ok(res)
    }

    /// Manually renews this lease on the host.
    pub fn renew(&self, ttl_ms: u64) -> Result<ResourceRenewResult> {
        let res = self.ctx.renew_resource(ResourceRenewParams {
            lease_id: self.lease_id.clone(),
            ttl_ms,
        })?;
        if res.ok && res.expires_in_ms > 0 {
            let (lock, cvar) = &*self.renewal;
            lock.lock().unwrap().ttl_ms = res.expires_in_ms;
            cvar.notify_all();
        }
        Ok(res)
    }

    /// Explicitly releases the lease using any retained VRAM/RAM previously configured.
    pub fn release(self) -> Result<ResourceReleaseResult> {
        let (retained_vram_mib, retained_ram_mib) = *self.retained_on_release.lock().unwrap();
        self.release_with_retained(retained_vram_mib, retained_ram_mib)
    }

    /// Explicitly releases the lease, reporting idle retained VRAM/RAM to the host.
    pub fn release_with_retained(
        mut self,
        retained_vram_mib: u32,
        retained_ram_mib: u32,
    ) -> Result<ResourceReleaseResult> {
        self.stop_renewer();
        if self.released.swap(true, Ordering::AcqRel) {
            return Ok(ResourceReleaseResult { released: false });
        }
        self.ctx.release_resource(ResourceReleaseParams {
            lease_id: Some(self.lease_id.clone()),
            retained_vram_mib,
            retained_ram_mib,
            gpu_index: self.gpu_index,
        })
    }

    fn stop_renewer(&mut self) {
        self.renew_cancel.cancel();
        let (lock, cvar) = &*self.renewal;
        lock.lock().unwrap().stopped = true;
        cvar.notify_all();
        if let Some(handle) = self.renewer.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ResourceLeaseGuard {
    fn drop(&mut self) {
        self.stop_renewer();
        if !self.released.swap(true, Ordering::AcqRel) {
            let (retained_vram_mib, retained_ram_mib) = *self.retained_on_release.lock().unwrap();
            let _ = self.ctx.release_resource(ResourceReleaseParams {
                lease_id: Some(self.lease_id.clone()),
                retained_vram_mib,
                retained_ram_mib,
                gpu_index: self.gpu_index,
            });
        }
    }
}

fn wait_interval(cancel: &CancelToken, deadline: Option<Instant>) -> Result<Duration> {
    cancel.check()?;
    let Some(deadline) = deadline else {
        return Ok(CANCEL_POLL);
    };
    let remaining = deadline.saturating_duration_since(Instant::now());
    ensure!(!remaining.is_zero(), "plugin call timed out");
    Ok(remaining.min(CANCEL_POLL))
}

const OVERSIZED_FRAME: &str = "plugin frame exceeds maximum payload size";

#[derive(Default)]
struct BoundedPayload {
    bytes: Vec<u8>,
    overflowed: bool,
}

impl Write for BoundedPayload {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_FRAME_BYTES - self.bytes.len() {
            self.overflowed = true;
            return Err(io::Error::other(OVERSIZED_FRAME));
        }
        self.bytes.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
