//! Long-lived catalog sessions, fenced updates, and asynchronous viewport reports.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Condvar, Mutex},
    time::Duration,
};

use bevy::{
    ecs::system::SystemParam,
    prelude::*,
    winit::{EventLoopProxy, UpdateMode, WinitSettings, WinitUserEvent},
};
use crossbeam_channel::{bounded, Receiver, Sender};
use spatial_api::{
    ActionJobState, CatalogStreamEvent, ControlPanel, ControlValues, HealthResponse,
    ProjectionPage, ProjectionPoint, ProjectionRequest, SessionSubmitReply, SpatialApiClient,
    TaskControlRequest, TaskSummary, TrajectoryPath, UrlCatalog, ViewKeyInput, ViewportRequest,
    CAPABILITY_ACTIVITY_EVENTS, CAPABILITY_AXIS_POLE_LABELS, CAPABILITY_DELTA_STREAM,
    CAPABILITY_DYNAMIC_SOURCES_V1, CAPABILITY_GPU_YIELD_ACK, CAPABILITY_ITEM_ACTIONS_V1,
    CAPABILITY_MEDIA_REV, CAPABILITY_PANEL_V2, CAPABILITY_POINT_KEYS, CAPABILITY_ROOTLESS,
    CAPABILITY_SESSION_LOAD_CONTROL, CAPABILITY_SESSION_SETTLEMENT, CAPABILITY_SESSION_VIEWPORT,
    CAPABILITY_SUBMIT_SEQ, CAPABILITY_TASK_QUEUE, CAPABILITY_THEME_SPEC, CAPABILITY_TRAJECTORIES,
    CAPABILITY_VIEW_KEY,
};
use spatial_viewer_ui::{
    Action, BillboardControls, BillboardStats, ControlInput, ControlPanelState, NavigationSettings,
    NavigationTargets, PauseMenuState, PendingSubmit, ScoreHudState, SessionHudState, SourcesForm,
    ViewSettings, ViewerNotices,
};

use crate::{
    arrangement_store::{ArrangementStore, LegacyControlIds, LegacyViewSources},
    axis_gizmo::AxisGizmoLabels,
    background_work::CancelToken,
    catalog_load::{
        apply_projection_to_scene, place_player, stabilize_streamed_projection_positions,
        CatalogLoadTask, CatalogMenuState, CoordinateValues, LoadedCatalog, PreparedProjection,
        ProjectionMetadataSlots, SceneReloadAssets, SceneReloadQueries, StablePositions,
        StreamPointIdentity,
    },
    fit_view::{manual_camera_input, CameraFlight},
    folders::FolderViewState,
    image_loading::ImageLoadingState,
    indexed_projection::{DeltaReport, ProjectionIndex},
    legacy_axes::{legacy_url_axis_suffix, AxesSettled, LegacyAxesLookup},
    point_cloud::{PointCloud, ViewBounds},
    sources_store::{legacy_url_catalogs, local_roots, save_last_sources},
    trajectories::TrajectoryPaths,
    ExplorerScene, FlyCamera,
};

const CAPABILITIES: [&str; 18] = [
    CAPABILITY_SESSION_VIEWPORT,
    CAPABILITY_SESSION_LOAD_CONTROL,
    CAPABILITY_ROOTLESS,
    CAPABILITY_POINT_KEYS,
    CAPABILITY_DELTA_STREAM,
    CAPABILITY_ACTIVITY_EVENTS,
    CAPABILITY_GPU_YIELD_ACK,
    CAPABILITY_TRAJECTORIES,
    CAPABILITY_PANEL_V2,
    CAPABILITY_THEME_SPEC,
    CAPABILITY_AXIS_POLE_LABELS,
    CAPABILITY_SUBMIT_SEQ,
    CAPABILITY_SESSION_SETTLEMENT,
    CAPABILITY_VIEW_KEY,
    CAPABILITY_DYNAMIC_SOURCES_V1,
    CAPABILITY_ITEM_ACTIONS_V1,
    CAPABILITY_MEDIA_REV,
    CAPABILITY_TASK_QUEUE,
];
/// The layout whose axes older viewers saved by number.
const DIMENSIONS_LAYOUT_ID: &str = "dimensions";
const RECONNECT_DELAYS_MS: [u64; 5] = [250, 500, 1000, 2000, 5000];
const MOVE_INTERVAL: Duration = Duration::from_millis(250);
const PROJECTION_REBUILD_INTERVAL: Duration = Duration::from_millis(250);
const DWELL_INTERVAL: Duration = Duration::from_millis(400);

/// Whether `layout_id` is the layout with three axes, bare or as a plugin
/// host qualifies it (`<alias>::dimensions`).
fn is_dimensions_layout(layout_id: &str) -> bool {
    layout_id.rsplit("::").next() == Some(DIMENSIONS_LAYOUT_ID)
}

fn rendered_url_alias(view: &ViewKeyInput, panel: &ControlPanel) -> Option<String> {
    if !is_dimensions_layout(&view.layout_id) {
        return None;
    }
    view.view_values.iter().find_map(|(id, value)| {
        let key = value.as_text();
        let suffix = legacy_url_axis_suffix(&key)?;
        let rendered = panel.find(id)?.value()?.as_text();
        (key != rendered)
            .then(|| {
                rendered
                    .strip_suffix(&format!(".{suffix}"))
                    .map(str::to_owned)
            })
            .flatten()
    })
}

fn mib_bytes(mib: u32) -> usize {
    (mib as usize).saturating_mul(1024 * 1024)
}

fn advertise_capabilities() -> Vec<String> {
    CAPABILITIES.into_iter().map(str::to_owned).collect()
}

fn wake(proxy: &Option<EventLoopProxy<WinitUserEvent>>) {
    if let Some(proxy) = proxy {
        let _ = proxy.send_event(WinitUserEvent::WakeUp);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SessionFrame {
    id: String,
    epoch: u64,
    coord_revision: u64,
}

impl SessionFrame {
    fn matches(&self, id: &str, epoch: u64) -> bool {
        self.id == id && self.epoch == epoch
    }
}

enum StreamUpdate {
    Event(Box<CatalogStreamEvent>),
    Closed,
}

struct StreamConnection {
    cancel: CancelToken,
    updates: Receiver<StreamUpdate>,
    load_cancel: Arc<Mutex<LoadCancellation>>,
}

#[derive(Default)]
struct LoadCancellation {
    stopped: bool,
    session: Option<String>,
}

impl Drop for StreamConnection {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

struct TaskControlWorker {
    send: Sender<TaskControlRequest>,
    cancel: CancelToken,
}

impl TaskControlWorker {
    fn start(client: SpatialApiClient) -> Self {
        let (send, receive) = crossbeam_channel::unbounded();
        let cancel = CancelToken::new();
        let worker_cancel = cancel.clone();
        std::thread::spawn(move || {
            for request in receive {
                if worker_cancel.is_cancelled() {
                    break;
                }
                if let Err(error) = client.control_task(&request) {
                    debug!("Task control failed: {error}");
                }
            }
        });
        Self { send, cancel }
    }
}

impl Drop for TaskControlWorker {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

struct ControlRequest {
    reply: Receiver<Result<SessionSubmitReply, String>>,
    frame: SessionFrame,
    /// The [`PendingSubmit::seq`] this request carries.
    seq: u64,
    /// Sent with `submit_seq`, so the stream, not this reply, reports
    /// acceptance.
    sequenced: bool,
    /// What the request submitted, which a reopened session starts from.
    values: ControlValues,
}

#[derive(Resource)]
pub(crate) struct SessionStreamTask {
    capabilities: HashSet<String>,
    safe_ceiling: Option<usize>,
    source_request: Option<ProjectionRequest>,
    shown_layout: Option<String>,
    proxy: Option<EventLoopProxy<WinitUserEvent>>,
    stream: Option<StreamConnection>,
    viewport: Option<ViewportSender>,
    retry: usize,
    frame: Option<SessionFrame>,
    stable_positions: StablePositions,
    /// Where each keyed point of the scene's projection sits, kept in step
    /// with it so a delta costs what it names.
    index: ProjectionIndex,
    deferred_deltas: Vec<PointDelta>,
    last_projection_rebuild: Option<Duration>,
    /// Job progress the stream reported, for the item actions to take.
    action_states: Vec<ActionStateUpdate>,
    connected: bool,
    /// Set by an explicit [`Self::stop`] until the next [`Self::start`]: no
    /// stream will come back to send submissions on.
    stopped: bool,
    reset_scene: bool,
    connection_status: Option<String>,
    load_complete: bool,
    load_progress: Option<String>,
    load_error: Option<String>,
    activity_message: Option<String>,
    tasks: Option<TaskSummary>,
    task_controls: Option<TaskControlWorker>,
    pending_submit: Option<PendingSubmit>,
    rejection_ack: u64,
    submission: Option<ControlRequest>,
    /// Newest [`PendingSubmit::seq`] dropped without an answer, settled on
    /// the next control poll.
    abandoned_submit: Option<u64>,
    last_activity_seq: u64,
    yield_ack_seq: u64,
    yielded: bool,
    server_wants_yield: bool,
    lend_gpu_to_plugins: bool,
    server_budget: Option<usize>,
    manual_yield: bool,
    cadence: ViewportCadence,
    /// A short message for the viewer about what the session did on its own,
    /// taken by the next poll.
    notice: Option<String>,
    /// Set by [`Self::request_refresh`] until the request goes out.
    refresh_requested: bool,
    /// The refresh in flight, which only a lost session makes anything of.
    refresh: Option<Receiver<Result<SessionSubmitReply, String>>>,
    /// The lookup of an older arrangement for the view on show.
    axes_lookup: LegacyAxesLookup,
}

/// A job's progress as the stream reported it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ActionStateUpdate {
    pub job_id: String,
    pub point_key: Option<String>,
    pub action_id: String,
    pub state: ActionJobState,
}

/// Whether a server's refusal says the session it was sent is gone, which is
/// how a restarted host answers a control submission.
fn is_session_expired_error(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        "session_expired",
        "session expired",
        "unknown session",
        "session not found",
    ]
    .iter()
    .any(|phrase| message.contains(phrase))
}

fn cancel_catalog(client: &SpatialApiClient, id: &str) {
    if let Err(error) = client.cancel_catalog(id) {
        debug!("Could not cancel catalog: {error}");
    }
}

fn submit_when_ready(
    client: &SpatialApiClient,
    request: &ProjectionRequest,
    cancel: &CancelToken,
) -> Result<SessionSubmitReply, String> {
    loop {
        if cancel.is_cancelled() {
            return Err("Session control request was cancelled".into());
        }
        let result = client.session_projection_reply(request);
        if result != Ok(SessionSubmitReply::Busy) {
            return result;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

impl SessionStreamTask {
    pub(crate) fn from_health(
        health: HealthResponse,
        safe_ceiling_mib: Option<u32>,
    ) -> Option<Self> {
        let capabilities: HashSet<_> = health
            .capabilities
            .into_iter()
            .filter(|capability| CAPABILITIES.contains(&capability.as_str()))
            .collect();
        (capabilities.contains(CAPABILITY_DELTA_STREAM)
            || capabilities.contains(CAPABILITY_SESSION_VIEWPORT))
        .then(|| Self {
            capabilities,
            safe_ceiling: safe_ceiling_mib.map(mib_bytes),
            source_request: None,
            shown_layout: None,
            proxy: None,
            stream: None,
            viewport: None,
            retry: 0,
            frame: None,
            stable_positions: HashMap::new(),
            index: ProjectionIndex::default(),
            deferred_deltas: Vec::new(),
            last_projection_rebuild: None,
            action_states: Vec::new(),
            connected: false,
            stopped: false,
            reset_scene: false,
            connection_status: None,
            load_complete: false,
            load_progress: None,
            load_error: None,
            activity_message: None,
            tasks: None,
            task_controls: None,
            pending_submit: None,
            rejection_ack: 0,
            submission: None,
            abandoned_submit: None,
            last_activity_seq: 0,
            yield_ack_seq: 0,
            yielded: false,
            server_wants_yield: false,
            lend_gpu_to_plugins: false,
            server_budget: None,
            manual_yield: false,
            cadence: ViewportCadence::default(),
            notice: None,
            refresh_requested: false,
            refresh: None,
            axes_lookup: LegacyAxesLookup::default(),
        })
    }

    /// Whether the session is open on the server.
    pub(crate) fn connected(&self) -> bool {
        self.connected
    }

    pub(crate) fn supports_viewport(&self) -> bool {
        self.capabilities.contains(CAPABILITY_SESSION_VIEWPORT)
    }

    /// Whether the host serves source schemas and validation.
    pub(crate) fn supports_dynamic_sources(&self) -> bool {
        self.capabilities.contains(CAPABILITY_DYNAMIC_SOURCES_V1)
    }

    pub(crate) fn session_id(&self) -> Option<&str> {
        self.frame.as_ref().map(|frame| frame.id.as_str())
    }

    /// Asks the server to project the session again with the values it last
    /// accepted, so layouts and controls a plugin change reached show up.
    pub(crate) fn request_refresh(&mut self) {
        self.refresh_requested = true;
    }

    pub(crate) fn rootless(&self) -> bool {
        self.capabilities.contains(CAPABILITY_ROOTLESS)
    }

    pub(crate) fn gpu_policy(&self, slider_budget: usize) -> (usize, bool) {
        let normal = self
            .safe_ceiling
            .map_or(slider_budget, |ceiling| slider_budget.min(ceiling));
        let budget = if self.yielding() {
            self.server_budget
                .map_or(normal, |target| target.min(normal))
        } else {
            normal
        };
        (budget, self.yielding())
    }

    fn server_yield(&self) -> bool {
        self.server_wants_yield && self.lend_gpu_to_plugins
    }

    fn yielding(&self) -> bool {
        self.manual_yield || self.server_yield()
    }

    pub(crate) fn start(
        &mut self,
        client: SpatialApiClient,
        mut request: ProjectionRequest,
        proxy: Option<EventLoopProxy<WinitUserEvent>>,
    ) {
        if request.force_reload
            && self.capabilities.contains(CAPABILITY_SESSION_LOAD_CONTROL)
            && self.frame.is_none()
        {
            self.cancel_load_request(&client);
        }
        self.stop();
        if request.force_reload && self.capabilities.contains(CAPABILITY_SESSION_LOAD_CONTROL) {
            if let Some(frame) = &self.frame {
                request.session_id = Some(frame.id.clone());
                request.stream_epoch = frame.epoch;
            }
            self.reset_session();
            self.reset_scene = true;
        } else if self.source_request.as_ref().is_some_and(|previous| {
            previous.sources != request.sources
                || previous.roots != request.roots
                || previous.url_catalogs != request.url_catalogs
        }) {
            self.reset_session();
            self.reset_scene = true;
        }
        self.stopped = false;
        self.load_complete = false;
        self.load_progress = None;
        self.load_error = None;
        self.source_request = Some(request.with_client_capabilities(advertise_capabilities()));
        self.proxy = proxy;
        if self.viewport.is_none()
            && (self.supports_viewport()
                || self.capabilities.contains(CAPABILITY_GPU_YIELD_ACK)
                || self.capabilities.contains(CAPABILITY_SESSION_SETTLEMENT)
                || self.capabilities.contains(CAPABILITY_TASK_QUEUE))
        {
            self.viewport = Some(ViewportSender::start(client.clone()));
        }
        self.retry = 0;
        self.connection_status = Some("Connecting to session...".to_owned());
        self.connect(&client, Duration::ZERO);
    }

    pub(crate) fn stop(&mut self) {
        self.stream = None;
        self.connected = false;
        self.stopped = true;
        self.clear_activity();
        self.deferred_deltas.clear();
        self.abandon_submissions();
        if let Some(viewport) = &self.viewport {
            viewport.clear();
        }
        self.connection_status = Some("Session disconnected".to_owned());
    }

    pub(crate) fn stop_loading(&mut self, client: &SpatialApiClient) {
        if self.capabilities.contains(CAPABILITY_SESSION_LOAD_CONTROL) {
            self.cancel_load_request(client);
            self.reset_session();
        }
        self.stop();
        self.load_complete = true;
        self.load_progress = None;
        self.load_error = None;
        self.connection_status = Some("Loading stopped; what arrived so far stays.".into());
    }

    fn cancel_load_request(&self, client: &SpatialApiClient) {
        let session = if let Some(stream) = &self.stream {
            let mut stop = stream.load_cancel.lock().unwrap();
            stop.stopped = true;
            stop.session.take()
        } else {
            self.session_id().map(str::to_owned)
        };
        if let Some(id) = session {
            let client = client.clone();
            std::thread::spawn(move || cancel_catalog(&client, &id));
        }
    }

    fn load_status(&self) -> Option<&str> {
        self.load_error
            .as_deref()
            .or(self.connection_status.as_deref())
            .or(self.load_progress.as_deref())
    }

    fn connect(&mut self, client: &SpatialApiClient, delay: Duration) {
        let Some(mut request) = self.source_request.clone() else {
            return;
        };
        if let Some(frame) = &self.frame {
            request = request.with_session(&frame.id, frame.epoch);
        }
        let client = client.clone();
        let proxy = self.proxy.clone();
        let cancel = CancelToken::new();
        let worker_cancel = cancel.clone();
        let load_cancel = Arc::new(Mutex::new(LoadCancellation {
            stopped: false,
            session: (!request.force_reload)
                .then(|| request.session_id.clone())
                .flatten(),
        }));
        let worker_load_cancel = load_cancel.clone();
        let (sender, updates) = bounded(32);
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            if worker_cancel.is_cancelled() {
                return;
            }
            let result = client.stream_catalog(&request, |event| {
                if let CatalogStreamEvent::Snapshot {
                    session_id: Some(id),
                    ..
                } = &event
                {
                    let stopped = {
                        let mut stop = worker_load_cancel.lock().unwrap();
                        if !stop.stopped {
                            stop.session = Some(id.clone());
                        }
                        stop.stopped
                    };
                    if stopped {
                        cancel_catalog(&client, id);
                        return false;
                    }
                }
                if worker_cancel.is_cancelled() {
                    return false;
                }
                let reading = sender.send(StreamUpdate::Event(Box::new(event))).is_ok();
                wake(&proxy);
                reading
            });
            if !worker_cancel.is_cancelled() {
                if let Err(error) = result {
                    debug!("{error}");
                }
                let _ = sender.send(StreamUpdate::Closed);
                wake(&proxy);
            }
        });
        self.stream = Some(StreamConnection {
            cancel,
            updates,
            load_cancel,
        });
    }

    /// Opens a fresh session after the host dropped this one: the sources and
    /// the control values last sent stay, the session, its points and its
    /// fences do not.
    fn reopen_expired_session(&mut self, client: &SpatialApiClient, reason: &str) {
        self.reset_session();
        self.stream = None;
        self.connected = false;
        self.retry = 0;
        self.load_complete = false;
        self.load_progress = None;
        self.load_error = None;
        if let Some(request) = self.source_request.as_mut() {
            request.session_id = None;
            request.force_reload = false;
        }
        self.connection_status = Some(if reason.is_empty() {
            "Session expired. Opening a new session...".to_owned()
        } else {
            format!("Session expired. {reason}")
        });
        self.notice = Some("Session expired; reopened with your sources and controls.".to_owned());
        self.connect(client, Duration::ZERO);
    }

    pub(crate) fn take_notice(&mut self) -> Option<String> {
        self.notice.take()
    }

    /// Job progress the stream reported since this was last called.
    pub(crate) fn take_action_states(&mut self) -> Vec<ActionStateUpdate> {
        std::mem::take(&mut self.action_states)
    }

    fn disconnect_and_retry(&mut self, client: &SpatialApiClient) {
        self.stream = None;
        self.connected = false;
        self.tasks = None;
        self.task_controls = None;
        if self.connection_status.as_deref() == Some("Connecting to session...")
            || self.connection_status.is_none()
        {
            self.connection_status = Some("Session disconnected, reconnecting".to_owned());
        }
        let delay = Duration::from_millis(RECONNECT_DELAYS_MS[self.retry]);
        self.retry = (self.retry + 1).min(RECONNECT_DELAYS_MS.len() - 1);
        self.connect(client, delay);
    }

    /// Drops the request in flight and the queued submission, leaving their
    /// values to be restored as drafts on the next control poll.
    fn abandon_submissions(&mut self) {
        if let Some(submission) = self.submission.take() {
            self.abandon(submission.seq);
        }
        if let Some(submit) = self.pending_submit.take() {
            self.abandon(submit.seq);
        }
    }

    fn abandon(&mut self, seq: u64) {
        self.abandoned_submit = self.abandoned_submit.max(Some(seq));
    }

    fn reset_session(&mut self) {
        self.frame = None;
        self.rejection_ack = 0;
        self.stable_positions.clear();
        self.clear_activity();
        self.deferred_deltas.clear();
        self.last_projection_rebuild = None;
        self.abandon_submissions();
        self.cadence = ViewportCadence::default();
        if let Some(viewport) = &self.viewport {
            viewport.clear();
        }
    }

    fn clear_activity(&mut self) {
        self.last_activity_seq = 0;
        self.yield_ack_seq = 0;
        self.yielded = false;
        self.server_wants_yield = false;
        self.server_budget = None;
        self.activity_message = None;
        self.tasks = None;
        self.task_controls = None;
    }

    fn accept_frame(&mut self, frame: SessionFrame) -> bool {
        if self
            .frame
            .as_ref()
            .is_some_and(|accepted| accepted.id != frame.id || accepted.epoch > frame.epoch)
        {
            return false;
        }
        if self
            .frame
            .as_ref()
            .is_none_or(|accepted| accepted.coord_revision != frame.coord_revision)
        {
            self.stable_positions.clear();
        }
        if self
            .frame
            .as_ref()
            .is_none_or(|accepted| accepted.epoch != frame.epoch)
        {
            if let Some(submission) = self.submission.take() {
                self.abandon(submission.seq);
            }
            self.clear_activity();
        }
        self.frame = Some(frame);
        self.connection_status = None;
        self.connected = true;
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn accept_activity(
        &mut self,
        id: &str,
        epoch: u64,
        seq: u64,
        shared_busy: bool,
        target_mib: Option<u32>,
        message: Option<String>,
        tasks: Option<TaskSummary>,
    ) {
        if !self.capabilities.contains(CAPABILITY_ACTIVITY_EVENTS)
            || !self
                .frame
                .as_ref()
                .is_some_and(|frame| frame.matches(id, epoch))
            || seq <= self.last_activity_seq
        {
            return;
        }
        self.last_activity_seq = seq;
        self.server_wants_yield = shared_busy;
        self.server_budget = target_mib.filter(|_| shared_busy).map(mib_bytes);
        self.activity_message = message;
        if task_revision(&self.tasks) != task_revision(&tasks) {
            self.tasks = tasks;
        }
    }

    fn update_yield_ack(&mut self, loading: &ImageLoadingState) {
        let yielding = self.yielding();
        self.yielded = yielding && loading.yield_complete();
        if (!yielding || self.yielded) && self.capabilities.contains(CAPABILITY_GPU_YIELD_ACK) {
            self.yield_ack_seq = self.last_activity_seq;
        }
    }

    fn send_task_controls(&mut self, client: &SpatialApiClient, hud: &mut SessionHudState) {
        if hud.pending_task_controls.is_empty() {
            return;
        }
        let controls = hud.drain_task_controls();
        if !self.connected || !self.capabilities.contains(CAPABILITY_TASK_QUEUE) {
            return;
        }
        let Some(frame) = &self.frame else {
            return;
        };
        let worker = self
            .task_controls
            .get_or_insert_with(|| TaskControlWorker::start(client.clone()));
        for (task_id, action) in controls {
            let _ = worker.send.send(TaskControlRequest {
                session_id: frame.id.clone(),
                task_id,
                action,
            });
        }
    }

    pub(crate) fn poll_control_submissions(
        &mut self,
        scene: &ExplorerScene,
        controls: &mut ControlPanelState,
    ) {
        if let Some(seq) = self.abandoned_submit.take() {
            controls.abandon_submit(seq);
        }
        self.poll_refresh(scene);
        if let Some(submit) = controls.take_pending_submit() {
            if self.stopped {
                controls.abandon_submit(submit.seq);
            } else {
                self.pending_submit = Some(submit);
            }
        }
        if let Some(submission) = self.submission.take() {
            let result = match submission.reply.try_recv() {
                Ok(result) => Some(result),
                Err(crossbeam_channel::TryRecvError::Empty) => {
                    self.submission = Some(submission);
                    return;
                }
                Err(crossbeam_channel::TryRecvError::Disconnected) => None,
            };
            match result {
                Some(result)
                    if self.frame.as_ref().is_some_and(|frame| {
                        frame.matches(&submission.frame.id, submission.frame.epoch)
                    }) =>
                {
                    match result {
                        // The stream settles it from `applied_submit_seq`.
                        Ok(SessionSubmitReply::Accepted) if submission.sequenced => {
                            controls.mark_submit_accepted(submission.seq);
                        }
                        Ok(SessionSubmitReply::Accepted) => {
                            self.keep_submitted_values(&submission.values);
                            controls.acknowledge_submit(submission.seq);
                        }
                        Ok(SessionSubmitReply::Busy) => unreachable!("busy submit was retried"),
                        Ok(SessionSubmitReply::Rejected {
                            error,
                            clear_drafts,
                        }) => controls.reject_submit(submission.seq, error, clear_drafts),
                        Err(error) if is_session_expired_error(&error) => {
                            self.keep_submitted_values(&submission.values);
                            controls.abandon_submit(submission.seq);
                            self.reset_scene = true;
                            self.reopen_expired_session(&scene.client, "");
                        }
                        Err(error) => controls.fail_submit(submission.seq, error),
                    }
                }
                Some(_) => controls.abandon_submit(submission.seq),
                None => controls.fail_submit(
                    submission.seq,
                    "Session control request ended unexpectedly.",
                ),
            }
        }
        if !self.connected {
            return;
        }
        let (Some(frame), Some(source)) = (&self.frame, &self.source_request) else {
            return;
        };
        let Some(submit) = self.pending_submit.take() else {
            return;
        };
        let seq = submit.seq;
        let sequenced = self.capabilities.contains(CAPABILITY_SUBMIT_SEQ);
        let request = source
            .clone()
            .with_session(&frame.id, frame.epoch)
            .with_controls(submit.values, submit.activated)
            .with_submit_seq(if sequenced { seq } else { 0 });
        let Some(stream) = &self.stream else {
            return;
        };
        let cancel = stream.cancel.clone();
        let client = scene.client.clone();
        let proxy = self.proxy.clone();
        let (send, reply) = bounded(1);
        self.submission = Some(ControlRequest {
            reply,
            frame: frame.clone(),
            seq,
            sequenced,
            values: request.control_values.clone(),
        });
        std::thread::spawn(move || {
            let result = submit_when_ready(&client, &request, &cancel);
            let _ = send.send(result);
            wake(&proxy);
        });
    }

    /// Sends a requested refresh when nothing else is in flight, and reads
    /// the answer of one that is: only an expired session matters in it.
    fn poll_refresh(&mut self, scene: &ExplorerScene) {
        if let Some(reply) = &self.refresh {
            match reply.try_recv() {
                Ok(Err(error)) if is_session_expired_error(&error) => {
                    self.refresh = None;
                    self.reset_scene = true;
                    self.reopen_expired_session(&scene.client, "");
                    return;
                }
                Err(crossbeam_channel::TryRecvError::Empty) => return,
                Ok(_) | Err(crossbeam_channel::TryRecvError::Disconnected) => self.refresh = None,
            }
        }
        if !self.refresh_requested || !self.connected || self.submission.is_some() {
            return;
        }
        let (Some(frame), Some(source)) = (&self.frame, &self.source_request) else {
            return;
        };
        self.refresh_requested = false;
        let request = source
            .clone()
            .with_session(&frame.id, frame.epoch)
            .with_controls(ControlValues::new(), None);
        let Some(stream) = &self.stream else {
            return;
        };
        let cancel = stream.cancel.clone();
        let client = scene.client.clone();
        let proxy = self.proxy.clone();
        let (send, reply) = bounded(1);
        self.refresh = Some(reply);
        std::thread::spawn(move || {
            let _ = send.send(submit_when_ready(&client, &request, &cancel));
            wake(&proxy);
        });
    }

    /// Remembers the values the server accepted, so a session opened after
    /// this one expires starts from them.
    fn keep_submitted_values(&mut self, values: &ControlValues) {
        if let Some(source) = &mut self.source_request {
            source.control_values = values.clone();
        }
    }

    fn receive_updates(
        &mut self,
        scene: &mut ExplorerScene,
        metadata_slots: Option<&ProjectionMetadataSlots>,
        now: Duration,
    ) -> SessionChanges {
        let mut changes = SessionChanges {
            clear_scene: std::mem::take(&mut self.reset_scene),
            ..default()
        };
        // Limit work per frame while the server has a backlog.
        for _ in 0..32 {
            let Some(stream) = &self.stream else {
                break;
            };
            let update = match stream.updates.try_recv() {
                Ok(update) => update,
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => StreamUpdate::Closed,
            };
            let StreamUpdate::Event(event) = update else {
                self.disconnect_and_retry(&scene.client);
                break;
            };
            match *event {
                CatalogStreamEvent::Snapshot {
                    mut projection,
                    panel,
                    complete,
                    session_id: Some(id),
                    stream_epoch: epoch,
                    coord_revision,
                    trajectories,
                    applied_submit_seq,
                    submit_rejections,
                    view_key,
                    ..
                } => {
                    let new_session = self.frame.is_none();
                    let activity_reset =
                        self.frame.as_ref().is_none_or(|frame| frame.epoch != epoch);
                    if !self.accept_frame(SessionFrame {
                        id,
                        epoch,
                        coord_revision,
                    }) {
                        continue;
                    }
                    self.retry = 0;
                    if let Some(request) = self.source_request.as_mut() {
                        request.session_id = None;
                        request.force_reload = false;
                    }
                    self.load_complete =
                        complete || !self.capabilities.contains(CAPABILITY_SESSION_LOAD_CONTROL);
                    if self.load_complete {
                        self.load_progress = None;
                    }
                    changes.new_session |= new_session;
                    changes.activity_reset |= activity_reset;
                    changes.snapshot = true;
                    let identities: HashSet<_> = projection
                        .points
                        .iter()
                        .map(StreamPointIdentity::of)
                        .collect();
                    self.stable_positions
                        .retain(|key, _| identities.contains(key));
                    stabilize_streamed_projection_positions(
                        &mut projection,
                        &mut self.stable_positions,
                    );
                    self.index = ProjectionIndex::build(&projection.points);
                    self.deferred_deltas.clear();
                    changes.metadata.clear();
                    changes.projection = Some(*projection);
                    changes.panel = Some(panel);
                    changes.view_key = view_key;
                    changes.note_applied_submit(applied_submit_seq);
                    changes.rejections.extend(submit_rejections);
                    if self.capabilities.contains(CAPABILITY_TRAJECTORIES) {
                        changes.trajectories = Some(trajectories);
                    }
                }
                CatalogStreamEvent::Delta {
                    session_id,
                    stream_epoch,
                    coord_revision,
                    upserts,
                    removals,
                    total,
                    complete,
                    panel,
                    score_label,
                    trajectories,
                    applied_submit_seq,
                    submit_rejections,
                } if self.capabilities.contains(CAPABILITY_DELTA_STREAM)
                    && self.frame.as_ref().is_some_and(|frame| {
                        frame.matches(&session_id, stream_epoch)
                            && frame.coord_revision == coord_revision
                    }) =>
                {
                    if let Some(complete) = complete {
                        changes.flush_projection |= complete;
                        self.load_complete = complete;
                        if complete {
                            self.load_progress = None;
                        }
                    }
                    let delta = PointDelta {
                        upserts,
                        removals,
                        total,
                        score_label,
                    };
                    if let Some(page) = &mut changes.projection {
                        delta.apply(page, &mut self.index, &mut self.stable_positions);
                    } else if !changes.clear_scene && !delta.is_empty() {
                        if self.deferred_deltas.is_empty()
                            && delta.preserves_layout(
                                &scene.projection,
                                metadata_slots,
                                &self.stable_positions,
                            )
                        {
                            self.apply_metadata_delta(
                                delta,
                                &mut scene.projection,
                                metadata_slots,
                                &mut changes,
                            );
                        } else {
                            self.deferred_deltas.push(delta);
                        }
                    }
                    if panel.is_some() {
                        changes.panel = panel;
                    }
                    changes.note_applied_submit(applied_submit_seq);
                    changes.rejections.extend(submit_rejections);
                    if self.capabilities.contains(CAPABILITY_TRAJECTORIES) && trajectories.is_some()
                    {
                        changes.trajectories = trajectories;
                    }
                }
                CatalogStreamEvent::Activity {
                    session_id,
                    stream_epoch,
                    seq,
                    busy_local_gpu,
                    local_gpu_shared,
                    evict_to_mib,
                    message,
                    tasks,
                    ..
                } => {
                    self.accept_activity(
                        &session_id,
                        stream_epoch,
                        seq,
                        busy_local_gpu && local_gpu_shared,
                        evict_to_mib,
                        message,
                        tasks,
                    );
                }
                CatalogStreamEvent::SessionExpired { session_id, reason }
                    if self
                        .frame
                        .as_ref()
                        .is_some_and(|frame| frame.id == session_id)
                        || self.source_request.as_ref().is_some_and(|request| {
                            request.session_id.as_deref() == Some(&session_id)
                        }) =>
                {
                    self.reopen_expired_session(&scene.client, &reason);
                    changes = SessionChanges {
                        clear_scene: true,
                        ..default()
                    };
                    break;
                }
                CatalogStreamEvent::ActionState {
                    job_id,
                    point_key,
                    action_id,
                    state,
                } => self.action_states.push(ActionStateUpdate {
                    job_id,
                    point_key,
                    action_id,
                    state,
                }),
                CatalogStreamEvent::Progress { message, .. } => {
                    if !self.load_complete {
                        self.load_progress = Some(message);
                    }
                }
                CatalogStreamEvent::Warning { message, .. } => {
                    self.notice = Some(message);
                }
                CatalogStreamEvent::Error { message, source } => {
                    self.notice = Some(message.clone());
                    self.load_error = Some(message);
                    if source.is_none() {
                        self.stop();
                        self.load_complete = true;
                        break;
                    }
                }
                _ => {}
            }
        }
        let projection_due = self
            .last_projection_rebuild
            .is_none_or(|last| now.saturating_sub(last) >= PROJECTION_REBUILD_INTERVAL);
        if !self.deferred_deltas.is_empty()
            && (changes.flush_projection
                || changes.applied_submit_seq.is_some()
                || scene.projection.points.is_empty()
                || projection_due)
        {
            let mut projection = std::mem::take(&mut scene.projection);
            let mut rebuild = false;
            for delta in self.deferred_deltas.drain(..) {
                rebuild |= delta
                    .apply(&mut projection, &mut self.index, &mut self.stable_positions)
                    .needs_scene_update();
            }
            if rebuild {
                changes.projection = Some(projection);
            } else {
                scene.projection = projection;
            }
        }
        changes
    }

    fn apply_metadata_delta(
        &mut self,
        delta: PointDelta,
        projection: &mut ProjectionPage,
        slots: Option<&ProjectionMetadataSlots>,
        changes: &mut SessionChanges,
    ) {
        let mut edits = HashMap::new();
        if let Some(slots) = slots {
            for next in &delta.upserts {
                let previous = slots
                    .point(projection, next.image_id)
                    .expect("metadata point was checked");
                let key = next.point_key.clone().expect("metadata point has a key");
                edits.insert(
                    key,
                    (
                        next.image_id,
                        previous.coordinate_labels.clone(),
                        previous.score,
                        next.score,
                    ),
                );
            }
        }
        let report = delta.apply(projection, &mut self.index, &mut self.stable_positions);
        for key in report.replaced {
            if let Some((id, coordinates, previous_score, score)) = edits.remove(&key) {
                changes.metadata.entry(id).or_insert(coordinates);
                changes.scores_changed |= previous_score != score;
            }
        }
    }
}

fn task_revision(tasks: &Option<TaskSummary>) -> Option<u64> {
    tasks.as_ref().map(|tasks| tasks.rev)
}

struct PointDelta {
    upserts: Vec<ProjectionPoint>,
    removals: Vec<String>,
    total: Option<usize>,
    score_label: Option<Option<String>>,
}

impl PointDelta {
    fn is_empty(&self) -> bool {
        self.upserts.is_empty()
            && self.removals.is_empty()
            && self.total.is_none()
            && self.score_label.is_none()
    }

    fn preserves_layout(
        &self,
        projection: &ProjectionPage,
        slots: Option<&ProjectionMetadataSlots>,
        stable_positions: &StablePositions,
    ) -> bool {
        if !self.removals.is_empty() {
            return false;
        }
        let mut seen = HashSet::with_capacity(self.upserts.len());
        self.upserts.iter().all(|point| {
            let Some((previous, key)) = slots
                .and_then(|slots| slots.point(projection, point.image_id))
                .zip(point.point_key.as_ref())
            else {
                return false;
            };
            // A duplicate upsert can change position pinning for later rows.
            if !seen.insert(key) || previous.point_key.as_ref() != Some(key) {
                return false;
            }
            let position = if point.group.is_none()
                && point.status == spatial_api::PointStatus::Ready
                && !point.mutable_position
            {
                stable_positions
                    .get(&StreamPointIdentity::Key(key.clone()))
                    .copied()
                    .unwrap_or(point.position)
            } else {
                point.position
            };
            previous.position == position
                && previous.group == point.group
                // A new primary path can adopt a saved arrangement.
                && previous.path == point.path
                && (previous.media_type == "query") == (point.media_type == "query")
        })
    }

    fn apply(
        self,
        page: &mut ProjectionPage,
        index: &mut ProjectionIndex,
        stable_positions: &mut StablePositions,
    ) -> DeltaReport {
        let report = index.apply_delta(page, self.upserts, &self.removals, stable_positions);
        if let Some(label) = self.score_label {
            page.score_label = label;
        }
        if let Some(total) = self.total {
            page.total = total;
        }
        report
    }
}

#[derive(Default)]
struct SessionChanges {
    projection: Option<ProjectionPage>,
    metadata: HashMap<usize, CoordinateValues>,
    scores_changed: bool,
    flush_projection: bool,
    panel: Option<ControlPanel>,
    trajectories: Option<Vec<TrajectoryPath>>,
    snapshot: bool,
    /// The newest snapshot's inputs to the arrangement key, when it had them.
    view_key: Option<ViewKeyInput>,
    new_session: bool,
    clear_scene: bool,
    activity_reset: bool,
    /// Highest `applied_submit_seq` reported in this batch of events.
    applied_submit_seq: Option<u64>,
    rejections: Vec<spatial_api::SubmitRejection>,
}

impl SessionChanges {
    fn note_applied_submit(&mut self, seq: u64) {
        if seq != 0 {
            self.applied_submit_seq = self.applied_submit_seq.max(Some(seq));
        }
    }
}

#[derive(SystemParam)]
pub(crate) struct SessionSceneState<'w> {
    catalog: ResMut<'w, CatalogLoadTask>,
    arrangements: ResMut<'w, ArrangementStore>,
    folder_view: ResMut<'w, FolderViewState>,
    trajectories: ResMut<'w, TrajectoryPaths>,
    flight: ResMut<'w, CameraFlight>,
    view_settings: Res<'w, ViewSettings>,
    notices: ResMut<'w, ViewerNotices>,
    sources_form: Option<Res<'w, SourcesForm>>,
    score_hud: Option<Res<'w, ScoreHudState>>,
    time: Res<'w, Time<Real>>,
    hud: Option<ResMut<'w, SessionHudState>>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn poll_session_stream(
    mut commands: Commands,
    session: Option<ResMut<SessionStreamTask>>,
    mut state: SessionSceneState,
    mut scene: ResMut<ExplorerScene>,
    mut menu: CatalogMenuState,
    mut controls: ResMut<ControlPanelState>,
    billboard_controls: Res<BillboardControls>,
    mut loading: ResMut<ImageLoadingState>,
    mut navigation: ResMut<NavigationSettings>,
    mut targets: ResMut<NavigationTargets>,
    mut stats: ResMut<BillboardStats>,
    mut cloud: ResMut<PointCloud>,
    mut view_bounds: ResMut<ViewBounds>,
    mut gizmo_labels: ResMut<AxisGizmoLabels>,
    mut assets: SceneReloadAssets,
    mut queries: SceneReloadQueries,
) {
    let Some(mut session) = session else {
        return;
    };
    let now = state.time.elapsed();
    let was_empty = scene.projection.points.is_empty();
    let mut changes = session.receive_updates(
        scene.bypass_change_detection(),
        queries.metadata_slots.as_deref(),
        now,
    );
    if let Some(hud) = state.hud.as_mut() {
        let latest = session
            .tasks
            .as_ref()
            .filter(|_| session.connected && !changes.clear_scene);
        if task_revision(&hud.tasks) != latest.map(|tasks| tasks.rev)
            || (changes.activity_reset && hud.tasks.is_some())
        {
            hud.tasks = latest.cloned();
        }
        if (!session.connected || changes.clear_scene || changes.activity_reset)
            && !hud.pending_task_controls.is_empty()
        {
            hud.pending_task_controls.clear();
        }
    }
    if changes.clear_scene {
        state.arrangements.end_view(
            &mut state.catalog.arrangement(),
            &scene.projection,
            scene.folders.origin,
        );
        state.folder_view.reset_to_first_open();
        menu.initial_player_placement.reset(None);
        controls.reset_session();
        changes
            .projection
            .get_or_insert_with(ProjectionPage::default);
        changes.panel.get_or_insert_with(ControlPanel::default);
        changes.trajectories.get_or_insert_with(Vec::new);
        state.trajectories.reset();
        state.flight.cancel();
    }
    if let Some(notice) = session.take_notice() {
        state.notices.post(notice);
    }
    // Every accepted snapshot names its view, so a layout switch inside one
    // session opens that layout's arrangement, and one reached again after a
    // reconnect or a host restart finds the same one.
    let mut layout_changed = false;
    if let Some(view) = &changes.view_key {
        layout_changed = session.shown_layout.as_deref() != Some(view.layout_id.as_str());
        session.shown_layout = Some(view.layout_id.clone());
    }
    let axes_changed = changes.snapshot
        && changes.projection.as_ref().is_some_and(|projection| {
            projection.axis_labels != scene.projection.axis_labels
                || projection.axis_pole_labels != scene.projection.axis_pole_labels
        });
    let reset_placement = changes.new_session || layout_changed || axes_changed;
    // A server that sends no view key names the view once, as the session opens.
    if changes.snapshot && (changes.view_key.is_some() || changes.new_session) {
        if let Some(source) = &session.source_request {
            let (roots, url_catalogs) = if source.sources.is_empty() {
                (source.roots.clone(), source.url_catalogs.clone())
            } else {
                (
                    local_roots(&source.sources),
                    legacy_url_catalogs(&source.sources),
                )
            };
            let view = ArrangementStore::session_view_key(
                changes.view_key.as_ref(),
                &roots,
                &url_catalogs,
                &source.control_values,
            );
            if state.arrangements.current_view() != Some(view.as_str()) {
                let legacy = LegacyViewSources {
                    roots,
                    url_catalogs,
                    url_alias: changes
                        .view_key
                        .as_ref()
                        .zip(changes.panel.as_ref())
                        .and_then(|(view, panel)| rendered_url_alias(view, panel))
                        .or_else(|| {
                            state
                                .sources_form
                                .as_ref()?
                                .schema_of(UrlCatalog::SOURCE_PLUGIN_ID)
                                .map(|schema| schema.alias.clone())
                        }),
                    values: source.control_values.clone(),
                };
                let axes_view = view.clone();
                state.arrangements.switch_view_migrating(
                    view,
                    &legacy,
                    &LegacyControlIds::shapes(),
                    &mut state.catalog.arrangement(),
                    &scene.projection,
                    scene.folders.origin,
                );
                if !reset_placement && scene.folders.origin != Vec3::ZERO {
                    state
                        .arrangements
                        .reload_current(&mut state.catalog.arrangement(), scene.folders.origin);
                }
                // A view with numbered axes may still have an older
                // arrangement a plugin can name the facets of.
                if let Some(input) = changes
                    .view_key
                    .as_ref()
                    .filter(|input| is_dimensions_layout(&input.layout_id))
                {
                    let probes = state.arrangements.legacy_axes_probes(&axes_view, &legacy);
                    let proxy = session.proxy.clone();
                    session.axes_lookup.start(
                        scene.client.clone(),
                        axes_view,
                        input.clone(),
                        probes,
                        move || wake(&proxy),
                    );
                }
            }
        }
    }
    let live_camera_untouched = reset_placement
        || queries
            .camera
            .single()
            .ok()
            .is_none_or(|(transform, camera)| {
                menu.initial_player_placement.untouched(
                    transform.translation,
                    camera.yaw,
                    camera.pitch,
                    navigation.base_speed,
                )
            });
    let camera_unchanged = !state.view_settings.remember_camera || live_camera_untouched;
    let mut migrated_live = false;
    let reload_origin = if reset_placement {
        Vec3::ZERO
    } else {
        scene.folders.origin
    };
    while let Some(settled) = session.axes_lookup.settle(
        &mut state.arrangements,
        &mut state.catalog.arrangement(),
        camera_unchanged,
        reload_origin,
    ) {
        match settled {
            AxesSettled::Ambiguous { notice, live } => {
                state.notices.post(notice);
                migrated_live |= live;
            }
            AxesSettled::Migrated { live: true, .. } => migrated_live = true,
            AxesSettled::Migrated { live: false, .. } | AxesSettled::Nothing => {}
        }
    }
    if reset_placement {
        state.folder_view.reset_to_first_open();
        let remembered = state
            .arrangements
            .current_camera()
            .filter(|_| state.view_settings.remember_camera);
        menu.initial_player_placement.reset(remembered);
    } else if migrated_live {
        state.folder_view.relayout(None);
        if state.view_settings.remember_camera && live_camera_untouched {
            menu.initial_player_placement
                .reset(state.arrangements.current_camera());
        }
        if changes.projection.is_none() && !scene.projection.points.is_empty() {
            changes.projection = Some(scene.projection.clone());
        }
    }

    if let Some(trajectories) = changes.trajectories {
        state.trajectories.set_paths(trajectories);
    }
    if let Some(projection) = changes.projection {
        // A relayout in flight holds the old projection. This layout already
        // uses the latest folder state, so the old result can be discarded.
        state.catalog.stop();
        let mut arrangement = state.catalog.arrangement();
        arrangement.index_points(&projection, true);
        let input = state.folder_view.layout_input(
            scene.billboard_world_size,
            &scene.folders,
            &arrangement,
        );
        drop(arrangement);
        session.last_projection_rebuild = Some(now);
        let player_placement = menu.initial_player_placement.for_projection(
            !projection.points.is_empty(),
            session.load_complete,
            queries.camera.single().ok(),
            navigation.base_speed,
        );
        let reset = changes.clear_scene;
        let prepared = PreparedProjection::new(
            LoadedCatalog {
                projection,
                panel: changes.panel.take(),
                complete: session.load_complete,
                roots: None,
            },
            &input,
        );
        let placed = apply_projection_to_scene(
            &mut commands,
            &mut scene,
            &mut controls,
            &billboard_controls,
            &mut loading,
            &mut navigation,
            &mut targets,
            &mut stats,
            &mut cloud,
            &mut view_bounds,
            &mut gizmo_labels,
            &mut assets.meshes,
            &mut assets.materials,
            &mut assets.point_cloud_materials,
            &mut assets.images,
            &mut queries,
            prepared,
            reset,
            was_empty,
            player_placement,
        );
        if let Some(placed) = placed {
            menu.initial_player_placement.placed = Some(placed);
        }
    } else {
        if !changes.metadata.is_empty() {
            let strength = state
                .score_hud
                .as_ref()
                .filter(|hud| hud.has_scores)
                .map_or(0.0, |_| billboard_controls.score_strength());
            queries.patch_point_metadata(
                &mut commands,
                &mut scene,
                &mut loading,
                &mut cloud,
                &mut stats,
                &mut assets,
                changes.metadata,
                strength,
            );
            if changes.scores_changed {
                scene.folder_generation += 1;
            }
        }
        if let Some(placement) = menu.initial_player_placement.for_projection(
            !scene.projection.points.is_empty(),
            session.load_complete,
            queries.camera.single().ok(),
            navigation.base_speed,
        ) {
            menu.initial_player_placement.placed =
                place_player(&scene, &mut navigation, &mut queries, placement);
        }
    }
    controls.projected_total = scene.projection.total;
    if let Some(panel) = changes.panel {
        controls.apply_panel(panel, scene.projection.points.len(), scene.projection.total);
    }
    for rejection in changes.rejections {
        if rejection.serial > session.rejection_ack {
            controls.reject_deferred_submit(
                rejection.submit_seq,
                rejection.message,
                rejection.clear_drafts,
            );
            session.rejection_ack = rejection.serial;
        }
    }
    // After the panel: the state it carries is what settles these submits.
    if let Some(seq) = changes.applied_submit_seq {
        session.keep_submitted_values(&controls.panel().values());
        controls.settle_applied_submits(seq);
    }
    if menu.start_menu.loading && session.load_complete {
        menu.start_menu.loading = false;
        if let Some(sources) = state.catalog.take_sources_to_remember() {
            if session.load_error.is_none()
                && std::env::var_os("SPATIAL_VIEWER_PERF_CONFIG").is_none()
            {
                if let Err(error) = save_last_sources(&sources) {
                    eprintln!("Failed to remember sources: {error}");
                }
            }
        }
        if session.load_error.is_none() && menu.pause_menu.catalog_options_open() {
            menu.pause_menu.resume();
        }
    }
    let status = session.load_status().or_else(|| {
        if session.load_complete && session.connected {
            Some("Session connected.")
        } else {
            changes.snapshot.then_some("Loading catalog...")
        }
    });
    if let Some(status) = status {
        if menu.start_menu.status != status {
            menu.start_menu.set_status(status);
        }
    }
}

pub(crate) fn apply_session_gpu_policy(
    session: Option<ResMut<SessionStreamTask>>,
    input: ControlInput,
    pause: Res<PauseMenuState>,
    controls: Res<BillboardControls>,
    hud: Option<Res<SessionHudState>>,
    mut loading: ResMut<ImageLoadingState>,
) {
    let Some(mut session) = session else {
        return;
    };
    if !pause.paused && input.just_pressed(Action::ToggleGpuYield) {
        session.manual_yield = !session.manual_yield;
    }
    session.lend_gpu_to_plugins = hud.as_deref().is_some_and(|hud| hud.lend_gpu_to_plugins);
    let (budget, yielding) = session.gpu_policy(controls.texture_budget_bytes());
    loading.set_session_gpu_policy(budget, yielding);
}

#[derive(Default)]
struct ViewportCadence {
    pose: Option<Transform>,
    still_since: Option<Duration>,
    dwell_reported: bool,
    last_sent: Option<Duration>,
    last_state: Option<ReportedState>,
}

#[derive(Clone, PartialEq, Eq)]
struct ReportedState {
    frame: SessionFrame,
    ack: u64,
    rejection_ack: u64,
    yielded: bool,
    budget: usize,
    active: bool,
    decode_backlog: u32,
    lend_gpu: bool,
}

impl ViewportCadence {
    fn update_motion(
        &mut self,
        now: Duration,
        pose: &Transform,
        active: bool,
        camera_input: bool,
    ) -> bool {
        let moving = active
            && (camera_input
                || self.pose.is_some_and(|previous| {
                    previous.translation.distance_squared(pose.translation) > 0.000001
                        || previous.rotation.dot(pose.rotation).abs() < 1.0 - f32::EPSILON
                }));
        self.pose = Some(*pose);
        if moving || !active {
            self.still_since = None;
            self.dwell_reported = false;
        } else {
            self.still_since.get_or_insert(now);
        }
        moving
    }

    fn dwell_due(&self, now: Duration) -> bool {
        !self.dwell_reported
            && self
                .still_since
                .is_some_and(|since| now - since >= DWELL_INTERVAL)
    }

    fn movement_due(&self, now: Duration) -> bool {
        self.last_sent
            .is_none_or(|sent| now - sent >= MOVE_INTERVAL)
    }
}

pub(crate) fn cube_to_world(cube: [f32; 3], scene: &ExplorerScene) -> Vec3 {
    Vec3::from_array(cube) * scene.billboard_world_size + scene.folders.origin
}

fn viewport_request(
    report: ReportedState,
    scene: &ExplorerScene,
    camera: &Transform,
    velocity: Vec3,
    request_around_camera: bool,
) -> ViewportRequest {
    let position_cube = (camera.translation - scene.folders.origin) / scene.billboard_world_size;
    let nearest_point_key = scene
        .projection
        .points
        .iter()
        .filter_map(|point| {
            let key = point.point_key.as_ref()?;
            Some((
                key,
                Vec3::from_array(point.position).distance_squared(position_cube),
            ))
        })
        .min_by(|(left_key, left), (right_key, right)| {
            left.total_cmp(right).then_with(|| left_key.cmp(right_key))
        })
        .map(|(key, _)| key.clone());
    ViewportRequest {
        session_id: report.frame.id,
        stream_epoch: report.frame.epoch,
        coord_revision: report.frame.coord_revision,
        position_cube: position_cube.to_array(),
        forward: camera
            .rotation
            .mul_vec3(Vec3::NEG_Z)
            .normalize_or(Vec3::NEG_Z)
            .to_array(),
        speed: velocity.length() / scene.billboard_world_size.max(f32::EPSILON),
        active: report.active,
        request_around_camera,
        nearest_point_key,
        yield_ack_seq: report.ack,
        rejection_ack: report.rejection_ack,
        yielded: report.yielded,
        effective_budget_bytes: report.budget as u64,
        decode_backlog: report.decode_backlog,
        lend_gpu: report.lend_gpu,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn report_session_viewport(
    session: Option<ResMut<SessionStreamTask>>,
    time: Res<Time<Real>>,
    scene: Res<ExplorerScene>,
    loading: Res<ImageLoadingState>,
    camera: Query<(&Transform, &FlyCamera)>,
    input: ControlInput,
    pause: Res<PauseMenuState>,
    mut winit: Option<ResMut<WinitSettings>>,
    mut hud: ResMut<SessionHudState>,
) {
    let Some(mut session) = session else {
        return;
    };
    if !hud.pending_task_controls.is_empty() {
        session.send_task_controls(&scene.client, &mut hud);
    }
    let Ok((camera, fly)) = camera.single() else {
        return;
    };
    let now = time.elapsed();
    let active = !pause.paused;
    let moving = session
        .cadence
        .update_motion(now, camera, active, manual_camera_input(&input));
    let budget = loading.effective_texture_budget_bytes();
    let decode_backlog = loading.decode_backlog();
    let yielding = session.yielding();
    session.update_yield_ack(&loading);

    if let Some(settings) = winit.as_mut() {
        let next = if yielding {
            let mode = UpdateMode::reactive(Duration::from_millis(if moving { 33 } else { 500 }));
            WinitSettings {
                focused_mode: mode,
                unfocused_mode: mode,
            }
        } else {
            WinitSettings::game()
        };
        if settings.focused_mode != next.focused_mode
            || settings.unfocused_mode != next.unfocused_mode
        {
            **settings = next;
        }
    }
    let status = session.load_status().or_else(|| {
        if yielding {
            Some(if session.manual_yield {
                "GPU yield (manual)"
            } else {
                "GPU yield (shared device)"
            })
        } else {
            session
                .activity_message
                .as_deref()
                .filter(|message| !message.is_empty())
                .or_else(|| {
                    (session.connected && session.server_wants_yield && !hud.has_visible_tasks())
                        .then_some("Plugin requested GPU — press [Y] to lend")
                })
        }
    });
    if hud.status.as_deref() != status {
        hud.status = status.map(str::to_owned);
    }

    if !session.connected {
        return;
    }
    let camera_reports = session.supports_viewport();
    let manual = camera_reports && active && input.just_pressed(Action::SessionGenerateHere);
    let dwell = camera_reports && session.cadence.dwell_due(now);
    let (Some(frame), Some(viewport)) = (&session.frame, &session.viewport) else {
        return;
    };
    let lending_gpu = session.lend_gpu_to_plugins || session.manual_yield;
    let transitioned = session.cadence.last_state.as_ref().is_none_or(|last| {
        &last.frame != frame
            || last.ack != session.yield_ack_seq
            || last.rejection_ack != session.rejection_ack
            || last.yielded != session.yielded
            || last.budget != budget
            || last.active != active
            || (last.decode_backlog == 0) != (decode_backlog == 0)
            || last.lend_gpu != lending_gpu
    });
    let ack_due = |serial, previous: fn(&ReportedState) -> u64| {
        serial != 0
            && session.cadence.last_state.as_ref().is_none_or(|last| {
                last.frame.id != frame.id
                    || last.frame.epoch != frame.epoch
                    || previous(last) != serial
            })
    };
    let send = if camera_reports {
        manual || dwell || transitioned || (moving && session.cadence.movement_due(now))
    } else {
        (session.capabilities.contains(CAPABILITY_GPU_YIELD_ACK)
            && (ack_due(session.yield_ack_seq, |last| last.ack)
                || session
                    .cadence
                    .last_state
                    .as_ref()
                    .map_or(session.yielded || lending_gpu, |last| {
                        last.yielded != session.yielded || last.lend_gpu != lending_gpu
                    })))
            || (session.capabilities.contains(CAPABILITY_TASK_QUEUE) && transitioned)
            || (session.capabilities.contains(CAPABILITY_SESSION_SETTLEMENT)
                && ack_due(session.rejection_ack, |last| last.rejection_ack))
    };
    if !send {
        return;
    }
    let report = ReportedState {
        frame: frame.clone(),
        ack: session.yield_ack_seq,
        rejection_ack: session.rejection_ack,
        yielded: session.yielded,
        budget,
        active,
        decode_backlog,
        lend_gpu: lending_gpu,
    };
    viewport.send(viewport_request(
        report.clone(),
        &scene,
        camera,
        fly.velocity,
        manual || dwell,
    ));
    session.cadence.last_state = Some(report);
    session.cadence.last_sent = Some(now);
    session.cadence.dwell_reported |= dwell;
}

#[derive(Default)]
struct ViewportSlot {
    request: Option<ViewportRequest>,
    generation: u64,
    stopped: bool,
}

impl ViewportSlot {
    fn replace(&mut self, mut request: ViewportRequest) {
        if let Some(previous) = &self.request {
            if previous.session_id == request.session_id && previous.request_around_camera {
                request.request_around_camera = true;
                request.active |= previous.active;
            }
        }
        self.request = Some(request);
    }
}

struct ViewportSender(Arc<(Mutex<ViewportSlot>, Condvar)>);

impl ViewportSender {
    fn start(client: SpatialApiClient) -> Self {
        let shared = Arc::new((Mutex::new(ViewportSlot::default()), Condvar::new()));
        let worker = shared.clone();
        std::thread::spawn(move || {
            let (slot, ready) = &*worker;
            loop {
                let (request, generation) = {
                    let mut slot = ready
                        .wait_while(slot.lock().unwrap(), |slot| {
                            slot.request.is_none() && !slot.stopped
                        })
                        .unwrap();
                    if slot.stopped {
                        break;
                    }
                    (
                        slot.request.take().expect("ready viewport report"),
                        slot.generation,
                    )
                };
                if let Err(error) = client.viewport_with_error(&request) {
                    if error.is_retryable() {
                        std::thread::sleep(Duration::from_millis(250));
                        let mut slot = slot.lock().unwrap();
                        if !slot.stopped && slot.generation == generation && slot.request.is_none()
                        {
                            slot.request = Some(request);
                        }
                    } else {
                        debug!("Viewport report failed: {error}");
                    }
                }
            }
        });
        Self(shared)
    }

    fn send(&self, request: ViewportRequest) {
        let (slot, ready) = &*self.0;
        slot.lock().unwrap().replace(request);
        ready.notify_one();
    }

    fn clear(&self) {
        let (slot, _) = &*self.0;
        let mut slot = slot.lock().unwrap();
        slot.request = None;
        slot.generation += 1;
    }
}

impl Drop for ViewportSender {
    fn drop(&mut self) {
        let (slot, ready) = &*self.0;
        slot.lock().unwrap().stopped = true;
        ready.notify_one();
    }
}

#[cfg(test)]
mod tests;
