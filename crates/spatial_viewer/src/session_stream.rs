//! Long-lived catalog sessions, fenced updates, and asynchronous viewport reports.
//!
//! A page too large to lay out within a frame is laid out on a background
//! thread ([`PendingPage`]). Until it is done the stream is not read and
//! nothing that came with the page is applied, so the page, its view, panel
//! and arrangement all change in one frame, in the order the server sent them.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

use bevy::{
    ecs::system::SystemParam,
    prelude::*,
    window::PrimaryWindow,
    winit::{EventLoopProxy, EventLoopProxyWrapper, UpdateMode, WinitSettings, WinitUserEvent},
};
use crossbeam_channel::{bounded, Receiver, Sender, TryRecvError};
use spatial_api::{
    ActionJobState, CatalogStreamEvent, ControlPanel, ControlValues, HealthResponse,
    ProjectionPage, ProjectionPoint, ProjectionRequest, SessionSubmitReply, SourceApprovalDecision,
    SourceApprovalSubmit, SourceEntry, SpatialApiClient, TaskControlRequest, TaskSummary,
    TrajectoryPath, UrlCatalog, ViewKeyInput, ViewportRequest, ViewportTrigger,
    CAPABILITY_ACTIVITY_EVENTS, CAPABILITY_AXIS_POLE_LABELS, CAPABILITY_DELTA_STREAM,
    CAPABILITY_DYNAMIC_SOURCES_V1, CAPABILITY_GPU_YIELD_ACK, CAPABILITY_ITEM_ACTIONS_V1,
    CAPABILITY_MEDIA_REV, CAPABILITY_PANEL_V2, CAPABILITY_POINT_KEYS,
    CAPABILITY_REACTIVE_SESSIONS_V1, CAPABILITY_RESOURCE_SCHEDULER_V1, CAPABILITY_ROOTLESS,
    CAPABILITY_SESSION_LOAD_CONTROL, CAPABILITY_SESSION_SETTLEMENT, CAPABILITY_SESSION_VIEWPORT,
    CAPABILITY_SUBMIT_SEQ, CAPABILITY_TASK_QUEUE, CAPABILITY_THEME_SPEC, CAPABILITY_TRAJECTORIES,
    CAPABILITY_VIEWER_PLUGINS_V1, CAPABILITY_VIEW_KEY,
};
use spatial_viewer_ui::{
    Action, BillboardControls, BillboardStats, ContextMenu, ContextMenuItem, ContextMenuModel,
    ContextMenuSection, ControlInput, ControlPanelState, NavigationSettings, NavigationTargets,
    PauseMenuState, PendingSubmit, ScoreHudState, SessionHudState, SourcesForm, ViewSettings,
    ViewerNotices,
};

use crate::{
    arrangement_store::{ArrangementStore, LegacyControlIds, LegacyViewSources},
    axis_gizmo::AxisGizmoLabels,
    background_work::CancelToken,
    base_atlas::{BaseAtlasRenderBridge, BaseBillboardAtlas},
    base_tile_loader::BaseTileLoader,
    catalog_load::{
        apply_projection_to_scene, delta_preserves_layout, place_player,
        report_unknown_initial_controls, stabilize_streamed_projection_positions, CatalogLoadTask,
        CatalogMenuState, CoordinateValues, LoadedCatalog, PreparedProjection,
        ProjectionMetadataSlots, SceneReloadAssets, SceneReloadQueries, StablePositions,
        StreamPointIdentity,
    },
    discovery_previews::DiscoveryPreviewLoader,
    download_folder::probed_media,
    drop_in_background,
    fit_view::{manual_camera_input, CameraFlight},
    folders::{FolderLayoutInput, FolderViewState, PointKeys},
    image_loading::ImageLoadingState,
    indexed_projection::{DeltaReport, ProjectionIndex},
    item_actions::ItemActions,
    legacy_axes::{legacy_url_axis_suffix, AxesSettled, LegacyAxesLookup},
    media_probe::{MediaProbes, ProbedMedia},
    mid_tile_loader::MidTileLoader,
    plugins_client::PluginsClient,
    point_cloud::{PointCloud, ViewBounds},
    sources_store::{legacy_url_catalogs, local_roots, save_last_sources},
    trajectories::TrajectoryPaths,
    ExplorerScene, FlyCamera,
};

const CAPABILITIES: [&str; 22] = [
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
    spatial_api::CAPABILITY_SEMANTIC_DISCOVERY,
    CAPABILITY_ITEM_ACTIONS_V1,
    CAPABILITY_MEDIA_REV,
    CAPABILITY_TASK_QUEUE,
    CAPABILITY_VIEWER_PLUGINS_V1,
    CAPABILITY_RESOURCE_SCHEDULER_V1,
    CAPABILITY_REACTIVE_SESSIONS_V1,
];
/// The layout whose axes older viewers saved by number.
const DIMENSIONS_LAYOUT_ID: &str = "dimensions";
const RECONNECT_DELAYS_MS: [u64; 5] = [250, 500, 1000, 2000, 5000];
const MOVE_INTERVAL: Duration = Duration::from_millis(250);
const PROJECTION_REBUILD_INTERVAL: Duration = Duration::from_millis(250);
/// Pages of up to this many points are laid out in the frame they arrive in,
/// which takes less time than waiting a frame for a background thread.
const INLINE_PAGE_POINTS: usize = 500;
const DWELL_INTERVAL: Duration = Duration::from_millis(400);
/// Shortest time between frames while the GPU is yielded.
const YIELD_FRAME_INTERVAL: Duration = Duration::from_millis(33);
/// Time between frames while the GPU is yielded and nothing happens.
const YIELD_IDLE_FRAME_INTERVAL: Duration = Duration::from_millis(500);
/// Periodic stationary dwell heartbeat for reactive sessions so the host's
/// `DwellGate` observes rising `dwell_ms` up to its configurable threshold.
const REACTIVE_DWELL_HEARTBEAT: Duration = Duration::from_millis(500);
const REACTIVE_DWELL_MAX: Duration = Duration::from_millis(10_500);
/// Minimum committed-VRAM change (bytes) that triggers an immediate load update.
const VRAM_REPORT_DELTA_BYTES: u64 = 16 * 1024 * 1024;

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

/// One step from the page on show to the next one.
enum PageStep {
    Snapshot {
        projection: Box<ProjectionPage>,
        /// It opens a session or a coordinate revision, so its points do not
        /// keep the places they had.
        new_coordinates: bool,
    },
    Delta(PointDelta),
}

/// The points a session shows and what goes with them. The parts are shared
/// so a background thread can work the next page out from them while they
/// stay as they are.
struct SessionPage {
    session: Option<String>,
    projection: Arc<ProjectionPage>,
    index: Arc<ProjectionIndex>,
    stable_positions: Arc<StablePositions>,
}

impl SessionPage {
    /// Takes `steps` in the order the stream sent them. Returns whether the
    /// scene has to be laid out again.
    fn advance(&mut self, steps: Vec<PageStep>) -> bool {
        let mut lay_out = false;
        for step in steps {
            match step {
                PageStep::Snapshot {
                    mut projection,
                    new_coordinates,
                } => {
                    if new_coordinates {
                        self.stable_positions = Arc::default();
                    }
                    let identities: HashSet<_> = projection
                        .points
                        .iter()
                        .map(StreamPointIdentity::of)
                        .collect();
                    let stable_positions = Arc::make_mut(&mut self.stable_positions);
                    stable_positions.retain(|key, _| identities.contains(key));
                    stabilize_streamed_projection_positions(&mut projection, stable_positions);
                    self.index = Arc::new(ProjectionIndex::build(&projection.points));
                    self.projection = Arc::new(*projection);
                    lay_out = true;
                }
                PageStep::Delta(delta) => {
                    lay_out |= delta
                        .apply(
                            Arc::make_mut(&mut self.projection),
                            Arc::make_mut(&mut self.index),
                            Arc::make_mut(&mut self.stable_positions),
                        )
                        .needs_scene_update();
                }
            }
        }
        lay_out
    }
}

/// A page laid out for the scene.
struct LaidOutPage {
    prepared: PreparedProjection,
    point_keys: PointKeys,
    media: HashMap<Arc<str>, ProbedMedia>,
    /// What it was laid out under.
    forecast: FolderLayoutInput,
}

impl LaidOutPage {
    fn new(
        projection: Arc<ProjectionPage>,
        session: Option<&str>,
        forecast: FolderLayoutInput,
    ) -> Self {
        let point_keys = PointKeys::new(&projection, true);
        let media = probed_media(&projection.points, session);
        let prepared = PreparedProjection::new(
            LoadedCatalog {
                panel: None,
                projection: Arc::unwrap_or_clone(projection),
                complete: true,
                roots: None,
            },
            &forecast,
        );
        Self {
            prepared,
            point_keys,
            media,
            forecast,
        }
    }
}

/// The next page, worked out away from the scene.
struct NextPage {
    index: Arc<ProjectionIndex>,
    stable_positions: Arc<StablePositions>,
    points: NextPoints,
}

enum NextPoints {
    LaidOut(Box<LaidOutPage>),
    /// Nothing the scene draws changed.
    SameScene(Arc<ProjectionPage>),
}

impl NextPage {
    fn new(mut page: SessionPage, steps: Vec<PageStep>, forecast: FolderLayoutInput) -> Self {
        let lay_out = page.advance(steps);
        Self {
            index: page.index,
            stable_positions: page.stable_positions,
            points: if lay_out {
                NextPoints::LaidOut(Box::new(LaidOutPage::new(
                    page.projection,
                    page.session.as_deref(),
                    forecast,
                )))
            } else {
                NextPoints::SameScene(page.projection)
            },
        }
    }
}

/// A page being laid out on a background thread. The stream is not read
/// further until it is on show, so pages cannot overtake each other, and
/// what came with it waits to reach the scene in the same frame.
struct PendingPage {
    changes: SessionChanges,
    next: Receiver<NextPage>,
    /// The frame of the points on show meanwhile.
    shown: Option<SessionFrame>,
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
    stable_positions: Arc<StablePositions>,
    /// Where each keyed point of the scene's projection sits, kept in step
    /// with it so a delta costs what it names.
    index: Arc<ProjectionIndex>,
    deferred_deltas: Vec<PointDelta>,
    pending_page: Option<PendingPage>,
    last_projection_rebuild: Option<Duration>,
    /// Job progress the stream reported, for the item actions to take.
    action_states: Vec<ActionStateUpdate>,
    /// Host-requested local-source approvals waiting to enter `EffectEngine`'s
    /// confirmation modal.
    pub(crate) discovery: (u64, spatial_api::DiscoveryOffer, usize),
    source_approval_requests: Vec<PendingSourceApproval>,
    /// The host's newest source list, until the menu has it.
    sources_updated: Option<SourcesUpdate>,
    /// In-flight `POST /sources/approval` background submissions.
    approval_submits: Vec<Receiver<Result<(), String>>>,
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
    pending_submits: VecDeque<PendingSubmit>,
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

/// A host-requested dynamic local source approval awaiting explicit user consent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PendingSourceApproval {
    pub session_id: String,
    pub request_id: String,
    pub plugin_id: String,
    pub plugin_label: String,
    pub canonical_path: String,
    pub recursive: bool,
    pub os_trusted: bool,
}

/// In-place session source list update emitted by `CatalogStreamEvent::SourcesUpdated`.
#[derive(Debug, Clone, PartialEq)]
struct SourcesUpdate {
    sources: Vec<SourceEntry>,
    persist: bool,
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
            stable_positions: Arc::default(),
            index: Arc::default(),
            deferred_deltas: Vec::new(),
            pending_page: None,
            last_projection_rebuild: None,
            action_states: Vec::new(),
            discovery: Default::default(),
            source_approval_requests: Vec::new(),
            sources_updated: None,
            approval_submits: Vec::new(),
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
            pending_submits: VecDeque::new(),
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

    /// Whether the host advertises decoupled discovery endpoints and stream offers.
    pub(crate) fn supports_discovery(&self) -> bool {
        self.capabilities
            .contains(spatial_api::CAPABILITY_SEMANTIC_DISCOVERY)
    }

    /// Whether the host advertises sandboxed viewer plugin modules (`/viewer-plugins`).
    #[cfg(test)]
    pub(crate) fn supports_viewer_plugins(&self) -> bool {
        self.capabilities.contains(CAPABILITY_VIEWER_PLUGINS_V1)
    }

    /// Whether the host implements deterministic multi-resource GPU/RAM scheduling.
    pub(crate) fn supports_resource_scheduler(&self) -> bool {
        self.capabilities.contains(CAPABILITY_RESOURCE_SCHEDULER_V1)
    }

    /// Whether the host implements reactive viewport unprojection and dwell gating.
    pub(crate) fn supports_reactive_sessions(&self) -> bool {
        self.capabilities.contains(CAPABILITY_REACTIVE_SESSIONS_V1)
    }

    pub(crate) fn session_id(&self) -> Option<&str> {
        self.frame.as_ref().map(|frame| frame.id.as_str())
    }

    /// The frame of the points on show. It differs from the newest one the
    /// stream sent while a page is being laid out.
    fn shown_frame(&self) -> Option<&SessionFrame> {
        match &self.pending_page {
            Some(pending) => pending.shown.as_ref(),
            None => self.frame.as_ref(),
        }
    }

    /// The session the points on show came from.
    pub(crate) fn shown_session_id(&self) -> Option<&str> {
        self.shown_frame().map(|frame| frame.id.as_str())
    }

    /// The coordinate revision of the points on show.
    pub(crate) fn coord_revision(&self) -> u64 {
        self.shown_frame().map_or(0, |frame| frame.coord_revision)
    }

    /// Whether a page is being laid out, for the folders as it finds them
    /// when it is done.
    pub(crate) fn page_pending(&self) -> bool {
        self.pending_page.is_some()
    }

    /// Host-requested dynamic local source approvals waiting for explicit user confirmation.
    pub(crate) fn take_source_approval_requests(&mut self) -> Vec<PendingSourceApproval> {
        std::mem::take(&mut self.source_approval_requests)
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

    /// True ONLY when the session actively constrains the GPU budget beyond
    /// the user's UI slider (active GPU yield or a server ceiling below the
    /// slider). False when echoing the slider unchanged so UI slider debounce
    /// and Mid growth reservations are preserved during connected sessions.
    pub(crate) fn gpu_policy_is_constrained(&self, slider_budget: usize) -> bool {
        self.yielding()
            || self
                .safe_ceiling
                .is_some_and(|ceiling| ceiling < slider_budget)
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
        if self.frame.is_none() {
            // What a stopped load left behind is of a session that is over.
            self.pending_page = None;
            self.rejection_ack = 0;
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
                || self.capabilities.contains(CAPABILITY_TASK_QUEUE)
                || self.supports_resource_scheduler()
                || self.supports_reactive_sessions())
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
        self.discovery = Default::default();
        self.source_approval_requests.clear();
        self.abandon_submissions();
        if let Some(viewport) = &self.viewport {
            viewport.clear();
        }
        self.connection_status = Some("Session disconnected".to_owned());
    }

    pub(crate) fn stop_loading(&mut self, client: &SpatialApiClient) {
        // Its points have arrived, and what arrived stays.
        let arrived = self.pending_page.take();
        if self.capabilities.contains(CAPABILITY_SESSION_LOAD_CONTROL) {
            self.cancel_load_request(client);
            self.reset_session();
        }
        self.stop();
        self.pending_page = arrived;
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
        while let Some(submit) = self.pending_submits.pop_front() {
            self.abandon(submit.seq);
        }
    }

    fn abandon(&mut self, seq: u64) {
        self.abandoned_submit = self.abandoned_submit.max(Some(seq));
    }

    fn reset_session(&mut self) {
        self.frame = None;
        self.pending_page = None;
        self.rejection_ack = 0;
        self.clear_activity();
        self.deferred_deltas.clear();
        self.discovery = Default::default();
        self.source_approval_requests.clear();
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
            .is_none_or(|accepted| accepted.epoch != frame.epoch)
        {
            if let Some(submission) = self.submission.take() {
                self.abandon(submission.seq);
            }
            self.discovery = Default::default();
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

    fn update_yield_ack(
        &mut self,
        loading: &ImageLoadingState,
        base_atlas: Option<&BaseBillboardAtlas>,
        base_bridge: Option<&BaseAtlasRenderBridge>,
        base_loader: Option<&BaseTileLoader>,
        mid_loader: Option<&MidTileLoader>,
        discover: Option<&DiscoveryPreviewLoader>,
    ) {
        let yielding = self.yielding();
        let base_idle = base_loader.is_none_or(BaseTileLoader::workers_idle);
        let mid_idle = mid_loader.is_none_or(MidTileLoader::workers_idle);
        let budget_bytes = loading.total_texture_budget_bytes();
        let atlas_vram = base_atlas.map_or(0, BaseBillboardAtlas::allocated_vram_bytes);
        let retiring_vram = base_bridge.map_or(0, BaseAtlasRenderBridge::retiring_vram_bytes);
        let staging_vram = base_bridge.map_or(0, BaseAtlasRenderBridge::staging_ring_bytes);
        let committed_vram = loading
            .committed_texture_bytes()
            .saturating_add(atlas_vram)
            .saturating_add(retiring_vram)
            .saturating_add(staging_vram);
        // The textures Discover keeps, on popped-out cards and in its open
        // panel, only count in the reported figure. Waiting for those would
        // hold the plugin back for as long as they are shown.
        let gpu_released = base_bridge.is_none_or(|bridge| !bridge.has_pending_gpu_release())
            && discover.is_none_or(|loader| !loader.is_releasing());
        let vram_within_target = committed_vram <= budget_bytes && gpu_released;
        self.yielded =
            yielding && loading.yield_complete() && base_idle && mid_idle && vram_within_target;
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
        // A page being laid out may still report the submit as applied, which
        // has to settle it first.
        if self.pending_page.is_none() {
            if let Some(seq) = self.abandoned_submit.take() {
                controls.abandon_submit(seq);
            }
        }
        self.poll_refresh(scene);
        if self.stopped {
            while let Some(submit) = controls.take_pending_submit() {
                controls.abandon_submit(submit.seq);
            }
        } else {
            controls.drain_pending_submits(&mut self.pending_submits);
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
        let Some(submit) = self.pending_submits.pop_front() else {
            return;
        };
        let seq = submit.seq;
        let sequenced = self.capabilities.contains(CAPABILITY_SUBMIT_SEQ);
        let request = source
            .clone()
            .with_session(&frame.id, frame.epoch)
            .with_controls(submit.values, submit.activated)
            .with_control_patch(submit.patch)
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

    /// Whether the server's initial load settled, rather than being stopped or
    /// failing before the session showed anything.
    fn load_settled(&self) -> bool {
        self.load_complete && !self.stopped && self.frame.is_some()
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
                    projection,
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
                    let new_coordinates = self
                        .frame
                        .as_ref()
                        .is_none_or(|frame| frame.coord_revision != coord_revision);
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
                    self.deferred_deltas.clear();
                    changes.metadata.clear();
                    changes.steps.push(PageStep::Snapshot {
                        projection,
                        new_coordinates,
                    });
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
                    if !changes.steps.is_empty() {
                        changes.steps.push(PageStep::Delta(delta));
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
                                Arc::make_mut(&mut scene.projection),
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
                CatalogStreamEvent::DiscoveryOffer {
                    session_id,
                    stream_epoch,
                    revision,
                    offer,
                    pending_count,
                } if self
                    .frame
                    .as_ref()
                    .is_some_and(|f| f.matches(&session_id, stream_epoch))
                    && revision > self.discovery.0 =>
                {
                    self.discovery = (revision, offer, pending_count);
                }
                CatalogStreamEvent::SourcesUpdated {
                    session_id,
                    sources,
                    roots,
                    persist,
                    ..
                } if self
                    .frame
                    .as_ref()
                    .is_some_and(|frame| frame.id == session_id) =>
                {
                    // Update the active request in place without restarting the session.
                    if let Some(request) = self.source_request.as_mut() {
                        request.sources = sources.clone();
                        request.roots = roots;
                    }
                    self.sources_updated = Some(SourcesUpdate { sources, persist });
                }
                CatalogStreamEvent::SourceApprovalRequest {
                    session_id,
                    request_id,
                    plugin_id,
                    plugin_label,
                    canonical_path,
                    recursive,
                    os_trusted,
                } if !session_id.trim().is_empty()
                    && !request_id.trim().is_empty()
                    && self
                        .frame
                        .as_ref()
                        .is_some_and(|frame| frame.id == session_id) =>
                {
                    self.source_approval_requests.push(PendingSourceApproval {
                        session_id,
                        request_id,
                        plugin_id,
                        plugin_label,
                        canonical_path,
                        recursive,
                        os_trusted,
                    });
                }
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
            let deltas = self.deferred_deltas.drain(..);
            changes.steps.extend(deltas.map(PageStep::Delta));
        }
        if changes.clear_scene && changes.steps.is_empty() {
            changes.steps.push(PageStep::Snapshot {
                projection: Box::default(),
                new_coordinates: true,
            });
        }
        changes
    }

    /// Everything that reaches the scene this frame: what the stream sent,
    /// or a page that finished laying out with what came with it. `None`
    /// while a page is being laid out.
    fn next_changes(
        &mut self,
        scene: &mut ExplorerScene,
        state: &SessionSceneState,
        metadata_slots: Option<&ProjectionMetadataSlots>,
        now: Duration,
    ) -> Option<SessionChanges> {
        if let Some(pending) = &self.pending_page {
            let next = match pending.next.try_recv() {
                Ok(next) => next,
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => panic!("laying out a page panicked"),
            };
            let mut changes = self.pending_page.take()?.changes;
            self.take_page(next, scene, &mut changes);
            return Some(changes);
        }
        let shown = self.frame.clone();
        let mut changes = self.receive_updates(scene, metadata_slots, now);
        self.note_view(&mut changes, scene, state);
        if changes.steps.is_empty() {
            return Some(changes);
        }
        let steps = std::mem::take(&mut changes.steps);
        let points: usize = scene.projection.points.len().max(
            steps
                .iter()
                .map(|step| match step {
                    PageStep::Snapshot { projection, .. } => projection.points.len(),
                    PageStep::Delta(delta) => delta.upserts.len(),
                })
                .sum(),
        );
        let forecast = changes.forecast_layout(scene, state);
        let page = SessionPage {
            session: self.session_id().map(str::to_owned),
            projection: scene.projection.clone(),
            index: self.index.clone(),
            stable_positions: self.stable_positions.clone(),
        };
        if points <= INLINE_PAGE_POINTS {
            // Held by `page` alone, these change in place instead of in a
            // copy, and `take_page` puts them back right below. The points a
            // snapshot replaces are still read after that, so they stay.
            self.index = Arc::default();
            self.stable_positions = Arc::default();
            if let Some(PageStep::Delta(_)) = steps.first() {
                scene.projection = Arc::default();
            }
        }
        if changes.clear_scene || points <= INLINE_PAGE_POINTS {
            let next = NextPage::new(page, steps, forecast);
            self.take_page(next, scene, &mut changes);
            return Some(changes);
        }
        let (send, next) = bounded(1);
        let proxy = self.proxy.clone();
        std::thread::spawn(move || {
            let _ = send.send(NextPage::new(page, steps, forecast));
            wake(&proxy);
        });
        self.pending_page = Some(PendingPage {
            changes,
            next,
            shown,
        });
        None
    }

    fn take_page(
        &mut self,
        next: NextPage,
        scene: &mut ExplorerScene,
        changes: &mut SessionChanges,
    ) {
        drop_in_background((
            std::mem::replace(&mut self.index, next.index),
            std::mem::replace(&mut self.stable_positions, next.stable_positions),
        ));
        match next.points {
            NextPoints::LaidOut(page) => changes.page = Some(page),
            NextPoints::SameScene(projection) => {
                drop_in_background(std::mem::replace(&mut scene.projection, projection));
            }
        }
    }

    /// Works out which view `changes` shows and whether the camera and the
    /// folders start over in it.
    fn note_view(
        &self,
        changes: &mut SessionChanges,
        scene: &ExplorerScene,
        state: &SessionSceneState,
    ) {
        // Every accepted snapshot names its view, so a layout switch inside
        // one session opens that layout's arrangement, and one reached again
        // after a reconnect or a host restart finds the same one.
        let layout_changed = changes
            .view_key
            .as_ref()
            .is_some_and(|view| self.shown_layout.as_deref() != Some(view.layout_id.as_str()));
        let snapshot = changes.steps.iter().rev().find_map(|step| match step {
            PageStep::Snapshot { projection, .. } => Some(projection),
            PageStep::Delta(_) => None,
        });
        let axes_changed = changes.snapshot
            && snapshot.is_some_and(|projection| {
                projection.axis_labels != scene.projection.axis_labels
                    || projection.axis_pole_labels != scene.projection.axis_pole_labels
            });
        changes.reset_placement = changes.new_session || layout_changed || axes_changed;
        // A server that sends no view key names the view once, as the
        // session opens.
        if !changes.snapshot || (changes.view_key.is_none() && !changes.new_session) {
            return;
        }
        let Some(source) = &self.source_request else {
            return;
        };
        let (roots, url_catalogs) = if source.sources.is_empty() {
            (source.roots.clone(), source.url_catalogs.clone())
        } else {
            (
                local_roots(&source.sources),
                legacy_url_catalogs(&source.sources),
            )
        };
        let key = ArrangementStore::session_view_key(
            changes.view_key.as_ref(),
            &roots,
            &url_catalogs,
            &source.control_values,
        );
        if changes.clear_scene || state.arrangements.current_view() != Some(key.as_str()) {
            changes.opens_view = Some(OpenedView {
                key,
                roots,
                url_catalogs,
                values: source.control_values.clone(),
            });
        }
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
        let report = delta.apply(
            projection,
            Arc::make_mut(&mut self.index),
            Arc::make_mut(&mut self.stable_positions),
        );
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
        delta_preserves_layout(
            &self.upserts,
            &self.removals,
            projection,
            slots,
            stable_positions,
        )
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

/// A view a snapshot opens, and what older keys for it are made of.
struct OpenedView {
    key: String,
    roots: Vec<String>,
    url_catalogs: Vec<UrlCatalog>,
    values: ControlValues,
}

#[derive(Default)]
struct SessionChanges {
    /// What turns the page on show into the next one, until it is laid out.
    steps: Vec<PageStep>,
    /// The next page, laid out.
    page: Option<Box<LaidOutPage>>,
    opens_view: Option<OpenedView>,
    /// The camera and the folders start over.
    reset_placement: bool,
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
    /// What the next page will be laid out under when it reaches the scene,
    /// unless the user moves something by then. A page laid out under
    /// anything else is laid out again there.
    fn forecast_layout(
        &self,
        scene: &ExplorerScene,
        state: &SessionSceneState,
    ) -> FolderLayoutInput {
        let mut folder_view = FolderViewState::clone(&state.folder_view);
        if self.clear_scene || self.reset_placement {
            folder_view.reset_to_first_open();
        }
        let mut input = folder_view.layout_input(
            scene.billboard_world_size,
            &scene.folders,
            &state.catalog.arrangement(),
        );
        if let Some(view) = &self.opens_view {
            input.arrangement.contents = state.arrangements.saved_contents(&view.key, input.origin);
        } else if self.clear_scene {
            input.arrangement.contents = Default::default();
        }
        input
    }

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
    probes: Option<ResMut<'w, MediaProbes>>,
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
    let mut next = session.next_changes(
        scene.bypass_change_detection(),
        &state,
        queries.metadata_slots.as_deref(),
        now,
    );
    // These do not wait for the page they came with: the user can load again
    // before it is laid out, which drops it.
    if let Some(update) = session.sources_updated.take() {
        menu.start_menu.sources = update.sources.clone();
        if update.persist && std::env::var_os("SPATIAL_VIEWER_PERF_CONFIG").is_none() {
            if let Err(error) = save_last_sources(&update.sources) {
                eprintln!("Failed to remember updated sources: {error}");
            }
        }
    }
    // The page on show already has these, and a folder change laid out from it
    // before the next page lands would count them a second time.
    let on_show = match &mut next {
        Some(changes) => changes.page.is_none().then_some(changes),
        None => session.pending_page.as_mut().map(|page| &mut page.changes),
    };
    if let Some(changes) = on_show.filter(|changes| !changes.metadata.is_empty()) {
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
            std::mem::take(&mut changes.metadata),
            strength,
        );
        if std::mem::take(&mut changes.scores_changed) {
            scene.folder_generation += 1;
        }
    }
    let Some(mut changes) = next else {
        return;
    };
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
        changes.panel.get_or_insert_with(ControlPanel::default);
        changes.trajectories.get_or_insert_with(Vec::new);
        state.trajectories.reset();
        state.flight.cancel();
    }
    let panel_or_load_changed = changes.panel.is_some() || changes.flush_projection;
    if let Some(notice) = session.take_notice() {
        state.notices.post(notice);
    }
    if let Some(view) = &changes.view_key {
        session.shown_layout = Some(view.layout_id.clone());
    }
    let reset_placement = changes.reset_placement;
    if let Some(view) = changes.opens_view.take() {
        let legacy = LegacyViewSources {
            roots: view.roots,
            url_catalogs: view.url_catalogs,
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
            values: view.values,
        };
        let axes_view = view.key.clone();
        state.arrangements.switch_view_migrating(
            view.key,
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
        // A view with numbered axes may still have an older arrangement a
        // plugin can name the facets of.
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
        if changes.page.is_none() && !scene.projection.points.is_empty() {
            let forecast = changes.forecast_layout(&scene, &state);
            changes.page = Some(Box::new(LaidOutPage::new(
                scene.projection.clone(),
                session.session_id(),
                forecast,
            )));
        }
    }

    if let Some(trajectories) = changes.trajectories {
        state.trajectories.set_paths(trajectories);
    }
    if let Some(page) = changes.page {
        // A relayout in flight holds the old projection. This layout already
        // uses the latest folder state, so the old result can be discarded.
        state.catalog.stop();
        let mut arrangement = state.catalog.arrangement();
        drop_in_background(arrangement.set_point_keys(page.point_keys));
        let input = state.folder_view.layout_input(
            scene.billboard_world_size,
            &scene.folders,
            &arrangement,
        );
        drop(arrangement);
        session.last_projection_rebuild = Some(now);
        let mut prepared = page.prepared.settle(&page.forecast, &input);
        prepared.panel = changes.panel.take();
        let player_placement = menu.initial_player_placement.for_projection(
            !prepared.projection.points.is_empty(),
            session.load_complete,
            queries.camera.single().ok(),
            navigation.base_speed,
        );
        let reset = changes.clear_scene;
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
            &mut assets,
            &mut queries,
            prepared,
            reset,
            was_empty,
            player_placement,
        );
        if let Some(probes) = state.probes.as_deref_mut() {
            probes.set_media(scene.client.clone(), page.media);
            probes.scene_generation = Some(scene.folder_generation);
        }
        if let Some(placed) = placed {
            menu.initial_player_placement.placed = Some(placed);
        }
    } else if let Some(placement) = menu.initial_player_placement.for_projection(
        !scene.projection.points.is_empty(),
        session.load_complete,
        queries.camera.single().ok(),
        navigation.base_speed,
    ) {
        menu.initial_player_placement.placed =
            place_player(&scene, &mut navigation, &mut queries, placement);
    }
    controls.projected_total = scene.projection.total;
    if let Some(panel) = changes.panel {
        controls.apply_panel(panel, scene.projection.points.len(), scene.projection.total);
    }
    if panel_or_load_changed && session.load_settled() {
        report_unknown_initial_controls(&mut controls);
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_session_gpu_policy(
    session: Option<ResMut<SessionStreamTask>>,
    input: ControlInput,
    pause: Res<PauseMenuState>,
    controls: Res<BillboardControls>,
    hud: Option<Res<SessionHudState>>,
    mut loading: ResMut<ImageLoadingState>,
    mut base_loader: Option<ResMut<BaseTileLoader>>,
    mut mid_loader: Option<ResMut<MidTileLoader>>,
    mut base_bridge: Option<ResMut<crate::base_atlas::BaseAtlasRenderBridge>>,
    mut tiers: ResMut<crate::tier_classifier::BillboardTierStore>,
    base_atlas: Option<Res<crate::base_atlas::BaseBillboardAtlas>>,
    scene: Option<Res<ExplorerScene>>,
    video_times: crate::video_controls::OptionalVideoStillTimes,
) {
    let Some(mut session) = session else {
        return;
    };
    if !pause.paused && input.just_pressed(Action::ToggleGpuYield) {
        session.manual_yield = !session.manual_yield;
    }
    session.lend_gpu_to_plugins = hud.as_deref().is_some_and(|hud| hud.lend_gpu_to_plugins);
    let slider_budget = controls.texture_budget_bytes();
    let (budget, yielding) = session.gpu_policy(slider_budget);
    let constrained = session.gpu_policy_is_constrained(slider_budget);
    let was_paused = loading.uploads_paused();
    loading.set_session_gpu_policy_constrained(budget, yielding, constrained);
    let is_paused = loading.uploads_paused();
    if is_paused {
        if let Some(bridge) = base_bridge.as_deref_mut() {
            // Release any retained atlas staging ring immediately on GPU yield
            // (including same-budget manual or server yields where
            // `enforce_total_budget` sees no budget decrease).
            if (!was_paused || bridge.staging_ring_bytes() > 0)
                && !bridge.has_pending_staging_release()
            {
                bridge.queue_staging_release();
            }
        }
    }
    if is_paused && !was_paused {
        if let Some(loader) = base_loader.as_deref_mut() {
            loader.cancel_workers_keep_pending(&mut tiers);
        } else {
            tiers.clear_base_workers();
        }
        if let Some(loader) = mid_loader.as_deref_mut() {
            loader.cancel_workers_keep_pending(&mut tiers);
        } else {
            tiers.clear_mid_workers();
        }
    } else if !is_paused && was_paused {
        if let (Some(atlas), Some(scene)) = (base_atlas.as_deref(), scene.as_deref()) {
            if let Some(loader) = base_loader.as_deref_mut() {
                let _ = loader.requeue_missing(
                    &scene.image_points,
                    Some(&video_times),
                    atlas,
                    &mut tiers,
                );
            }
            if let Some(loader) = mid_loader.as_deref_mut() {
                loader.requeue_missing(&scene.image_points, Some(&video_times), atlas, &mut tiers);
            }
        }
    }
}

/// Menu command emitted by the dedicated host dynamic-source approval modal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceApprovalMenuCommand {
    Answer {
        id: u64,
        decision: SourceApprovalDecision,
    },
}

/// Tracks which dynamic local-source approval modal is currently open.
#[derive(Resource, Default)]
pub(crate) struct SourceApprovalPromptState {
    asked: Option<u64>,
}

fn source_approval_menu_model(
    pending: &crate::effects::PendingConfirmation,
) -> ContextMenuModel<SourceApprovalMenuCommand> {
    let id = pending.id;
    ContextMenuModel {
        title: pending.title().to_owned(),
        sections: vec![
            ContextMenuSection {
                heading: None,
                items: pending
                    .prompt_lines()
                    .into_iter()
                    .map(|line| ContextMenuItem::Info {
                        label: line,
                        value: String::new(),
                    })
                    .collect(),
            },
            ContextMenuSection {
                heading: None,
                items: vec![
                    ContextMenuItem::Action {
                        label: "Allow once".to_owned(),
                        command: SourceApprovalMenuCommand::Answer {
                            id,
                            decision: SourceApprovalDecision::AllowOnce,
                        },
                    },
                    ContextMenuItem::Action {
                        label: "Always allow".to_owned(),
                        command: SourceApprovalMenuCommand::Answer {
                            id,
                            decision: SourceApprovalDecision::AllowAlways,
                        },
                    },
                    ContextMenuItem::Action {
                        label: "Deny".to_owned(),
                        command: SourceApprovalMenuCommand::Answer {
                            id,
                            decision: SourceApprovalDecision::Deny,
                        },
                    },
                ],
            },
        ],
    }
}

/// Routes host `SourceApprovalRequest` events into a dedicated user
/// confirmation modal (independent of `item_actions_v1` support, never
/// auto-approving, and failing closed with `Deny` if the modal UI is
/// unavailable) and submits user decisions to `POST /sources/approval` on a
/// background thread.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_source_approvals(
    session: Option<ResMut<SessionStreamTask>>,
    scene: Res<ExplorerScene>,
    mut item_actions: Option<ResMut<ItemActions>>,
    mut prompt_state: Option<ResMut<SourceApprovalPromptState>>,
    mut approval_menu: Option<ResMut<ContextMenu<SourceApprovalMenuCommand>>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut notices: Option<ResMut<ViewerNotices>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    let Some(mut session) = session else {
        return;
    };

    // Poll in-flight POST /sources/approval responses.
    let mut still_running = Vec::with_capacity(session.approval_submits.len());
    for rx in session.approval_submits.drain(..) {
        match rx.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                if let Some(notices) = notices.as_deref_mut() {
                    notices.post(format!("Source approval failed: {error}"));
                }
            }
            Err(TryRecvError::Empty) => still_running.push(rx),
            Err(TryRecvError::Disconnected) => {}
        }
    }
    session.approval_submits = still_running;

    let Some(actions) = item_actions.as_deref_mut() else {
        // Without an effect engine or confirmation UI, fail closed so the host
        // never hangs waiting for an unshowable approval modal.
        let pending = session.take_source_approval_requests();
        if !pending.is_empty() {
            let client = PluginsClient::new(scene.client.clone());
            for req in pending {
                if req.session_id.trim().is_empty() || req.request_id.trim().is_empty() {
                    continue;
                }
                let rx = client.spawn_submit_source_approval(
                    SourceApprovalSubmit {
                        session_id: req.session_id,
                        request_id: req.request_id,
                        decision: SourceApprovalDecision::Deny,
                    },
                    proxy.as_deref(),
                );
                session.approval_submits.push(rx);
            }
        }
        return;
    };

    // Drop stale approval modals and unresolved submits if the session closed or changed.
    let active_session_id = session.connected.then(|| session.session_id()).flatten();
    actions
        .engine
        .clear_source_approvals_for_session(active_session_id);

    // Queue newly arrived host approval requests into the explicit user modal
    // (malformed paths fail closed directly into `resolved_source_approvals`).
    for req in session.take_source_approval_requests() {
        let _ = actions.engine.queue_source_approval(
            req.session_id,
            req.request_id,
            req.plugin_id,
            req.plugin_label,
            req.canonical_path,
            req.recursive,
            req.os_trusted,
        );
    }

    // Present pending source approvals through the dedicated confirmation modal
    // independently of `item_actions_v1` support, or fail closed if no UI exists.
    if let (Some(prompt), Some(menu)) = (prompt_state.as_deref_mut(), approval_menu.as_deref_mut())
    {
        for command in menu.take_activated() {
            let SourceApprovalMenuCommand::Answer { id, decision } = command;
            actions.engine.answer_source_approval(id, decision);
            if prompt.asked == Some(id) {
                prompt.asked = None;
            }
        }
        if let Some(shown) = prompt.asked {
            if !actions.engine.has_pending_source_approval(shown) {
                menu.close();
                prompt.asked = None;
            } else if !menu.is_open() {
                // Dismissing the approval modal without choosing fails closed as Deny.
                actions
                    .engine
                    .answer_source_approval(shown, SourceApprovalDecision::Deny);
                prompt.asked = None;
            }
        }
        if prompt.asked.is_none() && !menu.is_open() {
            if let Some(pending) = actions.engine.next_source_approval() {
                let anchor = windows
                    .single()
                    .ok()
                    .map(|win| {
                        Vec2::new(
                            (win.width() * 0.5 - 150.0).max(24.0),
                            (win.height() * 0.32).max(24.0),
                        )
                    })
                    .unwrap_or_else(|| Vec2::new(320.0, 200.0));
                prompt.asked = Some(pending.id);
                menu.open(anchor, source_approval_menu_model(pending));
            }
        }
    } else {
        // Confirmation UI is unavailable: fail closed immediately so the host never hangs.
        actions.engine.deny_all_pending_source_approvals();
    }

    // Submit any user-answered or fail-closed approval decisions to POST /sources/approval.
    let resolved = actions.engine.drain_source_approvals();
    if !resolved.is_empty() {
        let client = PluginsClient::new(scene.client.clone());
        for submit in resolved {
            let rx = client.spawn_submit_source_approval(submit, proxy.as_deref());
            session.approval_submits.push(rx);
        }
    }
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
    committed_vram_bytes: u64,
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

    fn dwell_ms(&self, now: Duration) -> u32 {
        self.still_since
            .map(|since| {
                now.saturating_sub(since)
                    .as_millis()
                    .min(u128::from(u32::MAX)) as u32
            })
            .unwrap_or(0)
    }

    fn dwell_due(&self, now: Duration) -> bool {
        !self.dwell_reported
            && self
                .still_since
                .is_some_and(|since| now - since >= DWELL_INTERVAL)
    }

    /// Periodic dwell heartbeat while stationary so reactive plugins with longer
    /// `dwell_ms` thresholds (default 1500 ms, up to 10 s) receive progress updates.
    fn reactive_dwell_due(&self, now: Duration) -> bool {
        let Some(since) = self.still_since else {
            return false;
        };
        let elapsed = now.saturating_sub(since);
        elapsed >= DWELL_INTERVAL
            && elapsed <= REACTIVE_DWELL_MAX
            && self
                .last_sent
                .is_none_or(|sent| now.saturating_sub(sent) >= REACTIVE_DWELL_HEARTBEAT)
    }

    fn movement_due(&self, now: Duration) -> bool {
        self.last_sent
            .is_none_or(|sent| now - sent >= MOVE_INTERVAL)
    }
}

pub(crate) fn cube_to_world(cube: [f32; 3], scene: &ExplorerScene) -> Vec3 {
    Vec3::from_array(cube) * scene.billboard_world_size + scene.folders.origin
}

fn finite_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[allow(clippy::too_many_arguments)]
fn viewport_request(
    report: ReportedState,
    scene: &ExplorerScene,
    camera: &Transform,
    velocity: Vec3,
    request_around_camera: bool,
    dwell_ms: u32,
    trigger: Option<ViewportTrigger>,
    auto_reactive: bool,
) -> ViewportRequest {
    let cube_size = scene.billboard_world_size.max(f32::EPSILON);
    let position_cube = finite_vec3(
        (camera.translation - scene.folders.origin) / cube_size,
        Vec3::ZERO,
    );
    let forward = finite_vec3(
        camera
            .rotation
            .mul_vec3(Vec3::NEG_Z)
            .normalize_or(Vec3::NEG_Z),
        Vec3::NEG_Z,
    );
    let speed = {
        let s = velocity.length() / cube_size;
        if s.is_finite() {
            s
        } else {
            0.0
        }
    };
    let nearest = scene
        .projection
        .points
        .iter()
        .filter_map(|point| {
            let key = point.point_key.as_ref()?;
            let dist_sq = Vec3::from_array(point.position).distance_squared(position_cube);
            dist_sq.is_finite().then_some((key, dist_sq))
        })
        .min_by(|(left_key, left), (right_key, right)| {
            left.total_cmp(right).then_with(|| left_key.cmp(right_key))
        });
    let (nearest_point_key, nearest_distance_cube) = match nearest {
        Some((key, dist_sq)) => (Some(key.clone()), Some(dist_sq.sqrt())),
        None => (None, None),
    };
    let (slot_hint, slot_fraction) = match scene.folders.slot_at(position_cube) {
        Some((slot, frac)) => (Some(slot), Some(frac)),
        None => (None, None),
    };
    ViewportRequest {
        session_id: report.frame.id,
        stream_epoch: report.frame.epoch,
        coord_revision: report.frame.coord_revision,
        position_cube: position_cube.to_array(),
        forward: forward.to_array(),
        speed,
        active: report.active,
        request_around_camera,
        nearest_point_key,
        yield_ack_seq: report.ack,
        rejection_ack: report.rejection_ack,
        yielded: report.yielded,
        effective_budget_bytes: report.budget as u64,
        decode_backlog: report.decode_backlog,
        lend_gpu: report.lend_gpu,
        committed_vram_bytes: Some(report.committed_vram_bytes),
        dwell_ms,
        trigger,
        auto_reactive,
        slot_hint,
        slot_fraction,
        nearest_distance_cube,
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(crate) struct SessionAtlasTelemetry<'w> {
    tiers: Option<Res<'w, crate::tier_classifier::BillboardTierStore>>,
    base_atlas: Option<Res<'w, BaseBillboardAtlas>>,
    base_bridge: Option<Res<'w, BaseAtlasRenderBridge>>,
    base_loader: Option<Res<'w, BaseTileLoader>>,
    mid_loader: Option<Res<'w, MidTileLoader>>,
    discover: Option<Res<'w, DiscoveryPreviewLoader>>,
}

/// Holds frames to [`YIELD_FRAME_INTERVAL`] while the GPU is yielded. The
/// reactive update mode alone draws a frame for every input event, so moving
/// the mouse brought back the full frame rate. The first frame after an idle
/// moment is not held.
pub(crate) fn pace_yielded_frames(
    session: Option<Res<SessionStreamTask>>,
    mut last_frame: Local<Option<Instant>>,
) {
    if !session.is_some_and(|session| session.yielding()) {
        *last_frame = None;
        return;
    }
    if let Some(last_frame) = *last_frame {
        std::thread::sleep(YIELD_FRAME_INTERVAL.saturating_sub(last_frame.elapsed()));
    }
    *last_frame = Some(Instant::now());
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn report_session_viewport(
    session: Option<ResMut<SessionStreamTask>>,
    time: Res<Time<Real>>,
    scene: Res<ExplorerScene>,
    loading: Res<ImageLoadingState>,
    atlas_telemetry: SessionAtlasTelemetry,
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
    let budget = loading.total_texture_budget_bytes();
    let committed_vram_bytes = loading
        .committed_vram_bytes()
        .saturating_add(
            atlas_telemetry
                .base_atlas
                .as_deref()
                .map_or(0, |atlas| atlas.allocated_vram_bytes() as u64),
        )
        .saturating_add(
            atlas_telemetry
                .base_bridge
                .as_deref()
                .map_or(0, |bridge| bridge.retiring_vram_bytes() as u64),
        )
        .saturating_add(
            atlas_telemetry
                .discover
                .as_deref()
                .map_or(0, |loader| loader.gpu_bytes() as u64),
        );
    let base_backlog = match (
        atlas_telemetry.base_loader.as_deref(),
        atlas_telemetry.base_atlas.as_deref(),
    ) {
        (Some(loader), Some(atlas)) => {
            loader.decode_backlog(atlas, loading.uploads_paused(), budget)
        }
        _ => 0,
    };
    let mid_backlog = match (
        atlas_telemetry.mid_loader.as_deref(),
        atlas_telemetry.base_atlas.as_deref(),
    ) {
        (Some(loader), Some(atlas)) => {
            loader.decode_backlog(atlas, loading.uploads_paused(), budget)
        }
        _ => 0,
    };
    let decode_backlog = loading
        .decode_backlog_with_tiers(atlas_telemetry.tiers.as_deref())
        .saturating_add(base_backlog)
        .saturating_add(mid_backlog);
    let yielding = session.yielding();
    session.update_yield_ack(
        &loading,
        atlas_telemetry.base_atlas.as_deref(),
        atlas_telemetry.base_bridge.as_deref(),
        atlas_telemetry.base_loader.as_deref(),
        atlas_telemetry.mid_loader.as_deref(),
        atlas_telemetry.discover.as_deref(),
    );

    if let Some(settings) = winit.as_mut() {
        let next = if yielding {
            let mode = UpdateMode::reactive(if moving {
                YIELD_FRAME_INTERVAL
            } else {
                YIELD_IDLE_FRAME_INTERVAL
            });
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
    let reactive = session.supports_reactive_sessions();
    let manual = camera_reports && active && input.just_pressed(Action::SessionGenerateHere);
    let dwell = camera_reports && session.cadence.dwell_due(now);
    let reactive_dwell =
        camera_reports && reactive && active && !moving && session.cadence.reactive_dwell_due(now);
    let (Some(frame), Some(viewport)) = (&session.frame, &session.viewport) else {
        return;
    };
    let lending_gpu = session.lend_gpu_to_plugins || session.manual_yield;
    let vram_changed = session.cadence.last_state.as_ref().is_none_or(|last| {
        last.committed_vram_bytes.abs_diff(committed_vram_bytes) >= VRAM_REPORT_DELTA_BYTES
            || (last.committed_vram_bytes == 0) != (committed_vram_bytes == 0)
    });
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
        manual
            || dwell
            || reactive_dwell
            || transitioned
            || (session.supports_resource_scheduler() && vram_changed)
            || (moving && session.cadence.movement_due(now))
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
            || (session.supports_resource_scheduler() && (transitioned || vram_changed))
            || (session.capabilities.contains(CAPABILITY_TASK_QUEUE) && transitioned)
            || (session.capabilities.contains(CAPABILITY_SESSION_SETTLEMENT)
                && ack_due(session.rejection_ack, |last| last.rejection_ack))
    };
    // The camera does not stand in the frame's coordinates while the page
    // that brings them is still being laid out.
    if !send || session.coord_revision() != frame.coord_revision {
        return;
    }
    let report = ReportedState {
        frame: frame.clone(),
        ack: session.yield_ack_seq,
        rejection_ack: session.rejection_ack,
        yielded: session.yielded,
        budget,
        committed_vram_bytes,
        active,
        decode_backlog,
        lend_gpu: lending_gpu,
    };
    let dwell_ms = if active && !moving {
        session.cadence.dwell_ms(now)
    } else {
        0
    };
    let trigger = if manual {
        Some(ViewportTrigger::Manual)
    } else if dwell || reactive_dwell {
        Some(ViewportTrigger::Dwell)
    } else {
        None
    };
    viewport.send(viewport_request(
        report.clone(),
        &scene,
        camera,
        fly.velocity,
        manual || dwell || reactive_dwell,
        dwell_ms,
        trigger,
        reactive && active,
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
            if previous.session_id == request.session_id
                && previous.coord_revision == request.coord_revision
            {
                if previous.request_around_camera {
                    request.request_around_camera = true;
                    request.active |= previous.active;
                }
                // Preserve trigger precedence: Manual > Dwell > None.
                request.trigger = match (previous.trigger, request.trigger) {
                    (Some(ViewportTrigger::Manual), _) | (_, Some(ViewportTrigger::Manual)) => {
                        request.request_around_camera = true;
                        request.active |= previous.active;
                        Some(ViewportTrigger::Manual)
                    }
                    (Some(ViewportTrigger::Dwell), _) | (_, Some(ViewportTrigger::Dwell)) => {
                        Some(ViewportTrigger::Dwell)
                    }
                    (None, None) => None,
                };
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
