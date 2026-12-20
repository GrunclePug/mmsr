//! Live discovery capability sync and asynchronous host API driver for the
//! Discover & Semantic Target-Vector modal.
//!
//! Runs every host request (`target_open`, serialized `target_update_axes` +
//! `target_fit` polling, serialized `target_set`, `discovery_state`,
//! `discovery_pools`, `discovery_preview`, `discovery_jobs`, E10 `control_task`
//! cancel, scoped `discovery_review_ordered`, unscoped `Latest staged`, E4
//! `discovery_commit` / `discovery_commit_undo` + legacy fallback, clipboard,
//! and strict `http`/`https` source URL opening) off the main thread with
//! `EventLoopProxyWrapper` wakeups.

use std::collections::{HashSet, VecDeque};
use std::thread;

use bevy::prelude::*;
use bevy::winit::{EventLoopProxy, EventLoopProxyWrapper, WinitUserEvent};
use crossbeam_channel::{unbounded, Receiver, Sender};
use spatial_api::{
    ApproveRequest, CommitFailure, CommitResult, CommitSelection, CrawlPool, DiscoveryFilters,
    DiscoveryJob, DiscoveryPreview, DiscoveryRun, DiscoveryState, RejectRequest, ReviewDecision,
    ReviewItem, ReviewOrder, ReviewPage, SavePools, SpatialApiClient, StartDiscovery, TargetAxes,
    TargetClose, TargetDirectionSpec, TargetFit, TargetOpen, TargetRunRef, TargetSessionInfo,
    TargetSet, TargetStateSummary, TargetUpdateAxes, TaskControlAction, TaskControlRequest,
    UndoDiscardRequest,
};
use spatial_viewer_ui::discovery_panel::pools::request_start_search;
use spatial_viewer_ui::discovery_panel::{
    destination_leaf, DiscoveryUiAction, DiscoveryWorkspace, Panel, PreviewKey, PreviewTextureBank,
    SceneSeedSelection, TargetPhase,
};
use spatial_viewer_ui::PauseMenuState;

use crate::billboard_menu::{self, ClipboardHandle};
use crate::discovery_previews::{DiscoveryPreviewLoader, DiscoveryTempDir};
use crate::manual_spacing::SelectionState;
use crate::session_stream::SessionStreamTask;
use crate::ExplorerScene;

const FIT_POLL_INTERVAL_SECS: f64 = 1.0;
const STATE_POLL_INTERVAL_SECS: f64 = 1.0;
const REVIEW_PAGE_LIMIT: u32 = 100;
const LATEST_STAGED_LIMIT: u32 = 24;

pub struct DiscoveryClientPlugin;

impl Plugin for DiscoveryClientPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<DiscoveryClientTask>().add_systems(
            Update,
            (sync_scene_selection_and_catalog, drive_actions).chain(),
        );
    }
}

fn apply_offer_update(panel: &mut Panel, offer: &spatial_api::DiscoveryOffer) {
    if panel.offer == *offer {
        return;
    }
    let was_semantic = panel.offer.semantic_target;
    panel.offer = offer.clone();
    if was_semantic && !panel.offer.semantic_target && panel.target.session.is_some() {
        panel.target.phase = TargetPhase::ProviderLost;
    } else if !was_semantic
        && panel.offer.semantic_target
        && panel.target.phase == TargetPhase::ProviderLost
    {
        if panel.target.session.is_some() {
            // Host retains this target handle and replays its recipe automatically
            // on the restarted provider on the next RPC (`targets.rs::restore`, M8).
            panel.target.phase = TargetPhase::Ready;
            if panel.target.target_revision > panel.target.acknowledged_target_revision {
                panel.emit_target_set();
            }
        } else if let Some(seed_key) = panel.target.seed_key.clone() {
            let req_seq = panel.next_target_open_seq();
            panel.target.phase = TargetPhase::Opening;
            panel.push_action(DiscoveryUiAction::OpenTarget {
                request_seq: req_seq,
                point_key: seed_key,
                space: None,
            });
        }
    }
}

/// Live discovery capability sync from the catalog session stream (signature
/// preserved for viewer integration tests).
pub(crate) fn drive(mut panel: ResMut<Panel>, session: Option<Res<SessionStreamTask>>) {
    let Some(session) = session else {
        if !panel.offer.crawlers.is_empty() || panel.offer.semantic_target || panel.pending != 0 {
            panel.offer = default();
            panel.pending = 0;
            panel.seed_point_key = None;
            panel.last_stream_pending = None;
        }
        return;
    };
    if !session.connected() {
        return;
    }
    let (offer_rev, offer, pending) = &session.discovery;
    let awaiting_reconnect_offer =
        *offer_rev == 0 && !panel.offer.crawlers.is_empty() && session.supports_discovery();
    if !awaiting_reconnect_offer {
        apply_offer_update(&mut panel, offer);
    }
    let stream_key = (*offer_rev, *pending);
    if panel.last_stream_pending != Some(stream_key) {
        panel.last_stream_pending = Some(stream_key);
        if panel.pending != *pending {
            panel.pending = *pending;
        }
    }
}

enum ClientReply {
    TargetOpened {
        session_id: String,
        request_seq: u64,
        point_key: String,
        reopen_restore: Option<Box<ReopenRestore>>,
        result: Result<Box<TargetSessionInfo>, String>,
    },
    TargetAxesUpdated {
        session_id: String,
        request_seq: u64,
        target_id: String,
        result: Result<Box<TargetSessionInfo>, String>,
    },
    TargetFitPolled {
        session_id: String,
        target_id: String,
        fit_id: String,
        result: Result<Box<TargetSessionInfo>, String>,
    },
    TargetSetDone {
        session_id: String,
        target_id: String,
        revision: u64,
        result: Result<TargetStateSummary, String>,
    },
    StateFetched {
        session_id: String,
        result: Result<DiscoveryState, String>,
    },
    PoolsSaved {
        session_id: String,
        result: Result<DiscoveryState, String>,
    },
    PreviewFetched {
        session_id: String,
        key: PreviewKey,
        result: Result<DiscoveryPreview, String>,
    },
    JobStarted {
        session_id: String,
        result: Result<DiscoveryJob, String>,
    },
    CancelSent {
        session_id: String,
        task_id: String,
        result: Result<(), String>,
    },
    ReviewPageFetched {
        session_id: String,
        epoch: u64,
        scope: Option<TargetRunRef>,
        order: ReviewOrder,
        reset: bool,
        result: Result<ReviewPage, String>,
    },
    LatestStagedFetched {
        session_id: String,
        result: Result<ReviewPage, String>,
    },
    CommitDone {
        session_id: String,
        destination_id: String,
        result: Result<CommitResult, String>,
    },
    UndoDone {
        session_id: String,
        result: Result<(Vec<ReviewItem>, bool), String>,
    },
}

#[derive(Clone)]
struct ReopenRestore {
    axes: TargetAxes,
    live_direction: Option<[f64; 3]>,
    force: f64,
}

#[derive(Clone)]
struct PendingTargetSet {
    target_id: String,
    revision: u64,
    directions: Vec<TargetDirectionSpec>,
    force: f64,
}

#[derive(Clone)]
struct PendingPoolsSave {
    pools: Option<Vec<CrawlPool>>,
    filters: Option<DiscoveryFilters>,
    remove_id: Option<String>,
}

#[derive(Resource)]
pub(crate) struct DiscoveryClientTask {
    tx: Sender<ClientReply>,
    rx: Receiver<ClientReply>,
    active_session: Option<String>,
    axis_in_flight: bool,
    pending_axis: Option<(u64, String, TargetAxes)>,
    /// Latest frame revision known to be installed on the host for a target,
    /// tracked separately from `panel.target.session.frame_revision` so aims
    /// drawn on the displayed axes stay tagged with the displayed frame while
    /// queued/restoring `UpdateTargetAxes` calls send the host's true revision (F1).
    host_frame: Option<(String, u64)>,
    set_in_flight: bool,
    pending_set: Option<PendingTargetSet>,
    pending_pools_saves: VecDeque<PendingPoolsSave>,
    fit_poll_in_flight: bool,
    last_fit_poll_secs: f64,
    last_state_poll_secs: f64,
    state_poll_in_flight: bool,
    last_known_pending: usize,
    last_known_job_id: Option<String>,
    last_known_job_staged: u32,
}

impl Default for DiscoveryClientTask {
    fn default() -> Self {
        let (tx, rx) = unbounded();
        Self {
            tx,
            rx,
            active_session: None,
            axis_in_flight: false,
            pending_axis: None,
            host_frame: None,
            set_in_flight: false,
            pending_set: None,
            pending_pools_saves: VecDeque::new(),
            fit_poll_in_flight: false,
            last_fit_poll_secs: 0.0,
            last_state_poll_secs: 0.0,
            state_poll_in_flight: false,
            last_known_pending: 0,
            last_known_job_id: None,
            last_known_job_staged: 0,
        }
    }
}

impl DiscoveryClientTask {
    fn reset_for_session(&mut self, session_id: Option<&str>, panel: &mut Panel) {
        self.active_session = session_id.map(str::to_owned);
        self.axis_in_flight = false;
        self.pending_axis = None;
        self.host_frame = None;
        self.set_in_flight = false;
        self.pending_set = None;
        panel.pools.pools_save_in_flight = false;
        panel.pools.pending_start_after_flush = false;
        self.pending_pools_saves.clear();
        self.fit_poll_in_flight = false;
        self.state_poll_in_flight = false;
        self.last_fit_poll_secs = 0.0;
        self.last_state_poll_secs = 0.0;
        self.last_known_pending = 0;
        self.last_known_job_id = None;
        self.last_known_job_staged = 0;
    }

    fn effective_host_frame_rev(&self, target_id: &str, fallback: u64) -> u64 {
        self.host_frame
            .as_ref()
            .filter(|(id, _)| id == target_id)
            .map_or(fallback, |(_, rev)| (*rev).max(fallback))
    }
}

fn is_frame_limit_error(msg: &str) -> bool {
    msg.starts_with("FrameLimit") || msg.contains("FrameLimit:")
}

fn wake_window(proxy: Option<&EventLoopProxy<WinitUserEvent>>) {
    if let Some(proxy) = proxy {
        let _ = proxy.send_event(WinitUserEvent::WakeUp);
    }
}

/// Validates that `url` uses `http` or `https` strictly (§8.7, §13).
pub fn is_safe_http_url(url: &str) -> bool {
    reqwest::Url::parse(url)
        .ok()
        .is_some_and(|parsed| matches!(parsed.scheme(), "http" | "https"))
}

#[allow(clippy::too_many_arguments)]
fn sync_scene_selection_and_catalog(
    mut panel: ResMut<Panel>,
    selection: Option<Res<SelectionState>>,
    scene: Option<Res<ExplorerScene>>,
    session: Option<Res<SessionStreamTask>>,
    mut preview_loader: ResMut<DiscoveryPreviewLoader>,
    mut tex_bank: ResMut<PreviewTextureBank>,
    time: Option<Res<Time<Real>>>,
) {
    let now = time.as_deref().map_or(0.0, Time::elapsed_secs_f64);

    // 1. Sync single selected scene image for Target `NoSeed` CTA (§5, §4.2).
    if let (Some(sel), Some(scene)) = (selection.as_deref(), scene.as_deref()) {
        let has_other =
            sel.selected_folders().next().is_some() || sel.selected_placeables().next().is_some();
        let selected_ids: Vec<usize> = sel.selected().take(2).collect();
        if !has_other && selected_ids.len() == 1 {
            let id = selected_ids[0];
            if let Some(pt) = scene.image_points.iter().find(|p| p.image_id == id) {
                panel.scene_selection = SceneSeedSelection {
                    selected_count: 1,
                    point_key: pt.point_key.as_ref().map(|k| k.to_string()),
                    display_name: destination_leaf(&pt.path).to_owned(),
                    eligible: pt.semantic_target_eligible,
                };
            } else {
                panel.scene_selection = SceneSeedSelection::default();
            }
        } else {
            panel.scene_selection = SceneSeedSelection {
                selected_count: selected_ids.len(),
                ..SceneSeedSelection::default()
            };
        }
    }

    // 2. Sync catalog key & session-scoped preview cache.
    let sid = session
        .as_deref()
        .and_then(SessionStreamTask::session_id)
        .map(str::to_owned);
    if let Some(ref s) = sid {
        if panel.review.current_catalog_key != *s {
            panel.review.current_catalog_key = s.clone();
        }
    }
    preview_loader.sync_session(sid.as_deref(), &mut tex_bank);

    // 3. Surface any async `Open in default app` notices as modal toasts.
    if let Some(msg) = preview_loader.pending_notices.pop() {
        panel.review.toast = Some((msg, now + 3.5));
    }
}

fn maybe_refresh_review_on_growth(panel: &mut Panel, task: &mut DiscoveryClientTask) {
    // Detect rising pending count or active job staged count while Review is open
    // (including when Review is currently empty, M5!) -> fetch items or new
    // arrivals without reflowing an existing listed set (§8.6).
    let active_job_staged = panel
        .pools
        .job
        .as_ref()
        .filter(|j| !j.finished)
        .map(|j| (j.task_id.as_str(), j.staged));
    let pending_rose = panel.pending > task.last_known_pending;
    let job_staged_rose = active_job_staged.is_some_and(|(id, staged)| {
        staged > 0
            && (task.last_known_job_id.as_deref() != Some(id)
                || staged > task.last_known_job_staged)
    });
    if panel.workspace == DiscoveryWorkspace::Review {
        if !panel.review.page_in_flight {
            task.last_known_pending = panel.pending;
            if let Some((id, staged)) = active_job_staged {
                task.last_known_job_id = Some(id.to_owned());
                task.last_known_job_staged = staged;
            }
            if pending_rose || job_staged_rose {
                panel.request_review_reload(true);
            }
        }
    } else {
        task.last_known_pending = panel.pending;
        if let Some((id, staged)) = active_job_staged {
            task.last_known_job_id = Some(id.to_owned());
            task.last_known_job_staged = staged;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn drive_actions(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    scene: Option<Res<ExplorerScene>>,
    session: Option<Res<SessionStreamTask>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
    time: Option<Res<Time<Real>>>,
    mut task: ResMut<DiscoveryClientTask>,
    mut preview_loader: ResMut<DiscoveryPreviewLoader>,
    temp_dir: Res<DiscoveryTempDir>,
    mut tex_bank: ResMut<PreviewTextureBank>,
    mut clipboard: NonSendMut<ClipboardHandle>,
) {
    let now = time.as_deref().map_or(0.0, Time::elapsed_secs_f64);
    let wake = proxy.as_deref().map(|p| (**p).clone());
    let session_id = session
        .as_deref()
        .and_then(SessionStreamTask::session_id)
        .map(str::to_owned);

    if task.active_session != session_id {
        task.reset_for_session(session_id.as_deref(), &mut panel);
    }

    let client = scene.as_deref().map(|s| s.client.clone());

    // 1. Poll finished async replies.
    while let Ok(reply) = task.rx.try_recv() {
        handle_reply(
            reply,
            &mut panel,
            &mut task,
            client.as_ref(),
            session_id.as_deref(),
            wake.as_ref(),
            now,
        );
    }

    // 2. Trigger periodic background polls while Discover modal is open.
    if pause.discovering() {
        if let (Some(client), Some(sid)) = (client.as_ref(), session_id.as_deref()) {
            // 2a. Poll background sampler fit every 1 s (§5.6).
            if let (Some(session_info), Some(fit)) =
                (&panel.target.session, &panel.target.fit_progress)
            {
                if !task.fit_poll_in_flight
                    && now - task.last_fit_poll_secs >= FIT_POLL_INTERVAL_SECS
                {
                    task.fit_poll_in_flight = true;
                    task.last_fit_poll_secs = now;
                    spawn_target_fit(
                        &task.tx,
                        client.clone(),
                        sid.to_owned(),
                        session_info.target_id.clone(),
                        fit.fit_id.clone(),
                        wake.clone(),
                    );
                }
            }

            // 2b. Poll discovery_state at ~1 Hz while job running or held discard active.
            let need_state_poll = panel.pools.job_running() || panel.review.held.is_some();
            if need_state_poll
                && !task.state_poll_in_flight
                && now - task.last_state_poll_secs >= STATE_POLL_INTERVAL_SECS
            {
                task.state_poll_in_flight = true;
                task.last_state_poll_secs = now;
                spawn_discovery_state(&task.tx, client.clone(), sid.to_owned(), wake.clone());
            }

            // 2c. Detect rising pending count or active job staged count while Review is open (M5).
            maybe_refresh_review_on_growth(&mut panel, &mut task);
        }
    }

    // 3. Drain UI actions and dispatch them.
    let actions = panel.drain_actions();
    for (idx, action) in actions.iter().cloned().enumerate() {
        // Avoid spawning a detached fit-cancel thread when a newer axis update
        // for the same target is already queued in this exact batch (N1).
        if let DiscoveryUiAction::PollTargetFit {
            ref target_id,
            ref fit_id,
        } = action
        {
            if fit_id.is_empty()
                && actions[idx + 1..].iter().any(|later| {
                    matches!(
                        later,
                        DiscoveryUiAction::UpdateTargetAxes {
                            target_id: next_id,
                            ..
                        } if next_id == target_id
                    )
                })
            {
                task.pending_axis = None;
                continue;
            }
        }
        match action {
            DiscoveryUiAction::UseSelectedAsSeed => {
                if panel
                    .scene_selection
                    .can_use_as_seed(|e| panel.can_target(e))
                {
                    if let Some(key) = panel.scene_selection.point_key.clone() {
                        panel.open_target(key);
                    }
                }
            }
            DiscoveryUiAction::CopySourceUrl { url } => {
                clipboard.copy(&url);
                panel.review.toast = Some(("Source URL copied".to_owned(), now + 2.5));
            }
            DiscoveryUiAction::OpenSourcePage { url } => {
                if is_safe_http_url(&url) {
                    billboard_menu::open_url_in_browser(&url);
                } else {
                    panel.review.toast =
                        Some(("Blocked non-HTTP source URL".to_owned(), now + 3.0));
                }
            }
            DiscoveryUiAction::TargetViewport { .. } => {
                // Driven directly by `target_viewport.rs`.
            }
            other => {
                let (Some(client), Some(sid)) = (client.as_ref(), session_id.as_deref()) else {
                    panel.pools.pending_start_after_flush = false;
                    continue;
                };
                dispatch_api_action(
                    other,
                    &mut panel,
                    &mut task,
                    &mut preview_loader,
                    &temp_dir,
                    &mut tex_bank,
                    client,
                    sid,
                    wake.clone(),
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_api_action(
    action: DiscoveryUiAction,
    panel: &mut Panel,
    task: &mut DiscoveryClientTask,
    preview_loader: &mut DiscoveryPreviewLoader,
    temp_dir: &DiscoveryTempDir,
    tex_bank: &mut PreviewTextureBank,
    client: &SpatialApiClient,
    sid: &str,
    wake: Option<EventLoopProxy<WinitUserEvent>>,
) {
    match action {
        DiscoveryUiAction::OpenTarget {
            request_seq,
            point_key,
            space,
        } => {
            spawn_target_open(
                &task.tx,
                client.clone(),
                sid.to_owned(),
                request_seq,
                point_key,
                space,
                None,
                wake,
            );
        }
        DiscoveryUiAction::SwitchToImageSpace {
            request_seq,
            point_key,
            space_id,
        } => {
            panel.target.phase = TargetPhase::Opening;
            spawn_target_open(
                &task.tx,
                client.clone(),
                sid.to_owned(),
                request_seq,
                point_key,
                Some(space_id),
                None,
                wake,
            );
        }
        DiscoveryUiAction::ReopenTarget {
            request_seq,
            point_key,
            axes,
            live_direction,
            force,
        } => {
            if let Some(old_id) = panel.target.session.as_ref().map(|s| s.target_id.clone()) {
                spawn_target_close(client.clone(), sid.to_owned(), old_id);
            }
            panel.target.phase = TargetPhase::Opening;
            spawn_target_open(
                &task.tx,
                client.clone(),
                sid.to_owned(),
                request_seq,
                point_key,
                None,
                Some(ReopenRestore {
                    axes,
                    live_direction,
                    force,
                }),
                wake,
            );
        }
        DiscoveryUiAction::CloseTarget { target_id } => {
            if task
                .host_frame
                .as_ref()
                .is_some_and(|(id, _)| id == &target_id)
            {
                task.host_frame = None;
            }
            spawn_target_close(client.clone(), sid.to_owned(), target_id);
        }
        DiscoveryUiAction::UpdateTargetAxes {
            request_seq,
            target_id,
            frame_revision,
            axes,
        } => {
            if task.axis_in_flight {
                // Serialize axis edits: coalesce pending edits against reply's frame_revision (§5.7).
                task.pending_axis = Some((request_seq, target_id, axes));
            } else {
                let effective_rev = task.effective_host_frame_rev(&target_id, frame_revision);
                task.axis_in_flight = true;
                spawn_target_update_axes(
                    &task.tx,
                    client.clone(),
                    sid.to_owned(),
                    request_seq,
                    target_id,
                    effective_rev,
                    axes,
                    wake,
                );
            }
        }
        DiscoveryUiAction::PollTargetFit { target_id, fit_id } => {
            if fit_id.is_empty() {
                // Empty fit_id cancels an in-flight fit on the host (M7). Never gate on `fit_poll_in_flight`.
                task.pending_axis = None;
                spawn_target_fit_cancel(client.clone(), sid.to_owned(), target_id);
            } else if !task.fit_poll_in_flight {
                task.fit_poll_in_flight = true;
                spawn_target_fit(
                    &task.tx,
                    client.clone(),
                    sid.to_owned(),
                    target_id,
                    fit_id,
                    wake,
                );
            }
        }
        DiscoveryUiAction::SetTarget {
            target_id,
            revision,
            directions,
            force,
        } => {
            if task.set_in_flight {
                task.pending_set = Some(PendingTargetSet {
                    target_id,
                    revision,
                    directions,
                    force,
                });
            } else {
                task.set_in_flight = true;
                spawn_target_set(
                    &task.tx,
                    client.clone(),
                    sid.to_owned(),
                    PendingTargetSet {
                        target_id,
                        revision,
                        directions,
                        force,
                    },
                    wake,
                );
            }
        }
        DiscoveryUiAction::SavePools {
            pools,
            filters,
            remove_id,
        } => {
            if panel.pools.pools_save_in_flight {
                // Serialize pool and filter edits so rapid changes never collide on revision (M9).
                task.pending_pools_saves.push_back(PendingPoolsSave {
                    pools,
                    filters,
                    remove_id,
                });
            } else {
                let revision = panel.pools.state_revision;
                panel.pools.pools_save_in_flight = true;
                spawn_save_pools(
                    &task.tx,
                    client.clone(),
                    sid.to_owned(),
                    revision,
                    pools,
                    filters,
                    remove_id,
                    wake,
                );
            }
        }
        DiscoveryUiAction::RequestPreview {
            pool_ids,
            query,
            target,
        } => {
            let key = PreviewKey {
                filters: panel.filters,
                target: target.clone(),
                query: query.clone(),
                pool_ids: pool_ids.clone(),
                pool_revision: panel.pools.state_revision,
            };
            let tx = task.tx.clone();
            let client = client.clone();
            let session_id = sid.to_owned();
            thread::spawn(move || {
                let result = client.discovery_preview(&DiscoveryRun {
                    short_sides: Some(key.filters.short_sides()),
                    min_megapixels: Some(key.filters.min_megapixels),
                    session_id: session_id.clone(),
                    pool_ids,
                    query,
                    target,
                });
                let _ = tx.send(ClientReply::PreviewFetched {
                    session_id,
                    key,
                    result,
                });
                wake_window(wake.as_ref());
            });
        }
        DiscoveryUiAction::StartSearch {
            preview_id,
            request_id,
        } => {
            let tx = task.tx.clone();
            let client = client.clone();
            let session_id = sid.to_owned();
            thread::spawn(move || {
                let result = client.discovery_jobs(&StartDiscovery {
                    session_id: session_id.clone(),
                    preview_id,
                    request_id,
                });
                let _ = tx.send(ClientReply::JobStarted { session_id, result });
                wake_window(wake.as_ref());
            });
        }
        DiscoveryUiAction::CancelSearch { task_id } => {
            let tx = task.tx.clone();
            let client = client.clone();
            let session_id = sid.to_owned();
            thread::spawn(move || {
                let result = client.control_task(&TaskControlRequest {
                    session_id: session_id.clone(),
                    task_id: task_id.clone(),
                    action: TaskControlAction::Cancel,
                });
                let _ = tx.send(ClientReply::CancelSent {
                    session_id,
                    task_id,
                    result,
                });
                wake_window(wake.as_ref());
            });
        }
        DiscoveryUiAction::FetchReviewPage {
            epoch,
            cursor,
            order,
            scope,
            reset,
        } => {
            let tx = task.tx.clone();
            let client = client.clone();
            let session_id = sid.to_owned();
            thread::spawn(move || {
                let result = client.discovery_review_ordered(
                    &session_id,
                    cursor.as_deref(),
                    REVIEW_PAGE_LIMIT,
                    scope.as_ref(),
                    order,
                );
                let _ = tx.send(ClientReply::ReviewPageFetched {
                    session_id,
                    epoch,
                    scope,
                    order,
                    reset,
                    result,
                });
                wake_window(wake.as_ref());
            });
        }
        DiscoveryUiAction::FetchLatestStaged => {
            let tx = task.tx.clone();
            let client = client.clone();
            let session_id = sid.to_owned();
            thread::spawn(move || {
                // Always unscoped `order=newest` limit 24 — NEVER touches Review's listed set (§7.3).
                let result = client.discovery_review_ordered(
                    &session_id,
                    None,
                    LATEST_STAGED_LIMIT,
                    None,
                    ReviewOrder::Newest,
                );
                let _ = tx.send(ClientReply::LatestStagedFetched { session_id, result });
                wake_window(wake.as_ref());
            });
        }
        DiscoveryUiAction::CommitBatch {
            request_id,
            destination_id,
            approve,
            reject,
            grace_ms,
        } => {
            let tx = task.tx.clone();
            let client = client.clone();
            let session_id = sid.to_owned();
            let dest_clone = destination_id.clone();
            thread::spawn(move || {
                let result = client.discovery_commit(&CommitSelection {
                    session_id: session_id.clone(),
                    request_id,
                    destination_id: dest_clone.clone(),
                    approve,
                    reject,
                    grace_ms,
                });
                let _ = tx.send(ClientReply::CommitDone {
                    session_id,
                    destination_id: dest_clone,
                    result,
                });
                wake_window(wake.as_ref());
            });
        }
        DiscoveryUiAction::CommitFallback {
            request_id,
            destination_id,
            approve,
            reject,
        } => {
            // Sequential fallback when `!offer.batch_commit` (§8.5): save all selected first;
            // only reject if every approval succeeded. No undo token.
            let tx = task.tx.clone();
            let client = client.clone();
            let session_id = sid.to_owned();
            let dest_clone = destination_id.clone();
            thread::spawn(move || {
                let mut saved: Vec<ReviewDecision> = Vec::new();
                let mut failed: Vec<CommitFailure> = Vec::new();
                let mut discarded: Vec<String> = Vec::new();
                for (idx, digest) in approve.into_iter().enumerate() {
                    match client.discovery_approve(&ApproveRequest {
                        session_id: session_id.clone(),
                        digest: digest.clone(),
                        destination_id: dest_clone.clone(),
                        request_id: format!("{request_id}-a{idx}"),
                    }) {
                        Ok(dec) => saved.push(dec),
                        Err(error) => failed.push(CommitFailure {
                            digest,
                            error,
                            retryable: true,
                        }),
                    }
                }
                if failed.is_empty() {
                    for (idx, digest) in reject.into_iter().enumerate() {
                        match client.discovery_reject(&RejectRequest {
                            session_id: session_id.clone(),
                            digest: digest.clone(),
                            request_id: format!("{request_id}-r{idx}"),
                        }) {
                            Ok(_) => discarded.push(digest),
                            Err(error) => failed.push(CommitFailure {
                                digest,
                                error,
                                retryable: true,
                            }),
                        }
                    }
                }
                let result = Ok(CommitResult {
                    saved,
                    failed,
                    skipped: Vec::new(),
                    discarded,
                    undo_token: None,
                    remaining_ms: None,
                    server_deadline_ms: None,
                });
                let _ = tx.send(ClientReply::CommitDone {
                    session_id,
                    destination_id: dest_clone,
                    result,
                });
                wake_window(wake.as_ref());
            });
        }
        DiscoveryUiAction::UndoDiscard { undo_token } => {
            let tx = task.tx.clone();
            let client = client.clone();
            let session_id = sid.to_owned();
            let scope = panel.review.scope.clone();
            let order = panel.review.order;
            thread::spawn(move || {
                let result = client
                    .discovery_commit_undo(&UndoDiscardRequest {
                        session_id: session_id.clone(),
                        undo_token,
                    })
                    .map(|undo| {
                        if undo.expired || undo.restored.is_empty() {
                            return (Vec::new(), undo.expired);
                        }
                        let wanted: HashSet<String> = undo.restored.into_iter().collect();
                        let mut collected: Vec<ReviewItem> = Vec::new();
                        let mut cursor: Option<String> = None;
                        // Walk host review pages until we collect all restored digests (bounded safety cap).
                        for _ in 0..20 {
                            let Ok(page) = client.discovery_review_ordered(
                                &session_id,
                                cursor.as_deref(),
                                REVIEW_PAGE_LIMIT,
                                scope.as_ref(),
                                order,
                            ) else {
                                break;
                            };
                            for item in page.items {
                                if wanted.contains(&item.digest) {
                                    collected.push(item);
                                }
                            }
                            if collected.len() >= wanted.len() || page.next_cursor.is_none() {
                                break;
                            }
                            cursor = page.next_cursor;
                        }
                        (collected, false)
                    });
                let _ = tx.send(ClientReply::UndoDone { session_id, result });
                wake_window(wake.as_ref());
            });
        }
        DiscoveryUiAction::RequestThumbnails { requests } => {
            preview_loader.queue_thumbnails(requests, client, sid, tex_bank, wake);
        }
        DiscoveryUiAction::RequestOriginal { digest } => {
            preview_loader.request_original(digest, client, sid, tex_bank, Some(panel), wake);
        }
        DiscoveryUiAction::OpenInDefaultApp { digest } => {
            preview_loader.open_in_default_app(digest, client, sid, temp_dir, wake);
        }
        DiscoveryUiAction::RefreshState => {
            if !task.state_poll_in_flight {
                task.state_poll_in_flight = true;
                spawn_discovery_state(&task.tx, client.clone(), sid.to_owned(), wake);
            }
        }
        DiscoveryUiAction::UseSelectedAsSeed
        | DiscoveryUiAction::OpenSourcePage { .. }
        | DiscoveryUiAction::CopySourceUrl { .. }
        | DiscoveryUiAction::TargetViewport { .. } => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_reply(
    reply: ClientReply,
    panel: &mut Panel,
    task: &mut DiscoveryClientTask,
    client: Option<&SpatialApiClient>,
    current_sid: Option<&str>,
    wake: Option<&EventLoopProxy<WinitUserEvent>>,
    now: f64,
) {
    match reply {
        ClientReply::TargetOpened {
            session_id,
            request_seq,
            point_key,
            reopen_restore,
            result,
        } => {
            let stale = current_sid != Some(session_id.as_str())
                || request_seq != panel.target.open_request_seq
                || panel.target.seed_key.as_deref() != Some(point_key.as_str());
            if stale {
                // Close any leaked host target opened by a superseded request (H4).
                if let Ok(info) = result {
                    if !info.target_id.is_empty() {
                        if let Some(client) = client {
                            spawn_target_close(client.clone(), session_id, info.target_id);
                        }
                    }
                }
                return;
            }
            match result {
                Ok(info) => {
                    task.host_frame = Some((info.target_id.clone(), info.frame_revision));
                    panel.target.apply_session_info(*info, false);
                    if let Some(restore) = reopen_restore {
                        let restore = *restore;
                        panel.target.force = restore.force;
                        if let Some(dir) = restore.live_direction {
                            panel.target.set_live_direction(dir);
                        }
                        if let Some(sess) = &panel.target.session {
                            if sess.axes != restore.axes {
                                let target_id = sess.target_id.clone();
                                let frame_revision = sess.frame_revision;
                                panel.target.axis_request_seq =
                                    panel.target.axis_request_seq.wrapping_add(1);
                                let axis_seq = panel.target.axis_request_seq;
                                panel.target.axis_commit_in_flight = true;
                                panel.push_action(DiscoveryUiAction::UpdateTargetAxes {
                                    request_seq: axis_seq,
                                    target_id,
                                    frame_revision,
                                    axes: restore.axes,
                                });
                            }
                        }
                        panel.emit_target_set();
                    }
                }
                Err(msg) => {
                    panel.target.phase = TargetPhase::Error {
                        frame_limit: is_frame_limit_error(&msg),
                        message: msg,
                    };
                }
            }
        }
        ClientReply::TargetAxesUpdated {
            session_id,
            request_seq,
            target_id,
            result,
        } => {
            task.axis_in_flight = false;
            if current_sid != Some(session_id.as_str()) {
                task.pending_axis = None;
                return;
            }
            if panel.target.session.as_ref().map(|s| s.target_id.as_str())
                != Some(target_id.as_str())
            {
                task.pending_axis = None;
                return;
            }
            if request_seq != panel.target.axis_request_seq {
                // Superseded by a newer queued edit OR cancelled by re-picking the accepted sampler (N1, M7).
                // Keep `session.frame_revision` paired with `accepted_axes` so any aim drawn
                // on the currently displayed frame is tagged with that frame, while tracking
                // the host's newer revision separately in `task.host_frame` for `UpdateTargetAxes` (F1).
                let mut host_frame_rev = task
                    .effective_host_frame_rev(&target_id, panel.target.current_frame_revision());
                let mut host_applied_axes: Option<TargetAxes> = None;
                let mut started_fit = false;
                if let Ok(info) = result {
                    host_frame_rev = info.frame_revision;
                    started_fit = info.fit.is_some();
                    task.host_frame = Some((target_id.clone(), info.frame_revision));
                    if let Some(session) = panel.target.session.as_mut() {
                        session.samplers = info.samplers;
                    }
                    if !started_fit {
                        host_applied_axes = Some(info.axes);
                    }
                }
                if let Some((pend_seq, pend_id, pend_axes)) = task.pending_axis.take() {
                    if pend_seq == panel.target.axis_request_seq && pend_id == target_id {
                        // Do NOT spawn a concurrent fit_cancel thread: the queued
                        // `target_update_axes` itself supersedes any prior fit (N1).
                        if let Some(client) = client {
                            task.axis_in_flight = true;
                            panel.target.axis_commit_in_flight = true;
                            spawn_target_update_axes(
                                &task.tx,
                                client.clone(),
                                session_id,
                                pend_seq,
                                pend_id,
                                host_frame_rev,
                                pend_axes,
                                wake.cloned(),
                            );
                        }
                        return;
                    }
                }
                if started_fit {
                    if let Some(client) = client {
                        spawn_target_fit_cancel(
                            client.clone(),
                            session_id.clone(),
                            target_id.clone(),
                        );
                    }
                } else if let Some(applied) = host_applied_axes {
                    // A cancelled instant switch already changed the host's frame:
                    // restore the user's accepted axes at `host_frame_rev` (N1).
                    let wanted = panel.target.accepted_axes.clone();
                    if applied.sampler != wanted.sampler || applied.poles() != wanted.poles() {
                        if let Some(client) = client {
                            task.axis_in_flight = true;
                            panel.target.axis_commit_in_flight = true;
                            panel.target.last_submitted_axes = Some(wanted.clone());
                            spawn_target_update_axes(
                                &task.tx,
                                client.clone(),
                                session_id,
                                panel.target.axis_request_seq,
                                target_id,
                                host_frame_rev,
                                wanted,
                                wake.cloned(),
                            );
                        }
                    }
                }
                return;
            }
            match result {
                Ok(info) => {
                    let next_frame_rev = info.frame_revision;
                    task.host_frame = Some((target_id.clone(), next_frame_rev));
                    panel.target.apply_session_info(*info, true);
                    if let Some((pend_seq, pend_id, pend_axes)) = task.pending_axis.take() {
                        if pend_id == target_id && pend_seq == panel.target.axis_request_seq {
                            if let Some(client) = client {
                                task.axis_in_flight = true;
                                panel.target.axis_commit_in_flight = true;
                                spawn_target_update_axes(
                                    &task.tx,
                                    client.clone(),
                                    session_id,
                                    pend_seq,
                                    pend_id,
                                    next_frame_rev,
                                    pend_axes,
                                    wake.cloned(),
                                );
                            }
                        }
                    }
                }
                Err(msg) => {
                    panel.target.axis_commit_in_flight = false;
                    panel.target.pending_sampler = None;
                    panel.target.last_submitted_axes = None;
                    task.pending_axis = None;
                    let frame_limit = is_frame_limit_error(&msg);
                    if frame_limit {
                        panel.target.phase = TargetPhase::Error {
                            message: msg,
                            frame_limit: true,
                        };
                    } else {
                        panel.target.note = Some(msg);
                    }
                }
            }
        }
        ClientReply::TargetFitPolled {
            session_id,
            target_id,
            fit_id,
            result,
        } => {
            task.fit_poll_in_flight = false;
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            if panel.target.session.as_ref().map(|s| s.target_id.as_str())
                != Some(target_id.as_str())
            {
                return;
            }
            // Discard reply if user already switched back to an accepted sampler (§5.6).
            let still_expecting = panel
                .target
                .fit_progress
                .as_ref()
                .is_some_and(|f| f.fit_id == fit_id);
            if !still_expecting {
                return;
            }
            match result {
                Ok(info) => {
                    task.host_frame = Some((target_id.clone(), info.frame_revision));
                    panel.target.apply_session_info(*info, true);
                }
                Err(msg) => {
                    panel.target.fit_progress = None;
                    panel.target.pending_sampler = None;
                    panel.target.note = Some(msg);
                }
            }
        }
        ClientReply::TargetSetDone {
            session_id,
            target_id,
            revision,
            result,
        } => {
            task.set_in_flight = false;
            if current_sid != Some(session_id.as_str()) {
                task.pending_set = None;
                return;
            }
            if panel.target.session.as_ref().map(|s| s.target_id.as_str())
                != Some(target_id.as_str())
            {
                task.pending_set = None;
                return;
            }
            match result {
                Ok(summary) => {
                    let prev_rev = panel.target.acknowledged_target_revision;
                    panel.target.apply_summary(summary);
                    let _ = revision;
                    // If user changed target while Review already holds items, re-rank listed set (§8.6).
                    if panel.target.acknowledged_target_revision > prev_rev
                        && panel.workspace == DiscoveryWorkspace::Review
                        && !panel.review.items.is_empty()
                    {
                        panel.request_review_reload(true);
                    }
                    if let Some(next_set) = task.pending_set.take() {
                        if next_set.target_id == target_id {
                            if let Some(client) = client {
                                task.set_in_flight = true;
                                spawn_target_set(
                                    &task.tx,
                                    client.clone(),
                                    session_id,
                                    next_set,
                                    wake.cloned(),
                                );
                                return;
                            }
                        }
                    }
                    panel.target.target_set_in_flight = false;
                    if panel.pools.pending_start_after_flush {
                        request_start_search(panel);
                    }
                }
                Err(err) => {
                    // If a newer direction edit was queued while this failed request
                    // was in flight, dispatch that newer edit once (N3); otherwise
                    // stop retrying and surface the host error cleanly (H5).
                    if let Some(next_set) = task.pending_set.take() {
                        if next_set.target_id == target_id && next_set.revision > revision {
                            if let Some(client) = client {
                                task.set_in_flight = true;
                                spawn_target_set(
                                    &task.tx,
                                    client.clone(),
                                    session_id,
                                    next_set,
                                    wake.cloned(),
                                );
                                return;
                            }
                        }
                    }
                    panel.target.target_set_in_flight = false;
                    panel.pools.pending_start_after_flush = false;
                    panel.target.note = Some(err.clone());
                    panel.review.toast = Some((err, now + 3.5));
                }
            }
        }
        ClientReply::StateFetched { session_id, result } => {
            task.state_poll_in_flight = false;
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            if let Ok(mut state) = result {
                let stale_revision = state.revision < panel.pools.state_revision;
                if panel.pools.pools_save_in_flight
                    || !task.pending_pools_saves.is_empty()
                    || stale_revision
                {
                    // Keep optimistic or already-acknowledged pool and filter edits when
                    // SavePools mutations are in flight or a late poll carries an older revision.
                    state.revision = panel.pools.state_revision;
                    state.pools = panel.pools.pools.clone();
                    state.filters = panel.filters;
                }
                panel.apply_discovery_state(state, now);
            }
        }
        ClientReply::PoolsSaved { session_id, result } => {
            if current_sid != Some(session_id.as_str()) {
                task.pending_pools_saves.clear();
                panel.pools.pools_save_in_flight = false;
                return;
            }
            match result {
                Ok(state) => {
                    if let Some(next_save) = task.pending_pools_saves.pop_front() {
                        panel.pools.state_revision = state.revision;
                        if let Some(client) = client {
                            panel.pools.pools_save_in_flight = true;
                            spawn_save_pools(
                                &task.tx,
                                client.clone(),
                                session_id,
                                state.revision,
                                next_save.pools,
                                next_save.filters,
                                next_save.remove_id,
                                wake.cloned(),
                            );
                        } else {
                            panel.pools.pools_save_in_flight = false;
                            panel.apply_discovery_state(state, now);
                            if panel.pools.pending_start_after_flush {
                                request_start_search(panel);
                            }
                        }
                    } else {
                        panel.pools.pools_save_in_flight = false;
                        panel.apply_discovery_state(state, now);
                        if panel.pools.pending_start_after_flush {
                            request_start_search(panel);
                        }
                    }
                }
                Err(err) => {
                    task.pending_pools_saves.clear();
                    panel.pools.pools_save_in_flight = false;
                    panel.pools.pending_start_after_flush = false;
                    panel.review.toast = Some((err, now + 3.5));
                    panel.push_action(DiscoveryUiAction::RefreshState);
                }
            }
        }
        ClientReply::PreviewFetched {
            session_id,
            key,
            result,
        } => {
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            if let Ok(preview) = result {
                panel.pools.preview = Some(preview);
                panel.pools.preview_key = Some(key);
                if panel.pools.pending_start_after_flush {
                    request_start_search(panel);
                }
            } else if panel.pools.pending_start_after_flush {
                panel.pools.pending_start_after_flush = false;
                if let Err(err) = result {
                    panel.review.toast = Some((err, now + 3.5));
                }
            }
        }
        ClientReply::JobStarted { session_id, result } => {
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            match result {
                Ok(job) => {
                    panel.pools.job = Some(job);
                    panel.push_action(DiscoveryUiAction::RefreshState);
                }
                Err(err) => {
                    panel.review.toast = Some((err, now + 3.5));
                }
            }
        }
        ClientReply::CancelSent {
            session_id,
            task_id,
            result,
        } => {
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            match result {
                Ok(()) => {
                    panel.push_action(DiscoveryUiAction::RefreshState);
                }
                Err(err) if err.contains("Search already finished") => {
                    // Treat race with natural completion as a clean finish (L1).
                    if panel.pools.cancelling_task_id.as_deref() == Some(task_id.as_str()) {
                        panel.pools.cancelling_task_id = None;
                    }
                    if let Some(job) = panel.pools.job.as_mut().filter(|j| j.task_id == task_id) {
                        job.finished = true;
                    }
                    panel.push_action(DiscoveryUiAction::RefreshState);
                }
                Err(err) => {
                    if panel.pools.cancelling_task_id.as_deref() == Some(task_id.as_str()) {
                        panel.pools.cancelling_task_id = None;
                    }
                    panel.review.toast = Some((err, now + 3.0));
                }
            }
        }
        ClientReply::ReviewPageFetched {
            session_id,
            epoch,
            scope,
            order,
            reset,
            result,
        } => {
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            match result {
                Ok(page) => {
                    panel
                        .review
                        .apply_review_page(epoch, scope, order, reset, page);
                    // Finish reconciling remaining pages of a multi-page refresh automatically (H3).
                    if epoch == panel.review.listing_epoch
                        && panel.review.refresh_in_progress
                        && panel.review.next_cursor.is_some()
                        && !panel.review.page_in_flight
                    {
                        panel.request_review_reload(false);
                    }
                }
                Err(err) => {
                    if epoch == panel.review.listing_epoch {
                        panel.review.loading = false;
                        panel.review.page_in_flight = false;
                        panel.review.refresh_in_progress = false;
                        panel.review.refresh_seen.clear();
                        panel.review.index_error = Some(err);
                    }
                }
            }
        }
        ClientReply::LatestStagedFetched { session_id, result } => {
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            if let Ok(page) = result {
                panel.pools.latest_staged = page.items;
            }
        }
        ClientReply::CommitDone {
            session_id,
            destination_id,
            result,
        } => {
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            match result {
                Ok(commit_res) => {
                    let prev_total = panel.review.total_pending;
                    panel
                        .review
                        .apply_commit_result(commit_res, &destination_id, now);
                    let removed = prev_total.saturating_sub(panel.review.total_pending) as usize;
                    panel.pending = panel.pending.saturating_sub(removed);
                    panel.push_action(DiscoveryUiAction::RefreshState);
                }
                Err(err) => {
                    panel.review.committing = false;
                    panel.review.commit_error = Some(err);
                }
            }
        }
        ClientReply::UndoDone { session_id, result } => {
            if current_sid != Some(session_id.as_str()) {
                return;
            }
            match result {
                Ok((restored_items, expired)) => {
                    let prev_total = panel.review.total_pending;
                    panel
                        .review
                        .apply_undo_restored(restored_items, expired, now);
                    let added = panel.review.total_pending.saturating_sub(prev_total) as usize;
                    panel.pending = panel.pending.saturating_add(added);
                    panel.push_action(DiscoveryUiAction::RefreshState);
                }
                Err(err) => {
                    panel.review.undo_in_flight = false;
                    panel.review.toast = Some((err, now + 3.5));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_target_open(
    tx: &Sender<ClientReply>,
    client: SpatialApiClient,
    session_id: String,
    request_seq: u64,
    point_key: String,
    space: Option<String>,
    reopen_restore: Option<ReopenRestore>,
    wake: Option<EventLoopProxy<WinitUserEvent>>,
) {
    let tx = tx.clone();
    thread::spawn(move || {
        let result = client
            .target_open(&TargetOpen {
                session_id: session_id.clone(),
                point_key: point_key.clone(),
                space,
            })
            .map(Box::new);
        let _ = tx.send(ClientReply::TargetOpened {
            session_id,
            request_seq,
            point_key,
            reopen_restore: reopen_restore.map(Box::new),
            result,
        });
        wake_window(wake.as_ref());
    });
}

fn spawn_target_close(client: SpatialApiClient, session_id: String, target_id: String) {
    thread::spawn(move || {
        let _ = client.target_close(&TargetClose {
            session_id,
            target_id,
        });
    });
}

fn spawn_target_fit_cancel(client: SpatialApiClient, session_id: String, target_id: String) {
    thread::spawn(move || {
        let _ = client.target_fit(&TargetFit {
            session_id,
            target_id,
            fit_id: String::new(),
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn spawn_save_pools(
    tx: &Sender<ClientReply>,
    client: SpatialApiClient,
    session_id: String,
    revision: u64,
    pools: Option<Vec<CrawlPool>>,
    filters: Option<DiscoveryFilters>,
    remove_id: Option<String>,
    wake: Option<EventLoopProxy<WinitUserEvent>>,
) {
    let tx = tx.clone();
    thread::spawn(move || {
        let result = client.discovery_pools(&SavePools {
            session_id: session_id.clone(),
            revision,
            pools,
            filters,
            remove_id,
        });
        let _ = tx.send(ClientReply::PoolsSaved { session_id, result });
        wake_window(wake.as_ref());
    });
}

#[allow(clippy::too_many_arguments)]
fn spawn_target_update_axes(
    tx: &Sender<ClientReply>,
    client: SpatialApiClient,
    session_id: String,
    request_seq: u64,
    target_id: String,
    frame_revision: u64,
    axes: TargetAxes,
    wake: Option<EventLoopProxy<WinitUserEvent>>,
) {
    let tx = tx.clone();
    thread::spawn(move || {
        let result = client
            .target_update_axes(&TargetUpdateAxes {
                session_id: session_id.clone(),
                target_id: target_id.clone(),
                frame_revision,
                axes,
            })
            .map(Box::new);
        let _ = tx.send(ClientReply::TargetAxesUpdated {
            session_id,
            request_seq,
            target_id,
            result,
        });
        wake_window(wake.as_ref());
    });
}

fn spawn_target_fit(
    tx: &Sender<ClientReply>,
    client: SpatialApiClient,
    session_id: String,
    target_id: String,
    fit_id: String,
    wake: Option<EventLoopProxy<WinitUserEvent>>,
) {
    let tx = tx.clone();
    thread::spawn(move || {
        let result = client
            .target_fit(&TargetFit {
                session_id: session_id.clone(),
                target_id: target_id.clone(),
                fit_id: fit_id.clone(),
            })
            .map(Box::new);
        let _ = tx.send(ClientReply::TargetFitPolled {
            session_id,
            target_id,
            fit_id,
            result,
        });
        wake_window(wake.as_ref());
    });
}

fn spawn_target_set(
    tx: &Sender<ClientReply>,
    client: SpatialApiClient,
    session_id: String,
    req: PendingTargetSet,
    wake: Option<EventLoopProxy<WinitUserEvent>>,
) {
    let tx = tx.clone();
    thread::spawn(move || {
        let result = client.target_set(&TargetSet {
            session_id: session_id.clone(),
            target_id: req.target_id.clone(),
            revision: req.revision,
            leased_revisions: Vec::new(),
            directions: req.directions,
            force: req.force,
        });
        let _ = tx.send(ClientReply::TargetSetDone {
            session_id,
            target_id: req.target_id,
            revision: req.revision,
            result,
        });
        wake_window(wake.as_ref());
    });
}

fn spawn_discovery_state(
    tx: &Sender<ClientReply>,
    client: SpatialApiClient,
    session_id: String,
    wake: Option<EventLoopProxy<WinitUserEvent>>,
) {
    let tx = tx.clone();
    thread::spawn(move || {
        let result = client.discovery_state(&session_id);
        let _ = tx.send(ClientReply::StateFetched { session_id, result });
        wake_window(wake.as_ref());
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_source_page_allows_only_http_and_https() {
        assert!(is_safe_http_url("https://example.org/post/123"));
        assert!(is_safe_http_url("http://localhost:8080/gallery"));
        assert!(!is_safe_http_url("file:///etc/passwd"));
        assert!(!is_safe_http_url("javascript:alert(1)"));
        assert!(!is_safe_http_url("data:text/html,hi"));
        assert!(!is_safe_http_url("not a url"));
    }

    fn info(id: &str) -> TargetSessionInfo {
        TargetSessionInfo {
            target_id: id.into(),
            frame_revision: 1,
            target_revision: 1,
            mean_neighbor_angle: 0.3,
            ..Default::default()
        }
    }

    fn reply(panel: &mut Panel, task: &mut DiscoveryClientTask, r: ClientReply) {
        handle_reply(r, panel, task, None, Some("s"), None, 0.0);
    }

    fn opened(request_seq: u64, point_key: &str, id: &str) -> ClientReply {
        ClientReply::TargetOpened {
            session_id: "s".into(),
            request_seq,
            point_key: point_key.into(),
            reopen_restore: None,
            result: Ok(Box::new(info(id))),
        }
    }

    #[test]
    fn rv_late_open_reply_for_previous_seed_is_dropped() {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.offer.semantic_target = true;
        p.open_target("A.png".into());
        p.open_target("B.png".into());
        let opens: Vec<(u64, String)> = p
            .drain_actions()
            .into_iter()
            .filter_map(|a| match a {
                DiscoveryUiAction::OpenTarget {
                    request_seq,
                    point_key,
                    ..
                } => Some((request_seq, point_key)),
                _ => None,
            })
            .collect();
        assert_eq!(opens.len(), 2);
        let (seq_a, key_a) = (&opens[0].0, opens[0].1.as_str());
        let (seq_b, key_b) = (&opens[1].0, opens[1].1.as_str());
        reply(&mut p, &mut t, opened(*seq_b, key_b, "session-of-B"));
        reply(&mut p, &mut t, opened(*seq_a, key_a, "session-of-A"));
        assert_eq!(
            (
                p.target.seed_key.as_deref(),
                p.target.session.as_ref().unwrap().target_id.as_str()
            ),
            (Some("B.png"), "session-of-B")
        );
    }

    #[test]
    fn rv_target_set_error_is_reported_and_not_retried_forever() {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.offer.semantic_target = true;
        p.open_target("A.png".into());
        let seq = p.target.open_request_seq;
        reply(&mut p, &mut t, opened(seq, "A.png", "a"));
        p.target.set_live_direction([1.0, 0.0, 0.0]);
        p.emit_target_set();
        request_start_search(&mut p);
        p.drain_actions();
        let mut resent = 0;
        for _ in 0..50 {
            reply(
                &mut p,
                &mut t,
                ClientReply::TargetSetDone {
                    session_id: "s".into(),
                    target_id: "a".into(),
                    revision: 1,
                    result: Err("boom".into()),
                },
            );
            resent += p
                .drain_actions()
                .iter()
                .filter(|a| matches!(a, DiscoveryUiAction::SetTarget { .. }))
                .count();
        }
        assert_eq!(resent, 0, "failed target_set resent on every failure");
        assert!(!p.pools.pending_start_after_flush);
        assert_eq!(p.target.note.as_deref(), Some("boom"));
        assert_eq!(
            p.review.toast.as_ref().map(|(m, _)| m.as_str()),
            Some("boom")
        );
    }

    #[test]
    fn rv_stale_frame_is_not_frame_limit() {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.offer.semantic_target = true;
        p.open_target("A.png".into());
        let seq = p.target.open_request_seq;
        reply(&mut p, &mut t, opened(seq, "A.png", "a"));
        let axis_seq = p.target.axis_request_seq;
        reply(
            &mut p,
            &mut t,
            ClientReply::TargetAxesUpdated {
                session_id: "s".into(),
                request_seq: axis_seq,
                target_id: "a".into(),
                result: Err("Stale frame revision".into()),
            },
        );
        assert!(
            !matches!(
                p.target.phase,
                TargetPhase::Error {
                    frame_limit: true,
                    ..
                }
            ),
            "{:?}",
            p.target.phase
        );
        // Real `FrameLimit:` error MUST still enter frame_limit error phase.
        reply(
            &mut p,
            &mut t,
            ClientReply::TargetAxesUpdated {
                session_id: "s".into(),
                request_seq: axis_seq,
                target_id: "a".into(),
                result: Err("FrameLimit: Axis history is full.".into()),
            },
        );
        assert!(matches!(
            p.target.phase,
            TargetPhase::Error {
                frame_limit: true,
                ..
            }
        ));
    }

    #[test]
    fn rv_superseded_axis_reply_after_sampler_cancel_is_dropped() {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.offer.semantic_target = true;
        p.open_target("A.png".into());
        let open_seq = p.target.open_request_seq;
        let mut sess = info("a");
        sess.axes.sampler = "pca".into();
        reply(
            &mut p,
            &mut t,
            ClientReply::TargetOpened {
                session_id: "s".into(),
                request_seq: open_seq,
                point_key: "A.png".into(),
                reopen_restore: None,
                result: Ok(Box::new(sess)),
            },
        );
        // Switch to umap, then cancel by re-picking pca before umap replies.
        p.target.axis_request_seq += 1;
        let stale_seq = p.target.axis_request_seq;
        p.target.pending_sampler = Some("umap".into());
        p.target.axis_request_seq += 1; // cancelled
        p.target.pending_sampler = None;
        let mut umap_reply = info("a");
        umap_reply.frame_revision = 2;
        umap_reply.axes.sampler = "umap".into();
        reply(
            &mut p,
            &mut t,
            ClientReply::TargetAxesUpdated {
                session_id: "s".into(),
                request_seq: stale_seq,
                target_id: "a".into(),
                result: Ok(Box::new(umap_reply)),
            },
        );
        assert_eq!(p.target.accepted_axes.sampler, "pca");
    }

    #[test]
    fn rv_quick_pool_edits_serialize_without_revision_conflict() {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        // Simulate first save already in flight and second queued.
        p.pools.pools_save_in_flight = true;
        t.pending_pools_saves.push_back(PendingPoolsSave {
            pools: Some(Vec::new()),
            filters: None,
            remove_id: Some("pool-b".into()),
        });
        // While save is in flight, a 1 Hz StateFetched must not clobber optimistic pools.
        p.pools.state_revision = 5;
        let saved_state = DiscoveryState {
            revision: 6,
            pools: Vec::new(),
            filters: DiscoveryFilters::default(),
            destinations: Vec::new(),
            jobs: Vec::new(),
            held: None,
        };
        reply(
            &mut p,
            &mut t,
            ClientReply::StateFetched {
                session_id: "s".into(),
                result: Ok(saved_state.clone()),
            },
        );
        assert_eq!(p.pools.state_revision, 5);
        // First PoolsSaved pops the next queued save and updates state_revision to 6.
        reply(
            &mut p,
            &mut t,
            ClientReply::PoolsSaved {
                session_id: "s".into(),
                result: Ok(saved_state),
            },
        );
        assert_eq!(p.pools.state_revision, 6);
        assert!(t.pending_pools_saves.is_empty());

        // Starting search while a filter save is in flight waits for PoolsSaved
        // so RequestPreview runs against the new pool revision without racing.
        p.pools.pools_save_in_flight = true;
        p.pools.pools = vec![spatial_api::PoolRow {
            from_catalog: false,
            label: "P".into(),
            summary: String::new(),
            display_identity: "https://example.org".into(),
            uses_query: false,
            provider_available: true,
            pool: CrawlPool {
                entry: spatial_api::SourceEntry {
                    plugin_id: "builtin:url-catalog".into(),
                    entry_id: "p1".into(),
                    config: Default::default(),
                },
                enabled: true,
            },
        }];
        p.drain_actions();
        request_start_search(&mut p);
        assert!(p.pools.pending_start_after_flush);
        assert!(
            p.drain_actions().is_empty(),
            "must wait for SavePools before requesting preview"
        );
        let updated_filters = DiscoveryFilters {
            image_short_side: 2048,
            video_short_side: 1080,
            min_megapixels: 4.0,
        };
        let pools_snapshot = p.pools.pools.clone();
        reply(
            &mut p,
            &mut t,
            ClientReply::PoolsSaved {
                session_id: "s".into(),
                result: Ok(DiscoveryState {
                    revision: 7,
                    pools: pools_snapshot,
                    filters: updated_filters,
                    destinations: Vec::new(),
                    jobs: Vec::new(),
                    held: None,
                }),
            },
        );
        assert!(!p.pools.pools_save_in_flight);
        assert_eq!(p.pools.state_revision, 7);
        assert_eq!(p.filters, updated_filters);
        assert!(
            p.drain_actions()
                .iter()
                .any(|action| matches!(action, DiscoveryUiAction::RequestPreview { .. })),
            "PoolsSaved must resume deferred search preview on the fresh revision"
        );
    }

    #[test]
    fn rv_slider_release_during_add_pool_never_overwrites_new_pool() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        // Exercise the exact `poll_discovery_client` ordering:
        // 1. Add Pool save is in flight at revision 2.
        // 2. Slider release queues a filter-only SavePools in `panel.actions`.
        // 3. Add Pool's `PoolsSaved` (revision 3, containing `p-new`) arrives BEFORE
        //    `panel.actions` is drained, advancing `state_revision` to 3 and clearing
        //    `pools_save_in_flight`.
        // 4. Draining `panel.actions` must dispatch the filter save at the FRESH
        //    revision 3 with `"pools"` omitted so the host accepts it and keeps `p-new`.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let next_filters = DiscoveryFilters {
            image_short_side: 2048,
            video_short_side: 2160,
            min_megapixels: 6.0,
        };
        let added_row = spatial_api::PoolRow {
            from_catalog: false,
            label: "Added".into(),
            summary: "page 1 · all".into(),
            display_identity: "https://example.org/new".into(),
            uses_query: false,
            provider_available: true,
            pool: CrawlPool {
                entry: spatial_api::SourceEntry {
                    plugin_id: "builtin:url-catalog".into(),
                    entry_id: "p-new".into(),
                    config: Default::default(),
                },
                enabled: true,
            },
        };
        let reply_state = DiscoveryState {
            revision: 4,
            pools: vec![added_row.clone()],
            filters: next_filters,
            destinations: Vec::new(),
            jobs: Vec::new(),
            held: None,
        };
        let reply_body = serde_json::to_string(&reply_state).unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = stream.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&raw[..pos]);
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if raw.len() >= pos + 4 + content_len {
                        let body = raw[pos + 4..pos + 4 + content_len].to_vec();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            reply_body.len(),
                            reply_body
                        );
                        stream.write_all(resp.as_bytes()).unwrap();
                        return serde_json::from_slice::<serde_json::Value>(&body).unwrap();
                    }
                }
            }
            panic!("incomplete HTTP request");
        });

        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.pools.state_revision = 2;
        p.pools.pools_save_in_flight = true;

        // Slider release while Add Pool is still in flight.
        p.change_shared_filters(next_filters, 1.0);

        // Add Pool reply lands BEFORE `panel.actions` is drained.
        reply(
            &mut p,
            &mut t,
            ClientReply::PoolsSaved {
                session_id: "s".into(),
                result: Ok(DiscoveryState {
                    revision: 3,
                    pools: vec![added_row],
                    filters: DiscoveryFilters::default(),
                    destinations: Vec::new(),
                    jobs: Vec::new(),
                    held: None,
                }),
            },
        );
        assert!(!p.pools.pools_save_in_flight);
        assert_eq!(p.pools.state_revision, 3);
        assert_eq!(p.pools.pools.len(), 1);
        assert_eq!(
            p.filters, next_filters,
            "Add Pool acknowledgement must not roll back the queued slider value before dispatch"
        );

        // Now dispatch the queued slider save through the real `dispatch_api_action` path.
        let client = SpatialApiClient::new(format!("http://{addr}"));
        let mut preview_loader = DiscoveryPreviewLoader::default();
        let temp_dir = DiscoveryTempDir::default();
        let mut tex_bank = PreviewTextureBank::default();
        for action in p.drain_actions() {
            dispatch_api_action(
                action,
                &mut p,
                &mut t,
                &mut preview_loader,
                &temp_dir,
                &mut tex_bank,
                &client,
                "s",
                None,
            );
        }
        assert!(p.pools.pools_save_in_flight);
        let sent_json = server.join().unwrap();
        assert_eq!(
            sent_json["revision"].as_u64(),
            Some(3),
            "dispatched filter save must use the post-acknowledgement revision 3, got {sent_json}"
        );
        assert!(
            sent_json.get("pools").is_none(),
            "filter-only save must omit `pools` so the newly added pool is preserved: {sent_json}"
        );
        let msg =
            t.rx.recv_timeout(std::time::Duration::from_secs(2))
                .unwrap();
        reply(&mut p, &mut t, msg);
        assert!(!p.pools.pools_save_in_flight);
        assert_eq!(p.pools.state_revision, 4);
        assert_eq!(p.filters, next_filters);
        assert_eq!(p.pools.pools.len(), 1);
        assert_eq!(p.pools.pools[0].pool.entry.entry_id, "p-new");

        // Session reset clears the single pools_save_in_flight flag and deferred start.
        p.pools.pools_save_in_flight = true;
        p.pools.pending_start_after_flush = true;
        t.reset_for_session(Some("new-session"), &mut p);
        assert!(!p.pools.pools_save_in_flight);
        assert!(!p.pools.pending_start_after_flush);
        assert!(t.pending_pools_saves.is_empty());
    }

    #[test]
    fn rv_late_state_poll_never_reverts_acknowledged_filters_in_either_order() {
        let updated = DiscoveryFilters {
            image_short_side: 3072,
            video_short_side: 4320,
            min_megapixels: 8.0,
        };
        let old_state = DiscoveryState {
            revision: 5,
            pools: Vec::new(),
            filters: DiscoveryFilters::default(),
            destinations: Vec::new(),
            jobs: Vec::new(),
            held: None,
        };
        let ack_state = DiscoveryState {
            revision: 6,
            pools: Vec::new(),
            filters: updated,
            destinations: Vec::new(),
            jobs: Vec::new(),
            held: None,
        };

        // Order A: PoolsSaved lands first (rev 6), then a stale StateFetched (rev 5) arrives late.
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.pools.state_revision = 5;
        p.pools.pools_save_in_flight = true;
        p.set_shared_filters_local(updated);
        reply(
            &mut p,
            &mut t,
            ClientReply::PoolsSaved {
                session_id: "s".into(),
                result: Ok(ack_state.clone()),
            },
        );
        assert!(!p.pools.pools_save_in_flight);
        assert_eq!((p.pools.state_revision, p.filters), (6, updated));
        reply(
            &mut p,
            &mut t,
            ClientReply::StateFetched {
                session_id: "s".into(),
                result: Ok(old_state.clone()),
            },
        );
        assert_eq!(
            (p.pools.state_revision, p.filters),
            (6, updated),
            "stale StateFetched after PoolsSaved must not revert acknowledged filters"
        );

        // Order B: StateFetched (rev 5) arrives while save is still in flight, then PoolsSaved (rev 6).
        let (mut p2, mut t2) = (Panel::default(), DiscoveryClientTask::default());
        p2.pools.state_revision = 5;
        p2.pools.pools_save_in_flight = true;
        p2.set_shared_filters_local(updated);
        reply(
            &mut p2,
            &mut t2,
            ClientReply::StateFetched {
                session_id: "s".into(),
                result: Ok(old_state),
            },
        );
        assert_eq!((p2.pools.state_revision, p2.filters), (5, updated));
        reply(
            &mut p2,
            &mut t2,
            ClientReply::PoolsSaved {
                session_id: "s".into(),
                result: Ok(ack_state),
            },
        );
        assert_eq!((p2.pools.state_revision, p2.filters), (6, updated));
    }

    #[test]
    fn rv_cancel_already_finished_is_clean_finish_without_toast() {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.pools.cancelling_task_id = Some("job-1".into());
        p.pools.job = Some(DiscoveryJob {
            task_id: "job-1".into(),
            usage: Default::default(),
            budget: Default::default(),
            elapsed_ms: 1000,
            staged: 4,
            skipped: 0,
            message: String::new(),
            finished: false,
            cancelled: false,
            error: None,
            pools: Vec::new(),
        });
        reply(
            &mut p,
            &mut t,
            ClientReply::CancelSent {
                session_id: "s".into(),
                task_id: "job-1".into(),
                result: Err("Search already finished".into()),
            },
        );
        assert!(p.review.toast.is_none());
        assert!(p.pools.cancelling_task_id.is_none());
        assert!(p.pools.job.as_ref().unwrap().finished);
        assert!(p
            .drain_actions()
            .iter()
            .any(|a| matches!(a, DiscoveryUiAction::RefreshState)));
    }

    #[test]
    fn rv_empty_review_fills_when_pending_or_job_staged_rises() {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.workspace = DiscoveryWorkspace::Review;
        assert!(p.review.items.is_empty());
        p.pending = 3;
        maybe_refresh_review_on_growth(&mut p, &mut t);
        let fetches = p
            .drain_actions()
            .iter()
            .filter(|a| matches!(a, DiscoveryUiAction::FetchReviewPage { reset: true, .. }))
            .count();
        assert_eq!(fetches, 1, "empty Review must fetch when pending rises");

        // Also triggers when active job staged count increases even if stream pending hasn't ticked yet.
        p.review.page_in_flight = false;
        p.pools.job = Some(DiscoveryJob {
            task_id: "job-2".into(),
            usage: Default::default(),
            budget: Default::default(),
            elapsed_ms: 500,
            staged: 5,
            skipped: 0,
            message: String::new(),
            finished: false,
            cancelled: false,
            error: None,
            pools: Vec::new(),
        });
        maybe_refresh_review_on_growth(&mut p, &mut t);
        let fetches2 = p
            .drain_actions()
            .iter()
            .filter(|a| matches!(a, DiscoveryUiAction::FetchReviewPage { reset: true, .. }))
            .count();
        assert_eq!(
            fetches2, 1,
            "empty Review must fetch when active job stages items"
        );
    }

    #[test]
    fn rv_provider_restart_preserves_mix_and_target_id() {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        let offer_on = spatial_api::DiscoveryOffer {
            crawlers: vec![],
            semantic_target: true,
            batch_commit: true,
        };
        let offer_off = spatial_api::DiscoveryOffer {
            crawlers: vec![],
            semantic_target: false,
            batch_commit: true,
        };
        p.offer = offer_on.clone();
        p.open_target("seed.png".into());
        let seq = p.target.open_request_seq;
        reply(&mut p, &mut t, opened(seq, "seed.png", "target-keep"));
        p.target.set_live_direction([1.0, 0.0, 0.0]);
        assert!(p.target.add_direction());
        p.target.set_live_direction([0.0, 1.0, 0.0]);
        p.drain_actions();

        // Provider drops -> ProviderLost, Mix intact.
        apply_offer_update(&mut p, &offer_off);
        assert_eq!(p.target.phase, TargetPhase::ProviderLost);
        assert_eq!(p.target.directions.len(), 2);

        // Provider comes back -> Ready with existing target_id and Mix intact, NO OpenTarget!
        apply_offer_update(&mut p, &offer_on);
        assert_eq!(p.target.phase, TargetPhase::Ready);
        assert_eq!(p.target.directions.len(), 2);
        assert_eq!(p.target.session.as_ref().unwrap().target_id, "target-keep");
        let actions = p.drain_actions();
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, DiscoveryUiAction::OpenTarget { .. })),
            "provider restart must NOT open a blank target and wipe the Mix: {actions:?}"
        );
    }

    // ---- Round 2 regression tests (N1, N3, N4) ----

    /// Stand-in provider enforcing the real host rule: `frame_revision` must match exactly.
    fn r2_provider() -> (
        SpatialApiClient,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let out = log.clone();
        thread::spawn(move || {
            let mut frames = 1u64;
            let mut accepted = TargetAxes {
                sampler: "pca".into(),
                ..Default::default()
            };
            for s in l.incoming() {
                let mut s = s.unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0u8; 65536];
                let body = loop {
                    let n = s.read(&mut tmp).unwrap();
                    buf.extend_from_slice(&tmp[..n]);
                    let t = String::from_utf8_lossy(&buf).to_string();
                    if let Some(h) = t.find("\r\n\r\n") {
                        let len: usize = t
                            .to_ascii_lowercase()
                            .lines()
                            .find_map(|line| {
                                line.strip_prefix("content-length:")
                                    .map(|v| v.trim().parse().unwrap())
                            })
                            .unwrap_or(0);
                        if buf.len() >= h + 4 + len {
                            break t[h + 4..].to_owned();
                        }
                    }
                    if n == 0 {
                        break String::new();
                    }
                };
                let head = String::from_utf8_lossy(&buf)
                    .lines()
                    .next()
                    .unwrap()
                    .to_owned();
                let (code, reply) = if head.contains("update_axes") {
                    let r: TargetUpdateAxes = serde_json::from_str(&body).unwrap();
                    if r.frame_revision != frames {
                        out.lock().unwrap().push(format!(
                            "REJECT rev {} (host at {frames}) x_neg={} sampler={}",
                            r.frame_revision, r.axes.x_neg, r.axes.sampler
                        ));
                        (400, r#"{"error":"Stale frame revision"}"#.to_owned())
                    } else {
                        frames += 1;
                        accepted = r.axes.clone();
                        out.lock().unwrap().push(format!(
                            "ACCEPT -> rev {frames} x_neg={} sampler={}",
                            r.axes.x_neg, r.axes.sampler
                        ));
                        let mut i = info("a");
                        i.frame_revision = frames;
                        i.axes = accepted.clone();
                        (200, serde_json::to_string(&i).unwrap())
                    }
                } else {
                    out.lock().unwrap().push(format!("{head} {body}"));
                    let mut i = info("a");
                    i.frame_revision = frames;
                    i.axes = accepted.clone();
                    (200, serde_json::to_string(&i).unwrap())
                };
                let _ = write!(
                    s,
                    "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                );
            }
        });
        (SpatialApiClient::new(url), log)
    }

    fn r2_edit(p: &mut Panel, axes: TargetAxes) {
        p.target.axis_request_seq += 1;
        p.target.axis_commit_in_flight = true;
        let a = DiscoveryUiAction::UpdateTargetAxes {
            request_seq: p.target.axis_request_seq,
            target_id: "a".into(),
            frame_revision: p.target.current_frame_revision(),
            axes,
        };
        p.push_action(a);
    }

    fn r2_dispatch(p: &mut Panel, t: &mut DiscoveryClientTask, c: &SpatialApiClient) {
        let (mut l, d, mut b) = (
            DiscoveryPreviewLoader::default(),
            DiscoveryTempDir::default(),
            PreviewTextureBank::default(),
        );
        for a in p.drain_actions() {
            if matches!(
                a,
                DiscoveryUiAction::UpdateTargetAxes { .. }
                    | DiscoveryUiAction::PollTargetFit { .. }
            ) {
                dispatch_api_action(a, p, t, &mut l, &d, &mut b, c, "s", None);
            }
        }
    }

    fn r2_pump(p: &mut Panel, t: &mut DiscoveryClientTask, c: &SpatialApiClient) {
        while let Ok(r) = t.rx.recv_timeout(std::time::Duration::from_millis(600)) {
            handle_reply(r, p, t, Some(c), Some("s"), None, 0.0);
            r2_dispatch(p, t, c);
        }
    }

    fn r2_open() -> (Panel, DiscoveryClientTask) {
        let (mut p, mut t) = (Panel::default(), DiscoveryClientTask::default());
        p.offer.semantic_target = true;
        p.open_target("A.png".into());
        let seq = p.target.open_request_seq;
        let mut i = info("a");
        i.axes.sampler = "pca".into();
        reply(
            &mut p,
            &mut t,
            ClientReply::TargetOpened {
                session_id: "s".into(),
                request_seq: seq,
                point_key: "A.png".into(),
                reopen_restore: None,
                result: Ok(Box::new(i)),
            },
        );
        p.drain_actions();
        (p, t)
    }

    fn r2_axes(sampler: &str, x: &str) -> TargetAxes {
        TargetAxes {
            sampler: sampler.into(),
            x_neg: x.into(),
            ..Default::default()
        }
    }

    #[test]
    fn r2_second_axis_edit_while_first_in_flight_is_applied() {
        let (c, log) = r2_provider();
        let (mut p, mut t) = r2_open();
        r2_edit(&mut p, r2_axes("pca", "moon"));
        r2_dispatch(&mut p, &mut t, &c);
        r2_edit(&mut p, r2_axes("pca", "moonlit"));
        r2_dispatch(&mut p, &mut t, &c);
        r2_pump(&mut p, &mut t, &c);
        r2_edit(&mut p, r2_axes("pca", "sunlit"));
        r2_dispatch(&mut p, &mut t, &c);
        r2_pump(&mut p, &mut t, &c);
        let log = log.lock().unwrap().clone();
        assert_eq!(
            p.target.accepted_axes.x_neg,
            "sunlit",
            "viewer rev {} note {:?}\n{log:#?}",
            p.target.current_frame_revision(),
            p.target.note
        );
    }

    #[test]
    fn r2_edit_after_cancelling_an_instant_sampler_switch_works() {
        let (c, log) = r2_provider();
        let (mut p, mut t) = r2_open();
        r2_edit(&mut p, r2_axes("umap", ""));
        r2_dispatch(&mut p, &mut t, &c);
        p.target.axis_request_seq += 1;
        p.target.axis_commit_in_flight = false;
        p.push_action(DiscoveryUiAction::PollTargetFit {
            target_id: "a".into(),
            fit_id: String::new(),
        });
        r2_dispatch(&mut p, &mut t, &c);
        r2_pump(&mut p, &mut t, &c);
        r2_edit(&mut p, r2_axes("pca", "moonlit"));
        r2_dispatch(&mut p, &mut t, &c);
        r2_pump(&mut p, &mut t, &c);
        let log = log.lock().unwrap().clone();
        assert_eq!(
            p.target.accepted_axes.x_neg,
            "moonlit",
            "viewer rev {} note {:?}\n{log:#?}",
            p.target.current_frame_revision(),
            p.target.note
        );
    }

    #[test]
    fn r2_failed_set_does_not_drop_a_newer_queued_set() {
        let (mut p, mut t) = r2_open();
        t.set_in_flight = true;
        p.target.target_set_in_flight = true;
        t.pending_set = Some(PendingTargetSet {
            target_id: "a".into(),
            revision: 9,
            directions: vec![],
            force: 1.0,
        });
        let (c, log) = r2_provider();
        handle_reply(
            ClientReply::TargetSetDone {
                session_id: "s".into(),
                target_id: "a".into(),
                revision: 8,
                result: Err("timed out".into()),
            },
            &mut p,
            &mut t,
            Some(&c),
            Some("s"),
            None,
            0.0,
        );
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(
            !log.lock().unwrap().is_empty(),
            "newest direction never sent"
        );
    }

    // ---- Round 3 F1 regression tests ----

    #[test]
    fn f1_aim_during_cancel_restore_stays_in_displayed_frame() {
        let (c, _log) = r2_provider();
        let (mut p, mut t) = r2_open();
        // Start instant UMAP switch (seq 1), then cancel back to PCA (seq 2) before reply.
        r2_edit(&mut p, r2_axes("umap", ""));
        r2_dispatch(&mut p, &mut t, &c);
        p.target.axis_request_seq += 1;
        p.target.axis_commit_in_flight = false;
        let cancel_seq = p.target.axis_request_seq;
        // Receive the superseded UMAP reply (host installed frame 2) while restore starts.
        let mut umap_reply = info("a");
        umap_reply.frame_revision = 2;
        umap_reply.axes = r2_axes("umap", "");
        handle_reply(
            ClientReply::TargetAxesUpdated {
                session_id: "s".into(),
                request_seq: cancel_seq - 1,
                target_id: "a".into(),
                result: Ok(Box::new(umap_reply)),
            },
            &mut p,
            &mut t,
            Some(&c),
            Some("s"),
            None,
            0.0,
        );
        // Displayed frame is still PCA (frame 1); aiming right now MUST tag frame 1!
        assert_eq!(p.target.current_frame_revision(), 1);
        p.target.set_live_direction([1.0, 0.0, 0.0]);
        assert_eq!(
            p.target.live_row().unwrap().frame_revision,
            1,
            "aim during cancel restore was tagged with UMAP frame 2"
        );
        // After the restore settles on PCA frame 3, the existing aim stays tagged frame 1.
        r2_pump(&mut p, &mut t, &c);
        assert_eq!(p.target.live_row().unwrap().frame_revision, 1);
    }

    #[test]
    fn f1_aim_during_queued_second_edit_stays_in_displayed_frame() {
        let (c, _log) = r2_provider();
        let (mut p, mut t) = r2_open();
        // First edit (seq 1) in flight, second edit (seq 2) queued.
        r2_edit(&mut p, r2_axes("pca", "moon"));
        r2_dispatch(&mut p, &mut t, &c);
        r2_edit(&mut p, r2_axes("pca", "moonlit"));
        r2_dispatch(&mut p, &mut t, &c);
        // Receive superseded first reply (frame 2) which immediately dispatches second edit.
        let mut first_reply = info("a");
        first_reply.frame_revision = 2;
        first_reply.axes = r2_axes("pca", "moon");
        handle_reply(
            ClientReply::TargetAxesUpdated {
                session_id: "s".into(),
                request_seq: p.target.axis_request_seq - 1,
                target_id: "a".into(),
                result: Ok(Box::new(first_reply)),
            },
            &mut p,
            &mut t,
            Some(&c),
            Some("s"),
            None,
            0.0,
        );
        // While second edit is in flight, UI still shows frame 1 -> aim MUST tag frame 1.
        assert_eq!(p.target.current_frame_revision(), 1);
        p.target.set_live_direction([0.0, 1.0, 0.0]);
        assert_eq!(
            p.target.live_row().unwrap().frame_revision,
            1,
            "aim during queued second edit was tagged with unaccepted frame 2"
        );
    }

    #[test]
    fn f1_aim_after_failed_restore_stays_in_displayed_frame_and_next_edit_succeeds() {
        let (c, log) = r2_provider();
        let (mut p, mut t) = r2_open();
        // First apply an instant switch on the stand-in provider so host moves to frame 2.
        r2_edit(&mut p, r2_axes("umap", ""));
        r2_dispatch(&mut p, &mut t, &c);
        let first_reply =
            t.rx.recv_timeout(std::time::Duration::from_millis(600))
                .unwrap();
        // Cancel before handling the reply.
        p.target.axis_request_seq += 1;
        p.target.axis_commit_in_flight = false;
        let restore_seq = p.target.axis_request_seq;
        // Handle superseded reply without client (simulate restore dispatched separately and failing).
        handle_reply(first_reply, &mut p, &mut t, None, Some("s"), None, 0.0);
        // Simulate restore failure.
        handle_reply(
            ClientReply::TargetAxesUpdated {
                session_id: "s".into(),
                request_seq: restore_seq,
                target_id: "a".into(),
                result: Err("temporary network error".into()),
            },
            &mut p,
            &mut t,
            Some(&c),
            Some("s"),
            None,
            0.0,
        );
        // UI still shows PCA (frame 1), so aims stay tagged frame 1!
        assert_eq!(p.target.current_frame_revision(), 1);
        p.target.set_live_direction([0.0, 0.0, 1.0]);
        assert_eq!(p.target.live_row().unwrap().frame_revision, 1);
        // Next axis edit must still send host_frame (2) and succeed on the stand-in provider!
        r2_edit(&mut p, r2_axes("pca", "sunlit"));
        r2_dispatch(&mut p, &mut t, &c);
        r2_pump(&mut p, &mut t, &c);
        let log = log.lock().unwrap().clone();
        assert_eq!(
            p.target.accepted_axes.x_neg, "sunlit",
            "next edit after failed restore failed:\n{log:#?}"
        );
    }
}
