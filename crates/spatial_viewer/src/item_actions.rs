//! Item actions: what a host's plugins offer in a billboard's menu.
//!
//! The host publishes a catalog of actions (`GET /actions/catalog`), each
//! with a predicate over capability bits that decides which items it applies
//! to. The viewer evaluates that locally against the item's `caps`, so a menu
//! opens with no round trip. An action marked `dynamic_state` is also asked
//! about per item as the menu opens (`GET /items/{key}/actions`), and a job
//! it starts reports progress on the stream, which the menu shows live.
//!
//! An action answers with typed effects. They go through [`EffectEngine`],
//! which decides what each may do; nothing here acts on the machine without
//! its leave. An action that declares an effect this viewer does not know is
//! never shown.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use bevy::{
    ecs::system::SystemParam,
    prelude::*,
    winit::{EventLoopProxyWrapper, WinitUserEvent},
};
use crossbeam_channel::{bounded, Receiver, TryRecvError};
use spatial_api::{
    ActionCatalogResponse, ActionDescriptor, ActionEntryKind, ActionExecuteRequest,
    ActionExecuteResponse, ActionJobState, ActionJobStatus, ActionTargetScope, ControlValue,
    ControlValues, EffectKind, PluginRuntimeKind, ProjectionPoint, SourceEntry, SpatialApiClient,
    TypedEffect, UrlCatalog, WebMedia,
};
use spatial_viewer_ui::{
    ContextMenu, ContextMenuItem, ContextMenuModel, ContextMenuSection, ControlPanelState,
    DownloadSettings, PluginsPanel, StartMenuState, ViewerNotices,
};

use crate::billboard_menu::{
    open_in_default_app, open_url_in_browser, reveal_in_file_browser, BillboardMenuCommand,
    BillboardMenuTarget, ClipboardHandle,
};
use crate::download_folder::download_directory;
use crate::effects::{
    same_sources, EffectContext, EffectEngine, EffectOutcome, PendingConfirmation, SideEffect,
    SourceChange,
};
use crate::session_stream::SessionStreamTask;
use crate::sources_store::{legacy_url_catalogs, local_roots};
use crate::ExplorerScene;

/// Longest failure detail a menu row shows.
const DETAIL_CHARS: usize = 80;
/// How long after a failed catalog fetch the next one may go out.
const CATALOG_RETRY: Duration = Duration::from_secs(2);

/// What a picked menu row asks of the actions.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ItemActionCommand {
    /// Runs an action. A toggle carries its new value.
    Execute {
        action_id: String,
        value: Option<bool>,
    },
    /// Stops a running job.
    Cancel { job_id: String },
    /// Shows a finished job's result in the file browser.
    RevealResult { job_id: String },
    /// The answer to a question put to the user.
    Answer { id: u64, allow: bool },
    /// Returns to the sources before the last `open_sources`.
    GoBack,
}

/// Whether an action is something this viewer can show and run: its entry
/// kind, scope and every effect it declares are known.
pub(crate) fn is_supported(action: &ActionDescriptor) -> bool {
    action.kind != ActionEntryKind::Unknown
        && action.scope != ActionTargetScope::Unknown
        && !action.effects.contains(&EffectKind::Unknown)
}

/// The catalog's actions that apply to an item of `scope` whose capability
/// bits are `caps`, with the per-item answer laid over each action that has
/// live state. Unsupported actions never appear.
pub(crate) fn visible_actions(
    catalog: &[ActionDescriptor],
    live: Option<&[ActionDescriptor]>,
    scope: ActionTargetScope,
    caps: &[u16],
    cap_table: &[String],
) -> Vec<ActionDescriptor> {
    catalog
        .iter()
        .filter(|action| is_supported(action))
        .filter(|action| action.scope == scope)
        .filter(|action| action.when.evaluate(caps, cap_table))
        .map(|action| {
            let overlay = action
                .dynamic_state
                .then(|| live.and_then(|live| live.iter().find(|item| item.id == action.id)))
                .flatten()
                .filter(|item| is_supported(item));
            match overlay {
                Some(item) => ActionDescriptor {
                    label: item.label.clone(),
                    kind: item.kind,
                    value: item.value.clone(),
                    disabled: item.disabled,
                    hidden: item.hidden,
                    state_authoritative: item.state_authoritative,
                    job_state: item.job_state.clone(),
                    ..action.clone()
                },
                None => action.clone(),
            }
        })
        .filter(|action| !action.hidden)
        .collect()
}

/// The newest state of a job an action started.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct JobRecord {
    pub job_id: String,
    pub point_key: Option<String>,
    pub action_id: String,
    pub state: ActionJobState,
}

fn percent(progress: f32) -> String {
    format!("{:.0}%", (progress.clamp(0.0, 1.0) * 100.0))
}

fn cut(text: &str, chars: usize) -> String {
    text.chars().take(chars).collect()
}

/// The menu rows for one action, given the job it last started for this
/// item, if any.
pub(crate) fn action_items(
    action: &ActionDescriptor,
    job: Option<&JobRecord>,
) -> Vec<ContextMenuItem<BillboardMenuCommand>> {
    let command = |command| BillboardMenuCommand::Action(command);
    let execute = |value| {
        command(ItemActionCommand::Execute {
            action_id: action.id.clone(),
            value,
        })
    };
    if let Some(job) = job {
        match job.state.status {
            ActionJobStatus::Running => {
                let label = job
                    .state
                    .label
                    .clone()
                    .unwrap_or_else(|| "Working...".to_owned());
                let value = job
                    .state
                    .progress
                    .map(percent)
                    .or_else(|| job.state.detail.clone())
                    .unwrap_or_default();
                return vec![
                    ContextMenuItem::Info {
                        label,
                        value: cut(&value, DETAIL_CHARS),
                    },
                    ContextMenuItem::Action {
                        label: "Cancel".to_owned(),
                        command: command(ItemActionCommand::Cancel {
                            job_id: job.job_id.clone(),
                        }),
                    },
                ];
            }
            ActionJobStatus::Completed => {
                let label = job.state.label.clone();
                return vec![match &job.state.result_path {
                    Some(_) => ContextMenuItem::Action {
                        label: label.unwrap_or_else(|| "Show in file browser".to_owned()),
                        command: command(ItemActionCommand::RevealResult {
                            job_id: job.job_id.clone(),
                        }),
                    },
                    None => ContextMenuItem::Info {
                        label: label.unwrap_or_else(|| action.label.clone()),
                        value: "Done".to_owned(),
                    },
                }];
            }
            ActionJobStatus::Failed => {
                let reason = job
                    .state
                    .detail
                    .clone()
                    .unwrap_or_else(|| "Failed".to_owned());
                return vec![
                    ContextMenuItem::Info {
                        label: format!("{} failed", action.label),
                        value: cut(&reason, DETAIL_CHARS),
                    },
                    ContextMenuItem::Action {
                        label: job
                            .state
                            .label
                            .clone()
                            .unwrap_or_else(|| "Try again".to_owned()),
                        command: execute(None),
                    },
                ];
            }
            ActionJobStatus::Cancelled => {
                return vec![
                    ContextMenuItem::Info {
                        label: action.label.clone(),
                        value: "Cancelled".to_owned(),
                    },
                    ContextMenuItem::Action {
                        label: job
                            .state
                            .label
                            .clone()
                            .unwrap_or_else(|| "Try again".to_owned()),
                        command: execute(None),
                    },
                ];
            }
            ActionJobStatus::Unknown => {}
        }
    }
    if action.disabled {
        return vec![ContextMenuItem::Info {
            label: action.label.clone(),
            value: action
                .value
                .clone()
                .unwrap_or_else(|| "Unavailable".to_owned()),
        }];
    }
    vec![match action.kind {
        ActionEntryKind::Action => ContextMenuItem::Action {
            label: action.label.clone(),
            command: execute(None),
        },
        ActionEntryKind::Toggle => {
            let on = matches!(action.value.as_deref(), Some("true" | "on" | "1"));
            ContextMenuItem::Toggle {
                label: action.label.clone(),
                on,
                command: execute(Some(!on)),
            }
        }
        // A choice or stepper needs its options, which an entry does not
        // carry: it shows what it holds.
        ActionEntryKind::Choice | ActionEntryKind::Stepper | ActionEntryKind::Info => {
            ContextMenuItem::Info {
                label: action.label.clone(),
                value: action.value.clone().unwrap_or_default(),
            }
        }
        ActionEntryKind::Unknown => return Vec::new(),
    }]
}

/// The menu sections of `actions`, one per heading in the order headings
/// first appear.
pub(crate) fn action_sections(
    actions: &[ActionDescriptor],
    job_of: impl Fn(&str) -> Option<JobRecord>,
) -> Vec<ContextMenuSection<BillboardMenuCommand>> {
    let mut sections: Vec<ContextMenuSection<BillboardMenuCommand>> = Vec::new();
    for action in actions {
        let items = action_items(action, job_of(&action.id).as_ref());
        if items.is_empty() {
            continue;
        }
        let heading = (!action.section.is_empty()).then(|| action.section.clone());
        match sections
            .iter_mut()
            .find(|section| section.heading == heading)
        {
            Some(section) => section.items.extend(items),
            None => sections.push(ContextMenuSection { heading, items }),
        }
    }
    sections
}

/// The question a confirmation puts to the user.
pub(crate) fn confirmation_model(
    pending: &PendingConfirmation,
) -> ContextMenuModel<BillboardMenuCommand> {
    let answer = |allow| {
        BillboardMenuCommand::Action(ItemActionCommand::Answer {
            id: pending.id,
            allow,
        })
    };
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
                        label: "Allow".to_owned(),
                        command: answer(true),
                    },
                    ContextMenuItem::Action {
                        label: "Cancel".to_owned(),
                        command: answer(false),
                    },
                ],
            },
        ],
    }
}

type CatalogReply = Result<ActionCatalogResponse, String>;

struct Execution {
    action: ActionDescriptor,
    point_keys: Vec<String>,
    reply: Receiver<Result<ActionExecuteResponse, String>>,
}

enum CatalogState {
    NotAsked,
    Loading(Receiver<CatalogReply>),
    Ready,
    /// When the last fetch failed.
    Failed(Instant),
}

enum LegacyDownload {
    Running(Receiver<Result<String, String>>),
    Saved(String),
    Failed(String),
}

/// The host's actions, the jobs they started, and the rules effects run by.
#[derive(Resource)]
pub(crate) struct ItemActions {
    supported: bool,
    legacy_downloads: HashMap<String, LegacyDownload>,
    session_id: Option<String>,
    catalog: Vec<ActionDescriptor>,
    state: CatalogState,
    /// Per-item answers for actions with live state, by point key.
    live: HashMap<String, Vec<ActionDescriptor>>,
    /// Per-item questions in flight: the key, the [`Self::clock`] reading
    /// when it was asked, and where the answer arrives.
    live_fetches: Vec<(String, u64, Receiver<CatalogReply>)>,
    /// Last committed control values observed on the active panel so layout or
    /// axis edits drop stale cached per-item action descriptors.
    last_committed_controls: Option<ControlValues>,
    live_dirty: bool,
    jobs: HashMap<String, JobRecord>,
    /// Counts job updates and live questions, so an answer can tell the jobs
    /// it already knew about from the ones that began after it was asked.
    clock: u64,
    job_stamps: HashMap<String, u64>,
    executions: Vec<Execution>,
    pub(crate) engine: EffectEngine,
    /// Where a question to the user opens: where the last click that ran an
    /// action was.
    anchor: Vec2,
    asked: Option<u64>,
    queue: Vec<Vec<SideEffect>>,
}

impl Default for ItemActions {
    fn default() -> Self {
        Self {
            supported: false,
            legacy_downloads: HashMap::new(),
            session_id: None,
            catalog: Vec::new(),
            state: CatalogState::NotAsked,
            live: HashMap::new(),
            live_fetches: Vec::new(),
            last_committed_controls: None,
            live_dirty: false,
            jobs: HashMap::new(),
            clock: 0,
            job_stamps: HashMap::new(),
            executions: Vec::new(),
            engine: EffectEngine::default(),
            anchor: Vec2::ZERO,
            asked: None,
            queue: Vec::new(),
        }
    }
}

impl ItemActions {
    pub(crate) fn new(supported: bool) -> Self {
        Self {
            supported,
            ..Self::default()
        }
    }

    pub(crate) fn legacy_web_section(
        &self,
        settings_key: &str,
        web: &WebMedia,
    ) -> Option<ContextMenuSection<BillboardMenuCommand>> {
        if self.supported {
            return None;
        }
        let action = |label: &str, command| ContextMenuItem::Action {
            label: label.to_owned(),
            command,
        };
        let mut items = Vec::new();
        if web.links_to.is_some() {
            items.push(action(
                "Open linked page",
                BillboardMenuCommand::OpenLinkedPage,
            ));
        }
        match self.legacy_downloads.get(settings_key) {
            Some(LegacyDownload::Running(_)) => items.push(ContextMenuItem::Info {
                label: "Download".to_owned(),
                value: "Saving...".to_owned(),
            }),
            Some(LegacyDownload::Saved(_)) => items.push(action(
                "Show download in file browser",
                BillboardMenuCommand::RevealDownload,
            )),
            state => {
                if let Some(LegacyDownload::Failed(error)) = state {
                    items.push(ContextMenuItem::Info {
                        label: "Download failed".to_owned(),
                        value: cut(error, DETAIL_CHARS),
                    });
                }
                items.push(action(
                    if web.streamed {
                        "Download video"
                    } else {
                        "Download file"
                    },
                    BillboardMenuCommand::Download,
                ));
            }
        }
        items.push(action(
            "Copy source address",
            BillboardMenuCommand::CopySourceAddress,
        ));
        Some(ContextMenuSection {
            heading: Some("Web".into()),
            items,
        })
    }

    pub(crate) fn remember_anchor(&mut self, anchor: Vec2) {
        self.anchor = anchor;
    }

    /// Forgets what a host said, as a new connection does.
    fn forget_host(&mut self) {
        self.engine.roots.set_host_download_directory(None);
        self.catalog.clear();
        self.state = CatalogState::NotAsked;
        self.live.clear();
        self.live_fetches.clear();
        self.last_committed_controls = None;
        self.live_dirty = false;
        self.jobs.clear();
        self.job_stamps.clear();
        self.executions.clear();
    }

    pub(crate) fn mark_live_dirty(&mut self) {
        self.live_dirty = true;
    }

    /// Invalidates cached per-item live action descriptors. When a billboard
    /// menu is currently open, keeps its last answer on screen to avoid
    /// flicker while immediately refetching fresh live state for that item.
    pub(crate) fn invalidate_live(
        &mut self,
        open_point_key: Option<&str>,
        client: &SpatialApiClient,
        wake: Option<bevy::winit::EventLoopProxy<WinitUserEvent>>,
    ) {
        self.live_dirty = false;
        self.live_fetches.clear();
        if let Some(open_key) = open_point_key {
            self.live.retain(|key, _| key == open_key);
            self.fetch_live(client, open_key, wake);
        } else {
            self.live.clear();
        }
    }

    /// Asks the host for its catalog again, and for the per-item answers
    /// again as menus open, after a plugin change may have altered both. The
    /// old catalog goes at once, so no menu offers what may be gone.
    pub(crate) fn invalidate(&mut self) {
        self.engine.roots.set_host_download_directory(None);
        self.catalog.clear();
        self.state = CatalogState::NotAsked;
        self.live.clear();
        self.live_fetches.clear();
    }

    /// Whether the catalog is to be fetched again.
    #[cfg(test)]
    pub(crate) fn is_stale(&self) -> bool {
        matches!(self.state, CatalogState::NotAsked)
    }

    /// A catalog that was fetched and is current.
    #[cfg(test)]
    pub(crate) fn mark_fresh(&mut self) {
        self.state = CatalogState::Ready;
    }

    /// Sends for the catalog when there is none, or the last fetch failed
    /// long enough before `now`, and takes it when it arrives.
    fn poll_catalog(
        &mut self,
        client: &SpatialApiClient,
        now: Instant,
        wake: Option<bevy::winit::EventLoopProxy<WinitUserEvent>>,
    ) {
        let due = match &self.state {
            CatalogState::NotAsked => true,
            CatalogState::Failed(at) => now.saturating_duration_since(*at) >= CATALOG_RETRY,
            CatalogState::Loading(_) | CatalogState::Ready => false,
        };
        if due {
            let client = client.clone();
            let (send, reply) = bounded(1);
            std::thread::spawn(move || {
                let _ = send.send(client.action_catalog());
                if let Some(wake) = wake {
                    let _ = wake.send_event(WinitUserEvent::WakeUp);
                }
            });
            self.state = CatalogState::Loading(reply);
            return;
        }
        let CatalogState::Loading(reply) = &self.state else {
            return;
        };
        match reply.try_recv() {
            Ok(Ok(catalog)) => {
                self.engine.roots.set_host_download_directory(
                    catalog.catalog_downloads_directory.map(PathBuf::from),
                );
                self.catalog = catalog.actions;
                self.state = CatalogState::Ready;
            }
            Ok(Err(error)) => {
                eprintln!("Failed to fetch the action catalog: {error}");
                self.state = CatalogState::Failed(now);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => self.state = CatalogState::Failed(now),
        }
    }

    /// The newest job of `action_id` on `point_key`.
    pub(crate) fn job_for(&self, point_key: Option<&str>, action_id: &str) -> Option<JobRecord> {
        self.jobs
            .values()
            .filter(|job| job.action_id == action_id && job.point_key.as_deref() == point_key)
            .max_by_key(|job| self.job_stamps.get(&job.job_id))
            .cloned()
    }

    fn upsert_job(
        &mut self,
        job_id: &str,
        point_key: Option<&str>,
        action_id: &str,
        state: ActionJobState,
    ) {
        if state.status == ActionJobStatus::Running
            && self.jobs.get(job_id).is_some_and(|record| {
                matches!(
                    record.state.status,
                    ActionJobStatus::Completed
                        | ActionJobStatus::Failed
                        | ActionJobStatus::Cancelled
                ) || record.state.progress.is_some_and(|progress| {
                    state.progress.is_none_or(|incoming| incoming < progress)
                })
            })
        {
            return;
        }
        self.clock += 1;
        self.job_stamps.insert(job_id.to_owned(), self.clock);
        let record = self
            .jobs
            .entry(job_id.to_owned())
            .or_insert_with(|| JobRecord {
                job_id: job_id.to_owned(),
                point_key: point_key.map(str::to_owned),
                action_id: action_id.to_owned(),
                state: state.clone(),
            });
        if record.point_key.is_none() {
            record.point_key = point_key.map(str::to_owned);
        }
        if !action_id.is_empty() {
            record.action_id = action_id.to_owned();
        }
        record.state = state;
    }

    /// Takes the host's per-item answer over what the viewer cached. Only an
    /// authoritative entry says anything about a job: a static or fallback
    /// one leaves it be.
    fn apply_live(&mut self, key: &str, asked_at: u64, answer: Vec<ActionDescriptor>) {
        for item in answer
            .iter()
            .filter(|item| item.state_authoritative && is_supported(item))
        {
            let live_state = self
                .catalog
                .iter()
                .any(|action| action.id == item.id && action.dynamic_state && is_supported(action));
            if !live_state {
                continue;
            }
            if let Some(ActionJobState {
                status: ActionJobStatus::Completed,
                result_path: Some(path),
                ..
            }) = &item.job_state
            {
                // So the action may reveal it, if it is in a trusted folder.
                if let Err(reason) = self.engine.roots.record_job_result(path) {
                    eprintln!("Ignored the result of {}: {reason}", item.id);
                }
            }
            self.reconcile_jobs(key, asked_at, item);
        }
        self.live.insert(key.to_owned(), answer);
    }

    /// Squares the jobs cached as running for `item` on `key` with its
    /// authoritative entry. A job still marked running that the host reports
    /// finished, or offers again without naming a job, ended while the viewer
    /// was not told (a missed or late stream update), and the menu shows the
    /// host's word for it instead. Jobs updated after the question was asked
    /// are left alone.
    fn reconcile_jobs(&mut self, key: &str, asked_at: u64, item: &ActionDescriptor) {
        let cached: Vec<String> = self
            .jobs
            .values()
            .filter(|job| {
                job.action_id == item.id
                    && job.point_key.as_deref() == Some(key)
                    && self
                        .job_stamps
                        .get(&job.job_id)
                        .is_some_and(|at| *at < asked_at)
            })
            .map(|job| job.job_id.clone())
            .collect();
        if !cached
            .iter()
            .any(|job_id| self.jobs[job_id].state.status == ActionJobStatus::Running)
        {
            return;
        }
        let ended = match &item.job_state {
            Some(state) => match state.status {
                ActionJobStatus::Running => {
                    for job_id in &cached {
                        let Some(job) = self.jobs.get_mut(job_id) else {
                            continue;
                        };
                        if job.state.status != ActionJobStatus::Running {
                            continue;
                        }
                        job.state.label = state.label.clone().or(job.state.label.take());
                        job.state.detail = state.detail.clone().or(job.state.detail.take());
                        job.state.progress = state.progress.or(job.state.progress);
                    }
                    false
                }
                ActionJobStatus::Completed
                | ActionJobStatus::Failed
                | ActionJobStatus::Cancelled => true,
                ActionJobStatus::Unknown => false,
            },
            None => !item.disabled,
        };
        // Older jobs of the action go too, or one would show in its place.
        if ended {
            for job_id in cached {
                self.jobs.remove(&job_id);
                self.job_stamps.remove(&job_id);
            }
        }
    }

    /// The rows an item's menu gains: the actions that apply to it.
    pub(crate) fn sections_for(
        &self,
        scope: ActionTargetScope,
        point: Option<&ProjectionPoint>,
        cap_table: &[String],
    ) -> Vec<ContextMenuSection<BillboardMenuCommand>> {
        let key = point.and_then(|point| point.point_key.as_deref());
        let caps = point.map_or(&[][..], |point| point.caps.as_slice());
        let live = key.and_then(|key| self.live.get(key)).map(Vec::as_slice);
        let actions = visible_actions(&self.catalog, live, scope, caps, cap_table);
        action_sections(&actions, |action_id| self.job_for(key, action_id))
    }

    /// Asks the host for the per-item state of `point_key`'s actions.
    pub(crate) fn fetch_live(
        &mut self,
        client: &SpatialApiClient,
        point_key: &str,
        wake: Option<bevy::winit::EventLoopProxy<WinitUserEvent>>,
    ) {
        if !self.catalog.iter().any(|action| action.dynamic_state)
            || self.live_fetches.iter().any(|(key, ..)| key == point_key)
        {
            return;
        }
        let client = client.clone();
        let key = point_key.to_owned();
        let session_id = self.session_id.clone();
        let (send, reply) = bounded(1);
        self.clock += 1;
        self.live_fetches
            .push((point_key.to_owned(), self.clock, reply));
        std::thread::spawn(move || {
            let _ = send.send(client.item_actions_for(&key, session_id.as_deref()));
            if let Some(wake) = wake {
                let _ = wake.send_event(WinitUserEvent::WakeUp);
            }
        });
    }

    /// Starts `action` on `point_keys`.
    fn execute(
        &mut self,
        client: &SpatialApiClient,
        action: ActionDescriptor,
        point_keys: Vec<String>,
        sources: Vec<SourceEntry>,
        download_directory: Option<String>,
        value: Option<bool>,
        wake: Option<bevy::winit::EventLoopProxy<WinitUserEvent>>,
    ) {
        let request = ActionExecuteRequest {
            action_id: action.id.clone(),
            session_id: self.session_id.clone(),
            point_keys: point_keys.clone(),
            current_entries: sources,
            download_directory,
            value: value.map(ControlValue::Bool),
            space_position: None,
        };
        let client = client.clone();
        let (send, reply) = bounded(1);
        std::thread::spawn(move || {
            let _ = send.send(client.execute_action(&request));
            if let Some(wake) = wake {
                let _ = wake.send_event(WinitUserEvent::WakeUp);
            }
        });
        self.executions.push(Execution {
            action,
            point_keys,
            reply,
        });
    }

    /// Answers a question put to the user.
    fn answer(&mut self, id: u64, allow: bool) {
        if let Some(effect) = self.engine.answer(id, allow) {
            self.queue.push(vec![effect]);
        }
        if self.asked == Some(id) {
            self.asked = None;
        }
    }

    /// Runs `effects` of `action` through the engine.
    fn run_effects(
        &mut self,
        action: &ActionDescriptor,
        runtime: Option<PluginRuntimeKind>,
        sources: &[SourceEntry],
        effects: Vec<TypedEffect>,
        notices: &mut ViewerNotices,
    ) {
        let context = EffectContext {
            plugin_id: &action.plugin_id,
            runtime,
            current_sources: sources,
        };
        let mut batch = Vec::new();
        for effect in effects {
            match self.engine.handle(&context, effect) {
                EffectOutcome::Run(effect) => batch.push(effect),
                EffectOutcome::Confirm(_) => {}
                EffectOutcome::Refused(reason) => {
                    notices.post(format!("{}: {reason}", action.label));
                }
            }
        }
        if !batch.is_empty() {
            self.queue.push(batch);
        }
    }
}

/// What a menu command needs beyond the item actions themselves.
#[derive(SystemParam)]
pub(crate) struct ItemActionParams<'w> {
    pub(crate) actions: ResMut<'w, ItemActions>,
    start_menu: ResMut<'w, StartMenuState>,
    download_settings: Res<'w, DownloadSettings>,
    scene: Res<'w, ExplorerScene>,
    proxy: Option<Res<'w, EventLoopProxyWrapper>>,
}

impl ItemActionParams<'_> {
    pub(crate) fn handle_legacy_web(
        &mut self,
        command: BillboardMenuCommand,
        image_id: usize,
        point_key: Option<&str>,
        settings_key: &str,
        clipboard: &mut ClipboardHandle,
    ) {
        if self.actions.supported {
            return;
        }
        let Some(point) =
            self.scene.projection.points.iter().find(|point| {
                point.image_id == image_id && point.point_key.as_deref() == point_key
            })
        else {
            return;
        };
        let Some(web) = &point.web else {
            return;
        };
        match command {
            BillboardMenuCommand::CopySourceAddress => clipboard.copy(&web.source_url),
            BillboardMenuCommand::OpenLinkedPage => {
                let Some(url) = &web.links_to else {
                    return;
                };
                let mut catalogs = legacy_url_catalogs(&self.start_menu.sources);
                let options = catalogs.last().cloned().unwrap_or_default();
                catalogs.retain(|catalog| &catalog.url != url);
                for catalog in &mut catalogs {
                    catalog.as_folder = true;
                }
                catalogs.push(UrlCatalog {
                    url: url.clone(),
                    as_folder: false,
                    ..options
                });
                let mut sources = self.start_menu.sources.clone();
                sources.retain(|entry| {
                    !matches!(
                        entry.plugin_id.as_str(),
                        UrlCatalog::SOURCE_PLUGIN_ID | "url-catalog"
                    )
                });
                sources.extend(catalogs.iter().map(UrlCatalog::to_source_entry));
                self.start_menu.set_sources(sources);
                self.start_menu.set_status("Opening the linked page...");
                self.start_menu.request_load();
            }
            BillboardMenuCommand::Download => {
                if matches!(
                    self.actions.legacy_downloads.get(settings_key),
                    Some(LegacyDownload::Running(_))
                ) {
                    return;
                }
                let client = self.scene.client.clone();
                let path = point.path.clone();
                let key = point.point_key.clone();
                let directory = download_directory(&self.download_settings.destination);
                let wake = self.proxy.as_ref().map(|proxy| (***proxy).clone());
                let (send, reply) = bounded(1);
                self.actions
                    .legacy_downloads
                    .insert(settings_key.to_owned(), LegacyDownload::Running(reply));
                std::thread::spawn(move || {
                    let directory = directory.as_deref().map(|path| path.to_string_lossy());
                    let result = client
                        .media_download_for(&path, key.as_deref(), directory.as_deref())
                        .map(|download| download.saved_path);
                    let _ = send.send(result);
                    if let Some(wake) = wake {
                        let _ = wake.send_event(WinitUserEvent::WakeUp);
                    }
                });
            }
            BillboardMenuCommand::RevealDownload => {
                if let Some(LegacyDownload::Saved(path)) =
                    self.actions.legacy_downloads.get(settings_key)
                {
                    reveal_in_file_browser(path);
                }
            }
            _ => {}
        }
    }

    /// Carries out a picked menu row. `point_key` is the item the menu was
    /// opened on, `scope` where.
    pub(crate) fn handle_command(
        &mut self,
        command: ItemActionCommand,
        scope: ActionTargetScope,
        point_key: Option<&str>,
    ) {
        let wake = self.proxy.as_ref().map(|proxy| (***proxy).clone());
        match command {
            ItemActionCommand::Execute { action_id, value } => {
                let Some(action) = self
                    .actions
                    .catalog
                    .iter()
                    .find(|action| action.id == action_id && action.scope == scope)
                    .filter(|action| is_supported(action))
                    .cloned()
                else {
                    return;
                };
                let point_keys: Vec<String> = point_key.map(str::to_owned).into_iter().collect();
                let directory = download_directory(&self.download_settings.destination)
                    .map(|directory| directory.to_string_lossy().into_owned());
                let sources = self.start_menu.sources.clone();
                let client = self.scene.client.clone();
                self.actions
                    .execute(&client, action, point_keys, sources, directory, value, wake);
            }
            ItemActionCommand::Cancel { job_id } => {
                let client = self.scene.client.clone();
                std::thread::spawn(move || {
                    if let Err(error) = client.cancel_action(&job_id) {
                        eprintln!("Failed to cancel action job {job_id}: {error}");
                    }
                    if let Some(wake) = wake {
                        let _ = wake.send_event(WinitUserEvent::WakeUp);
                    }
                });
            }
            ItemActionCommand::RevealResult { job_id } => {
                let path = self
                    .actions
                    .jobs
                    .get(&job_id)
                    .and_then(|job| job.state.result_path.clone());
                if let Some(path) = path {
                    let effect = TypedEffect::RevealPath { path };
                    let context = EffectContext {
                        plugin_id: "",
                        runtime: None,
                        current_sources: &[],
                    };
                    if let EffectOutcome::Run(effect) = self.actions.engine.handle(&context, effect)
                    {
                        self.actions.queue.push(vec![effect]);
                    }
                }
            }
            ItemActionCommand::Answer { id, allow } => self.actions.answer(id, allow),
            ItemActionCommand::GoBack => {
                if let Some(previous) = self.actions.engine.navigator.back() {
                    self.start_menu.set_sources(previous);
                    self.start_menu.request_load();
                }
            }
        }
    }
}

/// Fetches the catalog, collects what the host answers, runs effects and
/// puts questions to the user. Runs after the menu's commands, so a command
/// picked this frame is acted on this frame.
pub(crate) fn drive_item_actions(
    mut actions: ResMut<ItemActions>,
    mut session: Option<ResMut<SessionStreamTask>>,
    scene: Res<ExplorerScene>,
    mut start_menu: ResMut<StartMenuState>,
    mut control_panel: Option<ResMut<ControlPanelState>>,
    download_settings: Res<DownloadSettings>,
    plugins: Res<PluginsPanel>,
    mut notices: ResMut<ViewerNotices>,
    mut clipboard: NonSendMut<ClipboardHandle>,
    mut target: Option<ResMut<BillboardMenuTarget>>,
    mut menu: ResMut<ContextMenu<BillboardMenuCommand>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    if !actions.supported {
        for state in actions.legacy_downloads.values_mut() {
            if let LegacyDownload::Running(reply) = state {
                match reply.try_recv() {
                    Ok(Ok(path)) => *state = LegacyDownload::Saved(path),
                    Ok(Err(error)) => *state = LegacyDownload::Failed(error),
                    Err(TryRecvError::Disconnected) => {
                        *state = LegacyDownload::Failed("Download worker stopped.".to_owned());
                    }
                    Err(TryRecvError::Empty) => {}
                }
            }
        }
        return;
    }
    let supported = session.as_deref().is_none_or(SessionStreamTask::connected);
    if !supported {
        if !matches!(actions.state, CatalogState::NotAsked) {
            actions.forget_host();
        }
        return;
    }
    let session_id = session
        .as_deref()
        .and_then(SessionStreamTask::session_id)
        .map(str::to_owned);
    if actions.session_id != session_id {
        actions.forget_host();
        actions.session_id = session_id;
    }
    let wake = proxy.as_ref().map(|proxy| (***proxy).clone());
    let open_point_key = menu
        .is_open()
        .then(|| target.as_deref().and_then(BillboardMenuTarget::point_key))
        .flatten()
        .map(str::to_owned);
    let mut needs_live_invalidation = std::mem::take(&mut actions.live_dirty);
    if let Some(panel) = control_panel.as_deref() {
        let committed = panel.committed_values();
        if actions.last_committed_controls.as_ref() != Some(committed) {
            actions.last_committed_controls = Some(committed.clone());
            needs_live_invalidation = true;
        }
    }
    if needs_live_invalidation {
        actions.invalidate_live(open_point_key.as_deref(), &scene.client, wake.clone());
    }

    actions.poll_catalog(&scene.client, Instant::now(), wake.clone());

    // The folders effects may act on.
    actions
        .engine
        .roots
        .set_download_directory(download_directory(&download_settings.destination));
    actions.engine.roots.set_source_roots(
        local_roots(&start_menu.sources)
            .into_iter()
            .map(PathBuf::from)
            .collect(),
    );

    // Per-item answers.
    let mut arrived = Vec::new();
    actions
        .live_fetches
        .retain(|(key, asked_at, reply)| match reply.try_recv() {
            Ok(result) => {
                arrived.push((key.clone(), *asked_at, result));
                false
            }
            Err(TryRecvError::Empty) => true,
            Err(TryRecvError::Disconnected) => false,
        });
    for (key, asked_at, result) in arrived {
        match result {
            Ok(answer) => {
                actions.engine.roots.set_host_download_directory(
                    answer.catalog_downloads_directory.map(PathBuf::from),
                );
                actions.apply_live(&key, asked_at, answer.actions);
            }
            Err(error) => eprintln!("Failed to fetch the actions of {key}: {error}"),
        }
    }

    // Job progress from the stream.
    // Progress the stream reports goes through the same checks as one an
    // action answers with: a result outside the trusted folders is dropped.
    if let Some(session) = session.as_deref_mut() {
        for update in session.take_action_states() {
            let context = EffectContext {
                plugin_id: "",
                runtime: None,
                current_sources: &[],
            };
            let outcome = actions.engine.handle(
                &context,
                TypedEffect::SetActionState {
                    job_id: update.job_id.clone(),
                    state: update.state,
                },
            );
            if let EffectOutcome::Run(SideEffect::JobState { state, .. }) = outcome {
                actions.upsert_job(
                    &update.job_id,
                    update.point_key.as_deref(),
                    &update.action_id,
                    state,
                );
            }
        }
    }

    // Actions that answered.
    let mut finished = Vec::new();
    actions
        .executions
        .retain(|execution| match execution.reply.try_recv() {
            Ok(result) => {
                finished.push((
                    execution.action.clone(),
                    execution.point_keys.clone(),
                    result,
                ));
                false
            }
            Err(TryRecvError::Empty) => true,
            Err(TryRecvError::Disconnected) => {
                finished.push((
                    execution.action.clone(),
                    execution.point_keys.clone(),
                    Err("The action request ended unexpectedly.".to_owned()),
                ));
                false
            }
        });
    for (action, point_keys, result) in finished {
        match result {
            Ok(response) => {
                if let Some(job_id) = response
                    .job_id
                    .as_ref()
                    .filter(|job_id| !actions.jobs.contains_key(*job_id))
                {
                    actions.upsert_job(
                        job_id,
                        point_keys.first().map(String::as_str),
                        &action.id,
                        ActionJobState {
                            status: ActionJobStatus::Running,
                            label: None,
                            detail: None,
                            result_path: None,
                            progress: None,
                        },
                    );
                }
                let runtime = plugin_runtime(&plugins, &action.plugin_id);
                let sources = start_menu.sources.clone();
                actions.run_effects(&action, runtime, &sources, response.effects, &mut notices);
            }
            Err(error) => notices.post(format!("{} failed: {error}", action.label)),
        }
    }

    // Questions to the user: one at a time, opened where they clicked.
    if let Some(shown) = actions.asked {
        if !menu.is_open() {
            // Dismissed without an answer is a no.
            actions.answer(shown, false);
        }
    }
    if actions.asked.is_none() && !menu.is_open() {
        if let Some(pending) = actions.engine.next_confirmation().cloned() {
            actions.asked = Some(pending.id);
            let anchor = actions.anchor;
            menu.open(anchor, confirmation_model(&pending));
            if let Some(target) = target.as_deref_mut() {
                target.set_question();
            }
        }
    }

    // What was decided.
    let queue = std::mem::take(&mut actions.queue);
    for batch in queue {
        let mut patch_dropped = false;
        for effect in batch {
            match effect {
                SideEffect::CopyText(text) => clipboard.copy(&text),
                SideEffect::OpenUrl(url) => open_url_in_browser(&url),
                SideEffect::Reveal(path) => reveal_in_file_browser(&path.to_string_lossy()),
                SideEffect::Open(path) => open_in_default_app(&path.to_string_lossy()),
                SideEffect::Toast { message, is_error } => {
                    if !patch_dropped || is_error {
                        notices.post(message);
                    }
                }
                SideEffect::ApplySources(change) => {
                    apply_source_change(&mut actions, &mut start_menu, &change);
                }
                SideEffect::PatchLayoutControls { layout_id, values } => {
                    let applied = control_panel
                        .as_deref_mut()
                        .is_some_and(|panel| panel.patch_layout_controls(&layout_id, &values));
                    if applied {
                        actions.invalidate_live(
                            open_point_key.as_deref(),
                            &scene.client,
                            wake.clone(),
                        );
                    } else {
                        patch_dropped = true;
                    }
                }
                SideEffect::JobState { job_id, state } => {
                    let (point_key, action_id) = actions
                        .jobs
                        .get(&job_id)
                        .map(|job| (job.point_key.clone(), job.action_id.clone()))
                        .unwrap_or_default();
                    actions.upsert_job(&job_id, point_key.as_deref(), &action_id, state);
                }
            }
        }
    }
}

fn plugin_runtime(plugins: &PluginsPanel, plugin_id: &str) -> Option<PluginRuntimeKind> {
    plugins
        .plugins()
        .iter()
        .find(|plugin| plugin.id == plugin_id)
        .map(|plugin| plugin.runtime)
}

/// Replaces or extends the user's sources and loads them, giving up a load
/// already running. A change that leaves the sources as they are, while they
/// load, is the same request again and does nothing.
fn apply_source_change(
    actions: &mut ItemActions,
    start_menu: &mut StartMenuState,
    change: &SourceChange,
) {
    let next = actions.engine.navigator.apply(&start_menu.sources, change);
    if same_sources(&next, &start_menu.sources) && start_menu.loading {
        return;
    }
    start_menu.set_sources(next);
    start_menu.request_load();
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{CapPredicate, OpenSourcesMode};

    fn action(id: &str, when: CapPredicate) -> ActionDescriptor {
        ActionDescriptor {
            id: id.to_owned(),
            plugin_id: "example.plugin".to_owned(),
            label: id.to_owned(),
            section: String::new(),
            kind: ActionEntryKind::Action,
            scope: ActionTargetScope::SingleBillboard,
            when,
            effects: vec![EffectKind::Toast],
            dynamic_state: false,
            value: None,
            disabled: false,
            hidden: false,
            state_authoritative: false,
            job_state: None,
        }
    }

    fn has(cap: &str) -> CapPredicate {
        CapPredicate::Has {
            cap: cap.to_owned(),
        }
    }

    fn table() -> Vec<String> {
        ["origin:web", "web:streamed", "web:downloaded"]
            .map(str::to_owned)
            .to_vec()
    }

    fn ids(actions: &[ActionDescriptor]) -> Vec<&str> {
        actions.iter().map(|action| action.id.as_str()).collect()
    }

    #[test]
    fn actions_are_filtered_by_the_items_capability_bits() {
        let catalog = vec![
            action("always", CapPredicate::Always),
            action("web", has("origin:web")),
            action("downloaded", has("web:downloaded")),
            action(
                "not-downloaded",
                CapPredicate::Not {
                    predicate: Box::new(has("web:downloaded")),
                },
            ),
        ];
        let table = table();
        let visible = |caps: &[u16]| {
            ids(&visible_actions(
                &catalog,
                None,
                ActionTargetScope::SingleBillboard,
                caps,
                &table,
            ))
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
        };
        assert_eq!(visible(&[]), ["always", "not-downloaded"]);
        assert_eq!(visible(&[0]), ["always", "web", "not-downloaded"]);
        assert_eq!(visible(&[0, 2]), ["always", "web", "downloaded"]);
    }

    #[test]
    fn actions_declaring_an_effect_the_viewer_lacks_are_never_shown() {
        let mut unknown_effect = action("odd", CapPredicate::Always);
        unknown_effect.effects = vec![EffectKind::Toast, EffectKind::Unknown];
        let mut unknown_kind = action("kind", CapPredicate::Always);
        unknown_kind.kind = ActionEntryKind::Unknown;
        let mut unknown_scope = action("scope", CapPredicate::Always);
        unknown_scope.scope = ActionTargetScope::Unknown;
        let unknown_predicate = action("predicate", CapPredicate::Unknown);
        let fine = action("fine", CapPredicate::Always);
        let catalog = vec![
            unknown_effect,
            unknown_kind,
            unknown_scope,
            unknown_predicate,
            fine,
        ];
        assert_eq!(
            ids(&visible_actions(
                &catalog,
                None,
                ActionTargetScope::SingleBillboard,
                &[],
                &[]
            )),
            ["fine"]
        );
    }

    #[test]
    fn effects_decoded_from_the_wire_that_the_viewer_lacks_hide_the_action() {
        let descriptor: ActionDescriptor = serde_json::from_value(serde_json::json!({
            "id": "x", "plugin_id": "p", "label": "X",
            "effects": ["toast", "format_disk"]
        }))
        .expect("descriptor decodes");
        assert!(descriptor.effects.contains(&EffectKind::Unknown));
        assert!(!is_supported(&descriptor));
    }

    #[test]
    fn scope_decides_which_menu_an_action_belongs_to() {
        let mut space = action("space", CapPredicate::Always);
        space.scope = ActionTargetScope::Space;
        let catalog = vec![space, action("item", CapPredicate::Always)];
        assert_eq!(
            ids(&visible_actions(
                &catalog,
                None,
                ActionTargetScope::Space,
                &[],
                &[]
            )),
            ["space"]
        );
    }

    #[test]
    fn live_state_overrides_only_actions_that_ask_for_it() {
        let mut dynamic = action("download", CapPredicate::Always);
        dynamic.dynamic_state = true;
        dynamic.label = "Download".to_owned();
        let steady = action("steady", CapPredicate::Always);
        let catalog = vec![dynamic, steady];
        let live = vec![
            ActionDescriptor {
                label: "Download (already saved)".to_owned(),
                disabled: true,
                ..action("download", CapPredicate::Always)
            },
            ActionDescriptor {
                label: "Hijacked".to_owned(),
                ..action("steady", CapPredicate::Always)
            },
            ActionDescriptor {
                effects: vec![EffectKind::Unknown],
                ..action("download", CapPredicate::Always)
            },
        ];
        let shown = visible_actions(
            &catalog,
            Some(&live),
            ActionTargetScope::SingleBillboard,
            &[],
            &[],
        );
        assert_eq!(shown[0].label, "Download (already saved)");
        assert!(shown[0].disabled);
        assert_eq!(shown[1].label, "steady");
    }

    fn job(status: ActionJobStatus) -> JobRecord {
        JobRecord {
            job_id: "job-1".to_owned(),
            point_key: Some("k1".to_owned()),
            action_id: "download".to_owned(),
            state: ActionJobState {
                status,
                label: None,
                detail: None,
                result_path: None,
                progress: None,
            },
        }
    }

    #[test]
    fn a_job_shows_its_progress_its_result_or_a_way_to_try_again() {
        let download = action("download", CapPredicate::Always);
        let mut running = job(ActionJobStatus::Running);
        running.state.label = Some("Saving...".to_owned());
        running.state.progress = Some(0.42);
        let items = action_items(&download, Some(&running));
        assert!(matches!(
            &items[0],
            ContextMenuItem::Info { label, value } if label == "Saving..." && value == "42%"
        ));
        assert!(matches!(
            &items[1],
            ContextMenuItem::Action { label, command }
                if label == "Cancel"
                    && *command == BillboardMenuCommand::Action(ItemActionCommand::Cancel {
                        job_id: "job-1".to_owned()
                    })
        ));

        let mut done = job(ActionJobStatus::Completed);
        done.state.result_path = Some("/dl/a.mp4".to_owned());
        let items = action_items(&download, Some(&done));
        assert!(matches!(
            &items[0],
            ContextMenuItem::Action { label, command }
                if label == "Show in file browser"
                    && matches!(command, BillboardMenuCommand::Action(ItemActionCommand::RevealResult { .. }))
        ));

        let mut failed = job(ActionJobStatus::Failed);
        failed.state.detail = Some("No space left".to_owned());
        let items = action_items(&download, Some(&failed));
        assert!(
            matches!(&items[0], ContextMenuItem::Info { value, .. } if value == "No space left")
        );
        assert!(matches!(
            &items[1],
            ContextMenuItem::Action { label, command }
                if label == "Try again"
                    && matches!(command, BillboardMenuCommand::Action(ItemActionCommand::Execute { .. }))
        ));

        let cancelled = job(ActionJobStatus::Cancelled);
        let items = action_items(&download, Some(&cancelled));
        assert!(matches!(&items[0], ContextMenuItem::Info { value, .. } if value == "Cancelled"));
        assert!(matches!(&items[1], ContextMenuItem::Action { label, .. } if label == "Try again"));
    }

    fn dynamic_download() -> ActionDescriptor {
        ActionDescriptor {
            dynamic_state: true,
            label: "Download".to_owned(),
            ..action("download", CapPredicate::Always)
        }
    }

    fn running_download(actions: &mut ItemActions) {
        actions.catalog = vec![dynamic_download()];
        actions.upsert_job(
            "job-1",
            Some("k1"),
            "download",
            ActionJobState {
                status: ActionJobStatus::Running,
                label: Some("Saving\u{2026}".to_owned()),
                detail: None,
                result_path: None,
                progress: Some(0.5),
            },
        );
    }

    #[test]
    fn late_execute_response_keeps_newer_streamed_download_state() {
        let mut actions = ItemActions::default();
        running_download(&mut actions);
        let mut start = job_state(ActionJobStatus::Running);
        start.progress = None;
        actions.upsert_job("job-1", Some("k1"), "download", start.clone());
        assert_eq!(
            actions
                .job_for(Some("k1"), "download")
                .unwrap()
                .state
                .progress,
            Some(0.5)
        );

        let completed = job_state(ActionJobStatus::Completed);
        actions.upsert_job("job-1", Some("k1"), "download", completed.clone());
        actions.upsert_job("job-1", Some("k1"), "download", start);
        assert_eq!(
            actions.job_for(Some("k1"), "download").unwrap().state,
            completed
        );
    }

    fn authoritative_download(label: &str, job_state: Option<ActionJobState>) -> ActionDescriptor {
        ActionDescriptor {
            label: label.to_owned(),
            state_authoritative: true,
            job_state,
            ..dynamic_download()
        }
    }

    fn job_state(status: ActionJobStatus) -> ActionJobState {
        ActionJobState {
            status,
            ..job(status).state
        }
    }

    /// Answers a question about `k1` asked now, after every job so far.
    fn answer_now(actions: &mut ItemActions, item: ActionDescriptor) {
        actions.clock += 1;
        actions.apply_live("k1", actions.clock, vec![item]);
    }

    fn menu_labels(actions: &ItemActions) -> Vec<String> {
        let live = actions.live.get("k1").map(Vec::as_slice);
        let visible = visible_actions(
            &actions.catalog,
            live,
            ActionTargetScope::SingleBillboard,
            &[],
            &[],
        );
        action_sections(&visible, |id| actions.job_for(Some("k1"), id))
            .into_iter()
            .flat_map(|section| section.items)
            .map(|item| match item {
                ContextMenuItem::Action { label, .. } | ContextMenuItem::Info { label, .. } => {
                    label
                }
                _ => String::new(),
            })
            .collect()
    }

    #[test]
    fn a_terminal_answer_for_the_item_supersedes_a_cached_running_job() {
        for (label, value) in [
            ("Show in file browser", Some("/dl/a.mp4")),
            ("Try again", Some("No space left")),
        ] {
            let mut actions = ItemActions::default();
            running_download(&mut actions);
            assert_eq!(menu_labels(&actions)[0], "Saving\u{2026}");

            // A question asked after the job began and answered not running.
            actions.clock += 1;
            let asked_at = actions.clock;
            let mut answer = authoritative_download(label, None);
            answer.value = value.map(str::to_owned);
            actions.apply_live("k1", asked_at, vec![answer]);

            assert!(actions.job_for(Some("k1"), "download").is_none());
            assert_eq!(menu_labels(&actions), [label]);
        }
    }

    #[test]
    fn a_running_answer_or_a_newer_job_keeps_the_cached_running_job() {
        let mut actions = ItemActions::default();
        running_download(&mut actions);
        let mut still_running = authoritative_download("Saving\u{2026} 50%", None);
        still_running.disabled = true;
        actions.clock += 1;
        actions.apply_live("k1", actions.clock, vec![still_running]);
        assert!(actions.job_for(Some("k1"), "download").is_some());

        // The question went out before the job began, so its answer is stale.
        let asked_at = actions.clock;
        actions.upsert_job(
            "job-2",
            Some("k1"),
            "download",
            ActionJobState {
                status: ActionJobStatus::Running,
                label: None,
                detail: None,
                result_path: None,
                progress: None,
            },
        );
        actions.apply_live(
            "k1",
            asked_at,
            vec![authoritative_download("Download", None)],
        );
        assert_eq!(
            actions
                .job_for(Some("k1"), "download")
                .map(|job| job.job_id),
            Some("job-2".to_owned())
        );
    }

    #[test]
    fn entry_kinds_become_the_matching_rows() {
        let mut toggle = action("t", CapPredicate::Always);
        toggle.kind = ActionEntryKind::Toggle;
        toggle.value = Some("true".to_owned());
        assert!(matches!(
            &action_items(&toggle, None)[0],
            ContextMenuItem::Toggle { on: true, command, .. }
                if *command == BillboardMenuCommand::Action(ItemActionCommand::Execute {
                    action_id: "t".to_owned(),
                    value: Some(false),
                })
        ));
        let mut info = action("i", CapPredicate::Always);
        info.kind = ActionEntryKind::Info;
        info.value = Some("42".to_owned());
        assert!(matches!(
            &action_items(&info, None)[0],
            ContextMenuItem::Info { value, .. } if value == "42"
        ));
        let mut off = action("o", CapPredicate::Always);
        off.disabled = true;
        assert!(matches!(
            &action_items(&off, None)[0],
            ContextMenuItem::Info { value, .. } if value == "Unavailable"
        ));
    }

    #[test]
    fn sections_group_actions_by_heading_in_order() {
        let mut first = action("a", CapPredicate::Always);
        first.section = "Web".to_owned();
        let second = action("b", CapPredicate::Always);
        let mut third = action("c", CapPredicate::Always);
        third.section = "Web".to_owned();
        let sections = action_sections(&[first, second, third], |_| None);
        assert_eq!(sections.len(), 2);
        assert_eq!(sections[0].heading.as_deref(), Some("Web"));
        assert_eq!(sections[0].items.len(), 2);
        assert_eq!(sections[1].heading, None);
    }

    #[test]
    fn a_confirmation_menu_shows_the_exact_address_and_both_answers() {
        let mut engine = EffectEngine::default();
        let context = EffectContext {
            plugin_id: "example.plugin",
            runtime: Some(PluginRuntimeKind::Luau),
            current_sources: &[],
        };
        let EffectOutcome::Confirm(id) = engine.handle(
            &context,
            TypedEffect::OpenUrl {
                url: "https://example.com/path?q=1".to_owned(),
            },
        ) else {
            panic!("asks");
        };
        let pending = engine.next_confirmation().expect("pending").clone();
        let model = confirmation_model(&pending);
        assert_eq!(model.title, "Open link?");
        let shown: Vec<String> = model.sections[0]
            .items
            .iter()
            .filter_map(|item| match item {
                ContextMenuItem::Info { label, .. } => Some(label.clone()),
                _ => None,
            })
            .collect();
        assert!(shown.join("").contains("https://example.com/path?q=1"));
        let answers: Vec<&BillboardMenuCommand> = model.sections[1]
            .items
            .iter()
            .filter_map(|item| match item {
                ContextMenuItem::Action { command, .. } => Some(command),
                _ => None,
            })
            .collect();
        assert_eq!(
            answers,
            [
                &BillboardMenuCommand::Action(ItemActionCommand::Answer { id, allow: true }),
                &BillboardMenuCommand::Action(ItemActionCommand::Answer { id, allow: false }),
            ]
        );
    }

    #[test]
    fn source_changes_skip_a_repeat_while_loading_and_otherwise_load() {
        let mut actions = ItemActions::default();
        let mut start_menu = StartMenuState::default();
        let entry = spatial_viewer_ui::local_folder_entry("/data/one");
        let change = SourceChange {
            entries: vec![entry.clone()],
            mode: OpenSourcesMode::Replace,
            push_history: true,
        };
        apply_source_change(&mut actions, &mut start_menu, &change);
        assert_eq!(start_menu.sources, vec![entry.clone()]);
        assert!(start_menu.take_load_request());

        start_menu.loading = true;
        apply_source_change(&mut actions, &mut start_menu, &change);
        assert!(
            !start_menu.take_load_request(),
            "the same load is not restarted"
        );

        let other = spatial_viewer_ui::local_folder_entry("/data/two");
        apply_source_change(
            &mut actions,
            &mut start_menu,
            &SourceChange {
                entries: vec![other.clone()],
                mode: OpenSourcesMode::Replace,
                push_history: true,
            },
        );
        assert_eq!(start_menu.sources, vec![other]);
        assert!(
            start_menu.take_load_request(),
            "a different one replaces it"
        );
        assert_eq!(
            actions.engine.navigator.back(),
            Some(vec![entry]),
            "the sources before the last change are what back returns to"
        );
    }

    #[test]
    fn a_fallback_answer_says_nothing_about_a_running_job() {
        let mut actions = ItemActions::default();
        running_download(&mut actions);
        answer_now(&mut actions, dynamic_download());
        assert!(actions.job_for(Some("k1"), "download").is_some());
        assert_eq!(menu_labels(&actions), ["Saving\u{2026}", "Cancel"]);
    }

    #[test]
    fn an_authoritative_terminal_answer_replaces_a_running_job_with_its_label() {
        let scratch = std::env::temp_dir().join(format!(
            "spatial-viewer-item-actions-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let saved = scratch.join("a.mp4");
        std::fs::write(&saved, b"x").unwrap();
        let saved_path = saved.to_string_lossy().into_owned();
        let mut completed = job_state(ActionJobStatus::Completed);
        completed.result_path = Some(saved_path.clone());

        for (label, state, disabled) in [
            ("Show in file browser", completed, false),
            ("Try again", job_state(ActionJobStatus::Failed), false),
            ("Download", job_state(ActionJobStatus::Cancelled), false),
        ] {
            let mut actions = ItemActions::default();
            actions
                .engine
                .roots
                .set_download_directory(Some(scratch.clone()));
            // An older job of the same action must not show in its place.
            actions.upsert_job(
                "job-0",
                Some("k1"),
                "download",
                job_state(ActionJobStatus::Failed),
            );
            running_download(&mut actions);
            let mut item = authoritative_download(label, Some(state));
            item.disabled = disabled;
            answer_now(&mut actions, item);
            assert!(actions.job_for(Some("k1"), "download").is_none());
            assert_eq!(menu_labels(&actions), [label]);

            if label == "Show in file browser" {
                // The result stays revealable once its folder is no longer
                // one of the trusted ones.
                actions.engine.roots.set_download_directory(None);
                assert!(actions.engine.roots.resolve(&saved_path).is_ok());
            }
        }
        std::fs::remove_dir_all(&scratch).unwrap();
    }

    #[test]
    fn an_authoritative_running_answer_updates_the_progress() {
        let mut actions = ItemActions::default();
        running_download(&mut actions);
        let mut running = job_state(ActionJobStatus::Running);
        running.progress = Some(0.8);
        let mut item = authoritative_download("Saving\u{2026} 80%", Some(running));
        item.disabled = true;
        answer_now(&mut actions, item);
        let job = actions.job_for(Some("k1"), "download").expect("running");
        assert_eq!(job.state.progress, Some(0.8));
        assert_eq!(job.state.label.as_deref(), Some("Saving\u{2026}"));

        // Unavailable without naming a job: nothing says it ended.
        let mut item = authoritative_download("Download", None);
        item.disabled = true;
        answer_now(&mut actions, item);
        assert!(actions.job_for(Some("k1"), "download").is_some());
    }

    #[test]
    fn the_live_entry_keeps_its_authority_and_job_state() {
        let state = job_state(ActionJobStatus::Failed);
        let live = vec![authoritative_download("Try again", Some(state.clone()))];
        let shown = visible_actions(
            &[dynamic_download()],
            Some(&live),
            ActionTargetScope::SingleBillboard,
            &[],
            &[],
        );
        assert!(shown[0].state_authoritative);
        assert_eq!(shown[0].job_state, Some(state));
    }

    #[test]
    fn an_invalidated_catalog_goes_at_once_and_a_failed_fetch_is_retried() {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
        let fresh = serde_json::to_string(&ActionCatalogResponse {
            actions: vec![action("fresh", CapPredicate::Always)],
            ..Default::default()
        })
        .unwrap();
        let server = std::thread::spawn(move || {
            for (status, body) in [
                ("503 Service Unavailable", "{}".to_owned()),
                ("200 OK", fresh),
            ] {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                let mut line = String::new();
                while line != "\r\n" {
                    line.clear();
                    assert!(reader.read_line(&mut line).unwrap() > 0);
                }
                write!(
                    socket,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });
        let settle = |actions: &mut ItemActions, now: Instant| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while matches!(actions.state, CatalogState::Loading(_)) {
                assert!(Instant::now() < deadline, "no catalog reply");
                std::thread::sleep(Duration::from_millis(5));
                actions.poll_catalog(&client, now, None);
            }
        };
        let rows = |actions: &ItemActions| {
            actions
                .sections_for(ActionTargetScope::SingleBillboard, None, &[])
                .len()
        };

        let mut actions = ItemActions {
            catalog: vec![action("stale", CapPredicate::Always)],
            state: CatalogState::Ready,
            ..default()
        };
        assert_eq!(rows(&actions), 1);
        actions.invalidate();
        assert_eq!(rows(&actions), 0);

        let start = Instant::now();
        actions.poll_catalog(&client, start, None);
        settle(&mut actions, start);
        assert!(matches!(actions.state, CatalogState::Failed(_)));
        actions.poll_catalog(&client, start + CATALOG_RETRY / 2, None);
        assert!(matches!(actions.state, CatalogState::Failed(_)));

        let later = start + CATALOG_RETRY;
        actions.poll_catalog(&client, later, None);
        settle(&mut actions, later);
        assert_eq!(ids(&actions.catalog), ["fresh"]);
        server.join().unwrap();
    }

    #[test]
    fn hidden_dynamic_actions_stay_hidden_until_live_state_reveals_them() {
        let mut hidden_action = action("embeddings::exclude_axis_x", CapPredicate::Always);
        hidden_action.dynamic_state = true;
        hidden_action.hidden = true;
        hidden_action.kind = ActionEntryKind::Toggle;
        hidden_action.effects = vec![EffectKind::PatchLayoutControls, EffectKind::Toast];
        let catalog = vec![hidden_action.clone()];

        // Hidden before live state arrives.
        let before = visible_actions(&catalog, None, ActionTargetScope::SingleBillboard, &[], &[]);
        assert!(before.is_empty());

        // Revealed once live state sets hidden = false.
        let revealed_live = vec![ActionDescriptor {
            label: "Exclude from X (\"forest\")".to_owned(),
            hidden: false,
            value: Some("true".to_owned()),
            state_authoritative: true,
            ..hidden_action.clone()
        }];
        let shown = visible_actions(
            &catalog,
            Some(&revealed_live),
            ActionTargetScope::SingleBillboard,
            &[],
            &[],
        );
        assert_eq!(shown.len(), 1);
        assert_eq!(shown[0].label, "Exclude from X (\"forest\")");
        assert_eq!(shown[0].value.as_deref(), Some("true"));

        // Hidden again when live state sets hidden = true.
        let rehidden_live = vec![ActionDescriptor {
            hidden: true,
            state_authoritative: true,
            ..hidden_action
        }];
        let after = visible_actions(
            &catalog,
            Some(&rehidden_live),
            ActionTargetScope::SingleBillboard,
            &[],
            &[],
        );
        assert!(after.is_empty());
    }

    #[test]
    fn invalidate_live_keeps_open_menu_rows_and_refetches() {
        let mut dynamic = action("embeddings::exclude_axis_x", CapPredicate::Always);
        dynamic.dynamic_state = true;
        dynamic.hidden = true;
        let mut actions = ItemActions {
            catalog: vec![dynamic.clone()],
            state: CatalogState::Ready,
            ..default()
        };
        let revealed = vec![ActionDescriptor {
            hidden: false,
            state_authoritative: true,
            ..dynamic
        }];
        actions
            .live
            .insert("item-open".to_owned(), revealed.clone());
        actions.live.insert("item-other".to_owned(), revealed);

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
            let mut line = String::new();
            while line != "\r\n" {
                line.clear();
                let _ = std::io::BufRead::read_line(&mut reader, &mut line);
            }
            let body = r#"{"actions":[]}"#;
            use std::io::Write as _;
            let _ = write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        });
        let client = SpatialApiClient::new(format!("http://{addr}"));

        // Invalidating while item-open's menu is open keeps item-open on screen,
        // drops other items, and immediately queues a fresh fetch for item-open.
        actions.invalidate_live(Some("item-open"), &client, None);
        assert!(actions.live.contains_key("item-open"));
        assert!(!actions.live.contains_key("item-other"));
        assert_eq!(actions.live_fetches.len(), 1);
        assert_eq!(actions.live_fetches[0].0, "item-open");
        server.join().unwrap();

        // Invalidating with no open menu clears everything.
        actions.invalidate_live(None, &client, None);
        assert!(actions.live.is_empty());
        assert!(actions.live_fetches.is_empty());
    }
}
