//! Authenticated HTTP and NDJSON transport for the viewer API.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use percent_encoding::percent_decode_str;
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use spatial_api::{
    ActionCatalogResponse, ActionDescriptor, ActionExecuteRequest, ActionExecuteResponse,
    ActionJobStatus, ActionTargetScope, HealthResponse, LegacyAxesRequest, LegacyAxesResponse,
    MediaDownload, MediaDownloadRequest, MediaInput, MediaStream, MediaStreamRequest,
    PluginConfigRequest, PluginInstallEvent, PluginInstallRequest, PluginMutateRequest,
    PluginPreviewRequest, PluginResolveRequest, ProjectionRequest, SourceSchema,
    SourceValidateRequest, SourcesSchemasResponse, TaskControlRequest, TypedEffect,
    ViewportRequest, AUTH_TOKEN_HEADER, CAPABILITY_ACTIVITY_EVENTS, CAPABILITY_AXIS_POLE_LABELS,
    CAPABILITY_DELTA_STREAM, CAPABILITY_DYNAMIC_SOURCES_V1, CAPABILITY_GPU_YIELD_ACK,
    CAPABILITY_ITEM_ACTIONS_V1, CAPABILITY_MEDIA_REV, CAPABILITY_PANEL_V2, CAPABILITY_PLUGINS_V1,
    CAPABILITY_POINT_KEYS, CAPABILITY_ROOTLESS, CAPABILITY_SESSION_LOAD_CONTROL,
    CAPABILITY_SESSION_SETTLEMENT, CAPABILITY_SESSION_VIEWPORT, CAPABILITY_SUBMIT_SEQ,
    CAPABILITY_TASK_QUEUE, CAPABILITY_VIEW_KEY,
};
use spatial_plugin_protocol::content::methods::*;
use spatial_plugin_protocol::{
    ActionCancelParams, ActionExecuteParams, ActionExecuteResult, ActionListResult,
    ActionStateParams, HttpBody, HttpMethod, HttpRequest, HttpResponse, ItemKey,
    MediaDownloadParams, MediaResolveStreamParams, SourceValidateParams, SourceValidateResult,
};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::core_builtin::{self, LOCAL_FS};
use crate::pkgmgr::{self, PackageManager, PkgError, PkgOptions};
use crate::scheduler::{Lane, Scheduler};
use crate::session::{ItemTarget, MediaTarget, SessionBusy, SessionExpired, Sessions};
use crate::supervisor::{Failure, PendingCall, Plugin, Supervisor};

const MAX_PLUGIN_HTTP_BODY: usize = 1024 * 1024;
const MAX_BODY: usize = 16 * 1024 * 1024;
const RPC_DEADLINE: Duration = Duration::from_secs(20);
const STREAM_RESOLVE_DEADLINE: Duration = Duration::from_secs(120);
const LEGACY_AXES_DEADLINE: Duration = Duration::from_secs(60);
const DOWNLOAD_DEADLINE: Duration = Duration::from_secs(6 * 60 * 60);

pub const CAPABILITIES: &[&str] = &[
    CAPABILITY_SESSION_LOAD_CONTROL,
    CAPABILITY_SESSION_VIEWPORT,
    CAPABILITY_ROOTLESS,
    CAPABILITY_POINT_KEYS,
    CAPABILITY_DELTA_STREAM,
    CAPABILITY_ACTIVITY_EVENTS,
    CAPABILITY_GPU_YIELD_ACK,
    CAPABILITY_PANEL_V2,
    CAPABILITY_AXIS_POLE_LABELS,
    CAPABILITY_SUBMIT_SEQ,
    CAPABILITY_SESSION_SETTLEMENT,
    CAPABILITY_PLUGINS_V1,
    CAPABILITY_DYNAMIC_SOURCES_V1,
    CAPABILITY_ITEM_ACTIONS_V1,
    CAPABILITY_MEDIA_REV,
    CAPABILITY_VIEW_KEY,
    CAPABILITY_TASK_QUEUE,
];

#[derive(Deserialize)]
struct MediaRequest<T> {
    #[serde(flatten)]
    media: T,
    source_url: Option<String>,
}

#[derive(Debug)]
enum MediaHttpError {
    Missing,
    Upstream(anyhow::Error),
    Timeout(anyhow::Error),
    Internal(anyhow::Error),
}

impl MediaHttpError {
    fn status(&self) -> u16 {
        match self {
            Self::Missing => 404,
            Self::Upstream(_) => 502,
            Self::Timeout(_) => 504,
            Self::Internal(_) => 500,
        }
    }

    fn lookup(error: anyhow::Error) -> Self {
        if error.is::<SessionExpired>() {
            Self::Missing
        } else if error.is::<SessionBusy>() {
            Self::Timeout(error)
        } else {
            Self::Internal(error)
        }
    }

    fn plugin(error: anyhow::Error) -> Self {
        match error.downcast_ref::<Failure>() {
            Some(Failure::TimedOut | Failure::Cancelled) => Self::Timeout(error),
            Some(_) => Self::Upstream(error),
            None => Self::Internal(error),
        }
    }

    fn file(error: anyhow::Error) -> Self {
        if error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
        {
            Self::Missing
        } else {
            Self::Internal(error)
        }
    }
}

impl std::fmt::Display for MediaHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing => f.write_str("Unknown media item"),
            Self::Upstream(error) | Self::Timeout(error) | Self::Internal(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for MediaHttpError {}

pub struct Host {
    token: String,
    supervisor: Supervisor,
    sessions: Sessions,
    scheduler: Scheduler,
    packages: PackageManager,
}

impl Host {
    pub fn new(
        token: String,
        state: &Path,
        plugins: Option<&Path>,
        paths: &[PathBuf],
    ) -> Result<Self> {
        Self::with_options(token, state, plugins, paths, PkgOptions::default())
    }

    /// Like [`Host::new`], with the package manager's fetcher and builder
    /// replaced.
    pub fn with_options(
        token: String,
        state: &Path,
        plugins: Option<&Path>,
        paths: &[PathBuf],
        options: PkgOptions,
    ) -> Result<Self> {
        if token.is_empty() || token.bytes().any(|byte| !byte.is_ascii_graphic()) {
            bail!("Token must contain printable non-space ASCII characters");
        }
        std::fs::create_dir_all(state)?;
        let state = state.canonicalize()?;
        let cache = state.join("cache");
        std::fs::create_dir_all(&cache)?;
        pkgmgr::startup(&state);
        let supervisor = Supervisor::start(&state, plugins, paths)?;
        let packages = PackageManager::new(&state, supervisor.clone(), options);
        let scheduler = Scheduler::default();
        let sessions = Sessions::with_scheduler(supervisor.clone(), cache, scheduler.clone());
        supervisor.attach_catalog(sessions.catalog_reader())?;
        Ok(Self {
            token,
            supervisor,
            sessions,
            scheduler,
            packages,
        })
    }

    pub fn serve(self: Arc<Self>, server: &Server, listen: SocketAddr) {
        for request in server.incoming_requests() {
            let host = Arc::clone(&self);
            thread::spawn(move || {
                let _ = host.handle(request, listen);
            });
        }
    }

    /// Stops active catalog sessions and waits for their pipelines to flush
    /// warm caches, even while streaming HTTP handler threads hold an `Arc<Host>`.
    pub fn shutdown(&self) {
        self.sessions.shutdown();
    }

    pub fn handle(&self, mut request: Request, listen: SocketAddr) -> std::io::Result<()> {
        let method = request.method().clone();
        let path = request
            .url()
            .split('?')
            .next()
            .unwrap_or_default()
            .to_owned();
        let public = method == Method::Get && path == "/health";
        let authorized = single_header(&request, AUTH_TOKEN_HEADER)
            .is_some_and(|token| crate::tokens_match(&self.token, token));
        if !(public || authorized) {
            return respond(request, 401, error("Invalid spatial token"));
        }
        if let Some((code, reason)) = foreign_request(&request, listen) {
            return respond(request, code, error(reason));
        }
        if method == Method::Post && path == "/catalog/stream" {
            let mut settlement = false;
            let stream = read_projection(&mut request).and_then(|body| {
                settlement = body.has_capability(CAPABILITY_SESSION_SETTLEMENT);
                self.sessions.stream(body)
            });
            return match stream {
                Ok(stream) => respond_stream(request, stream),
                Err(failure) => {
                    let (status, body) = session_error(&failure);
                    if status == 410 && !settlement {
                        request.respond(
                            Response::from_data(crate::session::line(&body))
                                .with_header(content_type("application/x-ndjson"))
                                .with_header(
                                    Header::from_bytes("Cache-Control", "no-store").unwrap(),
                                )
                                .with_header(
                                    Header::from_bytes("X-Content-Type-Options", "nosniff")
                                        .unwrap(),
                                ),
                        )
                    } else {
                        respond(request, status, body)
                    }
                }
            };
        }
        if method == Method::Post && path == "/plugins/install" {
            return self.install_stream(request);
        }
        match self.route(&mut request, &method, &path) {
            Ok(response) => respond_body(request, response.status, response.body),
            Err(failure) => {
                let (status, body) = session_error(&failure);
                respond(request, status, body)
            }
        }
    }

    fn route(&self, request: &mut Request, method: &Method, path: &str) -> Result<HttpResponse> {
        let parts: Vec<_> = path.trim_start_matches('/').split('/').collect();
        let _interactive = match parts.as_slice() {
            ["media", ..] => {
                self.scheduler
                    .try_permit(0, "core:media", "Opening media", Lane::Interactive, 0)
            }
            ["actions", ..] => {
                self.scheduler
                    .try_permit(0, "core:action", "Item actions", Lane::Interactive, 0)
            }
            _ => None,
        };
        let value = match (method, parts.as_slice()) {
            (Method::Get, ["health"]) => json!(HealthResponse {
                status: "ok".into(),
                capabilities: CAPABILITIES
                    .iter()
                    .map(|value| (*value).to_owned())
                    .collect(),
            }),
            (Method::Post, ["projection"]) => {
                self.sessions.projection(read_projection(request)?)?
            }
            (Method::Post, ["catalog", "cancel"]) => {
                #[derive(Deserialize)]
                struct CancelCatalog {
                    session_id: String,
                }
                let cancel = read_body::<CancelCatalog>(request)?;
                self.sessions.cancel(&cancel.session_id)?;
                json!({})
            }
            (Method::Post, ["tasks", "control"]) => {
                self.sessions
                    .control_task(read_body::<TaskControlRequest>(request)?)?;
                json!({})
            }
            (Method::Post, ["viewport"]) => {
                self.sessions
                    .viewport(read_body::<ViewportRequest>(request)?)?;
                json!({})
            }
            (Method::Post, ["media", "stream"]) => json!(self.media_stream(read_body(request)?)?),
            (Method::Post, ["media", "download"]) => {
                json!(self.media_download(read_body(request)?)?)
            }
            (Method::Get, ["plugins"]) => json!(self.supervisor.list()?),
            (Method::Post, ["plugins", "preview"]) => {
                let body = read_body::<PluginPreviewRequest>(request)?;
                match self.packages.preview(&body) {
                    Ok(Some(preview)) => json!(preview),
                    Ok(None) => json!(self.supervisor.preview(body)?),
                    Err(failure) => return Ok(refused(&failure).into()),
                }
            }
            (Method::Post, ["plugins", "resolve"]) => {
                match self
                    .packages
                    .resolve(read_body::<PluginResolveRequest>(request)?)
                {
                    Ok(plan) => json!(plan),
                    Err(failure) => return Ok(refused(&failure).into()),
                }
            }
            (Method::Post, ["plugins", "rollback"]) => {
                let _: PluginMutateRequest = read_body(request)?;
                match self.packages.rollback() {
                    Ok(list) => json!(list),
                    Err(failure) => return Ok(refused(&failure).into()),
                }
            }
            (Method::Post, ["plugins", id, "legacy-axes"]) => {
                let body: LegacyAxesRequest = read_body(request)?;
                let id = decode_segment(id)?;
                let result = self
                    .supervisor
                    .call(&id, PLUGIN_LEGACY_AXES, &body, LEGACY_AXES_DEADLINE)
                    .and_then(|call| call.wait::<LegacyAxesResponse>(LEGACY_AXES_DEADLINE));
                match result {
                    Ok(result) => json!(result),
                    Err(failure) => {
                        let status = match failure.downcast_ref::<Failure>() {
                            Some(Failure::NotEnabled(_)) => 404,
                            Some(Failure::MethodNotFound(_)) => 501,
                            Some(Failure::Unavailable(_) | Failure::Crashed { .. }) => 503,
                            Some(Failure::TimedOut | Failure::Cancelled) => 504,
                            _ => return Err(failure),
                        };
                        return Ok((status, error(&failure.to_string())).into());
                    }
                }
            }
            (Method::Post, ["plugins", id, "uninstall"]) => {
                let body: PluginMutateRequest = read_body(request)?;
                match self.packages.uninstall(&decode_segment(id)?, body.cascade) {
                    Ok(list) => json!(list),
                    Err(failure) => return Ok(refused(&failure).into()),
                }
            }
            (Method::Post, ["plugins", id, "enable"]) => {
                let _: PluginMutateRequest = read_body(request)?;
                json!(self
                    .supervisor
                    .set_enabled(&decode_segment(id)?, true, false)?)
            }
            (Method::Post, ["plugins", id, "disable"]) => {
                let body: PluginMutateRequest = read_body(request)?;
                json!(self
                    .supervisor
                    .set_enabled(&decode_segment(id)?, false, body.cascade)?)
            }
            (Method::Post, ["plugins", id, "restart"]) => {
                let _: PluginMutateRequest = read_body(request)?;
                json!(self.supervisor.restart(&decode_segment(id)?)?)
            }
            (Method::Put, ["plugins", id, "config"]) => {
                let body: PluginConfigRequest = read_body(request)?;
                json!(self
                    .supervisor
                    .configure(&decode_segment(id)?, body.values)?)
            }
            (Method::Get, ["plugins", id, "logs"]) => {
                json!(self.supervisor.logs(&decode_segment(id)?)?)
            }
            (Method::Get, ["sources", "schemas"]) => json!(self.source_schemas()?),
            (Method::Post, ["sources", "validate"]) => {
                json!(self.source_validate(read_body(request)?)?)
            }
            (Method::Get, ["actions", "catalog"]) => json!(self.actions(None, None)?),
            (Method::Get, ["items", key, "actions"]) => {
                let session = request
                    .url()
                    .split_once('?')
                    .and_then(|(_, query)| {
                        query
                            .split('&')
                            .find_map(|part| part.strip_prefix("session_id="))
                    })
                    .map(decode_segment)
                    .transpose()?;
                json!(self.actions(Some(&decode_segment(key)?), session.as_deref())?)
            }
            (Method::Post, ["items", "action"]) => json!(self.action_execute(read_body(request)?)?),
            (Method::Post, ["items", "action", job, "cancel"]) => {
                self.action_cancel(&decode_segment(job)?)?;
                json!({})
            }
            _ => return self.plugin_http(request, method, path),
        };
        Ok((200, value).into())
    }

    fn plugin_http(
        &self,
        request: &mut Request,
        method: &Method,
        path: &str,
    ) -> Result<HttpResponse> {
        let unknown = || (404, error("Unknown viewer API route")).into();
        let method = match method {
            Method::Get => HttpMethod::Get,
            Method::Post => HttpMethod::Post,
            _ => return Ok(unknown()),
        };
        let Some(plugin) = self.supervisor.http_route(method, path)? else {
            return Ok(unknown());
        };
        if !path.is_ascii()
            || path
                .bytes()
                .any(|byte| !byte.is_ascii_graphic() || matches!(byte, b'#' | b'\\'))
            || path[1..].split('/').any(|segment| {
                let decoded = percent_decode_str(segment).decode_utf8();
                segment.is_empty()
                    || decoded.is_err()
                    || decoded.is_ok_and(|segment| {
                        matches!(segment.as_ref(), "." | "..")
                            || segment.chars().any(char::is_control)
                    })
            })
        {
            bail!("Invalid plugin HTTP path");
        }
        let query = request.url().split_once('?').map_or("", |(_, query)| query);
        let params = HttpRequest {
            method,
            path: path.to_owned(),
            query: form_urlencoded::parse(query.as_bytes())
                .into_owned()
                .collect(),
            body: read_plugin_http_body(request)?,
        };
        let result = self
            .supervisor
            .call(&plugin, HTTP_HANDLE, &params, RPC_DEADLINE)
            .and_then(|call| call.wait::<HttpResponse>(RPC_DEADLINE));
        Ok(match result {
            Ok(response) if (200..=599).contains(&response.status) => response,
            Ok(_) => (502, error("Invalid plugin HTTP status")).into(),
            Err(failure) => match failure.downcast_ref::<Failure>() {
                Some(Failure::NotEnabled(_)) => unknown(),
                Some(Failure::TimedOut | Failure::Cancelled) => {
                    (504, error(&failure.to_string())).into()
                }
                _ => (502, error(&failure.to_string())).into(),
            },
        })
    }

    /// Spends the plan and streams the install's progress as NDJSON. Refusals
    /// (stale or spent plan, busy lock) are plain status responses.
    fn install_stream(&self, mut request: Request) -> std::io::Result<()> {
        let started = read_body::<PluginInstallRequest>(&mut request)
            .map_err(|failure| PkgError::BadRequest(failure.to_string()))
            .and_then(|body| self.packages.begin_install(&body.plan_id));
        let job = match started {
            Ok(job) => job,
            Err(failure) => {
                let (status, body) = refused(&failure);
                return respond(request, status, body);
            }
        };
        let (send, receive) = std::sync::mpsc::channel::<Vec<u8>>();
        thread::spawn(move || {
            job.run(move |event| {
                let mut line = serde_json::to_vec(&event).expect("serializable install event");
                line.push(b'\n');
                send.send(line).is_ok()
            });
        });
        respond_stream(
            request,
            EventReader {
                receive,
                pending: Vec::new(),
                offset: 0,
            },
        )
    }

    fn media_target(
        &self,
        point_key: Option<String>,
        path: String,
        source_url: Option<String>,
        session_id: Option<&str>,
    ) -> Result<MediaTarget, MediaHttpError> {
        let path = if path.is_empty() {
            source_url.unwrap_or_default()
        } else {
            path
        };
        let target = self
            .sessions
            .media(point_key, path, session_id)
            .map_err(MediaHttpError::lookup)?
            .ok_or(MediaHttpError::Missing)?;
        if let MediaTarget::File(path) = &target {
            let metadata =
                std::fs::metadata(path).map_err(|error| MediaHttpError::file(error.into()))?;
            if !metadata.is_file() {
                return Err(MediaHttpError::Missing);
            }
        }
        Ok(target)
    }

    fn media_stream(&self, request: MediaRequest<MediaStreamRequest>) -> Result<MediaStream> {
        let target = self.media_target(
            request.media.point_key,
            request.media.path,
            request.source_url,
            request.media.session_id.as_deref(),
        )?;
        match target {
            MediaTarget::Stream {
                plugin_id,
                local_key,
                handle,
            } => Ok(self
                .supervisor
                .call(
                    &plugin_id,
                    MEDIA_RESOLVE_STREAM,
                    &MediaResolveStreamParams {
                        item_key: local_key,
                        handle,
                    },
                    STREAM_RESOLVE_DEADLINE,
                )
                .and_then(|call| call.wait(STREAM_RESOLVE_DEADLINE))
                .map_err(MediaHttpError::plugin)?),
            MediaTarget::File(path) => Ok(MediaStream {
                video: MediaInput {
                    url: path,
                    http_headers: Vec::new(),
                },
                audio: None,
            }),
        }
    }

    fn media_download(&self, request: MediaRequest<MediaDownloadRequest>) -> Result<MediaDownload> {
        let directory = request.media.directory;
        if directory
            .as_deref()
            .is_some_and(|path| path.trim().is_empty() || path.contains('\0'))
        {
            bail!("Invalid download directory")
        }
        let target = self.media_target(
            request.media.point_key,
            request.media.path,
            request.source_url,
            request.media.session_id.as_deref(),
        )?;
        match target {
            MediaTarget::Stream {
                plugin_id,
                local_key,
                handle,
            } => Ok(self
                .supervisor
                .call(
                    &plugin_id,
                    MEDIA_DOWNLOAD,
                    &MediaDownloadParams {
                        item_key: local_key,
                        handle,
                        directory,
                    },
                    DOWNLOAD_DEADLINE,
                )
                .and_then(|call| call.wait(DOWNLOAD_DEADLINE))
                .map_err(MediaHttpError::plugin)?),
            MediaTarget::File(path) => {
                let saved_path = if let Some(directory) = directory {
                    save_copy(Path::new(&path), Path::new(&directory))
                        .map_err(MediaHttpError::file)?
                } else {
                    path
                };
                Ok(MediaDownload { saved_path })
            }
        }
    }

    fn source_schemas(&self) -> Result<SourcesSchemasResponse> {
        let mut schemas = vec![core_builtin::local_schema()];
        let mut requests = Vec::new();
        for plugin in self
            .supervisor
            .plugins()?
            .into_iter()
            .filter(|plugin| plugin.enabled && !plugin.manifest.sources.is_empty())
        {
            let call = self.supervisor.call(
                &plugin.id.to_string(),
                SOURCE_SCHEMA,
                &json!({}),
                RPC_DEADLINE,
            );
            requests.push((plugin, call));
        }
        let deadline = InstantDeadline::new();
        for (plugin, call) in requests {
            let mut plugin_schemas = call
                .and_then(|call| call.wait::<SchemaReply>(deadline.remaining()))
                .map(SchemaReply::into_vec)
                .unwrap_or_default();
            if plugin_schemas.is_empty() {
                plugin_schemas.extend(plugin.manifest.sources.iter().map(|source| SourceSchema {
                    plugin_id: plugin.id.to_string(),
                    alias: plugin.alias.to_string(),
                    label: source.label.clone(),
                    description: source.description.clone(),
                    widgets: Vec::new(),
                    visible_when: BTreeMap::new(),
                    numeric_presets: Default::default(),
                    uses_browser_cookies: source.uses_browser_cookies,
                }));
            }
            schemas.extend(plugin_schemas.into_iter().map(|mut schema| {
                schema.plugin_id = plugin.id.to_string();
                schema.alias = plugin.alias.to_string();
                schema.uses_browser_cookies |= plugin
                    .manifest
                    .sources
                    .iter()
                    .any(|source| source.uses_browser_cookies);
                schema
            }));
        }
        Ok(SourcesSchemasResponse { schemas })
    }

    fn source_validate(&self, request: SourceValidateRequest) -> Result<SourceValidateResult> {
        if request.plugin_id == LOCAL_FS {
            return Ok(core_builtin::validate_local(&request.config));
        }
        self.supervisor
            .call(
                &request.plugin_id,
                SOURCE_VALIDATE,
                &SourceValidateParams {
                    config: request.config,
                },
                RPC_DEADLINE,
            )?
            .wait(RPC_DEADLINE)
    }

    fn actions(&self, key: Option<&str>, session: Option<&str>) -> Result<ActionCatalogResponse> {
        let item = key
            .map(|key| self.sessions.item(key, session)?.context("Unknown item"))
            .transpose()?;
        let applicable = |action: &ActionDescriptor| {
            item.as_ref()
                .is_none_or(|item| item_action_applies(item, action))
        };
        let deadline = InstantDeadline::new();
        let mut actions = Vec::new();
        let mut catalog_downloads_directory = None;
        let mut calls = Vec::new();
        for plugin in self
            .supervisor
            .plugins()?
            .into_iter()
            .filter(|plugin| plugin.enabled && !plugin.manifest.actions.is_empty())
        {
            let id = plugin.id.to_string();
            let call = self
                .supervisor
                .call(&id, ACTION_LIST, &json!({}), RPC_DEADLINE);
            calls.push((plugin, call));
        }
        let mut states: Vec<(Plugin, Vec<ActionDescriptor>, Result<PendingCall>)> = Vec::new();
        for (plugin, call) in calls {
            let id = plugin.id.to_string();
            let listed = call.and_then(|call| call.wait::<ActionListResult>(deadline.remaining()));
            if id == spatial_api::UrlCatalog::SOURCE_PLUGIN_ID {
                catalog_downloads_directory = approved_downloads_directory(&plugin);
            }
            let mut listed =
                listed.map_or_else(|_| manifest_actions(&plugin), |result| result.actions);
            for action in &mut listed {
                action.plugin_id = id.clone();
                action.id = qualify_id(&plugin, &action.id);
                action.state_authoritative = false;
                action.job_state = None;
            }
            listed.retain(applicable);
            if let Some(item) = &item {
                if listed.iter().any(|action| action.dynamic_state) {
                    let (local_key, ingest_id) = item
                        .origins
                        .get(&id)
                        .cloned()
                        .or_else(|| {
                            key.and_then(|raw| ItemKey::parse(raw).ok())
                                .map(|key| (key, None))
                        })
                        .context("Invalid item key")?;
                    let state = self.supervisor.call(
                        &id,
                        ACTION_STATE,
                        &ActionStateParams {
                            item_key: local_key,
                            ingest_id: if id == spatial_api::UrlCatalog::SOURCE_PLUGIN_ID {
                                ingest_id
                            } else {
                                None
                            },
                        },
                        RPC_DEADLINE,
                    );
                    states.push((plugin, listed, state));
                    continue;
                }
            }
            actions.extend(listed);
        }
        for (plugin, mut listed, state) in states {
            if let Ok(state) =
                state.and_then(|call| call.wait::<ActionListResult>(deadline.remaining()))
            {
                for update in state.actions {
                    let id = qualify_id(&plugin, &update.id);
                    if let Some(action) = listed.iter_mut().find(|action| action.id == id) {
                        action.label = update.label;
                        action.disabled = update.disabled;
                        action.value = update.value;
                        action.job_state = update.job_state;
                        action.state_authoritative = true;
                    }
                }
            }
            actions.extend(listed);
        }
        Ok(ActionCatalogResponse {
            actions,
            catalog_downloads_directory,
        })
    }

    fn action_execute(&self, request: ActionExecuteRequest) -> Result<ActionExecuteResponse> {
        let (alias, action_id) = request
            .action_id
            .split_once("::")
            .context("Expected a qualified action id")?;
        let plugin = self
            .supervisor
            .plugins()?
            .into_iter()
            .find(|plugin| plugin.enabled && alias == plugin.alias.as_str())
            .context("Unknown action plugin")?;
        let id = plugin.id.to_string();
        let session = request.session_id.as_deref();
        let actions = self.actions(request.point_keys.first().map(String::as_str), session)?;
        let action = actions
            .actions
            .iter()
            .find(|candidate| candidate.id == request.action_id)
            .context("Action is unavailable")?;
        if (action.scope == ActionTargetScope::SingleBillboard && request.point_keys.len() != 1)
            || (action.scope == ActionTargetScope::Space && !request.point_keys.is_empty())
        {
            bail!("Invalid target for action");
        }
        let targets = request
            .point_keys
            .iter()
            .map(|key| {
                let item = self
                    .sessions
                    .item(key, session)?
                    .context("Unknown action target")?;
                if !item_action_applies(&item, action) {
                    bail!("Action is unavailable for {key}")
                }
                let target = item
                    .origins
                    .get(&id)
                    .cloned()
                    .unwrap_or((ItemKey::parse(key.clone())?, None));
                Ok(target)
            })
            .collect::<Result<Vec<_>>>()?;
        let (item_keys, mut ingest_ids): (Vec<_>, Vec<_>) = targets.into_iter().unzip();
        if id != spatial_api::UrlCatalog::SOURCE_PLUGIN_ID {
            ingest_ids.clear();
        }
        if action.disabled
            && !action
                .job_state
                .as_ref()
                .is_some_and(|state| state.status == ActionJobStatus::Running)
        {
            bail!("Action is unavailable");
        }
        let requested_job_id = crate::token()?;
        let watch = (id == spatial_api::UrlCatalog::SOURCE_PLUGIN_ID
            && action_id == spatial_plugin_url_catalog::ACTION_DOWNLOAD)
            .then(|| self.supervisor.watch_action(&id, &requested_job_id))
            .transpose()?;
        let mut result: ActionExecuteResult = self
            .supervisor
            .call(
                &id,
                ACTION_EXECUTE,
                &ActionExecuteParams {
                    action_id: action_id.into(),
                    job_id: requested_job_id.clone(),
                    item_keys,
                    ingest_ids,
                    current_entries: request.current_entries,
                    download_directory: request.download_directory,
                    value: request.value,
                    session_id: request.session_id.clone(),
                    space_position: request.space_position,
                },
                RPC_DEADLINE,
            )?
            .wait(RPC_DEADLINE)?;
        for effect in &mut result.effects {
            if let TypedEffect::SetActionState { job_id, .. } = effect {
                *job_id = qualify_job_id(&plugin, job_id);
            }
        }
        let job_id = match result.effects.iter().find_map(|effect| match effect {
            TypedEffect::SetActionState { job_id, state } => Some((job_id, state)),
            _ => None,
        }) {
            Some((job_id, state)) => {
                result.state = Some(state.clone());
                Some(job_id.clone())
            }
            None => result
                .state
                .as_ref()
                .map(|_| qualify_job_id(&plugin, &requested_job_id)),
        };
        let declared: BTreeSet<_> = action
            .effects
            .iter()
            .map(|effect| json!(effect).to_string())
            .collect();
        result.effects.retain(|effect| {
            json!(effect)["kind"]
                .as_str()
                .is_some_and(|kind| declared.contains(&json!(kind).to_string()))
        });
        if let (Some(state), Some(job_id)) = (&result.state, &job_id) {
            self.sessions.action(
                json!({
                    "kind": "action_state", "job_id": job_id, "action_id": request.action_id,
                    "point_key": request.point_keys.first(), "state": state,
                }),
                session,
            );
        }
        if let Some((watch, job)) = watch.zip(job_id.as_ref()).filter(|(_, job)| {
            **job == qualify_job_id(&plugin, &requested_job_id)
                && result
                    .state
                    .as_ref()
                    .is_some_and(|state| state.status == ActionJobStatus::Running)
        }) {
            self.sessions.follow_action(
                watch,
                request.session_id,
                job.clone(),
                request.action_id,
                request.point_keys.into_iter().next(),
                DOWNLOAD_DEADLINE,
            );
        }
        let expose_job_id = result
            .state
            .is_some_and(|state| state.status == ActionJobStatus::Running)
            || result
                .effects
                .iter()
                .any(|effect| matches!(effect, TypedEffect::SetActionState { .. }));
        Ok(ActionExecuteResponse {
            job_id: job_id.filter(|_| expose_job_id),
            effects: result.effects,
        })
    }

    fn action_cancel(&self, job_id: &str) -> Result<()> {
        let (alias, job_id) = job_id
            .split_once("::")
            .context("Expected a qualified job id")?;
        let plugin = self
            .supervisor
            .plugins()?
            .into_iter()
            .find(|plugin| plugin.enabled && alias == plugin.alias.as_str())
            .context("Unknown action plugin")?;
        self.supervisor
            .call(
                &plugin.id.to_string(),
                ACTION_CANCEL,
                &ActionCancelParams {
                    job_id: job_id.into(),
                },
                RPC_DEADLINE,
            )?
            .wait::<Value>(RPC_DEADLINE)?;
        Ok(())
    }
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum SchemaReply {
    Single(SourceSchema),
    List(Vec<SourceSchema>),
    Wrapped(SourcesSchemasResponse),
}

impl SchemaReply {
    fn into_vec(self) -> Vec<SourceSchema> {
        match self {
            Self::Wrapped(response) => response.schemas,
            Self::List(schemas) => schemas,
            Self::Single(schema) => vec![schema],
        }
    }
}

struct InstantDeadline(std::time::Instant);
impl InstantDeadline {
    fn new() -> Self {
        Self(std::time::Instant::now() + RPC_DEADLINE)
    }
    fn remaining(&self) -> Duration {
        self.0.saturating_duration_since(std::time::Instant::now())
    }
}

fn approved_downloads_directory(plugin: &Plugin) -> Option<String> {
    let version = plugin.manifest.cache_version.as_deref()?;
    let data_dir = plugin.data_dir.canonicalize().ok()?;
    let expected = data_dir
        .join("cache")
        .join(format!("v{version}"))
        .join("downloads");
    let canonical = expected.canonicalize().ok()?;
    (canonical == expected && canonical.is_dir() && canonical.starts_with(&data_dir))
        .then(|| canonical.to_str().map(str::to_owned))
        .flatten()
}

fn manifest_actions(plugin: &Plugin) -> Vec<ActionDescriptor> {
    plugin
        .manifest
        .actions
        .iter()
        .map(|action| ActionDescriptor {
            id: qualify_id(plugin, &action.id),
            plugin_id: plugin.id.to_string(),
            label: action.label.clone(),
            section: action.section.clone(),
            kind: action.kind,
            scope: action.scope,
            when: action.when.clone(),
            effects: action.effects.clone(),
            dynamic_state: action.dynamic_state,
            value: None,
            disabled: false,
            state_authoritative: false,
            job_state: None,
        })
        .collect()
}

fn qualify_job_id(plugin: &Plugin, id: &str) -> String {
    format!("{}::{id}", plugin.alias)
}

fn qualify_id(plugin: &Plugin, id: &str) -> String {
    let prefix = format!("{}::", plugin.alias);
    if id.starts_with(&prefix) {
        id.into()
    } else {
        format!("{prefix}{id}")
    }
}

fn save_copy(path: &Path, directory: &Path) -> Result<String> {
    let name = path.file_name().context("Media has no filename")?;
    std::fs::create_dir_all(directory)?;
    let mut source = crate::transport::open_approved(&path.canonicalize()?)?;
    if !source.metadata()?.is_file() {
        bail!("Media is not a regular file")
    }
    let mut output = tempfile::NamedTempFile::new_in(directory)?;
    std::io::copy(&mut source, &mut output)?;
    let target = directory.join(name);
    output.persist_noclobber(&target)?;
    Ok(target.to_string_lossy().into_owned())
}

fn decode_segment(segment: &str) -> Result<String> {
    let decoded = percent_decode_str(segment).decode_utf8()?;
    if decoded.is_empty() || decoded.chars().any(char::is_control) {
        bail!("Invalid URL segment")
    }
    Ok(decoded.into_owned())
}

fn read_projection(request: &mut Request) -> Result<ProjectionRequest> {
    let mut body: Value = read_body(request)?;
    if body.get("sources").is_some() {
        body["url_catalogs"] = json!([]);
    }
    Ok(serde_json::from_value(body)?)
}

fn read_body<T: DeserializeOwned>(request: &mut Request) -> Result<T> {
    let bytes = read_body_bytes(request, MAX_BODY)?;
    serde_json::from_slice(&bytes).context("Invalid JSON request body")
}

fn read_body_bytes(request: &mut Request, limit: usize) -> Result<Vec<u8>> {
    if request.body_length().is_some_and(|size| size > limit) {
        bail!("Request body is too large");
    }
    let mut bytes = Vec::new();
    request
        .as_reader()
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        bail!("Request body is too large");
    }
    Ok(bytes)
}

fn read_plugin_http_body(request: &mut Request) -> Result<Option<HttpBody>> {
    let json_body = single_header(request, "Content-Type")
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| {
            let mime = value.trim().to_ascii_lowercase();
            mime == "application/json" || mime.ends_with("+json")
        });
    let bytes = read_body_bytes(request, MAX_PLUGIN_HTTP_BODY)?;
    if bytes.is_empty() {
        return Ok(None);
    }
    let body = if json_body {
        HttpBody::Json(serde_json::from_slice(&bytes).context("Invalid JSON request body")?)
    } else {
        HttpBody::Text(String::from_utf8(bytes).context("Request body must be UTF-8 text or JSON")?)
    };
    Ok(Some(body))
}

fn single_header<'a>(request: &'a Request, name: &'static str) -> Option<&'a str> {
    let mut headers = request
        .headers()
        .iter()
        .filter(|header| header.field.equiv(name));
    let first = headers.next()?;
    headers.next().is_none().then(|| first.value.as_str())
}

fn foreign_request(request: &Request, listen: SocketAddr) -> Option<(u16, &'static str)> {
    if request
        .headers()
        .iter()
        .any(|header| header.field.equiv("Origin"))
    {
        return Some((403, "Requests from web pages are refused."));
    }
    let allowed = [
        listen.to_string(),
        format!("127.0.0.1:{}", listen.port()),
        format!("localhost:{}", listen.port()),
        format!("[::1]:{}", listen.port()),
    ];
    if !single_header(request, "Host").is_some_and(|host| {
        allowed
            .iter()
            .any(|candidate| host.eq_ignore_ascii_case(candidate))
    }) {
        return Some((403, "Request Host does not match the server address."));
    }
    if matches!(request.method(), Method::Post | Method::Put)
        && !single_header(request, "Content-Type").is_some_and(|content| {
            content.split(';').next().is_some_and(|media_type| {
                media_type.trim().eq_ignore_ascii_case("application/json")
            })
        })
    {
        return Some((403, "Request bodies must be sent as application/json."));
    }
    None
}

/// The status and body for a refused package-manager request.
fn refused(failure: &PkgError) -> (u16, Value) {
    (failure.status(), error(failure.message()))
}

/// Feeds queued NDJSON lines to a chunked response and fills quiet stretches
/// with heartbeats, so a dropped client is noticed and a long build is not
/// mistaken for a stalled one.
struct EventReader {
    receive: std::sync::mpsc::Receiver<Vec<u8>>,
    pending: Vec<u8>,
    offset: usize,
}

const HEARTBEAT_EVERY: Duration = Duration::from_secs(5);

impl Read for EventReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.offset >= self.pending.len() {
            self.pending = match self.receive.recv_timeout(HEARTBEAT_EVERY) {
                Ok(line) => line,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    let mut line = serde_json::to_vec(&PluginInstallEvent::Heartbeat)
                        .expect("serializable install event");
                    line.push(b'\n');
                    line
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Ok(0),
            };
            self.offset = 0;
        }
        let count = buffer.len().min(self.pending.len() - self.offset);
        buffer[..count].copy_from_slice(&self.pending[self.offset..self.offset + count]);
        self.offset += count;
        Ok(count)
    }
}

fn error(message: &str) -> Value {
    json!({"error": message})
}

fn item_action_applies(item: &ItemTarget, action: &ActionDescriptor) -> bool {
    action.when.evaluate(&item.caps, &item.cap_table)
        && (action.plugin_id != spatial_api::UrlCatalog::SOURCE_PLUGIN_ID
            || item
                .origins
                .get(&action.plugin_id)
                .is_some_and(|(_, ingest_id)| ingest_id.is_some()))
}

fn session_error(failure: &anyhow::Error) -> (u16, Value) {
    if let Some(media) = failure.downcast_ref::<MediaHttpError>() {
        (media.status(), error(&media.to_string()))
    } else if let Some(expired) = failure.downcast_ref::<SessionExpired>() {
        (
            410,
            json!({"kind": "session_expired", "error": "session_expired", "session_id": expired.0, "reason": "Session expired"}),
        )
    } else if let Some(busy) = failure.downcast_ref::<SessionBusy>() {
        (503, json!({"error": "session_busy", "session_id": busy.0}))
    } else {
        (400, error(&failure.to_string()))
    }
}

fn content_type(mime: &str) -> Header {
    Header::from_bytes("Content-Type", mime).expect("valid content type")
}

fn respond_stream(request: Request, mut stream: impl Read) -> std::io::Result<()> {
    if *request.http_version() < tiny_http::HTTPVersion(1, 1) {
        return respond(request, 505, error("Catalog streaming requires HTTP/1.1"));
    }
    // tiny_http's standard response buffers small chunks until it reaches 8 KiB.
    // Write and flush each chunk so a single snapshot or heartbeat arrives promptly.
    let mut writer = request.into_writer();
    writer.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")?;
    writer.flush()?;
    let mut buffer = [0; 16 * 1024];
    loop {
        let length = stream.read(&mut buffer)?;
        write!(writer, "{length:x}\r\n")?;
        writer.write_all(&buffer[..length])?;
        writer.write_all(b"\r\n")?;
        writer.flush()?;
        if length == 0 {
            return Ok(());
        }
    }
}

fn respond(request: Request, status: u16, value: Value) -> std::io::Result<()> {
    respond_body(request, status, HttpBody::Json(value))
}

fn respond_body(request: Request, status: u16, body: HttpBody) -> std::io::Result<()> {
    let (mime, bytes) = match body {
        HttpBody::Json(value) => (
            "application/json",
            serde_json::to_vec(&value).expect("serializable HTTP response"),
        ),
        HttpBody::Text(value) => ("text/plain; charset=utf-8", value.into_bytes()),
    };
    let length = bytes.len();
    request.respond(Response::new(
        status.into(),
        vec![content_type(mime)],
        Cursor::new(bytes),
        Some(length),
        None,
    ))
}

#[cfg(test)]
mod session_error_tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn plugin_media_failures_have_typed_http_statuses() {
        for (failure, expected) in [
            (Failure::Rejected("Cannot resolve".into()), 502),
            (
                Failure::Crashed {
                    attributed: true,
                    reason: "Worker crashed".into(),
                },
                502,
            ),
            (Failure::TimedOut, 504),
            (Failure::Cancelled, 504),
        ] {
            assert_eq!(
                session_error(&MediaHttpError::plugin(failure.into()).into()).0,
                expected
            );
        }
        assert_eq!(
            session_error(&MediaHttpError::plugin(anyhow::anyhow!("internal")).into()).0,
            500
        );
        assert_eq!(STREAM_RESOLVE_DEADLINE, Duration::from_secs(120));
        assert_eq!(MAX_BODY, 16 * 1024 * 1024);
    }

    #[test]
    fn builtin_url_action_requires_a_live_ingest_in_the_resolved_session() {
        let plugin = spatial_api::UrlCatalog::SOURCE_PLUGIN_ID;
        let action: ActionDescriptor = serde_json::from_value(json!({
            "id": "save", "plugin_id": plugin, "label": "Save"
        }))
        .unwrap();
        let mut item = ItemTarget {
            origins: Default::default(),
            caps: Vec::new(),
            cap_table: Vec::new(),
        };
        let key = ItemKey::parse("url:sample").unwrap();
        assert!(!item_action_applies(&item, &action));
        item.origins.insert(plugin.into(), (key.clone(), None));
        assert!(!item_action_applies(&item, &action));
        item.origins.insert(plugin.into(), (key, Some(7)));
        assert!(item_action_applies(&item, &action));
    }

    #[test]
    fn live_session_timeout_is_retryable_but_disconnected_session_expires() {
        let (worker, reply) = mpsc::channel::<Result<()>>();
        let timed_out =
            crate::session::wait_for_command(reply, "live", Duration::ZERO).unwrap_err();
        assert_eq!(
            session_error(&timed_out),
            (503, json!({"error": "session_busy", "session_id": "live"}))
        );
        drop(worker);

        let (worker, reply) = mpsc::channel::<Result<()>>();
        drop(worker);
        let disconnected =
            crate::session::wait_for_command(reply, "closed", Duration::ZERO).unwrap_err();
        let (status, body) = session_error(&disconnected);
        assert_eq!(status, 410);
        assert_eq!(body["error"], "session_expired");
    }
}
