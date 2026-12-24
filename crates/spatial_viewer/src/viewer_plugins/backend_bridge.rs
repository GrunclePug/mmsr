//! Scoped backend bridge for sandboxed viewer plugin modules.
//!
//! Routes validated sandbox requests safely out of the Wasm guest:
//! - `BackendCall::PluginHttp`: verified against the module's manifest
//!   `viewer_plugin_http` allowlist and proxied via
//!   `PluginsClient::spawn_viewer_plugin_http_proxy` (`/viewer-plugins/proxy/<alias>/*`).
//! - `BackendCall::DispatchAction`: click-gesture-gated in the sandbox, verified
//!   against the module's explicit `viewer_dispatch_actions` allowlist and
//!   resolved through `OpaquePointTokens`, executed via
//!   `SpatialApiClient::execute_action_for_viewer_module` (with
//!   `X-Spatial-Viewer-Module` provenance),
//!   and every returned `TypedEffect` is filtered through `EffectEngine::handle_from_viewer_module`
//!   with explicit `viewer_module_id` provenance (never silently bypassing URL or source
//!   confirmations).
//! - `CameraFocusRequest`: click-gesture-gated smooth `CameraFlight` focus with
//!   finite/clamped cube coordinates.
//! - `ToastMessage`: sanitized `ViewerNotices` HUD toast notifications.
//!
//! All async HTTP and action replies are tagged with `(ModuleKey, generation)` and
//! silently dropped whenever a module is unloaded, reloaded, or quarantined before
//! the response arrives.

use std::collections::{HashMap, HashSet};

use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy::winit::{EventLoopProxyWrapper, WinitUserEvent};
use crossbeam_channel::{bounded, Receiver, TryRecvError};
use spatial_api::{
    ActionExecuteRequest, ActionExecuteResponse, ControlValue, PluginRuntimeKind,
    ViewerModuleDescriptor,
};
use spatial_viewer_sandbox::{
    validate_plugin_http_request, BackendCall, CameraFocusRequest, ModuleKey, ModulePermissions,
    OpaquePointTokens, PluginEvent, ToastMessage,
};
use spatial_viewer_ui::{
    sanitize_plugin_text, ControlPanelState, DownloadSettings, StartMenuState, ViewerNotices,
};

use crate::billboard_menu::{
    open_in_default_app, open_url_in_browser, reveal_in_file_browser, ClipboardHandle,
};
use crate::download_folder::download_directory;
use crate::effects::{same_sources, EffectContext, EffectOutcome, SideEffect};
use crate::fit_view::{fly_to_fit, CameraFlight};
use crate::item_actions::ItemActions;
use crate::plugins_client::PluginsClient;
use crate::session_stream::{cube_to_world, SessionStreamTask};
use crate::{ExplorerScene, FlyCamera};

/// Maximum concurrent in-flight HTTP proxy calls per viewer module.
const MAX_IN_FLIGHT_HTTP_PER_MODULE: usize = 2;
/// Maximum concurrent in-flight dispatched backend actions per viewer module.
const MAX_IN_FLIGHT_ACTIONS_PER_MODULE: usize = 2;
/// Maximum HTTP request body size accepted from a Wasm guest (256 KiB).
const MAX_HTTP_REQUEST_BODY_BYTES: usize = 256 * 1024;
/// Maximum HTTP response body size delivered back to a Wasm guest (1 MiB).
const MAX_HTTP_RESPONSE_BYTES: usize = 1024 * 1024;
/// Maximum toast text characters forwarded into `ViewerNotices`.
const MAX_TOAST_CHARS: usize = 120;
/// Clamped coordinate bounds for guest-requested camera focus targets.
const MAX_FOCUS_COORD_CUBES: f32 = 10_000.0;
const MIN_FOCUS_RADIUS_CUBES: f32 = 0.5;
const MAX_FOCUS_RADIUS_CUBES: f32 = 128.0;

struct InFlightHttp {
    module_key: ModuleKey,
    generation: u64,
    request_id: u64,
    receiver: Receiver<Result<(u16, String), String>>,
}

struct InFlightAction {
    module_key: ModuleKey,
    generation: u64,
    request_id: u64,
    plugin_id: String,
    qualified_action_id: String,
    /// Where the pointer was at the click, for questions about the result.
    clicked_at: Option<Vec2>,
    receiver: Receiver<Result<ActionExecuteResponse, String>>,
}

struct QueuedBackendCall {
    module_key: ModuleKey,
    generation: u64,
    descriptor: ViewerModuleDescriptor,
    call: BackendCall,
}

/// Coordinates scoped async HTTP proxy requests, allowlisted action execution,
/// click-gated camera focus flights, and sanitized HUD toasts for viewer modules.
#[derive(Resource, Default)]
pub(crate) struct PluginBackendBridge {
    queued_calls: Vec<QueuedBackendCall>,
    queued_focus: Option<CameraFocusRequest>,
    queued_toasts: Vec<(String, ToastMessage)>,
    in_flight_http: Vec<InFlightHttp>,
    in_flight_actions: Vec<InFlightAction>,
    completed_events: Vec<(ModuleKey, u64, PluginEvent)>,
}

impl PluginBackendBridge {
    pub(crate) fn enqueue_call(
        &mut self,
        module_key: ModuleKey,
        generation: u64,
        descriptor: ViewerModuleDescriptor,
        call: BackendCall,
    ) {
        self.queued_calls.push(QueuedBackendCall {
            module_key,
            generation,
            descriptor,
            call,
        });
    }

    pub(crate) fn enqueue_camera_focus(&mut self, focus: CameraFocusRequest) {
        self.queued_focus = Some(focus);
    }

    pub(crate) fn enqueue_toast(&mut self, plugin_alias: String, toast: ToastMessage) {
        if self.queued_toasts.len() >= 16 {
            self.queued_toasts.remove(0);
        }
        self.queued_toasts.push((plugin_alias, toast));
    }

    /// Cancels all queued and in-flight backend work for `module_key` (on unload,
    /// reload, or quarantine) so stale replies can never reach a new generation.
    pub(crate) fn cancel_module(&mut self, module_key: &ModuleKey) {
        self.queued_calls.retain(|c| &c.module_key != module_key);
        self.in_flight_http.retain(|h| &h.module_key != module_key);
        self.in_flight_actions
            .retain(|a| &a.module_key != module_key);
        self.completed_events.retain(|(k, _, _)| k != module_key);
    }

    /// Drains replies matching currently active `(ModuleKey -> generation)` pairs,
    /// dropping any stale responses from unloaded or reloaded module generations.
    pub(crate) fn drain_replies(
        &mut self,
        live_generations: &HashMap<ModuleKey, u64>,
    ) -> Vec<(ModuleKey, PluginEvent)> {
        let mut out = Vec::new();
        for (key, gen, event) in self.completed_events.drain(..) {
            if live_generations.get(&key).copied() == Some(gen) {
                out.push((key, event));
            }
        }
        out
    }

    fn in_flight_http_count(&self, module_key: &ModuleKey) -> usize {
        self.in_flight_http
            .iter()
            .filter(|h| &h.module_key == module_key)
            .count()
    }

    fn in_flight_action_count(&self, module_key: &ModuleKey) -> usize {
        self.in_flight_actions
            .iter()
            .filter(|a| &a.module_key == module_key)
            .count()
    }

    #[cfg(test)]
    pub(crate) fn in_flight_counts(&self) -> (usize, usize) {
        (self.in_flight_http.len(), self.in_flight_actions.len())
    }
}

/// Executes queued plugin backend calls, camera focus requests, and toasts, and
/// polls completed async responses into `PluginBackendBridge::completed_events`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_plugin_backend_bridge(
    mut bridge: ResMut<PluginBackendBridge>,
    runtime: Res<crate::viewer_plugins::bridge::ViewerPluginsRuntime>,
    scene: Res<ExplorerScene>,
    session: Option<Res<SessionStreamTask>>,
    mut start_menu: Option<ResMut<StartMenuState>>,
    mut control_panel: Option<ResMut<ControlPanelState>>,
    download_settings: Option<Res<DownloadSettings>>,
    mut item_actions: Option<ResMut<ItemActions>>,
    mut notices: Option<ResMut<ViewerNotices>>,
    mut clipboard: Option<NonSendMut<ClipboardHandle>>,
    mut flight: Option<ResMut<CameraFlight>>,
    camera_query: Query<(&Transform, &Projection), With<FlyCamera>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    let live_generations = runtime.live_generations();

    // 1. Sanitized HUD toasts.
    if let Some(notices) = notices.as_deref_mut() {
        for (alias, toast) in bridge.queued_toasts.drain(..) {
            let clean = sanitize_plugin_text(&toast.text, MAX_TOAST_CHARS);
            if clean.is_empty() {
                continue;
            }
            let clean_alias = sanitize_plugin_text(&alias, 32);
            let label = if clean_alias.is_empty() {
                "plugin".to_owned()
            } else {
                clean_alias
            };
            let formatted = if toast.is_error {
                format!("[{label} error] {clean}")
            } else {
                format!("[{label}] {clean}")
            };
            notices.post(formatted);
        }
    } else {
        bridge.queued_toasts.clear();
    }

    // 2. Click-gesture-gated smooth camera focus.
    if let Some(focus) = bridge.queued_focus.take() {
        if let (Some(flight), Ok((camera_transform, Projection::Perspective(perspective)))) =
            (flight.as_deref_mut(), camera_query.single())
        {
            apply_camera_focus(focus, &scene, camera_transform, perspective, flight);
        }
    }

    // 3. Dispatch queued HTTP and action calls.
    let queued = std::mem::take(&mut bridge.queued_calls);
    let session_id = session
        .as_deref()
        .and_then(SessionStreamTask::session_id)
        .map(str::to_owned);
    let current_sources = start_menu
        .as_deref()
        .map(|s| s.sources.clone())
        .unwrap_or_default();
    let download_dir = download_settings
        .as_deref()
        .and_then(|s| download_directory(&s.destination))
        .map(|p| p.to_string_lossy().into_owned());

    for item in queued {
        if live_generations.get(&item.module_key).copied() != Some(item.generation) {
            continue;
        }
        match item.call {
            BackendCall::PluginHttp {
                request_id,
                plugin_id,
                plugin_alias,
                method,
                path,
                body_json,
            } => {
                if plugin_id != item.descriptor.plugin_id
                    || plugin_alias != item.descriptor.plugin_alias
                {
                    bridge.completed_events.push((
                        item.module_key,
                        item.generation,
                        PluginEvent::BackendHttpResult {
                            request_id,
                            result: Err("plugin HTTP identity mismatch".to_owned()),
                        },
                    ));
                    continue;
                }
                let perms = ModulePermissions::from_descriptor(&item.descriptor);
                if let Err(err) = validate_plugin_http_request(
                    method,
                    &path,
                    body_json.as_deref(),
                    &perms.viewer_plugin_http,
                ) {
                    bridge.completed_events.push((
                        item.module_key,
                        item.generation,
                        PluginEvent::BackendHttpResult {
                            request_id,
                            result: Err(err.to_string()),
                        },
                    ));
                    continue;
                }
                if body_json
                    .as_deref()
                    .is_some_and(|b| b.len() > MAX_HTTP_REQUEST_BODY_BYTES)
                {
                    bridge.completed_events.push((
                        item.module_key,
                        item.generation,
                        PluginEvent::BackendHttpResult {
                            request_id,
                            result: Err("request body exceeds 256 KiB limit".to_owned()),
                        },
                    ));
                    continue;
                }
                if bridge.in_flight_http_count(&item.module_key) >= MAX_IN_FLIGHT_HTTP_PER_MODULE {
                    bridge.completed_events.push((
                        item.module_key,
                        item.generation,
                        PluginEvent::BackendHttpResult {
                            request_id,
                            result: Err("too many concurrent HTTP requests".to_owned()),
                        },
                    ));
                    continue;
                }
                let parsed_body = match body_json.as_deref() {
                    Some(raw) if !raw.trim().is_empty() => match serde_json::from_str(raw) {
                        Ok(value) => Some(value),
                        Err(err) => {
                            bridge.completed_events.push((
                                item.module_key,
                                item.generation,
                                PluginEvent::BackendHttpResult {
                                    request_id,
                                    result: Err(format!("invalid JSON body: {err}")),
                                },
                            ));
                            continue;
                        }
                    },
                    _ => None,
                };
                let client = PluginsClient::new(scene.client.clone());
                let receiver = client.spawn_viewer_plugin_http_proxy(
                    plugin_alias,
                    method.as_str().to_owned(),
                    path,
                    parsed_body,
                    MAX_HTTP_RESPONSE_BYTES,
                    proxy.as_deref(),
                );
                bridge.in_flight_http.push(InFlightHttp {
                    module_key: item.module_key,
                    generation: item.generation,
                    request_id,
                    receiver,
                });
            }
            BackendCall::DispatchAction {
                request_id,
                plugin_id,
                plugin_alias,
                action_id,
                qualified_action_id,
                point_keys,
                value_json,
            } => {
                let expected_qualified = format!("{plugin_alias}::{action_id}");
                let perms = ModulePermissions::from_descriptor(&item.descriptor);
                if plugin_id != item.descriptor.plugin_id
                    || plugin_alias != item.descriptor.plugin_alias
                    || qualified_action_id != expected_qualified
                    || !perms
                        .viewer_dispatch_actions
                        .iter()
                        .any(|a| a == &action_id)
                {
                    bridge.completed_events.push((
                        item.module_key,
                        item.generation,
                        PluginEvent::BackendActionResult {
                            request_id,
                            result: Err(format!(
                                "action `{action_id}` is not allowlisted for this viewer module"
                            )),
                        },
                    ));
                    continue;
                }
                if bridge.in_flight_action_count(&item.module_key)
                    >= MAX_IN_FLIGHT_ACTIONS_PER_MODULE
                {
                    bridge.completed_events.push((
                        item.module_key,
                        item.generation,
                        PluginEvent::BackendActionResult {
                            request_id,
                            result: Err("too many concurrent backend actions".to_owned()),
                        },
                    ));
                    continue;
                }
                let resolved_keys = match resolve_opaque_tokens(runtime.point_tokens(), &point_keys)
                {
                    Ok(keys) => keys,
                    Err(err) => {
                        bridge.completed_events.push((
                            item.module_key,
                            item.generation,
                            PluginEvent::BackendActionResult {
                                request_id,
                                result: Err(err),
                            },
                        ));
                        continue;
                    }
                };
                let parsed_value = match value_json.as_deref() {
                    Some(raw) if !raw.trim().is_empty() => match parse_control_value(raw) {
                        Ok(val) => Some(val),
                        Err(err) => {
                            bridge.completed_events.push((
                                item.module_key,
                                item.generation,
                                PluginEvent::BackendActionResult {
                                    request_id,
                                    result: Err(err),
                                },
                            ));
                            continue;
                        }
                    },
                    _ => None,
                };
                let request = ActionExecuteRequest {
                    action_id: qualified_action_id.clone(),
                    session_id: session_id.clone(),
                    point_keys: resolved_keys,
                    current_entries: current_sources.clone(),
                    download_directory: download_dir.clone(),
                    value: parsed_value,
                    space_position: None,
                };
                let viewer_module_id = item.descriptor.qualified_id.clone();
                let client = scene.client.clone();
                let wake = proxy.as_deref().map(|p| (**p).clone());
                let (tx, rx) = bounded(1);
                std::thread::spawn(move || {
                    let _ = tx
                        .send(client.execute_action_for_viewer_module(&viewer_module_id, &request));
                    if let Some(wake) = wake {
                        let _ = wake.send_event(WinitUserEvent::WakeUp);
                    }
                });
                bridge.in_flight_actions.push(InFlightAction {
                    module_key: item.module_key,
                    generation: item.generation,
                    request_id,
                    plugin_id,
                    qualified_action_id,
                    clicked_at: windows.single().ok().and_then(Window::cursor_position),
                    receiver: rx,
                });
            }
        }
    }

    // 4. Poll completed HTTP proxy requests (dropping stale generations cleanly).
    let mut finished_http = Vec::new();
    bridge.in_flight_http.retain(|flight| {
        if live_generations.get(&flight.module_key).copied() != Some(flight.generation) {
            return false;
        }
        match flight.receiver.try_recv() {
            Ok(result) => {
                finished_http.push((
                    flight.module_key.clone(),
                    flight.generation,
                    flight.request_id,
                    result,
                ));
                false
            }
            Err(TryRecvError::Empty) => true,
            Err(TryRecvError::Disconnected) => {
                finished_http.push((
                    flight.module_key.clone(),
                    flight.generation,
                    flight.request_id,
                    Err("plugin HTTP request worker disconnected".to_owned()),
                ));
                false
            }
        }
    });
    for (module_key, generation, request_id, result) in finished_http {
        bridge.completed_events.push((
            module_key,
            generation,
            PluginEvent::BackendHttpResult { request_id, result },
        ));
    }

    // 5. Poll completed backend actions and route returned effects through EffectEngine.
    let mut finished_actions = Vec::new();
    bridge.in_flight_actions.retain(|flight| {
        if live_generations.get(&flight.module_key).copied() != Some(flight.generation) {
            return false;
        }
        match flight.receiver.try_recv() {
            Ok(result) => {
                finished_actions.push((
                    flight.module_key.clone(),
                    flight.generation,
                    flight.request_id,
                    flight.plugin_id.clone(),
                    flight.qualified_action_id.clone(),
                    flight.clicked_at,
                    result,
                ));
                false
            }
            Err(TryRecvError::Empty) => true,
            Err(TryRecvError::Disconnected) => {
                finished_actions.push((
                    flight.module_key.clone(),
                    flight.generation,
                    flight.request_id,
                    flight.plugin_id.clone(),
                    flight.qualified_action_id.clone(),
                    flight.clicked_at,
                    Err("backend action worker disconnected".to_owned()),
                ));
                false
            }
        }
    });

    for (module_key, generation, request_id, plugin_id, action_id, clicked_at, result) in
        finished_actions
    {
        let reply = match result {
            Ok(response) => {
                let mut applied = 0u32;
                let mut pending_confirmations = 0u32;
                let mut refused: Vec<String> = Vec::new();
                if let Some(actions) = item_actions.as_deref_mut() {
                    let sources = start_menu
                        .as_deref()
                        .map(|s| s.sources.as_slice())
                        .unwrap_or(&[]);
                    let ctx = EffectContext {
                        plugin_id: &plugin_id,
                        // Wasm viewer module invocations ALWAYS carry Wasm trust rules.
                        runtime: Some(PluginRuntimeKind::Wasm),
                        current_sources: sources,
                    };
                    let mut to_run = Vec::new();
                    for effect in response.effects {
                        match actions.engine.handle_from_viewer_module(
                            module_key.as_str(),
                            &ctx,
                            effect,
                        ) {
                            EffectOutcome::Run(side) => {
                                to_run.push(side);
                            }
                            EffectOutcome::Confirm(_) => {
                                pending_confirmations += 1;
                                // Ask by the panel that was clicked, not where
                                // the last right-click was.
                                if let Some(at) = clicked_at {
                                    actions.remember_anchor(at);
                                }
                            }
                            EffectOutcome::Refused(reason) => {
                                if let Some(notices) = notices.as_deref_mut() {
                                    notices.post(format!("{action_id}: {reason}"));
                                }
                                refused.push(reason);
                            }
                        }
                    }
                    let mut patch_dropped = false;
                    for side in to_run {
                        if execute_viewer_module_side_effect(
                            side,
                            actions,
                            start_menu.as_deref_mut(),
                            control_panel.as_deref_mut(),
                            notices.as_deref_mut(),
                            clipboard.as_deref_mut(),
                            &mut patch_dropped,
                        ) {
                            applied += 1;
                        }
                    }
                }
                let summary = serde_json::json!({
                    "ok": true,
                    "job_id": response.job_id,
                    "applied_effects": applied,
                    "pending_confirmations": pending_confirmations,
                    "refused_count": refused.len(),
                });
                Ok(summary.to_string())
            }
            Err(err) => Err(err),
        };
        bridge.completed_events.push((
            module_key,
            generation,
            PluginEvent::BackendActionResult {
                request_id,
                result: reply,
            },
        ));
    }
}

fn execute_viewer_module_side_effect(
    side: SideEffect,
    actions: &mut ItemActions,
    start_menu: Option<&mut StartMenuState>,
    control_panel: Option<&mut ControlPanelState>,
    notices: Option<&mut ViewerNotices>,
    clipboard: Option<&mut ClipboardHandle>,
    patch_dropped: &mut bool,
) -> bool {
    match side {
        SideEffect::CopyText(text) => {
            if let Some(clipboard) = clipboard {
                clipboard.copy(&text);
            }
            true
        }
        SideEffect::OpenUrl(url) => {
            open_url_in_browser(&url);
            true
        }
        SideEffect::Reveal(path) => {
            reveal_in_file_browser(&path.to_string_lossy());
            true
        }
        SideEffect::Open(path) => {
            open_in_default_app(&path.to_string_lossy());
            true
        }
        SideEffect::Toast { message, is_error } => {
            if *patch_dropped && !is_error {
                return false;
            }
            if let Some(notices) = notices {
                notices.post(sanitize_plugin_text(&message, MAX_TOAST_CHARS));
            }
            true
        }
        SideEffect::ApplySources(change) => {
            if let Some(start_menu) = start_menu {
                let next = actions.engine.navigator.apply(&start_menu.sources, &change);
                if !(same_sources(&next, &start_menu.sources) && start_menu.loading) {
                    start_menu.set_sources(next);
                    start_menu.request_load();
                }
            }
            true
        }
        SideEffect::PatchLayoutControls { layout_id, values } => {
            let applied =
                control_panel.is_some_and(|panel| panel.patch_layout_controls(&layout_id, &values));
            if applied {
                actions.mark_live_dirty();
            } else {
                *patch_dropped = true;
            }
            applied
        }
        SideEffect::JobState { .. } => true,
    }
}

pub(crate) fn apply_camera_focus(
    focus: CameraFocusRequest,
    scene: &ExplorerScene,
    camera_transform: &Transform,
    perspective: &PerspectiveProjection,
    flight: &mut CameraFlight,
) {
    if !focus.target_cube.iter().all(|v| v.is_finite()) || !focus.radius_cubes.is_finite() {
        return;
    }
    let clamped_cube = [
        focus.target_cube[0].clamp(-MAX_FOCUS_COORD_CUBES, MAX_FOCUS_COORD_CUBES),
        focus.target_cube[1].clamp(-MAX_FOCUS_COORD_CUBES, MAX_FOCUS_COORD_CUBES),
        focus.target_cube[2].clamp(-MAX_FOCUS_COORD_CUBES, MAX_FOCUS_COORD_CUBES),
    ];
    let radius = focus
        .radius_cubes
        .clamp(MIN_FOCUS_RADIUS_CUBES, MAX_FOCUS_RADIUS_CUBES);
    let center = cube_to_world(clamped_cube, scene);
    let half = radius * scene.billboard_world_size.max(0.01);
    let corners = [
        center + Vec3::new(-half, -half, -half),
        center + Vec3::new(half, -half, -half),
        center + Vec3::new(-half, half, -half),
        center + Vec3::new(half, half, -half),
        center + Vec3::new(-half, -half, half),
        center + Vec3::new(half, -half, half),
        center + Vec3::new(-half, half, half),
        center + Vec3::new(half, half, half),
    ];
    fly_to_fit(
        flight,
        camera_transform,
        perspective,
        &corners,
        scene.billboard_world_size,
    );
}

fn resolve_opaque_tokens(
    tokens: &OpaquePointTokens,
    requested: &[String],
) -> Result<Vec<String>, String> {
    let mut resolved = Vec::with_capacity(requested.len());
    let mut seen = HashSet::with_capacity(requested.len());
    for token in requested {
        let Some(real_key) = tokens.resolve(token) else {
            return Err(format!("unknown opaque point token `{token}`"));
        };
        if seen.insert(real_key) {
            resolved.push(real_key.to_owned());
        }
    }
    Ok(resolved)
}

fn parse_control_value(raw: &str) -> Result<ControlValue, String> {
    let val: serde_json::Value =
        serde_json::from_str(raw).map_err(|err| format!("invalid action value JSON: {err}"))?;
    match val {
        serde_json::Value::Bool(b) => Ok(ControlValue::Bool(b)),
        serde_json::Value::Number(n) => n
            .as_f64()
            .filter(|v| v.is_finite())
            .map(ControlValue::Number)
            .ok_or_else(|| "action numeric value must be finite".to_owned()),
        serde_json::Value::String(s) => Ok(ControlValue::Text(s)),
        _ => Ok(ControlValue::Text(raw.to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::time::{Duration, Instant};

    use spatial_api::{
        ProjectionPage, SpatialApiClient, TypedEffect, ViewerModuleDescriptor, ViewerModuleLimits,
        ViewerSurfaceKind,
    };
    use spatial_geometry::Bounds3;

    use super::*;
    use crate::folders::FolderScene;
    use crate::viewer_plugins::bridge::ViewerPluginsRuntime;

    fn test_descriptor(actions: Vec<&str>) -> ViewerModuleDescriptor {
        ViewerModuleDescriptor {
            plugin_id: "builtin:inspector".to_owned(),
            plugin_alias: "inspector".to_owned(),
            plugin_name: "Inspector".to_owned(),
            plugin_version: "0.1.0".to_owned(),
            plugin_runtime: PluginRuntimeKind::Rust,
            module_id: "lens".to_owned(),
            qualified_id: "inspector::lens".to_owned(),
            label: "Lens".to_owned(),
            description: String::new(),
            wit_world: "spatial:viewer/plugin@1.0.0".to_owned(),
            sha256: "0".repeat(64),
            byte_len: 1024,
            surfaces: vec![ViewerSurfaceKind::Ui],
            permissions: vec!["viewer:ui".to_owned(), "viewer:dispatch_action".to_owned()],
            limits: ViewerModuleLimits::default(),
            default_visible: true,
            config_rev: 1,
            settings: Default::default(),
            artifact_url: String::new(),
            backend_actions: actions.into_iter().map(str::to_owned).collect(),
            backend_http_routes: Vec::new(),
        }
    }

    fn test_scene(base_url: &str) -> ExplorerScene {
        ExplorerScene {
            projection: ProjectionPage {
                axis_labels: [None, None, None],
                axis_pole_labels: None,
                score_label: None,
                cap_table: Vec::new(),
                offset: 0,
                limit: 100,
                total: 0,
                points: Vec::new(),
            }
            .into(),
            bounds: Bounds3 {
                minimum: Vec3::ZERO,
                maximum: Vec3::ZERO,
                center: Vec3::ZERO,
                max_extent: 1.0,
            },
            image_points: Vec::new(),
            client: SpatialApiClient::new(base_url),
            projection_limit: 100,
            folders: FolderScene::default(),
            folder_generation: 0,
            catalog_generation: 0,
            texture_budget_mib: 64,
            image_concurrency: 1,
            max_texture_side: 0,
            billboard_world_size: 2.0,
            camera_speed: 1.0,
            navigation_reference_distance: 2.0,
            initial_view_distance: 8.0,
            axis_labels: ["X".to_owned(), "Y".to_owned(), "Z".to_owned()],
            debug_probe_billboard: false,
        }
    }

    #[test]
    fn drain_replies_drops_stale_generation_http_and_action_responses() {
        let mut bridge = PluginBackendBridge::default();
        let key = ModuleKey::new("inspector", "lens");

        bridge.completed_events.push((
            key.clone(),
            1,
            PluginEvent::BackendHttpResult {
                request_id: 10,
                result: Ok((200, "stale-http".to_owned())),
            },
        ));
        bridge.completed_events.push((
            key.clone(),
            1,
            PluginEvent::BackendActionResult {
                request_id: 11,
                result: Ok("stale-action".to_owned()),
            },
        ));
        bridge.completed_events.push((
            key.clone(),
            2,
            PluginEvent::BackendHttpResult {
                request_id: 20,
                result: Ok((200, "live-http".to_owned())),
            },
        ));
        bridge.completed_events.push((
            key.clone(),
            2,
            PluginEvent::BackendActionResult {
                request_id: 21,
                result: Ok("live-action".to_owned()),
            },
        ));

        let mut live = HashMap::new();
        live.insert(key.clone(), 2);

        let drained = bridge.drain_replies(&live);
        assert_eq!(drained.len(), 2);
        assert!(matches!(
            &drained[0].1,
            PluginEvent::BackendHttpResult { request_id: 20, .. }
        ));
        assert!(matches!(
            &drained[1].1,
            PluginEvent::BackendActionResult { request_id: 21, .. }
        ));

        // cancel_module clears queued and completed work for that module.
        bridge.enqueue_call(
            key.clone(),
            2,
            test_descriptor(vec!["inspect"]),
            BackendCall::DispatchAction {
                request_id: 99,
                plugin_id: "builtin:inspector".to_owned(),
                plugin_alias: "inspector".to_owned(),
                action_id: "inspect".to_owned(),
                qualified_action_id: "inspector::inspect".to_owned(),
                point_keys: vec![],
                value_json: None,
            },
        );
        bridge.cancel_module(&key);
        assert!(bridge.queued_calls.is_empty());
    }

    #[test]
    fn dispatch_action_enforces_allowlist_opaque_tokens_and_open_url_confirmation_provenance() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (wire_tx, wire_rx) = bounded::<String>(1);
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 8192];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let _ = wire_tx.send(req);
            let resp_body = serde_json::to_string(&ActionExecuteResponse {
                job_id: Some("job-7".to_owned()),
                effects: vec![
                    TypedEffect::OpenUrl {
                        url: "https://example.org/inspect".to_owned(),
                    },
                    TypedEffect::Toast {
                        message: "Inspection complete".to_owned(),
                        is_error: false,
                    },
                ],
            })
            .unwrap();
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = stream.write_all(reply.as_bytes());
        });

        let desc = test_descriptor(vec!["inspect"]);
        let mut runtime = ViewerPluginsRuntime::new_sync().expect("sync runtime");
        let real_key = "file:/vault/items/render_42.png";
        let opaque_tok = runtime.insert_test_point_token(real_key);
        let mod_key = runtime.register_test_running_module(desc.clone(), 3);

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(runtime)
            .insert_resource(test_scene(&format!("http://{addr}")))
            .init_resource::<PluginBackendBridge>()
            .init_resource::<ItemActions>()
            .init_resource::<ViewerNotices>()
            .add_systems(Update, drive_plugin_backend_bridge);

        // 1. Disallowed action is rejected locally without touching the server.
        // 2. Unknown opaque point token is rejected locally without touching the server.
        // 3. Valid allowlisted action + valid opaque token resolves and executes cleanly.
        {
            let mut bridge = app.world_mut().resource_mut::<PluginBackendBridge>();
            bridge.enqueue_call(
                mod_key.clone(),
                3,
                desc.clone(),
                BackendCall::DispatchAction {
                    request_id: 1,
                    plugin_id: desc.plugin_id.clone(),
                    plugin_alias: desc.plugin_alias.clone(),
                    action_id: "forbidden".to_owned(),
                    qualified_action_id: "inspector::forbidden".to_owned(),
                    point_keys: vec![opaque_tok.clone()],
                    value_json: None,
                },
            );
            bridge.enqueue_call(
                mod_key.clone(),
                3,
                desc.clone(),
                BackendCall::DispatchAction {
                    request_id: 2,
                    plugin_id: desc.plugin_id.clone(),
                    plugin_alias: desc.plugin_alias.clone(),
                    action_id: "inspect".to_owned(),
                    qualified_action_id: "inspector::inspect".to_owned(),
                    point_keys: vec!["pt:9999".to_owned()],
                    value_json: None,
                },
            );
            bridge.enqueue_call(
                mod_key.clone(),
                3,
                desc.clone(),
                BackendCall::DispatchAction {
                    request_id: 3,
                    plugin_id: desc.plugin_id.clone(),
                    plugin_alias: desc.plugin_alias.clone(),
                    action_id: "inspect".to_owned(),
                    qualified_action_id: "inspector::inspect".to_owned(),
                    point_keys: vec![opaque_tok],
                    value_json: None,
                },
            );
        }

        let live = app
            .world()
            .resource::<ViewerPluginsRuntime>()
            .live_generations();
        let mut results: HashMap<u64, Result<String, String>> = HashMap::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while results.len() < 3 && Instant::now() < deadline {
            app.update();
            let drained = app
                .world_mut()
                .resource_mut::<PluginBackendBridge>()
                .drain_replies(&live);
            for (_, ev) in drained {
                if let PluginEvent::BackendActionResult { request_id, result } = ev {
                    results.insert(request_id, result);
                }
            }
            if results.len() < 3 {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        server.join().unwrap();

        assert!(
            results[&1].is_err(),
            "non-allowlisted action must be rejected"
        );
        assert!(
            results[&2].is_err(),
            "unknown opaque point token must be rejected"
        );
        let ok_json: serde_json::Value =
            serde_json::from_str(results[&3].as_ref().expect("valid action succeeds")).unwrap();
        assert_eq!(ok_json["ok"], true);
        assert_eq!(ok_json["applied_effects"], 1);
        assert_eq!(ok_json["pending_confirmations"], 1);

        // Wire request received the X-Spatial-Viewer-Module header and the
        // resolved real point key (never the opaque token).
        let wire_req = wire_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("wire request captured");
        let (wire_head, wire_body) = wire_req
            .split_once("\r\n\r\n")
            .expect("HTTP request contains header/body separator");
        assert!(wire_head.starts_with("POST /items/action "));
        assert!(
            wire_head.lines().any(|line| {
                line.split_once(':').is_some_and(|(k, v)| {
                    k.eq_ignore_ascii_case("x-spatial-viewer-module")
                        && v.trim() == desc.qualified_id
                })
            }),
            "expected X-Spatial-Viewer-Module: {} header, got:\n{wire_head}",
            desc.qualified_id
        );
        let wire_json: serde_json::Value = serde_json::from_str(wire_body).unwrap();
        assert_eq!(wire_json["action_id"], "inspector::inspect");
        assert_eq!(wire_json["point_keys"], serde_json::json!([real_key]));

        // OpenUrl returned from the action MUST require user confirmation with
        // explicit viewer_module_id provenance (never auto-opened).
        let actions = app.world().resource::<ItemActions>();
        let confirm = actions
            .engine
            .next_confirmation()
            .expect("OpenUrl effect must queue confirmation");
        assert_eq!(
            confirm.viewer_module_id.as_deref(),
            Some(mod_key.as_str()),
            "confirmation must carry viewer_module_id provenance"
        );
        assert!(confirm
            .prompt_lines()
            .iter()
            .any(|line| line.contains(mod_key.as_str())));
    }

    #[test]
    fn apply_camera_focus_ignores_non_finite_and_clamps_finite_targets() {
        let scene = test_scene("http://127.0.0.1:1");
        let cam_xform = Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y);
        let persp = PerspectiveProjection::default();

        // Non-finite coords or radius MUST be ignored without activating CameraFlight.
        let mut flight = CameraFlight::default();
        for bad in [
            CameraFocusRequest {
                target_cube: [f32::NAN, 0.0, 0.0],
                radius_cubes: 2.0,
            },
            CameraFocusRequest {
                target_cube: [0.0, f32::INFINITY, 0.0],
                radius_cubes: 2.0,
            },
            CameraFocusRequest {
                target_cube: [1.0, 2.0, 3.0],
                radius_cubes: f32::NAN,
            },
            CameraFocusRequest {
                target_cube: [1.0, 2.0, 3.0],
                radius_cubes: f32::NEG_INFINITY,
            },
        ] {
            apply_camera_focus(bad, &scene, &cam_xform, &persp, &mut flight);
            assert!(
                !flight.is_active(),
                "non-finite focus {bad:?} must not start CameraFlight"
            );
        }

        // Out-of-range finite coords and radius clamp cleanly and activate CameraFlight.
        apply_camera_focus(
            CameraFocusRequest {
                target_cube: [999_999.0, -999_999.0, 4.0],
                radius_cubes: 9_999.0,
            },
            &scene,
            &cam_xform,
            &persp,
            &mut flight,
        );
        assert!(
            flight.is_active(),
            "clamped finite camera focus must activate CameraFlight"
        );
    }
}
