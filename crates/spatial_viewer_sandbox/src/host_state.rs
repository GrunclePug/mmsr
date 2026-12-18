//! Per-module sandbox host state, capability enforcement, gesture gating, and
//! shadow retained state for Surface A and Surface B.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use spatial_api::ViewerModuleLimits;

use crate::engine::INIT_EPOCH_MS;
use crate::limits::{
    AggregateResourceLimiter, GlobalResourceTracker, SurfaceMemoryLease,
    MAX_SURFACE_UPLOAD_BYTES_PER_FRAME,
};
use crate::slice::Slice;
use crate::types::{
    vec2_to_wit, vec3_to_wit, BackendCall, CameraFocusRequest, FaultKind, HttpMethod, LogLevel,
    LogLine, ModuleFault, ModuleFrameOutput, ModuleKey, ModuleSpec, ModuleStatus, MorphCommand,
    MorphStatus, PixelRect, PluginEvent, PointSummary, PointerButton, SampledPoint,
    Scene3dSnapshot, ScenePrimEntry, ScenePrimitive, SceneSnapshot, SurfaceFilter, SurfaceUpdate,
    ToastMessage, UiNode, UiPanelSnapshot, UiWidget, MAX_SAMPLED_POINTS, MAX_SELECTED_POINTS,
};
use crate::validate::{
    ensure_opaque_point_key, is_valid_opaque_point_token, sanitize_point_label, sanitize_text,
    validate_finite_range, validate_panel_spec, validate_plugin_http_request, validate_scene_prim,
    validate_ui_node, validate_ui_tree, validate_vec3, MAX_ACTION_POINT_KEYS,
    MAX_BACKEND_BODY_BYTES, MAX_MODULE_POLYLINE_VERTICES,
};
use crate::wit::spatial::viewer::{
    scene as wit_scene, surface as wit_surface, types as wit_types, ui as wit_ui,
};
use crate::wit_morph_access::spatial::viewer::morph as wit_morph;
use crate::wit_scenery_access::spatial::viewer::scenery as wit_scenery;

/// Maximum host imports allowed during one `on-event` frame slice.
pub const MAX_HOST_CALLS_PER_FRAME: u32 = 1_024;

/// Maximum host imports allowed during `init()`.
pub const MAX_HOST_CALLS_INIT: u32 = 2_048;

/// Maximum non-pixel ABI bytes lifted from guest to host in one frame slice (`256 KiB`).
pub const MAX_NON_PIXEL_ABI_BYTES_PER_FRAME: usize = 256 * 1024;

/// Hard per-frame cap on total lifted pixel ABI bytes across all `update-surface`
/// calls (including calls rejected by validation) before trapping with
/// [`FaultKind::HostCallLimitExceeded`] (`8 MiB`).
pub const MAX_LIFTED_PIXEL_ABI_BYTES_PER_FRAME: usize = 2 * MAX_SURFACE_UPLOAD_BYTES_PER_FRAME;

/// Base Wasm fuel charged for entering any host import.
pub const BASE_HOST_CALL_FUEL: u64 = 250;

/// Maximum retained log lines kept in a module's fault-preserved ring buffer.
pub const MAX_LOG_RING_LINES: usize = 200;

/// Maximum characters stored per log line.
pub const MAX_LOG_LINE_CHARS: usize = 512;

/// Maximum log lines accepted per second per module.
pub const MAX_LOGS_PER_SECOND: u32 = 32;

/// Minimum interval between toasts emitted by one module.
pub const TOAST_MIN_INTERVAL: Duration = Duration::from_secs(2);

/// Maximum characters stored per toast message.
pub const MAX_TOAST_CHARS: usize = 120;

/// Maximum concurrent in-flight backend calls (`dispatch-action` + `request-plugin-http`) per module.
pub const MAX_IN_FLIGHT_BACKEND_CALLS: usize = 2;

#[derive(Debug, Clone, Copy)]
pub(crate) struct LiveSurfaceState {
    pub width: u32,
    pub height: u32,
    pub _filter: SurfaceFilter,
    pub bytes: usize,
}

/// Host state stored inside `wasmtime::Store<HostState>` for a single viewer module.
pub(crate) struct HostState {
    pub spec: ModuleSpec,
    pub limits: ViewerModuleLimits,
    pub limiter: AggregateResourceLimiter,
    pub surface_lease: SurfaceMemoryLease,

    // Per-slice accounting
    slice: Slice,
    host_calls_this_slice: u32,
    max_host_calls_this_slice: u32,
    non_pixel_abi_bytes_this_slice: usize,
    lifted_pixel_abi_bytes_this_slice: usize,
    pixel_abi_bytes_this_slice: usize,

    // Click-gesture gate (strictly armed during explicit user click events only)
    active_pointer_down_surfaces: BTreeSet<(u32, PointerButton)>,
    click_gesture_active: bool,
    action_dispatched_this_gesture: bool,
    camera_focus_used_this_gesture: bool,
    scene_command_used_this_gesture: bool,

    // Latest state of the viewer's morph (`viewer_morph` gated)
    morph_status: Arc<MorphStatus>,
    pub(crate) scenery: crate::SceneryAvailability,

    // Cached scene sampling state (`viewer_scene_read` gated), every key an
    // opaque token
    sampled_points: Arc<[SampledPoint]>,
    sampled_scene_revision: u64,

    // Shadow Surface A retained UI
    panel: Option<crate::types::PanelSpec>,
    ui_nodes: BTreeMap<u32, UiNode>,
    ui_dirty: bool,
    ui_revision: u64,

    // Shadow Surface A retained 3D primitives
    scene_prims: BTreeMap<u32, ScenePrimEntry>,
    total_polyline_vertices: usize,
    scene_dirty: bool,
    scene_revision_out: u64,

    // Shadow Surface B pixel buffers
    surfaces: BTreeMap<u32, LiveSurfaceState>,
    pending_surface_updates: Vec<SurfaceUpdate>,

    // Outbound host commands & telemetry
    next_request_id: u64,
    in_flight_request_ids: BTreeSet<u64>,
    pending_backend_calls: Vec<BackendCall>,
    pending_camera_focus: Option<CameraFocusRequest>,
    pending_morph_commands: Vec<MorphCommand>,
    pending_scenery_commands: Vec<crate::SceneryCommand>,

    last_toast_at: Option<Instant>,
    pending_toasts: Vec<ToastMessage>,

    log_window_start: Instant,
    log_window_count: u32,
    log_ring: VecDeque<LogLine>,
    pending_logs: Vec<LogLine>,

    // Sticky trap classification recorded by host imports
    recorded_fault: Option<(FaultKind, String)>,
}

impl HostState {
    #[cfg(test)]
    pub fn new(spec: ModuleSpec, resources: &GlobalResourceTracker) -> Self {
        Self::new_with_revisions(spec, resources, 0, 0)
    }

    pub fn new_with_revisions(
        spec: ModuleSpec,
        resources: &GlobalResourceTracker,
        initial_ui_rev: u64,
        initial_scene_rev: u64,
    ) -> Self {
        let limits = spec.limits.clamped();
        let module_mem_bytes = (limits.max_memory_mib as usize).saturating_mul(1024 * 1024);
        let limiter = resources.new_wasm_limiter(module_mem_bytes);
        let surface_lease = resources.new_surface_lease(limits.max_pixel_bytes_total as usize);
        let now = Instant::now();
        Self {
            spec,
            limits,
            limiter,
            surface_lease,
            slice: Slice::start(Duration::from_millis(INIT_EPOCH_MS)),
            host_calls_this_slice: 0,
            max_host_calls_this_slice: MAX_HOST_CALLS_INIT,
            non_pixel_abi_bytes_this_slice: 0,
            lifted_pixel_abi_bytes_this_slice: 0,
            pixel_abi_bytes_this_slice: 0,
            active_pointer_down_surfaces: BTreeSet::new(),
            click_gesture_active: false,
            action_dispatched_this_gesture: false,
            camera_focus_used_this_gesture: false,
            scene_command_used_this_gesture: false,
            morph_status: Arc::default(),
            scenery: crate::SceneryAvailability::default(),
            sampled_points: Arc::from([]),
            sampled_scene_revision: 0,
            panel: None,
            ui_nodes: BTreeMap::new(),
            ui_dirty: false,
            ui_revision: initial_ui_rev,
            scene_prims: BTreeMap::new(),
            total_polyline_vertices: 0,
            scene_dirty: false,
            scene_revision_out: initial_scene_rev,
            surfaces: BTreeMap::new(),
            pending_surface_updates: Vec::new(),
            next_request_id: 1,
            in_flight_request_ids: BTreeSet::new(),
            pending_backend_calls: Vec::new(),
            pending_camera_focus: None,
            pending_morph_commands: Vec::new(),
            pending_scenery_commands: Vec::new(),
            last_toast_at: None,
            pending_toasts: Vec::new(),
            log_window_start: now,
            log_window_count: 0,
            log_ring: VecDeque::new(),
            pending_logs: Vec::new(),
            recorded_fault: None,
        }
    }

    pub fn key(&self) -> &ModuleKey {
        &self.spec.key
    }

    pub fn slice(&self) -> &Slice {
        &self.slice
    }

    pub fn begin_init_slice(&mut self, budget: Duration) {
        self.slice = Slice::start(budget);
        self.host_calls_this_slice = 0;
        self.max_host_calls_this_slice = MAX_HOST_CALLS_INIT;
        self.non_pixel_abi_bytes_this_slice = 0;
        self.lifted_pixel_abi_bytes_this_slice = 0;
        self.pixel_abi_bytes_this_slice = 0;
        self.click_gesture_active = false;
        self.action_dispatched_this_gesture = false;
        self.camera_focus_used_this_gesture = false;
        self.scene_command_used_this_gesture = false;
        self.recorded_fault = None;
    }

    pub fn begin_frame_slice(&mut self, budget: Duration) {
        self.slice = Slice::start(budget);
        self.host_calls_this_slice = 0;
        self.max_host_calls_this_slice = MAX_HOST_CALLS_PER_FRAME;
        self.non_pixel_abi_bytes_this_slice = 0;
        self.lifted_pixel_abi_bytes_this_slice = 0;
        self.pixel_abi_bytes_this_slice = 0;
        self.click_gesture_active = false;
        self.action_dispatched_this_gesture = false;
        self.camera_focus_used_this_gesture = false;
        self.scene_command_used_this_gesture = false;
        self.recorded_fault = None;
    }

    pub fn record_fault(&mut self, kind: FaultKind, msg: impl Into<String>) {
        if self.recorded_fault.is_none() {
            self.recorded_fault = Some((kind, msg.into()));
        }
    }

    pub fn take_recorded_fault(&mut self) -> Option<(FaultKind, String)> {
        self.recorded_fault.take()
    }

    pub fn logs_snapshot(&self) -> Vec<LogLine> {
        self.log_ring.iter().cloned().collect()
    }

    /// Returns all surface IDs that Bevy must destroy on quarantine or unload:
    /// both currently live surfaces and any surfaces destroyed earlier in the
    /// faulting frame whose `SurfaceUpdate::Destroy` was still pending.
    pub fn teardown_surface_ids(&self) -> Vec<u32> {
        let mut ids: BTreeSet<u32> = self.surfaces.keys().copied().collect();
        for upd in &self.pending_surface_updates {
            if let SurfaceUpdate::Destroy { surface_id } = upd {
                ids.insert(*surface_id);
            }
        }
        ids.into_iter().collect()
    }

    pub fn ui_revision(&self) -> u64 {
        self.ui_revision
    }

    pub fn scene_revision_out(&self) -> u64 {
        self.scene_revision_out
    }

    /// Charges hostcall running time, call-count ceiling, and non-pixel
    /// ABI byte budget, returning the proportional Wasm fuel cost to deduct
    /// from the live Wasmtime `Store`.
    pub fn account_host_call(
        &mut self,
        lifted_bytes: usize,
        item_count: usize,
        is_pixel_upload: bool,
    ) -> Result<u64, (FaultKind, String)> {
        if self.slice.is_spent() {
            let msg = "frame deadline exceeded during host import".to_owned();
            self.record_fault(FaultKind::EpochTimeout, msg.clone());
            return Err((FaultKind::EpochTimeout, msg));
        }

        self.host_calls_this_slice = self.host_calls_this_slice.saturating_add(1);
        if self.host_calls_this_slice > self.max_host_calls_this_slice {
            let msg = format!(
                "host call count exceeded ({} > {})",
                self.host_calls_this_slice, self.max_host_calls_this_slice
            );
            self.record_fault(FaultKind::HostCallLimitExceeded, msg.clone());
            return Err((FaultKind::HostCallLimitExceeded, msg));
        }

        let byte_fuel = if is_pixel_upload {
            self.lifted_pixel_abi_bytes_this_slice = self
                .lifted_pixel_abi_bytes_this_slice
                .saturating_add(lifted_bytes);
            if self.lifted_pixel_abi_bytes_this_slice > MAX_LIFTED_PIXEL_ABI_BYTES_PER_FRAME {
                let msg = format!(
                    "lifted pixel ABI byte cap exceeded ({} > {} bytes)",
                    self.lifted_pixel_abi_bytes_this_slice, MAX_LIFTED_PIXEL_ABI_BYTES_PER_FRAME
                );
                self.record_fault(FaultKind::HostCallLimitExceeded, msg.clone());
                return Err((FaultKind::HostCallLimitExceeded, msg));
            }
            (lifted_bytes as u64) / 4
        } else {
            self.non_pixel_abi_bytes_this_slice = self
                .non_pixel_abi_bytes_this_slice
                .saturating_add(lifted_bytes);
            if self.non_pixel_abi_bytes_this_slice > MAX_NON_PIXEL_ABI_BYTES_PER_FRAME {
                let msg = format!(
                    "non-pixel ABI byte cap exceeded ({} > {} bytes)",
                    self.non_pixel_abi_bytes_this_slice, MAX_NON_PIXEL_ABI_BYTES_PER_FRAME
                );
                self.record_fault(FaultKind::HostCallLimitExceeded, msg.clone());
                return Err((FaultKind::HostCallLimitExceeded, msg));
            }
            (lifted_bytes as u64) / 2
        };

        let cost = BASE_HOST_CALL_FUEL
            .saturating_add(byte_fuel)
            .saturating_add((item_count as u64).saturating_mul(64));
        Ok(cost)
    }

    /// Updates the cached `sample-point-positions` buffer if `viewer_scene_read` is held.
    pub fn update_scene_samples(&mut self, scene: &SceneSnapshot) {
        if !self.spec.permissions.viewer_scene_read {
            return;
        }
        if scene.scene_revision != self.sampled_scene_revision || self.sampled_points.is_empty() {
            self.sampled_scene_revision = scene.scene_revision;
            self.sampled_points = with_opaque_keys(&scene.sampled_points);
        }
    }

    pub fn update_morph_status(&mut self, status: &Arc<MorphStatus>) {
        self.morph_status = Arc::clone(status);
    }

    /// Filters events by module capabilities, updates click-gesture state, and
    /// converts the event to its WIT wire representation.
    ///
    /// This is the host's work, so the guest's slice does not pay for it. What
    /// it costs is bounded by the host: at most 64 events per module a frame,
    /// 64 selected points and 2 backend results in flight. Keep it that way:
    /// work a guest can make bigger belongs in the slice.
    pub fn prepare_event(&mut self, event: &PluginEvent) -> Option<wit_types::ViewerEvent> {
        let paused = self.slice.pause();
        let prepared = self.convert_event(event);
        self.slice.resume(paused);
        prepared
    }

    fn convert_event(&mut self, event: &PluginEvent) -> Option<wit_types::ViewerEvent> {
        #[cfg(test)]
        crate::slice::test_clock::prepare_an_event();
        self.click_gesture_active = false;
        self.action_dispatched_this_gesture = false;
        self.camera_focus_used_this_gesture = false;
        self.scene_command_used_this_gesture = false;

        let perms = &self.spec.permissions;
        match event {
            PluginEvent::FrameTick(dt) => {
                let dt = if dt.is_finite() && *dt >= 0.0 {
                    *dt
                } else {
                    0.0
                };
                Some(wit_types::ViewerEvent::FrameTick(dt))
            }
            PluginEvent::SceneChanged(scene) => {
                if !perms.viewer_scene_read {
                    return None;
                }
                self.update_scene_samples(scene);
                Some(wit_types::ViewerEvent::SceneChanged(scene_snapshot_to_wit(
                    scene,
                )))
            }
            PluginEvent::ConfigChanged(json) => {
                Some(wit_types::ViewerEvent::ConfigChanged(json.clone()))
            }
            PluginEvent::UiClick(node_id) => {
                if !perms.viewer_ui || !perms.viewer_input {
                    return None;
                }
                self.click_gesture_active = true;
                Some(wit_types::ViewerEvent::UiClick(*node_id))
            }
            PluginEvent::UiToggle { node_id, checked } => {
                if !perms.viewer_ui || !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::UiToggle((*node_id, *checked)))
            }
            PluginEvent::UiSlider { node_id, value } => {
                if !perms.viewer_ui || !perms.viewer_input {
                    return None;
                }
                let val = if value.is_finite() { *value } else { 0.0 };
                Some(wit_types::ViewerEvent::UiSlider((*node_id, val)))
            }
            PluginEvent::UiSelect { node_id, selected } => {
                if !perms.viewer_ui || !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::UiSelect((*node_id, *selected)))
            }
            PluginEvent::UiTextChange { node_id, text } => {
                if !perms.viewer_ui || !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::UiTextChange((
                    *node_id,
                    text.clone(),
                )))
            }
            PluginEvent::UiTextSubmit { node_id, text } => {
                if !perms.viewer_ui || !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::UiTextSubmit((
                    *node_id,
                    text.clone(),
                )))
            }
            PluginEvent::UiHover { node_id, hovered } => {
                if !perms.viewer_ui || !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::UiHover((*node_id, *hovered)))
            }
            PluginEvent::SurfacePointerMove { surface_id, pos } => {
                if !perms.viewer_pixel_buffer || !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::SurfacePointerMove((
                    *surface_id,
                    vec2_to_wit(*pos),
                )))
            }
            PluginEvent::SurfacePointerDown {
                surface_id,
                pos,
                button,
            } => {
                if !perms.viewer_pixel_buffer || !perms.viewer_input {
                    return None;
                }
                self.active_pointer_down_surfaces
                    .insert((*surface_id, *button));
                Some(wit_types::ViewerEvent::SurfacePointerDown((
                    *surface_id,
                    vec2_to_wit(*pos),
                    (*button).into(),
                )))
            }
            PluginEvent::SurfacePointerUp {
                surface_id,
                pos,
                button,
            } => {
                if !perms.viewer_pixel_buffer || !perms.viewer_input {
                    return None;
                }
                let had_matching_down = self
                    .active_pointer_down_surfaces
                    .remove(&(*surface_id, *button));
                self.click_gesture_active = had_matching_down;
                Some(wit_types::ViewerEvent::SurfacePointerUp((
                    *surface_id,
                    vec2_to_wit(*pos),
                    (*button).into(),
                )))
            }
            PluginEvent::SurfacePointerLeave { surface_id } => {
                if !perms.viewer_pixel_buffer || !perms.viewer_input {
                    return None;
                }
                self.active_pointer_down_surfaces
                    .retain(|&(sid, _)| sid != *surface_id);
                Some(wit_types::ViewerEvent::SurfacePointerLeave(*surface_id))
            }
            PluginEvent::SurfaceScroll {
                surface_id,
                pos,
                delta_y,
            } => {
                if !perms.viewer_pixel_buffer || !perms.viewer_input {
                    return None;
                }
                let delta = if delta_y.is_finite() { *delta_y } else { 0.0 };
                Some(wit_types::ViewerEvent::SurfaceScroll((
                    *surface_id,
                    vec2_to_wit(*pos),
                    delta,
                )))
            }
            PluginEvent::SurfaceResized {
                surface_id,
                width,
                height,
            } => {
                if !perms.viewer_pixel_buffer {
                    return None;
                }
                Some(wit_types::ViewerEvent::SurfaceResized((
                    *surface_id,
                    *width,
                    *height,
                )))
            }
            PluginEvent::ScenePrimHover { prim_id, hovered } => {
                if !perms.viewer_scene_3d || !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::ScenePrimHover((*prim_id, *hovered)))
            }
            PluginEvent::ScenePrimClick {
                prim_id,
                button,
                pos,
            } => {
                if !perms.viewer_scene_3d || !perms.viewer_input {
                    return None;
                }
                self.click_gesture_active = true;
                Some(wit_types::ViewerEvent::ScenePrimClick((
                    *prim_id,
                    (*button).into(),
                    vec3_to_wit(*pos),
                )))
            }
            PluginEvent::ScenePrimDrag {
                prim_id,
                pos,
                is_final,
            } => {
                if !perms.viewer_scene_3d || !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::ScenePrimDrag((
                    *prim_id,
                    vec3_to_wit(*pos),
                    *is_final,
                )))
            }
            PluginEvent::FocusChanged(node_id) => {
                if !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::FocusChanged(*node_id))
            }
            PluginEvent::KeyNav(action) => {
                if !perms.viewer_input {
                    return None;
                }
                Some(wit_types::ViewerEvent::KeyNav((*action).into()))
            }
            PluginEvent::BackendActionResult { request_id, result } => {
                self.in_flight_request_ids.remove(request_id);
                Some(wit_types::ViewerEvent::BackendActionResult((
                    *request_id,
                    result.clone(),
                )))
            }
            PluginEvent::BackendHttpResult { request_id, result } => {
                self.in_flight_request_ids.remove(request_id);
                Some(wit_types::ViewerEvent::BackendHttpResult((
                    *request_id,
                    result.clone(),
                )))
            }
        }
    }

    pub fn disarm_click_gesture(&mut self) {
        self.click_gesture_active = false;
        self.action_dispatched_this_gesture = false;
        self.camera_focus_used_this_gesture = false;
        self.scene_command_used_this_gesture = false;
    }

    // -----------------------------------------------------------------------
    // Surface A: UI host import implementations
    // -----------------------------------------------------------------------

    pub fn ui_set_panel(&mut self, spec: wit_ui::PanelSpec) -> Result<(), String> {
        if !self.spec.permissions.viewer_ui {
            return Err("permission denied: viewer_ui".to_owned());
        }
        let validated = validate_panel_spec(spec)?;
        self.panel = Some(validated);
        self.ui_dirty = true;
        Ok(())
    }

    pub fn ui_upsert_node(&mut self, node: wit_ui::UiNode) -> Result<(), String> {
        if !self.spec.permissions.viewer_ui {
            return Err("permission denied: viewer_ui".to_owned());
        }
        if !self.ui_nodes.contains_key(&node.id)
            && self.ui_nodes.len() >= self.limits.max_ui_nodes as usize
        {
            return Err(format!(
                "ui node limit exceeded (max {})",
                self.limits.max_ui_nodes
            ));
        }
        let owned_surfaces: BTreeSet<u32> = self.surfaces.keys().copied().collect();
        let validated = validate_ui_node(
            node,
            self.spec.permissions.viewer_pixel_buffer,
            &owned_surfaces,
        )?;
        self.ui_nodes.insert(validated.id, validated);
        self.ui_dirty = true;
        Ok(())
    }

    pub fn ui_remove_node(&mut self, id: u32) {
        if !self.spec.permissions.viewer_ui {
            return;
        }
        if self.ui_nodes.remove(&id).is_some() {
            self.ui_dirty = true;
        }
    }

    pub fn ui_clear(&mut self) {
        if !self.spec.permissions.viewer_ui {
            return;
        }
        if self.panel.is_some() || !self.ui_nodes.is_empty() {
            self.panel = None;
            self.ui_nodes.clear();
            self.ui_dirty = true;
        }
    }

    // -----------------------------------------------------------------------
    // Surface A: 3D Scene host import implementations
    // -----------------------------------------------------------------------

    pub fn scene_upsert_prim(
        &mut self,
        id: u32,
        transform: wit_scene::PrimTransform,
        prim: wit_scene::ScenePrimitive,
        visible: bool,
    ) -> Result<(), String> {
        if !self.spec.permissions.viewer_scene_3d {
            return Err("permission denied: viewer_scene_3d".to_owned());
        }
        if !self.scene_prims.contains_key(&id)
            && self.scene_prims.len() >= self.limits.max_scene_primitives as usize
        {
            return Err(format!(
                "scene primitive limit exceeded (max {})",
                self.limits.max_scene_primitives
            ));
        }
        let owned_surfaces: BTreeSet<u32> = self.surfaces.keys().copied().collect();
        let entry = validate_scene_prim(
            id,
            transform,
            prim,
            visible,
            self.spec.permissions.viewer_pixel_buffer,
            &owned_surfaces,
        )?;

        let old_verts = self
            .scene_prims
            .get(&id)
            .map_or(0, |e| e.prim.polyline_vertex_count());
        let new_verts = entry.prim.polyline_vertex_count();
        let next_total_verts = self
            .total_polyline_vertices
            .saturating_sub(old_verts)
            .saturating_add(new_verts);
        if next_total_verts > MAX_MODULE_POLYLINE_VERTICES {
            return Err(format!(
                "cumulative polyline vertices exceed {MAX_MODULE_POLYLINE_VERTICES} per-module limit"
            ));
        }

        self.total_polyline_vertices = next_total_verts;
        self.scene_prims.insert(id, entry);
        self.scene_dirty = true;
        Ok(())
    }

    pub fn scene_remove_prim(&mut self, id: u32) {
        if !self.spec.permissions.viewer_scene_3d {
            return;
        }
        if let Some(removed) = self.scene_prims.remove(&id) {
            self.total_polyline_vertices = self
                .total_polyline_vertices
                .saturating_sub(removed.prim.polyline_vertex_count());
            self.scene_dirty = true;
        }
    }

    pub fn scene_clear_prims(&mut self) {
        if !self.spec.permissions.viewer_scene_3d {
            return;
        }
        if !self.scene_prims.is_empty() {
            self.scene_prims.clear();
            self.total_polyline_vertices = 0;
            self.scene_dirty = true;
        }
    }

    // -----------------------------------------------------------------------
    // Surface B: Offscreen 2D pixel buffer host import implementations
    // -----------------------------------------------------------------------

    pub fn surface_create(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        filter: wit_types::SurfaceFilter,
    ) -> Result<(), String> {
        if !self.spec.permissions.viewer_pixel_buffer {
            return Err("permission denied: viewer_pixel_buffer".to_owned());
        }
        if self.surfaces.contains_key(&id) {
            return Err(format!("surface {id} already exists"));
        }
        if self.surfaces.len() >= self.limits.max_pixel_buffers as usize {
            return Err(format!(
                "pixel buffer count limit exceeded (max {})",
                self.limits.max_pixel_buffers
            ));
        }
        if width == 0 || width > self.limits.max_pixel_width {
            return Err(format!(
                "surface width {width} must be in 1..={}",
                self.limits.max_pixel_width
            ));
        }
        if height == 0 || height > self.limits.max_pixel_height {
            return Err(format!(
                "surface height {height} must be in 1..={}",
                self.limits.max_pixel_height
            ));
        }
        let bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "surface byte size overflow".to_owned())?;
        self.surface_lease.try_reserve(bytes)?;

        let filter = SurfaceFilter::from(filter);
        self.surfaces.insert(
            id,
            LiveSurfaceState {
                width,
                height,
                _filter: filter,
                bytes,
            },
        );
        push_coalesced_surface_update(
            &mut self.pending_surface_updates,
            SurfaceUpdate::Create {
                surface_id: id,
                width,
                height,
                filter,
            },
        );
        Ok(())
    }

    pub fn surface_resize(&mut self, id: u32, width: u32, height: u32) -> Result<(), String> {
        if !self.spec.permissions.viewer_pixel_buffer {
            return Err("permission denied: viewer_pixel_buffer".to_owned());
        }
        let old_bytes = self
            .surfaces
            .get(&id)
            .ok_or_else(|| format!("surface {id} does not exist"))?
            .bytes;
        if width == 0 || width > self.limits.max_pixel_width {
            return Err(format!(
                "surface width {width} must be in 1..={}",
                self.limits.max_pixel_width
            ));
        }
        if height == 0 || height > self.limits.max_pixel_height {
            return Err(format!(
                "surface height {height} must be in 1..={}",
                self.limits.max_pixel_height
            ));
        }
        let new_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "surface byte size overflow".to_owned())?;
        self.surface_lease.try_adjust(old_bytes, new_bytes)?;

        if let Some(surface) = self.surfaces.get_mut(&id) {
            surface.width = width;
            surface.height = height;
            surface.bytes = new_bytes;
        }
        // Collapse prior unconsumed Resize/DirtyRect entries for `id` (or update
        // an unconsumed `Create` in place) so Bevy never sees stale dimensions or
        // unbounded resize queues.
        push_coalesced_surface_update(
            &mut self.pending_surface_updates,
            SurfaceUpdate::Resize {
                surface_id: id,
                width,
                height,
            },
        );
        Ok(())
    }

    pub fn surface_update(
        &mut self,
        id: u32,
        rect: wit_surface::PixelRect,
        rgba: Vec<u8>,
    ) -> Result<(), String> {
        if !self.spec.permissions.viewer_pixel_buffer {
            return Err("permission denied: viewer_pixel_buffer".to_owned());
        }
        let surface = self
            .surfaces
            .get(&id)
            .ok_or_else(|| format!("surface {id} does not exist"))?;
        if rect.width == 0 || rect.height == 0 {
            return Err("dirty rect width and height must be non-zero".to_owned());
        }
        let end_x = rect
            .x
            .checked_add(rect.width)
            .ok_or_else(|| "dirty rect x + width overflow".to_owned())?;
        let end_y = rect
            .y
            .checked_add(rect.height)
            .ok_or_else(|| "dirty rect y + height overflow".to_owned())?;
        if end_x > surface.width || end_y > surface.height {
            return Err(format!(
                "dirty rect ({}, {}, {}x{}) exceeds surface bounds ({}x{})",
                rect.x, rect.y, rect.width, rect.height, surface.width, surface.height
            ));
        }
        let expected_len = (rect.width as usize)
            .checked_mul(rect.height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "dirty rect byte length overflow".to_owned())?;
        if rgba.len() != expected_len {
            return Err(format!(
                "rgba buffer length {} does not match rect byte size {expected_len}",
                rgba.len()
            ));
        }
        let next_upload = self.pixel_abi_bytes_this_slice.saturating_add(rgba.len());
        if next_upload > MAX_SURFACE_UPLOAD_BYTES_PER_FRAME {
            return Err(format!(
                "per-frame Surface B upload budget ({MAX_SURFACE_UPLOAD_BYTES_PER_FRAME} bytes) exceeded"
            ));
        }
        self.pixel_abi_bytes_this_slice = next_upload;
        push_coalesced_surface_update(
            &mut self.pending_surface_updates,
            SurfaceUpdate::DirtyRect {
                surface_id: id,
                rect: PixelRect::from(rect),
                rgba,
            },
        );
        Ok(())
    }

    pub fn surface_destroy(&mut self, id: u32) {
        if !self.spec.permissions.viewer_pixel_buffer {
            return;
        }
        let Some(old) = self.surfaces.remove(&id) else {
            return;
        };
        self.surface_lease.release(old.bytes);
        self.active_pointer_down_surfaces
            .retain(|&(sid, _)| sid != id);

        // If any retained UI node still references this destroyed surface via
        // `PixelCanvas`, mark UI dirty so frame-end `validate_ui_tree` runs
        // immediately (quarantining unless the guest removes or repoints it).
        if self.ui_nodes.values().any(|node| {
            matches!(
                node.widget,
                UiWidget::PixelCanvas { surface, .. } if surface == id
            )
        }) {
            self.ui_dirty = true;
        }

        // Unbind destroyed surface from any live 3D quad so Bevy never holds a dangling handle.
        for entry in self.scene_prims.values_mut() {
            if let ScenePrimitive::Quad { surface, .. } = &mut entry.prim {
                if *surface == Some(id) {
                    *surface = None;
                    self.scene_dirty = true;
                }
            }
        }

        // Collapse pending updates for `id` (cancelling an unconsumed Create when
        // Bevy never saw `id`, or reducing to a single Destroy otherwise).
        push_coalesced_surface_update(
            &mut self.pending_surface_updates,
            SurfaceUpdate::Destroy { surface_id: id },
        );
    }

    // -----------------------------------------------------------------------
    // Host utilities & backend bridge implementations
    // -----------------------------------------------------------------------

    pub fn host_log(&mut self, level: wit_types::LogLevel, msg: String) {
        let now = Instant::now();
        if now.saturating_duration_since(self.log_window_start) >= Duration::from_secs(1) {
            self.log_window_start = now;
            self.log_window_count = 0;
        }
        if self.log_window_count >= MAX_LOGS_PER_SECOND {
            return;
        }
        self.log_window_count += 1;

        let line = LogLine {
            level: LogLevel::from(level),
            message: sanitize_text(&msg, MAX_LOG_LINE_CHARS),
        };
        if self.log_ring.len() >= MAX_LOG_RING_LINES {
            self.log_ring.pop_front();
        }
        self.log_ring.push_back(line.clone());
        self.pending_logs.push(line);
    }

    pub fn host_toast(&mut self, msg: String, is_error: bool) {
        let now = Instant::now();
        if let Some(last) = self.last_toast_at {
            if now.saturating_duration_since(last) < TOAST_MIN_INTERVAL {
                return;
            }
        }
        let text = sanitize_text(&msg, MAX_TOAST_CHARS);
        if text.is_empty() {
            return;
        }
        self.last_toast_at = Some(now);
        self.pending_toasts.push(ToastMessage { text, is_error });
    }

    pub fn host_sample_point_positions(
        &self,
        max_points: u32,
    ) -> Result<Vec<(String, wit_types::Vec3, Option<f32>)>, String> {
        if !self.spec.permissions.viewer_scene_read {
            return Err("permission denied: viewer_scene_read".to_owned());
        }
        let limit = (max_points as usize).min(MAX_SAMPLED_POINTS);
        let len = self.sampled_points.len();
        if limit == 0 || len == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(limit.min(len));
        if len <= limit {
            for pt in self.sampled_points.iter() {
                out.push((
                    pt.point_key.clone(),
                    vec3_to_wit(pt.position_cube),
                    pt.score.filter(|s| s.is_finite()),
                ));
            }
        } else {
            for i in 0..limit {
                let idx = ((i as u64 * len as u64) / limit as u64) as usize;
                let pt = &self.sampled_points[idx];
                out.push((
                    pt.point_key.clone(),
                    vec3_to_wit(pt.position_cube),
                    pt.score.filter(|s| s.is_finite()),
                ));
            }
        }
        Ok(out)
    }

    pub fn host_dispatch_action(
        &mut self,
        action_id: String,
        point_keys: Vec<String>,
        value_json: Option<String>,
    ) -> Result<u64, String> {
        if !self.click_gesture_active {
            return Err(
                "dispatch-action requires an active user click gesture (ui-click, scene-prim-click, or paired surface-pointer-up)"
                    .to_owned(),
            );
        }
        if self.action_dispatched_this_gesture {
            return Err("at most one dispatch-action is permitted per user click".to_owned());
        }
        if action_id.is_empty()
            || action_id == "*"
            || !self
                .spec
                .permissions
                .viewer_dispatch_actions
                .iter()
                .any(|allowed| allowed == &action_id)
        {
            return Err(format!(
                "permission denied: action `{action_id}` is not allowlisted in viewer_dispatch_actions"
            ));
        }
        if self.in_flight_request_ids.len() >= MAX_IN_FLIGHT_BACKEND_CALLS {
            return Err(format!(
                "backend concurrency limit reached (max {MAX_IN_FLIGHT_BACKEND_CALLS} in-flight calls)"
            ));
        }
        if point_keys.len() > MAX_ACTION_POINT_KEYS {
            return Err(format!(
                "point-keys length {} exceeds limit {MAX_ACTION_POINT_KEYS}",
                point_keys.len()
            ));
        }
        for key in &point_keys {
            if !is_valid_opaque_point_token(key) {
                return Err(format!(
                    "invalid point key `{key}` (expected opaque `pt:<u64>` token)"
                ));
            }
        }
        if let Some(ref body) = value_json {
            if body.len() > MAX_BACKEND_BODY_BYTES {
                return Err(format!(
                    "action value_json exceeds {MAX_BACKEND_BODY_BYTES} byte limit"
                ));
            }
            serde_json::from_str::<serde_json::Value>(body)
                .map_err(|err| format!("action value_json is not valid JSON: {err}"))?;
        }

        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);
        self.action_dispatched_this_gesture = true;
        self.in_flight_request_ids.insert(request_id);

        let qualified_action_id = format!("{}::{action_id}", self.spec.plugin_alias);
        self.pending_backend_calls
            .push(BackendCall::DispatchAction {
                request_id,
                plugin_id: self.spec.plugin_id.clone(),
                plugin_alias: self.spec.plugin_alias.clone(),
                action_id,
                qualified_action_id,
                point_keys,
                value_json,
            });
        Ok(request_id)
    }

    pub fn host_request_plugin_http(
        &mut self,
        method: wit_types::HttpMethod,
        path: String,
        body_json: Option<String>,
    ) -> Result<u64, String> {
        let method = HttpMethod::from(method);
        validate_plugin_http_request(
            method,
            &path,
            body_json.as_deref(),
            &self.spec.permissions.viewer_plugin_http,
        )?;
        if self.in_flight_request_ids.len() >= MAX_IN_FLIGHT_BACKEND_CALLS {
            return Err(format!(
                "backend concurrency limit reached (max {MAX_IN_FLIGHT_BACKEND_CALLS} in-flight calls)"
            ));
        }

        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);
        self.in_flight_request_ids.insert(request_id);
        self.pending_backend_calls.push(BackendCall::PluginHttp {
            request_id,
            plugin_id: self.spec.plugin_id.clone(),
            plugin_alias: self.spec.plugin_alias.clone(),
            method,
            path,
            body_json,
        });
        Ok(request_id)
    }

    pub fn host_request_camera_focus(
        &mut self,
        target_cube: wit_types::Vec3,
        radius_cubes: f32,
    ) -> Result<(), String> {
        if !self.click_gesture_active {
            return Err(
                "request-camera-focus requires an active user click gesture (ui-click, scene-prim-click, or paired surface-pointer-up)"
                    .to_owned(),
            );
        }
        if self.camera_focus_used_this_gesture {
            return Err("at most one request-camera-focus is permitted per user click".to_owned());
        }
        let target_cube = validate_vec3(target_cube, 100_000.0, "target_cube")?;
        let radius_cubes = validate_finite_range(radius_cubes, 0.05, 10_000.0, "radius_cubes")?;
        self.camera_focus_used_this_gesture = true;
        self.pending_camera_focus = Some(CameraFocusRequest {
            target_cube,
            radius_cubes,
        });
        Ok(())
    }

    pub fn morph_get_status(&self) -> Result<wit_morph::Status, String> {
        self.ensure_morph_permission()?;
        let status = &self.morph_status;
        Ok(wit_morph::Status {
            activity: status.activity.into(),
            target: status.target.as_ref().map(|target| wit_morph::Target {
                revision: target.revision,
                label: sanitize_point_label(&target.label),
                width: target.width,
                height: target.height,
            }),
            likeness: status.likeness,
            sampled_items: status.sampled_items,
            total_items: status.total_items,
            can_use_selection: status.can_use_selection,
            notice: status.notice.clone(),
        })
    }

    pub fn surface_bytes(&self, id: u32) -> usize {
        self.surfaces.get(&id).map_or(0, |surface| surface.bytes)
    }

    pub fn morph_draw_preview(&mut self, surface_id: u32) -> Result<(), String> {
        self.ensure_morph_permission()?;
        let surface = self
            .surfaces
            .get(&surface_id)
            .ok_or_else(|| format!("surface {surface_id} does not exist"))?;
        let (width, height) = (surface.width, surface.height);
        let mut rgba = vec![0; surface.bytes];
        if let Some(target) = &self.morph_status.target {
            let (across, down) = (target.preview_width, target.preview_height);
            let (Some(left), Some(top)) = (width.checked_sub(across), height.checked_sub(down))
            else {
                return Err(format!(
                    "surface {surface_id} ({width}x{height}) is too small for a preview"
                ));
            };
            let start = ((top / 2 * width + left / 2) * 4) as usize;
            let rows = rgba[start..].chunks_mut(width as usize * 4);
            let line = across as usize * 4;
            for (row, pixels) in rows.zip(target.preview_rgba.chunks_exact(line)) {
                row[..line].copy_from_slice(pixels);
            }
        }
        let whole = wit_surface::PixelRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        self.surface_update(surface_id, whole, rgba)
    }

    pub fn morph_request(&mut self, command: MorphCommand) -> Result<(), String> {
        self.ensure_morph_permission()?;
        self.consume_scene_click()?;
        self.pending_morph_commands.push(command);
        Ok(())
    }

    pub fn scenery_status(&self) -> Result<wit_scenery::Status, String> {
        self.ensure_scenery_permission()?;
        Ok(wit_scenery::Status {
            enabled: self.scenery.enabled,
            tools: self.scenery.tools,
            water: self.scenery.water,
            physics: self.scenery.physics,
            can_return: self.scenery.can_return,
            active_preset: self.scenery.active_preset,
        })
    }

    pub fn scenery_request(&mut self, command: crate::SceneryCommand) -> Result<(), String> {
        self.ensure_scenery_permission()?;
        self.consume_scene_click()?;
        self.pending_scenery_commands.push(command);
        Ok(())
    }

    fn ensure_scenery_permission(&self) -> Result<(), String> {
        self.spec
            .permissions
            .viewer_scenery
            .then_some(())
            .ok_or_else(|| "permission denied: viewer_scenery".to_owned())
    }

    fn consume_scene_click(&mut self) -> Result<(), String> {
        if !self.click_gesture_active {
            return Err(
                "scene commands require an active user click gesture (ui-click, scene-prim-click, or paired surface-pointer-up)"
                    .to_owned(),
            );
        }
        if self.scene_command_used_this_gesture {
            return Err("at most one scene command is permitted per user click".to_owned());
        }
        self.scene_command_used_this_gesture = true;
        Ok(())
    }

    fn ensure_morph_permission(&self) -> Result<(), String> {
        if self.spec.permissions.viewer_morph {
            Ok(())
        } else {
            Err("permission denied: viewer_morph".to_owned())
        }
    }

    // -----------------------------------------------------------------------
    // Single-commit frame finalization & teardown
    // -----------------------------------------------------------------------

    /// Runs frame-end single-commit UI tree validation (cycles, depth `<= 12`,
    /// dangling parents, container parents, live surfaces) and drains all
    /// validated outputs into a [`ModuleFrameOutput`].
    pub fn commit_frame(&mut self) -> Result<ModuleFrameOutput, ModuleFault> {
        if self.ui_dirty {
            let owned_surfaces: BTreeSet<u32> = self.surfaces.keys().copied().collect();
            if let Err(err) =
                validate_ui_tree(&self.ui_nodes, &owned_surfaces, self.limits.max_ui_nodes)
            {
                return Err(ModuleFault {
                    kind: FaultKind::AbiViolation,
                    message: format!("UI tree commit validation failed: {err}"),
                    logs: self.logs_snapshot(),
                });
            }
        }

        let ui = if self.ui_dirty {
            self.ui_dirty = false;
            self.ui_revision = self.ui_revision.saturating_add(1);
            Some(UiPanelSnapshot {
                panel: self.panel.clone(),
                nodes: self.ui_nodes.clone(),
                revision: self.ui_revision,
            })
        } else {
            None
        };

        let scene_3d = if self.scene_dirty {
            self.scene_dirty = false;
            self.scene_revision_out = self.scene_revision_out.saturating_add(1);
            Some(Scene3dSnapshot {
                primitives: self.scene_prims.clone(),
                revision: self.scene_revision_out,
            })
        } else {
            None
        };

        Ok(ModuleFrameOutput {
            key: self.spec.key.clone(),
            generation: 0,
            status: ModuleStatus::Running,
            ui,
            scene_3d,
            surfaces: std::mem::take(&mut self.pending_surface_updates),
            backend_calls: std::mem::take(&mut self.pending_backend_calls),
            camera_focus: self.pending_camera_focus.take(),
            morph_commands: std::mem::take(&mut self.pending_morph_commands),
            scenery_commands: std::mem::take(&mut self.pending_scenery_commands),
            toasts: std::mem::take(&mut self.pending_toasts),
            logs: std::mem::take(&mut self.pending_logs),
        })
    }
}

fn scene_snapshot_to_wit(scene: &SceneSnapshot) -> wit_types::SceneContext {
    let selected_points = scene
        .selected_points
        .iter()
        .take(MAX_SELECTED_POINTS)
        .map(point_summary_to_wit)
        .collect();
    wit_types::SceneContext {
        camera: wit_types::CameraPose {
            position_world: vec3_to_wit(scene.camera.position_world),
            position_cube: vec3_to_wit(scene.camera.position_cube),
            forward: vec3_to_wit(scene.camera.forward),
            up: vec3_to_wit(scene.camera.up),
            fov_y_radians: scene.camera.fov_y_radians,
            viewport_px: vec2_to_wit(scene.camera.viewport_px),
        },
        billboard_world_size: scene.billboard_world_size,
        coord_revision: scene.coord_revision,
        scene_revision: scene.scene_revision,
        bounds_cube: scene
            .bounds_cube
            .map(|(min, max)| (vec3_to_wit(min), vec3_to_wit(max))),
        total_points: scene.total_points,
        visible_points: scene.visible_points,
        axis_labels: scene.axis_labels.clone(),
        score_label: scene.score_label.clone(),
        hovered_point: scene.hovered_point.as_ref().map(point_summary_to_wit),
        selected_points,
        selected_count: scene.selected_count,
        hud_hidden: scene.hud_hidden,
    }
}

fn point_summary_to_wit(pt: &PointSummary) -> wit_types::PointSummary {
    let group_key = pt.group_key.as_deref().map(|g| {
        if looks_like_os_path(g) {
            sanitize_point_label(g)
        } else {
            sanitize_text(g, 128)
        }
    });
    let coordinate_labels = pt
        .coordinate_labels
        .iter()
        .map(|opt| {
            opt.as_deref().map(|label| {
                if looks_like_os_path(label) {
                    sanitize_point_label(label)
                } else {
                    sanitize_text(label, 128)
                }
            })
        })
        .collect();
    wit_types::PointSummary {
        point_key: ensure_opaque_point_key(&pt.point_key),
        label: sanitize_point_label(&pt.label),
        media_type: sanitize_text(&pt.media_type, 64),
        position_cube: vec3_to_wit(pt.position_cube),
        position_world: vec3_to_wit(pt.position_world),
        width: pt.width,
        height: pt.height,
        score: pt.score.filter(|s| s.is_finite()),
        group_key,
        coordinate_labels,
    }
}

/// Pushes `upd` into a pending Surface B update queue while coalescing
/// redundant `Resize` and ephemeral `Create`+`Destroy` sequences in place.
pub(crate) fn push_coalesced_surface_update(queue: &mut Vec<SurfaceUpdate>, upd: SurfaceUpdate) {
    match upd {
        SurfaceUpdate::Resize {
            surface_id,
            width,
            height,
        } => {
            queue.retain(|prev| {
                !(prev.surface_id() == surface_id
                    && matches!(
                        prev,
                        SurfaceUpdate::DirtyRect { .. } | SurfaceUpdate::Resize { .. }
                    ))
            });
            if let Some(SurfaceUpdate::Create {
                width: create_w,
                height: create_h,
                ..
            }) = queue.iter_mut().rev().find(|prev| {
                prev.surface_id() == surface_id && matches!(prev, SurfaceUpdate::Create { .. })
            }) {
                *create_w = width;
                *create_h = height;
                return;
            }
            queue.push(SurfaceUpdate::Resize {
                surface_id,
                width,
                height,
            });
        }
        SurfaceUpdate::Destroy { surface_id } => {
            let mut saw_destroy = false;
            let mut has_create_without_prior_destroy = false;
            for prev in queue.iter() {
                if prev.surface_id() != surface_id {
                    continue;
                }
                match prev {
                    SurfaceUpdate::Destroy { .. } => saw_destroy = true,
                    SurfaceUpdate::Create { .. } if !saw_destroy => {
                        has_create_without_prior_destroy = true;
                    }
                    _ => {}
                }
            }
            queue.retain(|prev| prev.surface_id() != surface_id);
            if !has_create_without_prior_destroy {
                queue.push(SurfaceUpdate::Destroy { surface_id });
            }
        }
        SurfaceUpdate::Create { .. } | SurfaceUpdate::DirtyRect { .. } => {
            queue.push(upd);
        }
    }
}

/// `points` with every key an opaque token. Hashed once per scene here, so
/// sampling the points again in a frame does not hash them again.
fn with_opaque_keys(points: &Arc<[SampledPoint]>) -> Arc<[SampledPoint]> {
    if points
        .iter()
        .all(|pt| is_valid_opaque_point_token(&pt.point_key))
    {
        return Arc::clone(points);
    }
    points
        .iter()
        .map(|pt| SampledPoint {
            point_key: ensure_opaque_point_key(&pt.point_key),
            position_cube: pt.position_cube,
            score: pt.score,
        })
        .collect()
}

fn looks_like_os_path(raw: &str) -> bool {
    raw.starts_with('/')
        || raw.starts_with("~/")
        || raw.starts_with("~\\")
        || raw.starts_with("file:")
        || raw.contains('\\')
        || (raw.len() >= 3
            && raw.as_bytes()[0].is_ascii_alphabetic()
            && raw.as_bytes()[1] == b':'
            && matches!(raw.as_bytes()[2], b'/' | b'\\'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::GlobalResourceTracker;
    use crate::types::{CameraPose, ModuleKey, ModulePermissions, ModuleSpec};
    use spatial_api::ViewerModuleLimits;

    fn test_host_state(viewer_scene_read: bool) -> HostState {
        let perms = ModulePermissions {
            viewer_scene_read,
            ..ModulePermissions::default()
        };
        let spec = ModuleSpec {
            key: ModuleKey::new("test", "mod"),
            plugin_id: "builtin:test".to_owned(),
            plugin_alias: "test".to_owned(),
            module_id: "mod".to_owned(),
            plugin_version: "0.1.0".to_owned(),
            sha256: String::new(),
            settings_json: "{}".to_owned(),
            surfaces: Vec::new(),
            permissions: perms,
            limits: ViewerModuleLimits::default(),
            wasm_bytes: Arc::from([]),
        };
        HostState::new(spec, &GlobalResourceTracker::default())
    }

    #[test]
    fn sample_point_positions_clamps_to_4096_and_enforces_opaque_tokens() {
        let mut host = test_host_state(true);
        let raw_points: Vec<SampledPoint> = (0..5_000)
            .map(|i| SampledPoint {
                point_key: format!("file:/home/alice/private/img_{i}.png"),
                position_cube: [i as f32, 0.0, 0.0],
                score: Some(0.5),
            })
            .collect();
        let scene = SceneSnapshot {
            scene_revision: 7,
            sampled_points: Arc::from(raw_points),
            ..SceneSnapshot::default()
        };
        host.update_scene_samples(&scene);

        let sampled = host
            .host_sample_point_positions(10_000)
            .expect("scene read permitted");
        assert_eq!(sampled.len(), MAX_SAMPLED_POINTS);
        for (key, _, _) in &sampled {
            assert!(is_valid_opaque_point_token(key), "non-opaque key: {key}");
            assert!(!key.contains("alice") && !key.contains("private"));
        }
    }

    /// A scene of `points` sampled points keyed by private paths, which the
    /// host has to hash into tokens.
    fn private_scene(revision: u64, points: usize) -> SceneSnapshot {
        let sampled: Vec<SampledPoint> = (0..points)
            .map(|i| SampledPoint {
                point_key: format!("file:/home/alice/private/img_{i}.png"),
                position_cube: [i as f32, 0.0, 0.0],
                score: None,
            })
            .collect();
        SceneSnapshot {
            scene_revision: revision,
            sampled_points: Arc::from(sampled),
            ..SceneSnapshot::default()
        }
    }

    fn point_keys_hashed() -> usize {
        crate::validate::POINT_KEYS_HASHED.with(std::cell::Cell::get)
    }

    #[test]
    fn point_keys_are_hashed_once_per_scene_not_per_sample() {
        let mut host = test_host_state(true);
        let scene = private_scene(1, 500);
        host.update_scene_samples(&scene);
        let keys = |host: &HostState, max| -> Vec<String> {
            let sampled = host.host_sample_point_positions(max).unwrap();
            sampled.into_iter().map(|(key, _, _)| key).collect()
        };
        let first = keys(&host, 100);

        let hashed = point_keys_hashed();
        for _ in 0..3 {
            assert_eq!(keys(&host, 100), first);
            assert_eq!(keys(&host, 500).len(), 500);
        }
        host.update_scene_samples(&scene);
        assert_eq!(point_keys_hashed(), hashed, "the same scene again");

        host.update_scene_samples(&private_scene(2, 300));
        host.host_sample_point_positions(300).unwrap();
        assert_eq!(point_keys_hashed(), hashed + 300, "a new scene");
    }

    /// Preparing events is the host's work, so the guest's slice must not pay
    /// for it, however long it takes.
    #[test]
    fn preparing_events_is_not_charged_to_the_guest() {
        use crate::slice::test_clock;
        let budget = Duration::from_millis(crate::engine::FRAME_EPOCH_MS);
        let mut host = test_host_state(true);
        test_clock::install();
        host.begin_frame_slice(budget);

        test_clock::preparing_an_event_takes(budget * 3);
        let scene = PluginEvent::SceneChanged(Box::new(private_scene(1, 10)));
        assert!(host.prepare_event(&scene).is_some());
        assert!(host.prepare_event(&PluginEvent::FrameTick(0.1)).is_some());
        assert_eq!(host.slice().remaining(), Some(budget));

        // The guest's own time still counts.
        test_clock::advance(budget / 4);
        assert_eq!(host.slice().remaining(), Some(budget * 3 / 4));
    }

    #[test]
    fn scene_context_caps_selected_points_at_64_and_redacts_os_paths() {
        let selected: Vec<PointSummary> = (0..100)
            .map(|i| PointSummary {
                point_key: format!("file:/home/alice/secret/photo_{i}.png"),
                label: format!("/home/alice/secret/photo_{i}.png"),
                media_type: "image/png".to_owned(),
                position_cube: [0.0; 3],
                position_world: [0.0; 3],
                width: Some(128),
                height: Some(128),
                score: Some(0.9),
                group_key: Some("/home/alice/secret".to_owned()),
                coordinate_labels: vec![Some("C:\\Users\\alice\\secret\\doc.png".to_owned())],
            })
            .collect();
        let scene = SceneSnapshot {
            camera: CameraPose::default(),
            selected_count: 100,
            selected_points: selected,
            ..SceneSnapshot::default()
        };
        let wit = scene_snapshot_to_wit(&scene);
        assert_eq!(wit.selected_count, 100);
        assert_eq!(wit.selected_points.len(), MAX_SELECTED_POINTS);
        for pt in &wit.selected_points {
            assert!(is_valid_opaque_point_token(&pt.point_key));
            assert!(!pt.label.contains("alice") && !pt.label.contains('/'));
            assert!(pt.label.starts_with("photo_"));
            assert_eq!(pt.group_key.as_deref(), Some("secret"));
            assert_eq!(pt.coordinate_labels[0].as_deref(), Some("doc.png"));
        }

        // N3: tilde home paths (`~/...`) are redacted like OS paths, and trailing slashes trimmed.
        let tilde_pt = PointSummary {
            point_key: "pt:42".to_owned(),
            label: "/home/alice/photos/".to_owned(),
            media_type: "image/png".to_owned(),
            position_cube: [0.0; 3],
            position_world: [0.0; 3],
            width: None,
            height: None,
            score: None,
            group_key: Some("~/private/albums/".to_owned()),
            coordinate_labels: vec![Some("~\\private\\sub\\".to_owned())],
        };
        let wit_tilde = point_summary_to_wit(&tilde_pt);
        assert_eq!(wit_tilde.label, "photos");
        assert_eq!(wit_tilde.group_key.as_deref(), Some("albums"));
        assert_eq!(wit_tilde.coordinate_labels[0].as_deref(), Some("sub"));
    }

    #[test]
    fn pointer_down_tracks_surface_and_button_separately_and_clears_on_leave_or_destroy() {
        let mut host = test_host_state(false);
        host.spec.permissions.viewer_pixel_buffer = true;
        host.spec.permissions.viewer_input = true;
        host.spec.permissions.viewer_dispatch_actions = vec!["act".to_owned()];

        host.surface_create(1, 16, 16, wit_types::SurfaceFilter::Linear)
            .expect("create surface 1");

        // S6: Secondary down + Primary up must NOT arm click gesture.
        let _ = host.prepare_event(&PluginEvent::SurfacePointerDown {
            surface_id: 1,
            pos: [1.0, 1.0],
            button: PointerButton::Secondary,
        });
        let _ = host.prepare_event(&PluginEvent::SurfacePointerUp {
            surface_id: 1,
            pos: [1.0, 1.0],
            button: PointerButton::Primary,
        });
        assert!(host
            .host_dispatch_action("act".to_owned(), vec![], None)
            .is_err());

        // Matching Secondary up DOES arm click gesture.
        let _ = host.prepare_event(&PluginEvent::SurfacePointerUp {
            surface_id: 1,
            pos: [1.0, 1.0],
            button: PointerButton::Secondary,
        });
        assert!(host
            .host_dispatch_action("act".to_owned(), vec![], None)
            .is_ok());

        // SurfacePointerLeave clears all buttons on surface 1.
        let _ = host.prepare_event(&PluginEvent::SurfacePointerDown {
            surface_id: 1,
            pos: [1.0, 1.0],
            button: PointerButton::Primary,
        });
        let _ = host.prepare_event(&PluginEvent::SurfacePointerDown {
            surface_id: 1,
            pos: [1.0, 1.0],
            button: PointerButton::Secondary,
        });
        let _ = host.prepare_event(&PluginEvent::SurfacePointerLeave { surface_id: 1 });
        let _ = host.prepare_event(&PluginEvent::SurfacePointerUp {
            surface_id: 1,
            pos: [1.0, 1.0],
            button: PointerButton::Primary,
        });
        assert!(host
            .host_dispatch_action("act".to_owned(), vec![], None)
            .is_err());

        // surface_destroy clears all held buttons on that surface.
        let _ = host.prepare_event(&PluginEvent::SurfacePointerDown {
            surface_id: 1,
            pos: [1.0, 1.0],
            button: PointerButton::Primary,
        });
        host.surface_destroy(1);
        let _ = host.prepare_event(&PluginEvent::SurfacePointerUp {
            surface_id: 1,
            pos: [1.0, 1.0],
            button: PointerButton::Primary,
        });
        assert!(host
            .host_dispatch_action("act".to_owned(), vec![], None)
            .is_err());
    }

    #[test]
    fn in_flight_backend_calls_tracks_request_ids_and_ignores_spoofed_completions() {
        let mut host = test_host_state(false);
        host.spec.permissions.viewer_plugin_http = vec![crate::types::HttpRouteDecl {
            prefix: "/stats".to_owned(),
            methods: vec![HttpMethod::Get],
        }];

        let id1 = host
            .host_request_plugin_http(wit_types::HttpMethod::Get, "/stats".to_owned(), None)
            .expect("call 1");
        let id2 = host
            .host_request_plugin_http(wit_types::HttpMethod::Get, "/stats".to_owned(), None)
            .expect("call 2");
        assert!(host
            .host_request_plugin_http(wit_types::HttpMethod::Get, "/stats".to_owned(), None)
            .is_err());

        // Bogus request_id must NOT free an in-flight slot.
        let _ = host.prepare_event(&PluginEvent::BackendHttpResult {
            request_id: 99_999,
            result: Ok((200, "{}".to_owned())),
        });
        assert!(host
            .host_request_plugin_http(wit_types::HttpMethod::Get, "/stats".to_owned(), None)
            .is_err());

        // Duplicate completion of id1 frees ONLY id1 (one slot), not id2.
        let _ = host.prepare_event(&PluginEvent::BackendHttpResult {
            request_id: id1,
            result: Ok((200, "{}".to_owned())),
        });
        let _ = host.prepare_event(&PluginEvent::BackendHttpResult {
            request_id: id1,
            result: Ok((200, "{}".to_owned())),
        });
        let id3 = host
            .host_request_plugin_http(wit_types::HttpMethod::Get, "/stats".to_owned(), None)
            .expect("slot 1 freed");
        assert!(host
            .host_request_plugin_http(wit_types::HttpMethod::Get, "/stats".to_owned(), None)
            .is_err());

        let _ = host.prepare_event(&PluginEvent::BackendHttpResult {
            request_id: id2,
            result: Ok((200, "{}".to_owned())),
        });
        let _ = host.prepare_event(&PluginEvent::BackendHttpResult {
            request_id: id3,
            result: Ok((200, "{}".to_owned())),
        });
        assert!(host.in_flight_request_ids.is_empty());
    }

    #[test]
    fn incremental_polyline_vertex_counter_stays_exact_across_mutations() {
        let mut host = test_host_state(false);
        host.spec.permissions.viewer_scene_3d = true;
        let xform = wit_scene::PrimTransform {
            space: wit_types::CoordSpace::Cube,
            translation: wit_types::Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            rotation: wit_types::Quat {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 1.0,
            },
            scale: wit_types::Vec3 {
                x: 1.0,
                y: 1.0,
                z: 1.0,
            },
            billboard: wit_types::BillboardMode::Fixed,
        };
        let make_poly = |n: usize| {
            wit_scene::ScenePrimitive::Polyline(wit_scene::PolylinePrim {
                points: (0..n)
                    .map(|i| wit_types::Vec3 {
                        x: i as f32,
                        y: 0.0,
                        z: 0.0,
                    })
                    .collect(),
                color: wit_types::ColorRgba {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 1.0,
                },
                thickness: 1.0,
                closed: false,
            })
        };

        // Insert 16 polylines * 256 = 4096 vertices (exact cap).
        for id in 0..16u32 {
            host.scene_upsert_prim(id, xform, make_poly(256), true)
                .expect("within 4096 cap");
        }
        assert_eq!(host.total_polyline_vertices, MAX_MODULE_POLYLINE_VERTICES);

        // 17th polyline rejected without corrupting counter.
        assert!(host
            .scene_upsert_prim(16, xform, make_poly(2), true)
            .is_err());
        assert_eq!(host.total_polyline_vertices, MAX_MODULE_POLYLINE_VERTICES);

        // Replacing id=0 with a 10-vertex polyline frees 246 vertices.
        host.scene_upsert_prim(0, xform, make_poly(10), true)
            .expect("shrink in place");
        assert_eq!(
            host.total_polyline_vertices,
            MAX_MODULE_POLYLINE_VERTICES - 246
        );

        // Replacing id=0 with a non-polyline Marker frees the remaining 10 vertices.
        host.scene_upsert_prim(
            0,
            xform,
            wit_scene::ScenePrimitive::Marker(wit_scene::MarkerPrim {
                shape: wit_types::MarkerShape::Sphere,
                radius: 0.5,
                color: wit_types::ColorRgba {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
                interactive: false,
            }),
            true,
        )
        .expect("replace polyline with marker");
        assert_eq!(
            host.total_polyline_vertices,
            MAX_MODULE_POLYLINE_VERTICES - 256
        );

        // Removing id=1 frees 256 vertices.
        host.scene_remove_prim(1);
        assert_eq!(
            host.total_polyline_vertices,
            MAX_MODULE_POLYLINE_VERTICES - 512
        );

        // Clearing resets to 0.
        host.scene_clear_prims();
        assert_eq!(host.total_polyline_vertices, 0);
    }

    fn morph_host(permitted: bool) -> HostState {
        let mut host = test_host_state(false);
        host.spec.permissions = ModulePermissions {
            viewer_ui: true,
            viewer_input: true,
            viewer_morph: permitted,
            ..ModulePermissions::default()
        };
        host
    }

    #[test]
    fn scenery_is_permission_and_click_gated_and_cannot_reuse_a_morph_click() {
        use crate::SceneryCommand::*;
        let mut host = morph_host(true);
        host.prepare_event(&PluginEvent::UiClick(1));
        assert!(host.scenery_status().is_err());
        assert!(host.scenery_request(Lagoon).is_err());
        host.spec.permissions.viewer_scenery = true;
        host.scenery.water = true;
        assert!(host.scenery_status().unwrap().water);
        host.prepare_event(&PluginEvent::FrameTick(0.1));
        assert!(host.scenery_request(Lagoon).is_err());
        host.prepare_event(&PluginEvent::UiClick(1));
        host.scenery_request(Lagoon).unwrap();
        assert!(host.scenery_request(Off).is_err());
        assert!(host.morph_request(MorphCommand::Stop).is_err());
        host.disarm_click_gesture();
        assert!(host.scenery_request(Off).is_err());
        let output = host.commit_frame().unwrap();
        assert!(!output.is_noop());
        assert_eq!(output.scenery_commands, vec![Lagoon]);
        assert!(host.commit_frame().unwrap().scenery_commands.is_empty());
    }

    #[test]
    fn morph_commands_need_the_permission_and_a_click_and_run_once_per_click() {
        let start = MorphCommand::Start(crate::types::MorphFraming::Whole);

        let mut refused = morph_host(false);
        refused.prepare_event(&PluginEvent::UiClick(1));
        assert!(refused.morph_request(start).is_err());
        assert!(refused.morph_get_status().is_err());
        assert!(refused.morph_draw_preview(1).is_err());

        let mut host = morph_host(true);
        host.prepare_event(&PluginEvent::FrameTick(0.1));
        assert!(host.morph_request(start).is_err(), "no click");

        host.prepare_event(&PluginEvent::UiClick(1));
        host.morph_request(start).unwrap();
        assert!(host.morph_request(MorphCommand::Stop).is_err(), "second");
        assert_eq!(host.commit_frame().unwrap().morph_commands, vec![start]);
        assert!(host.commit_frame().unwrap().morph_commands.is_empty());

        host.disarm_click_gesture();
        assert!(host.morph_request(MorphCommand::Stop).is_err(), "disarmed");
    }

    #[test]
    fn the_target_is_named_and_drawn_without_its_path_or_pixels() {
        let mut host = morph_host(true);
        host.spec.permissions.viewer_pixel_buffer = true;
        host.limits.max_pixel_buffers = 1;
        host.limits.max_pixel_width = 4;
        host.limits.max_pixel_height = 4;
        host.limits.max_pixel_bytes_total = 64;
        let (dark, light) = ([1, 2, 3, 255], [7, 8, 9, 255]);
        host.update_morph_status(&Arc::new(MorphStatus {
            target: Some(crate::types::MorphTarget {
                revision: 3,
                label: "/media/private/portrait.png".to_owned(),
                width: 640,
                height: 1280,
                preview_width: 2,
                preview_height: 3,
                preview_rgba: [dark, light].repeat(3).concat().into(),
            }),
            likeness: Some(0.5),
            can_use_selection: true,
            ..MorphStatus::default()
        }));
        let seen = host.morph_get_status().unwrap();
        assert_eq!(seen.target.unwrap().label, "portrait.png");
        assert_eq!((seen.likeness, seen.can_use_selection), (Some(0.5), true));

        assert!(host.morph_draw_preview(1).is_err(), "no such surface");
        let mut drawn_on = |width, height| {
            host.surface_destroy(1);
            host.surface_create(1, width, height, wit_types::SurfaceFilter::Linear)
                .unwrap();
            host.morph_draw_preview(1)?;
            match host.commit_frame().unwrap().surfaces.pop() {
                Some(SurfaceUpdate::DirtyRect { rgba, .. }) => Ok::<_, String>(rgba),
                other => panic!("nothing drawn: {other:?}"),
            }
        };
        let empty = [0; 4];
        let line = [empty, dark, light, empty].concat();
        assert_eq!(
            drawn_on(4, 4).unwrap(),
            [line.repeat(3), empty.repeat(4)].concat()
        );
        assert!(drawn_on(4, 2).unwrap_err().contains("too small"));
        host.update_morph_status(&Arc::default());
        assert!(host.morph_get_status().unwrap().target.is_none());
    }
}
